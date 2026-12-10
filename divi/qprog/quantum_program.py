# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import itertools
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Mapping, Sequence
from numbers import Integral
from pathlib import Path
from typing import Any, Literal, Self, overload
from warnings import warn

import numpy as np

from divi._warnings import find_outside_divi_stacklevel
from divi.backends import CircuitRunner
from divi.circuits import DEFAULT_PRECISION
from divi.circuits.qem import QEMProtocol, _NoMitigation
from divi.pipeline import (
    CircuitPipeline,
    CircuitPreprocessor,
    CostEstimate,
    DryRunReport,
    PipelineEnv,
    PipelineResult,
    ResultFormat,
    ShotDistStrategy,
    Stage,
    dry_run_pipeline,
)
from divi.pipeline.abc import (
    CostVariance,
    NodeKey,
    _EstimatorSamplePlan,
    _read_param_set_index,
)
from divi.pipeline.stages import (
    CircuitSpecStage,
    MeasurementStage,
    ParameterBindingStage,
    PauliTwirlStage,
    PreprocessStage,
    QEMStage,
)
from divi.qprog._program_checkpoint import ProgramCheckpoint
from divi.qprog.checkpointing import CheckpointConfig
from divi.qprog.checkpointing.names import PROGRAM_COMPLETION_FILE
from divi.reporting._events import ProgressEmitter, discard_progress_event
from divi.reporting._logging import log_progress_event
from divi.reporting._session import get_current_run_scope


class QuantumProgram(ABC):
    """Abstract base class for quantum programs.

    Subclasses must implement :meth:`run`, which executes the quantum
    algorithm.

    A program whose seed is a Hamiltonian rather than a prepared circuit
    supplies its own first pipeline stage.  A program that calls
    :meth:`evaluate` must also supply the seed fed into that stage; the base
    class raises :class:`NotImplementedError` when it is missing.

    Attributes:
        backend: The quantum circuit execution backend.
    """

    n_qubits: int
    """Width of the register this program's circuits act on."""

    def _make_checkpoint(self, checkpoint_dir: Path) -> ProgramCheckpoint | None:
        return None

    def _restore_checkpoint(self, checkpoint_json: str, checkpoint_dir: Path) -> None:
        raise ValueError(
            f"{type(self).__name__} cannot restore from a completion file."
        )

    def _restore_completion(self, checkpoint_dir: Path) -> ProgramCheckpoint:
        """Restore this program from the completion file in ``checkpoint_dir``.

        Raises:
            ValueError: If the file was written by another program type, or this
                program cannot restore from it.
            CheckpointCorruptedError: If the file lacks state this program needs.
        """
        checkpoint_json = (checkpoint_dir / PROGRAM_COMPLETION_FILE).read_text()
        metadata = ProgramCheckpoint.model_validate_json(
            checkpoint_json, extra="ignore"
        )
        if metadata.program_type != type(self).__name__:
            raise ValueError(
                f"The completion file in {checkpoint_dir} was written by a "
                f"{metadata.program_type}, not a {type(self).__name__}."
            )
        self._restore_checkpoint(checkpoint_json, checkpoint_dir)
        return metadata

    def __init__(
        self,
        backend: CircuitRunner,
        seed: int | None = None,
        precision: int = DEFAULT_PRECISION,
        suppress_performance_warnings: bool = False,
        **kwargs,
    ):
        """Initialise the QuantumProgram.

        Args:
            backend (CircuitRunner): Quantum circuit execution backend.
            seed (int | None): Seed for the program's random draws, such as
                initial parameters. Defaults to None.
            precision (int): QASM precision of numeric parameter values; see
                :attr:`~divi.circuits.MetaCircuit.precision`.  Higher values
                produce longer QASM strings;
                lower values shrink them at the cost of parameter resolution.
                Defaults to :data:`~divi.circuits.DEFAULT_PRECISION`.
            suppress_performance_warnings (bool): Silence
                :class:`~divi.pipeline.DiviPerformanceWarning` from this
                program's pipelines (e.g. exhaustive-QuEPP scaling or
                bind-before-mitigation hints). Defaults to False.
            **kwargs: ``qem_protocol`` (:class:`~divi.circuits.qem.QEMProtocol`
                or ``None``): error-mitigation protocol applied to this
                program's pipelines. ``None`` applies no mitigation.

        Raises:
            ValueError: If ``backend`` is ``None``, ``precision`` is not an
                integer of at least 1, or ``seed`` is not an integer or ``None``.
            TypeError: If ``qem_protocol`` is given and is not a
                :class:`~divi.circuits.qem.QEMProtocol`, or any other keyword
                argument is passed.
        """
        if backend is None:
            raise ValueError("QuantumProgram requires a backend.")
        if (
            isinstance(precision, bool)
            or not isinstance(precision, Integral)
            or precision < 1
        ):
            raise ValueError(
                f"precision must be an integer of at least 1; got {precision!r}."
            )
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, Integral)
        ):
            raise ValueError(f"seed must be an integer or None; got {seed!r}.")

        self.backend = backend
        self._seed = None if seed is None else int(seed)
        self._precision = int(precision)
        self._suppress_performance_warnings = suppress_performance_warnings

        qem_protocol = kwargs.pop("qem_protocol", None)
        if qem_protocol is not None and not isinstance(qem_protocol, QEMProtocol):
            raise TypeError(
                "qem_protocol must be a QEMProtocol; got "
                f"{type(qem_protocol).__name__}."
            )
        self._qem_protocol = _NoMitigation() if qem_protocol is None else qem_protocol

        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected keyword argument(s): {unexpected}")

        self._total_circuit_count = 0
        self._total_device_shots = 0
        self._total_backend_jobs = 0
        self._total_run_time = 0.0
        self._last_cost_variance = None
        self._gradient_method: str | None = None
        self._evaluation_counter = 0
        # Results derived from the program's parameters: one entry per result
        # (e.g. "best_probs"), each written by one class; empty until computed.
        self._results: dict[str, Any] = {}
        # Where the program last checkpointed; later runs and samples write there.
        self._checkpoint_config: CheckpointConfig | None = None

        # Pipelines memoized per preprocessor ``cache_key`` so each one's
        # forward-pass cache persists across optimizer iterations. Preprocessors
        # with ``cache_key is None`` are never stored here.
        self._preprocessor_pipeline_cache: dict[Hashable, CircuitPipeline] = {}

        # Fixed seed for unseeded stochastic stages: the explicit ``seed`` when
        # given, otherwise drawn once so it stays stable across a program's
        # evaluations (random across separate programs/runs).
        self._base_seed = (
            self._seed
            if self._seed is not None
            else int(np.random.default_rng().integers(0, 2**63))
        )
        # Draws for stochastic stages (e.g. random shadows), via ``env.rng``.
        self._rng = np.random.default_rng(self._seed)

        self._progress_key: Hashable = id(self)

    @property
    def _progress_emitter(self) -> ProgressEmitter:
        """The current run scope's progress emitter, or the logging one outside any."""
        scope = get_current_run_scope()
        return log_progress_event if scope is None else scope.emit

    @property
    def precision(self) -> int:
        """QASM precision of numeric parameter values; see
        :attr:`~divi.circuits.MetaCircuit.precision`."""
        return self._precision

    @property
    def total_circuit_count(self) -> int:
        """Cumulative count of circuits submitted for execution across all
        runs of this program."""
        return self._total_circuit_count

    @property
    def total_device_shots(self) -> int:
        """Cumulative circuit repetitions submitted across all executions."""
        return self._total_device_shots

    @property
    def total_backend_jobs(self) -> int:
        """Cumulative backend submissions made across all executions."""
        return self._total_backend_jobs

    @property
    def total_run_time(self) -> float:
        """Cumulative backend execution time in seconds across all runs of
        this program."""
        return self._total_run_time

    @abstractmethod
    def run(self, **kwargs) -> Self:
        """Execute the quantum algorithm.

        Args:
            **kwargs: Additional keyword arguments for subclasses.

        Returns:
            QuantumProgram: Returns ``self`` for method chaining.
        """

    def _reject_unclaimed_run_kwargs(self, kwargs: Mapping[str, Any]) -> None:
        """Reject leftover ``run`` keywords, before anything is submitted.

        ``run`` forwards ``**kwargs`` through several layers, each popping what it
        consumes, so whatever remains is claimed by nobody — a misspelling, or a flag
        the caller believes is doing something. Call this once the layer has taken its
        own arguments and before any circuit goes out: checking afterwards would
        report the mistake having already paid for the run it invalidates.
        """
        if not kwargs:
            return
        message = (
            f"{type(self).__name__}.run() got unexpected keyword argument(s): "
            f"{', '.join(sorted(kwargs))}."
        )
        if "dry_run" in kwargs:
            # A flag on the action is the near-universal convention, so this is the
            # reflex to catch: silently ignoring it would execute the run the caller
            # was trying to avoid.
            message += (
                " To preview without executing anything, call the separate method "
                "instead: program.dry_run()."
            )
        raise TypeError(message)

    def has_results(self) -> bool:
        """Return True once the program has produced results."""
        return bool(self._results)

    # ------------------------------------------------------------------ #
    # Pipeline
    # ------------------------------------------------------------------ #

    def _preprocessors(self) -> tuple[CircuitPreprocessor, ...]:
        """The measurement routines this program exposes for introspection
        (:meth:`dry_run`). Subclasses and mixins extend cooperatively via
        ``(*super()._preprocessors(), ...)``. Per-evaluation metric/overlap routines
        are intentionally excluded — they are driven directly by optimizers, not
        enumerated here.
        """
        return ()

    @property
    def _binds_parameters(self) -> bool:
        """Whether the assembled pipelines bind free circuit parameters."""
        return False

    def assemble_pipeline(
        self,
        spec_stage: Stage,
        terminal_stage: Stage,
        *,
        result_format: ResultFormat,
        extra_stages: Sequence[Stage] = (),
    ) -> CircuitPipeline:
        """Assemble one pipeline from this program's mitigation and binding config.

        Ordering: ``spec_stage`` → ``extra_stages`` → [QEM (→ PauliTwirl) when
        applicable] → ``terminal_stage``. A program that binds parameters gets a
        :class:`~divi.pipeline.stages.ParameterBindingStage` last, or ahead of
        the mitigation stages when its protocol needs bound parameters.

        Args:
            spec_stage: First stage; emits the program's seed circuit.
            terminal_stage: Measurement stage that ends the pipeline.
            result_format: Result format the pipeline produces.
            extra_stages: Stages inserted directly after ``spec_stage``.

        Returns:
            The assembled pipeline.
        """
        mitigation_stages = self._build_mitigation_stages(result_format)
        bind_early = (
            self._binds_parameters
            and bool(mitigation_stages)
            and self._qem_protocol.requires_bound_params
        )

        stages: list[Stage] = [spec_stage, *extra_stages]
        if bind_early:
            stages.append(ParameterBindingStage())
        stages.extend(mitigation_stages)
        stages.append(terminal_stage)
        if self._binds_parameters and not bind_early:
            stages.append(ParameterBindingStage())
        return CircuitPipeline(
            stages=stages,
            suppress_performance_warnings=self._suppress_performance_warnings,
        )

    def _build_mitigation_stages(
        self, result_format: ResultFormat
    ) -> tuple[Stage, ...]:
        """Build the QEM and optional Pauli-twirling stages for a result format."""
        if isinstance(self._qem_protocol, _NoMitigation):
            return ()
        if not self._qem_protocol.applies_to(result_format):
            return ()

        stages: list[Stage] = [QEMStage(protocol=self._qem_protocol)]
        if self._qem_protocol.n_twirls > 0:
            stages.append(
                PauliTwirlStage(
                    n_twirls=self._qem_protocol.n_twirls,
                    # Twirl labels are sampled; the program's seed makes the draw
                    # reproducible across calls.
                    seed=self._base_seed,
                )
            )
        return tuple(stages)

    def dry_run(
        self, *, force_circuit_generation: bool = False
    ) -> dict[str, DryRunReport]:
        """Traverse each pipeline without executing circuits and return a fan-out analysis.

        Collects the fan-out factor, per-stage metadata, and total circuit
        count into a dict of :class:`~divi.pipeline.DryRunReport` objects keyed
        by pipeline name. Covers the program's own routines and any auxiliary
        metric/overlap pipelines the optimizer drives per evaluation. Pass the returned dict to
        :func:`~divi.pipeline.format_dry_run` for the tree output.

        Uses the analytic dry path by default, trading circuit generation for
        multiplicative-factor bookkeeping (see the pipeline guide). The preview is
        side-effect free: it runs against a seeded throwaway RNG and touches no
        execution counters, so a later ``run()`` is unaffected.

        Args:
            force_circuit_generation: If ``True``, force every stage to run
                its full ``expand`` path so the trace contains real DAGs and
                QASM strings. Defaults to ``False``.

        Example:
            >>> from divi.pipeline import format_dry_run
            >>> reports = program.dry_run()
            >>> format_dry_run(reports)  # pretty-print to stdout
        """
        self._validate_state()
        reports: dict[str, DryRunReport] = {}
        preprocessors = self._preprocessors()
        if not preprocessors:
            # No registered routines: skip _initial_spec() per its opt-out contract.
            return reports
        initial_spec = self._initial_spec()
        # Seeded throwaway RNG so the preview never advances the live generator.
        dry_rng = np.random.default_rng(self._base_seed)
        for preprocessor in preprocessors:
            key = preprocessor.name
            if key in reports:
                # The name is the report key, so a duplicate would hide a routine.
                suffix = next(
                    n for n in itertools.count(2) if f"{key}#{n}" not in reports
                )
                warn(
                    f"Two routines on {type(self).__name__} are both named "
                    f"{preprocessor.name!r}; reporting the second as "
                    f"'{key}#{suffix}'. Give each routine a distinct name to "
                    "keep the report readable.",
                    UserWarning,
                    stacklevel=find_outside_divi_stacklevel(),
                )
                key = f"{key}#{suffix}"
            pipeline = self._build_preprocessor_pipeline(preprocessor)
            env = self._dry_run_env(preprocessor, dry_rng)
            trace = pipeline.run_forward_pass(
                initial_spec,
                env,
                bypass_cache=True,
                dry=not force_circuit_generation,
            )
            reports[key] = dry_run_pipeline(
                key,
                trace,
                pipeline.stages,
                env,
                cadence=preprocessor.cadence,
            )
        return reports

    def _validate_state(self) -> None:
        """Re-check state before a preview or a run. Default checks nothing.

        Constructor validation can be outrun by later assignment; a mismatch
        caught here fails before any circuit is submitted.
        """

    def _dry_run_env(
        self, preprocessor: CircuitPreprocessor, rng: "np.random.Generator"
    ) -> PipelineEnv:
        """The env used to preview one pipeline.

        The discard emitter keeps the preview silent. Subclasses override to
        narrow the env per routine, since not every pipeline is driven with the
        same inputs (a one-time readout binds different parameters than the
        optimizer's working set).

        A parametric seed gets one zero-filled vector of its own width; without it
        the binding stage sees an empty one and reports ``n_params: 0``.
        """
        overrides: dict[str, Any] = {}
        n_params = self._routine_parameter_count(preprocessor)
        if n_params:
            overrides["param_sets"] = np.zeros((1, n_params))
        return self._build_pipeline_env(
            rng=rng, progress_emitter=discard_progress_event, **overrides
        )

    def _routine_parameter_count(self, preprocessor: CircuitPreprocessor) -> int:
        """Free parameters the binding stage expects for ``preprocessor``.

        A routine that rewrites the circuit into one with a different parameter
        count (an overlap circuit carries two concatenated vectors) binds that
        count; the binding stage rejects any other width. A routine that leaves the
        count alone binds whatever the program itself declares, which is not the
        same as every parameter on the seed — a data-bound circuit carries data
        parameters that a different stage binds. ``0`` for a non-circuit seed.
        """
        spec = self._initial_spec()
        raw = getattr(spec, "parameters", None)
        if not raw:
            return 0
        transformed = len(preprocessor.preprocess(spec).parameters)
        return (
            self._bindable_parameter_count() if transformed == len(raw) else transformed
        )

    def _bindable_parameter_count(self) -> int:
        """Parameters the program's own binding stage varies. Subclasses that
        separate trainable weights from other bound values override this."""
        return len(self._initial_spec().parameters)

    def _build_pipeline_env(self, **overrides) -> PipelineEnv:
        """Construct a :class:`PipelineEnv` from the current program state.

        Subclasses may override to inject additional fields (e.g. ``param_sets``
        in :class:`~divi.qprog.variational_quantum_algorithm.VariationalQuantumAlgorithm`).
        """
        progress_emitter = overrides.pop("progress_emitter", self._progress_emitter)
        env_kwargs: dict[str, Any] = {
            "backend": self.backend,
            "evaluation_counter": self._evaluation_counter,
            "base_seed": self._base_seed,
            "rng": self._rng,
        }
        scope = get_current_run_scope()
        if scope is not None:
            env_kwargs["cancellation_event"] = scope.cancellation_event
        env_kwargs.update(overrides)  # caller-supplied values win
        env = PipelineEnv(**env_kwargs)
        env._progress = (progress_emitter, self._progress_key)
        return env

    def _execute(
        self, run: Callable[..., Any], initial_spec: Any, *args: Any, **env_overrides
    ):
        """Call ``run(initial_spec, env, *args)``, one of a pipeline's run methods,
        and fold its execution artifacts into program totals.

        The shared run+accounting core. ``env_overrides`` are forwarded to
        :meth:`_build_pipeline_env`. Returns what ``run`` returns.
        """
        env = self._build_pipeline_env(**env_overrides)
        result = run(initial_spec, env, *args)
        self._record_execution(env)
        return result

    def _record_execution(self, env: PipelineEnv) -> None:
        """Fold one pipeline run's execution artifacts into program totals."""
        self._total_circuit_count += env.artifacts["circuit_count"]
        self._total_device_shots += env.artifacts["device_shots"]
        self._total_backend_jobs += env.artifacts["backend_jobs"]
        self._total_run_time += env.artifacts["run_time"]
        self._last_cost_variance = env.artifacts.get("cost_variance")
        if (method := env.artifacts.get("gradient_method")) is not None:
            self._gradient_method = method

    # ------------------------------------------------------------------ #
    # Spec stage + seed (the program contract)
    # ------------------------------------------------------------------ #

    def _spec_stage(self) -> Stage:
        """The pipeline's first stage — emits this program's seed circuit.

        Default wraps a pre-built ``MetaCircuit``; programs that build their
        circuit from a Hamiltonian (QAOA, TimeEvolution) override this with a
        :class:`~divi.pipeline.stages.TrotterSpecStage`.
        """
        return CircuitSpecStage()

    def _initial_spec(self) -> Any:
        """The seed fed into :meth:`_spec_stage` — a prepared
        ``MetaCircuit`` for circuit-seeded programs, a Hamiltonian for
        Trotter-seeded ones.

        Has no universal default (the base does not assume a circuit factory):
        programs that drive :meth:`evaluate` must implement it.
        :class:`~divi.qprog.VariationalQuantumAlgorithm` returns its cost ansatz;
        QAOA / TimeEvolution return their Hamiltonian.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not declare a pipeline seed; "
            "implement _initial_spec to use evaluate()."
        )

    def _make_measurement_stage(
        self, shot_distribution: ShotDistStrategy | None = None
    ) -> Stage:
        """The default ``handles_measurement`` terminal, splitting shots by
        ``shot_distribution`` when given. Overridden by
        :class:`~divi.qprog.mixins.ObservableMeasuringMixin` to carry the program's
        grouping / shot-distribution strategy."""
        return MeasurementStage(shot_distribution=shot_distribution)

    def _build_preprocessor_pipeline(
        self,
        preprocessor: CircuitPreprocessor,
    ) -> CircuitPipeline:
        """Resolve the pipeline for ``preprocessor``.

        Pipelines are memoized by ``preprocessor.cache_key`` so their
        forward-pass cache persists across optimizer iterations. A ``None``
        key rebuilds the pipeline each call and never retains it.
        """
        key = preprocessor.cache_key
        pipeline = None if key is None else self._preprocessor_pipeline_cache.get(key)
        if pipeline is None:
            terminal = preprocessor.terminal_stage or self._make_measurement_stage()
            pipeline = self.assemble_pipeline(
                self._spec_stage(),
                terminal,
                result_format=preprocessor.result_format,
                extra_stages=(PreprocessStage(preprocessor),),
            )
            if key is not None:
                self._preprocessor_pipeline_cache[key] = pipeline

        return pipeline

    @overload
    def evaluate(
        self,
        params: "np.ndarray",
        preprocessor: CircuitPreprocessor,
        *,
        backend: CircuitRunner | None = None,
        shots: int | None = None,
        estimator_samples: int | Sequence[int] | None = None,
        return_variance: Literal[False] = False,
    ) -> dict[int, Any]: ...

    @overload
    def evaluate(
        self,
        params: "np.ndarray",
        preprocessor: CircuitPreprocessor,
        *,
        backend: CircuitRunner | None = None,
        shots: int | None = None,
        estimator_samples: int | Sequence[int] | None = None,
        return_variance: Literal[True],
    ) -> tuple[dict[int, Any], dict[int, CostVariance]]: ...

    @overload
    def evaluate(
        self,
        params: "np.ndarray",
        preprocessor: CircuitPreprocessor,
        *,
        backend: CircuitRunner | None = None,
        shots: int | None = None,
        estimator_samples: int | Sequence[int] | None = None,
        return_variance: bool = False,
    ) -> dict[int, Any] | tuple[dict[int, Any], dict[int, CostVariance]]: ...

    def evaluate(
        self,
        params: "np.ndarray",
        preprocessor: CircuitPreprocessor,
        *,
        backend: CircuitRunner | None = None,
        shots: int | None = None,
        estimator_samples: int | Sequence[int] | None = None,
        return_variance: bool = False,
    ) -> dict[int, Any] | tuple[dict[int, Any], dict[int, CostVariance]]:
        """Measure this program's prepared state under ``preprocessor`` for ``params``.

        The single entry point external callers (optimizers, metric estimators)
        use instead of assembling pipelines themselves. ``preprocessor`` supplies the
        post-spec ``MetaCircuit`` transform, the result format, and an optional
        custom terminal stage.

        Args:
            params: Parameter set(s) to evaluate; coerced to 2D ``(n_sets, n_params)``.
            preprocessor: Selects the routine (cost / sample / metric / ...).
            backend: Per-evaluation backend override. ``None`` uses the program's
                configured backend.
            shots: Per-evaluation shot-count override. ``None`` (default) uses the
                backend's own shot count; shot-adaptive optimizers (e.g. SPSA's
                ``M_k`` schedule) pass an explicit budget the static backend
                cannot supply.
            estimator_samples: Total weighted-random operator samples, either one
                budget shared by every parameter set or one budget per set. This
                is distinct from backend shots and is mutually exclusive with
                ``shots``.
            return_variance: Also return per-set shot-noise variance: a float
                for one observable, the covariance matrix of the observables
                for a tuple of several, ``nan`` where it is unavailable.

        Returns:
            ``{param_set_idx: value}`` in index order (value shape per
            ``preprocessor.result_format``), or ``(values, shot_variances)`` when
            ``return_variance=True``.

        Raises:
            ValueError: If both ``shots`` and ``estimator_samples`` are given,
                or ``estimator_samples`` is not a positive integer or one
                positive integer per parameter set.
            ContractViolation: If the preprocessor's pipeline leaves several
                results for one parameter set; see :meth:`evaluate_by_branch`.
            NotImplementedError: If the program does not declare a pipeline
                seed.
        """
        values = self._run_preprocessor(
            params,
            preprocessor,
            backend=backend,
            shots=shots,
            estimator_samples=estimator_samples,
            collect_variance=return_variance,
        ).group_by_param_set()
        if not return_variance:
            return values

        return values, self._map_cost_shot_variances(values)

    def evaluate_by_branch(
        self,
        params: "np.ndarray",
        preprocessor: CircuitPreprocessor,
        axes: Sequence[str],
    ) -> dict[NodeKey, dict[int, Any]]:
        """Measure under ``preprocessor`` for ``params``, keeping ``axes`` apart.

        Args:
            params: Parameter set(s) to evaluate; coerced to 2D ``(n_sets, n_params)``.
            preprocessor: Selects the routine (cost / sample / metric / ...).
            axes: Spec axes to keep in the result keys instead of averaging them
                away (e.g. the per-branch ``ham`` axis of the QDrift metric cohort).

        Returns:
            ``{branch_key: {param_set_idx: value}}``, a branch being a result key
            without its ``param_set`` label.

        Raises:
            RuntimeError: If the pipeline returned no results.
        """
        result = self._run_preprocessor(
            params, preprocessor, axes_to_preserve=tuple(axes)
        )
        if not result:
            raise RuntimeError("Pipeline returned no results.")
        return result.group_by_branch_and_param_set()

    def _run_preprocessor(
        self,
        params: "np.ndarray",
        preprocessor: CircuitPreprocessor,
        *,
        backend: CircuitRunner | None = None,
        shots: int | None = None,
        estimator_samples: int | Sequence[int] | None = None,
        collect_variance: bool = False,
        axes_to_preserve: tuple[str, ...] = (),
    ) -> PipelineResult:
        """One run of ``preprocessor``'s pipeline for ``params``, as the pipeline
        keys its results."""
        param_sets = np.atleast_2d(params)
        env_overrides: dict[str, Any] = {"param_sets": param_sets}
        if backend is not None:
            env_overrides["backend"] = backend
        if axes_to_preserve:
            env_overrides["axes_to_preserve"] = axes_to_preserve
        if shots is not None:
            env_overrides["shots_override"] = int(shots)
        if estimator_samples is not None:
            if shots is not None:
                raise ValueError("shots and estimator_samples are mutually exclusive.")
            env_overrides["estimator_samples"] = _EstimatorSamplePlan.from_value(
                estimator_samples, len(param_sets)
            )
        if collect_variance:
            env_overrides["collect_variance"] = True

        return self._execute(
            self._build_preprocessor_pipeline(preprocessor).run,
            self._initial_spec(),
            **env_overrides,
        )

    def evaluate_estimates(
        self,
        params: "np.ndarray",
        preprocessor: CircuitPreprocessor,
        *,
        estimator_samples: int | Sequence[int],
        backend: CircuitRunner | None = None,
    ) -> dict[int, CostEstimate]:
        """Return sufficient statistics for sampled scalar cost estimates.

        Args:
            params: Parameter set(s) to evaluate; coerced to 2D ``(n_sets, n_params)``.
            preprocessor: Selects the routine (cost / sample / metric / ...).
            estimator_samples: Total weighted-random operator samples, one
                budget shared by every parameter set or one per set.
            backend: Per-evaluation backend override. ``None`` uses the
                program's configured backend.

        Returns:
            ``{param_set_idx: CostEstimate}`` in index order.

        Raises:
            ValueError: If ``estimator_samples`` is not a positive integer or
                one positive integer per parameter set.
            NotImplementedError: If the program does not declare a pipeline
                seed.
        """
        param_sets = np.atleast_2d(params)
        sample_plan = _EstimatorSamplePlan.from_value(
            estimator_samples, len(param_sets)
        )
        values, variances = self.evaluate(
            param_sets,
            preprocessor,
            backend=backend,
            estimator_samples=sample_plan.by_param_set,
            return_variance=True,
        )
        return {
            param_idx: CostEstimate(
                mean=float(np.asarray(value).squeeze()),
                variance_of_mean=float(variances[param_idx]),
                single_shot_variance=float(
                    variances[param_idx] * sample_plan.resolve(param_idx)
                ),
                samples_used=sample_plan.resolve(param_idx),
            )
            for param_idx, value in values.items()
        }

    def _map_cost_shot_variances(
        self, values: Mapping[int, Any]
    ) -> dict[int, CostVariance]:
        """Map the last pipeline run's shot-noise variance to each param-set index.

        The variance is computed at the counts stage with only the obs_group axis
        stripped. For a plain expval cost that leaves exactly the param_set axis,
        so each index maps to one variance, or to the covariance matrix of a
        tuple of observables. A pipeline with extra reduce axes (e.g. ZNE
        scales, a QNN data batch) yields several entries per index; collapsing
        them would be wrong, so such indices — and any value absent from the
        artifact (e.g. native-expval backends produce none) — are reported as
        ``nan`` so the optimizer falls back to its variance-free path.
        """
        raw_var = self._last_cost_variance or {}
        by_idx: dict[int, CostVariance] = {}
        collided: set[int] = set()
        for key, variance in raw_var.items():
            idx = _read_param_set_index(key)
            if idx in by_idx:
                collided.add(idx)
            by_idx[idx] = variance
        for idx in collided:
            by_idx[idx] = float("nan")
        return {idx: by_idx.get(idx, float("nan")) for idx in values}
