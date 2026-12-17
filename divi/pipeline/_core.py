# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import logging
import warnings
from collections import Counter, OrderedDict
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from functools import partial
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from qiskit import QuantumCircuit

from divi._warnings import find_outside_divi_stacklevel
from divi.backends._cancellation import _funnel_sigint_to, raise_if_cancelled
from divi.circuits._core import combine_batch_frequencies
from divi.exceptions import VJPUnavailableError
from divi.reporting._events import ShowEvent

from ._chain import (
    CompiledChain,
    _NeedsValues,
    list_reduction_levels,
    prepare_chain,
)
from ._compilation import (
    _insert_unmeasured_rows,
    _map_rows_to_nodes,
    batch_lineage,
    reject_colliding_body_tags,
)
from ._execution import (
    _default_execute_fn,
    _execute_incremental,
    _execute_vjp,
    _measurement_artifacts,
    _reset_submission_counts,
    _resolve_vjp_circuit,
)
from ._layout import UnflattenableError, is_term_vector
from ._postprocessing import (
    _build_cost_key,
    _check_histogram,
    _counts_to_cost_variance,
    _counts_to_expvals,
    _counts_to_probs,
    _expval_dicts_to_indexed,
)
from ._result_table import ResultTable, gather_points, move_to_points
from ._shift_rule import Frequencies, build_shift_rule
from .abc import (
    PARAM_SET_AXIS,
    BundleStage,
    ChildResults,
    ContractViolation,
    CostVariance,
    DiviPerformanceWarning,
    ExpansionResult,
    MetaCircuitBatch,
    NodeKey,
    PipelineEnv,
    PipelineResult,
    PipelineTrace,
    ResultFormat,
    SpecStage,
    Stage,
    StageOutput,
    StageToken,
    _list_token_axes,
    _select_item_entry,
)
from .stages import ParameterBindingStage, QEMStage

logger = logging.getLogger(__name__)

#: ``(id(initial_spec), stage_instance_ids, per_stage_cache_key_extras)``.
_ForwardCacheKey = tuple[
    int,
    tuple[int, ...],
    tuple[tuple[Hashable, ...], ...],
]


def _report_pipeline_stage(env: "PipelineEnv", stage_name: str | None) -> None:
    """Show ``stage_name`` as the pipeline phase, or clear it for ``None``."""
    if env._progress is None:
        return
    emit, key = env._progress
    message = f"Pipeline: {stage_name}" if stage_name else ""
    emit(ShowEvent(key, message))


def _has_custom_dry_expand(stage: Stage) -> bool:
    """True iff ``stage``'s class overrides :meth:`Stage.dry_expand`."""
    return type(stage).dry_expand is not Stage.dry_expand


def _unsafe_downstream_dag_consumers(stages: Sequence[Stage], idx: int) -> list[Stage]:
    """Later stages whose real ``expand`` would mutate ``stages[idx]``'s shared
    dry placeholder DAGs."""
    return [
        s
        for s in stages[idx + 1 :]
        if (not isinstance(s, BundleStage) or s.consumes_dag_bodies)
        and not _has_custom_dry_expand(s)
    ]


def _warn_dry_fallback(stage: Stage, unsafe_stages: Sequence[Stage]) -> None:
    """Warn that ``stage`` runs its real ``expand`` in a dry run."""
    culprits = ", ".join(type(s).__name__ for s in unsafe_stages)
    stage_name = type(stage).__name__
    warnings.warn(
        f"Dry-run analytic path disabled for {stage_name}: downstream "
        f"stage(s) {culprits} consume DAG bodies but don't override "
        f"dry_expand. Circuit counts stay correct, only the speedup for "
        f"{stage_name} is lost. To fix: implement dry_expand on "
        f"{culprits}, or set consumes_dag_bodies=False if they don't "
        f"mutate DAGs.",
        DiviPerformanceWarning,
        stacklevel=find_outside_divi_stacklevel(),
    )


def _validate_stage_order(stages: Sequence[Stage]) -> None:
    """Ensure non-empty, exactly one spec stage first, then bundle stages."""
    if not stages:
        raise ValueError("stages cannot be empty")

    if not (
        isinstance(stages[0], SpecStage)
        and all(isinstance(s, BundleStage) for s in stages[1:])
    ):
        raise ValueError(
            "Pipeline must have exactly one 'spec' stage and it must come before "
            "any 'bundle' stage"
        )

    if not any(isinstance(s, BundleStage) and s.handles_measurement for s in stages):
        raise ValueError(
            "Pipeline must contain at least one stage that handles measurement "
            "(a stage with handles_measurement=True)"
        )

    meas_stages = [
        s for s in stages if isinstance(s, BundleStage) and s.handles_measurement
    ]
    if len(meas_stages) > 1:
        names = [s.name for s in meas_stages]
        raise ValueError(
            f"Multiple measurement-handling stages: {names}. "
            "Use exactly one measurement-handling stage."
        )

    axis_counts = Counter(stage.axis_name for stage in stages)
    duplicates = sorted(name for name, count in axis_counts.items() if count > 1)
    if duplicates:
        raise ValueError(
            f"Duplicate stage axis names are not allowed: {', '.join(duplicates)}"
        )


def _build_cost_variance(
    stages: Sequence[Stage],
    raw: ChildResults,
    plan: PipelineTrace,
    row_node: Mapping[NodeKey, NodeKey],
    n_param_sets: int,
) -> dict[tuple[NodeKey, ...], CostVariance]:
    """Independent blocks of the cost values' shot-noise covariance, each keyed by
    the cost keys it covers; zero for unmeasured constants."""
    idx, stage = next(
        (idx, stage)
        for idx, stage in enumerate(stages)
        if isinstance(stage, BundleStage) and stage.handles_measurement
    )
    row_plans = {}
    if stage.tokens_by_item:
        token = plan.stage_tokens[idx]
        input_axes = _list_token_axes(stage, token)
        for branch_key in raw:
            entry = _select_item_entry(stage, token, branch_key, input_axes)
            row_plans[branch_key] = entry.select_plan(
                dict(branch_key).get(PARAM_SET_AXIS)
            )
    blocks: dict[tuple[NodeKey, ...], CostVariance] | None = (
        stage._estimate_cost_variance(raw, plan.final_batch, row_node, row_plans)
    )
    if blocks is None:
        variances = _counts_to_cost_variance(raw, plan.final_batch, row_node)
        blocks = {(key,): variance for key, variance in variances.items()}
    constants: dict[tuple[NodeKey, ...], CostVariance] = {
        (_build_cost_key(branch_key),): _build_filled_variance(
            len(node.observable or ()), 0.0
        )
        for key, node in plan.final_batch.items()
        if node.is_unmeasured
        for branch_key in batch_lineage({key: node}, n_param_sets).values()
    }
    return blocks | constants


def _record_variance(
    chain: CompiledChain | None,
    values: Sequence[npt.NDArray[np.float64]],
    reduced: ChildResults,
    env: PipelineEnv,
) -> None:
    """Replace the measurement stage's variances in ``env.artifacts`` by those of
    the ``reduced`` results, which ``chain`` (``None`` when it could not be
    compiled) reduced, or by ``nan`` with a warning naming why they cannot be
    had."""
    blocks = env.artifacts.get("cost_variance")
    if blocks is not None and chain is not None:
        stage = chain.find_numerical_stage()
        if stage is None:
            env.artifacts["cost_variance"] = chain.propagate_covariance(
                values, blocks, env
            )
            return
        reason = f"{type(stage).__name__} has no exact derivative"
    elif blocks is None:
        reason = "the backend returned expectation values, not shot counts"
    else:
        reason = (
            "the results are not numbers that the pipeline can propagate a "
            "variance through"
        )
    warnings.warn(
        f"Shot-noise variance is unavailable: {reason}.",
        stacklevel=find_outside_divi_stacklevel(),
    )
    env.artifacts["cost_variance"] = {
        key: _build_filled_variance(np.size(value), np.nan)
        for key, value in reduced.items()
    }


def _read_result_format(plan: PipelineTrace) -> ResultFormat | None:
    """The result format recorded on the plan's circuits, ``None`` if none is."""
    return next(
        (
            meta.result_format
            for meta in plan.final_batch.values()
            if meta.result_format is not None
        ),
        None,
    )


def _build_filled_variance(size: int, value: float) -> CostVariance:
    """``value`` as the variance of a result of one number, or as every entry of
    the covariance matrix of a result of ``size`` numbers."""
    return value if size <= 1 else np.full((size, size), value)


def _resolve_seeds(
    seeds: npt.ArrayLike | Callable[[PipelineResult], npt.ArrayLike],
    result: PipelineResult | None,
) -> npt.NDArray[np.float64]:
    """``seeds`` as ``(n_sets, n_outputs)``, called on ``result`` if a function."""
    if callable(seeds):
        if result is None:
            raise ValueError("Seeds given as a function need the run's result.")
        seeds = seeds(result)
    return np.atleast_2d(np.asarray(seeds, dtype=np.float64))


def _pull_back_seeds(
    chain: CompiledChain,
    values: Sequence[npt.NDArray[np.float64]] | None,
    seeds: npt.ArrayLike | Callable[[PipelineResult], npt.ArrayLike],
    result: PipelineResult | None,
    env: PipelineEnv,
    stride: int = 1,
) -> list[npt.NDArray[np.float64]]:
    """``chain``'s cotangents for ``seeds``, ``env`` holding ``stride`` points a set."""
    n_sets = len(env.param_sets) // stride
    cotangent = chain.build_cotangent(_resolve_seeds(seeds, result), n_sets, stride)
    return chain.pull_back(values, cotangent, env)


def _finish_hessians(
    hessians: npt.NDArray[np.float64],
    curvature: Mapping[int, npt.NDArray[np.float64]],
    stride: int,
) -> npt.NDArray[np.float64]:
    """``hessians`` plus each set's block of ``curvature``, symmetrised."""
    n_params = hessians.shape[-1]
    for label, matrix in curvature.items():
        hessians[label // stride] += matrix[:n_params, -n_params:]
    return (hessians + hessians.swapaxes(-1, -2)) / 2


@contextmanager
def _track_run(env: PipelineEnv) -> Iterator[None]:
    """Zero ``env``'s submission counts, and clear its phase when the run ends."""
    _reset_submission_counts(env)
    try:
        yield
    finally:
        _report_pipeline_stage(env, None)


def _execute_measured(
    plan: PipelineTrace,
    env: PipelineEnv,
    execute_fn: Callable[[PipelineTrace, PipelineEnv], Any],
    no_submission: Any,
) -> Any:
    """``execute_fn`` on ``plan``'s measured nodes, ``no_submission`` if none are."""
    measured = replace(
        plan,
        final_batch={
            key: node
            for key, node in plan.final_batch.items()
            if not node.is_unmeasured
        },
    )
    if not measured.final_batch:
        raise_if_cancelled(
            env.cancellation_event, "Pipeline execution cancelled before dispatch"
        )
        return no_submission
    with _funnel_sigint_to(env.cancellation_event):
        return execute_fn(measured, env)


class _PointsRun(NamedTuple):
    """One submission of every parameter set at its points, the set itself first:
    the sets' result, chain and level values, and every point's raw numbers."""

    result: PipelineResult
    chain: CompiledChain
    values: list[npt.NDArray[np.float64]]
    numbers: npt.NDArray[np.float64]


class CircuitPipeline:
    """
    Single ordered pipeline: one spec stage, then bundle stages.
    All stages pass keyed MetaCircuit batches.
    """

    def __init__(
        self,
        stages: Sequence[Stage],
        *,
        suppress_performance_warnings: bool = False,
    ) -> None:
        """
        Args:
            stages: Ordered sequence of stages (non-empty). Must contain exactly one
                SpecStage first, then zero or more BundleStages.
            suppress_performance_warnings: When True, silence any
                :class:`~divi.pipeline.DiviPerformanceWarning` emitted by
                individual stages' ``validate`` hooks during pipeline
                construction. Hard validation errors still raise.
        """
        _validate_stage_order(stages)
        with warnings.catch_warnings():
            if suppress_performance_warnings:
                warnings.simplefilter("ignore", DiviPerformanceWarning)
            for i, stage in enumerate(stages):
                stage.validate(before=tuple(stages[:i]), after=tuple(stages[i + 1 :]))
        self._stages = list(stages)
        self._binding: tuple[int, ParameterBindingStage] | None = next(
            (
                (i, stage)
                for i, stage in enumerate(stages)
                if isinstance(stage, ParameterBindingStage)
            ),
            None,
        )
        self._forward_cache: dict[_ForwardCacheKey, PipelineTrace] = {}
        self._chain_cache: OrderedDict[tuple, CompiledChain] = OrderedDict()

    @property
    def stages(self) -> tuple[Stage, ...]:
        """Read-only view of the pipeline stages."""
        return tuple(self._stages)

    def run(
        self,
        initial_spec: Any,
        env: PipelineEnv,
        *,
        bypass_cache: bool = False,
        execute_fn: Callable[
            [PipelineTrace, PipelineEnv], ChildResults
        ] = _default_execute_fn,
    ) -> PipelineResult:
        """
        Run the pipeline: spec expand → bundle expand → (substitute params, generate QASM) → execute → reduce.

        1. Run ``expand`` on the single spec stage: input any (e.g. Hamiltonian), output batch of MetaCircuits.
        2. Run ``expand`` on each bundle stage: each takes a MetaCircuit batch, modifies body/measurement, returns MetaCircuit batch.
        3. Execute: ``execute_fn(meta_circuit_batch, env)`` (or default: param substitution + backend run) → raw results.
        4. Convert raw results according to the result format recorded on the circuits.
        5. Reduce each stage's groups with its ``reduce``, in reverse order.

        Args:
            initial_spec: Input for the spec stage (typically a Hamiltonian).
            env: Pipeline environment (backend, progress emitter, etc.).
            bypass_cache: When True, ignore any cached forward trace and
                recompute the full forward pass from the beginning.
            execute_fn: (trace, env) → raw_results. Defaults to the built-in
                lowering of tagged MetaCircuit body/measurement QASMs and
                backend execution.

        Returns:
            A ``PipelineResult`` dict keyed by ``NodeKey`` tuples.
            For single-circuit pipelines, use ``result.value`` to get the
            result directly.
        """
        with _track_run(env):
            plan = self.run_forward_pass(initial_spec, env, bypass_cache=bypass_cache)
            # The spinner shows only execution and polling from here on.
            _report_pipeline_stage(env, None)
            raw = _execute_measured(plan, env, execute_fn, {})
            return self._build_result(raw, env, plan)

    def run_gradient(
        self,
        initial_spec: Any,
        env: PipelineEnv,
        seeds: npt.ArrayLike | Callable[[PipelineResult], npt.ArrayLike],
        frequencies: Frequencies | None = None,
    ) -> tuple[PipelineResult, npt.NDArray[np.float64]]:
        """Run the pipeline and differentiate its output.

        The seeds are carried back through the compiled chain of the stages'
        operations to a cotangent per raw result, which weighs the raw results'
        derivatives. These come from adjoint jobs when ``env.backend`` offers them
        for the circuits and every stage lets it differentiate them (see
        :attr:`~divi.pipeline.Stage.preserves_adjoint`): before anything runs
        when every operation is affine and the seeds are given, so no forward run
        is made, and after a forward run otherwise. If it does not, they come from
        the parameter-shift rule, every shifted point in one submission, whose
        centre also gives the result. ``env.artifacts["gradient_method"]``
        records which: ``"adjoint"`` or ``"parameter_shift"``.

        Args:
            initial_spec: Input for the spec stage.
            env: Pipeline environment.
            seeds: ``(n_param_sets, n_outputs)`` weights of each set's output
                values, or a function of the result, for weights that follow its
                values.
            frequencies: Each parameter's declared ``(omega, order)``, or ``None``,
                in the order ``env.param_sets`` lists them, for the circuits the
                spec stage builds. The parameter-shift rule follows these while
                the later stages leave the frequencies derived from those
                circuits' gates unchanged, and the submitted circuits' own
                otherwise.

        Returns:
            The result :meth:`run` gives, and the ``(n_param_sets, n_params)``
            gradients of the seeded outputs.

        Raises:
            ContractViolation: If the run has no derivative: a stage refuses it
                (see :meth:`~divi.pipeline.Stage.reject_derivative`), ``env``
                draws estimator samples, or the measurement reads out
                histograms; or no stage binds parameters; or the parameter-shift
                rule is needed and does not apply.
            ValueError: If ``seeds`` do not match the outputs.
        """
        with _track_run(env):
            plan = self._plan_differentiation(initial_spec, env, seeds)
            if self._fits_adjoint(env):
                centre = move_to_points(env, np.zeros((1, np.shape(env.param_sets)[1])))
                try:
                    run, gradients, _ = self._differentiate_by_adjoint(
                        initial_spec, env, centre, seeds
                    )
                    env.artifacts["gradient_method"] = "adjoint"
                    return run.result, gradients[:, 0]
                except VJPUnavailableError:
                    pass
            env.artifacts["gradient_method"] = "parameter_shift"
            return self._differentiate_by_shifts(
                initial_spec,
                env,
                seeds,
                self._resolve_shift_rule(plan, frequencies),
            )

    def run_hessian(
        self,
        initial_spec: Any,
        env: PipelineEnv,
        seeds: npt.ArrayLike | Callable[[PipelineResult], npt.ArrayLike],
        frequencies: Frequencies | None = None,
    ) -> tuple[
        PipelineResult,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        """Run the pipeline and differentiate its output twice.

        Like :meth:`run_gradient`, and also returns each parameter set's
        symmetric ``(n_params, n_params)`` Hessian and its outputs'
        ``(n_outputs, n_params)`` Jacobian. Where adjoint jobs apply, the Hessian
        is the parameter-shift rule applied to the gradients, which one job gives
        at each shifted point with the cotangents the chain has at the set, plus
        the curvature the chain's non-affine operations add along the raw results'
        Jacobian; a forward submission of the same points comes first when the
        cotangents need the values. The gradient is the one at the set itself.
        Otherwise it comes from one submission of every set moved by each pair of
        shifts: the rule applied twice to the raw results, weighted by their
        cotangents at the set, plus that curvature along two independent
        estimates of each tangent, whose symmetrised product is free of the bias a
        noisy estimate multiplied by itself has and whose mean gives the gradient
        and the Jacobian.

        Args:
            initial_spec: Input for the spec stage.
            env: Pipeline environment.
            seeds: As for :meth:`run_gradient`.
            frequencies: As for :meth:`run_gradient`.

        Returns:
            ``(result, gradients, hessians, jacobians)``: the result :meth:`run`
            gives, the ``(n_param_sets, n_params)`` gradients of the seeded
            outputs, the ``(n_param_sets, n_params, n_params)`` Hessians, and
            the Jacobians of the outputs.

        Raises:
            ContractViolation: As for :meth:`run_gradient`.
            ValueError: If ``seeds`` do not match the outputs.
        """
        with _track_run(env):
            for stage in self._stages:
                stage.reject_curvature(env)
            plan = self._plan_differentiation(initial_spec, env, seeds)
            rule = self._resolve_shift_rule(plan, frequencies)
            if self._fits_adjoint(env):
                try:
                    return self._differentiate_by_adjoint_shifts(
                        initial_spec, env, seeds, rule
                    )
                except VJPUnavailableError:
                    pass
            return self._differentiate_by_shift_pairs(initial_spec, env, seeds, rule)

    def _plan_differentiation(
        self,
        initial_spec: Any,
        env: PipelineEnv,
        seeds: npt.ArrayLike | Callable[[PipelineResult], npt.ArrayLike],
    ) -> PipelineTrace:
        """The forward pass to differentiate, after refusing runs with no derivative."""
        for stage in self._stages:
            stage.reject_derivative(env)
        if env.estimator_samples is not None:
            raise ContractViolation(
                "Pipeline derivatives cannot follow estimator_samples: every shifted "
                "point would draw its own operator samples."
            )
        binding_index, _ = self._require_binding()
        if any(isinstance(s, QEMStage) for s in self._stages[binding_index + 1 :]):
            raise ContractViolation(
                "Pipeline derivatives need ParameterBindingStage after QEMStage: the "
                "parameter-shift rule follows the circuits binding receives, which "
                "mitigation after it would still rewrite."
            )
        plan = self.run_forward_pass(initial_spec, env)
        if _read_result_format(plan) in (ResultFormat.PROBS, ResultFormat.COUNTS):
            raise ContractViolation(
                "Pipeline derivatives cannot follow a histogram readout: use an "
                "expectation-value measurement."
            )
        _report_pipeline_stage(env, None)
        if not callable(seeds):
            chain = self._prepare_placeholder_chain(plan, env)
            if chain is not None:
                chain.build_cotangent(_resolve_seeds(seeds, None), len(env.param_sets))
        return plan

    def _require_binding(self) -> tuple[int, ParameterBindingStage]:
        """The position and stage that bind parameters, which must exist."""
        if self._binding is None:
            raise ContractViolation(
                "Pipeline derivatives need each result to carry its parameter set; "
                "add a ParameterBindingStage."
            )
        return self._binding

    def _fits_adjoint(self, env: PipelineEnv) -> bool:
        """Whether ``env.backend`` may differentiate the circuits by adjoint jobs."""
        return (
            env.backend.supports_vjp
            and self._binding is not None
            and self._binding[0] == len(self._stages) - 1
            and all(stage.preserves_adjoint for stage in self._stages)
        )

    def _resolve_shift_rule(
        self, plan: PipelineTrace, frequencies: Frequencies | None
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """``(points, weights)``: the centre then each shift, from the declared
        ``frequencies`` while the stages keep the spec circuits' own for the
        parameters still to bind, else from the submitted circuits'."""
        metas = list(plan.select_input_batch(self._require_binding()[0]).values())
        parameters = metas[0].parameters
        if any(meta.parameters != parameters for meta in metas):
            raise ContractViolation(
                "The circuits submitted for differentiation do not share their "
                "parameters."
            )
        submitted = combine_batch_frequencies(metas)
        spec = list(plan.initial_batch.values())
        spec_frequencies = dict(
            zip(spec[0].parameters, combine_batch_frequencies(spec))
        )
        declared = (
            frequencies is not None
            and set(parameters) <= spec_frequencies.keys()
            and submitted == tuple(spec_frequencies[p] for p in parameters)
        )
        if frequencies is not None and not declared and None in submitted:
            raise ContractViolation(
                "The declared parameter-shift rule does not follow circuits that "
                "the pipeline's stages rewrote, whose frequencies are unknown."
            )
        shifts, weights = build_shift_rule(frequencies if declared else submitted)
        return np.vstack([np.zeros(shifts.shape[1]), shifts]), weights

    def _differentiate_by_adjoint(
        self,
        initial_spec: Any,
        env: PipelineEnv,
        moved: PipelineEnv,
        seeds: npt.ArrayLike | Callable[[PipelineResult], npt.ArrayLike],
    ) -> tuple[_PointsRun, npt.NDArray[np.float64], list[npt.NDArray[np.float64]]]:
        """One adjoint job's gradients at every point of ``moved``, weighted by the
        set's cotangents; a forward run first unless the chain is affine and the
        seeds fixed."""
        n_sets, n_params = np.shape(env.param_sets)
        stride = len(moved.param_sets) // n_sets
        moved_plan = self.run_forward_pass(initial_spec, moved)
        circuit = _resolve_vjp_circuit(
            moved_plan.select_input_batch(self._require_binding()[0])
        )
        chain = self._prepare_placeholder_chain(moved_plan, moved, stride)
        if chain is not None and chain.is_affine and not callable(seeds):
            cotangents = _pull_back_seeds(chain, None, seeds, None, moved, stride)
            gradients, raw = self._submit_vjp(
                moved_plan, moved, circuit, chain, cotangents, stride
            )
            run = self._read_points(raw, moved, moved_plan, stride)
        else:
            run = self._submit_points(moved_plan, moved, stride)
            cotangents = _pull_back_seeds(
                run.chain, run.values, seeds, run.result, moved, stride
            )
            gradients, _ = self._submit_vjp(
                moved_plan, moved, circuit, run.chain, cotangents, stride
            )
        return run, gradients.reshape(n_sets, stride, n_params), cotangents

    def _build_placeholder_rows(
        self, plan: PipelineTrace, env: PipelineEnv, stride: int = 1
    ) -> ChildResults:
        """Zero raw results of every ``stride``-th parameter set, for the chain's
        structure."""
        ham_ops = plan.env_artifacts.get("ham_ops")
        n_sets = len(env.param_sets)
        raw: ChildResults = {}
        for key, node in plan.final_batch.items():
            if node.is_unmeasured:
                continue
            for branch in batch_lineage({key: node}, n_sets).values():
                raw[branch] = (
                    dict.fromkeys(ham_ops.split(";"), 0.0)
                    if ham_ops is not None
                    else {"0" * node.n_qubits: 1}
                )
        silent = copy(env)
        silent.collect_variance = False
        return {
            key: value
            for key, value in self._convert_raw(raw, silent, plan).items()
            if dict(key).get(PARAM_SET_AXIS, 0) % stride == 0
        }

    def _submit_vjp(
        self,
        plan: PipelineTrace,
        env: PipelineEnv,
        circuit: tuple[MetaCircuitBatch, dict[str, Any]],
        chain: CompiledChain,
        cotangents: Sequence[npt.NDArray[np.float64]],
        n_points: int = 1,
    ) -> tuple[npt.NDArray[np.float64], ChildResults]:
        """One adjoint job's gradients and raw results, each set's ``n_points``
        points weighted by its cotangent."""
        layout, sets = chain.source_layout, chain.source.read_param_labels()
        terms = {
            tuple(
                (axis, int(sets[row]) + point if axis == PARAM_SET_AXIS else value)
                for axis, value in chain.source.build_key(row)
            ): cotangents[0][start : start + size]
            for row, (start, size, template) in enumerate(
                zip(layout.offsets, layout.sizes, layout.template_ids)
            )
            if size and is_term_vector(layout.templates[template])
            for point in range(n_points)
        }
        raw, gradients = _execute_measured(
            plan,
            env,
            partial(
                _execute_vjp,
                binding=self._require_binding()[1],
                circuit=circuit,
                cotangents=terms,
            ),
            ({}, np.zeros(np.shape(env.param_sets))),
        )
        return gradients, raw

    def _differentiate_by_shifts(
        self,
        initial_spec: Any,
        env: PipelineEnv,
        seeds: npt.ArrayLike | Callable[[PipelineResult], npt.ArrayLike],
        rule: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    ) -> tuple[PipelineResult, npt.NDArray[np.float64]]:
        """The result and gradients from one submission of the ``rule``'s points,
        plus what the stages' reductions depend on the parameters directly."""
        points, weights = rule
        stride, n_sets = len(points), len(env.param_sets)
        moved = move_to_points(env, points)
        moved._shares_repeated_circuits = True
        run = self._submit_points(
            self.run_forward_pass(initial_spec, moved), moved, stride
        )
        cotangents = _pull_back_seeds(
            run.chain, run.values, seeds, run.result, moved, stride
        )
        gradients = np.zeros((n_sets, points.shape[1]))
        np.add.at(
            gradients,
            run.chain.read_number_sets(stride),
            ((weights @ run.numbers[1:]) * cotangents[0]).T,
        )
        for label, gradient in run.chain.compute_parameter_gradient(
            run.values, cotangents, moved
        ).items():
            gradients[label // stride] += gradient
        return run.result, gradients

    def _differentiate_by_shift_pairs(
        self,
        initial_spec: Any,
        env: PipelineEnv,
        seeds: npt.ArrayLike | Callable[[PipelineResult], npt.ArrayLike],
        rule: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    ) -> tuple[
        PipelineResult,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        """Derivatives from one submission of every pair of the ``rule``'s points,
        whose two tangent estimates keep the curvature free of noise bias."""
        points, weights = rule
        stride, n_params = len(points), points.shape[1]
        pairs = (points[:, None, :] + points[None, :, :]).reshape(-1, n_params)
        n_points, n_sets = len(pairs), len(env.param_sets)
        moved = move_to_points(env, pairs)
        result, chain, values, numbers = self._submit_points(
            self.run_forward_pass(initial_spec, moved), moved, n_points
        )
        first = weights @ numbers[1:stride]
        second = weights @ numbers[stride * np.arange(1, stride)]
        sets = chain.read_number_sets(n_points)
        pushed = chain.push_forward(values, np.vstack([first, second]), moved)
        cotangents = _pull_back_seeds(chain, values, seeds, result, moved, n_points)
        gradients = np.zeros((n_sets, n_params))
        np.add.at(gradients, sets, ((first + second) / 2 * cotangents[0]).T)
        hessians = np.zeros((n_sets, n_params, n_params))
        for idx in range(n_sets):
            mine = sets == idx
            grid = (numbers[:, mine] @ cotangents[0][mine]).reshape(stride, stride)
            hessians[idx] += weights @ grid[1:, 1:] @ weights.T
        hessians = _finish_hessians(
            hessians,
            chain.compute_curvature(values, pushed, cotangents, moved),
            n_points,
        )
        output = pushed[-1]
        jacobians = chain.build_output_jacobian(
            (output[:n_params] + output[n_params:]) / 2, n_sets, n_points
        )
        return result, gradients, hessians, jacobians

    def _differentiate_by_adjoint_shifts(
        self,
        initial_spec: Any,
        env: PipelineEnv,
        seeds: npt.ArrayLike | Callable[[PipelineResult], npt.ArrayLike],
        rule: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    ) -> tuple[
        PipelineResult,
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        """Derivatives from the ``rule`` applied to adjoint gradients at its points,
        plus the chain's curvature."""
        points, weights = rule
        stride, n_sets = len(points), len(env.param_sets)
        moved = move_to_points(env, points)
        (result, chain, values, numbers), gradients, cotangents = (
            self._differentiate_by_adjoint(initial_spec, env, moved, seeds)
        )
        pushed = chain.push_forward(values, weights @ numbers[1:], moved)
        hessians = _finish_hessians(
            np.einsum("ps,isq->ipq", weights, gradients[:, 1:]),
            chain.compute_curvature(values, pushed, cotangents, moved),
            stride,
        )
        jacobians = chain.build_output_jacobian(pushed[-1], n_sets, stride)
        return result, gradients[:, 0], hessians, jacobians

    def _submit_points(
        self,
        moved_plan: PipelineTrace,
        moved: PipelineEnv,
        stride: int,
    ) -> _PointsRun:
        """``moved_plan`` submitted and read."""
        raw = _execute_measured(moved_plan, moved, _default_execute_fn, {})
        return self._read_points(raw, moved, moved_plan, stride)

    def _read_points(
        self,
        raw: ChildResults,
        moved: PipelineEnv,
        moved_plan: PipelineTrace,
        stride: int,
    ) -> _PointsRun:
        """``raw`` at each set's ``stride`` points, reduced for the sets themselves."""
        centre, numbers = gather_points(
            self._convert_raw(raw, moved, moved_plan), stride
        )
        chain, values = self._prepare_chain(centre, moved, moved_plan)
        result = PipelineResult(
            {
                tuple(
                    (axis, value // stride if axis == PARAM_SET_AXIS else value)
                    for axis, value in key
                ): output
                for key, output in chain.read(values[-1]).items()
            }
        )
        return _PointsRun(result, chain, values, numbers)

    def run_incremental(
        self,
        initial_spec: Any,
        env: PipelineEnv,
        initial_state: QuantumCircuit,
        steps: Sequence[int],
    ) -> list[PipelineResult]:
        """Run the pipeline, evolving one state through repeats of its circuit.

        The pipeline's single bound circuit is one step, applied to
        ``initial_state`` by ``env.backend``'s
        :meth:`~divi.backends.CircuitRunner.submit_incremental_evolution`.

        Args:
            initial_spec: Input for the spec stage.
            env: Pipeline environment.
            initial_state: Preparation of the state the first step acts on.
            steps: Step counts to measure at, strictly increasing.

        Returns:
            One result per entry of ``steps``, each as :meth:`run` gives it.

        Raises:
            IncrementalEvolutionUnavailableError: If the circuits it submits are
                not backend expectation values of exactly one bound circuit, or
                the backend refuses.
        """
        with _track_run(env):
            plan = self.run_forward_pass(initial_spec, env)
            _report_pipeline_stage(env, None)
            execute = partial(
                _execute_incremental, initial_state=initial_state, steps=list(steps)
            )
            per_step = _execute_measured(plan, env, execute, [{} for _ in steps])
            return [self._build_result(raw, env, plan) for raw in per_step]

    def _build_result(
        self, raw: ChildResults, env: PipelineEnv, plan: PipelineTrace
    ) -> PipelineResult:
        """Convert ``raw`` to the recorded result format and reduce it."""
        reduced = self._reduce(self._convert_raw(raw, env, plan), env, plan)
        return PipelineResult(reduced)

    def _convert_raw(
        self, raw: ChildResults, env: PipelineEnv, plan: PipelineTrace
    ) -> ChildResults:
        """``raw`` in the recorded result format, unmeasured circuits included."""
        unmeasured = {
            key: node for key, node in plan.final_batch.items() if node.is_unmeasured
        }
        result_format = _read_result_format(plan)
        ham_ops = plan.env_artifacts.get("ham_ops")
        counts_to_expvals = result_format is ResultFormat.EXPVALS and ham_ops is None
        row_node = (
            _map_rows_to_nodes(plan.final_batch, len(env.param_sets))
            if counts_to_expvals or unmeasured
            else {}
        )
        match result_format:
            case ResultFormat.PROBS:
                raw = _counts_to_probs(raw, env.backend.shots)
            case ResultFormat.COUNTS:
                raw = {
                    key: _check_histogram(key, counts) for key, counts in raw.items()
                }
            case ResultFormat.EXPVALS if ham_ops is not None:
                raw = _expval_dicts_to_indexed(raw, ham_ops)
            case ResultFormat.EXPVALS:
                if env.collect_variance:
                    env.artifacts["cost_variance"] = _build_cost_variance(
                        self._stages, raw, plan, row_node, len(env.param_sets)
                    )
                raw = _counts_to_expvals(raw, plan.final_batch, row_node)
        if unmeasured:
            raw = _insert_unmeasured_rows(
                raw, plan.final_batch, row_node, len(env.param_sets)
            )
        return raw

    def run_forward_pass(
        self,
        initial_spec: Any,
        env: PipelineEnv,
        *,
        bypass_cache: bool = False,
        dry: bool = False,
    ) -> PipelineTrace:
        """Run only the forward expansion pass and return lineage metadata.

        When ``dry=True``, each stage is invoked via :meth:`~Stage.dry_expand`
        instead of :meth:`~Stage.expand`, skipping expensive per-item content
        generation (DAG copies, QASM rendering, classical simulations). Dry
        traces are never cached and never read from the cache — they carry
        placeholder bodies that would corrupt real runs if replayed.

        If a dry-aware stage has a downstream neighbour that (a) declares
        ``consumes_dag_bodies=True`` and (b) has not overridden
        :meth:`~Stage.dry_expand`, the pipeline conservatively demotes the
        upstream stage to its real ``expand`` for this run and emits a
        :class:`~divi.pipeline.DiviPerformanceWarning` naming both stages.
        The circuit count stays correct; only the analytic speedup is
        lost for the affected stage.
        """
        plan: list[tuple[Stage, Callable[[Any, PipelineEnv], StageOutput[Any]]]] = list(
            zip(self._stages, self._resolve_expand_fns(dry=dry))
        )

        def run_bundle_stages(
            data: Any,
            bundle_plan: Sequence[
                tuple[Stage, Callable[[Any, PipelineEnv], StageOutput[Any]]]
            ],
        ) -> tuple[Any, list[StageToken], list[ExpansionResult]]:
            tokens: list[StageToken] = []
            expansions: list[ExpansionResult] = []

            for stage, stage_expand in bundle_plan:
                _report_pipeline_stage(env, stage.name)
                output = stage_expand(data, env)
                data = output.batch
                reject_colliding_body_tags(type(stage).__name__, output.batch)
                tokens.append(output.token)
                expansions.append(
                    ExpansionResult(batch=output.batch, stage_name=stage.name)
                )
            return data, tokens, expansions

        cache_key = self._build_forward_cache_key(initial_spec, env)
        cached = None if (bypass_cache or dry) else self._forward_cache.get(cache_key)

        recompute_from_idx = next(
            (
                idx
                for idx, stage in enumerate(self._stages)
                if stage.is_volatile_for(env)
            ),
            None,
        )

        if cached is None or recompute_from_idx == 0:
            spec_stage, spec_expand = plan[0]
            _report_pipeline_stage(env, spec_stage.name)
            data, spec_token = spec_expand(initial_spec, env)

            initial_batch_snapshot = data

            final_batch, bundle_tokens, expansions = run_bundle_stages(data, plan[1:])
            trace = PipelineTrace(
                initial_batch=initial_batch_snapshot,
                final_batch=final_batch,
                stage_expansions=tuple(expansions),
                stage_tokens=(spec_token, *bundle_tokens),
                env_artifacts=_measurement_artifacts(final_batch),
            )
            if not dry:
                self._forward_cache[cache_key] = trace
            return trace

        if recompute_from_idx is None:
            return cached

        data = cached.select_input_batch(recompute_from_idx)

        final_batch, rerun_tokens, rerun_expansions = run_bundle_stages(
            data, plan[recompute_from_idx:]
        )
        prefix_tokens = list(cached.stage_tokens[:recompute_from_idx])
        prefix_expansions = list(cached.stage_expansions[: recompute_from_idx - 1])

        trace = PipelineTrace(
            initial_batch=cached.initial_batch,
            final_batch=final_batch,
            stage_expansions=(*prefix_expansions, *rerun_expansions),
            stage_tokens=(*prefix_tokens, *rerun_tokens),
            env_artifacts=_measurement_artifacts(final_batch),
        )

        if not dry:
            self._forward_cache[cache_key] = trace

        return trace

    def _build_forward_cache_key(
        self, initial_spec: Any, env: PipelineEnv
    ) -> _ForwardCacheKey:
        """The key the forward pass of ``initial_spec`` under ``env`` is cached by."""
        return (
            id(initial_spec),
            tuple(id(stage) for stage in self._stages),
            tuple(stage.cache_key_extras(env) for stage in self._stages),
        )

    def run_spec_stage(
        self,
        initial_spec: Any,
        env: PipelineEnv,
    ) -> StageOutput[MetaCircuitBatch]:
        """Expand only the pipeline's spec stage.

        Reuses the spec output of a forward pass already cached under the
        current key (e.g. the cost evaluation that precedes the metric within
        one optimizer step), so the metric measures on the cost's sampled
        batch. With no cached trace it expands directly; deterministic
        per-evaluation seeding means that recompute reproduces the same batch.
        """
        stage = self._stages[0]
        cached = self._forward_cache.get(
            self._build_forward_cache_key(initial_spec, env)
        )
        if cached is not None:
            return StageOutput(cached.initial_batch, cached.stage_tokens[0])
        _report_pipeline_stage(env, stage.name)
        return stage.expand(initial_spec, env)

    def _resolve_expand_fns(
        self, *, dry: bool
    ) -> list[Callable[[Any, PipelineEnv], StageOutput[Any]]]:
        """Each stage's expand for one forward pass: ``dry_expand`` in a dry run
        unless a later stage would mutate its placeholders."""
        if not dry:
            return [stage.expand for stage in self._stages]

        fns: list[Callable[[Any, PipelineEnv], StageOutput[Any]]] = []
        for idx, stage in enumerate(self._stages):
            if not _has_custom_dry_expand(stage):
                fns.append(stage.expand)
                continue

            unsafe = _unsafe_downstream_dag_consumers(self._stages, idx)
            if unsafe:
                _warn_dry_fallback(stage, unsafe)
                fns.append(stage.expand)
            else:
                fns.append(stage.dry_expand)
        return fns

    def _reduce(
        self,
        raw_results: ChildResults,
        env: PipelineEnv,
        plan: PipelineTrace,
    ) -> ChildResults:
        """``raw_results`` reduced by the compiled chain, or by each stage's own
        ``reduce`` for histograms and values that are not numbers.

        With ``env.collect_variance``, ``env.artifacts["cost_variance"]`` then
        holds each result's shot-noise variance, propagated from what the
        measurement stage leaves, or ``nan`` with a warning naming why not.
        """
        expvals = bool(raw_results) and (
            _read_result_format(plan) is ResultFormat.EXPVALS
        )
        chain, values = None, []
        if expvals:
            try:
                chain, values = self._prepare_chain(raw_results, env, plan)
            except UnflattenableError:
                pass
        reduced = (
            self._reduce_python(raw_results, env, plan)
            if chain is None
            else chain.read(values[-1])
        )
        if expvals and env.collect_variance:
            _record_variance(chain, values, reduced, env)
        return reduced

    def _prepare_chain(
        self,
        raw_results: ChildResults,
        env: PipelineEnv,
        plan: PipelineTrace,
        *,
        apply: bool = True,
    ) -> tuple[CompiledChain, list[npt.NDArray[np.float64]]]:
        """The cached chain for ``raw_results``' structure, and its levels' values."""
        return prepare_chain(
            self._chain_cache,
            self._stages,
            plan.stage_tokens,
            ResultTable(raw_results),
            env,
            apply=apply,
        )

    def _prepare_placeholder_chain(
        self, plan: PipelineTrace, env: PipelineEnv, stride: int = 1
    ) -> CompiledChain | None:
        """The chain for ``plan``'s results before any run, ``None`` if it needs
        their values."""
        try:
            chain, _ = self._prepare_chain(
                self._build_placeholder_rows(plan, env, stride), env, plan, apply=False
            )
            return chain
        except (UnflattenableError, _NeedsValues):
            return None

    def _reduce_python(
        self,
        raw_results: ChildResults,
        env: PipelineEnv,
        plan: PipelineTrace,
    ) -> ChildResults:
        """``raw_results`` reduced by calling each stage's ``reduce`` per group."""
        table = ResultTable(raw_results)
        for idx, foreign_axes in list_reduction_levels(self._stages):
            table.reduce_stage(
                env,
                self._stages[idx],
                plan.stage_tokens[idx],
                foreign_axes,
            )
        return table.to_results()
