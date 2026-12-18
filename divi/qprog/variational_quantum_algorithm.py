# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import copy
import hashlib
import logging
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar, Literal, Self, TypeAlias
from warnings import warn

import numpy as np
import numpy.typing as npt
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import OptimizeResult

from divi._warnings import find_outside_divi_stacklevel
from divi.backends import CircuitRunner
from divi.circuits import MetaCircuit
from divi.exceptions import ExecutionCancelledError
from divi.hamiltonians._term_ops import ObservableLike, to_spo
from divi.pipeline import (
    CircuitPreprocessor,
    GroupingStrategy,
    PipelineCadence,
    PipelineEnv,
    ShotDistStrategy,
)
from divi.pipeline import cost_preprocessor as _default_cost_preprocessor
from divi.pipeline.abc import PipelineResult
from divi.qprog._early_stopping import (
    BUDGET_REASONS,
    CONVERGENCE_REASONS,
    EarlyStopping,
    RunBudget,
    StopReason,
    validate_run_budget,
)
from divi.qprog._parameter_space import ParameterSpace
from divi.qprog._program_checkpoint import (
    SubclassState,
    VQACheckpoint,
    VQAIterationCheckpoint,
)
from divi.qprog.checkpointing import CheckpointConfig, list_checkpoints
from divi.qprog.checkpointing.names import (
    PROGRAM_COMPLETION_FILE,
    PROGRAM_STATE_FILE,
    get_checkpoint_subdir_path,
)
from divi.qprog.checkpointing.read import _locate_checkpoint, load_checkpoint_model
from divi.qprog.checkpointing.write import (
    atomic_write,
    cleanup_old_checkpoints,
    write_program_completion,
)
from divi.qprog.mixins import ObservableMeasuringMixin, SolutionSamplingMixin
from divi.qprog.optimizers import (
    CheckpointableOptimizer,
    Optimizer,
    argmin_finite,
)
from divi.qprog.optimizers._base import _CHECKPOINTABLE_OPTIMIZERS
from divi.qprog.quantum_program import QuantumProgram
from divi.reporting._events import AdvanceEvent, ShowEvent, discard_progress_event
from divi.reporting._session import get_current_run_scope, run_in_scope
from divi.viz import ProgramViz

logger = logging.getLogger(__name__)

_RUN_INSTRUCTION = "Call run() to execute the optimisation."

ParamHistoryMode: TypeAlias = Literal["all_evaluated", "best_per_iteration"]


def _warn_non_finite_iterations(
    source: str, indices: Sequence[int], fallback: str
) -> None:
    """Warn that the iterations at ``indices`` of ``losses_history`` had no finite loss."""
    shown = ", ".join(map(str, indices[:10])) + (", ..." if len(indices) > 10 else "")
    warn(
        f"{source}: {len(indices)} iteration(s) had no finite loss "
        f"(losses_history indices {shown}); {fallback}. "
        "losses_history holds the raw values.",
        UserWarning,
        stacklevel=find_outside_divi_stacklevel(),
    )


class VariationalQuantumAlgorithm(ObservableMeasuringMixin, QuantumProgram):
    """Base class for variational quantum algorithms.

    This class provides the foundation for implementing variational quantum
    algorithms in Divi. It handles circuit execution, parameter optimisation,
    and result management for algorithms that optimise parameterised quantum
    circuits to minimise cost functions.

    Variational algorithms work by:
    1. Generating parameterised quantum circuits
    2. Executing circuits on quantum hardware/simulators
    3. Computing expectation values of cost Hamiltonians
    4. Using classical optimizers to update parameters
    5. Iterating until convergence

    Attributes:
        optimizer: The classical optimizer.
        optimize_result: Raw optimizer result, ``None`` before :meth:`run`.
        current_iteration: Optimisation iterations completed so far.
        max_iterations: Total iteration budget.
        n_layers: Number of ansatz layers.

    Read the outcome through the :attr:`losses_history`, :meth:`param_history`,
    :attr:`best_params`, :attr:`best_loss`, :attr:`final_params` and
    :attr:`stop_reason` properties.
    """

    # Subclass-populated declarations.
    #
    # ``_supports_fixed_param_scans`` defaults to True; override to False for
    # VQAs whose parameter space varies during optimisation (e.g. depth
    # schedules) so ``divi.viz`` fixed-parameter scans reject them. The rest
    # have no default — each concrete VQA must assign them during ``__init__``
    # (or override as a property) or the corresponding methods will raise
    # AttributeError. ``_progress_label`` names :meth:`run` in progress output.
    _supports_fixed_param_scans: ClassVar[bool] = True
    _progress_label: ClassVar[str] = "Optimising"
    current_iteration: int
    max_iterations: int
    n_layers: int

    _grouping_strategy: GroupingStrategy
    _shot_distribution: ShotDistStrategy | None
    _best_params: npt.NDArray[np.float64]
    _final_params: npt.NDArray[np.float64]
    _cost_circuit: MetaCircuit | None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        base = VariationalQuantumAlgorithm

        def overrides(name: str) -> bool:
            return getattr(cls, name) is not getattr(base, name)

        if overrides("_evaluate_cost_param_sets") and not overrides("_score_losses"):
            raise TypeError(
                f"{cls.__name__} overrides _evaluate_cost_param_sets, so it must "
                "also override _score_losses with its loss's value and slopes."
            )
        if overrides("_score_losses") and not overrides("_compute_loss_curvature"):
            raise TypeError(
                f"{cls.__name__} overrides _score_losses, so it must also override "
                "_compute_loss_curvature with the loss's curvature (zeros for a "
                "loss linear in the cost values)."
            )

    def _make_checkpoint(self, checkpoint_dir: Path) -> VQACheckpoint:
        return VQACheckpoint.from_program(self)

    def _restore_checkpoint(self, checkpoint_json: str, checkpoint_dir: Path) -> None:
        self._apply_checkpoint_state(VQACheckpoint.model_validate_json(checkpoint_json))

    def __init__(
        self,
        backend: CircuitRunner,
        optimizer: Optimizer | None = None,
        seed: int | None = None,
        early_stopping: EarlyStopping | None = None,
        **kwargs,
    ):
        """Initialise the VariationalQuantumAlgorithm.

        This constructor is specifically designed for hybrid quantum-classical
        variational algorithms. The instance variables `n_layers` and
        `n_params_per_layer` must be set by subclasses, where:
        - `n_layers` is the number of layers in the quantum circuit.
        - `n_params_per_layer` is the number of parameters per layer.

        For exotic variational algorithms where these variables may not be applicable,
        a subclass must override how the starting parameters of a fresh
        optimisation run are generated.

        Args:
            backend (CircuitRunner): Quantum circuit execution backend.
            optimizer (Optimizer): The optimizer to use for parameter optimisation.
                Required — passing ``None`` (or omitting it) raises ``ValueError``.
            seed (int | None): Random seed for parameter initialisation. Defaults to None.
            early_stopping (EarlyStopping | None): Early stopping controller. When
                provided, the optimisation loop will be halted if any of the
                configured criteria are met (e.g. patience exceeded, gradient
                below threshold, cost variance settled). Defaults to None.

        Keyword Args:
            grouping_strategy (str): Strategy for partitioning Hamiltonian terms
                into compatible measurement groups; one circuit is executed per
                group. Options: ``"qwc"`` (qubit-wise-commuting — most
                compact), ``"wires"`` (group by support wires), or ``None``
                (one circuit per term). Defaults to ``"qwc"``.
            shot_distribution (str or callable, optional): Focus the backend's
                shot budget on the Hamiltonian terms that matter most.
                Without this option, every measurement group is sampled with
                the backend's full shot count, even tiny terms with little
                impact on the final energy. With ``shot_distribution`` set,
                the same total budget is split across groups according to
                their importance — reducing variance without spending more
                shots.

                Available strategies:

                - ``"uniform"`` — equal split across groups.
                - ``"weighted"`` — proportional to per-group coefficient L1
                  norm; dominant Hamiltonian terms get more shots.
                - ``"weighted_random"`` — multinomial sample of the same
                  probabilities; may drop more low-weight groups than the
                  deterministic ``"weighted"`` for the same budget.
                - A callable ``(group_l1_norms, total_shots) -> per_group_shots``
                  for fully custom allocation.

                Example::

                    vqe = MyVQA(
                        backend=MaestroSimulator(shots=1000),
                        shot_distribution="weighted",
                    )
                    vqe.run()

                Only takes effect when sampling is actually used: a backend
                that computes expectation values analytically ignores shots,
                so the allocation does not apply there. Defaults to ``None``
                (every group receives the full shot budget).
            precision (int): Forwarded to
                :class:`~divi.qprog.QuantumProgram` — QASM precision of
                numeric parameter values. Higher values
                produce longer QASM strings (more data sent to cloud
                backends); lower values trade resolution for compactness.
                Defaults to :data:`~divi.circuits.DEFAULT_PRECISION`.
            measure_all_qubits (bool): When ``False``, measure only the qubits
                each measurement group acts on non-trivially, which leaves the
                result unchanged. ``True`` measures every qubit. Affects only
                expectation-value estimation on sampling backends. Defaults to
                ``False``.
            qem_protocol: Error-mitigation protocol applied
                to this program's pipelines; see
                :class:`~divi.circuits.qem.QEMProtocol`. ``None`` applies no
                mitigation. Defaults to ``None``.

        Note:
            Subclasses whose measured bitstrings encode a solution also accept
            ``decode_solution_fn`` via
            :class:`~divi.qprog.mixins.SolutionSamplingMixin`.
        """

        super().__init__(
            backend=backend,
            seed=seed,
            **kwargs,
        )

        # --- Optimisation Results & History ---
        self._losses_history = []
        self._param_history: list[npt.NDArray[np.float64]] = []
        self._best_params = np.array([], dtype=np.float64)
        self._final_params = np.array([], dtype=np.float64)
        self._best_loss = float("inf")
        self.optimize_result: OptimizeResult | None = None
        """Raw result object returned by the underlying optimizer, or ``None``
        before :meth:`run` is called.

        Always populated after :meth:`run` completes. ``x`` is the best
        parameter set, ``fun`` its loss; ``nfev`` and ``njev`` count the run's
        evaluations and ``gradient_method`` names its gradients'. ``success`` is
        ``True`` only when a convergence test passed: the optimizer's own, or
        early stopping on the gradient criterion. Spending the iterations or a
        :class:`~divi.qprog.RunBudget`, any other early stop and cancellation
        give ``False``; the ``message`` field
        says how the run ended. It carries no ``nit``: ``current_iteration``
        counts the program's iterations.

        See :class:`scipy.optimize.OptimizeResult` for the full specification.
        """
        # --- Random Number Generation ---
        # The optimizer draws perturbations from an independent stream, spawned
        # from the same seed lineage, so env/metric/QDrift draws on self._rng can
        # never shift optimizer randomness (and vice versa). Reproducible under a
        # fixed seed; a stochastic optimizer's stream differs once from when it
        # shared self._rng.
        self._optimizer_rng = self._rng.spawn(1)[0]

        # --- Optimizer Configuration ---
        if optimizer is None:
            raise ValueError(
                "A VariationalQuantumAlgorithm requires an explicit optimizer; "
                "pass one (e.g. optimizer=MonteCarloOptimizer())."
            )
        self.optimizer = optimizer

        # --- Early Stopping ---
        self._early_stopping = early_stopping
        self._stop_reason: StopReason | None = None
        self._budget_check: Callable[[], StopReason | None] | None = None

        # --- Circuit Factory & Templates ---
        self._cost_circuit = None

    def _has_run_optimization(self) -> bool:
        """Check if optimisation has been run at least once, even one that
        stopped before completing an iteration.

        Returns:
            bool: True if optimisation has been run, False otherwise.
        """
        return self.optimize_result is not None or len(self._losses_history) > 0

    def has_results(self) -> bool:
        """Return True once the program has been trained or sampled."""
        return self._has_run_optimization() or super().has_results()

    @property
    def stop_reason(self) -> StopReason | None:
        """Reason training ended, or ``None``.

        Returns:
            StopReason | None: The :class:`~divi.qprog.StopReason` from early
                stopping, from a :class:`~divi.qprog.RunBudget`, or from the
                optimizer (an exhausted shot budget, no finite cost) or, for a
                program that grows its ansatz such as
                :class:`~divi.qprog.algorithms.AdaptVQE`, the rule that ended the
                growth. A set reason means training is finished. ``None`` when
                the optimizer reported no reason (it spent its iterations, or a
                SciPy method met its own tolerance, which ``optimize_result``
                records), or when nothing has run yet.
        """
        return self._stop_reason

    @property
    def losses_history(self) -> list[dict]:
        """Get a copy of the optimisation loss history.

        Each entry is a dictionary mapping parameter indices to loss values.

        Returns:
            list[dict]: Copy of the loss history. Modifications to this list
                will not affect the internal state.
        """
        if not self._has_run_optimization():
            warn(
                "losses_history is empty. Optimisation has not been run yet. "
                f"{_RUN_INSTRUCTION}",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
        return self._losses_history.copy()

    def param_history(
        self,
        mode: ParamHistoryMode = "all_evaluated",
    ) -> list[npt.NDArray[np.float64]]:
        """Parameter vectors recorded at each optimisation callback.

        Args:
            mode: Which rows to return for each iteration:

                * ``"all_evaluated"`` — full batch from the callback, shape
                  ``(n_param_sets, n_params)`` per iteration (mirrors
                  :attr:`losses_history` population layout).
                * ``"best_per_iteration"`` — single best member by loss for
                  that iteration, shape ``(1, n_params)`` per iteration. An
                  iteration with no finite loss returns its first row and
                  emits a :class:`UserWarning`.

        Returns:
            list[npt.NDArray[np.float64]]: One array per completed callback.
            Use ``numpy.vstack(...)`` for a 2D sample matrix (e.g. PCA).
        """
        if not self._has_run_optimization():
            warn(
                "Parameter history is unavailable because optimisation has not "
                f"been run yet. {_RUN_INSTRUCTION}",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
            return []

        if mode == "all_evaluated":
            return [row.copy() for row in self._param_history]

        best_blocks: list[npt.NDArray[np.float64]] = []
        non_finite: list[int] = []
        for i, (loss_dict, block) in enumerate(
            zip(self._losses_history, self._param_history, strict=True)
        ):
            arr = np.atleast_2d(np.asarray(block, dtype=np.float64))
            best_idx = argmin_finite([loss_dict[str(j)] for j in range(arr.shape[0])])
            if best_idx is None:
                non_finite.append(i)
                best_idx = 0
            best_blocks.append(arr[best_idx : best_idx + 1].copy())
        if non_finite:
            _warn_non_finite_iterations(
                "param_history(mode='best_per_iteration')",
                non_finite,
                "their first evaluated parameter set is returned",
            )
        return best_blocks

    @property
    def min_losses_per_iteration(self) -> list[float]:
        """Get the minimum loss value for each iteration.

        Returns a list where each element is the minimum (best) finite loss
        value across all parameter sets for that iteration. An iteration with no
        finite loss reports ``inf`` and emits a :class:`UserWarning`.

        Returns:
            list[float]: List of minimum loss values, one per iteration.
        """
        if not self._has_run_optimization():
            warn(
                "min_losses_per_iteration is empty. Optimisation has not been run yet. "
                f"{_RUN_INSTRUCTION}",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
        mins: list[float] = []
        non_finite: list[int] = []
        for i, loss_dict in enumerate(self._losses_history):
            values = list(loss_dict.values())
            best_idx = argmin_finite(values)
            if best_idx is None:
                non_finite.append(i)
                mins.append(float("inf"))
            else:
                mins.append(float(values[best_idx]))
        if non_finite:
            _warn_non_finite_iterations(
                "min_losses_per_iteration", non_finite, "their entry is inf"
            )
        return mins

    def _params_copy(
        self, name: str, params: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        if len(params) == 0 or not self._has_run_optimization():
            warn(
                f"{name} is not available. Optimisation has not been run yet. "
                f"{_RUN_INSTRUCTION}",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
        return params.copy()

    @property
    def final_params(self) -> npt.NDArray[np.float64]:
        """Get a copy of the parameters where the optimiser stopped.

        After a normal finish, the point the optimiser reports as its result:
        the best point seen for
        :class:`~divi.qprog.optimizers.MonteCarloOptimizer` and
        :class:`~divi.qprog.optimizers.PymooOptimizer`, the last iterate for
        :class:`~divi.qprog.optimizers.RosalinOptimizer`. After early stopping
        or cancellation, the best member of the last completed iterate. They can
        differ from :attr:`best_params`, e.g. after early stopping or
        cancellation. :class:`~divi.qprog.algorithms.IterativeQAOA` sets them to
        the best depth's ``best_params``.

        Returns:
            npt.NDArray[np.float64]: Copy of the final parameters. Modifications to this array
                will not affect the internal state.
        """
        return self._params_copy("final_params", self._final_params)

    @property
    def best_params(self) -> npt.NDArray[np.float64]:
        """Get a copy of the parameters that achieved the best (lowest) loss.

        Returns:
            npt.NDArray[np.float64]: Copy of the best parameters. Modifications to this array
                will not affect the internal state.
        """
        return self._params_copy("best_params", self._best_params)

    @property
    def best_loss(self) -> float:
        """Get the best loss achieved so far.

        A run that recorded no finite loss reports that value (``inf`` when no
        loss was recorded at all) and emits a :class:`UserWarning`.

        Returns:
            float: The best loss achieved so far.
        """
        if not self._has_run_optimization():
            warn(
                "best_loss has not been computed yet. Optimisation has not been run. "
                f"{_RUN_INSTRUCTION}",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
        elif not np.isfinite(self._best_loss):
            warn(
                f"best_loss is {self._best_loss}: no finite loss was recorded. "
                "losses_history holds the raw values.",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
        return self._best_loss

    @property
    def viz(self):
        """Access visualisation helpers for this variational program.

        The returned object exposes a thin convenience wrapper over the
        standalone :mod:`divi.viz` API, so scans can be written either as
        ``divi.viz.scan_1d(program, ...)`` or ``program.viz.scan_1d(...)``.

        Returns:
            ProgramViz: Convenience wrapper bound to this program instance.
        """
        return ProgramViz(self)

    # --- Serialization Adapters (For Pydantic) ---
    @property
    def _serialized_rng_state(self) -> Mapping[str, Any]:
        return self._rng.bit_generator.state

    @property
    def _serialized_ansatz_type(self) -> str | None:
        """The ansatz class and options, for programs built from an ansatz."""
        return None

    @property
    def _serialized_cost_hamiltonian_fingerprint(self) -> str:
        hamiltonian = self.cost_hamiltonian.simplify()
        terms = sorted(
            zip(
                hamiltonian.paulis.to_labels(),
                np.round(hamiltonian.coeffs, 6).tolist(),
            ),
            key=lambda term: term[0],
        )
        return hashlib.sha256(repr(terms).encode()).hexdigest()

    def _require_checkpointable_optimizer(self) -> CheckpointableOptimizer:
        """Return the optimizer, raising ``ValueError`` if it cannot checkpoint."""
        if not isinstance(self.optimizer, CheckpointableOptimizer):
            raise ValueError(
                f"{type(self.optimizer).__name__} does not support checkpointing; "
                "use a CheckpointableOptimizer or drop the checkpoint directory."
            )
        return self.optimizer

    def _update_checkpoint_config(
        self, checkpoint_config: CheckpointConfig | None
    ) -> CheckpointConfig:
        """Store and return ``run()``'s checkpoint configuration; ``None`` keeps
        the stored one, and one without a directory keeps the stored directory.

        Raises:
            ValueError: If it has a directory and the optimizer cannot
                checkpoint.
        """
        stored_dir = (
            self._checkpoint_config.checkpoint_dir
            if self._checkpoint_config is not None
            else None
        )
        if checkpoint_config is None:
            resolved = self._checkpoint_config or CheckpointConfig()
        elif checkpoint_config.checkpoint_dir is None and stored_dir is not None:
            resolved = replace(checkpoint_config, checkpoint_dir=stored_dir)
        else:
            resolved = checkpoint_config
        if resolved.checkpoint_dir is not None:
            self._require_checkpointable_optimizer()
        elif checkpoint_config is not None and (
            checkpoint_config.checkpoint_interval != 1
            or checkpoint_config.keep_last_n is not None
        ):
            warn(
                "checkpoint_config sets checkpoint_interval or keep_last_n without "
                "a checkpoint_dir, so nothing is checkpointed.",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
        if checkpoint_config is not None:
            self._checkpoint_config = resolved
        return resolved

    @property
    def _serialized_optimizer_type(self) -> str:
        return type(self._require_checkpointable_optimizer()).__name__

    @property
    def _serialized_subclass_state(self) -> SubclassState:
        return SubclassState(data=self._save_subclass_state())

    @property
    def _serialized_stop_reason(self) -> str | None:
        return self._stop_reason.value if self._stop_reason is not None else None

    @property
    def cost_circuit(self) -> MetaCircuit:
        """The cost MetaCircuit for this program (lazily built, cached).

        Note: Built on first access. Under a ProgramEnsemble that is the worker
        thread running this program.
        """
        if self._cost_circuit is None:
            self._cost_circuit = self._create_cost_circuit()
        return self._cost_circuit

    @property
    def cost_hamiltonian(self) -> SparsePauliOp:
        """The cost Hamiltonian, validated, coerced to ``SparsePauliOp`` and
        simplified on assignment."""
        return self._cost_hamiltonian

    @cost_hamiltonian.setter
    def cost_hamiltonian(self, hamiltonian: ObservableLike) -> None:
        self._cost_hamiltonian = self._check_width(
            "cost_hamiltonian", to_spo(hamiltonian).simplify(atol=0)
        )
        self._drop_built_circuits()

    def _check_width(self, name: str, hamiltonian: SparsePauliOp) -> SparsePauliOp:
        """Return ``hamiltonian`` once it is known to span the program's qubits."""
        if hamiltonian.num_qubits != self.n_qubits:
            raise ValueError(
                f"{name}.num_qubits is {hamiltonian.num_qubits} but the program "
                f"has {self.n_qubits} qubits; they must match."
            )
        return hamiltonian

    def _drop_built_circuits(self) -> None:
        """Forget the pipelines, cost circuit, parameter space and shift rule
        built from the old ansatz."""
        self._preprocessor_pipeline_cache.clear()
        self._cost_circuit = None
        self.__dict__.pop("parameter_space", None)
        self.__dict__.pop("_grad_shift_rule", None)

    @abstractmethod
    def _create_cost_circuit(self) -> MetaCircuit:
        pass

    @property
    @abstractmethod
    def n_params_per_layer(self) -> int:
        """Number of trainable parameters per ansatz layer.

        Used by the base class to compute the total parameter count as
        ``n_layers * n_params_per_layer``.
        """

    @property
    def n_params(self) -> int:
        """Total trainable parameters, ``n_layers * n_params_per_layer``."""
        return self.n_layers * self.n_params_per_layer

    def _save_subclass_state(self) -> dict[str, Any]:
        """Hook method for subclasses to save additional state.

        Override to return a dictionary of state variables that should be
        included in the checkpoint. Default returns an empty dict.

        Returns:
            dict[str, Any]: Dictionary of subclass-specific state.
        """
        return {}

    def _load_subclass_state(self, state: Mapping[str, Any]) -> None:
        """Hook method for subclasses to load additional state.

        Override to restore state variables from the checkpoint dictionary.
        Default is a no-op.

        Args:
            state (dict[str, Any]): Dictionary of subclass-specific state.
        """

    def _reset_optimization_state(self) -> None:
        """Reset optimisation tracking state for a fresh run."""
        self._losses_history = []
        self._param_history = []
        self._best_params = np.array([], dtype=np.float64)
        self._final_params = np.array([], dtype=np.float64)
        self._best_loss = float("inf")
        self.current_iteration = 0
        self.optimize_result = None
        self._stop_reason = None
        self.optimizer.reset()

    def save_state(self, checkpoint_config: CheckpointConfig) -> Path:
        """Save the program state to a checkpoint directory.

        Records the configuration's ``checkpoint_interval`` and
        ``keep_last_n``, and prunes older checkpoints when ``keep_last_n`` is
        set.

        Args:
            checkpoint_config: Configuration whose ``checkpoint_dir`` receives
                the iteration's checkpoint subdirectory.

        Returns:
            Path of the written checkpoint subdirectory.

        Raises:
            RuntimeError: If optimisation has not been run.
            ValueError: If ``checkpoint_config.checkpoint_dir`` is ``None``, or
                the optimizer cannot checkpoint.
        """
        if self.current_iteration == 0 and len(self._losses_history) == 0:
            raise RuntimeError("Cannot save checkpoint: optimisation has not been run.")

        if checkpoint_config.checkpoint_dir is None:
            raise ValueError(
                "checkpoint_config.checkpoint_dir must be a non-None Path."
            )

        main_dir = checkpoint_config.checkpoint_dir
        checkpoint_path = get_checkpoint_subdir_path(main_dir, self.current_iteration)
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        # 1. Save optimizer
        self._require_checkpointable_optimizer().save_state(checkpoint_path)

        # 2. Save Program State (Pydantic pulls data via validation_aliases)
        state = VQAIterationCheckpoint.from_program(self).model_copy(
            update={
                "checkpoint_interval": checkpoint_config.checkpoint_interval,
                "keep_last_n": checkpoint_config.keep_last_n,
            }
        )

        state_file = checkpoint_path / PROGRAM_STATE_FILE
        atomic_write(state_file, state.model_dump_json())
        if checkpoint_config.keep_last_n is not None:
            try:
                cleanup_old_checkpoints(main_dir, checkpoint_config.keep_last_n)
            except OSError as e:
                logger.warning("Could not prune old checkpoints in %s: %s", main_dir, e)
        # A newer iteration supersedes the finished run's results.
        (main_dir / PROGRAM_COMPLETION_FILE).unlink(missing_ok=True)

        return checkpoint_path

    @classmethod
    def _resolve_checkpoint_path(
        cls,
        checkpoint_dir: Path | str,
        subdirectory: str | None = None,
    ) -> Path:
        """Resolve a program checkpoint, allowing subclasses to add nesting."""
        return _locate_checkpoint(checkpoint_dir, subdirectory)

    @classmethod
    def _load_checkpoint_state(
        cls,
        checkpoint_dir: Path | str,
        subdirectory: str | None = None,
    ) -> tuple[Path, VQAIterationCheckpoint]:
        """Read and validate the program portion of a checkpoint."""
        checkpoint_path = cls._resolve_checkpoint_path(checkpoint_dir, subdirectory)
        state = load_checkpoint_model(
            checkpoint_path / PROGRAM_STATE_FILE, VQAIterationCheckpoint
        )
        if state.program_type != cls.__name__:
            raise ValueError(
                f"Checkpoint contains {state.program_type}, not {cls.__name__}."
            )
        return checkpoint_path, state

    @staticmethod
    def _load_checkpoint_optimizer(
        checkpoint_path: Path, state: VQAIterationCheckpoint
    ) -> CheckpointableOptimizer:
        """Reconstruct the optimizer recorded in a program checkpoint."""
        optimizer_class = _CHECKPOINTABLE_OPTIMIZERS.get(state.optimizer_type)
        if optimizer_class is None:
            supported = ", ".join(sorted(_CHECKPOINTABLE_OPTIMIZERS))
            raise ValueError(
                f"Unsupported optimizer type: {state.optimizer_type}. "
                f"Checkpoints can be loaded for: {supported}."
            )
        return optimizer_class.load_state(checkpoint_path)

    def _continue_in(
        self,
        checkpoint_dir: Path | str,
        subdirectory: str | None,
        state: VQAIterationCheckpoint,
    ) -> None:
        """Keep checkpointing into ``checkpoint_dir`` with the checkpoint's
        interval and ``keep_last_n`` and, when the latest
        checkpoint was restored, apply the completion file over it.

        The completion file holds the program as ``run()`` left it, including
        what :meth:`_finalize` computed. After a :class:`~divi.qprog.RunBudget`
        stop the iteration checkpoint applies again, so training resumes from
        it. A named ``subdirectory`` is an earlier state, so the completion
        does not apply.
        """
        checkpoint_dir = Path(checkpoint_dir)
        self._checkpoint_config = CheckpointConfig(
            checkpoint_dir=checkpoint_dir,
            checkpoint_interval=state.checkpoint_interval,
            keep_last_n=state.keep_last_n,
        )
        if (
            subdirectory is None
            and (checkpoint_dir / PROGRAM_COMPLETION_FILE).is_file()
        ):
            self._restore_completion(checkpoint_dir)
            if self._stop_reason in BUDGET_REASONS:
                self._apply_checkpoint_state(state)

    def _restore_loaded_checkpoint(
        self, checkpoint_path: Path, state: VQAIterationCheckpoint
    ) -> None:
        """Apply an already loaded checkpoint to this program."""
        optimizer = self._load_checkpoint_optimizer(checkpoint_path, state)
        self._apply_checkpoint_state(state, optimizer=optimizer)

    def _apply_checkpoint_state(
        self,
        state: VQACheckpoint,
        *,
        optimizer: Optimizer | None = None,
    ) -> None:
        """Apply validated state atomically to this program instance."""
        attributes = {
            name: (
                value.copy()
                if isinstance(value, (dict, list, set, np.ndarray))
                else value
            )
            for name, value in self.__dict__.items()
        }
        rng_state = copy.deepcopy(self._rng.bit_generator.state)
        try:
            if optimizer is not None:
                self.optimizer = optimizer
            state.restore(self)
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(attributes)
            self._rng.bit_generator.state = rng_state
            raise

    @classmethod
    def load_state(
        cls,
        checkpoint_dir: Path | str,
        backend: CircuitRunner,
        subdirectory: str | None = None,
        **kwargs,
    ) -> Self:
        """Load a program from a checkpoint directory.

        Restores the latest iteration checkpoint (or ``subdirectory``) and, for
        the latest, the ``program_completion.json`` of a finished run on top of
        it. The loaded program keeps checkpointing into ``checkpoint_dir``,
        with the checkpoint's interval and ``keep_last_n``, when ``run()`` or
        ``sample_solution()`` is called without a config.

        Args:
            checkpoint_dir: The directory the run checkpointed into.
            backend: Backend for the loaded program.
            subdirectory: A specific iteration checkpoint (e.g.
                ``"checkpoint_002"``) to load instead of the latest; the
                completion file is not applied. ``run()`` then refuses to
                continue while later checkpoints of the original run remain
                in ``checkpoint_dir``.
            **kwargs: The remaining constructor arguments of the checkpointed
                run (problem, ansatz, ``n_layers``, ...). ``optimizer``,
                ``seed`` and ``max_iterations`` come from the checkpoint and
                must not be passed; to extend the budget, set
                ``max_iterations`` on the loaded program.

        Raises:
            TypeError: If ``optimizer``, ``seed`` or ``max_iterations`` is
                passed.
            ValueError: If the constructor arguments describe a different
                cost Hamiltonian, ansatz or parameter count than the
                checkpoint.
        """
        restored = sorted({"optimizer", "seed", "max_iterations"} & kwargs.keys())
        if restored:
            raise TypeError(
                f"load_state() restores {', '.join(restored)} from the checkpoint; "
                "do not pass it."
            )
        checkpoint_path, state = cls._load_checkpoint_state(
            checkpoint_dir, subdirectory
        )
        optimizer = cls._load_checkpoint_optimizer(checkpoint_path, state)
        program = cls(backend=backend, optimizer=optimizer, seed=state.seed, **kwargs)
        state.restore(program)
        program._continue_in(checkpoint_dir, subdirectory, state)
        return program

    def get_expected_param_shape(self) -> tuple[int, int]:
        """
        Get the expected shape for initial parameters.

        Returns:
            tuple[int, int]: Shape (n_param_sets, n_layers * n_params_per_layer) of
                a full set of initial parameters; ``run`` also accepts one 1-D set.
        """
        return (self.optimizer.n_param_sets, self.n_params)

    def _validate_initial_params(self, params: npt.NDArray[np.float64]):
        """
        Validate user-provided initial parameters.

        Args:
            params (npt.NDArray[np.float64]): Parameters to validate.

        Raises:
            ValueError: If parameters have incorrect shape.
        """
        expected_shape = self.get_expected_param_shape()

        if params.shape != expected_shape:
            raise ValueError(
                f"Initial parameters must have shape {expected_shape}, "
                f"got {params.shape}"
            )

    def _initialize_param_sets(self) -> npt.NDArray[np.float64]:
        """Draw fresh parameter sets uniformly across each parameter's search width."""
        return self._rng.uniform(
            0.0,
            self.parameter_space.search_widths,
            (self.optimizer.n_param_sets, self.n_params),
        )

    def _resolve_initial_param_sets(
        self, initial_params: npt.NDArray[np.float64] | None
    ) -> npt.NDArray[np.float64] | None:
        """Resolve the initial parameter sets for a fresh or resumed run; a
        single 1-D set seeds a population around it."""
        if initial_params is not None and self.optimizer.has_resume_state:
            raise ValueError(
                "initial_params cannot be provided when resuming from optimizer state. "
                "Load a fresh program instance or reset the optimizer first."
            )

        if initial_params is not None:
            params = np.asarray(initial_params, dtype=np.float64)
            if params.shape == (self.n_params,):
                return self.parameter_space.build_population(
                    params, self.optimizer.n_param_sets, self._rng
                )
            self._validate_initial_params(params)
            return params.copy()

        if self.optimizer.has_resume_state:
            return None

        return self._initialize_param_sets()

    # ------------------------------------------------------------------ #
    # Pipeline builders
    # ------------------------------------------------------------------ #

    def _build_pipeline_env(self, **overrides) -> PipelineEnv:
        """Construct a PipelineEnv for the provided parameter sets.

        When no ``param_sets`` override is given, defaults to a deterministic
        zeros placeholder of the right shape — building an env must not draw from
        the program RNG (callers that need real initial parameters draw them via
        :meth:`_resolve_initial_param_sets`; spec-stage / dry-run paths never bind
        these values).
        """
        if "param_sets" not in overrides:
            overrides["param_sets"] = np.zeros(
                (self.optimizer.n_param_sets, self.n_params)
            )
        return super()._build_pipeline_env(**overrides)

    @property
    def _binds_parameters(self) -> bool:
        return True

    def _bindable_parameter_count(self) -> int:
        return self.n_params

    def _validate_state(self) -> None:
        """Reject counts a run cannot use."""
        super()._validate_state()
        if self.n_layers < 1:
            raise ValueError(
                f"n_layers must be >= 1, got {self.n_layers}; a circuit with no "
                "ansatz layers has nothing to optimize."
            )
        if self.max_iterations < 1:
            raise ValueError(
                f"max_iterations must be >= 1, got {self.max_iterations}; the "
                "program would never optimise."
            )

    def _dry_run_env(
        self, preprocessor: CircuitPreprocessor, rng: np.random.Generator
    ) -> PipelineEnv:
        """Preview a one-time readout at a single parameter set.

        The optimizer evaluates its recurring pipelines over a whole working set
        (a population, for population optimizers), which is what the default env
        supplies. A ``ONCE`` routine instead runs after optimisation at the
        trained parameters — one set — so binding the working set there would
        report circuits the run never submits.
        """
        # A Hamiltonian-seeded program declares no width on its seed, so fall back
        # to the program's own.
        n_rows = (
            1
            if preprocessor.cadence is PipelineCadence.ONCE
            else self.optimizer.n_param_sets
        )
        n_params = self._routine_parameter_count(preprocessor) or self.n_params
        return self._build_pipeline_env(
            rng=rng,
            progress_emitter=discard_progress_event,
            param_sets=np.zeros((n_rows, n_params)),
        )

    def _preprocessors(self) -> tuple[CircuitPreprocessor, ...]:
        """The cost routine plus whatever the optimizer drives alongside it.

        ``SolutionSamplingMixin`` adds the sample routine cooperatively, and a
        metric optimizer adds the routines it drives, so this is every routine a
        run submits. An optimizer that cannot drive this program raises
        :class:`~divi.pipeline.ContractViolation` from here — the same refusal
        ``run()`` makes, reached without submitting anything.
        """
        self.optimizer.validate_program(self)
        return (
            *super()._preprocessors(),
            self.cost_preprocessor(),
            *self.optimizer.preprocessors(self),
        )

    def cost_preprocessor(self) -> CircuitPreprocessor:
        """The preprocessor driving optimisation: expectation of the cost observable.

        Pass it to :meth:`~divi.qprog.QuantumProgram.evaluate` to measure the
        cost at chosen parameters, e.g.
        ``program.evaluate(params, program.cost_preprocessor())``.
        """
        return _default_cost_preprocessor()

    def _initial_spec(self) -> Any:
        """The cost ansatz seed. QAOA overrides this with its cost Hamiltonian."""
        return self.cost_circuit

    def _post_spec_batch(self):
        """The cohort of seed circuits emitted by the cost pipeline's spec stage.

        Runs the (memoized) cost pipeline's spec stage, reusing its cached
        forward-pass output so a metric estimator measures on the same sampled
        batch the cost evaluation used this iteration (deterministic
        per-evaluation seeding reproduces it on a cache miss).
        """
        pipeline = self._build_preprocessor_pipeline(self.cost_preprocessor())
        return pipeline.run_spec_stage(
            self._initial_spec(), self._build_pipeline_env()
        ).batch

    # ------------------------------------------------------------------ #
    # Execution
    # ------------------------------------------------------------------ #

    def _evaluate_cost_param_sets(
        self,
        param_sets: npt.NDArray[np.float64],
        *,
        shots: int | None = None,
        estimator_samples: int | Sequence[int] | None = None,
        **kwargs,
    ) -> dict[int, float]:
        """Evaluate the cost pipeline for the provided parameter sets.

        ``shots`` overrides the per-evaluation measurement budget without
        mutating the immutable backend (see :attr:`PipelineEnv.effective_shots`).
        ``estimator_samples`` assigns a weighted-random-sampling budget to each
        parameter set and is mutually exclusive with ``shots``.

        Subclasses should prefer overriding the initial-spec hook over
        replacing the full evaluator. One that replaces it must also override
        :meth:`_score_losses` and :meth:`_compute_loss_curvature` with its loss's
        value, slopes and curvature.
        """
        result = self.evaluate(
            np.atleast_2d(param_sets),
            self.cost_preprocessor(),
            shots=shots,
            estimator_samples=estimator_samples,
        )
        return self._score_losses(result)[0]

    def _evaluate_cost_variances(
        self,
        param_sets: npt.NDArray[np.float64],
        *,
        shots: int | None = None,
        estimator_samples: int | Sequence[int] | None = None,
    ) -> tuple[dict[int, float], dict[int, float]]:
        """Each parameter set's loss, as :meth:`_evaluate_cost_param_sets` gives
        it, and the loss's shot-noise variance (see
        :meth:`_compute_loss_variances`)."""
        values, covariances = self.evaluate(
            np.atleast_2d(param_sets),
            self.cost_preprocessor(),
            shots=shots,
            estimator_samples=estimator_samples,
            return_variance=True,
        )
        losses, slopes = self._score_losses(values)
        return losses, self._compute_loss_variances(values, covariances, slopes)

    def _score_losses(
        self, values: Mapping[int, Any]
    ) -> tuple[dict[int, float], npt.NDArray[np.float64]]:
        """Each parameter set's loss from its cost-pipeline ``values``, and the
        loss's slope in each number of its value, one row per set.

        By default the loss is the first observable's expectation value. A program
        whose loss is a non-linear function of the cost values overrides this, and
        :meth:`_compute_loss_curvature` with it.
        """
        width = len(next(iter(values.values()), ()))
        slopes = np.zeros((len(values), width))
        slopes[:, :1] = 1.0
        return {idx: float(value[0]) for idx, value in values.items()}, slopes

    def _compute_loss_curvature(
        self, value: Any, jacobian: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """``J^T (d2L/dv2) J``: the loss's curvature in one parameter set's cost
        ``value``, carried through ``jacobian``, the ``(n_outputs, n_params)``
        derivatives of the value's numbers.

        Zero for a loss linear in the cost values, as by default.
        """
        return np.zeros((jacobian.shape[1], jacobian.shape[1]))

    def _compute_loss_variances(
        self,
        values: Mapping[int, Any],
        covariances: Mapping[int, Any],
        slopes: npt.NDArray[np.float64],
    ) -> dict[int, float]:
        """Each parameter set's loss variance from its cost values' covariance
        ``Σ``: ``sᵀ Σ s`` for the loss's slopes ``s``, less ``½ tr((H Σ)²)`` for
        its curvature ``H`` (see :meth:`_compute_loss_curvature`), at least zero;
        ``nan`` where ``Σ`` is."""
        variances = {}
        for (idx, covariance), slope in zip(covariances.items(), slopes, strict=True):
            covariance = np.atleast_2d(np.asarray(covariance, dtype=np.float64))
            variance = float(slope @ covariance @ slope)
            if not self._has_constant_slopes and np.isfinite(covariance).all():
                eigenvalues, eigenvectors = np.linalg.eigh(covariance)
                root = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))
                curved = self._compute_loss_curvature(values[idx], root)
                variance = max(0.0, variance - 0.5 * float(np.sum(curved * curved.T)))
            variances[idx] = variance
        return variances

    @property
    def _has_constant_slopes(self) -> bool:
        """Whether the loss's slopes are the same at every parameter set."""
        return type(self)._score_losses is VariationalQuantumAlgorithm._score_losses

    @cached_property
    def parameter_space(self) -> ParameterSpace:
        """The frequencies of this program's trainable parameters, derived from
        :attr:`cost_circuit`'s gates unless declared.

        Raises:
            ValueError: If the description does not cover every parameter.
        """
        space = self._build_parameter_space()
        if len(space.frequencies) != self.n_params:
            raise ValueError(
                f"{type(self).__name__} describes {len(space.frequencies)} "
                f"parameters but has {self.n_params}."
            )
        return space

    def _build_parameter_space(self) -> ParameterSpace:
        """The frequencies derived from the cost circuit's gates."""
        return ParameterSpace(self.cost_circuit.parameter_frequencies)

    def _loss_gradients_by_observable(
        self, param_sets: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """``dL/d<O_j>`` for each cost-circuit observable ``O_j``, one row per
        parameter set.

        The loss is a function of the expectation values :meth:`cost_preprocessor`
        measures, and every gradient is these slopes times their Jacobian. By
        default the loss is the first observable's expectation value, so every
        row is ``[1, 0, ...]``; a program that overrides :meth:`_score_losses`
        has them scored from a cost evaluation.
        """
        if not self._has_constant_slopes:
            values = self.evaluate(np.atleast_2d(param_sets), self.cost_preprocessor())
            return self._score_losses(values)[1]
        slopes = np.zeros(
            (len(param_sets), len(self.cost_circuit.observable or ())),
            dtype=np.float64,
        )
        slopes[:, :1] = 1.0
        return slopes

    @cached_property
    def _grad_shift_rule(
        self,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """The ``(shifts, weights)`` this program differentiates with.

        Raises:
            ~divi.pipeline.ContractViolation: If a parameter's frequencies are
                unknown.
        """
        return self.parameter_space.compute_shift_rule()

    def _build_loss_seeds(
        self, param_sets: npt.NDArray[np.float64]
    ) -> npt.ArrayLike | Callable[[PipelineResult], npt.ArrayLike]:
        """The seeds of the loss's derivative at ``param_sets``: its slopes in the
        cost values, known beforehand when they are constant and otherwise a
        function of the pipeline's result."""
        if self._has_constant_slopes:
            return self._loss_gradients_by_observable(param_sets)
        return lambda result: self._score_losses(result.group_by_param_set())[1]

    def _evaluate_losses_and_gradients(
        self, param_sets: npt.ArrayLike, *, shots: int | None = None
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """The loss and its gradient at each parameter set, from one run of the
        cost pipeline.

        The loss's slopes in the cost pipeline's outputs seed the pipeline's
        derivative: one adjoint job when the backend offers it, the
        parameter-shift rule otherwise. ``shots`` overrides the per-evaluation
        measurement budget, as for :meth:`_evaluate_cost_param_sets`.
        """
        param_sets = np.atleast_2d(np.asarray(param_sets, dtype=np.float64))
        env_overrides = {} if shots is None else {"shots_override": int(shots)}
        result, gradients = self._execute(
            self._build_preprocessor_pipeline(self.cost_preprocessor()).run_gradient,
            self._initial_spec(),
            self._build_loss_seeds(param_sets),
            self.parameter_space.frequencies,
            param_sets=param_sets,
            **env_overrides,
        )
        losses, _ = self._score_losses(result.group_by_param_set())
        return np.array(list(losses.values())), gradients

    def _evaluate_gradients(self, param_sets: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The loss gradient at each parameter set, one row per set."""
        return self._evaluate_losses_and_gradients(param_sets)[1]

    def _evaluate_hessian(
        self, center: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """The loss Hessian at ``center``, by the parameter-shift rule.

        The shift rule applied to the cost values' gradients weighted by the
        loss's slopes, which an adjoint backend gives and otherwise a second
        application of the rule to the values, plus the loss's curvature in the
        cost values carried through their Jacobian.
        """
        center = np.asarray(center, dtype=np.float64)[None]
        result, _, hessians, jacobians = self._execute(
            self._build_preprocessor_pipeline(self.cost_preprocessor()).run_hessian,
            self._initial_spec(),
            self._build_loss_seeds(center),
            self.parameter_space.frequencies,
            param_sets=center,
        )
        return hessians[0] + self._compute_loss_curvature(
            result.group_by_param_set()[0], jacobians[0]
        )

    def _resolve_sample_params(
        self, params: npt.NDArray[np.float64] | None
    ) -> npt.NDArray[np.float64]:
        """Resolve and validate the parameters a final measurement runs at:
        ``None`` falls back to ``_best_params`` (raising if optimisation has not
        run), and explicit params are validated against
        ``n_layers * n_params_per_layer``.
        """
        if params is None:
            if len(self._best_params) == 0:
                raise RuntimeError(
                    "No trained parameters are available. Pass explicit `params` "
                    "or call run() first."
                )
            return self._best_params

        params_arr = np.asarray(params, dtype=np.float64)
        expected = self.n_params
        if params_arr.shape[-1] != expected:
            raise ValueError(
                f"params last-axis size ({params_arr.shape[-1]}) does not "
                f"match n_layers * n_params_per_layer ({expected})."
            )
        return params_arr

    @run_in_scope(
        lambda program: program._progress_label,
        total=lambda program, kwargs: program._count_progress_iterations(kwargs),
    )
    def run(
        self,
        initial_params: npt.NDArray[np.float64] | None = None,
        perform_final_computation: bool = True,
        checkpoint_config: CheckpointConfig | None = None,
        **kwargs,
    ) -> Self:
        """Run the variational quantum algorithm.

        The outputs are stored in the algorithm object and can be accessed via
        properties such as ``total_circuit_count``, ``total_run_time``,
        ``losses_history``, and ``best_params``.

        Args:
            initial_params (npt.NDArray[np.float64] | None): Optional initial parameter
                sets for a fresh optimisation run: shape
                ``(n_param_sets, n_layers * n_params_per_layer)``, or one 1-D set
                that seeds a population of small perturbations around it.
                Cannot be combined with a checkpoint-resumed optimizer state.
            perform_final_computation (bool): Whether to run the final
                computation after optimisation: for solution-sampling programs,
                sampling at ``best_params``. Results computed from the training
                batch alone, such as a QNN's ``fitted_bias``, are derived
                either way. Set this to False in warm-starting or pre-training
                routines. Defaults to True.
            checkpoint_config (CheckpointConfig | None): Checkpoint
                configuration. None reuses the one this program last ran
                with, or was loaded from; without either, nothing is
                checkpointed. One without ``checkpoint_dir`` keeps the
                stored directory.
            **kwargs: ``max_iterations`` (int) replaces the program's total
                iteration budget for this and later runs; a resumed run spends
                only the iterations left. ``budget``
                (:class:`~divi.qprog.RunBudget`) limits what this call spends.
                Subclasses may accept further keywords; any other keyword
                raises :class:`TypeError`.

        Returns:
            VariationalQuantumAlgorithm: Returns ``self`` for method chaining.

        Raises:
            TypeError: If ``run`` receives an unexpected keyword argument, or
                ``budget`` is not a :class:`~divi.qprog.RunBudget`.
            ValueError: If ``initial_params`` has the wrong shape or is given
                while the optimizer holds resume state; if ``checkpoint_config``
                names a directory that already holds checkpoints past the
                program's current iteration, or the optimizer cannot
                checkpoint.
            ExecutionCancelledError: If the run is cancelled.

        Note:
            A program whose training has finished (no iterations left, or a
            :attr:`stop_reason` set, including by ``budget``) warns and returns
            without training or finalising.
            ``optimize_result.device_shots_used``,
            ``circuits_used`` and ``backend_jobs_used`` count the optimisation
            only; the final computation is included in ``total_device_shots``,
            ``total_circuit_count`` and ``total_backend_jobs``.
        """
        max_iterations = kwargs.pop("max_iterations", None)
        budget = validate_run_budget(kwargs.pop("budget", None))
        self._reject_unclaimed_run_kwargs(kwargs)
        checkpoint_config = self._update_checkpoint_config(checkpoint_config)
        if max_iterations is not None:
            self.max_iterations = max_iterations

        if (end := self._training_end) is not None:
            message = (
                f"{type(self).__name__} training has ended ({end}), so run() "
                "neither trains nor finalises."
            )
            if isinstance(self, SolutionSamplingMixin):
                message += " To sample the trained parameters, call sample_solution()."
            warn(message, UserWarning, stacklevel=find_outside_divi_stacklevel())
            return self

        if (reason := self._check_scope_budget()) is not None:
            self._stop_reason = reason
            return self

        self._budget_check = self._start_budget(budget)
        self._train(initial_params, checkpoint_config, max_iterations)
        # An ensemble discards a round its shared budget interrupted.
        scope = get_current_run_scope()
        in_budgeted_ensemble = scope is not None and scope.budget_check is not None
        if self._stop_reason not in BUDGET_REASONS or not in_budgeted_ensemble:
            self._finalize(perform_final_computation)
        write_program_completion(self, checkpoint_config.checkpoint_dir)

        return self

    def _check_scope_budget(self) -> StopReason | None:
        """The exhausted limit of the budget an ensemble shares, if any."""
        scope = get_current_run_scope()
        if scope is None or scope.budget_check is None:
            return None
        return scope.budget_check()

    def _start_budget(
        self, budget: RunBudget | None
    ) -> Callable[[], StopReason | None] | None:
        """Start ``budget`` on this program's device shots and return its check."""
        if budget is None:
            return None
        return budget._track(self.backend, lambda: self._total_device_shots)

    def _check_budgets(self) -> StopReason | None:
        """The exhausted limit of this run's budget or an ensemble's, if any."""
        if self._budget_check is not None:
            if (reason := self._budget_check()) is not None:
                return reason
        return self._check_scope_budget()

    def _train(
        self,
        initial_params: npt.NDArray[np.float64] | None,
        checkpoint_config: CheckpointConfig,
        max_iterations: int | None,
    ) -> None:
        """Train for :meth:`run`, settling ``best_params``; one optimisation by
        default. ``max_iterations`` is the value passed to ``run()``, if any."""
        self._optimize(initial_params, checkpoint_config)

    def _count_progress_iterations(self, kwargs: Mapping[str, Any]) -> int | None:
        """The progress total of a ``run`` call with ``kwargs``: by default the
        iterations it has left."""
        max_iterations = kwargs.get("max_iterations", self.max_iterations)
        return max(0, max_iterations - self.current_iteration)

    @property
    def _training_end(self) -> str | None:
        """Why training has ended, so ``run()`` has nothing left to do, or
        ``None`` while it has not."""
        if self._stop_reason is not None:
            return f"stopped: {self._stop_reason.value}"
        if self.current_iteration >= self.max_iterations:
            return (
                f"ran {self.current_iteration} of max_iterations="
                f"{self.max_iterations} iterations; raise max_iterations to "
                "continue"
            )
        return None

    @property
    def _training_finished(self) -> bool:
        """Whether training has ended; see :attr:`_training_end`."""
        return self._training_end is not None

    @staticmethod
    def _reject_used_checkpoint_dir(
        checkpoint_dir: Path | str | None, iteration: int
    ) -> None:
        """Refuse a directory holding valid checkpoints past ``iteration``:
        another run's, or the later ones of the run this program was loaded from.
        An incomplete checkpoint is ignored; the run rewrites it."""
        if checkpoint_dir is None:
            return
        later = [
            info.iteration
            for info in list_checkpoints(checkpoint_dir)
            if info.is_valid and info.iteration > iteration
        ]
        if later and iteration == 0:
            raise ValueError(
                f"{checkpoint_dir} already holds checkpoints of "
                "another run. Load it with load_state() to continue that run, or "
                "use a fresh directory."
            )
        if later:
            raise ValueError(
                f"{checkpoint_dir} holds checkpoints after iteration {iteration} "
                f"(iterations {later}) from the run this program was loaded "
                "from. Delete them to continue from here, or use another "
                "directory."
            )

    @property
    def _expected_total_iterations(self) -> int:
        """The iteration budget, for progress display."""
        return self.max_iterations

    @property
    def _completed_iterations(self) -> int:
        """Iterations already run, for progress display."""
        return min(self.current_iteration, self.max_iterations)

    def _finalize(self, perform_final_computation: bool) -> None:
        """Derive results from the settled ``best_params``.

        Called once optimisation has settled ``best_params``: by ``run()``, or
        by an ensemble finishing a child restored at its iteration limit.
        Overrides chain through ``super()`` and store what they derive in
        ``self._results``, which optimising clears.

        Args:
            perform_final_computation: Whether to run the costly extra
                measurement (solution sampling); cheaper derived results are
                computed either way.
        """

    def _optimize(
        self,
        initial_params: npt.NDArray[np.float64] | None,
        checkpoint_config: CheckpointConfig,
        optimizer_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Run the remaining iterations and settle ``best_params`` / ``final_params``.

        Every exit path leaves the last iteration checkpointed. Optimizers
        receive the remaining count, so none of them needs to know about
        resumption. ``optimizer_kwargs`` reach :meth:`Optimizer.optimize` as
        extra keyword arguments.
        """
        if checkpoint_config.checkpoint_dir:
            logger.info(
                f"Using checkpoint directory: {checkpoint_config.checkpoint_dir}"
            )

        self._validate_state()
        self.optimizer.validate_program(self)

        checkpoint_dir = checkpoint_config.checkpoint_dir
        if checkpoint_dir is not None:
            self._require_checkpointable_optimizer()
        self._reject_used_checkpoint_dir(checkpoint_dir, self.current_iteration)
        if self._early_stopping is not None and self.current_iteration == 0:
            self._early_stopping.reset()

        iterations_remaining = self.max_iterations - self.current_iteration
        last_checkpointed_iteration: int | None = None
        nfev = 0
        njev = 0
        gradient_method: str | None = None

        def checkpoint_last_iteration():
            if (
                checkpoint_dir is not None
                and self.current_iteration > 0
                and self.current_iteration != last_checkpointed_iteration
            ):
                self.save_state(checkpoint_config)

        def count_evaluation():
            self._evaluation_counter += 1
            self._progress_emitter(
                ShowEvent(
                    self._progress_key,
                    f"Iteration #{self.current_iteration + 1}: Optimising",
                )
            )

        def cost_fn(
            params, *, shots=None, estimator_samples=None, return_variance=False
        ):
            nonlocal nfev
            count_evaluation()
            nfev += len(np.atleast_2d(params))

            param_sets = np.atleast_2d(params)
            if not return_variance:
                losses = np.asarray(
                    list(
                        self._evaluate_cost_param_sets(
                            param_sets, shots=shots, estimator_samples=estimator_samples
                        ).values()
                    ),
                    dtype=np.float64,
                )
                return losses if params.ndim > 1 else losses.item()

            values_map, var_map = self._evaluate_cost_variances(
                param_sets, shots=shots, estimator_samples=estimator_samples
            )
            losses = np.asarray(list(values_map.values()), dtype=np.float64)
            losses = losses if params.ndim > 1 else losses.item()
            variances = np.asarray(list(var_map.values()), dtype=np.float64)
            variances = variances if params.ndim > 1 else variances.item()
            return losses, variances

        # Advertise the shot-variance channel so variance-aware optimizers (e.g.
        # QUIVER) can use it without sniffing this closure's signature.
        setattr(cost_fn, "supports_variance", True)
        # Let shot-adaptive optimizers inherit the backend budget unless the
        # user explicitly supplies their own initial allocation.
        setattr(cost_fn, "default_shots", self.backend.shots)

        # Let the optimizer contribute any extra evaluators it needs (e.g. a
        # metric-based optimizer binds its metric estimator to this program and
        # returns a fused gradient + ``metric_fn``).
        extra_evaluators = self.optimizer.build_evaluators(self)
        jac_fn = extra_evaluators.get("jac")

        last_grad_norm: float | None = None

        def record_gradient(grads):
            nonlocal last_grad_norm
            last_grad_norm = float(np.linalg.norm(grads))
            return grads

        def grad_fn(params):
            self._progress_emitter(
                ShowEvent(
                    self._progress_key,
                    f"Iteration #{self.current_iteration + 1}: Computing gradients",
                )
            )

            nonlocal njev, gradient_method
            njev += 1
            if jac_fn is not None:
                gradient_method = "parameter_shift"
                return record_gradient(jac_fn(params))
            (grads,) = self._evaluate_gradients(params)
            gradient_method = self._gradient_method
            return record_gradient(grads)

        def value_and_jac(params, *, shots=None):
            nonlocal nfev, njev, gradient_method
            count_evaluation()
            nfev += 1
            njev += 1
            losses, (grads,) = self._evaluate_losses_and_gradients(params, shots=shots)
            gradient_method = self._gradient_method
            return losses.item(), record_gradient(grads)

        def _iteration_counter(intermediate_result: OptimizeResult):
            nonlocal last_grad_norm, last_checkpointed_iteration

            callback_jac = intermediate_result.get("jac")
            if callback_jac is not None:
                last_grad_norm = float(
                    np.linalg.norm(np.asarray(callback_jac, dtype=np.float64))
                )

            self._losses_history.append(
                dict(
                    zip(
                        [str(i) for i in range(len(intermediate_result.x))],
                        intermediate_result.fun,
                    )
                )
            )

            iterate = np.atleast_2d(
                np.asarray(intermediate_result.x, dtype=np.float64)
            ).copy()
            self._param_history.append(iterate)

            fun = np.asarray(intermediate_result.fun, dtype=np.float64).ravel()
            best_idx = argmin_finite(fun)
            # Where the optimiser is now; a success result overrides it at the end.
            self._final_params = iterate[0 if best_idx is None else best_idx].copy()
            if best_idx is None:
                current_loss = float("nan")
            else:
                current_loss = float(fun[best_idx])
                if (
                    intermediate_result.get("track_best", True) is False
                    or current_loss < self._best_loss
                ):
                    self._best_loss = current_loss
                    self._best_params = intermediate_result.x[best_idx].copy()

            self.current_iteration += 1

            self._progress_emitter(
                AdvanceEvent(
                    self._progress_key,
                    loss=float(current_loss),
                )
            )

            # Checkpointing
            if checkpoint_config._should_checkpoint(self.current_iteration):
                self.save_state(checkpoint_config)
                last_checkpointed_iteration = self.current_iteration

            scope = get_current_run_scope()
            if scope is not None and scope.cancellation_event.is_set():
                raise ExecutionCancelledError("Cancellation requested.")

            # --- Early stopping ---
            if self._early_stopping is not None:
                reason = self._early_stopping.check(
                    current_loss,
                    grad_norm=last_grad_norm,
                )
                if reason is not None:
                    self._stop_reason = reason
                    self._progress_emitter(
                        ShowEvent(
                            self._progress_key,
                            f"Early stopping triggered: {reason.value}",
                        )
                    )
                    raise StopIteration

            if (reason := self._check_budgets()) is not None:
                self._stop_reason = reason
                self._progress_emitter(
                    ShowEvent(self._progress_key, f"Budget reached: {reason.value}")
                )
                raise StopIteration

        self._progress_emitter(ShowEvent(self._progress_key, "Finished Setup"))

        resolved_initial_params = self._resolve_initial_param_sets(initial_params)
        # Drop results derived from the previous best_params.
        self._results = {}

        optimize_kwargs: dict[str, Any] = dict(
            cost_fn=cost_fn,
            initial_params=resolved_initial_params,
            callback_fn=_iteration_counter,
            jac=grad_fn,
            max_iterations=iterations_remaining,
            rng=self._optimizer_rng,
        )
        # Forward every extra evaluator the optimizer declared except ``jac``,
        # which is already folded into ``grad_fn`` above. Each optimizer pops the
        # keys it understands (e.g. ``metric_fn``, ``fidelity_fn``) and ignores
        # the rest.
        for key, evaluator in extra_evaluators.items():
            if key != "jac":
                optimize_kwargs[key] = evaluator
        if jac_fn is None:
            optimize_kwargs["value_and_jac"] = value_and_jac
        optimize_kwargs.update(optimizer_kwargs or {})

        resource_start = (
            self.total_device_shots,
            self.total_circuit_count,
            self.total_backend_jobs,
        )

        def complete_result(result: OptimizeResult) -> None:
            has_best = np.isfinite(self._best_loss)
            result.update(
                x=(self._best_params if has_best else self._final_params).copy(),
                fun=float(self._best_loss),
                nfev=nfev,
                njev=njev,
                gradient_method=gradient_method,
                device_shots_used=self.total_device_shots - resource_start[0],
                circuits_used=self.total_circuit_count - resource_start[1],
                backend_jobs_used=self.total_backend_jobs - resource_start[2],
            )

        try:
            try:
                self.optimize_result = self.optimizer.optimize(**optimize_kwargs)
            except StopIteration:
                reason = self._stop_reason.value if self._stop_reason else "Stopped"
                kind = (
                    "Budget exhausted"
                    if self._stop_reason in BUDGET_REASONS
                    else "Early stopping"
                )
                self.optimize_result = OptimizeResult(
                    success=self._stop_reason in CONVERGENCE_REASONS,
                    message=f"{kind}: {reason}",
                )
            except ExecutionCancelledError as exc:
                # ``KeyboardInterrupt`` is deliberately NOT caught here:
                # the second Ctrl+C re-raises ``KeyboardInterrupt`` from
                # the signal handler as the documented hard-abort path,
                # and intercepting it would defeat that.
                message = "Cancelled by user"
                self.optimize_result = OptimizeResult(success=False, message=message)
                complete_result(self.optimize_result)
                raise ExecutionCancelledError(message) from exc
            else:
                # A run counts as a success only if the optimizer says it converged.
                self.optimize_result.setdefault("success", False)
                self.optimize_result.setdefault("message", "Optimisation terminated.")
                # ``current_iteration`` counts the program's iterations.
                self.optimize_result.pop("nit", None)
                if (reason := self.optimize_result.get("stop_reason")) is not None:
                    self._stop_reason = reason

                # The final result is the source of truth unless its loss is
                # non-finite; then the iteration-tracked best stands.
                x = np.asarray(self.optimize_result.x, dtype=np.float64)
                if np.isfinite(self.optimize_result.fun):
                    self._best_params = x.copy()
                    self._best_loss = float(self.optimize_result.fun)
                self._final_params = x.copy()
        except Exception:
            try:
                checkpoint_last_iteration()
            except Exception:
                logger.warning(
                    "Failed to checkpoint the last iteration of an aborted run.",
                    exc_info=True,
                )
            raise

        complete_result(self.optimize_result)
        checkpoint_last_iteration()
