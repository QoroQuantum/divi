# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import copy
import hashlib
import logging
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from functools import cache, cached_property, wraps
from pathlib import Path
from typing import Any, ClassVar, Literal, Self, TypeAlias
from warnings import warn

import numpy as np
import numpy.typing as npt
from qiskit.quantum_info import SparsePauliOp
from scipy.differentiate import derivative, hessian, jacobian
from scipy.optimize import OptimizeResult

from divi.backends import CircuitRunner
from divi.circuits import MetaCircuit
from divi.exceptions import ExecutionCancelledError, VJPUnavailableError
from divi.hamiltonians._term_ops import ObservableLike, to_spo
from divi.pipeline import (
    CircuitPipeline,
    CircuitPreprocessor,
    GroupingStrategy,
    PipelineCadence,
    PipelineEnv,
    ShotDistStrategy,
    extract_param_set_idx,
)
from divi.pipeline import cost_preprocessor as _default_cost_preprocessor
from divi.qprog._early_stopping import EarlyStopping, StopReason
from divi.qprog._parameter_space import ParameterSpace
from divi.qprog._program_checkpoint import (
    OptimizerConfig,
    SubclassState,
    VQACheckpoint,
)
from divi.qprog.checkpointing import (
    CheckpointConfig,
    list_checkpoints,
    resolve_checkpoint_path,
)
from divi.qprog.checkpointing.names import (
    PROGRAM_COMPLETION_FILE,
    PROGRAM_STATE_FILE,
    get_checkpoint_subdir_path,
)
from divi.qprog.checkpointing.read import load_and_validate_pydantic_model
from divi.qprog.checkpointing.write import (
    atomic_write,
    ensure_checkpoint_dir,
    write_program_completion,
)
from divi.qprog.mixins import ObservableMeasuringMixin, SolutionSamplingMixin
from divi.qprog.optimizers import (
    GridSearchOptimizer,
    MonteCarloOptimizer,
    Optimizer,
    PymooOptimizer,
    RosalinOptimizer,
    RotosolveOptimizer,
    ScipyMethod,
    ScipyOptimizer,
    argmin_finite,
)
from divi.qprog.quantum_program import QuantumProgram
from divi.reporting._events import (
    ProgressEvent,
    TerminalStatus,
)
from divi.viz import ProgramViz

logger = logging.getLogger(__name__)

_RUN_INSTRUCTION = "Call run() to execute the optimisation."

# Every optimizer whose ``supports_checkpointing`` is True must appear here, or
# its checkpoints would be written but never loadable.
_CHECKPOINTABLE_OPTIMIZERS: dict[str, type[Optimizer]] = {
    "GridSearchOptimizer": GridSearchOptimizer,
    "MonteCarloOptimizer": MonteCarloOptimizer,
    "PymooOptimizer": PymooOptimizer,
    "RosalinOptimizer": RosalinOptimizer,
    "RotosolveOptimizer": RotosolveOptimizer,
}

ParamHistoryMode: TypeAlias = Literal["all_evaluated", "best_per_iteration"]

#: Absolute tolerance of numerical loss derivatives; without it an entry that is
#: exactly zero never converges.
_DERIVATIVE_ATOL = 1e-10


def _warn_unconverged(result, quantity: str) -> None:
    """Warn when entries of a :mod:`scipy.differentiate` result did not
    converge, as where a loss is not smooth."""
    failed = int(np.count_nonzero(~np.asarray(result.success)))
    if failed:
        warn(
            f"{failed} of {np.size(result.success)} entries of the loss's "
            f"{quantity} did not converge; the loss may not be smooth there.",
            RuntimeWarning,
        )


_MISSING_OPTIMIZER_MESSAGE = (
    "A VariationalQuantumAlgorithm requires an explicit optimizer; "
    "pass one (e.g. optimizer=MonteCarloOptimizer())."
)


def _with_optimisation_progress(run_method):
    """Bind one direct session around an otherwise unbound VQA run."""

    @wraps(run_method)
    def wrapped(self, *args, **kwargs):
        self._require_optimizer()
        max_iterations = kwargs.get("max_iterations", self.max_iterations)
        total = max(0, max_iterations - self.current_iteration)
        with self._ensure_progress_session(label="Optimising", total=total):
            return run_method(self, *args, **kwargs)

    return wrapped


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
        stacklevel=3,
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
        _losses_history: History of loss values during optimisation.
        _param_history: Raw per-callback parameter batches;
            use :meth:`param_history` to read copies with optional filtering.
        _final_params: Final optimised parameters.
        _best_params: Parameters that achieved the best loss.
        _best_loss (float): Best loss achieved during optimisation.
        _circuits: Generated quantum circuits.
        _total_circuit_count (int): Total number of circuits executed.
        _total_run_time (float): Total execution time in seconds.
        _seed: Random seed for parameter initialisation.
        _rng: Random number generator.

        _grouping_strategy: Strategy for grouping quantum operations.
        _qem_protocol: Quantum error mitigation protocol.
        _cancellation_event: Event for graceful termination.
        _cost_circuit: Lazily-built cost MetaCircuit for this program (or ``None``).
    """

    # Subclass-populated declarations.
    #
    # ``_supports_fixed_param_scans`` defaults to True; override to False for
    # VQAs whose parameter space varies during optimisation (e.g. depth
    # schedules) so ``divi.viz`` fixed-parameter scans reject them. The rest
    # have no default — each concrete VQA must assign them during ``__init__``
    # (or override as a property) or the corresponding methods will raise
    # AttributeError.
    _supports_fixed_param_scans: ClassVar[bool] = True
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

        if overrides("_evaluate_cost_param_sets") and not overrides(
            "_loss_gradients_by_observable"
        ):
            raise TypeError(
                f"{cls.__name__} overrides _evaluate_cost_param_sets, so it must "
                "also override _loss_gradients_by_observable with its loss's slope "
                "in each cost observable."
            )
        if (
            overrides("_loss_gradients_by_observable")
            or overrides("_compute_loss_slopes")
        ) and not overrides("_compute_loss_curvature"):
            raise TypeError(
                f"{cls.__name__} overrides its loss's slopes, so it must also "
                "override _compute_loss_curvature (zeros for a loss linear in the "
                "expectation values)."
            )

    def _make_checkpoint(
        self,
        checkpoint_dir: Path,
    ) -> VQACheckpoint:
        return VQACheckpoint.from_program(self, kind="program_completion")

    def _restore_checkpoint(self, checkpoint_json: str, checkpoint_dir: Path) -> bool:
        checkpoint = VQACheckpoint.model_validate_json(checkpoint_json)
        if checkpoint.program_type != type(self).__name__:
            raise ValueError(
                f"Checkpoint is for {checkpoint.program_type}, not {type(self).__name__}."
            )
        if checkpoint.kind != "program_completion":
            raise ValueError("Expected a completed VQA checkpoint.")
        self._apply_checkpoint_state(checkpoint)
        return True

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
        the `_initialize_param_sets` method should be overridden to generate the
        starting parameters for a fresh optimisation run.

        Args:
            backend: Quantum circuit execution backend.
            optimizer: Classical optimizer for parameter optimisation, or ``None``
                for optimizer-free workflows (such as :meth:`evaluate_cost`,
                :meth:`~divi.qprog.QuantumProgram.evaluate`, or
                :meth:`~divi.qprog.QuantumProgram.dry_run`). Calling :meth:`run`
                while ``optimizer`` is ``None`` raises ``ValueError``.
            seed: Random seed for parameter initialisation. Defaults to ``None``.
            early_stopping: Early stopping controller. When provided, the
                optimisation loop will be halted if any of the configured
                criteria are met (e.g. patience exceeded, gradient below
                threshold, cost variance settled). Defaults to ``None``.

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
                        backend=QiskitSimulator(shots=1000),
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

        Note:
            Solution-extracting subclasses (VQE/QAOA/PCE) also accept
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

        Always populated after :meth:`run` completes.  When optimization
        converges normally, ``success`` is ``True``.  When early stopping
        or cancellation terminates the run, ``success`` is ``False`` and the
        ``message`` field describes the reason.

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
        self.optimizer: Optimizer | None = optimizer

        # --- Early Stopping ---
        self._early_stopping = early_stopping
        self._stop_reason: StopReason | None = None

        # --- Circuit Factory & Templates ---
        self._cost_circuit = None

    def _require_optimizer(self) -> Optimizer:
        """Return the configured optimizer, or raise if none was supplied."""
        if self.optimizer is None:
            raise ValueError(_MISSING_OPTIMIZER_MESSAGE)
        return self.optimizer

    @property
    def _n_param_sets(self) -> int:
        """Parameter sets evaluated per iteration; one without an optimizer."""
        return 1 if self.optimizer is None else self.optimizer.n_param_sets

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
        """Reason the run stopped, or ``None``.

        Returns:
            StopReason | None: The :class:`~divi.qprog.StopReason` that
                triggered early stopping or, for a program that grows its
                ansatz such as :class:`~divi.qprog.algorithms.AdaptVQE`, ended
                the growth; ``None`` when an optimisation ran to its iteration
                limit or has not been run yet.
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
                stacklevel=2,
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

        Raises:
            RuntimeError: If internal loss and parameter histories are out of sync.
        """
        if not self._has_run_optimization():
            warn(
                "Parameter history is unavailable because optimisation has not "
                f"been run yet. {_RUN_INSTRUCTION}",
                UserWarning,
                stacklevel=2,
            )
            return []

        if mode == "all_evaluated":
            return [row.copy() for row in self._param_history]

        if len(self._losses_history) != len(self._param_history):
            raise RuntimeError(
                "losses_history and _param_history length mismatch; cannot select "
                "best_per_iteration rows."
            )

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
                stacklevel=2,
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
                stacklevel=3,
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

        Returns:
            float: The best loss achieved so far.
        """
        if not self._has_run_optimization():
            warn(
                "best_loss has not been computed yet. Optimisation has not been run. "
                f"{_RUN_INSTRUCTION}",
                UserWarning,
                stacklevel=2,
            )
        elif self._best_loss == float("inf"):
            # Defensive check: if optimisation ran but best_loss is still inf, something is wrong
            raise RuntimeError(
                "best_loss is still infinite after optimisation. This indicates a problem "
                "with the optimisation process. The optimisation callback may not have executed "
                "correctly, or all computed losses were infinite."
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
    def _serialized_program_type(self) -> str:
        return type(self).__name__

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

    @property
    def _serialized_optimizer_config(self) -> OptimizerConfig | None:
        if self.optimizer is None:
            return None
        config_dict = self.optimizer.get_config()
        return OptimizerConfig(type=config_dict.pop("type"), config=config_dict)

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
        """The cost Hamiltonian, validated and coerced to ``SparsePauliOp`` on
        assignment."""
        return self._cost_hamiltonian

    @cost_hamiltonian.setter
    def cost_hamiltonian(self, hamiltonian: ObservableLike) -> None:
        self._cost_hamiltonian = self._check_width(
            "cost_hamiltonian", to_spo(hamiltonian)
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
        if self.optimizer is not None:
            self.optimizer.reset()

    def save_state(self, checkpoint_config: CheckpointConfig) -> Path:
        """Save the program state to a checkpoint directory."""
        if self.current_iteration == 0 and len(self._losses_history) == 0:
            raise RuntimeError("Cannot save checkpoint: optimisation has not been run.")
        if self.optimizer is None:
            raise RuntimeError("Cannot save iterative checkpoint without an optimizer.")

        if checkpoint_config.checkpoint_dir is None:
            raise ValueError(
                "checkpoint_config.checkpoint_dir must be a non-None Path."
            )

        main_dir = ensure_checkpoint_dir(checkpoint_config.checkpoint_dir)
        checkpoint_path = get_checkpoint_subdir_path(main_dir, self.current_iteration)
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        # 1. Save optimizer
        self.optimizer.save_state(checkpoint_path)

        # 2. Save Program State (Pydantic pulls data via validation_aliases)
        state = VQACheckpoint.from_program(self, kind="iteration")

        state_file = checkpoint_path / PROGRAM_STATE_FILE
        atomic_write(state_file, state.model_dump_json(indent=2))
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
        return resolve_checkpoint_path(checkpoint_dir, subdirectory)

    @classmethod
    def _load_checkpoint_state(
        cls,
        checkpoint_dir: Path | str,
        subdirectory: str | None = None,
    ) -> tuple[Path, VQACheckpoint]:
        """Read and validate the program portion of a checkpoint."""
        checkpoint_path = cls._resolve_checkpoint_path(checkpoint_dir, subdirectory)
        state = load_and_validate_pydantic_model(
            checkpoint_path / PROGRAM_STATE_FILE, VQACheckpoint
        )
        if state.kind != "iteration":
            raise ValueError("Expected an iterative VQA checkpoint.")
        if state.program_type != cls.__name__:
            raise ValueError(
                f"Checkpoint contains {state.program_type}, not {cls.__name__}."
            )
        return checkpoint_path, state

    @staticmethod
    def _load_checkpoint_optimizer(
        checkpoint_path: Path, state: VQACheckpoint
    ) -> Optimizer:
        """Reconstruct the optimizer recorded in a program checkpoint."""
        opt_config = state.optimizer_config
        if opt_config is None:
            raise ValueError("Iterative checkpoint has no optimizer configuration.")
        optimizer_class = _CHECKPOINTABLE_OPTIMIZERS.get(opt_config.type)
        if optimizer_class is None:
            supported = ", ".join(sorted(_CHECKPOINTABLE_OPTIMIZERS))
            raise ValueError(
                f"Unsupported optimizer type: {opt_config.type}. "
                f"Checkpoints can be loaded for: {supported}."
            )
        return optimizer_class.load_state(checkpoint_path)

    def _continue_in(
        self, checkpoint_dir: Path | str, subdirectory: str | None
    ) -> None:
        """Keep checkpointing into ``checkpoint_dir`` and, when the latest
        checkpoint was restored, apply the completion file over it.

        The completion file holds the program as ``run()`` left it, including
        what :meth:`_finalize` computed; the latest iteration checkpoint keeps
        supplying the optimizer state needed to continue training. A named
        ``subdirectory`` is an earlier state, so the completion does not apply.
        """
        self._checkpoint_config = CheckpointConfig(checkpoint_dir=Path(checkpoint_dir))
        completion = Path(checkpoint_dir) / PROGRAM_COMPLETION_FILE
        if subdirectory is None and completion.is_file():
            self._restore_checkpoint(completion.read_text(), Path(checkpoint_dir))

    def _restore_loaded_checkpoint(
        self, checkpoint_path: Path, state: VQACheckpoint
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
        it. The loaded program keeps checkpointing into ``checkpoint_dir``
        when ``run()`` or ``sample_solution()`` is called without a config.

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
        program._continue_in(checkpoint_dir, subdirectory)
        return program

    def get_expected_param_shape(self) -> tuple[int, int]:
        """
        Get the expected shape for initial parameters.

        Returns:
            tuple[int, int]: Shape (n_param_sets, n_layers * n_params_per_layer) of
                a full set of initial parameters; ``run`` also accepts one 1-D set.
        """
        return (self._n_param_sets, self.n_params)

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
            (self._n_param_sets, self.n_params),
        )

    def _resolve_initial_param_sets(
        self, initial_params: npt.NDArray[np.float64] | None
    ) -> npt.NDArray[np.float64] | None:
        """Resolve the initial parameter sets for a fresh or resumed run; a
        single 1-D set seeds a population around it."""
        has_resume_state = (
            self.optimizer is not None and self.optimizer.has_resume_state
        )
        if initial_params is not None and has_resume_state:
            raise ValueError(
                "initial_params cannot be provided when resuming from optimizer state. "
                "Load a fresh program instance or reset the optimizer first."
            )

        if initial_params is not None:
            params = np.asarray(initial_params, dtype=np.float64)
            if params.shape == (self.n_params,):
                return self.parameter_space.build_population(
                    params, self._n_param_sets, self._rng
                )
            self._validate_initial_params(params)
            return params.copy()

        if has_resume_state:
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
            overrides["param_sets"] = np.zeros((self._n_param_sets, self.n_params))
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
            1 if preprocessor.cadence is PipelineCadence.ONCE else self._n_param_sets
        )
        n_params = self._routine_parameter_count(preprocessor) or self.n_params
        return self._build_pipeline_env(
            rng=rng,
            progress_emitter=None,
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
        if self.optimizer is not None:
            self.optimizer.validate_program(self)
        return (
            *super()._preprocessors(),
            self.cost_preprocessor(),
            *(() if self.optimizer is None else self.optimizer.preprocessors(self)),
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

    def evaluate_cost(
        self,
        params: npt.ArrayLike,
        *,
        shots: int | None = None,
        estimator_samples: int | Sequence[int] | None = None,
    ) -> float | npt.NDArray[np.float64]:
        """Evaluate the cost objective at one or more parameter vectors.

        Convenience wrapper around :meth:`_evaluate_cost_param_sets` for
        evaluating pre-computed parameters without running an optimisation loop
        (including when ``optimizer=None``).

        Args:
            params: Parameter vector of shape ``(n_params,)`` or 2D batch of
                shape ``(n_sets, n_params)``.
            shots: Optional per-evaluation shot-count override. Mutually
                exclusive with ``estimator_samples``.
            estimator_samples: Optional weighted-random-sampling budget, either
                one positive integer shared across parameter sets or one per
                set. Mutually exclusive with ``shots``.

        Returns:
            Scalar loss as a Python ``float`` when ``params`` is 1D, or a 1D
            ``float64`` array of shape ``(n_sets,)`` when ``params`` is 2D.

        Raises:
            ValueError: If ``params`` is not 1D or 2D, has an empty batch axis,
                or its last axis does not match :attr:`n_params`.
        """
        params_arr = np.asarray(params, dtype=np.float64)
        if params_arr.ndim not in (1, 2):
            raise ValueError(
                f"params must be a 1D or 2D array with {self.n_params} parameters, "
                f"got shape {params_arr.shape}."
            )
        if params_arr.ndim == 2 and params_arr.shape[0] < 1:
            raise ValueError(
                f"params must contain at least one parameter set, "
                f"got shape {params_arr.shape}."
            )
        if params_arr.shape[-1] != self.n_params:
            raise ValueError(
                f"Expected {self.n_params} parameters on the last axis, "
                f"got shape {params_arr.shape}."
            )

        values_map = self._evaluate_cost_param_sets(
            np.atleast_2d(params_arr),
            shots=shots,
            estimator_samples=estimator_samples,
        )
        losses = np.array(
            [values_map[idx] for idx in range(len(values_map))],
            dtype=np.float64,
        )
        if params_arr.ndim == 1:
            return float(losses[0])
        return losses

    def _evaluate_cost_param_sets(
        self,
        param_sets: npt.NDArray[np.float64],
        *,
        shots: int | None = None,
        estimator_samples: int | Sequence[int] | None = None,
        collect_variance: bool = False,
        **kwargs,
    ) -> dict[int, float]:
        """Evaluate the cost pipeline for the provided parameter sets.

        ``shots`` overrides the per-evaluation measurement budget without
        mutating the immutable backend (see :attr:`PipelineEnv.effective_shots`).
        ``estimator_samples`` assigns a weighted-random-sampling budget to each
        parameter set and is mutually exclusive with ``shots``.
        ``collect_variance`` asks the pipeline to also estimate the shot-noise
        variance of each cost value, stashed on ``_last_cost_variance`` and read
        back via :meth:`_map_cost_shot_variances`.

        Subclasses should prefer overriding the initial-spec hook over
        replacing the full evaluator. One that replaces it must also override
        :meth:`_loss_gradients_by_observable` and :meth:`_compute_loss_curvature`
        with its loss's derivatives.
        """
        if collect_variance:
            result, _ = self.evaluate(
                np.atleast_2d(param_sets),
                self.cost_preprocessor(),
                shots=shots,
                estimator_samples=estimator_samples,
                return_variance=True,
            )
        else:
            result = self.evaluate(
                np.atleast_2d(param_sets),
                self.cost_preprocessor(),
                shots=shots,
                estimator_samples=estimator_samples,
            )

        return {idx: float(value[0]) for idx, value in result.items()}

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
        row is ``[1, 0, ...]``. Programs whose loss is a non-linear function of
        the expectations override this; branches share the returned slopes.
        """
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
            NotImplementedError: If a parameter's frequencies are unknown.
        """
        frequencies = self.parameter_space.frequencies
        unknown = [index for index, entry in enumerate(frequencies) if entry is None]
        if unknown:
            raise NotImplementedError(
                f"Parameters {unknown} have no parameter-shift rule: each drives a "
                "gate outside the supported rotations, enters an angle "
                "non-linearly or through another symbol, or carries "
                "incommensurate frequencies. Use a gradient-free optimizer or SPSA."
            )
        return self.parameter_space.compute_shift_rule()

    def _evaluate_gradients(
        self,
        param_sets: npt.ArrayLike,
        cotangents: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float64]:
        """The loss gradient at each parameter set, one row per set.

        The loss's slopes in the expectation values (or ``cotangents``, one row
        per set, in their place) times the expectations' Jacobian, by adjoint
        differentiation when the backend offers it and by the parameter-shift
        rule otherwise, in one batch for all sets.
        """
        param_sets = np.atleast_2d(np.asarray(param_sets, dtype=np.float64))
        if cotangents is None:
            cotangents = self._compute_loss_slopes(
                param_sets, cache(lambda: self._measure_expectations(param_sets))
            )
        rows = self._build_expectation_rows(param_sets)
        row_gradients = self._compute_row_vjps(rows, cotangents.reshape(len(rows), -1))
        if row_gradients is not None:
            return row_gradients.reshape(len(param_sets), -1, param_sets.shape[1]).sum(
                axis=1
            )
        shifts, weights = self._grad_shift_rule
        expectations = self._measure_expectations(
            (param_sets[:, None, :] + shifts).reshape(-1, param_sets.shape[1])
        ).reshape(len(param_sets), len(shifts), -1)
        return np.einsum("ps,msj,mj->mp", weights, expectations, cotangents)

    def _evaluate_hessian(
        self, center: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """The loss Hessian at ``center``, by the chain rule.

        The parameter-shift rule applied to the gradients with the loss's slopes
        held at ``center``, plus the loss's curvature in the expectation values
        carried through their Jacobian.
        """
        shifts, weights = self._grad_shift_rule
        expectations = cache(lambda: self._measure_expectations(center[None])[0])
        slopes = self._compute_loss_slopes(center[None], lambda: expectations()[None])
        result = weights @ self._evaluate_gradients(
            center + shifts, np.repeat(slopes, len(shifts), axis=0)
        )
        result = result + self._compute_loss_curvature(
            center,
            expectations,
            cache(lambda: self._compute_expectation_jacobian(center)),
        )
        return (result + result.T) / 2

    def _build_expectation_rows(
        self, param_sets: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """The rows the expectation pipeline binds, set by set, with each set's
        parameters as the trailing columns; by default one row per set."""
        return param_sets

    def _build_expectation_preprocessor(self) -> CircuitPreprocessor:
        """The routine measuring the expectation values the loss is a function
        of, one result per row: the cost routine."""
        return self.cost_preprocessor()

    def _measure_expectations(
        self, param_sets: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """The expectation values the loss is a function of, one row per
        parameter set, in one batch."""
        param_sets = np.atleast_2d(param_sets)
        result = self.evaluate(
            self._build_expectation_rows(param_sets),
            self._build_expectation_preprocessor(),
        )
        return np.array(
            [np.atleast_1d(value) for value in result.values()], dtype=np.float64
        ).reshape(len(param_sets), -1)

    def _measure_rows(
        self,
        rows: npt.NDArray[np.float64],
        spec: Any,
        pipeline: CircuitPipeline,
        **env_overrides,
    ) -> npt.NDArray[np.float64]:
        """Each row's expectation values from one run of ``pipeline``."""
        result = self._execute(pipeline, spec, param_sets=rows, **env_overrides)
        by_row = sorted(
            result.items(), key=lambda item: extract_param_set_idx(item[0], default=0)
        )
        return np.array([np.atleast_1d(value) for _, value in by_row], dtype=np.float64)

    @staticmethod
    def _compute_numeric_loss_slopes(
        loss: Callable[[npt.NDArray[np.float64]], float],
        expectations: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """``loss``'s slopes, one row per set of expectation values, by numerical
        differentiation."""

        def compute_losses(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            return np.apply_along_axis(loss, 0, x)

        slopes = []
        for values in expectations:
            result = jacobian(
                compute_losses, values, tolerances={"atol": _DERIVATIVE_ATOL}
            )
            _warn_unconverged(result, "slope")
            slopes.append(result.df)
        return np.array(slopes)

    @staticmethod
    def _compute_numeric_loss_curvature(
        loss: Callable[[npt.NDArray[np.float64]], float],
        expectations: npt.NDArray[np.float64],
        jacobian_rows: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """``loss``'s curvature at ``expectations`` carried through the Jacobian
        rows, by numerical differentiation."""

        def compute_loss_along(u: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            moved = np.tensordot(jacobian_rows.T, u, axes=1)
            moved += expectations.reshape(expectations.shape + (1,) * (u.ndim - 1))
            return np.apply_along_axis(loss, 0, moved)

        result = hessian(
            compute_loss_along,
            np.zeros(len(jacobian_rows)),
            tolerances={"atol": _DERIVATIVE_ATOL},
        )
        _warn_unconverged(result, "curvature")
        return result.ddf

    @staticmethod
    def _compute_elementwise_slopes(
        fn: Callable[..., npt.NDArray[np.float64]],
        points: npt.NDArray[np.float64],
        args: tuple[npt.NDArray[np.float64], ...],
    ) -> npt.NDArray[np.float64]:
        """The derivative of an elementwise ``fn(x, *args)`` in ``x`` at
        ``points``, numerically."""
        result = derivative(
            fn, points, args=args, tolerances={"atol": _DERIVATIVE_ATOL}
        )
        _warn_unconverged(result, "slope")
        return result.df

    @staticmethod
    def _compute_elementwise_curvatures(
        fn: Callable[..., npt.NDArray[np.float64]],
        points: npt.NDArray[np.float64],
        args: tuple[npt.NDArray[np.float64], ...],
    ) -> npt.NDArray[np.float64]:
        """The second derivative of an elementwise ``fn(x, *args)`` in ``x`` at
        ``points``, numerically."""

        def compute_slopes(
            x: npt.NDArray[np.float64], *slope_args
        ) -> npt.NDArray[np.float64]:
            return derivative(
                fn, x, args=slope_args, tolerances={"atol": _DERIVATIVE_ATOL}
            ).df

        result = derivative(
            compute_slopes, points, args=args, tolerances={"atol": _DERIVATIVE_ATOL}
        )
        _warn_unconverged(result, "curvature")
        return result.df

    def _compute_loss_slopes(
        self,
        param_sets: npt.NDArray[np.float64],
        expectations: Callable[[], npt.NDArray[np.float64]],
    ) -> npt.NDArray[np.float64]:
        """The loss's slope in each expectation value, one row per parameter set.

        ``expectations()`` gives :meth:`_measure_expectations` at ``param_sets``,
        measuring them on its first call. By default these are the cost
        observables' slopes, :meth:`_loss_gradients_by_observable`.
        """
        return self._loss_gradients_by_observable(param_sets)

    def _compute_loss_curvature(
        self,
        center: npt.NDArray[np.float64],
        expectations: Callable[[], npt.NDArray[np.float64]],
        jacobian: Callable[[], npt.NDArray[np.float64]],
    ) -> npt.NDArray[np.float64]:
        """``J @ d2L/de2 @ J.T`` at ``center``, where ``jacobian()`` gives the
        expectations' Jacobian ``J``, one row per parameter.

        Zero for a loss linear in the expectation values, as by default, which
        measures nothing.
        """
        return np.zeros((len(center), len(center)))

    def _compute_row_vjps(
        self, rows: npt.NDArray[np.float64], cotangents: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64] | None:
        """``cotangents[i] @ d<O>/dθ`` for each expectation row by adjoint
        differentiation, over the trailing parameters, or ``None`` when the
        backend cannot provide it."""
        if not self.backend.supports_vjp:
            return None
        pipeline = self._build_preprocessor_pipeline(
            self._build_expectation_preprocessor()
        )
        env = self._build_pipeline_env(param_sets=rows)
        try:
            _, vjps = pipeline.run_vjp(self._initial_spec(), env, cotangents)
        except VJPUnavailableError:
            return None
        self._record_execution(env)
        return np.array([vjps[index][-self.n_params :] for index in range(len(rows))])

    def _compute_expectation_jacobian(
        self, center: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """The Jacobian of the expectation values at ``center``, one row per
        parameter: one adjoint product per expectation value, or the
        parameter-shift rule."""
        rows = self._build_expectation_rows(center[None])
        n_observables = len(self.cost_circuit.observable or ())
        jacobian_rows = self._compute_row_vjps(
            np.repeat(rows, n_observables, axis=0),
            np.tile(np.eye(n_observables), (len(rows), 1)),
        )
        if jacobian_rows is not None:
            return jacobian_rows.T
        shifts, weights = self._grad_shift_rule
        return weights @ self._measure_expectations(center + shifts)

    def _resolve_sample_params(
        self, params: npt.NDArray[np.float64] | None
    ) -> npt.NDArray[np.float64]:
        """Resolve and validate the parameters a final measurement runs at.

        Supplies the variational parameter-model knowledge that
        :class:`~divi.qprog._solution_sampling_mixin.SolutionSamplingMixin` is
        agnostic to: ``None`` falls back to ``_best_params`` (raising if
        optimisation has not run), and explicit params are validated against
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

    @_with_optimisation_progress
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
                checkpointed. Pass ``CheckpointConfig()`` to stop
                checkpointing.
            **kwargs: Additional keyword arguments for subclasses.

        Returns:
            VariationalQuantumAlgorithm: Returns ``self`` for method chaining.

        Note:
            A program whose training has finished (no iterations left, or
            stopped early) warns and returns without training or finalising.
            ``optimize_result.device_shots_used``,
            ``circuits_used`` and ``backend_jobs_used`` count the optimisation
            only; the final computation is included in ``total_device_shots``,
            ``total_circuit_count`` and ``total_backend_jobs``.
        """
        self.max_iterations = kwargs.pop("max_iterations", self.max_iterations)
        self._reject_unclaimed_run_kwargs(kwargs)
        if checkpoint_config is not None:
            self._checkpoint_config = checkpoint_config
        checkpoint_config = self._checkpoint_config or CheckpointConfig()

        # ``max_iterations`` is a total: a resumed run spends only what is left,
        # and a program at the limit spends nothing.
        if self._training_finished:
            if self._stop_reason is None:
                message = (
                    f"This program has already run {self.current_iteration} of "
                    f"max_iterations={self.max_iterations} iterations, so run() "
                    "neither trains nor finalises. Raise max_iterations to "
                    "continue training."
                )
            else:
                message = (
                    f"This program stopped early ({self._stop_reason.value}), so "
                    "run() neither trains nor finalises."
                )
            if isinstance(self, SolutionSamplingMixin):
                message += " To sample the trained parameters, call sample_solution()."
            warn(message, UserWarning, stacklevel=3)
            return self

        self._optimize(initial_params, checkpoint_config)
        self._finalize(perform_final_computation)
        write_program_completion(self, checkpoint_config.checkpoint_dir)

        self._progress_emitter(
            ProgressEvent.finish(
                self._progress_key,
                TerminalStatus.SUCCESS,
                detail="Finished successfully!",
            )
        )

        return self

    @property
    def _training_finished(self) -> bool:
        """Whether ``run()`` has no optimisation left to do: the iteration limit
        is reached or early stopping ended training."""
        return (
            self.current_iteration >= self.max_iterations
            or self._stop_reason is not None
        )

    @staticmethod
    def _reject_used_checkpoint_dir(
        checkpoint_dir: Path | str | None, iteration: int
    ) -> None:
        """Refuse a directory holding checkpoints past ``iteration``: another
        run's, or the later ones of the run this program was loaded from."""
        if checkpoint_dir is None or not Path(checkpoint_dir).is_dir():
            return
        later = [
            info.iteration
            for info in list_checkpoints(Path(checkpoint_dir))
            if info.iteration > iteration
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
        optimizer = self._require_optimizer()

        if checkpoint_config.checkpoint_dir:
            logger.info(
                f"Using checkpoint directory: {checkpoint_config.checkpoint_dir}"
            )

        self._validate_state()
        optimizer.validate_program(self)

        if (
            checkpoint_config.checkpoint_dir is not None
            and not optimizer.supports_checkpointing
        ):
            raise ValueError(
                f"{type(optimizer).__name__} does not support checkpointing, "
                "but checkpoint_config.checkpoint_dir was set. Remove the "
                "checkpoint directory or use an optimizer whose "
                "supports_checkpointing is True."
            )
        checkpoint_dir = checkpoint_config.checkpoint_dir
        self._reject_used_checkpoint_dir(checkpoint_dir, self.current_iteration)
        if self._early_stopping is not None and self.current_iteration == 0:
            self._early_stopping.reset()

        iterations_remaining = self.max_iterations - self.current_iteration
        last_checkpointed_iteration: int | None = None

        def checkpoint_last_iteration():
            if (
                checkpoint_dir is not None
                and self.current_iteration > 0
                and self.current_iteration != last_checkpointed_iteration
            ):
                self.save_state(checkpoint_config)

        def cost_fn(
            params, *, shots=None, estimator_samples=None, return_variance=False
        ):
            self._evaluation_counter += 1
            self._progress_emitter(
                ProgressEvent.show(
                    self._progress_key,
                    f"Iteration #{self.current_iteration + 1}: Optimising",
                )
            )

            values_map = self._evaluate_cost_param_sets(
                np.atleast_2d(params),
                shots=shots,
                estimator_samples=estimator_samples,
                collect_variance=return_variance,
            )
            losses = np.asarray(list(values_map.values()), dtype=np.float64)
            losses = losses if params.ndim > 1 else losses.item()
            if not return_variance:
                return losses

            var_map = self._map_cost_shot_variances(values_map)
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
        extra_evaluators = optimizer.build_evaluators(self)
        jac_fn = extra_evaluators.get("jac")

        last_grad_norm: float | None = None

        def grad_fn(params):
            nonlocal last_grad_norm

            self._progress_emitter(
                ProgressEvent.show(
                    self._progress_key,
                    f"Iteration #{self.current_iteration + 1}: Computing gradients",
                )
            )

            if jac_fn is not None:
                grads = jac_fn(params)
            else:
                (grads,) = self._evaluate_gradients(params)

            last_grad_norm = float(np.linalg.norm(grads))

            return grads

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
                ProgressEvent.advance(
                    self._progress_key,
                    loss=float(current_loss),
                )
            )

            # Checkpointing
            if checkpoint_config._should_checkpoint(self.current_iteration):
                self.save_state(checkpoint_config)
                last_checkpointed_iteration = self.current_iteration

            if self._cancellation_event and self._cancellation_event.is_set():
                raise ExecutionCancelledError("Cancellation requested by batch.")

            # --- Early stopping ---
            if self._early_stopping is not None:
                reason = self._early_stopping.check(
                    current_loss,
                    grad_norm=last_grad_norm,
                )
                if reason is not None:
                    self._stop_reason = reason
                    self._progress_emitter(
                        ProgressEvent.show(
                            self._progress_key,
                            f"Early stopping triggered: {reason.value}",
                        )
                    )
                    raise StopIteration

            # The scipy implementation of COBYLA interprets the `maxiter` option
            # as the maximum number of function evaluations, not iterations.
            # To provide a consistent user experience, we disable `scipy`'s
            # `maxiter` and manually stop the optimisation from the callback
            # when the desired number of iterations is reached.
            # Counted against the program's own total rather than scipy's per-call
            # ``nit``, so a resumed run stops at the limit instead of restarting it.
            if (
                isinstance(self.optimizer, ScipyOptimizer)
                and self.optimizer.method == ScipyMethod.COBYLA
                and self.current_iteration >= self.max_iterations
            ):
                raise StopIteration

        self._progress_emitter(ProgressEvent.show(self._progress_key, "Finished Setup"))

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
        optimize_kwargs.update(optimizer_kwargs or {})

        resource_start = (
            self.total_device_shots,
            self.total_circuit_count,
            self.total_backend_jobs,
        )
        try:
            with self._install_cancellation_handler():
                try:
                    self.optimize_result = optimizer.optimize(**optimize_kwargs)
                except StopIteration:
                    reason = self._stop_reason.value if self._stop_reason else "Stopped"
                    self.optimize_result = OptimizeResult(
                        x=np.atleast_2d(self._best_params),
                        fun=np.atleast_1d(self._best_loss),
                        nit=self.current_iteration,
                        success=False,
                        message=f"Early stopping: {reason}",
                    )
                except ExecutionCancelledError as exc:
                    # ``KeyboardInterrupt`` is deliberately NOT caught here:
                    # the second Ctrl+C re-raises ``KeyboardInterrupt`` from
                    # the signal handler as the documented hard-abort path,
                    # and intercepting it would defeat that.
                    message = "Cancelled by user"
                    self.optimize_result = OptimizeResult(
                        x=np.atleast_2d(self._best_params),
                        fun=np.atleast_1d(self._best_loss),
                        nit=self.current_iteration,
                        success=False,
                        message=message,
                    )
                    # The pipeline already best-effort-cancelled the in-flight
                    # job when it raised; no redundant call needed here.
                    self._progress_emitter(
                        ProgressEvent.finish(
                            self._progress_key,
                            TerminalStatus.CANCELLED,
                            detail=message,
                        )
                    )
                    raise ExecutionCancelledError(message) from exc
                else:
                    # Keep an optimizer's own verdict; default only where it reports none.
                    self.optimize_result.setdefault("success", True)
                    self.optimize_result.setdefault(
                        "message", "Optimisation converged."
                    )

                    # Set _best_params from final result (source of truth); a
                    # non-finite loss never wins (falls back to the
                    # iteration-tracked best when every final loss is non-finite).
                    x = np.atleast_2d(self.optimize_result.x)
                    best_idx = argmin_finite(self.optimize_result.fun)
                    if best_idx is not None:
                        self._best_params = x[best_idx].copy()
                        self._best_loss = float(
                            np.asarray(self.optimize_result.fun).ravel()[best_idx]
                        )
                    self._final_params = np.atleast_1d(
                        np.asarray(self.optimize_result.x).squeeze()
                    )
        except Exception:
            try:
                checkpoint_last_iteration()
            except Exception:
                logger.warning(
                    "Failed to checkpoint the last iteration of an aborted run.",
                    exc_info=True,
                )
            raise

        self.optimize_result.device_shots_used = (
            self.total_device_shots - resource_start[0]
        )
        self.optimize_result.circuits_used = (
            self.total_circuit_count - resource_start[1]
        )
        self.optimize_result.backend_jobs_used = (
            self.total_backend_jobs - resource_start[2]
        )
        checkpoint_last_iteration()
