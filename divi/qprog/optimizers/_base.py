# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import copy
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Self

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, BeforeValidator, ConfigDict, PlainSerializer
from scipy.optimize import OptimizeResult

from divi.qprog._early_stopping import StopReason
from divi.qprog.checkpointing.names import OPTIMIZER_STATE_FILE
from divi.qprog.checkpointing.read import load_checkpoint_model
from divi.qprog.checkpointing.write import atomic_write

if TYPE_CHECKING:
    from divi.pipeline import CircuitPreprocessor
    from divi.qprog.variational_quantum_algorithm import VariationalQuantumAlgorithm


def argmin_finite(values: npt.ArrayLike) -> int | None:
    """Index of the smallest finite entry, or ``None`` if every entry is non-finite.

    Keeps a NaN/inf loss from being selected as the best parameter set.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    finite = np.isfinite(arr)
    if not finite.any():
        return None
    return int(np.argmin(np.where(finite, arr, np.inf)))


def build_unconverged_result(
    x: Any,
    fun: npt.ArrayLike | None,
    nit: int,
    *,
    stop_reason: StopReason | None = None,
    message: str = "Optimisation terminated: reached max_iterations.",
    **fields: Any,
) -> OptimizeResult:
    """The result of a run that ended without a convergence test passing.

    Without a ``stop_reason``, a ``fun`` holding no finite cost, or ``None`` for
    none recorded, gets :attr:`StopReason.NON_FINITE`.
    """
    fun = np.atleast_1d(np.asarray(fun, dtype=np.float64))
    if stop_reason is None and not np.isfinite(fun).any():
        stop_reason = StopReason.NON_FINITE
        message = (
            f"Optimisation failed: no finite cost value was observed in {nit} "
            "iterations."
        )
    if stop_reason is not None:
        fields["stop_reason"] = stop_reason
    return OptimizeResult(
        x=x, fun=fun, nit=nit, success=False, message=message, **fields
    )


class Optimizer(ABC):
    """
    Abstract base class for all optimizers.

    .. warning::
        **Thread Safety**: Optimizer instances are **not thread-safe**. They maintain
        internal state (e.g., current population, iteration count, RNG state) that changes
        during optimisation.

        Do **not** share a single `Optimizer` instance across multiple `QuantumProgram`
        instances or threads running in parallel. Doing so will lead to race conditions,
        corrupted state, and potential crashes.

        If you need to use the same optimizer configuration for multiple programs,
        create a separate instance for each program. You can call
        :meth:`copy` to create a fresh copy with the same configuration.
    """

    @property
    @abstractmethod
    def n_param_sets(self) -> int:
        """
        Returns the number of parameter sets the optimizer can handle per optimisation run.
        Returns:
            int: Number of parameter sets.
        """
        raise NotImplementedError("This method should be implemented by subclasses.")

    @abstractmethod
    def optimize(
        self,
        cost_fn: Callable[[npt.NDArray[np.float64]], float | npt.NDArray[np.float64]],
        initial_params: npt.NDArray[np.float64] | None = None,
        callback_fn: Callable[[OptimizeResult], Any] | None = None,
        **kwargs,
    ) -> OptimizeResult:
        """Optimise the given cost function starting from initial parameters.

        Parameters:
            cost_fn: The cost function to minimise.
            initial_params: Initial parameters for the optimisation.
            callback_fn: Function called after each iteration with an OptimizeResult object.
            **kwargs: Additional keyword arguments for the optimizer:

                - max_iterations (int, optional): Iterations to run in this call.
                  The caller subtracts whatever a previous run already spent, so a
                  resumed optimisation receives only what is left. Defaults to
                  10; :class:`~divi.qprog.optimizers.ScipyOptimizer` runs
                  without a limit.
                - rng (np.random.Generator, optional): Passed to every optimizer;
                  stochastic optimizers draw from it. Defaults to a new
                  generator if not provided.
                - jac (Callable, optional): The program's gradient, used by
                  gradient-based optimizers. Defaults to None.
                - value_and_jac (Callable, optional): The program's loss and
                  gradient together, ``params -> (loss, gradient)``, from one
                  evaluation. Absent when the optimizer's own evaluators
                  supply ``jac``; an optimizer that evaluates both at every
                  point may use it in place of ``cost_fn`` and ``jac``.
                - Evaluators returned by :meth:`build_evaluators` arrive as
                  further keyword arguments.

        Returns:
            OptimizeResult whose ``x`` is the single best parameter set as a 1-D
            array of shape ``(n_params,)``. (The per-iteration ``callback_fn``
            receives a 2-D ``x`` of shape ``(n_param_sets, n_params)``; only the
            final result is 1-D.) ``success`` is ``True`` only when a convergence
            test passed, and ``stop_reason`` carries a
            :class:`~divi.qprog.StopReason` when the run ended early or failed.
            A ``StopIteration`` raised by ``callback_fn`` propagates.
        """
        raise NotImplementedError("This method should be implemented by subclasses.")

    @abstractmethod
    def reset(self) -> None:
        """Reset the optimizer's internal state to allow fresh optimisation runs.

        Clears any state accumulated during previous optimisation runs, allowing
        the optimizer to be reused for new optimisation problems without creating
        a new instance.
        """
        raise NotImplementedError("This method should be implemented by subclasses.")

    @property
    def has_resume_state(self) -> bool:
        """Whether a run left state that the next :meth:`optimize` continues from."""
        return False

    def validate_program(self, program: "VariationalQuantumAlgorithm") -> None:
        """Check that this optimizer can be applied to ``program``.

        Called at the start of
        :meth:`~divi.qprog.VariationalQuantumAlgorithm.run`, before
        any optimisation, and by a dry run, so an incompatible optimizer/program
        pairing fails loudly and early. The base implementation accepts any program; override
        to raise when the optimizer's requirements are not met.
        """

    def build_evaluators(
        self, program: "VariationalQuantumAlgorithm"
    ) -> dict[str, Callable[[npt.NDArray[np.float64]], Any]]:
        """Extra per-run evaluators this optimizer needs from the program.

        Called once by the variational algorithm before optimisation. The
        returned mapping may override ``"jac"`` or add another optimizer-specific
        evaluator such as ``"metric_fn"`` or ``"shift_rule"``. Keys absent from
        the mapping fall back to the algorithm's defaults. The base implementation
        needs nothing extra and returns ``{}``.
        """
        return {}

    def preprocessors(
        self, program: "VariationalQuantumAlgorithm"
    ) -> tuple["CircuitPreprocessor", ...]:
        """Routines this optimizer drives alongside the program's own.

        A natural-gradient optimizer measures a metric, which is a pipeline the run
        submits just like the cost pipeline — so the program folds these into its
        :meth:`~divi.qprog.QuantumProgram._preprocessors`, and anything reading that
        (a dry run, say) sees every routine the run will submit. The base optimizer
        drives none.
        """
        return ()

    def copy(self) -> Self:
        """Return a fresh instance with the same configuration and no accumulated
        run state.

        The default deep-copies the optimizer, which is correct for the stateless
        optimizers whose only attributes are configuration; optimizers that
        accumulate per-run state override this to rebuild from configuration alone.

        .. tip::
            Use this when preparing a batch of programs that will run in parallel.
            Optimizer instances are not thread-safe (see the class warning); give
            each program its own ``optimizer.copy()`` to avoid state contamination.
        """
        return copy.deepcopy(self)

    def _resolve_max_iterations(self, kwargs: dict[str, Any]) -> int:
        """Pop ``max_iterations`` (default 10, the programs' default); reject
        values < 1, since zero steps evaluate nothing."""
        max_iterations = kwargs.pop("max_iterations", 10)
        if max_iterations < 1:
            raise ValueError(
                f"max_iterations must be >= 1, got {max_iterations}; "
                "the optimisation loop performs no evaluation with zero steps."
            )
        return max_iterations


def _build_array_field(
    dtype: type[np.generic], kinds: str
) -> tuple[BeforeValidator, PlainSerializer]:
    """Validators that read a ``dtype`` array of numpy ``kinds`` from lists and
    write it back."""

    def validate(value: Any) -> npt.NDArray:
        array = np.asarray(value)
        if array.size and array.dtype.kind not in kinds:
            raise ValueError(f"expected an array of {np.dtype(dtype).name} values")
        return array.astype(dtype)

    return (
        BeforeValidator(validate),
        PlainSerializer(lambda array: array.tolist(), return_type=list),
    )


#: A float array field, written to JSON as nested lists.
FloatArray = Annotated[npt.NDArray[np.float64], *_build_array_field(np.float64, "iuf")]
#: An integer array field, written to JSON as nested lists.
IntArray = Annotated[npt.NDArray[np.int64], *_build_array_field(np.int64, "iu")]


class OptimizerState(BaseModel):
    """A checkpointed optimizer: its constructor configuration, plus the run
    state each subclass declares."""

    model_config = ConfigDict(
        ser_json_inf_nan="constants", arbitrary_types_allowed=True
    )

    config: dict[str, Any]


#: Every :class:`CheckpointableOptimizer` subclass by name, for loading checkpoints.
_CHECKPOINTABLE_OPTIMIZERS: dict[str, type["CheckpointableOptimizer"]] = {}


class CheckpointableOptimizer(Optimizer):
    """An optimizer that can persist and restore its state mid-run.

    Only a program driven by one of these accepts a ``checkpoint_dir``. Each
    subclass is registered under its class name, which checkpoints record.
    A subclass names its :class:`OptimizerState` model in ``_state_model`` and
    keeps its run state in ``_state``, an instance of it set by each completed
    iteration.
    """

    _state_model: ClassVar[type[OptimizerState]]
    _state: Any = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _CHECKPOINTABLE_OPTIMIZERS[cls.__name__] = cls

    @abstractmethod
    def get_config(self) -> dict[str, Any]:
        """Constructor keyword arguments that rebuild this optimizer."""

    @property
    def has_resume_state(self) -> bool:
        """Whether a run left state that the next ``optimize`` continues from."""
        return self._state is not None

    def reset(self) -> None:
        """Clear the run state, so the next ``optimize`` starts fresh."""
        self._state = None

    def copy(self) -> Self:
        """A fresh optimizer rebuilt from its configuration, without run state."""
        return type(self)(**self.get_config())

    def _export_state(self) -> OptimizerState:
        """This optimizer's checkpoint state.

        Raises:
            RuntimeError: If no optimisation has run yet.
        """
        if self._state is None:
            raise RuntimeError(
                f"Cannot save checkpoint: {type(self).__name__} has not completed "
                "an iteration."
            )
        return self._state.model_copy(update={"config": self.get_config()})

    def _import_state(self, state: Any) -> None:
        """Restore the run state held in ``state``, a ``_state_model``."""
        self._state = state

    def save_state(self, checkpoint_dir: Path | str) -> None:
        """Save the optimizer's configuration and run state to ``checkpoint_dir``.

        Raises:
            RuntimeError: If no optimisation has run yet.
        """
        state = self._export_state()
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        atomic_write(
            checkpoint_path / OPTIMIZER_STATE_FILE, state.model_dump_json(indent=2)
        )

    @classmethod
    def load_state(cls, checkpoint_dir: Path | str) -> Self:
        """Build an optimizer with the state saved in ``checkpoint_dir``.

        Raises:
            CheckpointNotFoundError: If the checkpoint file does not exist.
            CheckpointCorruptedError: If the checkpoint file is invalid.
        """
        state = load_checkpoint_model(
            Path(checkpoint_dir) / OPTIMIZER_STATE_FILE,
            cls._state_model,
            error_context=cls.__name__,
        )
        optimizer = cls(**state.config)
        optimizer._import_state(state)
        return optimizer
