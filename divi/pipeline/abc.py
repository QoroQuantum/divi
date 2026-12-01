# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from collections.abc import Hashable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from threading import Event
from typing import Any, Generic, NamedTuple, Protocol, TypeVar, runtime_checkable

import numpy as np
import numpy.typing as npt

from divi.backends import CircuitRunner
from divi.circuits import AxisLabel, MetaCircuit
from divi.circuits._types import ResultFormat
from divi.reporting._events import ProgressEmitter

__all__ = [
    "BundleStage",
    "CostEstimate",
    "ContractViolation",
    "DiviPerformanceWarning",
    "ExpansionResult",
    "NodeKey",
    "PipelineEnv",
    "PipelineResult",
    "PipelineTrace",
    "ResultFormat",
    "StageOutput",
    "SpecStage",
    "Stage",
]

NodeKey = tuple[AxisLabel, ...]  # Batch key: sequence of (axis_name, value) pairs.

MetaCircuitBatch = dict[NodeKey, MetaCircuit]
BranchKey = tuple[AxisLabel, ...]  # Full branch key: (axis_name, value) pairs.
ChildResults = dict[Any, Any]

StageToken = Any

#: Shot-noise variance of one cost value, or the covariance matrix of a tuple of
#: observables.
CostVariance = float | npt.NDArray[np.float64]


@runtime_checkable
class _ScopedStageToken(Protocol):
    """Stage token that can isolate metadata for a downstream-axis group."""

    def scoped_to(
        self, foreign_key: tuple, foreign_axes: AbstractSet[str]
    ) -> StageToken: ...


@dataclass(frozen=True)
class CostEstimate:
    """Sufficient statistics for one sampled scalar cost estimate."""

    mean: float
    variance_of_mean: float
    single_shot_variance: float
    samples_used: int


@dataclass(frozen=True)
class _EstimatorSamplePlan:
    """Validated estimator-sample budgets resolved by parameter-set index."""

    by_param_set: tuple[int, ...]

    @classmethod
    def from_value(
        cls,
        value: int | Sequence[int] | npt.NDArray[np.integer],
        n_param_sets: int,
    ) -> "_EstimatorSamplePlan":
        if isinstance(value, np.ndarray):
            value = value.item() if value.ndim == 0 else value.tolist()
        if isinstance(value, bool):
            raise ValueError("estimator_samples must be a positive integer.")
        if isinstance(value, (int, np.integer)):
            if value <= 0:
                raise ValueError("estimator_samples must be positive.")
            return cls((int(value),) * n_param_sets)
        if not isinstance(value, Sequence):
            raise ValueError(
                "estimator_samples must be a positive integer or a sequence "
                "of positive integers."
            )

        budgets = tuple(value)
        if len(budgets) != n_param_sets:
            raise ValueError(
                "estimator_samples must contain one value per parameter set."
            )
        if any(
            not isinstance(sample_count, (int, np.integer))
            or isinstance(sample_count, bool)
            or sample_count <= 0
            for sample_count in budgets
        ):
            raise ValueError("estimator_samples values must be positive integers.")
        return cls(tuple(map(int, budgets)))

    def resolve(self, param_set: int) -> int:
        """Return the estimator-sample budget for one parameter-set branch."""
        return self.by_param_set[param_set]


class PipelineResult(dict):
    """Pipeline result dict with convenience access for single-result pipelines.

    Behaves exactly like a regular ``dict`` keyed by ``NodeKey`` tuples.
    For the common single-circuit case, use the :attr:`value` property
    instead of ``result[()]``.
    """

    _squeeze: bool = True
    """When ``True`` (default), :attr:`value` squeezes a length-1 expval list to a
    scalar.  Pipelines set this to ``False`` when any source MetaCircuit was built
    with ``_was_multi_obs=True`` (e.g. ``observable=[O]`` was passed explicitly)."""

    @property
    def value(self) -> Any:
        """Return the single result value, unwrapped at the boundary.

        Pipelines store expectation values in a canonical ``list[float]``
        shape indexed by observable position.  This accessor squeezes a
        length-1 list (single-observable expval) to a scalar ``float`` so
        casual callers get the natural shape — mirroring the
        scalar-in/scalar-out symmetry of higher-level programs like
        :class:`~divi.qprog.algorithms.TimeEvolution`.  Probability and
        count dicts pass through unchanged; multi-observable lists are
        returned as-is.

        ``result[()]`` gives the unsqueezed pipeline-internal form, but only
        when the spec stage's ``reduce`` collapses its own axis (which the
        built-in spec stages do for single-circuit batches).  Custom spec
        stages must mirror that behaviour; if they do not, the result will
        not have a ``()`` key.  ``evaluate()`` returns
        ``{param_set_idx: value}`` where ``value`` is the unsqueezed form
        (e.g. ``[1.0]`` for a single expectation value, not ``1.0``).

        When the source MetaCircuit was constructed with
        ``_was_multi_obs=True`` (e.g. the user wrote ``observable=[O]``),
        the pipeline disables the squeeze and a length-1 list is returned
        as-is.

        Raises:
            ValueError: If the result contains more than one key.
        """
        if len(self) != 1:
            raise ValueError(
                f".value requires exactly one result key, got {len(self)}. "
                f"Keys: {list(self.keys())}. "
                f"Use result[key] to access specific results."
            )
        raw = next(iter(self.values()))
        if self._squeeze and np.ndim(raw) > 0 and len(raw) == 1:
            return raw[0]
        return raw


InT = TypeVar("InT")  # Generic input type consumed by Stage.expand.

OutT = TypeVar("OutT")  # Generic output type produced by Stage.expand.


@dataclass(frozen=True)
class ExpansionResult:
    """Bundle-stage expansion output."""

    batch: MetaCircuitBatch
    stage_name: str | None = None
    """Stage name attached by planner for forward-pass traceability."""


class StageOutput(NamedTuple, Generic[OutT]):
    """Complete, cacheable output of one stage expansion."""

    batch: OutT
    token: StageToken = None


@dataclass(frozen=True)
class PipelineTrace:
    """Forward-pass pipeline trace for fan-out verification before execution."""

    initial_batch: MetaCircuitBatch
    """The batch of MetaCircuits before any stage expansion."""

    final_batch: MetaCircuitBatch
    """The fully-expanded batch after all stages have run."""

    stage_expansions: tuple[ExpansionResult, ...]
    """Per-stage expansion results, one entry per BundleStage in expand order."""

    stage_tokens: tuple[StageToken, ...]
    """Per-stage opaque tokens returned by each BundleStage's expand."""

    env_artifacts: dict[str, Any] = field(default_factory=dict)
    """Measurement artifacts (``ham_ops``, ``per_group_shots``) reconstructed
    from the final batch for backend submission and dry-run reporting."""


@dataclass
class PipelineEnv:
    """Per-run context for the circuit pipeline.

    The client passes the backend and any stage-specific data
    when constructing the env for a pipeline run.
    """

    backend: CircuitRunner
    """Backend used to run circuits (e.g. simulator or cloud service)."""

    param_sets: (
        Sequence[Sequence[float]] | npt.NDArray[np.floating] | npt.NDArray[np.integer]
    ) = ((),)
    """Parameter sets for binding — strictly 2D (list-of-lists or 2D ndarray).

    Defaults to one set with no free parameters, which is the shape a
    parameter-free circuit needs: the default must satisfy the 2D contract, or a
    program that never supplies parameters (and any dry run of one) fails inside
    :class:`~divi.pipeline.stages.ParameterBindingStage` rather than binding
    nothing.
    """

    feature_batch: npt.NDArray[np.floating] | None = None
    """Classical feature batch for the data axis, shape ``(n_samples, n_data)``.
    Read by :class:`~divi.pipeline.stages.DataBindingStage`; ``None`` otherwise."""

    labels: npt.NDArray[np.floating] | None = None
    """Optional per-sample supervised targets, shape ``(n_samples,)``, aligned
    with ``feature_batch``. Read by :class:`~divi.pipeline.stages.DataBindingStage`."""

    artifacts: dict = field(default_factory=dict)
    """Mutable output dict populated during execution (e.g. ``circuit_count``)."""

    _progress_emitter: ProgressEmitter | None = field(
        default=None, init=False, repr=False
    )
    _progress_key: Hashable | None = field(default=None, init=False, repr=False)

    cancellation_event: Event | None = None
    """Threading event signalling cancellation (set by ProgramEnsemble)."""

    rng: np.random.Generator | None = None
    """Random generator for stochastic stage decisions (e.g. ``weighted_random``
    shot allocation or random shadows). Programs pass their own generator, seeded
    by the program's ``seed``. When ``None``, stages that need randomness
    construct a fresh, unseeded generator, which means they are not
    reproducible."""

    evaluation_counter: int = 0
    """Index of the current optimizer evaluation, bumped once per cost call.
    Stochastic spec stages (e.g. QDrift) seed deterministically from it so the
    cost and metric pipelines sample the same batch within one evaluation."""

    base_seed: int | None = None
    """Fixed per-program entropy for unseeded stochastic stages. Combined with
    ``evaluation_counter`` it gives a stable-within-evaluation seed even when no
    explicit strategy seed is set, so the cost and metric pipelines still agree."""

    shots_override: int | None = None
    """Per-evaluation shot budget overriding ``backend.shots`` without mutating
    the immutable backend. Read via :attr:`effective_shots`; set by callers that
    drive an adaptive shot count (e.g. QUIVER's ``M``-adaptivity). ``None`` falls
    back to the backend's configured shots."""

    estimator_samples: _EstimatorSamplePlan | None = None
    """Validated weighted-random estimator samples by parameter set.

    Unlike :attr:`shots_override`, each value is a total random-operator sample
    budget that the measurement stage distributes across observable groups.
    """

    collect_variance: bool = False
    """When ``True``, measurement stages also estimate the shot-noise variance of
    each cost value from raw counts and write it to ``artifacts['cost_variance']``
    (``{param_set_idx: variance}``); a tuple of several observables gets their
    covariance matrix. Off by default — the estimate costs nothing extra in
    circuits but adds a small classical post-processing pass."""

    axes_to_preserve: tuple[str, ...] = ()
    """Stage axes that should not be reduced away. Advanced callers use this
    when they need branch-level results after normal downstream reductions."""

    def _bind_progress(
        self,
        progress_emitter: ProgressEmitter | None,
        progress_key: Hashable | None,
    ) -> None:
        """Bind internal reporting transport for this pipeline run."""
        self._progress_emitter = progress_emitter
        self._progress_key = progress_key

    @property
    def effective_shots(self) -> int:
        """The shot budget to use for this run.

        Returns :attr:`shots_override` when set, otherwise the backend's
        configured ``shots``.
        """
        return int(
            self.shots_override
            if self.shots_override is not None
            else self.backend.shots
        )


class ContractViolation(ValueError):
    """Raised when a program does not meet what a stage, optimizer or metric
    requires of it."""


class DiviPerformanceWarning(UserWarning):
    """Emitted when a pipeline configuration is known to be slow.

    Raised from :class:`~divi.pipeline.CircuitPipeline` at construction
    time for configurations that are legal but suboptimal (e.g. exhaustive
    QuEPP sampling, ParameterBindingStage placed before QEMStage).
    Suppress by passing ``suppress_performance_warnings=True`` to the
    pipeline constructor, or by filtering on this class at module level.
    """


class Stage(ABC, Generic[InT, OutT]):
    """Abstract base for pipeline stages."""

    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def axis_name(self) -> str:
        """Axis name introduced by this stage."""
        return self._name

    @property
    def volatile(self) -> bool:
        """Whether this stage's output must be recomputed on every forward pass
        (rather than reused from cache), invalidating reuse from this point on."""
        return False

    def is_volatile_for(self, env: "PipelineEnv") -> bool:
        """Whether this stage must be recomputed for the current environment."""
        return self.volatile

    def cache_key_extras(self, env: "PipelineEnv") -> tuple[Hashable, ...]:
        """Hashable env inputs that this stage reads during :meth:`expand`.

        The forward-pass cache is keyed on the initial spec, the list of
        stage instances, and the tuple returned by each stage's
        ``cache_key_extras``.  Override this method to declare any live env
        state your stage reads during ``expand`` (for example
        ``env.backend.shots`` when shot allocation depends on the budget, or
        ``env.evaluation_counter`` for per-evaluation stochastic sampling).
        Values not listed here won't trigger cache invalidation when they
        change.  The return value must be hashable; defaults to an empty tuple.
        """
        return ()

    def validate(self, before: Sequence["Stage"], after: Sequence["Stage"]) -> None:
        """Check this stage's position in the pipeline.

        Called by :class:`~divi.pipeline.CircuitPipeline` at construction
        time after structural validation.  Override to inspect neighbouring
        stages and either:

        * raise :class:`~divi.pipeline.abc.ContractViolation` if
          preconditions are not met, or
        * emit :class:`~divi.pipeline.DiviPerformanceWarning` for
          legal-but-slow configurations (e.g. expensive internal options,
          known-bad neighbouring stages).  Suppressed at the pipeline level
          via ``CircuitPipeline(..., suppress_performance_warnings=True)``.

        Args:
            before: Stages before this one in expand order.
            after: Stages after this one in expand order.
        """

    @abstractmethod
    def expand(self, batch: InT, env: PipelineEnv) -> StageOutput[OutT]:
        """Transform input and return all cacheable outputs and effects."""
        ...

    def dry_expand(self, batch: InT, env: PipelineEnv) -> StageOutput[OutT]:
        """Analytic forward pass for dry runs.

        Must emit a batch with the **same shape** as :meth:`expand` (same keys,
        same ``len(circuit_bodies)``, same ``len(measurement_qasms)``) and an
        ``introspect``-compatible token, but **without** generating expensive
        per-item content (DAG deep-copies, QASM strings, classical simulations).

        The default implementation falls back to :meth:`expand`, so stages that
        cannot skip circuit generation keep working unchanged.

        **Shared-reference contract.** Overriding implementations commonly
        emit the same DAG object across multiple tagged entries in
        ``meta.circuit_bodies`` (true of every built-in dry path today).
        Consumers may read those DAGs freely, but **must not mutate them
        in place** — a mutation on one entry would leak across sibling
        branches.  :class:`~divi.pipeline.CircuitPipeline` enforces this
        by demoting such a stage to its real :meth:`expand` whenever a
        downstream stage declares ``consumes_dag_bodies=True`` and has
        not overridden ``dry_expand``; a
        :class:`~divi.pipeline.DiviPerformanceWarning` is emitted naming
        both stages.  The dry-run circuit count stays correct either way —
        only the analytic speedup is forfeited for the affected stage.
        """
        return self.expand(batch, env)

    @abstractmethod
    def reduce(
        self, results: ChildResults, env: PipelineEnv, token: StageToken
    ) -> ChildResults:
        """Transform results in the backward pass using the forward-pass token."""
        ...

    def introspect(
        self, batch: MetaCircuitBatch, env: PipelineEnv, token: StageToken
    ) -> dict[str, Any]:
        """Return stage-specific metadata for dry-run reporting.

        Override in subclasses to provide richer introspection data.
        Called by the dry-run tool after ``expand`` with the post-expand
        batch, the pipeline env, and the stage's token.
        """
        return {}


class SpecStage(Stage[InT, MetaCircuitBatch], ABC):
    """First stage in every pipeline: converts an arbitrary spec into a keyed MetaCircuit batch.

    Examples:
        - ``CircuitSpecStage``: wraps one or more pre-built ``MetaCircuit``
          instances into a batch (by position or by name).
        - ``TrotterSpecStage``: takes a Hamiltonian and decomposes it into one
          or more ``MetaCircuit`` entries via a trotterization factory.
    """

    @abstractmethod
    def expand(self, batch: InT, env: PipelineEnv) -> StageOutput[MetaCircuitBatch]:
        """Transform input (e.g. Hamiltonian) into a keyed batch of MetaCircuits."""
        ...

    def reduce(
        self, results: ChildResults, env: PipelineEnv, token: StageToken
    ) -> ChildResults:
        """Identity by default; override if this stage reduces results."""
        return results


class BundleStage(Stage[MetaCircuitBatch, MetaCircuitBatch], ABC):
    """Abstract stage that transforms a keyed MetaCircuit batch.

    Subclasses declare two orthogonal contracts via class properties:

    - :attr:`handles_measurement` — this stage emits measurement QASMs and
      records ``result_format`` on each circuit.
    - :attr:`consumes_dag_bodies` — this stage reads (and typically mutates)
      ``meta.circuit_bodies`` during ``expand``.
    """

    @property
    def handles_measurement(self) -> bool:
        """Whether this stage sets up measurement circuits and result format.

        Pipelines must contain at least one stage with this property True.
        """
        return False

    @property
    def consumes_dag_bodies(self) -> bool:
        """Whether this stage reads ``meta.circuit_bodies`` during ``expand``.

        Default ``True`` — the safe assumption. Override with ``False`` on
        stages that only inspect measurement/observable metadata
        (e.g. :class:`~divi.pipeline.stages.MeasurementStage`).
        Used by
        :class:`~divi.pipeline.stages.ParameterBindingStage` to decide
        whether it can stay on the fast QASM-template render path.
        """
        return True

    @abstractmethod
    def expand(
        self, batch: MetaCircuitBatch, env: PipelineEnv
    ) -> StageOutput[MetaCircuitBatch]:
        """Transform keyed MetaCircuit batch and return expansion lineage plus token."""
        ...

    def reduce(
        self, results: ChildResults, env: PipelineEnv, token: StageToken
    ) -> ChildResults:
        """Identity by default; override if this stage reduces results."""
        return results

    def _estimate_cost_variance(
        self,
        raw: ChildResults,
        batch: MetaCircuitBatch,
        token: StageToken,
    ) -> dict[tuple, CostVariance] | None:
        """Estimate cost variance when this stage owns measurement semantics."""
        return None
