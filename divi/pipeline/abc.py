# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from threading import Event
from typing import TYPE_CHECKING, Any, ClassVar, Generic, NamedTuple, TypeVar, cast

import numpy as np
import numpy.typing as npt

from divi.backends import CircuitRunner
from divi.circuits import AxisLabel, MetaCircuit
from divi.circuits._types import ResultFormat
from divi.reporting._events import ProgressEmitter

if TYPE_CHECKING:
    from divi.pipeline._chain import _Groups, _Operation

__all__ = [
    "BundleStage",
    "ChildResults",
    "CostEstimate",
    "ContractViolation",
    "DiviPerformanceWarning",
    "ExpansionResult",
    "GroupResults",
    "NodeKey",
    "PipelineEnv",
    "PipelineResult",
    "PipelineTrace",
    "ResultFormat",
    "StageOutput",
    "SpecStage",
    "Stage",
    "average_values",
]

PARAM_SET_AXIS = "param_set"
OBS_GROUP_AXIS = "obs_group"

NodeKey = tuple[AxisLabel, ...]  # Sequence of (axis_name, value) pairs.

MetaCircuitBatch = dict[NodeKey, MetaCircuit]
#: Results keyed by node key.
ChildResults = dict[Any, Any]
#: One group's values as a stage's ``reduce`` receives them, keyed by their label
#: on the stage's axis (``None`` for a value without it).
GroupResults = Mapping[Any, Any]

StageToken = Any

#: Shot-noise variance of one cost value, or the covariance matrix of a tuple of
#: observables.
CostVariance = float | npt.NDArray[np.float64]


@dataclass(frozen=True)
class CostEstimate:
    """Sufficient statistics for one sampled scalar cost estimate."""

    mean: float
    """Sample mean of the estimate."""

    variance_of_mean: float
    """Variance of :attr:`mean`."""

    single_shot_variance: float
    """Variance of one sample."""

    samples_used: int
    """Number of samples behind the estimate."""


def _resolve_estimator_samples(
    value: int | Sequence[int] | npt.NDArray[np.integer],
    n_param_sets: int,
) -> tuple[int, ...]:
    """Validate estimator-sample budgets into one positive count per parameter set.

    An integer is broadcast to every set.

    Raises:
        ValueError: If a count is not a positive integer or the length is not
            ``n_param_sets``.
    """
    if isinstance(value, np.ndarray):
        value = value.item() if value.ndim == 0 else value.tolist()
    if isinstance(value, bool):
        raise ValueError("estimator_samples must be a positive integer.")
    if isinstance(value, (int, np.integer)):
        if value <= 0:
            raise ValueError("estimator_samples must be positive.")
        return (int(value),) * n_param_sets
    if not isinstance(value, Sequence):
        raise ValueError(
            "estimator_samples must be a positive integer or a sequence "
            "of positive integers."
        )

    budgets = tuple(value)
    if len(budgets) != n_param_sets:
        raise ValueError("estimator_samples must contain one value per parameter set.")
    if any(
        not isinstance(sample_count, (int, np.integer))
        or isinstance(sample_count, bool)
        or sample_count <= 0
        for sample_count in budgets
    ):
        raise ValueError("estimator_samples values must be positive integers.")
    return tuple(map(int, budgets))


def _read_param_set_index(key: NodeKey) -> int:
    """The ``param_set`` label's value in ``key``; ``0`` for a key without one."""
    return cast(int, next((value for axis, value in key if axis == PARAM_SET_AXIS), 0))


def average_values(values: Sequence[Any]) -> Any:
    """The mean of a group's values, for a stage's ``reduce`` to combine its results.

    Scalars are averaged arithmetically, and per-observable lists of equal
    length element-wise, so each observable keeps its mean. Histograms
    (``PROBS`` / ``COUNTS`` bitstring dicts) are averaged over the union of
    their bitstrings, a bitstring missing from one histogram counting as zero
    there.

    Example::

        >>> average_values([1.0, 3.0])
        2.0
        >>> average_values([[1.0, 5.0], [3.0, 7.0]])
        [2.0, 6.0]
        >>> average_values([{'00': 0.6, '11': 0.4}, {'00': 0.8}])
        {'00': 0.7, '11': 0.2}
    """
    if isinstance(values[0], Mapping):
        keys = dict.fromkeys(key for value in values for key in value)
        return {
            key: sum(value.get(key, 0.0) for value in values) / len(values)
            for key in keys
        }
    return np.mean(np.asarray(values, dtype=float), axis=0).tolist()


class PipelineResult(dict):
    """Pipeline result dict with convenience access for single-result pipelines.

    Behaves exactly like a regular ``dict`` keyed by ``NodeKey`` tuples.
    For the common single-circuit case, use the :attr:`value` property
    instead of ``result[()]``.
    """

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
        built-in spec stages do for single-circuit batches); a spec stage with
        no ``reduce`` leaves its axis in the key, so there is no ``()`` key.
        ``evaluate()`` returns ``{param_set_idx: value}`` where ``value`` is
        the unsqueezed form (e.g. ``[1.0]`` for a single expectation value,
        not ``1.0``).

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
        if np.ndim(raw) > 0 and len(raw) == 1:
            return raw[0]
        return raw

    def group_by_param_set(self) -> dict[int, Any]:
        """The results keyed by parameter-set index, in index order.

        A key with no ``param_set`` label belongs to set ``0``.

        Raises:
            ContractViolation: If two results belong to one parameter set, as
                when an axis was preserved; use :meth:`group_by_branch_and_param_set`.
        """
        by_param_set: dict[int, Any] = {}
        for branch, per_set in self.group_by_branch_and_param_set().items():
            for idx, value in per_set.items():
                if idx in by_param_set:
                    raise ContractViolation(
                        f"Several results belong to parameter set {idx}, "
                        f"including those of branch {branch!r}; group them with "
                        "group_by_branch_and_param_set instead."
                    )
                by_param_set[idx] = value
        return dict(sorted(by_param_set.items()))

    def group_by_branch_and_param_set(self) -> dict[NodeKey, dict[int, Any]]:
        """The results grouped by their key without the ``param_set`` label, then
        keyed by parameter-set index in index order.

        A key with no ``param_set`` label belongs to set ``0``.

        Raises:
            ContractViolation: If a branch holds two results for one set.
        """
        grouped: dict[NodeKey, dict[int, Any]] = {}
        for key, value in self.items():
            idx = _read_param_set_index(key)
            branch = tuple(label for label in key if label[0] != PARAM_SET_AXIS)
            if idx in grouped.setdefault(branch, {}):
                raise ContractViolation(
                    f"Branch {branch!r} holds two results for parameter set {idx}."
                )
            grouped[branch][idx] = value
        return {
            branch: dict(sorted(per_set.items())) for branch, per_set in grouped.items()
        }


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
    """The expanded output batch."""

    token: StageToken = None
    """Data :meth:`Stage.reduce` receives for this expansion."""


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

    def select_input_batch(self, idx: int) -> MetaCircuitBatch:
        """The batch the bundle stage at position ``idx`` of the pipeline received."""
        return self.initial_batch if idx == 1 else self.stage_expansions[idx - 2].batch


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

    _progress: tuple[ProgressEmitter, Hashable] | None = field(
        default=None, init=False, repr=False
    )

    _shares_repeated_circuits: bool = field(default=False, init=False, repr=False)
    """Whether a circuit that differs from another only in its parameter set is
    submitted once, both rows reading its result."""

    cancellation_event: Event = field(default_factory=Event)
    """Threading event signalling cancellation (set by Ctrl+C or a
    ProgramEnsemble)."""

    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    """Random generator for stochastic stage decisions (e.g. ``weighted_random``
    shot allocation or random shadows). Programs pass their own generator, seeded
    by the program's ``seed``; the default is unseeded, so a pipeline run without
    one is not reproducible."""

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

    estimator_samples: tuple[int, ...] | None = None
    """One positive weighted-random sample budget per parameter set; its length
    matches ``param_sets``.

    Unlike :attr:`shots_override`, each value is a total random-operator sample
    budget that the measurement stage distributes across observable groups.
    """

    collect_variance: bool = False
    """When ``True``, the run also estimates each result's shot-noise variance
    from raw counts, propagated through the stages after the measurement, and
    writes it to ``artifacts['cost_variance']`` (``{result_key: variance}``,
    keyed as the results are); a result of several numbers gets their
    covariance matrix. It is ``nan``, with a warning, where it cannot be
    propagated. Off by default; it adds no circuits."""

    axes_to_preserve: tuple[str, ...] = ()
    """Stage axes that should not be reduced away. Advanced callers use this
    when they need branch-level results after normal downstream reductions."""

    def __post_init__(self) -> None:
        if self.estimator_samples is None:
            return
        if not isinstance(self.estimator_samples, tuple):
            raise TypeError(
                "estimator_samples must be a tuple with one budget per parameter set."
            )
        self.estimator_samples = _resolve_estimator_samples(
            self.estimator_samples, len(self.param_sets)
        )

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


def _select_item_entry(
    stage: "Stage", token: StageToken, labels: NodeKey, input_axes: AbstractSet[str]
) -> Any:
    """``token``'s entry for the input item of ``stage`` that a result with
    ``labels`` descends from: those of its labels on the stage's input axes.

    Raises:
        ContractViolation: If ``token`` has no entry for the item.
    """
    item = tuple(label for label in labels if label[0] in input_axes)
    if item not in token:
        raise ContractViolation(
            f"{type(stage).__name__} has no token entry for the input item of "
            f"result {labels!r}; known items: {list(token)!r}."
        )
    return token[item]


def _list_token_axes(stage: "Stage", token: StageToken) -> frozenset[str]:
    """The axes of the input items ``token`` has entries for: the stage's input
    axes for a stage with ``tokens_by_item``, none otherwise."""
    if not stage.tokens_by_item:
        return frozenset()
    return frozenset(axis for item in token for axis, _ in item)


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

    tokens_by_item: ClassVar[bool] = False
    """Whether :meth:`expand` returns a token mapping each input item's label to
    that item's entry, so :meth:`reduce` receives the entry rather than the whole
    token. An item label is the key of an input circuit as this stage saw it: the
    node key then the body tag it was handed, as it appears in the stage's input
    batch."""

    preserves_adjoint: ClassVar[bool] = False
    """Whether the stage leaves the circuits' dependence on their parameters as the
    backend sees it, so the backend may differentiate them itself. A stage that
    rewrites circuits keeps ``False``; a subclass that does so sets it again."""

    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        """Stage name."""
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
        ``meta.circuit_bodies``, as every built-in dry path does.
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

    def reduce(
        self,
        results: GroupResults,
        env: PipelineEnv,
        token: StageToken,
        *,
        key: Mapping[str, Any],
    ) -> Any:
        """One group's reduced value. Define it to have the pipeline group this
        stage's results and call it once per group.

        Args:
            results: The group's values, by their value on this stage's axis, in
                arrival order.
            env: Pipeline environment.
            token: The stage's token, or its entry for the group's input item
                when :attr:`tokens_by_item` is set.
            key: The group's value on every other axis its results carry, by
                axis name, such as its parameter set under ``"param_set"``.
        """
        raise NotImplementedError(f"{type(self).__name__} defines no reduce.")

    def _build_operations(
        self, groups: "_Groups", token: StageToken, env: PipelineEnv
    ) -> "list[_Operation] | None":
        """The operations, applied in turn, that :meth:`reduce` amounts to on
        ``groups``.

        ``None``, or raising ``_DenseOnly``, has the pipeline call :meth:`reduce`
        as written, group by group, as it does for any stage without operations
        of its own. A subclass that overrides :meth:`reduce` is never given these
        operations.
        """
        return None

    def reject_derivative(self, env: PipelineEnv) -> None:
        """Raise a :class:`ContractViolation` if a run of this stage in ``env`` has
        no derivative, before any circuit is submitted. Accepts every run by
        default."""

    def reject_curvature(self, env: PipelineEnv) -> None:
        """Raise a :class:`ContractViolation` if a run of this stage in ``env`` has
        a gradient but no Hessian, before any circuit is submitted. Accepts every
        run by default."""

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

    def _estimate_cost_variance(
        self,
        raw: ChildResults,
        batch: MetaCircuitBatch,
        row_node: Mapping[NodeKey, NodeKey],
        row_plans: Mapping[NodeKey, Any],
    ) -> dict[tuple[NodeKey, ...], CostVariance] | None:
        """Estimate cost variance when this stage owns measurement semantics:
        independent blocks, each keyed by the cost keys it covers and holding
        their joint covariance.

        ``row_node`` maps each raw branch key to its node's key in ``batch``;
        ``row_plans`` maps it to the entry's plan for the branch's parameter set.
        """
        return None
