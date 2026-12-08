# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import logging
import math
import warnings
from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from copy import copy
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np
import numpy.typing as npt
from qiskit import QuantumCircuit

from divi.backends._cancellation import _funnel_sigint_to
from divi.circuits import MetaCircuit
from divi.exceptions import VJPUnavailableError
from divi.hamiltonians.trotterization import ExactTrotterization
from divi.reporting._events import ShowEvent

from ._compilation import (
    _insert_unmeasured_rows,
    _list_item_labels,
    _map_rows_to_nodes,
    batch_lineage,
    reject_colliding_body_tags,
)
from ._execution import (
    _default_execute_fn,
    _execute_incremental,
    _execute_vjp,
    _measurement_artifacts,
    _record_no_submission,
)
from ._postprocessing import (
    _build_cost_key,
    _check_histogram,
    _counts_to_cost_variance,
    _counts_to_expvals,
    _counts_to_probs,
    _expval_dicts_to_indexed,
)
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
)
from .stages import (
    CircuitSpecStage,
    MeasurementStage,
    ParameterBindingStage,
    PreprocessStage,
    TrotterSpecStage,
)

logger = logging.getLogger(__name__)

_DIFFERENTIABLE_STAGES = (
    CircuitSpecStage,
    TrotterSpecStage,
    PreprocessStage,
    MeasurementStage,
    ParameterBindingStage,
)

#: ``(id(initial_spec), stage_instance_ids, per_stage_cache_key_extras)``.
_ForwardCacheKey = tuple[
    int,
    tuple[int, ...],
    tuple[tuple[Hashable, ...], ...],
]


def _report_pipeline_stage(env: "PipelineEnv", stage_name: str | None) -> None:
    """Emit a classical-pipeline phase event when reporting is bound.

    Passing ``None`` clears any lingering phase once the forward pass is
    complete and execution is about to begin.
    """
    if env._progress is None:
        return
    emit, key = env._progress
    message = f"Pipeline: {stage_name}" if stage_name else ""
    emit(ShowEvent(key, message))


def _has_custom_dry_expand(stage: Stage) -> bool:
    """True iff ``stage``'s class overrides :meth:`Stage.dry_expand`."""
    return type(stage).dry_expand is not Stage.dry_expand


def _unsafe_downstream_dag_consumers(stages: Sequence[Stage], idx: int) -> list[Stage]:
    """Downstream stages that would corrupt ``stages[idx]``'s dry placeholders.

    Returns stages after ``idx`` that both (a) declare
    ``consumes_dag_bodies=True`` — so their real :meth:`~Stage.expand` may
    mutate circuit-body DAGs in place — and (b) have not overridden
    :meth:`~Stage.dry_expand` — so they would run that real expand over the
    shared DAG references an upstream dry path emits.  When this list is
    non-empty for some upstream stage, the pipeline demotes that upstream
    stage to its real ``expand`` under :meth:`CircuitPipeline.run_forward_pass`
    dry mode, so downstream mutation stays safely sandboxed per branch.
    """
    return [
        s
        for s in stages[idx + 1 :]
        if (not isinstance(s, BundleStage) or s.consumes_dag_bodies)
        and not _has_custom_dry_expand(s)
    ]


def _warn_dry_fallback(stage: Stage, unsafe_stages: Sequence[Stage]) -> None:
    """Emit a :class:`DiviPerformanceWarning` for a demoted dry-mode stage.

    Called by :meth:`CircuitPipeline._resolve_expand_fns` when ``stage``'s
    analytic ``dry_expand`` can't be used safely because one or more
    downstream stages lack a ``dry_expand`` override while claiming to
    consume DAG bodies — see :func:`_unsafe_downstream_dag_consumers`.
    """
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
        stacklevel=4,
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
) -> dict[tuple, CostVariance]:
    """Shot-noise variance of every cost value, zero for unmeasured constants.

    Delegates the variance semantics to the pipeline's measurement stage, handing
    it the plan each raw row was measured under.
    """
    idx, stage = next(
        (idx, stage)
        for idx, stage in enumerate(stages)
        if isinstance(stage, BundleStage) and stage.handles_measurement
    )
    row_plans = {}
    if stage.tokens_by_item:
        input_axes = _list_input_axes(_select_input_batch(plan, idx))
        for branch_key in raw:
            entry = _select_item_entry(
                stage, plan.stage_tokens[idx], branch_key, input_axes
            )
            row_plans[branch_key] = entry.select_plan(
                dict(branch_key).get(PARAM_SET_AXIS)
            )
    variance = stage._estimate_cost_variance(raw, plan.final_batch, row_node, row_plans)
    if variance is None:
        variance = _counts_to_cost_variance(raw, plan.final_batch, row_node)
    constants = {
        _build_cost_key(branch_key): _build_zero_variance(node)
        for key, node in plan.final_batch.items()
        if node.is_unmeasured
        for branch_key in batch_lineage({key: node}, n_param_sets).values()
    }
    return variance | constants


def _select_input_batch(plan: PipelineTrace, idx: int) -> MetaCircuitBatch:
    """The batch the bundle stage at position ``idx`` of the pipeline received."""
    return plan.initial_batch if idx == 1 else plan.stage_expansions[idx - 2].batch


def _select_item_entry(
    stage: Stage, token: StageToken, labels: NodeKey, input_axes: AbstractSet[str]
) -> Any:
    """``token``'s entry for the input item of ``stage`` that a result with
    ``labels`` descends from: those of its labels on the stage's input axes."""
    item = tuple(label for label in labels if label[0] in input_axes)
    if item not in token:
        raise ContractViolation(
            f"{type(stage).__name__} has no token entry for input item "
            f"{item!r}; known items: {list(token)!r}."
        )
    return token[item]


def _build_zero_variance(node: MetaCircuit) -> CostVariance:
    """A zero variance, or a zero covariance matrix for an observable tuple."""
    n_observables = len(node.observable or ())
    return 0.0 if n_observables <= 1 else np.zeros((n_observables, n_observables))


def _execute_measured(
    plan: PipelineTrace,
    env: PipelineEnv,
    execute_fn: Callable[[PipelineTrace, PipelineEnv], Any],
    no_submission: Any,
) -> Any:
    """Run ``execute_fn`` on ``plan``'s measured nodes.

    Returns ``no_submission`` when every node is unmeasured.
    """
    measured = replace(
        plan,
        final_batch={
            key: node
            for key, node in plan.final_batch.items()
            if not node.is_unmeasured
        },
    )
    if not measured.final_batch:
        _record_no_submission(env)
        return no_submission
    with _funnel_sigint_to(env.cancellation_event):
        return execute_fn(measured, env)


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
        self._forward_cache: dict[_ForwardCacheKey, PipelineTrace] = {}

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

        try:
            plan = self.run_forward_pass(initial_spec, env, bypass_cache=bypass_cache)

            # Forward pass is done — clear the classical-pipeline indicator so
            # the spinner shows only execution/polling state from here on.
            _report_pipeline_stage(env, None)

            raw = _execute_measured(plan, env, execute_fn, {})
            return self._build_result(raw, env, plan)
        finally:
            # A pipeline run owns only its transient stage/polling phase;
            # clear it so no run leaks a live spinner.
            _report_pipeline_stage(env, None)

    def run_vjp(
        self, initial_spec: Any, env: PipelineEnv, cotangents: np.ndarray
    ) -> tuple[PipelineResult, dict[int, np.ndarray]]:
        """Run the pipeline, submitting its circuits for vector-Jacobian products.

        The circuits go to ``env.backend``'s
        :meth:`~divi.backends.CircuitRunner.submit_vjp`.

        Args:
            initial_spec: Input for the spec stage.
            env: Pipeline environment.
            cotangents: ``(n_param_sets, n_observables)`` weights of each
                parameter set's expectation values.

        Returns:
            The result :meth:`run` gives, and ``cotangents[i] @ d<O>/dθ`` for
            each parameter set ``i``, one entry per parameter in the circuit's
            order.

        Raises:
            VJPUnavailableError: Before the forward pass, if a stage has no
                vector-Jacobian product (stochastic Trotterization has none);
                after it, if the circuits it submits are not one
                expectation-value circuit per parameter set, or the backend
                refuses.
        """
        foreign = [
            type(s).__name__
            for s in self._stages
            if type(s) not in _DIFFERENTIABLE_STAGES
            or (
                isinstance(s, TrotterSpecStage)
                and not isinstance(s._trotterization_strategy, ExactTrotterization)
            )
        ]
        if foreign:
            raise VJPUnavailableError(
                f"Stages {foreign} have no vector-Jacobian product."
            )
        binding = self._stages[-1]
        if not isinstance(binding, ParameterBindingStage):
            raise VJPUnavailableError(
                "The pipeline must bind parameters in its last stage."
            )
        vjps: dict[int, np.ndarray] = {}
        execute = partial(
            _execute_vjp, binding=binding, cotangents=cotangents, vjps=vjps
        )
        result = self.run(initial_spec, env, execute_fn=execute)
        # Identity-only observables run no circuit and have zero derivatives.
        n_params = len(env.param_sets[0])
        for idx in range(len(cotangents)):
            vjps.setdefault(idx, np.zeros(n_params))
        return result, vjps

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
        try:
            plan = self.run_forward_pass(initial_spec, env)
            _report_pipeline_stage(env, None)
            execute = partial(
                _execute_incremental, initial_state=initial_state, steps=list(steps)
            )
            per_step = _execute_measured(plan, env, execute, [{} for _ in steps])
            return [self._build_result(raw, env, plan) for raw in per_step]
        finally:
            _report_pipeline_stage(env, None)

    def _build_result(
        self, raw: ChildResults, env: PipelineEnv, plan: PipelineTrace
    ) -> PipelineResult:
        """Convert ``raw`` to the recorded result format and reduce it."""
        unmeasured = {
            key: node for key, node in plan.final_batch.items() if node.is_unmeasured
        }
        result_format = next(
            (
                meta.result_format
                for meta in plan.final_batch.values()
                if meta.result_format is not None
            ),
            None,
        )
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

        result = PipelineResult(self._reduce(raw, env, plan))
        if any(meta._was_multi_obs for meta in plan.initial_batch.values()):
            result._squeeze = False
        return result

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

        # Pair each stage with the expand callable to use for this run.
        # In dry mode, some stages may be demoted back to their real expand
        # to keep the trace correct when a non-dry-aware downstream stage
        # would otherwise mutate shared DAG references.  Keeping stage and
        # callable zipped together eliminates any index-drift footgun when
        # the list is sliced below.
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

        stage_ids = tuple(id(stage) for stage in self._stages)
        stage_extras = tuple(stage.cache_key_extras(env) for stage in self._stages)
        cache_key = (id(initial_spec), stage_ids, stage_extras)

        # Dry traces carry placeholder bodies — never cache them, and never
        # serve a real-run request from a dry trace (or vice versa).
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

        # A cached trace carries its measurement metadata on each MetaCircuit.
        if recompute_from_idx is None:
            return cached

        data = _select_input_batch(cached, recompute_from_idx)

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
        stage_ids = tuple(id(s) for s in self._stages)
        stage_extras = tuple(s.cache_key_extras(env) for s in self._stages)
        cache_key = (id(initial_spec), stage_ids, stage_extras)
        cached = self._forward_cache.get(cache_key)
        if cached is not None:
            return StageOutput(cached.initial_batch, cached.stage_tokens[0])
        _report_pipeline_stage(env, stage.name)
        return stage.expand(initial_spec, env)

    def _resolve_expand_fns(
        self, *, dry: bool
    ) -> list[Callable[[Any, PipelineEnv], StageOutput[Any]]]:
        """Build the per-stage expand callables for one forward pass.

        Real runs always route through :meth:`Stage.expand`.  Dry runs route
        through :meth:`Stage.dry_expand`, except that any stage with a custom
        ``dry_expand`` whose downstream neighbours would mutate its shared
        placeholder DAGs is demoted back to the real path — with a
        :class:`DiviPerformanceWarning` naming the upstream stage and the
        downstream culprit(s).  The circuit count stays correct regardless;
        only the affected stage loses its analytic speedup.
        """
        if not dry:
            return [stage.expand for stage in self._stages]

        fns: list[Callable[[Any, PipelineEnv], StageOutput[Any]]] = []
        for idx, stage in enumerate(self._stages):
            if not _has_custom_dry_expand(stage):
                # No analytic override — the default ``dry_expand`` already
                # delegates to ``expand``; call ``expand`` directly for a
                # cleaner stack trace under debugging.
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
        """``raw_results`` reduced through every stage: bundle stages bottom-up,
        then the spec stage."""
        tokens = plan.stage_tokens
        axes = {stage.axis_name for stage in self._stages[1:]}
        table = _ResultTable(raw_results, env)
        for idx in range(len(self._stages) - 1, 0, -1):
            stage = self._stages[idx]
            table.reduce(
                stage,
                tokens[idx],
                axes - {stage.axis_name},
                (
                    _list_input_axes(_select_input_batch(plan, idx))
                    if stage.tokens_by_item
                    else frozenset()
                ),
            )
        table.reduce(self._stages[0], tokens[0], frozenset(), frozenset())
        return table.to_results()


def _list_input_axes(batch: MetaCircuitBatch) -> frozenset[str]:
    """The axes of the labels of ``batch``'s bodies."""
    return frozenset(
        axis
        for key, meta in batch.items()
        for label in _list_item_labels(key, meta)
        for axis, _ in label
    )


def _build_coordinates(
    keys: Sequence[tuple],
) -> tuple[dict[str, np.ndarray], dict[str, list]]:
    """Each axis' integer coordinate of every key, ``0`` where a key lacks it, and
    each axis' label values by coordinate (``values[axis][c - 1]`` for ``c > 0``)."""
    interned: dict[str, dict[Any, int]] = {}
    columns: dict[str, np.ndarray] = {}
    for row, key in enumerate(keys):
        for axis, value in key:
            if axis not in columns:
                columns[axis] = np.zeros(len(keys), dtype=np.int64)
                interned[axis] = {}
            codes = interned[axis]
            columns[axis][row] = codes.setdefault(value, len(codes) + 1)
    return columns, {axis: list(codes) for axis, codes in interned.items()}


def _group_rows(
    columns: Sequence[np.ndarray], n_rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's group id, rows sharing every column forming a group, and each
    group's first row. Ids follow the groups' first appearance."""
    if not columns:
        return np.zeros(n_rows, dtype=np.intp), np.zeros(1, dtype=np.intp)
    dims = [int(column.max()) + 1 for column in columns]
    if math.prod(dims) < np.iinfo(np.int64).max:
        _, first, inverse = np.unique(
            np.ravel_multi_index(tuple(columns), dims),
            return_index=True,
            return_inverse=True,
        )
    else:
        order = np.lexsort(columns[::-1])
        stacked = np.stack(columns)[:, order]
        starts = np.concatenate(([True], (stacked[:, 1:] != stacked[:, :-1]).any(0)))
        first = order[starts]
        inverse = np.empty(n_rows, dtype=np.intp)
        inverse[order] = np.cumsum(starts) - 1
    by_appearance = np.argsort(first)
    relabel = np.empty_like(by_appearance)
    relabel[by_appearance] = np.arange(len(first))
    return relabel[inverse.reshape(-1)], first[by_appearance]


class _ResultTable:
    """Pipeline results as rows: each row's value, its integer coordinate on every
    axis (``0`` where it has none) and the order its axes take in its key.

    Interned once from the raw keys; each stage's reduction regroups the rows by
    dropping its own axis column and keeps one row per group, so keys are built
    only when :meth:`to_results` reads the table out.
    """

    def __init__(self, results: Mapping[NodeKey, Any], env: PipelineEnv) -> None:
        keys = list(results)
        self.values: list[Any] = list(results.values())
        self.coordinates, self.labels = _build_coordinates(keys)
        self.layouts: list[tuple[str, ...]] = [
            tuple(axis for axis, _ in key) for key in keys
        ]
        self._env = env
        self._narrowed_envs: dict[int, PipelineEnv] = {}

    def to_results(self) -> ChildResults:
        """The rows keyed by their ``(axis, value)`` labels, in each row's order."""
        return {self._build_key(row): value for row, value in enumerate(self.values)}

    def _build_key(self, row: int) -> NodeKey:
        """The row's ``(axis, value)`` labels, in its order."""
        return tuple((axis, self._read_label(axis, row)) for axis in self.layouts[row])

    def _read_label(self, axis: str, row: int) -> Any:
        """The row's value on ``axis``, ``None`` where it has none."""
        column = self.coordinates.get(axis)
        code = 0 if column is None else column[row]
        return self.labels[axis][code - 1] if code else None

    def reduce(
        self,
        stage: Stage,
        token: StageToken,
        foreign_axes: AbstractSet[str],
        input_axes: AbstractSet[str],
    ) -> None:
        """Reduce the rows through ``stage``.

        Rows sharing every coordinate but the stage's own form a group; its
        ``reduce`` gets the group's values by own-axis value, and one row, keyed by
        the group's own labels then its foreign ones, replaces it. A stage with no
        ``reduce``, or whose axis is preserved, passes each row through with its
        foreign labels moved to the end of its key. Groups follow their foreign
        labels' first appearance, then their own.

        Args:
            foreign_axes: Axes of the pipeline's other bundle stages.
            input_axes: Axes of the labels in the stage's input batch. For a stage
                with ``tokens_by_item``, a row's labels on them name the input
                item whose token entry the stage gets.

        Raises:
            ContractViolation: If a stage with ``tokens_by_item`` has no entry for a
                group's input item.
        """
        if not self.values:
            return
        reduces = (
            type(stage).reduce is not Stage.reduce
            and stage.axis_name not in self._env.axes_to_preserve
        )
        own_axis = stage.axis_name if reduces else None
        group_order, first, members = self._group(own_axis, foreign_axes)
        self.values = [
            self._reduce_group(
                stage, token, stage.axis_name, members[group], input_axes
            )
            if reduces
            else self.values[first[group]]
            for group in group_order
        ]
        self._keep_rows(first[group_order], own_axis, foreign_axes)

    def _group(
        self, own_axis: str | None, foreign_axes: AbstractSet[str]
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], list[npt.NDArray[np.intp]]]:
        """The groups in reduce order, each group's first row, and its rows."""
        n_rows = len(self.values)
        foreign_ids, _ = _group_rows(
            [c for axis, c in self.coordinates.items() if axis in foreign_axes], n_rows
        )
        group_ids, first = _group_rows(
            [c for axis, c in self.coordinates.items() if axis != own_axis], n_rows
        )
        members = np.split(
            np.argsort(group_ids, kind="stable"),
            np.cumsum(np.bincount(group_ids))[:-1],
        )
        return np.lexsort((first, foreign_ids[first])), first, members

    def _reduce_group(
        self,
        stage: Stage,
        token: StageToken,
        own_axis: str,
        rows: npt.NDArray[np.intp],
        input_axes: AbstractSet[str],
    ) -> Any:
        """``stage``'s reduction of one group's rows."""
        results = {self._read_label(own_axis, row): self.values[row] for row in rows}
        row = rows[0]
        if stage.tokens_by_item:
            token = _select_item_entry(stage, token, self._build_key(row), input_axes)
        return stage.reduce(results, self._narrow_env(own_axis, row), token)

    def _keep_rows(
        self,
        rows: npt.NDArray[np.intp],
        own_axis: str | None,
        foreign_axes: AbstractSet[str],
    ) -> None:
        """Keep ``rows``, in order, without ``own_axis`` and with their foreign
        labels last."""
        self.layouts = [
            tuple(
                axis
                for axis in self.layouts[row]
                if axis not in foreign_axes and axis != own_axis
            )
            + tuple(axis for axis in self.layouts[row] if axis in foreign_axes)
            for row in rows
        ]
        self.coordinates = {
            axis: column[rows]
            for axis, column in self.coordinates.items()
            if axis != own_axis
        }

    def _narrow_env(self, own_axis: str | None, row: int) -> PipelineEnv:
        """The env with ``param_sets`` cut to the one row ``row`` belongs to and
        ``param_set_index`` naming it, or the env itself when the row names no
        parameter set or the stage reduces them."""
        index = (
            None
            if own_axis == PARAM_SET_AXIS
            else self._read_label(PARAM_SET_AXIS, row)
        )
        if index is None:
            return self._env
        if index not in self._narrowed_envs:
            narrowed = copy(self._env)
            narrowed.param_sets = self._env.param_sets[index : index + 1]
            narrowed.param_set_index = index
            self._narrowed_envs[index] = narrowed
        return self._narrowed_envs[index]
