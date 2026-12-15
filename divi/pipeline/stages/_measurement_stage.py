# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import math
import warnings
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple, cast, get_args

import numpy as np
import numpy.typing as npt
from qiskit.quantum_info import SparsePauliOp
from scipy.sparse import coo_matrix, csr_matrix

from divi._warnings import find_outside_divi_stacklevel
from divi.backends import CircuitRunner
from divi.circuits import measurement_qasms_from_groups
from divi.circuits._conversions import _sparse_pauli_op_to_ham_string
from divi.hamiltonians._term_ops import _split_identity_terms
from divi.pipeline._chain import _Affine, _DenseOnly, _Groups, _Operation
from divi.pipeline._compilation import _list_item_labels
from divi.pipeline._grouping import (
    BACKEND_EXPVAL,
    GroupingStrategy,
    _build_observable_union,
    _build_postprocessor,
    _compute_measurement_groups,
    _encode_paulis,
    _Postprocessor,
    _ResolvedGroupingStrategy,
)
from divi.pipeline._layout import (
    build_layout,
    build_vector_template,
    cumulate,
    enumerate_runs,
    gather_slots,
    is_term_vector,
)
from divi.pipeline._postprocessing import (
    _counts_to_cost_variance,
    _counts_to_wrs_cost_variance,
    _read_wrs_values,
)
from divi.pipeline._shadows import (
    _FIXED_SHADOW_STRATEGIES,
    _RANDOM_SHADOW_STRATEGIES,
    _SHADOW_STRATEGIES,
    _count_unique_rows,
    _make_shadow_method,
    _ShadowMethod,
    _sum_squared_coefficients,
    _warn_uncovered_terms,
)
from divi.pipeline._shot_distribution import (
    ShotDistStrategy,
    _compute_group_l1_norms,
    _compute_shot_distribution,
)
from divi.pipeline.abc import (
    OBS_GROUP_AXIS,
    PARAM_SET_AXIS,
    BundleStage,
    ChildResults,
    ContractViolation,
    CostVariance,
    GroupResults,
    MetaCircuitBatch,
    NodeKey,
    PipelineEnv,
    ResultFormat,
    StageOutput,
    StageToken,
)

# ``GroupingStrategy`` is ``Literal[...] | None``; unwrap the literal's names.
_GROUPING_STRATEGY_NAMES: tuple[str, ...] = get_args(get_args(GroupingStrategy)[0])


@dataclass(frozen=True)
class _GroupShotPlan:
    """Shot allocation plus the adjustments needed during reduction."""

    surviving_indices: list[int]
    shots_by_group: dict[int, int] | None
    missing_group_results: dict[int, dict[int, float]] = field(default_factory=dict)
    scales_by_group: dict[int, float] = field(default_factory=dict)
    term_weights_by_group: dict[int, np.ndarray] = field(default_factory=dict)
    """Estimator weight of each group's terms, aligned with the group: the
    inverse inclusion probability for random selection, the budget over the
    term's cover count for fixed shadow bases. Empty means all ones."""
    is_selection_random: bool = False
    """Whether groups are drawn at random, making selection part of the noise."""
    empty_draws: int = 0
    """Random draws that measured no term: zero-valued samples never submitted."""

    def compute_term_factors(self) -> dict[int, float | np.ndarray]:
        """Each group's estimator factor per term, its scale times its term
        weights; a group absent from the result has factor ``1``."""
        return {
            idx: self.scales_by_group.get(idx, 1.0)
            * self.term_weights_by_group.get(idx, 1.0)
            for idx in self.scales_by_group.keys() | self.term_weights_by_group.keys()
        }


def _apply_group_shot_plan(
    group_results: dict[int, dict[int, float]], plan: _GroupShotPlan | None
) -> dict[int, dict[int, float]]:
    """Apply missing-group defaults and estimator factors in one pass."""
    if plan is None:
        return group_results
    factors = plan.compute_term_factors()
    measured_results = {}
    for group_idx, result in group_results.items():
        scales = np.broadcast_to(factors.get(group_idx, 1.0), len(result))
        measured_results[group_idx] = {
            position: scales[position] * value for position, value in result.items()
        }
    return {**plan.missing_group_results, **measured_results}


def _plan_group_shots(
    spec_key: object,
    observable,
    measurement_groups: Sequence[tuple[object, ...]],
    partition_indices: Sequence[list[int]],
    env: PipelineEnv,
    shot_distribution: ShotDistStrategy | None,
    *,
    total_shots: int | None = None,
) -> _GroupShotPlan:
    """Plan per-group shots and the estimator adjustments applied during reduction.

    ``observable`` is the flattened union, with real coefficients only.
    """
    n_groups = len(measurement_groups)
    if shot_distribution is None:
        # Every group gets the full budget; an override becomes uniform group
        # shots so it reaches the backend.
        if env.shots_override is None:
            return _GroupShotPlan(list(range(n_groups)), None)
        return _GroupShotPlan(
            surviving_indices=list(range(n_groups)),
            shots_by_group=dict.fromkeys(range(n_groups), env.effective_shots),
        )

    effective_shots = env.effective_shots if total_shots is None else total_shots
    coefficients = np.asarray(observable.coeffs).real.astype(np.float64)
    group_norms = _compute_group_l1_norms(coefficients, partition_indices)
    per_group_shots = _compute_shot_distribution(
        group_norms,
        effective_shots,
        shot_distribution,
        rng=env.rng,
    )

    surviving_shots: dict[int, int] = {
        idx: shots for idx, shots in enumerate(per_group_shots) if shots > 0
    }
    surviving_indices: list[int] = list(surviving_shots)
    dropped_indices: list[int] = [
        idx for idx, shots in enumerate(per_group_shots) if shots <= 0
    ]

    if dropped_indices and shot_distribution != "weighted_random":
        # |bias| <= L1 norm of the dropped groups, since |<h_i>| <= 1.
        dropped_norm = sum(group_norms[i] for i in dropped_indices)
        total_norm = sum(group_norms)
        dropped_fraction = dropped_norm / total_norm if total_norm > 0 else 0.0
        warnings.warn(
            f"Shot distribution assigned zero shots to "
            f"{len(dropped_indices)}/{n_groups} measurement group(s) for "
            f"spec {spec_key!r}; those groups are skipped and contribute "
            f"zero to the final expectation value, biasing the estimate by "
            f"at most {dropped_norm:.4g} ({dropped_fraction:.2%} of the "
            f"Hamiltonian's L1 norm). To reduce the bias: raise "
            f"``backend.shots``, switch to the deterministic "
            f"``shot_distribution='weighted'`` strategy, or accept it if "
            f"the fraction is negligible. Per-group allocations are "
            f"recorded on each circuit's ``group_shots``.",
            UserWarning,
            stacklevel=find_outside_divi_stacklevel(),
        )
    # Zero per observable in the group (an absent draw for weighted_random).
    missing_group_results: dict[int, dict[int, float]] = {
        idx: dict.fromkeys(range(len(measurement_groups[idx])), 0.0)
        for idx in dropped_indices
    }

    scales_by_group: dict[int, float] = {}
    term_weights_by_group: dict[int, np.ndarray] = {}
    if shot_distribution == "weighted_random":
        total_weight = float(sum(group_norms))
        probabilities = (
            [group_norm / total_weight for group_norm in group_norms]
            if total_weight > 0
            else [1.0 / n_groups] * n_groups
        )
        scales_by_group = {
            idx: shots / effective_shots for idx, shots in surviving_shots.items()
        }
        # Zero-probability groups hold only zero-coefficient terms; weight moot.
        term_weights_by_group = {
            idx: np.full(len(indices), 1.0 / probability if probability > 0 else 1.0)
            for idx, (indices, probability) in enumerate(
                zip(partition_indices, probabilities)
            )
        }

    return _GroupShotPlan(
        surviving_indices=surviving_indices,
        shots_by_group=surviving_shots,
        missing_group_results=missing_group_results,
        scales_by_group=scales_by_group,
        term_weights_by_group=term_weights_by_group,
        is_selection_random=shot_distribution == "weighted_random",
    )


def _plan_spec_shots(
    spec_key: tuple,
    observable: SparsePauliOp,
    measurement_groups: Sequence[tuple[object, ...]],
    partition_indices: Sequence[list[int]],
    env: PipelineEnv,
    shot_distribution: ShotDistStrategy | None,
    sample_budgets: Sequence[int] | None,
) -> tuple[_GroupShotPlan, ...]:
    """Build the execution plans for one observable specification: one, or one
    per parameter set under estimator budgets."""
    distribution = shot_distribution if sample_budgets is None else "weighted_random"
    return tuple(
        _plan_group_shots(
            spec_key,
            observable,
            measurement_groups,
            partition_indices,
            env,
            distribution,
            total_shots=budget,
        )
        for budget in _assign_plan_budgets(env, sample_budgets)
    )


def _assign_plan_budgets(
    env: PipelineEnv, sample_budgets: Sequence[int] | None
) -> tuple[int, ...]:
    """The spec's shot budget, or one estimator budget per parameter set."""
    if sample_budgets is None:
        return (env.effective_shots,)
    return tuple(sample_budgets)


def _plan_shadow_shots(
    labels: Sequence[str],
    method: _ShadowMethod,
    env: PipelineEnv,
    sample_budgets: Sequence[int] | None,
) -> tuple[tuple[tuple[str, ...], ...], list[list[int]], tuple[_GroupShotPlan, ...]]:
    """Select classical-shadow snapshots with ``method`` over the union terms
    and build one plan per selection.

    Each parameter set with an estimator budget draws independently; the
    groups are the union of every draw's cover patterns, and a plan treats the
    groups it did not draw as missing. Returns ``(groups, cover_indices, plans)``.
    """
    budgets = _assign_plan_budgets(env, sample_budgets)
    draws = [method.draw_covers(budget) for budget in budgets]

    patterns, _ = _count_unique_rows(np.concatenate([covers for covers, _, _ in draws]))
    if not len(patterns):
        patterns = np.eye(1, len(labels), dtype=bool)
    group_by_pattern = {pattern.tobytes(): idx for idx, pattern in enumerate(patterns)}
    cover_indices = [np.flatnonzero(pattern).tolist() for pattern in patterns]
    groups = tuple(tuple(labels[term] for term in terms) for terms in cover_indices)

    plans: list[_GroupShotPlan] = []
    for budget, (covers, counts, empty_draws) in zip(budgets, draws):
        shots_by_group = {
            group_by_pattern[pattern.tobytes()]: int(count)
            for pattern, count in zip(covers, counts)
        }
        weights = method.weigh_terms(counts @ covers, budget)
        plan_weights = {idx: weights[cover_indices[idx]] for idx in shots_by_group}
        if not shots_by_group:
            # One empty draw runs group 0 at zero weight, so the plan has a result.
            shots_by_group = {0: 1}
            empty_draws -= 1
            plan_weights = {**plan_weights, 0: np.zeros(len(cover_indices[0]))}
        plans.append(
            _GroupShotPlan(
                surviving_indices=sorted(shots_by_group),
                shots_by_group=shots_by_group,
                missing_group_results={
                    idx: dict.fromkeys(range(len(terms)), 0.0)
                    for idx, terms in enumerate(cover_indices)
                    if idx not in shots_by_group
                },
                scales_by_group={
                    idx: shots / budget for idx, shots in shots_by_group.items()
                },
                term_weights_by_group=plan_weights,
                is_selection_random=method.is_random,
                empty_draws=empty_draws,
            )
        )
    return groups, cover_indices, tuple(plans)


def _warn_analytic_backend_ignores(
    setting: str, backend: CircuitRunner, consequence: str
) -> None:
    """Warn that ``setting`` has no effect on a backend computing expectation
    values analytically."""
    warnings.warn(
        f"{setting} is set but backend {type(backend).__name__} computes "
        "expectation values analytically (supports_expval=True), so "
        f"{consequence}. Use a sampling backend for it to take effect — e.g. "
        "MaestroSimulator(force_sampling=True), "
        "QiskitSimulator(force_sampling=True), or QoroService with "
        "JobConfig(force_sampling=True).",
        UserWarning,
        stacklevel=find_outside_divi_stacklevel(),
    )


class _MeasuredItem(NamedTuple):
    """What reducing one input item's measurement groups needs."""

    postprocessor: _Postprocessor | None = None
    """Combines the groups' term results; ``None`` for an item read as its raw
    histogram (a probabilities measurement, or a COUNTS/PROBS override)."""
    constant_offsets: tuple[float, ...] = ()
    shot_plans: tuple[_GroupShotPlan | None, ...] = (None,)
    """One plan per parameter set under estimator budgets, else the one every row
    shares; ``None`` for an item that measures nothing."""

    def select_plan(self, param_set_index: int | None) -> _GroupShotPlan | None:
        """The plan of the group at ``param_set_index``."""
        if len(self.shot_plans) == 1:
            return self.shot_plans[0]
        if param_set_index is None:
            raise ContractViolation(
                "Estimator budgets draw one plan per parameter set, but the group "
                "being reduced belongs to none."
            )
        return self.shot_plans[param_set_index]


class MeasurementToken(dict[tuple, _MeasuredItem]):
    """Token carrying measurement metadata from expand to reduce: each input item's
    label (the node key followed by a body tag) mapped to its entry, the bodies of
    one node sharing theirs."""

    def __init__(
        self,
        items: Mapping[tuple, _MeasuredItem] | None = None,
        effective_strategy: str | None = None,
        n_observable_terms: int | None = None,
    ) -> None:
        """
        Args:
            items: The entry of each input item.
            effective_strategy: Strategy actually used (may differ from the
                user-configured one when auto-promoted to ``_backend_expval``);
                ``None`` for the probs path.
            n_observable_terms: Number of distinct Pauli terms the first measured
                spec's observables measure, whether or not a measurement group
                covers each; ``None`` for the probs path.
        """
        super().__init__(items or {})
        self.effective_strategy = effective_strategy
        self.n_observable_terms = n_observable_terms


class _ObservableMemo(NamedTuple):
    """An observable tuple a stage expanded, with each member's non-identity
    terms and identity part and its groupings by ``(strategy, n_qubits)``."""

    observable: SparsePauliOp | tuple[SparsePauliOp, ...]
    splits: tuple[tuple[SparsePauliOp, SparsePauliOp], ...]
    groupings: dict[tuple, tuple]

    def group_terms(self, strategy: _ResolvedGroupingStrategy, n_qubits: int) -> tuple:
        """:func:`_compute_measurement_groups` of the non-identity terms,
        computed once per ``(strategy, n_qubits)``."""
        if (strategy, n_qubits) not in self.groupings:
            groups, partition, union, per_observable = _compute_measurement_groups(
                tuple(terms for terms, _ in self.splits), strategy, n_qubits
            )
            self.groupings[strategy, n_qubits] = (
                groups,
                tuple(map(tuple, partition)),
                union,
                tuple(map(tuple, per_observable)),
            )
        return self.groupings[strategy, n_qubits]


def _weigh_item_groups(
    groups: _Groups,
    labels: npt.NDArray[np.intp],
    postprocessor: _Postprocessor,
    plan: _GroupShotPlan | None,
    item_groups: list[int],
    out_offsets: npt.NDArray[np.intp],
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.float64]]:
    """The ``(output slot, input slot, weight)`` entries of the groups ``item_groups``,
    which read their term results through one item's postprocessor and plan.

    Raises:
        _DenseOnly: If the groups do not all hold the same measurement groups, or
            not those the item expects, or a result is not a term vector.
    """
    layout = groups.layout
    sizes = np.asarray(postprocessor.group_sizes, dtype=np.intp)
    base = cumulate(sizes)
    group_index = np.asarray(item_groups)
    members = np.flatnonzero(np.isin(groups.group_ids, group_index))
    label = labels[members]
    present, position = np.unique(label, return_inverse=True)
    occupied = np.zeros((len(group_index), len(present)), dtype=np.intp)
    np.add.at(
        occupied, (np.searchsorted(group_index, groups.group_ids[members]), position), 1
    )
    if (occupied != 1).any():
        raise _DenseOnly("the groups do not all hold the same measurement groups")
    missing = {} if plan is None else plan.missing_group_results
    if len(np.union1d(present, list(missing))) != len(sizes):
        raise _DenseOnly("the groups do not hold every measurement group")
    rows = groups.rows[members]
    member_sizes = sizes[label]
    if (layout.sizes[rows] != member_sizes).any() or not all(
        is_term_vector(layout.templates[i])
        for i in set(layout.template_ids[rows].tolist())
    ):
        raise _DenseOnly("a result is not a term vector of its group's size")

    factor = np.ones(int(base[-1]))
    for group_label, scale in (
        {} if plan is None else plan.compute_term_factors()
    ).items():
        factor[base[group_label] : base[group_label + 1]] = scale
    scaled = postprocessor.slot_weights.multiply(factor[None, :]).tocsc()

    item_slots = np.repeat(base[label], member_sizes) + enumerate_runs(member_sizes)
    picked = coo_matrix(scaled[:, item_slots])
    group_of_slot = np.repeat(groups.group_ids[members], member_sizes)
    return (
        out_offsets[group_of_slot[picked.col]] + picked.row,
        gather_slots(layout, rows)[picked.col],
        picked.data,
    )


def _build_measurement_affine(
    groups: _Groups,
    labels: npt.NDArray[np.intp],
    variants: Sequence[tuple[_MeasuredItem, _GroupShotPlan | None, list[int]]],
) -> _Affine:
    """Each group's measurement groups combined into its observables' values, every
    term scaled by its estimator factor and the unmeasured groups counting zero.

    Args:
        variants: Each item and plan that some of the groups read their results
            through, with those groups.

    Raises:
        _DenseOnly: As :func:`_weigh_item_groups`.
    """
    n_observables = np.zeros(len(groups.first), dtype=np.intp)
    for item, _, item_groups in variants:
        n_observables[item_groups] = len(item.constant_offsets)
    out_offsets = cumulate(n_observables)
    offset = np.zeros(int(out_offsets[-1]))
    entries = []
    for item, plan, item_groups in variants:
        postprocessor = cast(_Postprocessor, item.postprocessor)
        n_item_observables = postprocessor.slot_weights.shape[0]
        starts = out_offsets[item_groups]
        offset[(starts[:, None] + np.arange(n_item_observables)).ravel()] = np.tile(
            item.constant_offsets, len(item_groups)
        )
        entries.append(
            _weigh_item_groups(
                groups, labels, postprocessor, plan, item_groups, out_offsets
            )
        )
    out_slots, in_slots, data = map(np.concatenate, zip(*entries))
    weights = csr_matrix(
        (data, (out_slots, in_slots)),
        shape=(int(out_offsets[-1]), int(groups.layout.offsets[-1])),
    )
    templates = [build_vector_template(int(n)) for n in n_observables]
    return _Affine(weights, offset, build_layout(templates))


class MeasurementStage(BundleStage):
    """Unified measurement stage for all circuit measurement types.

    Handles both ``probs()`` and ``expval(H)`` measurements, auto-detecting
    the measurement type from the MetaCircuit.  For ``expval(H)``, groups
    observables using the configured strategy (or delegates to expval-native
    backends via ``ham_ops``).

    During ``expand``, records ``result_format`` on each circuit to communicate
    the expected result format to ``pipeline.run()``:

    - ``ResultFormat.PROBS`` for ``probs()`` measurements
    - ``ResultFormat.EXPVALS`` for ``expval(H)`` measurements
    - ``ResultFormat.COUNTS`` only when ``result_format_override`` asks for it

    Its ``reduce`` combines one circuit's measurement groups into its
    expectation values.
    """

    tokens_by_item = True
    preserves_adjoint = True

    @property
    def axis_name(self) -> str:
        return OBS_GROUP_AXIS

    @property
    def handles_measurement(self) -> bool:
        return True

    @property
    def consumes_dag_bodies(self) -> bool:
        # Reads only observable, measured_wires and n_qubits.
        return False

    @property
    def volatile(self) -> bool:
        """True for strategies that draw from ``env.rng``.

        That is random classical shadows, ``"weighted_random"`` and
        user-supplied shot-distribution callables.
        """
        return (
            self._grouping_strategy in _RANDOM_SHADOW_STRATEGIES
            or self._shot_distribution == "weighted_random"
            or callable(self._shot_distribution)
        )

    def check_estimator_sampling(self, backend: CircuitRunner) -> None:
        """Raise :class:`~divi.pipeline.ContractViolation` when random estimator
        samples (``env.estimator_samples``) cannot be drawn through this stage on
        ``backend``."""
        if backend.supports_expval:
            raise ContractViolation(
                "Random estimator sampling requires a sampling backend; "
                f"{type(backend).__name__} computes expectation values "
                "analytically and does not consume shots."
            )
        if self._grouping_strategy in _FIXED_SHADOW_STRATEGIES:
            raise ContractViolation(
                "Random estimator sampling cannot be combined with "
                f"grouping_strategy={self._grouping_strategy!r}, whose bases are "
                "fixed."
            )
        if self._shot_distribution not in (None, "weighted_random"):
            raise ContractViolation(
                "Random estimator sampling draws its own allocation and cannot be "
                f"combined with shot_distribution={self._shot_distribution!r}."
            )

    def is_volatile_for(self, env: PipelineEnv) -> bool:
        """Estimator sampling redraws operators on every evaluation."""
        return self.volatile or env.estimator_samples is not None

    def cache_key_extras(self, env) -> tuple[Hashable, ...]:
        """Extra forward-pass cache key parts.

        Includes whether the backend computes expectation values itself, the
        effective shot budget when classical shadows, a shot distribution or
        ``shots_override`` is active, and a marker when estimator sampling is,
        so a later plain run never reuses a sampled measurement plan.
        """
        extras: tuple[Hashable, ...] = (env.backend.supports_expval,)
        if (
            self._grouping_strategy in _SHADOW_STRATEGIES
            or self._shot_distribution is not None
            or env.shots_override is not None
        ):
            extras += (env.effective_shots,)
        if env.estimator_samples is not None:
            extras += ("estimator_samples",)
        return extras

    def __init__(
        self,
        grouping_strategy: GroupingStrategy = "qwc",
        result_format_override: ResultFormat | None = None,
        shot_distribution: ShotDistStrategy | None = None,
        measure_all: bool = False,
    ) -> None:
        """
        Args:
            grouping_strategy: How expval observables are measured; see
                :ref:`measuring-observables`. Ignored for ``probs()``
                measurements. Defaults to ``"qwc"``.
            result_format_override: If set, overrides the auto-detected result
                format. For example, pass ``ResultFormat.COUNTS`` to get raw
                shot counts even when an observable is present.
            measure_all: When ``False`` (default), measure only the qubits each
                group acts on non-trivially, reducing the number of distinct
                outcomes without changing the expectation value (identity
                positions are dropped by postprocessing). ``True`` measures
                every qubit. Affects only the expval path (the probs path
                always measures its declared wires); a ``COUNTS``/``PROBS``
                override forces full measurement.
            shot_distribution: How to split the backend's total shot budget
                across measurement groups (``"uniform"``, ``"weighted"``,
                ``"weighted_random"``, or a callable). Only affects results on
                a sampling backend (``supports_expval=False``); a backend that
                computes expectation values analytically has no measurement groups
                to split shots across, so it is not applied there and ``expand``
                emits a ``UserWarning`` saying so. When ``None`` (default),
                every group is submitted with the backend's full shot count.

        Raises:
            ValueError: If ``grouping_strategy`` is not a known strategy, or a
                shadow strategy is combined with ``shot_distribution`` or with
                a ``COUNTS`` or ``PROBS`` ``result_format_override``.
        """
        super().__init__(name=type(self).__name__)
        if grouping_strategy not in (*_GROUPING_STRATEGY_NAMES, None):
            raise ValueError(
                f"Invalid grouping_strategy={grouping_strategy!r}. Choose "
                f"{', '.join(map(repr, _GROUPING_STRATEGY_NAMES))}, or None."
            )
        if grouping_strategy in _SHADOW_STRATEGIES and shot_distribution is not None:
            raise ValueError(
                "shot_distribution cannot be combined with grouping_strategy="
                f"{grouping_strategy!r}: the shadow measurement bases already "
                "decide each circuit's shots."
            )
        if grouping_strategy in _SHADOW_STRATEGIES and result_format_override in (
            ResultFormat.COUNTS,
            ResultFormat.PROBS,
        ):
            raise ValueError(
                f"result_format_override={result_format_override!r} cannot be "
                f"combined with grouping_strategy={grouping_strategy!r}: each "
                "shadow circuit measures a different basis, so their raw outcomes "
                "do not form one distribution."
            )
        self._grouping_strategy = grouping_strategy
        self._result_format_override = result_format_override
        self._shot_distribution = shot_distribution
        self._measure_all = measure_all
        self._observable_memos: dict[int, _ObservableMemo] = {}

    def _memoize_batch(
        self, batch: MetaCircuitBatch
    ) -> dict[Hashable, _ObservableMemo]:
        """The memo of each key's observable tuple in ``batch``, kept from the
        previous expand for any tuple it already held."""
        previous = self._observable_memos
        memos_by_id: dict[int, _ObservableMemo] = {}
        memos: dict[Hashable, _ObservableMemo] = {}
        for key, meta in batch.items():
            observable = meta.observable
            if observable is None:
                raise ValueError(
                    f"MeasurementStage (expval path): key '{key}' has no "
                    "observable set."
                )
            memo = memos_by_id.get(id(observable)) or previous.get(id(observable))
            if memo is None or memo.observable is not observable:
                memo = _ObservableMemo(
                    observable,
                    tuple(_split_identity_terms(member) for member in observable),
                    {},
                )
            memos_by_id[id(observable)] = memo
            memos[key] = memo
        self._observable_memos = memos_by_id
        return memos

    # ------------------------------------------------------------------ #
    # Real-path QASM factories (shared inside :meth:`expand` / :meth:`dry_expand`).
    # ------------------------------------------------------------------ #

    @staticmethod
    def _build_wires_qasm(wires: Sequence[int]) -> str:
        """Build the ``measure q[w] -> c[k];`` lines, the k-th wire into bit k."""
        return "".join(f"measure q[{q}] -> c[{k}];\n" for k, q in enumerate(wires))

    @staticmethod
    def _dry_wires_qasm(wires: Sequence[int]) -> str:
        """Dry placeholder: probs measurement is always one tagged entry."""
        return ""

    @staticmethod
    def _dry_expval_qasms(
        surviving_groups: Sequence[tuple[object, ...]],
        n_qubits: int,
        measure_all: bool = False,
    ) -> tuple[str, ...]:
        """Dry placeholder: one empty string per surviving measurement group."""
        return ("",) * len(surviving_groups)

    def expand(
        self, batch: MetaCircuitBatch, env: PipelineEnv
    ) -> StageOutput[MetaCircuitBatch]:
        """Set up measurements and declare the result format on env."""
        return self._dispatch(
            batch,
            env,
            expval_qasm_factory=measurement_qasms_from_groups,
            probs_qasm_factory=self._build_wires_qasm,
        )

    def dry_expand(
        self, batch: MetaCircuitBatch, env: PipelineEnv
    ) -> StageOutput[MetaCircuitBatch]:
        """Same grouping and shot allocation as :meth:`expand`, with placeholder QASM."""
        return self._dispatch(
            batch,
            env,
            expval_qasm_factory=self._dry_expval_qasms,
            probs_qasm_factory=self._dry_wires_qasm,
        )

    def _dispatch(
        self,
        batch: MetaCircuitBatch,
        env: PipelineEnv,
        *,
        expval_qasm_factory: Callable,
        probs_qasm_factory: Callable,
    ) -> StageOutput[MetaCircuitBatch]:
        """Pick the expval or probs path and apply ``result_format_override``."""
        sample_meta = next(iter(batch.values()))
        if sample_meta.observable is not None:
            result = self._expand_expval(batch, env, expval_qasm_factory)
        else:
            result = self._expand_probs(batch, env, probs_qasm_factory)

        if self._result_format_override is None:
            return result
        return result._replace(
            batch={
                key: meta.set_result_format(self._result_format_override)
                for key, meta in result.batch.items()
            }
        )

    # ------------------------------------------------------------------ #
    # Probs path
    # ------------------------------------------------------------------ #

    def _expand_probs(
        self,
        batch: MetaCircuitBatch,
        env: PipelineEnv,
        qasm_factory: Callable[[tuple[int, ...]], str],
    ) -> StageOutput[MetaCircuitBatch]:
        """Generate measurement QASM for ``probs()`` / ``counts()`` circuits."""
        out: MetaCircuitBatch = {}

        for key, meta in batch.items():
            measure_qasm = qasm_factory(meta.measured_wires)
            tagged_measurement_qasms = ((((OBS_GROUP_AXIS, 0),), measure_qasm),)
            out[key] = meta.set_measurement_bodies(
                tagged_measurement_qasms
            ).set_result_format(ResultFormat.PROBS)

        token = MeasurementToken(
            {
                label: _MeasuredItem()
                for key, meta in batch.items()
                for label in _list_item_labels(key, meta)
            }
        )
        return StageOutput(batch=out, token=token)

    def _resolve_expval_mode(
        self,
        terms_by_node: Iterable[tuple[SparsePauliOp, ...]],
        env: PipelineEnv,
    ) -> tuple[_ResolvedGroupingStrategy, tuple[int, ...] | None]:
        """Resolve backend-aware grouping and optional estimator budgets.

        ``terms_by_node`` holds each node's non-identity terms per observable.
        """
        estimator_samples = env.estimator_samples
        if estimator_samples is not None:
            self.check_estimator_sampling(env.backend)
            sample_budgets = estimator_samples
        else:
            sample_budgets = None

        strategy: _ResolvedGroupingStrategy = self._grouping_strategy
        # The analytic path emits one ham_ops shared by every measured node.
        measured_terms = [
            terms for terms in terms_by_node if any(term.size for term in terms)
        ]
        if env.backend.supports_expval and all(
            terms == measured_terms[0] for terms in measured_terms
        ):
            strategy = BACKEND_EXPVAL

        if self._shot_distribution is not None and strategy == BACKEND_EXPVAL:
            _warn_analytic_backend_ignores(
                "shot_distribution",
                env.backend,
                "per-group shot allocation does not change the (exact) result",
            )
        if self._grouping_strategy in _SHADOW_STRATEGIES and strategy == BACKEND_EXPVAL:
            _warn_analytic_backend_ignores(
                f"grouping_strategy={self._grouping_strategy!r}",
                env.backend,
                "the exact result is returned and no shadow is measured",
            )

        return strategy, sample_budgets

    # ------------------------------------------------------------------ #
    # Expval path
    # ------------------------------------------------------------------ #

    def _expand_expval(
        self,
        batch: MetaCircuitBatch,
        env: PipelineEnv,
        qasm_factory: Callable[..., tuple[str, ...]],
    ) -> StageOutput[MetaCircuitBatch]:
        """Group observables and generate measurement QASM (or ham_ops).

        ``qasm_factory`` maps ``(surviving_groups, n_qubits, measure_all=...)``
        to one measurement QASM per group.
        """
        memos = self._memoize_batch(batch)
        splits_by_key = {key: memo.splits for key, memo in memos.items()}
        strategy, sample_budgets = self._resolve_expval_mode(
            [tuple(terms for terms, _ in splits) for splits in splits_by_key.values()],
            env,
        )

        result: MetaCircuitBatch = {}
        items: dict[tuple, _MeasuredItem] = {}
        sample_union: SparsePauliOp | None = None

        # Full measurement when opted out, COUNTS/PROBS override, or the analytic
        # _backend_expval path (its all-identity sentinel would be rejected).
        raw_format = (
            self._result_format_override
            if self._result_format_override in (ResultFormat.COUNTS, ResultFormat.PROBS)
            else None
        )
        reads_raw = raw_format is not None
        measure_all = self._measure_all or strategy == BACKEND_EXPVAL or reads_raw

        for key, meta in batch.items():
            splits = splits_by_key[key]
            if sample_budgets is not None and len(splits) != 1:
                raise ValueError(
                    "estimator_samples requires one scalar observable per circuit."
                )
            # Identity terms are exact offsets, added in reduce.
            observable, identities = zip(*splits)
            constant_offsets = tuple(
                math.fsum(identity.coeffs.real) for identity in identities
            )
            item_labels = _list_item_labels(key, meta)
            if all(member.size == 0 for member in observable):
                # Runs only under a COUNTS/PROBS override, measuring every qubit.
                (measure_qasm,) = qasm_factory(((),), meta.n_qubits, measure_all=True)
                result[key] = (
                    meta.set_observable(observable, validated=True)
                    .set_measurement_bodies(((((OBS_GROUP_AXIS, 0),), measure_qasm),))
                    .set_measurement_groups(((),))
                    .set_result_format(ResultFormat.EXPVALS)
                )
                postprocessor = _build_postprocessor(
                    observable, [[] for _ in observable], [[]], 0
                )
                items.update(
                    dict.fromkeys(
                        item_labels,
                        _MeasuredItem(
                            None if reads_raw else postprocessor, constant_offsets
                        ),
                    )
                )
                continue

            if strategy in _SHADOW_STRATEGIES:
                union_obs, per_obs_term_indices, labels = _build_observable_union(
                    observable, meta.n_qubits
                )
                codes = _encode_paulis(union_obs.paulis)
                squared_coefficients = _sum_squared_coefficients(
                    observable, per_obs_term_indices, len(labels)
                )
                method = _make_shadow_method(
                    strategy, codes, squared_coefficients, env.rng
                )
                measurement_groups, partition_indices, plans = _plan_shadow_shots(
                    labels, method, env, sample_budgets
                )
                if not method.is_random:
                    _warn_uncovered_terms(key, partition_indices, squared_coefficients)
            else:
                (
                    measurement_groups,
                    partition_indices,
                    union_obs,
                    per_obs_term_indices,
                ) = memos[key].group_terms(strategy, meta.n_qubits)
                plans = _plan_spec_shots(
                    key,
                    union_obs,
                    measurement_groups,
                    partition_indices,
                    env,
                    self._shot_distribution,
                    sample_budgets,
                )
            if sample_union is None:
                sample_union = union_obs
            postprocessor = _build_postprocessor(
                observable, per_obs_term_indices, partition_indices, len(union_obs)
            )
            surviving_indices = sorted(
                {group_idx for plan in plans for group_idx in plan.surviving_indices}
            )
            if not surviving_indices:
                raise ValueError(
                    f"shot_distribution assigned zero shots to every measurement "
                    f"group of '{key}', so no circuit can be submitted. Raise the "
                    "backend's shot count or use an allocation that keeps at least "
                    "one group."
                )

            if len(surviving_indices) > 1 and raw_format is not None:
                raise ContractViolation(
                    f"result_format_override={raw_format.name} "
                    f"reads one histogram per circuit, but the observable of {key} "
                    f"needs {len(surviving_indices)} measurement groups in different "
                    "bases. Use an observable whose terms commute qubit-wise, or no "
                    "override."
                )
            surviving_groups = tuple(measurement_groups[i] for i in surviving_indices)
            measurement_qasms = qasm_factory(
                surviving_groups, meta.n_qubits, measure_all=measure_all
            )
            tagged_measurement_qasms = tuple(
                (((OBS_GROUP_AXIS, orig_idx),), meas_qasm)
                for orig_idx, meas_qasm in zip(surviving_indices, measurement_qasms)
            )

            # Keep all groups: results are indexed by their original obs_group tag.
            new_meta = (
                meta.set_observable(observable, validated=True)
                .set_measurement_bodies(tagged_measurement_qasms)
                .set_measurement_groups(measurement_groups)
                .set_result_format(ResultFormat.EXPVALS)
            )
            if sample_budgets is not None:
                new_meta = new_meta.set_group_shots(
                    [plan.shots_by_group or {} for plan in plans]
                )
            else:
                (shot_plan,) = plans
                # Analytic expval ignores shots and rejects shot_groups.
                if shot_plan.shots_by_group is not None and strategy != BACKEND_EXPVAL:
                    new_meta = new_meta.set_group_shots([shot_plan.shots_by_group])
            result[key] = new_meta
            items.update(
                dict.fromkeys(
                    item_labels,
                    _MeasuredItem(
                        None if reads_raw else postprocessor,
                        constant_offsets,
                        plans,
                    ),
                )
            )

        if strategy == BACKEND_EXPVAL and sample_union is not None:
            ham_ops = _sparse_pauli_op_to_ham_string(sample_union)
            result = {
                key: meta.set_backend_ham_ops(ham_ops) for key, meta in result.items()
            }

        token = MeasurementToken(
            items,
            effective_strategy=strategy,
            n_observable_terms=0 if sample_union is None else len(sample_union),
        )
        return StageOutput(batch=result, token=token)

    # ------------------------------------------------------------------ #
    def introspect(
        self,
        batch: MetaCircuitBatch,
        env: PipelineEnv,
        token: StageToken,
    ) -> dict[str, Any]:
        spec_key, meta = next(
            (
                (key, m)
                for key, m in batch.items()
                if m.observable is None or any(obs.size for obs in m.observable)
            ),
            (None, None),
        )
        effective_strategy = token.effective_strategy
        strategy = effective_strategy or self._grouping_strategy
        info: dict[str, Any] = {
            "strategy": "analytic" if strategy == BACKEND_EXPVAL else strategy
        }
        if self._result_format_override is not None:
            info["result_format_override"] = self._result_format_override.name
        if meta is None:
            if batch:
                info["n_groups"] = 0
                info["n_pauli_terms"] = 0
            return info

        if effective_strategy == BACKEND_EXPVAL:
            info["strategy"] = "analytic"
            info["n_groups"] = 1
            if token.n_observable_terms is not None:
                info["n_pauli_terms"] = token.n_observable_terms
            return info

        groups = meta.measurement_groups
        if not groups:
            # Computational-basis readout: nothing was grouped.
            info.pop("strategy", None)
            info["readout"] = "computational basis (no observable)"
            if meta.measured_wires != tuple(range(meta.n_qubits)):
                info["measured_wires"] = meta.measured_wires
            return info

        info["n_groups"] = len(groups)
        # The whole observable: shadow bases can leave terms out of every group.
        info["n_pauli_terms"] = token.n_observable_terms
        # This spec's plans, one per parameter set under estimator budgets.
        plans = list(
            {
                id(plan): plan
                for label, entry in token.items()
                if label[: len(spec_key)] == spec_key
                for plan in entry.shot_plans
                if plan is not None
            }.values()
        )
        device_shots = sum(sum((plan.shots_by_group or {}).values()) for plan in plans)
        if effective_strategy in _SHADOW_STRATEGIES:
            # Empty snapshots count toward the estimate but are never submitted.
            empty_snapshots = sum(plan.empty_draws for plan in plans)
            info["snapshots"] = empty_snapshots + device_shots
            info["empty_snapshots"] = empty_snapshots
        if env.estimator_samples is not None:
            info["estimator_samples_per_param_set"] = list(env.estimator_samples)
            info["device_shots"] = device_shots
        info["measured_qubits"] = (
            "all" if self._measure_all else "per group (observable support only)"
        )
        # Most terms in one group, and most qubits any group's basis change touches.
        info["largest_group_size"] = max(len(g) for g in groups)
        info["largest_group_width"] = max(
            len({q for label in g for q, c in enumerate(str(label)) if c != "I"})
            for g in groups
        )

        allocations = [plan.shots_by_group for plan in plans if plan.shots_by_group]
        if allocations:
            shots = [n for allocation in allocations for n in allocation.values()]
            info["shots_per_group_range"] = [min(shots), max(shots)]
            # Zero-shot groups are dropped, so fewer than n_groups may be submitted.
            submitted = max(len(allocation) for allocation in allocations)
            if submitted != len(groups):
                info["n_groups_submitted"] = submitted
        else:
            info["shots_per_circuit"] = env.effective_shots
        return info

    # ------------------------------------------------------------------ #
    # Reduce
    # ------------------------------------------------------------------ #

    def _estimate_cost_variance(
        self,
        raw: ChildResults,
        batch: MetaCircuitBatch,
        row_node: Mapping[NodeKey, NodeKey],
        row_plans: Mapping[NodeKey, _GroupShotPlan | None],
    ) -> dict[tuple[NodeKey, ...], CostVariance]:
        """Estimate variance according to this stage's sampling strategy; the
        cost values of rows that share one random group draw form one block."""
        group_of = {key: dict(key)[OBS_GROUP_AXIS] for key in raw}
        sampled = {key: plan for key, plan in row_plans.items() if plan is not None}
        if any(plan.is_selection_random for plan in sampled.values()):
            reads = _read_wrs_values(
                raw,
                batch,
                row_node,
                {
                    key: plan.term_weights_by_group[group_of[key]]
                    for key, plan in sampled.items()
                },
            )
            return _counts_to_wrs_cost_variance(
                reads,
                {key: plan.empty_draws for key, plan in sampled.items()},
                {key: id(plan) for key, plan in sampled.items()},
            )
        term_factors: dict[int, dict[int, CostVariance]] = {}
        factors_by_row: dict[NodeKey, CostVariance] = {}
        for key, plan in sampled.items():
            factors = term_factors.setdefault(id(plan), plan.compute_term_factors())
            factors_by_row[key] = factors.get(group_of[key], 1.0)
        variances = _counts_to_cost_variance(raw, batch, row_node, factors_by_row)
        return {(key,): variance for key, variance in variances.items()}

    def reduce(
        self,
        results: GroupResults,
        env: PipelineEnv,
        token: _MeasuredItem,
        *,
        key: Mapping[str, Any],
    ) -> Any:
        """One circuit's expectation values from its groups' term results, or its
        one histogram when it is read raw."""
        postprocessor = token.postprocessor
        if postprocessor is None:
            (histogram,) = results.values()
            return histogram
        grouped = _apply_group_shot_plan(
            dict(results), token.select_plan(key.get(PARAM_SET_AXIS))
        )
        combined = postprocessor([grouped[idx] for idx in sorted(grouped)])
        return [
            value + offset
            for value, offset in zip(combined, token.constant_offsets, strict=True)
        ]

    def _build_operations(
        self, groups: _Groups, token: StageToken, env: PipelineEnv
    ) -> list[_Operation] | None:
        entries = groups.select_entries(self, token)
        plans = [
            entry.select_plan(groups.read_param_set(group))
            for group, entry in enumerate(entries)
        ]
        variants: dict[
            tuple[int, int], tuple[_MeasuredItem, _GroupShotPlan | None, list[int]]
        ] = {}
        for group, (entry, plan) in enumerate(zip(entries, plans)):
            variants.setdefault((id(entry), id(plan)), (entry, plan, []))[2].append(
                group
            )
        return [
            _build_measurement_affine(
                groups, groups.read_labels(), list(variants.values())
            )
        ]
