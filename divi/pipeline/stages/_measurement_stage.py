# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import math
import warnings
from collections.abc import Callable, Hashable, Iterable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple, get_args

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from divi.backends import CircuitRunner
from divi.circuits import measurement_qasms_from_groups
from divi.circuits._conversions import _sparse_pauli_op_to_ham_string
from divi.hamiltonians._term_ops import _split_identity_terms
from divi.pipeline._grouping import (
    BACKEND_EXPVAL,
    BACKEND_EXPVAL_GROUPS,
    GroupingStrategy,
    _build_observable_union,
    _compute_measurement_groups,
    _create_postprocessing_fn,
    _encode_paulis,
    _ResolvedGroupingStrategy,
)
from divi.pipeline._postprocessing import (
    _counts_to_cost_variance,
    _counts_to_wrs_cost_variance,
)
from divi.pipeline._result_keys_operations import (
    OBS_GROUP_AXIS,
    PARAM_SET_AXIS,
    _find_batch_key,
    group_by_base_key,
    reduce_postprocess_ordered,
    strip_axis_from_label,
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
    BundleStage,
    ChildResults,
    ContractViolation,
    CostVariance,
    MetaCircuitBatch,
    PipelineEnv,
    ResultFormat,
    StageOutput,
    StageToken,
)

PROBS_MEAS_AXIS = "meas"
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
            stacklevel=2,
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
) -> dict[tuple, _GroupShotPlan]:
    """Build the execution plans for one observable specification."""
    distribution = shot_distribution if sample_budgets is None else "weighted_random"
    return {
        key: _plan_group_shots(
            key,
            observable,
            measurement_groups,
            partition_indices,
            env,
            distribution,
            total_shots=budget,
        )
        for key, budget in _assign_plan_budgets(spec_key, env, sample_budgets).items()
    }


def _assign_plan_budgets(
    spec_key: tuple, env: PipelineEnv, sample_budgets: Sequence[int] | None
) -> dict[tuple, int]:
    """The spec's shot budget, or one estimator budget per parameter set."""
    if sample_budgets is None:
        return {spec_key: env.effective_shots}
    return {
        (*spec_key, (PARAM_SET_AXIS, param_idx)): budget
        for param_idx, budget in enumerate(sample_budgets)
    }


def _plan_shadow_shots(
    spec_key: tuple,
    labels: Sequence[str],
    method: _ShadowMethod,
    env: PipelineEnv,
    sample_budgets: Sequence[int] | None,
) -> tuple[tuple[tuple[str, ...], ...], list[list[int]], dict[tuple, _GroupShotPlan]]:
    """Select classical-shadow snapshots with ``method`` over the union terms
    and build one plan per selection.

    Each parameter set with an estimator budget draws independently; the
    groups are the union of every draw's cover patterns, and a plan treats the
    groups it did not draw as missing. Returns ``(groups, cover_indices, plans)``.
    """
    budget_by_key = _assign_plan_budgets(spec_key, env, sample_budgets)
    draws = {key: method.draw_covers(budget) for key, budget in budget_by_key.items()}

    patterns, _ = _count_unique_rows(
        np.concatenate([covers for covers, _, _ in draws.values()])
    )
    if not len(patterns):
        patterns = np.eye(1, len(labels), dtype=bool)
    group_by_pattern = {pattern.tobytes(): idx for idx, pattern in enumerate(patterns)}
    cover_indices = [np.flatnonzero(pattern).tolist() for pattern in patterns]
    groups = tuple(tuple(labels[term] for term in terms) for terms in cover_indices)

    plans: dict[tuple, _GroupShotPlan] = {}
    for key, (covers, counts, empty_draws) in draws.items():
        shots_by_group = {
            group_by_pattern[pattern.tobytes()]: int(count)
            for pattern, count in zip(covers, counts)
        }
        budget = budget_by_key[key]
        weights = method.weigh_terms(counts @ covers, budget)
        plan_weights = {idx: weights[cover_indices[idx]] for idx in shots_by_group}
        if not shots_by_group:
            # One empty draw runs group 0 at zero weight, so the plan has a result.
            shots_by_group = {0: 1}
            empty_draws -= 1
            plan_weights = {**plan_weights, 0: np.zeros(len(cover_indices[0]))}
        plans[key] = _GroupShotPlan(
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
    return groups, cover_indices, plans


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
        stacklevel=4,
    )


@dataclass(frozen=True)
class MeasurementToken:
    """Token carrying measurement metadata from expand to reduce."""

    postprocess_fn_by_spec: dict[object, Callable] = field(default_factory=dict)
    """Per-spec postprocessing functions (combine groups with coefficients)."""

    group_shot_plans_by_spec: dict[tuple, _GroupShotPlan] = field(default_factory=dict)
    """Per-spec execution and estimator-adjustment plans."""

    constant_offsets_by_spec: dict[tuple, tuple[float, ...]] = field(
        default_factory=dict
    )
    """Exact per-observable identity contributions, added to every estimate."""

    is_probs: bool = False
    """True when this is a probabilities measurement (no observable grouping)."""

    effective_strategy: str | None = None
    """Strategy actually used (may differ from user-configured when auto-promoted
    to ``_backend_expval``). ``None`` for the probs path."""

    n_observable_terms: int | None = None
    """Number of distinct Pauli terms the first measured spec's observables measure,
    whether or not a measurement group covers each. ``None`` for the probs
    path."""

    def scoped_to(
        self, foreign_key: tuple, foreign_axes: AbstractSet[str]
    ) -> "MeasurementToken":
        """Select and strip metadata for one downstream-axis reduction group."""
        foreign_set = set(foreign_key)

        def scoped(entries: dict) -> dict:
            return {
                tuple(axis for axis in key if axis[0] not in foreign_axes): value
                for key, value in entries.items()
                if {
                    axis
                    for axis in key
                    if isinstance(axis, tuple) and axis[0] in foreign_axes
                }
                <= foreign_set
            }

        return replace(
            self,
            postprocess_fn_by_spec=scoped(self.postprocess_fn_by_spec),
            group_shot_plans_by_spec=scoped(self.group_shot_plans_by_spec),
            constant_offsets_by_spec=scoped(self.constant_offsets_by_spec),
        )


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

    During ``reduce``, combines measurement groups using the postprocessing
    function from ``_compute_measurement_groups``.
    """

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
            tagged_measurement_qasms = ((((PROBS_MEAS_AXIS, 0),), measure_qasm),)
            out[key] = meta.set_measurement_bodies(
                tagged_measurement_qasms
            ).set_result_format(ResultFormat.PROBS)

        token = MeasurementToken(is_probs=True)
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
            sample_budgets = estimator_samples.by_param_set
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
        postprocess_fn_by_spec: dict[object, Callable] = {}
        group_shot_plans_by_spec: dict[tuple, _GroupShotPlan] = {}
        constant_offsets_by_spec: dict[tuple, tuple[float, ...]] = {}
        sample_union: SparsePauliOp | None = None

        # Full measurement when opted out, COUNTS/PROBS override, or the analytic
        # _backend_expval path (its all-identity sentinel would be rejected).
        measure_all = (
            self._measure_all
            or strategy == BACKEND_EXPVAL
            or self._result_format_override in (ResultFormat.COUNTS, ResultFormat.PROBS)
        )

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
            spec_keys = _assign_plan_budgets(key, env, sample_budgets)
            constant_offsets_by_spec.update(dict.fromkeys(spec_keys, constant_offsets))
            if all(member.size == 0 for member in observable):
                # Runs only under a COUNTS/PROBS override, measuring every qubit.
                (measure_qasm,) = qasm_factory(((),), meta.n_qubits, measure_all=True)
                result[key] = (
                    meta.set_observable(observable, validated=True)
                    .set_measurement_bodies(((((OBS_GROUP_AXIS, 0),), measure_qasm),))
                    .set_measurement_groups(((),))
                    .set_result_format(ResultFormat.EXPVALS)
                )
                postprocessing_fn = _create_postprocessing_fn(
                    observable, [[] for _ in observable], [[]], 0
                )
                postprocess_fn_by_spec.update(
                    dict.fromkeys(spec_keys, postprocessing_fn)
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
                    key, labels, method, env, sample_budgets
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
            group_shot_plans_by_spec.update(plans)
            postprocessing_fn = _create_postprocessing_fn(
                observable, per_obs_term_indices, partition_indices, len(union_obs)
            )
            surviving_indices = sorted(
                {
                    group_idx
                    for plan in plans.values()
                    for group_idx in plan.surviving_indices
                }
            )
            if not surviving_indices:
                raise ValueError(
                    f"shot_distribution assigned zero shots to every measurement "
                    f"group of '{key}', so no circuit can be submitted. Raise the "
                    "backend's shot count or use an allocation that keeps at least "
                    "one group."
                )

            if len(surviving_indices) > 1 and self._result_format_override in (
                ResultFormat.COUNTS,
                ResultFormat.PROBS,
            ):
                raise ContractViolation(
                    f"result_format_override={self._result_format_override.name} "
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
                new_meta = new_meta.set_param_group_shots(
                    {
                        param_idx: plans[
                            (*key, (PARAM_SET_AXIS, param_idx))
                        ].shots_by_group
                        or {}
                        for param_idx in range(len(sample_budgets))
                    }
                )
            else:
                shot_plan = plans[key]
                # Analytic expval ignores shots and rejects shot_groups.
                if shot_plan.shots_by_group is not None and strategy != BACKEND_EXPVAL:
                    new_meta = new_meta.set_group_shots(shot_plan.shots_by_group)
            result[key] = new_meta
            postprocess_fn_by_spec.update(dict.fromkeys(plans, postprocessing_fn))

        if strategy == BACKEND_EXPVAL and sample_union is not None:
            ham_ops = _sparse_pauli_op_to_ham_string(sample_union)
            result = {
                key: meta.set_backend_ham_ops(ham_ops) for key, meta in result.items()
            }

        token = MeasurementToken(
            postprocess_fn_by_spec=postprocess_fn_by_spec,
            effective_strategy=strategy,
            n_observable_terms=0 if sample_union is None else len(sample_union),
            group_shot_plans_by_spec=group_shot_plans_by_spec,
            constant_offsets_by_spec=constant_offsets_by_spec,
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
        effective_strategy = getattr(token, "effective_strategy", None)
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

        # Analytic expval carries sentinel groups; check them too, since the
        # strategy is only known from the token.
        if (
            effective_strategy == BACKEND_EXPVAL
            or meta.measurement_groups == BACKEND_EXPVAL_GROUPS
        ):
            info["strategy"] = "analytic"
            info["n_groups"] = 1
            if getattr(token, "n_observable_terms", None) is not None:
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
        info["n_pauli_terms"] = getattr(token, "n_observable_terms", None)
        # This spec's plans, one per parameter set under estimator budgets.
        plans = [
            plan
            for key, plan in getattr(token, "group_shot_plans_by_spec", {}).items()
            if _find_batch_key(key, batch.keys()) == spec_key
        ]
        device_shots = sum(sum((plan.shots_by_group or {}).values()) for plan in plans)
        if effective_strategy in _SHADOW_STRATEGIES:
            # Empty snapshots count toward the estimate but are never submitted.
            empty_snapshots = sum(plan.empty_draws for plan in plans)
            info["snapshots"] = empty_snapshots + device_shots
            info["empty_snapshots"] = empty_snapshots
        if env.estimator_samples is not None:
            info["estimator_samples_per_param_set"] = list(
                env.estimator_samples.by_param_set
            )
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

        spec_pgs = next((m.group_shots for m in batch.values() if m.group_shots), None)
        if spec_pgs:
            info["shots_per_group_range"] = [
                min(spec_pgs.values()),
                max(spec_pgs.values()),
            ]
            # Zero-shot groups are dropped, so fewer than n_groups may be submitted.
            if len(spec_pgs) != len(groups):
                info["n_groups_submitted"] = len(spec_pgs)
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
        token: StageToken,
    ) -> dict[tuple, CostVariance]:
        """Estimate variance according to this stage's sampling strategy."""
        random_plans = {
            key: plan
            for key, plan in token.group_shot_plans_by_spec.items()
            if plan.is_selection_random
        }
        if random_plans:
            return _counts_to_wrs_cost_variance(
                raw,
                batch,
                {key: plan.term_weights_by_group for key, plan in random_plans.items()},
                {key: plan.empty_draws for key, plan in random_plans.items()},
            )
        return _counts_to_cost_variance(
            raw,
            batch,
            {
                key: plan.compute_term_factors()
                for key, plan in token.group_shot_plans_by_spec.items()
            },
        )

    def reduce(
        self, results: ChildResults, env: PipelineEnv, token: StageToken
    ) -> ChildResults:
        """Combine measurement groups (expval) or strip meas axis (probs)."""
        if token.is_probs:
            return self._reduce_probs(results)
        if self._result_format_override in (ResultFormat.COUNTS, ResultFormat.PROBS):
            return self._reduce_raw(results)
        return self._reduce_expval(results, token)

    @staticmethod
    def _reduce_strip_axis(results: ChildResults, axis_name: str) -> ChildResults:
        """Identity reduce: drop ``axis_name`` from each key, values untouched."""
        return {
            strip_axis_from_label(key, axis_name): value
            for key, value in results.items()
        }

    @classmethod
    def _reduce_probs(cls, results: ChildResults) -> ChildResults:
        """Strip the meas axis from probs results (identity reduce)."""
        return cls._reduce_strip_axis(results, PROBS_MEAS_AXIS)

    @classmethod
    def _reduce_raw(cls, results: ChildResults) -> ChildResults:
        """Strip the obs_group axis without postprocessing.

        Used when the expand path grouped observables but the caller
        requested raw counts or probabilities instead of expectation values.
        """
        return cls._reduce_strip_axis(results, OBS_GROUP_AXIS)

    def _reduce_expval(
        self, results: ChildResults, token: MeasurementToken
    ) -> ChildResults:
        """Combine expval results across measurement groups."""
        grouped = group_by_base_key(results, OBS_GROUP_AXIS, indexed=True)
        grouped = {
            base_key: _apply_group_shot_plan(
                group_dict, token.group_shot_plans_by_spec.get(base_key)
            )
            for base_key, group_dict in grouped.items()
        }

        postprocess_fn_by_base = {
            base_key: token.postprocess_fn_by_spec[base_key] for base_key in grouped
        }
        reduced = reduce_postprocess_ordered(grouped, postprocess_fn_by_base)
        return {
            base_key: [
                obs_value + offset
                for obs_value, offset in zip(
                    value, token.constant_offsets_by_spec[base_key], strict=True
                )
            ]
            for base_key, value in reduced.items()
        }
