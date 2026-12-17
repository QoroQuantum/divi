# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Value post-processing: convert raw backend results into reduce-chain values.

These turn shot counts (or expval-native dicts) into the value format the reduce
chain expects — expectation values, probability distributions, or shot-noise
variance.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import chain, repeat
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

from divi.circuits import MetaCircuit
from divi.pipeline._compilation import _find_row_node
from divi.pipeline.abc import OBS_GROUP_AXIS, ChildResults, CostVariance, NodeKey

# ---------------------------------------------------------------------------
# Expectation-value computation helpers
# ---------------------------------------------------------------------------

#: One row's measured bitstrings' weighted values and their counts.
_WeightedShots = tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]

_BIT_CHARS = frozenset("01")
_PAULI_CHARS = frozenset("IXYZ")


def _compute_bitstring_eigenvalues(
    bitstrings: Sequence[str], pauli_labels: Sequence[str], n_qubits: int
) -> npt.NDArray[np.float64]:
    """Return Pauli eigenvalues for each measured bitstring.

    ``pauli_labels`` must use the same bit order as ``bitstrings``.
    """
    n_states = len(bitstrings)
    lengths = np.fromiter(map(len, bitstrings), dtype=np.intp, count=n_states)
    wrong_width = np.flatnonzero(lengths != n_qubits)
    if wrong_width.size:
        offending = bitstrings[wrong_width[0]]
        raise ValueError(
            f"Backend returned {len(offending)}-bit histogram keys "
            f"for the {n_qubits}-qubit circuit; expected full-width keys "
            f"(creg c[{n_qubits}]). Partial-measurement circuits must still "
            f"report all classical bits. If your backend cannot, set "
            f"measure_all_qubits=True to measure the full register."
        )
    try:
        encoded = "".join(bitstrings).encode("ascii")
        state_bits = np.frombuffer(encoded, dtype=np.uint8).reshape(
            n_states, n_qubits
        ) - np.uint8(ord("0"))
    except UnicodeEncodeError:
        state_bits = None
    if state_bits is None or (state_bits > 1).any():
        malformed = next(bs for bs in bitstrings if not set(bs) <= _BIT_CHARS)
        raise ValueError(f"Backend returned a non-binary histogram key: {malformed!r}.")

    for label in pauli_labels:
        if len(label) != n_qubits:
            raise ValueError(
                f"Expected a {n_qubits}-character Pauli label, got {len(label)}."
            )
        if not set(label) <= _PAULI_CHARS:
            raise ValueError(f"Pauli label {label!r} contains characters outside IXYZ.")

    label_chars = np.frombuffer(
        "".join(pauli_labels).encode("ascii"), dtype=np.uint8
    ).reshape(len(pauli_labels), n_qubits)
    # Active-qubit counts are integers far below float32's exact limit of 2**24.
    active = (label_chars != ord("I")).astype(np.float32)
    parity = (active @ state_bits.T.astype(np.float32)) % 2
    return 1.0 - 2.0 * parity.astype(np.float64)


class _Basis(NamedTuple):
    """Histograms measured with the same Pauli labels on the same width, their
    counts listed flat over the union of their measured states."""

    branch_keys: tuple[NodeKey, ...]
    node_keys: tuple[NodeKey, ...]
    labels: tuple[str, ...]
    n_observables: int
    """How many observables each histogram's node has."""
    eigenvalues: npt.NDArray[np.float64]
    """Each label's ±1 eigenvalue in each state, ``(n_labels, n_states)``."""
    rows: npt.NDArray[np.intp]
    """Each count's histogram."""
    states: npt.NDArray[np.intp]
    """Each count's state."""
    counts: npt.NDArray[np.float64]
    shots: npt.NDArray[np.float64]
    """Each histogram's total."""

    def compute_expectations(self) -> npt.NDArray[np.float64]:
        """Each histogram's expectation of each label, ``(n_histograms,
        n_labels)``; zero for an empty histogram."""
        n_histograms, n_states = len(self.shots), self.eigenvalues.shape[1]
        index_size = np.dtype(np.intp).itemsize
        dense_bytes = n_histograms * n_states * np.dtype(np.float64).itemsize
        sparse_bytes = (
            len(self.counts) * (np.dtype(np.float64).itemsize + index_size)
            + (n_histograms + 1) * index_size
        )
        if n_histograms * n_states > 1_000_000 and sparse_bytes < dense_bytes:
            # Large batches usually contain sparse histograms: CSR storage avoids
            # materialising every histogram/state pair.
            count_matrix = csr_matrix(
                (self.counts, (self.rows, self.states)), shape=(n_histograms, n_states)
            )
        else:
            count_matrix = np.zeros((n_histograms, n_states))
            count_matrix[self.rows, self.states] = self.counts
        totals = np.where(self.shots == 0, 1.0, self.shots)
        return count_matrix @ self.eigenvalues.T / totals[:, None]

    def compute_values(
        self, coefficients: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Each count's state's value ``Σ_P a_P λ_P`` for every histogram's
        ``(n_labels, n_outputs)`` ``coefficients`` ``a``, ``(n_counts,
        n_outputs)``."""
        return np.einsum(
            "nlk,ln->nk", coefficients[self.rows], self.eigenvalues[:, self.states]
        )

    def split_by_row(self, values: npt.NDArray[Any]) -> list[npt.NDArray[Any]]:
        """``values``, one per count, split into each histogram's."""
        ends = np.cumsum(np.bincount(self.rows, minlength=len(self.shots)))[:-1]
        return np.split(values, ends)


def _build_basis(
    labels: tuple[str, ...],
    n_qubits: int,
    n_observables: int,
    members: Sequence[tuple[NodeKey, NodeKey, Mapping[str, int]]],
) -> _Basis:
    """The basis of ``members``' ``(branch key, node key, histogram)``."""
    branch_keys, node_keys, histograms = zip(*members) if members else ((), (), ())
    states_of = {
        bitstring: index
        for index, bitstring in enumerate(
            dict.fromkeys(chain.from_iterable(histograms))
        )
    }
    lengths = np.fromiter(map(len, histograms), dtype=np.intp, count=len(histograms))
    n_counts = int(lengths.sum())
    rows = np.repeat(np.arange(len(histograms)), lengths)
    counts = np.fromiter(
        chain.from_iterable(histogram.values() for histogram in histograms),
        dtype=np.float64,
        count=n_counts,
    )
    return _Basis(
        branch_keys,
        node_keys,
        labels,
        n_observables,
        _compute_bitstring_eigenvalues(list(states_of), labels, n_qubits),
        rows,
        np.fromiter(
            map(states_of.__getitem__, chain.from_iterable(histograms)),
            dtype=np.intp,
            count=n_counts,
        ),
        counts,
        np.bincount(rows, weights=counts, minlength=len(histograms)),
    )


def _group_by_basis(
    raw: ChildResults,
    batch: Mapping[Any, MetaCircuit],
    row_node: Mapping[NodeKey, NodeKey],
) -> list[_Basis]:
    """``raw``'s histograms grouped by measured labels, width and number of
    observables, each group tabulated as one basis.

    Raises:
        TypeError: If a result is not a bitstring→count histogram.
    """
    members: defaultdict[tuple, list] = defaultdict(list)
    for branch_key, counts in raw.items():
        node_key = _find_row_node(row_node, branch_key)
        node = batch[node_key]
        group = node.measurement_groups[cast(int, dict(branch_key)[OBS_GROUP_AXIS])]
        members[
            tuple(map(str, group)), node.n_qubits, len(node.observable or ())
        ].append((branch_key, node_key, _check_histogram(branch_key, counts)))
    return [
        _build_basis(labels, n_qubits, n_observables, rows)
        for (labels, n_qubits, n_observables), rows in members.items()
    ]


def _build_row_scales(
    basis: _Basis, scale_by_row: Mapping[NodeKey, Any]
) -> npt.NDArray[np.float64]:
    """Each histogram's per-label factor in ``scale_by_row`` (``1`` when absent),
    ``(n_histograms, n_labels)``."""
    scales = np.ones((len(basis.branch_keys), len(basis.labels)))
    for row, key in enumerate(basis.branch_keys):
        if key in scale_by_row:
            scales[row] = scale_by_row[key]
    return scales


def _build_row_coefficients(
    basis: _Basis,
    batch: Mapping[Any, MetaCircuit],
    scales: npt.NDArray[np.float64],
    tables: dict[NodeKey, dict[str, npt.NDArray[np.float64]]],
) -> npt.NDArray[np.float64]:
    """Each histogram's coefficient of each label in each of its node's
    observables, times the histogram's per-label ``scales``: ``(n_histograms,
    n_labels, n_observables)``. ``tables`` caches each node's coefficient table
    across bases."""
    absent = np.zeros(basis.n_observables)
    by_node = {}
    for node_key in dict.fromkeys(basis.node_keys):
        if node_key not in tables:
            tables[node_key] = _build_coefficient_table(batch[node_key])
        table = tables[node_key]
        by_node[node_key] = np.stack(
            [table.get(label, absent) for label in basis.labels]
        )
    coefficients = np.stack([by_node[key] for key in basis.node_keys])
    return coefficients * scales[:, :, None]


def _check_histogram(branch_key: tuple, counts: Any) -> Mapping[str, int]:
    """Return a backend histogram unchanged.

    Raises:
        TypeError: If ``counts`` is not a mapping keyed by bitstrings.
    """
    if not isinstance(counts, Mapping):
        found = type(counts).__name__
    elif not all(map(isinstance, counts, repeat(str))):
        found = f"a {type(counts).__name__} not keyed by bitstrings"
    else:
        return counts
    raise TypeError(
        "Expected a bitstring→count histogram from the backend for branch "
        f"{branch_key!r}, got {found}."
    )


def _build_cost_key(branch_key: NodeKey) -> NodeKey:
    """The key a branch's cost value is reported under: its branch key without the
    ``obs_group`` axis."""
    return tuple(label for label in branch_key if label[0] != OBS_GROUP_AXIS)


def _counts_to_expvals(
    raw: ChildResults,
    batch: Mapping[Any, MetaCircuit],
    row_node: Mapping[NodeKey, NodeKey],
) -> ChildResults:
    """Convert shot counts → numeric expectation values.

    Called between *execute* and *_reduce* when ``env.result_format`` is
    ``EXPVALS`` and the backend does not support expval natively. Histograms
    measured in the same basis share one batched pass.

    Returns a ``{position: float}`` dict per branch key, one entry per term of
    the branch's measurement group.
    """
    values: ChildResults = {}
    for basis in _group_by_basis(raw, batch, row_node):
        for branch_key, row in zip(basis.branch_keys, basis.compute_expectations()):
            values[branch_key] = dict(enumerate(row.tolist()))
    return {branch_key: values[branch_key] for branch_key in raw}


def _counts_to_cost_variance(
    raw: ChildResults,
    batch: Mapping[Any, MetaCircuit],
    row_node: Mapping[NodeKey, NodeKey],
    factors_by_row: Mapping[NodeKey, CostVariance] | None = None,
) -> dict[tuple, CostVariance]:
    """Estimate the shot-noise variance of each cost value from raw counts,
    for groups whose shot counts are fixed in advance.

    A row's group scales term ``P`` by its factor ``f_gP`` in ``factors_by_row``
    (``1`` when absent), so the cost is ``Σ_g mean_g(y)`` over the per-shot
    values ``y = Σ_{P∈g} c_P f_gP λ_P`` of ±1 eigenvalues ``λ_P``. Groups are
    independent, so the variance is ``Σ_g Var_g(y) / M_g`` for ``M_g`` shots,
    covariance between a group's terms included. ``Var_g(y)`` is the mean of
    ``y²`` less the square of ``Σ_P c_P f_gP P̂``, where ``P̂ = Σ_g f_gP <P>_g``
    pools every group measuring ``P``, so a group of a single shot still
    contributes.

    Returns ``{cost_key: variance}``, where ``cost_key`` is the branch key with
    the ``obs_group`` axis stripped. A spec with several observables yields their
    covariance matrix, from :func:`_counts_to_observable_covariance`; a group
    with no shots, or a spec without an observable, yields ``nan``.
    """
    factors_by_row = factors_by_row or {}
    by_tuple = {
        key: counts
        for key, counts in raw.items()
        if len(batch[row_node[key]].observable or ()) > 1
    }
    singles = {key: counts for key, counts in raw.items() if key not in by_tuple}

    cost_ids: dict[tuple, int] = {}
    label_ids: dict[str, int] = {}
    invalid: set[int] = set()
    measured = []
    for basis in _group_by_basis(singles, batch, row_node):
        keys = np.array(
            [
                cost_ids.setdefault(_build_cost_key(key), len(cost_ids))
                for key in basis.branch_keys
            ]
        )
        invalid.update(keys[basis.shots <= 0].tolist())
        if basis.n_observables != 1:
            invalid.update(keys.tolist())
            continue
        labels = np.array(
            [label_ids.setdefault(label, len(label_ids)) for label in basis.labels]
        )
        measured.append((basis, keys, labels, _build_row_scales(basis, factors_by_row)))

    # Pool each term's estimate over the groups of a cost value that measure it.
    estimates = np.zeros((len(cost_ids), len(label_ids)))
    for basis, keys, labels, scales in measured:
        np.add.at(
            estimates, (keys[:, None], labels), scales * basis.compute_expectations()
        )

    tables: dict[NodeKey, dict[str, npt.NDArray[np.float64]]] = {}
    variances = np.zeros(len(cost_ids))
    for basis, keys, labels, scales in measured:
        coefficients = _build_row_coefficients(basis, batch, scales, tables)
        values = basis.compute_values(coefficients)[:, 0]
        shots = np.where(basis.shots > 0, basis.shots, 1.0)
        mean_square = np.bincount(basis.rows, basis.counts * values**2, len(shots))
        mean = np.sum(coefficients[:, :, 0] * estimates[keys[:, None], labels], axis=1)
        np.add.at(variances, keys, (mean_square / shots - mean**2) / shots)

    out: dict[tuple, CostVariance] = {
        key: float("nan") if index in invalid else max(0.0, float(variances[index]))
        for key, index in cost_ids.items()
    }
    out.update(
        _counts_to_observable_covariance(by_tuple, batch, row_node, factors_by_row)
    )
    return out


def _counts_to_observable_covariance(
    raw: ChildResults,
    batch: Mapping[Any, MetaCircuit],
    row_node: Mapping[NodeKey, NodeKey],
    factors_by_row: Mapping[NodeKey, CostVariance] | None = None,
) -> dict[tuple, npt.NDArray[np.float64]]:
    """Estimate the shot-noise covariance of each node's observables from counts.

    For groups with fixed shot counts ``M_g``, the covariance of the observable
    estimates is ``Σ_g Cov_g(y) / M_g`` over the per-shot values
    ``y_k = Σ_{P∈g} c_kP f_gP λ_P``, with ``f_gP`` as in
    :func:`_counts_to_cost_variance`. Identity terms carry no shot noise; a group
    with no shots makes its key's matrix ``nan``.

    Returns ``{cost_key: covariance}`` keyed like
    :func:`_counts_to_cost_variance`, one row and column per observable.
    """
    factors_by_row = factors_by_row or {}
    tables: dict[NodeKey, dict[str, npt.NDArray[np.float64]]] = {}
    out: dict[tuple, npt.NDArray[np.float64]] = {}
    for basis in _group_by_basis(raw, batch, row_node):
        coefficients = _build_row_coefficients(
            basis, batch, _build_row_scales(basis, factors_by_row), tables
        )
        for key, shots, states, counts, row_coefficients in zip(
            basis.branch_keys,
            basis.shots,
            basis.split_by_row(basis.states),
            basis.split_by_row(basis.counts),
            coefficients,
        ):
            if shots > 0:
                values = basis.eigenvalues[:, states].T @ row_coefficients
                mean = counts @ values / shots
                second = (counts[:, None] * values).T @ values / shots
                covariance = (second - np.outer(mean, mean)) / shots
            else:
                covariance = np.full((basis.n_observables,) * 2, np.nan)
            cost_key = _build_cost_key(key)
            out[cost_key] = out.get(cost_key, 0.0) + covariance
    return out


def _build_coefficient_table(node: MetaCircuit) -> dict[str, npt.NDArray[np.float64]]:
    """Big-endian Pauli label to the coefficient it has in each of ``node``'s
    observables."""
    observables = node.observable or ()
    table: dict[str, npt.NDArray[np.float64]] = {}
    for index, op in enumerate(observables):
        coeffs = np.real(np.asarray(op.coeffs)).astype(np.float64)
        for le_label, coeff in zip(op.paulis.to_labels(), coeffs, strict=True):
            label = le_label[::-1].ljust(node.n_qubits, "I")
            table.setdefault(label, np.zeros(len(observables)))[index] += coeff
    return table


def _read_wrs_values(
    raw: ChildResults,
    batch: Mapping[Any, MetaCircuit],
    row_node: Mapping[NodeKey, NodeKey],
    weights_by_row: Mapping[NodeKey, np.ndarray],
) -> dict[NodeKey, _WeightedShots | None]:
    """Each row's measured bitstrings' weighted values ``Σ_P c_P w_P λ_P`` and
    counts, ``w_P`` the row's group weight for term ``P`` (its inverse inclusion
    probability, in ``weights_by_row``) and ``λ_P`` the term's ±1 eigenvalue;
    ``None`` for a row with no shots or a cost of several observables."""
    tables: dict[NodeKey, dict[str, npt.NDArray[np.float64]]] = {}
    reads: dict[NodeKey, _WeightedShots | None] = {}
    for basis in _group_by_basis(raw, batch, row_node):
        if basis.n_observables != 1:
            reads.update(dict.fromkeys(basis.branch_keys))
            continue
        coefficients = _build_row_coefficients(
            basis, batch, _build_row_scales(basis, weights_by_row), tables
        )
        values = basis.compute_values(coefficients)[:, 0]
        for key, shots, row_values, row_counts in zip(
            basis.branch_keys,
            basis.shots,
            basis.split_by_row(values),
            basis.split_by_row(basis.counts),
        ):
            reads[key] = (row_values, row_counts) if shots > 0 else None
    return reads


def _counts_to_wrs_cost_variance(
    reads: Mapping[NodeKey, _WeightedShots | None],
    empty_draws_by_row: Mapping[NodeKey, int],
    draw_by_row: Mapping[NodeKey, Any],
) -> dict[tuple[NodeKey, ...], CostVariance]:
    """Shot-noise covariance of weighted-random-sampling cost estimators from
    their rows' weighted values (from :func:`_read_wrs_values`): one block per
    group draw (``draw_by_row``) over the cost values it measures.

    A cost value's variance is the sample variance of its weighted values over
    the draw's ``N`` samples, the draws that measured nothing
    (``empty_draws_by_row``) counting as zeros; it holds both quantum and
    group-selection noise. Cost values ``a`` and ``b`` of one draw share its
    group selection, so they covary by
    ``Σ_g n_g (ȳ_ag − ȳ_a)(ȳ_bg − ȳ_b) / (N (N − 1))``, ``n_g`` of the samples in
    group ``g`` and ``ȳ_ag`` the mean of ``a``'s group-``g`` values. A cost value
    with a row without shots, or fewer than two samples, is ``nan``.
    """
    rows_by_draw: defaultdict[Any, defaultdict[tuple, dict[Any, Any]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    empty_draws: dict[Any, float] = {}
    for branch_key, read in reads.items():
        draw = draw_by_row[branch_key]
        empty_draws[draw] = float(empty_draws_by_row[branch_key])
        group = dict(branch_key)[OBS_GROUP_AXIS]
        rows_by_draw[draw][_build_cost_key(branch_key)][group] = read

    out: dict[tuple[NodeKey, ...], CostVariance] = {}
    for draw, by_cost in rows_by_draw.items():
        groups = sorted({group for rows in by_cost.values() for group in rows})
        # A last group of value zero holds the draws that measured nothing.
        shots = np.append(np.zeros(len(groups)), empty_draws[draw])
        means = np.zeros((len(by_cost), len(groups) + 1))
        variances = np.full(len(by_cost), np.nan)
        for index, rows in enumerate(by_cost.values()):
            if any(read is None for read in rows.values()):
                means[index] = np.nan
                continue
            for column, group in enumerate(groups):
                values, counts = rows[group]
                shots[column] = counts.sum()
                means[index, column] = values @ counts / shots[column]
            y = np.concatenate([*(rows[g][0] for g in groups), [0.0]])
            c = np.concatenate([*(rows[g][1] for g in groups), [empty_draws[draw]]])
            n_samples = c.sum()
            if n_samples > 1:
                m2 = c @ (y - y @ c / n_samples) ** 2
                variances[index] = max(0.0, float(m2)) / (n_samples * (n_samples - 1))
        n_samples = shots.sum()
        if n_samples > 1:
            centred = means - (means @ shots / n_samples)[:, None]
            covariance = (centred * shots) @ centred.T / (n_samples * (n_samples - 1))
        else:
            covariance = np.full((len(by_cost),) * 2, np.nan)
        covariance[np.diag_indices_from(covariance)] = variances
        undefined = np.isnan(variances)
        covariance[undefined, :] = np.nan
        covariance[:, undefined] = np.nan
        out[tuple(by_cost)] = (
            float(covariance[0, 0]) if len(by_cost) == 1 else covariance
        )
    return out


def _expval_dicts_to_indexed(raw: ChildResults, ham_ops: str) -> ChildResults:
    """Normalise ``{pauli_str: float}`` dicts from expval-native backends.

    Converts each result value into the same format that
    ``_counts_to_expvals`` produces: a ``{position: float}`` dict ordered by
    the semicolon-separated *ham_ops* string.

    Raises:
        TypeError: If a result is not a mapping.
        ValueError: If a result lacks a requested observable.
    """
    ops = ham_ops.split(";")
    out: ChildResults = {}
    for key, pauli_dict in raw.items():
        if not isinstance(pauli_dict, Mapping):
            raise TypeError(
                "Expected a Pauli-term→expectation-value mapping from the backend "
                f"for branch {key!r}, got {type(pauli_dict).__name__}."
            )
        if missing := [op for op in ops if op not in pauli_dict]:
            raise ValueError(
                f"Backend results for {key!r} lack the requested observables "
                f"{missing}; they hold {sorted(pauli_dict)}."
            )
        out[key] = {i: float(pauli_dict[op]) for i, op in enumerate(ops)}
    return out


def _counts_to_probs(
    raw: ChildResults,
    shots: int,
) -> ChildResults:
    """Normalise shot counts → probability distributions by dividing by total shots."""
    out: ChildResults = {}

    for branch_key, counts in raw.items():
        if not isinstance(counts, Mapping):
            out[branch_key] = counts
            continue
        out[branch_key] = {
            bitstring: count / shots for bitstring, count in counts.items()
        }

    return out
