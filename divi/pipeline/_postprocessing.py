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
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_matrix

from divi.circuits import MetaCircuit
from divi.pipeline._compilation import _find_row_node
from divi.pipeline.abc import OBS_GROUP_AXIS, ChildResults, CostVariance, NodeKey

# ---------------------------------------------------------------------------
# Expectation-value computation helpers
# ---------------------------------------------------------------------------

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


def _batched_expectation(
    shots_dicts: Sequence[Mapping[str, int]],
    pauli_labels: Sequence[str],
    n_qubits: int,
) -> npt.NDArray[np.float64]:
    """Vectorised counts → expectation values for multiple Pauli observables.

    Args:
        shots_dicts: Per-circuit shot histograms.
        pauli_labels: Pauli label strings in the same bit order as the
            histogram keys, e.g. ``["ZII", "IZI", "ZZI"]``.
        n_qubits: Total qubit count.

    Returns:
        Array of shape ``(n_observables, n_histograms)``.
    """
    n_histograms = len(shots_dicts)

    # 1. Aggregate unique measured states.
    unique_bitstrings = list(dict.fromkeys(chain.from_iterable(shots_dicts)))
    n_unique_states = len(unique_bitstrings)
    bitstring_to_idx_map = {bs: i for i, bs in enumerate(unique_bitstrings)}
    eigenvalues = _compute_bitstring_eigenvalues(
        unique_bitstrings, pauli_labels, n_qubits
    )

    totals = np.ones(n_histograms)
    dense_size = n_histograms * n_unique_states
    n_counts = sum(map(len, shots_dicts))
    index_size = np.dtype(np.intp).itemsize
    dense_bytes = dense_size * np.dtype(np.float64).itemsize
    sparse_bytes = (
        n_counts * (np.dtype(np.float64).itemsize + index_size)
        + (n_histograms + 1) * index_size
    )
    use_sparse = dense_size > 1_000_000 and sparse_bytes < dense_bytes

    def split_histogram(shots_dict: Mapping[str, int]) -> tuple[np.ndarray, np.ndarray]:
        size = len(shots_dict)
        columns = np.fromiter(
            map(bitstring_to_idx_map.__getitem__, shots_dict), dtype=np.intp, count=size
        )
        return columns, np.fromiter(shots_dict.values(), dtype=np.float64, count=size)

    if not use_sparse:
        count_matrix = np.zeros((n_histograms, n_unique_states))
        for i, shots_dict in enumerate(shots_dicts):
            columns, counts = split_histogram(shots_dict)
            count_matrix[i, columns] = counts
            totals[i] = counts.sum() or 1.0
    else:
        # Large batches usually contain sparse histograms. Build CSR storage in
        # one allocation instead of materialising every histogram/state pair.
        indices = np.empty(n_counts, dtype=np.intp)
        data = np.empty(n_counts, dtype=np.float64)
        indptr = np.empty(n_histograms + 1, dtype=np.intp)
        indptr[0] = 0
        offset = 0
        for i, shots_dict in enumerate(shots_dicts):
            size = len(shots_dict)
            end = offset + size
            indices[offset:end], data[offset:end] = split_histogram(shots_dict)
            totals[i] = data[offset:end].sum() or 1.0
            offset = end
            indptr[i + 1] = end
        count_matrix = csr_matrix(
            (data, indices, indptr), shape=(n_histograms, n_unique_states)
        )

    return (count_matrix @ eigenvalues.T / totals[:, None]).T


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


def _locate_group(
    branch_key: NodeKey,
    batch: Mapping[Any, MetaCircuit],
    row_node: Mapping[NodeKey, NodeKey],
) -> tuple[NodeKey, tuple[object, ...], int]:
    """``(batch_key, group_labels, n_qubits)`` of one branch key's measurement."""
    bk = _find_row_node(row_node, branch_key)
    node = batch[bk]
    obs_group_idx = cast(int, dict(branch_key)[OBS_GROUP_AXIS])
    return bk, node.measurement_groups[obs_group_idx], node.n_qubits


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
    ``EXPVALS`` and the backend does not support expval natively.  Each
    branch key is routed to its node by ``row_node``, then the correct
    observable group and wire order are looked up from the MetaCircuit to
    compute the expectation value.

    Returns a ``{position: float}`` dict per branch key, one entry per term of
    the branch's measurement group.
    """
    members_by_group: defaultdict[
        tuple[tuple[str, ...], int], list[tuple[tuple, Mapping[str, int]]]
    ] = defaultdict(list)
    for branch_key, counts in raw.items():
        _bk, group_labels, n_qubits = _locate_group(branch_key, batch, row_node)
        group = (tuple(map(str, group_labels)), n_qubits)
        members_by_group[group].append(
            (branch_key, _check_histogram(branch_key, counts))
        )

    values: ChildResults = {}
    for (labels, n_qubits), members in members_by_group.items():
        expvals = _batched_expectation(
            [counts for _, counts in members], labels, n_qubits
        )
        for (branch_key, _), col in zip(members, expvals.T):
            values[branch_key] = dict(enumerate(col.tolist()))

    return {branch_key: values[branch_key] for branch_key in raw}


def _observable_coeff_map(
    node: MetaCircuit,
) -> dict[str, float] | None:
    """Big-endian ``{pauli_label: real_coeff}`` for a single-observable cost.

    Returns ``None`` when the node carries multiple observables (a multi-output
    program), for which a single scalar cost variance is undefined. Labels are
    padded to ``node.n_qubits`` to match the stored measurement groups.
    """
    observable = node.observable
    if observable is None or len(observable) != 1:
        return None
    op = observable[0]
    le_labels = op.paulis.to_labels()
    coeffs = np.real(np.asarray(op.coeffs)).astype(np.float64)
    n_qubits = node.n_qubits
    coeff_map: dict[str, float] = {}
    for le_label, coeff in zip(le_labels, coeffs, strict=True):
        be_label = le_label[::-1].ljust(n_qubits, "I")
        coeff_map[be_label] = coeff_map.get(be_label, 0.0) + float(coeff)
    return coeff_map


def _counts_to_cost_variance(
    raw: ChildResults,
    batch: Mapping[Any, MetaCircuit],
    row_node: Mapping[NodeKey, NodeKey],
    factors_by_row: Mapping[NodeKey, CostVariance] | None = None,
) -> dict[tuple, CostVariance]:
    """Estimate the shot-noise variance of each cost value from raw counts,
    for groups whose shot counts are fixed in advance.

    A row's group scales term ``P`` by its factor ``f_gP`` in ``factors_by_row``
    (``1`` when absent), so the
    cost is ``Σ_g mean_g(y)`` over the per-shot values
    ``y = Σ_{P∈g} c_P f_gP λ_P`` of ±1 eigenvalues ``λ_P``. Groups are
    independent, so the variance is ``Σ_g Var_g(y) / M_g`` for ``M_g`` shots,
    covariance between a group's terms included. ``Var_g(y)`` is the mean of
    ``y²`` less the square of ``Σ_P c_P f_gP P̂``, where ``P̂ = Σ_g f_gP <P>_g``
    pools every group measuring ``P``, so a group of a single shot still
    contributes.

    Returns ``{cost_key: variance}``, where ``cost_key`` is the branch key with
    the ``obs_group`` axis stripped. A spec with several observables yields their
    covariance matrix, from :func:`_counts_to_observable_covariance`; a group
    with no shots yields ``nan``.
    """
    factors_by_row = factors_by_row or {}
    tuples = {
        bk
        for bk, node in batch.items()
        if node.observable is not None and len(node.observable) > 1
    }
    by_tuple = {
        branch_key: counts
        for branch_key, counts in raw.items()
        if row_node[branch_key] in tuples
    }
    raw = {key: counts for key, counts in raw.items() if key not in by_tuple}
    coeffs_by_bk = {bk: _observable_coeff_map(node) for bk, node in batch.items()}

    # Per cost key: each group's (labels, c·f, eigenvalues, counts, shots).
    groups_by_cost: defaultdict[tuple, list[tuple]] = defaultdict(list)
    estimates_by_cost: defaultdict[tuple, defaultdict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    invalid_keys: set[tuple] = set()
    for branch_key, counts in raw.items():
        bk, group_labels, n_qubits = _locate_group(branch_key, batch, row_node)
        cost_key = _build_cost_key(branch_key)
        coeff_map = coeffs_by_bk[bk]
        if coeff_map is None:
            invalid_keys.add(cost_key)
            continue

        counts = _check_histogram(branch_key, counts)
        shots = sum(counts.values())
        if shots <= 0:
            # A group with no shots invalidates the whole cost variance rather
            # than silently deflating the sum.
            invalid_keys.add(cost_key)
            continue

        labels = [str(p) for p in group_labels]
        bitstrings = list(counts)
        eigenvalues = _compute_bitstring_eigenvalues(bitstrings, labels, n_qubits)
        frequencies = np.asarray([counts[b] for b in bitstrings], dtype=np.float64)
        factors = np.ones(len(labels)) * factors_by_row.get(branch_key, 1.0)

        estimates = estimates_by_cost[cost_key]
        for label, factor, expval in zip(
            labels, factors, eigenvalues @ frequencies / shots, strict=True
        ):
            estimates[label] += factor * expval
        coefficients = np.asarray([coeff_map.get(label, 0.0) for label in labels])
        groups_by_cost[cost_key].append(
            (labels, coefficients * factors, eigenvalues, frequencies, shots)
        )

    out: dict[tuple, CostVariance] = dict.fromkeys(invalid_keys, float("nan"))
    for cost_key, groups in groups_by_cost.items():
        if cost_key in invalid_keys:
            continue
        estimates = estimates_by_cost[cost_key]
        variance = 0.0
        for labels, scaled, eigenvalues, frequencies, shots in groups:
            mean = scaled @ np.asarray([estimates[label] for label in labels])
            mean_square = frequencies @ (scaled @ eigenvalues) ** 2 / shots
            variance += (mean_square - mean**2) / shots
        # A pooled mean can exceed a group's own, so clamp the sum at zero.
        out[cost_key] = max(0.0, float(variance))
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
    tables: dict[tuple, dict[str, npt.NDArray[np.float64]]] = {}
    out: dict[tuple, npt.NDArray[np.float64]] = {}
    for branch_key, counts in raw.items():
        bk, group_labels, n_qubits = _locate_group(branch_key, batch, row_node)
        if bk not in tables:
            tables[bk] = _build_coefficient_table(batch[bk])
        table = tables[bk]
        n_obs = len(batch[bk].observable or ())
        cost_key = _build_cost_key(branch_key)
        counts = _check_histogram(branch_key, counts)
        shots = sum(counts.values())
        if shots <= 0:
            out[cost_key] = np.full((n_obs, n_obs), np.nan)
            continue
        labels = [str(p) for p in group_labels]
        bitstrings = list(counts)
        frequencies = np.asarray([counts[b] for b in bitstrings], dtype=np.float64)
        factors = np.ones(len(labels)) * factors_by_row.get(branch_key, 1.0)
        coefficients = factors * np.stack(
            [table.get(label, np.zeros(n_obs)) for label in labels], axis=1
        )
        values = coefficients @ _compute_bitstring_eigenvalues(
            bitstrings, labels, n_qubits
        )
        mean = values @ frequencies / shots
        covariance = (
            (values * frequencies) @ values.T / shots - np.outer(mean, mean)
        ) / shots
        if cost_key in out:
            covariance = covariance + out[cost_key]
        out[cost_key] = covariance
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


def _welford_add(
    state: tuple[int, float, float], value: float, count: int
) -> tuple[int, float, float]:
    """Add ``count`` copies of ``value`` to a ``(samples, mean, M2)`` Welford state."""
    n_samples, mean, m2 = state
    updated = n_samples + count
    delta = value - mean
    return (
        updated,
        mean + delta * count / updated,
        m2 + delta * delta * n_samples * count / updated,
    )


def _counts_to_wrs_cost_variance(
    raw: ChildResults,
    batch: Mapping[Any, MetaCircuit],
    row_node: Mapping[NodeKey, NodeKey],
    weights_by_row: Mapping[NodeKey, np.ndarray],
    empty_draws_by_row: Mapping[NodeKey, int],
) -> dict[tuple, CostVariance]:
    """Estimate the variance of a weighted-random-sampling cost estimator.

    Each measured bitstring contributes ``Σ_P c_P w_P λ_P`` over the selected
    group's terms, where ``w_P`` is the row's group weight for term ``P`` (its
    inverse inclusion probability, in ``weights_by_row``) and ``λ_P`` the term's
    ±1 eigenvalue. The sample variance of these weighted values includes both
    quantum measurement noise and multinomial group-selection noise, including
    covariance between terms measured from the same bitstring. Draws that
    measured no term (``empty_draws_by_row``) were never submitted and count as
    zero samples.
    """
    coeffs_by_bk = {bk: _observable_coeff_map(node) for bk, node in batch.items()}
    # Per-result weighted Welford state: (sample count, mean, centered sum of
    # squares). Updating once per histogram bin avoids expanding individual
    # shots and avoids cancellation in ``sum(y²) - sum(y)² / n``.
    moments: dict[tuple, tuple[int, float, float]] = {}
    empty_draws: dict[tuple, int] = {}
    invalid_keys: set[tuple] = set()

    for branch_key, counts in raw.items():
        bk, group_labels, n_qubits = _locate_group(branch_key, batch, row_node)
        cost_key = _build_cost_key(branch_key)
        coeff_map = coeffs_by_bk[bk]
        if coeff_map is None:
            invalid_keys.add(cost_key)
            continue

        counts = _check_histogram(branch_key, counts)
        if sum(counts.values()) <= 0:
            invalid_keys.add(cost_key)
            continue
        empty_draws[cost_key] = empty_draws_by_row[branch_key]

        labels = [str(label) for label in group_labels]
        coefficients = weights_by_row[branch_key] * np.asarray(
            [coeff_map.get(label, 0.0) for label in labels], dtype=np.float64
        )
        bitstrings = list(counts)
        weighted_values = coefficients @ _compute_bitstring_eigenvalues(
            bitstrings, labels, n_qubits
        )
        state = moments.get(cost_key, (0, 0.0, 0.0))
        for bitstring, weighted_value in zip(
            bitstrings, weighted_values.tolist(), strict=True
        ):
            state = _welford_add(state, weighted_value, counts[bitstring])
        moments[cost_key] = state

    for cost_key, state in moments.items():
        if empty_draws[cost_key]:
            moments[cost_key] = _welford_add(state, 0.0, empty_draws[cost_key])

    out: dict[tuple, CostVariance] = {}
    for cost_key in moments.keys() | invalid_keys:
        if cost_key in invalid_keys:
            out[cost_key] = float("nan")
            continue
        n_shots, _mean_y, m2_y = moments[cost_key]
        if n_shots < 2:
            out[cost_key] = float("nan")
            continue
        out[cost_key] = max(0.0, m2_y) / (n_shots * (n_shots - 1))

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
