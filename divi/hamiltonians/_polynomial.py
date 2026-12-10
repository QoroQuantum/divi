# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Binary polynomial types, normalisation, and JIT-compiled evaluation kernels.

Handles HUBO/QUBO inputs, normalises them to :class:`BinaryPolynomialProblem`,
and provides compiled evaluators for it.
"""

import math
import numbers
from collections.abc import Hashable, Iterable, Mapping
from collections.abc import Set as AbstractSet
from typing import Any

import dimod
import numba
import numpy as np
import numpy.typing as npt
import scipy.sparse as sps

from ._types import (
    BinaryPolynomialProblem,
    CompiledBinaryPolynomial,
    HUBOProblemTypes,
    HUBOTerm,
    QUBOProblemTypes,
)


def _coerce_real_qubo_matrix(matrix):
    """Return ``matrix`` as a real matrix, rejecting a non-zero imaginary part."""
    if not np.iscomplexobj(matrix):
        return matrix
    values = matrix.tocoo().data if sps.issparse(matrix) else matrix
    if np.any(values.imag != 0):
        raise ValueError(
            "QUBO matrix must be real; got a complex matrix with a non-zero "
            "imaginary part."
        )
    return matrix.real


def qubo_to_matrix(qubo: QUBOProblemTypes) -> np.ndarray | sps.spmatrix | sps.sparray:
    """Convert supported QUBO inputs to a square matrix.

    Args:
        qubo: QUBO input as list, ndarray, sparse matrix or array, or
            BinaryQuadraticModel.

    Returns:
        Square QUBO matrix as a dense ndarray or sparse matrix.

    Raises:
        ValueError: If the input cannot be converted to a square matrix, is
            complex with a non-zero imaginary part, or is a
            BinaryQuadraticModel that is not binary.
    """
    if isinstance(qubo, dimod.BinaryQuadraticModel):
        if qubo.vartype != dimod.Vartype.BINARY:
            raise ValueError(
                f"BinaryQuadraticModel must have vartype='BINARY', got {qubo.vartype}"
            )
        variables = list(qubo.variables)
        var_to_idx = {v: i for i, v in enumerate(variables)}
        matrix = np.diag(
            np.array([qubo.linear.get(v, 0) for v in variables], dtype=float)
        )
        for (u, v), coeff in qubo.quadratic.items():
            i, j = var_to_idx[u], var_to_idx[v]
            matrix[i, j] = matrix[j, i] = coeff / 2
        return matrix

    if isinstance(qubo, list):
        qubo = np.asarray(qubo)

    if isinstance(qubo, np.ndarray):
        if qubo.ndim != 2 or qubo.shape[0] != qubo.shape[1]:
            raise ValueError(
                "Invalid QUBO matrix."
                f" Got array of shape {qubo.shape}."
                " Must be a square matrix."
            )
        return _coerce_real_qubo_matrix(qubo)

    if sps.issparse(qubo):
        shape = qubo.shape  # type: ignore[missing-attribute]
        if shape[0] != shape[1]:
            raise ValueError(
                "Invalid QUBO matrix."
                f" Got sparse matrix of shape {shape}."
                " Must be a square matrix."
            )
        return _coerce_real_qubo_matrix(qubo)

    raise ValueError(f"Unsupported QUBO type: {type(qubo)}")


def _build_default_variable_order(
    variables: AbstractSet[Hashable],
) -> tuple[Hashable, ...]:
    """Build deterministic variable order for mixed, potentially incomparable labels.

    Sorts integers, including NumPy integers, numerically (0, 1, 2, ..., 10,
    11) rather than lexicographically ("0", "1", "10", "11", ..., "2").
    Non-integer labels fall back to ``repr``-based ordering.
    """
    int_vars = [v for v in variables if isinstance(v, numbers.Integral)]
    if len(int_vars) == len(variables):
        return tuple(sorted(int_vars))
    return tuple(sorted(variables, key=repr))


def _format_term_label(term: Iterable[Hashable]) -> str:
    """Label a polynomial term for messages: its sorted variable tuple, or
    ``"constant term"`` for the empty term."""
    variables = set(term)
    if not variables:
        return "constant term"
    return f"term {_build_default_variable_order(variables)!r}"


def _require_finite_coefficients(terms: Mapping[frozenset, float]) -> None:
    """Raise ``ValueError`` naming the first NaN or infinite coefficient."""
    if all(map(math.isfinite, terms.values())):
        return
    term, coeff = next((k, c) for k, c in terms.items() if not math.isfinite(c))
    raise ValueError(
        f"Coefficient of {_format_term_label(term)} must be finite, got {coeff}."
    )


def _normalize_hubo_term_key(term: Any) -> HUBOTerm:
    """Validate and normalise a HUBO term key to a tuple."""
    if isinstance(term, tuple):
        term_tuple = term
    elif isinstance(term, frozenset):
        term_tuple = tuple(term)
    else:
        raise ValueError(
            "HUBO term keys must be tuples (or frozensets from BinaryPolynomial internals), "
            f"got {type(term)}"
        )

    if len(set(term_tuple)) != len(term_tuple):
        raise ValueError(
            f"Invalid HUBO term {term_tuple}: duplicate variables in a monomial are not allowed."
        )

    return term_tuple


def hubo_to_binary_polynomial(hubo: HUBOProblemTypes) -> dimod.BinaryPolynomial:
    """Convert HUBO input to a dimod BinaryPolynomial with BINARY vartype.

    Raises:
        ValueError: If a ``BinaryPolynomial`` is not binary, a term key is not
            a tuple or frozenset or repeats a variable, a coefficient is NaN or
            infinite, or the input type is unsupported.
    """
    if isinstance(hubo, dimod.BinaryPolynomial):
        if hubo.vartype != dimod.Vartype.BINARY:
            raise ValueError(
                f"BinaryPolynomial must have vartype='BINARY', got {hubo.vartype}"
            )
        _require_finite_coefficients(hubo)
        return hubo

    if isinstance(hubo, Mapping):
        poly_terms: dict[frozenset[Hashable], float] = {}
        for raw_term, coeff in hubo.items():
            term = _normalize_hubo_term_key(raw_term)
            key = frozenset(term)
            poly_terms[key] = poly_terms.get(key, 0.0) + float(coeff)
        _require_finite_coefficients(poly_terms)
        return dimod.BinaryPolynomial(poly_terms, dimod.Vartype.BINARY)

    raise ValueError(f"Unsupported HUBO type: {type(hubo)}")


def qubo_to_binary_polynomial(qubo: QUBOProblemTypes) -> dimod.BinaryPolynomial:
    """Convert supported QUBO inputs to a binary polynomial.

    Raises:
        ValueError: If a ``BinaryQuadraticModel`` is not binary, a coefficient
            is NaN or infinite, or the input fails the checks of
            :func:`qubo_to_matrix`.
    """
    if isinstance(qubo, dimod.BinaryQuadraticModel):
        if qubo.vartype != dimod.Vartype.BINARY:
            raise ValueError(
                f"BinaryQuadraticModel must have vartype='BINARY', got {qubo.vartype}"
            )
        poly_terms: dict[frozenset[Hashable], float] = {
            frozenset({var}): float(coeff) for var, coeff in qubo.linear.items()
        }
        for (u, v), coeff in qubo.quadratic.items():
            key = frozenset({u, v})
            poly_terms[key] = poly_terms.get(key, 0.0) + float(coeff)
        if qubo.offset != 0:
            poly_terms[frozenset()] = float(qubo.offset)
        _require_finite_coefficients(poly_terms)
        return dimod.BinaryPolynomial(poly_terms, dimod.Vartype.BINARY)

    matrix = qubo_to_matrix(qubo)
    coo = sps.coo_matrix(matrix)
    rows, cols, values = coo.row, coo.col, coo.data
    n_vars = coo.shape[0]

    poly_terms: dict[frozenset[Hashable], float] = {}
    for i, j, coeff in zip(rows, cols, values):
        if coeff == 0:
            continue
        key = frozenset({int(i)}) if i == j else frozenset({int(i), int(j)})
        poly_terms[key] = poly_terms.get(key, 0.0) + float(coeff)

    for idx in range(n_vars):
        poly_terms.setdefault(frozenset({idx}), 0.0)

    # A coefficient sums at most two entries, so half the float range cannot overflow.
    if not (
        np.isfinite(values).all()
        and np.abs(values).max(initial=0.0) <= np.finfo(np.float64).max / 2
    ):
        _require_finite_coefficients(poly_terms)
    return dimod.BinaryPolynomial(poly_terms, dimod.Vartype.BINARY)


def normalize_binary_polynomial_problem(
    problem: QUBOProblemTypes | HUBOProblemTypes,
    *,
    variable_order: tuple[Hashable, ...] | list[Hashable] | None = None,
) -> BinaryPolynomialProblem:
    """Normalise QUBO/HUBO input into canonical binary-polynomial representation.

    Args:
        problem: QUBO or HUBO input.
        variable_order: Order of the variables as qubits. Defaults to
            integers ascending, other labels by ``repr``.

    Raises:
        ValueError: If ``variable_order`` repeats a variable or does not name
            exactly the problem's variables, or the input fails the checks of
            :func:`qubo_to_binary_polynomial` or
            :func:`hubo_to_binary_polynomial`.
    """
    if isinstance(problem, QUBOProblemTypes):
        polynomial = qubo_to_binary_polynomial(problem)
    else:
        polynomial = hubo_to_binary_polynomial(problem)

    variables = set(polynomial.variables)
    if variable_order is None:
        resolved_order = _build_default_variable_order(variables)
    else:
        resolved_order = tuple(variable_order)
        if len(set(resolved_order)) != len(resolved_order):
            raise ValueError("variable_order must not contain duplicates.")
        if set(resolved_order) != variables:
            raise ValueError(
                "variable_order must contain exactly the variables present in the problem."
            )

    variable_to_idx = {var: idx for idx, var in enumerate(resolved_order)}
    constant = float(polynomial.get(frozenset(), 0.0))
    return BinaryPolynomialProblem(
        polynomial=polynomial,
        variable_order=resolved_order,
        variable_to_idx=variable_to_idx,
        constant=constant,
    )


# ---------------------------------------------------------------------------
# JIT-compiled polynomial evaluation kernels
# ---------------------------------------------------------------------------


def compile_problem(
    problem: BinaryPolynomialProblem,
) -> CompiledBinaryPolynomial:
    """Pre-extract polynomial terms into Numba-friendly CSR-style arrays.

    Returns:
        Tuple of ``(term_indices, term_offsets, coeffs, constant)`` where:

        - *term_indices* — flat ``int32`` array of variable indices for all terms
        - *term_offsets* — ``int32`` array of length ``n_terms + 1``; term *t*
          uses ``term_indices[term_offsets[t]:term_offsets[t+1]]``
        - *coeffs* — ``float64`` coefficient per non-constant term
        - *constant* — sum of constant (empty-key) terms
    """
    constant = 0.0
    offsets = [0]
    all_indices: list[int] = []
    all_coeffs: list[float] = []

    for term, coeff in problem.terms.items():
        c = float(coeff)
        if c == 0.0:
            continue
        if len(term) == 0:
            constant += c
            continue
        indices = [problem.variable_to_idx[var] for var in term]
        all_indices.extend(indices)
        offsets.append(len(all_indices))
        all_coeffs.append(c)

    term_indices = np.array(all_indices, dtype=np.int32)
    term_offsets = np.array(offsets, dtype=np.int32)
    coeffs = np.array(all_coeffs, dtype=np.float64)
    return term_indices, term_offsets, coeffs, constant


@numba.njit(cache=True)
def _eval_poly_1d_jit(
    x_vals: npt.NDArray[np.float64],
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
    constant: float,
) -> float:
    """Evaluate binary polynomial for a single variable assignment (1D)."""
    energy = constant
    for t in range(len(coeffs)):
        prod = coeffs[t]
        for k in range(term_offsets[t], term_offsets[t + 1]):
            prod *= x_vals[term_indices[k]]
        energy += prod
    return energy


@numba.njit(cache=True)
def _poly_gradient_1d_jit(
    x_vals: npt.NDArray[np.float64],
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Gradient of :func:`_eval_poly_1d_jit` with respect to ``x_vals``."""
    grad = np.zeros(x_vals.shape[0])
    for t in range(len(coeffs)):
        start = term_offsets[t]
        end = term_offsets[t + 1]
        c = coeffs[t]
        for k in range(start, end):
            prod = c
            for m in range(start, end):
                if m != k:
                    prod *= x_vals[term_indices[m]]
            grad[term_indices[k]] += prod
    return grad


def _binary_polynomial_gradient(
    x_vals: npt.NDArray[np.float64], compiled: CompiledBinaryPolynomial
) -> npt.NDArray[np.float64]:
    """Gradient of :func:`_evaluate_binary_polynomial` at one assignment."""
    term_indices, term_offsets, coeffs, _ = compiled
    return _poly_gradient_1d_jit(
        np.ascontiguousarray(x_vals, dtype=np.float64),
        term_indices,
        term_offsets,
        coeffs,
    )


#: Term evaluations (states x terms) below which the serial kernel beats the
#: parallel one: thread-pool start-up costs ~5 ms, measured break-even ~4e6.
_PARALLEL_POLY_MIN_WORK = 4_000_000


@numba.njit(cache=True, inline="always")
def _eval_poly_state(
    x_vals: npt.NDArray[np.float64],
    s: int,
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
    constant: float,
) -> float:
    """The polynomial at state ``s``, column ``s`` of ``x_vals`` (variables x states)."""
    e = constant
    for t in range(len(coeffs)):
        prod = coeffs[t]
        for k in range(term_offsets[t], term_offsets[t + 1]):
            prod *= x_vals[term_indices[k], s]
        e += prod
    return e


@numba.njit(cache=True)
def _eval_poly_2d_serial_jit(
    x_vals: npt.NDArray[np.float64],
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
    constant: float,
) -> npt.NDArray[np.float64]:
    """Evaluate binary polynomial for batched variable assignments (2D).

    Args:
        x_vals: Shape ``(n_vars, n_states)``.

    Returns:
        Energy array of shape ``(n_states,)``.
    """
    energies = np.empty(x_vals.shape[1], dtype=np.float64)
    for s in range(x_vals.shape[1]):
        energies[s] = _eval_poly_state(
            x_vals, s, term_indices, term_offsets, coeffs, constant
        )
    return energies


@numba.njit(cache=True, parallel=True)
def _eval_poly_2d_parallel_jit(
    x_vals: npt.NDArray[np.float64],
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
    constant: float,
) -> npt.NDArray[np.float64]:
    """:func:`_eval_poly_2d_serial_jit` with states spread over threads."""
    energies = np.empty(x_vals.shape[1], dtype=np.float64)
    # pyrefly: ignore[not-iterable]  # numba.prange is iterable inside @njit
    for s in numba.prange(x_vals.shape[1]):
        energies[s] = _eval_poly_state(
            x_vals, s, term_indices, term_offsets, coeffs, constant
        )
    return energies


@numba.njit(cache=True)
def _eval_poly_2d_jit(
    x_vals: npt.NDArray[np.float64],
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
    constant: float,
) -> npt.NDArray[np.float64]:
    """The batched polynomial, on the thread pool only when the work pays for it."""
    if x_vals.shape[1] * len(coeffs) < _PARALLEL_POLY_MIN_WORK:
        return _eval_poly_2d_serial_jit(
            x_vals, term_indices, term_offsets, coeffs, constant
        )
    return _eval_poly_2d_parallel_jit(
        x_vals, term_indices, term_offsets, coeffs, constant
    )


@numba.njit(cache=True)
def _round_partials(partials: npt.NDArray[np.float64], n: int) -> float:
    """The correctly rounded sum of ``n`` non-overlapping ``partials``, as
    CPython's ``math.fsum`` finishes it."""
    hi = 0.0
    lo = 0.0
    if n > 0:
        n -= 1
        hi = partials[n]
        while n > 0:
            x = hi
            n -= 1
            y = partials[n]
            hi = x + y
            lo = y - (hi - x)
            if lo != 0.0:
                break
        # Half-even rounding across the remaining partials.
        if n > 0 and (
            (lo < 0.0 and partials[n - 1] < 0.0) or (lo > 0.0 and partials[n - 1] > 0.0)
        ):
            y = lo * 2.0
            x = hi + y
            if y == x - hi:
                hi = x
    return hi


@numba.njit(cache=True, inline="always")
def _sum_row_exactly(
    values: npt.NDArray[np.integer],
    s: int,
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
    constant: float,
) -> float:
    """The polynomial at row ``s``, its terms summed as ``math.fsum`` sums them."""
    partials = np.empty(coeffs.size + 2)
    partials[0] = constant
    n = 0 if constant == 0.0 else 1
    for t in range(coeffs.size):
        x = coeffs[t]
        for k in range(term_offsets[t], term_offsets[t + 1]):
            if x == 0.0:
                break
            x *= values[s, term_indices[k]]
        if x == 0.0:
            continue
        # Shewchuk's exact accumulation into non-overlapping partials.
        i = 0
        for j in range(n):
            y = partials[j]
            if abs(x) < abs(y):
                x, y = y, x
            hi = x + y
            lo = y - (hi - x)
            if lo != 0.0:
                partials[i] = lo
                i += 1
            x = hi
        n = i
        if x != 0.0:
            partials[n] = x
            n += 1
    return _round_partials(partials, n)


@numba.njit(cache=True, inline="always")
def _sum_row(
    values: npt.NDArray[np.integer],
    s: int,
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
    constant: float,
) -> float:
    """The polynomial at row ``s``, its terms added in order."""
    e = constant
    for t in range(coeffs.size):
        x = coeffs[t]
        for k in range(term_offsets[t], term_offsets[t + 1]):
            if x == 0.0:
                break
            x *= values[s, term_indices[k]]
        e += x
    return e


@numba.njit(cache=True)
def _sum_poly_rows_exactly_serial_jit(
    values: npt.NDArray[np.integer],
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
    constant: float,
) -> npt.NDArray[np.float64]:
    """:func:`_sum_row_exactly` at each row of ``values`` (states x variables)."""
    energies = np.empty(values.shape[0])
    for s in range(values.shape[0]):
        energies[s] = _sum_row_exactly(
            values, s, term_indices, term_offsets, coeffs, constant
        )
    return energies


@numba.njit(cache=True, parallel=True)
def _sum_poly_rows_exactly_parallel_jit(
    values: npt.NDArray[np.integer],
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
    constant: float,
) -> npt.NDArray[np.float64]:
    """:func:`_sum_poly_rows_exactly_serial_jit` with rows spread over threads."""
    energies = np.empty(values.shape[0])
    # pyrefly: ignore[not-iterable]  # numba.prange is iterable inside @njit
    for s in numba.prange(values.shape[0]):
        energies[s] = _sum_row_exactly(
            values, s, term_indices, term_offsets, coeffs, constant
        )
    return energies


@numba.njit(cache=True)
def _sum_poly_rows_serial_jit(
    values: npt.NDArray[np.integer],
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
    constant: float,
) -> npt.NDArray[np.float64]:
    """:func:`_sum_row` at each row of ``values`` (states x variables)."""
    energies = np.empty(values.shape[0])
    for s in range(values.shape[0]):
        energies[s] = _sum_row(values, s, term_indices, term_offsets, coeffs, constant)
    return energies


@numba.njit(cache=True, parallel=True)
def _sum_poly_rows_parallel_jit(
    values: npt.NDArray[np.integer],
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
    constant: float,
) -> npt.NDArray[np.float64]:
    """:func:`_sum_poly_rows_serial_jit` with rows spread over threads."""
    energies = np.empty(values.shape[0])
    # pyrefly: ignore[not-iterable]  # numba.prange is iterable inside @njit
    for s in numba.prange(values.shape[0]):
        energies[s] = _sum_row(values, s, term_indices, term_offsets, coeffs, constant)
    return energies


@numba.njit(cache=True)
def _sum_poly_rows_exactly_jit(
    values: npt.NDArray[np.integer],
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
    constant: float,
) -> npt.NDArray[np.float64]:
    """The polynomial at each row of ``values`` (states x variables), its terms
    summed as ``math.fsum`` sums them: correctly rounded, so the result does not
    depend on term order. Runs on the thread pool only when the work pays for it."""
    if values.shape[0] * coeffs.size < _PARALLEL_POLY_MIN_WORK:
        return _sum_poly_rows_exactly_serial_jit(
            values, term_indices, term_offsets, coeffs, constant
        )
    return _sum_poly_rows_exactly_parallel_jit(
        values, term_indices, term_offsets, coeffs, constant
    )


@numba.njit(cache=True)
def _sum_poly_rows_jit(
    values: npt.NDArray[np.integer],
    term_indices: npt.NDArray[np.int32],
    term_offsets: npt.NDArray[np.int32],
    coeffs: npt.NDArray[np.float64],
    constant: float,
) -> npt.NDArray[np.float64]:
    """The polynomial at each row of ``values``, its terms added in order. Runs on
    the thread pool only when the work pays for it."""
    if values.shape[0] * coeffs.size < _PARALLEL_POLY_MIN_WORK:
        return _sum_poly_rows_serial_jit(
            values, term_indices, term_offsets, coeffs, constant
        )
    return _sum_poly_rows_parallel_jit(
        values, term_indices, term_offsets, coeffs, constant
    )


@numba.njit(cache=True)
def _compute_hard_cvar_energy_jit(
    energies: npt.NDArray[np.float64],
    counts: npt.NDArray[np.float64],
    total_shots: float,
    fraction: float,
) -> float:
    """Mean energy of the lowest-energy ``fraction`` of the shots.

    Accumulates the cheapest states' shots until the
    ``ceil(fraction * total_shots)`` cutoff, taking part of the state that
    crosses it.

    Args:
        energies: Shape ``(n_states,)`` — energy of each state.
        counts: Shape ``(n_states,)`` — shot counts per state.
        total_shots: Sum of *counts*.
        fraction: Share of the shots averaged, in ``(0, 1]``.
    """
    n_states = energies.shape[0]

    sorted_indices = np.argsort(energies)
    # The relative slack keeps 0.07 * 100 = 7.000000000000001 from ceiling to 8.
    cutoff_count = max(1, int(np.ceil(fraction * total_shots * (1.0 - 1e-12))))

    cvar_energy = 0.0
    count_sum = 0.0
    for i in range(n_states):
        idx = sorted_indices[i]
        c = counts[idx]
        if count_sum + c <= cutoff_count:
            cvar_energy += energies[idx] * c
            count_sum += c
        else:
            remaining = cutoff_count - count_sum
            cvar_energy += energies[idx] * remaining
            count_sum += remaining
            break

    return cvar_energy / cutoff_count


def _evaluate_binary_polynomial(
    x_vals: npt.NDArray[np.float64],
    problem: BinaryPolynomialProblem,
    _compiled: CompiledBinaryPolynomial | None = None,
) -> npt.NDArray[np.float64] | float:
    """Evaluate binary polynomial energy for one or many assignments.

    The polynomial is multilinear, so at continuous values in ``[0, 1]`` this
    is its multilinear extension.

    Args:
        x_vals: Variable assignments. Shape ``(n_vars,)`` for one assignment
            or ``(n_vars, n_states)`` for many.
        problem: Canonical binary polynomial problem.
        _compiled: Pre-compiled CSR arrays from :func:`compile_problem`.
            When provided the Numba JIT kernel is used instead of the
            Python loop.
    """
    if _compiled is not None:
        term_indices, term_offsets, coeffs, constant = _compiled
        x = np.ascontiguousarray(x_vals, dtype=np.float64)
        if x.ndim == 1:
            return float(
                _eval_poly_1d_jit(x, term_indices, term_offsets, coeffs, constant)
            )
        return _eval_poly_2d_jit(x, term_indices, term_offsets, coeffs, constant)

    is_single = x_vals.ndim == 1
    energy = 0.0 if is_single else np.zeros(x_vals.shape[1], dtype=np.float64)

    for term, coeff in problem.terms.items():
        coeff = float(coeff)
        if coeff == 0:
            continue
        if len(term) == 0:
            energy = energy + coeff
            continue

        indices = [problem.variable_to_idx[var] for var in term]
        if is_single:
            monomial = np.prod(x_vals[indices])
        else:
            monomial = np.prod(x_vals[indices, :], axis=0)
        energy = energy + (coeff * monomial)

    if is_single:
        return float(energy)
    return np.asarray(energy, dtype=np.float64)
