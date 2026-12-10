# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for binary polynomial types, normalization, and JIT evaluation kernels.

Covers:
- ``qubo_to_matrix`` (BQM, sparse, unsupported input branches)
- ``hubo_to_binary_polynomial`` / ``qubo_to_binary_polynomial``
- ``normalize_binary_polynomial_problem``
- ``compile_problem`` and the underlying JIT kernels
  (``_eval_poly_1d_jit``, ``_eval_poly_2d_jit``, ``_sum_poly_rows_exactly_jit``,
  ``_sum_poly_rows_jit``, ``_compute_hard_cvar_energy_jit``).
"""

import math
from types import MappingProxyType

import dimod
import numpy as np
import pytest
import scipy.sparse as sps

from divi.hamiltonians import (
    compile_problem,
    hubo_to_binary_polynomial,
    normalize_binary_polynomial_problem,
    qubo_to_binary_polynomial,
    qubo_to_matrix,
)
from divi.hamiltonians._polynomial import (
    _PARALLEL_POLY_MIN_WORK,
    _binary_polynomial_gradient,
    _compute_hard_cvar_energy_jit,
    _eval_poly_1d_jit,
    _eval_poly_2d_jit,
    _evaluate_binary_polynomial,
    _sum_poly_rows_exactly_jit,
    _sum_poly_rows_jit,
)
from tests._helpers import exact_match


def _make_problem(qubo_matrix):
    """Build a BinaryPolynomialProblem from a QUBO matrix."""
    return normalize_binary_polynomial_problem(np.asarray(qubo_matrix, dtype=float))


def _make_hubo_problem(hubo_dict):
    """Build a BinaryPolynomialProblem from a HUBO dict."""
    return normalize_binary_polynomial_problem(hubo_dict)


_MIXED_ORDER_HUBO = {(): 0.5, (0,): 0.0, (1,): -1.0, (0, 1): 2.0}


def _mixed_order_energy(x):
    """Energy of ``_MIXED_ORDER_HUBO``, the multilinear extension at ``x``."""
    return 0.5 - x[1] + 2.0 * x[0] * x[1]


@pytest.mark.parametrize("compiled", [False, True], ids=["python", "jit"])
@pytest.mark.parametrize(
    "x_vals",
    [np.array([0.7, 0.4]), np.random.default_rng(3).random((2, 6))],
    ids=["single", "batch"],
)
def test_evaluate_binary_polynomial_with_constant_and_zero_terms(compiled, x_vals):
    problem = _make_hubo_problem(_MIXED_ORDER_HUBO)
    result = _evaluate_binary_polynomial(
        x_vals, problem, compile_problem(problem) if compiled else None
    )
    np.testing.assert_allclose(result, _mixed_order_energy(x_vals), rtol=1e-12)
    assert np.shape(result) == np.shape(_mixed_order_energy(x_vals))


def test_evaluate_constant_only_batch_has_one_energy_per_state():
    result = _evaluate_binary_polynomial(
        np.zeros((0, 4)), _make_hubo_problem({(): 3.0})
    )
    assert result.shape == (4,)
    np.testing.assert_array_equal(result, 3.0)


class TestQuboToMatrixBQM:
    """Cover the BinaryQuadraticModel branch."""

    def test_valid_binary_bqm(self):
        """A BINARY BQM should be converted to a dense ndarray."""
        bqm = dimod.BinaryQuadraticModel(
            {"a": 1.0, "b": -2.0},
            {("a", "b"): 0.5},
            vartype=dimod.BINARY,
        )
        result = qubo_to_matrix(bqm)
        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 2)
        # Diagonal should match linear biases
        variables = list(bqm.variables)
        idx_a = variables.index("a")
        idx_b = variables.index("b")
        assert result[idx_a, idx_a] == pytest.approx(1.0)
        assert result[idx_b, idx_b] == pytest.approx(-2.0)
        # Off-diagonal should be half the quadratic bias (symmetric convention:
        # Q[i,j] = Q[j,i] = J_ij/2 so that x^T Q x = BQM energy - offset)
        assert result[idx_a, idx_b] == pytest.approx(0.25)
        assert result[idx_b, idx_a] == pytest.approx(0.25)

    def test_integer_biased_object_bqm_keeps_half_integer_couplings(self):
        """Integer biases must not make the matrix integer-typed and truncate J/2."""
        bqm = dimod.BinaryQuadraticModel(
            {0: 1, 1: 2}, {(0, 1): 3}, 0, dimod.BINARY, dtype=object
        )
        result = qubo_to_matrix(bqm)
        assert result.dtype == np.float64
        np.testing.assert_array_equal(result, [[1.0, 1.5], [1.5, 2.0]])

    def test_non_binary_bqm_raises(self):
        """A non-BINARY (SPIN) BQM should raise ValueError."""
        bqm = dimod.BinaryQuadraticModel({"a": 1.0}, {}, vartype=dimod.SPIN)
        with pytest.raises(
            ValueError,
            match=exact_match(
                f"BinaryQuadraticModel must have vartype='BINARY', got {dimod.SPIN}"
            ),
        ):
            qubo_to_matrix(bqm)


class TestQuboToMatrixSparse:
    """Cover the sparse matrix branch."""

    def test_valid_square_sparse(self):
        """A square sparse matrix should be returned as-is."""
        sparse = sps.csr_matrix(np.eye(3))
        result = qubo_to_matrix(sparse)
        assert sps.issparse(result)
        assert result.shape == (3, 3)

    def test_non_square_sparse_raises(self):
        """A non-square sparse matrix should raise ValueError."""
        sparse = sps.csr_matrix(np.ones((2, 3)))
        with pytest.raises(
            ValueError,
            match=exact_match(
                "Invalid QUBO matrix. Got sparse matrix of shape (2, 3). "
                "Must be a square matrix."
            ),
        ):
            qubo_to_matrix(sparse)


@pytest.mark.parametrize(
    "bad_input",
    ["not a matrix", 42],
    ids=["str", "int"],
)
def test_qubo_to_matrix_unsupported_type_raises(bad_input):
    with pytest.raises(
        ValueError, match=exact_match(f"Unsupported QUBO type: {type(bad_input)}")
    ):
        qubo_to_matrix(bad_input)


class TestHuboToBinaryPolynomial:
    """Coverage for HUBO normalization to BinaryPolynomial."""

    def test_hubo_dict_with_constant_converts(self):
        hubo = {
            ("x0",): -1.0,
            ("x0", "x1", "x2"): 2.5,
            (): 3.0,
        }

        polynomial = hubo_to_binary_polynomial(hubo)
        assert isinstance(polynomial, dimod.BinaryPolynomial)
        assert polynomial.vartype == dimod.Vartype.BINARY
        assert polynomial[frozenset({"x0"})] == pytest.approx(-1.0)
        assert polynomial[frozenset({"x0", "x1", "x2"})] == pytest.approx(2.5)
        assert polynomial[frozenset()] == pytest.approx(3.0)

    def test_hubo_dict_duplicate_variables_raises(self):
        with pytest.raises(
            ValueError,
            match=exact_match(
                "Invalid HUBO term ('x0', 'x0'): duplicate variables in a monomial "
                "are not allowed."
            ),
        ):
            hubo_to_binary_polynomial({("x0", "x0"): 1.0})

    def test_unsupported_hubo_type_raises(self):
        with pytest.raises(
            ValueError, match=exact_match("Unsupported HUBO type: <class 'int'>")
        ):
            hubo_to_binary_polynomial(123)  # type: ignore[arg-type]

    def test_frozenset_keys_normalise(self):
        polynomial = hubo_to_binary_polynomial({frozenset({"a", "b"}): 1.5})
        assert polynomial[frozenset({"a", "b"})] == pytest.approx(1.5)

    def test_non_tuple_key_raises(self):
        with pytest.raises(
            ValueError,
            match=exact_match(
                "HUBO term keys must be tuples (or frozensets from BinaryPolynomial "
                "internals), got <class 'int'>"
            ),
        ):
            hubo_to_binary_polynomial({3: 1.0})

    def test_binary_polynomial_passes_through(self):
        polynomial = dimod.BinaryPolynomial({("a", "b"): 1.0}, dimod.BINARY)
        assert hubo_to_binary_polynomial(polynomial) is polynomial

    def test_spin_polynomial_raises(self):
        polynomial = dimod.BinaryPolynomial({("a", "b"): 1.0}, dimod.SPIN)
        with pytest.raises(
            ValueError,
            match=exact_match(
                f"BinaryPolynomial must have vartype='BINARY', got {dimod.SPIN}"
            ),
        ):
            hubo_to_binary_polynomial(polynomial)


class TestQuboToBinaryPolynomial:
    """Coverage for QUBO conversion to BinaryPolynomial."""

    def test_dense_matrix_converts_to_quadratic_polynomial(self):
        qubo = np.array([[1.0, 2.0], [0.0, 3.0]])
        polynomial = qubo_to_binary_polynomial(qubo)

        assert polynomial[frozenset({0})] == pytest.approx(1.0)
        assert polynomial[frozenset({0, 1})] == pytest.approx(2.0)
        assert polynomial[frozenset({1})] == pytest.approx(3.0)

    @pytest.mark.parametrize("offset", [1.25, 1.0], ids=["offset", "unit_offset"])
    def test_binary_quadratic_model_keeps_labels(self, offset):
        bqm = dimod.BinaryQuadraticModel(
            {"a": 1.0, "b": -2.0},
            {("a", "b"): 0.75},
            offset,
            dimod.Vartype.BINARY,
        )
        polynomial = qubo_to_binary_polynomial(bqm)

        assert polynomial[frozenset({"a"})] == pytest.approx(1.0)
        assert polynomial[frozenset({"b"})] == pytest.approx(-2.0)
        assert polynomial[frozenset({"a", "b"})] == pytest.approx(0.75)
        assert polynomial[frozenset()] == pytest.approx(offset)

    def test_binary_quadratic_model_keeps_zero_bias_variables(self):
        bqm = dimod.BinaryQuadraticModel(
            {"a": -1.0, "b": 0.0, "c": 0.0}, {("a", "b"): 1.0}, 0.0, dimod.BINARY
        )
        polynomial = qubo_to_binary_polynomial(bqm)

        assert set(polynomial.variables) == {"a", "b", "c"}
        assert polynomial[frozenset({"c"})] == 0.0

    def test_sparse_matrix_with_stored_zero_keeps_later_entries(self):
        qubo = sps.coo_matrix(([0.0, 2.0], ([0, 0], [0, 1])), shape=(2, 2))
        polynomial = qubo_to_binary_polynomial(qubo)
        assert polynomial[frozenset({0, 1})] == pytest.approx(2.0)


class TestNormalizeBinaryPolynomialProblem:
    """Coverage for canonical internal problem normalization."""

    def test_normalize_hubo_with_custom_variable_order(self):
        hubo = {("x2", "x0"): 1.5, ("x1",): -3.0, (): 0.5}
        normalized = normalize_binary_polynomial_problem(
            hubo,
            variable_order=("x0", "x1", "x2"),
        )

        assert normalized.variable_order == ("x0", "x1", "x2")
        assert normalized.variable_to_idx == {"x0": 0, "x1": 1, "x2": 2}
        assert normalized.terms[("x0", "x2")] == pytest.approx(1.5)
        assert normalized.terms[("x1",)] == pytest.approx(-3.0)
        assert normalized.constant == pytest.approx(0.5)
        assert normalized.n_vars == 3

    def test_normalize_uses_deterministic_default_order(self):
        hubo = {("b",): 1.0, ("a",): 2.0}
        normalized = normalize_binary_polynomial_problem(hubo)

        # Sorted by repr for deterministic behavior across mixed types.
        assert normalized.variable_order == ("a", "b")
        assert normalized.variable_to_idx == {"a": 0, "b": 1}
        assert normalized.constant == 0.0

    def test_variable_order_mismatch_raises(self):
        hubo = {("a",): 1.0, ("b",): 2.0}
        with pytest.raises(
            ValueError,
            match=exact_match(
                "variable_order must contain exactly the variables present in the "
                "problem."
            ),
        ):
            normalize_binary_polynomial_problem(hubo, variable_order=("a", "c"))

    def test_variable_order_duplicates_raise(self):
        hubo = {("a",): 1.0}
        with pytest.raises(
            ValueError,
            match=exact_match("variable_order must not contain duplicates."),
        ):
            normalize_binary_polynomial_problem(hubo, variable_order=("a", "a"))

    @pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
    @pytest.mark.parametrize(
        "problem",
        [
            lambda bad: {("b", "a"): bad, ("a",): 1.0},
            lambda bad: np.array([[1.0, bad], [0.0, 1.0]]),
            lambda bad: dimod.BinaryQuadraticModel(
                {"a": 1.0, "b": 1.0}, {("a", "b"): bad}, 0.0, dimod.Vartype.BINARY
            ),
            lambda bad: dimod.BinaryPolynomial(
                {frozenset({"a", "b"}): bad}, dimod.Vartype.BINARY
            ),
        ],
        ids=["dict", "matrix", "bqm", "polynomial"],
    )
    def test_non_finite_coefficient_raises(self, problem, bad):
        with pytest.raises(ValueError, match="must be finite"):
            normalize_binary_polynomial_problem(problem(bad))

    def test_summed_infinities_raise(self):
        with pytest.raises(ValueError, match="must be finite"):
            normalize_binary_polynomial_problem({(0, 1): math.inf, (1, 0): -math.inf})

    def test_matrix_entries_overflowing_when_summed_raise(self):
        with pytest.raises(
            ValueError,
            match=exact_match("Coefficient of term (0, 1) must be finite, got inf."),
        ):
            normalize_binary_polynomial_problem(np.array([[0.0, 1e308], [1e308, 0.0]]))

    def test_non_finite_message_names_sorted_term(self):
        with pytest.raises(
            ValueError,
            match=exact_match("Coefficient of term (1, 10) must be finite, got inf."),
        ):
            normalize_binary_polynomial_problem({(10, 1): math.inf})

    def test_non_finite_message_names_constant_term(self):
        with pytest.raises(
            ValueError,
            match=exact_match("Coefficient of constant term must be finite, got nan."),
        ):
            normalize_binary_polynomial_problem({(): math.nan, (0,): 1.0})


class TestCompileProblem:
    def test_diagonal_qubo(self):
        """Diagonal QUBO: only degree-1 terms."""
        problem = _make_problem(np.diag([1.0, 2.0, 3.0]))
        ti, to, tc, const = compile_problem(problem)

        assert const == 0.0
        assert len(tc) == 3
        # Each term has exactly 1 index
        for t in range(len(tc)):
            assert to[t + 1] - to[t] == 1

    def test_full_qubo(self):
        """Full QUBO: degree-1 (diagonal) + degree-2 (off-diagonal) terms."""
        Q = np.array([[1.0, -0.5], [-0.5, 2.0]])
        problem = _make_problem(Q)
        ti, to, tc, const = compile_problem(problem)

        # 2 diagonal + 1 off-diagonal = 3 terms (symmetric → one off-diag)
        assert len(tc) >= 2
        assert const == 0.0

    def test_empty_problem(self):
        """Zero-coefficient QUBO produces empty arrays."""
        problem = _make_problem(np.zeros((2, 2)))
        ti, to, tc, const = compile_problem(problem)

        assert len(tc) == 0
        assert len(ti) == 0
        assert const == 0.0

    def test_hubo_cubic(self):
        """HUBO with cubic term produces degree-3 entries."""
        hubo = {(0,): -1.0, (1,): -2.0, (0, 1, 2): 3.0}
        problem = _make_hubo_problem(hubo)
        ti, to, tc, const = compile_problem(problem)

        degrees = [to[t + 1] - to[t] for t in range(len(tc))]
        assert 3 in degrees  # cubic term present


class TestEvalPoly1dJit:
    def test_matches_python_loop(self):
        """JIT 1D result matches the Python fallback for a random QUBO."""
        Q = np.array([[1.0, -0.2], [-0.2, 0.5]])
        problem = _make_problem(Q)
        compiled = compile_problem(problem)
        ti, to, tc, const = compiled

        x = np.array([0.7, 0.3])
        expected = _evaluate_binary_polynomial(x, problem)
        result = float(_eval_poly_1d_jit(x, ti, to, tc, const))

        assert result == pytest.approx(expected, rel=1e-12)

    def test_binary_assignment(self):
        """JIT gives correct energy for binary {0,1} assignments."""
        Q = np.diag([1.0, 2.0])
        problem = _make_problem(Q)
        ti, to, tc, const = compile_problem(problem)

        # x = [1, 0] → energy = 1*1 + 2*0 = 1.0
        assert float(
            _eval_poly_1d_jit(np.array([1.0, 0.0]), ti, to, tc, const)
        ) == pytest.approx(1.0)
        # x = [0, 1] → energy = 1*0 + 2*1 = 2.0
        assert float(
            _eval_poly_1d_jit(np.array([0.0, 1.0]), ti, to, tc, const)
        ) == pytest.approx(2.0)
        # x = [0, 0] → energy = 0.0
        assert float(
            _eval_poly_1d_jit(np.array([0.0, 0.0]), ti, to, tc, const)
        ) == pytest.approx(0.0)

    def test_hubo_evaluation(self):
        """JIT evaluates cubic HUBO correctly."""
        hubo = {(0,): -3.0, (1,): -3.0, (2,): -3.0, (0, 1, 2): 2.0}
        problem = _make_hubo_problem(hubo)
        ti, to, tc, const = compile_problem(problem)

        x = np.array([1.0, 1.0, 1.0])
        expected = _evaluate_binary_polynomial(x, problem)
        result = float(_eval_poly_1d_jit(x, ti, to, tc, const))

        assert result == pytest.approx(expected, rel=1e-12)


class TestEvalPoly2dJit:
    def test_matches_python_loop(self):
        """JIT 2D result matches the Python fallback for batched assignments."""
        Q = np.array([[1.0, -0.2, 0.0], [-0.2, 0.5, 0.0], [0.0, 0.0, -1.0]])
        problem = _make_problem(Q)
        ti, to, tc, const = compile_problem(problem)

        x = np.random.default_rng(42).random((3, 100))
        expected = _evaluate_binary_polynomial(x, problem)
        result = _eval_poly_2d_jit(x, ti, to, tc, const)

        np.testing.assert_allclose(result, expected, rtol=1e-10)

    def test_single_state_matches_1d(self):
        """2D kernel with one state matches 1D kernel."""
        Q = np.array([[1.0, -0.5], [-0.5, 2.0]])
        problem = _make_problem(Q)
        ti, to, tc, const = compile_problem(problem)

        x_1d = np.array([0.6, 0.4])
        x_2d = x_1d.reshape(-1, 1)

        result_1d = float(_eval_poly_1d_jit(x_1d, ti, to, tc, const))
        result_2d = float(_eval_poly_2d_jit(x_2d, ti, to, tc, const)[0])

        assert result_2d == pytest.approx(result_1d, rel=1e-12)

    @pytest.mark.parametrize(
        "n_states",
        [1_000, 10_000],
        ids=["serial-kernel", "parallel-kernel"],
    )
    def test_both_sides_of_the_parallel_threshold_match(self, n_states):
        """Dense 40-variable QUBO: 820 terms put 1k states below and 10k above
        ``_PARALLEL_POLY_MIN_WORK``."""
        rng = np.random.default_rng(7)
        Q = np.triu(rng.normal(size=(40, 40)))
        problem = _make_problem(Q)
        ti, to, tc, const = compile_problem(problem)
        assert (n_states * len(tc) >= _PARALLEL_POLY_MIN_WORK) == (n_states == 10_000)

        x = (rng.random((40, n_states)) < 0.5).astype(np.float64)
        result = _eval_poly_2d_jit(x, ti, to, tc, const)

        np.testing.assert_allclose(
            result, _evaluate_binary_polynomial(x, problem), rtol=1e-10
        )


#: Sums whose float arithmetic is hard to round correctly.
_HARD_SUMS = {
    "cancellation-across-magnitudes": [1e100, 1.0, -1e100, 1e-100],
    "half-even-across-partials": [1.0, 1e-16, 1e-16],
    "beyond-the-mantissa": [2.0**53, 1.0, 1e-300],
    "integers": [3.0, -7.0, 11.0, 1000.0],
    "single-term": [0.1],
    "all-zero": [0.0, 0.0],
}


class TestSumPolyRowsExactlyJit:
    @pytest.mark.parametrize("terms", _HARD_SUMS.values(), ids=_HARD_SUMS.keys())
    @pytest.mark.parametrize("constant", [0.0, 0.3])
    def test_sums_like_math_fsum(self, terms, constant):
        n_terms = len(terms)
        energies = _sum_poly_rows_exactly_jit(
            np.ones((1, 1), dtype=np.int32),
            np.zeros(n_terms, dtype=np.int32),
            np.arange(n_terms + 1, dtype=np.int32),
            np.array(terms),
            constant,
        )

        assert energies.tolist() == [math.fsum([constant, *terms])]

    def test_drops_terms_whose_variables_are_zero(self):
        problem = _make_problem(np.array([[1.5, -2.0], [0.0, 0.25]]))
        values = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.int32)

        energies = _sum_poly_rows_exactly_jit(values, *compile_problem(problem))

        np.testing.assert_array_equal(
            energies, _evaluate_binary_polynomial(values.T.astype(float), problem)
        )

    @pytest.mark.parametrize(
        "n_states", [1_000, 10_000], ids=["serial-kernel", "parallel-kernel"]
    )
    def test_both_sides_of_the_parallel_threshold_sum_like_math_fsum(self, n_states):
        """Dense 40-variable QUBO with 0.1-scaled weights: 820 terms put 1k states
        below and 10k above ``_PARALLEL_POLY_MIN_WORK``."""
        rng = np.random.default_rng(7)
        problem = _make_problem(np.triu(np.round(rng.normal(size=(40, 40)), 1)))
        ti, to, tc, const = compile_problem(problem)
        assert (n_states * len(tc) >= _PARALLEL_POLY_MIN_WORK) == (n_states == 10_000)
        values = (rng.random((n_states, 40)) < 0.5).astype(np.int32)

        energies = _sum_poly_rows_exactly_jit(values, ti, to, tc, const)

        for row in rng.choice(n_states, size=50, replace=False):
            terms = [
                c * np.prod(values[row, ti[to[t] : to[t + 1]]])
                for t, c in enumerate(tc)
            ]
            assert energies[row] == math.fsum([const, *terms])

    def test_in_order_sum_matches_the_exact_one_to_rounding(self):
        rng = np.random.default_rng(3)
        problem = _make_problem(np.triu(rng.normal(size=(30, 30))))
        compiled = compile_problem(problem)
        values = (rng.random((500, 30)) < 0.5).astype(np.int32)

        np.testing.assert_allclose(
            _sum_poly_rows_jit(values, *compiled),
            _sum_poly_rows_exactly_jit(values, *compiled),
            rtol=0,
            atol=1e-12,
        )


class TestComputeHardCvarEnergyJit:
    @pytest.mark.parametrize(
        "fraction, expected",
        [(0.25, 0.0), (0.5, 0.2), (1.0, 1.0)],
        ids=["inside-lowest-state", "spills-into-next", "whole-histogram"],
    )
    def test_averages_the_lowest_energy_shots(self, fraction, expected):
        """States of energy 3, 2, 1, 0 with 10, 20, 30, 40 shots: the best
        quarter is all energy 0; the best half adds 10 shots at 1 (10/50); the
        whole histogram averages to 100/100."""
        energies = np.array([3.0, 2.0, 1.0, 0.0])
        counts = np.array([10.0, 20.0, 30.0, 40.0])

        result = _compute_hard_cvar_energy_jit(energies, counts, 100.0, fraction)

        assert result == pytest.approx(expected)

    def test_all_equal_energies(self):
        """When all states have the same energy, CVaR equals that energy."""
        energies = np.full(4, 1.5)
        counts = np.array([25.0, 25.0, 25.0, 25.0])

        result = _compute_hard_cvar_energy_jit(energies, counts, 100.0, 0.25)

        assert result == pytest.approx(1.5)

    def test_smaller_fraction_selects_a_lower_tail(self):
        """A smaller fraction averages a lower-energy tail."""
        energies = np.array([3.0, 2.0, 1.0, 0.0])
        counts = np.array([25.0, 25.0, 25.0, 25.0])

        e_25 = _compute_hard_cvar_energy_jit(energies, counts, 100.0, 0.25)
        e_75 = _compute_hard_cvar_energy_jit(energies, counts, 100.0, 0.75)

        assert e_25 < e_75

    def test_cutoff_does_not_round_a_float_product_up(self):
        """0.07 * 100 is 7.000000000000001 in floating point; the tail is still
        7 shots, all at energy 0, not 8 with one at energy 3."""
        energies = np.array([0.0, 3.0])
        counts = np.array([7.0, 93.0])

        result = _compute_hard_cvar_energy_jit(energies, counts, 100.0, 0.07)

        assert result == 0.0


class TestBinaryPolynomialGradient:
    @pytest.mark.parametrize(
        "problem",
        [
            _make_problem(np.array([[1.0, -2.0, 0.5], [0.0, 3.0, 1.5], [0, 0, -1.0]])),
            _make_hubo_problem({(0,): -1.0, (1, 2): 0.7, (0, 1, 2): 2.5, (): 4.0}),
        ],
        ids=["qubo", "cubic-hubo"],
    )
    def test_matches_central_differences(self, problem):
        """The analytic gradient matches a central difference of
        ``_evaluate_binary_polynomial`` at an interior point."""
        compiled = compile_problem(problem)
        x = np.array([0.3, 0.6, 0.8])
        step = 1e-6
        numeric = [
            (
                _evaluate_binary_polynomial(x + step * e, problem, _compiled=compiled)
                - _evaluate_binary_polynomial(x - step * e, problem, _compiled=compiled)
            )
            / (2 * step)
            for e in np.eye(3)
        ]

        np.testing.assert_allclose(
            _binary_polynomial_gradient(x, compiled), numeric, rtol=1e-6
        )


@pytest.mark.parametrize(
    "build",
    [sps.csr_array, sps.coo_array, sps.csr_matrix],
    ids=["csr_array", "coo_array", "csr_matrix"],
)
def test_qubo_to_matrix_accepts_every_sparse_container(build):
    sparse_qubo = build(np.array([[1.0, -2.0], [0.0, 3.0]]))

    assert qubo_to_matrix(sparse_qubo) is sparse_qubo
    assert normalize_binary_polynomial_problem(sparse_qubo).n_vars == 2


@pytest.mark.parametrize(
    "build",
    [np.asarray, sps.csr_array, sps.csr_matrix],
    ids=["dense", "csr_array", "csr_matrix"],
)
def test_qubo_to_matrix_casts_a_complex_matrix_with_zero_imaginary_part(build):
    matrix = qubo_to_matrix(build(np.array([[1 + 0j, -2], [0, 3]])))

    assert not np.iscomplexobj(matrix)
    expected = np.array([[1.0, -2.0], [0.0, 3.0]])
    np.testing.assert_array_equal(
        matrix.toarray() if sps.issparse(matrix) else matrix, expected
    )


@pytest.mark.parametrize(
    "build",
    [np.asarray, sps.csr_array, sps.csr_matrix],
    ids=["dense", "csr_array", "csr_matrix"],
)
def test_qubo_to_matrix_rejects_a_complex_matrix_with_an_imaginary_part(build):
    with pytest.raises(
        ValueError,
        match=exact_match(
            "QUBO matrix must be real; got a complex matrix with a non-zero "
            "imaginary part."
        ),
    ):
        qubo_to_matrix(build(np.array([[1 + 0j, -2j], [0, 3]])))


def test_hubo_to_binary_polynomial_accepts_any_mapping():
    polynomial = hubo_to_binary_polynomial(
        MappingProxyType({(0,): 1.0, (0, 1): np.float32(-2.0)})
    )

    assert polynomial[frozenset({0, 1})] == -2.0
