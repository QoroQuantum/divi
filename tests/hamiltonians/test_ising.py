# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for binary-to-Ising conversion (_ising.py)."""

import warnings
from collections import defaultdict
from itertools import product as iterproduct

import dimod
import numpy as np
import pytest
import scipy.sparse as sps
from qiskit.quantum_info import SparsePauliOp

from divi.hamiltonians import (
    IsingResult,
    NativeIsingConverter,
    QuadratizedIsingConverter,
    normalize_binary_polynomial_problem,
    qubo_to_ising,
    qubo_to_spo,
    to_spo,
)
from divi.hamiltonians._ising import (
    _convert_qubo_matrix_to_ising_spo,
    _is_sanitized,
    _resolve_ising_converter,
)
from tests._helpers import exact_match

_ASYMMETRIC_WARNING = exact_match(
    "The QUBO matrix is neither symmetric nor upper triangular. "
    "Symmetrising it for the Ising Hamiltonian creation."
)
_INVALID_BUILDER = exact_match(
    "hamiltonian_builder must be either 'native' or 'quadratized'."
)

# H = Z_0 Z_1 - 0.5 Z_0 - 0.5 Z_1, in big-endian labels (qubit 0 rightmost).
_SYMMETRIC_2Q_ISING = SparsePauliOp.from_list([("ZZ", 1.0), ("IZ", -0.5), ("ZI", -0.5)])


def _spo_z_basis_energy(spo: SparsePauliOp, bits: tuple[int, ...]) -> float:
    """Evaluate a Z-only SPO at the computational basis state ``bits``.

    ``bits[i]`` is the bit value for qubit ``i``. Returns
    ``<bits|spo|bits>``. Raises if the SPO contains non-Z Paulis (the
    Ising Hamiltonians under test are diagonal in the Z basis by
    construction).
    """
    n = spo.num_qubits
    energy = 0.0
    for label, coeff in zip(spo.paulis.to_labels(), spo.coeffs):
        parity = 1
        for pos, ch in enumerate(label):
            qubit = n - 1 - pos  # big-endian label
            if ch == "Z":
                parity *= 1 - 2 * bits[qubit]
            elif ch != "I":
                raise ValueError(
                    f"Non-Z Pauli {ch!r} in Ising Hamiltonian label {label!r}"
                )
        energy += float(coeff.real) * parity
    return energy


@pytest.mark.parametrize(
    "matrix, expected",
    [
        (np.array([[1, 2], [2, 3]]), True),  # Symmetric dense
        (np.array([[1, 2], [0, 3]]), True),  # Upper triangular dense
        (np.array([[1, 2], [1, 3]]), False),  # Not sanitized dense
        (sps.csr_matrix([[1, 2], [2, 3]]), True),  # Symmetric sparse
        (sps.csr_matrix([[1, 2], [0, 3]]), True),  # Upper triangular sparse
        (sps.csr_matrix([[1, 2], [1, 3]]), False),  # Not sanitized sparse
    ],
)
def test_is_sanitized(matrix, expected):
    """Tests the _is_sanitized function with various matrix types."""
    assert _is_sanitized(matrix) == expected


class TestQuboToIsingConversion:
    """Tests for ``_convert_qubo_matrix_to_ising_spo``."""

    @pytest.mark.parametrize(
        "qubo_matrix",
        [
            pytest.param(np.array([[-1.0, 2.0], [2.0, -1.0]]), id="symmetric"),
            pytest.param(np.array([[-1.0, 4.0], [0.0, -1.0]]), id="upper_triangular"),
        ],
    )
    def test_dense_qubo(self, qubo_matrix):
        """
        Q = [[-1, 2], [2, -1]] → E(x) = -x₀ + 4x₀x₁ - x₁
        Hand-derived Ising: H = Z₀Z₁ - 0.5·Z₀ - 0.5·Z₁, offset = 0.
        Upper-triangular Q = [[-1, 4], [0, -1]] symmetrises to the same Ising.
        """
        spo, constant = _convert_qubo_matrix_to_ising_spo(qubo_matrix)

        assert np.isclose(constant, 0.0)
        assert spo.simplify() == _SYMMETRIC_2Q_ISING.simplify()

    def test_diagonal_qubo(self):
        """Purely diagonal QUBO yields only single-Z terms."""
        qubo_matrix = np.array([[1.0, 0.0], [0.0, -2.0]])
        spo, constant = _convert_qubo_matrix_to_ising_spo(qubo_matrix)

        expected = SparsePauliOp.from_list([("IZ", -0.5), ("ZI", 1.0)])

        assert np.isclose(constant, -0.5)
        assert spo.simplify() == expected.simplify()

    def test_sparse_qubo(self):
        """Sparse-matrix input yields the same Ising as its dense equivalent."""
        qubo_matrix = sps.csr_matrix([[-1.0, 2.0], [2.0, -1.0]])
        spo, constant = _convert_qubo_matrix_to_ising_spo(qubo_matrix)

        expected = _SYMMETRIC_2Q_ISING

        assert np.isclose(constant, 0.0)
        assert spo.simplify() == expected.simplify()

    def test_zero_qubo_yields_empty_operator(self):
        spo, constant = _convert_qubo_matrix_to_ising_spo(np.zeros((2, 2)))
        assert spo.size == 0
        assert spo.num_qubits == 2
        assert constant == 0.0

    def test_3x3_qubo(self):
        """Larger 3x3 QUBO exercises pair-term summation."""
        qubo_matrix = np.array([[1, 2, 3], [2, 4, 5], [3, 5, 6]], dtype=float)

        spo, constant = _convert_qubo_matrix_to_ising_spo(qubo_matrix)

        expected = SparsePauliOp.from_list(
            [
                ("IZZ", 1.0),
                ("ZIZ", 1.5),
                ("ZZI", 2.5),
                ("IIZ", -3.0),
                ("IZI", -5.5),
                ("ZII", -7.0),
            ]
        )

        assert np.isclose(constant, 10.5)
        assert spo.simplify() == expected.simplify()

    @pytest.mark.parametrize(
        "qubo_matrix, expect_warning",
        [
            # Dense symmetric
            (np.array([[-1.0, 2.0], [2.0, -1.0]]), False),
            # Dense upper-triangular
            (np.array([[-1.0, 4.0], [0.0, -1.0]]), False),
            # Dense 3×3 symmetric
            (np.array([[1, 2, 3], [2, 4, 5], [3, 5, 6]], dtype=float), False),
            # Sparse symmetric (CSR)
            (sps.csr_matrix([[-1.0, 2.0], [2.0, -1.0]]), False),
            # Sparse upper-triangular (CSC)
            (sps.csc_matrix([[-1.0, 4.0], [0.0, -1.0]]), False),
            # Sparse 3×3 symmetric (COO)
            (
                sps.coo_matrix(
                    np.array([[1, 2, 3], [2, 4, 5], [3, 5, 6]], dtype=float)
                ),
                False,
            ),
            # Non-sanitized dense (triggers warning + symmetrization)
            (np.array([[-1.0, 3.0], [1.0, -1.0]]), True),
            # Non-sanitized sparse
            (sps.csc_matrix([[-1.0, 3.0], [1.0, -1.0]]), True),
            # Larger 5×5 symmetric
            (
                np.array(
                    [
                        [2, -1, 0, 3, 0],
                        [-1, 4, 1, 0, -2],
                        [0, 1, -3, 2, 1],
                        [3, 0, 2, 1, -1],
                        [0, -2, 1, -1, 5],
                    ],
                    dtype=float,
                ),
                False,
            ),
            (np.array([[3.0]]), False),
        ],
        ids=[
            "2x2_sym_dense",
            "2x2_upper_dense",
            "3x3_sym_dense",
            "2x2_sym_sparse",
            "2x2_upper_sparse",
            "3x3_sym_sparse",
            "2x2_nonsanitized_dense",
            "2x2_nonsanitized_sparse",
            "5x5_sym_dense",
            "1x1_single_entry",
        ],
    )
    def test_ising_energies_match_qubo(self, qubo_matrix, expect_warning):
        """Ising energy for every bitstring matches the original QUBO energy.

        This is the definitive correctness test: for each x ∈ {0,1}^n, the
        Ising energy <σ|H|σ> + constant must equal x^T Q x, where σ and x
        are related by x_i = (1 - σ_i) / 2.

        Covers dense, sparse, upper-triangular, non-sanitized (triggers
        symmetrization), and larger matrix inputs.
        """
        q_dense = qubo_matrix.toarray() if sps.issparse(qubo_matrix) else qubo_matrix
        n = q_dense.shape[0]
        Q_sym = (q_dense + q_dense.T) / 2

        if expect_warning:
            with pytest.warns(UserWarning, match=_ASYMMETRIC_WARNING):
                spo, constant = _convert_qubo_matrix_to_ising_spo(qubo_matrix)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                spo, constant = _convert_qubo_matrix_to_ising_spo(qubo_matrix)

        for bits in iterproduct((0, 1), repeat=n):
            x = np.array(bits, dtype=float)
            qubo_energy = float(x @ Q_sym @ x)
            # x_i = (1-σ_i)/2 → σ_i=+1 when x_i=0, σ_i=-1 when x_i=1
            ising_energy = _spo_z_basis_energy(spo, bits) + constant
            assert ising_energy == pytest.approx(qubo_energy), (
                f"x={list(bits)}: ising={ising_energy}, qubo={qubo_energy}"
            )


class TestBinaryToIsingConverters:
    """Tests for Protocol-based binary-to-Ising converters."""

    @staticmethod
    def _eval_polynomial_energy(problem, assignment):
        energy = 0.0
        for term, coeff in problem.terms.items():
            if len(term) == 0:
                energy += coeff
                continue
            prod = 1.0
            for var in term:
                prod *= assignment[var]
            energy += coeff * prod
        return float(energy)

    @staticmethod
    def _eval_ising_energy(operator, constant, assignment, variable_to_idx):
        """SPO version: bits[qubit] is read from ``assignment[var]``."""
        if operator.size == 0:
            return float(constant)
        bits = tuple(
            assignment[var]
            for var, _ in sorted(variable_to_idx.items(), key=lambda kv: kv[1])
        )
        return _spo_z_basis_energy(operator, bits) + float(constant)

    def test_native_converter_matches_polynomial_energy(self):
        hubo = {
            ("x0",): -1.0,
            ("x0", "x1"): 2.0,
            ("x0", "x1", "x2"): 4.0,
            (): 0.5,
        }
        problem = normalize_binary_polynomial_problem(
            hubo, variable_order=("x0", "x1", "x2")
        )

        result = NativeIsingConverter().convert(problem)
        assert result.metadata["strategy"] == "native"
        assert result.operator.num_qubits == 3

        # Test decode_fn returns correct assignments
        decoded = result.decode_fn("101")
        assert list(decoded) == [1, 0, 1]

        for x0 in (0, 1):
            for x1 in (0, 1):
                for x2 in (0, 1):
                    assignment = {"x0": x0, "x1": x1, "x2": x2}
                    poly_energy = self._eval_polynomial_energy(problem, assignment)
                    ising_energy = self._eval_ising_energy(
                        result.operator,
                        result.constant,
                        assignment,
                        problem.variable_to_idx,
                    )
                    assert ising_energy == pytest.approx(poly_energy)

    def test_quadratized_converter_introduces_ancillas_for_cubic_term(self):
        problem = normalize_binary_polynomial_problem(
            {("x0", "x1", "x2"): 1.0},
            variable_order=("x0", "x1", "x2"),
        )
        result = QuadratizedIsingConverter(strength=5.0).convert(problem)

        assert result.metadata["strategy"] == "quadratized"
        assert result.metadata["ancilla_count"] >= 1

        # decode_fn should return only original variables
        n_measure_qubits = result.operator.num_qubits
        bitstring = "1" * n_measure_qubits
        decoded = result.decode_fn(bitstring)
        assert len(decoded) == problem.n_vars

        if result.operator.size > 0:
            for label in result.operator.paulis.to_labels():
                locality = sum(1 for ch in label if ch != "I")
                assert locality <= 2

    def test_quadratized_converter_has_no_ancillas_for_quadratic_input(self):
        qubo = np.array([[1.0, -0.5], [0.0, 2.0]])
        problem = normalize_binary_polynomial_problem(qubo)
        result = QuadratizedIsingConverter(strength=5.0).convert(problem)

        assert result.metadata["ancilla_count"] == 0

    def test_quadratized_converter_matches_polynomial_energy(self):
        """Ising energy at optimal ancilla setting matches polynomial energy.

        For a cubic polynomial, quadratization introduces ancilla variables.
        For each original-variable assignment, the minimum Ising energy over
        all ancilla assignments should equal the polynomial energy (with
        sufficiently large strength).
        """
        hubo = {
            ("x0",): -1.0,
            ("x0", "x1"): 2.0,
            ("x0", "x1", "x2"): 4.0,
            (): 0.5,
        }
        problem = normalize_binary_polynomial_problem(
            hubo, variable_order=("x0", "x1", "x2")
        )

        result = QuadratizedIsingConverter(strength=100.0).convert(problem)
        n_total = result.operator.num_qubits
        assert result.metadata["ancilla_count"] >= 1

        # Group all computational-basis energies by decoded original assignment,
        # then verify the minimum matches the polynomial energy.
        energies_by_assignment = defaultdict(list)
        for val in range(2**n_total):
            bs = format(val, f"0{n_total}b")
            decoded = tuple(int(d) for d in result.decode_fn(bs))
            # bs[i] is qubit i (decode_fn uses big-endian bitstring indexing).
            bits = tuple(int(c) for c in bs)
            ising_e = _spo_z_basis_energy(result.operator, bits) + result.constant
            energies_by_assignment[decoded].append(ising_e)

        for x0, x1, x2 in iterproduct((0, 1), repeat=3):
            assignment = {"x0": x0, "x1": x1, "x2": x2}
            poly_energy = self._eval_polynomial_energy(problem, assignment)
            best_ising = min(energies_by_assignment[(x0, x1, x2)])
            assert best_ising == pytest.approx(poly_energy), (
                f"x={[x0, x1, x2]}: best_ising={best_ising}, poly={poly_energy}"
            )

    def test_native_and_quadratized_agree_on_feasible_subspace(self):
        """Native and quadratized converters must agree on every original-variable
        assignment when the quadratized penalty dominates the objective.

        Path-(1) [quadratized] is a penalty-relaxation that only matches the
        original HUBO on the subspace where every ancilla equals its product
        constraint; path-(2) [native] is an exact algebraic substitution.
        Across the full ``{0,1}^n_orig`` lattice, the minimum quadratized
        energy over ancilla assignments must equal the native energy at that
        assignment — for any strength large enough to dominate the objective.
        """
        hubo = {
            ("x0",): -2.5,
            ("x1",): 1.5,
            ("x0", "x1"): 3.0,
            ("x0", "x1", "x2"): -4.0,
            ("x1", "x2", "x3"): 2.0,
            ("x0", "x1", "x2", "x3"): -1.5,
            (): 0.75,
        }
        problem = normalize_binary_polynomial_problem(
            hubo, variable_order=("x0", "x1", "x2", "x3")
        )

        native = NativeIsingConverter().convert(problem)
        # Adaptive strength: ``QuadratizedIsingConverter(strength=None)`` picks
        # ``2 * max(|hubo coeff|) = 8.0`` for this polynomial. That is below
        # what the reviewer flagged as safe, so we also override with an
        # explicitly large strength to make the assertion strict.
        quad = QuadratizedIsingConverter(strength=100.0).convert(problem)
        n_total = quad.operator.num_qubits

        quad_energies_by_assignment: dict[tuple[int, ...], list[float]] = defaultdict(
            list
        )
        for val in range(2**n_total):
            bs = format(val, f"0{n_total}b")
            decoded = tuple(int(d) for d in quad.decode_fn(bs))
            bits = tuple(int(c) for c in bs)
            quad_energies_by_assignment[decoded].append(
                _spo_z_basis_energy(quad.operator, bits) + quad.constant
            )

        for x in iterproduct((0, 1), repeat=4):
            assignment = {f"x{i}": v for i, v in enumerate(x)}
            native_energy = self._eval_ising_energy(
                native.operator,
                native.constant,
                assignment,
                problem.variable_to_idx,
            )
            quad_min = min(quad_energies_by_assignment[x])
            assert quad_min == pytest.approx(native_energy), (
                f"x={x}: native={native_energy} vs quadratized_min={quad_min}"
            )

    def test_quadratized_adaptive_strength_scales_with_input(self):
        """``strength=None`` picks an adaptive penalty from coefficient magnitudes.

        Two HUBOs that differ only by an overall rescaling must produce
        quadratized encodings whose effective penalty strengths scale
        identically — otherwise the same problem at different scales would
        cross from "feasibly solvable" to "infeasible relaxation."
        """
        hubo_small = {("x0", "x1", "x2"): 1.0, ("x0",): -1.0}
        hubo_large = {("x0", "x1", "x2"): 1000.0, ("x0",): -1000.0}
        for h in (hubo_small, hubo_large):
            problem = normalize_binary_polynomial_problem(
                h, variable_order=("x0", "x1", "x2")
            )
            result = QuadratizedIsingConverter().convert(problem)
            max_coeff = max(abs(c) for c in problem.terms.values())
            assert result.metadata["strength"] == pytest.approx(2.0 * max_coeff)

    def test_native_relative_zero_tol_prunes_only_noise(self):
        """Relative tolerance keeps real terms even when the largest coefficient
        is large; previously an absolute ``1e-12`` cutoff was indistinguishable
        from "very small but real" terms.
        """
        # Largest output Z-product weight here ~ 250 (constant from x0,x1
        # via 1000*x0*x1 = 250*(1 - Z0 - Z1 + Z0*Z1)); a small but real
        # contribution of 1e-7 from the linear term must survive.
        hubo = {("x0", "x1"): 1000.0, ("x0",): 4e-7}
        problem = normalize_binary_polynomial_problem(hubo, variable_order=("x0", "x1"))
        result = NativeIsingConverter().convert(problem)
        # Linear Z0 term contributes -(1000/4) + (-4e-7/2) = -250.0000002.
        n = result.operator.num_qubits
        single_z_coeffs: dict[int, float] = {}
        for label, coeff in zip(
            result.operator.paulis.to_labels(), result.operator.coeffs
        ):
            z_positions = [pos for pos, ch in enumerate(label) if ch == "Z"]
            non_id = [pos for pos, ch in enumerate(label) if ch != "I"]
            if len(z_positions) == 1 and len(non_id) == 1:
                # Single-Z term — map big-endian label position to qubit.
                single_z_coeffs[n - 1 - z_positions[0]] = float(coeff.real)
        # Both single-qubit Z terms must be present (Z0 from x0 and x0x1; Z1 from x0x1).
        assert 0 in single_z_coeffs
        assert 1 in single_z_coeffs

    @pytest.mark.parametrize(
        "hubo",
        [
            {(0,): 0.0, (0, 1): 2.0, (1,): -1.0},
            {(): 0.5, (0,): 1.0, (1,): 1.0, (0, 1): -3.0},
        ],
        ids=["zero_coefficient_first", "constant_first"],
    )
    def test_native_converter_handles_any_term_order(self, hubo):
        problem = normalize_binary_polynomial_problem(hubo)
        result = NativeIsingConverter().convert(problem)
        for bits in iterproduct((0, 1), repeat=problem.n_vars):
            assignment = dict(zip(problem.variable_order, bits))
            assert self._eval_ising_energy(
                result.operator, result.constant, assignment, problem.variable_to_idx
            ) == pytest.approx(self._eval_polynomial_energy(problem, assignment))

    @pytest.mark.parametrize(
        "converter, strategy",
        [
            (NativeIsingConverter(), "native"),
            (QuadratizedIsingConverter(), "quadratized"),
        ],
        ids=["native", "quadratized"],
    )
    def test_constant_only_problem_encodes_its_constant(self, converter, strategy):
        problem = normalize_binary_polynomial_problem({(): 2.5})
        result = converter.convert(problem)
        assert result.operator.size == 0
        assert result.operator.num_qubits == 0
        assert result.constant == 2.5
        assert result.decode_fn("").size == 0
        assert result.metadata["strategy"] == strategy

    def test_quadratized_converter_encodes_a_single_variable(self):
        problem = normalize_binary_polynomial_problem({(0,): 2.0})
        result = QuadratizedIsingConverter().convert(problem)
        assert result.operator == SparsePauliOp.from_list([("Z", -1.0)])
        assert result.constant == pytest.approx(1.0)

    def test_quadratized_adaptive_strength_of_an_all_zero_problem(self):
        problem = normalize_binary_polynomial_problem(np.zeros((2, 2)))
        result = QuadratizedIsingConverter().convert(problem)
        assert result.metadata["strength"] == 2.0

    def test_quadratized_converter_does_not_warn(self):
        problem = normalize_binary_polynomial_problem(
            {("x0", "x1", "x2"): 1.0, ("x0",): -1.0},
            variable_order=("x0", "x1", "x2"),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            QuadratizedIsingConverter(strength=5.0).convert(problem)


def _native_operator(hubo):
    return NativeIsingConverter().convert(normalize_binary_polynomial_problem(hubo))


def _label_coeffs(spo: SparsePauliOp) -> dict[str, float]:
    return {
        label: float(c.real) for label, c in zip(spo.paulis.to_labels(), spo.coeffs)
    }


@pytest.mark.parametrize(
    "build",
    [
        lambda: _native_operator({(0,): 1e-9, (1,): 1.0}).operator,
        lambda: _convert_qubo_matrix_to_ising_spo(np.diag([1e-9, 1.0]))[0],
    ],
    ids=["native", "qubo_matrix"],
)
def test_small_but_real_weight_survives(build):
    assert _label_coeffs(build())["IZ"] == pytest.approx(-5e-10)


# The Z0 weights -a/2 and -b/4 cancel up to a rounding residue of ~3e-14.
@pytest.mark.parametrize(
    "build",
    [
        lambda: (
            _native_operator(
                {(0,): 300.3, (0, 1): -600.6000000000001, (1,): 1000.0}
            ).operator
        ),
        lambda: _convert_qubo_matrix_to_ising_spo(
            np.array([[300.3, -600.6000000000001], [0.0, 1000.0]])
        )[0],
    ],
    ids=["native", "qubo_matrix"],
)
def test_cancellation_residue_is_pruned(build):
    assert set(build().paulis.to_labels()) == {"ZZ", "ZI"}


@pytest.mark.parametrize(
    "builder, strength, expected_cls",
    [
        ("native", 10.0, NativeIsingConverter),
        ("quadratized", 5.0, QuadratizedIsingConverter),
    ],
)
def test_known_builder_returns_matching_converter(builder, strength, expected_cls):
    converter = _resolve_ising_converter(builder, quadratization_strength=strength)
    assert isinstance(converter, expected_cls)
    if expected_cls is QuadratizedIsingConverter:
        assert converter.strength == strength


class TestQuboToIsing:
    """Tests for the qubo_to_ising helper."""

    @pytest.mark.parametrize(
        "qubo_factory, expected_n_qubits",
        [
            (lambda: {(0,): -1.0, (1,): -1.0, (0, 1): 2.0}, 2),
            (lambda: np.array([[-1.0, 2.0], [0.0, -1.0]]), 2),
            (lambda: sps.csr_matrix(np.array([[-1.0, 2.0], [0.0, -1.0]])), 2),
            (
                lambda: dimod.BinaryQuadraticModel(
                    {0: -1.0, 1: -1.0}, {(0, 1): 2.0}, 0.0, vartype="BINARY"
                ),
                2,
            ),
            (lambda: {(0,): -3.0}, 1),
        ],
        ids=["dict_qubo", "numpy_matrix", "scipy_sparse", "dimod_bqm", "single_var"],
    )
    def test_returns_ising_result_with_expected_n_qubits(
        self, qubo_factory, expected_n_qubits
    ):
        """Every accepted input form normalises into an IsingResult."""
        result = qubo_to_ising(qubo_factory())
        assert isinstance(result, IsingResult)
        assert result.n_qubits == expected_n_qubits

    def test_decode_fn_returns_binary_array(self):
        qubo = {(0,): -1.0, (1,): -1.0, (0, 1): 2.0}
        result = qubo_to_ising(qubo)
        decoded = result.encoding.decode_fn("11")
        assert all(b in (0, 1) for b in decoded)

    @pytest.mark.parametrize("hamiltonian_builder", ["native", "quadratized"])
    def test_decode_matches_decode_fn_on_every_bitstring(self, hamiltonian_builder):
        hubo = {(0, 1, 2): 1.0, (1, 3): -2.0, (2,): 0.5}
        encoding = qubo_to_ising(hubo, hamiltonian_builder=hamiltonian_builder).encoding
        n_qubits = encoding.operator.num_qubits
        bitstrings = ["".join(bits) for bits in iterproduct("01", repeat=n_qubits)]

        np.testing.assert_array_equal(
            encoding.decode(bitstrings), [encoding.decode_fn(b) for b in bitstrings]
        )

    def test_decode_rejects_a_bitstring_of_the_wrong_width(self):
        encoding = qubo_to_ising({(0, 1): 1.0}).encoding
        with pytest.raises(ValueError, match="Expected bitstrings of 2 bits"):
            encoding.decode(["01", "0"])

    @pytest.mark.parametrize(
        "hamiltonian_builder, kwargs",
        [
            ("native", {}),
            ("quadratized", {"quadratization_strength": 5.0}),
        ],
    )
    def test_hubo_input_produces_sized_register(self, hamiltonian_builder, kwargs):
        """HUBO inputs work with both builder strategies; quadratization may
        add auxiliaries, so we only require ``n_qubits >= 3``."""
        hubo = {(0, 1, 2): 1.0, (0,): -1.0, (1,): -1.0, (2,): -1.0}
        result = qubo_to_ising(hubo, hamiltonian_builder=hamiltonian_builder, **kwargs)
        assert result.n_qubits >= 3

    def test_cost_hamiltonian_carries_the_encoding_constant(self):
        result = qubo_to_ising({(0,): -1.0, (1,): -1.0, (0, 1): 2.0})
        identity = "I" * result.n_qubits
        (coeff,) = [
            c for label, c in result.cost_hamiltonian.to_list() if label == identity
        ]
        assert coeff == pytest.approx(result.encoding.constant)

    def test_a_tiny_scale_qubo_keeps_its_terms_and_constant(self):
        result = qubo_to_ising({(0,): -1e-9, (1,): -1e-9, (0, 1): 2e-9})

        coeffs = _label_coeffs(result.cost_hamiltonian)
        assert coeffs.keys() == {"II", "ZZ"}
        assert coeffs["II"] == pytest.approx(-0.5e-9, rel=1e-9)
        assert coeffs["ZZ"] == pytest.approx(0.5e-9, rel=1e-9)

    def test_n_qubits_matches_wires(self):
        qubo = {(0,): -1.0, (1,): -1.0, (2,): -1.0, (0, 1): 1.0, (1, 2): 1.0}
        result = qubo_to_ising(qubo)
        assert result.n_qubits == result.cost_hamiltonian.num_qubits

    @pytest.mark.parametrize(
        "qubo, n_qubits, constant",
        [
            ({}, 0, 0.0),
            ({(0,): 0.0}, 1, 0.0),
            (np.zeros((2, 2)), 2, 0.0),
            ({(0,): 0.0, (): 3.0}, 1, 3.0),
        ],
        ids=["empty", "zero_coefficient", "zero_matrix", "nonzero_constant"],
    )
    def test_constant_only_qubo_has_a_constant_hamiltonian(
        self, qubo, n_qubits, constant
    ):
        result = qubo_to_ising(qubo)
        assert result.n_qubits == n_qubits
        assert np.allclose(
            result.cost_hamiltonian.to_matrix(), constant * np.eye(2**n_qubits)
        )

    def test_invalid_hamiltonian_builder_raises(self):
        qubo = {(0,): -1.0}
        with pytest.raises(ValueError, match=_INVALID_BUILDER):
            qubo_to_ising(qubo, hamiltonian_builder="invalid")


class TestQuboToSpo:
    """Tests for the qubo_to_spo convenience wrapper."""

    @pytest.mark.parametrize(
        "qubo",
        [{(0,): -1.0, (1,): -1.0, (0, 1): 2.0}, {(0,): 2.0}],
        ids=["two_variables", "unit_constant"],
    )
    def test_z_basis_eigenvalues_equal_qubo_energies(self, qubo):
        """SPO computational-basis eigenvalues match the QUBO objective.

        This is the contract that justifies returning a single SPO instead
        of forcing the caller to track a separate offset: the returned
        operator's expectation value on any bitstring equals the QUBO's
        energy on that bitstring.
        """
        spo = qubo_to_spo(qubo)
        diag = np.real(np.diag(spo.to_matrix()))
        # Bitstring ordering: Qiskit uses qubit 0 rightmost, so diag[i]
        # corresponds to bits = reversed(binary(i, n_qubits)).
        n = spo.num_qubits
        for state_idx, energy in enumerate(diag):
            bits = [(state_idx >> q) & 1 for q in range(n)]
            qubo_energy = sum(
                coeff for term, coeff in qubo.items() if all(bits[i] == 1 for i in term)
            )
            assert np.isclose(energy, qubo_energy), (
                f"state {bits}: SPO={energy}, QUBO={qubo_energy}"
            )

    def test_round_trip_through_to_spo_pauli_dict(self):
        """``qubo_to_spo`` agrees with ``to_spo`` of the equivalent Pauli dict.

        :meth:`SparsePauliOp.to_list` emits Qiskit-convention labels
        (qubit 0 rightmost) but :func:`to_spo` reads divi convention
        (qubit 0 leftmost), so labels are reversed when feeding them back
        through ``to_spo``.
        """
        qubo = {(0,): -1.0, (1,): -1.0, (0, 1): 2.0}
        spo_q = qubo_to_spo(qubo)
        pauli_dict = {
            label[::-1]: float(np.real(coeff)) for label, coeff in spo_q.to_list()
        }
        spo_r = to_spo(pauli_dict)
        assert spo_q.simplify() == spo_r.simplify()

    def test_numpy_matrix_input(self):
        Q = np.array([[-1.0, 2.0], [0.0, -1.0]])
        spo = qubo_to_spo(Q)
        assert spo.num_qubits == 2

    def test_quadratized_path_passes_strength(self):
        """The ``quadratization_strength`` kwarg threads through to the
        underlying converter selection."""
        hubo = {(0, 1, 2): 1.0, (0,): -1.0, (1,): -1.0, (2,): -1.0}
        spo = qubo_to_spo(
            hubo, hamiltonian_builder="quadratized", quadratization_strength=5.0
        )
        ising = qubo_to_ising(
            hubo, hamiltonian_builder="quadratized", quadratization_strength=5.0
        )
        assert spo.equiv(ising.cost_hamiltonian)
