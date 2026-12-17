# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for term-manipulation primitives in divi.hamiltonians._term_ops."""

import itertools
import sys
from types import MappingProxyType

import numpy as np
import pytest
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.quantum_info import SparsePauliOp

from divi.hamiltonians import _term_ops as term_ops_module
from divi.hamiltonians._term_ops import (
    _observable_to_sparse_pauli_op,
    _sort_hamiltonian_terms_spo,
    _split_identity_terms,
    _spo_to_qiskit_basis_gates,
    _spo_to_qiskit_basis_gates_numeric,
    _spo_to_qiskit_basis_gates_symbolic,
    _spo_wires,
    compute_cost_scale,
    generate_empty_spo,
    to_spo,
)
from tests._helpers import exact_match, same_unitary


class QubitOperator:
    """A non-OpenFermion type that only shares OpenFermion's class name."""

    pauli_rep = None
    wires = ()


def _no_pauli_representation(observable) -> str:
    return exact_match(
        f"Observable {observable!r} has no Pauli representation; cannot "
        "convert to SparsePauliOp."
    )


@pytest.fixture
def simple_spo() -> SparsePauliOp:
    """Three-term ``SparsePauliOp`` over 2 qubits (coefficients 1, 2, 3)."""
    # Qiskit big-endian: rightmost char is qubit 0.
    return SparsePauliOp.from_list([("IZ", 1.0), ("ZI", 2.0), ("ZZ", 3.0)])


@pytest.mark.parametrize("num_qubits", [0, 1, 4, 17])
def test_size_is_zero(num_qubits):
    """Returned SPO has no rows regardless of register size."""
    spo = generate_empty_spo(num_qubits)
    assert spo.size == 0
    assert spo.num_qubits == num_qubits


class TestSpoConversion:
    def test_to_spo_passthrough(self, simple_spo):
        """An SPO input is returned as-is."""
        assert to_spo(simple_spo) is simple_spo

    def test_to_spo_rejects_non_hermitian_spo(self):
        """Direct SPO inputs cannot bypass observable validation."""
        with pytest.raises(
            ValueError,
            match=exact_match(
                "SparsePauliOp observables must be Hermitian; Pauli coefficients "
                "must be real."
            ),
        ):
            to_spo(SparsePauliOp.from_list([("Y", 1.0j)]))

    def test_to_spo_dict_reads_leftmost_char_as_qubit_zero(self):
        """Dict keys are divi-convention, the reverse of a Qiskit label.

        Probes the convention from two angles: the symplectic representation
        puts X at column 0 (so ``"XI"`` really means ``X(0) I(1)``), and the
        whole operator equals the Qiskit label form with each key reversed.
        """
        spo_dict = to_spo({"XI": 1.0, "IZ": 0.5})
        # X must land on column 0 (qubit 0), not column 1.
        x_row = to_spo({"XI": 1.0}).paulis.x[0]
        assert bool(x_row[0]) and not bool(x_row[1])
        assert (
            spo_dict.simplify()
            == SparsePauliOp.from_list([("IX", 1.0), ("ZI", 0.5)]).simplify()
        )

    @pytest.mark.parametrize(
        ("bad_input", "message"),
        [
            (
                {},
                "to_spo: cannot build a SparsePauliOp from an empty dict — "
                "qubit count is undefined.",
            ),
            (
                {"ZZ": 1.0, "Z": 1.0},
                "to_spo: all Pauli-string keys must share a length; got 2 and 1.",
            ),
            (
                {"ZA": 1.0},
                "to_spo: key 'ZA' contains characters outside {I, X, Y, Z}.",
            ),
            ({"Z": 1.0j}, "to_spo: coefficient for 'Z' must be real, got 1j."),
            ({"": 1.0}, "to_spo: Pauli-string keys must be non-empty strings, got ''."),
            ({1: 1.0}, "to_spo: Pauli-string keys must be non-empty strings, got 1."),
        ],
        ids=[
            "empty",
            "length_mismatch",
            "non_pauli_char",
            "complex_coeff",
            "empty_key",
            "non_string_key",
        ],
    )
    def test_to_spo_from_dict_validation(self, bad_input, message):
        """Dict input rejects malformed keys and non-real coefficients."""
        with pytest.raises(ValueError, match=exact_match(message)):
            to_spo(bad_input)

    def test_spo_wires_uses_range(self, simple_spo):
        """An SPO carries no wire labels, so its register is ``range``."""
        assert _spo_wires(simple_spo) == (0, 1)


class TestSplitIdentityTerms:
    @pytest.mark.parametrize(
        "spo, expected_constant, expected_remaining",
        [
            # No identity rows survive unchanged with zero constant.
            (
                SparsePauliOp.from_list([("IZ", 1.0), ("ZI", 2.0), ("ZZ", 3.0)]),
                0.0,
                SparsePauliOp.from_list([("IZ", 1.0), ("ZI", 2.0), ("ZZ", 3.0)]),
            ),
            # All-identity rows collapse to the summed constant + empty SPO.
            (
                SparsePauliOp.from_list([("II", 2.5), ("II", 1.5)]),
                4.0,
                None,
            ),
            # Mixed input: identity rows fold into the constant; non-identity stay.
            (
                SparsePauliOp.from_list([("IX", 2.0), ("II", 3.0), ("ZI", 1.0)]),
                3.0,
                SparsePauliOp.from_list([("IX", 2.0), ("ZI", 1.0)]),
            ),
            # Complex identity coefficient: only the real part contributes.
            (
                SparsePauliOp.from_list([("II", 4.0 + 0.0j), ("ZI", 1.0)]),
                4.0,
                SparsePauliOp.from_list([("ZI", 1.0)]),
            ),
            # Empty SPO: empty SPO + zero constant.
            (generate_empty_spo(3), 0.0, None),
        ],
        ids=[
            "no_identity",
            "all_identity",
            "mixed",
            "complex_identity_coeff",
            "empty_input",
        ],
    )
    def test_partitions_identity_terms_from_the_rest(
        self, spo, expected_constant, expected_remaining
    ):
        terms, identity = _split_identity_terms(spo)
        assert terms.num_qubits == identity.num_qubits == spo.num_qubits
        assert (terms + identity).simplify().sort() == spo.simplify().sort()
        assert not np.any(identity.paulis.x | identity.paulis.z)
        assert identity.coeffs.real.sum() == pytest.approx(expected_constant)
        if expected_remaining is None:
            assert terms.size == 0
        else:
            assert terms.simplify() == expected_remaining.simplify()


class TestComputeCostScale:
    """The cost scale is the Hamiltonian's non-constant magnitude, in its own units."""

    def test_one_body_terms_give_their_rms(self):
        spo = SparsePauliOp(["IZ", "ZI"], coeffs=[3.0, 4.0])

        assert compute_cost_scale(spo) == pytest.approx(np.sqrt(12.5))

    def test_couplings_give_their_rms_times_the_root_degree(self):
        triangle = SparsePauliOp(["ZZI", "IZZ", "ZIZ"], coeffs=[0.5, 0.5, 0.5])

        assert compute_cost_scale(triangle) == pytest.approx(0.5 * np.sqrt(2.0))

    def test_terms_sharing_a_qubit_add_their_squares(self):
        spo = SparsePauliOp(["IZ", "ZI", "ZZ"], coeffs=[1.0, 1.0, 2.0])

        assert compute_cost_scale(spo) == pytest.approx(np.sqrt(1.0 + 4.0))

    def test_idle_qubits_do_not_dilute_the_scale(self):
        spo = SparsePauliOp(["ZZII"], coeffs=[3.0])

        assert compute_cost_scale(spo) == pytest.approx(3.0)

    def test_higher_order_terms_count_on_every_qubit_they_act_on(self):
        spo = SparsePauliOp(["ZZZ", "ZZI"], coeffs=[2.0, 3.0])

        assert compute_cost_scale(spo) == pytest.approx(
            np.sqrt((4.0 + 13.0 + 13.0) / 3)
        )

    def test_the_constant_term_does_not_count(self):
        spo = SparsePauliOp(["II", "ZZ"], coeffs=[100.0, 0.5])

        assert compute_cost_scale(spo) == pytest.approx(0.5)

    @pytest.mark.parametrize("residue", [1e-17, 1e-10])
    def test_qubits_touched_only_by_round_off_do_not_dilute_the_scale(self, residue):
        spo = SparsePauliOp(["IZ", "ZI"], coeffs=[1.0, residue])

        assert compute_cost_scale(spo) == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "spo",
        [
            SparsePauliOp("II"),
            SparsePauliOp(["ZI", "II"], coeffs=[0.0, 5.0]),
            generate_empty_spo(2),
        ],
        ids=["constant-only", "zero-coefficients", "no-terms"],
    )
    def test_a_hamiltonian_without_a_non_constant_term_has_unit_scale(self, spo):
        assert compute_cost_scale(spo) == 1.0

    @pytest.mark.parametrize("factor", [1.0, 1e-3, 1e-170, 1e155])
    def test_the_scale_follows_the_coefficients_linearly(self, simple_spo, factor):
        assert compute_cost_scale(factor * simple_spo) == pytest.approx(
            factor * np.sqrt((10.0 + 13.0) / 2), rel=1e-9, abs=0
        )

    def test_a_pauli_dict_gives_the_scale_of_its_operator(self):
        assert compute_cost_scale({"ZZ": 0.5, "ZI": 1.0}) == pytest.approx(
            compute_cost_scale(SparsePauliOp(["ZZ", "IZ"], coeffs=[0.5, 1.0]))
        )

    def test_duplicate_terms_are_merged_before_squaring(self):
        spo = SparsePauliOp(["ZI", "ZI"], coeffs=[1.0, 1.0])

        assert compute_cost_scale(spo) == pytest.approx(2.0)

    def test_x_and_y_terms_count_on_the_qubits_they_act_on(self):
        spo = SparsePauliOp(["XX", "YI"], coeffs=[1.0, 2.0])

        assert compute_cost_scale(spo) == pytest.approx(np.sqrt((1.0 + 5.0) / 2))

    def test_a_weak_qubit_above_round_off_counts(self):
        spo = SparsePauliOp(["IZ", "ZI"], coeffs=[1.0, 1e-6])

        assert compute_cost_scale(spo) == pytest.approx(np.sqrt(0.5))


class TestSortHamiltonianTermsSpo:
    @pytest.mark.parametrize(
        "spo, order, key, expected",
        [
            (
                SparsePauliOp.from_list([("IIZ", 0.5), ("IZI", -0.3), ("ZII", 0.1)]),
                "absolute",
                lambda c: c,
                [-0.3, 0.1, 0.5],
            ),
            (
                SparsePauliOp.from_list([("IIZ", 0.5), ("IZI", -0.3), ("ZII", 0.1)]),
                "magnitude",
                abs,
                [0.1, 0.3, 0.5],
            ),
            # Sign is preserved in signed-ascending order.
            (
                SparsePauliOp.from_list([("IZ", -2.0), ("ZI", 1.0)]),
                "absolute",
                lambda c: c,
                [-2.0, 1.0],
            ),
        ],
        ids=["absolute_signed", "magnitude_abs", "absolute_preserves_sign"],
    )
    def test_sort_produces_expected_coefficient_order(self, spo, order, key, expected):
        result = _sort_hamiltonian_terms_spo(spo, order=order)
        assert [key(c) for c in result.coeffs.real] == pytest.approx(expected)

    def test_single_row_passes_through(self):
        """A single-row SPO is returned unchanged (identity short-circuit)."""
        spo = 7.0 * SparsePauliOp("Z")
        assert _sort_hamiltonian_terms_spo(spo) is spo

    @pytest.mark.parametrize("order", ["absolute", "magnitude"])
    def test_tied_coefficients_keep_input_order(self, order):
        labels = ["".join(p) for p in itertools.product("IZ", repeat=6)][1:]
        coeffs = [
            1.0 if order == "absolute" else (-1.0) ** i for i in range(len(labels))
        ]
        spo = SparsePauliOp(labels, coeffs)
        result = _sort_hamiltonian_terms_spo(spo, order=order)
        assert result.paulis.to_labels() == labels


def _build_numeric(
    spo: SparsePauliOp, time: float, qubits, n_qubits: int
) -> QuantumCircuit:
    qc = QuantumCircuit(n_qubits)
    _spo_to_qiskit_basis_gates_numeric(qc, spo, time, qubits)
    return qc


def _build_symbolic(spo: SparsePauliOp, time, qubits, n_qubits: int) -> QuantumCircuit:
    qc = QuantumCircuit(n_qubits)
    _spo_to_qiskit_basis_gates_symbolic(qc, spo, time, qubits)
    return qc


class TestSpoToQiskitBasisGatesDispatch:
    """Verify the public dispatcher routes by ``time`` type."""

    @pytest.fixture
    def spo(self) -> SparsePauliOp:
        return SparsePauliOp.from_list([("ZZ", 0.5)])

    @pytest.mark.parametrize(
        "time",
        [0.5, 1, np.float32(0.3), np.float64(0.7), np.int64(2)],
        ids=["python_float", "python_int", "np_float32", "np_float64", "np_int64"],
    )
    def test_numeric_time_routes_to_numeric_path(self, mocker, spo, time):
        spy_numeric = mocker.spy(term_ops_module, "_spo_to_qiskit_basis_gates_numeric")
        spy_legacy = mocker.spy(term_ops_module, "_spo_to_qiskit_basis_gates_symbolic")
        qc = QuantumCircuit(2)
        _spo_to_qiskit_basis_gates(qc, spo, time, [0, 1])
        assert spy_numeric.call_count == 1
        assert spy_legacy.call_count == 0

    @pytest.mark.parametrize(
        "time_factory",
        [
            lambda: Parameter("t"),
            lambda: 2 * Parameter("t") + 1,
        ],
        ids=["parameter", "parameter_expression"],
    )
    def test_symbolic_time_routes_to_legacy_path(self, mocker, spo, time_factory):
        spy_numeric = mocker.spy(term_ops_module, "_spo_to_qiskit_basis_gates_numeric")
        spy_legacy = mocker.spy(term_ops_module, "_spo_to_qiskit_basis_gates_symbolic")
        qc = QuantumCircuit(2)
        _spo_to_qiskit_basis_gates(qc, spo, time_factory(), [0, 1])
        assert spy_numeric.call_count == 0
        assert spy_legacy.call_count == 1


class TestSpoToQiskitBasisGatesNumericEdgeCases:
    """Edge cases for the numeric path."""

    def test_empty_spo_is_noop(self):
        qc = _build_numeric(generate_empty_spo(2), 0.5, [0, 1], n_qubits=2)
        assert len(qc.data) == 0

    def test_identity_only_row_is_skipped(self, default_test_simulator):
        # II contributes only a global phase; gate emission should match a
        # circuit built from the non-identity terms alone.
        spo_with_identity = SparsePauliOp.from_list([("II", 1.0), ("ZZ", 0.5)])
        spo_without = SparsePauliOp.from_list([("ZZ", 0.5)])
        qc_with = _build_numeric(spo_with_identity, 0.3, [0, 1], n_qubits=2)
        qc_without = _build_numeric(spo_without, 0.3, [0, 1], n_qubits=2)
        assert same_unitary(default_test_simulator, qc_with, qc_without, atol=1e-10)

    def test_zero_time_is_identity(self, default_test_simulator):
        spo = SparsePauliOp.from_list([("ZZ", 0.5), ("XI", 1.0), ("IY", 0.3)])
        qc = _build_numeric(spo, 0.0, [0, 1], n_qubits=2)
        assert same_unitary(default_test_simulator, qc, QuantumCircuit(2), atol=1e-10)

    @pytest.mark.parametrize("pauli", ["X", "Y", "Z"])
    def test_single_qubit_branches(self, default_test_simulator, pauli):
        spo = SparsePauliOp.from_list([(pauli, 1.0)])
        qc = _build_numeric(spo, 0.5, [0], n_qubits=1)
        expected = QuantumCircuit(1)
        method = {"X": expected.rx, "Y": expected.ry, "Z": expected.rz}[pauli]
        method(2 * 0.5 * 1.0, 0)
        assert same_unitary(default_test_simulator, qc, expected, atol=1e-10)

    def test_non_contiguous_qubits(self):
        # Place a ZZ rotation on qubits [3, 7] of a 10-qubit circuit.
        spo = SparsePauliOp.from_list([("ZZ", 1.0)])
        qc = _build_numeric(spo, 0.3, [3, 7], n_qubits=10)
        # Every two-qubit gate in qc must straddle qubits 3 and 7 only.
        for instr in qc.data:
            if instr.operation.num_qubits == 2:
                qubits = sorted(qc.find_bit(q).index for q in instr.qubits)
                assert qubits == [3, 7]


class TestSpoToQiskitBasisGatesParity:
    """The numeric and symbolic paths must produce equivalent unitaries
    on the same SPO + numeric time.

    Cases are capped at 4 qubits — ``unitary(...)`` runs ``2^n``
    statevector simulations to build a ``2^n × 2^n`` dense matrix. If a
    wider case is genuinely needed, compare single statevectors on a
    fixed initial state instead.
    """

    _MAX_PARITY_QUBITS = 4

    @pytest.mark.parametrize(
        "spo, qubits",
        [
            (SparsePauliOp("Z"), [0]),
            (SparsePauliOp("X"), [0]),
            (SparsePauliOp("Y"), [0]),
            (SparsePauliOp.from_list([("ZZ", 0.5)]), [0, 1]),
            (SparsePauliOp.from_list([("XX", 0.7), ("YY", 0.7), ("ZZ", 0.3)]), [0, 1]),
            # X₀ and Z₀Z₁ anticommute on qubit 0 — a future change to
            # ``pauli_evolution``'s internal term ordering would break this
            # parity but pass the commuting cases above.
            (SparsePauliOp.from_list([("IX", 0.3), ("ZZ", 0.5)]), [0, 1]),
            (SparsePauliOp.from_list([("ZIZ", 0.5), ("XII", 0.4)]), [0, 1, 2]),
            (SparsePauliOp.from_list([("YYY", 1.0)]), [0, 1, 2]),
            (
                SparsePauliOp.from_list([("ZIIZ", 0.5), ("IXIY", 0.3), ("YZIZ", -0.2)]),
                [0, 1, 2, 3],
            ),
        ],
        ids=[
            "1q_Z",
            "1q_X",
            "1q_Y",
            "2q_ZZ",
            "2q_mixed_XYZ_commuting",
            "2q_non_commuting_X_and_ZZ",
            "3q_with_identity_gap",
            "3q_all_Y",
            "4q_mixed_full",
        ],
    )
    def test_numeric_matches_symbolic(self, default_test_simulator, spo, qubits):
        """Numeric path (Rust accelerator) and symbolic path (RZZ / CX-RZ-CX) must
        produce unitarily equivalent circuits on the same SPO + numeric time."""
        assert len(qubits) <= self._MAX_PARITY_QUBITS, (
            f"Parity test cases must stay ≤{self._MAX_PARITY_QUBITS} qubits "
            f"so ``unitary`` doesn't run an oversized number of statevector "
            f"simulations. Got {len(qubits)} qubits."
        )
        n = len(qubits)
        time = 0.37
        qc_numeric = _build_numeric(spo, time, qubits, n_qubits=n)
        qc_symbolic = _build_symbolic(spo, time, qubits, n_qubits=n)
        assert same_unitary(default_test_simulator, qc_numeric, qc_symbolic, atol=1e-10)

    def test_parity_with_non_contiguous_qubits(self, default_test_simulator):
        spo = SparsePauliOp.from_list([("ZZ", 0.5), ("XI", 0.3)])
        qc_numeric = _build_numeric(spo, 0.4, [1, 3], n_qubits=5)
        qc_symbolic = _build_symbolic(spo, 0.4, [1, 3], n_qubits=5)
        # 5-qubit dense matrix is 32×32 — still well within budget.
        assert same_unitary(default_test_simulator, qc_numeric, qc_symbolic, atol=1e-10)


class TestSpoToQiskitBasisGatesSymbolicEdgeCases:
    """Edge cases specific to the symbolic-angle path."""

    def test_empty_spo_is_noop(self):
        qc = _build_symbolic(generate_empty_spo(2), Parameter("t"), [0, 1], n_qubits=2)
        assert len(qc.data) == 0

    def test_identity_only_row_is_skipped(self, default_test_simulator):
        spo_with_identity = SparsePauliOp.from_list([("II", 1.0), ("ZZ", 0.5)])
        spo_without = SparsePauliOp.from_list([("ZZ", 0.5)])
        t = Parameter("t")
        qc_with = _build_symbolic(spo_with_identity, t, [0, 1], n_qubits=2)
        qc_without = _build_symbolic(spo_without, t, [0, 1], n_qubits=2)
        # Bind ``t`` to a concrete value, then compare.
        bound_with = qc_with.assign_parameters({t: 0.3})
        bound_without = qc_without.assign_parameters({t: 0.3})
        assert same_unitary(
            default_test_simulator, bound_with, bound_without, atol=1e-10
        )

    @pytest.mark.parametrize(
        "label, gates",
        [
            ("ZZ", {"rzz": 1}),
            ("XY", {"h": 2, "rx": 2, "rzz": 1}),
            ("ZZZ", {"cx": 4, "rz": 1}),
        ],
    )
    def test_two_body_terms_emit_one_rzz(self, label, gates):
        qc = _build_symbolic(
            SparsePauliOp(label), Parameter("t"), range(len(label)), n_qubits=len(label)
        )
        assert dict(qc.count_ops()) == gates

    def test_parameter_expression_threads_through_gates(self):
        spo = SparsePauliOp("Z")
        t = Parameter("t")
        qc = _build_symbolic(spo, 2 * t + 1, [0], n_qubits=1)
        # The single emitted RZ should carry a ParameterExpression involving ``t``.
        rz_instrs = [instr for instr in qc.data if instr.operation.name == "rz"]
        assert len(rz_instrs) == 1
        params = rz_instrs[0].operation.params
        assert any(hasattr(p, "parameters") and t in p.parameters for p in params)


def test_to_spo_from_pennylane(qp, simple_spo):
    """A PennyLane Hamiltonian converts to the equivalent native operator."""
    observable = (1.0 * qp.Z(0) + 2.0 * qp.Z(1) + 3.0 * (qp.Z(0) @ qp.Z(1))).simplify()
    assert to_spo(observable).simplify() == simple_spo.simplify()


def test_to_spo_accepts_any_mapping_with_numpy_coefficients():
    terms = MappingProxyType({"XI": np.float32(1.0), "IZ": np.complex64(0.5 + 0j)})

    assert (
        to_spo(terms).simplify()
        == SparsePauliOp.from_list([("IX", 1.0), ("ZI", 0.5)]).simplify()
    )


def test_to_spo_rejects_a_complex64_coefficient_with_an_imaginary_part():
    with pytest.raises(
        ValueError,
        match=exact_match("to_spo: coefficient for 'Z' must be real, got (1+2j)."),
    ):
        to_spo({"Z": np.complex64(1 + 2j)})


@pytest.mark.parametrize("scale", [1.0, 1e3, 1e6])
def test_to_spo_accepts_the_round_off_of_a_hermitian_product_at_any_scale(scale):
    hamiltonian = SparsePauliOp(["XI", "YZ", "ZX"], scale * np.array([0.7, -1.3, 0.4]))

    assert to_spo(hamiltonian @ hamiltonian) is not None
    assert to_spo((hamiltonian @ hamiltonian).simplify()) is not None


@pytest.mark.parametrize(
    "terms, accepted",
    [
        pytest.param({"Z": 1e3 + 1e-9j}, True, id="negligible-next-to-the-scale"),
        pytest.param({"Z": 1.0 + 1e-6j}, False, id="relative-1e-6"),
        pytest.param({"Z": 1.0, "X": 1e-12j}, True, id="tiny-term-beside-a-large-one"),
        pytest.param({"Z": 1e-30 + 1e-31j}, False, id="same-ratio-at-a-tiny-scale"),
    ],
)
def test_to_spo_dict_imaginary_tolerance_is_relative_to_the_largest_coefficient(
    terms, accepted
):
    if accepted:
        assert to_spo(terms) is not None
    else:
        with pytest.raises(ValueError, match="must be real"):
            to_spo(terms)


def test_to_spo_does_not_treat_a_foreign_qubit_operator_as_openfermion(monkeypatch):
    monkeypatch.delitem(sys.modules, "openfermion", raising=False)
    operator = QubitOperator()
    with pytest.raises(ValueError, match=_no_pauli_representation(operator)):
        to_spo(operator)


def test_spo_wires_pennylane_input_uses_operator_wires(qp):
    """A PennyLane operator's labels define its wire register."""
    assert _spo_wires(qp.PauliZ(2) @ qp.PauliX(5)) == (2, 5)


class TestPennyLaneObservableToSparsePauliOp:
    """Conversion of PennyLane observables into Qiskit SparsePauliOps."""

    @pytest.mark.parametrize(
        "wires, make_op, expected",
        [
            pytest.param(
                [0, 1, 2], lambda qp: qp.PauliZ(1), [("IZI", 1.0)], id="single_pauli"
            ),
            pytest.param(
                [0, 1],
                lambda qp: qp.PauliZ(0) @ qp.PauliX(1),
                [("XZ", 1.0)],
                id="tensor_product",
            ),
            pytest.param(
                [0, 1], lambda qp: qp.Identity(0), [("II", 1.0)], id="identity"
            ),
            pytest.param(
                ["a", "b", "c"],
                lambda qp: qp.PauliZ("b"),
                [("IZI", 1.0)],
                id="non_sequential_wire_labels",
            ),
        ],
    )
    def test_single_term(self, qp, wires, make_op, expected):
        actual = _observable_to_sparse_pauli_op(make_op(qp), qp.wires.Wires(wires))
        assert actual == SparsePauliOp.from_list(expected)

    def test_hamiltonian_sum_of_terms(self, qp):
        wires = qp.wires.Wires([0, 1])
        observable = qp.Hamiltonian([0.5, -0.3], [qp.PauliZ(0), qp.PauliX(1)])
        actual = _observable_to_sparse_pauli_op(observable, wires)
        expected = SparsePauliOp.from_list([("IZ", 0.5), ("XI", -0.3)])
        assert actual.simplify() == expected.simplify()

    def test_sum_of_single_qubit_terms(self, qp):
        wires = qp.wires.Wires([0, 1, 2])
        observable = qp.sum(qp.PauliZ(0), qp.PauliZ(1), qp.PauliZ(2))
        actual = _observable_to_sparse_pauli_op(observable, wires).simplify()
        expected = SparsePauliOp.from_list(
            [("IIZ", 1.0), ("IZI", 1.0), ("ZII", 1.0)]
        ).simplify()
        assert actual == expected

    def test_non_pauli_observable_raises(self, qp):
        wires = qp.wires.Wires([0])
        observable = qp.Hermitian(np.array([[1.0, 0.0], [0.0, -1.0]]), wires=0)
        with pytest.raises(ValueError, match=_no_pauli_representation(observable)):
            _observable_to_sparse_pauli_op(observable, wires)

    def test_complex_coefficient_warns_and_keeps_real_part(self, qp):
        wires = qp.wires.Wires([0])
        with pytest.warns(
            UserWarning,
            match=exact_match(
                "Observable coefficient (1+0.5j) has non-negligible imaginary part "
                "(5.00e-01); dropping it. This may indicate a non-Hermitian observable."
            ),
        ):
            actual = _observable_to_sparse_pauli_op(qp.s_prod(1 + 0.5j, qp.Z(0)), wires)
        assert actual == SparsePauliOp.from_list([("Z", 1.0)])

    def test_to_spo_threads_wires_kwarg(self, qp):
        wires = qp.wires.Wires([0, 1, 2])
        observable = qp.PauliZ(1)
        assert to_spo(observable, wires=wires) == _observable_to_sparse_pauli_op(
            observable, wires
        )
