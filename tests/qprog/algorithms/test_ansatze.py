# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import warnings

import numpy as np
import pytest
from qiskit.circuit import ParameterVector, QuantumCircuit
from qiskit.circuit.library import (
    CRXGate,
    CXGate,
    CZGate,
    HGate,
    RXGate,
    RXXGate,
    RYGate,
    RZGate,
    RZZGate,
    SwapGate,
    UGate,
)
from qiskit.quantum_info import Operator, SparsePauliOp
from scipy.linalg import expm
from scipy.stats import unitary_group

from divi.circuits._core import _QISKIT_TO_QASM2
from divi.hamiltonians._openfermion import _spo_from_integrals
from divi.qprog.algorithms import (
    VQE,
    AmplitudeSeededAnsatz,
    AmplitudeSeedError,
    BrickworkAnsatz,
    ElectronCounts,
    GenericLayerAnsatz,
    HartreeFockAnsatz,
    LUCJAnsatz,
    QAOAAnsatz,
    QCCAnsatz,
    ReferenceStateAnsatz,
    UCCSDAnsatz,
    UpCCDAnsatz,
)
from divi.qprog.algorithms._ansatze import (
    _emit_double_excitation,
    _emit_givens_rotation,
    _emit_pauli_rotation,
    _emit_rotation_block,
    _emit_single_excitation,
    _enumerate_excitations,
    _layered,
    _resolve_spin_counts,
    _rotation_schedule,
    decompose_orbital_rotation,
    lucj_jastrow_pairs,
    n_rotation_params,
    uccsd_excitations,
)
from divi.qprog.optimizers import ScipyMethod, ScipyOptimizer
from divi.qprog.problems import HamiltonianProblem, MolecularProblem
from tests._helpers import exact_match, run_mean_field, unitary
from tests.qprog.algorithms._helpers import (
    compute_rotation_matrix,
    gate_names,
    gate_qubits,
    needs_ffsim,
    needs_pyscf,
    needs_qiskit_nature,
    one_pair_amplitudes,
)

_needs_openfermion = pytest.mark.skipif(
    importlib.util.find_spec("openfermion") is None,
    reason="requires the 'chem' extra",
)


def _build_circuit(
    ansatz, params, n_qubits, n_layers, reference=None
) -> QuantumCircuit:
    return ansatz.build(params, n_qubits, n_layers, reference)


def _instructions(qc: QuantumCircuit) -> list[tuple]:
    """``(name, qubits, params)`` for every instruction, in circuit order."""
    return [
        (instr.operation.name, tuple(wires), tuple(instr.operation.params))
        for instr, wires in zip(qc.data, gate_qubits(qc))
    ]


def _missing_electrons_message(ansatz_name: str) -> str:
    return (
        f"{ansatz_name} requires n_electrons: it builds excitations from a "
        "reference state, which needs the electron count. Set n_electrons "
        "on the program's HamiltonianProblem (MolecularProblem supplies it "
        "automatically)."
    )


def _closed_shell_message(
    n_electrons, n_alpha, n_beta, ansatz="HartreeFockAnsatz"
) -> str:
    return exact_match(
        f"{ansatz} prepares a closed-shell reference, so it cannot "
        f"honour n_electrons={n_electrons}, n_alpha={n_alpha}, n_beta={n_beta}. "
        "Use UCCSDAnsatz or LUCJAnsatz for a spin-polarised reference."
    )


def _occupied_from_label(label: str) -> set[int]:
    """Qubit indices set in a measured bitstring (qubit 0 leftmost, as divi
    reports them)."""
    return {i for i, bit in enumerate(label) if bit == "1"}


def _interleaved(blocked: int, n_spatial: int) -> int:
    """Interleaved qubit for a blocked spin-orbital index."""
    spin, spatial = divmod(blocked, n_spatial)
    return 2 * spatial + spin


def _sign_network(n_orb: int) -> QuantumCircuit:
    """A ``CZ`` from the beta qubit of each orbital to the alpha qubit of every
    later orbital."""
    network = QuantumCircuit(2 * n_orb)
    for p in range(n_orb):
        for q in range(p):
            network.cz(2 * q + 1, 2 * p)
    return network


def _with_jordan_wigner_strings(circuit: QuantumCircuit) -> QuantumCircuit:
    """``circuit`` with each hop wrapped in the ``CZ`` pair on its intervening qubit."""
    wrapped = circuit.copy_empty_like()
    for instruction in circuit.data:
        hop = instruction.operation.name == "xx_plus_yy"
        if hop:
            lower, upper = (circuit.find_bit(q).index for q in instruction.qubits)
            wrapped.cz(lower + 1, upper)
        wrapped.append(instruction)
        if hop:
            wrapped.cz(lower + 1, upper)
    return wrapped


# --- Test GenericLayerAnsatz ---
class TestGenericLayerAnsatz:
    """Tests for the GenericLayerAnsatz class."""

    @pytest.mark.parametrize(
        "gate_sequence, entangler, layout",
        [
            ([RXGate], CXGate, "linear"),
            ([RYGate, RZGate], CZGate, "circular"),
            ([UGate], None, "all-to-all"),
            ([RXGate], CXGate, [(0, 2), (1, 3)]),
        ],
    )
    @pytest.mark.filterwarnings("ignore::UserWarning")
    def test_initialization_valid(self, gate_sequence, entangler, layout):
        try:
            GenericLayerAnsatz(
                gate_sequence=gate_sequence,
                entangler=entangler,
                entangling_layout=layout,
            )
        except (ValueError, TypeError):
            pytest.fail("GenericLayerAnsatz initialization failed with valid inputs.")

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            (
                {"gate_sequence": [RXGate, "rx"]},
                "gate_sequence entries must be a Qiskit Gate subclass "
                "(e.g. RYGate, RZGate), got 'rx'.",
            ),
            (
                {"gate_sequence": [RXGate], "entangler": "cx"},
                "entangler must be a Qiskit Gate subclass (e.g. CXGate, CZGate), "
                "got 'cx'.",
            ),
            (
                {"gate_sequence": [RXGate(0.0)]},
                "gate_sequence entries must be a Qiskit Gate subclass "
                f"(e.g. RYGate, RZGate), got {RXGate(0.0)!r}.",
            ),
        ],
        ids=["gate-sequence", "entangler", "gate-instance"],
    )
    def test_initialization_rejects_non_gate_class(self, kwargs, message):
        with pytest.raises(TypeError, match=exact_match(message)):
            GenericLayerAnsatz(**kwargs)

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            (
                {"gate_sequence": [CXGate]},
                "gate_sequence entries must be a 1-qubit gate; CXGate acts on 2 qubits.",
            ),
            (
                {"gate_sequence": [RXGate], "entangler": RYGate},
                "entangler must be a 2-qubit gate; RYGate acts on 1 qubits.",
            ),
            (
                {"gate_sequence": [RXGate], "entangler": CRXGate},
                "entangler must take 0 parameters; CRXGate takes 1.",
            ),
        ],
        ids=["multi-qubit-gate", "single-qubit-entangler", "parameterised-entangler"],
    )
    def test_initialization_rejects_gate_of_wrong_shape(self, kwargs, message):
        with pytest.raises(ValueError, match=exact_match(message)):
            GenericLayerAnsatz(**kwargs)

    def test_unknown_layout_name_lists_every_layout(self):
        message = (
            "Unknown entangling_layout: 'invalid_layout'. Must be 'linear', "
            "'brick', 'circular', 'all-to-all', or a Sequence of (int, int) tuples."
        )
        with pytest.raises(ValueError, match=exact_match(message)):
            GenericLayerAnsatz(
                gate_sequence=[RXGate],
                entangler=CXGate,
                entangling_layout="invalid_layout",
            )

    @pytest.mark.parametrize(
        "layout",
        [
            [(0.5, 1)],
            [(0, "1")],
            [(0, 1, 2)],
            [[0, 1]],
            [(True, 1)],
            [(np.bool_(True), 1)],
            np.array([0, 1, 2]),
            np.zeros((2, 3), dtype=int),
            np.array([[True, False]]),
        ],
        ids=[
            "float",
            "string",
            "triple",
            "list-pair",
            "bool",
            "numpy-bool",
            "flat-array",
            "triple-array",
            "bool-array",
        ],
    )
    def test_initialization_rejects_malformed_custom_layout(self, layout):
        message = (
            "entangling_layout must be 'linear', 'brick', 'circular', "
            "'all-to-all', or a Sequence of tuples of integers."
        )
        with pytest.raises(ValueError, match=exact_match(message)):
            GenericLayerAnsatz(
                gate_sequence=[RXGate], entangler=CXGate, entangling_layout=layout
            )

    @pytest.mark.parametrize(
        "layout",
        [
            [(np.int64(0), np.int64(1)), (np.int32(1), 2)],
            np.array([[0, 1], [1, 2]]),
            np.array([[0, 1], [1, 2]], dtype=np.uint8),
        ],
        ids=["numpy-scalars", "int-array", "uint8-array"],
    )
    def test_custom_layout_accepts_numpy_integers_as_plain_pairs(self, layout):
        ansatz = GenericLayerAnsatz(
            gate_sequence=[RXGate], entangler=CXGate, entangling_layout=layout
        )

        pairs = list(ansatz._layout_fn(3))

        assert pairs == [(0, 1), (1, 2)]
        assert {type(qubit) for pair in pairs for qubit in pair} == {int}

    def test_initialization_warns_on_layout_without_entangler(self):
        message = "`entangling_layout` provided but `entangler` is None."
        with pytest.warns(UserWarning, match=exact_match(message)):
            GenericLayerAnsatz(
                gate_sequence=[RXGate], entangler=None, entangling_layout="linear"
            )

    @pytest.mark.parametrize(
        "entangler, layout", [(CXGate, "linear"), (CXGate, None), (None, None)]
    )
    def test_initialization_without_orphan_layout_does_not_warn(
        self, entangler, layout
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            GenericLayerAnsatz(
                gate_sequence=[RXGate], entangler=entangler, entangling_layout=layout
            )

    @pytest.mark.parametrize(
        "gate_sequence, n_qubits, expected_params",
        [
            ([RXGate], 4, 4),
            ([RXGate, RZGate], 4, 8),
            ([UGate], 3, 9),
            ([RYGate, UGate], 2, 8),  # 1 + 3 params per qubit
        ],
    )
    def test_n_params_per_layer(self, gate_sequence, n_qubits, expected_params):
        ansatz = GenericLayerAnsatz(gate_sequence=gate_sequence)
        assert ansatz.n_params_per_layer(n_qubits) == expected_params

    def test_build_no_entangler(self):
        n_qubits, n_layers = 2, 2
        ansatz = GenericLayerAnsatz(gate_sequence=[RXGate, RYGate], entangler=None)
        n_params = n_layers * ansatz.n_params_per_layer(n_qubits)
        params = ParameterVector("p", n_params)

        qc = _build_circuit(ansatz, list(params), n_qubits, n_layers)

        names = gate_names(qc)
        # 2 qubits * 2 layers * 2 gates = 8 gates
        assert len(names) == 8
        assert all(name in ("rx", "ry") for name in names)
        # First two gates are on qubit 0 then qubit 1 with the first two params.
        assert qc.data[0].operation.params[0] == params[0]
        assert qc.data[2].operation.params[0] == params[2]

    def test_build_with_entangler(self):
        n_qubits, n_layers = 3, 1
        ansatz = GenericLayerAnsatz(
            gate_sequence=[RXGate], entangler=CXGate, entangling_layout="linear"
        )
        n_params = n_layers * ansatz.n_params_per_layer(n_qubits)
        params = ParameterVector("p", n_params)

        qc = _build_circuit(ansatz, list(params), n_qubits, n_layers)

        # 3 RX + 2 CNOTs for linear layout on 3 qubits
        assert gate_names(qc) == ["rx", "rx", "rx", "cx", "cx"]
        assert gate_qubits(qc)[3:] == [[0, 1], [1, 2]]

    def test_build_with_swap_entangler(self):
        """Non-CX/CZ 2-qubit entanglers work — SwapGate isn't in any whitelist."""
        n_qubits, n_layers = 3, 1
        ansatz = GenericLayerAnsatz(
            gate_sequence=[RXGate], entangler=SwapGate, entangling_layout="linear"
        )
        n_params = n_layers * ansatz.n_params_per_layer(n_qubits)
        qc = _build_circuit(
            ansatz, list(ParameterVector("p", n_params)), n_qubits, n_layers
        )
        assert gate_names(qc) == ["rx", "rx", "rx", "swap", "swap"]

    @pytest.mark.parametrize(
        "layout, n_qubits, expected_pairs",
        [
            ("linear", 3, [[0, 1], [1, 2]]),
            ("brick", 4, [[0, 1], [2, 3], [1, 2]]),
            ("circular", 2, [[0, 1]]),
            ("circular", 3, [[0, 1], [1, 2], [2, 0]]),
            ("circular", 4, [[0, 1], [1, 2], [2, 3], [3, 0]]),
            ("all-to-all", 3, [[0, 1], [0, 2], [1, 2]]),
            ([(0, 2), (1, 3)], 4, [[0, 2], [1, 3]]),
        ],
    )
    def test_build_places_entanglers_by_layout(self, layout, n_qubits, expected_pairs):
        ansatz = GenericLayerAnsatz(
            gate_sequence=[RXGate], entangler=CXGate, entangling_layout=layout
        )
        qc = _build_circuit(ansatz, list(ParameterVector("p", n_qubits)), n_qubits, 1)
        assert gate_qubits(qc)[n_qubits:] == expected_pairs

    def test_build_feeds_each_gate_its_own_parameter_slice(self):
        params = ParameterVector("p", 5)
        ansatz = GenericLayerAnsatz(gate_sequence=[RXGate, UGate, RZGate])
        qc = _build_circuit(ansatz, list(params), 1, 1)
        assert [list(instr.operation.params) for instr in qc.data] == [
            [params[0]],
            list(params[1:4]),
            [params[4]],
        ]


# --- Test BrickworkAnsatz ---
class TestBrickworkAnsatz:
    """Tests for the BrickworkAnsatz class."""

    def test_builds_x_y_z_rotations_each_followed_by_a_brick(self):
        """Five qubits: RX, bricks (0,1)(2,3); RY, bricks (1,2)(3,4); RZ,
        bricks (0,1)(2,3), every gate on its own angle in that order."""
        params = ParameterVector("p", 21)
        qc = _build_circuit(BrickworkAnsatz(), list(params), 5, 1)

        expected = []
        angles = iter(params)
        for rotation, pairs in (
            ("rx", [(0, 1), (2, 3)]),
            ("ry", [(1, 2), (3, 4)]),
            ("rz", [(0, 1), (2, 3)]),
        ):
            expected += [(rotation, (q,), (next(angles),)) for q in range(5)]
            expected += [("rxx", pair, (next(angles),)) for pair in pairs]
        assert _instructions(qc) == expected

    @pytest.mark.parametrize(
        "n_qubits, n_params", [(1, 3), (2, 8), (3, 12), (4, 17), (5, 21)]
    )
    def test_counts_three_rotations_per_qubit_and_one_angle_per_brick(
        self, n_qubits, n_params
    ):
        assert BrickworkAnsatz().n_params_per_layer(n_qubits) == n_params

    def test_repeats_the_block_per_layer_with_fresh_angles(self):
        params = ParameterVector("p", 2 * 8)
        qc = _build_circuit(BrickworkAnsatz(RZZGate), list(params), 2, 2)

        assert gate_names(qc) == ["rx", "rx", "rzz", "ry", "ry", "rz", "rz", "rzz"] * 2
        assert [instr.operation.params[0] for instr in qc.data] == list(params)

    def test_rejects_an_entangler_outside_the_pauli_rotations(self):
        message = (
            "entangler must be one of RXXGate, RYYGate, RZZGate, RZXGate, "
            f"got {CXGate!r}."
        )
        with pytest.raises(TypeError, match=exact_match(message)):
            BrickworkAnsatz(CXGate)


@pytest.mark.parametrize(
    "ansatz, n_qubits",
    [
        (GenericLayerAnsatz(gate_sequence=[HGate]), 2),
        (QAOAAnsatz(), 0),
        (QCCAnsatz(entanglers=[]), 2),
        (LUCJAnsatz(opposite_spin_pairs=[]), 2),
    ],
    ids=["generic-layer", "qaoa", "qcc", "lucj"],
)
def test_parameter_free_ansatz_is_rejected_by_name(ansatz, n_qubits):
    message = (
        f"{ansatz.name} must define at least one trainable parameter. "
        "Parameter-free circuits are not supported."
    )
    with pytest.raises(ValueError, match=exact_match(message)):
        ansatz.n_params_per_layer(n_qubits)


# --- Test QAOAAnsatz ---
class TestQAOAAnsatz:
    """Tests for the QAOAAnsatz class."""

    @pytest.mark.parametrize(
        "n_qubits, expected",
        [(1, 1), (2, 3), (3, 6), (4, 8)],
    )
    def test_n_params_per_layer(self, n_qubits, expected):
        """Per-layer param count: 1 / 3 / 2n for n=1 / 2 / >=3."""
        assert QAOAAnsatz().n_params_per_layer(n_qubits=n_qubits) == expected

    def test_build_n_qubits_one(self):
        """n=1 special case: only local-field rotations between Hadamards."""
        ansatz = QAOAAnsatz()
        n_qubits, n_layers = 1, 2
        params = ParameterVector("p", n_layers * ansatz.n_params_per_layer(n_qubits))
        qc = _build_circuit(ansatz, list(params), n_qubits, n_layers)
        names = gate_names(qc)
        assert names.count("h") == n_layers + 1
        assert names.count("ry") == n_layers
        # No two-qubit interaction emitted for the single-qubit case.
        assert "cx" not in names

    @pytest.mark.parametrize("n_layers", [1, 2])
    @pytest.mark.parametrize("n_qubits", [2, 4])
    def test_build_places_each_weight_on_its_gate(self, n_qubits, n_layers):
        """Each layer opens with Hadamards, then its ZZ weights, one per coupled
        pair (a single pair below three qubits, a closed ring from three), then
        one local field per qubit; Hadamards close the circuit."""
        per_layer = QAOAAnsatz().n_params_per_layer(n_qubits)
        params = ParameterVector("p", n_layers * per_layer)
        ring = (
            [(0, 1)]
            if n_qubits == 2
            else [(q, (q + 1) % n_qubits) for q in range(n_qubits)]
        )
        reference = QuantumCircuit(n_qubits)
        for layer in range(n_layers):
            weights = params[layer * per_layer : (layer + 1) * per_layer]
            reference.h(range(n_qubits))
            for weight, (control, target) in zip(weights, ring):
                reference.cx(control, target)
                reference.rz(weight, target)
                reference.cx(control, target)
            for q in range(n_qubits):
                reference.ry(weights[len(ring) + q], q)
        reference.h(range(n_qubits))

        qc = _build_circuit(QAOAAnsatz(), list(params), n_qubits, n_layers)
        assert _instructions(qc) == _instructions(reference)

    def test_custom_local_field(self):
        """``local_field=RXGate`` swaps RY for RX in the field layer."""
        ansatz = QAOAAnsatz(local_field=RXGate)
        n_qubits, n_layers = 3, 1
        params = ParameterVector("p", n_layers * ansatz.n_params_per_layer(n_qubits))
        qc = _build_circuit(ansatz, list(params), n_qubits, n_layers)
        names = gate_names(qc)
        assert names.count("rx") == n_qubits
        assert "ry" not in names

    def test_invalid_local_field(self):
        with pytest.raises(ValueError, match="local_field must be"):
            QAOAAnsatz(local_field=HGate)


class _SeededWithoutHook(AmplitudeSeededAnsatz):
    def n_params_per_layer(self, n_qubits, reference=None):
        return 1

    def build(self, params, n_qubits, n_layers, reference=None):
        return QuantumCircuit(n_qubits)


_REFERENCE_STATE_ANSATZE = [
    pytest.param(HartreeFockAnsatz(), True, id="hartree-fock"),
    pytest.param(UCCSDAnsatz(), True, id="uccsd", marks=needs_qiskit_nature),
    pytest.param(UpCCDAnsatz(), True, id="upccd"),
    pytest.param(LUCJAnsatz(), False, id="lucj"),
    pytest.param(QCCAnsatz(), True, id="qcc"),
]


class TestReferenceStateAnsatz:
    """Ansätze that prepare their own reference state, and those of them that
    can start optimising there."""

    @pytest.mark.parametrize(
        "ansatz",
        [
            GenericLayerAnsatz([RYGate, RZGate]),
            BrickworkAnsatz(),
            QAOAAnsatz(),
        ],
        ids=["generic", "brickwork", "qaoa"],
    )
    def test_ansatze_without_a_reference_are_not_reference_state_ansatze(self, ansatz):
        assert not isinstance(ansatz, ReferenceStateAnsatz)

    @pytest.mark.parametrize("ansatz, starts_at_reference", _REFERENCE_STATE_ANSATZE)
    def test_zero_parameters_prepare_the_reference_state(
        self, default_test_simulator, ansatz, starts_at_reference
    ):
        n_qubits, reference = 8, ElectronCounts(4)
        n_params = ansatz.n_params_per_layer(n_qubits, reference)

        state = default_test_simulator.statevector(
            ansatz.build(np.zeros(n_params), n_qubits, 1, reference)
        )

        assert abs(state[0b00001111]) ** 2 == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize(
        "ansatz",
        [
            pytest.param(UCCSDAnsatz(), id="uccsd", marks=needs_qiskit_nature),
            pytest.param(LUCJAnsatz(), id="lucj"),
            pytest.param(QCCAnsatz(), id="qcc"),
        ],
    )
    def test_zero_parameters_prepare_a_spin_imbalanced_reference_state(
        self, default_test_simulator, ansatz
    ):
        """Alpha electrons sit on even qubits and beta on odd: one alpha and two
        beta electrons fill qubits 0, 1 and 3."""
        n_qubits, reference = 6, ElectronCounts(3, 1, 2)
        n_params = ansatz.n_params_per_layer(n_qubits, reference)

        state = default_test_simulator.statevector(
            ansatz.build(np.zeros(n_params), n_qubits, 1, reference)
        )

        assert abs(state[0b001011]) ** 2 == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize("ansatz, starts_at_reference", _REFERENCE_STATE_ANSATZE)
    def test_missing_electron_count_is_named(self, ansatz, starts_at_reference):
        message = exact_match(_missing_electrons_message(ansatz.name))

        with pytest.raises(ValueError, match=message):
            ansatz.build(np.zeros(13), 4, 1)

    @pytest.mark.parametrize(
        "ansatz",
        [
            pytest.param(UCCSDAnsatz(), id="uccsd", marks=needs_qiskit_nature),
            pytest.param(HartreeFockAnsatz(), id="hartree-fock"),
            pytest.param(UpCCDAnsatz(), id="upccd"),
            pytest.param(QCCAnsatz(), id="qcc"),
        ],
    )
    def test_parameter_count_needs_the_electron_count(self, ansatz):
        with pytest.raises(
            ValueError, match=exact_match(_missing_electrons_message(ansatz.name))
        ):
            ansatz.n_params_per_layer(n_qubits=4)

    @pytest.mark.parametrize("ansatz, starts_at_reference", _REFERENCE_STATE_ANSATZE)
    def test_only_ansatze_that_move_off_the_reference_start_there(
        self, default_test_simulator, default_optimizer, ansatz, starts_at_reference
    ):
        """An ansatz whose energy gradient vanishes at the reference state would
        never leave it, so only the others start there."""
        vqe = VQE(
            MolecularProblem.from_casci(
                run_mean_field("H 0 0 0; H 0 0 0.9; H 0 0 1.8; H 0 0 2.7"), 4, 4
            ),
            ansatz=ansatz,
            backend=default_test_simulator,
            optimizer=default_optimizer,
        )

        (gradient,) = vqe._evaluate_gradients(np.zeros(vqe.n_params))

        assert ansatz.starts_at_reference_state is starts_at_reference
        assert bool(np.linalg.norm(gradient) > 1e-3) is starts_at_reference


#: Ansatzes that seed only their first layer; UCCSD's seed needs PySCF.
_LAYER_SEEDED_ANSATZES = [
    pytest.param(UCCSDAnsatz(), id="uccsd", marks=needs_pyscf),
    pytest.param(UpCCDAnsatz(), id="upccd"),
]


class TestAmplitudeSeededAnsatz:
    """The capability of mapping coupled-cluster amplitudes onto parameters."""

    @pytest.mark.parametrize(
        "ansatz, seeded",
        [
            pytest.param(UCCSDAnsatz(), True, id="uccsd"),
            pytest.param(LUCJAnsatz(), True, id="lucj"),
            pytest.param(UpCCDAnsatz(), True, id="upccd"),
            pytest.param(HartreeFockAnsatz(), False, id="hartree-fock"),
            pytest.param(QCCAnsatz(), False, id="qcc"),
            pytest.param(QAOAAnsatz(), False, id="qaoa"),
        ],
    )
    def test_only_amplitude_aware_ansatzes_have_the_capability(self, ansatz, seeded):
        assert isinstance(ansatz, AmplitudeSeededAnsatz) is seeded

    def test_a_subclass_without_the_hook_cannot_be_instantiated(self):
        with pytest.raises(TypeError, match="params_from_amplitudes"):
            _SeededWithoutHook()

    def test_a_seed_failure_is_a_value_error(self):
        assert issubclass(AmplitudeSeedError, ValueError)

    @pytest.mark.parametrize("ansatz", _LAYER_SEEDED_ANSATZES)
    def test_first_layer_seeds_and_later_layers_stay_at_zero(self, ansatz):
        reference = ElectronCounts(2, 1, 1)
        first = ansatz.params_from_amplitudes(*one_pair_amplitudes(0.3), 4, reference)

        seed = ansatz.params_from_amplitudes(
            *one_pair_amplitudes(0.3), 4, reference, n_layers=3
        )

        np.testing.assert_array_equal(seed[: first.size], first)
        assert first.any()
        assert seed.size == 3 * first.size
        assert not seed[first.size :].any()

    @pytest.mark.parametrize("ansatz", _LAYER_SEEDED_ANSATZES)
    def test_zero_layers_are_rejected(self, ansatz):
        with pytest.raises(
            ValueError, match=exact_match("n_layers must be at least 1; got 0.")
        ):
            ansatz.params_from_amplitudes(
                *one_pair_amplitudes(0.3), 4, ElectronCounts(2, 1, 1), n_layers=0
            )


class TestAnsatz:
    """Behaviour shared by every ansatz."""

    @pytest.mark.parametrize(
        "ansatz, expected",
        [
            pytest.param(UCCSDAnsatz(), "UCCSDAnsatz()", id="stateless"),
            pytest.param(
                QAOAAnsatz(local_field=RXGate),
                f"QAOAAnsatz(local_field={RXGate!r})",
                id="qaoa",
            ),
            pytest.param(
                BrickworkAnsatz(),
                f"BrickworkAnsatz(entangler={RXXGate!r})",
                id="brickwork",
            ),
            pytest.param(
                GenericLayerAnsatz([RYGate], entangler=CXGate),
                f"GenericLayerAnsatz(gate_sequence=[{RYGate!r}], "
                f"entangler={CXGate!r}, entangling_layout='linear')",
                id="generic-layer",
            ),
            pytest.param(
                LUCJAnsatz(trailing_rotation=True, rotation_depth=2),
                "LUCJAnsatz(trailing_rotation=True, shared_spin_params=False, "
                "rotation_depth=2, same_spin_pairs=None, opposite_spin_pairs=None, "
                "refit=True, regularization=0.0, alpha_beta_layers=None)",
                id="lucj",
            ),
        ],
    )
    def test_repr_lists_the_constructor_options(self, ansatz, expected):
        assert repr(ansatz) == expected


# --- Test Chemistry Ansaetze ---
@pytest.mark.parametrize(
    "ansatz, call",
    [
        (UCCSDAnsatz(), lambda a: a.n_params_per_layer(4, ElectronCounts(3))),
        (UCCSDAnsatz(), lambda a: a.build([0.1] * 3, 4, 1, ElectronCounts(3))),
        (LUCJAnsatz(), lambda a: a.build([0.1] * 8, 4, 1, ElectronCounts(3))),
        (QCCAnsatz(), lambda a: a.build([0.1] * 13, 4, 1, ElectronCounts(3))),
    ],
    ids=["uccsd-n_params_per_layer", "uccsd-build", "lucj-build", "qcc-build"],
)
def test_spin_resolution_errors_name_the_ansatz(ansatz, call):
    message = (
        f"{ansatz.name} cannot split 3 electrons into equal alpha/beta counts. "
        "Pass n_alpha and n_beta explicitly for a spin-imbalanced reference."
    )
    with pytest.raises(ValueError, match=exact_match(message)):
        call(ansatz)


@needs_qiskit_nature
class TestUCCSDAnsatz:
    """Tests for the UCCSDAnsatz class."""

    def test_n_params_per_layer(self):
        assert UCCSDAnsatz().n_params_per_layer(4, ElectronCounts(2)) == 3

    def test_build_emits_qiskit_circuit(self):
        reference = ElectronCounts(2)
        n_qubits, n_layers = 4, 1
        ansatz = UCCSDAnsatz()
        n_params = n_layers * ansatz.n_params_per_layer(n_qubits, reference)
        params = ParameterVector("p", n_params)
        qc = _build_circuit(ansatz, list(params), n_qubits, n_layers, reference)
        # Should produce a non-empty Qiskit circuit on the requested qubit count.
        assert qc.num_qubits == n_qubits
        assert len(qc.data) > 0

    def test_reference_state_occupies_the_interleaved_spin_orbitals(
        self, default_test_simulator, default_optimizer
    ):
        """Alpha occupies ``2p``, beta ``2p + 1``. With zero angles the circuit
        is deterministic, so every shot lands on the reference determinant.

        A total-electron-count check would pass with the two spins transposed,
        so this asserts the occupied set.
        """
        n_qubits, n_alpha, n_beta = 8, 3, 1
        vqe = _make_uccsd_vqe(
            n_qubits,
            n_alpha + n_beta,
            default_test_simulator,
            default_optimizer,
            n_alpha=n_alpha,
            n_beta=n_beta,
        )

        vqe.sample_solution(params=np.zeros(vqe.n_params))

        probs = next(iter(vqe.best_probs.values()))
        assert len(probs) == 1
        occupied = _occupied_from_label(next(iter(probs)))
        assert occupied == {2 * p for p in range(n_alpha)} | {
            2 * p + 1 for p in range(n_beta)
        }

    @pytest.mark.parametrize("index", range(26))
    def test_each_excitation_rotates_only_the_modes_it_names(
        self, index, default_test_simulator, default_optimizer
    ):
        """One parameter at ``theta`` must put support on exactly two
        determinants: the reference, and the one reached by moving electrons
        between the *interleaved* qubits named by ``excitation_list[index]``.

        This localizes the class of error a qubit permutation introduced.
        Jordan-Wigner parity strings are built over the mapper's mode order, so
        relabeling qubits afterwards left each excitation's Z-string covering
        the wrong modes -- 25 of 26 excitations were then neither
        ``exp(-theta A)`` nor ``exp(+theta A)``. The 14 whose spurious Z factors
        happened to evaluate to +1 on the reference determinant still produced
        the right state, so only an energy assertion caught it, and it pointed
        at nothing in particular.

        Run through the backend rather than a bare ``Statevector`` so this
        exercises divi's full circuit-submission path, including the QASM2
        lowering the excitation gates require.

        Also pins the positional alignment between ``excitation_list[index]``
        and parameter ``index``, which ``UCCSDAnsatz.params_from_amplitudes``
        indexes on.
        """
        n_qubits, n_electrons, theta = 8, 4, 0.37
        excitations = uccsd_excitations(n_qubits // 2, (2, 2))
        assert len(excitations) == 26

        vqe = _make_uccsd_vqe(
            n_qubits, n_electrons, default_test_simulator, default_optimizer
        )
        params = np.zeros(vqe.n_params)
        params[index] = theta

        vqe.sample_solution(params=params)
        probs = next(iter(vqe.best_probs.values()))

        assert len(probs) == 2, "a single excitation must span two determinants"
        reference = {0, 1, 2, 3}
        occupied, unoccupied = excitations[index]
        excited = (reference - {_interleaved(i, 4) for i in occupied}) | {
            _interleaved(i, 4) for i in unoccupied
        }
        assert {frozenset(_occupied_from_label(label)) for label in probs} == {
            frozenset(reference),
            frozenset(excited),
        }

        # Shot-noise tolerance on 5000 shots; the support above is the sharp part.
        excited_label = next(
            label for label in probs if _occupied_from_label(label) == excited
        )
        assert probs[excited_label] == pytest.approx(np.sin(theta) ** 2, abs=0.02)

    def test_amplitudes_map_onto_each_excitations_own_parameter(self):
        """Singles take ``-t1`` of their spin, the spin-mixed double its ``t2``,
        in the order of :func:`uccsd_excitations`."""
        pytest.importorskip("pyscf.cc.addons")
        t1_alpha, t1_beta, t2_mixed = 0.1, 0.2, 0.3
        t1 = (np.full((1, 1), t1_alpha), np.full((1, 1), t1_beta))
        t2 = (
            np.zeros((1, 1, 1, 1)),
            np.full((1, 1, 1, 1), t2_mixed),
            np.zeros((1, 1, 1, 1)),
        )
        n_spatial = 2
        expected = [
            (
                (-t1_alpha if occupied[0] < n_spatial else -t1_beta)
                if len(occupied) == 1
                else t2_mixed
            )
            for occupied, _ in uccsd_excitations(n_spatial, (1, 1))
        ]

        seed = UCCSDAnsatz().params_from_amplitudes(
            t1, t2, 2 * n_spatial, ElectronCounts(2, 1, 1)
        )

        np.testing.assert_allclose(seed, expected)

    def test_amplitudes_of_a_spin_imbalanced_reference_fill_every_parameter(self):
        pytest.importorskip("pyscf.cc.addons")
        reference = ElectronCounts(3, 2, 1)
        n_qubits = 6
        t1 = (np.full((2, 1), 0.1), np.full((1, 2), 0.2))
        t2 = (
            np.zeros((2, 2, 1, 1)),
            np.full((2, 1, 1, 2), 0.3),
            np.zeros((1, 1, 2, 2)),
        )
        ansatz = UCCSDAnsatz()

        seed = ansatz.params_from_amplitudes(t1, t2, n_qubits, reference)

        assert seed.shape == (ansatz.n_params_per_layer(n_qubits, reference),)
        assert np.count_nonzero(seed) == seed.size

    def test_amplitudes_need_a_reference(self):
        with pytest.raises(ValueError, match="UCCSDAnsatz"):
            UCCSDAnsatz().params_from_amplitudes(
                (np.zeros((1, 1)),) * 2, (np.zeros((1,) * 4),) * 3, 4, None
            )


def _givens_matrix(theta: float, dim: int, i: int, j: int) -> np.ndarray:
    """Givens rotation on basis states ``{|i>, |j>}``, qubit 0 most significant."""
    matrix = np.eye(dim)
    matrix[i, i] = matrix[j, j] = np.cos(theta / 2)
    matrix[i, j], matrix[j, i] = -np.sin(theta / 2), np.sin(theta / 2)
    return matrix


def _single_excitation_matrix(theta: float) -> np.ndarray:
    """Givens rotation on ``{|01>, |10>}``."""
    return _givens_matrix(theta, 4, 1, 2)


def _double_excitation_matrix(theta: float) -> np.ndarray:
    """Givens rotation on ``{|0011>, |1100>}``."""
    return _givens_matrix(theta, 16, 3, 12)


def _bit_reversal(n_qubits: int) -> list[int]:
    return [int(format(i, f"0{n_qubits}b")[::-1], 2) for i in range(2**n_qubits)]


def _big_endian_operator(simulator, qc: QuantumCircuit) -> np.ndarray:
    """``unitary(simulator, qc)`` re-indexed so qubit 0 is the most significant
    bit."""
    perm = _bit_reversal(qc.num_qubits)
    return unitary(simulator, qc)[np.ix_(perm, perm)]


def _embed(
    simulator, matrix: np.ndarray, wires: tuple[int, ...], n_qubits: int
) -> np.ndarray:
    """Embed a big-endian gate matrix acting on ``wires`` into ``n_qubits``."""
    perm = _bit_reversal(len(wires))
    gate_qc = QuantumCircuit(n_qubits)
    gate_qc.unitary(matrix[np.ix_(perm, perm)], list(wires))
    return _big_endian_operator(simulator, gate_qc)


def _pauli_exponential_state(words, thetas, occupied, n_qubits) -> np.ndarray:
    """``prod_k exp(-i theta_k/2 P_k)`` applied in order to the determinant with
    ``occupied`` qubits set; words in Qiskit label order."""
    state = np.zeros(2**n_qubits, dtype=complex)
    state[sum(1 << qubit for qubit in occupied)] = 1.0
    for word, theta in zip(words, thetas):
        state = expm(-0.5j * theta * SparsePauliOp(word).to_matrix()) @ state
    return state


def test_pauli_rotation_matches_the_exponential(default_test_simulator):
    """Every letter's basis change, a gap in the support and an unsorted qubit
    order all have to give ``exp(-i theta/2 P)``."""
    qc = QuantumCircuit(4)
    qc.x([0, 1])
    _emit_pauli_rotation(qc, 0.83, {3: "Y", 0: "X", 1: "Z"})

    state = default_test_simulator.statevector(qc)

    expected = _pauli_exponential_state(["YIZX"], [0.83], (0, 1), 4)
    assert abs(np.vdot(expected, state)) ** 2 == pytest.approx(1.0, abs=1e-12)


class TestHartreeFockAnsatz:
    """Tests for the HartreeFockAnsatz class."""

    def test_n_params_per_layer(self):
        assert HartreeFockAnsatz().n_params_per_layer(4, ElectronCounts(2)) == 3

    def test_build_emits_qiskit_circuit(self):
        reference = ElectronCounts(2)
        n_qubits, n_layers = 4, 2
        ansatz = HartreeFockAnsatz()
        n_params = n_layers * ansatz.n_params_per_layer(n_qubits, reference)
        params = ParameterVector("p", n_params)
        qc = _build_circuit(ansatz, list(params), n_qubits, n_layers, reference)
        assert qc.num_qubits == n_qubits
        assert len(qc.data) > 0

    @pytest.mark.parametrize(
        "n_electrons, match",
        [
            (False, "positive integer"),
            (0, "positive integer"),
            (-1, "positive integer"),
            (1.5, "positive integer"),
            (5, "cannot exceed"),
        ],
    )
    def test_build_rejects_invalid_electron_count(self, n_electrons, match):
        """Invalid references must fail before a circuit is silently prepared."""
        with pytest.raises(ValueError, match=match):
            HartreeFockAnsatz().build(
                [0.0], n_qubits=4, n_layers=1, reference=ElectronCounts(n_electrons)
            )

    @pytest.mark.parametrize(
        "call",
        [
            lambda n_electrons=2, **spin: HartreeFockAnsatz().n_params_per_layer(
                4, ElectronCounts(n_electrons, **spin)
            ),
            lambda n_electrons=2, **spin: HartreeFockAnsatz().build(
                [0.0] * 3,
                n_qubits=4,
                n_layers=1,
                reference=ElectronCounts(n_electrons, **spin),
            ),
        ],
        ids=["n_params_per_layer", "build"],
    )
    def test_rejects_a_spin_polarised_reference(self, call):
        """Its reference is closed-shell, so an uneven split or odd total must
        not be ignored."""
        call(n_alpha=1, n_beta=1)
        with pytest.raises(ValueError, match=_closed_shell_message(2, 2, 0)):
            call(n_alpha=2, n_beta=0)
        with pytest.raises(ValueError, match=_closed_shell_message(3, None, None)):
            call(n_electrons=3)

    def test_build_rejects_a_fully_occupied_reference(self):
        """An excitation ansatz needs at least one unoccupied spin-orbital."""
        message = (
            "An excitation ansatz requires at least one virtual spin-orbital; "
            "got n_electrons == n_qubits == 4."
        )
        with pytest.raises(ValueError, match=exact_match(message)):
            HartreeFockAnsatz().build(
                [], n_qubits=4, n_layers=1, reference=ElectronCounts(4)
            )

    @pytest.mark.parametrize("n_qubits, n_layers", [(4, 1), (6, 1), (4, 2)])
    def test_build_applies_doubles_before_singles(
        self, default_test_simulator, n_qubits, n_layers
    ):
        """Parameters are ordered singles-then-doubles, but the doubles are
        applied first. The two orderings differ, so this pins the one the
        excitation amplitudes were fitted against."""
        n_electrons = 2
        singles, doubles = _enumerate_excitations(range(n_electrons), n_qubits)
        per_layer = len(singles) + len(doubles)
        params = np.linspace(0.11, 0.97, n_layers * per_layer)

        expected = np.eye(2**n_qubits)
        for layer in range(n_layers):
            layer_params = params[layer * per_layer : (layer + 1) * per_layer]
            for i, wires in enumerate(doubles):
                gate = _double_excitation_matrix(layer_params[len(singles) + i])
                expected = (
                    _embed(default_test_simulator, gate, wires, n_qubits) @ expected
                )
            for j, wires in enumerate(singles):
                gate = _single_excitation_matrix(layer_params[j])
                expected = (
                    _embed(default_test_simulator, gate, wires, n_qubits) @ expected
                )

        reference = np.zeros(2**n_qubits)
        reference[int("1" * n_electrons + "0" * (n_qubits - n_electrons), 2)] = 1.0

        qc = HartreeFockAnsatz().build(
            params, n_qubits, n_layers, ElectronCounts(n_electrons)
        )
        actual = (
            _big_endian_operator(default_test_simulator, qc) @ np.eye(2**n_qubits)[:, 0]
        )

        assert np.allclose(actual, expected @ reference)

    @pytest.mark.parametrize(
        "occupied, n_qubits, generalized, expected_singles, expected_doubles",
        [
            ((0, 1), 4, False, [(0, 2), (1, 3)], [(0, 1, 2, 3)]),
            (
                (0, 1),
                6,
                False,
                [(0, 2), (0, 4), (1, 3), (1, 5)],
                [(0, 1, 2, 3), (0, 1, 2, 5), (0, 1, 3, 4), (0, 1, 4, 5)],
            ),
            ((0, 3), 4, False, [(0, 2), (3, 1)], [(0, 3, 1, 2)]),
            (
                (0, 1),
                4,
                True,
                [(0, 2), (1, 3)],
                [(0, 1, 2, 3), (0, 3, 1, 2)],
            ),
        ],
        ids=["closed-shell-4", "closed-shell-6", "excited-reference", "generalized"],
    )
    def test_enumerate_excitations_conserves_spin(
        self, occupied, n_qubits, generalized, expected_singles, expected_doubles
    ):
        """Even qubits carry spin-up, odd spin-down; only excitations preserving
        the total spin projection are kept."""
        singles, doubles = _enumerate_excitations(occupied, n_qubits, generalized)
        assert singles == expected_singles
        assert doubles == expected_doubles

    def test_emit_single_excitation_is_a_two_qubit_givens_rotation(
        self, default_test_simulator
    ):
        theta = 0.7137
        qc = QuantumCircuit(2)
        _emit_single_excitation(qc, theta, 0, 1)
        assert np.allclose(
            _big_endian_operator(default_test_simulator, qc),
            _single_excitation_matrix(theta),
        )

    def test_emit_double_excitation_is_a_four_qubit_givens_rotation(
        self, default_test_simulator
    ):
        theta = 0.7137
        qc = QuantumCircuit(4)
        _emit_double_excitation(qc, theta, 0, 1, 2, 3)
        assert np.allclose(
            _big_endian_operator(default_test_simulator, qc),
            _double_excitation_matrix(theta),
        )

    @pytest.mark.parametrize(
        "emit, n_qubits, expected_cx",
        [
            (lambda qc, theta: _emit_single_excitation(qc, theta, 0, 1), 2, 2),
            (lambda qc, theta: _emit_double_excitation(qc, theta, 0, 1, 2, 3), 4, 13),
        ],
        ids=["single", "double"],
    )
    def test_excitation_emitters_land_in_the_lowering_basis(
        self, emit, n_qubits, expected_cx
    ):
        """An excitation emitted outside the lowering basis picks up extra
        single-qubit depth when the circuit is lowered, for no change in
        entangling cost."""
        qc = QuantumCircuit(n_qubits)
        emit(qc, 0.7137)
        names = gate_names(qc)
        assert set(names) <= set(_QISKIT_TO_QASM2)
        assert names.count("cx") == expected_cx


class TestUpCCDAnsatz:
    """Tests for the UpCCDAnsatz class."""

    @pytest.mark.parametrize(
        "n_qubits, n_electrons, expected", [(4, 2, 1), (8, 4, 4), (8, 2, 3)]
    )
    def test_one_parameter_per_occupied_virtual_orbital_pair(
        self, n_qubits, n_electrons, expected
    ):
        reference = ElectronCounts(n_electrons)
        assert UpCCDAnsatz().n_params_per_layer(n_qubits, reference) == expected

    @_needs_openfermion
    @pytest.mark.parametrize("n_layers", [1, 2])
    def test_paired_doubles_match_the_fermionic_generator(
        self, default_test_simulator, n_layers
    ):
        """Each pair, occupied orbital first, applies ``exp(-theta/2 (G - G†))``
        with ``G = a†_{aα} a†_{aβ} a_{iβ} a_{iα}``."""
        openfermion = pytest.importorskip("openfermion")
        n_qubits, reference = 8, ElectronCounts(4)
        ansatz = UpCCDAnsatz()
        params = np.random.default_rng(3).uniform(
            -1.0, 1.0, n_layers * ansatz.n_params_per_layer(n_qubits, reference)
        )
        expected = np.zeros(2**n_qubits)
        expected[int("11110000", 2)] = 1.0
        for layer in params.reshape(n_layers, -1):
            for theta, (i, a) in zip(layer, [(0, 2), (0, 3), (1, 2), (1, 3)]):
                pair = openfermion.FermionOperator(
                    ((2 * a, 1), (2 * a + 1, 1), (2 * i + 1, 0), (2 * i, 0))
                )
                generator = openfermion.get_sparse_operator(
                    pair - openfermion.hermitian_conjugated(pair), n_qubits=n_qubits
                ).toarray()
                expected = expm(-theta / 2 * generator) @ expected

        circuit = ansatz.build(params, n_qubits, n_layers, reference)
        actual = np.asarray(default_test_simulator.statevector(circuit))[
            _bit_reversal(n_qubits)
        ]

        assert abs(np.vdot(expected, actual)) ** 2 == pytest.approx(1.0, abs=1e-12)

    def test_every_orbital_stays_doubly_occupied_or_empty(self, default_test_simulator):
        n_qubits, reference = 8, ElectronCounts(4)
        ansatz = UpCCDAnsatz()
        params = np.random.default_rng(5).uniform(
            -1.0, 1.0, ansatz.n_params_per_layer(n_qubits, reference)
        )
        probabilities = (
            np.abs(
                default_test_simulator.statevector(
                    ansatz.build(params, n_qubits, 1, reference)
                )
            )
            ** 2
        )

        broken_pairs = [
            probability
            for index, probability in enumerate(probabilities)
            if any(
                (index >> 2 * orbital & 1) != (index >> 2 * orbital + 1 & 1)
                for orbital in range(n_qubits // 2)
            )
        ]
        assert sum(broken_pairs) == pytest.approx(0.0, abs=1e-12)

    def test_ccsd_seed_reproduces_fci_for_two_electrons(
        self, default_test_simulator, default_optimizer
    ):
        cc = pytest.importorskip("pyscf.cc")
        mcscf = pytest.importorskip("pyscf.mcscf")
        mean_field = run_mean_field("H 0 0 0; H 0 0 0.74")
        coupled_cluster = cc.CCSD(mean_field).run(verbose=0)
        same_spin = np.zeros_like(coupled_cluster.t2)
        vqe = VQE(
            MolecularProblem.from_casci(mean_field, 2, 2),
            ansatz=UpCCDAnsatz(),
            backend=default_test_simulator,
            optimizer=default_optimizer,
        )

        seed = vqe.ansatz.params_from_amplitudes(
            (coupled_cluster.t1, coupled_cluster.t1),
            (same_spin, coupled_cluster.t2, same_spin),
            4,
            ElectronCounts(2),
        )

        (energy,) = vqe._evaluate_cost_param_sets(seed[None]).values()
        fci = mcscf.CASCI(mean_field, 2, 2).run(verbose=0).e_tot
        assert energy == pytest.approx(fci, abs=1e-8)

    def test_rejects_a_spin_polarised_reference(self):
        with pytest.raises(
            ValueError, match=_closed_shell_message(2, 2, 0, "UpCCDAnsatz")
        ):
            UpCCDAnsatz().n_params_per_layer(4, ElectronCounts(2, 2, 0))


# --- Test QCCAnsatz ---
class TestQCCAnsatz:
    """Tests for the QCCAnsatz class."""

    def test_default_entanglers_are_the_reference_excitations(self):
        """One entangler per spin-conserving single and double, as many as the
        Hartree-Fock ansatz's excitations."""
        assert QCCAnsatz().n_params_per_layer(8, ElectronCounts(4)) == (
            HartreeFockAnsatz().n_params_per_layer(8, ElectronCounts(4))
        )

    def test_default_entanglers_follow_a_spin_imbalanced_reference(self):
        """One alpha and two beta electrons occupy qubits 0, 1 and 3: four
        singles keep the spin, and four doubles keep both spin counts."""
        assert QCCAnsatz().n_params_per_layer(6, ElectronCounts(3, 1, 2)) == 8

    def test_default_entanglers_are_odd_y_words_on_the_excited_qubits(
        self, default_test_simulator
    ):
        """Two electrons on four qubits: the singles 0->2 and 1->3 and the
        double, with Y on each excitation's last virtual qubit."""
        thetas = [0.4, -0.9, 1.3]

        state = default_test_simulator.statevector(
            QCCAnsatz().build(thetas, 4, 1, ElectronCounts(2))
        )

        expected = _pauli_exponential_state(["IYIX", "YIXI", "YXXX"], thetas, (0, 1), 4)
        assert abs(np.vdot(expected, state)) ** 2 == pytest.approx(1.0, abs=1e-12)

    def test_custom_entanglers_apply_in_order_each_layer(self, default_test_simulator):
        words = ["IXXY", "YXIX"]
        thetas = [0.31, -0.77, 1.2, 0.05]

        state = default_test_simulator.statevector(
            QCCAnsatz(words).build(thetas, 4, 2, ElectronCounts(2))
        )

        expected = _pauli_exponential_state(words * 2, thetas, (0, 1), 4)
        assert abs(np.vdot(expected, state)) ** 2 == pytest.approx(1.0, abs=1e-12)

    def test_custom_entanglers_set_the_parameter_count(self):
        assert QCCAnsatz(["IXXY", "YXIX", "XYZZ"]).n_params_per_layer(4) == 3

    @pytest.mark.parametrize(
        "word, message",
        [
            pytest.param(
                "XXYY",
                "QCCAnsatz entangler 'XXYY' has an even number of Y letters, so "
                "its energy gradient vanishes at the reference. Use a word with "
                "an odd number.",
                id="even-y",
            ),
            pytest.param(
                "XXAY",
                "QCCAnsatz entangler 'XXAY' has a letter other than I, X, Y or Z.",
                id="unknown-letter",
            ),
        ],
    )
    def test_rejects_an_invalid_entangler(self, word, message):
        with pytest.raises(ValueError, match=exact_match(message)):
            QCCAnsatz([word])

    def test_rejects_an_entangler_of_the_wrong_width(self):
        message = "QCCAnsatz entangler 'XY' has 2 letters for 4 qubits."
        with pytest.raises(ValueError, match=exact_match(message)):
            QCCAnsatz(["XY"]).n_params_per_layer(4)

    def test_reaches_fci_for_h2(self, default_test_simulator):
        mcscf = pytest.importorskip("pyscf.mcscf")
        mean_field = run_mean_field("H 0 0 0; H 0 0 0.74")
        fci_energy = mcscf.CASCI(mean_field, 2, 2).kernel()[0]
        vqe = VQE(
            MolecularProblem.from_casci(mean_field, 2, 2),
            ansatz=QCCAnsatz(),
            backend=default_test_simulator,
            optimizer=ScipyOptimizer(ScipyMethod.L_BFGS_B),
            max_iterations=50,
        )

        vqe.run(perform_final_computation=False)

        assert vqe.best_loss == pytest.approx(fci_energy, abs=1e-8)

    @pytest.mark.parametrize(
        "n_electrons, match",
        [
            (False, "positive integer"),
            (0, "positive integer"),
            (-1, "positive integer"),
            (1.5, "positive integer"),
            (5, "cannot exceed"),
            (4, "at least one virtual spin-orbital"),
        ],
    )
    def test_build_rejects_invalid_electron_count(self, n_electrons, match):
        """Invalid references must fail instead of saturating the occupation."""
        with pytest.raises(ValueError, match=match):
            QCCAnsatz().build(
                [0.0] * 3,
                n_qubits=4,
                n_layers=1,
                reference=ElectronCounts(n_electrons),
            )

    def test_build_validates_electron_count_before_parameter_shape(self):
        with pytest.raises(ValueError, match="positive integer"):
            QCCAnsatz().build(
                [0.0], n_qubits=4, n_layers=2, reference=ElectronCounts(0)
            )


def _make_uccsd_vqe(n_qubits, n_electrons, backend, optimizer, **spin_counts):
    """Build a VQE(UCCSDAnsatz()) over a dummy n_qubits-wide Hamiltonian.

    Same rationale as :func:`_make_lucj_vqe`: ``sample_solution`` measures in
    the computational basis regardless of the attached observable.
    """
    return VQE(
        HamiltonianProblem(
            {"Z" + "I" * (n_qubits - 1): 1.0}, n_electrons=n_electrons, **spin_counts
        ),
        ansatz=UCCSDAnsatz(),
        backend=backend,
        optimizer=optimizer,
    )


def _make_lucj_vqe(
    n_qubits,
    n_electrons,
    backend,
    optimizer,
    n_layers=1,
    ansatz_options=None,
    **spin_counts,
):
    """Build a VQE(LUCJAnsatz()) over a dummy n_qubits-wide Hamiltonian.

    The Hamiltonian's value is irrelevant here — ``sample_solution`` measures
    the prepared state in the computational basis regardless of what
    observable is attached — it only needs to span ``n_qubits`` wires.
    """
    hamiltonian = {"Z" + "I" * (n_qubits - 1): 1.0}
    return VQE(
        HamiltonianProblem(hamiltonian, n_electrons=n_electrons, **spin_counts),
        n_layers=n_layers,
        ansatz=LUCJAnsatz(**(ansatz_options or {})),
        backend=backend,
        optimizer=optimizer,
    )


def _particle_conserving_hamiltonian(n_orb, seed=0):
    """A fragment Hamiltonian over ``n_orb`` spatial orbitals."""
    rng = np.random.default_rng(seed)
    one_body = rng.normal(size=(n_orb, n_orb))
    one_body = 0.5 * (one_body + one_body.T)
    two_body = rng.normal(size=(n_orb,) * 4) * 0.3
    two_body = 0.25 * (
        two_body
        + two_body.transpose(1, 0, 2, 3)
        + two_body.transpose(0, 1, 3, 2)
        + two_body.transpose(1, 0, 3, 2)
    )
    two_body = 0.5 * (two_body + two_body.transpose(2, 3, 0, 1))
    return _spo_from_integrals(one_body, two_body, constant=0.0)


def _finite_difference_gradient(vqe, params, step=1e-4):
    """Central-difference gradient of the exact expectation value."""
    gradient = np.zeros_like(params)
    for index in range(len(params)):
        plus, minus = params.copy(), params.copy()
        plus[index] += step
        minus[index] -= step
        forward = next(iter(vqe._evaluate_cost_param_sets(plus).values()))
        backward = next(iter(vqe._evaluate_cost_param_sets(minus).values()))
        gradient[index] = (forward - backward) / (2.0 * step)
    return gradient


@pytest.mark.parametrize(
    "ansatz_factory, n_qubits, n_electrons, n_layers, ansatz_kwargs",
    [
        # Ansaetze on the default (1, 1) rule: measured over a 4*pi window to
        # carry frequency 1 exactly, so the two-term rule is right for them.
        (lambda: GenericLayerAnsatz([RYGate, RZGate]), 4, 2, 1, None),
        (BrickworkAnsatz, 4, 2, 1, None),
        (lambda: BrickworkAnsatz(RZZGate), 4, 2, 2, None),
        (QCCAnsatz, 4, 2, 1, None),
        (QCCAnsatz, 4, 2, 2, None),
        # Ansaetze that declare their own frequencies. Hartree-Fock is exact
        # under the default rule at 4 qubits / 1 layer — the excitation acts on
        # the untouched reference, where the 1/2 harmonic has zero amplitude —
        # so the wider cases are what actually pin its declaration.
        (HartreeFockAnsatz, 4, 2, 1, None),
        (HartreeFockAnsatz, 6, 2, 1, None),
        (HartreeFockAnsatz, 4, 2, 2, None),
        (UCCSDAnsatz, 4, 2, 1, None),
        (UCCSDAnsatz, 4, 2, 2, None),
        (UpCCDAnsatz, 8, 4, 1, None),
        (UpCCDAnsatz, 6, 2, 2, None),
        # Both LUCJ orbital regimes, since two orbitals take a reduced family.
        (LUCJAnsatz, 4, 2, 1, None),
        (LUCJAnsatz, 4, 2, 2, None),
        (LUCJAnsatz, 6, 2, 1, None),
        (LUCJAnsatz, 6, 2, 2, None),
        (LUCJAnsatz, 4, 2, 1, {"trailing_rotation": True}),
        (LUCJAnsatz, 6, 2, 1, {"trailing_rotation": True}),
        # LUCJ flavors: each knob moves the layout, and a shared parameter
        # doubles its own frequency family.
        (LUCJAnsatz, 6, 2, 1, {"shared_spin_params": True}),
        (LUCJAnsatz, 6, 2, 1, {"shared_spin_params": True, "trailing_rotation": True}),
        (LUCJAnsatz, 6, 2, 1, {"rotation_depth": 1}),
        (LUCJAnsatz, 6, 2, 1, {"same_spin_pairs": [], "opposite_spin_pairs": [(0, 2)]}),
    ],
)
@_needs_openfermion
def test_declared_frequencies_give_exact_gradients(
    ansatz_factory,
    n_qubits,
    n_electrons,
    n_layers,
    ansatz_kwargs,
    default_test_simulator,
    default_optimizer,
):
    """An ansatz's declared frequencies must reproduce the true derivative.

    The two-term ``+-pi/2`` rule silently returns a wrong gradient on an ansatz
    whose parameters carry other frequencies — it returned numerically *zero* for
    UCCSD, whose amplitudes sit at frequency 2 where that shift is a null step.
    This pins each declaration against finite differences, so a structural change
    to an ansatz that moves its frequencies fails here instead of quietly
    corrupting every gradient-based optimizer.

    Qubit counts and layer counts are part of the contract: an excitation gate's
    higher harmonics only carry amplitude once earlier gates have moved the state
    out of the gate's invariant subspace, so a narrow single-layer case can pass
    under a wrong rule.

    The Hamiltonian has to conserve particle number. A bare ``XX`` term does not,
    so its expectation vanishes on every ansatz here and what remains is diagonal
    -- leaving the energy independent of any phase parameter, and the test blind
    to their frequencies.
    """
    hamiltonian = _particle_conserving_hamiltonian(n_qubits // 2)
    vqe = VQE(
        HamiltonianProblem(hamiltonian, n_electrons=n_electrons),
        n_layers=n_layers,
        ansatz=ansatz_factory(**(ansatz_kwargs or {})),
        backend=default_test_simulator,
        optimizer=default_optimizer,
    )

    params = np.random.default_rng(5).uniform(0.2, 1.2, vqe.n_params)
    (analytic,) = vqe._evaluate_gradients(params)
    numerical = _finite_difference_gradient(vqe, params)

    np.testing.assert_allclose(analytic, numerical, atol=1e-6)


_LUCJ_SANDWICHED_TWO_ORBITALS = [(0.5, 4), (1.0, 4)] * 2 + [(1.0, 1)] * 4


@pytest.mark.parametrize(
    "ansatz, expected",
    [
        pytest.param(UCCSDAnsatz(), [(1.0, 2)] * 3, marks=needs_qiskit_nature),
        (HartreeFockAnsatz(), [(0.5, 2)] * 3),
        (UpCCDAnsatz(), [(0.5, 2)]),
        (LUCJAnsatz(), _LUCJ_SANDWICHED_TWO_ORBITALS),
        (
            LUCJAnsatz(trailing_rotation=True),
            _LUCJ_SANDWICHED_TWO_ORBITALS + ([(0.5, 2), (1.0, 2)] + [(1.0, 1)] * 2) * 2,
        ),
        (
            LUCJAnsatz(shared_spin_params=True, trailing_rotation=True),
            [(0.5, 8), (1.0, 8), (1.0, 1), (1.0, 1), (1.0, 2)]
            + [(0.5, 4), (1.0, 4), (1.0, 2), (1.0, 2)],
        ),
    ],
    ids=[
        "uccsd",
        "hartree-fock",
        "upccd",
        "lucj",
        "lucj-trailing",
        "lucj-shared-trailing",
    ],
)
def test_layer_frequencies_are_exact(ansatz, expected):
    """Declared or derived from one layer's gates, each parameter's frequencies
    are exactly its own, with no superset."""
    assert list(ansatz.parameter_frequencies(4, ElectronCounts(2))) == expected


def test_vqe_ansatz_options_reach_both_the_count_and_the_circuit(
    default_test_simulator, default_optimizer
):
    """An ansatz option must reach ``n_params_per_layer`` *and* ``build``.

    If only ``build`` saw it, the circuit would carry unbound parameters; if
    only the count saw it, the optimizer would tune parameters no gate reads.
    Either way the mismatch is silent, so assert the two agree.
    """
    n_qubits, n_electrons = 6, 2
    plain = _make_lucj_vqe(
        n_qubits, n_electrons, default_test_simulator, default_optimizer
    )
    extended = _make_lucj_vqe(
        n_qubits,
        n_electrons,
        default_test_simulator,
        default_optimizer,
        ansatz_options={"trailing_rotation": True},
    )

    n_orb = n_qubits // 2
    trailing_block = n_rotation_params(n_orb, orbital_phases=True)
    assert extended.n_params_per_layer - plain.n_params_per_layer == 2 * trailing_block

    assert len(extended.cost_circuit.parameters) == extended.n_params
    assert len(plain.cost_circuit.parameters) == plain.n_params


@pytest.mark.parametrize(
    "n_qubits,n_electrons,n_alpha,n_beta,expected",
    [
        (4, 2, None, None, (2, (1, 1))),
        (8, 4, None, None, (4, (2, 2))),
        (8, 4, 3, 1, (4, (3, 1))),
        (8, 4, 4, 0, (4, (4, 0))),
    ],
)
def test_resolve_spin_counts_accepts(n_qubits, n_electrons, n_alpha, n_beta, expected):
    """Without explicit counts the closed-shell split is used; with them, they
    pass through untouched."""
    assert (
        _resolve_spin_counts(n_qubits, n_electrons, n_alpha, n_beta, "Ansatz")
        == expected
    )


@pytest.mark.parametrize(
    "n_qubits,n_electrons,n_alpha,n_beta,message",
    [
        (
            5,
            2,
            None,
            None,
            "Ansatz needs an even qubit count (two spin-orbitals per spatial "
            "orbital); got n_qubits=5.",
        ),
        (
            8,
            4,
            2,
            None,
            "Ansatz needs n_alpha and n_beta together; got n_alpha=2, n_beta=None.",
        ),
        (
            8,
            4,
            None,
            2,
            "Ansatz needs n_alpha and n_beta together; got n_alpha=None, n_beta=2.",
        ),
        (
            8,
            3,
            None,
            None,
            "Ansatz cannot split 3 electrons into equal alpha/beta counts. Pass "
            "n_alpha and n_beta explicitly for a spin-imbalanced reference.",
        ),
        (
            8,
            4,
            3,
            2,
            "Ansatz got n_alpha=3 and n_beta=2, which sum to 5, not n_electrons=4.",
        ),
        (
            4,
            4,
            3,
            1,
            "Ansatz got n_alpha=3, outside the range [0, 2] set by 4 qubits.",
        ),
        (
            4,
            4,
            1,
            3,
            "Ansatz got n_beta=3, outside the range [0, 2] set by 4 qubits.",
        ),
    ],
)
def test_resolve_spin_counts_rejects(n_qubits, n_electrons, n_alpha, n_beta, message):
    with pytest.raises(ValueError, match=exact_match(message)):
        _resolve_spin_counts(n_qubits, n_electrons, n_alpha, n_beta, "Ansatz")


@pytest.mark.parametrize("ansatz", [HartreeFockAnsatz(), UCCSDAnsatz(), QAOAAnsatz()])
def test_other_ansatze_measure_observables_unchanged(ansatz):
    observable = SparsePauliOp(["XZ", "ZZ"], coeffs=[0.5, -1.0])

    assert ansatz.transform_observable(observable) == observable


def _consumed_values(circuit):
    """Every parameter value any gate reads.

    Reads all of a gate's parameters, not just the first: a Givens gate carries
    a mixing angle *and* a phase, so inspecting ``params[0]`` alone would report
    half of them as unconsumed.
    """
    return {
        abs(float(value))
        for instruction in circuit.data
        if instruction.operation.name in ("xx_plus_yy", "rzz", "p")
        for value in instruction.operation.params
    }


def _one_particle_from_gates(simulator, params, n_orb, spin=0):
    """The one-particle matrix the emitted rotation gates actually realize.

    Reads it off the circuit rather than a model of it: the gates are applied to
    each single-electron basis state in turn, and the amplitudes on the other
    single-electron states form the columns.
    """
    circuit = QuantumCircuit(2 * n_orb)
    _emit_rotation_block(circuit, list(params), n_orb, spin)
    occupied = [1 << (2 * p + spin) for p in range(n_orb)]
    return unitary(simulator, circuit, inputs=occupied)[occupied]


def _near_identity_rotation(n_orb: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed).normal(size=(n_orb, n_orb)) * 1e-3
    return expm(generator - generator.T)


def _lucj_energies(simulator, n_layers, reference, **options):
    """A fragment Hamiltonian's energy on the six-qubit LUCJ circuit with every
    hop wrapped in its Jordan-Wigner string, then on the built circuit through
    ``transform_observable`` and without it."""
    n_qubits = 6
    ansatz = LUCJAnsatz(**options)
    n_params = n_layers * ansatz.n_params_per_layer(n_qubits, reference)
    circuit = ansatz.build(
        np.random.default_rng(5).uniform(-np.pi, np.pi, n_params),
        n_qubits,
        n_layers,
        reference,
    )
    hamiltonian = _particle_conserving_hamiltonian(n_qubits // 2)
    return (
        simulator.expectation_value(_with_jordan_wigner_strings(circuit), hamiltonian),
        simulator.expectation_value(circuit, ansatz.transform_observable(hamiltonian)),
        simulator.expectation_value(circuit, hamiltonian),
    )


def _depth_in_order(couplings, n_qubits):
    circuit = QuantumCircuit(n_qubits)
    for angle, wires in couplings:
        circuit.rzz(angle, *wires)
    return circuit.depth()


# --- Test LUCJAnsatz ---
@_needs_openfermion
class TestLUCJAnsatz:
    """LUCJ must conserve particle number and Sz for SQD sampling to work."""

    @pytest.mark.parametrize(
        "call, message",
        [
            (
                lambda: LUCJAnsatz().build(
                    np.zeros(6), n_qubits=5, n_layers=1, reference=ElectronCounts(2)
                ),
                "LUCJAnsatz needs an even qubit count (two spin-orbitals per "
                "spatial orbital); got n_qubits=5.",
            ),
            (
                lambda: LUCJAnsatz().n_params_per_layer(5),
                "LUCJAnsatz needs an even qubit count (two spin-orbitals per "
                "spatial orbital); got 5.",
            ),
            (
                lambda: LUCJAnsatz().build(
                    np.zeros(8), n_qubits=4, n_layers=1, reference=ElectronCounts(6)
                ),
                "n_electrons (6) cannot exceed n_qubits (4).",
            ),
            (
                lambda: LUCJAnsatz().build(
                    np.zeros(3), n_qubits=4, n_layers=1, reference=ElectronCounts(2)
                ),
                "LUCJAnsatz expected 8 parameters (1 layers x 8 per layer); got 3.",
            ),
        ],
        ids=["build-odd-qubits", "count-odd-qubits", "too-many-electrons", "too-few"],
    )
    def test_rejects_an_unbuildable_request(self, call, message):
        with pytest.raises(ValueError, match=exact_match(message)):
            call()

    @pytest.mark.parametrize("n_qubits", [2, 4, 6, 8])
    def test_param_count_matches_built_circuit(self, n_qubits):
        """``build`` only rejects too *few* parameters, so an
        ``n_params_per_layer`` that over-reports the real count would still
        pass a check that only inspects ``circuit.num_qubits``. Feed exactly
        ``n_params`` distinct values and confirm the last one is actually
        consumed by some gate, proving the reported count matches what
        ``build`` reads rather than over- or under-counting it."""
        n_params = LUCJAnsatz().n_params_per_layer(n_qubits)
        circuit = LUCJAnsatz().build(
            np.arange(n_params, dtype=float),
            n_qubits=n_qubits,
            n_layers=1,
            reference=ElectronCounts(2),
        )
        assert circuit.num_qubits == n_qubits
        assert _consumed_values(circuit) == set(range(n_params))

    @pytest.mark.parametrize("n_qubits", [4, 6, 10])
    def test_trailing_rotation_adds_one_independent_orbital_rotation(self, n_qubits):
        """``trailing_rotation`` must add exactly one more orbital rotation, with
        its own angles, after the layer's closing inverse rotation.

        This is the difference between our circuit and the one both SQD papers
        run (``exp(K2) exp(-K1) exp(iJ1) exp(K1)``), so pin the gate counts and
        the ordering rather than only the parameter total: appending the extra
        rotation *before* the inverse would collapse against it.
        """
        n_orb = n_qubits // 2
        n_gates = len(_rotation_schedule(n_orb))
        added = 2 * n_rotation_params(n_orb, orbital_phases=True)
        plain = LUCJAnsatz().n_params_per_layer(n_qubits)
        extended = LUCJAnsatz(trailing_rotation=True).n_params_per_layer(n_qubits)
        assert extended - plain == added

        def rotation_gates(**options):
            ansatz = LUCJAnsatz(**options)
            n_params = ansatz.n_params_per_layer(n_qubits)
            circuit = ansatz.build(
                np.arange(1, n_params + 1, dtype=float),
                n_qubits=n_qubits,
                n_layers=1,
                reference=ElectronCounts(2),
            )
            gates = [
                instr for instr in circuit.data if instr.operation.name == "xx_plus_yy"
            ]
            return circuit, gates

        _, plain_gates = rotation_gates()
        circuit, extended_gates = rotation_gates(trailing_rotation=True)
        assert len(extended_gates) - len(plain_gates) == 2 * n_gates

        # Every reported parameter reaches a gate, so the count cannot over-report.
        assert _consumed_values(circuit) == {
            float(value) for value in range(1, extended + 1)
        }

        # The trailing rotation closes the layer, so the tail is its per-orbital
        # phases, with no Jastrow gate after them.
        names = [instr.operation.name for instr in circuit.data]
        assert names[-n_orb:] == ["p"] * n_orb

    def test_trailing_rotation_params_are_independent_of_the_opening_rotation(self):
        """The added rotation is ``exp(K2)``, a *new* rotation -- not a repeat of
        ``exp(K1)``. Sharing parameters with the opening rotation would make the
        extra ones redundant and the flag pointless."""
        n_qubits = 6
        n_orb = n_qubits // 2
        added = 2 * n_rotation_params(n_orb, orbital_phases=True)
        ansatz = LUCJAnsatz(trailing_rotation=True)
        n_params = ansatz.n_params_per_layer(n_qubits)
        params = np.zeros(n_params)
        # Only the trailing block is non-zero, so any gate that fires must
        # belong to it.
        trailing = np.arange(1, added + 1, dtype=float) / 10.0
        params[-added:] = trailing
        circuit = ansatz.build(
            params,
            n_qubits=n_qubits,
            n_layers=1,
            reference=ElectronCounts(2),
        )
        firing = {value for value in _consumed_values(circuit) if value > 0.0}
        assert firing == set(trailing)

    def test_trailing_rotation_defaults_off(self):
        """Existing callers must see the previous circuit unchanged."""
        n_qubits = 6
        n_params = LUCJAnsatz().n_params_per_layer(n_qubits)
        rng = np.random.default_rng(11)
        params = rng.uniform(0, 2 * np.pi, n_params)
        without = LUCJAnsatz().build(
            params, n_qubits=n_qubits, n_layers=1, reference=ElectronCounts(2)
        )
        explicit = LUCJAnsatz(trailing_rotation=False).build(
            params,
            n_qubits=n_qubits,
            n_layers=1,
            reference=ElectronCounts(2),
        )
        assert [instr.operation.name for instr in without.data] == [
            instr.operation.name for instr in explicit.data
        ]

    @pytest.mark.parametrize(
        "flavor",
        [
            {"shared_spin_params": True},
            {"shared_spin_params": True, "trailing_rotation": True},
            {"rotation_depth": 1},
            {"rotation_depth": 0, "trailing_rotation": True},
            {"same_spin_pairs": []},
            {"same_spin_pairs": [(0, 2)], "opposite_spin_pairs": [(1, 2), (2, 1)]},
            {"opposite_spin_pairs": []},
        ],
        ids=lambda flavor: "-".join(sorted(flavor)),
    )
    def test_every_flavor_consumes_exactly_its_reported_parameters(self, flavor):
        """Each knob has to move ``n_params_per_layer`` and ``build`` together.

        Distinct values in, so a count that over-reports leaves one unread and a
        layout that reads the wrong slice shows up as a missing value.
        """
        n_qubits = 6
        ansatz = LUCJAnsatz(**flavor)
        n_params = ansatz.n_params_per_layer(n_qubits)
        circuit = ansatz.build(
            np.arange(1, n_params + 1, dtype=float),
            n_qubits=n_qubits,
            n_layers=1,
            reference=ElectronCounts(2),
        )
        assert _consumed_values(circuit) == {
            float(value) for value in range(1, n_params + 1)
        }

    def test_shared_spin_params_drives_both_sectors_from_one_set(self):
        """The point of the knob is spin symmetry, not just a smaller vector: the
        beta sector must realize the same rotation as alpha, from the same
        parameters."""
        n_qubits, n_orb = 6, 3
        shared = LUCJAnsatz(shared_spin_params=True)
        balanced = shared.n_params_per_layer(n_qubits)
        assert LUCJAnsatz().n_params_per_layer(
            n_qubits
        ) - balanced == n_rotation_params(n_orb, orbital_phases=False) + (n_orb - 1)

        rng = np.random.default_rng(3)
        params = rng.uniform(0.2, 1.2, balanced)
        circuit = shared.build(
            params,
            n_qubits=n_qubits,
            n_layers=1,
            reference=ElectronCounts(2),
        )

        def sector_params(spin):
            return [
                tuple(float(value) for value in instruction.operation.params)
                for instruction in circuit.data
                if instruction.operation.name == "xx_plus_yy"
                and circuit.qubits.index(instruction.qubits[0]) % 2 == spin
            ]

        assert sector_params(0) == sector_params(1)

    @pytest.mark.parametrize("depth,n_gates", [(0, 0), (1, 2), (2, 3), (4, 6)])
    def test_rotation_depth_truncates_the_brick_wall(self, depth, n_gates):
        """A shallower network means fewer Givens gates; the full depth is the
        whole schedule."""
        n_qubits = 8
        ansatz = LUCJAnsatz(rotation_depth=depth)
        n_params = ansatz.n_params_per_layer(n_qubits)
        circuit = ansatz.build(
            np.arange(1, n_params + 1, dtype=float),
            n_qubits=n_qubits,
            n_layers=1,
            reference=ElectronCounts(2),
        )
        # Two sectors, each rotation emitted and inverted.
        assert (
            sum(1 for instr in circuit.data if instr.operation.name == "xx_plus_yy")
            == 4 * n_gates
        )

    def test_rotation_depth_rejects_a_redundant_network(self):
        """Past the full schedule the extra half-layers only add parameters, so
        the request is a mistake rather than a deeper ansatz."""
        with pytest.raises(ValueError, match="between 0 and n_orb"):
            LUCJAnsatz(rotation_depth=5).n_params_per_layer(8)

    def test_jastrow_pairs_land_on_the_named_qubits(self):
        """Explicit pairs have to reach the circuit as written, with the
        same-spin ones duplicated across sectors and the opposite-spin ones
        pairing alpha ``2p`` with beta ``2q + 1``."""
        n_qubits = 6
        flavor = {"same_spin_pairs": [(0, 2)], "opposite_spin_pairs": [(1, 2)]}
        ansatz = LUCJAnsatz(**flavor)
        n_params = ansatz.n_params_per_layer(n_qubits)
        circuit = ansatz.build(
            np.arange(1, n_params + 1, dtype=float),
            n_qubits=n_qubits,
            n_layers=1,
            reference=ElectronCounts(2),
        )
        placements = {
            tuple(circuit.qubits.index(qubit) for qubit in instruction.qubits)
            for instruction in circuit.data
            if instruction.operation.name == "rzz"
        }
        assert placements == {(2, 5), (0, 4), (1, 5)}

    @pytest.mark.parametrize(
        "pairs,message",
        [
            (
                {"same_spin_pairs": [(0, 3)]},
                "Same-spin pair (0, 3) is outside the 3 orbitals.",
            ),
            (
                {"same_spin_pairs": [(3, 0)]},
                "Same-spin pair (3, 0) is outside the 3 orbitals.",
            ),
            (
                {"opposite_spin_pairs": [(0, -1)]},
                "Opposite-spin pair (0, -1) is outside the 3 orbitals.",
            ),
            (
                {"same_spin_pairs": [(1, 1)]},
                "Same-spin pair (1, 1) repeats an orbital, which is a one-body "
                "term rather than a Coulomb interaction.",
            ),
        ],
    )
    def test_jastrow_pairs_are_validated(self, pairs, message):
        with pytest.raises(ValueError, match=exact_match(message)):
            LUCJAnsatz(**pairs).n_params_per_layer(6)

    @pytest.mark.parametrize(
        "same, opposite, expected",
        [
            (None, None, ([(0, 1), (1, 2)], [(0, 0), (1, 1), (2, 2)])),
            ([(1, 0)], [(0, 0), (2, 0)], ([(1, 0)], [(0, 0), (2, 0)])),
        ],
        ids=["local-default", "explicit"],
    )
    def test_jastrow_pairs_resolve(self, same, opposite, expected):
        """The default is same-spin neighbours plus on-site opposite-spin pairs;
        explicit pairs pass through, orbital ``0`` and on-site opposite-spin
        pairs included."""
        assert lucj_jastrow_pairs(3, same, opposite) == expected

    @needs_ffsim
    @pytest.mark.parametrize("n_layers", [1, 3])
    def test_amplitudes_fill_every_layer_of_parameters(self, n_layers):
        ansatz = LUCJAnsatz(trailing_rotation=True)
        reference = ElectronCounts(2, 1, 1)

        seed = ansatz.params_from_amplitudes(
            *one_pair_amplitudes(0.3, single=0.05), 4, reference, n_layers
        )

        assert seed.shape == (n_layers * ansatz.n_params_per_layer(4, reference),)
        assert seed.any()

    @needs_ffsim
    def test_shared_spin_params_seeds_spin_symmetric_amplitudes(self):
        ansatz = LUCJAnsatz(shared_spin_params=True)
        reference = ElectronCounts(2, 1, 1)

        seed = ansatz.params_from_amplitudes(*one_pair_amplitudes(0.3), 4, reference)

        assert seed.shape == (ansatz.n_params_per_layer(4, reference),)
        assert seed.any()

    @needs_ffsim
    def test_shared_spin_params_rejects_spin_asymmetric_amplitudes(self):
        message = (
            "shared_spin_params needs amplitudes that are the same for both spins."
        )

        with pytest.raises(AmplitudeSeedError, match=exact_match(message)):
            LUCJAnsatz(shared_spin_params=True).params_from_amplitudes(
                *one_pair_amplitudes(0.3, single=0.05), 4, ElectronCounts(2, 1, 1)
            )

    @needs_ffsim
    def test_an_ffsim_factorisation_failure_is_a_seed_error(self, mocker):
        mocker.patch(
            "ffsim.UCJOpSpinUnbalanced.from_t_amplitudes",
            side_effect=ValueError("bad pairs"),
        )
        message = "ffsim cannot factorise the amplitudes: bad pairs"

        with pytest.raises(AmplitudeSeedError, match=exact_match(message)):
            LUCJAnsatz().params_from_amplitudes(
                *one_pair_amplitudes(0.3), 4, ElectronCounts(2, 1, 1)
            )

    @needs_ffsim
    def test_more_alpha_beta_layers_than_layers_are_rejected(self):
        message = "alpha_beta_layers (2) exceeds the 1 layers."

        with pytest.raises(AmplitudeSeedError, match=exact_match(message)):
            LUCJAnsatz(alpha_beta_layers=2).params_from_amplitudes(
                *one_pair_amplitudes(0.3), 4, ElectronCounts(2, 1, 1)
            )

    @pytest.mark.parametrize(
        "options, message",
        [
            ({"regularization": -1.0}, "regularization must be at least 0; got -1.0."),
            (
                {"regularization": 0.1, "refit": False},
                "regularization needs refit=True.",
            ),
            (
                {"alpha_beta_layers": -1},
                "alpha_beta_layers must be an integer of at least 0; got -1.",
            ),
            (
                {"alpha_beta_layers": True},
                "alpha_beta_layers must be an integer of at least 0; got True.",
            ),
            (
                {"alpha_beta_layers": 1, "shared_spin_params": True},
                "alpha_beta_layers needs separate spin sectors, not "
                "shared_spin_params.",
            ),
        ],
        ids=[
            "negative-regularization",
            "regularization-without-refit",
            "negative-split",
            "boolean-split",
            "split-with-shared",
        ],
    )
    def test_rejects_inconsistent_seeding_options(self, options, message):
        with pytest.raises(ValueError, match=exact_match(message)):
            LUCJAnsatz(**options)

    @needs_ffsim
    def test_amplitudes_that_leave_every_parameter_at_zero_are_rejected(self):
        t1 = (np.zeros((0, 2)), np.zeros((0, 2)))
        t2 = (np.zeros((0, 0, 2, 2)),) * 3
        message = (
            "the amplitudes leave every parameter at zero, a stationary point a "
            "gradient optimiser cannot leave."
        )

        with pytest.raises(AmplitudeSeedError, match=exact_match(message)):
            LUCJAnsatz().params_from_amplitudes(t1, t2, 4, ElectronCounts(0, 0, 0))

    @needs_ffsim
    def test_an_unrealisable_rotation_is_rejected(self, mocker):
        mocker.patch(
            "divi.qprog.algorithms._ansatze.decompose_orbital_rotation",
            return_value=None,
        )
        message = (
            "a spin sector's orbital rotation cannot be realised by the rotation "
            "network."
        )

        with pytest.raises(AmplitudeSeedError, match=exact_match(message)):
            LUCJAnsatz().params_from_amplitudes(
                *one_pair_amplitudes(0.3), 4, ElectronCounts(2, 1, 1)
            )

    def test_a_program_records_the_options_its_checkpoint_must_match(
        self, default_test_simulator, default_optimizer
    ):
        def recorded(options):
            return _make_lucj_vqe(
                4,
                2,
                default_test_simulator,
                default_optimizer,
                ansatz_options=options,
            )._serialized_ansatz_type

        assert recorded({"trailing_rotation": True}) == recorded(
            {"trailing_rotation": True}
        )
        assert recorded({"trailing_rotation": True}) != recorded({})

    @pytest.mark.parametrize("n_alpha,n_beta", [(2, 2), (2, 0), (3, 1)])
    def test_reference_honours_the_requested_spin_counts(self, n_alpha, n_beta):
        """LUCJ used to ignore ``n_alpha``/``n_beta`` and fill the lowest
        ``n_electrons`` qubits, which in interleaved ordering silently prepared
        ``(1, 1)`` for a requested ``(2, 0)`` -- the wrong Sz sector, with no
        error."""
        n_qubits = 8
        circuit = LUCJAnsatz().build(
            np.zeros(LUCJAnsatz().n_params_per_layer(n_qubits)),
            n_qubits,
            1,
            ElectronCounts(n_alpha + n_beta, n_alpha, n_beta),
        )

        occupied = sorted(
            circuit.qubits.index(instruction.qubits[0])
            for instruction in circuit.data
            if instruction.operation.name == "x"
        )
        assert occupied == sorted(
            [2 * p for p in range(n_alpha)] + [2 * p + 1 for p in range(n_beta)]
        )

    @pytest.mark.parametrize("n_alpha,n_beta", [(2, 0), (3, 1)])
    def test_vqe_forwards_the_spin_counts(
        self, n_alpha, n_beta, default_test_simulator, default_optimizer
    ):
        """The spin counts must survive the trip through ``VQE`` into
        ``build``, not just be honoured when ``build`` is called directly.

        With zero angles the circuit is deterministic, so every shot lands on
        the reference determinant and the occupied set is observable.
        """
        n_qubits = 8
        vqe = _make_lucj_vqe(
            n_qubits,
            n_alpha + n_beta,
            default_test_simulator,
            default_optimizer,
            n_alpha=n_alpha,
            n_beta=n_beta,
        )

        vqe.sample_solution(params=np.zeros(vqe.n_params))

        probs = next(iter(vqe.best_probs.values()))
        assert len(probs) == 1
        assert _occupied_from_label(next(iter(probs))) == {
            2 * p for p in range(n_alpha)
        } | {2 * p + 1 for p in range(n_beta)}

    def test_hartree_fock_reference_is_embedded(
        self, default_test_simulator, default_optimizer
    ):
        """With zero angles the circuit is deterministic: every shot lands on
        the same bitstring, and that bitstring is exactly the HF determinant.

        Executed through the actual backend (rather than a bare
        ``Statevector``) so this exercises divi's full circuit-submission
        path, including the QASM2 lowering ``xx_plus_yy`` requires.
        """
        n_qubits, n_electrons = 4, 2
        n_params = LUCJAnsatz().n_params_per_layer(n_qubits)
        vqe = _make_lucj_vqe(
            n_qubits, n_electrons, default_test_simulator, default_optimizer
        )

        vqe.sample_solution(params=np.zeros(n_params))

        probs = next(iter(vqe.best_probs.values()))
        # Deterministic circuit: exactly one bitstring across every shot.
        assert len(probs) == 1
        occupied = next(iter(probs))
        assert probs[occupied] == pytest.approx(1.0, abs=1e-9)
        # Interleaved placement (qubits 0, 1 occupied), not a popcount-only
        # check: a blocked-HF regression ("1010") has the same popcount as
        # the correct interleaved one ("1100") but must still fail here.
        assert occupied == "1" * n_electrons + "0" * (n_qubits - n_electrons)

    def test_hopping_gates_stay_within_one_spin_sector(self):
        """Every XXPlusYY hop connects same-parity (same-spin) qubits two apart.

        A statevector-only check can miss this: at closed-shell HF, an
        on-site XXPlusYY between qubits 2p and 2p+1 acts as the identity
        (both are occupied or both empty), so a regression that hops across
        spin sectors on-site would still pass a probability-based test. This
        asserts the gate placement directly instead.
        """
        n_qubits, n_electrons, n_layers = 6, 4, 2
        n_params = n_layers * LUCJAnsatz().n_params_per_layer(n_qubits)
        rng = np.random.default_rng(3)
        circuit = LUCJAnsatz().build(
            rng.uniform(0, 2 * np.pi, n_params),
            n_qubits=n_qubits,
            n_layers=n_layers,
            reference=ElectronCounts(n_electrons),
        )
        hop_gates = [
            instr for instr in circuit.data if instr.operation.name == "xx_plus_yy"
        ]
        assert hop_gates
        for instr in hop_gates:
            lower, upper = (circuit.find_bit(q).index for q in instr.qubits)
            assert lower % 2 == upper % 2
            assert abs(upper - lower) == 2

    def test_conserves_particle_number_and_sz(
        self, default_test_simulator, default_optimizer
    ):
        """Every sampled basis state keeps both alpha and beta counts.

        Executed through the actual backend (rather than a bare
        ``Statevector``) so this exercises divi's full circuit-submission
        path, including the QASM2 lowering ``xx_plus_yy`` requires.
        """
        n_qubits, n_electrons, n_layers = 6, 4, 2
        n_params = n_layers * LUCJAnsatz().n_params_per_layer(n_qubits)
        rng = np.random.default_rng(2)
        vqe = _make_lucj_vqe(
            n_qubits,
            n_electrons,
            default_test_simulator,
            default_optimizer,
            n_layers=n_layers,
        )

        vqe.sample_solution(params=rng.uniform(0, 2 * np.pi, n_params))

        probs = next(iter(vqe.best_probs.values()))
        n_orb = n_qubits // 2
        assert probs
        for bitstring, prob in probs.items():
            if prob < 1e-12:
                continue
            # divi normalizes measurement bitstrings so character k is qubit k.
            alpha = sum(int(bitstring[2 * p]) for p in range(n_orb))
            beta = sum(int(bitstring[2 * p + 1]) for p in range(n_orb))
            assert alpha == n_electrons // 2
            assert beta == n_electrons // 2

    @pytest.mark.parametrize(
        "ansatz_options",
        [{}, {"trailing_rotation": True}, {"shared_spin_params": True}],
    )
    def test_transformed_observable_measures_the_sign_wrapped_state(
        self, default_test_simulator, ansatz_options
    ):
        """Through ``transform_observable`` the circuit gives the energy of the
        circuit with every hop wrapped in its Jordan-Wigner string; without it
        the energy differs."""
        wrapped, transformed, bare = _lucj_energies(
            default_test_simulator, 1, ElectronCounts(4), **ansatz_options
        )

        assert transformed == pytest.approx(wrapped, abs=1e-10)
        assert bare != pytest.approx(wrapped, abs=1e-3)

    @pytest.mark.parametrize(
        "n_layers, reference, options",
        [
            pytest.param(2, ElectronCounts(4), {}, id="two-layers"),
            pytest.param(1, ElectronCounts(3, 2, 1), {}, id="2a-1b"),
            pytest.param(1, ElectronCounts(3, 3, 0), {}, id="3a-0b"),
            pytest.param(1, ElectronCounts(4, 1, 3), {}, id="1a-3b"),
            pytest.param(
                1,
                ElectronCounts(4),
                {"rotation_depth": 1, "trailing_rotation": True},
                id="shallow-rotation",
            ),
            pytest.param(
                2,
                ElectronCounts(3, 2, 1),
                {"shared_spin_params": True, "trailing_rotation": True},
                id="shared-trailing-imbalanced",
            ),
            pytest.param(
                1,
                ElectronCounts(4),
                {
                    "same_spin_pairs": [(0, 2), (2, 0), (0, 1), (0, 1)],
                    "opposite_spin_pairs": [(0, 2), (2, 1), (1, 1), (1, 1)],
                },
                id="repeated-and-reversed-pairs",
            ),
        ],
    )
    def test_transformed_observable_matches_the_sign_wrapped_state_beyond_the_balanced_default(
        self, default_test_simulator, n_layers, reference, options
    ):
        wrapped, transformed, _ = _lucj_energies(
            default_test_simulator, n_layers, reference, **options
        )

        assert transformed == pytest.approx(wrapped, abs=1e-10)

    @pytest.mark.parametrize("n_orb", [1, 2, 3, 5])
    def test_circuit_leaves_the_jordan_wigner_signs_to_the_observable(self, n_orb):
        n_qubits = 2 * n_orb
        circuit = LUCJAnsatz().build(
            np.ones(LUCJAnsatz().n_params_per_layer(n_qubits)),
            n_qubits,
            1,
            ElectronCounts(2),
        )

        assert not circuit.count_ops().keys() & {"cx", "cz"}

    def test_vqe_energy_is_the_fermionic_energy(
        self, default_test_simulator, default_optimizer
    ):
        n_qubits, n_electrons = 6, 4
        hamiltonian = _particle_conserving_hamiltonian(n_qubits // 2)
        vqe = VQE(
            HamiltonianProblem(hamiltonian, n_electrons=n_electrons),
            ansatz=LUCJAnsatz(),
            backend=default_test_simulator,
            optimizer=default_optimizer,
        )
        params = np.random.default_rng(6).uniform(-np.pi, np.pi, vqe.n_params)

        energy = next(iter(vqe._evaluate_cost_param_sets(params).values()))

        circuit = LUCJAnsatz().build(params, n_qubits, 1, ElectronCounts(n_electrons))
        expected = default_test_simulator.expectation_value(
            _with_jordan_wigner_strings(circuit), hamiltonian
        )
        assert energy == pytest.approx(expected, abs=1e-6)

    @pytest.mark.parametrize(
        "pair_kwargs",
        [
            pytest.param({}, id="default"),
            pytest.param(
                {"same_spin_pairs": [(p, p + 1) for p in reversed(range(9))]},
                id="reversed-chain",
            ),
        ],
    )
    def test_jastrow_gates_fall_into_few_layers_of_disjoint_wires(self, pair_kwargs):
        n_qubits = 20
        ansatz = LUCJAnsatz(**pair_kwargs)
        circuit = ansatz.build(
            np.ones(ansatz.n_params_per_layer(n_qubits)),
            n_qubits,
            1,
            ElectronCounts(10),
        )
        jastrow = QuantumCircuit(n_qubits)
        for instruction in circuit.data:
            if instruction.operation.name == "rzz":
                jastrow.append(
                    instruction.operation,
                    [circuit.find_bit(q).index for q in instruction.qubits],
                )

        assert jastrow.depth() <= 3

    @pytest.mark.parametrize(
        "pair_kwargs",
        [
            pytest.param({}, id="default"),
            pytest.param(
                {
                    "same_spin_pairs": [(1, 2), (0, 2), (0, 1)],
                    "opposite_spin_pairs": [(2, 2), (0, 1), (0, 0)],
                },
                id="shuffled-non-neighbour",
            ),
        ],
    )
    def test_jastrow_layering_preserves_the_unitary(self, pair_kwargs):
        """With the rotations at zero the layer is the reference determinant
        under ``exp(iJ)``, whatever order the commuting ``RZZ`` gates are
        emitted in."""
        n_orb, n_qubits = 3, 6
        same_pairs, opposite_pairs = lucj_jastrow_pairs(n_orb, **pair_kwargs)
        n_rotation = 2 * n_orb * (n_orb - 1)
        angles = np.arange(
            1, len(opposite_pairs) + 2 * len(same_pairs) + 1, dtype=float
        )
        circuit = LUCJAnsatz(**pair_kwargs).build(
            np.concatenate([np.zeros(n_rotation), angles]),
            n_qubits,
            1,
            ElectronCounts(2),
        )

        expected = QuantumCircuit(n_qubits)
        expected.x([0, 1])
        cursor = iter(angles)
        for p, q in opposite_pairs:
            expected.rzz(next(cursor), 2 * p, 2 * q + 1)
        for spin in (0, 1):
            for p, q in same_pairs:
                expected.rzz(next(cursor), 2 * p + spin, 2 * q + spin)

        assert Operator(circuit).equiv(Operator(expected))

    @pytest.mark.parametrize(
        "wires, depth",
        [
            pytest.param([], 0, id="empty"),
            pytest.param([(0, 1), (2, 3), (4, 5)], 1, id="disjoint-share-a-layer"),
            pytest.param([(0, 1), (1, 2), (2, 3), (3, 4)], 2, id="chain"),
            pytest.param([(0, 1), (0, 1), (1, 0)], 3, id="repeated-wire-pair"),
        ],
    )
    def test_layered_packs_gates_into_layers_of_disjoint_wires(self, wires, depth):
        couplings = [(float(index), pair) for index, pair in enumerate(wires)]

        assert _depth_in_order(_layered(couplings), 6) == depth

    def test_layered_emits_a_chain_even_then_odd_and_keeps_every_gate(self):
        couplings = [(1.0, (0, 1)), (2.0, (1, 2)), (3.0, (2, 3)), (4.0, (3, 4))]

        assert _layered(couplings) == [
            couplings[0],
            couplings[2],
            couplings[1],
            couplings[3],
        ]

    def test_layered_keeps_input_order_within_a_layer(self):
        couplings = [(1.0, (4, 5)), (2.0, (0, 1)), (3.0, (2, 3))]

        assert _layered(couplings) == couplings

    @pytest.mark.parametrize("n_orb", [2, 3, 4, 5, 8])
    def test_rotation_schedule_spans_the_rotation_group(self, n_orb):
        """A general orbital rotation needs ``n_orb * (n_orb - 1) / 2`` Givens
        rotations -- the dimension of the group. A single adjacent chain has only
        ``n_orb - 1`` and cannot reach an arbitrary rotation, which is what
        confined LUCJ to a fraction of its fragment correlation energy."""
        schedule = _rotation_schedule(n_orb)
        assert len(schedule) == n_orb * (n_orb - 1) // 2
        # Every adjacent pair participates, and each half-layer is disjoint.
        assert set(schedule) == set(range(n_orb - 1))

    @pytest.mark.parametrize("orbital, spin", [(0, 0), (0, 1), (1, 0), (2, 1)])
    def test_givens_rotation_is_a_fermionic_orbital_rotation(
        self, default_test_simulator, orbital, spin
    ):
        """At ``phase = -pi / 2`` the emitted gate, conjugated by the sign
        network, must equal the Jordan-Wigner image of
        ``exp(t (a+_j a_l - a+_l a_j))``.

        Pins the ``Z`` that the intervening opposite-spin qubit contributes: the
        plain qubit XY exchange conserves particle number and Sz and so produces
        valid-looking energies while not being an orbital rotation at all.
        """
        n_qubits = 8
        angle = 0.7
        circuit = QuantumCircuit(n_qubits)
        _emit_givens_rotation(circuit, angle, -np.pi / 2, orbital, spin)

        lower = 2 * orbital + spin
        middle = lower + 1
        upper = 2 * (orbital + 1) + spin

        def label(paulis: dict[int, str]) -> str:
            return "".join(paulis.get(q, "I") for q in reversed(range(n_qubits)))

        # a+_j a_l - a+_l a_j under Jordan-Wigner, with the string on the qubit
        # between the two hopped spin-orbitals.
        generator = SparsePauliOp.from_list(
            [
                (label({lower: "X", middle: "Z", upper: "Y"}), 0.5j),
                (label({lower: "Y", middle: "Z", upper: "X"}), -0.5j),
            ]
        )
        expected = expm(0.5 * angle * generator.to_matrix())

        signs = _sign_network(n_qubits // 2)
        sign_matrix = unitary(default_test_simulator, signs)
        np.testing.assert_allclose(
            sign_matrix @ unitary(default_test_simulator, circuit) @ sign_matrix,
            expected,
            atol=1e-12,
        )

    @needs_ffsim
    @pytest.mark.parametrize("n_orb", [2, 3, 4, 5])
    def test_decomposition_reproduces_a_target_orbital_rotation(
        self, default_test_simulator, n_orb
    ):
        """Checks the closed form against both the block's one-particle model
        and the gates it emits: a decomposition can be exact against the wrong
        convention."""
        target = unitary_group.rvs(n_orb, random_state=11)

        params = decompose_orbital_rotation(target)
        assert params is not None
        assert len(params) == n_rotation_params(n_orb, orbital_phases=True)

        np.testing.assert_allclose(
            compute_rotation_matrix(params, n_orb), target, atol=1e-12
        )
        for spin in (0, 1):
            np.testing.assert_allclose(
                _one_particle_from_gates(default_test_simulator, params, n_orb, spin),
                target,
                atol=1e-10,
            )

    @needs_ffsim
    @pytest.mark.parametrize(
        "target", [np.eye(1), np.array([[1j]])], ids=["one", "phase"]
    )
    def test_decomposition_of_a_single_orbital_is_empty(self, target):
        """One orbital has no rotation to make, only a global phase."""
        angles = decompose_orbital_rotation(target)
        assert angles is not None
        assert len(angles) == 0

    @needs_ffsim
    @pytest.mark.parametrize(
        "target",
        [
            -np.eye(2),
            np.eye(4)[::-1].astype(complex),
            _near_identity_rotation(3, seed=0),
            _near_identity_rotation(4, seed=1),
        ],
        ids=["minus-identity", "reversal", "near-identity", "near-identity-4"],
    )
    def test_decomposition_realises_targets_beside_the_identity(self, target):
        n_orb = target.shape[0]
        angles = decompose_orbital_rotation(target)
        assert angles is not None
        np.testing.assert_allclose(
            compute_rotation_matrix(angles, n_orb), target, atol=1e-12
        )

    @needs_ffsim
    def test_decomposition_honours_a_truncated_depth(self):
        """A target the shallow network reaches decomposes within it; a general
        one does not fit."""
        n_orb, depth = 3, 1
        seeded = np.random.default_rng(4).uniform(
            -1, 1, n_rotation_params(n_orb, orbital_phases=True, depth=depth)
        )
        target = compute_rotation_matrix(seeded, n_orb, depth)

        angles = decompose_orbital_rotation(target, depth=depth)

        assert angles is not None
        assert len(angles) == len(seeded)
        np.testing.assert_allclose(
            compute_rotation_matrix(angles, n_orb, depth), target, atol=1e-12
        )
        assert (
            decompose_orbital_rotation(
                unitary_group.rvs(n_orb, random_state=5), depth=depth
            )
            is None
        )
