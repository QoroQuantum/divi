# SPDX-FileCopyrightText: 2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the shared initial-state utility and its integration into algorithms."""

import itertools
from math import comb

import networkx as nx
import numpy as np
import pytest
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.quantum_info import PauliList, SparsePauliOp

from divi.circuits._core import _QISKIT_TO_QASM2
from divi.hamiltonians import xy_mixer
from divi.qprog.algorithms import QAOA, VQE, QAOAAnsatz, TimeEvolution
from divi.qprog.initial_states import (
    CustomPerQubitState,
    DickeState,
    InitialState,
    OnesState,
    SuperpositionState,
    WState,
    ZerosState,
    build_block_xy_mixer_edges,
)
from divi.qprog.problems import HamiltonianProblem, MaxCutProblem
from tests._helpers import exact_match, initial_state_amplitudes
from tests.qprog.algorithms._helpers import gate_names, gate_qubits


@pytest.fixture
def two_z_hamiltonian():
    """``Z₀ + Z₁`` — the shared two-qubit Hamiltonian for the integration tests."""
    return SparsePauliOp.from_list([("IZ", 1.0), ("ZI", 1.0)])


@pytest.fixture
def make_time_evolution(two_z_hamiltonian, default_test_simulator):
    def _make(**overrides):
        return TimeEvolution(
            **{
                "hamiltonian": two_z_hamiltonian,
                "backend": default_test_simulator,
                **overrides,
            }
        )

    return _make


@pytest.fixture
def make_vqe(two_z_hamiltonian, default_test_simulator, default_optimizer):
    def _make(n_electrons=None, **overrides):
        return VQE(
            HamiltonianProblem(two_z_hamiltonian, n_electrons=n_electrons),
            **{
                "ansatz": QAOAAnsatz(),
                "optimizer": default_optimizer,
                "backend": default_test_simulator,
                **overrides,
            },
        )

    return _make


class TestZerosState:
    def test_build_emits_nothing(self):
        qc = ZerosState().build([0, 1, 2])
        assert gate_names(qc) == []

    def test_name(self):
        assert ZerosState().name == "ZerosState"


@pytest.mark.parametrize(
    "state, wires, gate",
    [(OnesState, [0, 1], "x"), (SuperpositionState, [0, 1, 2], "h")],
    ids=["ones_emits_x", "superposition_emits_hadamard"],
)
def test_build_emits_one_gate_per_qubit(state, wires, gate):
    qc = state().build(wires)
    assert gate_names(qc) == [gate] * len(wires)
    assert gate_qubits(qc) == [[wire] for wire in wires]


class TestCustomPerQubitState:
    def test_zeros_string_is_no_op(self):
        qc = CustomPerQubitState("00").build([0, 1])
        assert gate_names(qc) == []

    def test_ones_string_is_x(self):
        qc = CustomPerQubitState("11").build([0, 1])
        assert gate_names(qc) == ["x", "x"]

    def test_plus_is_hadamard(self):
        qc = CustomPerQubitState("++").build([0, 1])
        assert gate_names(qc) == ["h", "h"]

    def test_minus_is_x_then_h(self):
        qc = CustomPerQubitState("-").build([0])
        assert gate_names(qc) == ["x", "h"]
        assert gate_qubits(qc) == [[0], [0]]

    def test_mixed_string(self):
        qc = CustomPerQubitState("01+-").build([0, 1, 2, 3])
        assert gate_names(qc) == ["x", "h", "x", "h"]
        assert gate_qubits(qc) == [[1], [2], [3], [3]]

    def test_wrong_length_raises(self):
        with pytest.raises(ValueError, match="wire count"):
            CustomPerQubitState("01").build([0, 1, 2])

    def test_invalid_chars_raises(self):
        with pytest.raises(ValueError, match="state_string"):
            CustomPerQubitState("xy")


class TestWState:
    @pytest.mark.parametrize(
        "block_size, n_blocks, message",
        [
            (0, 1, "block_size must be ≥ 1, got 0."),
            (1, 0, "n_blocks must be ≥ 1, got 0."),
        ],
    )
    def test_invalid_shape_raises(self, block_size, n_blocks, message):
        with pytest.raises(ValueError, match=exact_match(message)):
            WState(block_size, n_blocks)

    @pytest.mark.parametrize("block_size, n_blocks", [(1, 2), (2, 2), (3, 1), (4, 1)])
    def test_prepares_a_product_of_w_states(
        self, block_size, n_blocks, default_test_simulator
    ):
        """Uniform positive amplitude on every basis state with exactly one
        excitation per block, and nothing elsewhere."""
        n = block_size * n_blocks
        mask = (1 << block_size) - 1
        one_hot = [
            all(
                ((index >> (b * block_size)) & mask).bit_count() == 1
                for b in range(n_blocks)
            )
            for index in range(2**n)
        ]
        expected = np.array(one_hot, dtype=float) / np.sqrt(block_size) ** n_blocks
        state = default_test_simulator.statevector(
            WState(block_size, n_blocks).build(range(n))
        )
        np.testing.assert_allclose(state, expected, atol=1e-12)

    def test_wrong_wire_count_raises(self):
        with pytest.raises(ValueError, match="Expected"):
            WState(3, 2).build([0, 1, 2])


class TestDickeState:
    @pytest.mark.parametrize("explicit_width", [False, True])
    @pytest.mark.parametrize(
        "n, k", [(n, k) for n in range(1, 6) for k in range(n + 1)]
    )
    def test_prepares_the_dicke_state(
        self, n, k, explicit_width, default_test_simulator
    ):
        width = n if explicit_width else None
        state = default_test_simulator.statevector(
            DickeState(k, n_qubits=width).build(range(n))
        )
        dicke = np.array([bin(i).count("1") == k for i in range(2**n)], dtype=float)
        dicke /= np.sqrt(comb(n, k))
        assert abs(np.vdot(dicke, state)) ** 2 == pytest.approx(1.0, abs=1e-10)

    def test_uses_only_qasm_emittable_gates(self):
        qc = DickeState(3).build(range(6))
        assert set(gate_names(qc)) <= set(_QISKIT_TO_QASM2)

    def test_trailing_wires_get_superposition(self, default_test_simulator):
        probs = (
            np.abs(
                default_test_simulator.statevector(
                    DickeState(1, n_qubits=2).build(range(3))
                )
            )
            ** 2
        )
        # Weight 1 on qubits 0-1, qubit 2 uniform.
        expected = {0b001: 0.25, 0b010: 0.25, 0b101: 0.25, 0b110: 0.25}
        for idx, p in enumerate(probs):
            assert p == pytest.approx(expected.get(idx, 0.0), abs=1e-10)

    def test_ring_xy_mixer_preserves_weight(self, default_test_simulator):
        n, k = 5, 2
        mixer = xy_mixer(nx.cycle_graph(n))
        evolve = scipy.linalg.expm(-1j * 0.7 * mixer.to_matrix())
        state = default_test_simulator.statevector(DickeState(k).build(range(n)))
        probs = np.abs(evolve @ state) ** 2
        in_weight_k = sum(p for i, p in enumerate(probs) if i.bit_count() == k)
        assert in_weight_k == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "kwargs, n_wires, match",
        [
            ({"hamming_weight": -1}, 1, "hamming_weight must be ≥ 0, got -1."),
            ({"hamming_weight": 0, "n_qubits": 0}, 1, "n_qubits must be ≥ 1, got 0."),
            ({"hamming_weight": 3}, 2, "hamming_weight (3) exceeds n_qubits (2)."),
            (
                {"hamming_weight": 1, "n_qubits": 4},
                3,
                "n_qubits (4) exceeds the wire count (3).",
            ),
        ],
    )
    def test_invalid_arguments_raise(self, kwargs, n_wires, match):
        with pytest.raises(ValueError, match=exact_match(match)):
            DickeState(**kwargs).build(range(n_wires))


# Every Pauli letter on every qubit, including odd-Y strings.
_PAULIS = SparsePauliOp(
    ["IIII", "ZIIZ", "XIXI", "IYXI", "YYZZ", "XXYY", "ZXZY", "IIIY"]
).paulis


def _expectations_in(psi) -> list[float]:
    return [(psi.conj() @ pauli.to_matrix() @ psi).real for pauli in _PAULIS]


class _GhzState(InitialState):
    """User-defined state with no closed form: (|0…0⟩ + |1…1⟩)/√2."""

    def build(self, wires):
        qc = QuantumCircuit(len(wires))
        qc.h(0)
        for qubit in range(1, len(wires)):
            qc.cx(0, qubit)
        return qc


# Wider than 64 qubits: all-X, Z on the first qubit, and Z on the two ends.
_WIDE_PAULIS = PauliList(["X" * 70, "I" * 69 + "Z", "Z" + "I" * 68 + "Z"])


class TestPauliExpectations:
    @pytest.mark.parametrize(
        "state",
        [
            ZerosState(),
            OnesState(),
            SuperpositionState(),
            CustomPerQubitState("0+-1"),
            DickeState(2),
            WState(2, 2),
        ],
        ids=["zeros", "ones", "superposition", "per_qubit", "dicke", "w"],
    )
    def test_match_the_state_definition(self, state):
        np.testing.assert_allclose(
            state.compute_pauli_expectations(_PAULIS, 4),
            _expectations_in(initial_state_amplitudes(state, 4)),
            atol=1e-10,
        )

    @pytest.mark.parametrize(
        "state",
        [CustomPerQubitState("+-10"), OnesState(), SuperpositionState()],
        ids=["per_qubit", "ones", "superposition"],
    )
    def test_product_closed_form_matches_the_simulated_circuit(
        self, state, default_test_simulator
    ):
        """The closed form agrees with simulating the state's own circuit."""
        circuit = state.build(range(4))
        simulated = [
            default_test_simulator.expectation_value(circuit, SparsePauliOp(pauli))
            for pauli in _PAULIS
        ]
        np.testing.assert_allclose(
            state.compute_pauli_expectations(_PAULIS, 4), simulated, atol=1e-10
        )

    def test_simulate_a_user_defined_state(self):
        psi = np.zeros(16)
        psi[[0, 15]] = 1 / np.sqrt(2)
        np.testing.assert_allclose(
            _GhzState().compute_pauli_expectations(_PAULIS, 4),
            _expectations_in(psi),
            atol=1e-10,
        )

    @pytest.mark.parametrize(
        "state, expected",
        [(SuperpositionState(), [1.0, 0.0, 0.0]), (_GhzState(), [1.0, 0.0, 1.0])],
        ids=["product", "simulated"],
    )
    def test_wide_registers(self, state, expected):
        np.testing.assert_allclose(
            state.compute_pauli_expectations(_WIDE_PAULIS, 70), expected, atol=1e-10
        )


def _apply_edge_by_edge(edges, n_qubits, beta):
    """One XY mixer layer as the circuit applies it: a product over the edges."""
    layer = np.eye(2**n_qubits)
    for edge in edges:
        coupling = xy_mixer([edge], n_qubits=n_qubits).to_matrix()
        layer = scipy.linalg.expm(-1j * beta * coupling) @ layer
    return layer


class TestBlockXYMixer:
    @pytest.mark.parametrize(
        "block_size, n_blocks, wires, connectivity, expected",
        [
            (
                3,
                2,
                range(6),
                "complete",
                [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)],
            ),
            (
                4,
                1,
                [7, 5, 2, 0],
                "round_robin",
                [(7, 5), (2, 0), (7, 2), (5, 0), (7, 0), (5, 2)],
            ),
            (3, 2, range(6), "path", [(0, 1), (1, 2), (3, 4), (4, 5)]),
            (3, 2, range(6), "ring", [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]),
            (4, 1, range(4), "ring", [(0, 1), (1, 2), (2, 3), (3, 0)]),
            (2, 2, range(4), "ring", [(0, 1), (2, 3)]),
            (3, 1, [5, 2, 7], "ring", [(5, 2), (2, 7), (7, 5)]),
        ],
    )
    def test_edges_follow_wire_order(
        self, block_size, n_blocks, wires, connectivity, expected
    ):
        assert (
            build_block_xy_mixer_edges(block_size, n_blocks, wires, connectivity)
            == expected
        )

    def test_wrong_wire_count_raises(self):
        with pytest.raises(ValueError, match="Expected 6 wires"):
            build_block_xy_mixer_edges(3, 2, [0, 1, 2])

    @pytest.mark.parametrize("block_size", [1, 2, 3, 4, 5, 8])
    def test_round_robin_reorders_complete_into_disjoint_rounds(self, block_size):
        wires = range(block_size)
        edges = build_block_xy_mixer_edges(block_size, 1, wires, "round_robin")
        assert sorted(edges) == build_block_xy_mixer_edges(block_size, 1, wires)
        pairs_per_round = block_size // 2
        for start in range(0, len(edges), max(pairs_per_round, 1)):
            round_edges = edges[start : start + pairs_per_round]
            assert len(set(itertools.chain(*round_edges))) == 2 * pairs_per_round

    @pytest.mark.parametrize("block_size", [4, 6])
    def test_round_robin_layer_keeps_the_w_state(
        self, block_size, default_test_simulator
    ):
        wires = range(block_size)
        edges = build_block_xy_mixer_edges(block_size, 1, wires, "round_robin")
        w_state = default_test_simulator.statevector(WState(block_size, 1).build(wires))
        evolved = _apply_edge_by_edge(edges, block_size, 0.7) @ w_state
        assert abs(np.vdot(w_state, evolved)) == pytest.approx(1.0)

    def test_round_robin_layer_is_exact_for_one_hot_blocks_of_four(self):
        edges = build_block_xy_mixer_edges(4, 1, range(4), "round_robin")
        exact = scipy.linalg.expm(-0.7j * xy_mixer(edges).to_matrix())
        one_hot = [1, 2, 4, 8]
        np.testing.assert_allclose(
            _apply_edge_by_edge(edges, 4, 0.7)[:, one_hot],
            exact[:, one_hot],
            atol=1e-12,
        )

    @pytest.mark.parametrize("block_size, n_blocks, t", [(3, 1, 1.5), (3, 2, 2.0)])
    def test_preserves_one_hot_subspace(
        self, block_size, n_blocks, t, default_test_simulator
    ):
        """The XY mixer evolving a W-state keeps all amplitude in the
        per-block one-hot subspace (each block has exactly one excitation).
        With ``n_blocks=1`` this is the plain single-block one-hot case."""
        wires = list(range(block_size * n_blocks))
        n = len(wires)

        mixer = xy_mixer(build_block_xy_mixer_edges(block_size, n_blocks, wires))

        qc = WState(block_size, n_blocks).build(wires)
        evolve = scipy.linalg.expm(-1j * t * mixer.to_matrix())
        probs = np.abs(evolve @ default_test_simulator.statevector(qc)) ** 2

        total_valid = sum(
            probs[idx]
            for idx in range(2**n)
            if all(
                sum(
                    int(bit)
                    for bit in format(idx, f"0{n}b")[b * block_size :][:block_size]
                )
                == 1
                for b in range(n_blocks)
            )
        )
        assert total_valid == pytest.approx(1.0, abs=1e-10)


class TestTimeEvolutionCustomInitialState:
    """Test that TimeEvolution accepts and uses custom string initial states."""

    def test_custom_string_10_behaves_like_swapped_ones(self, make_time_evolution):
        """H=Z₀+Z₁ with initial_state='10' is an eigenstate, so P(10)≈1."""
        te = make_time_evolution(time=0.5, initial_state=CustomPerQubitState("10"))
        te.run()
        assert te.results.get("10", 0.0) >= 0.95

    def test_custom_string_plus_minus(self, make_time_evolution):
        """'+-' prepares |+⟩|−⟩; both qubits are X-eigenstates, so the Z-basis
        readout is uniform over all four bitstrings (the Z-diagonal evolution
        leaves those probabilities unchanged)."""
        te = make_time_evolution(time=0.1, initial_state=CustomPerQubitState("+-"))
        te.run()
        for bitstring in ("00", "01", "10", "11"):
            assert te.results.get(bitstring, 0.0) == pytest.approx(0.25, abs=0.025)


def test_qaoa_accepts_custom_string_initial_state(
    default_test_simulator, default_optimizer
):
    """QAOA accepts a ``CustomPerQubitState`` and stores it as its initial state."""
    qaoa = QAOA(
        MaxCutProblem(nx.Graph([(0, 1)])),
        initial_state=CustomPerQubitState("00"),
        optimizer=default_optimizer,
        backend=default_test_simulator,
    )
    assert isinstance(qaoa.initial_state, CustomPerQubitState)


class TestVQEInitialState:
    """Test that VQE accepts and uses the initial_state parameter."""

    def test_initial_state_default_is_zeros(self, make_vqe):
        assert isinstance(make_vqe().initial_state, ZerosState)

    def test_initial_state_superposition_runs(self, make_vqe):
        vqe = make_vqe(initial_state=SuperpositionState(), max_iterations=1)
        vqe.run()
        assert len(vqe.losses_history) == 1

    def test_chemistry_ansatz_warns(self, make_vqe):
        with pytest.warns(UserWarning, match="chemistry ansatz"):
            # ansatz=None selects the default chemistry ansatz, which warns when
            # paired with an explicit initial_state.
            make_vqe(ansatz=None, initial_state=SuperpositionState(), n_electrons=1)
