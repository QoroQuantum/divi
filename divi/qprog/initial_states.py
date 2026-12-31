# SPDX-FileCopyrightText: 2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Initial-state preparation and block-mixer utilities.

Provides an :class:`InitialState` base class and concrete implementations
consumed by QAOA, VQE and TimeEvolution, and recommended by problems through
``recommended_initial_state``.

Class-based API (preferred)::

    state = WState(block_size=3, n_blocks=4)
    sub_qc = state.build(wires=range(12))

Pass instances directly to algorithm constructors (e.g. ``initial_state=WState(3, 4)``).
"""

import itertools
from abc import ABC, abstractmethod
from typing import ClassVar, Literal, Sequence

import numpy as np
import numpy.typing as npt
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import PauliList

from divi.backends import MaestroConfig, MaestroSimulator

__all__ = [
    "CustomPerQubitState",
    "DickeState",
    "InitialState",
    "OnesState",
    "SuperpositionState",
    "WState",
    "ZerosState",
]

# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------


class InitialState(ABC):
    """Abstract base class for initial quantum state preparation.

    Subclasses implement :meth:`build` to return a :class:`~qiskit.circuit.QuantumCircuit`
    of size ``len(wires)`` that prepares the desired state. Qubit ``i`` of
    the returned circuit corresponds positionally to ``wires[i]`` — the
    ``wires`` argument exists purely to let callers communicate domain-level
    labels (e.g. graph node names) that subclasses may need for length /
    shape validation.
    """

    @abstractmethod
    def build(self, wires: Sequence) -> QuantumCircuit:
        """Return a state-preparation circuit on ``len(wires)`` qubits.

        Args:
            wires: Ordered sequence of wire labels (qubit ``i`` ↔ ``wires[i]``).
                May contain non-integer labels (e.g. graph node names);
                only the *length* and ordering matter for circuit emission.

        Returns:
            A :class:`~qiskit.circuit.QuantumCircuit` with ``len(wires)`` qubits.
        """

    @property
    def name(self) -> str:
        """Human-readable name of the initial state."""
        return self.__class__.__name__

    def product_masks(
        self, n_qubits: int
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]] | None:
        """For a product of single-qubit ``Z`` and ``X`` eigenstates, which
        qubits are in a ``Z`` eigenstate and which in the ``-1`` eigenstate of
        their axis; ``None`` for any other state."""
        return None

    def compute_pauli_expectations(
        self, terms: PauliList, n_qubits: int
    ) -> npt.NDArray[np.floating]:
        """Expectation value of each Pauli string in ``terms`` in this state
        on ``n_qubits`` qubits.

        Simulates :meth:`build` with Maestro's matrix-product-state simulator,
        so wide registers work too; product states use a closed form instead.

        Args:
            terms: Pauli strings without phase, qubit ``i`` being column ``i``
                (e.g. ``SparsePauliOp.paulis``).
            n_qubits: Width of the register the state is prepared on.

        Returns:
            One expectation value per string in ``terms``.

        Raises:
            RuntimeError: If Maestro returns no expectation values.
        """
        if len(terms) == 0:
            return np.zeros(0)
        # Maestro reads qubit 0 leftmost; Qiskit labels put it rightmost.
        labels = [label[::-1] for label in terms.to_labels()]
        simulator = MaestroSimulator(
            maestro_config=MaestroConfig(simulation_type="MatrixProductState")
        )
        try:
            result = simulator.submit_circuits(
                {"initial_state": self.build(range(n_qubits))},
                ham_ops=";".join(dict.fromkeys(labels)),
            )
        finally:
            simulator.close()
        if result.results is None:
            raise RuntimeError("Maestro returned no expectation values.")
        values = result.results[0]["results"]
        return np.array([values[label] for label in labels], dtype=float)


class _ProductState(InitialState):
    """A state whose qubit ``i`` is ``'0'``, ``'1'``, ``'+'`` or ``'-'``."""

    _char: ClassVar[str]
    """The character of every qubit, for states that are the same on all."""

    def _state_string(self, n_qubits: int) -> str:
        """One character per qubit, qubit ``i`` first."""
        return self._char * n_qubits

    def build(self, wires: Sequence) -> QuantumCircuit:
        qc = QuantumCircuit(len(wires))
        for qubit, char in enumerate(self._state_string(len(wires))):
            if char in "1-":
                qc.x(qubit)
            if char in "+-":
                qc.h(qubit)
        return qc

    def product_masks(
        self, n_qubits: int
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        chars = np.array(list(self._state_string(n_qubits)))
        return np.isin(chars, ("0", "1")), np.isin(chars, ("1", "-"))

    def compute_pauli_expectations(
        self, terms: PauliList, n_qubits: int
    ) -> npt.NDArray[np.floating]:
        along_z, flipped = self.product_masks(n_qubits)
        # A string has a non-zero value only if it is I or Z on the 0/1 qubits
        # and I or X on the ± qubits; each Z on 1 and X on − flips its sign.
        vanishes = np.any(terms.x & along_z, axis=1) | np.any(
            terms.z & ~along_z, axis=1
        )
        odd = np.count_nonzero((terms.x | terms.z) & flipped, axis=1) % 2
        return np.where(vanishes, 0.0, 1.0 - 2.0 * odd)


# ---------------------------------------------------------------------------
# Concrete implementations
# ---------------------------------------------------------------------------


class ZerosState(_ProductState):
    r"""Computational basis state \|00…0⟩ (no gates needed)."""

    _char = "0"


class OnesState(_ProductState):
    r"""All-ones state \|11…1⟩ via PauliX on every qubit."""

    _char = "1"


class SuperpositionState(_ProductState):
    """Equal superposition via Hadamard on every qubit."""

    _char = "+"


class CustomPerQubitState(_ProductState):
    """Per-qubit state from a string of ``'0'``, ``'1'``, ``'+'``, ``'-'``.

    Args:
        state_string: One character per qubit; the leftmost character is
            qubit 0, the opposite of Qiskit's bitstring labels.
            ``'0'`` → nothing, ``'1'`` → PauliX,
            ``'+'`` → Hadamard, ``'-'`` → PauliX then Hadamard.

    Raises:
        ValueError: If ``state_string`` is empty or holds another character,
            or, when the state is built, its length differs from the wire count.
    """

    _VALID_CHARS = frozenset("01+-")

    def __init__(self, state_string: str):
        if not state_string or not all(c in self._VALID_CHARS for c in state_string):
            raise ValueError(
                f"state_string must be non-empty and contain only '0', '1', '+', '-', "
                f"got {state_string!r}"
            )
        self.state_string = state_string

    def _state_string(self, n_qubits: int) -> str:
        if n_qubits != len(self.state_string):
            raise ValueError(
                f"state_string length ({len(self.state_string)}) "
                f"must match wire count ({n_qubits})."
            )
        return self.state_string


class WState(InitialState):
    r"""Product of W-states on contiguous qubit blocks.

    Prepares a uniform superposition over one-hot basis states within
    each block::

        |s₀⟩ = |W_{block_size}⟩^{⊗ n_blocks}

    where \|W_n⟩ = (\|10…0⟩ + \|01…0⟩ + … + \|00…1⟩) / √n.

    Useful as the initial state for any one-hot encoded problem
    (routing, assignment, scheduling, graph colouring, etc.).

    Args:
        block_size: Number of qubits per block (≥ 1).
        n_blocks: Number of blocks (≥ 1).

    Raises:
        ValueError: If ``block_size`` or ``n_blocks`` is less than 1, or at
            build time if the wire count is not ``block_size * n_blocks``.
    """

    def __init__(self, block_size: int, n_blocks: int):
        if block_size < 1:
            raise ValueError(f"block_size must be ≥ 1, got {block_size}.")
        if n_blocks < 1:
            raise ValueError(f"n_blocks must be ≥ 1, got {n_blocks}.")
        self.block_size = block_size
        self.n_blocks = n_blocks

    def build(self, wires: Sequence) -> QuantumCircuit:
        """Prepare W-states on each block of qubits.

        Args:
            wires: Must have length ``block_size * n_blocks``.

        Returns:
            A :class:`~qiskit.circuit.QuantumCircuit` with ``block_size * n_blocks`` qubits.
        """
        n_wires = len(wires)
        expected = self.block_size * self.n_blocks
        if n_wires != expected:
            raise ValueError(
                f"Expected {expected} wires ({self.block_size} × {self.n_blocks}), "
                f"got {n_wires}."
            )
        qc = QuantumCircuit(n_wires)
        for b in range(self.n_blocks):
            start = b * self.block_size
            self._w_state(qc, list(range(start, start + self.block_size)))
        return qc

    @staticmethod
    def _w_state(qc: QuantumCircuit, qubits: Sequence[int]) -> None:
        """CRY + CNOT ladder for a single W-state on the given qubits."""
        n = len(qubits)
        qc.x(qubits[0])
        for k in range(n - 1):
            angle = 2 * np.arccos(np.sqrt(1.0 / (n - k)))
            qc.cry(angle, qubits[k], qubits[k + 1])
            qc.cx(qubits[k + 1], qubits[k])


class DickeState(InitialState):
    r"""Dicke state: uniform superposition over bitstrings of fixed Hamming weight.

    Prepares :math:`|D^n_k\rangle` deterministically with the construction of
    Bärtschi and Eidenbenz (`arXiv:1904.07358 <https://arxiv.org/abs/1904.07358>`_),
    using :math:`O(nk)` gates. An XY mixer conserves Hamming weight, so QAOA
    started from this state stays in the weight-:math:`k` subspace of those
    wires.

    Args:
        hamming_weight: Number of ones :math:`k` in every basis state.
        n_qubits: Number of leading wires that carry the Dicke state. Any
            remaining wires are put in equal superposition, the starting state
            QAOA uses for wires driven by an X mixer. Defaults to all wires.

    Raises:
        ValueError: If ``hamming_weight`` is negative or ``n_qubits`` is less
            than 1, or at build time if ``hamming_weight`` exceeds ``n_qubits``
            or ``n_qubits`` exceeds the wire count.
    """

    def __init__(self, hamming_weight: int, n_qubits: int | None = None):
        if hamming_weight < 0:
            raise ValueError(f"hamming_weight must be ≥ 0, got {hamming_weight}.")
        if n_qubits is not None and n_qubits < 1:
            raise ValueError(f"n_qubits must be ≥ 1, got {n_qubits}.")
        self.hamming_weight = hamming_weight
        self.n_qubits = n_qubits

    def build(self, wires: Sequence) -> QuantumCircuit:
        n_wires = len(wires)
        n = n_wires if self.n_qubits is None else self.n_qubits
        k = self.hamming_weight
        if n > n_wires:
            raise ValueError(f"n_qubits ({n}) exceeds the wire count ({n_wires}).")
        if k > n:
            raise ValueError(f"hamming_weight ({k}) exceeds n_qubits ({n}).")

        qc = QuantumCircuit(n_wires)
        for q in range(n - k, n):
            qc.x(q)
        if 0 < k < n:
            for m in range(n, k, -1):
                self._split_and_cyclic_shift(qc, m, k)
            for m in range(k, 1, -1):
                self._split_and_cyclic_shift(qc, m, m - 1)
        for q in range(n, n_wires):
            qc.h(q)
        return qc

    @staticmethod
    def _split_and_cyclic_shift(qc: QuantumCircuit, m: int, length: int) -> None:
        """SCS_{m,length} on qubits ``m-length-1 … m-1``."""
        theta = 2 * np.arccos(np.sqrt(1 / m))
        qc.cx(m - 2, m - 1)
        qc.cry(theta, m - 1, m - 2)
        qc.cx(m - 2, m - 1)
        for i in range(2, length + 1):
            a, b, t = m - i - 1, m - i, m - 1
            theta = 2 * np.arccos(np.sqrt(i / m))
            qc.cx(a, t)
            # Doubly-controlled RY on ``a`` (controls ``t``, ``b``) from CRY and CX.
            qc.cry(theta / 2, b, a)
            qc.cx(t, b)
            qc.cry(-theta / 2, b, a)
            qc.cx(t, b)
            qc.cry(theta / 2, t, a)
            qc.cx(a, t)


# ---------------------------------------------------------------------------
# Block-XY mixer edges (for use with ``xy_mixer``)
# ---------------------------------------------------------------------------


def _round_robin_pairs(n: int) -> list[tuple[int, int]]:
    """Return all pairs of ``range(n)`` in rounds of disjoint pairs.

    This is the circle method for round-robin tournaments: position 0 stays in
    place and the others rotate. With an odd ``n``, one position sits out each
    round. For ``n = 3`` the order is lexicographic.
    """
    size = n + n % 2
    circle = [0, *range(2, size), 1]
    pairs = []
    for _ in range(size - 1):
        for i, j in zip(circle, reversed(circle[size // 2 :])):
            if max(i, j) < n:
                pairs.append((min(i, j), max(i, j)))
        circle = [0, *circle[2:], circle[1]]
    return pairs


def build_block_xy_mixer_edges(
    block_size: int,
    n_blocks: int,
    wires: Sequence[int],
    connectivity: Literal["complete", "round_robin", "path", "ring"] = "complete",
) -> list[tuple[int, int]]:
    """Build the ordered edge list of a block-XY mixer.

    Each edge is an XY coupling between two qubits of the same block. Pass the
    result to :func:`~divi.hamiltonians.xy_mixer` to obtain the mixer
    Hamiltonian as a :class:`~qiskit.quantum_info.SparsePauliOp`; its terms,
    and so the gates of one mixer layer, follow the edge order. Pass
    ``n_qubits`` there too when a block of one qubit leaves wires without
    edges.

    Args:
        block_size: Qubits per block (≥ 2 for mixing to occur).
        n_blocks: Number of blocks.
        wires: Must have length ``block_size * n_blocks``.
        connectivity: Intra-block coupling pattern.

            * ``"complete"`` (default) — all-to-all edges within each
              block, in lexicographic order of wire position.  Matches the
              CE-QAOA mixer from
              `arXiv:2511.14296 <https://arxiv.org/abs/2511.14296>`_
              and provides a constant spectral gap on the
              one-excitation sector.
            * ``"round_robin"`` — the edges of ``"complete"`` in rounds of
              disjoint pairs, for blocks with one excitation. Applied edge
              by edge, a mixer layer then keeps the W state
              (:class:`WState`) for an even ``block_size``, and equals the
              exponential of the whole mixer for blocks of four. With half
              of each block excited, ``"complete"`` is closer to that
              exponential.
            * ``"path"`` — nearest-neighbour (linear chain) edges
              within each block, ``(w0, w1), (w1, w2), …``.  Uses O(n) terms
              instead of O(n²), which may be preferable on hardware with
              limited connectivity, at the cost of a weaker spectral gap.
            * ``"ring"`` — the path closed into a cycle, ``(w0, w1), (w1, w2),
              …, (w_{n-1}, w0)`` (a path for blocks of two qubits), the order
              the Qoro characterisation service applies its XY ring mixer in.
              Uses O(n) terms, like ``"path"``, while connecting the ends of
              each block. Every connectivity conserves Hamming weight within
              each block; ``"complete"`` and ``"round_robin"`` have every
              Dicke state (:class:`DickeState`) as an eigenstate, ``"path"``
              and ``"ring"`` in general do not.

    Returns:
        Edges ``(left, right)`` of wires, block by block.
    """
    wires = list(wires)
    expected = block_size * n_blocks
    if len(wires) != expected:
        raise ValueError(
            f"Expected {expected} wires ({block_size} × {n_blocks}), got {len(wires)}."
        )

    edges: list[tuple[int, int]] = []
    for b in range(n_blocks):
        block_wires = wires[b * block_size : (b + 1) * block_size]
        if connectivity == "complete":
            edges.extend(itertools.combinations(block_wires, 2))
        elif connectivity == "round_robin":
            pairs = _round_robin_pairs(block_size)
            edges.extend((block_wires[i], block_wires[j]) for i, j in pairs)
        else:
            edges.extend(itertools.pairwise(block_wires))
            if connectivity == "ring" and len(block_wires) > 2:
                edges.append((block_wires[-1], block_wires[0]))
    return edges
