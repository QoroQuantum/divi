# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""QAOA mixer and driver Hamiltonian builders backed by ``SparsePauliOp``."""

import itertools
from collections.abc import Iterable, Sequence
from numbers import Integral

import networkx as nx
from qiskit.quantum_info import SparsePauliOp

# ---------------------------------------------------------------------------
# Big-endian Pauli-label builders for ``SparsePauliOp.from_list``.
# Position ``n_qubits - 1 - qubit`` in the label corresponds to qubit ``qubit``.
# ---------------------------------------------------------------------------


def build_single_pauli_label(n_qubits: int, qubit: int, pauli: str) -> str:
    """Big-endian label with ``pauli`` at ``qubit`` and ``I`` elsewhere."""
    label = ["I"] * n_qubits
    label[n_qubits - 1 - qubit] = pauli
    return "".join(label)


def build_two_pauli_label(n_qubits: int, left: int, right: int, pauli: str) -> str:
    """Big-endian label with ``pauli`` at both ``left`` and ``right`` qubits."""
    label = ["I"] * n_qubits
    label[n_qubits - 1 - left] = pauli
    label[n_qubits - 1 - right] = pauli
    return "".join(label)


def build_multi_pauli_label(
    n_qubits: int, qubit_paulis: Sequence[tuple[int, str]]
) -> str:
    """Big-endian label with the given ``(qubit, pauli)`` assignments."""
    label = ["I"] * n_qubits
    for qubit, pauli in qubit_paulis:
        label[n_qubits - 1 - qubit] = pauli
    return "".join(label)


def _validate_int_nodes(nodes: Iterable[int], builder: str) -> None:
    """Raise if any node is not a non-negative integer."""
    for node in nodes:
        if not isinstance(node, Integral) or isinstance(node, bool):
            raise TypeError(f"{builder} requires integer qubit nodes.")
        if node < 0:
            raise ValueError(f"{builder} requires non-negative qubit nodes.")


def _resolve_edges_nodes_and_width(
    graph: nx.Graph | Iterable[tuple[int, int]],
    n_qubits: int | None,
    builder: str,
) -> tuple[list[tuple[int, int]], set[int], int]:
    """Return ``(edges, nodes, n_qubits)`` for a graph or edge iterable."""
    nodes: set[int]
    if isinstance(graph, nx.Graph):
        edges = list(graph.edges())
        nodes = set(graph.nodes())  # type: ignore[bad-assignment]
    else:
        edges = list(graph)
        nodes = {n for edge in edges for n in edge}
    _validate_int_nodes(nodes, builder)
    edges = [(int(left), int(right)) for left, right in edges]
    nodes = {int(node) for node in nodes}

    inferred = max(nodes, default=-1) + 1
    n_qubits = inferred if n_qubits is None else n_qubits
    if n_qubits < inferred:
        raise ValueError("n_qubits is smaller than the largest graph node.")
    return edges, nodes, n_qubits


def x_mixer(n_qubits: int) -> SparsePauliOp:
    """Return the standard QAOA X mixer ``sum_i X_i``.

    Raises:
        ValueError: If ``n_qubits`` is negative.
    """
    if n_qubits < 0:
        raise ValueError("n_qubits must be non-negative.")
    return SparsePauliOp.from_list(
        [
            (build_single_pauli_label(n_qubits, qubit, "X"), 1.0)
            for qubit in range(n_qubits)
        ],
        num_qubits=n_qubits,
    )


def xy_mixer(
    graph: nx.Graph | Iterable[tuple[int, int]], *, n_qubits: int | None = None
) -> SparsePauliOp:
    """Return the XY mixer ``0.5 * sum_(i,j) (X_i X_j + Y_i Y_j)``.

    The graph nodes must be integer qubit indices. Terms follow the edge
    order, XX then YY per edge. ``n_qubits`` may be provided to preserve
    isolated trailing qubits.

    Raises:
        TypeError: If a graph node is not an integer.
        ValueError: If a graph node is negative or ``n_qubits`` is smaller
            than the largest node requires.
    """
    edges, _, n_qubits = _resolve_edges_nodes_and_width(graph, n_qubits, "xy_mixer")
    return SparsePauliOp.from_list(
        [
            (build_two_pauli_label(n_qubits, left, right, pauli), 0.5)
            for (left, right), pauli in itertools.product(edges, "XY")
        ],
        num_qubits=n_qubits,
    )


def bit_driver(n_qubits: int, b: int) -> SparsePauliOp:
    """Bit-driver Hamiltonian ``(-1)^(b+1) * sum_i Z_i``.

    ``b=1`` returns ``+sum_i Z_i`` (rewards bitstrings with majority 1s);
    ``b=0`` returns ``-sum_i Z_i`` (rewards bitstrings with majority 0s).

    Raises:
        ValueError: If ``b`` is not 0 or 1, or ``n_qubits`` is negative.
    """
    if b not in (0, 1):
        raise ValueError(f"'b' must be either 0 or 1, got {b}")
    if n_qubits < 0:
        raise ValueError("n_qubits must be non-negative.")
    coeff = 1.0 if b == 1 else -1.0
    return SparsePauliOp.from_list(
        [
            (build_single_pauli_label(n_qubits, qubit, "Z"), coeff)
            for qubit in range(n_qubits)
        ],
        num_qubits=n_qubits,
    )


def edge_driver(
    graph: nx.Graph | Iterable[tuple[int, int]],
    reward: Sequence[str],
    *,
    n_qubits: int | None = None,
) -> SparsePauliOp:
    """Edge-driver Hamiltonian rewarding edges whose endpoints match ``reward``.

    Mirrors the formulations in
    `pennylane.qaoa.cost.edge_driver
    <https://docs.pennylane.ai/en/stable/code/api/pennylane.qaoa.cost.edge_driver.html>`__:

    * ``reward`` ⊆ ``{"00","01","10","11"}``; ``"01"`` and ``"10"`` are
      treated as the undirected pair (must appear together or not at all).
    * ``len(reward) ∈ {0, 4}`` reduces to a constant identity term.
    * Otherwise the difference between rewarded and penalised energies is
      always ``1``.

    The graph nodes must be integer qubit indices. ``n_qubits`` may be
    provided to preserve isolated trailing qubits.

    Raises:
        TypeError: If a graph node is not an integer.
        ValueError: If ``reward`` has an entry outside the four 2-bit
            bitstrings or holds only one of ``"01"`` and ``"10"``, a graph node
            is negative, or ``n_qubits`` is smaller than the largest node
            requires.
    """
    allowed = {"00", "01", "10", "11"}
    bad = [e for e in reward if e not in allowed]
    if bad:
        raise ValueError(
            f"Encountered invalid entry in 'reward', expected 2-bit "
            f"bitstrings; got {bad}."
        )
    if ("01" in reward) ^ ("10" in reward):
        raise ValueError(
            "'reward' cannot contain either '10' or '01' alone; must contain "
            "neither or both."
        )

    edges, nodes, n_qubits = _resolve_edges_nodes_and_width(
        graph, n_qubits, "edge_driver"
    )

    # Constant Hamiltonian (no preference).
    if len(reward) == 0 or len(reward) == 4:
        return SparsePauliOp.from_list(
            [(build_single_pauli_label(n_qubits, qubit, "I"), 1.0) for qubit in nodes],
            num_qubits=n_qubits,
        )

    # Collapse undirected edges by removing "01" duplicate.
    canonical = list(set(reward) - {"01"})
    sign = -1.0
    if len(canonical) == 2:
        canonical = list({"00", "10", "11"} - set(canonical))
        sign = 1.0
    selector = canonical[0]

    terms: list[tuple[str, float]] = []
    for left, right in edges:
        zz = build_two_pauli_label(n_qubits, left, right, "Z")
        zl = build_single_pauli_label(n_qubits, left, "Z")
        zr = build_single_pauli_label(n_qubits, right, "Z")
        if selector == "00":
            terms.extend([(zz, 0.25 * sign), (zl, 0.25 * sign), (zr, 0.25 * sign)])
        elif selector == "10":
            terms.append((zz, -0.5 * sign))
        elif selector == "11":
            terms.extend([(zz, 0.25 * sign), (zl, -0.25 * sign), (zr, -0.25 * sign)])

    return SparsePauliOp.from_list(terms, num_qubits=n_qubits)


_MAX_BIT_FLIP_DEGREE = 16


def bit_flip_mixer(graph: nx.Graph, b: int) -> SparsePauliOp:
    """Bit-flip mixer over ``graph`` (per Hadfield et al. 2019).

    For each vertex ``v`` with neighbour set ``N(v)`` of degree ``d(v)``:

    .. math::
        \\frac{1}{2^{d(v)}} X_v \\prod_{w \\in N(v)} (I + (-1)^b Z_w)

    expanded into ``2^{d(v)}`` Pauli terms per vertex.

    The graph nodes must be non-negative integer qubit indices.

    Raises:
        ValueError: If a vertex has more than ``16`` neighbours, which would
            expand into more than ``2^16`` Pauli terms for that vertex.
    """
    if b not in (0, 1):
        raise ValueError(f"'b' must be either 0 or 1, got {b}")
    if not isinstance(graph, nx.Graph):
        raise TypeError("bit_flip_mixer requires a networkx.Graph.")
    nodes = list(graph.nodes())
    _validate_int_nodes(nodes, "bit_flip_mixer")
    for vertex, degree in graph.degree():
        if degree > _MAX_BIT_FLIP_DEGREE:
            raise ValueError(
                f"Vertex {vertex} has {degree} neighbours; its bit-flip mixer "
                f"would expand into 2**{degree} Pauli terms. Problems apply this "
                "mixer as gates through QAOAProblem.apply_mixer instead."
            )

    n_qubits = (int(max(nodes)) + 1) if nodes else 0
    sign = 1.0 if b == 0 else -1.0
    terms: list[tuple[str, float]] = []
    for vertex in nodes:
        neighbours = list(graph.neighbors(vertex))
        degree = len(neighbours)
        scale = 0.5**degree
        # Each neighbour contributes either I or sign*Z.
        for choice in itertools.product([(None, 1.0), ("Z", sign)], repeat=degree):
            qubit_paulis: list[tuple[int, str]] = [(int(vertex), "X")]
            coeff = scale
            for neighbour, (op, sgn) in zip(neighbours, choice):
                coeff *= sgn
                if op is not None:
                    qubit_paulis.append((int(neighbour), op))
            terms.append((build_multi_pauli_label(n_qubits, qubit_paulis), coeff))

    return SparsePauliOp.from_list(terms, num_qubits=n_qubits)
