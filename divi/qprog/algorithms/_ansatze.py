# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Built-in QAOA / VQE ansätze.

Every ``Ansatz.build`` creates and returns a :class:`~qiskit.circuit.QuantumCircuit`.
``UCCSDAnsatz`` sources its excitations and Hartree-Fock reference from
``qiskit_nature`` (the ``chem`` extra), remapping that library's blocked spin
ordering onto Divi's interleaved one. The remaining chemistry ansätze
(``HartreeFockAnsatz``, ``QCCAnsatz``) enumerate their own excitations and
Hartree-Fock reference against the interleaved ordering.
"""

import inspect
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import combinations, pairwise
from numbers import Integral
from typing import Any, ClassVar, Literal
from warnings import warn

import numpy as np
import numpy.typing as npt
from qiskit.circuit import Gate, ParameterVector, QuantumCircuit
from qiskit.circuit.library import (
    RXGate,
    RXXGate,
    RYGate,
    RYYGate,
    RZGate,
    RZXGate,
    RZZGate,
    XXPlusYYGate,
)
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import Clifford, SparsePauliOp

from divi._optional import import_optional
from divi._warnings import find_outside_divi_stacklevel
from divi.circuits import MetaCircuit
from divi.hamiltonians._term_ops import _HALF_PI, _require_qiskit_num_qubits


def _require_trainable_params(n_params: int, ansatz_name: str) -> int:
    if n_params <= 0:
        raise ValueError(
            f"{ansatz_name} must define at least one trainable parameter. "
            "Parameter-free circuits are not supported."
        )
    return n_params


@dataclass(frozen=True)
class ElectronCounts:
    """Electron counts of the reference determinant a chemistry ansatz builds on.

    A :class:`~divi.qprog.algorithms.VQE` derives them from its
    :class:`~divi.qprog.problems.HamiltonianProblem` and passes them to the
    ansatz as ``reference``.

    Args:
        n_electrons: Total electron count.
        n_alpha: Spin-up electron count. Set together with ``n_beta``; with both
            unset, ``n_electrons`` splits evenly.
        n_beta: Spin-down electron count.
    """

    n_electrons: int
    n_alpha: int | None = None
    n_beta: int | None = None


def _require_balanced_spin(reference: ElectronCounts, ansatz_name: str) -> None:
    """Reject a spin-polarised reference by name."""
    if reference.n_alpha != reference.n_beta or reference.n_electrons % 2:
        raise ValueError(
            f"{ansatz_name} prepares a closed-shell reference, so it cannot "
            f"honour n_electrons={reference.n_electrons}, "
            f"n_alpha={reference.n_alpha}, n_beta={reference.n_beta}. Use "
            "UCCSDAnsatz or LUCJAnsatz for a spin-polarised reference."
        )


class Ansatz(ABC):
    """Abstract base class for all VQE ansätze."""

    @property
    def name(self) -> str:
        """Returns the human-readable name of the ansatz."""
        return self.__class__.__name__

    def __repr__(self) -> str:
        options = ", ".join(
            f"{key}={value!r}"
            for key, value in vars(self).items()
            if not key.startswith("_")
        )
        return f"{type(self).__name__}({options})"

    @abstractmethod
    def n_params_per_layer(
        self, n_qubits: int, reference: ElectronCounts | None = None
    ) -> int:
        """Returns the number of parameters required by the ansatz for one layer.

        Args:
            n_qubits: Number of qubits in the circuit.
            reference: Electron counts of the reference determinant. Only the
                chemistry ansätze read it.
        """
        raise NotImplementedError

    def parameter_frequencies(
        self, n_qubits: int, reference: ElectronCounts | None = None
    ) -> Sequence[tuple[float, int] | None]:
        """One layer's per-parameter ``(omega, order)``, derived from its gates.

        Override to declare tighter frequencies where the gates overstate them.
        A superset is safe; a missing frequency gives a wrong gradient.
        """
        weights = np.array(
            [ParameterVector("w", self.n_params_per_layer(n_qubits, reference))],
            dtype=object,
        )
        layer = self.build(weights, n_qubits=n_qubits, n_layers=1, reference=reference)
        return MetaCircuit(
            circuit_bodies=(((), circuit_to_dag(layer)),),
            parameters=tuple(weights.flatten()),
        ).parameter_frequencies

    @abstractmethod
    def build(
        self,
        params,
        n_qubits: int,
        n_layers: int,
        reference: ElectronCounts | None = None,
    ) -> QuantumCircuit:
        """
        Builds the ansatz circuit.

        Args:
            params: Parameter array for the ansatz.
            n_qubits (int): Number of qubits in the circuit.
            n_layers (int): Number of ansatz layers.
            reference: Electron counts of the reference determinant. Only the
                chemistry ansätze read it.

        Returns:
            QuantumCircuit: The ansatz circuit on ``n_qubits`` qubits.
        """
        raise NotImplementedError

    def transform_observable(self, observable: SparsePauliOp) -> SparsePauliOp:
        """``observable`` as measured on the state :meth:`build` prepares.

        Returned unchanged unless the ansatz prepares its state in a frame other
        than the problem's encoding.
        """
        return observable


class ReferenceStateAnsatz(Ansatz):
    """An ansatz whose circuit first prepares the reference determinant of the
    electron counts it is given, then acts on it."""

    #: Whether all-zero parameters leave the reference state unchanged and it is
    #: not a stationary point, so optimisation can start there.
    starts_at_reference_state: ClassVar[bool] = False

    def _require_reference(self, reference: ElectronCounts | None) -> ElectronCounts:
        """``reference``, or a ``ValueError`` naming this ansatz when it is missing.

        The ansatz cannot prepare its reference state or enumerate excitations
        without electron counts.
        """
        if reference is None:
            raise ValueError(
                f"{self.name} requires n_electrons: it builds excitations from a "
                "reference state, which needs the electron count. Set n_electrons "
                "on the program's HamiltonianProblem (MolecularProblem "
                "supplies it automatically)."
            )
        return reference

    def _occupied_qubits(self, n_qubits: int, reference: ElectronCounts) -> list[int]:
        """The reference determinant's occupied qubits, ascending: alpha
        electrons on even qubits, beta on odd."""
        _validate_reference_counts(
            reference.n_electrons, n_qubits, require_virtual=False
        )
        _, (n_alpha, n_beta) = _resolve_spin_counts(
            n_qubits,
            reference.n_electrons,
            reference.n_alpha,
            reference.n_beta,
            self.name,
        )
        return sorted([*range(0, 2 * n_alpha, 2), *range(1, 2 * n_beta, 2)])

    def _build_reference_state(
        self, n_qubits: int, reference: ElectronCounts
    ) -> QuantumCircuit:
        """The circuit preparing the reference determinant."""
        qc = QuantumCircuit(n_qubits)
        for qubit in self._occupied_qubits(n_qubits, reference):
            qc.x(qubit)
        return qc


class AmplitudeSeedError(ValueError):
    """The coupled-cluster amplitudes cannot be mapped onto the ansatz's parameters."""


class AmplitudeSeededAnsatz(ReferenceStateAnsatz):
    """An ansatz whose parameters correspond to coupled-cluster amplitudes, so a
    CCSD solution can seed them."""

    @abstractmethod
    def params_from_amplitudes(
        self,
        t1: tuple[np.ndarray, np.ndarray],
        t2: tuple[np.ndarray, np.ndarray, np.ndarray],
        n_qubits: int,
        reference: ElectronCounts,
        n_layers: int = 1,
    ) -> np.ndarray:
        """Parameters of ``n_layers`` layers realising unrestricted
        coupled-cluster amplitudes.

        Positional, so the amplitudes must be in the ansatz's orbitals. An
        ansatz may seed only the first layer; zero layers leave the state
        unchanged.

        Args:
            t1: ``(t1_alpha, t1_beta)`` in PySCF's UCCSD layout.
            t2: ``(t2_alpha_alpha, t2_alpha_beta, t2_beta_beta)`` in PySCF's UCCSD
                layout.
            n_qubits: Number of qubits in the circuit.
            reference: Electron counts of the reference determinant.
            n_layers: Layers to return parameters for.

        Returns:
            The parameters of all ``n_layers`` layers.

        Raises:
            AmplitudeSeedError: If the amplitudes cannot be mapped onto this
                ansatz's configuration.
        """
        raise NotImplementedError


# --- Template Ansätze ---


def _gate_n_params(gate_cls: type[Gate]) -> int:
    """Number of free parameters a Qiskit ``Gate`` class takes — i.e. the count
    of required positional args of its ``__init__`` (Qiskit encodes rotation
    angles as required positionals; see e.g. :class:`RXGate`, :class:`UGate`).
    """
    return sum(
        1
        for name, p in inspect.signature(gate_cls.__init__).parameters.items()
        if name != "self"
        and p.default is inspect.Parameter.empty
        and p.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )


def _gate_n_qubits(gate_cls: type[Gate]) -> int:
    """Qubit arity of a Qiskit ``Gate`` subclass via a zero-parameter probe."""
    probe = gate_cls(*([0.0] * _gate_n_params(gate_cls)))  # type: ignore[bad-argument-type]
    return probe.num_qubits


def _validate_gate_cls(
    cls,
    *,
    expected_qubits: int,
    role: str,
    example: str,
    expected_params: int | None = None,
) -> None:
    """Reject anything that is not a Qiskit ``Gate`` subclass of the right arity.

    If ``expected_params`` is provided, also reject gate classes whose
    ``__init__`` requires a different number of positional parameters.
    """
    if not (isinstance(cls, type) and issubclass(cls, Gate)):
        raise TypeError(
            f"{role} must be a Qiskit Gate subclass ({example}), got {cls!r}."
        )
    n_q = _gate_n_qubits(cls)
    if n_q != expected_qubits:
        raise ValueError(
            f"{role} must be a {expected_qubits}-qubit gate; "
            f"{cls.__name__} acts on {n_q} qubits."
        )
    if expected_params is not None:
        n_p = _gate_n_params(cls)
        if n_p != expected_params:
            raise ValueError(
                f"{role} must take {expected_params} parameters; "
                f"{cls.__name__} takes {n_p}."
            )


class GenericLayerAnsatz(Ansatz):
    """
    A flexible ansatz alternating single-qubit gates with optional entanglers.
    """

    _layout_fn: Callable[[int], Iterable[tuple[int, int]]]

    def __init__(
        self,
        gate_sequence: Sequence[type[Gate]],
        entangler: type[Gate] | None = None,
        entangling_layout: (
            Literal["linear", "brick", "circular", "all-to-all"]
            | Sequence[tuple[int, int]]
            | npt.NDArray[np.integer]
            | None
        ) = None,
    ):
        """
        Args:
            gate_sequence: Sequence of one-qubit Qiskit ``Gate`` subclasses
                (e.g., ``RYGate``, ``RZGate``).
            entangler: Two-qubit Qiskit ``Gate`` subclass (e.g., ``CXGate``,
                ``CZGate``). If None, no entanglement is applied.
            entangling_layout: Layout for the entangling layer ("linear",
                "brick", "circular", "all-to-all", or a sequence of qubit
                pairs). Defaults to "linear". Ignored, with a warning, when
                ``entangler`` is None.

        Raises:
            TypeError: If an entry of ``gate_sequence`` or ``entangler`` is
                not a Qiskit ``Gate`` subclass.
            ValueError: If a ``gate_sequence`` entry is not a one-qubit gate,
                ``entangler`` is not a parameter-free two-qubit gate, or
                ``entangling_layout`` is not one of the accepted forms.
        """
        for cls in gate_sequence:
            _validate_gate_cls(
                cls,
                expected_qubits=1,
                role="gate_sequence entries",
                example="e.g. RYGate, RZGate",
            )
        if entangler is not None:
            _validate_gate_cls(
                entangler,
                expected_qubits=2,
                role="entangler",
                example="e.g. CXGate, CZGate",
                expected_params=0,
            )
        self.gate_sequence = list(gate_sequence)
        self._gate_param_counts = [_gate_n_params(g) for g in self.gate_sequence]
        self.entangler = entangler

        if isinstance(entangling_layout, np.ndarray):
            if entangling_layout.ndim != 2 or entangling_layout.shape[1] != 2:
                raise ValueError(
                    "entangling_layout must be 'linear', 'brick', 'circular', "
                    "'all-to-all', or a Sequence of tuples of integers."
                )
            entangling_layout = list(map(tuple, entangling_layout.tolist()))

        self.entangling_layout = entangling_layout
        if entangler is None and entangling_layout is not None:
            warn(
                "`entangling_layout` provided but `entangler` is None.",
                stacklevel=find_outside_divi_stacklevel(),
            )
        match entangling_layout:
            case None | "linear":
                self.entangling_layout = "linear"
                self._layout_fn = lambda n_qubits: pairwise(range(n_qubits))
            case "brick":
                self._layout_fn = lambda n_qubits: [
                    (i, i + 1) for r in range(2) for i in range(r, n_qubits - 1, 2)
                ]
            case "circular":
                # On 2 qubits the wrap pair (1, 0) would repeat (0, 1).
                self._layout_fn = lambda n_qubits: zip(
                    range(n_qubits if n_qubits > 2 else n_qubits - 1),
                    [(i + 1) % n_qubits for i in range(n_qubits)],
                )
            case "all-to-all":
                self._layout_fn = lambda n_qubits: combinations(range(n_qubits), 2)
            case list() | tuple() as custom_layout:
                if not all(
                    isinstance(ent, tuple)
                    and len(ent) == 2
                    and all(
                        isinstance(qubit, Integral) and not isinstance(qubit, bool)
                        for qubit in ent
                    )
                    for ent in custom_layout
                ):
                    raise ValueError(
                        "entangling_layout must be 'linear', 'brick', 'circular', "
                        "'all-to-all', or a Sequence of tuples of integers."
                    )
                pairs = [(int(first), int(second)) for first, second in custom_layout]
                self._layout_fn = lambda _: list(pairs)
            case _:
                raise ValueError(
                    f"Unknown entangling_layout: {entangling_layout!r}. "
                    "Must be 'linear', 'brick', 'circular', 'all-to-all', or "
                    "a Sequence of (int, int) tuples."
                )

    def n_params_per_layer(
        self, n_qubits: int, reference: ElectronCounts | None = None
    ) -> int:
        """The parameters of every gate in ``gate_sequence``, on each qubit."""
        per_qubit = sum(self._gate_param_counts)
        return _require_trainable_params(per_qubit * n_qubits, self.name)

    def build(
        self,
        params,
        n_qubits: int,
        n_layers: int,
        reference: ElectronCounts | None = None,
    ) -> QuantumCircuit:
        qc = QuantumCircuit(n_qubits)
        gate_param_counts = self._gate_param_counts
        per_qubit = sum(gate_param_counts)

        params = np.asarray(params, dtype=object).reshape(n_layers, n_qubits, per_qubit)
        layout = list(self._layout_fn(n_qubits))

        for layer_idx in range(n_layers):
            layer_params = params[layer_idx]
            for q, qubit_params in enumerate(layer_params):
                idx = 0
                for gate_cls, n_p in zip(self.gate_sequence, gate_param_counts):
                    args = list(qubit_params[idx : idx + n_p])
                    qc.append(gate_cls(*args), [q])
                    idx += n_p

            if self.entangler is not None:
                for wire_a, wire_b in layout:
                    qc.append(self.entangler(), [wire_a, wire_b])  # type: ignore[call-arg]

        return qc


_BRICKWORK_ENTANGLERS = (RXXGate, RYYGate, RZZGate, RZXGate)


class BrickworkAnsatz(Ansatz):
    """The brickwork circuit of Sciorilli et al. (2025), used with PCE.

    Each layer applies an ``RX`` rotation to every qubit followed by the
    entangler on the pairs ``(0, 1), (2, 3), ...``; an ``RY`` rotation to
    every qubit followed by the entangler on ``(1, 2), (3, 4), ...``; and an
    ``RZ`` rotation to every qubit followed by the entangler on the first
    pairs again. Every gate has its own angle, so a layer on ``n`` qubits
    with ``e`` first and ``o`` second pairs has ``3n + 2e + o`` parameters.

    Args:
        entangler: Two-qubit Pauli rotation between neighbours: ``RXXGate``
            (the default), ``RYYGate``, ``RZZGate`` or ``RZXGate``.

    Raises:
        TypeError: If ``entangler`` is not one of those gates.
    """

    def __init__(self, entangler: type[Gate] = RXXGate):
        if entangler not in _BRICKWORK_ENTANGLERS:
            names = ", ".join(gate.__name__ for gate in _BRICKWORK_ENTANGLERS)
            raise TypeError(f"entangler must be one of {names}, got {entangler!r}.")
        self.entangler = entangler

    @staticmethod
    def _bricks(n_qubits: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """The first and second brick sublayers' qubit pairs."""
        first = [(q, q + 1) for q in range(0, n_qubits - 1, 2)]
        second = [(q, q + 1) for q in range(1, n_qubits - 1, 2)]
        return first, second

    def n_params_per_layer(
        self, n_qubits: int, reference: ElectronCounts | None = None
    ) -> int:
        """``3 * n_qubits`` rotations plus one angle per brick."""
        first, second = self._bricks(n_qubits)
        return _require_trainable_params(
            3 * n_qubits + 2 * len(first) + len(second), self.name
        )

    def build(
        self,
        params,
        n_qubits: int,
        n_layers: int,
        reference: ElectronCounts | None = None,
    ) -> QuantumCircuit:
        first, second = self._bricks(n_qubits)
        sublayers = (
            (RXGate, first),
            (RYGate, second),
            (RZGate, first),
        )
        params = np.asarray(params, dtype=object).reshape(n_layers, -1)
        qc = QuantumCircuit(n_qubits)
        for layer_params in params:
            angles = iter(layer_params)
            for rotation, pairs in sublayers:
                for q in range(n_qubits):
                    qc.append(rotation(next(angles)), [q])
                for pair in pairs:
                    qc.append(self.entangler(next(angles)), list(pair))
        return qc


def _emit_rx(qc: QuantumCircuit, theta, q: int) -> None:
    qc.rx(theta, q)


def _emit_ry(qc: QuantumCircuit, theta, q: int) -> None:
    qc.ry(theta, q)


def _emit_rz(qc: QuantumCircuit, theta, q: int) -> None:
    qc.rz(theta, q)


_QAOA_LOCAL_FIELDS: Mapping[
    type[Gate], Callable[[QuantumCircuit, object, int], None]
] = {
    RXGate: _emit_rx,
    RYGate: _emit_ry,
    RZGate: _emit_rz,
}


class QAOAAnsatz(Ansatz):
    """QAOA-style ansatz inspired by Killoran et al. (2020).

    Each of the ``L`` layers consists of a Hadamard encoding layer followed
    by a weight Hamiltonian:

    * for ``n_qubits == 1`` — a single local-field rotation;
    * for ``n_qubits == 2`` — one ``RZZ`` on the pair, then one local field
      per qubit (no wrap-around);
    * for ``n_qubits >= 3`` — ``RZZ`` gates on a closed ring (``i ↔ (i+1) %
      n``), then one local field per qubit.

    A trailing Hadamard layer is applied after the ``L``-th weight
    Hamiltonian. The default local field is ``RYGate``.

    Args:
        local_field: Single-qubit rotation used as the local field. Must be
            one of ``RXGate``, ``RYGate``, ``RZGate``. Defaults to ``RYGate``.
    """

    def __init__(self, local_field: type[Gate] = RYGate) -> None:
        if local_field not in _QAOA_LOCAL_FIELDS:
            raise ValueError(
                f"local_field must be one of RXGate, RYGate, RZGate; "
                f"got {local_field!r}."
            )
        self.local_field = local_field
        self._emit_local_field = _QAOA_LOCAL_FIELDS[local_field]

    def n_params_per_layer(
        self, n_qubits: int, reference: ElectronCounts | None = None
    ) -> int:
        """Per-layer parameter count.

        * ``n_qubits == 1`` → ``1`` (single local-field rotation)
        * ``n_qubits == 2`` → ``3`` (``RZZ`` + one local field per qubit)
        * ``n_qubits >= 3`` → ``2 * n_qubits`` (ring of ``RZZ`` + per-qubit local field)
        """
        if n_qubits == 1:
            n_params = 1
        elif n_qubits == 2:
            n_params = 3
        else:
            n_params = 2 * n_qubits
        return _require_trainable_params(n_params, QAOAAnsatz.__name__)

    def build(
        self,
        params,
        n_qubits: int,
        n_layers: int,
        reference: ElectronCounts | None = None,
    ) -> QuantumCircuit:
        """Build the QAOA ansatz circuit.

        Args:
            params: Flat parameter array of length
                ``n_layers * n_params_per_layer(n_qubits)``.
            n_qubits: Number of qubits.
            n_layers: Number of QAOA layers.
            reference: Unused.

        Returns:
            QuantumCircuit: Qiskit circuit implementing the QAOA ansatz.
        """
        per_layer = self.n_params_per_layer(n_qubits)
        layered = np.asarray(params, dtype=object).reshape(n_layers, per_layer)

        qc = QuantumCircuit(n_qubits)
        for layer in range(n_layers):
            # Encoding Hamiltonian: Hadamard on every qubit.
            for q in range(n_qubits):
                qc.h(q)
            # Weight Hamiltonian.
            weights = layered[layer]
            if n_qubits == 1:
                self._emit_local_field(qc, weights[0], 0)
            elif n_qubits == 2:
                _emit_pauli_rotation(qc, weights[0], {0: "Z", 1: "Z"})
                self._emit_local_field(qc, weights[1], 0)
                self._emit_local_field(qc, weights[2], 1)
            else:
                for q in range(n_qubits):
                    _emit_pauli_rotation(
                        qc, weights[q], {q: "Z", (q + 1) % n_qubits: "Z"}
                    )
                for q in range(n_qubits):
                    self._emit_local_field(qc, weights[n_qubits + q], q)

        # Trailing encoding layer.
        for q in range(n_qubits):
            qc.h(q)

        return qc


# --- Chemistry Ansätze ---


def _resolve_spin_counts(
    n_qubits: int,
    n_electrons: int,
    n_alpha: int | None,
    n_beta: int | None,
    ansatz_name: str,
) -> tuple[int, tuple[int, int]]:
    """Resolve ``(n_spatial_orbitals, (n_alpha, n_beta))`` for a reference state.

    With neither spin count given, the closed-shell split
    ``n_alpha = n_beta = n_electrons // 2`` is used, which requires an even
    ``n_electrons``.
    """
    if n_qubits % 2:
        raise ValueError(
            f"{ansatz_name} needs an even qubit count (two spin-orbitals per "
            f"spatial orbital); got n_qubits={n_qubits}."
        )
    n_spatial = n_qubits // 2

    if (n_alpha is None) != (n_beta is None):
        raise ValueError(
            f"{ansatz_name} needs n_alpha and n_beta together; got "
            f"n_alpha={n_alpha}, n_beta={n_beta}."
        )

    if n_alpha is None or n_beta is None:
        if n_electrons % 2:
            raise ValueError(
                f"{ansatz_name} cannot split {n_electrons} electrons into equal "
                "alpha/beta counts. Pass n_alpha and n_beta explicitly for a "
                "spin-imbalanced reference."
            )
        n_alpha = n_beta = n_electrons // 2
    elif n_alpha + n_beta != n_electrons:
        raise ValueError(
            f"{ansatz_name} got n_alpha={n_alpha} and n_beta={n_beta}, which sum "
            f"to {n_alpha + n_beta}, not n_electrons={n_electrons}."
        )

    for name, count in (("n_alpha", n_alpha), ("n_beta", n_beta)):
        if not 0 <= count <= n_spatial:
            raise ValueError(
                f"{ansatz_name} got {name}={count}, outside the range "
                f"[0, {n_spatial}] set by {n_qubits} qubits."
            )
    return n_spatial, (n_alpha, n_beta)


@cache
def _uccsd_template(
    n_spatial: int, n_particles: tuple[int, int]
) -> tuple[QuantumCircuit, tuple[tuple[tuple[int, ...], ...], ...]]:
    """``(ansatz, excitations)`` from qiskit-nature, in interleaved spin order.

    The circuit is built eagerly and copied into a plain ``QuantumCircuit``:
    qiskit-nature's ``BlueprintCircuit`` marks itself built before it finishes
    appending gates, so one left unbuilt can be read half-constructed from
    another worker thread. The result is cached and shared, so callers must
    compose or bind without mutating it.
    """
    mappers = import_optional(
        "qiskit_nature.second_q.mappers", extra="chem", capability="UCCSDAnsatz"
    )
    library = import_optional(
        "qiskit_nature.second_q.circuit.library", extra="chem", capability="UCCSDAnsatz"
    )

    # Interleaving must happen in the mapper: Jordan-Wigner parity strings are
    # built over the mapper's mode order, so permuting qubits afterwards leaves
    # each excitation's Z-string covering the wrong modes.
    mapper = mappers.InterleavedQubitMapper(mappers.JordanWignerMapper())

    blueprint = library.UCCSD(n_spatial, n_particles, mapper)
    blueprint.num_parameters  # force the lazy build
    excitations = tuple(blueprint.excitation_list or ())

    ansatz = QuantumCircuit(2 * n_spatial)
    ansatz.compose(blueprint, inplace=True)
    return ansatz, excitations


def uccsd_excitations(
    n_spatial: int, n_particles: tuple[int, int]
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """UCCSD excitation list, as ``(occupied, unoccupied)`` blocked indices.

    Positionally aligned with the ansatz's parameter vector.
    """
    return _uccsd_template(n_spatial, n_particles)[1]


class UCCSDAnsatz(AmplitudeSeededAnsatz):
    """
    Unitary Coupled Cluster Singles and Doubles (UCCSD) ansatz.

    This ansatz is specifically designed for quantum chemistry calculations,
    implementing the UCCSD approximation which includes all single and double
    electron excitations from a reference state.

    Excitations and the Hartree-Fock reference come from ``qiskit_nature``,
    which requires the ``chem`` extra. Spin-imbalanced references are
    supported through the ``n_alpha`` and ``n_beta`` of the
    :class:`ElectronCounts`; without them the closed-shell split
    ``n_alpha = n_beta = n_electrons // 2`` is used.
    """

    starts_at_reference_state = True

    def n_params_per_layer(
        self, n_qubits: int, reference: ElectronCounts | None = None
    ) -> int:
        """Number of UCCSD excitation amplitudes for the given reference.

        Requires ``reference``.
        """
        counts = self._require_reference(reference)
        n_spatial, n_particles = _resolve_spin_counts(
            n_qubits,
            counts.n_electrons,
            counts.n_alpha,
            counts.n_beta,
            "UCCSDAnsatz",
        )
        template, _ = _uccsd_template(n_spatial, n_particles)
        return _require_trainable_params(template.num_parameters, UCCSDAnsatz.__name__)

    def parameter_frequencies(
        self, n_qubits: int, reference: ElectronCounts | None = None
    ) -> Sequence[tuple[float, int]]:
        """``{1, 2}`` per amplitude: each excitation exponentiates a generator
        whose eigenvalues span two distinct gaps."""
        return [(1.0, 2)] * self.n_params_per_layer(n_qubits, reference)

    def build(
        self,
        params,
        n_qubits: int,
        n_layers: int,
        reference: ElectronCounts | None = None,
    ) -> QuantumCircuit:
        counts = self._require_reference(reference)
        n_spatial, n_particles = _resolve_spin_counts(
            n_qubits,
            counts.n_electrons,
            counts.n_alpha,
            counts.n_beta,
            "UCCSDAnsatz",
        )
        template, _ = _uccsd_template(n_spatial, n_particles)
        params = np.asarray(params, dtype=object).reshape(n_layers, -1)

        qc = self._build_reference_state(n_qubits, counts)
        for layer in params:
            qc.compose(
                template.assign_parameters(list(layer), inplace=False), inplace=True
            )
        return qc

    def params_from_amplitudes(
        self,
        t1: tuple[np.ndarray, np.ndarray],
        t2: tuple[np.ndarray, np.ndarray, np.ndarray],
        n_qubits: int,
        reference: ElectronCounts,
        n_layers: int = 1,
    ) -> np.ndarray:
        """Each excitation of the first layer takes its own amplitude: ``-t1``
        for singles, ``+t2`` for doubles. Later layers stay at zero.

        The amplitudes become antisymmetric spin-orbital tensors, occupied spin
        orbitals before virtual ones, which are read back through the blocked
        register (alpha orbitals first, then beta).
        """
        counts = self._require_reference(reference)
        n_spatial, n_particles = _resolve_spin_counts(
            n_qubits,
            counts.n_electrons,
            counts.n_alpha,
            counts.n_beta,
            "UCCSDAnsatz",
        )
        n_alpha, n_beta = n_particles
        cc_addons = import_optional(
            "pyscf.cc.addons", extra="chem", capability="UCCSDAnsatz"
        )
        n_virtual = (n_spatial - n_alpha, n_spatial - n_beta)
        orbspin = np.repeat([0, 1, 0, 1], (n_alpha, n_beta, *n_virtual))
        t1_spin = cc_addons.spatial2spin(t1, orbspin)
        t2_spin = cc_addons.spatial2spin(t2, orbspin)

        def occupied_index(blocked: int) -> int:
            spin, spatial = divmod(blocked, n_spatial)
            return spatial + spin * n_alpha

        def virtual_index(blocked: int) -> int:
            spin, spatial = divmod(blocked, n_spatial)
            return spatial - n_particles[spin] + spin * n_virtual[0]

        amplitudes = []
        for occupied, unoccupied in uccsd_excitations(n_spatial, n_particles):
            occupied_indices = [occupied_index(index) for index in occupied]
            virtual_indices = [virtual_index(index) for index in unoccupied]
            if len(occupied) == 1:
                amplitudes.append(-t1_spin[occupied_indices[0], virtual_indices[0]])
            else:
                amplitudes.append(t2_spin[tuple(occupied_indices + virtual_indices)])
        return pad_first_layer(amplitudes, n_layers)


class HartreeFockAnsatz(ReferenceStateAnsatz):
    """
    Hartree-Fock reference followed by parameterised excitation gates.

    This ansatz prepares the Hartree-Fock reference state and applies
    parameterised single and double excitation gates, one parameter per
    excitation. The name refers to the reference only: with every amplitude at
    zero the circuit prepares exactly the Hartree-Fock state, and optimising the
    amplitudes moves the state away from it. It is a simpler alternative to
    UCCSD. The reference is closed-shell: an odd ``n_electrons`` or unequal
    ``n_alpha`` and ``n_beta`` raise ``ValueError``.

    The electron counts come from the program's
    :class:`~divi.qprog.problems.HamiltonianProblem` (``n_electrons``;
    ``MolecularProblem`` supplies them). Without them, building the circuit or
    counting parameters raises ``ValueError``.
    """

    starts_at_reference_state = True

    def n_params_per_layer(
        self, n_qubits: int, reference: ElectronCounts | None = None
    ) -> int:
        """``len(singles) + len(doubles)`` spin-conserving excitations out of the
        reference set by ``reference`` (required)."""
        counts = self._require_reference(reference)
        singles, doubles = _enumerate_excitations(counts.n_electrons, n_qubits)
        _require_balanced_spin(counts, "HartreeFockAnsatz")
        n_params = len(singles) + len(doubles)
        return _require_trainable_params(n_params, HartreeFockAnsatz.__name__)

    def parameter_frequencies(
        self, n_qubits: int, reference: ElectronCounts | None = None
    ) -> Sequence[tuple[float, int]]:
        """``{1/2, 1}`` per amplitude: both ``SingleExcitation`` and
        ``DoubleExcitation`` have generator eigenvalues ``{0, 0, +-1/2}``."""
        return [(0.5, 2)] * self.n_params_per_layer(n_qubits, reference)

    def build(
        self,
        params,
        n_qubits: int,
        n_layers: int,
        reference: ElectronCounts | None = None,
    ) -> QuantumCircuit:
        counts = self._require_reference(reference)
        singles, doubles = _enumerate_excitations(counts.n_electrons, n_qubits)
        _require_balanced_spin(counts, "HartreeFockAnsatz")
        params = np.asarray(params, dtype=object).reshape(n_layers, -1)

        qc = self._build_reference_state(n_qubits, counts)

        # Amplitudes are ordered singles-then-doubles, but the doubles are
        # applied first.
        for layer_params in params:
            for index, wires in enumerate(doubles):
                _emit_double_excitation(qc, layer_params[len(singles) + index], *wires)
            for index, wires in enumerate(singles):
                _emit_single_excitation(qc, layer_params[index], *wires)
        return qc


class UpCCDAnsatz(AmplitudeSeededAnsatz):
    """Unitary pair coupled-cluster doubles (UpCCD) ansatz.

    Prepares the Hartree-Fock reference, then moves electron pairs: for every
    occupied spatial orbital ``i`` and virtual ``a``, a double excitation takes
    both spins of ``i`` to ``a``. Every orbital stays doubly occupied or empty,
    so the state spans the seniority-zero sector. The reference is closed-shell:
    an odd ``n_electrons`` or unequal ``n_alpha`` and ``n_beta`` raise
    ``ValueError``.
    """

    starts_at_reference_state = True

    def n_params_per_layer(
        self, n_qubits: int, reference: ElectronCounts | None = None
    ) -> int:
        """One parameter per occupied-virtual pair of spatial orbitals."""
        n_params = len(_paired_doubles(n_qubits, self._require_reference(reference)))
        return _require_trainable_params(n_params, UpCCDAnsatz.__name__)

    def parameter_frequencies(
        self, n_qubits: int, reference: ElectronCounts | None = None
    ) -> Sequence[tuple[float, int]]:
        """``{1/2, 1}`` per pair: a ``DoubleExcitation`` has generator
        eigenvalues ``{0, 0, +-1/2}``."""
        return [(0.5, 2)] * self.n_params_per_layer(n_qubits, reference)

    def build(
        self,
        params,
        n_qubits: int,
        n_layers: int,
        reference: ElectronCounts | None = None,
    ) -> QuantumCircuit:
        counts = self._require_reference(reference)
        pairs = _paired_doubles(n_qubits, counts)
        params = np.asarray(params, dtype=object).reshape(n_layers, -1)

        qc = self._build_reference_state(n_qubits, counts)
        for layer_params in params:
            for theta, (i, a) in zip(layer_params, pairs):
                _emit_double_excitation(qc, theta, 2 * i, 2 * i + 1, 2 * a, 2 * a + 1)
        return qc

    def params_from_amplitudes(
        self,
        t1: tuple[np.ndarray, np.ndarray],
        t2: tuple[np.ndarray, np.ndarray, np.ndarray],
        n_qubits: int,
        reference: ElectronCounts,
        n_layers: int = 1,
    ) -> np.ndarray:
        """Each pair of the first layer takes ``-2 arctan`` of its opposite-spin
        ``t2`` amplitude, which reproduces the coupled-cluster pair state of a
        lone pair. Later layers stay at zero."""
        counts = self._require_reference(reference)
        pairs = _paired_doubles(n_qubits, counts)
        n_occupied = counts.n_electrons // 2
        t2_mixed = t2[1]
        angles = [
            -2 * np.arctan(t2_mixed[i, i, a - n_occupied, a - n_occupied])
            for i, a in pairs
        ]
        return pad_first_layer(angles, n_layers)


class QCCAnsatz(ReferenceStateAnsatz):
    """Qubit coupled-cluster ansatz (Ryabinkin et al., arXiv:1809.03827): the
    reference determinant, then ``exp(-i theta/2 P)`` per entangler ``P``.

    Unlike the paper, the reference is the Hartree-Fock determinant rather than
    an optimised qubit mean-field state, and the default entanglers come from
    the excitations rather than a gradient ranking: ``XY`` per spin-conserving
    single, ``XXXY`` per double, on the qubits each moves. Not invariant to
    rotations among degenerate orbitals.

    Args:
        entanglers: Pauli words to use instead, in Qiskit label order. Each
            needs an odd number of ``Y``.

    Raises:
        ValueError: If an entangler has a letter outside ``IXYZ`` or an even
            number of ``Y``.
    """

    starts_at_reference_state = True

    def __init__(self, entanglers: Sequence[str] | None = None):
        if entanglers is not None:
            for word in entanglers:
                if set(word) - set("IXYZ"):
                    raise ValueError(
                        f"QCCAnsatz entangler {word!r} has a letter other than "
                        "I, X, Y or Z."
                    )
                if word.count("Y") % 2 == 0:
                    raise ValueError(
                        f"QCCAnsatz entangler {word!r} has an even number of Y "
                        "letters, so its energy gradient vanishes at the "
                        "reference. Use a word with an odd number."
                    )
            entanglers = tuple(entanglers)
        self.entanglers = entanglers

    def _entangler_words(
        self, n_qubits: int, reference: ElectronCounts | None
    ) -> list[dict[int, str]]:
        """Each entangler as qubit -> non-identity letter."""
        if self.entanglers is None:
            occupied = self._occupied_qubits(
                n_qubits, self._require_reference(reference)
            )
            return _qcc_excitation_words(occupied, n_qubits)
        for word in self.entanglers:
            if len(word) != n_qubits:
                raise ValueError(
                    f"QCCAnsatz entangler {word!r} has {len(word)} letters for "
                    f"{n_qubits} qubits."
                )
        return [
            {n_qubits - 1 - k: letter for k, letter in enumerate(word) if letter != "I"}
            for word in self.entanglers
        ]

    def n_params_per_layer(
        self, n_qubits: int, reference: ElectronCounts | None = None
    ) -> int:
        """One parameter per entangler."""
        return _require_trainable_params(
            len(self._entangler_words(n_qubits, reference)), QCCAnsatz.__name__
        )

    def build(
        self,
        params,
        n_qubits: int,
        n_layers: int,
        reference: ElectronCounts | None = None,
    ) -> QuantumCircuit:
        qc = self._build_reference_state(n_qubits, self._require_reference(reference))
        words = self._entangler_words(n_qubits, reference)
        params = np.asarray(params, dtype=object).reshape(n_layers, -1)
        for layer_params in params:
            for theta, word in zip(layer_params, words, strict=True):
                _emit_pauli_rotation(qc, theta, word)
        return qc


def _rotation_slots(n_orb: int, depth: int | None = None) -> list[tuple[int, int]]:
    """``(half_layer, lower orbital)`` of each Givens rotation in an orbital
    rotation, in emission order.

    The Clements brick-wall schedule: alternating half-layers of disjoint
    adjacent pairs. At the full ``depth`` of ``n_orb`` half-layers that is
    ``n_orb * (n_orb - 1) / 2`` gates, each carrying two parameters, which
    reaches any unitary; see :func:`n_rotation_params`. A smaller ``depth``
    truncates the network to a shallower, less expressive one. A larger one is
    rejected rather than capped, since it only adds redundant parameters.
    """
    if depth is None:
        depth = n_orb
    if not 0 <= depth <= n_orb:
        raise ValueError(
            f"Rotation depth must be between 0 and n_orb ({n_orb}), beyond which "
            f"the network is redundant; got {depth}."
        )
    return [
        (half_layer, p)
        for half_layer in range(depth)
        for p in range(half_layer % 2, n_orb - 1, 2)
    ]


def _rotation_schedule(n_orb: int, depth: int | None = None) -> list[int]:
    """Lower orbital of each Givens rotation; see :func:`_rotation_slots`."""
    return [orbital for _, orbital in _rotation_slots(n_orb, depth)]


def n_rotation_params(
    n_orb: int, *, orbital_phases: bool, depth: int | None = None
) -> int:
    """Parameters one spin sector's orbital rotation takes: an angle and a phase
    per scheduled Givens pair, plus one phase per orbital when
    ``orbital_phases``.

    The gate phases reach the unitary group rather than only its orthogonal
    subgroup, which ``exp(iJ)`` needs -- under a real rotation the first-order
    energy correction is imaginary and cancels. A rotation that gets inverted
    around the Jastrow needs no per-orbital phases: for diagonal ``D``,
    ``(D G)^-1 J (D G) = G^-1 J G``.

    Zero for a single orbital, whose only rotation would be a global phase.
    """
    if n_orb < 2:
        return 0
    n_gates = len(_rotation_schedule(n_orb, depth))
    return 2 * n_gates + (n_orb if orbital_phases else 0)


def decompose_orbital_rotation(
    target: np.ndarray, *, depth: int | None = None
) -> np.ndarray | None:
    """Rotation-block parameters realising unitary ``target``, or ``None`` if
    it needs more than ``depth`` half-layers.

    Places ffsim's Givens decomposition into the brick-wall schedule.
    """
    n_orb = target.shape[0]
    if n_orb < 2:
        return np.zeros(0)
    linalg = import_optional(
        "ffsim.linalg", extra="chem", capability="LUCJAnsatz amplitude seeding"
    )
    slots = {slot: index for index, slot in enumerate(_rotation_slots(n_orb, depth))}
    rotations, phases = linalg.givens_decomposition(np.asarray(target, dtype=complex))

    params = np.zeros(n_rotation_params(n_orb, orbital_phases=True, depth=depth))
    last_half_layer = np.full(n_orb, -1)
    for cosine, sine, i, j in rotations:
        orbital = min(i, j)
        # The (orbital, orbital + 1) entry of the conjugated rotation ffsim applies.
        upper = np.conj(sine) if i < j else -sine
        half_layer = max(last_half_layer[orbital], last_half_layer[orbital + 1]) + 1
        half_layer += (half_layer - orbital) % 2
        index = slots.get((half_layer, orbital))
        if index is None:
            return None
        last_half_layer[orbital] = last_half_layer[orbital + 1] = half_layer
        params[2 * index] = 2 * np.arctan2(abs(upper), cosine)
        params[2 * index + 1] = -np.angle(1j * upper)
    params[2 * len(slots) :] = np.angle(phases)
    return params


def _emit_givens_rotation(
    circuit: QuantumCircuit, angle, phase, orbital: int, spin: int
) -> None:
    """Emit a Givens rotation between adjacent same-spin orbitals.

    ``angle`` mixes the two orbitals, ``phase`` sets the relative phase of the
    mixing; at ``phase = -pi / 2`` the gate reduces to the real rotation
    ``exp(angle / 2 * (a+_j a_l - a+_l a_j))``.

    The Jordan-Wigner ``Z`` on the intervening opposite-spin qubit is not
    emitted; :meth:`LUCJAnsatz.build` applies those signs once, at the end.
    """
    lower = 2 * orbital + spin
    circuit.append(XXPlusYYGate(angle, phase), [lower, lower + 2])


def _emit_rotation_block(
    circuit: QuantumCircuit,
    params,
    n_orb: int,
    spin: int,
    inverse: bool = False,
    depth: int | None = None,
) -> None:
    """Emit one spin sector's orbital rotation, or its inverse.

    ``params`` interleaves each gate's ``(angle, phase)``, then any per-orbital
    phases -- omitting those leaves the trailing slice empty. Inverting reverses
    the gates and negates the angles, keeping each gate's phase.
    """
    schedule = _rotation_schedule(n_orb, depth)
    n_gates = len(schedule)
    angles = [params[2 * index] for index in range(n_gates)]
    phases = [params[2 * index + 1] for index in range(n_gates)]
    orbital_phases = params[2 * n_gates :]

    if inverse:
        for orbital, orbital_phase in enumerate(orbital_phases):
            circuit.p(-orbital_phase, 2 * orbital + spin)
        for angle, phase, orbital in zip(
            reversed(angles), reversed(phases), reversed(schedule)
        ):
            _emit_givens_rotation(circuit, -angle, phase, orbital, spin)
        return

    for angle, phase, orbital in zip(angles, phases, schedule):
        _emit_givens_rotation(circuit, angle, phase, orbital, spin)
    for orbital, orbital_phase in enumerate(orbital_phases):
        circuit.p(orbital_phase, 2 * orbital + spin)


def lucj_jastrow_pairs(
    n_orb: int,
    same_spin_pairs: Sequence[Sequence[int]] | None = None,
    opposite_spin_pairs: Sequence[Sequence[int]] | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Orbital pairs the diagonal Coulomb operator acts on: same spin, then
    opposite spin.

    Either argument defaults to LUCJ's local pattern -- same-spin nearest
    neighbours and on-site opposite-spin pairs, the connectivity a heavy-hex
    device supports without routing. An explicit list replaces that default:
    ``[]`` drops the channel entirely, and every pair recovers the unrestricted
    diagonal Coulomb operator. A same-spin pair must name two distinct orbitals;
    an opposite-spin pair need not.
    """

    def validated(
        pairs: Sequence[Sequence[int]], label: str, distinct: bool
    ) -> list[tuple[int, int]]:
        checked = []
        for pair in pairs:
            p, q = (int(index) for index in pair)
            if not (0 <= p < n_orb and 0 <= q < n_orb):
                raise ValueError(
                    f"{label} pair {(p, q)} is outside the {n_orb} orbitals."
                )
            if distinct and p == q:
                raise ValueError(
                    f"{label} pair {(p, q)} repeats an orbital, which is a "
                    "one-body term rather than a Coulomb interaction."
                )
            checked.append((p, q))
        return checked

    same = (
        [(p, p + 1) for p in range(n_orb - 1)]
        if same_spin_pairs is None
        else validated(same_spin_pairs, "Same-spin", distinct=True)
    )
    opposite = (
        [(p, p) for p in range(n_orb)]
        if opposite_spin_pairs is None
        else validated(opposite_spin_pairs, "Opposite-spin", distinct=False)
    )
    return same, opposite


def build_ffsim_interaction_pairs(
    same_spin_pairs: Sequence[Sequence[int]],
    opposite_spin_pairs: Sequence[Sequence[int]],
    *,
    spin_balanced: bool,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """``(same, opposite)`` pairs in ffsim's form: unrepeated and ascending,
    except opposite-spin pairs of a spin-unbalanced operator."""
    same = list(dict.fromkeys((min(p, q), max(p, q)) for p, q in same_spin_pairs))
    opposite = list(
        dict.fromkeys(
            (min(p, q), max(p, q)) if spin_balanced else (p, q)
            for p, q in opposite_spin_pairs
        )
    )
    return same, opposite


def gather_pair_coefficients(
    pairs: Sequence[tuple[int, int]], matrix: np.ndarray, *, ordered: bool
) -> np.ndarray:
    """``matrix``'s entry for each pair, zero where the pair repeats; an
    unordered pair reads its ascending entry."""
    seen = set()
    values = np.zeros(len(pairs))
    for index, pair in enumerate(pairs):
        key = tuple(pair) if ordered else tuple(sorted(pair))
        if key not in seen:
            seen.add(key)
            values[index] = np.real(matrix[key])
    return values


def check_refit_options(refit: bool, regularization: float) -> None:
    """Raise ``ValueError`` unless ``regularization`` is a valid weight for
    ``refit``."""
    if not regularization >= 0:
        raise ValueError(f"regularization must be at least 0; got {regularization}.")
    if regularization and not refit:
        raise ValueError("regularization needs refit=True.")


def pad_first_layer(first_layer: Sequence[float], n_layers: int) -> np.ndarray:
    """``first_layer`` followed by ``n_layers - 1`` zero layers.

    Raises:
        ValueError: If ``n_layers`` is less than 1.
    """
    if n_layers < 1:
        raise ValueError(f"n_layers must be at least 1; got {n_layers}.")
    return np.pad(first_layer, (0, (n_layers - 1) * len(first_layer)))


def _lucj_orbital_count(n_qubits: int) -> int:
    if n_qubits % 2:
        raise ValueError(
            f"LUCJAnsatz needs an even qubit count (two spin-orbitals per "
            f"spatial orbital); got {n_qubits}."
        )
    return n_qubits // 2


def _emit_jordan_wigner_signs(circuit: QuantumCircuit, n_orb: int) -> None:
    """Apply ``(-1)^(sum of n_beta[q] * n_alpha[p] over q < p)``.

    A CNOT ladder keeps the parity of the beta occupations below orbital ``p`` on
    beta qubit ``p - 1``, which a ``CZ`` then pairs with alpha qubit ``p``.
    """
    for p in range(1, n_orb):
        if p > 1:
            circuit.cx(2 * p - 3, 2 * p - 1)
        circuit.cz(2 * p - 1, 2 * p)
    for p in range(n_orb - 1, 1, -1):
        circuit.cx(2 * p - 3, 2 * p - 1)


@cache
def _jordan_wigner_sign_clifford(n_orb: int) -> Clifford:
    """The diagonal sign operator :func:`_emit_jordan_wigner_signs` emits."""
    circuit = QuantumCircuit(2 * n_orb)
    _emit_jordan_wigner_signs(circuit, n_orb)
    return Clifford(circuit)


def _layered(
    couplings: Sequence[tuple[Any, tuple[int, int]]],
) -> list[tuple[Any, tuple[int, int]]]:
    """Reorder mutually commuting two-qubit gates so each layer touches every
    qubit at most once. A gate takes the first layer free on both its qubits."""
    taken: defaultdict[int, set[int]] = defaultdict(set)
    layers: list[list[tuple[Any, tuple[int, int]]]] = []
    for angle, wires in couplings:
        busy = taken[wires[0]] | taken[wires[1]]
        index = next(i for i in range(len(layers) + 1) if i not in busy)
        if index == len(layers):
            layers.append([])
        layers[index].append((angle, wires))
        taken[wires[0]].add(index)
        taken[wires[1]].add(index)
    return [coupling for layer in layers for coupling in layer]


class LUCJAnsatz(AmplitudeSeededAnsatz):
    """Local unitary cluster Jastrow ansatz.

    Each layer applies ``exp(K) exp(iJ) exp(-K)``, where ``K`` is a general
    orbital rotation -- a brick-wall network of Givens rotations, independent
    per spin sector -- and ``J`` is a diagonal Coulomb operator restricted to
    same-orbital opposite-spin pairs plus same-spin neighbours. That restriction
    on ``J`` alone is what makes the ansatz *local*; the rotation is
    unrestricted. Both factors conserve particle number and Sz, which
    sample-based diagonalisation requires -- its symmetry filter checks alpha
    and beta populations separately.

    That default is the flavour the literature uses. The arguments select others.

    Args:
        trailing_rotation: Close each layer with an independent orbital
            rotation rather than the inverse of that layer's own. At
            ``n_layers=1`` that is the truncated LUCJ circuit
            ``exp(K2) exp(-K1) exp(iJ1) exp(K1)`` of arXiv:2405.05068 and
            arXiv:2512.14936; without it, the same circuit lacking ``exp(K2)``.
        shared_spin_params: Drive both spin sectors from one set of rotation and
            same-spin Coulomb parameters, halving the count and imposing spin
            symmetry.
        rotation_depth: Truncate each rotation's brick-wall network to this many
            half-layers. ``None`` keeps the full ``n_orb`` half-layers.
        same_spin_pairs: Replace the Jastrow's default same-spin nearest
            neighbours with explicit ``(orbital, orbital)`` pairs, from ``[]``
            to every pair.
        opposite_spin_pairs: Replace the Jastrow's default on-site opposite-spin
            pairs with explicit ``(orbital, orbital)`` pairs.
        refit: Refit the masked factorisation when seeding (ffsim's
            ``optimize``). Its cost grows steeply with the orbital count;
            ``False`` is the cheap path for large active spaces.
        regularization: The refit's ffsim ``regularization``; needs ``refit``.
        alpha_beta_layers: Layers given to alpha-beta terms when seeding; the
            rest take same-spin ones. ``None`` lets ffsim choose.

    Assumes the interleaved Jordan-Wigner ordering of Divi's molecular
    Hamiltonians: qubit ``2p`` is the alpha spin-orbital of spatial orbital ``p`` and ``2p + 1`` is its beta
    partner. The Hartree-Fock reference is embedded, so no separate initial
    state is needed.

    The circuit omits the interleaved ordering's diagonal Jordan-Wigner sign
    operator ``S``, so for the ansatz state ``|psi>`` it prepares ``S|psi>``.
    Measure observables through :meth:`transform_observable`, which returns
    ``S O S``, so ``<psi|O|psi>`` is unchanged.

    ``n_electrons`` must be at most ``n_qubits``. Spin-imbalanced references
    are supported through the ``n_alpha`` and ``n_beta`` of the
    :class:`ElectronCounts`; without them the closed-shell split
    ``n_alpha = n_beta = n_electrons // 2`` is used, which requires an even
    ``n_electrons``. A single spatial orbital offers no variational freedom:
    only the on-site diagonal term survives, and its value cannot change the
    state.

    Raises:
        ValueError: If ``regularization`` is negative or set without ``refit``,
            or ``alpha_beta_layers`` is not a non-negative integer or meets
            ``shared_spin_params``.
    """

    def __init__(
        self,
        *,
        trailing_rotation: bool = False,
        shared_spin_params: bool = False,
        rotation_depth: int | None = None,
        same_spin_pairs: Sequence[Sequence[int]] | None = None,
        opposite_spin_pairs: Sequence[Sequence[int]] | None = None,
        refit: bool = True,
        regularization: float = 0.0,
        alpha_beta_layers: int | None = None,
    ) -> None:
        check_refit_options(refit, regularization)
        if alpha_beta_layers is not None:
            if (
                isinstance(alpha_beta_layers, bool)
                or not isinstance(alpha_beta_layers, Integral)
                or alpha_beta_layers < 0
            ):
                raise ValueError(
                    "alpha_beta_layers must be an integer of at least 0; got "
                    f"{alpha_beta_layers!r}."
                )
            if shared_spin_params:
                raise ValueError(
                    "alpha_beta_layers needs separate spin sectors, not "
                    "shared_spin_params."
                )
        self.trailing_rotation = trailing_rotation
        self.shared_spin_params = shared_spin_params
        self.rotation_depth = rotation_depth
        self.same_spin_pairs = same_spin_pairs
        self.opposite_spin_pairs = opposite_spin_pairs
        self.refit = refit
        self.regularization = regularization
        self.alpha_beta_layers = alpha_beta_layers

    def _layout(
        self, n_orb: int
    ) -> tuple[int, list[tuple[int, int]], list[tuple[int, int]], int | None]:
        """A layer's structure: independent spin sectors, Jastrow pairs, and the
        rotation depth."""
        same, opposite = lucj_jastrow_pairs(
            n_orb, self.same_spin_pairs, self.opposite_spin_pairs
        )
        n_sectors = 1 if self.shared_spin_params else 2
        return n_sectors, same, opposite, self.rotation_depth

    def n_params_per_layer(
        self, n_qubits: int, reference: ElectronCounts | None = None
    ) -> int:
        """Per-layer parameter count, where ``n_orb = n_qubits // 2``.

        A full-depth rotation takes two parameters per Givens pair -- an angle
        and a phase -- so ``n_orb * (n_orb - 1)`` per spin sector, and the
        default Jastrow adds ``n_orb`` on-site Coulomb terms plus one per
        same-spin neighbour pair. Both are counted once per independent spin
        sector: twice by default, once under ``shared_spin_params``. That leaves
        ``1`` for a single spatial orbital (``n_qubits == 2``), where only the
        on-site term survives.

        ``trailing_rotation=True`` adds another rotation per sector, each also
        carrying one phase per orbital. ``rotation_depth`` and the Jastrow pair
        arguments shrink the count further; see :meth:`build`.
        """
        n_orb = _lucj_orbital_count(n_qubits)
        n_sectors, same_pairs, opposite_pairs, depth = self._layout(n_orb)
        n_params = n_sectors * n_rotation_params(
            n_orb, orbital_phases=False, depth=depth
        )
        n_params += len(opposite_pairs) + n_sectors * len(same_pairs)
        if self.trailing_rotation:
            n_params += n_sectors * n_rotation_params(
                n_orb, orbital_phases=True, depth=depth
            )
        return _require_trainable_params(n_params, LUCJAnsatz.__name__)

    def build(
        self,
        params,
        n_qubits: int,
        n_layers: int,
        reference: ElectronCounts | None = None,
    ) -> QuantumCircuit:
        """Build the LUCJ ansatz circuit.

        Args:
            params: Flat parameter array of length
                ``n_layers * n_params_per_layer(n_qubits)``.
            n_qubits: Number of qubits. Must be even.
            n_layers: Number of LUCJ layers.
            reference: Electron counts of the reference determinant (required).
                ``n_electrons`` is at most ``n_qubits``, and ``n_alpha`` /
                ``n_beta`` select a spin-imbalanced one.

        Parameters are consumed in the order: each sandwiched rotation (alpha
        sector then beta) as an ``(angle, phase)`` pair per Givens gate in
        brick-wall order, then the opposite-spin Coulomb terms, then the
        same-spin ones (alpha sector then beta), then each trailing rotation --
        its own ``(angle, phase)`` pairs followed by one phase per orbital. Under
        ``shared_spin_params`` only the alpha sector's parameters appear, and drive
        both.

        Returns:
            QuantumCircuit: Qiskit circuit implementing the LUCJ ansatz.

        Raises:
            ValueError: If ``n_qubits`` is odd, if ``n_electrons`` is missing or
                exceeds ``n_qubits``, if ``n_electrons`` is odd without
                ``n_alpha``/``n_beta``, or if ``params`` is shorter than
                ``n_layers * n_params_per_layer(n_qubits)``.
        """
        counts = self._require_reference(reference)
        if counts.n_electrons > n_qubits:
            raise ValueError(
                f"n_electrons ({counts.n_electrons}) cannot exceed n_qubits "
                f"({n_qubits})."
            )
        n_orb, (n_alpha, n_beta) = _resolve_spin_counts(
            n_qubits,
            counts.n_electrons,
            counts.n_alpha,
            counts.n_beta,
            "LUCJAnsatz",
        )

        per_layer = self.n_params_per_layer(n_qubits)
        flat = np.asarray(params, dtype=object).flatten()
        n_required = n_layers * per_layer
        if flat.size < n_required:
            raise ValueError(
                f"LUCJAnsatz expected {n_required} parameters "
                f"({n_layers} layers x {per_layer} per layer); got {flat.size}."
            )

        circuit = self._build_reference_state(n_qubits, counts)

        n_sectors, same_pairs, opposite_pairs, depth = self._layout(n_orb)
        sandwiched_size = n_rotation_params(n_orb, orbital_phases=False, depth=depth)
        trailing_size = n_rotation_params(n_orb, orbital_phases=True, depth=depth)

        for layer in range(n_layers):
            cursor = layer * per_layer

            rotation_params = []
            for _sector in range(n_sectors):
                rotation_params.append(flat[cursor : cursor + sandwiched_size])
                cursor += sandwiched_size
            for spin in (0, 1):
                _emit_rotation_block(
                    circuit, rotation_params[spin % n_sectors], n_orb, spin, depth=depth
                )

            opposite_start = cursor
            same_start = opposite_start + len(opposite_pairs)
            couplings = [
                (
                    flat[same_start + (spin % n_sectors) * len(same_pairs) + index],
                    (2 * p + spin, 2 * q + spin),
                )
                for spin in (0, 1)
                for index, (p, q) in enumerate(same_pairs)
            ] + [
                (flat[opposite_start + index], (2 * p, 2 * q + 1))
                for index, (p, q) in enumerate(opposite_pairs)
            ]
            for angle, wires in _layered(couplings):
                circuit.append(RZZGate(angle), wires)
            cursor = same_start + n_sectors * len(same_pairs)

            for spin in (1, 0):
                _emit_rotation_block(
                    circuit,
                    rotation_params[spin % n_sectors],
                    n_orb,
                    spin,
                    inverse=True,
                    depth=depth,
                )

            if self.trailing_rotation:
                trailing_params = []
                for _sector in range(n_sectors):
                    trailing_params.append(flat[cursor : cursor + trailing_size])
                    cursor += trailing_size
                for spin in (0, 1):
                    _emit_rotation_block(
                        circuit,
                        trailing_params[spin % n_sectors],
                        n_orb,
                        spin,
                        depth=depth,
                    )

        return circuit

    def transform_observable(self, observable: SparsePauliOp) -> SparsePauliOp:
        """``S O S``, where ``S`` is the diagonal Jordan-Wigner sign operator the
        circuit leaves out."""
        n_orb = _lucj_orbital_count(_require_qiskit_num_qubits(observable.num_qubits))
        paulis = observable.paulis.evolve(_jordan_wigner_sign_clifford(n_orb))
        return SparsePauliOp(paulis, observable.coeffs)

    def params_from_amplitudes(
        self,
        t1: tuple[np.ndarray, np.ndarray],
        t2: tuple[np.ndarray, np.ndarray, np.ndarray],
        n_qubits: int,
        reference: ElectronCounts,
        n_layers: int = 1,
    ) -> np.ndarray:
        """ffsim's CCSD-seeded LUCJ operator, mapped onto the parameters.

        Factorised on this ansatz's pairs: spin-unbalanced, or spin-balanced
        under ``shared_spin_params``. Exact only with ``trailing_rotation``,
        which takes each layer's one-body phases and the final (``t1``)
        rotation; under ``shared_spin_params`` also only if each opposite-spin
        ``(p, q)`` is listed with ``(q, p)``. Repeated pairs get zero.

        Raises:
            AmplitudeSeedError: If ffsim rejects the amplitudes, they differ
                between spins under ``shared_spin_params``,
                ``alpha_beta_layers`` exceeds ``n_layers``, an opening
                rotation exceeds ``rotation_depth``, or the seed is all zero.
        """
        n_orb = _lucj_orbital_count(n_qubits)
        n_sectors, same_pairs, opposite_pairs, depth = self._layout(n_orb)
        coulomb, rotations, final = self._factorise_amplitudes(
            t1, t2, n_layers, same_pairs, opposite_pairs
        )
        sandwiched = n_rotation_params(n_orb, orbital_phases=False, depth=depth)

        layers = []
        for layer, ((j_aa, j_ab, j_bb), rotation) in enumerate(zip(coulomb, rotations)):
            opposite = gather_pair_coefficients(opposite_pairs, j_ab, ordered=True)
            same = [
                gather_pair_coefficients(same_pairs, matrix, ordered=False)
                for matrix in (j_aa, j_bb)[:n_sectors]
            ]
            phases = np.zeros((2, n_orb))
            for (p, q), value in zip(opposite_pairs, opposite):
                phases[0, p] += value / 2
                phases[1, q] += value / 2
            for sector, values in enumerate(same):
                for (p, q), value in zip(same_pairs, values):
                    phases[sector, [p, q]] += value / 2

            blocks = []
            for sector in range(n_sectors):
                # The opening block runs first, so it realises R^dagger.
                angles = decompose_orbital_rotation(
                    rotation[sector].conj().T, depth=depth
                )
                if angles is None:
                    raise AmplitudeSeedError(
                        "a spin sector's orbital rotation cannot be realised by "
                        "the rotation network."
                    )
                # Its per-orbital phases cancel around the diagonal Jastrow.
                blocks.append(angles[:sandwiched])
            blocks += [-opposite / 2, *(-values / 2 for values in same)]

            if self.trailing_rotation:
                for sector in range(n_sectors):
                    closing = (
                        rotation[sector]
                        @ np.diag(np.exp(1j * phases[sector]))
                        @ rotation[sector].conj().T
                    )
                    if layer == n_layers - 1:
                        closing = final[sector] @ closing
                    angles = decompose_orbital_rotation(closing, depth=depth)
                    if angles is None:
                        warn(
                            "LUCJAnsatz could not realise a trailing rotation; "
                            "seeding the rest and leaving it at the identity.",
                            UserWarning,
                            stacklevel=find_outside_divi_stacklevel(),
                        )
                        angles = np.zeros(
                            n_rotation_params(n_orb, orbital_phases=True, depth=depth)
                        )
                    blocks.append(angles)
            layers.append(np.concatenate(blocks))

        seed = np.concatenate(layers)
        if not seed.any():
            raise AmplitudeSeedError(
                "the amplitudes leave every parameter at zero, a stationary point "
                "a gradient optimiser cannot leave."
            )
        return seed

    def _factorise_amplitudes(
        self,
        t1: tuple[np.ndarray, np.ndarray],
        t2: tuple[np.ndarray, np.ndarray, np.ndarray],
        n_layers: int,
        same_pairs: list[tuple[int, int]],
        opposite_pairs: list[tuple[int, int]],
    ) -> tuple[Any, Any, Any]:
        """ffsim's double factorisation as per-layer ``(J_aa, J_ab, J_bb)``,
        per-layer ``(R_alpha, R_beta)`` and the final ``(F_alpha, F_beta)``.

        Raises:
            AmplitudeSeedError: As :meth:`params_from_amplitudes`, for the
                amplitudes and ``alpha_beta_layers``.
        """
        ffsim = import_optional(
            "ffsim", extra="chem", capability="LUCJAnsatz amplitude seeding"
        )
        same_ffsim, opposite_ffsim = build_ffsim_interaction_pairs(
            same_pairs, opposite_pairs, spin_balanced=self.shared_spin_params
        )
        if self.shared_spin_params and not (
            t1[0].shape == t1[1].shape
            and np.allclose(t1[0], t1[1])
            and np.allclose(t2[0], t2[2])
        ):
            raise AmplitudeSeedError(
                "shared_spin_params needs amplitudes that are the same for both spins."
            )
        if self.alpha_beta_layers is not None and self.alpha_beta_layers > n_layers:
            raise AmplitudeSeedError(
                f"alpha_beta_layers ({self.alpha_beta_layers}) exceeds the "
                f"{n_layers} layers."
            )
        try:
            if self.shared_spin_params:
                operator = ffsim.UCJOpSpinBalanced.from_t_amplitudes(
                    t2[1],
                    t1=t1[0],
                    n_reps=n_layers,
                    interaction_pairs=(same_ffsim, opposite_ffsim),
                    optimize=self.refit,
                    regularization=self.regularization,
                )
                return (
                    [
                        (same, opposite, same)
                        for same, opposite in operator.diag_coulomb_mats
                    ],
                    [(rotation, rotation) for rotation in operator.orbital_rotations],
                    (operator.final_orbital_rotation,) * 2,
                )
            operator = ffsim.UCJOpSpinUnbalanced.from_t_amplitudes(
                t2,
                t1=t1,
                n_reps=(
                    n_layers
                    if self.alpha_beta_layers is None
                    else (self.alpha_beta_layers, n_layers - self.alpha_beta_layers)
                ),
                interaction_pairs=(same_ffsim, opposite_ffsim, same_ffsim),
                optimize=self.refit,
                regularization=self.regularization,
            )
        except ValueError as error:
            raise AmplitudeSeedError(
                f"ffsim cannot factorise the amplitudes: {error}"
            ) from error
        return (
            operator.diag_coulomb_mats,
            operator.orbital_rotations,
            operator.final_orbital_rotation,
        )


def _validate_reference_counts(
    n_electrons: int, n_qubits: int, *, require_virtual: bool
) -> None:
    """Validate the electron count for a spin-orbital reference register."""
    if isinstance(n_electrons, bool) or not isinstance(n_electrons, Integral):
        raise ValueError(
            f"n_electrons must be a positive integer; got {n_electrons!r}."
        )
    if n_electrons <= 0:
        raise ValueError(
            f"n_electrons must be a positive integer; got {n_electrons!r}."
        )
    if n_electrons > n_qubits:
        raise ValueError(
            f"n_electrons ({n_electrons}) cannot exceed n_qubits ({n_qubits})."
        )
    if require_virtual and n_electrons == n_qubits:
        raise ValueError(
            "An excitation ansatz requires at least one virtual spin-orbital; "
            f"got n_electrons == n_qubits == {n_qubits}."
        )


def _enumerate_excitations(
    occupied: Sequence[int] | int, n_qubits: int, generalised: bool = False
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int, int]]]:
    """Spin-conserving singles ``(i, a)`` and doubles ``(i, j, a, b)`` moving
    ``i`` (and ``j``) to ``a`` (and ``b``); even qubits are spin-up.

    ``occupied`` lists the occupied qubits, or counts them from qubit 0. By
    default the excitations take occupied qubits to virtual ones. With
    ``generalised``, they exchange any qubits, each exchange listed once with
    its lowest qubit first.
    """
    is_count = not isinstance(occupied, Sequence)
    _validate_reference_counts(
        occupied if is_count else len(occupied), n_qubits, require_virtual=True
    )
    occupied = range(occupied) if is_count else occupied
    if generalised:
        singles = [
            (p, q) for p, q in combinations(range(n_qubits), 2) if p % 2 == q % 2
        ]
        doubles = [
            double
            for support in combinations(range(n_qubits), 4)
            for double in _pair_support(support)
        ]
        return singles, doubles
    filled = set(occupied)
    virtual = [qubit for qubit in range(n_qubits) if qubit not in filled]
    singles = [(i, a) for i in occupied for a in virtual if i % 2 == a % 2]
    doubles = [
        (i, j, a, b)
        for i, j in combinations(occupied, 2)
        for a, b in combinations(virtual, 2)
        if i % 2 + j % 2 == a % 2 + b % 2
    ]
    return singles, doubles


def _pair_support(support: Sequence[int]) -> list[tuple[int, int, int, int]]:
    """Spin-conserving doubles ``(i, j, a, b)`` exchanging ``support[0]`` and
    one other qubit of the four with the remaining two."""
    first = support[0]
    doubles = []
    for second in support[1:]:
        a, b = (q for q in support if q not in (first, second))
        if first % 2 + second % 2 == a % 2 + b % 2:
            doubles.append((first, second, a, b))
    return doubles


def _qcc_excitation_words(
    occupied: Sequence[int], n_qubits: int
) -> list[dict[int, str]]:
    """``XY`` per spin-conserving single and ``XXXY`` per double out of
    ``occupied``, singles first, ``Y`` on the last virtual."""
    singles, doubles = _enumerate_excitations(occupied, n_qubits)
    return [{i: "X", a: "Y"} for i, a in singles] + [
        {i: "X", j: "X", a: "X", b: "Y"} for i, j, a, b in doubles
    ]


def _paired_doubles(n_qubits: int, reference: ElectronCounts) -> list[tuple[int, int]]:
    """Occupied-to-virtual spatial-orbital pairs of a closed-shell reference,
    occupied orbital first."""
    _validate_reference_counts(reference.n_electrons, n_qubits, require_virtual=True)
    _require_balanced_spin(reference, "UpCCDAnsatz")
    n_occupied = reference.n_electrons // 2
    return [(i, a) for i in range(n_occupied) for a in range(n_occupied, n_qubits // 2)]


def _emit_single_excitation(qc: QuantumCircuit, theta, w0: int, w1: int) -> None:
    """Emit a Givens rotation mixing ``|01>`` and ``|10>`` on ``(w0, w1)``.

    Two CNOTs and two ``RY(-theta/2)``, from figure 2 of Anselmetti et al.,
    *New J. Phys.* **23** 113010 (2021), arXiv:2104.05695.
    """
    half = theta / 2
    qc.h(w0)
    qc.cx(w0, w1)
    qc.ry(-half, w0)
    qc.ry(-half, w1)
    qc.cx(w0, w1)
    qc.h(w0)


def _emit_double_excitation(
    qc: QuantumCircuit, theta, w0: int, w1: int, w2: int, w3: int
) -> None:
    """Emit a Givens rotation mixing ``|0011>`` and ``|1100>`` on ``(w0..w3)``.

    Rotations about the generator's eight words, from Fig. 4 of Ramôa et al.,
    arXiv:2407.08696.
    """
    _emit_odd_y_evolution(
        qc,
        {
            letters[::-1]: sign * theta / 16
            for letters, sign in _DOUBLE_EXCITATION_TERMS
        },
        (w0, w1, w2, w3),
    )


#: Pauli terms of :func:`_emit_double_excitation`'s generator, letters on wires
#: ``(w3, w2, w1, w0)``, in sixteenths.
_DOUBLE_EXCITATION_TERMS = (
    ("XXXY", 1),
    ("XXYX", 1),
    ("XYXX", -1),
    ("XYYY", 1),
    ("YXXX", -1),
    ("YXYY", 1),
    ("YYXY", -1),
    ("YYYX", -1),
)

#: Each ``RZ`` of :func:`_emit_odd_y_evolution` in order: the four-qubit word it
#: rotates (letter ``k`` on wire ``k``) and the sign of that rotation.
_ODD_Y_ROTATIONS = (
    ("YXXX", 1),
    ("XYXX", 1),
    ("YYXY", -1),
    ("XXXY", 1),
    ("YXYY", -1),
    ("XYYY", -1),
    ("YYYX", -1),
    ("XXYX", 1),
)


def _emit_odd_y_evolution(
    qc: QuantumCircuit, coefficients: Mapping[str, Any], wires: Sequence[int]
) -> None:
    """Emit ``exp(-i sum_w coefficients[w] w)`` over the words ``w`` of
    :data:`_ODD_Y_ROTATIONS`, letter ``k`` on ``wires[k]`` (Ramôa et al.,
    Fig. 4)."""
    angles = [2 * sign * coefficients.get(word, 0) for word, sign in _ODD_Y_ROTATIONS]
    qc.sdg(wires[0])
    for target in (3, 2, 1):
        qc.cx(wires[0], wires[target])
    qc.h(wires[0])
    qc.sdg(wires[2])
    for control, angle in zip((1, 3, 1, 2, 1, 3, 1, None), angles, strict=True):
        qc.rz(angle, wires[0])
        if control is not None:
            qc.cx(wires[control], wires[0])
    qc.h(wires[0])
    for target in (1, 2, 3):
        qc.cx(wires[0], wires[target])
    qc.s(wires[2])


def _emit_pauli_rotation(qc: QuantumCircuit, theta, word: Mapping[int, str]) -> None:
    """Emit ``exp(-i theta/2 * P)`` for the Pauli word ``word`` (qubit to letter)
    as an ``H``/``RX(±π/2)`` basis change around a CX ladder onto ``RZ``."""
    qubits = list(word)
    for qubit in qubits:
        if word[qubit] == "X":
            qc.h(qubit)
        elif word[qubit] == "Y":
            qc.rx(_HALF_PI, qubit)
    for control, target in pairwise(qubits):
        qc.cx(control, target)
    qc.rz(theta, qubits[-1])
    for control, target in reversed(list(pairwise(qubits))):
        qc.cx(control, target)
    for qubit in qubits:
        if word[qubit] == "X":
            qc.h(qubit)
        elif word[qubit] == "Y":
            qc.rx(-_HALF_PI, qubit)
