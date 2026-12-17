# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Low-level manipulation primitives for ``SparsePauliOp`` Hamiltonians."""

import numbers
import warnings
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import numpy.typing as npt
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.synthesis import LieTrotter

from divi._optional import module_if_imported
from divi._warnings import find_outside_divi_stacklevel
from divi.hamiltonians._openfermion import qubit_operator_to_spo

if TYPE_CHECKING:
    from openfermion import QubitOperator as _QubitOperator
    from pennylane.operation import Operator as _PennyLaneOperator
else:
    _PennyLaneOperator = Any
    _QubitOperator = Any

#: Every observable representation :func:`to_spo` normalises.
ObservableLike = (
    _PennyLaneOperator | SparsePauliOp | Mapping[str, float] | _QubitOperator
)


#: Largest imaginary part tolerated in an operator's coefficients, relative to
#: its largest coefficient magnitude.
_IMAGINARY_RTOL = 1e-10


def _imaginary_tolerance(coefficients: npt.ArrayLike) -> float:
    """Absolute imaginary-part tolerance for ``coefficients``."""
    magnitudes = np.abs(np.asarray(coefficients, dtype=complex))
    return _IMAGINARY_RTOL * float(np.max(magnitudes, initial=0.0))


def _assert_hermitian_spo(spo: SparsePauliOp) -> None:
    """Validate that a Pauli-basis observable has real coefficients.

    Equal Pauli terms are merged first, so ``+i X`` and ``-i X`` cancel rather
    than being rejected term by term. The imaginary parts are then compared with
    a tolerance relative to the largest coefficient, which absorbs the round-off
    left by products of Hermitian operators at any scale.
    """
    if spo.size == 0 or not spo.coeffs.imag.any():
        return
    coefficients = spo.simplify(atol=0.0, rtol=0.0).coeffs
    if np.any(np.abs(coefficients.imag) > _imaginary_tolerance(coefficients)):
        raise ValueError(
            "SparsePauliOp observables must be Hermitian; Pauli coefficients "
            "must be real."
        )


#: Qubits whose norm is below this share of the largest are touched only by round-off.
_COST_SCALE_RTOL = 1e-8


def compute_cost_scale(hamiltonian: ObservableLike) -> float:
    """Magnitude of a cost Hamiltonian's non-constant terms, ``1.0`` if it has none.

    ``sqrt(sum_T |T| c_T**2 / n)`` over the Pauli terms ``T`` with coefficients
    ``c_T``, ``n`` counting the qubits they act on. For a diagonal cost, its
    square is a quarter of the mean squared energy change from flipping one bit
    (Hadfield et al. 2022, Lemma 2.5.3). For ``sum c_ij Z_i Z_j`` it is the
    root-mean-square ``c_ij`` times the square root of the mean degree
    (Sureshbabu et al. 2024); with unit coefficients, the square root of the mean
    degree ``sum_k k m_k / n`` (Braydwood and Lotshaw 2026). Qubits touched only
    by round-off are ignored.

    Args:
        hamiltonian: A cost Hamiltonian with real coefficients, in any form
            :func:`to_spo` accepts.

    Returns:
        The scale, in the units of the coefficients.
    """
    spo = to_spo(hamiltonian).simplify(atol=0)
    terms, qubits = np.divmod(
        np.flatnonzero(spo.paulis.x | spo.paulis.z),
        _require_qiskit_num_qubits(spo.num_qubits),
    )
    magnitudes = np.abs(spo.coeffs[terms])
    largest = magnitudes.max() if magnitudes.size else 0.0
    if not largest:
        return 1.0
    squared_norms = np.bincount(qubits, weights=(magnitudes / largest) ** 2)
    active = squared_norms > _COST_SCALE_RTOL**2 * squared_norms.max()
    return float(largest * np.sqrt(squared_norms[active].mean()))


def _require_qiskit_num_qubits(num_qubits: int | None) -> int:
    """Return Qiskit's nullable ``num_qubits`` value as Divi's required int."""
    if num_qubits is None:
        raise RuntimeError("SparsePauliOp must have a concrete qubit count.")
    return num_qubits


def generate_empty_spo(num_qubits: int) -> SparsePauliOp:
    """Zero-row ``SparsePauliOp`` over ``num_qubits`` qubits (``size == 0``)."""
    return SparsePauliOp(["I" * num_qubits], coeffs=np.zeros(1, dtype=complex))[
        np.zeros(0, dtype=int)
    ]


_PAULI_CHARS = frozenset("IXYZ")


def _spo_from_pauli_dict(terms: Mapping[str, float]) -> SparsePauliOp:
    """Build a ``SparsePauliOp`` from a ``{pauli_string: coefficient}`` mapping.

    Pauli strings are read in divi convention: the **leftmost** character is
    qubit 0. ``{"XXIY": 1.0}`` therefore means ``X(0) X(1) I(2) Y(3)``.
    Internally each key is reversed before handing to
    :meth:`qiskit.quantum_info.SparsePauliOp.from_list`, which expects qubit 0
    on the right — so the produced SPO's ``.to_labels()`` output is the
    *reverse* of the input keys, but the symplectic representation
    (``spo.paulis.x[:, qubit]``, ``spo.paulis.z[:, qubit]``) lines up with
    the qubit indices the user specified.

    Validates that every key is a non-empty string of equal length composed
    only of ``I``, ``X``, ``Y``, ``Z`` and that every coefficient is real, to the
    tolerance :func:`_assert_hermitian_spo` applies.
    """
    if not terms:
        raise ValueError(
            "to_spo: cannot build a SparsePauliOp from an empty dict — "
            "qubit count is undefined."
        )

    imaginary_tolerance = _imaginary_tolerance(
        [coeff for coeff in terms.values() if isinstance(coeff, numbers.Complex)]
    )
    first_len: int | None = None
    items: list[tuple[str, float]] = []
    for key, coeff in terms.items():
        if not isinstance(key, str) or not key:
            raise ValueError(
                f"to_spo: Pauli-string keys must be non-empty strings, got {key!r}."
            )
        if not set(key).issubset(_PAULI_CHARS):
            raise ValueError(
                f"to_spo: key {key!r} contains characters outside {{I, X, Y, Z}}."
            )
        if first_len is None:
            first_len = len(key)
        elif len(key) != first_len:
            raise ValueError(
                f"to_spo: all Pauli-string keys must share a length; "
                f"got {first_len} and {len(key)}."
            )
        if (
            isinstance(coeff, numbers.Complex)
            and abs(complex(coeff).imag) > imaginary_tolerance
        ):
            raise ValueError(
                f"to_spo: coefficient for {key!r} must be real, got {complex(coeff)!r}."
            )
        # Reverse: divi convention puts qubit 0 leftmost; Qiskit's parser
        # puts qubit 0 rightmost.
        items.append((key[::-1], float(np.real(coeff))))

    return SparsePauliOp.from_list(items)


def _observable_to_sparse_pauli_op(
    obs: _PennyLaneOperator,
    wires,
) -> SparsePauliOp:
    """Convert a PennyLane observable to a Qiskit :class:`~qiskit.quantum_info.SparsePauliOp`.

    Handles arbitrary wire labels (strings, tuples, non-contiguous ints)
    by resolving through the provided *wires* register.

    Coefficients are stored as real floats.  A warning is emitted if any
    coefficient has a non-negligible imaginary part (see
    :func:`_assert_hermitian_spo`), which would indicate a non-Hermitian
    observable.
    """
    pauli_rep = obs.pauli_rep
    if pauli_rep is None:
        raise ValueError(
            f"Observable {obs!r} has no Pauli representation; cannot "
            f"convert to SparsePauliOp."
        )
    wire_list = list(wires)
    wire_indices = {wire: index for index, wire in enumerate(wire_list)}
    num_qubits = len(wire_list)

    imaginary_tolerance = _imaginary_tolerance(list(pauli_rep.values()))
    sparse: list[tuple[str, list[int], float]] = []
    for pauli_word, coeff in pauli_rep.items():
        c = complex(coeff)
        if abs(c.imag) > imaginary_tolerance:
            warnings.warn(
                f"Observable coefficient {c} has non-negligible imaginary "
                f"part ({c.imag:.2e}); dropping it. This may indicate a "
                f"non-Hermitian observable.",
                stacklevel=find_outside_divi_stacklevel(),
            )
        pw_items = list(dict(pauli_word).items())
        if not pw_items:
            sparse.append(("", [], c.real))
        else:
            pauli_chars = "".join(ch for _, ch in pw_items)
            qubit_indices = [wire_indices[w] for w, _ in pw_items]
            sparse.append((pauli_chars, qubit_indices, c.real))

    return SparsePauliOp.from_sparse_list(sparse, num_qubits=num_qubits)


def to_spo(
    op: ObservableLike,
    *,
    wires=None,
) -> SparsePauliOp:
    """Normalise an observable as a validated ``SparsePauliOp``.

    Accepts a PennyLane operator, an existing ``SparsePauliOp``, a Pauli-string
    dict, or an OpenFermion ``QubitOperator``. Existing ``SparsePauliOp`` inputs
    are validated and returned unchanged, making this an idempotent boundary
    for callers that accept multiple observable representations. OpenFermion
    qubit ``q`` maps to circuit qubit ``q``; a
    ``QubitOperator`` narrower than the target circuit is sized to its own
    support here, so convert it explicitly with
    :func:`~divi.hamiltonians.qubit_operator_to_spo` (passing ``n_qubits``) to
    embed it in a wider register.

    The PennyLane branch builds a new ``SparsePauliOp`` by walking the
    operator tree. The dict branch accepts ``{pauli_string: coefficient}``
    mappings such as ``{"XXIY": 1.0, "ZIII": -0.5}`` — every key must be a
    non-empty string over ``{I, X, Y, Z}``, all keys must share a length,
    and coefficients must be real.

    .. note::

        Pauli strings are read in **divi convention**: the leftmost
        character is qubit 0 (so ``"XXIY"`` means ``X(0) X(1) I(2) Y(3)``).
        Qiskit's native :meth:`~qiskit.quantum_info.SparsePauliOp.from_list`
        and the ``.to_labels()`` output of the returned SPO use the
        opposite convention (qubit 0 rightmost), so dict keys you type in
        and the labels you read back will look reversed — the symplectic
        representation is what stays consistent across both forms.

    For repeated use on the same observable, convert once at setup and
    reuse the returned ``SparsePauliOp``.

    Args:
        op: Observable representation to normalise.
        wires: Optional wire register to resolve a PennyLane operator
            against. When ``None`` (default), falls back to ``op.wires``,
            which yields an SPO whose qubit count equals the operator's
            own wire count. Pass an explicit wires register when the
            surrounding circuit is wider than the operator's own support
            (e.g. a single-qubit observable inside an n-qubit script).
            Ignored for ``SparsePauliOp`` and dict inputs.

    Returns:
        The observable as a ``SparsePauliOp``.

    Raises:
        ValueError: If a coefficient is not real, a dict is empty or has keys
            that are not equal-length strings over ``I``, ``X``, ``Y``, ``Z``,
            or a PennyLane operator has no Pauli representation.
    """
    if isinstance(op, SparsePauliOp):
        _assert_hermitian_spo(op)
        return op
    if isinstance(op, Mapping):
        spo = _spo_from_pauli_dict(op)
        _assert_hermitian_spo(spo)
        return spo
    if _is_openfermion_qubit_operator(op):
        spo = qubit_operator_to_spo(op)
        _assert_hermitian_spo(spo)
        return spo
    pl_op = cast("_PennyLaneOperator", op)
    spo = _observable_to_sparse_pauli_op(
        pl_op, wires if wires is not None else pl_op.wires
    )
    _assert_hermitian_spo(spo)
    return spo


def _is_openfermion_qubit_operator(op) -> bool:
    """True if ``op`` is an OpenFermion ``QubitOperator`` (import-free fast path)."""
    openfermion = module_if_imported("openfermion")
    return openfermion is not None and isinstance(op, openfermion.QubitOperator)


def _spo_wires(op: _PennyLaneOperator | SparsePauliOp) -> tuple:
    """Wire mapping aligned with :func:`to_spo` (qubit ``i`` ↔ ``wires[i]``)."""
    if isinstance(op, SparsePauliOp):
        return tuple(range(_require_qiskit_num_qubits(op.num_qubits)))
    return tuple(op.wires)


def _split_identity_terms(spo: SparsePauliOp) -> tuple[SparsePauliOp, SparsePauliOp]:
    """Split ``spo`` into its non-identity terms and its identity terms."""
    identity = ~np.any(spo.paulis.x | spo.paulis.z, axis=1)
    return spo[np.flatnonzero(~identity)], spo[np.flatnonzero(identity)]


def _sort_hamiltonian_terms_spo(
    spo: SparsePauliOp,
    order: Literal["absolute", "magnitude"] = "absolute",
) -> SparsePauliOp:
    """Sort terms ascending by signed coefficient (``"absolute"``) or |coefficient| (``"magnitude"``)."""
    if spo.size <= 1:
        return spo
    coeffs = np.asarray(spo.coeffs.real)
    keys = np.abs(coeffs) if order == "magnitude" else coeffs
    idx = np.argsort(keys, kind="stable")
    return SparsePauliOp(spo.paulis[idx], spo.coeffs[idx])


_HALF_PI = float(np.pi / 2)


def _spo_to_qiskit_basis_gates(
    qc, spo: SparsePauliOp, time, qubits: Sequence[int]
) -> None:
    """Append ``exp(-i * time * c_k * P_k)`` for each term of ``spo`` onto ``qc``, in term order.

    Dispatches on ``time`` — numeric → :func:`_spo_to_qiskit_basis_gates_numeric`;
    symbolic (``Parameter`` / ``ParameterExpression``) →
    :func:`_spo_to_qiskit_basis_gates_symbolic`.
    """
    if isinstance(time, numbers.Real):
        _spo_to_qiskit_basis_gates_numeric(qc, spo, float(time), qubits)
    else:
        _spo_to_qiskit_basis_gates_symbolic(qc, spo, time, qubits)


def _extract_active_pauli_chars(x_row, z_row) -> tuple[np.ndarray, list[str]]:
    """Return ``(active_qubit_indices, pauli_chars)`` for one SPO row.

    Symplectic ``(x, z)`` decoding: ``(0,0) → I`` (skipped), ``(1,0) → X``,
    ``(0,1) → Z``, ``(1,1) → Y``. Active indices are in ascending order.
    """
    active = np.flatnonzero(x_row | z_row)
    chars: list[str] = []
    for q in active:
        xq = x_row[q]
        zq = z_row[q]
        if xq and zq:
            chars.append("Y")
        elif xq:
            chars.append("X")
        else:
            chars.append("Z")
    return active, chars


def _spo_to_qiskit_basis_gates_numeric(
    qc, spo: SparsePauliOp, time: float, qubits: Sequence[int]
) -> None:
    """Numeric-angle fast path; see :func:`_spo_to_qiskit_basis_gates`."""
    qubit_list = list(qubits)

    if len(qubit_list) == 0 or spo.size == 0:
        return

    sub = LieTrotter().synthesize(PauliEvolutionGate(spo, time=time))
    qc.compose(sub, qubits=qubit_list, inplace=True)


def _spo_to_qiskit_basis_gates_symbolic(
    qc, spo: SparsePauliOp, time, qubits: Sequence[int]
) -> None:
    """Pauli-rotation emitter for symbolic ``time``: RZZ for two-body terms, a CX-RZ-CX ladder above.

    Qiskit's ``LieTrotter`` synthesiser only accepts numeric angles, so any
    ``Parameter`` / ``ParameterExpression`` ``time`` comes through here.
    """
    qubit_list = list(qubits)
    x_arr = spo.paulis.x  # bool[N_terms, n_qubits]
    z_arr = spo.paulis.z
    coeffs_real = spo.coeffs.real  # zero-copy view

    for i in range(x_arr.shape[0]):
        active_idx, chars = _extract_active_pauli_chars(x_arr[i], z_arr[i])
        if active_idx.size == 0:
            continue

        active: list[tuple[int, str]] = [
            (qubit_list[q], ch) for q, ch in zip(active_idx, chars)
        ]
        theta = 2 * time * float(coeffs_real[i])

        if len(active) == 1:
            q, ch = active[0]
            if ch == "Z":
                qc.rz(theta, q)
            elif ch == "X":
                qc.rx(theta, q)
            else:
                qc.ry(theta, q)
            continue

        for q, ch in active:
            if ch == "X":
                qc.h(q)
            elif ch == "Y":
                qc.rx(_HALF_PI, q)

        active_qubits = [q for q, _ in active]
        if len(active_qubits) == 2:
            qc.rzz(theta, *active_qubits)
        else:
            for control, target in pairwise(reversed(active_qubits)):
                qc.cx(control, target)
            qc.rz(theta, active_qubits[0])
            for target, control in pairwise(active_qubits):
                qc.cx(control, target)

        for q, ch in active:
            if ch == "X":
                qc.h(q)
            elif ch == "Y":
                qc.rx(-_HALF_PI, q)
