# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property, lru_cache
from math import gcd, lcm
from typing import Any, TypeVar

import numpy as np
from qiskit.circuit import Parameter, ParameterExpression, QuantumCircuit
from qiskit.circuit.controlflow import (
    CONTROL_FLOW_OP_NAMES,
    get_control_flow_name_mapping,
)
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.quantum_info import PauliList, SparsePauliOp
from qiskit.transpiler import PassManager, Target
from qiskit.transpiler.passes import (
    BasisTranslator,
    HighLevelSynthesis,
    UnitarySynthesis,
)

from divi.circuits._types import QASMTag, ResultFormat
from divi.hamiltonians._term_ops import _assert_hermitian_spo

_T = TypeVar("_T")

# QASM2 gate name per Qiskit gate name: the basis every MetaCircuit body is
# lowered to.
_QISKIT_TO_QASM2 = {
    "id": "id",
    "x": "x",
    "y": "y",
    "z": "z",
    "h": "h",
    "s": "s",
    "sdg": "sdg",
    "sx": "sx",
    "sxdg": "sxdg",
    "t": "t",
    "tdg": "tdg",
    "rx": "rx",
    "ry": "ry",
    "rz": "rz",
    "p": "u1",  # QASM2's qelib1.inc spells PhaseShift as u1
    "u2": "u2",
    "u": "u3",  # QASM2's qelib1.inc spells U(θ,φ,λ) as u3
    "cx": "cx",
    "cz": "cz",
    "crx": "crx",
    "cry": "cry",
    "crz": "crz",
    "swap": "swap",
    "rzz": "rzz",
    "rxx": "rxx",
    "ccx": "ccx",
    "cswap": "cswap",
}

# Every instruction the body emitter writes: the basis gates plus barriers.
_QASM2_EMITTED = {**_QISKIT_TO_QASM2, "barrier": "barrier"}


@lru_cache(maxsize=None)
def _basis_target(basis_gates: frozenset[str]) -> tuple[list[str], Target]:
    """Instructions and target ``transpile`` builds from ``basis_gates``."""
    instructions = sorted(
        {*basis_gates, "measure", "delay", "reset", *CONTROL_FLOW_OP_NAMES}
    )
    target = Target.from_configuration(
        basis_gates=instructions, custom_name_mapping=get_control_flow_name_mapping()
    )
    return instructions, target


def lower_to_basis_gates(
    circuit: QuantumCircuit, basis_gates: Sequence[str] = tuple(_QISKIT_TO_QASM2)
) -> QuantumCircuit:
    """Rewrite ``circuit`` gate by gate into ``basis_gates``.

    Runs the passes ``transpile(..., optimization_level=0)`` runs without a
    coupling map, without loading qiskit's transpiler plugins. Clifford+T bases
    are not supported: ``transpile`` routes them through a separate synthesis
    pipeline.
    """
    basis, target = _basis_target(frozenset(basis_gates))
    return PassManager(
        [
            UnitarySynthesis(basis, approximation_degree=1.0, target=target),
            HighLevelSynthesis(
                target=target,
                use_qubit_indices=True,
                equivalence_library=SessionEquivalenceLibrary,
                basis_gates=basis,
                qubits_initially_zero=True,
            ),
            BasisTranslator(SessionEquivalenceLibrary, basis, target),
        ]
    ).run(circuit)


def _lower_to_emitted_gates(dag: DAGCircuit) -> DAGCircuit:
    """``dag``, rewritten into basis gates if it holds any other instruction."""
    if dag.count_ops(recurse=False).keys() <= _QASM2_EMITTED.keys():
        return dag
    return circuit_to_dag(lower_to_basis_gates(dag_to_circuit(dag)))


def flatten_observable_tuple(
    observable: Sequence[SparsePauliOp],
) -> tuple[SparsePauliOp, list[list[int]]]:
    """Flatten a tuple of observables into a single union ``SparsePauliOp``.

    Pauli terms that appear in multiple observables (or repeat within one)
    collapse to a single union slot, in order of first appearance. The union's
    coefficient on a slot is the sum of every owning observable's *absolute*
    coefficient on that Pauli (the weights used by shot allocation).

    Args:
        observable: Non-empty tuple of Hermitian ``SparsePauliOp`` of one width.

    Returns:
        ``(union, per_obs_term_indices)``:

        * ``union`` — a ``SparsePauliOp`` whose Pauli terms are the unique
          Paulis across all observables, with absolute-summed coefficients.
        * ``per_obs_term_indices`` — for each observable in tuple-order, a
          list whose ``k``-th entry is the union slot index of that
          observable's ``k``-th Pauli term.
    """
    if not observable:
        raise ValueError("flatten_observable_tuple requires at least one observable.")

    z = np.concatenate([obs.paulis.z for obs in observable])
    x = np.concatenate([obs.paulis.x for obs in observable])
    if not len(z):
        raise ValueError(
            "flatten_observable_tuple: every observable in the tuple is empty."
        )

    packed = np.packbits(np.concatenate([z, x], axis=1), axis=1)
    keys = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    by_appearance = np.argsort(first)
    slots = np.argsort(by_appearance)[inverse]

    coeffs = np.bincount(
        slots,
        weights=np.concatenate([np.abs(obs.coeffs.real) for obs in observable]),
        minlength=len(first),
    )
    rows = first[by_appearance]
    union = SparsePauliOp(
        PauliList.from_symplectic(z[rows], x[rows]),
        coeffs=coeffs.astype(complex),
    )
    bounds = np.cumsum([len(obs) for obs in observable])[:-1]
    return union, [part.tolist() for part in np.split(slots, bounds)]


#: Default precision of numeric parameter values rendered into QASM; a program
#: overrides it with ``QuantumProgram(precision=...)``.
DEFAULT_PRECISION = 8


#: Frequency gaps each parametric gate contributes per unit of its angle.
_GATE_FREQUENCY_GAPS: dict[str, tuple[float, ...]] = {
    "rx": (1.0,),
    "ry": (1.0,),
    "rz": (1.0,),
    "rxx": (1.0,),
    "rzz": (1.0,),
    "p": (1.0,),
    "u": (1.0,),
    "u2": (1.0,),
    "crx": (0.5, 1.0),
    "cry": (0.5, 1.0),
    "crz": (0.5, 1.0),
}


def _combine_occurrence_frequencies(
    occurrences_per_body: Sequence[Sequence[Sequence[float]]],
) -> tuple[float, int] | None:
    """One parameter's ``(omega, order)`` from its gate occurrences in each body.

    ``omega`` divides every occurrence's frequencies; ``order`` is the largest
    body's sum of per-occurrence maxima, in units of ``omega``. A parameter
    that moves no gate gets ``(1, 1)``.
    """
    values = [
        frequency
        for body in occurrences_per_body
        for occurrence in body
        for frequency in occurrence
        if frequency > 1e-12
    ]
    if not values:
        return 1.0, 1
    omega = _compute_common_frequency(values)
    if omega is None:
        return None
    order = max(
        round(sum(max(occurrence) for occurrence in body) / omega)
        for body in occurrences_per_body
    )
    return omega, order


def combine_batch_frequencies(
    metas: Iterable[MetaCircuit],
) -> tuple[tuple[float, int] | None, ...]:
    """Each parameter's ``(omega, order)`` across circuits sharing their parameters.

    ``omega`` divides every circuit's; ``order`` is the largest circuit's, in
    units of ``omega``. An entry is ``None`` where any circuit's is.
    """
    return tuple(
        None
        if None in entries
        else _combine_occurrence_frequencies(
            [[[omega]] * order for omega, order in entries]
        )
        for entries in zip(*(meta.parameter_frequencies for meta in metas))
    )


def _compute_common_frequency(values: Sequence[float]) -> float | None:
    """The largest frequency every value is an integer multiple of, or ``None``
    when their ratios need a denominator above 10 000."""
    scale = max(values)
    ratios = [float(value) / scale for value in values]
    rational = [Fraction(ratio).limit_denominator(10_000) for ratio in ratios]
    if any(
        not np.isclose(float(fraction), ratio, rtol=1e-10, atol=1e-12)
        for fraction, ratio in zip(rational, ratios)
    ):
        return None
    denominator = lcm(*(fraction.denominator for fraction in rational))
    numerators = (
        fraction.numerator * (denominator // fraction.denominator)
        for fraction in rational
    )
    return scale * gcd(*numerators) / denominator


def _lower_bodies(
    bodies: Sequence[tuple[QASMTag, DAGCircuit]],
) -> tuple[tuple[QASMTag, DAGCircuit], ...]:
    """``bodies`` lowered to the emitter's gates, kept as given when already so.

    Raises:
        ValueError: If ``bodies`` is empty.
    """
    if not bodies:
        raise ValueError("MetaCircuit requires at least one circuit body.")
    lowered = tuple((tag, _lower_to_emitted_gates(dag)) for tag, dag in bodies)
    if isinstance(bodies, tuple) and all(
        new is old for (_, new), (_, old) in zip(lowered, bodies)
    ):
        return bodies
    return lowered


def _wrap_observable(
    observable: SparsePauliOp | Iterable[SparsePauliOp] | None,
) -> tuple[SparsePauliOp, ...] | None:
    """``observable`` as a tuple.

    Raises:
        ValueError: If the tuple is empty.
    """
    if isinstance(observable, SparsePauliOp):
        return (observable,)
    if observable is not None and not isinstance(observable, tuple):
        observable = tuple(observable)
    if observable == ():
        raise ValueError("MetaCircuit.observable must not be empty.")
    return observable


def _check_observable(observable: Iterable[SparsePauliOp]) -> None:
    """Raise unless every entry of ``observable`` is a Hermitian ``SparsePauliOp``."""
    for obs in observable:
        if not isinstance(obs, SparsePauliOp):
            raise TypeError(
                "MetaCircuit.observable must be a SparsePauliOp or a "
                "tuple of SparsePauliOp instances."
            )
        _assert_hermitian_spo(obs)


def _resolve_measured_wires(wires: Iterable[int], n_qubits: int) -> tuple[int, ...]:
    """``wires`` as a tuple, every qubit when empty.

    Raises:
        ValueError: If a wire is not a qubit of the ``n_qubits``-qubit circuit.
    """
    if not isinstance(wires, tuple):
        wires = tuple(int(wire) for wire in wires)
    wires = wires or tuple(range(n_qubits))
    if wires and (min(wires) < 0 or max(wires) >= n_qubits):
        raise ValueError(
            f"measured_wires {wires} must name qubits of the {n_qubits}-qubit circuit."
        )
    return wires


@dataclass(frozen=True)
class MetaCircuit:
    """Logical circuit IR.

    Stores one or more tagged :class:`~qiskit.dagcircuit.DAGCircuit`
    bodies together with the parameters that appear in them, the
    observable or measured wires to read out, and the (already-serialised)
    measurement QASM strings produced by
    :class:`~divi.pipeline.stages.MeasurementStage`.

    The DAGCircuit bodies are the long-lived working IR for all stages that
    mutate circuits at the gate level (QEM folding, Pauli twirling, QuEPP
    path enumeration).  QASM2 text is produced only once per parametric
    body — inside :class:`~divi.pipeline.stages.ParameterBindingStage` when
    it builds a :class:`~divi.circuits.QASMTemplate` — and once at
    compilation time when bound bodies are concatenated with the
    pre-serialised measurement QASMs.

    Construction and the ``set_*`` copies rewrite any body holding an
    instruction outside the QASM emitter's basis gates (and barriers) into
    those gates, so every stage sees the same gate set.
    """

    circuit_bodies: tuple[tuple[QASMTag, DAGCircuit], ...]
    """Tagged parametric DAGs. Every body shares the same logical qubit layout."""

    parameters: tuple[Parameter, ...] = ()
    """Ordered Qiskit Parameter objects referenced by the DAGs.
    Order matches the flat parameter-values array fed by
    :class:`~divi.pipeline.stages.ParameterBindingStage`."""

    observable: SparsePauliOp | tuple[SparsePauliOp, ...] | None = None
    """Observable(s) for expectation-value measurements.

    * ``None`` — probs/counts measurement (uses :attr:`measured_wires` instead).
    * ``SparsePauliOp`` — accepted as input; ``__post_init__`` wraps it
      in a length-1 tuple.
    * ``tuple[SparsePauliOp, ...]`` — canonical stored form, never empty; one
      mitigated expectation value per entry. Other sequences are converted."""

    measured_wires: tuple[int, ...] = ()
    """Qubits a probs/counts readout samples, bit ``k`` of each result key being
    wire ``measured_wires[k]``; every qubit when empty. Unused while an
    observable is set."""

    measurement_qasms: tuple[tuple[QASMTag, str], ...] = ()
    """Pre-serialised, non-parametric OpenQASM 2.0 measurement strings
    (diagonalising gates + ``measure`` instructions), one per commuting
    observable group. Populated by ``MeasurementStage.set_measurement_bodies``."""

    qasm_bodies: tuple[tuple[QASMTag, str], ...] = ()
    """OpenQASM 2.0 body strings at the current binding level.

    One slot carries a body through progressive binding by the parameter-binding
    stages: :class:`~divi.pipeline.stages.DataBindingStage` parks per-sample
    *partial* bodies (data substituted, weight placeholders kept), which
    :class:`~divi.pipeline.stages.ParameterBindingStage` consults by ``body_tag``
    prefix before falling back to serialising ``circuit_bodies`` via
    :func:`~divi.circuits.dag_to_qasm_body`; that stage then renders either
    *fully bound* bodies (no placeholders) or *template* bodies (placeholders
    preserved for backend substitution). The compilation pass reads this slot
    when non-empty, else serialises ``circuit_bodies`` on the fly.
    """

    measurement_groups: tuple[tuple[object, ...], ...] = ()
    """Cached grouped observables set by
    :class:`~divi.pipeline.stages.MeasurementStage`."""

    result_format: ResultFormat | None = None
    """Canonical format the raw backend results should be converted into.
    Set by a measurement stage; read by ``pipeline.run()``."""

    group_shots: tuple[Mapping[int, int], ...] | None = None
    """Per-observable-group shot allocations (``group_index -> shots``) when a
    ``shot_distribution`` or estimator samples are active; ``None`` otherwise. One
    entry applies to every parameter set; several give one entry per parameter
    set."""

    backend_ham_ops: str | None = None
    """Observable string handed to a backend that computes expectation values
    itself; ``None`` for counts-based paths."""

    precision: int = DEFAULT_PRECISION
    """Precision of numeric parameter values in QASM. Magnitudes of 0.1 and
    above render to this many decimal places and smaller nonzero ones to this
    many significant figures (exponent notation where needed), so tiny angles
    never round to zero."""

    _derived: dict[Callable[..., Any], Any] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )
    """Values :meth:`derive` computed from this circuit; never copied to another."""

    def __post_init__(self):
        """Lower the bodies to the emitter's gates and validate the shape."""
        self._normalise_fields(("circuit_bodies", "observable", "measured_wires"))

    def _normalise_fields(
        self, changed: Iterable[str], *, validated_observable: bool = False
    ) -> None:
        """Normalise and check the fields named in ``changed``; the observable's
        type and Hermitian check is skipped when ``validated_observable``."""
        changed = set(changed)
        if "circuit_bodies" in changed:
            object.__setattr__(
                self, "circuit_bodies", _lower_bodies(self.circuit_bodies)
            )
        if "observable" in changed:
            observable = _wrap_observable(self.observable)
            if observable is not None and not validated_observable:
                _check_observable(observable)
            object.__setattr__(self, "observable", observable)
        if changed & {"circuit_bodies", "measured_wires"}:
            object.__setattr__(
                self,
                "measured_wires",
                _resolve_measured_wires(self.measured_wires, self.n_qubits),
            )

    def _copy_with(
        self, *, validated_observable: bool = False, **changes: Any
    ) -> MetaCircuit:
        """A copy with ``changes`` applied and only the changed fields rechecked."""
        new = copy.copy(self)
        for name, value in changes.items():
            object.__setattr__(new, name, value)
        object.__setattr__(new, "_derived", {})
        for name in _find_cached_properties(type(new)):
            new.__dict__.pop(name, None)
        new._normalise_fields(changes, validated_observable=validated_observable)
        return new

    @property
    def n_qubits(self) -> int:
        """Number of qubits in the circuit (from the first body DAG)."""
        _, dag = self.circuit_bodies[0]
        return dag.num_qubits()

    @property
    def n_clbits(self) -> int:
        """Classical register width, one bit per measured wire, or per qubit when
        the circuit measures an observable."""
        if self.observable is not None:
            return self.n_qubits
        return len(self.measured_wires)

    @property
    def is_unmeasured(self) -> bool:
        """Whether every expectation value is an exact constant, so no circuit runs."""
        return (
            self.result_format is ResultFormat.EXPVALS
            and self.observable is not None
            and all(obs.size == 0 for obs in self.observable)
        )

    @cached_property
    def parameter_frequencies(self) -> tuple[tuple[float, int] | None, ...]:
        """Each parameter's ``(omega, order)`` across all bodies, derived from
        the gates it drives.

        A parameter that drives no gate gets ``(1, 1)``. An entry is ``None``
        for a non-linear or symbol-dependent angle, or incommensurate
        frequencies.
        """
        indices = {parameter: index for index, parameter in enumerate(self.parameters)}
        occurrences = [[[] for _ in self.parameters] for _ in self.circuit_bodies]
        unsupported: set[int] = set()
        for body, (_, dag) in zip(occurrences, self.circuit_bodies):
            for node in dag.op_nodes():
                for angle in node.op.params:
                    if not isinstance(angle, ParameterExpression):
                        continue
                    for symbol in angle.parameters:
                        index = indices.get(symbol)
                        if index is None:
                            continue
                        slope = angle.gradient(symbol)
                        if isinstance(slope, ParameterExpression):
                            unsupported.add(index)
                            continue
                        gaps = _GATE_FREQUENCY_GAPS[node.op.name]
                        body[index].append([abs(float(slope)) * gap for gap in gaps])
        return tuple(
            None
            if index in unsupported
            else _combine_occurrence_frequencies([body[index] for body in occurrences])
            for index in range(len(self.parameters))
        )

    def derive(self, build: Callable[[MetaCircuit], _T]) -> _T:
        """``build(self)``, computed on the first call with ``build`` and reused
        for as long as this circuit lives. ``build`` must depend only on the
        circuit."""
        if build not in self._derived:
            self._derived[build] = build(self)
        return self._derived[build]

    def set_circuit_bodies(
        self, bodies: Sequence[tuple[QASMTag, DAGCircuit]]
    ) -> MetaCircuit:
        """Return a new MetaCircuit with updated circuit-body DAGs."""
        return self._copy_with(circuit_bodies=bodies)

    def set_observable(
        self,
        observable: SparsePauliOp | tuple[SparsePauliOp, ...],
        *,
        validated: bool = False,
    ) -> MetaCircuit:
        """Return a new MetaCircuit measuring *observable* instead.

        Lets a stage refine what is measured downstream — for example by
        splitting a multi-term observable into its individual Pauli terms,
        so the measurement stage reports each separately. ``validated=True``
        skips the type and Hermitian checks, for an observable derived from
        one that passed them, such as a subset of its terms.
        """
        return self._copy_with(observable=observable, validated_observable=validated)

    def set_parameters(self, parameters: Sequence[Parameter]) -> MetaCircuit:
        """Return a new MetaCircuit with its ordered parameters replaced."""
        return self._copy_with(parameters=tuple(parameters))

    def set_measurement_bodies(
        self, bodies: Sequence[tuple[QASMTag, str]]
    ) -> MetaCircuit:
        """Return a new MetaCircuit with updated measurement QASMs."""
        return self._copy_with(measurement_qasms=bodies)

    def set_qasm_bodies(self, bodies: Sequence[tuple[QASMTag, str]]) -> MetaCircuit:
        """Return a new MetaCircuit with updated QASM body strings."""
        return self._copy_with(qasm_bodies=bodies)

    def set_measurement_groups(
        self, measurement_groups: Sequence[tuple[object, ...]]
    ) -> MetaCircuit:
        """Return a new MetaCircuit with updated measurement groups."""
        return self._copy_with(measurement_groups=measurement_groups)

    def set_result_format(self, result_format: ResultFormat) -> MetaCircuit:
        """Return a new MetaCircuit with the result format set."""
        return self._copy_with(result_format=result_format)

    def set_group_shots(self, group_shots: Sequence[Mapping[int, int]]) -> MetaCircuit:
        """Return a new MetaCircuit with its shot allocations set: one entry for
        every parameter set, or one per parameter set.

        Raises:
            ValueError: If ``group_shots`` is empty.
        """
        if not group_shots:
            raise ValueError("group_shots needs at least one allocation.")
        return self._copy_with(group_shots=tuple(group_shots))

    def set_backend_ham_ops(self, ham_ops: str) -> MetaCircuit:
        """Return a new MetaCircuit with the backend observable string set."""
        return self._copy_with(backend_ham_ops=ham_ops)


@lru_cache(maxsize=None)
def _find_cached_properties(cls: type) -> tuple[str, ...]:
    """Names of the cached properties ``cls`` and its bases define."""
    return tuple(
        name
        for klass in cls.__mro__
        for name, value in vars(klass).items()
        if isinstance(value, cached_property)
    )
