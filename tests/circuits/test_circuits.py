# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from functools import cached_property

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import U2Gate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import SparsePauliOp

from divi.circuits import MetaCircuit, _core
from tests._helpers import exact_match


@pytest.fixture
def plain_dag():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return circuit_to_dag(qc)


@pytest.fixture
def parametric_dag():
    theta = Parameter("theta")
    phi = Parameter("phi")
    qc = QuantumCircuit(2)
    qc.rx(theta, 0)
    qc.ry(phi, 1)
    qc.cx(0, 1)
    return circuit_to_dag(qc), (theta, phi)


_THETA = Parameter("theta")
_PHI = Parameter("phi")


def _meta_of(*circuits, parameters):
    """A MetaCircuit with one body per circuit."""
    return MetaCircuit(
        circuit_bodies=tuple(
            ((("body", index),), circuit_to_dag(circuit))
            for index, circuit in enumerate(circuits)
        ),
        parameters=tuple(parameters),
    )


class _ParameterCountingMeta(MetaCircuit):
    """A subclass caching a value derived from its parameters."""

    @cached_property
    def n_parameters(self) -> int:
        return len(self.parameters)


#: Gates applying ``_THETA`` and the ``(omega, order)`` they give it.
_FREQUENCY_CASES = {
    "bare-rotation": (lambda qc: qc.rx(_THETA, 0), (1.0, 1)),
    "half-angle": (lambda qc: qc.rz(_THETA / 2, 0), (0.5, 1)),
    "controlled-rotation": (lambda qc: qc.crz(_THETA, 0, 1), (0.5, 2)),
    "controlled-x-rotation": (lambda qc: qc.crx(_THETA, 0, 1), (0.5, 2)),
    "controlled-y-rotation": (lambda qc: qc.cry(2 * _THETA, 0, 1), (1.0, 2)),
    "xx-rotation": (lambda qc: qc.rxx(_THETA, 0, 1), (1.0, 1)),
    "yy-rotation": (lambda qc: qc.ryy(_THETA, 0, 1), (1.0, 1)),
    "zx-rotation": (lambda qc: qc.rzx(_THETA, 0, 1), (1.0, 1)),
    "controlled-phase": (lambda qc: qc.cp(_THETA, 0, 1), (0.5, 3)),
    "u2-gate-angle": (lambda qc: qc.append(U2Gate(_THETA, 0.4), [0]), (1.0, 1)),
    "shared-symbol": (lambda qc: (qc.rx(_THETA, 0), qc.ry(2 * _THETA, 1)), (1.0, 3)),
    "constant-offset": (lambda qc: qc.rx(_THETA + 0.3, 0), (1.0, 1)),
    "u-gate-angle": (lambda qc: qc.u(0.1, _THETA, 0.2, 0), (1.0, 1)),
    "two-qubit-rotation": (lambda qc: qc.rzz(1.5 * _THETA, 0, 1), (1.5, 1)),
    "phase-gate": (lambda qc: qc.p(_THETA, 0), (1.0, 1)),
    "non-linear-angle": (lambda qc: qc.rx(_THETA * _THETA, 0), None),
    "incommensurate": (
        lambda qc: (qc.rx(_THETA, 0), qc.ry(np.pi * _THETA, 1)),
        None,
    ),
    "lowered-gate": (lambda qc: qc.cu(_THETA, 0.0, 0.0, 0.0, 0, 1), (0.5, 2)),
    "absent": (lambda qc: qc.h(0), (1.0, 1)),
}


class TestMetaCircuit:
    """Construction, defaults, and setters for the reshaped MetaCircuit."""

    def test_minimal_construction(self, plain_dag):
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),))
        assert meta.circuit_bodies == (((), plain_dag),)
        assert meta.parameters == ()
        assert meta.observable is None
        assert meta.measured_wires == (0, 1)
        assert meta.measurement_qasms == ()
        assert meta.measurement_groups == ()
        assert meta.precision == 8

    def test_with_observable(self, plain_dag):
        obs = SparsePauliOp.from_list([("IZ", 1.0), ("ZI", -1.0)])
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),), observable=obs)
        assert meta.observable == (obs,)

    @pytest.mark.parametrize(
        "assign",
        [
            lambda meta, obs: MetaCircuit(
                circuit_bodies=meta.circuit_bodies, observable=obs
            ),
            lambda meta, obs: meta.set_observable(obs),
            lambda meta, obs: meta.set_observable((obs,)),
        ],
        ids=["constructor", "set_observable", "set_observable-tuple"],
    )
    def test_non_hermitian_observable_raises(self, plain_dag, assign):
        meta = MetaCircuit(
            circuit_bodies=(((), plain_dag),),
            observable=SparsePauliOp.from_list([("IZ", 1.0)]),
        )
        with pytest.raises(ValueError, match="Hermitian"):
            assign(meta, SparsePauliOp.from_list([("ZZ", 1.0j)]))

    def test_observable_is_checked_once_per_assignment_not_per_copy(
        self, plain_dag, mocker
    ):
        check = mocker.spy(_core, "_assert_hermitian_spo")
        obs = SparsePauliOp.from_list([("IZ", 1.0), ("ZI", -1.0)])
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),), observable=obs)
        copied = (
            meta.set_measurement_bodies(())
            .set_qasm_bodies(())
            .set_group_shots([{0: 10}])
        )
        assert check.call_count == 1
        assert copied.observable is meta.observable
        copied.set_observable(obs)
        assert check.call_count == 2

    def test_derive_builds_once_per_circuit_and_not_for_its_copies(
        self, plain_dag, mocker
    ):
        build = mocker.Mock(side_effect=lambda meta: meta.n_qubits)
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),))

        assert meta.derive(build) == meta.derive(build) == 2
        assert build.call_count == 1
        assert meta.set_qasm_bodies(()).derive(build) == 2
        assert build.call_count == 2

    def test_derive_retries_a_build_that_raised(self, plain_dag, mocker):
        build = mocker.Mock(side_effect=[RuntimeError("transient"), 7])
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),))

        with pytest.raises(RuntimeError, match=exact_match("transient")):
            meta.derive(build)

        assert meta.derive(build) == 7

    def test_set_group_shots_refuses_an_empty_allocation_list(self, plain_dag):
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),))
        with pytest.raises(
            ValueError,
            match=exact_match("group_shots needs at least one allocation."),
        ):
            meta.set_group_shots([])

    def test_set_observable_rechecks_the_observable_it_already_holds(self, plain_dag):
        meta = MetaCircuit(
            circuit_bodies=(((), plain_dag),),
            observable=SparsePauliOp.from_list([("IZ", 1.0)]),
        )
        meta.observable[0].coeffs[0] = 1.0j

        with pytest.raises(ValueError, match="Hermitian"):
            meta.set_observable(meta.observable)

    @pytest.mark.parametrize("as_tuple", [False, True], ids=["bare", "tuple"])
    def test_a_validated_observable_skips_the_check(self, plain_dag, as_tuple):
        non_hermitian = SparsePauliOp.from_list([("ZZ", 1.0j)])
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),))

        updated = meta.set_observable(
            (non_hermitian,) if as_tuple else non_hermitian, validated=True
        )

        assert updated.observable == (non_hermitian,)

    def test_set_parameters_replaces_the_parameters(self, plain_dag):
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),), parameters=(_THETA,))

        out = meta.set_parameters([_PHI])

        assert out.parameters == (_PHI,)
        assert meta.parameters == (_THETA,)

    def test_a_copy_does_not_share_derived_values(self, plain_dag, mocker):
        build = mocker.Mock(side_effect=lambda meta: meta.parameters)
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),), parameters=(_THETA,))
        assert meta.derive(build) == (_THETA,)

        copied = meta.set_parameters((_PHI,))

        assert copied.derive(build) == (_PHI,)
        assert meta.derive(build) == (_THETA,)

    def test_tuple_observable_requires_sparse_pauli_ops(self, plain_dag):
        with pytest.raises(TypeError) as exc_info:
            MetaCircuit(
                circuit_bodies=(((), plain_dag),),
                observable=("not an observable",),  # type: ignore[arg-type]
            )
        assert str(exc_info.value) == (
            "MetaCircuit.observable must be a SparsePauliOp or a tuple of "
            "SparsePauliOp instances."
        )

    def test_empty_bodies_raises(self):
        with pytest.raises(ValueError) as exc_info:
            MetaCircuit(circuit_bodies=())
        assert str(exc_info.value) == "MetaCircuit requires at least one circuit body."

    @pytest.mark.parametrize(
        "assign",
        [
            lambda meta: MetaCircuit(circuit_bodies=meta.circuit_bodies, observable=()),
            lambda meta: MetaCircuit(circuit_bodies=meta.circuit_bodies, observable=[]),
            lambda meta: meta.set_observable(()),
            lambda meta: meta.set_observable((), validated=True),
        ],
        ids=["constructor", "constructor-list", "set_observable", "validated"],
    )
    def test_empty_observable_raises(self, plain_dag, assign):
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),))
        with pytest.raises(
            ValueError, match=exact_match("MetaCircuit.observable must not be empty.")
        ):
            assign(meta)

    @pytest.mark.parametrize("wires", [(0, 2), (-1,)], ids=["beyond", "negative"])
    def test_measured_wires_must_name_its_qubits(self, plain_dag, wires):
        with pytest.raises(
            ValueError,
            match=exact_match(
                f"measured_wires {wires} must name qubits of the 2-qubit circuit."
            ),
        ):
            MetaCircuit(circuit_bodies=(((), plain_dag),), measured_wires=wires)

    @pytest.mark.parametrize(
        "readout, measured_wires, n_clbits",
        [
            ({}, (0, 1), 2),
            ({"measured_wires": ()}, (0, 1), 2),
            ({"measured_wires": [1]}, (1,), 1),
            ({"observable": SparsePauliOp("ZZ"), "measured_wires": (1,)}, (1,), 2),
        ],
        ids=["default", "empty", "declared-as-list", "observable"],
    )
    def test_measured_wires_and_classical_bits(
        self, plain_dag, readout, measured_wires, n_clbits
    ):
        """A readout samples its declared wires, else every qubit, one classical bit
        each; measuring an observable keeps one classical bit per qubit."""
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),), **readout)

        assert meta.measured_wires == measured_wires
        assert meta.n_clbits == n_clbits

    def test_set_circuit_bodies_returns_new_instance(self, plain_dag, parametric_dag):
        orig = MetaCircuit(circuit_bodies=(((), plain_dag),))
        new_dag, params = parametric_dag
        bodies = (((("qem", 0),), new_dag),)
        out = orig.set_circuit_bodies(bodies)
        assert out is not orig
        assert out.circuit_bodies == bodies
        # Original untouched.
        assert orig.circuit_bodies == (((), plain_dag),)
        # set_circuit_bodies doesn't mutate parameters — caller re-wraps if needed.
        assert orig.parameters == ()

    def test_keeps_a_body_of_emittable_instructions_as_built(self, plain_dag):
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),))

        assert meta.circuit_bodies[0][1] is plain_dag

    def test_lowers_a_body_outside_the_emitted_gates(self):
        theta = Parameter("theta")
        qc = QuantumCircuit(3)
        qc.mcrx(theta, [0, 1], 2)
        qc.barrier()
        qc.ryy(0.3, 0, 2)

        meta = MetaCircuit(circuit_bodies=(((), circuit_to_dag(qc)),))

        _, dag = meta.circuit_bodies[0]
        names = {node.op.name for node in dag.op_nodes()}
        assert names <= set(_core._QASM2_EMITTED)
        assert "barrier" in names
        assert set(dag_to_circuit(dag).parameters) == {theta}

    def test_set_circuit_bodies_lowers_new_bodies(self, plain_dag):
        qc = QuantumCircuit(2)
        qc.ryy(0.3, 0, 1)
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),))

        out = meta.set_circuit_bodies((((("qem", 0),), circuit_to_dag(qc)),))

        _, dag = out.circuit_bodies[0]
        assert {node.op.name for node in dag.op_nodes()} <= set(_core._QASM2_EMITTED)

    def test_copies_with_the_same_bodies_are_not_lowered_again(self, mocker):
        qc = QuantumCircuit(2)
        qc.ryy(0.3, 0, 1)
        lower = mocker.spy(_core, "lower_to_basis_gates")
        meta = MetaCircuit(circuit_bodies=(((), circuit_to_dag(qc)),))

        meta.set_result_format(None).set_measurement_groups(((),))

        assert lower.call_count == 1

    def test_set_measurement_bodies_returns_new_instance(self, plain_dag):
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),))
        meas = (((("meas", 0),), "measure q[0] -> c[0];\n"),)
        out = meta.set_measurement_bodies(meas)
        assert out is not meta
        assert out.measurement_qasms == meas
        assert meta.measurement_qasms == ()

    def test_set_measurement_groups_returns_new_instance(self, plain_dag):
        meta = MetaCircuit(circuit_bodies=(((), plain_dag),))
        groups: tuple[tuple[object, ...], ...] = ((object(),),)
        out = meta.set_measurement_groups(groups)
        assert out is not meta
        assert out.measurement_groups == groups
        assert meta.measurement_groups == ()

    @pytest.mark.parametrize(
        ("build", "expected"),
        _FREQUENCY_CASES.values(),
        ids=_FREQUENCY_CASES.keys(),
    )
    def test_parameter_frequencies_follow_the_gates(self, build, expected):
        circuit = QuantumCircuit(2)
        build(circuit)

        assert _meta_of(circuit, parameters=(_THETA,)).parameter_frequencies == (
            expected,
        )

    def test_parameter_frequencies_are_ordered_like_the_parameters(self):
        circuit = QuantumCircuit(1)
        circuit.rx(_PHI / 2, 0)
        circuit.ry(_THETA, 0)

        meta = _meta_of(circuit, parameters=(_THETA, _PHI))

        assert meta.parameter_frequencies == ((1.0, 1), (0.5, 1))

    @pytest.mark.parametrize(
        ("other_angle", "expected"),
        [
            (lambda: (_THETA, -_THETA, _THETA), (1.0, 3)),
            (lambda: (_THETA / 2,), (0.5, 2)),
        ],
        ids=["folded", "different-base-frequency"],
    )
    def test_parameter_frequencies_cover_every_body(self, other_angle, expected):
        plain = QuantumCircuit(1)
        plain.rx(_THETA, 0)
        other = QuantumCircuit(1)
        for angle in other_angle():
            other.rx(angle, 0)

        meta = _meta_of(plain, other, parameters=(_THETA,))

        assert meta.parameter_frequencies == (expected,)

    def test_a_copy_with_new_bodies_derives_its_own_frequencies(self):
        first = QuantumCircuit(1)
        first.rx(_THETA, 0)
        meta = _meta_of(first, parameters=(_THETA,))
        assert meta.parameter_frequencies == ((1.0, 1),)
        second = QuantumCircuit(1)
        second.rx(2 * _THETA, 0)

        body = (("body", 0),), circuit_to_dag(second)
        copied = meta.set_circuit_bodies((body,))

        assert copied.parameter_frequencies == ((2.0, 1),)

    def test_a_copy_with_new_parameters_recomputes_frequencies(self):
        circuit = QuantumCircuit(1)
        circuit.rx(_THETA, 0)
        meta = _meta_of(circuit, parameters=(_THETA,))
        assert meta.parameter_frequencies == ((1.0, 1),)

        copied = meta.set_parameters((_THETA, _PHI))

        assert copied.parameter_frequencies == ((1.0, 1), (1, 1))
        assert meta.parameter_frequencies == ((1.0, 1),)

    def test_a_copy_recomputes_a_subclass_cached_property(self, plain_dag):
        meta = _ParameterCountingMeta(
            circuit_bodies=(((), plain_dag),), parameters=(_THETA,)
        )
        assert meta.n_parameters == 1

        copied = meta.set_parameters((_THETA, _PHI))

        assert copied.n_parameters == 2
        assert meta.n_parameters == 1


@pytest.mark.parametrize(
    ("values", "expected"),
    [([0.74, 0.84, 1.16], 0.02), ([1e-6], 1e-6), ([2e-5, 4e-5], 2e-5)],
    ids=["hundredths", "tiny", "tiny-pair"],
)
def test_common_frequency_is_the_largest_shared_divisor(values, expected):
    assert _core._compute_common_frequency(values) == pytest.approx(expected)


@pytest.mark.parametrize(
    "values",
    [[0.5, np.sqrt(2)], [1.0, np.pi], [1.0, 1 / 10001]],
    ids=["irrational-ratio", "pi-multiple", "denominator-past-the-limit"],
)
def test_incommensurate_frequencies_have_no_common_frequency(values):
    assert _core._compute_common_frequency(values) is None


def _build_theta_meta(*angles):
    """A MetaCircuit whose single body applies one ``rx`` per angle."""
    circuit = QuantumCircuit(1)
    for angle in angles:
        circuit.rx(angle, 0)
    return _meta_of(circuit, parameters=(_THETA,))


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        pytest.param((_THETA,), (_THETA,), (1.0, 1), id="equal"),
        pytest.param((_THETA,), (_THETA, _THETA), (1.0, 2), id="larger-order"),
        pytest.param((_THETA,), (_THETA / 2,), (0.5, 2), id="finer-base-frequency"),
        pytest.param((_THETA,), (np.sqrt(2) * _THETA,), None, id="incommensurate"),
        pytest.param((_THETA,), (_THETA * _THETA,), None, id="unknown"),
    ],
)
def test_batch_frequencies_cover_every_circuit(first, second, expected):
    combined = _core.combine_batch_frequencies(
        [_build_theta_meta(*first), _build_theta_meta(*second)]
    )

    assert combined == (expected,)


def test_batch_frequencies_combine_each_parameter_on_its_own():
    first = QuantumCircuit(1)
    first.rx(_THETA, 0)
    first.ry(_PHI, 0)
    second = QuantumCircuit(1)
    second.rx(_THETA, 0)
    second.ry(_PHI * _PHI, 0)

    combined = _core.combine_batch_frequencies(
        [
            _meta_of(first, parameters=(_THETA, _PHI)),
            _meta_of(second, parameters=(_THETA, _PHI)),
        ]
    )

    assert combined == ((1.0, 1), None)
