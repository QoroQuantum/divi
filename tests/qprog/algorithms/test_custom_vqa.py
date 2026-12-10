# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

from divi.pipeline.stages import DataBindingStage
from divi.qprog.algorithms import CustomVQA
from divi.qprog.checkpointing import CheckpointConfig
from divi.qprog.mixins import DataBindingMixin
from divi.qprog.optimizers import MonteCarloOptimizer, ScipyMethod, ScipyOptimizer
from tests._helpers import exact_match
from tests.qprog._helpers import (
    central_difference_hessian_of_loss,
    central_difference_of_loss,
)
from tests.qprog._program_contracts import (
    ObservableMeasuringContractsBase,
    verify_correct_circuit_count,
    verify_cost_circuit,
)


def _cost_stage_types(program):
    """Stage types of the program's assembled cost-protocol pipeline."""
    pipeline = program._build_preprocessor_pipeline(program.cost_preprocessor())
    return [type(stage) for stage in pipeline.stages]


def _indexed_data_then_weight(qp):
    def circuit(x, w):
        qp.RX(x[0], wires=0)
        qp.RX(x[1], wires=1)
        qp.RY(w, wires=0)
        return qp.expval(qp.Z(0))

    return circuit


def _scalar_data_then_weight(qp):
    def circuit(x, w):
        qp.RX(x, wires=0)
        qp.RY(w, wires=0)
        return qp.expval(qp.Z(0))

    return circuit


def _indexed_weights_then_data(qp):
    def circuit(w, x):
        qp.RY(w[0], wires=0)
        qp.RY(w[1], wires=1)
        qp.RX(x[0], wires=0)
        return qp.expval(qp.Z(0))

    return circuit


def _unexpected_optional_probe(*args, **kwargs):
    raise AssertionError("Qiskit input must not probe optional frontends")


def _rxx_rzz_circuit(lowered: bool) -> QuantumCircuit:
    """``rxx`` then ``rzz`` between ``h(0)`` gates, natively or in basis gates."""
    theta, phi = Parameter("theta"), Parameter("phi")
    qc = QuantumCircuit(2, 2)
    if lowered:
        qc.h([0, 1])
        qc.cx(0, 1)
        qc.rz(phi, 1)
        qc.cx(0, 1)
        qc.h([0, 1])
    else:
        qc.rxx(phi, 0, 1)
    qc.h(0)
    if lowered:
        qc.cx(0, 1)
        qc.rz(theta, 1)
        qc.cx(0, 1)
    else:
        qc.rzz(theta, 0, 1)
    qc.h(0)
    qc.measure([0, 1], [0, 1])
    return qc


@pytest.fixture
def simple_quantum_script(qp):
    """Fixture for a simple parameterized QuantumScript."""
    ops = [qp.RX(0.0, wires=0), qp.RZ(0.0, wires=0)]
    measurements = [qp.expval(qp.Z(0))]
    return qp.tape.QuantumScript(ops=ops, measurements=measurements)


@pytest.fixture
def make_custom_vqa(request, dummy_simulator, default_optimizer):
    """Build a CustomVQA from the standard test defaults.

    ``qscript`` defaults to ``simple_quantum_script`` and ``backend`` /
    ``optimizer`` to the dummy simulator / default optimizer; any can be
    overridden per call (e.g. e2e tests pass ``backend=default_test_simulator``).
    """

    def _make(**kwargs):
        if "qscript" not in kwargs:
            kwargs["qscript"] = request.getfixturevalue("simple_quantum_script")
        kwargs.setdefault("backend", dummy_simulator)
        kwargs.setdefault("optimizer", default_optimizer)
        return CustomVQA(**kwargs)

    return _make


@pytest.fixture
def qiskit_circuit_with_measurements():
    """Fixture for a Qiskit QuantumCircuit with measurements."""
    theta = Parameter("theta")
    phi = Parameter("phi")
    qc = QuantumCircuit(1, 1)
    qc.rx(theta, 0)
    qc.rz(phi, 0)
    qc.measure(0, 0)
    return qc


@pytest.fixture
def qiskit_circuit_no_measurements():
    """Fixture for a Qiskit QuantumCircuit without measurements."""
    theta = Parameter("theta")
    phi = Parameter("phi")
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    qc.rz(phi, 0)
    return qc


@pytest.fixture
def qiskit_circuit_multi_qubit_all_measured():
    """Fixture for a multi-qubit Qiskit circuit with all qubits measured."""
    theta = Parameter("theta")
    phi = Parameter("phi")
    alpha = Parameter("alpha")
    qc = QuantumCircuit(3, 3)
    qc.rx(theta, 0)
    qc.ry(phi, 1)
    qc.rz(alpha, 2)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    return qc


@pytest.fixture
def qiskit_circuit_multi_qubit_partial_measured():
    """Fixture for a multi-qubit Qiskit circuit with only some qubits measured."""
    theta = Parameter("theta")
    phi = Parameter("phi")
    alpha = Parameter("alpha")
    qc = QuantumCircuit(3, 2)
    qc.rx(theta, 0)
    qc.ry(phi, 1)
    qc.rz(alpha, 2)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure(0, 0)  # Only qubit 0 measured
    qc.measure(2, 1)  # Only qubit 2 measured (qubit 1 not measured)
    return qc


@pytest.fixture
def qiskit_circuit_remeasured(qiskit_circuit_multi_qubit_partial_measured):
    """The partially measured circuit, its qubits read out of order and twice."""
    qc = qiskit_circuit_multi_qubit_partial_measured.remove_final_measurements(
        inplace=False
    )
    qc.add_register(ClassicalRegister(3))
    qc.measure([2, 0, 2], [0, 1, 2])
    return qc


@pytest.fixture
def qiskit_circuit_complex_gates():
    """Fixture for a Qiskit circuit with complex gate sequences."""
    theta = Parameter("theta")
    phi = Parameter("phi")
    beta = Parameter("beta")
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.rx(theta, 0)
    qc.ry(phi, 1)
    qc.cx(0, 1)
    qc.rz(beta, 0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    return qc


class TestInitialization:
    """Test suite for CustomVQA initialization."""

    def test_qiskit_input_does_not_probe_pennylane(
        self,
        qiskit_circuit_with_measurements,
        dummy_simulator,
        default_optimizer,
        monkeypatch,
    ):
        monkeypatch.setattr(
            "divi.qprog.algorithms._custom_vqa.module_if_imported",
            _unexpected_optional_probe,
        )

        program = CustomVQA(
            qscript=qiskit_circuit_with_measurements,
            backend=dummy_simulator,
            optimizer=default_optimizer,
        )

        assert program.n_qubits == 1

    @pytest.mark.parametrize(
        "circuit_fixture,expected_n_qubits",
        [
            ("simple_quantum_script", 1),
            ("qiskit_circuit_with_measurements", 1),
        ],
    )
    def test_basic_initialization(
        self, circuit_fixture, expected_n_qubits, make_custom_vqa, request
    ):
        """Test basic initialization with both QuantumScript and Qiskit inputs."""
        circuit = request.getfixturevalue(circuit_fixture)
        program = make_custom_vqa(qscript=circuit)

        assert program.qscript is circuit
        assert program.n_qubits == expected_n_qubits
        assert program.n_layers == 1
        assert program.n_params_per_layer == 2
        assert program.param_shape == (2,)
        assert isinstance(program.cost_hamiltonian, SparsePauliOp)
        verify_cost_circuit(program)

    @pytest.mark.parametrize(
        "param_shape,expected_shape",
        [
            (None, (2,)),
            (2, (2,)),
            ((2,), (2,)),
            ((1, 2), (1, 2)),
            (np.int64(2), (2,)),
            ((np.int64(1), np.int32(2)), (1, 2)),
            (np.array([1, 2]), (1, 2)),
            ((1, -1), (1, 2)),
        ],
    )
    def test_param_shape_variations(self, param_shape, expected_shape, make_custom_vqa):
        """Test initialization with various parameter shape formats."""
        program = make_custom_vqa(param_shape=param_shape)

        assert program.param_shape == expected_shape
        assert all(type(dim) is int for dim in program.param_shape)
        assert program.n_params_per_layer == 2

    @pytest.mark.parametrize(
        "param_shape",
        [True, (True, 2), (2.0,), np.float64(2.0), np.array([1.0, 2.0])],
        ids=["bool", "bool-entry", "float-entry", "numpy-float", "float-array"],
    )
    def test_param_shape_rejects_non_integer_entries(
        self, param_shape, make_custom_vqa
    ):
        with pytest.raises(TypeError):
            make_custom_vqa(param_shape=param_shape)

    def test_qnode_input_is_converted_to_quantum_script(self, qp, make_custom_vqa):
        """QNode inputs are accepted and converted via PennyLaneSpecStage."""
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(theta, phi):
            qp.RX(theta, wires=0)
            qp.RZ(phi, wires=0)
            return qp.expval(qp.Z(0))

        program = make_custom_vqa(qscript=circuit)
        assert isinstance(program.qscript, qp.tape.QuantumScript)
        assert program.n_qubits == 1
        assert program.n_params_per_layer == 2

    def test_reused_qnode_arg_ties_to_one_parameter(
        self, qp, default_test_simulator, make_custom_vqa
    ):
        """A function argument reused across gates is ONE optimizer knob.

        ``def c(x): RX(x); RX(x); RX(x)`` is a single trainable parameter in
        PennyLane (<Z> = cos(3x)); divi must tie the three gates to one
        parameter rather than exposing three independent ones.
        """
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(x):
            for _ in range(3):
                qp.RX(x, wires=0)
            return qp.expval(qp.Z(0))

        program = make_custom_vqa(qscript=circuit, backend=default_test_simulator)
        assert program.param_shape == (1,)
        # <Z>([0.3]) should match cos(3 * 0.3) = cos(0.9), not be untied.
        loss = program._evaluate_cost_param_sets(np.array([[0.3]]))[0]
        assert loss == pytest.approx(np.cos(0.9), abs=1e-9)

    def test_qnode_arg_expression_preserves_coefficient(
        self, qp, default_test_simulator, make_custom_vqa
    ):
        """A ``ParameterExpression`` arg (``RX(2*theta)``) keeps its coefficient.

        <Z> at theta=0.4 is cos(2*0.4) = cos(0.8), not cos(0.4).
        """
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(theta):
            qp.RX(2 * theta, wires=0)
            return qp.expval(qp.Z(0))

        program = make_custom_vqa(qscript=circuit, backend=default_test_simulator)
        assert program.param_shape == (1,)
        loss = program._evaluate_cost_param_sets(np.array([[0.4]]))[0]
        assert loss == pytest.approx(np.cos(0.8), abs=1e-9)

    def test_qiskit_parameter_names_preserved(
        self, qiskit_circuit_with_measurements, make_custom_vqa
    ):
        """Test that Qiskit parameter names are preserved in sympy symbols."""
        program = make_custom_vqa(qscript=qiskit_circuit_with_measurements)

        symbols = program.cost_circuit.parameters
        symbol_names = [str(sym) for sym in symbols]
        assert "theta" in symbol_names
        assert "phi" in symbol_names

    @pytest.mark.parametrize("name", ["q", "c", "h"])
    def test_a_parameter_named_like_a_qasm_token_evaluates(
        self, make_custom_vqa, default_test_simulator, name
    ):
        theta = Parameter(name)
        qc = QuantumCircuit(1, 1)
        qc.ry(theta / 3, 0)
        qc.measure(0, 0)
        program = make_custom_vqa(qscript=qc, backend=default_test_simulator)

        (loss,) = program._evaluate_cost_param_sets(np.array([[0.9]])).values()

        assert loss == pytest.approx(np.cos(0.3))

    def test_random_starts_span_each_parameter_period(self, make_custom_vqa):
        half, full = Parameter("a"), Parameter("b")
        qc = QuantumCircuit(1, 1)
        qc.h(0)
        qc.rz(half / 2, 0)
        qc.rz(full, 0)
        qc.measure(0, 0)
        program = make_custom_vqa(
            qscript=qc,
            optimizer=MonteCarloOptimizer(population_size=200, n_best_sets=1),
            seed=0,
        )

        starts = program._initialize_param_sets()

        assert 2 * np.pi < starts[:, 0].max() < 4 * np.pi
        assert starts[:, 1].max() < 2 * np.pi

    def test_supervised_derivatives_match_central_differences(
        self, make_custom_vqa, route_backend
    ):
        """A data parameter between two weights keeps the weights' columns."""
        first, data, second = Parameter("a"), Parameter("b"), Parameter("c")
        qc = QuantumCircuit(2, 2)
        qc.ry(first, 0)
        qc.ry(data, 1)
        qc.cx(0, 1)
        qc.rx(second, 1)
        qc.measure([0, 1], [0, 1])
        program = make_custom_vqa(
            qscript=qc,
            data=[1],
            feature_batch=np.array([[0.2], [0.9], [-0.4]]),
            labels=np.array([0.3, -0.5, 1.1]),
            backend=route_backend.backend,
        )
        params = np.array([0.4, -0.7])

        (gradient,) = program._evaluate_gradients(params)

        np.testing.assert_allclose(
            gradient, central_difference_of_loss(program, params), rtol=0, atol=1e-6
        )
        np.testing.assert_allclose(
            program._evaluate_hessian(params),
            central_difference_hessian_of_loss(program, params),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_parameter_space_covers_the_weights_only(self, make_custom_vqa):
        first, data, second = Parameter("a"), Parameter("b"), Parameter("c")
        qc = QuantumCircuit(1, 1)
        qc.ry(first, 0)
        qc.ry(data, 0)
        qc.rz(second / 2, 0)
        qc.measure(0, 0)
        program = make_custom_vqa(
            qscript=qc,
            data=[1],
            feature_batch=np.array([[0.2], [0.9]]),
        )

        assert program.parameter_space.frequencies == ((1.0, 1), (0.5, 1))

    def test_qiskit_circuit_no_measurements_warns(
        self, qiskit_circuit_no_measurements, make_custom_vqa
    ):
        """Test that Qiskit circuit without measurements warns and defaults to all wires."""
        with pytest.warns(
            UserWarning,
            match=exact_match(
                "Provided QuantumCircuit has no measurement operations. "
                "Defaulting to all wires."
            ),
        ):
            program = make_custom_vqa(qscript=qiskit_circuit_no_measurements)

        assert program.n_qubits == 1
        assert isinstance(program.cost_hamiltonian, SparsePauliOp)

    def test_defaults(self, qiskit_circuit_multi_qubit_all_measured, make_custom_vqa):
        """Plain construction neither warns nor binds data, and each measured
        wire contributes one unit-weight ``Z``."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            program = make_custom_vqa(qscript=qiskit_circuit_multi_qubit_all_measured)

        assert program.max_iterations == 10
        assert program.loss_reduction == "mean"
        assert program.cost_hamiltonian.equiv(SparsePauliOp(["IIZ", "IZI", "ZII"]))

    def test_gates_after_a_mid_circuit_measurement_are_kept(self, make_custom_vqa):
        theta, phi = Parameter("theta"), Parameter("phi")
        qc = QuantumCircuit(2, 2)
        qc.rx(theta, 0)
        qc.measure(0, 0)
        qc.ry(phi, 1)
        qc.measure(1, 1)

        program = make_custom_vqa(qscript=qc)

        assert program.param_shape == (2,)

    @pytest.mark.parametrize(
        "observable_kind",
        ["sprod", "bare_pauli"],
        ids=["sprod", "bare_pauli"],
    )
    def test_single_term_observable_succeeds(
        self, observable_kind, qp, make_custom_vqa
    ):
        """Single-term observables (SProd, bare Pauli) initialize without operands error."""
        observable = 0.5 * qp.Z(0) if observable_kind == "sprod" else qp.Z(0)
        ops = [qp.RX(0.0, wires=0)]
        measurements = [qp.expval(observable)]
        qscript = qp.tape.QuantumScript(ops=ops, measurements=measurements)

        vqa = make_custom_vqa(qscript=qscript)
        assert vqa.cost_hamiltonian is not None
        assert vqa.n_qubits == 1


class TestConstructionValidation:
    """Test suite for error handling."""

    def test_invalid_input_type(self, make_custom_vqa):
        """Test that invalid input type raises TypeError."""
        with pytest.raises(TypeError, match="must be a PennyLane QuantumScript"):
            make_custom_vqa(qscript="not a circuit")

    @pytest.mark.parametrize(
        "make_measurements, match",
        [
            pytest.param(
                lambda qp: [qp.expval(qp.Z(0)), qp.expval(qp.Z(0))],
                "exactly one measurement",
                id="multiple_measurements",
            ),
            pytest.param(lambda qp: [], "exactly one measurement", id="no_measurement"),
            pytest.param(
                lambda qp: [qp.probs(wires=0)], "expval", id="non_expval_measurement"
            ),
        ],
    )
    def test_invalid_measurements_fail(
        self, qp, make_custom_vqa, make_measurements, match
    ):
        """A QuantumScript must carry exactly one expectation-value measurement."""
        ops = [qp.RX(0.0, wires=0)]
        qscript = qp.tape.QuantumScript(ops=ops, measurements=make_measurements(qp))

        with pytest.raises(ValueError, match=match):
            make_custom_vqa(qscript=qscript)

    @pytest.mark.parametrize(
        "circuit_fixture, observable, match",
        [
            pytest.param(
                "qiskit_circuit_no_measurements",
                SparsePauliOp("XX"),
                "cost_hamiltonian.num_qubits is 2 but the program has 1 qubits",
                id="qubit_count_mismatch",
            ),
            pytest.param(
                "simple_quantum_script",
                SparsePauliOp("X"),
                "observable is only valid for QuantumCircuit inputs",
                id="pennylane_input",
            ),
        ],
    )
    def test_invalid_observable_fails(
        self, circuit_fixture, observable, match, make_custom_vqa, request
    ):
        """``observable`` needs a Qiskit circuit of its width."""
        circuit = request.getfixturevalue(circuit_fixture)

        with pytest.raises(ValueError, match=match):
            make_custom_vqa(qscript=circuit, observable=observable)

    def test_constant_only_hamiltonian_costs_its_constant(
        self, qp, default_test_simulator, make_custom_vqa
    ):
        ops = [qp.RX(0.0, wires=0)]
        measurements = [qp.expval(qp.Identity(0) * 5.0)]
        qscript = qp.tape.QuantumScript(ops=ops, measurements=measurements)
        program = make_custom_vqa(qscript=qscript, backend=default_test_simulator)

        assert program._evaluate_cost_param_sets(np.array([[0.3]]))[0] == 5.0

    def test_pennylane_observable_with_coefficients_does_not_crash(
        self, qp, make_custom_vqa
    ):
        """An observable with non-Identity coefficients (e.g. ``0.5 * Z(0)``)
        must not have its coefficients substituted into the ``ParameterVector``
        via ``bind_new_parameters``. Regression for the
        ``Parameter expression with unbound parameters`` crash.
        """
        ops = [qp.RX(0.0, wires=0)]
        obs = 0.5 * qp.Z(0)
        qscript = qp.tape.QuantumScript(ops=ops, measurements=[qp.expval(obs)])
        program = make_custom_vqa(qscript=qscript)
        # One operation parameter; the observable coefficient is excluded.
        assert program.n_params_per_layer == 1

    @pytest.mark.e2e
    def test_pennylane_mixed_constant_observable_does_not_double_count(
        self, qp, default_test_simulator, make_custom_vqa
    ):
        """An observable like ``0.5 * Z(0) + 5.0 * Identity`` must yield
        the loss ``0.5 * <Z> + 5.0``, with the constant added once."""
        default_test_simulator.set_seed(1997)
        ops = [qp.RX(0.0, wires=0)]  # theta=0 → state stays |0> → <Z>=1
        obs = 0.5 * qp.Z(0) + 5.0 * qp.Identity(0)
        qscript = qp.tape.QuantumScript(ops=ops, measurements=[qp.expval(obs)])
        program = make_custom_vqa(
            qscript=qscript, backend=default_test_simulator, seed=1997
        )
        losses = program._evaluate_cost_param_sets(np.array([[0.0]]))
        # Correct: 0.5 * 1.0 + 5.0 = 5.5. Buggy double-count would be 10.5.
        assert losses[0] == pytest.approx(5.5, abs=1e-9)

    def test_pennylane_respects_user_set_trainable_params_filter(
        self, qp, make_custom_vqa
    ):
        """When the user pins ``qs.trainable_params`` to operation indices,
        observable-coefficient indices stay excluded even if they appear
        in the user's list."""
        ops = [qp.RX(0.0, wires=0), qp.RZ(0.0, wires=0)]
        obs = 0.5 * qp.Z(0)
        qscript = qp.tape.QuantumScript(ops=ops, measurements=[qp.expval(obs)])
        # User sets trainable_params to include observable index too.
        qscript.trainable_params = [0, 1, 2]
        program = make_custom_vqa(qscript=qscript)
        # Two operation parameters; observable coefficient at index 2 is filtered out.
        assert program.n_params_per_layer == 2

    def test_no_trainable_parameters_fails(self, qp, make_custom_vqa):
        """Test that QuantumScript without trainable parameters fails."""
        # Create a script with no operations (empty circuit)
        measurements = [qp.expval(qp.Z(0))]
        qscript = qp.tape.QuantumScript(ops=[], measurements=measurements)

        with pytest.raises(ValueError, match="no trainable weights"):
            make_custom_vqa(qscript=qscript)

    @pytest.mark.parametrize("param_shape", [(3,), (0,), (-1, -1)])
    def test_invalid_param_shape_fails(self, param_shape, make_custom_vqa):
        """A shape that cannot hold the weights raises."""
        with pytest.raises(ValueError):
            make_custom_vqa(param_shape=param_shape)


class TestParameterHandling:
    """Test suite for parameter handling."""

    def test_run_accepts_initial_params(self, make_custom_vqa):
        """Test passing initial parameters through run()."""
        initial_params = np.array([[0.1, 0.2]])
        program = make_custom_vqa(
            max_iterations=1, optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA)
        )

        program.run(initial_params=initial_params, perform_final_computation=False)
        assert len(program.losses_history) == 1

    def test_param_shape_inference(self, make_custom_vqa):
        """Test that param_shape is inferred when None."""
        program = make_custom_vqa(param_shape=None)

        assert program.param_shape == (2,)

    def test_multiple_wire_observable(self, qp, make_custom_vqa):
        """Test with observable on multiple wires."""
        ops = [qp.RX(0.0, wires=0), qp.RY(0.0, wires=1)]
        measurements = [qp.expval(qp.Z(0) @ qp.Z(1))]
        qscript = qp.tape.QuantumScript(ops=ops, measurements=measurements)

        program = make_custom_vqa(qscript=qscript)
        assert program.n_qubits == 2
        assert program.n_params_per_layer == 2


class TestQiskitConversion:
    """Test suite for Qiskit QuantumCircuit conversion."""

    def test_qiskit_measurements_removed(
        self, qiskit_circuit_with_measurements, make_custom_vqa
    ):
        """Qiskit measurements are stripped before circuit construction."""
        program = make_custom_vqa(qscript=qiskit_circuit_with_measurements)

        _, dag = program.cost_circuit.circuit_bodies[0]
        op_names = {node.op.name for node in dag.op_nodes()}
        assert "measure" not in op_names
        assert program.measured_wires

    @pytest.mark.parametrize(
        "circuit_fixture,expected_n_qubits,expected_n_params,expected_measured_wires",
        [
            ("qiskit_circuit_multi_qubit_all_measured", 3, 3, (0, 1, 2)),
            ("qiskit_circuit_multi_qubit_partial_measured", 3, 3, (0, 2)),
            ("qiskit_circuit_remeasured", 3, 3, (0, 2)),
            ("qiskit_circuit_complex_gates", 2, 3, (0, 1)),
        ],
    )
    def test_qiskit_measurement_mapping(
        self,
        circuit_fixture,
        expected_n_qubits,
        expected_n_params,
        expected_measured_wires,
        make_custom_vqa,
        request,
    ):
        """Test that measured qubits are correctly mapped to observables."""
        circuit = request.getfixturevalue(circuit_fixture)
        program = make_custom_vqa(qscript=circuit)

        assert program.n_qubits == expected_n_qubits
        assert program.n_params_per_layer == expected_n_params
        assert isinstance(program.cost_hamiltonian, SparsePauliOp)
        assert program.measured_wires == expected_measured_wires

    def test_gates_outside_the_qasm_basis_are_lowered(
        self, default_test_simulator, make_custom_vqa
    ):
        point = np.array([[0.7, 0.4]])
        losses = [
            make_custom_vqa(
                qscript=_rxx_rzz_circuit(lowered), backend=default_test_simulator
            )._evaluate_cost_param_sets(point)[0]
            for lowered in (False, True)
        ]
        assert losses[0] == pytest.approx(losses[1], abs=1e-9)

    def test_observable_replaces_the_measured_sum(
        self, default_test_simulator, make_custom_vqa
    ):
        """An unmeasured circuit with an observable minimises that observable."""
        theta = Parameter("theta")
        qc = QuantumCircuit(2)
        qc.ry(theta, 0)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            program = make_custom_vqa(
                qscript=qc, observable={"XI": 1.0}, backend=default_test_simulator
            )

        assert program.cost_hamiltonian == SparsePauliOp("IX")
        assert program.measured_wires == ()
        loss = program._evaluate_cost_param_sets(np.array([[np.pi / 2]]))[0]
        assert loss == pytest.approx(1.0, abs=1e-9)

    def test_observable_takes_precedence_over_measurements(
        self, qiskit_circuit_with_measurements, make_custom_vqa
    ):
        program = make_custom_vqa(
            qscript=qiskit_circuit_with_measurements, observable=SparsePauliOp("X")
        )

        assert program.cost_hamiltonian == SparsePauliOp("X")
        assert program.measured_wires == ()


class TestOptimization:
    """Test suite for optimization functionality."""

    def test_optimization_runs(self, optimizer, make_custom_vqa):
        """Test that optimization runs with various optimizers."""
        program = make_custom_vqa(optimizer=optimizer, max_iterations=1)

        program.run(perform_final_computation=False)
        verify_correct_circuit_count(program)

    @pytest.mark.parametrize(
        "circuit_fixture",
        [
            "qiskit_circuit_with_measurements",
            "qiskit_circuit_multi_qubit_all_measured",
            "qiskit_circuit_multi_qubit_partial_measured",
        ],
    )
    def test_qiskit_optimization_runs(
        self, optimizer, circuit_fixture, make_custom_vqa, request
    ):
        """Test that optimization runs with various Qiskit circuit configurations."""
        circuit = request.getfixturevalue(circuit_fixture)
        program = make_custom_vqa(
            qscript=circuit, optimizer=optimizer, max_iterations=1
        )

        program.run(perform_final_computation=False)
        verify_correct_circuit_count(program)

    @pytest.mark.e2e
    @pytest.mark.parametrize(
        "qscript_fixture",
        [None, "qiskit_circuit_with_measurements"],
        ids=["default_circuit", "qiskit_input"],
    )
    def test_e2e_optimization(
        self, request, default_test_simulator, make_custom_vqa, qscript_fixture
    ):
        """Test end-to-end optimization."""
        default_test_simulator.set_seed(1997)
        qscript_kwargs = (
            {}
            if qscript_fixture is None
            else {"qscript": request.getfixturevalue(qscript_fixture)}
        )
        program = make_custom_vqa(
            **qscript_kwargs,
            optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
            max_iterations=5,
            backend=default_test_simulator,
            seed=1997,
        )

        program.run(perform_final_computation=False)

        assert len(program.losses_history) == 5
        assert isinstance(program.best_loss, float)
        assert isinstance(program.best_params, np.ndarray)
        assert program.best_params.shape == (program.n_params_per_layer,)


@pytest.mark.e2e
def test_checkpointing_resume(
    checkpointing_optimizer,
    simple_quantum_script,
    default_test_simulator,
    tmp_path,
    make_custom_vqa,
):
    """Test checkpointing and resume functionality."""
    checkpoint_dir = tmp_path / "checkpoint_test"
    default_test_simulator.set_seed(1997)

    # First run: iterations 1-2
    program1 = make_custom_vqa(
        optimizer=checkpointing_optimizer,
        max_iterations=2,
        backend=default_test_simulator,
        seed=1997,
    )
    program1.run(checkpoint_config=CheckpointConfig(checkpoint_dir=checkpoint_dir))
    assert program1.current_iteration == 2

    # Verify checkpoint was created
    checkpoint_path = checkpoint_dir / "checkpoint_002"
    assert checkpoint_path.exists()
    assert (checkpoint_path / "program_state.json").exists()

    # Store state from first run
    first_run_iteration = program1.current_iteration
    first_run_losses_count = len(program1.losses_history)
    first_run_best_loss = program1.best_loss

    # Second run: resume and run iterations 3-4
    program2 = CustomVQA.load_state(
        checkpoint_dir,
        backend=default_test_simulator,
        qscript=simple_quantum_script,
    )

    # Verify loaded state matches first run
    assert program2.current_iteration == first_run_iteration
    assert len(program2.losses_history) == first_run_losses_count
    assert program2.best_loss == pytest.approx(first_run_best_loss)

    program2.max_iterations = 4
    program2.run(checkpoint_config=CheckpointConfig(checkpoint_dir=checkpoint_dir))
    assert program2.current_iteration == 4
    assert (checkpoint_dir / "checkpoint_004").exists()


class TestObservableMeasuringContracts(ObservableMeasuringContractsBase):
    @pytest.fixture
    def make_program(self, make_custom_vqa):
        return make_custom_vqa


# ---------------------------------------------------------------------------
# Data-binding path
# ---------------------------------------------------------------------------


@pytest.fixture
def qiskit_data_circuit():
    """Qiskit circuit with one data parameter and two trainable weights."""
    x = Parameter("x")
    w0 = Parameter("w0")
    w1 = Parameter("w1")
    qc = QuantumCircuit(2, 2)
    qc.ry(x, 0)
    qc.ry(w0, 1)
    qc.cx(0, 1)
    qc.rz(w1, 0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    return qc, x, (w0, w1)


@pytest.fixture
def data_circuit(qiskit_data_circuit):
    """``(qc, data_idx)`` for the standard single-data-parameter circuit."""
    qc, x, _ = qiskit_data_circuit
    return qc, [list(qc.parameters).index(x)]


@pytest.fixture
def feature_batch_4x1():
    return np.array([[0.1], [0.3], [0.5], [0.7]])


@pytest.fixture
def angle_bel_qnode(qp):
    """A 2-qubit ``AngleEmbedding(inputs)`` + ``BasicEntanglerLayers(weights)``
    QNode — the common data/weight skeleton used by the data-arg error-path
    tests."""
    dev = qp.device("default.qubit", wires=2)

    @qp.qnode(dev)
    def circuit(inputs, weights):
        qp.AngleEmbedding(inputs, wires=range(2))
        qp.BasicEntanglerLayers(weights, wires=range(2))
        return qp.expval(qp.Z(0))

    return circuit


class TestDataBindingConstruction:
    def test_partitions_data_and_weight_params(
        self, data_circuit, feature_batch_4x1, make_custom_vqa
    ):
        qc, data_idx = data_circuit
        program = make_custom_vqa(
            qscript=qc, data=data_idx, feature_batch=feature_batch_4x1
        )
        assert program.feature_batch is not None
        # DataBindingStage is wired into the cost pipeline when active.
        assert DataBindingStage in _cost_stage_types(program)
        # Two weight parameters survive, exposed flat to the optimizer.
        assert program.n_params_per_layer == 2
        assert program.param_shape == (2,)
        # The full (data + weights) parameter tuple, in the circuit's order.
        assert program.cost_circuit.parameters == tuple(qc.parameters)

    def test_supervised_labels_stored(
        self, data_circuit, feature_batch_4x1, make_custom_vqa
    ):
        qc, data_idx = data_circuit
        program = make_custom_vqa(
            qscript=qc,
            data=data_idx,
            feature_batch=feature_batch_4x1,
            labels=[1.0, -1.0, 1.0, -1.0],
        )
        np.testing.assert_array_equal(program.labels, [1.0, -1.0, 1.0, -1.0])
        assert callable(program.sample_loss)

    def test_supervised_labels_default_none(
        self, data_circuit, feature_batch_4x1, make_custom_vqa
    ):
        qc, data_idx = data_circuit
        program = make_custom_vqa(
            qscript=qc, data=data_idx, feature_batch=feature_batch_4x1
        )
        assert program.labels is None
        assert program.sample_loss is None

    def test_labels_without_data_binding_rejected(self, make_custom_vqa):
        with pytest.raises(ValueError, match="labels require data binding"):
            make_custom_vqa(param_shape=(2,), labels=[1.0, -1.0])

    def test_supervised_labels_length_mismatch_rejected(
        self, data_circuit, feature_batch_4x1, make_custom_vqa
    ):
        qc, data_idx = data_circuit
        with pytest.raises(ValueError, match="labels has 2 entries but feature_batch"):
            make_custom_vqa(
                qscript=qc,
                data=data_idx,
                feature_batch=feature_batch_4x1,
                labels=[1.0, -1.0],
            )

    def test_multiarg_qnode_with_arg_shapes_and_data_argument(
        self, qp, default_test_simulator, make_custom_vqa
    ):
        """A two-argument template QNode (data + weights) ingests via arg_shapes
        + data, optimises only the weights, and matches PennyLane physics."""
        n = 3
        dev = qp.device("default.qubit", wires=n)

        @qp.qnode(dev)
        def circuit(inputs, weights):
            qp.AngleEmbedding(inputs, wires=range(n), rotation="Y")
            qp.StronglyEntanglingLayers(weights, wires=range(n))
            return qp.expval(qp.Z(0))

        X = np.array([[0.1, 0.2, 0.3], [0.7, 0.8, 0.9]])
        program = make_custom_vqa(
            qscript=circuit,
            arg_shapes={"weights": (1, n, 3)},
            data="inputs",
            feature_batch=X,
            backend=default_test_simulator,
        )
        # Only the 9 SEL weights are exposed to the optimizer; data is bound.
        assert program.param_shape == (9,)
        assert program.feature_batch.shape == (2, n)
        assert DataBindingStage in _cost_stage_types(program)

        # Physics: batched mean loss equals the mean of per-sample PennyLane.
        w = np.arange(9, dtype=float) / 5
        divi_loss = program._evaluate_cost_param_sets(w.reshape(1, -1))[0]
        per_sample = [
            float(
                qp.execute(
                    [qp.tape.make_qscript(circuit.func)(x, w.reshape(1, n, 3))], dev
                )[0]
            )
            for x in X
        ]
        assert divi_loss == pytest.approx(float(np.mean(per_sample)), abs=1e-9)

    def test_batch_input_decorator_auto_detects_data(self, qp, make_custom_vqa):
        """A ``@qml.batch_input(argnum=...)`` QNode supplies the data axis; divi
        reads it so ``data`` need not be passed."""
        n = 3

        @qp.batch_input(argnum=0)
        @qp.qnode(qp.device("default.qubit", wires=n))
        def circuit(inputs, weights):
            qp.AngleEmbedding(inputs, wires=range(n), rotation="Y")
            qp.StronglyEntanglingLayers(weights, wires=range(n))
            return qp.expval(qp.Z(0))

        program = make_custom_vqa(
            qscript=circuit,
            arg_shapes={"weights": (1, n, 3)},
            feature_batch=np.zeros((2, n)),  # data NOT passed — auto-detected
        )
        # "inputs" (argnum 0) was detected as data → only the 9 weights remain.
        assert program.param_shape == (9,)

    def test_explicit_data_overrides_batch_input_detection(self, qp, make_custom_vqa):
        # An explicit data argument is honoured even when batch_input is present.
        n = 2

        @qp.batch_input(argnum=0)
        @qp.qnode(qp.device("default.qubit", wires=n))
        def circuit(inputs, weights):
            qp.AngleEmbedding(inputs, wires=range(n), rotation="Y")
            qp.BasicEntanglerLayers(weights, wires=range(n))
            return qp.expval(qp.Z(0))

        program = make_custom_vqa(
            qscript=circuit,
            arg_shapes={"weights": (1, n)},
            data="inputs",
            feature_batch=np.zeros((2, n)),
        )
        assert program.param_shape == (2,)

    def test_arg_shapes_rejects_non_qnode(self, make_custom_vqa):
        with pytest.raises(ValueError, match="only valid for QNode"):
            make_custom_vqa(arg_shapes={"w": (2,)})

    def test_data_argument_without_feature_batch_needs_its_shape(
        self, angle_bel_qnode, make_custom_vqa
    ):
        with pytest.raises(ValueError, match=r"requires arg_shapes\['inputs'\]"):
            make_custom_vqa(
                qscript=angle_bel_qnode,
                arg_shapes={"weights": (1, 2)},
                data="inputs",
            )

    @pytest.mark.e2e
    def test_qiskit_data_without_feature_batch_predicts(
        self, data_circuit, feature_batch_4x1, default_test_simulator, make_custom_vqa
    ):
        qc, data_idx = data_circuit
        with_batch = make_custom_vqa(
            qscript=qc,
            data=data_idx,
            feature_batch=feature_batch_4x1,
            backend=default_test_simulator,
        )
        without_batch = make_custom_vqa(
            qscript=qc, data=data_idx, backend=default_test_simulator
        )
        params = np.array([0.3, 0.7])

        assert without_batch.feature_batch is None
        assert without_batch.param_shape == with_batch.param_shape
        np.testing.assert_allclose(
            without_batch.predict(feature_batch_4x1, params=params, return_scores=True),
            with_batch.predict(feature_batch_4x1, params=params, return_scores=True),
            atol=1e-9,
        )

    @pytest.mark.e2e
    def test_checkpoint_loads_without_feature_batch_and_predicts(
        self,
        data_circuit,
        feature_batch_4x1,
        default_test_simulator,
        make_custom_vqa,
        tmp_path,
    ):
        qc, data_idx = data_circuit
        trained = make_custom_vqa(
            qscript=qc,
            data=data_idx,
            feature_batch=feature_batch_4x1,
            labels=[0.0, 1.0, 0.0, 1.0],
            backend=default_test_simulator,
            optimizer=MonteCarloOptimizer(population_size=5, n_best_sets=2),
            max_iterations=2,
        )
        trained.run(checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path))
        default_test_simulator.set_seed(1997)
        expected = trained.predict(feature_batch_4x1)

        loaded = CustomVQA.load_state(
            tmp_path, backend=default_test_simulator, qscript=qc, data=data_idx
        )
        default_test_simulator.set_seed(1997)

        assert loaded.feature_batch is None
        np.testing.assert_array_equal(loaded.predict(feature_batch_4x1), expected)

    @pytest.mark.e2e
    def test_qnode_data_without_feature_batch_predicts_from_arg_shapes(
        self, angle_bel_qnode, default_test_simulator, make_custom_vqa
    ):
        arg_shapes = {"inputs": (2,), "weights": (1, 2)}
        features = np.array([[0.1, 0.2], [0.7, 0.8]])
        trained = make_custom_vqa(
            qscript=angle_bel_qnode,
            arg_shapes=arg_shapes,
            data="inputs",
            feature_batch=features,
            backend=default_test_simulator,
        )
        loaded = make_custom_vqa(
            qscript=angle_bel_qnode,
            arg_shapes=arg_shapes,
            data="inputs",
            backend=default_test_simulator,
        )
        params = np.array([0.4, 1.1])

        assert loaded.param_shape == trained.param_shape
        np.testing.assert_allclose(
            loaded.predict(features, params=params, return_scores=True),
            trained.predict(features, params=params, return_scores=True),
            atol=1e-9,
        )

    def test_data_without_feature_batch_cannot_run(self, data_circuit, make_custom_vqa):
        qc, data_idx = data_circuit
        program = make_custom_vqa(qscript=qc, data=data_idx)

        with pytest.raises(ValueError, match="feature_batch is None"):
            program.dry_run()

    def test_data_without_feature_batch_does_not_warn_about_loss_fn(
        self, data_circuit, make_custom_vqa
    ):
        qc, data_idx = data_circuit
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            make_custom_vqa(
                qscript=qc, data=data_idx, loss_fn=lambda p, y: (p - y) ** 2
            )

    def test_labels_without_feature_batch_rejected(self, data_circuit, make_custom_vqa):
        qc, data_idx = data_circuit
        with pytest.raises(ValueError, match="labels require data binding"):
            make_custom_vqa(qscript=qc, data=data_idx, labels=[1.0, -1.0])

    def test_batch_input_without_feature_batch_raises(self, qp, make_custom_vqa):
        @qp.batch_input(argnum=0)
        @qp.qnode(qp.device("default.qubit", wires=1))
        def circuit(x, w):
            qp.RX(x, wires=0)
            qp.RY(w, wires=0)
            return qp.expval(qp.Z(0))

        message = (
            "@qml.batch_input marks a data argument, which requires feature_batch."
        )
        with pytest.raises(ValueError, match=exact_match(message)):
            make_custom_vqa(qscript=circuit)

    def test_data_argument_contributing_no_params_raises(self, qp, make_custom_vqa):
        # `inputs` is declared the data argument but never reaches a gate, so it
        # contributes no trainable parameters.
        n = 2
        dev = qp.device("default.qubit", wires=n)

        @qp.qnode(dev)
        def circuit(inputs, weights):
            qp.BasicEntanglerLayers(weights, wires=range(n))
            return qp.expval(qp.Z(0))

        with pytest.raises(ValueError, match="contributed no trainable parameters"):
            make_custom_vqa(
                qscript=circuit,
                arg_shapes={"inputs": (n,), "weights": (1, n)},
                data="inputs",
                feature_batch=np.zeros((2, n)),
            )

    def test_multiple_batch_input_args_raise(self, qp, make_custom_vqa):
        n = 2

        @qp.batch_input(argnum=[0, 1])
        @qp.qnode(qp.device("default.qubit", wires=n))
        def circuit(a, b):
            qp.RX(a, wires=0)
            qp.RX(b, wires=1)
            return qp.expval(qp.Z(0))

        message = (
            "@qml.batch_input marks gate parameters from multiple arguments "
            "['a', 'b']; pass data explicitly (one data axis is supported)."
        )
        with pytest.raises(ValueError, match=exact_match(message)):
            make_custom_vqa(qscript=circuit, feature_batch=np.zeros((2, 1)))

    @pytest.mark.parametrize(
        "build,argnum,arg_shapes,n_features,n_weights",
        [
            (_indexed_data_then_weight, [0, 1], None, 2, 1),
            (_indexed_weights_then_data, 2, {"w": (2,)}, 1, 2),
            (_indexed_weights_then_data, -1, {"w": (2,)}, 1, 2),
            (_indexed_data_then_weight, -2, None, 2, 1),
        ],
        ids=[
            "indices-past-the-argument-count",
            "last-gate",
            "negative-index",
            "negative-index-to-first-gate",
        ],
    )
    def test_batch_input_argnum_indexes_gate_parameters(
        self, qp, make_custom_vqa, build, argnum, arg_shapes, n_features, n_weights
    ):
        circuit = qp.batch_input(
            qp.qnode(qp.device("default.qubit", wires=2))(build(qp)), argnum
        )
        program = make_custom_vqa(
            qscript=circuit,
            arg_shapes=arg_shapes,
            feature_batch=np.zeros((2, n_features)),
        )
        assert program.param_shape == (n_weights,)
        assert program.feature_batch.shape == (2, n_features)

    @pytest.mark.parametrize("argnum", [2, -3])
    def test_batch_input_argnum_past_the_gate_parameters_raises(
        self, qp, make_custom_vqa, argnum
    ):
        circuit = qp.batch_input(
            qp.qnode(qp.device("default.qubit", wires=1))(_scalar_data_then_weight(qp)),
            argnum=argnum,
        )
        message = (
            f"batch_input argnum={argnum} is out of range for a circuit with 2 gate "
            "parameter(s)."
        )
        with pytest.raises(ValueError, match=exact_match(message)):
            make_custom_vqa(qscript=circuit, feature_batch=np.zeros((2, 1)))

    def test_batch_input_scalar_data_argument_binds_each_feature(
        self, qp, default_test_simulator, make_custom_vqa
    ):
        """A scalar data argument takes the single feature column, sample by sample."""
        circuit = qp.batch_input(
            qp.qnode(qp.device("default.qubit", wires=1))(_scalar_data_then_weight(qp)),
            argnum=0,
        )
        features = np.array([[0.4], [1.1]])
        program = make_custom_vqa(
            qscript=circuit, feature_batch=features, backend=default_test_simulator
        )
        assert program.param_shape == (1,)
        loss = program._evaluate_cost_param_sets(np.array([[0.3]]))[0]
        assert loss == pytest.approx(np.mean(np.cos(features[:, 0]) * np.cos(0.3)))

    def test_rejects_zero_row_feature_batch(self, data_circuit, make_custom_vqa):
        qc, data_idx = data_circuit
        with pytest.raises(ValueError, match="at least one sample"):
            make_custom_vqa(
                qscript=qc,
                data=data_idx,
                feature_batch=np.zeros((0, 1)),
            )

    def test_rejects_1d_feature_batch(self, data_circuit, make_custom_vqa):
        qc, data_idx = data_circuit
        with pytest.raises(ValueError, match="2D"):
            make_custom_vqa(
                qscript=qc,
                data=data_idx,
                feature_batch=np.array([0.1, 0.3]),
            )

    def test_unknown_data_argument_lists_valid_argument_names(
        self, angle_bel_qnode, make_custom_vqa
    ):
        with pytest.raises(ValueError, match=r"not a QNode argument.*inputs.*weights"):
            make_custom_vqa(
                qscript=angle_bel_qnode,
                arg_shapes={"weights": (1, 2)},
                data="inputz",  # typo
                feature_batch=np.zeros((1, 2)),
            )

    def test_unknown_arg_shapes_key_lists_valid_argument_names(
        self, angle_bel_qnode, make_custom_vqa
    ):
        with pytest.raises(ValueError, match=r"not QNode arguments.*inputs.*weights"):
            make_custom_vqa(
                qscript=angle_bel_qnode,
                arg_shapes={"wieghts": (1, 2)},  # typo
                data="inputs",
                feature_batch=np.zeros((1, 2)),
            )

    def test_unset_data_keeps_original_behaviour(
        self, qiskit_circuit_with_measurements, make_custom_vqa
    ):
        """Omitting data yields the pre-feature-batch behaviour.

        Also guards that no ``DataBindingStage`` slipped into the pipeline
        when data binding is inactive — a regression that accidentally
        inserted it would silently inflate runtime cost.
        """
        program = make_custom_vqa(qscript=qiskit_circuit_with_measurements)
        assert program.feature_batch is None

        stage_types = _cost_stage_types(program)
        assert DataBindingStage not in stage_types

    def test_feature_batch_requires_data(self, qiskit_data_circuit, make_custom_vqa):
        qc, _, _ = qiskit_data_circuit
        with pytest.raises(ValueError, match="feature_batch requires data"):
            make_custom_vqa(qscript=qc, feature_batch=np.zeros((1, 1)))

    def test_param_shape_reshapes_the_weights(
        self, qiskit_data_circuit, make_custom_vqa
    ):
        qc, _, _ = qiskit_data_circuit
        program = make_custom_vqa(
            qscript=qc, data=[0], feature_batch=np.zeros((1, 1)), param_shape=(2, -1)
        )
        assert program.param_shape == (2, 1)
        assert program.n_params == 2

    def test_rejects_all_params_as_data(self, qiskit_data_circuit, make_custom_vqa):
        qc, _, _ = qiskit_data_circuit
        with pytest.raises(
            ValueError,
            match=exact_match("qscript has no trainable weights for the optimizer."),
        ):
            make_custom_vqa(
                qscript=qc,
                data=list(range(len(qc.parameters))),
                feature_batch=np.zeros((1, len(qc.parameters))),
            )

    def test_rejects_duplicate_data_indices(self, qiskit_data_circuit, make_custom_vqa):
        qc, _, _ = qiskit_data_circuit
        with pytest.raises(
            ValueError,
            match=exact_match("data names a parameter more than once: [0, 0]."),
        ):
            make_custom_vqa(qscript=qc, data=[0, -3], feature_batch=np.zeros((1, 2)))

    @pytest.mark.parametrize(
        "bad_indices,error",
        [([3], IndexError), ([0.0], TypeError)],
        ids=["out_of_range", "float"],
    )
    def test_rejects_bad_data_indices(
        self, bad_indices, error, qiskit_data_circuit, make_custom_vqa
    ):
        qc, _, _ = qiskit_data_circuit
        with pytest.raises(error):
            make_custom_vqa(
                qscript=qc,
                data=bad_indices,
                feature_batch=np.zeros((1, len(bad_indices))),
            )

    def test_negative_data_index_counts_from_the_end(
        self, qiskit_data_circuit, make_custom_vqa
    ):
        qc, _, _ = qiskit_data_circuit
        program = make_custom_vqa(qscript=qc, data=[-1], feature_batch=np.zeros((1, 1)))
        assert program._data_symbols == (list(qc.parameters)[-1],)

    def test_accepts_numpy_integer_data_indices(
        self, qiskit_data_circuit, make_custom_vqa
    ):
        qc, _, _ = qiskit_data_circuit
        program = make_custom_vqa(
            qscript=qc, data=np.array([0]), feature_batch=np.zeros((1, 1))
        )
        assert len(program._data_symbols) == 1

    def test_bool_data_index_counts_as_an_integer(
        self, qiskit_data_circuit, make_custom_vqa
    ):
        qc, _, _ = qiskit_data_circuit
        program = make_custom_vqa(
            qscript=qc, data=[True], feature_batch=np.zeros((1, 1))
        )
        assert program._data_symbols == (list(qc.parameters)[1],)

    def test_empty_data_rejects_feature_columns(
        self, qiskit_data_circuit, make_custom_vqa
    ):
        qc, _, _ = qiskit_data_circuit
        with pytest.raises(ValueError, match="binds 0 data parameters"):
            make_custom_vqa(qscript=qc, data=[], feature_batch=np.zeros((1, 1)))

    def test_empty_data_with_zero_column_batch_trains_every_parameter(
        self, qiskit_data_circuit, make_custom_vqa
    ):
        qc, _, _ = qiskit_data_circuit
        program = make_custom_vqa(qscript=qc, data=[], feature_batch=np.zeros((3, 0)))
        assert program._data_symbols == ()
        assert program.n_params == len(qc.parameters)

    def test_pennylane_data_binding_partitions_synthesized_parameters(
        self, make_custom_vqa
    ):
        """Regression guard: a refactor of ``_prepare_pennylane_input`` that
        permuted the synthetic ``ParameterVector`` would silently bind the
        wrong parameter without changing the program's outward shape."""
        program = make_custom_vqa(data=[0], feature_batch=np.array([[1.5]]))
        assert [str(p) for p in program._data_symbols] == ["p0"]
        assert [str(p) for p in program._weight_symbols] == ["p1"]
        # The composed circuit retains both parameters; data substitution
        # happens per-sample inside DataBindingStage rather than up front.
        assert set(program._composed_circuit.parameters) == {
            program._data_symbols[0],
            program._weight_symbols[0],
        }
        # The optimizer view (n_params_per_layer × n_layers) exposes only
        # the weight parameter.
        assert program.n_params_per_layer == 1

    def test_pennylane_data_binding_respects_trainable_params_order(
        self, qp, make_custom_vqa
    ):
        """``data`` indices always refer to the trainable-param
        ordering, not the qscript's gate-construction order. With a
        permuted ``trainable_params``, index 0 still maps to ``p0``, but
        the underlying gate is the first entry of ``trainable_params``."""
        ops = [
            qp.RX(0.0, wires=0),  # qscript-index 0
            qp.RY(0.0, wires=0),  # qscript-index 1
            qp.RZ(0.0, wires=0),  # qscript-index 2
        ]
        measurements = [qp.expval(qp.Z(0))]
        qs = qp.tape.QuantumScript(ops=ops, measurements=measurements)
        qs.trainable_params = [2, 0, 1]

        program = make_custom_vqa(qscript=qs, data=[0], feature_batch=np.array([[1.5]]))
        assert [str(p) for p in program._data_symbols] == ["p0"]
        assert [str(p) for p in program._weight_symbols] == ["p1", "p2"]

    def test_rejects_feature_batch_column_mismatch(self, data_circuit, make_custom_vqa):
        qc, data_idx = data_circuit
        with pytest.raises(ValueError, match="binds 1 data parameters"):
            make_custom_vqa(
                qscript=qc,
                data=data_idx,
                feature_batch=np.zeros((4, 2)),  # only 1 data index declared
            )

    @pytest.mark.e2e
    def test_predict_returns_class_labels(
        self, data_circuit, feature_batch_4x1, default_test_simulator, make_custom_vqa
    ):
        """The shared DataBindingMixin.predict works through CustomVQA too."""
        qc, data_idx = data_circuit
        default_test_simulator.set_seed(1997)
        program = make_custom_vqa(
            qscript=qc,
            data=data_idx,
            feature_batch=feature_batch_4x1,
            backend=default_test_simulator,
        )
        weights = np.array([0.5, 1.0])  # two trainable weights (w0, w1)
        labels = program.predict(feature_batch_4x1, params=weights)
        readout = program.predict(feature_batch_4x1, params=weights, return_scores=True)
        assert labels.shape == (feature_batch_4x1.shape[0],)
        assert set(np.unique(labels)).issubset({-1.0, 1.0})
        np.testing.assert_array_equal(labels, np.where(readout >= 0.0, 1.0, -1.0))

    def test_predict_without_data_axis_raises(
        self, qiskit_data_circuit, make_custom_vqa
    ):
        # predict() is only meaningful when a data axis was configured; a plain
        # CustomVQA (no feature_batch) must fail with a clear error, not a bare
        # AttributeError on the unset _data_symbols.
        qc, _, _ = qiskit_data_circuit
        program = make_custom_vqa(qscript=qc)
        with pytest.raises(RuntimeError, match="requires a data axis"):
            program.predict(np.array([[0.1]]))

    def test_loss_fn_without_labels_warns_at_caller(
        self, qiskit_data_circuit, make_custom_vqa
    ):
        """The ignored-``loss_fn`` warning points at the caller's constructor call."""
        qc, _, _ = qiskit_data_circuit
        with pytest.warns(
            UserWarning, match=exact_match(DataBindingMixin._LOSS_FN_IGNORED_MSG)
        ) as record:
            make_custom_vqa(qscript=qc, loss_fn=lambda pred, label: (pred - label) ** 2)
        ignored = [
            w for w in record if str(w.message) == DataBindingMixin._LOSS_FN_IGNORED_MSG
        ]
        assert ignored and ignored[0].filename == __file__


class TestDataBindingDryRun:
    def test_data_axis_factor_matches_sample_count(
        self, data_circuit, feature_batch_4x1, make_custom_vqa
    ):
        qc, data_idx = data_circuit
        program = make_custom_vqa(
            qscript=qc, data=data_idx, feature_batch=feature_batch_4x1
        )
        reports = program.dry_run()
        data_stage = next(s for s in reports["cost"].stages if s.axis == "data_sample")
        assert data_stage.factor == feature_batch_4x1.shape[0]
        assert data_stage.metadata["n_samples"] == feature_batch_4x1.shape[0]

    def test_total_circuits_matches_samples_times_param_sets(
        self, data_circuit, feature_batch_4x1, make_custom_vqa
    ):
        """For a QWC-groupable single-output observable, the dry-run total
        equals ``n_samples × n_param_sets``."""
        qc, data_idx = data_circuit
        program = make_custom_vqa(
            qscript=qc, data=data_idx, feature_batch=feature_batch_4x1
        )
        reports = program.dry_run()
        expected = feature_batch_4x1.shape[0] * program.optimizer.n_param_sets
        assert reports["cost"].total_circuits == expected


@pytest.mark.e2e
def test_data_binding_runs_end_to_end(
    data_circuit, feature_batch_4x1, default_test_simulator, make_custom_vqa
):
    qc, data_idx = data_circuit
    default_test_simulator.set_seed(1997)
    program = make_custom_vqa(
        qscript=qc,
        data=data_idx,
        feature_batch=feature_batch_4x1,
        optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
        max_iterations=3,
        backend=default_test_simulator,
        seed=1997,
    )
    program.run(perform_final_computation=False)
    assert len(program.losses_history) == 3
    # best_params reports only the weight parameters, not data.
    assert program.best_params.shape == (2,)


@pytest.mark.e2e
def test_data_binding_pennylane_input_runs(default_test_simulator, make_custom_vqa):
    """The PennyLane path also accepts data indices, mapped against the
    synthesized parameter vector."""
    default_test_simulator.set_seed(1997)
    program = make_custom_vqa(
        data=[0],  # bind the first trainable param from data
        feature_batch=np.array([[0.1], [0.3], [0.5]]),
        optimizer=ScipyOptimizer(method=ScipyMethod.COBYLA),
        max_iterations=2,
        backend=default_test_simulator,
        seed=1997,
    )
    program.run(perform_final_computation=False)
    assert len(program.losses_history) == 2
    # 2 params total, 1 is data → 1 weight.
    assert program.best_params.shape == (1,)
