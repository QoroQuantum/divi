# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for divi.pipeline.stages._pennylane_spec_stage."""

import numpy as np
import pytest
import sympy

from divi.pipeline import CircuitPipeline, PipelineEnv, stages
from divi.pipeline.stages import MeasurementStage, ParameterBindingStage
from tests._helpers import exact_match
from tests.pipeline._helpers import reduce_table
from tests.pipeline.stages._spec_stage_contracts import (
    verify_bell_probs,
    verify_expand_mapping,
    verify_expand_sequence,
)

pytestmark = pytest.mark.usefixtures("qp")

_UNBINDABLE_PARAM_COLUMNS_MESSAGE = exact_match(
    "env.param_sets has 2 parameter column(s) but a converted circuit exposes "
    "no bindable parameters. A concrete-valued QuantumScript binds nothing — "
    "set qscript.trainable_params to the slots to bind, or use parametric gates."
)


def _unsupported_measurement_message(got: str) -> str:
    return exact_match(
        "PennyLaneSpecStage requires exactly one measurement of type "
        f"probs(), expval(), or counts(). Got: {got}"
    )


def _bell_script(qp):
    """Non-parametric Bell-state QuantumScript."""
    return qp.tape.QuantumScript(
        ops=[qp.Hadamard(0), qp.CNOT(wires=[0, 1])],
        measurements=[qp.probs()],
    )


def _parametric_script(qp):
    """Parametric QuantumScript with two sympy symbols."""
    theta, phi = sympy.symbols("theta phi")
    return qp.tape.QuantumScript(
        ops=[qp.RX(theta, wires=0), qp.RZ(phi, wires=0)],
        measurements=[qp.expval(qp.Z(0))],
    )


class TestPennyLaneSpecStageExpand:
    """Expand: QuantumScript(s) are converted to MetaCircuit batches."""

    def test_single_non_parametric(self, qp, dummy_pipeline_env):
        stage = stages.PennyLaneSpecStage()
        qs = _bell_script(qp)

        batch, _ = stage.expand(qs, dummy_pipeline_env)

        assert len(batch) == 1
        key = next(iter(batch))
        assert key == (("circuit", 0),)
        meta = batch[key]
        assert meta.parameters == ()
        # Bell uses qp.probs() over all wires → measured_wires = (0, 1).
        assert meta.measured_wires == (0, 1)
        assert meta.observable is None

    def test_single_parametric(self, qp, dummy_pipeline_env):
        stage = stages.PennyLaneSpecStage()
        qs = _parametric_script(qp)

        batch, _ = stage.expand(qs, dummy_pipeline_env)

        meta = batch[(("circuit", 0),)]
        assert len(meta.parameters) == 2
        param_names = {p.name for p in meta.parameters}
        assert param_names == {"theta", "phi"}
        assert meta.observable is not None

    def test_sequence(self, qp, dummy_pipeline_env):
        verify_expand_sequence(
            stages.PennyLaneSpecStage(),
            _bell_script(qp),
            _parametric_script(qp),
            dummy_pipeline_env,
        )

    def test_mapping(self, qp, dummy_pipeline_env):
        verify_expand_mapping(
            stages.PennyLaneSpecStage(),
            _bell_script(qp),
            _parametric_script(qp),
            dummy_pipeline_env,
        )

    def test_invalid_input_raises(self, dummy_pipeline_env):
        stage = stages.PennyLaneSpecStage()

        with pytest.raises(
            TypeError,
            match=exact_match(
                "PennyLaneSpecStage expects a QuantumScript, QNode, sequence, "
                "or mapping, got int"
            ),
        ):
            stage.expand(42, dummy_pipeline_env)


class TestPennyLaneSpecStageQNode:
    """Expand: QNode(s) are converted to MetaCircuit batches."""

    def test_non_parametric_qnode(self, qp, dummy_pipeline_env):
        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def bell():
            qp.Hadamard(0)
            qp.CNOT(wires=[0, 1])
            return qp.probs()

        stage = stages.PennyLaneSpecStage()

        batch, _ = stage.expand(bell, dummy_pipeline_env)

        assert len(batch) == 1
        meta = batch[(("circuit", 0),)]
        assert meta.parameters == ()

    def test_parametric_qnode(self, qp, dummy_pipeline_env):
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(x, y):
            qp.RX(x, wires=0)
            qp.RZ(y, wires=0)
            return qp.expval(qp.Z(0))

        stage = stages.PennyLaneSpecStage()

        batch, _ = stage.expand(circuit, dummy_pipeline_env)

        meta = batch[(("circuit", 0),)]
        assert len(meta.parameters) == 2
        param_names = {p.name for p in meta.parameters}
        assert param_names == {"p0", "p1"}

    def test_sequence_mixed_qnode_and_script(self, qp, dummy_pipeline_env):
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def qnode_circuit():
            qp.Hadamard(0)
            return qp.probs()

        qs = _bell_script(qp)
        stage = stages.PennyLaneSpecStage()

        batch, _ = stage.expand([qs, qnode_circuit], dummy_pipeline_env)

        assert len(batch) == 2
        assert (("circuit", 0),) in batch
        assert (("circuit", 1),) in batch

    def test_single_param_qnode(self, qp, dummy_pipeline_env):
        """QNode with exactly one parameter doesn't break tuple unpacking."""
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def single_param(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.Z(0))

        stage = stages.PennyLaneSpecStage()

        batch, _ = stage.expand(single_param, dummy_pipeline_env)

        meta = batch[(("circuit", 0),)]
        assert len(meta.parameters) == 1
        assert meta.parameters[0].name == "p0"


class TestPennyLaneSpecStageQNodeArray:
    """QNodes with array parameters are auto-detected and converted."""

    def test_qnode_array_param_auto_detected(self, qp, dummy_pipeline_env):
        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(params):
            qp.RX(params[0], wires=0)
            qp.RY(params[1], wires=1)
            return qp.expval(qp.Z(0))

        stage = stages.PennyLaneSpecStage()

        batch, _ = stage.expand(circuit, dummy_pipeline_env)

        meta = batch[(("circuit", 0),)]
        assert len(meta.parameters) == 2

    def test_qnode_array_with_fixed_constants(self, qp, dummy_pipeline_env):
        """Only array-derived parameters become symbols; fixed constants stay numeric."""
        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(params):
            qp.RX(params[0], wires=0)
            qp.RY(np.pi / 2, wires=1)  # fixed constant
            return qp.probs()

        stage = stages.PennyLaneSpecStage()

        batch, _ = stage.expand(circuit, dummy_pipeline_env)

        meta = batch[(("circuit", 0),)]
        # Only the array-derived parameter is parametric on the DAG.
        assert len(meta.parameters) == 1

    def test_qnode_multi_array_param_raises(self, qp, dummy_pipeline_env):
        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(weights, biases):
            qp.RX(weights[0], wires=0)
            qp.RY(biases[0], wires=1)
            return qp.probs()

        stage = stages.PennyLaneSpecStage()

        with pytest.raises(
            TypeError,
            match=exact_match(
                "Failed to convert QNode — the function appears to use array "
                "parameters or numpy operations on its arguments. Automatic "
                "conversion couldn't infer the array shape(s). This happens with "
                "templates that need a structured multi-dimensional shape (e.g. "
                "StronglyEntanglingLayers) or with multiple array arguments. "
                "Declare the shapes explicitly — pass arg_shapes={'<arg>': "
                "<shape>, ...} (to qnode_to_meta, or via CustomVQA's "
                "arg_shapes/data) — or pass a QuantumScript with sympy symbols. "
                "A control-flow argument, such as n_qubits in range(n_qubits), "
                "needs a default or a closure."
            ),
        ):
            stage.expand(circuit, dummy_pipeline_env)


class TestPennyLaneSpecStageMeasurementValidation:
    """Measurement type validation: only probs, expval, counts are supported."""

    @pytest.mark.parametrize(
        "make_measurements, got",
        [
            pytest.param(
                lambda qp: [qp.expval(qp.Z(0)), qp.probs()],
                "['ExpectationMP', 'ProbabilityMP']",
                id="multiple",
            ),
            pytest.param(lambda qp: [qp.sample()], "['SampleMP']", id="unsupported"),
        ],
    )
    def test_rejects_anything_but_one_supported_measurement(
        self, qp, dummy_pipeline_env, make_measurements, got
    ):
        qs = qp.tape.QuantumScript(
            ops=[qp.Hadamard(0)], measurements=make_measurements(qp)
        )
        with pytest.raises(ValueError, match=_unsupported_measurement_message(got)):
            stages.PennyLaneSpecStage().expand(qs, dummy_pipeline_env)

    def test_counts_measurement_accepted(self, qp, dummy_pipeline_env):
        qs = qp.tape.QuantumScript(
            ops=[qp.Hadamard(0)],
            measurements=[qp.counts()],
        )
        stage = stages.PennyLaneSpecStage()

        batch, _ = stage.expand(qs, dummy_pipeline_env)
        assert len(batch) == 1

    def test_expval_measurement_accepted(self, qp, dummy_pipeline_env):
        qs = qp.tape.QuantumScript(
            ops=[qp.Hadamard(0)],
            measurements=[qp.expval(qp.Z(0))],
        )
        stage = stages.PennyLaneSpecStage()

        batch, _ = stage.expand(qs, dummy_pipeline_env)
        assert len(batch) == 1


def test_strip_circuit_axis(dummy_pipeline_env):
    """Reduce is inherited from CircuitSpecStage."""
    stage = stages.PennyLaneSpecStage()
    results = {(("circuit", 0), ("obs_group", 0)): 1.5}

    reduced = reduce_table(stage, results, dummy_pipeline_env, token="single")

    assert (("obs_group", 0),) in reduced
    assert reduced[(("obs_group", 0),)] == 1.5


class TestPennyLaneSpecStageProperties:
    """Inherited properties from CircuitSpecStage."""

    def test_axis_name(self):
        assert stages.PennyLaneSpecStage().axis_name == "circuit"

    def test_volatile_is_false(self):
        assert stages.PennyLaneSpecStage().volatile is False


class TestPennyLaneSpecStagePipeline:
    """Full pipeline: spec → measurement → execute → reduce."""

    def test_bell_probs(self, qp, default_test_simulator):
        verify_bell_probs(
            stages.PennyLaneSpecStage(), _bell_script(qp), default_test_simulator
        )

    def test_parametric_qnode_with_binding(self, qp, default_test_simulator):
        """QNode with parameter binding produces expectation value."""
        dev = qp.device("default.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(x, y):
            qp.RX(x, wires=0)
            qp.RZ(y, wires=0)
            return qp.expval(qp.Z(0))

        pipeline = CircuitPipeline(
            stages=[
                stages.PennyLaneSpecStage(),
                MeasurementStage(),
                ParameterBindingStage(),
            ]
        )
        param_sets = np.array([[0.0, 0.0]])
        env = PipelineEnv(backend=default_test_simulator, param_sets=param_sets)
        result = pipeline.run(initial_spec=circuit, env=env)

        # RX(0) RZ(0) |0> = |0>, so <Z> = 1.0
        expval = next(iter(result.values()))
        assert expval == pytest.approx([1.0], abs=1e-9)

    def test_concrete_tape_with_trainable_subset_binds(
        self, qp, default_test_simulator
    ):
        """A concrete-valued tape with an explicit trainable_params subset
        binds those slots from param_sets; non-trainable slots stay fixed.

        Tape: RX(0), RY(0.7 fixed), RZ(0); train slots 0 and 2.
        At [0.3, 0.9]: <Z> = cos(0.3) * cos(0.7), not cos(0.7) (params ignored).
        """
        qs = qp.tape.QuantumScript(
            ops=[qp.RX(0.0, wires=0), qp.RY(0.7, wires=0), qp.RZ(0.0, wires=0)],
            measurements=[qp.expval(qp.Z(0))],
        )
        qs.trainable_params = [0, 2]

        pipeline = CircuitPipeline(
            stages=[
                stages.PennyLaneSpecStage(),
                MeasurementStage(),
                ParameterBindingStage(),
            ]
        )
        env = PipelineEnv(
            backend=default_test_simulator, param_sets=np.array([[0.3, 0.9]])
        )
        result = pipeline.run(initial_spec=qs, env=env)
        expval = float(np.atleast_1d(next(iter(result.values())))[0])
        assert expval == pytest.approx(np.cos(0.3) * np.cos(0.7), abs=1e-9)

    def test_concrete_tape_with_param_columns_raises(self, qp, default_test_simulator):
        """A concrete tape with no bindable parameters must reject param_sets
        loudly rather than silently ignore them."""
        qs = qp.tape.QuantumScript(
            ops=[qp.RX(0.0, wires=0), qp.RZ(0.0, wires=0)],
            measurements=[qp.expval(qp.Z(0))],
        )
        pipeline = CircuitPipeline(
            stages=[
                stages.PennyLaneSpecStage(),
                MeasurementStage(),
                ParameterBindingStage(),
            ]
        )
        env = PipelineEnv(
            backend=default_test_simulator, param_sets=np.array([[0.3, 0.9]])
        )
        with pytest.raises(ValueError, match=_UNBINDABLE_PARAM_COLUMNS_MESSAGE):
            pipeline.run(initial_spec=qs, env=env)


def _concrete_script(qp):
    return qp.tape.QuantumScript(
        ops=[qp.RX(0.0, wires=0)], measurements=[qp.expval(qp.Z(0))]
    )


def _param_columns_env():
    return PipelineEnv(backend=None, param_sets=np.array([[0.3, 0.9]]))


_CONTAINERS = [
    pytest.param(lambda a, b: [a, b], id="sequence"),
    pytest.param(lambda a, b: {"a": a, "b": b}, id="mapping"),
]


@pytest.mark.parametrize("make_container", _CONTAINERS)
def test_container_with_an_unbindable_circuit_rejects_param_columns(qp, make_container):
    with pytest.raises(ValueError, match=_UNBINDABLE_PARAM_COLUMNS_MESSAGE):
        stages.PennyLaneSpecStage().expand(
            make_container(_parametric_script(qp), _concrete_script(qp)),
            _param_columns_env(),
        )


@pytest.mark.parametrize("make_container", _CONTAINERS)
def test_container_of_parametric_circuits_accepts_param_columns(qp, make_container):
    batch, _ = stages.PennyLaneSpecStage().expand(
        make_container(_parametric_script(qp), _parametric_script(qp)),
        _param_columns_env(),
    )
    assert len(batch) == 2
