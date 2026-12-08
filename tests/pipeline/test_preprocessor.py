# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``CircuitPreprocessor`` and its factory functions."""

import json

import pytest
from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import SparsePauliOp

from divi.circuits import MetaCircuit
from divi.pipeline import (
    CircuitPipeline,
    CircuitPreprocessor,
    PipelineCadence,
    ResultFormat,
    cost_preprocessor,
    sample_preprocessor,
)
from divi.pipeline._preprocessor import _clear_observable, _identity
from divi.pipeline.stages import CircuitSpecStage, MeasurementStage, PreprocessStage


def test_cost_preprocessor_is_expval_identity():
    p = cost_preprocessor()
    assert p.name == "cost"
    assert p.result_format is ResultFormat.EXPVALS
    assert p.preprocess is _identity  # measures the seed's observable as-is
    assert p.terminal_stage is None  # program supplies its default MeasurementStage
    assert p.consumes_dag_bodies is False


def test_sample_preprocessor_clears_observable_as_probs():
    p = sample_preprocessor()
    assert p.name == "sample"
    assert p.result_format is ResultFormat.PROBS
    assert p.preprocess is _clear_observable
    assert p.terminal_stage is None
    assert p.consumes_dag_bodies is False


def test_factory_preprocessors_declare_their_cadence():
    # A recurring routine is driven over the optimizer's whole working set, a
    # one-time one over a single parameter set, so consumers must be able to tell
    # them apart without knowing the routine's name.
    assert cost_preprocessor().cadence is PipelineCadence.PER_EVALUATION
    assert sample_preprocessor().cadence is PipelineCadence.ONCE


def test_cadence_defaults_to_recurring():
    # The safe side of the choice: a routine that in fact runs once is then
    # treated as recurring, which overstates it, whereas the reverse would drop
    # recurring work entirely.
    assert CircuitPreprocessor("metric").cadence is PipelineCadence.PER_EVALUATION


def test_cadence_members_are_json_encodable():
    # A ``str`` enum, so a member survives a round trip through JSON.
    assert json.loads(json.dumps(list(PipelineCadence))) == ["per_evaluation", "once"]


def test_protocol_is_value_equal():
    # Repeated factory calls compare equal; distinct routines must not collide.
    assert cost_preprocessor() == cost_preprocessor()
    assert cost_preprocessor() != sample_preprocessor()


def test_factory_preprocessors_declare_stable_cache_keys():
    # The pipeline cache keys on ``cache_key``, so the program-facing routines
    # carry stable, distinct keys while a bare preprocessor stays uncacheable
    # (its transform may carry per-call state, as the metric estimators' do).
    assert cost_preprocessor().cache_key == "cost"
    assert sample_preprocessor().cache_key == "sample"
    assert cost_preprocessor().cache_key != sample_preprocessor().cache_key
    assert CircuitPreprocessor("metric").cache_key is None


def test_preprocess_stage_delegates_dag_consumption_flag():
    assert PreprocessStage(CircuitPreprocessor("metadata")).consumes_dag_bodies is False
    assert (
        PreprocessStage(
            CircuitPreprocessor("body-transform", consumes_dag_bodies=True)
        ).consumes_dag_bodies
        is True
    )


def _bell_seed(**kwargs) -> MetaCircuit:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        observable=SparsePauliOp("ZZ"),
        **kwargs,
    )


def test_sample_pipeline_drops_a_measured_seeds_observable_groups(
    dummy_pipeline_env,
):
    seed = _bell_seed(
        measurement_qasms=(((("obs_group", 0),), "measure q[0] -> c[0];\n"),),
        measurement_groups=(("ZZ",),),
    )
    pipeline = CircuitPipeline(
        stages=[
            CircuitSpecStage(),
            PreprocessStage(sample_preprocessor()),
            MeasurementStage(),
        ]
    )

    node = next(
        iter(pipeline.run_forward_pass(seed, dummy_pipeline_env).final_batch.values())
    )

    assert node.result_format is ResultFormat.PROBS
    assert node.measurement_groups == ()
    assert [tag for tag, _ in node.measurement_qasms] == [(("obs_group", 0),)]


@pytest.mark.parametrize(
    "seed_wires, measured_wires",
    [((), (0, 1)), ((1,), (1,))],
    ids=["every-qubit", "declared"],
)
def test_clear_observable_samples_the_seeds_wires(seed_wires, measured_wires):
    """An expval seed becomes a sampling circuit over its wires, one classical bit
    each."""
    out = _clear_observable(_bell_seed(measured_wires=seed_wires))

    assert out.observable is None
    assert out.measured_wires == measured_wires
    assert out.n_clbits == len(measured_wires)
    assert out.measurement_qasms == ()
    assert out.measurement_groups == ()
