# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for CircuitPipeline: validation, compilation, execution and format_pipeline_tree."""

import re
import warnings
from dataclasses import replace
from functools import partial
from inspect import signature
from threading import Event

import maestro
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterVector
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import SparsePauliOp

from divi.backends import (
    AsyncJobBackend,
    CircuitRunner,
    ExecutionResult,
    JobCancelledError,
    JobFailedError,
    JobStatus,
    MaestroConfig,
)
from divi.circuits import MetaCircuit, _qasm_template
from divi.circuits._conversions import _format_bound_param
from divi.circuits._payloads import flatten_bound_payloads
from divi.circuits.qem import _NoMitigation
from divi.circuits.quepp import QuEPP
from divi.circuits.zne import ZNE, LinearExtrapolator, RichardsonExtrapolator
from divi.exceptions import (
    ExecutionCancelledError,
    IncrementalEvolutionUnavailableError,
    VJPUnavailableError,
)
from divi.hamiltonians.trotterization import QDrift
from divi.pipeline import (
    CircuitPipeline,
    ContractViolation,
    DiviPerformanceWarning,
    PipelineEnv,
    PipelineTrace,
    ResultFormat,
    SpecStage,
    StageOutput,
    average_values,
    cost_preprocessor,
    format_pipeline_tree,
)
from divi.pipeline import _core as pipeline_core
from divi.pipeline._chain import CompiledChain
from divi.pipeline._compilation import (
    _batch_has_free_parameters,
    _collapse_to_parent_results,
    _compile_batch,
    _insert_unmeasured_rows,
    batch_lineage,
    reject_colliding_body_tags,
)
from divi.pipeline._execution import (
    _build_shot_groups,
    _default_execute_fn,
    _wait_for_async_result,
)
from divi.pipeline.abc import BundleStage
from divi.pipeline.stages import (
    CircuitSpecStage,
    DataBindingStage,
    MeasurementStage,
    ParameterBindingStage,
    PauliTwirlStage,
    PreprocessStage,
    QEMStage,
    TrotterSpecStage,
    resolve_loss_reduction,
    resolve_sample_loss,
)
from divi.reporting._events import ProgressEvent, ShowEvent, build_polling_event
from tests._helpers import (
    NO_COUNTS_VARIANCE_WARNING,
    NUMERICAL_QEM_VARIANCE_WARNING,
    FakeAsyncBackend,
    block_until_cancelled,
    build_dephasing_config,
    build_route,
    compute_central_difference_gradient,
    compute_central_difference_hessian,
    exact_match,
    press_ctrl_c,
    raise_after_running,
    spy_route,
)
from tests.qprog._helpers import build_unknown_frequencies_message

from ._helpers import (
    DROPPED_RESULT_MESSAGE,
    N_MANY_BODIES,
    RICHARDSON_WEIGHTS,
    DummySpecStage,
    ExpvalBackendSpy,
    FakeBackend,
    FanoutAndSumStage,
    ItemTokenStage,
    MaxExtrapolator,
    MisTaggedFanoutStage,
    RecordingBackend,
    RecordingVJPBackend,
    ShotsBackendSpy,
    StatefulFanoutStage,
    assert_builds_without_performance_warning,
    build_zne_pipeline,
    fill_measurement_groups,
    meta_from_circuit,
    meta_with_observable,
    ones_execute_fn,
    parametric_twirlable_meta,
    run_binding_pipeline,
    run_binding_pipeline_twice,
    two_group_meta,
    two_group_pipeline_stages,
)


def test_pipeline_env_keeps_progress_transport_out_of_public_constructor(
    dummy_simulator,
):
    parameters = signature(PipelineEnv).parameters
    assert "progress_emitter" not in parameters
    assert "progress_key" not in parameters
    assert "_progress" not in parameters

    events: list[ProgressEvent] = []
    emitter = events.append
    env = PipelineEnv(backend=dummy_simulator)
    assert env._progress is None

    env._progress = (emitter, "program")

    assert env._progress == (emitter, "program")


def _compile_bound(batch):
    """Lower an already-bound batch to ``{label: qasm}`` plus its lineage map."""
    payloads, lineage_by_label, _ = _compile_batch(batch, [[]])
    return flatten_bound_payloads(payloads), lineage_by_label


def _parametric_meta_one_body():
    """MetaCircuit with one parametric body and a single backend-expval
    measurement variant — the minimal parametric-CircuitPayload shape."""
    params = (Parameter("theta"), Parameter("phi"))
    qc = QuantumCircuit(1)
    qc.rx(params[0], 0)
    qc.rz(params[1], 0)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        parameters=params,
        observable=SparsePauliOp("Z"),
    )


class _KeyFanoutStage(FanoutAndSumStage):
    """Fans out the node key, then averages the fan-out."""

    def reduce(self, results, env, token, *, key):
        return average_values(list(results.values()))


class TestItemTokensThroughRun:
    """Spec: a stage with item tokens finds its entry however binding and key
    fan-outs sit before it."""

    @staticmethod
    def _run(stages, backend):
        env = PipelineEnv(backend=backend, param_sets=np.full((2, 2), 0.3))
        return CircuitPipeline(
            stages=[DummySpecStage(meta=parametric_twirlable_meta()), *stages]
        ).run("ignored", env)

    def test_deferred_binding_before_the_measurement(self):
        stages = [ParameterBindingStage(), MeasurementStage()]

        deferred = self._run(
            stages, FakeBackend(resolves_parameters=True, strict=False)
        )
        bound = self._run(stages, FakeBackend(strict=False))

        assert set(deferred) == {(("spec", "circ"), ("param_set", i)) for i in (0, 1)}
        assert set(bound) == set(deferred)
        for key, value in bound.items():
            np.testing.assert_allclose(deferred[key], value)

    def test_a_node_key_fanned_out_after_binding(self):
        reference = self._run(
            [ParameterBindingStage(), MeasurementStage()], FakeBackend(strict=False)
        )

        fanned_out = self._run(
            [ParameterBindingStage(), _KeyFanoutStage("x", 2), MeasurementStage()],
            FakeBackend(strict=False),
        )

        assert set(fanned_out) == set(reference)
        for key, value in reference.items():
            np.testing.assert_allclose(fanned_out[key], value)

    def test_a_missing_entry_names_the_stage_and_its_items(self, dummy_pipeline_env):
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=two_group_meta()),
                ItemTokenStage(),
                MeasurementStage(),
            ]
        )

        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "ItemTokenStage has no token entry for the input item of result "
                "(('spec', 'circ'),); known items: []."
            ),
        ):
            pipeline.run("ignored", dummy_pipeline_env, execute_fn=ones_execute_fn)


_SPEC_ORDER_ERROR = (
    "Pipeline must have exactly one 'spec' stage and it must come before "
    "any 'bundle' stage"
)
_NO_MEASUREMENT_ERROR = (
    "Pipeline must contain at least one stage that handles measurement "
    "(a stage with handles_measurement=True)"
)


def _collision_error(stage_name: str, n_bodies: int, key: tuple) -> str:
    return (
        f"{stage_name} produced {n_bodies} circuit bodies sharing 1 distinct "
        f"tag(s) for batch key {key!r}. Execution identifies circuits by tag, so "
        "the duplicates would collapse into one submission and the extra bodies "
        "would never run. A fan-out stage must extend each body's tag, e.g. "
        "``(*parent_tag, (self.axis_name, i))``."
    )


def _spec_stage():
    return DummySpecStage(meta=two_group_meta())


@pytest.mark.parametrize(
    ("make_stages", "message"),
    [
        (lambda: [], "stages cannot be empty"),
        (
            lambda: [_spec_stage(), _spec_stage(), MeasurementStage()],
            _SPEC_ORDER_ERROR,
        ),
        (lambda: [MeasurementStage(), _spec_stage()], _SPEC_ORDER_ERROR),
        (lambda: [_spec_stage()], _NO_MEASUREMENT_ERROR),
        (
            lambda: [_spec_stage(), FanoutAndSumStage("x", 2)],
            _NO_MEASUREMENT_ERROR,
        ),
        (
            lambda: [
                _spec_stage(),
                FanoutAndSumStage("x", 2),
                FanoutAndSumStage("x", 3),
                MeasurementStage(),
            ],
            "Duplicate stage axis names are not allowed: x",
        ),
        (
            lambda: [_spec_stage(), MeasurementStage(), MeasurementStage()],
            "Multiple measurement-handling stages: "
            "['MeasurementStage', 'MeasurementStage']. "
            "Use exactly one measurement-handling stage.",
        ),
    ],
    ids=[
        "empty",
        "second-spec-stage",
        "bundle-stage-first",
        "spec-stage-only",
        "no-measurement-stage",
        "duplicate-axis-names",
        "duplicate-measurement-stages",
    ],
)
def test_invalid_stage_order_raises(make_stages, message):
    with pytest.raises(ValueError, match=exact_match(message)):
        CircuitPipeline(stages=make_stages())


class TestCircuitPipelineRunForwardPass:
    """Spec: run_forward_pass expands spec then bundle stages and returns PipelineTrace."""

    def test_plan_tracks_lineage_for_two_level_fanout(self, dummy_pipeline_env):
        pipeline = CircuitPipeline(stages=two_group_pipeline_stages(fanout=("fold", 3)))

        plan = pipeline.run_forward_pass(initial_spec="ignored", env=dummy_pipeline_env)

        spec_circ_key = (("spec", "circ"),)
        assert set(plan.initial_batch.keys()) == {spec_circ_key}
        assert len(plan.stage_expansions) == 2
        assert len(plan.stage_tokens) == 3
        assert len(plan.final_batch) == 3
        assert set(plan.final_batch.keys()) == {
            spec_circ_key + (("fold", 0),),
            spec_circ_key + (("fold", 1),),
            spec_circ_key + (("fold", 2),),
        }

    @pytest.mark.parametrize("dry", [True, False], ids=["dry", "real"])
    def test_colliding_body_tags_are_rejected(self, dummy_pipeline_env, dry):
        """Execution keys circuits by tag, so two bodies claiming one tag means the
        duplicates are never submitted while reduction reads the survivor as though
        nothing were missing. Both passes reject it — a check only the preview ran
        would be one the author sees only if they preview."""
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=two_group_meta()),
                MisTaggedFanoutStage(n_copies=3),
                MeasurementStage(),
            ]
        )
        with pytest.raises(
            ContractViolation,
            match=exact_match(
                _collision_error("MisTaggedFanoutStage", 3, (("spec", "circ"),))
            ),
        ):
            pipeline.run_forward_pass(
                initial_spec="ignored", env=dummy_pipeline_env, dry=dry
            )

    def test_the_colliding_stage_is_named_not_a_downstream_one(
        self, dummy_pipeline_env
    ):
        """A collision propagates, so the check runs after every stage and stops at
        the first one to produce it — whose own input was verified on the pass
        before, making it the culprit rather than a victim."""
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=two_group_meta()),
                MisTaggedFanoutStage(n_copies=2),
                MeasurementStage(),
            ]
        )
        with pytest.raises(ContractViolation) as excinfo:
            pipeline.run_forward_pass(initial_spec="ignored", env=dummy_pipeline_env)
        assert "MisTaggedFanoutStage" in str(excinfo.value)
        assert "MeasurementStage" not in str(excinfo.value)

    def test_run_reduces_bottom_up_after_fanout(self, dummy_pipeline_env):
        pipeline = CircuitPipeline(stages=two_group_pipeline_stages(fanout=("fold", 3)))

        reduced = pipeline.run(
            initial_spec="ignored",
            env=dummy_pipeline_env,
            execute_fn=ones_execute_fn,
        )

        assert len(reduced) == 1
        assert list(reduced.values())[0] == pytest.approx([3.9])

    def test_evaluation_scoped_stage_reuses_then_invalidates(self, dummy_pipeline_env):
        """Evaluation-scoped output is reused until the evaluation advances."""
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=two_group_meta()),
                MeasurementStage(),
                StatefulFanoutStage("stateful", 2),
            ]
        )
        spec_key = (("spec", "circ"),)

        trace1 = pipeline.run_forward_pass(
            initial_spec="ignored", env=dummy_pipeline_env
        )
        assert len(trace1.stage_expansions) == 2
        assert set(trace1.final_batch.keys()) == {
            spec_key + (("stateful", 0),),
            spec_key + (("stateful", 1),),
        }

        trace2 = pipeline.run_forward_pass(
            initial_spec="ignored", env=dummy_pipeline_env
        )
        assert len(trace2.stage_expansions) == 2
        assert trace2.initial_batch == trace1.initial_batch
        assert set(trace2.final_batch.keys()) == set(trace1.final_batch.keys())
        assert trace2.stage_expansions[0].batch == trace1.stage_expansions[0].batch
        assert trace2.final_batch is trace1.final_batch

        dummy_pipeline_env.evaluation_counter += 1
        trace3 = pipeline.run_forward_pass(
            initial_spec="ignored", env=dummy_pipeline_env
        )
        assert trace3.final_batch is not trace1.final_batch

    def test_volatile_tail_triggers_partial_rerun(self, dummy_pipeline_env):
        """A volatile stage at index > 0 (ParameterBindingStage) takes the
        partial-rerun path: the cached spec/measurement prefix is reused and
        only the volatile tail re-runs (``recompute_from_idx`` > 0)."""
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=two_group_meta()),
                MeasurementStage(),
                ParameterBindingStage(),
            ]
        )
        env = PipelineEnv(backend=dummy_pipeline_env.backend, param_sets=[[]])

        trace1 = pipeline.run_forward_pass(initial_spec="ignored", env=env)
        trace2 = pipeline.run_forward_pass(initial_spec="ignored", env=env)

        # Spec prefix reused from cache (same object); a fresh trace is produced
        # because the volatile parameter-binding tail re-ran.
        assert trace2.initial_batch is trace1.initial_batch
        assert trace2 is not trace1
        assert len(trace2.stage_expansions) == len(pipeline.stages) - 1
        assert trace2.stage_expansions[-1].batch is trace2.final_batch


class _VolatileSpecStage(DummySpecStage):
    @property
    def volatile(self) -> bool:
        return True


def _forward_pass(pipeline, env, **kwargs):
    pipeline.run_forward_pass("x", env, **kwargs)


def _full_run(pipeline, env, **kwargs):
    pipeline.run("x", env, execute_fn=ones_execute_fn, **kwargs)


@pytest.mark.parametrize(
    ("spec_type", "entry", "second_kwargs", "expected_expands"),
    [
        (DummySpecStage, _forward_pass, {}, 1),
        (DummySpecStage, _forward_pass, {"bypass_cache": True}, 2),
        (DummySpecStage, _forward_pass, {"dry": True}, 2),
        (DummySpecStage, _full_run, {}, 1),
        (DummySpecStage, _full_run, {"bypass_cache": True}, 2),
        (_VolatileSpecStage, _forward_pass, {}, 2),
    ],
    ids=[
        "forward-cached",
        "forward-bypass-cache",
        "forward-dry",
        "run-cached",
        "run-bypass-cache",
        "volatile-spec-stage",
    ],
)
def test_forward_pass_cache_is_reused_only_for_plain_real_passes(
    mocker, dummy_pipeline_env, spec_type, entry, second_kwargs, expected_expands
):
    spec_stage = spec_type(meta=two_group_meta())
    spy = mocker.spy(spec_stage, "expand")
    pipeline = CircuitPipeline(stages=[spec_stage, MeasurementStage()])

    entry(pipeline, dummy_pipeline_env)
    entry(pipeline, dummy_pipeline_env, **second_kwargs)

    assert spy.call_count == expected_expands


class TestCompileBoundBatch:
    """Spec: a bound batch lowers to single-row QASM payloads with a lineage map."""

    def test_raises_when_measurement_qasms_missing(self, dummy_pipeline_env):
        """Compiling before MeasurementStage has run must name the missing piece."""
        pipeline = CircuitPipeline(
            stages=[DummySpecStage(meta=two_group_meta()), MeasurementStage()]
        )
        trace = pipeline.run_forward_pass("x", dummy_pipeline_env)
        unmeasured = {
            key: node.set_measurement_bodies(())
            for key, node in trace.final_batch.items()
        }

        with pytest.raises(
            ValueError,
            match=exact_match(
                "MetaCircuit has no measurement_qasms for key "
                "'(('spec', 'circ'),)'. Run MeasurementStage before execution."
            ),
        ):
            _compile_bound(unmeasured)

    def test_produces_lineage_and_circuits_for_grouped_batch(self, dummy_pipeline_env):
        pipeline = CircuitPipeline(
            stages=[DummySpecStage(meta=two_group_meta()), MeasurementStage()]
        )
        trace = pipeline.run_forward_pass("x", dummy_pipeline_env)
        circuits, lineage_by_label = _compile_bound(trace.final_batch)
        assert len(circuits) == len(lineage_by_label)
        for label, qasm in circuits.items():
            assert isinstance(qasm, str) and "OPENQASM" in qasm
            assert label in lineage_by_label
            branch_key = lineage_by_label[label]
            assert branch_key[0] == ("spec", "circ") and len(branch_key) >= 2
            assert any(e[0] == "obs_group" for e in branch_key)

    def test_compiled_qasm_honours_the_node_precision(self, dummy_pipeline_env):
        qc = QuantumCircuit(1)
        qc.rx(0.123456789, 0)
        meta = meta_from_circuit(qc, observable=SparsePauliOp("Z"), precision=3)
        pipeline = CircuitPipeline(stages=two_group_pipeline_stages(meta=meta))

        circuits, _ = _compile_bound(
            pipeline.run_forward_pass("x", dummy_pipeline_env).final_batch
        )

        assert circuits
        assert all("rx(0.123) q[0];" in qasm for qasm in circuits.values())

    @pytest.mark.parametrize(
        "readout, n_clbits",
        [
            ({"measured_wires": (2, 0)}, 2),
            ({"observable": SparsePauliOp("IIZ"), "measured_wires": (2, 0)}, 3),
        ],
        ids=["sampled", "expval"],
    )
    def test_classical_register_is_sized_by_the_readout(
        self, dummy_pipeline_env, readout, n_clbits
    ):
        """A sampled readout gets one classical bit per measured wire; an expval
        readout measures by qubit index, so keeps one per qubit."""
        qc = QuantumCircuit(3)
        qc.h(0)
        pipeline = CircuitPipeline(
            stages=two_group_pipeline_stages(meta=meta_from_circuit(qc, **readout))
        )

        circuits, _ = _compile_bound(
            pipeline.run_forward_pass("x", dummy_pipeline_env).final_batch
        )

        assert circuits
        assert all(f"creg c[{n_clbits}];" in qasm for qasm in circuits.values())

    @pytest.mark.parametrize(
        ("body_tag", "meas_tag"),
        [((), (("obs_group", 0),)), ((("param_set", 0),), ())],
        ids=["no-param-set", "no-obs-group"],
    )
    def test_per_set_allocations_need_param_set_and_obs_group_tags(
        self, dummy_pipeline_env, body_tag, meas_tag
    ):
        pipeline = CircuitPipeline(stages=two_group_pipeline_stages())
        trace = pipeline.run_forward_pass("x", dummy_pipeline_env)
        key, node = next(iter(trace.final_batch.items()))
        node = (
            node.set_qasm_bodies(((body_tag, "h q[0];\n"),))
            .set_measurement_bodies(((meas_tag, "measure q[0] -> c[0];\n"),))
            .set_group_shots([{0: 5}, {0: 5}])
        )

        with pytest.raises(
            ValueError,
            match=exact_match(
                "Per-parameter-set group shots require bound param_set body tags "
                "and obs_group measurement tags."
            ),
        ):
            _compile_batch({key: node}, [[]])


def test_colliding_body_tags_are_rejected_in_any_batch_key():
    meta = two_group_meta()
    batch = {
        (("spec", "a"),): meta,
        (("spec", "b"),): meta.set_circuit_bodies(meta.circuit_bodies * 2),
    }

    with pytest.raises(
        ContractViolation,
        match=exact_match(_collision_error("FanoutStage", 2, (("spec", "b"),))),
    ):
        reject_colliding_body_tags("FanoutStage", batch)


def _run_pipeline_with_deferred_binding(
    meta: MetaCircuit, param_sets: list[list[float]]
) -> PipelineTrace:
    """Drive a parametric MetaCircuit through a pipeline whose backend resolves
    parameters, so binding is deferred and the parameters survive."""
    return run_binding_pipeline(
        meta,
        backend=FakeBackend(resolves_parameters=True),
        param_sets=param_sets,
    )


class TestCompileQasmPayloadBatch:
    """Spec: _compile_batch lowers a parametric batch into QASM-encoded payloads
    whose labels match those of the equivalent bound batch."""

    PARAM_SETS = [[1.5, 2.7], [3.0, 4.0], [5.0, 6.0]]

    def test_emits_one_entry_per_body_measurement_pair(self):
        trace = _run_pipeline_with_deferred_binding(
            _parametric_meta_one_body(), self.PARAM_SETS
        )
        entries, _, _ = _compile_batch(trace.final_batch, self.PARAM_SETS)
        # Single body, single measurement (backend expval) → one entry.
        assert len(entries) == 1
        entry = entries[0]
        assert "OPENQASM" in entry.circuit
        assert "theta" in entry.circuit
        assert "phi" in entry.circuit
        assert entry.parameter_names == ("theta", "phi")
        assert len(entry.parameter_sets) == len(self.PARAM_SETS)

    def test_labels_match_bound_path_lineage(self):
        """Each templated parameter_set label maps to the same NodeKey as
        the bound path would produce for the equivalent (body, param_set, meas)."""
        trace = _run_pipeline_with_deferred_binding(
            _parametric_meta_one_body(), self.PARAM_SETS
        )
        entries, lineage, _ = _compile_batch(trace.final_batch, self.PARAM_SETS)

        all_labels = [label for entry in entries for label, _ in entry.parameter_sets]
        assert len(all_labels) == len(set(all_labels))  # uniqueness
        assert set(all_labels) == set(lineage.keys())
        # Each lineage value is a tuple of (axis, value) pairs ending with the obs_group.
        for label in all_labels:
            branch_key = lineage[label]
            assert any(ax == "param_set" for ax, _ in branch_key)
            assert any(ax == "obs_group" for ax, _ in branch_key)

    def test_param_values_passed_through_as_floats(self):
        trace = _run_pipeline_with_deferred_binding(
            _parametric_meta_one_body(), self.PARAM_SETS
        )
        entries, _, _ = _compile_batch(trace.final_batch, self.PARAM_SETS)
        passed = [list(values) for _, values in entries[0].parameter_sets]
        assert passed == self.PARAM_SETS

    def test_drops_parameters_the_body_does_not_reference(self):
        meta = _parametric_meta_one_body()
        theta, phi = meta.parameters
        meta = replace(meta, parameters=(theta, Parameter("unreferenced"), phi))
        param_sets = [[1.5, 9.0, 2.7], [3.0, 9.0, 4.0]]
        trace = _run_pipeline_with_deferred_binding(meta, param_sets)

        (entry,), _, _ = _compile_batch(trace.final_batch, param_sets)

        assert entry.parameter_names == ("theta", "phi")
        assert [values for _, values in entry.parameter_sets] == [
            (1.5, 2.7),
            (3.0, 4.0),
        ]

    def test_payload_columns_are_found_once_across_evaluations(self, mocker):
        batches = run_binding_pipeline_twice(FakeBackend(resolves_parameters=True))
        _qasm_template._template_cached.cache_clear()
        split = mocker.spy(_qasm_template, "_param_regex")

        payloads = [_compile_batch(batch, [[0.0, 0.0]])[0] for batch in batches]

        assert split.call_count == N_MANY_BODIES
        assert all(
            payload.parameter_names == ("theta", "phi")
            for compiled in payloads
            for payload in compiled
        )

    def test_a_body_referencing_no_parameter_gets_rows_without_values(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        meta = MetaCircuit(
            circuit_bodies=(((), circuit_to_dag(qc)),),
            parameters=(Parameter("u"), Parameter("v")),
            observable=SparsePauliOp("Z"),
        )
        param_sets = [[1.5, 2.7], [3.0, 4.0]]
        trace = _run_pipeline_with_deferred_binding(meta, param_sets)

        (entry,), _, _ = _compile_batch(trace.final_batch, param_sets)

        assert entry.parameters == ()
        assert [values for _, values in entry.parameter_sets] == [(), ()]

    def test_rejects_non_2d_param_sets(self):
        trace = _run_pipeline_with_deferred_binding(
            _parametric_meta_one_body(), self.PARAM_SETS
        )
        with pytest.raises(ValueError, match="2D param_sets"):
            _compile_batch(trace.final_batch, [1.0, 2.0])

    def test_batch_has_free_parameters_detection(self):
        trace = _run_pipeline_with_deferred_binding(
            _parametric_meta_one_body(), self.PARAM_SETS
        )
        assert _batch_has_free_parameters(trace.final_batch)

        # Negative: ParameterBindingStage's fast path clears parameters on full
        # bind, so a previously-parametric circuit no longer carries free ones.
        bound_trace = run_binding_pipeline(
            _parametric_meta_one_body(),
            backend=FakeBackend(),
            param_sets=self.PARAM_SETS,
        )
        assert not _batch_has_free_parameters(bound_trace.final_batch)

    def test_compile_prunes_zero_shot_parameter_group_pairs(self):
        param_sets = [[0.1, 0.2], [0.3, 0.4]]
        trace = run_binding_pipeline(
            _multi_pauli_parametric_meta(),
            backend=FakeBackend(supports_expval=False),
            param_sets=param_sets,
        )
        key, node = next(iter(trace.final_batch.items()))
        node = node.set_group_shots([{0: 2}, {1: 8}])

        entries, lineage, shots = _compile_batch({key: node}, param_sets)

        assert len(entries) == 2
        assert {
            tuple(
                axis for axis in lineage[label] if axis[0] in {"param_set", "obs_group"}
            ): n
            for label, n in shots.items()
        } == {
            (("param_set", 0), ("obs_group", 0)): 2,
            (("param_set", 1), ("obs_group", 1)): 8,
        }

    def test_compile_gives_every_parameter_set_a_shared_allocation(self):
        param_sets = [[0.1, 0.2], [0.3, 0.4]]
        trace = run_binding_pipeline(
            _multi_pauli_parametric_meta(),
            backend=FakeBackend(supports_expval=False),
            param_sets=param_sets,
        )
        key, node = next(iter(trace.final_batch.items()))
        node = node.set_group_shots([{0: 5, 1: 7}])

        _, lineage, shots = _compile_batch({key: node}, param_sets)

        assert sorted(
            (dict(lineage[label])["param_set"], dict(lineage[label])["obs_group"], n)
            for label, n in shots.items()
        ) == [(0, 0, 5), (0, 1, 7), (1, 0, 5), (1, 1, 7)]

    def test_compile_refuses_a_parameter_set_without_an_allocation(self):
        param_sets = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
        trace = run_binding_pipeline(
            _multi_pauli_parametric_meta(),
            backend=FakeBackend(supports_expval=False),
            param_sets=param_sets,
        )
        key, node = next(iter(trace.final_batch.items()))
        node = node.set_group_shots([{0: 2}, {1: 8}])

        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "The circuit of parameter set 2 has no shot allocation: its node "
                "allocates shots for 2 parameter sets."
            ),
        ):
            _compile_batch({key: node}, param_sets)

    def test_execute_rejects_unbound_batch_when_backend_cannot_resolve(self):
        """Reaching execute with free parameters still present (e.g. no
        ParameterBindingStage ran) on a backend that does not resolve
        parameters is a directed contract violation, not a bare
        AssertionError."""
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=_parametric_meta_one_body()),
                MeasurementStage(),
            ]
        )
        env = PipelineEnv(backend=FakeBackend(), param_sets=self.PARAM_SETS)
        trace = pipeline.run_forward_pass("x", env)
        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "Batch still carries free parameters at execution, but this "
                "backend cannot resolve them. Ensure ParameterBindingStage ran, "
                "or use a backend that sets resolves_parameters."
            ),
        ):
            _default_execute_fn(trace, env)

    def test_execute_rejects_group_shots_on_unbound_circuits(self):
        backend = FakeBackend(
            resolves_parameters=True, supports_expval=False, strict=False
        )
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=_parametric_meta_one_body()),
                MeasurementStage(shot_distribution="weighted"),
            ]
        )

        with pytest.raises(
            ValueError,
            match=exact_match(
                "Per-group shot allocation needs bound circuits, but the batch "
                "reached execution with free parameters for the backend to "
                "resolve. Add a ParameterBindingStage to the pipeline so each "
                "circuit is bound before its group's shots are applied."
            ),
        ):
            pipeline.run("x", PipelineEnv(backend=backend, param_sets=self.PARAM_SETS))
        assert backend.calls == []

    def test_multi_body_multi_measurement_emits_cartesian_product(self):
        """N bodies × M measurements → N*M payloads, each with the same
        parameter_sets but distinct labels per (body, meas, param_set)."""
        meta = _parametric_meta_one_body()
        # Stamp two distinct body variants and two measurement variants directly
        # onto the post-MeasurementStage MetaCircuit, then ask compile to lower it.
        trace = _run_pipeline_with_deferred_binding(meta, self.PARAM_SETS)
        node = next(iter(trace.final_batch.values()))
        # qasm_bodies has one (tag, qasm); fan it out into 2 variants.
        body_tag, body_qasm = node.qasm_bodies[0]
        body_variants = (
            ((*body_tag, ("body_id", 0)), body_qasm),
            ((*body_tag, ("body_id", 1)), body_qasm.replace("rx(", "ry(")),
        )
        # QASMTag is a tuple of (axis, value) pairs, so each measurement tag
        # is itself a 1-tuple wrapping one AxisLabel.
        meas_variants = (
            ((("obs_group", 0),), "measure q[0] -> c[0];\n"),
            ((("obs_group", 1),), "measure q[0] -> c[0];\n"),
        )
        node = node.set_qasm_bodies(body_variants).set_measurement_bodies(meas_variants)
        batch = {next(iter(trace.final_batch.keys())): node}

        entries, lineage, _ = _compile_batch(batch, self.PARAM_SETS)
        assert len(entries) == 4  # 2 bodies × 2 measurements
        # Total labels = bodies × measurements × param_sets, all unique.
        all_labels = [label for entry in entries for label, _ in entry.parameter_sets]
        assert len(all_labels) == 4 * len(self.PARAM_SETS)
        assert len(set(all_labels)) == len(all_labels)
        assert set(all_labels) == set(lineage.keys())


class TestBoundVersusTemplatedNumericalEquivalence:
    """Spec: when parameter values' Python ``repr`` exactly matches
    :func:`~divi.circuits._conversions._format_bound_param` at
    ``MetaCircuit.precision`` (default 8), the bound and templated paths
    must produce byte-identical resolved QASM circuits per label.

    Guards against silent precision drift between local rendering and
    server-side substitution: the bound path formats via
    ``f"{v:.8f}".rstrip("0").rstrip(".")`` and the Qoro backend resolves
    via ``str(v)`` — they agree on half-binary fractions like ``1.5`` and
    ``-0.25`` but diverge on integer-valued floats (``2.0`` → ``"2"`` vs
    ``"2.0"``) and irrationals (more than 8 significant digits).
    """

    # Half-binary fractions with no integer part: Python's str(float) and
    # divi's _format_bound_param both produce the same canonical string.
    ROUND_TRIP_PARAMS = [[1.5, -0.25], [0.5, 0.125]]

    @staticmethod
    def _resolve_template_locally(entry):
        """Mirror the server's template resolution — sort symbol
        names longest-first to avoid prefix collisions, then string-replace
        each with its ``str(float(value))`` substitution."""
        ordered = sorted(
            ((name, idx) for idx, name in enumerate(entry.parameter_names)),
            key=lambda nv: len(nv[0]),
            reverse=True,
        )
        resolved: dict[str, str] = {}
        for label, values in entry.parameter_sets:
            qasm = entry.circuit
            for name, idx in ordered:
                qasm = qasm.replace(name, str(float(values[idx])))
            resolved[label] = qasm
        return resolved

    def _run_bound(self):
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=_parametric_meta_one_body()),
                MeasurementStage(),
                ParameterBindingStage(),
            ]
        )
        env = PipelineEnv(backend=FakeBackend(), param_sets=self.ROUND_TRIP_PARAMS)
        trace = pipeline.run_forward_pass("x", env)
        circuits, _ = _compile_bound(trace.final_batch)
        return circuits

    def _run_templated(self):
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=_parametric_meta_one_body()),
                MeasurementStage(),
                ParameterBindingStage(),
            ]
        )
        env = PipelineEnv(
            backend=FakeBackend(resolves_parameters=True),
            param_sets=self.ROUND_TRIP_PARAMS,
        )
        trace = pipeline.run_forward_pass("x", env)
        entries, _, _ = _compile_batch(trace.final_batch, self.ROUND_TRIP_PARAMS)
        resolved: dict[str, str] = {}
        for entry in entries:
            resolved.update(self._resolve_template_locally(entry))
        return resolved

    def test_resolved_circuits_match_bound_circuits_byte_for_byte(self):
        bound = self._run_bound()
        templated = self._run_templated()
        # Label sets must match exactly — this is the routing contract that
        # _collapse_to_parent_results depends on.
        assert set(bound.keys()) == set(templated.keys()), (
            "Bound and templated paths produced different label sets "
            f"({set(bound.keys()) ^ set(templated.keys())} are unique to one)."
        )
        # And per label, the QASM strings must be byte-identical.
        for label, bound_qasm in bound.items():
            assert bound_qasm == templated[label], (
                f"Bound vs templated QASM mismatch for label {label!r}:\n"
                f"bound:     {bound_qasm!r}\n"
                f"templated: {templated[label]!r}"
            )

    def test_formatter_divergence_is_real_for_non_round_trip_values(self):
        """Sanity check that the round-trip-clean fixture is non-vacuous:
        with values like ``2.0`` (integer-valued float) the two formatters
        DO diverge, confirming the equivalence test above is exercising a
        real property and not a no-op."""
        # Round-trip-clean: equality holds.
        for v in (1.5, -0.25, 0.5, 0.125):
            assert _format_bound_param(v, 8) == str(float(v)), (
                f"Test premise broken: {v!r} should round-trip identically."
            )

        # Integer-valued float: equality must fail (proves divergence exists).
        assert _format_bound_param(2.0, 8) != str(2.0), (
            "Formatter divergence regression: 2.0 should differ between "
            "bound ('2') and server-resolved ('2.0') paths."
        )


def _multi_pauli_parametric_meta() -> MetaCircuit:
    """One-qubit parametric circuit with a non-commuting Pauli observable
    (``X + Z``).  MeasurementStage's qwc grouping must split it into two
    commuting groups, exercising the multi-measurement template path."""
    params = (Parameter("theta"), Parameter("phi"))
    qc = QuantumCircuit(1)
    qc.rx(params[0], 0)
    qc.rz(params[1], 0)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        parameters=params,
        observable=SparsePauliOp.from_list([("X", 1.0), ("Z", 1.0)]),
    )


class TestMultiMeasurementDeferredBindingEndToEnd:
    """Spec: a shot-based parametric program with K non-commuting Pauli
    groups produces K payloads after the real pipeline expansion
    (DummySpecStage → MeasurementStage → ParameterBindingStage), with
    labels that exactly match those of the equivalent bound batch. Closes
    the gap between unit compile tests (which hand-build multi-measurement
    state) and the production code path through MeasurementStage's qwc
    grouping.
    """

    PARAM_SETS = [[1.5, -0.25], [0.5, 0.125]]

    @staticmethod
    def _run_pipeline(backend):
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=_multi_pauli_parametric_meta()),
                MeasurementStage(),  # default ``qwc``, no shot_distribution
                ParameterBindingStage(),
            ]
        )
        env = PipelineEnv(
            backend=backend,
            param_sets=TestMultiMeasurementDeferredBindingEndToEnd.PARAM_SETS,
        )
        return pipeline.run_forward_pass("x", env)

    def test_multi_measurement_payload_carrier_and_compile(self):
        """End-to-end pre-condition + compile output: shot-based pipeline
        produces 2 commuting Pauli groups, ParameterBindingStage fires its
        QASM-CircuitPayload branch, and ``_compile_batch`` emits one CircuitPayload per group.
        """
        trace = self._run_pipeline(
            FakeBackend(resolves_parameters=True, supports_expval=False)
        )

        # MeasurementStage produced 2 commuting groups.
        node = next(iter(trace.final_batch.values()))
        assert len(node.measurement_qasms) == 2
        # ParameterBindingStage deferred the binding.
        assert _batch_has_free_parameters(trace.final_batch)
        assert len(node.qasm_bodies) == 1

        entries, lineage, _ = _compile_batch(trace.final_batch, self.PARAM_SETS)
        # 1 body × 2 measurement groups → 2 payloads.
        assert len(entries) == 2
        all_labels = [label for entry in entries for label, _ in entry.parameter_sets]
        assert len(all_labels) == 2 * len(self.PARAM_SETS)
        assert len(set(all_labels)) == len(all_labels)
        assert set(all_labels) == set(lineage.keys())

    def test_payload_labels_match_bound_labels_for_same_input(self):
        """Routing contract: the deferred and bound compile paths must produce
        identical label and lineage sets for the same input."""
        payload_trace = self._run_pipeline(
            FakeBackend(resolves_parameters=True, supports_expval=False)
        )
        payload_entries, payload_lineage, _ = _compile_batch(
            payload_trace.final_batch, self.PARAM_SETS
        )

        bound_trace = self._run_pipeline(FakeBackend(supports_expval=False))
        bound_circuits, bound_lineage = _compile_bound(bound_trace.final_batch)

        payload_labels = {
            label for entry in payload_entries for label, _ in entry.parameter_sets
        }
        assert payload_labels == set(bound_circuits.keys())
        for label in payload_labels:
            assert payload_lineage[label] == bound_lineage[label]


class TestCollapseToParentResults:
    """Spec: _collapse_to_parent_results maps backend labels back to NodeKeys."""

    def test_maps_labels_to_branch_keys(self):
        spec_circ = ("spec", "circ")
        lineage = {
            "a/obs_group:0": (spec_circ, ("obs_group", 0)),
            "b/obs_group:1": (spec_circ, ("obs_group", 1)),
        }
        raw = {"a/obs_group:0": 1.0, "b/obs_group:1": 2.0}
        out = _collapse_to_parent_results(raw, lineage)
        assert out[(spec_circ, ("obs_group", 0))] == 1.0
        assert out[(spec_circ, ("obs_group", 1))] == 2.0

    def test_ignores_unknown_labels(self):
        lineage = {"only": (("spec", "k"),), "later": (("spec", "j"),)}
        raw = {"only": 1, "unknown": 2, "later": 3}
        out = _collapse_to_parent_results(raw, lineage)
        assert out == {(("spec", "k"),): 1, (("spec", "j"),): 3}


def test_dispatch_submits_one_parametric_payload_per_variant():
    """A parameter-resolving backend receives the parameters unbound, as one
    CircuitPayload per (body, measurement) variant carrying every parameter set."""
    backend = FakeBackend(resolves_parameters=True, strict=False)
    pipeline = CircuitPipeline(
        stages=[
            DummySpecStage(meta=_parametric_meta_one_body()),
            MeasurementStage(),
            ParameterBindingStage(),
        ]
    )
    env = PipelineEnv(backend=backend, param_sets=[[1.5, 2.7], [3.0, 4.0]])
    pipeline.run(initial_spec="x", env=env)

    assert len(backend.calls) == 1
    payloads, _ = backend.calls[0]
    assert len(payloads) == 1  # single (body, meas) variant
    assert payloads[0].parameter_names == ("theta", "phi")
    assert len(payloads[0].parameter_sets) == 2
    assert isinstance(payloads[0].circuit, str)


class TestFormatPipelineTree:
    """Spec: format_pipeline_tree prints ASCII tree of final_batch keys."""

    def test_format_pipeline_tree_prints_tree(self, capsys, dummy_pipeline_env):
        pipeline = CircuitPipeline(stages=two_group_pipeline_stages(fanout=("fold", 2)))
        plan = pipeline.run_forward_pass(initial_spec="ignored", env=dummy_pipeline_env)

        format_pipeline_tree(plan)
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]

        assert lines[0] == "spec:circ"
        # Two fold branches, each with one obs_group leaf
        # (_backend_expval puts all observables in a single group).
        assert sum("fold:0" in ln for ln in lines) == 1
        assert sum("fold:1" in ln for ln in lines) == 1
        assert sum("obs_group:0" in ln for ln in lines) == 2
        # 5 lines total: root + 2 folds + 2 obs_groups
        assert len(lines) == 5

    def test_deferred_binding_tree_shows_the_param_set_axis(self, capsys):
        """A resolving backend leaves binding to the backend, so the param-set
        axis lives on the parameters rather than on the body tags. The tree
        must still show it, or it silently under-reports the expansion that
        execution actually performs."""
        trace = run_binding_pipeline(
            _parametric_meta_one_body(),
            backend=FakeBackend(resolves_parameters=True),
            param_sets=[[1.5, -0.25], [0.5, 0.125]],
        )
        node = next(iter(trace.final_batch.values()))
        assert node.parameters, "precondition: binding was deferred"

        format_pipeline_tree(trace)
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]

        assert [line.lstrip("│├└─ ") for line in lines if "param_set" in line] == [
            "param_set:0"
        ]

    def test_deferred_and_bound_trees_agree_on_axes(self, capsys):
        """The same program must produce the same tree axes whether the
        backend resolves parameters or the pipeline binds locally."""
        param_sets = [[1.5, -0.25]]

        def axes_for(backend):
            trace = run_binding_pipeline(
                _parametric_meta_one_body(), backend=backend, param_sets=param_sets
            )
            format_pipeline_tree(trace)
            out = capsys.readouterr().out
            return {
                line.split(":")[0].lstrip("│├└─ ")
                for line in out.splitlines()
                if ":" in line
            }

        assert axes_for(FakeBackend(resolves_parameters=True)) == axes_for(
            FakeBackend(resolves_parameters=False)
        )

    def test_format_pipeline_tree_empty_batch(self, capsys):
        trace = PipelineTrace(
            initial_batch={},
            final_batch={},
            stage_expansions=(),
            stage_tokens=(),
        )
        format_pipeline_tree(trace)
        assert capsys.readouterr().out.strip() == "(empty)"

    def test_several_spec_keys_hang_under_an_unnamed_root(
        self, capsys, dummy_pipeline_env
    ):
        pipeline = CircuitPipeline(
            stages=[_TwoRootSpecStage(two_group_meta()), MeasurementStage()]
        )

        format_pipeline_tree(pipeline.run_forward_pass("x", dummy_pipeline_env))
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]

        assert lines[0].startswith("├── ")
        assert [line.lstrip("│├└─ ") for line in lines] == [
            "spec:a",
            "obs_group:0",
            "spec:b",
            "obs_group:0",
        ]


class _TwoRootSpecStage(SpecStage[str]):
    """Emits one circuit under two spec keys."""

    def __init__(self, meta: MetaCircuit) -> None:
        super().__init__(name=type(self).__name__)
        self._meta = meta

    def expand(self, items: str, env: PipelineEnv) -> StageOutput:
        return StageOutput(
            batch={(("spec", "a"),): self._meta, (("spec", "b"),): self._meta}
        )


def test_custom_execute_fn_returning_per_key_values_reduces_correctly(
    dummy_pipeline_env,
):
    """Execute_fn returning distinct values per key is reduced by pipeline stages."""
    pipeline = CircuitPipeline(stages=two_group_pipeline_stages(fanout=("fold", 3)))

    def _execute_fn(trace, env):
        return fill_measurement_groups(trace, lambda _branch_key: 2.0)

    reduced = pipeline.run(
        initial_spec="ignored",
        env=dummy_pipeline_env,
        execute_fn=_execute_fn,
    )
    assert len(reduced) == 1
    assert list(reduced.values())[0] == pytest.approx([7.8])
    assert next(iter(reduced)) == (("spec", "circ"),)


class TestPipelineProgressEvents:
    """CircuitPipeline emits typed phase events for one progress key."""

    def test_reports_spec_stage_name_on_forward_pass(self, dummy_pipeline_env):
        events: list[ProgressEvent] = []
        dummy_pipeline_env._progress = (events.append, "program")

        pipeline = CircuitPipeline(stages=two_group_pipeline_stages())
        pipeline.run_forward_pass("x", dummy_pipeline_env)

        assert events == [
            ShowEvent("program", "Pipeline: DummySpecStage"),
            ShowEvent("program", "Pipeline: MeasurementStage"),
        ]

    def test_reports_spec_stage_name_on_spec_only_expansion(self, dummy_pipeline_env):
        events: list[ProgressEvent] = []
        dummy_pipeline_env._progress = (events.append, "program")

        pipeline = CircuitPipeline(stages=two_group_pipeline_stages())
        pipeline.run_spec_stage("x", dummy_pipeline_env)

        assert events == [ShowEvent("program", "Pipeline: DummySpecStage")]

    def test_reports_each_bundle_stage_in_order(self, dummy_pipeline_env):
        events: list[ProgressEvent] = []
        dummy_pipeline_env._progress = (events.append, "program")

        pipeline = CircuitPipeline(
            stages=two_group_pipeline_stages(fanout=("fold", 2)),
        )
        pipeline.run_forward_pass("x", dummy_pipeline_env)

        assert events == [
            ShowEvent("program", "Pipeline: DummySpecStage"),
            ShowEvent("program", "Pipeline: MeasurementStage"),
            ShowEvent("program", "Pipeline: FanoutAndSumStage:fold"),
        ]

    def test_run_clears_phase_in_finally_on_success(self, dummy_pipeline_env):
        events: list[ProgressEvent] = []
        dummy_pipeline_env._progress = (events.append, "program")

        def execute_after_checkpoint(trace, env):
            events.clear()
            return ones_execute_fn(trace, env)

        pipeline = CircuitPipeline(stages=two_group_pipeline_stages())
        pipeline.run(
            initial_spec="x",
            env=dummy_pipeline_env,
            execute_fn=execute_after_checkpoint,
        )

        assert events == [ShowEvent("program", "")]

    def test_missing_emitter_does_not_break_forward_pass(self, dummy_pipeline_env):
        assert dummy_pipeline_env._progress is None

        pipeline = CircuitPipeline(stages=two_group_pipeline_stages())
        trace = pipeline.run_forward_pass("x", dummy_pipeline_env)
        assert trace.final_batch

    def test_run_clears_phase_in_finally_on_exception(self, dummy_pipeline_env):
        events: list[ProgressEvent] = []
        dummy_pipeline_env._progress = (events.append, "program")

        def boom(trace, env):
            events.clear()
            raise RuntimeError("backend exploded")

        pipeline = CircuitPipeline(stages=two_group_pipeline_stages())
        with pytest.raises(RuntimeError, match="backend exploded"):
            pipeline.run(initial_spec="x", env=dummy_pipeline_env, execute_fn=boom)
        assert events == [ShowEvent("program", "")]


_SPEC_TOKEN = object()


class _TokenSpecStage(DummySpecStage):
    """Spec stage that expands with a sentinel token and records reduce tokens."""

    def __init__(self, meta: MetaCircuit) -> None:
        super().__init__(meta=meta)
        self.reduce_tokens: list = []

    def expand(self, items, env):
        return StageOutput(batch=super().expand(items, env).batch, token=_SPEC_TOKEN)

    def reduce(self, results, env, token, *, key):
        self.reduce_tokens.append(token)
        (value,) = results.values()
        return value


class _EnvRecordingMeasurementStage(MeasurementStage):
    """Measurement stage that records the env each reduce receives."""

    def __init__(self) -> None:
        super().__init__()
        self.reduce_envs: list = []

    def reduce(self, results, env, token, *, key):
        self.reduce_envs.append(env)
        return super().reduce(results, env, token, key=key)


class _VarianceFreeMeasurementStage(MeasurementStage):
    """Measurement stage that leaves cost variance to the pipeline's default."""

    def _estimate_cost_variance(self, raw, batch, row_node, row_plans):
        return None


def test_run_hands_each_stage_its_own_token_and_the_env(dummy_pipeline_env):
    spec, measurement = (
        _TokenSpecStage(two_group_meta()),
        _EnvRecordingMeasurementStage(),
    )

    CircuitPipeline(stages=[spec, measurement]).run(
        "x", dummy_pipeline_env, execute_fn=ones_execute_fn
    )

    assert spec.reduce_tokens
    assert all(token is _SPEC_TOKEN for token in spec.reduce_tokens)
    assert measurement.reduce_envs
    assert all(env is dummy_pipeline_env for env in measurement.reduce_envs)


def test_a_preserved_axis_passes_through_its_stage(dummy_pipeline_env):
    dummy_pipeline_env.axes_to_preserve = ("x",)

    result = CircuitPipeline(stages=two_group_pipeline_stages(fanout=("x", 2))).run(
        "x", dummy_pipeline_env, execute_fn=ones_execute_fn
    )

    assert sorted(dict(key)["x"] for key in result) == [0, 1]


def test_run_spec_stage_reuses_the_cached_spec_output(dummy_pipeline_env):
    pipeline = CircuitPipeline(
        stages=[_TokenSpecStage(two_group_meta()), MeasurementStage()]
    )
    trace = pipeline.run_forward_pass("x", dummy_pipeline_env)

    output = pipeline.run_spec_stage("x", dummy_pipeline_env)

    assert output.batch is trace.initial_batch
    assert output.token is _SPEC_TOKEN


@pytest.mark.parametrize(
    ("backend_type", "shots_per_circuit"),
    [(RecordingBackend, 50), (ExpvalBackendSpy, 0)],
    ids=["counts", "backend-expval"],
)
def test_run_records_the_device_shots_it_requests(backend_type, shots_per_circuit):
    env = PipelineEnv(backend=backend_type(shots=50))

    CircuitPipeline(stages=two_group_pipeline_stages()).run("x", env)

    assert env.artifacts["circuit_count"] > 0
    assert env.artifacts["device_shots"] == (
        env.artifacts["circuit_count"] * shots_per_circuit
    )


def test_run_hands_the_cancellation_event_to_the_backend():
    backend = RecordingBackend()
    event = Event()

    CircuitPipeline(stages=two_group_pipeline_stages()).run(
        "x", PipelineEnv(backend=backend, cancellation_event=event)
    )

    assert backend.last_kwargs["cancellation_event"] is event


def test_collect_variance_falls_back_to_the_shot_noise_estimate():
    env = PipelineEnv(backend=ShotsBackendSpy(shots=100), collect_variance=True)
    pipeline = CircuitPipeline(
        stages=[
            DummySpecStage(meta=two_group_meta()),
            _VarianceFreeMeasurementStage(grouping_strategy="qwc"),
        ]
    )

    pipeline.run("x", env)

    # Each group measures +1 on 80 of 100 shots, so <Z> = <X> = 0.6.
    expected = (0.9**2 + 0.4**2) * (1 - 0.6**2) / 100
    assert env.artifacts["cost_variance"] == {
        (("spec", "circ"),): pytest.approx(expected)
    }


def _run_for_variance(stages, meta, *, backend=None, **env_kwargs):
    """``stages`` run on ``meta`` (on a ``ShotsBackendSpy`` by default) with the
    shot-noise variance collected, and the variance of the one result."""
    env = PipelineEnv(
        backend=backend or ShotsBackendSpy(shots=100),
        collect_variance=True,
        **env_kwargs,
    )
    CircuitPipeline(
        stages=[CircuitSpecStage(), *stages, MeasurementStage()],
        suppress_performance_warnings=True,
    ).run(meta, env)
    (variance,) = env.artifacts["cost_variance"].values()
    return variance


_Z_META = meta_with_observable(SparsePauliOp("Z"))


def test_zne_variance_is_the_extrapolation_weights_squared():
    variance = _run_for_variance([QEMStage(ZNE([1, 3, 5]))], _Z_META)

    # Every folded circuit measures 0 on 80 of 100 shots, so Var(<Z>) = 0.64 / 100.
    expected = float(np.sum(RICHARDSON_WEIGHTS**2)) * (1 - 0.6**2) / 100
    assert variance == pytest.approx(expected)


def test_weighted_random_sampling_covaries_the_zne_scales_through_their_shared_draw():
    meta = meta_with_observable(SparsePauliOp.from_list([("Z", 1.0), ("X", -1.0)]))

    unmitigated = _run_for_variance([], meta, estimator_samples=(100,))
    variance = _run_for_variance(
        [QEMStage(ZNE([1, 3, 5]))], meta, estimator_samples=(100,)
    )

    # Each group is drawn with probability ½ and returns 80 zeros and 20 ones, so
    # a shot weighs ±2 and the groups' means are 1.2 and -1.2 over N = 200 shots.
    # Every scale shares the draw, so the scales covary by the groups' spread,
    # 2 · 100 · 1.2² / (N (N − 1)), out of each one's variance 4 / (N − 1).
    shared = 1.44 / 199
    assert unmitigated == pytest.approx(4 / 199)
    assert variance == pytest.approx(
        float(np.sum(RICHARDSON_WEIGHTS**2)) * (unmitigated - shared)
        + float(np.sum(RICHARDSON_WEIGHTS)) ** 2 * shared
    )


def test_a_custom_extrapolator_warns_and_gives_nan():
    with pytest.warns(
        UserWarning,
        match=exact_match(NUMERICAL_QEM_VARIANCE_WARNING),
    ):
        variance = _run_for_variance(
            [QEMStage(ZNE([1, 3, 5], extrapolator=MaxExtrapolator()))], _Z_META
        )

    assert np.isnan(variance)


def test_a_native_expval_backend_warns_and_gives_nan():
    with pytest.warns(UserWarning, match=exact_match(NO_COUNTS_VARIANCE_WARNING)):
        variance = _run_for_variance([], _Z_META, backend=ExpvalBackendSpy(shots=100))

    assert np.isnan(variance)


class _TextStage(FanoutAndSumStage):
    """A stage that reduces its children to text."""

    def reduce(self, results, env, token, *, key):
        return ["text"]


def test_results_that_are_not_numbers_warn_and_give_nan():
    with pytest.warns(
        UserWarning,
        match=exact_match(
            "Shot-noise variance is unavailable: the results are not numbers that "
            "the pipeline can propagate a variance through."
        ),
    ):
        variance = _run_for_variance([_TextStage("copy", 2)], _Z_META)

    assert np.isnan(variance)


@pytest.mark.usefixtures("suppress_quepp_warnings")
def test_quepp_variance_is_finite_and_its_constant_adds_none():
    quepp = [QEMStage(QuEPP(sampling="exhaustive", truncation_order=1, n_twirls=0))]
    terms = [("Z", 1.0), ("X", 0.5)]
    qc = QuantumCircuit(1)
    qc.ry(0.4, 0)

    variance = _run_for_variance(
        quepp, meta_from_circuit(qc, observable=SparsePauliOp.from_list(terms))
    )
    shifted = _run_for_variance(
        quepp,
        meta_from_circuit(qc, observable=SparsePauliOp.from_list([*terms, ("I", 3.0)])),
    )

    assert np.isfinite(variance) and variance > 0
    assert shifted == pytest.approx(variance)


def test_run_with_default_execute_fn_and_shots_backend_auto_converts_counts(
    dummy_simulator,
):
    """When backend.supports_expval is False, run() auto-converts counts → expvals via _counts_to_expvals."""
    env = PipelineEnv(backend=dummy_simulator)
    pipeline = CircuitPipeline(
        stages=[
            DummySpecStage(meta=two_group_meta()),
            MeasurementStage(),
        ]
    )
    reduced = pipeline.run(initial_spec="x", env=env)
    assert len(reduced) == 1
    key = next(iter(reduced))
    assert key == (("spec", "circ"),)
    value = reduced[key]
    assert isinstance(value, list)
    assert len(value) == 1
    assert isinstance(value[0], (int, float))


@pytest.mark.parametrize(
    "measured_wires, key",
    [((), "100"), ((2,), "0"), ((2, 0), "01"), ((0, 1, 0), "101")],
    ids=["default-wires", "one-wire", "reordered", "repeated"],
)
@pytest.mark.parametrize(
    "stage",
    [
        MeasurementStage(),
        MeasurementStage(result_format_override=ResultFormat.COUNTS),
    ],
    ids=["probs", "counts"],
)
def test_run_keys_sampled_results_by_the_measured_wires(
    make_maestro_simulator, stage, measured_wires, key
):
    """X on qubit 0 of three: bit k of each key is the k-th measured wire,
    whether the run returns probabilities or raw counts."""
    qc = QuantumCircuit(3)
    qc.x(0)
    seed = MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),), measured_wires=measured_wires
    )
    pipeline = CircuitPipeline(stages=[CircuitSpecStage(), stage])

    result = pipeline.run(
        initial_spec=seed, env=PipelineEnv(backend=make_maestro_simulator(shots=10))
    )

    assert list(result[()]) == [key]


class TestWaitForAsyncResult:
    """Tests for _wait_for_async_result: polling and cancellation handling."""

    def test_polling_callback_emits_typed_event(self, mocker):
        backend = mocker.Mock()
        backend.max_retries = 100
        backend.get_job_results.return_value = ExecutionResult(
            results=[], job_id="job_poll"
        )

        def fake_poll(
            execution_result,
            *,
            loop_until_complete,
            verbose,
            progress_callback,
            cancellation_event=None,
            cancel_on_abort=True,
        ):
            progress_callback(3, JobStatus.RUNNING.value)
            return JobStatus.COMPLETED

        backend.poll_job_status.side_effect = fake_poll
        events: list[ProgressEvent] = []
        env = PipelineEnv(backend=backend)
        env._progress = (events.append, "program")

        _wait_for_async_result(backend, ExecutionResult(job_id="job_poll"), env)

        assert events == [
            build_polling_event(
                "program",
                job_id="job_poll",
                status=JobStatus.RUNNING,
                attempt=3,
                limit=100,
            )
        ]
        assert events[0].job_status is JobStatus.RUNNING

    def test_backend_specific_polling_status_is_reported_without_aborting(self, mocker):
        backend = mocker.Mock()
        backend.max_retries = 100
        backend.get_job_results.return_value = ExecutionResult(
            results=[], job_id="job_poll"
        )

        def fake_poll(
            execution_result,
            *,
            loop_until_complete,
            verbose,
            progress_callback,
            cancellation_event=None,
            cancel_on_abort=True,
        ):
            progress_callback(3, "BACKEND_SPECIFIC_WAIT")
            return JobStatus.COMPLETED

        backend.poll_job_status.side_effect = fake_poll
        events: list[ProgressEvent] = []
        env = PipelineEnv(backend=backend)
        env._progress = (events.append, "program")

        _wait_for_async_result(backend, ExecutionResult(job_id="job_poll"), env)

        assert events == [
            ShowEvent(
                "program",
                "Backend status BACKEND_SPECIFIC_WAIT for job job_poll (attempt 3)",
            )
        ]

    def test_default_max_retries_reports_an_unlimited_limit(self, async_backend):
        events: list[ProgressEvent] = []
        env = PipelineEnv(backend=async_backend)
        env._progress = (events.append, "program")

        job = async_backend.submit_circuits({})

        _wait_for_async_result(async_backend, job, env)

        assert events[0].job_status is JobStatus.RUNNING
        assert events[0].max_retries is None

    def test_execution_cancelled_error_propagates(self, mocker):
        """The pipeline boundary preserves a backend's cooperative-cancel error."""
        mock_backend = mocker.Mock()
        backend_error = ExecutionCancelledError("Polling cancelled for job test_job.")
        mock_backend.poll_job_status.side_effect = backend_error
        mock_backend.max_retries = 100

        cancel_event = Event()
        cancel_event.set()
        env = PipelineEnv(backend=mock_backend, cancellation_event=cancel_event)

        execution_result = ExecutionResult(job_id="test_job")

        with pytest.raises(ExecutionCancelledError, match="test_job") as exc:
            _wait_for_async_result(mock_backend, execution_result, env)
        assert exc.value is backend_error

    def test_job_cancelled_error_propagates(self, mocker):
        """The pipeline boundary preserves a scheduler-cancellation error."""
        mock_backend = mocker.Mock()
        backend_error = JobCancelledError("test_job")
        mock_backend.poll_job_status.side_effect = backend_error
        mock_backend.max_retries = 100

        env = PipelineEnv(backend=mock_backend)

        execution_result = ExecutionResult(job_id="test_job")

        with pytest.raises(
            JobCancelledError, match="cancelled by the scheduler"
        ) as exc:
            _wait_for_async_result(mock_backend, execution_result, env)
        assert exc.value is backend_error

    def test_missing_job_id_raises_value_error(self):
        """ExecutionResult without a job_id raises ValueError immediately."""
        env = PipelineEnv(backend=object())
        execution_result = ExecutionResult(results=[{"label": "c", "results": {}}])

        with pytest.raises(ValueError, match="must have a job_id"):
            _wait_for_async_result(object(), execution_result, env)

    def test_failed_status_raises_runtime_error(self, mocker):
        """A typed terminal error from the backend reaches the pipeline caller."""
        mock_backend = mocker.Mock()
        mock_backend.poll_job_status.side_effect = JobFailedError("job_fail")
        mock_backend.max_retries = 100

        env = PipelineEnv(backend=mock_backend)
        execution_result = ExecutionResult(job_id="job_fail")

        with pytest.raises(JobFailedError, match="job_fail"):
            _wait_for_async_result(mock_backend, execution_result, env)

    @pytest.mark.parametrize("status", [JobStatus.RUNNING, JobStatus.FAILED])
    def test_unexpected_returned_status_raises_runtime_error(self, mocker, status):
        """Waiting backends must return only COMPLETED; any other return is invalid."""
        mock_backend = mocker.Mock()
        mock_backend.poll_job_status.return_value = status
        mock_backend.max_retries = 100

        env = PipelineEnv(backend=mock_backend)
        execution_result = ExecutionResult(job_id="job_stuck")

        with pytest.raises(RuntimeError, match=f"returned unexpected status {status}"):
            _wait_for_async_result(mock_backend, execution_result, env)

    def test_completed_returns_job_results(self, mocker):
        """COMPLETED status returns backend.get_job_results()."""
        mock_backend = mocker.Mock()
        mock_backend.poll_job_status.return_value = JobStatus.COMPLETED
        mock_backend.max_retries = 100
        expected = ExecutionResult(results=[{"label": "c0", "results": {"00": 100}}])
        mock_backend.get_job_results.return_value = expected

        env = PipelineEnv(backend=mock_backend)
        execution_result = ExecutionResult(job_id="job_ok")

        result = _wait_for_async_result(mock_backend, execution_result, env)

        assert result is expected
        mock_backend.get_job_results.assert_called_once_with(execution_result)

    @pytest.mark.parametrize("bind_progress", [False, True], ids=["unbound", "bound"])
    def test_polls_to_completion_through_one_reporting_channel(
        self, mocker, bind_progress
    ):
        mock_backend = mocker.Mock()
        mock_backend.poll_job_status.return_value = JobStatus.COMPLETED
        mock_backend.max_retries = 100
        env = PipelineEnv(backend=mock_backend)
        if bind_progress:
            env._progress = ([].append, "program")

        _wait_for_async_result(mock_backend, ExecutionResult(job_id="job"), env)

        kwargs = mock_backend.poll_job_status.call_args.kwargs
        assert kwargs["loop_until_complete"] is True
        assert kwargs["verbose"] is not bind_progress
        assert callable(kwargs["progress_callback"]) is bind_progress

    def test_cancellation_event_is_forwarded_to_backend(self, async_backend):
        """The env's cancellation_event must reach backend.poll_job_status
        so the polling loop can exit promptly when the user signals cancel."""
        event = Event()
        env = PipelineEnv(backend=async_backend, cancellation_event=event)
        job = async_backend.submit_circuits({})

        _wait_for_async_result(async_backend, job, env)

        (poll,) = async_backend.poll_calls
        assert poll["cancellation_event"] is event


class _TimedBackend(FakeBackend):
    """A dispatching FakeBackend whose results report 3.5 s of run time."""

    def __init__(self):
        super().__init__(strict=False)

    def submit_circuits(self, payloads, **kwargs):
        return replace(super().submit_circuits(payloads, **kwargs), run_time=3.5)


@pytest.mark.parametrize(
    "backend_type",
    [_TimedBackend, partial(FakeAsyncBackend, run_time=3.5)],
    ids=["sync", "async"],
)
@pytest.mark.parametrize(
    ("prior_artifacts", "expected"),
    [({}, 3.5), ({"run_time": 1.0}, 4.5)],
    ids=["first", "accumulated"],
)
def test_execute_accumulates_the_reported_run_time(
    backend_type, prior_artifacts, expected
):
    backend = backend_type()
    param_sets = [[0.1, 0.2]]
    trace = run_binding_pipeline(
        _parametric_meta_one_body(), backend=backend, param_sets=param_sets
    )
    env = PipelineEnv(
        backend=backend, param_sets=param_sets, artifacts=dict(prior_artifacts)
    )

    _default_execute_fn(trace, env)

    assert env.artifacts["run_time"] == expected


@pytest.mark.parametrize(
    ("error_type", "cancelled"),
    [
        pytest.param(RuntimeError, ["job-1"], id="non-terminal"),
        pytest.param(JobFailedError, [], id="terminal"),
    ],
)
def test_execute_cancels_the_job_unless_it_already_ended(error_type, cancelled):
    backend = FakeAsyncBackend(poll=raise_after_running(error_type))
    param_sets = [[0.1, 0.2]]
    trace = run_binding_pipeline(
        _parametric_meta_one_body(), backend=backend, param_sets=param_sets
    )
    env = PipelineEnv(backend=backend, param_sets=param_sets)

    with pytest.raises(error_type):
        _default_execute_fn(trace, env)

    assert [job.job_id for job in backend.cancelled_jobs] == cancelled


class TestDefaultExecuteFnCancellation:
    """End-to-end: when the poll loop raises, the backend is told to cancel."""

    def _async_backend(self, mocker, *, raise_on_poll):
        backend = mocker.Mock(spec=AsyncJobBackend)
        backend.supports_expval = False
        backend.resolves_parameters = False
        backend.shots = 100
        backend.max_retries = 1
        backend.submit_circuits.return_value = ExecutionResult(job_id="job_42")
        if raise_on_poll:
            backend.poll_job_status.side_effect = ExecutionCancelledError(
                "Polling cancelled for job job_42."
            )
        return backend

    def test_cancel_during_poll_calls_backend_cancel_once(self, mocker):
        backend = self._async_backend(mocker, raise_on_poll=True)
        env = PipelineEnv(backend=backend)
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=two_group_meta()),
                MeasurementStage(),
            ]
        )
        with pytest.raises(ExecutionCancelledError):
            pipeline.run(initial_spec="x", env=env)

        # The submitted result should be passed back to cancel_job exactly once.
        submitted = backend.submit_circuits.return_value
        backend.cancel_job.assert_called_once_with(submitted)

    def test_keyboard_interrupt_during_poll_also_cancels_backend(self, mocker):
        """Hosts with their own SIGINT handler (Jupyter, debuggers) raise
        plain KeyboardInterrupt mid-poll — the cleanup must still fire."""
        backend = self._async_backend(mocker, raise_on_poll=False)
        backend.poll_job_status.side_effect = KeyboardInterrupt
        env = PipelineEnv(backend=backend)
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=two_group_meta()),
                MeasurementStage(),
            ]
        )
        with pytest.raises(KeyboardInterrupt):
            pipeline.run(initial_spec="x", env=env)

        backend.cancel_job.assert_called_once()


def test_pipeline_execution_funnels_ctrl_c_into_the_cancellation_event():
    def press_ctrl_c_then_block(*poll_args):
        press_ctrl_c()
        block_until_cancelled(*poll_args)

    backend = FakeAsyncBackend(poll=press_ctrl_c_then_block)
    env = PipelineEnv(backend=backend)
    pipeline = CircuitPipeline(
        stages=[DummySpecStage(meta=two_group_meta()), MeasurementStage()]
    )

    with pytest.raises(ExecutionCancelledError):
        pipeline.run(initial_spec="x", env=env)

    assert env.cancellation_event.is_set()
    assert [job.job_id for job in backend.cancelled_jobs] == ["job-1"]


class TestBuildShotGroupsPure:
    """Spec: _build_shot_groups turns per-label shots into backend shot ranges."""

    def test_returns_none_when_no_circuit_has_an_allocation(self):
        assert _build_shot_groups({"a": "qasm", "b": "qasm"}, {}) is None

    @pytest.mark.parametrize(
        "shots, expected",
        [
            pytest.param(
                {"a": 50, "b": 50, "c": 200},
                [[0, 2, 50], [2, 3, 200]],
                id="consecutive-equal-shots-collapse",
            ),
            pytest.param(
                {"a": 100, "b": 200, "c": 300},
                [[0, 1, 100], [1, 2, 200], [2, 3, 300]],
                id="distinct-shots-separate-ranges",
            ),
            pytest.param(
                {"a": 100, "b": 200, "c": 100},
                [[0, 1, 100], [1, 2, 200], [2, 3, 100]],
                id="ranges-follow-circuit-order",
            ),
        ],
    )
    def test_builds_shot_ranges_in_circuit_order(self, shots, expected):
        circuits = dict.fromkeys(shots, "x")
        assert _build_shot_groups(circuits, shots) == expected

    def test_numpy_shot_counts_become_plain_ints(self):
        shot_groups = _build_shot_groups(
            {"a": "x", "b": "x"}, {"a": np.int64(100), "b": np.int64(200)}
        )

        assert shot_groups == [[0, 1, 100], [1, 2, 200]]
        assert all(type(value) is int for group in shot_groups for value in group)

    def test_a_circuit_without_an_allocation_among_allocated_ones_raises(self):
        with pytest.raises(ValueError, match="no per-group shot allocation"):
            _build_shot_groups({"a": "x", "b": "x"}, {"a": 100})


def test_pauli_twirl_without_qem_stage():
    """Spec: PauliTwirlStage works without QEMStage."""
    CircuitPipeline(
        stages=[
            DummySpecStage(meta=two_group_meta()),
            PauliTwirlStage(n_twirls=5),
            MeasurementStage(),
        ]
    )


class _PerfWarningStage(BundleStage):
    """Synthetic stage that emits a ``DiviPerformanceWarning`` during validate.

    Decouples the suppression test from any concrete protocol (e.g. QuEPP) —
    the warning's *trigger* is not the spec under test here; the kwarg's
    silencing behaviour is.
    """

    def __init__(self, category: type[Warning] = DiviPerformanceWarning):
        super().__init__(name=type(self).__name__)
        self._category = category

    def validate(self, before, after):
        warnings.warn("synthetic performance issue", self._category, stacklevel=3)

    def expand(self, batch, env):
        return StageOutput(batch=batch)


def _perf_warning_stages(category: type[Warning] = DiviPerformanceWarning):
    return [
        DummySpecStage(meta=two_group_meta()),
        _PerfWarningStage(category),
        MeasurementStage(),
    ]


def test_perf_warning_stage_warns_without_suppression():
    with pytest.warns(DiviPerformanceWarning, match="synthetic performance issue"):
        CircuitPipeline(stages=_perf_warning_stages())


def test_suppress_performance_warnings_kwarg_silences_warning():
    """``suppress_performance_warnings=True`` silences ``DiviPerformanceWarning``
    emitted by any stage during pipeline construction."""
    assert_builds_without_performance_warning(
        _perf_warning_stages(), suppress_performance_warnings=True
    )


def test_suppress_performance_warnings_keeps_other_warnings():
    with pytest.warns(UserWarning, match="synthetic performance issue"):
        CircuitPipeline(
            stages=_perf_warning_stages(UserWarning),
            suppress_performance_warnings=True,
        )


_THETA = ParameterVector("θ", 3)
_VJP_OBSERVABLES = (
    SparsePauliOp.from_list([("IZ", 1.0), ("II", 0.5)]),
    SparsePauliOp.from_list([("XX", 1.0), ("ZZ", -0.3)]),
)
_VJP_PARAM_SETS = np.array([[0.3, -0.712345678912, 1.1], [-1.2, 0.4, -0.25]])
_COTANGENTS = np.array([[1.0, -0.5], [0.2, 2.0]])


def _vjp_meta(
    parameters: tuple[Parameter, ...] = tuple(_THETA),
    observable: tuple[SparsePauliOp, ...] = _VJP_OBSERVABLES,
) -> MetaCircuit:
    qc = QuantumCircuit(2)
    qc.ry(_THETA[0], 0)
    qc.cx(0, 1)
    qc.rx(_THETA[1], 1)
    qc.rz(_THETA[2], 0)
    qc.h(0)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        parameters=parameters,
        observable=observable,
    )


def _cost_pipeline(measurement: MeasurementStage | None = None) -> CircuitPipeline:
    return CircuitPipeline(
        stages=[
            CircuitSpecStage(),
            PreprocessStage(cost_preprocessor()),
            measurement or MeasurementStage(),
            ParameterBindingStage(),
        ]
    )


def _stack_by_param_set(result) -> np.ndarray:
    return np.array(list(result.group_by_param_set().values()))


_DATA = ParameterVector("x", 2)
_WEIGHTS = ParameterVector("w", 3)
_FEATURES = np.array([[0.2, -0.4], [0.9, 0.5], [-0.7, 0.3], [0.1, 1.2]])
_LABELS = np.array([0.3, -0.5, 0.8, 0.1])
_SEEDS_PER_LOSS = np.array([[2.5], [-1.0]])
_SHIFT_ROUTE_CONFIG = MaestroConfig(simulation_type="MatrixProductState")


def _build_qnn_meta() -> MetaCircuit:
    qc = QuantumCircuit(2)
    qc.ry(_DATA[0], 0)
    qc.ry(_DATA[1], 1)
    qc.rz(_WEIGHTS[0], 0)
    qc.rx(_WEIGHTS[1], 1)
    qc.cx(0, 1)
    qc.ry(_WEIGHTS[2], 0)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        parameters=(*_DATA, *_WEIGHTS),
        observable=SparsePauliOp.from_list([("ZI", 1.0), ("XX", 0.5)]),
    )


def _build_qnn_pipeline(
    *, fit_bias: bool = False, sample_loss="squared_error", reduction="mean"
) -> CircuitPipeline:
    return CircuitPipeline(
        stages=[
            CircuitSpecStage(),
            DataBindingStage(
                data_params=tuple(_DATA),
                loss_reduction=resolve_loss_reduction(reduction),
                sample_loss=resolve_sample_loss(sample_loss),
                fit_bias=fit_bias,
            ),
            MeasurementStage(),
            ParameterBindingStage(),
        ]
    )


def _build_rotation_meta(*, first_angle, second_angle, n_first=1) -> MetaCircuit:
    """``⟨ZZ⟩`` of two qubits rotated about y by the given multiples of two
    parameters, the first applied ``n_first`` times."""
    first, second = Parameter("a"), Parameter("b")
    qc = QuantumCircuit(2)
    for _ in range(n_first):
        qc.ry(first_angle * first, 0)
    qc.ry(second_angle * second, 1)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        parameters=(first, second),
        observable=(SparsePauliOp("ZZ"),),
    )


def _build_incommensurate_meta() -> MetaCircuit:
    """``<Z>`` after rotations by ``a`` and ``sqrt(2) a``, frequencies with no common
    period."""
    angle = Parameter("a")
    qc = QuantumCircuit(1)
    qc.ry(angle, 0)
    qc.rx(np.sqrt(2) * angle, 0)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        parameters=(angle,),
        observable=(SparsePauliOp("Z"),),
    )


class _CopiesStage(BundleStage):
    """Fans every circuit out into ``n`` copies on its own axis."""

    def __init__(self, axis: str, n: int) -> None:
        super().__init__(name=axis)
        self._n = n

    @property
    def consumes_dag_bodies(self) -> bool:
        return False

    def expand(self, batch, env):
        return StageOutput(
            batch={
                (*key, (self.axis_name, idx)): meta
                for key, meta in batch.items()
                for idx in range(self._n)
            }
        )


class _SquaredSumStage(_CopiesStage):
    """Sums the squares of the copies' values: not linear, so it stays dense."""

    def reduce(self, results, env, token, *, key):
        return [sum(value**2 for value in column) for column in zip(*results.values())]


class _AdjointSquaredSumStage(_SquaredSumStage):
    """A dense stage that leaves the circuits for the backend to differentiate."""

    preserves_adjoint = True


class _BoundParametersProtocol(_NoMitigation):
    """A protocol whose circuits are built from bound parameters."""

    requires_bound_params = True


_SEED_WIDTH_MESSAGE = "Got 3 seeds per parameter set for 2 outputs."


def _vjp_env(backend, **env_kw) -> PipelineEnv:
    """An env of ``backend`` at :data:`_VJP_PARAM_SETS`."""
    return PipelineEnv(backend=backend, param_sets=_VJP_PARAM_SETS, **env_kw)


def _evaluate_outputs(pipeline, spec, backend, points, **env_kw) -> np.ndarray:
    """The plain run's outputs at each of ``points``, one row per point."""
    env = PipelineEnv(backend=backend, param_sets=points, **env_kw)
    result = _stack_by_param_set(pipeline.run(spec, env))
    return result.reshape(len(points), -1)


def _compute_central_gradients(
    pipeline, spec, backend, param_sets, seeds, step=1e-4, **env_kw
):
    """Central differences of each set's seeded outputs."""
    evaluate = partial(_evaluate_outputs, pipeline, spec, backend, **env_kw)
    return np.array(
        [
            compute_central_difference_gradient(
                lambda points, seed=seed: evaluate(points) @ seed, point, step
            )
            for point, seed in zip(param_sets, seeds)
        ]
    )


def _compute_central_hessians(
    pipeline, spec, backend, param_sets, seeds, step=1e-4, **env_kw
):
    """Central differences, twice, of each set's seeded outputs."""
    evaluate = partial(_evaluate_outputs, pipeline, spec, backend, **env_kw)
    return np.array(
        [
            compute_central_difference_hessian(
                lambda points, seed=seed: evaluate(points) @ seed, point, step
            )
            for point, seed in zip(param_sets, seeds)
        ]
    )


def _assert_derivatives_match_differences(
    pipeline,
    spec,
    route,
    param_sets,
    seeds,
    *,
    step=1e-4,
    gradient_atol=1e-7,
    hessian_atol=1e-6,
    **env_kw,
):
    """Run both methods, check the gradient went by ``route``, and compare with
    central differences of the seeded output and of the outputs at ``step``, and
    the values with a plain run."""
    backend = route.backend
    param_sets = np.asarray(param_sets)

    def env():
        return PipelineEnv(backend=backend, param_sets=param_sets, **env_kw)

    _, only_gradients = pipeline.run_gradient(spec, env(), seeds)
    if route.name == "adjoint":
        backend.submit_vjp.assert_called_once()
        assert backend.submit_vjp.spy_exception is None
    else:
        backend.submit_circuits.assert_called()
        assert not backend.submit_vjp.call_count or isinstance(
            backend.submit_vjp.spy_exception, VJPUnavailableError
        )
    result, gradients, hessians, jacobians = pipeline.run_hessian(spec, env(), seeds)
    np.testing.assert_allclose(gradients, only_gradients, rtol=0, atol=gradient_atol)
    np.testing.assert_allclose(
        _stack_by_param_set(result),
        _stack_by_param_set(pipeline.run(spec, env())),
        rtol=0,
        atol=1e-9,
    )
    differences = (pipeline, spec, backend)
    np.testing.assert_allclose(
        gradients,
        _compute_central_gradients(*differences, param_sets, seeds, step, **env_kw),
        rtol=0,
        atol=gradient_atol,
    )
    np.testing.assert_allclose(
        hessians,
        _compute_central_hessians(*differences, param_sets, seeds, step, **env_kw),
        rtol=0,
        atol=hessian_atol,
    )
    evaluate = partial(_evaluate_outputs, *differences, **env_kw)
    np.testing.assert_allclose(
        jacobians,
        [
            compute_central_difference_gradient(evaluate, point, step)
            for point in param_sets
        ],
        rtol=0,
        atol=gradient_atol,
    )


class _WrappedBackend:
    """Delegates all it does not override to ``backend``."""

    def __init__(self, backend):
        self._backend = backend

    def __getattr__(self, name):
        return getattr(self._backend, name)


class _DroppingBackend(_WrappedBackend):
    """Answers every circuit submission without its last result."""

    def submit_circuits(self, *args, **kwargs):
        result = self._backend.submit_circuits(*args, **kwargs)
        return replace(result, results=result.results[:-1])


class _SecondPointsOffsetBackend(_WrappedBackend):
    """Adds ``delta`` times ``a`` to every term of the results of the points of a
    Hessian grid of ``stride ** 2`` points that are the ``a``-th shift's second
    move alone, at index ``a * stride``. The offsets differ between shifts, so the
    tangents that the grid's points give change."""

    def __init__(self, backend, read_stride, delta):
        super().__init__(backend)
        self._read_stride = read_stride
        self._delta = delta

    def submit_circuits(self, *args, **kwargs):
        result = self._backend.submit_circuits(*args, **kwargs)
        stride = self._read_stride()

        def read_offset(entry):
            point = int(re.search(r"param_set:(\d+)", entry["label"]).group(1))
            point_in_grid = point % stride**2
            return (
                self._delta * (point_in_grid // stride) * (point_in_grid % stride == 0)
            )

        return replace(
            result,
            results=[
                {
                    **entry,
                    "results": {
                        term: value + read_offset(entry)
                        for term, value in entry["results"].items()
                    },
                }
                for entry in result.results
            ],
        )


_LOOSE = {"gradient_atol": 1e-6, "hessian_atol": 1e-5}


def _build_qnn_case(*, labels=_LABELS, tolerances=None, **pipeline_kwargs):
    """The QNN pipeline's derivative case at :data:`_VJP_PARAM_SETS`."""
    return dict(
        pipeline=_build_qnn_pipeline(**pipeline_kwargs),
        spec=_build_qnn_meta(),
        param_sets=_VJP_PARAM_SETS,
        seeds=_SEEDS_PER_LOSS,
        feature_batch=_FEATURES,
        labels=labels,
        **(tolerances or {}),
    )


def _build_vjp_case(pipeline, **kwargs):
    """``pipeline``'s derivative case on :func:`_vjp_meta` at
    :data:`_VJP_PARAM_SETS`."""
    return dict(
        pipeline=pipeline,
        spec=_vjp_meta(),
        param_sets=_VJP_PARAM_SETS,
        seeds=_COTANGENTS,
        **kwargs,
    )


def _build_rotation_case(**angles):
    """The cost pipeline's derivative case on :func:`_build_rotation_meta`."""
    return dict(
        pipeline=_cost_pipeline(),
        spec=_build_rotation_meta(**angles),
        param_sets=np.array([[0.4, -0.9], [1.1, 0.3]]),
        seeds=np.array([[1.0], [-2.0]]),
    )


_ON_EACH_ROUTE = [
    pytest.param(lambda: _build_vjp_case(_cost_pipeline()), id="measured"),
    pytest.param(lambda: _build_qnn_case(), id="squared-error"),
    pytest.param(lambda: _build_qnn_case(fit_bias=True), id="fit-bias"),
    pytest.param(lambda: _build_qnn_case(labels=None), id="unsupervised-mean"),
    pytest.param(
        lambda: _build_qnn_case(
            tolerances=_LOOSE,
            sample_loss=lambda prediction, label: (prediction - label) ** 4,
        ),
        id="custom-sample-loss",
    ),
    pytest.param(
        lambda: _build_qnn_case(
            tolerances=_LOOSE,
            sample_loss=lambda prediction, label: float(
                np.log(np.cosh(prediction - label))
            ),
        ),
        id="log-cosh-sample-loss",
    ),
    pytest.param(
        lambda: _build_qnn_case(
            labels=None,
            tolerances=_LOOSE,
            reduction=lambda x: float(np.mean(x**2) + np.mean(x)),
        ),
        id="custom-reduction",
    ),
    pytest.param(
        lambda: dict(
            pipeline=CircuitPipeline(
                stages=[
                    CircuitSpecStage(),
                    DataBindingStage(
                        data_params=tuple(_DATA),
                        loss_reduction=resolve_loss_reduction(lambda x: np.sum(x**2)),
                    ),
                    MeasurementStage(),
                    ParameterBindingStage(),
                ]
            ),
            spec=replace(_build_qnn_meta(), observable=_VJP_OBSERVABLES),
            param_sets=_VJP_PARAM_SETS,
            seeds=_COTANGENTS,
            feature_batch=_FEATURES,
            **_LOOSE,
        ),
        id="custom-reduction-of-several-observables",
    ),
    pytest.param(
        lambda: _build_qnn_case(
            labels=None,
            tolerances=_LOOSE,
            reduction=lambda x: float(np.mean(x)) ** -1,
        ),
        id="reduction-singular-at-zero",
        marks=pytest.mark.filterwarnings("error::RuntimeWarning"),
    ),
    pytest.param(
        lambda: _build_rotation_case(first_angle=0.5, second_angle=1.0),
        id="half-angle-and-full",
    ),
    pytest.param(
        lambda: _build_rotation_case(first_angle=1.0, second_angle=0.5, n_first=2),
        id="twice-applied-and-half-angle",
    ),
    pytest.param(
        lambda: _build_vjp_case(
            CircuitPipeline(
                stages=[
                    CircuitSpecStage(),
                    _AdjointSquaredSumStage("only", 1),
                    MeasurementStage(),
                    ParameterBindingStage(),
                ]
            ),
            **_LOOSE,
        ),
        id="custom-stage-that-keeps-the-circuits",
    ),
]

_BY_THE_SHIFT_RULE = [
    pytest.param(
        lambda: dict(
            pipeline=build_zne_pipeline(extrapolator),
            spec=_vjp_meta(observable=_VJP_OBSERVABLES[:1]),
            param_sets=_VJP_PARAM_SETS,
            seeds=_COTANGENTS[:, :1],
            maestro_config=build_dephasing_config(2),
        ),
        id=f"zne-{name}",
    )
    for name, extrapolator in (
        ("linear", LinearExtrapolator()),
        ("richardson", RichardsonExtrapolator()),
    )
] + [
    pytest.param(
        lambda: _build_vjp_case(
            CircuitPipeline(
                stages=[
                    CircuitSpecStage(),
                    PauliTwirlStage(n_twirls=3, seed=7),
                    MeasurementStage(grouping_strategy="qwc"),
                    ParameterBindingStage(),
                ]
            )
        ),
        id="twirl",
    ),
    pytest.param(
        lambda: _build_vjp_case(
            CircuitPipeline(
                stages=[
                    CircuitSpecStage(),
                    _SquaredSumStage("first", 2),
                    _SquaredSumStage("second", 2),
                    MeasurementStage(),
                    ParameterBindingStage(),
                ]
            ),
            **_LOOSE,
        ),
        id="custom-stages",
    ),
    pytest.param(
        lambda: _build_vjp_case(
            CircuitPipeline(
                stages=[
                    CircuitSpecStage(),
                    PreprocessStage(cost_preprocessor()),
                    ParameterBindingStage(),
                    MeasurementStage(),
                ]
            )
        ),
        id="binding-before-the-last-stage",
    ),
]


class TestCircuitPipelineRunGradient:
    @pytest.mark.parametrize("build_case", _ON_EACH_ROUTE)
    def test_derivatives_match_central_differences_on_each_route(
        self, route_backend, build_case
    ):
        _assert_derivatives_match_differences(route=route_backend, **build_case())

    @pytest.mark.parametrize("build_case", _BY_THE_SHIFT_RULE)
    def test_derivatives_no_adjoint_job_can_give_take_the_shift_rule(
        self, mocker, make_maestro_simulator, build_case
    ):
        case = build_case()
        route = spy_route(
            mocker,
            make_maestro_simulator(
                maestro_config=case.pop("maestro_config", MaestroConfig())
            ),
            "shift",
        )

        _assert_derivatives_match_differences(route=route, **case)

        route.backend.submit_vjp.assert_not_called()

    @pytest.mark.parametrize("method", ["run_gradient", "run_hessian"])
    def test_an_affine_chain_is_differentiated_by_one_adjoint_job_and_no_forward_run(
        self, default_test_simulator, mocker, method
    ):
        """The gradient's adjoint job runs the parameter sets; the Hessian's, the
        shifted points, whose values are the run's values."""
        vjp_jobs = mocker.spy(default_test_simulator, "submit_vjp")
        forward_jobs = mocker.spy(default_test_simulator, "submit_circuits")
        rules = mocker.spy(pipeline_core, "build_shift_rule")
        env = _vjp_env(default_test_simulator)

        result, gradients, *_ = getattr(_cost_pipeline(), method)(
            _vjp_meta(), env, _COTANGENTS
        )

        vjp_jobs.assert_called_once()
        forward_jobs.assert_not_called()
        points_per_set = 1 if method == "run_gradient" else 1 + len(rules.spy_return[0])
        assert env.artifacts["circuit_count"] == len(_VJP_PARAM_SETS) * points_per_set
        assert env.artifacts["backend_jobs"] == 1
        assert env.artifacts["device_shots"] == 0
        np.testing.assert_allclose(
            _stack_by_param_set(result),
            _stack_by_param_set(
                _cost_pipeline().run(_vjp_meta(), _vjp_env(default_test_simulator))
            ),
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            gradients,
            _compute_central_gradients(
                _cost_pipeline(),
                _vjp_meta(),
                default_test_simulator,
                _VJP_PARAM_SETS,
                _COTANGENTS,
            ),
            rtol=0,
            atol=1e-7,
        )

    @pytest.mark.parametrize("method", ["run_gradient", "run_hessian"])
    def test_a_chain_that_is_not_affine_runs_forward_before_the_adjoint_job(
        self, default_test_simulator, mocker, method
    ):
        """The forward run and the adjoint job each take the parameter sets for the
        gradient, and the shifted points for the Hessian."""
        order = mocker.Mock()
        order.attach_mock(mocker.spy(default_test_simulator, "submit_circuits"), "run")
        order.attach_mock(mocker.spy(default_test_simulator, "submit_vjp"), "adjoint")
        rules = mocker.spy(pipeline_core, "build_shift_rule")
        env = _vjp_env(default_test_simulator, feature_batch=_FEATURES, labels=_LABELS)

        getattr(_build_qnn_pipeline(), method)(_build_qnn_meta(), env, _SEEDS_PER_LOSS)

        assert [name for name, _, _ in order.mock_calls] == ["run", "adjoint"]
        points_per_set = 1 if method == "run_gradient" else 1 + len(rules.spy_return[0])
        points_per_job = len(_VJP_PARAM_SETS) * len(_FEATURES) * points_per_set
        assert env.artifacts["circuit_count"] == 2 * points_per_job
        assert env.artifacts["backend_jobs"] == 2

    def test_a_chain_that_follows_the_values_runs_forward_before_the_adjoint_job(
        self, default_test_simulator, mocker
    ):
        order = mocker.Mock()
        order.attach_mock(mocker.spy(default_test_simulator, "submit_circuits"), "run")
        order.attach_mock(mocker.spy(default_test_simulator, "submit_vjp"), "adjoint")
        seen = []

        def seeds_of(result):
            seen.append(result)
            return _COTANGENTS

        _, gradients = _cost_pipeline().run_gradient(
            _vjp_meta(), _vjp_env(default_test_simulator), seeds_of
        )

        assert [name for name, _, _ in order.mock_calls] == ["run", "adjoint"]
        assert list(seen[0]) == [(("param_set", 0),), (("param_set", 1),)]
        _, expected = _cost_pipeline().run_gradient(
            _vjp_meta(),
            _vjp_env(default_test_simulator),
            _COTANGENTS,
        )
        np.testing.assert_allclose(gradients, expected, rtol=0, atol=1e-12)

    @pytest.mark.parametrize("affine", [True, False], ids=["affine", "non-affine"])
    @pytest.mark.parametrize("method", ["run_gradient", "run_hessian"])
    def test_a_refused_adjoint_job_falls_back_to_the_shift_rule_and_sums_the_submissions(
        self, default_test_simulator, mocker, affine, method
    ):
        """A chain that is not affine has run forward before the refusal: at the
        parameter sets for the gradient, at the shifted points for the Hessian."""
        mocker.patch.object(
            default_test_simulator,
            "submit_vjp",
            side_effect=VJPUnavailableError("refused"),
        )
        forward_jobs = mocker.spy(default_test_simulator, "submit_circuits")
        if affine:
            pipeline, spec, env_kw = _cost_pipeline(), _vjp_meta(), {}
            seeds, circuits_per_point = _COTANGENTS, len(_VJP_PARAM_SETS)
        else:
            pipeline, spec = _build_qnn_pipeline(), _build_qnn_meta()
            env_kw = {"feature_batch": _FEATURES, "labels": _LABELS}
            seeds = _SEEDS_PER_LOSS
            circuits_per_point = len(_VJP_PARAM_SETS) * len(_FEATURES)
        rules = mocker.spy(pipeline_core, "build_shift_rule")
        env = _vjp_env(default_test_simulator, **env_kw)

        outputs = getattr(pipeline, method)(spec, env, seeds)

        stride = 1 + len(rules.spy_return[0])
        forward, grid = (1, stride) if method == "run_gradient" else (stride, stride**2)
        submitted = [grid] if affine else [forward, grid]
        assert forward_jobs.call_count == len(submitted)
        assert env.artifacts["circuit_count"] == circuits_per_point * sum(submitted)
        assert env.artifacts["backend_jobs"] == len(submitted)
        differences = (pipeline, spec, default_test_simulator, _VJP_PARAM_SETS, seeds)
        if method == "run_gradient":
            actual = outputs[1]
            expected = _compute_central_gradients(*differences, **env_kw)
            atol = 1e-7
        else:
            actual = outputs[2]
            expected = _compute_central_hessians(*differences, **env_kw)
            atol = 1e-6
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)

    def test_the_adjoint_job_carries_bound_precision_and_term_cotangents(self):
        backend = RecordingVJPBackend()

        _result, gradients = _cost_pipeline().run_gradient(
            _vjp_meta(), _vjp_env(backend), _COTANGENTS
        )

        ((payloads, ham_ops, cotangents),) = backend.calls
        (payload,) = payloads
        assert payload.parameters == tuple(_THETA)
        assert [values for _label, values in payload.parameter_sets] == [
            (0.3, -0.71234568, 1.1),
            (-1.2, 0.4, -0.25),
        ]
        terms = ham_ops.split(";")
        for (label, _values), (c0, c1) in zip(payload.parameter_sets, _COTANGENTS):
            assert dict(zip(terms, cotangents[label])) == pytest.approx(
                {"ZI": c0, "XX": c1, "ZZ": -0.3 * c1}
            )
        np.testing.assert_array_equal(gradients, [np.zeros(3), np.ones(3)])

    def test_a_parameter_the_circuit_does_not_reference_has_zero_derivative(self):
        backend = RecordingVJPBackend()
        unreferenced = Parameter("unreferenced")

        _result, gradients = _cost_pipeline().run_gradient(
            _vjp_meta((_THETA[0], unreferenced, _THETA[1], _THETA[2])),
            PipelineEnv(
                backend=backend, param_sets=np.insert(_VJP_PARAM_SETS, 1, 9.0, axis=1)
            ),
            _COTANGENTS,
        )

        ((payloads, _ham_ops, _cotangents),) = backend.calls
        (payload,) = payloads
        assert payload.parameters == tuple(_THETA)
        assert [values for _label, values in payload.parameter_sets] == [
            (0.3, -0.71234568, 1.1),
            (-1.2, 0.4, -0.25),
        ]
        np.testing.assert_array_equal(gradients[0], np.zeros(4))
        np.testing.assert_array_equal(gradients[1], [1.0, 0.0, 1.0, 1.0])

    def test_identity_only_observables_give_their_constants_and_zero_derivatives(
        self,
    ):
        backend = RecordingVJPBackend()
        observable = (SparsePauliOp("II", 2.0), SparsePauliOp("II", -0.5))

        result, gradients = _cost_pipeline().run_gradient(
            _vjp_meta(observable=observable),
            _vjp_env(backend),
            _COTANGENTS,
        )

        assert backend.calls == []
        np.testing.assert_array_equal(_stack_by_param_set(result), [[2.0, -0.5]] * 2)
        np.testing.assert_array_equal(gradients, np.zeros((2, 3)))

    def test_a_constant_node_beside_a_measured_one_leaves_the_gradient_unchanged(self):
        constants = (SparsePauliOp("II", 2.0), SparsePauliOp("II", -0.5))
        reference_backend, backend = RecordingVJPBackend(), RecordingVJPBackend()
        reference, expected = _cost_pipeline().run_gradient(
            _vjp_meta(), _vjp_env(reference_backend), _COTANGENTS
        )

        values, gradients = _cost_pipeline().run_gradient(
            {"constant": _vjp_meta(observable=constants), "measured": _vjp_meta()},
            _vjp_env(backend),
            np.tile(_COTANGENTS, (1, 2)),
        )

        ((payloads, _ham_ops, _cotangents),) = backend.calls
        assert len(payloads) == 1
        np.testing.assert_array_equal(gradients, expected)
        for idx in range(len(_VJP_PARAM_SETS)):
            key = (("param_set", idx),)
            assert values[key] == [[2.0, -0.5], reference[key]]

    def test_two_circuits_per_parameter_set_take_the_shift_route(
        self, default_test_simulator, mocker
    ):
        vjp_jobs = mocker.spy(default_test_simulator, "submit_vjp")
        spec = {"first": _vjp_meta(), "second": _vjp_meta()}

        _, gradients = _cost_pipeline().run_gradient(
            spec,
            _vjp_env(default_test_simulator),
            np.tile(_COTANGENTS, (1, 2)),
        )

        vjp_jobs.assert_not_called()
        _, single = _cost_pipeline().run_gradient(
            _vjp_meta(), _vjp_env(default_test_simulator), _COTANGENTS
        )
        np.testing.assert_allclose(gradients, 2 * single, rtol=0, atol=1e-9)

    def test_the_shift_route_is_one_submission_of_every_point(
        self, make_maestro_simulator, mocker
    ):
        backend = make_maestro_simulator(maestro_config=_SHIFT_ROUTE_CONFIG)
        gradient_env, hessian_env = _vjp_env(backend), _vjp_env(backend)
        rules = mocker.spy(pipeline_core, "build_shift_rule")

        _cost_pipeline().run_gradient(_vjp_meta(), gradient_env, _COTANGENTS)
        _cost_pipeline().run_hessian(_vjp_meta(), hessian_env, _COTANGENTS)

        stride = 1 + len(rules.spy_return[0])
        assert gradient_env.artifacts["circuit_count"] == len(_VJP_PARAM_SETS) * stride
        assert hessian_env.artifacts["circuit_count"] == len(_VJP_PARAM_SETS) * (
            stride**2
        )
        assert hessian_env.artifacts["backend_jobs"] == 1

    def test_the_sampled_shift_route_gradient_agrees_within_sampling_noise(
        self, default_test_simulator, make_maestro_simulator
    ):
        """The mean of eight seeded sampled gradients lies within four standard
        errors of the exact gradient in every component."""
        _, expected = _cost_pipeline().run_gradient(
            _vjp_meta(), _vjp_env(default_test_simulator), _COTANGENTS
        )

        sampled = np.array(
            [
                _cost_pipeline().run_gradient(
                    _vjp_meta(),
                    _vjp_env(
                        make_maestro_simulator(
                            shots=20_000,
                            force_sampling=True,
                            maestro_config=MaestroConfig(seed=seed),
                        )
                    ),
                    _COTANGENTS,
                )[1]
                for seed in range(8)
            ]
        )

        standard_error = sampled.std(axis=0, ddof=1) / np.sqrt(len(sampled))
        assert (np.abs(sampled.mean(axis=0) - expected) <= 4 * standard_error).all()

    def test_circuits_of_unknown_frequencies_are_refused_before_any_submission(
        self, make_maestro_simulator, mocker
    ):
        backend = make_maestro_simulator(maestro_config=_SHIFT_ROUTE_CONFIG)
        submissions = mocker.spy(backend, "submit_circuits")

        with pytest.raises(
            ContractViolation, match=exact_match(build_unknown_frequencies_message([0]))
        ):
            _cost_pipeline().run_gradient(
                _build_incommensurate_meta(),
                PipelineEnv(backend=backend, param_sets=[[0.3]]),
                np.ones((1, 1)),
            )

        submissions.assert_not_called()

    def test_declared_frequencies_apply_while_the_stages_keep_the_derived_ones(
        self, make_maestro_simulator
    ):
        """The rule follows the declared ``(omega, order)``: ``2 * order`` shifts."""
        env = PipelineEnv(
            backend=make_maestro_simulator(maestro_config=_SHIFT_ROUTE_CONFIG),
            param_sets=[[0.3]],
        )

        _cost_pipeline().run_gradient(
            _build_incommensurate_meta(), env, np.ones((1, 1)), ((1.0, 3),)
        )

        assert env.artifacts["circuit_count"] == 1 + 2 * 3

    def test_declared_frequencies_apply_to_the_weights_left_after_data_binding(
        self, make_maestro_simulator
    ):
        """``<Z>`` after ``rx(x * w)``: the shared template keeps ``x * w``, so only
        the declared rule knows ``w``'s frequency; at ``x = 1`` the mean loss is
        ``cos(w)``."""
        data, weight = Parameter("x"), Parameter("w")
        qc = QuantumCircuit(1)
        qc.rx(data * weight, 0)
        meta = MetaCircuit(
            circuit_bodies=(((), circuit_to_dag(qc)),),
            parameters=(data, weight),
            observable=(SparsePauliOp("Z"),),
        )
        pipeline = CircuitPipeline(
            stages=[
                CircuitSpecStage(),
                DataBindingStage(
                    data_params=(data,),
                    loss_reduction=resolve_loss_reduction("mean"),
                ),
                MeasurementStage(),
                ParameterBindingStage(),
            ]
        )
        env = PipelineEnv(
            backend=make_maestro_simulator(maestro_config=_SHIFT_ROUTE_CONFIG),
            param_sets=[[0.3]],
            feature_batch=np.ones((2, 1)),
        )

        _, gradients = pipeline.run_gradient(meta, env, np.ones((1, 1)), ((1.0, 1),))

        assert env.artifacts["circuit_count"] == 2 * (1 + 2)
        np.testing.assert_allclose(gradients, [[-np.sin(0.3)]], atol=1e-9)

    def test_circuits_that_disagree_on_their_parameters_are_refused(
        self, make_maestro_simulator
    ):
        meta = _vjp_meta()
        reordered = replace(meta, parameters=meta.parameters[::-1])

        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "The circuits submitted for differentiation do not share their "
                "parameters."
            ),
        ):
            _cost_pipeline().run_gradient(
                {"declared": meta, "reordered": reordered},
                _vjp_env(make_maestro_simulator(maestro_config=_SHIFT_ROUTE_CONFIG)),
                np.ones((2, 4)),
            )

    @pytest.mark.parametrize(
        "stages, env_kwargs, message",
        [
            pytest.param(
                [
                    CircuitSpecStage(),
                    QEMStage(_BoundParametersProtocol()),
                    MeasurementStage(),
                    ParameterBindingStage(),
                ],
                {},
                "_BoundParametersProtocol needs bound parameters, so its circuits "
                "change with the parameters and it cannot be differentiated.",
                id="protocol-that-needs-bound-parameters",
            ),
            pytest.param(
                [
                    TrotterSpecStage(
                        trotterization_strategy=QDrift(sampling_budget=2, seed=42),
                        meta_circuit_factory=lambda result, ham_id: _vjp_meta(),
                    ),
                    MeasurementStage(),
                    ParameterBindingStage(),
                ],
                {},
                "Pipeline derivatives cannot follow a sampling Trotterization: its "
                "sampled Hamiltonians differ from run to run.",
                id="sampling-trotterization",
            ),
            pytest.param(
                [CircuitSpecStage(), MeasurementStage(), ParameterBindingStage()],
                {"estimator_samples": (8, 8)},
                "Pipeline derivatives cannot follow estimator_samples: every "
                "shifted point would draw its own operator samples.",
                id="estimator-samples",
            ),
            pytest.param(
                [
                    CircuitSpecStage(),
                    MeasurementStage(result_format_override=ResultFormat.COUNTS),
                    ParameterBindingStage(),
                ],
                {},
                "Pipeline derivatives cannot follow a histogram readout: use an "
                "expectation-value measurement.",
                id="histogram-readout",
            ),
            pytest.param(
                [CircuitSpecStage(), MeasurementStage()],
                {},
                "Pipeline derivatives need each result to carry its parameter set; "
                "add a ParameterBindingStage.",
                id="no-parameter-binding",
            ),
            pytest.param(
                [
                    CircuitSpecStage(),
                    ParameterBindingStage(),
                    QEMStage(ZNE(scale_factors=[1, 3])),
                    MeasurementStage(),
                ],
                {},
                "Pipeline derivatives need ParameterBindingStage after QEMStage: the "
                "parameter-shift rule follows the circuits binding receives, which "
                "mitigation after it would still rewrite.",
                id="mitigation-after-binding",
            ),
        ],
    )
    @pytest.mark.parametrize("method", ["run_gradient", "run_hessian"])
    @pytest.mark.filterwarnings("ignore:QuEPP:UserWarning")
    @pytest.mark.filterwarnings(
        "ignore:ParameterBindingStage is placed before QEMStage"
    )
    def test_what_has_no_derivative_is_refused_before_any_submission(
        self, default_test_simulator, mocker, stages, env_kwargs, message, method
    ):
        submissions = mocker.spy(default_test_simulator, "submit_circuits")
        vjp_jobs = mocker.spy(default_test_simulator, "submit_vjp")
        pipeline = CircuitPipeline(stages=stages)

        with pytest.raises(ContractViolation, match=exact_match(message)):
            getattr(pipeline, method)(
                _vjp_meta(),
                _vjp_env(default_test_simulator, **env_kwargs),
                _COTANGENTS,
            )

        submissions.assert_not_called()
        vjp_jobs.assert_not_called()

    @pytest.mark.parametrize(
        "protocol, method, message",
        [
            pytest.param(
                QuEPP(sampling="exhaustive", n_twirls=0),
                "run_gradient",
                "QuEPP(sampling='exhaustive') binds the parameters before mitigating, "
                "so its paths change with them and it cannot be differentiated; use "
                "QuEPP(sampling='auto') on a parameterised circuit.",
                id="exhaustive-gradient",
            ),
            pytest.param(
                QuEPP(n_twirls=0),
                "run_hessian",
                "QuEPP has no Hessian: its context's second derivatives in the "
                "parameters are not propagated.",
                id="hessian",
            ),
        ],
    )
    @pytest.mark.filterwarnings("ignore:QuEPP:UserWarning")
    def test_quepp_derivatives_it_cannot_give_are_refused_before_any_submission(
        self, default_test_simulator, mocker, protocol, method, message
    ):
        submissions = mocker.spy(default_test_simulator, "submit_circuits")
        pipeline = CircuitPipeline(
            stages=[
                CircuitSpecStage(),
                QEMStage(protocol),
                MeasurementStage(),
                ParameterBindingStage(),
            ],
            suppress_performance_warnings=True,
        )

        with pytest.raises(ContractViolation, match=exact_match(message)):
            getattr(pipeline, method)(
                _vjp_meta(), _vjp_env(default_test_simulator), _COTANGENTS
            )

        submissions.assert_not_called()

    @pytest.mark.parametrize("n_twirls", [0, 2], ids=["plain", "twirled"])
    @pytest.mark.usefixtures("suppress_quepp_warnings")
    def test_quepp_gradient_carries_its_path_weights_dependence(
        self, make_maestro_simulator, mocker, n_twirls
    ):
        angles = ParameterVector("t", 3)
        qc = QuantumCircuit(2)
        qc.ry(angles[0], 0)
        qc.rz(angles[1], 1)
        qc.cx(0, 1)
        qc.rx(angles[2], 0)
        meta = MetaCircuit(
            circuit_bodies=(((), circuit_to_dag(qc)),),
            parameters=tuple(angles),
            observable=SparsePauliOp.from_list(
                [("ZZ", 0.9), ("XI", 0.4), ("IZ", -0.3)]
            ),
        )
        # Noise that damps each Pauli differently, so QuEPP's paths do not all
        # share one rescaling and its path weights' term is not zero.
        noise = maestro.NoiseModel()
        noise.set_dephasing(0, 0.1)
        noise.set_bit_flip(1, 0.06)
        backend = make_maestro_simulator(
            maestro_config=MaestroConfig(
                noise_model=noise, simulation_type="DensityMatrix"
            )
        )
        twirl = [PauliTwirlStage(n_twirls=n_twirls, seed=1)] if n_twirls else []
        pipeline = CircuitPipeline(
            stages=[
                CircuitSpecStage(),
                QEMStage(QuEPP(truncation_order=2, n_twirls=0)),
                *twirl,
                MeasurementStage(),
                ParameterBindingStage(),
            ]
        )
        params = np.array([[0.4, 0.7, -0.3], [-0.2, 0.5, 1.1]])

        def evaluate(points):
            env = PipelineEnv(backend=backend, param_sets=np.atleast_2d(points))
            return [value[0] for value in pipeline.run(meta, env).values()]

        forward = PipelineEnv(backend=backend, param_sets=params)
        pipeline.run(meta, forward)
        weight_term = mocker.spy(CompiledChain, "compute_parameter_gradient")
        env = PipelineEnv(backend=backend, param_sets=params)
        _, gradients = pipeline.run_gradient(meta, env, np.ones((2, 1)))

        for point, gradient in zip(params, gradients):
            expected = compute_central_difference_gradient(
                lambda points: [evaluate(p)[0] for p in points], point, 1e-5
            )
            np.testing.assert_allclose(gradient, expected, atol=1e-7)
        assert np.abs(np.stack(list(weight_term.spy_return.values()))).max() > 1e-3
        # The two-term rule moves each set to 7 points; only the target circuit
        # (one per twirl) changes with them, while the Clifford path circuits,
        # the same for every set, run once.
        targets = max(n_twirls, 1)
        paths = forward.artifacts["circuit_count"] // len(params) - targets
        assert env.artifacts["circuit_count"] == len(params) * 7 * targets + paths

    @pytest.mark.parametrize("method", ["run_gradient", "run_hessian"])
    @pytest.mark.parametrize(
        ("seeds", "message"),
        [
            pytest.param(np.ones((2, 3)), _SEED_WIDTH_MESSAGE, id="outputs"),
            pytest.param(
                np.ones((3, 2)), "Got 3 seed rows for 2 parameter sets.", id="sets"
            ),
        ],
    )
    @pytest.mark.parametrize("route_name", ["adjoint", "shift"])
    def test_seeds_that_do_not_match_the_outputs_are_refused_before_any_submission(
        self, mocker, make_maestro_simulator, method, seeds, message, route_name
    ):
        route = build_route(mocker, make_maestro_simulator, route_name)

        with pytest.raises(ValueError, match=exact_match(message)):
            getattr(_cost_pipeline(), method)(
                _vjp_meta(), _vjp_env(route.backend), seeds
            )

        route.backend.submit_circuits.assert_not_called()
        route.backend.submit_vjp.assert_not_called()

    def test_seeds_that_do_not_match_a_dense_stages_outputs_are_refused_after_the_run(
        self, default_test_simulator
    ):
        pipeline = CircuitPipeline(
            stages=[
                CircuitSpecStage(),
                _SquaredSumStage("only", 1),
                MeasurementStage(),
                ParameterBindingStage(),
            ]
        )

        with pytest.raises(ValueError, match=exact_match(_SEED_WIDTH_MESSAGE)):
            pipeline.run_gradient(
                _vjp_meta(),
                _vjp_env(default_test_simulator),
                np.ones((2, 3)),
            )

    @pytest.mark.parametrize("method", ["run_gradient", "run_hessian"])
    def test_a_backend_that_drops_a_shifted_result_is_refused(
        self, mocker, make_maestro_simulator, method
    ):
        backend = _DroppingBackend(
            build_route(mocker, make_maestro_simulator, "shift").backend
        )

        with pytest.raises(
            ContractViolation, match=exact_match(DROPPED_RESULT_MESSAGE)
        ):
            getattr(_cost_pipeline(), method)(
                _vjp_meta(), _vjp_env(backend), _COTANGENTS
            )

    def test_a_random_shot_allocation_is_drawn_once_for_every_shifted_point_of_a_set(
        self, mocker, make_maestro_simulator
    ):
        backend = make_maestro_simulator(
            shots=50, force_sampling=True, maestro_config=_SHIFT_ROUTE_CONFIG
        )
        submissions = mocker.spy(backend, "submit_circuits")
        rules = mocker.spy(pipeline_core, "build_shift_rule")

        result, gradients = _build_angle_pipeline(
            MeasurementStage(shot_distribution="weighted_random")
        ).run_gradient(
            _build_angle_meta(
                SparsePauliOp.from_list([("Z", 1.0), ("X", 0.7), ("Y", 0.4)])
            ),
            PipelineEnv(
                backend=backend,
                param_sets=np.array([[0.4], [0.9]]),
                rng=np.random.default_rng(3),
            ),
            np.ones((2, 1)),
        )

        submissions.assert_called_once()
        assert np.all(np.isfinite(gradients))
        assert np.all(np.isfinite(_stack_by_param_set(result)))
        (payloads,), kwargs = submissions.call_args
        labels = list(flatten_bound_payloads(payloads))
        n_points = len(rules.spy_return[0]) + 1
        shots_by_set_and_group = {}
        for start, end, shots in kwargs["shot_groups"]:
            for label in labels[start:end]:
                point = int(re.search(r"param_set:(\d+)", label).group(1))
                group = int(re.search(r"obs_group:(\d+)", label).group(1))
                shots_by_set_and_group.setdefault(
                    (point // n_points, group), set()
                ).add(shots)
        assert shots_by_set_and_group
        assert all(len(shots) == 1 for shots in shots_by_set_and_group.values())

    @pytest.mark.parametrize(
        ("labels", "curves"),
        [
            pytest.param(_LABELS, True, id="squared-error"),
            pytest.param(None, False, id="unsupervised-mean"),
        ],
    )
    def test_the_hessian_reads_both_independent_tangent_estimates_of_its_grid(
        self, default_test_simulator, mocker, labels, curves
    ):
        """A result moved by each shift alone is read twice, as the first and as
        the second point; perturbing the second readings alone moves a Hessian that
        curves in its outputs, and leaves a linear one where it was."""
        env_kw = {"feature_batch": _FEATURES, "labels": labels}
        exact = _build_qnn_pipeline().run_hessian(
            _build_qnn_meta(),
            _vjp_env(default_test_simulator, **env_kw),
            _SEEDS_PER_LOSS,
        )[2]
        rules = mocker.spy(pipeline_core, "build_shift_rule")

        perturbed = _build_qnn_pipeline().run_hessian(
            _build_qnn_meta(),
            _vjp_env(
                _SecondPointsOffsetBackend(
                    default_test_simulator, lambda: len(rules.spy_return[0]) + 1, 0.05
                ),
                **env_kw,
            ),
            _SEEDS_PER_LOSS,
        )[2]

        assert bool(np.allclose(perturbed, exact, rtol=0, atol=1e-9)) is (not curves)

    def test_a_sampled_squared_error_hessian_agrees_with_the_exact_one_within_noise(
        self, default_test_simulator, make_maestro_simulator
    ):
        """The mean of seeded sampled Hessians lies within four standard errors of
        the exact one: the product of a noisy tangent with itself would sit above
        it by the tangent's variance."""
        env_kw = {"feature_batch": _FEATURES, "labels": _LABELS}
        pipeline, spec = _build_qnn_pipeline(), _build_qnn_meta()
        exact = pipeline.run_hessian(
            spec,
            _vjp_env(default_test_simulator, **env_kw),
            _SEEDS_PER_LOSS,
        )[2]

        sampled = np.array(
            [
                pipeline.run_hessian(
                    spec,
                    _vjp_env(
                        make_maestro_simulator(
                            shots=400,
                            force_sampling=True,
                            maestro_config=MaestroConfig(seed=seed),
                        ),
                        **env_kw,
                    ),
                    _SEEDS_PER_LOSS,
                )[2]
                for seed in range(24)
            ]
        )

        standard_error = sampled.std(axis=0, ddof=1) / np.sqrt(len(sampled))
        assert (np.abs(sampled.mean(axis=0) - exact) <= 4 * standard_error).all()


_STEP_OBSERVABLES = (
    SparsePauliOp.from_list([("ZI", 1.0), ("II", 0.25)]),
    SparsePauliOp.from_list([("XX", 0.5), ("IZ", -1.0)]),
)
_NO_PARAMETERS = np.empty((1, 0))


def _build_step_body(repetitions: int, *, initial: bool) -> QuantumCircuit:
    qc = QuantumCircuit(2)
    if initial:
        qc.h(0)
    for _ in range(repetitions):
        qc.rx(0.3, 0)
        qc.cx(0, 1)
        qc.rz(0.2, 1)
    return qc


def _build_step_meta(body: QuantumCircuit) -> MetaCircuit:
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(body)),), observable=_STEP_OBSERVABLES
    )


class TestCircuitPipelineRunIncremental:
    def test_matches_running_each_step_count_as_one_circuit_on_maestro(
        self, default_test_simulator
    ):
        pipeline = _cost_pipeline()
        steps = (0, 1, 3)

        per_step = pipeline.run_incremental(
            _build_step_meta(_build_step_body(1, initial=False)),
            PipelineEnv(backend=default_test_simulator, param_sets=_NO_PARAMETERS),
            _build_step_body(0, initial=True),
            steps,
        )

        assert len(per_step) == len(steps)
        for result, k in zip(per_step, steps, strict=True):
            alone = pipeline.run(
                _build_step_meta(_build_step_body(k, initial=True)),
                PipelineEnv(backend=default_test_simulator, param_sets=_NO_PARAMETERS),
            )
            np.testing.assert_allclose(result.value, alone.value, rtol=0, atol=1e-12)

    def test_identity_only_observables_are_constant_at_every_step(
        self, default_test_simulator, mocker
    ):
        evolve = mocker.spy(default_test_simulator, "submit_incremental_evolution")
        meta = replace(
            _build_step_meta(_build_step_body(1, initial=False)),
            observable=(SparsePauliOp("II", 1.5),),
        )

        per_step = _cost_pipeline().run_incremental(
            meta,
            PipelineEnv(backend=default_test_simulator, param_sets=_NO_PARAMETERS),
            _build_step_body(0, initial=True),
            (0, 2),
        )

        assert [result.value for result in per_step] == [1.5, 1.5]
        evolve.assert_not_called()

    def test_a_constant_node_beside_a_measured_one_evolves_only_the_measured(
        self, default_test_simulator
    ):
        measured = _build_step_meta(_build_step_body(1, initial=False))
        constant = replace(measured, observable=(SparsePauliOp("II", 1.5),))
        env = partial(
            PipelineEnv, backend=default_test_simulator, param_sets=_NO_PARAMETERS
        )
        steps = (0, 2)

        mixed = _cost_pipeline().run_incremental(
            {"constant": constant, "measured": measured},
            env(),
            _build_step_body(0, initial=True),
            steps,
        )
        alone = _cost_pipeline().run_incremental(
            measured, env(), _build_step_body(0, initial=True), steps
        )

        for result, expected in zip(mixed, alone, strict=True):
            assert result[()] == [[1.5], pytest.approx(expected[()], abs=1e-12)]

    @pytest.mark.parametrize(
        "backend_fixture, spec, message",
        [
            pytest.param(
                "dummy_simulator",
                _build_step_meta(_build_step_body(1, initial=False)),
                "Incremental evolution needs the backend to compute expectation "
                "values.",
                id="sampled-measurement",
            ),
            pytest.param(
                "default_test_simulator",
                [
                    _build_step_meta(_build_step_body(1, initial=False)),
                    _build_step_meta(_build_step_body(2, initial=False)),
                ],
                "Incremental evolution needs exactly one bound circuit.",
                id="two-circuits",
            ),
            pytest.param(
                "dummy_expval_backend",
                _build_step_meta(_build_step_body(1, initial=False)),
                "DummyExpvalBackend cannot evolve a state incrementally.",
                id="backend-without-support",
            ),
        ],
    )
    def test_refuses_what_it_cannot_evolve(
        self, request, backend_fixture, spec, message
    ):
        with pytest.raises(
            IncrementalEvolutionUnavailableError, match=exact_match(message)
        ):
            _cost_pipeline().run_incremental(
                spec,
                PipelineEnv(
                    backend=request.getfixturevalue(backend_fixture),
                    param_sets=_NO_PARAMETERS,
                ),
                _build_step_body(0, initial=True),
                (1,),
            )


_ANGLE = Parameter("angle")
_ANGLE_PARAM_SETS = np.array([[0.0], [np.pi]])
_MIXED_EXPECTED = [[[3.0], [5.0], [0.25]], [[-1.0], [5.0], [-0.75]]]


def _build_angle_meta(observable: SparsePauliOp) -> MetaCircuit:
    qc = QuantumCircuit(1)
    qc.ry(_ANGLE, 0)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        parameters=(_ANGLE,),
        observable=observable,
    )


def _build_mixed_batch() -> dict[str, MetaCircuit]:
    """Measured, constant-only, measured: <Z> is +1 at angle 0 and -1 at pi."""
    return {
        "first": _build_angle_meta(SparsePauliOp.from_list([("Z", 2.0), ("I", 1.0)])),
        "constant": _build_angle_meta(SparsePauliOp("I", 5.0)),
        "last": _build_angle_meta(SparsePauliOp.from_list([("Z", 0.5), ("I", -0.25)])),
    }


def _build_angle_pipeline(
    measurement: MeasurementStage | None = None,
) -> CircuitPipeline:
    return CircuitPipeline(
        stages=[
            CircuitSpecStage(),
            measurement or MeasurementStage(),
            ParameterBindingStage(),
        ]
    )


class _AngleCountsBackend(CircuitRunner):
    """Resolves parameters itself and reads |0> at angle 0, |1> otherwise."""

    def __init__(self):
        super().__init__(shots=100)
        self.payloads: list = []

    @property
    def supports_expval(self) -> bool:
        return False

    @property
    def resolves_parameters(self) -> bool:
        return True

    def submit_circuits(self, payloads, **kwargs):
        self.payloads = list(payloads)
        return ExecutionResult(
            results=[
                {"label": label, "results": {("0" if values[0] == 0.0 else "1"): 100}}
                for payload in self.payloads
                for label, values in payload.parameter_sets
            ]
        )


class TestCircuitPipelineUnmeasuredNodes:
    """A node whose observables are all identity runs no circuit and reads as its
    exact constant, wherever it sits in the batch."""

    def test_a_constant_node_between_measured_ones_keeps_batch_order(
        self, default_test_simulator
    ):
        env = PipelineEnv(backend=default_test_simulator, param_sets=_ANGLE_PARAM_SETS)

        result = _build_angle_pipeline().run(_build_mixed_batch(), env)

        assert list(result) == [(("param_set", 0),), (("param_set", 1),)]
        np.testing.assert_allclose(
            list(result.values()), _MIXED_EXPECTED, rtol=0, atol=1e-9
        )
        assert env.artifacts["circuit_count"] == 4

    def test_unmeasured_rows_are_empty_groups_in_batch_order(
        self, default_test_simulator
    ):
        env = PipelineEnv(backend=default_test_simulator, param_sets=_ANGLE_PARAM_SETS)
        final_batch = (
            _build_angle_pipeline()
            .run_forward_pass(_build_mixed_batch(), env)
            .final_batch
        )
        n_param_sets = len(_ANGLE_PARAM_SETS)
        branches = {
            key: list(batch_lineage({key: node}, n_param_sets).values())
            for key, node in final_batch.items()
        }
        measured = {
            branch: {0: 1.0}
            for key, node in final_batch.items()
            if not node.is_unmeasured
            for branch in branches[key]
        }

        rows = _insert_unmeasured_rows(
            measured,
            final_batch,
            {branch: key for key, keys in branches.items() for branch in keys},
            n_param_sets,
        )

        assert list(rows) == [branch for keys in branches.values() for branch in keys]
        unmeasured = [
            branch
            for key, node in final_batch.items()
            if node.is_unmeasured
            for branch in branches[key]
        ]
        assert unmeasured
        assert all(rows[branch] == {} for branch in unmeasured)

    def test_deferred_binding_keeps_batch_order_and_submits_only_measured_nodes(self):
        backend = _AngleCountsBackend()
        env = PipelineEnv(backend=backend, param_sets=_ANGLE_PARAM_SETS)

        result = _build_angle_pipeline().run(_build_mixed_batch(), env)

        assert list(result) == [(("param_set", 0),), (("param_set", 1),)]
        np.testing.assert_allclose(
            list(result.values()), _MIXED_EXPECTED, rtol=0, atol=1e-12
        )
        assert [len(payload.parameter_sets) for payload in backend.payloads] == [2, 2]
        assert all(payload.parameters == (_ANGLE,) for payload in backend.payloads)

    def test_constant_offsets_beside_a_shared_hamiltonian_use_one_backend_expval(
        self, default_test_simulator, mocker
    ):
        submit = mocker.spy(default_test_simulator, "submit_circuits")
        hamiltonian = SparsePauliOp.from_list([("Z", 0.5), ("X", 0.3)])
        batch = {
            "one": _build_angle_meta(hamiltonian + SparsePauliOp("I", 1.0)),
            "two": _build_angle_meta(hamiltonian + SparsePauliOp("I", 2.0)),
            "constant": _build_angle_meta(SparsePauliOp("I", 5.0)),
        }
        env = PipelineEnv(backend=default_test_simulator, param_sets=np.array([[0.7]]))

        result = _build_angle_pipeline().run(batch, env)

        energy = 0.5 * np.cos(0.7) + 0.3 * np.sin(0.7)
        np.testing.assert_allclose(
            result[(("param_set", 0),)],
            [[energy + 1.0], [energy + 2.0], [5.0]],
            rtol=0,
            atol=1e-9,
        )
        submit.assert_called_once()
        assert env.artifacts["circuit_count"] == 2
        assert submit.call_args.kwargs["ham_ops"] == "Z;X"

    @pytest.mark.parametrize(
        "estimator_samples",
        [None, (8,)],
        ids=["shots", "estimator-samples"],
    )
    def test_an_all_constant_run_records_no_submission(
        self, dummy_simulator, mocker, estimator_samples
    ):
        submit = mocker.spy(dummy_simulator, "submit_circuits")
        env = PipelineEnv(
            backend=dummy_simulator,
            param_sets=np.zeros((1, 1)),
            estimator_samples=estimator_samples,
        )

        result = _build_angle_pipeline().run(
            _build_angle_meta(SparsePauliOp("I", 5.0)), env
        )

        assert result[(("param_set", 0),)] == [5.0]
        assert env.artifacts["circuit_count"] == 0
        assert env.artifacts["backend_jobs"] == 0
        assert env.artifacts["device_shots"] == 0
        assert "estimator_samples_requested" not in env.artifacts
        submit.assert_not_called()

    def test_an_all_constant_run_honours_a_prior_cancellation(
        self, dummy_simulator, mocker
    ):
        submit = mocker.spy(dummy_simulator, "submit_circuits")
        event = Event()
        event.set()
        env = PipelineEnv(
            backend=dummy_simulator,
            param_sets=np.zeros((1, 1)),
            cancellation_event=event,
        )

        with pytest.raises(
            ExecutionCancelledError,
            match=exact_match("Pipeline execution cancelled before dispatch"),
        ):
            _build_angle_pipeline().run(_build_angle_meta(SparsePauliOp("I", 5.0)), env)

        submit.assert_not_called()
