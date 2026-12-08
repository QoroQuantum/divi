# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for CircuitPipeline: validation, compilation, execution and format_pipeline_tree."""

import warnings
from dataclasses import replace
from functools import partial
from inspect import signature
from threading import Event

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
)
from divi.circuits import MetaCircuit
from divi.circuits._conversions import _format_bound_param
from divi.circuits._payloads import flatten_bound_payloads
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
    PipelineResult,
    PipelineTrace,
    ResultFormat,
    SpecStage,
    StageOutput,
    average_values,
    cost_preprocessor,
    format_pipeline_tree,
)
from divi.pipeline._compilation import (
    _batch_has_free_parameters,
    _collapse_to_parent_results,
    _compile_batch,
    _insert_unmeasured_rows,
    batch_lineage,
    reject_colliding_body_tags,
)
from divi.pipeline._core import _build_coordinates, _group_rows
from divi.pipeline._execution import (
    _build_shot_groups,
    _default_execute_fn,
    _wait_for_async_result,
)
from divi.pipeline.abc import BundleStage, _EstimatorSamplePlan
from divi.pipeline.stages import (
    CircuitSpecStage,
    MeasurementStage,
    ParameterBindingStage,
    PauliTwirlStage,
    PreprocessStage,
    TrotterSpecStage,
)
from divi.reporting._events import ProgressEvent, ShowEvent, build_polling_event
from tests._helpers import (
    FakeAsyncBackend,
    block_until_cancelled,
    exact_match,
    press_ctrl_c,
    raise_after_running,
)

from ._helpers import (
    DummySpecStage,
    ExpvalBackendSpy,
    FakeBackend,
    FanoutAndSumStage,
    MisTaggedFanoutStage,
    RecordingBackend,
    RecordingVJPBackend,
    ShotsBackendSpy,
    StatefulFanoutStage,
    assert_builds_without_performance_warning,
    fill_measurement_groups,
    meta_from_circuit,
    ones_execute_fn,
    parametric_twirlable_meta,
    reduce_table,
    run_binding_pipeline,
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


class _AxisStage(BundleStage):
    """Stage on one axis that passes its results through (it defines no reduce)."""

    def __init__(self, axis: str = "x") -> None:
        super().__init__(name=axis)
        self._axis = axis

    @property
    def axis_name(self) -> str:
        return self._axis

    def expand(self, batch, env):
        return StageOutput(batch=batch)


class _SummingStage(_AxisStage):
    """Sums each group and records what its ``reduce`` was handed."""

    def __init__(self, axis: str = "x") -> None:
        super().__init__(axis)
        self.calls: list[tuple[dict, object, list]] = []
        self.param_set_indices: list[int | None] = []

    def reduce(self, results, env, token):
        self.calls.append((dict(results), token, np.asarray(env.param_sets).tolist()))
        self.param_set_indices.append(env.param_set_index)
        return sum(results.values())


class _ItemTokenStage(_SummingStage):
    tokens_by_item = True

    def expand(self, batch, env):
        return StageOutput(batch=batch, token={})


class _KeyFanoutStage(FanoutAndSumStage):
    """Fans out the node key, then averages the fan-out."""

    def reduce(self, results, env, token):
        return average_values(list(results.values()))


_SPEC = ("spec", 0)


@pytest.fixture
def two_param_set_env(dummy_expval_backend):
    return PipelineEnv(backend=dummy_expval_backend, param_sets=[[0.1], [0.2]])


class TestReduceStage:
    """Spec: a stage's groups are the results differing only on its own axis; each
    gets its token entry and its own parameter-set row."""

    def test_item_token_stage_gets_the_entry_of_its_input_item(self, two_param_set_env):
        """The item is the group's labels on the input batch's axes, whichever
        order the key lists them in; the stage's own and later axes do not name it."""
        keys = [
            (_SPEC, ("param_set", ps), ("early", 4), ("x", child), ("y", 0))
            for ps in (0, 1)
            for child in (0, 1)
        ]
        stage = _ItemTokenStage()

        reduced = reduce_table(
            stage,
            dict.fromkeys(keys, 1.0),
            two_param_set_env,
            {(_SPEC, ("early", 4)): "entry"},
            {"early", "param_set", "y"},
            frozenset({"spec", "early"}),
        )

        assert [token for _, token, _ in stage.calls] == ["entry", "entry"]
        assert reduced == {
            (_SPEC, ("param_set", 0), ("early", 4), ("y", 0)): 2.0,
            (_SPEC, ("param_set", 1), ("early", 4), ("y", 0)): 2.0,
        }

    def test_a_missing_item_entry_raises(self, two_param_set_env):
        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "_ItemTokenStage has no token entry for input item "
                "(('spec', 0), ('early', 4)); known items: [(('spec', 0),)]."
            ),
        ):
            reduce_table(
                _ItemTokenStage(),
                {(_SPEC, ("early", 4), ("x", 0)): 1.0},
                two_param_set_env,
                {(_SPEC,): "entry"},
                {"early"},
                frozenset({"spec", "early"}),
            )

    def test_stage_without_item_tokens_gets_its_whole_token(self, two_param_set_env):
        token = {(_SPEC,): "entry"}
        stage = _SummingStage()

        reduce_table(
            stage,
            {(_SPEC, ("x", 0)): 1.0, (_SPEC, ("x", 1)): 2.0},
            two_param_set_env,
            token,
            frozenset(),
            frozenset(),
        )

        assert [seen for _, seen, _ in stage.calls] == [token]

    def test_each_group_sees_only_its_own_param_set_row(self, two_param_set_env):
        stage = _SummingStage()
        keys = [(_SPEC, ("x", 0), ("param_set", ps)) for ps in (1, 0)]

        reduce_table(
            stage,
            dict.fromkeys(keys, 1.0),
            two_param_set_env,
            None,
            {"param_set"},
            frozenset(),
        )

        assert [rows for _, _, rows in stage.calls] == [[[0.2]], [[0.1]]]
        assert stage.param_set_indices == [1, 0]
        assert two_param_set_env.param_sets == [[0.1], [0.2]]
        assert two_param_set_env.param_set_index is None

    def test_a_group_without_a_param_set_sees_the_full_env(self, two_param_set_env):
        stage = _SummingStage()

        reduce_table(
            stage,
            {(_SPEC, ("x", 0)): 1.0},
            two_param_set_env,
            None,
            {"param_set"},
            frozenset(),
        )

        assert [rows for _, _, rows in stage.calls] == [[[0.1], [0.2]]]
        assert stage.param_set_indices == [None]

    def test_the_param_set_stage_sees_every_row(self, two_param_set_env):
        stage = _SummingStage("param_set")
        keys = [(_SPEC, ("param_set", ps)) for ps in (0, 1)]

        reduce_table(
            stage,
            dict.fromkeys(keys, 1.0),
            two_param_set_env,
            None,
            frozenset(),
            frozenset(),
        )

        assert [rows for _, _, rows in stage.calls] == [[[0.1], [0.2]]]
        assert stage.param_set_indices == [None]

    def test_groups_follow_their_foreign_labels_then_their_own(self, two_param_set_env):
        keys = [
            (_SPEC, ("x", 0), ("param_set", 0)),
            (_SPEC, ("x", 0), ("param_set", 1)),
            (("spec", 1), ("x", 0), ("param_set", 0)),
            (_SPEC, ("x", 1), ("param_set", 1)),
        ]

        reduced = reduce_table(
            _SummingStage(),
            dict(zip(keys, [1.0, 2.0, 3.0, 4.0])),
            two_param_set_env,
            None,
            {"param_set"},
            frozenset(),
        )

        assert list(reduced.items()) == [
            ((_SPEC, ("param_set", 0)), 1.0),
            ((("spec", 1), ("param_set", 0)), 3.0),
            ((_SPEC, ("param_set", 1)), 6.0),
        ]

    def test_a_group_without_the_axis_is_its_own_group(self, two_param_set_env):
        stage = _SummingStage()

        reduced = reduce_table(
            stage,
            {(_SPEC, ("x", 0)): 1.0, (("spec", 1),): 5.0},
            two_param_set_env,
            None,
            frozenset(),
            frozenset(),
        )

        assert reduced == {(_SPEC,): 1.0, (("spec", 1),): 5.0}
        assert [results for results, _, _ in stage.calls] == [{0: 1.0}, {None: 5.0}]

    @pytest.mark.parametrize("preserved", [False, True], ids=["no-reduce", "preserved"])
    def test_passed_through_values_move_foreign_labels_last(
        self, two_param_set_env, preserved
    ):
        stage = _SummingStage() if preserved else _AxisStage()
        if preserved:
            two_param_set_env.axes_to_preserve = ("x",)

        reduced = reduce_table(
            stage,
            {(_SPEC, ("param_set", 1), ("x", 0)): "kept"},
            two_param_set_env,
            None,
            {"param_set"},
            frozenset(),
        )

        assert reduced == {(_SPEC, ("x", 0), ("param_set", 1)): "kept"}
        if preserved:
            assert stage.calls == []

    def test_no_values_reduce_to_nothing(self, two_param_set_env):
        assert (
            reduce_table(
                _SummingStage(), {}, two_param_set_env, None, frozenset(), frozenset()
            )
            == {}
        )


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
                _ItemTokenStage(),
                MeasurementStage(),
            ]
        )

        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "_ItemTokenStage has no token entry for input item "
                "(('spec', 'circ'),); known items: []."
            ),
        ):
            pipeline.run("ignored", dummy_pipeline_env, execute_fn=ones_execute_fn)


@pytest.mark.parametrize("n_axes", [2, 8], ids=["dense", "overflowing-range"])
def test_group_rows_groups_rows_sharing_every_column(n_axes):
    """Rows with 300 values on each of ``n_axes`` axes: eight of them overflow the
    int64 an encoded row fits in."""
    rng = np.random.default_rng(0)
    rows = rng.integers(0, 300, size=(1500, n_axes))
    keys = [tuple((f"a{j}", int(v)) for j, v in enumerate(row)) for row in rows]
    keys += keys[:400]
    first_seen: dict[tuple, int] = {}
    expected = [first_seen.setdefault(key, len(first_seen)) for key in keys]

    group_ids, first_rows = _group_rows(
        list(_build_coordinates(keys)[0].values()), len(keys)
    )

    assert group_ids.tolist() == expected
    assert [keys[row] for row in first_rows] == list(first_seen)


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

    def reduce(self, results, env, token):
        self.reduce_tokens.append(token)
        (value,) = results.values()
        return value


class _EnvRecordingMeasurementStage(MeasurementStage):
    """Measurement stage that records the env each reduce receives."""

    def __init__(self) -> None:
        super().__init__()
        self.reduce_envs: list = []

    def reduce(self, results, env, token):
        self.reduce_envs.append(env)
        return super().reduce(results, env, token)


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

    assert spec.reduce_tokens == [_SPEC_TOKEN]
    assert len(measurement.reduce_envs) == 1
    assert measurement.reduce_envs[0] is dummy_pipeline_env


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


@pytest.mark.parametrize(
    "value,squeeze,expected",
    [
        ([0.42], True, 0.42),
        ([0.1, 0.2, 0.3], True, [0.1, 0.2, 0.3]),
        ({"00": 0.5, "11": 0.5}, True, {"00": 0.5, "11": 0.5}),
        ([0.42], False, [0.42]),
        ({"00": 1.0}, False, {"00": 1.0}),
    ],
)
def test_pipeline_result_value_squeeze(value, squeeze, expected):
    """``.value`` squeezes a length-1 list only when ``_squeeze`` is True (the default)."""
    result = PipelineResult({(): value})
    if not squeeze:
        result._squeeze = False
    assert result.value == expected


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


class TestCircuitPipelineRunVJP:
    def test_submits_the_unbound_template_at_bound_precision_with_term_cotangents(
        self,
    ):
        backend = RecordingVJPBackend()

        _values, vjps = _cost_pipeline().run_vjp(
            _vjp_meta(),
            PipelineEnv(backend=backend, param_sets=_VJP_PARAM_SETS),
            _COTANGENTS,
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
        np.testing.assert_array_equal(vjps[0], np.zeros(3))
        np.testing.assert_array_equal(vjps[1], np.ones(3))

    def test_a_parameter_the_circuit_does_not_reference_has_zero_derivative(self):
        backend = RecordingVJPBackend()
        unreferenced = Parameter("unreferenced")
        param_sets = np.insert(_VJP_PARAM_SETS, 1, 9.0, axis=1)

        _values, vjps = _cost_pipeline().run_vjp(
            _vjp_meta((_THETA[0], unreferenced, _THETA[1], _THETA[2])),
            PipelineEnv(backend=backend, param_sets=param_sets),
            _COTANGENTS,
        )

        ((payloads, _ham_ops, _cotangents),) = backend.calls
        (payload,) = payloads
        assert payload.parameters == tuple(_THETA)
        assert [values for _label, values in payload.parameter_sets] == [
            (0.3, -0.71234568, 1.1),
            (-1.2, 0.4, -0.25),
        ]
        np.testing.assert_array_equal(vjps[0], np.zeros(4))
        np.testing.assert_array_equal(vjps[1], [1.0, 0.0, 1.0, 1.0])

    def test_identity_only_observables_give_their_constants_and_zero_derivatives(
        self,
    ):
        backend = RecordingVJPBackend()
        observable = (SparsePauliOp("II", 2.0), SparsePauliOp("II", -0.5))

        values, vjps = _cost_pipeline().run_vjp(
            _vjp_meta(observable=observable),
            PipelineEnv(backend=backend, param_sets=_VJP_PARAM_SETS),
            _COTANGENTS,
        )

        assert backend.calls == []
        np.testing.assert_array_equal(_stack_by_param_set(values), [[2.0, -0.5]] * 2)
        for idx in range(len(_VJP_PARAM_SETS)):
            np.testing.assert_array_equal(vjps[idx], np.zeros(3))

    def test_a_constant_node_beside_a_measured_one_leaves_the_derivative_unchanged(
        self,
    ):
        constants = (SparsePauliOp("II", 2.0), SparsePauliOp("II", -0.5))
        reference_backend, backend = RecordingVJPBackend(), RecordingVJPBackend()
        reference, expected = _cost_pipeline().run_vjp(
            _vjp_meta(),
            PipelineEnv(backend=reference_backend, param_sets=_VJP_PARAM_SETS),
            _COTANGENTS,
        )

        values, vjps = _cost_pipeline().run_vjp(
            {"constant": _vjp_meta(observable=constants), "measured": _vjp_meta()},
            PipelineEnv(backend=backend, param_sets=_VJP_PARAM_SETS),
            _COTANGENTS,
        )

        ((payloads, _ham_ops, _cotangents),) = backend.calls
        assert len(payloads) == 1
        for idx in range(len(_VJP_PARAM_SETS)):
            np.testing.assert_array_equal(vjps[idx], expected[idx])
            key = (("param_set", idx),)
            assert values[key] == [[2.0, -0.5], reference[key]]

    @pytest.mark.parametrize(
        "stages, message",
        [
            pytest.param(
                [
                    CircuitSpecStage(),
                    FanoutAndSumStage("copy", 2),
                    MeasurementStage(),
                    ParameterBindingStage(),
                ],
                "Stages ['FanoutAndSumStage'] have no vector-Jacobian product.",
                id="stage-without-a-vjp",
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
                "Stages ['TrotterSpecStage'] have no vector-Jacobian product.",
                id="stochastic-trotterization",
            ),
            pytest.param(
                [CircuitSpecStage(), ParameterBindingStage(), MeasurementStage()],
                "The pipeline must bind parameters in its last stage.",
                id="binding-before-measurement",
            ),
        ],
    )
    def test_unsupported_pipelines_are_refused_before_any_forward_pass(
        self, mocker, stages, message
    ):
        pipeline = CircuitPipeline(stages=stages)
        forward_pass = mocker.spy(pipeline, "run_forward_pass")

        with pytest.raises(VJPUnavailableError, match=exact_match(message)):
            pipeline.run_vjp(
                _vjp_meta(),
                PipelineEnv(backend=RecordingVJPBackend(), param_sets=_VJP_PARAM_SETS),
                _COTANGENTS,
            )
        forward_pass.assert_not_called()

    @pytest.mark.parametrize(
        "supports_expval, spec, measurement, message",
        [
            pytest.param(
                False,
                _vjp_meta(),
                None,
                "Vector-Jacobian products need the backend to compute expectation "
                "values.",
                id="sampled-measurement",
            ),
            pytest.param(
                True,
                _vjp_meta(),
                MeasurementStage(result_format_override=ResultFormat.COUNTS),
                "Vector-Jacobian products need expectation values.",
                id="counts-readout",
            ),
            pytest.param(
                True,
                [_vjp_meta(), _vjp_meta()],
                None,
                "Vector-Jacobian products need exactly one circuit per parameter set.",
                id="two-circuits-per-parameter-set",
            ),
        ],
    )
    def test_runtime_rules_refuse_after_the_forward_pass(
        self, supports_expval, spec, measurement, message
    ):
        backend = RecordingVJPBackend(supports_expval=supports_expval)

        with pytest.raises(VJPUnavailableError, match=exact_match(message)):
            _cost_pipeline(measurement).run_vjp(
                spec,
                PipelineEnv(backend=backend, param_sets=_VJP_PARAM_SETS),
                _COTANGENTS,
            )
        assert backend.calls == []

    def test_cotangents_must_match_the_observables(self):
        backend = RecordingVJPBackend()

        with pytest.raises(
            ValueError,
            match=exact_match("Got 3 cotangents per parameter set for 2 observables."),
        ):
            _cost_pipeline().run_vjp(
                _vjp_meta(),
                PipelineEnv(backend=backend, param_sets=_VJP_PARAM_SETS),
                np.ones((2, 3)),
            )
        assert backend.calls == []

    def test_a_backend_without_vjp_refuses(self, dummy_expval_backend):
        with pytest.raises(
            VJPUnavailableError,
            match=exact_match(
                "DummyExpvalBackend cannot compute vector-Jacobian products."
            ),
        ):
            _cost_pipeline().run_vjp(
                _vjp_meta(),
                PipelineEnv(backend=dummy_expval_backend, param_sets=_VJP_PARAM_SETS),
                _COTANGENTS,
            )

    def test_matches_the_default_run_and_the_shift_rule_on_maestro(
        self, default_test_simulator
    ):
        pipeline = _cost_pipeline()
        params = _VJP_PARAM_SETS[:1]

        values, vjps = pipeline.run_vjp(
            _vjp_meta(),
            PipelineEnv(backend=default_test_simulator, param_sets=params),
            _COTANGENTS[:1],
        )
        expected = pipeline.run(
            _vjp_meta(), PipelineEnv(backend=default_test_simulator, param_sets=params)
        )
        shifts = np.pi / 2 * np.eye(3)
        shifted = _stack_by_param_set(
            pipeline.run(
                _vjp_meta(),
                PipelineEnv(
                    backend=default_test_simulator,
                    param_sets=np.vstack([params + shifts, params - shifts]),
                ),
            )
        )
        jacobian = (shifted[:3] - shifted[3:]) / 2

        np.testing.assert_allclose(
            _stack_by_param_set(values),
            _stack_by_param_set(expected),
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            vjps[0], jacobian @ _COTANGENTS[0], rtol=0, atol=1e-7
        )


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


def _build_angle_pipeline() -> CircuitPipeline:
    return CircuitPipeline(
        stages=[CircuitSpecStage(), MeasurementStage(), ParameterBindingStage()]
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
        [None, _EstimatorSamplePlan((8,))],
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
