# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for divi.pipeline.stages._measurement_stage."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import SparsePauliOp

import divi.pipeline.stages._measurement_stage as measurement_stage_module
from divi.backends import MaestroConfig
from divi.circuits import MetaCircuit
from divi.pipeline import (
    CircuitPipeline,
    PipelineEnv,
    StageOutput,
)
from divi.pipeline._compilation import batch_lineage
from divi.pipeline._grouping import BACKEND_EXPVAL, _compute_measurement_groups
from divi.pipeline._postprocessing import _counts_to_expvals
from divi.pipeline.abc import (
    OBS_GROUP_AXIS,
    PARAM_SET_AXIS,
    ChildResults,
    ContractViolation,
    MetaCircuitBatch,
    ResultFormat,
    SpecStage,
    _EstimatorSamplePlan,
)
from divi.pipeline.stages import (
    CircuitSpecStage,
    MeasurementStage,
    ParameterBindingStage,
)
from divi.pipeline.stages._measurement_stage import (
    MeasurementToken,
    _apply_group_shot_plan,
    _GroupShotPlan,
    _MeasuredItem,
    _plan_group_shots,
)
from divi.qprog.algorithms import VQE, HartreeFockAnsatz
from divi.qprog.optimizers import SPSAOptimizer
from divi.qprog.problems import MolecularProblem
from tests._helpers import exact_match
from tests.pipeline._helpers import (
    DummySpecStage,
    ExpvalBackendSpy,
    ParityBackend,
    RecordingBackend,
    ShotsBackendSpy,
    build_measurement_pipeline,
    get_first_node,
    measured_qubits,
    meta_from_circuit,
    meta_with_observable,
    ones_execute_fn,
    param_set_execute_fn,
    reduce_by_group,
    two_group_meta,
    two_group_pipeline_stages,
)


@pytest.fixture
def make_seeded_sampler(make_maestro_simulator):
    """Sampling MaestroSimulator of ``shots``, seeded for reproducible counts."""

    def _make(shots, seed):
        return make_maestro_simulator(
            shots=shots,
            force_sampling=True,
            maestro_config=MaestroConfig(seed=seed),
        )

    return _make


def _shot_plans(token) -> tuple[_GroupShotPlan, ...]:
    """The plans of the first item of a measurement ``token``."""
    return next(iter(token.values())).shot_plans


def read_cost_variance(env) -> float:
    """The first cost variance ``env`` collected."""
    return next(iter(env.artifacts["cost_variance"].values()))


def _two_term_meta() -> MetaCircuit:
    """Hadamard circuit with 0.5*Z + -0.3*X observable."""
    qc = QuantumCircuit(1)
    qc.h(0)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        observable=SparsePauliOp.from_list([("Z", 0.5), ("X", -0.3)]),
    )


def _parametric_identity_offset_meta() -> MetaCircuit:
    theta = Parameter("theta")
    qc = QuantumCircuit(1)
    qc.ry(theta, 0)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        parameters=(theta,),
        observable=SparsePauliOp.from_list([("I", 2.0), ("Z", 1.0)]),
    )


def _build_binding_stages(
    binding_first: bool, meta: MetaCircuit | None = None, **measurement_kw
) -> list:
    """``meta``, by default the identity-offset spec, with binding on either side
    of measurement."""
    stages = [MeasurementStage(**measurement_kw), ParameterBindingStage()]
    return [
        DummySpecStage(meta=meta or _parametric_identity_offset_meta()),
        *(stages[::-1] if binding_first else stages),
    ]


def test_fanout_and_regroup(dummy_pipeline_env):
    """Spec: MeasurementStage expand sets measurement groups; reduce applies postprocess."""
    pipeline = CircuitPipeline(stages=two_group_pipeline_stages())

    plan = pipeline.run_forward_pass(initial_spec="ignored", env=dummy_pipeline_env)
    spec_circ_key = (("spec", "circ"),)
    assert set(plan.final_batch.keys()) == {spec_circ_key}

    reduced = pipeline.run(
        initial_spec="ignored", env=dummy_pipeline_env, execute_fn=ones_execute_fn
    )
    assert len(reduced) == 1
    assert list(reduced.values())[0] == pytest.approx([1.3])


def test_each_observable_tuple_expanded_again_is_grouped_once(
    dummy_pipeline_env, mocker
):
    grouping = mocker.spy(measurement_stage_module, "_compute_measurement_groups")
    stage = MeasurementStage()
    batch = {(("spec", "a"),): _two_term_meta(), (("spec", "b"),): _two_term_meta()}

    first = stage.expand(batch, dummy_pipeline_env)
    again = stage.expand(
        {key: replace(meta, precision=4) for key, meta in batch.items()},
        dummy_pipeline_env,
    )

    assert grouping.call_count == len(batch)
    assert [meta.backend_ham_ops for meta in again.batch.values()] == [
        meta.backend_ham_ops for meta in first.batch.values()
    ]


class TestMeasurementStageExpvalBackendReduce:
    """Tests for _reduce_expval with ham_ops_list (expval-native backend path).

    Replaces the removed VQA tests:
    - test_post_process_with_expectation_values_happy_path
    - test_post_process_with_expectation_values_missing_ham_ops
    """

    def test_expval_backend_pipeline_sets_ham_ops(self, dummy_expval_backend):
        """Full pipeline with expval-native backend sets ham_ops in env.artifacts."""
        meta = _two_term_meta()

        env = PipelineEnv(backend=dummy_expval_backend)
        pipeline = build_measurement_pipeline(meta)

        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

        assert "ham_ops" in trace.env_artifacts

    def test_reduce_indexed_dicts_from_expval_backend(self, dummy_expval_backend):
        """_reduce_expval handles {int: float} dicts (normalised by _core.py).

        After _expval_dicts_to_indexed normalises backend results, reduce
        receives {position: float} dicts — same format as _counts_to_expvals.
        """
        stage = MeasurementStage()

        base_key = (("spec", "circ"),)
        # Single obs_group with indexed dict (already normalised)
        results: ChildResults = {
            base_key + ((OBS_GROUP_AXIS, 0),): {0: 0.5, 1: -0.3, 2: 0.2},
        }

        def _postprocess(values):
            return [sum(sum(group.values()) for group in values)]

        token = MeasurementToken({base_key: _MeasuredItem(_postprocess, (0.0,))})
        env = PipelineEnv(backend=dummy_expval_backend)

        reduced = reduce_by_group(
            stage, results, env, token, input_axes=frozenset({"spec"})
        )

        assert base_key in reduced
        # 0.5 + (-0.3) + 0.2 = 0.4
        assert reduced[base_key] == [pytest.approx(0.4)]

    def test_reduce_without_ham_ops_uses_standard_postprocess(
        self, dummy_expval_backend
    ):
        """When ham_ops_list is None, standard postprocessing is applied."""
        qc = QuantumCircuit(1)
        qc.h(0)
        meta = MetaCircuit(
            circuit_bodies=(((), circuit_to_dag(qc)),),
            observable=SparsePauliOp.from_list([("Z", 0.9), ("X", 0.4)]),
        )
        env = PipelineEnv(backend=dummy_expval_backend)
        pipeline = build_measurement_pipeline(meta)

        reduced = pipeline.run(
            initial_spec="ignored",
            env=env,
            execute_fn=ones_execute_fn,
        )

        assert len(reduced) == 1
        # With ones_execute_fn each obs group returns 1.0
        # Postprocessing applies coefficients: 0.9 * 1.0 + 0.4 * 1.0 = 1.3
        assert list(reduced.values())[0] == pytest.approx([1.3])

    @pytest.mark.parametrize(
        "binding_first", [True, False], ids=["early-binding", "late-binding"]
    )
    def test_every_parameter_set_reduces_whichever_side_binding_runs(
        self, dummy_expval_backend, binding_first
    ):
        """Each set's result carries its own row's values: 2 from the identity term
        plus the row's <Z>, which the backend makes 1, then 2."""
        env = PipelineEnv(
            backend=dummy_expval_backend, param_sets=np.array([[0.1], [0.2]])
        )

        result = CircuitPipeline(stages=_build_binding_stages(binding_first)).run(
            initial_spec="ignored", env=env, execute_fn=param_set_execute_fn
        )

        assert result == {
            (("spec", "circ"), ("param_set", i)): pytest.approx([3.0 + i])
            for i in (0, 1)
        }


class TestMeasurementStageResultFormatOverride:
    """Tests for result_format_override on MeasurementStage."""

    def test_expand_applies_result_format_override(self, dummy_expval_backend):
        """When result_format_override is set, expand overrides env.result_format."""
        meta = _two_term_meta()

        stage = MeasurementStage(result_format_override=ResultFormat.COUNTS)
        env = PipelineEnv(backend=dummy_expval_backend)
        pipeline = CircuitPipeline(
            stages=[DummySpecStage(meta=meta), stage],
        )

        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

        assert all(
            meta.result_format is ResultFormat.COUNTS
            for meta in trace.final_batch.values()
        )

    def test_reduce_returns_the_histogram_for_counts_override(
        self, dummy_expval_backend
    ):
        """With COUNTS override, reduce strips obs_group axis without postprocessing."""
        stage = MeasurementStage(result_format_override=ResultFormat.COUNTS)
        base_key = (("spec", "circ"),)
        token = MeasurementToken({base_key: _MeasuredItem(None, (0.0,))})

        reduced = reduce_by_group(
            stage,
            {base_key + ((OBS_GROUP_AXIS, 0),): {"00": 50, "11": 50}},
            PipelineEnv(backend=dummy_expval_backend),
            token,
            input_axes=frozenset({"spec"}),
        )

        assert reduced == {base_key: {"00": 50, "11": 50}}

    def test_counts_override_refuses_several_measurement_bases(self, dummy_simulator):
        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "result_format_override=COUNTS reads one histogram per circuit, but "
                "the observable of (('spec', 'circ'),) needs 2 measurement groups "
                "in different bases. Use an observable whose terms commute "
                "qubit-wise, or no override."
            ),
        ):
            build_measurement_pipeline(
                two_group_meta(), result_format_override=ResultFormat.COUNTS
            ).run_forward_pass("ignored", PipelineEnv(backend=dummy_simulator))

    def test_counts_override_runs_an_identity_only_observable(self):
        backend = RecordingBackend(shots=100)
        pipeline = build_measurement_pipeline(
            meta_with_observable(SparsePauliOp("II", 2.0)),
            result_format_override=ResultFormat.COUNTS,
        )

        result = pipeline.run("ignored", PipelineEnv(backend=backend))

        ((label, qasm),) = backend.last_circuits.items()
        assert label == "spec:circ/obs_group:0"
        assert measured_qubits(qasm) == {0, 1}
        assert result.value == {"0": 100}


# --------------------------------------------------------------------------- #
# Adaptive shot allocation (Strategy A — group-level)
# --------------------------------------------------------------------------- #


def _make_three_group_meta(coeffs=(10.0, 1.0, 0.1)) -> MetaCircuit:
    """A Hamiltonian that produces 3 QWC groups with skewed L1 norms.

    H = 10*Z(0) + 1*X(0) + 0.1*Y(0) by default.

    Each Pauli operator on the same wire commutes with itself only, so QWC
    grouping yields 3 single-term groups with L1 norms ``|coeffs|``.
    """
    qc = QuantumCircuit(1)
    qc.h(0)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        observable=SparsePauliOp.from_list(list(zip(("Z", "X", "Y"), coeffs))),
    )


def _multi_term_qwc_meta() -> MetaCircuit:
    """Hamiltonian where two terms QWC-commute into one group, third in its own.

    H = 1.0*Z(0) + 1.0*Z(1) + 0.5*X(0)
    Z(0) and Z(1) live on different wires and commute -> one group.
    X(0) doesn't commute with Z(0) -> separate group.
    """
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(1)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        observable=SparsePauliOp.from_list([("IZ", 1.0), ("ZI", 1.0), ("IX", 0.5)]),
    )


def test_no_shot_distribution_skips_per_group_allocation(dummy_simulator):
    """Spec: shot_distribution=None preserves existing behaviour exactly."""
    env = PipelineEnv(backend=dummy_simulator)
    pipeline = build_measurement_pipeline(_make_three_group_meta())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

    assert "per_group_shots" not in trace.env_artifacts
    meas_token = trace.stage_tokens[1]
    assert isinstance(meas_token, MeasurementToken)
    (plan,) = _shot_plans(meas_token)
    assert plan.missing_group_results == {}
    assert plan.scales_by_group == {}
    assert plan.term_weights_by_group == {}


class TestMeasurementStageShotDistributionUniform:
    """Spec: 'uniform' splits backend.shots equally across groups."""

    def test_per_group_shots_equal_split(self, make_sampling_env):

        env = make_sampling_env(300)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="uniform"
        )
        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

        per_group = trace.env_artifacts["per_group_shots"]
        spec_key = (("spec", "circ"),)
        assert spec_key in per_group
        # 300 / 3 groups = 100 per group.
        assert per_group[spec_key] == {0: 100, 1: 100, 2: 100}

    def test_uniform_total_preserved_with_remainder(self, make_sampling_env):

        env = make_sampling_env(10)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="uniform"
        )
        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

        per_group = trace.env_artifacts["per_group_shots"][(("spec", "circ"),)]
        assert sum(per_group.values()) == 10
        assert all(s in (3, 4) for s in per_group.values())


class TestMeasurementStageShotDistributionWeighted:
    """Spec: 'weighted' allocates shots proportional to per-group L1 norm."""

    def test_dominant_group_gets_most_shots(self, make_sampling_env):

        env = make_sampling_env(1000)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="weighted"
        )
        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

        per_group = trace.env_artifacts["per_group_shots"][(("spec", "circ"),)]
        # L1 norms 10:1:0.1 -> total 11.1
        assert per_group[0] > per_group[1] > per_group[2]
        assert sum(per_group.values()) == 1000

    def test_qwc_group_l1_uses_combined_terms(self, make_sampling_env):
        """Two-term QWC group's L1 norm = sum of |c_i| within the group."""

        env = make_sampling_env(1000)
        pipeline = build_measurement_pipeline(
            _multi_term_qwc_meta(), shot_distribution="weighted"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

        per_group = trace.env_artifacts["per_group_shots"][(("spec", "circ"),)]
        # Two groups: {Z(0), Z(1)} with L1=2.0 and {X(0)} with L1=0.5.
        # Allocation 2.0 : 0.5 -> 800 : 200
        assert sum(per_group.values()) == 1000
        assert max(per_group.values()) == 800
        assert min(per_group.values()) == 200


def test_wires_strategy_per_group_shots(make_sampling_env):
    """Spec: 'wires' grouping also supports adaptive shot allocation."""

    env = make_sampling_env(300)
    pipeline = build_measurement_pipeline(
        _make_three_group_meta(), grouping_strategy="wires", shot_distribution="uniform"
    )
    trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

    per_group = trace.env_artifacts["per_group_shots"][(("spec", "circ"),)]
    # All three observables share wire 0 -> one group per observable.
    assert sum(per_group.values()) == 300
    assert len(per_group) == 3


def test_none_strategy_per_group_shots(make_sampling_env):
    """Spec: grouping_strategy=None (one group per observable) supports allocation."""

    env = make_sampling_env(1000)
    pipeline = build_measurement_pipeline(
        _make_three_group_meta(), grouping_strategy=None, shot_distribution="weighted"
    )
    trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

    per_group = trace.env_artifacts["per_group_shots"][(("spec", "circ"),)]
    assert len(per_group) == 3
    assert sum(per_group.values()) == 1000


def _dropped_groups_message(dropped: str, bias: str, fraction: str) -> str:
    return exact_match(
        f"Shot distribution assigned zero shots to {dropped} measurement group(s) "
        "for spec (('spec', 'circ'),); those groups are skipped and contribute "
        "zero to the final expectation value, biasing the estimate by at most "
        f"{bias} ({fraction} of the Hamiltonian's L1 norm). To reduce the bias: "
        "raise ``backend.shots``, switch to the deterministic "
        "``shot_distribution='weighted'`` strategy, or accept it if the fraction "
        "is negligible. Per-group allocations are recorded on each circuit's "
        "``group_shots``."
    )


def _analytic_backend_message(setting, backend, consequence) -> str:
    return exact_match(
        f"{setting} is set but backend {type(backend).__name__} computes "
        f"expectation values analytically (supports_expval=True), so {consequence}. "
        "Use a sampling backend for it to take effect — e.g. "
        "MaestroSimulator(force_sampling=True), "
        "QiskitSimulator(force_sampling=True), or QoroService with "
        "JobConfig(force_sampling=True)."
    )


def _analytic_allocation_message(backend) -> str:
    return _analytic_backend_message(
        "shot_distribution",
        backend,
        "per-group shot allocation does not change the (exact) result",
    )


class TestMeasurementStageShotDistributionDropZeroGroups:
    """Spec: groups with zero allocated shots are dropped + warn."""

    def test_warning_emitted_when_groups_dropped(self, make_sampling_env):

        env = make_sampling_env(11)  # weighted 10:1:0.1 -> 10:1:0
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="weighted"
        )
        with pytest.warns(
            UserWarning, match=_dropped_groups_message("1/3", "0.1", "0.90%")
        ):
            pipeline.run_forward_pass(initial_spec="ignored", env=env)

    def test_dropped_groups_excluded_from_per_group_shots(self, make_sampling_env):

        env = make_sampling_env(11)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="weighted"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

        per_group = trace.env_artifacts["per_group_shots"][(("spec", "circ"),)]
        # Group 2 (norm 0.1) should be dropped; group 0 and 1 survive.
        assert 2 not in per_group
        assert 0 in per_group and 1 in per_group

    def test_zero_shot_groups_in_token(self, make_sampling_env):

        env = make_sampling_env(11)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="weighted"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

        meas_token = trace.stage_tokens[1]
        spec_key = (("spec", "circ"),)
        assert spec_key in meas_token
        # Group 2 has a single observable -> zero-fill dict size 1.
        (plan,) = meas_token[spec_key].shot_plans
        assert plan.missing_group_results == {2: {0: 0.0}}

    def test_dropped_groups_skip_qasms_but_stay_in_measurement_groups(
        self, make_sampling_env
    ):
        """Dropped groups lose their measurement QASM, but the MetaCircuit retains
        all groups so _counts_to_expvals can index by original index."""

        env = make_sampling_env(11)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="weighted"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

        meta = get_first_node(trace)
        # Only 2 measurement_qasms should remain (groups 0 and 1).
        assert len(meta.measurement_qasms) == 2
        # Original obs_group indices preserved (no renumbering).
        tags = [tag for tag, _ in meta.measurement_qasms]
        flat_indices = [t[0][1] for t in tags]
        assert flat_indices == [0, 1]
        assert len(meta.measurement_groups) == 3


class TestMeasurementStageShotDistributionReducePath:
    """Spec: dropped groups contribute zero in the final postprocessed result."""

    @staticmethod
    def _counts_returning_plus_one(trace, env):
        """Return ``{"0": shots}`` per circuit. After basis rotation each
        measurement-axis Pauli has eigenvalue +1 on |0>, so each group's
        expval is exactly +1.0."""

        lineage = batch_lineage(trace.final_batch)
        return {bk: {"0": 100} for bk in lineage.values()}

    def test_reduce_injects_placeholders_and_yields_correct_energy(
        self, make_sampling_env
    ):
        """End-to-end: with mocked backend results for surviving groups, the
        reduce path injects 0 for dropped groups and computes the right sum."""

        env = make_sampling_env(11)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="weighted"
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reduced = pipeline.run(
                initial_spec="ignored",
                env=env,
                execute_fn=self._counts_returning_plus_one,
            )

        # Surviving groups: 0 (coeff 10) and 1 (coeff 1) each return +1.0.
        # Dropped group 2 (coeff 0.1) contributes 0.
        # Final: 10*1 + 1*1 + 0.1*0 = 11.0
        assert list(reduced.values())[0] == pytest.approx([11.0])

    def test_reduce_no_drops_works_normally(self, make_sampling_env):

        env = make_sampling_env(10000)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="weighted"
        )

        reduced = pipeline.run(
            initial_spec="ignored",
            env=env,
            execute_fn=self._counts_returning_plus_one,
        )
        # All 3 terms contribute: 10 + 1 + 0.1 = 11.1
        assert list(reduced.values())[0] == pytest.approx([11.1])

    @pytest.mark.parametrize(
        ("coeffs", "selected_group", "expected"),
        [
            pytest.param((10.0, 1.0, 0.1), 0, 11.1, id="group-0"),
            pytest.param((10.0, 1.0, 0.1), 1, 11.1, id="group-1"),
            pytest.param((10.0, 1.0, 0.1), 2, 11.1, id="group-2"),
            pytest.param((10.0, 1.0, 0.0), 0, 11.0, id="zero-coefficient-group"),
        ],
    )
    def test_weighted_random_reweights_a_single_selected_group(
        self, coeffs, selected_group, expected, make_sampling_env, mocker
    ):
        """One random draw remains unbiased even below the group-count floor."""
        allocation = [0, 0, 0]
        allocation[selected_group] = 1
        mocker.patch(
            "divi.pipeline.stages._measurement_stage._compute_shot_distribution",
            return_value=allocation,
        )

        env = make_sampling_env(1)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(coeffs), shot_distribution="weighted_random"
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reduced = pipeline.run(
                initial_spec="ignored",
                env=env,
                execute_fn=self._counts_returning_plus_one,
            )

        # With p_g = |c_g| / Σ|c|, selecting any deterministic +1 group gives
        # c_g / p_g = Σ|c| rather than the biased ordinary estimate c_g.
        assert list(reduced.values())[0] == pytest.approx([expected])

    def test_weighted_random_variance_includes_group_selection(
        self, make_sampling_env, mocker
    ):
        """Deterministic group outcomes still vary when the group is random."""
        mocker.patch(
            "divi.pipeline.stages._measurement_stage._compute_shot_distribution",
            return_value=[1, 1, 0],
        )

        def alternating_group_outcomes(trace, env):
            return {
                branch_key: (
                    {"0": 1} if dict(branch_key)[OBS_GROUP_AXIS] == 0 else {"1": 1}
                )
                for branch_key in batch_lineage(trace.final_batch).values()
            }

        env = make_sampling_env(2, collect_variance=True)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="weighted_random"
        )

        pipeline.run(
            initial_spec="ignored",
            env=env,
            execute_fn=alternating_group_outcomes,
        )

        # The two inverse-probability-weighted samples are +11.1 and -11.1.
        # Their sample variance divided by two is 11.1² = 123.21.
        assert read_cost_variance(env) == pytest.approx(123.21)

    @pytest.mark.parametrize(
        "binding_first", [True, False], ids=["early-binding", "late-binding"]
    )
    def test_weighted_random_reduces_each_parameter_set_from_its_own_draws(
        self, binding_first
    ):
        """Every draw of 1.0·Z + 0.5·X reads +1.5 at parameter set 0 and -1.5 at
        set 1, whichever group it selects, so the identity offset of 2 gives
        3.5 and 0.5."""
        theta = Parameter("theta")
        qc = QuantumCircuit(1)
        qc.ry(theta, 0)
        meta = MetaCircuit(
            circuit_bodies=(((), circuit_to_dag(qc)),),
            parameters=(theta,),
            observable=SparsePauliOp.from_list([("I", 2.0), ("Z", 1.0), ("X", 0.5)]),
        )
        env = PipelineEnv(
            backend=ParityBackend(shots=100),
            param_sets=np.array([[0.0], [np.pi]]),
            rng=np.random.default_rng(5),
        )
        stages = _build_binding_stages(
            binding_first, meta, shot_distribution="weighted_random"
        )

        result = CircuitPipeline(stages=stages).run("ignored", env)

        assert result == {
            (("spec", "circ"), ("param_set", 0)): pytest.approx([3.5]),
            (("spec", "circ"), ("param_set", 1)): pytest.approx([0.5]),
        }


@pytest.mark.filterwarnings("ignore:shot_distribution is set but backend")
def test_weighted_wires_e2e_yields_finite_energy(default_test_simulator):
    """Full pipeline with adaptive shot allocation against a real shot-based
    backend produces a finite, in-range energy (smoke test)."""
    env = PipelineEnv(backend=default_test_simulator)
    pipeline = build_measurement_pipeline(
        _make_three_group_meta(),
        grouping_strategy="wires",
        shot_distribution="weighted",
    )
    result = pipeline.run(initial_spec="ignored", env=env)
    assert len(result) == 1
    energy = list(result.values())[0]
    assert isinstance(energy, list) and len(energy) == 1
    assert isinstance(energy[0], float)
    # H = 10*Z + 1*X + 0.1*Y, so |E| <= 11.1; slack absorbs shot noise.
    assert -11.2 <= energy[0] <= 11.2


def _make_h_layer_meta(n_qubits: int, terms: list[tuple[str, float]]) -> MetaCircuit:
    """``n_qubits``-wide Hadamard layer measured against the observable ``terms``."""
    qc = QuantumCircuit(n_qubits)
    for i in range(n_qubits):
        qc.h(i)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        observable=SparsePauliOp.from_list(terms),
    )


def _make_idle_qubit_meta() -> MetaCircuit:
    """3-qubit circuit whose observable (Z0 + Z2) leaves qubit 1 idle."""
    return _make_h_layer_meta(3, [("IIZ", 1.0), ("ZII", 1.0)])


class TestMeasureAllQubits:
    """``measure_all`` restricts (default) or forces full-register measurement."""

    def _run_and_collect_qasm(self, make_sampling_env, measure_all):
        env = make_sampling_env(1000)
        pipeline = build_measurement_pipeline(
            _make_idle_qubit_meta(), grouping_strategy="wires", measure_all=measure_all
        )
        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)
        meta = get_first_node(trace)
        # wires strategy: Z0 and Z2 are non-overlapping → one group covering both.
        return {q for _, qasm in meta.measurement_qasms for q in measured_qubits(qasm)}

    def test_default_restricts_to_active_qubits(self, make_sampling_env):
        measured = self._run_and_collect_qasm(make_sampling_env, measure_all=False)
        assert measured == {0, 2}

    def test_measure_all_true_measures_every_qubit(self, make_sampling_env):
        measured = self._run_and_collect_qasm(make_sampling_env, measure_all=True)
        assert measured == {0, 1, 2}

    def test_counts_override_forces_full_measurement(self, make_sampling_env):
        """A COUNTS override wants the raw per-qubit histogram, so it measures
        the full register even though ``measure_all`` defaults to False."""
        env = make_sampling_env(1000)
        pipeline = build_measurement_pipeline(
            _make_idle_qubit_meta(),
            grouping_strategy="wires",
            result_format_override=ResultFormat.COUNTS,
        )
        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)
        meta = get_first_node(trace)
        measured = {
            q for _, qasm in meta.measurement_qasms for q in measured_qubits(qasm)
        }
        assert measured == {0, 1, 2}

    @pytest.mark.parametrize(
        ("registers", "body", "expected"),
        [
            ("qreg q[3];\ncreg c[3];\n", "x q[0];\nmeasure q[0] -> c[0];\n", "100"),
            ("qreg q[3];\ncreg c[2];\n", "x q[2];\nmeasure q[2] -> c[1];\n", "01"),
        ],
        ids=["untouched-qubits", "narrower-register"],
    )
    def test_real_backend_keys_span_the_classical_register(
        self, default_test_simulator, registers, body, expected
    ):
        """Keys cover every classical bit, unmeasured ones reading 0, so an expval
        readout restricted to its active qubits still decodes positionally."""
        qasm = f'OPENQASM 2.0;\ninclude "qelib1.inc";\n{registers}{body}'
        result = default_test_simulator.submit_circuits({"c0": qasm})
        assert result.results[0]["results"] == {expected: default_test_simulator.shots}

    def test_idle_qubit_outcome_does_not_change_expval(self):
        """Restricting measurement is safe: the reduced expval is identical
        whether the idle qubit reads 0 (restricted) or a random value
        (full-register)."""
        meta = _make_idle_qubit_meta()
        batch = {
            (("spec", "circ"),): meta.set_measurement_groups(
                _compute_measurement_groups(meta.observable, "wires", meta.n_qubits)[0]
            )
        }

        # Keys agree on the active qubits (q0, q2) and differ only on the idle
        # qubit q1 — the value a restricted measurement would never record. The
        # decoded expval must be identical either way (this asserts the
        # idle-qubit invariance, not endianness).
        restricted = {(("spec", "circ"), (OBS_GROUP_AXIS, 0)): {"101": 100}}
        full_register = {(("spec", "circ"), (OBS_GROUP_AXIS, 0)): {"111": 100}}

        row_node = dict.fromkeys([*restricted, *full_register], (("spec", "circ"),))
        e_restricted = _counts_to_expvals(restricted, batch, row_node)
        e_full = _counts_to_expvals(full_register, batch, row_node)
        assert list(e_restricted.values()) == list(e_full.values())

    @pytest.mark.parametrize(
        ("grouping_strategy", "shot_distribution"),
        [(None, None), ("qwc", "weighted_random")],
        ids=["ungrouped", "weighted-random"],
    )
    def test_identity_terms_are_added_exactly_without_a_measured_group(
        self, make_seeded_sampler, grouping_strategy, shot_distribution
    ):
        backend = make_seeded_sampler(4000, 5)
        pipeline = build_measurement_pipeline(
            _make_h_layer_meta(2, [("II", 10.0), ("IZ", 0.5), ("IX", 0.5)]),
            grouping_strategy=grouping_strategy,
            shot_distribution=shot_distribution,
        )
        env = PipelineEnv(backend=backend, rng=np.random.default_rng(5))

        trace = pipeline.run_forward_pass("ignored", env)
        energy = pipeline.run("ignored", env).value

        groups = get_first_node(trace).measurement_groups
        assert all("II" not in map(str, group) for group in groups)
        # <IZ> = 0 and <IX> = 1 on |++>; the identity adds exactly 10.
        assert energy == pytest.approx(10.5, abs=0.1)

    def test_round_off_under_a_dominant_identity_does_not_raise(
        self, make_seeded_sampler
    ):
        """The Hermitian tolerance scales with the largest coefficient, which the
        identity split removes; the split terms stay accepted."""
        backend = make_seeded_sampler(4000, 5)
        pipeline = build_measurement_pipeline(
            _make_h_layer_meta(2, [("II", 100.0), ("IX", 1e-3 + 1e-12j)])
        )

        energy = pipeline.run("ignored", PipelineEnv(backend=backend)).value

        assert energy == pytest.approx(100.001, abs=1e-3)

    @pytest.mark.parametrize("measure_all", [False, True])
    def test_end_to_end_energy_correct_on_real_sampling_backend(
        self, measure_all, make_seeded_sampler
    ):
        """Full pipeline on a real shot-based backend (Maestro sampling)
        that honours which qubits are measured: the restricted default and the
        full-register mode must both recover the analytic energy of Z0 + Z2 on
        H|0>^3 (= 0) within shot noise. This exercises the actual
        partial-measurement circuit → backend → decode path end-to-end."""
        backend = make_seeded_sampler(20000, 7)
        env = PipelineEnv(backend=backend)
        pipeline = build_measurement_pipeline(
            _make_idle_qubit_meta(), grouping_strategy="wires", measure_all=measure_all
        )
        energy = list(pipeline.run(initial_spec="ignored", env=env).values())[0]
        # <Z0> = <Z2> = 0 on |+>; σ = sqrt(2 / 20000) = 0.01, so this is 5σ.
        assert energy == pytest.approx([0.0], abs=0.05)


def _wide_term_meta() -> MetaCircuit:
    """4-qubit observable whose terms differ in support: ZIII, IZII, YXXY."""
    return _make_h_layer_meta(4, [("ZIII", 1.0), ("IZII", 1.0), ("YXXY", 0.5)])


def _make_estimator_env(make_sampling_env, budgets, seed=None):
    return make_sampling_env(
        100,
        seed=seed,
        param_sets=np.zeros((len(budgets), 1)),
        estimator_samples=_EstimatorSamplePlan(tuple(budgets)),
    )


def _introspect(stage, meta, backend, **run_kwargs):
    """Run one stage over ``meta`` and return the metadata it reports."""
    env = PipelineEnv(backend=backend)
    pipeline = CircuitPipeline(stages=[DummySpecStage(meta=meta), stage])
    trace = pipeline.run_forward_pass(initial_spec="ignored", env=env, **run_kwargs)
    return stage.introspect(trace.final_batch, env, token=trace.stage_tokens[-1])


class TestMeasurementStageIntrospect:
    """Spec: the reported metadata describes the measurement actually built."""

    def test_widest_basis_change_spans_every_group(self, make_dummy_simulator):
        """With grouping off each group holds one term, so reading the width off
        the largest-by-size group degenerates to a single qubit — it has to be the
        widest basis change any group needs (``YXXY`` touches four)."""
        info = _introspect(
            MeasurementStage(grouping_strategy=None),
            _wide_term_meta(),
            make_dummy_simulator(100),
        )
        assert info["largest_group_size"] == 1
        assert info["largest_group_width"] == 4

    @pytest.mark.parametrize(
        "measure_all, expected",
        [
            (False, "per group (observable support only)"),
            (True, "all"),
        ],
        ids=["restricted", "full-register"],
    )
    def test_reports_which_qubits_it_reads(
        self, make_dummy_simulator, measure_all, expected
    ):
        """``measure_all`` narrows the outcome space below the register width,
        which no other reported figure reflects."""
        info = _introspect(
            MeasurementStage(grouping_strategy="wires", measure_all=measure_all),
            _make_idle_qubit_meta(),
            make_dummy_simulator(100),
        )
        assert info["measured_qubits"] == expected

    def test_reports_the_allocated_shot_range(self, make_dummy_simulator):
        """A shot distribution gives each group its own slice, so a single
        per-circuit figure would not describe any of them."""
        info = _introspect(
            MeasurementStage(shot_distribution="weighted"),
            _make_three_group_meta(),
            make_dummy_simulator(1000),
        )
        # Weighted over L1 norms [10, 1, 0.1]: a wide spread, no flat count.
        assert info["shots_per_group_range"] == [9, 901]
        assert "shots_per_circuit" not in info

    def test_reports_how_many_groups_survive_a_starved_budget(
        self, make_dummy_simulator
    ):
        """Zero-shot groups are dropped, so ``n_groups`` counts groups formed
        rather than groups submitted; without the second figure the budget reads
        as larger than it is."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = _introspect(
                MeasurementStage(shot_distribution="weighted"),
                _make_three_group_meta(),
                make_dummy_simulator(11),  # 10:1:0.1 -> 10:1:0
            )
        assert info["n_groups"] == 3
        assert info["n_groups_submitted"] == 2

    def test_a_basis_readout_says_it_has_no_observable(self, make_dummy_simulator):
        """A computational-basis readout has nothing to partition, so group and
        term counts do not apply and a configured strategy describes no work."""
        info = _introspect(
            MeasurementStage(grouping_strategy="qwc"),
            _make_probs_meta(),
            make_dummy_simulator(100),
        )
        assert info["readout"] == "computational basis (no observable)"
        assert "strategy" not in info
        assert "n_groups" not in info
        assert "n_pauli_terms" not in info
        assert "measured_wires" not in info

    def test_a_basis_readout_names_the_wires_it_samples(self, make_dummy_simulator):
        """Two readouts differing only in their wires describe different work."""
        qc = QuantumCircuit(3)
        qc.h(0)
        info = _introspect(
            MeasurementStage(),
            meta_from_circuit(qc, measured_wires=(2, 0)),
            make_dummy_simulator(100),
        )
        assert info["measured_wires"] == (2, 0)

    def test_an_analytic_backend_reports_the_observable_term_count(
        self, dummy_expval_backend
    ):
        info = _introspect(MeasurementStage(), _wide_term_meta(), dummy_expval_backend)
        assert info["n_groups"] == 1
        assert info["n_pauli_terms"] == 3

    def test_reports_the_full_budget_without_a_shot_distribution(
        self, make_dummy_simulator
    ):
        info = _introspect(
            MeasurementStage(), _make_three_group_meta(), make_dummy_simulator(1000)
        )
        assert info["shots_per_circuit"] == 1000
        assert "shots_per_group_range" not in info


class TestMeasurementStageShotDistributionBackendExpval:
    """Spec: shot_distribution vs. expval-capable backends."""

    def test_shot_distribution_does_not_defeat_the_analytic_path(
        self, dummy_expval_backend
    ):
        """qwc + expval-supporting backend still promotes to _backend_expval.

        Suppressing the promotion would buy a recorded allocation at the price of
        exactness: the observable would be split into groups and sampled, making a
        result the backend can compute exactly shot-noisy instead. ``expand`` warns
        that the allocation has no effect.
        """
        env = PipelineEnv(backend=dummy_expval_backend)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(),
            grouping_strategy="qwc",
            shot_distribution="uniform",
        )
        with pytest.warns(
            UserWarning, match=_analytic_allocation_message(dummy_expval_backend)
        ):
            trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)
        token = next(t for t in trace.stage_tokens if isinstance(t, MeasurementToken))
        assert token.effective_strategy == BACKEND_EXPVAL
        assert "ham_ops" in trace.env_artifacts
        # No allocation to record: the analytic path submits one circuit, not groups.
        assert "per_group_shots" not in trace.env_artifacts

    def test_shot_distribution_keeps_expectation_values_exact(
        self, qp, default_test_simulator
    ):
        """End-to-end: the same parameters must give the same energy every time.

        Suppressing the analytic promotion made a repeated evaluation of one
        parameter vector return a different energy each call — millihartree-scale
        noise on a value the backend can compute exactly.
        """
        molecule = qp.qchem.Molecule(
            symbols=["H", "H"],
            coordinates=np.array([(0.0, 0.0, -0.6614), (0.0, 0.0, 0.6614)]),
        )
        vqe = VQE(
            MolecularProblem.from_molecule(molecule),
            ansatz=HartreeFockAnsatz(),
            n_layers=1,
            backend=default_test_simulator,
            optimizer=SPSAOptimizer(),
            shot_distribution="weighted",
        )
        params = np.zeros(vqe.n_params)
        with pytest.warns(
            UserWarning, match=_analytic_allocation_message(default_test_simulator)
        ):
            energies = [vqe.evaluate(params, vqe.cost_preprocessor()) for _ in range(3)]
        flattened = [float(np.ravel(list(e.values()))[0]) for e in energies]
        assert flattened[0] == flattened[1] == flattened[2]

    def test_an_allocation_that_starves_every_group_fails_loudly(
        self, make_sampling_env
    ):
        """An all-zero allocation leaves nothing to submit. Emitting the unmeasured
        spec circuit instead previewed as a plausible one-circuit cost and then died
        at execution with a message about missing measurement QASM."""
        env = make_sampling_env(300)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(),
            grouping_strategy="qwc",
            shot_distribution=lambda norms, total: [0] * len(norms),
        )
        # Budget drift and each dropped group warn separately.
        with (
            pytest.warns(
                UserWarning,
                match=exact_match(
                    "Custom shot distribution returned values summing to 0 "
                    "(truncated to 0), which does not equal total_shots=300. "
                    "Return integer values that sum to total_shots to avoid "
                    "budget drift."
                ),
            ),
            pytest.warns(
                UserWarning, match=_dropped_groups_message("3/3", "11.1", "100.00%")
            ),
            pytest.raises(
                ValueError,
                match=exact_match(
                    "shot_distribution assigned zero shots to every measurement "
                    "group of '(('spec', 'circ'),)', so no circuit can be "
                    "submitted. Raise the backend's shot count or use an "
                    "allocation that keeps at least one group."
                ),
            ),
        ):
            pipeline.run_forward_pass(initial_spec="ignored", env=env)

    def test_shot_distribution_on_qwc_counts_backend(self, make_sampling_env):
        """qwc + sampling backend honours per_group_shots and skips ham_ops."""
        env = make_sampling_env(300)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(),
            grouping_strategy="qwc",
            shot_distribution="uniform",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)
        assert "per_group_shots" in trace.env_artifacts
        assert "ham_ops" not in trace.env_artifacts


def test_callable_strategy(make_sampling_env):
    """Spec: shot_distribution accepts a callable for custom allocation."""

    def custom(norms, total):
        # Allocate everything to the first group.
        return [total] + [0] * (len(norms) - 1)

    env = make_sampling_env(500)
    pipeline = build_measurement_pipeline(
        _make_three_group_meta(), shot_distribution=custom
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

    per_group = trace.env_artifacts["per_group_shots"][(("spec", "circ"),)]
    assert per_group == {0: 500}


class TestMeasurementStageShotDistributionReproducibility:
    """Spec: weighted_random uses env.rng so seeded VQAs reproduce allocations."""

    def test_seeded_rng_produces_identical_allocations(self, make_dummy_simulator):
        backend = make_dummy_simulator(10000)
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        pipeline_a = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="weighted_random"
        )
        pipeline_b = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="weighted_random"
        )
        env_a = PipelineEnv(backend=backend, rng=rng_a)
        env_b = PipelineEnv(backend=backend, rng=rng_b)
        trace_a = pipeline_a.run_forward_pass(initial_spec="ignored", env=env_a)
        trace_b = pipeline_b.run_forward_pass(initial_spec="ignored", env=env_b)
        assert (
            trace_a.env_artifacts["per_group_shots"]
            == trace_b.env_artifacts["per_group_shots"]
        )

    def test_unseeded_rng_can_drift_between_pipelines(self, make_dummy_simulator):
        """Sanity check: without an env.rng, allocations CAN differ — proving
        that the seeded test above is actually exercising the rng plumbing
        (rather than just hitting a deterministic code path)."""
        backend = make_dummy_simulator(10000)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="weighted_random"
        )
        # No explicit rng -> falls back to a fresh default_rng each call.
        env_a = PipelineEnv(backend=backend)
        env_b = PipelineEnv(backend=backend)
        trace_a = pipeline.run_forward_pass(initial_spec="ignored", env=env_a)
        # weighted_random is volatile, so the second run recomputes its
        # allocation (the cached prefix stops at the volatile stage).
        trace_b = pipeline.run_forward_pass(initial_spec="ignored", env=env_b)
        # We can't assert inequality strictly (multinomial may collide), but
        # the shape and keys should match.
        assert (
            trace_a.env_artifacts["per_group_shots"].keys()
            == trace_b.env_artifacts["per_group_shots"].keys()
        )


def test_two_specs_both_get_their_own_allocations(make_sampling_env):
    """Use a custom spec stage emitting two distinct spec batch keys."""

    meta_a = _make_three_group_meta()
    meta_b = _multi_term_qwc_meta()  # 2 groups

    class TwoSpecStage(SpecStage[str]):
        def __init__(self):
            super().__init__(name=type(self).__name__)

        def expand(self, items, env):
            batch: MetaCircuitBatch = {
                (("spec", "a"),): meta_a,
                (("spec", "b"),): meta_b,
            }
            return StageOutput(batch=batch)

    env = make_sampling_env(1000)
    pipeline = CircuitPipeline(
        stages=[TwoSpecStage(), MeasurementStage(shot_distribution="weighted")],
    )
    trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)

    per_group = trace.env_artifacts["per_group_shots"]
    assert (("spec", "a"),) in per_group
    assert (("spec", "b"),) in per_group
    # Each spec independently sums to 1000.
    assert sum(per_group[(("spec", "a"),)].values()) == 1000
    assert sum(per_group[(("spec", "b"),)].values()) == 1000


class TestMeasurementStageShotDistributionPipelineRerun:
    """Spec: re-running the pipeline doesn't accumulate stale per_group_shots."""

    def test_per_group_shots_replaced_on_rerun(self, make_dummy_simulator):
        """Re-running on a fresh env should populate per_group_shots, whether
        the allocation is served from cache (deterministic strategies) or
        recomputed (random strategies)."""
        backend = make_dummy_simulator(300)
        env = PipelineEnv(backend=backend)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="uniform"
        )
        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)
        first = dict(trace.env_artifacts["per_group_shots"])

        env2 = PipelineEnv(backend=backend)
        trace2 = pipeline.run_forward_pass(initial_spec="ignored", env=env2)
        second = dict(trace2.env_artifacts["per_group_shots"])
        assert first == second

    def test_shots_change_between_runs_picked_up(self, make_dummy_simulator):
        """Bumping backend.shots between runs should produce a NEW allocation,
        not restore the cached one. Cache invalidation comes from
        ``MeasurementStage.cache_key`` seeing the new shot count."""
        backend = make_dummy_simulator(300)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="uniform"
        )
        env_a = PipelineEnv(backend=backend)
        trace_a = pipeline.run_forward_pass(initial_spec="ignored", env=env_a)
        first = dict(trace_a.env_artifacts["per_group_shots"][(("spec", "circ"),)])
        assert sum(first.values()) == 300

        # Bump the backend's shot count and re-run — allocation must follow.
        backend._shots = 600
        env_b = PipelineEnv(backend=backend)
        trace_b = pipeline.run_forward_pass(initial_spec="ignored", env=env_b)
        second = dict(trace_b.env_artifacts["per_group_shots"][(("spec", "circ"),)])
        assert sum(second.values()) == 600

    def test_only_random_strategies_are_volatile(self):
        assert MeasurementStage().volatile is False
        assert MeasurementStage(shot_distribution="uniform").volatile is False
        assert MeasurementStage(shot_distribution="weighted").volatile is False
        assert MeasurementStage(shot_distribution="weighted_random").volatile is True
        assert (
            MeasurementStage(shot_distribution=lambda *a, **kw: None).volatile is True
        )

    def test_switching_to_an_analytic_backend_re_expands(
        self, make_sampling_env, dummy_expval_backend
    ):
        pipeline = build_measurement_pipeline(_make_three_group_meta())

        sampled = pipeline.run_forward_pass("ignored", make_sampling_env(300))
        analytic = pipeline.run_forward_pass(
            "ignored", PipelineEnv(backend=dummy_expval_backend)
        )

        assert sampled.stage_tokens[1].effective_strategy == "qwc"
        assert analytic.stage_tokens[1].effective_strategy == BACKEND_EXPVAL

    def test_cache_key_extras_track_backend_shots(self, dummy_simulator):
        env = PipelineEnv(backend=dummy_simulator)
        none_stage = MeasurementStage()
        uniform_stage = MeasurementStage(shot_distribution="uniform")
        weighted_stage = MeasurementStage(shot_distribution="weighted")

        is_analytic = dummy_simulator.supports_expval
        assert none_stage.cache_key_extras(env) == (is_analytic,)
        assert uniform_stage.cache_key_extras(env) == (
            is_analytic,
            dummy_simulator.shots,
        )
        assert weighted_stage.cache_key_extras(env) == (
            is_analytic,
            dummy_simulator.shots,
        )

    def test_disable_then_run_clears_artifact(self, make_dummy_simulator):
        """If MeasurementStage runs once with shot_distribution and then a fresh
        env runs WITHOUT, per_group_shots should not appear."""

        backend = make_dummy_simulator(300)
        env_with = PipelineEnv(backend=backend)
        pipeline_with = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="uniform"
        )
        trace_with = pipeline_with.run_forward_pass(
            initial_spec="ignored", env=env_with
        )
        assert "per_group_shots" in trace_with.env_artifacts

        env_without = PipelineEnv(backend=backend)
        pipeline_without = build_measurement_pipeline(_make_three_group_meta())
        trace_without = pipeline_without.run_forward_pass(
            initial_spec="ignored", env=env_without
        )
        assert "per_group_shots" not in trace_without.env_artifacts


# --------------------------------------------------------------------------- #
# Multi-observable (tuple) MetaCircuit handling
# --------------------------------------------------------------------------- #


class TestPlanGroupShotsHelper:
    """The shot plan is determined entirely by its explicit inputs."""

    def test_returns_full_indices_when_disabled(self, make_sampling_env):
        meta = _make_three_group_meta()
        groups, partition, _, _ = _compute_measurement_groups(
            meta.observable, "qwc", meta.n_qubits
        )
        env = make_sampling_env(100)

        plan = _plan_group_shots(
            "spec_x",
            meta.observable[0],
            groups,
            partition,
            env,
            shot_distribution=None,
        )
        assert plan.surviving_indices == list(range(len(groups)))
        assert plan.missing_group_results == {}
        assert plan.shots_by_group is None

    def test_returns_per_spec_shots_when_enabled(self, make_sampling_env):
        meta = _make_three_group_meta()
        groups, partition, _, _ = _compute_measurement_groups(
            meta.observable, "qwc", meta.n_qubits
        )
        env = make_sampling_env(300)

        plan = _plan_group_shots(
            "spec_x",
            meta.observable[0],
            groups,
            partition,
            env,
            shot_distribution="uniform",
        )
        assert plan.surviving_indices == [0, 1, 2]
        assert plan.missing_group_results == {}
        assert plan.shots_by_group == {0: 100, 1: 100, 2: 100}
        assert plan.term_weights_by_group == {}
        assert not plan.is_selection_random

    @pytest.mark.parametrize(
        "coeffs, expected",
        [
            ((0.0, 0.0, 0.0), [1 / 3, 1 / 3, 1 / 3]),
            ((0.3, -0.1, 0.1), [0.6, 0.2, 0.2]),
        ],
        ids=["all-zero-norms-uniform", "sub-unit-total-proportional"],
    )
    def test_weighted_random_selection_probabilities(
        self, make_sampling_env, coeffs, expected
    ):
        meta = _make_three_group_meta(coeffs)
        groups, partition, _, _ = _compute_measurement_groups(
            meta.observable, "qwc", meta.n_qubits
        )
        env = make_sampling_env(300, seed=7)

        plan = _plan_group_shots(
            "spec_x",
            meta.observable[0],
            groups,
            partition,
            env,
            shot_distribution="weighted_random",
        )

        assert plan.is_selection_random
        for idx, shots in plan.shots_by_group.items():
            assert plan.scales_by_group[idx] == pytest.approx(shots / 300)
        for idx, indices in enumerate(partition):
            np.testing.assert_allclose(
                plan.term_weights_by_group[idx],
                np.full(len(indices), 1 / expected[idx]),
            )

    def test_drops_zero_shot_groups(self, make_sampling_env):
        meta = _make_three_group_meta()  # norms 10:1:0.1
        groups, partition, _, _ = _compute_measurement_groups(
            meta.observable, "qwc", meta.n_qubits
        )
        env = make_sampling_env(11)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plan = _plan_group_shots(
                "spec_x",
                meta.observable[0],
                groups,
                partition,
                env,
                shot_distribution="weighted",
            )
        assert 2 not in plan.shots_by_group
        assert plan.missing_group_results == {2: {0: 0.0}}
        assert plan.surviving_indices == [0, 1]


@pytest.mark.parametrize(
    ("group_results", "expected"),
    [
        pytest.param(
            {0: {0: 0.4}, 1: {0: 0.1, 1: 0.5}},
            {0: {0: 0.25 * 4.0 * 0.4}, 1: {0: 0.5 * 3.0 * 0.1, 1: 0.5 * 2.0 * 0.5}},
            id="measured",
        ),
        pytest.param(
            {1: {0: 0.1, 1: 0.5}},
            {0: {0: 0.0}, 1: {0: 0.5 * 3.0 * 0.1, 1: 0.5 * 2.0 * 0.5}},
            id="missing-group-unweighted",
        ),
    ],
)
def test_group_shot_plan_scales_each_term_by_its_weight(group_results, expected):
    plan = _GroupShotPlan(
        surviving_indices=[0, 1],
        shots_by_group={0: 1, 1: 2},
        missing_group_results={0: {0: 0.0}},
        scales_by_group={0: 0.25, 1: 0.5},
        term_weights_by_group={0: np.array([4.0]), 1: np.array([3.0, 2.0])},
    )
    result = _apply_group_shot_plan(group_results, plan)
    assert result.keys() == expected.keys()
    for group_idx, value in expected.items():
        assert result[group_idx] == pytest.approx(value)


def _tuple_observable_meta() -> MetaCircuit:
    """Two-qubit Bell circuit with a tuple of two QWC observables."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        observable=(
            SparsePauliOp.from_list([("IZ", 1.0)]),
            SparsePauliOp.from_list([("ZZ", 1.0)]),
        ),
    )


@pytest.mark.filterwarnings("ignore:shot_distribution is set but backend")
class TestMeasurementStageTupleObservable:
    """When ``meta.observable`` is a tuple of SparsePauliOps the stage takes
    the multi-observable union-grouping path and emits a list[float]."""

    def test_tuple_observable_yields_list_of_floats(self, default_test_simulator):
        env = PipelineEnv(backend=default_test_simulator)
        pipeline = build_measurement_pipeline(_tuple_observable_meta())
        reduced = pipeline.run(initial_spec="ignored", env=env)
        out = reduced[(("spec", "circ"),)]
        assert isinstance(out, list)
        assert len(out) == 2
        # Bell state |00>+|11>: <Z(0)>=0, <Z(0)Z(1)>=1.
        # IZ has Z on qubit 0 (qiskit little-endian); ZZ is Z on both qubits.
        assert out[0] == pytest.approx(0.0, abs=1e-9)
        assert out[1] == pytest.approx(1.0, abs=1e-9)

    @pytest.mark.parametrize("grouping_strategy", ["qwc", "default", "wires", None])
    def test_tuple_observable_uses_backend_expval(
        self, dummy_expval_backend, grouping_strategy
    ):
        """On an expval-supporting backend every grouping hands a multi-observable
        tuple to the backend: every observable is evaluated analytically in one
        pass, so ``ham_ops`` lands in the artifacts."""
        env = PipelineEnv(backend=dummy_expval_backend)
        pipeline = build_measurement_pipeline(
            _tuple_observable_meta(), grouping_strategy=grouping_strategy
        )
        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)
        assert trace.stage_tokens[1].effective_strategy == BACKEND_EXPVAL
        assert "ham_ops" in trace.env_artifacts

    def test_differing_observables_keep_their_grouping(self, dummy_expval_backend):
        """The analytic path shares one ``ham_ops``, so a batch whose circuits
        measure different observables keeps the configured grouping."""
        circuits = [
            _make_shadow_meta(SparsePauliOp.from_list([(label, 1.0)]))
            for label in ("ZZI", "XIX")
        ]
        pipeline = CircuitPipeline(
            stages=[CircuitSpecStage(), MeasurementStage(grouping_strategy="wires")]
        )

        trace = pipeline.run_forward_pass(
            initial_spec=circuits, env=PipelineEnv(backend=dummy_expval_backend)
        )

        assert trace.stage_tokens[1].effective_strategy == "wires"
        assert "ham_ops" not in trace.env_artifacts

    def test_shot_distribution_with_tuple_works(self, make_sampling_env):
        """Adaptive shot allocation operates on the union L1 norm and is
        well-defined for any tuple length."""
        env = make_sampling_env(100)
        pipeline = build_measurement_pipeline(
            _tuple_observable_meta(), shot_distribution="uniform"
        )
        # No raise: the union has well-defined coefficients for shot weighting.
        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)
        assert "per_group_shots" in trace.env_artifacts

    def test_shot_distribution_with_sign_canceling_observables(self, make_sampling_env):
        """Sign-canceling observables must not zero out shot allocation on the
        shared Pauli — the union uses absolute coefficients."""
        qc = QuantumCircuit(1)
        qc.h(0)
        meta = MetaCircuit(
            circuit_bodies=(((), circuit_to_dag(qc)),),
            observable=(
                SparsePauliOp("Z"),
                -SparsePauliOp("Z"),
            ),
        )
        env = make_sampling_env(200)
        pipeline = build_measurement_pipeline(meta, shot_distribution="weighted")
        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)
        per_group_shots = trace.env_artifacts["per_group_shots"]
        spec_key = (("spec", "circ"),)
        shots = per_group_shots[spec_key]
        assert all(n > 0 for n in shots.values()), (
            f"sign-canceling observables zeroed out shot allocation: {shots}"
        )

    def test_sign_canceling_observables_full_reduce_preserves_signs(
        self, default_test_simulator
    ):
        """End-to-end reduce: ``+Z`` and ``-Z`` share one measurement group
        and must come back as ``[+v, -v]`` — not ``[+v, +v]`` or ``[0, 0]``."""
        qc = QuantumCircuit(1)
        qc.h(0)
        meta = MetaCircuit(
            circuit_bodies=(((), circuit_to_dag(qc)),),
            observable=(
                SparsePauliOp("Z"),
                -SparsePauliOp("Z"),
            ),
        )
        env = PipelineEnv(backend=default_test_simulator)
        pipeline = build_measurement_pipeline(meta, shot_distribution="weighted")
        reduced = pipeline.run(initial_spec="ignored", env=env)
        out = reduced[(("spec", "circ"),)]
        assert isinstance(out, list)
        assert len(out) == 2
        # H|0> gives <Z> = 0 in expectation; with finite shots there's noise.
        # The key invariant: out[1] == -out[0] regardless of the measured value.
        assert out[1] == pytest.approx(-out[0], abs=1e-9)


def _make_expval_meta():
    """Two Hadamards carrying ``0.5*Z0 + 0.3*Z1`` as the observable."""
    return meta_with_observable(SparsePauliOp.from_list([("IZ", 0.5), ("ZI", 0.3)]))


def _make_probs_meta():
    """One Hadamard read out in the computational basis (no observable)."""
    qc = QuantumCircuit(1)
    qc.h(0)
    return meta_from_circuit(qc, measured_wires=(0,))


class TestHamOpsExpvalBackend:
    """MeasurementStage with expval backend sets ham_ops and unpacks results."""

    def test_expand_sets_env_artifacts_ham_ops(self):
        expval_spy = ExpvalBackendSpy()
        env = PipelineEnv(backend=expval_spy)
        pipeline = build_measurement_pipeline(_make_expval_meta())
        trace = pipeline.run_forward_pass(initial_spec="x", env=env)
        assert "ham_ops" in trace.env_artifacts
        terms = trace.env_artifacts["ham_ops"].split(";")
        assert len(terms) == 2
        assert "ZI" in terms
        assert "IZ" in terms

    def test_execute_fn_passes_ham_ops_to_backend(self):
        expval_spy = ExpvalBackendSpy()
        env = PipelineEnv(backend=expval_spy)
        pipeline = build_measurement_pipeline(_make_expval_meta())
        pipeline.run(initial_spec="x", env=env)
        assert expval_spy.last_ham_ops is not None
        assert "ZI" in expval_spy.last_ham_ops
        assert "IZ" in expval_spy.last_ham_ops

    def test_reduce_unpacks_pauli_dict_to_per_obs_list(self):
        expval_spy = ExpvalBackendSpy()
        env = PipelineEnv(backend=expval_spy)
        pipeline = build_measurement_pipeline(_make_expval_meta())
        result = pipeline.run(initial_spec="x", env=env)
        assert len(result) == 1
        value = next(iter(result.values()))
        assert isinstance(value, list)
        assert len(value) == 1
        assert isinstance(value[0], (int, float))

    def test_ham_ops_not_set_for_shots_backend(self):
        shots_spy = ShotsBackendSpy(shots=100)
        env = PipelineEnv(backend=shots_spy)
        pipeline = build_measurement_pipeline(_make_expval_meta())
        trace = pipeline.run_forward_pass(initial_spec="x", env=env)
        assert "ham_ops" not in trace.env_artifacts


class TestProbsMeasurementReduce:
    """MeasurementStage with probs() converts counts → probability dicts."""

    def test_probs_pipeline_returns_probability_dict(self):
        shots_spy = ShotsBackendSpy(shots=100)
        env = PipelineEnv(backend=shots_spy)
        pipeline = build_measurement_pipeline(_make_probs_meta())
        result = pipeline.run(initial_spec="x", env=env)
        assert len(result) == 1
        probs = next(iter(result.values()))
        assert isinstance(probs, dict)
        assert abs(sum(probs.values()) - 1.0) < 1e-9
        for bitstring in probs:
            assert len(bitstring) == 1

    def test_probs_are_normalised_by_shots(self):
        shots_spy = ShotsBackendSpy(shots=100)
        env = PipelineEnv(backend=shots_spy)
        pipeline = build_measurement_pipeline(_make_probs_meta())
        result = pipeline.run(initial_spec="x", env=env)
        probs = next(iter(result.values()))
        assert probs.get("0") == 0.8
        assert probs.get("1") == 0.2


class TestMeasurementStageEstimatorSamples:
    def test_estimator_sampling_is_volatile_for_its_environment(
        self, make_sampling_env
    ):
        stage = MeasurementStage()
        env = make_sampling_env(100, estimator_samples=_EstimatorSamplePlan((8,)))

        assert stage.volatile is False
        assert stage.is_volatile_for(env) is True

    def test_end_to_end_per_set_budgets_and_identity_offset(self):
        backend = RecordingBackend(shots=100, backend_jobs=3)
        env = PipelineEnv(
            backend=backend,
            param_sets=np.array([[0.0], [np.pi]]),
            estimator_samples=_EstimatorSamplePlan((2, 8)),
            rng=np.random.default_rng(4),
            collect_variance=True,
        )
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=_parametric_identity_offset_meta()),
                MeasurementStage(),
                ParameterBindingStage(),
            ]
        )

        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)
        node = get_first_node(trace)
        assert {str(pauli) for group in node.measurement_groups for pauli in group} == {
            "Z"
        }

        result = pipeline.run(initial_spec="ignored", env=env)

        assert result[(("spec", "circ"), ("param_set", 0))] == pytest.approx([3.0])
        assert result[(("spec", "circ"), ("param_set", 1))] == pytest.approx([3.0])
        assert backend.last_kwargs["shot_groups"] == [[0, 1, 2], [1, 2, 8]]
        assert env.artifacts["estimator_samples_requested"] == 10
        assert env.artifacts["device_shots"] == 10
        assert env.artifacts["backend_jobs"] == 3
        assert env.artifacts["cost_variance"] == {
            (("spec", "circ"), ("param_set", 0)): pytest.approx(0.0),
            (("spec", "circ"), ("param_set", 1)): pytest.approx(0.0),
        }

    @pytest.mark.parametrize(
        "binding_first", [True, False], ids=["early-binding", "late-binding"]
    )
    def test_each_parameter_set_reduces_from_its_own_budgeted_row(self, binding_first):
        """The backend reads <Z> as +1 at parameter set 0 and -1 elsewhere, so the
        identity offset of 2 gives 3 and 1, however the budgets were drawn."""
        env = PipelineEnv(
            backend=ParityBackend(shots=100),
            param_sets=np.array([[0.0], [np.pi]]),
            estimator_samples=_EstimatorSamplePlan((2, 8)),
            rng=np.random.default_rng(4),
        )

        result = CircuitPipeline(stages=_build_binding_stages(binding_first)).run(
            "ignored", env
        )

        assert result == {
            (("spec", "circ"), ("param_set", 0)): pytest.approx([3.0]),
            (("spec", "circ"), ("param_set", 1)): pytest.approx([1.0]),
        }

    @pytest.mark.parametrize(
        "binding_first", [True, False], ids=["early-binding", "late-binding"]
    )
    def test_each_parameter_set_variance_comes_from_its_own_samples(
        self, binding_first
    ):
        """Balanced Z outcomes over each set's 2 and 8 samples give the sample
        variance over the sample count: 2/2 and (8/7)/8."""

        def balanced_counts(trace, env):
            return {
                branch_key: dict.fromkeys(
                    ("0", "1"), (1, 4)[dict(branch_key)[PARAM_SET_AXIS]]
                )
                for branch_key in batch_lineage(trace.final_batch, 2).values()
            }

        env = PipelineEnv(
            backend=RecordingBackend(shots=100),
            param_sets=np.array([[0.0], [np.pi]]),
            estimator_samples=_EstimatorSamplePlan((2, 8)),
            rng=np.random.default_rng(4),
            collect_variance=True,
        )

        CircuitPipeline(stages=_build_binding_stages(binding_first)).run(
            "ignored", env, execute_fn=balanced_counts
        )

        assert env.artifacts["cost_variance"] == {
            (("spec", "circ"), ("param_set", 0)): pytest.approx(1.0),
            (("spec", "circ"), ("param_set", 1)): pytest.approx(1 / 7),
        }

    def test_reduce_picks_the_plan_of_the_groups_parameter_set(
        self, dummy_expval_backend
    ):
        plans = tuple(
            _GroupShotPlan(
                surviving_indices=[0],
                shots_by_group={0: 1},
                scales_by_group={0: scale},
            )
            for scale in (0.5, 2.0)
        )
        entry = _MeasuredItem(lambda groups: [groups[0][0]], (0.0,), plans)
        env = PipelineEnv(backend=dummy_expval_backend)

        values = []
        for index in (0, 1):
            env.param_set_index = index
            values.append(MeasurementStage().reduce({0: {0: 1.0}}, env, entry))

        assert values == [[0.5], [2.0]]

    def test_reduce_without_a_parameter_set_refuses_per_set_plans(
        self, dummy_expval_backend
    ):
        entry = _MeasuredItem(lambda groups: [0.0], (0.0,), (None, None))

        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "Estimator budgets draw one plan per parameter set, but the group "
                "being reduced belongs to none."
            ),
        ):
            MeasurementStage().reduce(
                {0: {0: 1.0}}, PipelineEnv(backend=dummy_expval_backend), entry
            )

    def test_a_plain_run_after_estimator_sampling_measures_afresh(self):
        """The sampled plan is cached too; a plain run on the same pipeline must
        not reuse it and spend the sampled budget instead of the backend's shots."""
        param_sets = np.array([[0.0], [np.pi]])

        def build_pipeline():
            return CircuitPipeline(
                stages=[
                    DummySpecStage(meta=_parametric_identity_offset_meta()),
                    MeasurementStage(),
                    ParameterBindingStage(),
                ]
            )

        def plain_env():
            return PipelineEnv(
                backend=RecordingBackend(shots=100), param_sets=param_sets
            )

        fresh = plain_env()
        build_pipeline().run(initial_spec="ignored", env=fresh)

        pipeline = build_pipeline()
        pipeline.run(
            initial_spec="ignored",
            env=PipelineEnv(
                backend=RecordingBackend(shots=100),
                param_sets=param_sets,
                estimator_samples=_EstimatorSamplePlan((2, 8)),
                rng=np.random.default_rng(4),
            ),
        )
        after = plain_env()
        pipeline.run(initial_spec="ignored", env=after)

        assert after.artifacts["device_shots"] == fresh.artifacts["device_shots"]
        assert "estimator_samples_requested" not in after.artifacts

    def test_an_identity_only_observable_draws_no_sample(self):
        backend = RecordingBackend(shots=100)
        env = PipelineEnv(
            backend=backend,
            param_sets=np.array([[0.0], [np.pi]]),
            estimator_samples=_EstimatorSamplePlan((2, 8)),
            rng=np.random.default_rng(4),
        )
        meta = replace(
            _parametric_identity_offset_meta(), observable=SparsePauliOp("I", 2.0)
        )
        pipeline = CircuitPipeline(
            stages=[
                DummySpecStage(meta=meta),
                MeasurementStage(),
                ParameterBindingStage(),
            ]
        )

        result = pipeline.run(initial_spec="ignored", env=env)

        assert result[(("spec", "circ"), ("param_set", 0))] == [2.0]
        assert result[(("spec", "circ"), ("param_set", 1))] == [2.0]
        assert backend.last_circuits is None

    def test_a_constant_node_beside_a_measured_one_draws_no_sample(self):
        backend = RecordingBackend(shots=100)
        env = PipelineEnv(
            backend=backend,
            param_sets=np.array([[0.0], [np.pi]]),
            estimator_samples=_EstimatorSamplePlan((2, 8)),
            rng=np.random.default_rng(4),
        )
        measured = _parametric_identity_offset_meta()
        pipeline = CircuitPipeline(
            stages=[CircuitSpecStage(), MeasurementStage(), ParameterBindingStage()]
        )

        result = pipeline.run(
            {
                "constant": replace(measured, observable=SparsePauliOp("I", 5.0)),
                "measured": measured,
            },
            env,
        )

        assert result == {
            (("param_set", 0),): [[5.0], pytest.approx([3.0])],
            (("param_set", 1),): [[5.0], pytest.approx([3.0])],
        }
        assert sorted(backend.last_circuits) == [
            "circuit:measured/param_set:0/obs_group:0",
            "circuit:measured/param_set:1/obs_group:0",
        ]
        assert backend.last_kwargs["shot_groups"] == [[0, 1, 2], [1, 2, 8]]
        assert env.artifacts["estimator_samples_requested"] == 10
        assert env.artifacts["device_shots"] == 10

    def test_scalar_budget_is_allocated_for_each_parameter_set(self, make_sampling_env):
        env = _make_estimator_env(make_sampling_env, (8, 8), seed=7)
        stage = MeasurementStage()
        pipeline = CircuitPipeline(
            stages=[DummySpecStage(meta=_make_three_group_meta()), stage]
        )

        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)
        allocation = trace.env_artifacts["per_param_group_shots"]
        per_param = allocation[(("spec", "circ"),)]
        info = stage.introspect(trace.final_batch, env, trace.stage_tokens[1])

        assert set(per_param) == {0, 1}
        assert sum(per_param[0].values()) == 8
        assert sum(per_param[1].values()) == 8
        assert info["estimator_samples_per_param_set"] == [8, 8]
        assert info["device_shots"] == 16

    def test_per_set_budgets_keep_union_of_sampled_groups(self, make_sampling_env):
        env = _make_estimator_env(make_sampling_env, (1, 32), seed=11)
        pipeline = build_measurement_pipeline(_make_three_group_meta())

        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)
        node = get_first_node(trace)
        allocation = node.group_shots

        assert allocation is not None and len(allocation) == 2
        expected_groups = set(allocation[0]) | set(allocation[1])
        assert {
            value
            for tag, _ in node.measurement_qasms
            for axis, value in tag
            if axis == OBS_GROUP_AXIS
        } == expected_groups

    @pytest.mark.parametrize("shot_distribution", ["uniform", "weighted"])
    def test_rejects_competing_distribution_strategy(
        self, make_sampling_env, shot_distribution
    ):
        env = _make_estimator_env(make_sampling_env, (8,))
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution=shot_distribution
        )

        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "Random estimator sampling draws its own allocation and cannot be "
                f"combined with shot_distribution={shot_distribution!r}."
            ),
        ):
            pipeline.run_forward_pass(initial_spec="ignored", env=env)

    def test_rejects_analytic_backend(self, dummy_expval_backend):
        env = PipelineEnv(
            backend=dummy_expval_backend,
            param_sets=np.zeros((1, 1)),
            estimator_samples=_EstimatorSamplePlan((8,)),
        )
        pipeline = build_measurement_pipeline(_make_three_group_meta())

        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "Random estimator sampling requires a sampling backend; "
                f"{type(dummy_expval_backend).__name__} computes expectation "
                "values analytically and does not consume shots."
            ),
        ):
            pipeline.run_forward_pass(initial_spec="ignored", env=env)


def _make_shadow_meta(observable=None) -> MetaCircuit:
    """Entangled three-qubit state with two observables that carry identity terms."""
    qc = QuantumCircuit(3)
    qc.ry(0.7, 0)
    qc.rx(1.1, 1)
    qc.cx(0, 1)
    qc.ry(-0.4, 2)
    qc.cx(1, 2)
    qc.h(0)
    if observable is None:
        observable = (
            SparsePauliOp.from_list(
                [("ZZI", 0.8), ("XIX", -0.5), ("IYY", 0.3), ("III", 1.5)]
            ),
            SparsePauliOp.from_list([("XXX", 0.6), ("IZI", -0.7), ("III", -0.2)]),
        )
    return meta_from_circuit(qc, observable=observable)


_EACH_RANDOM_SHADOW_STRATEGY = pytest.mark.parametrize(
    "strategy", ["shadows", "biased_shadows"]
)
_EACH_SHADOW_STRATEGY = pytest.mark.parametrize(
    "strategy", ["shadows", "biased_shadows", "derandomised_shadows"]
)


class TestMeasurementStageShadows:
    def test_groups_are_basis_covers_with_identity_split_off(self, make_sampling_env):
        env = make_sampling_env(300, seed=2)
        stage = MeasurementStage(grouping_strategy="shadows")
        pipeline = CircuitPipeline(
            stages=[DummySpecStage(meta=_make_shadow_meta()), stage]
        )

        trace = pipeline.run_forward_pass(initial_spec="ignored", env=env)
        token = trace.stage_tokens[1]
        node = get_first_node(trace)
        (plan,) = _shot_plans(token)
        info = stage.introspect(trace.final_batch, env, token)

        assert stage.is_volatile_for(env)
        (allocation,) = node.group_shots
        assert sum(allocation.values()) + plan.empty_draws == 300
        assert plan.is_selection_random
        assert next(iter(token.values())).constant_offsets == (1.5, -0.2)
        labels = {label for group in node.measurement_groups for label in group}
        assert "III" not in labels
        assert info["n_pauli_terms"] == len(labels)
        assert info["snapshots"] == 300
        assert info["empty_snapshots"] == plan.empty_draws
        for idx, group in enumerate(node.measurement_groups):
            for qubit in range(3):
                assert len({label[qubit] for label in group} - {"I"}) <= 1
            np.testing.assert_allclose(
                plan.term_weights_by_group[idx],
                [3.0 ** sum(c != "I" for c in label) for label in group],
            )

    @_EACH_SHADOW_STRATEGY
    def test_estimates_match_exact_expectations(
        self, make_maestro_simulator, make_seeded_sampler, strategy
    ):
        meta = _make_shadow_meta()
        exact = build_measurement_pipeline(meta).run(
            initial_spec="ignored", env=PipelineEnv(backend=make_maestro_simulator())
        )
        sampler = make_seeded_sampler(20_000, 11)

        estimate = build_measurement_pipeline(meta, grouping_strategy=strategy).run(
            initial_spec="ignored",
            env=PipelineEnv(backend=sampler, rng=np.random.default_rng(11)),
        )

        # About five standard deviations of a 20000-snapshot estimate.
        assert estimate.value == pytest.approx(exact.value, abs=0.1)

    @pytest.mark.parametrize(
        "strategy", ["qwc", "shadows", "biased_shadows", "derandomised_shadows"]
    )
    def test_reported_variance_matches_spread_across_draws(
        self, make_seeded_sampler, strategy
    ):
        # Z_q0 = Z_q1 on this state; dropping their covariance halves the variance.
        qc = QuantumCircuit(2)
        qc.ry(1.0, 0)
        qc.cx(0, 1)
        meta = meta_from_circuit(
            qc,
            observable=SparsePauliOp.from_list([("IZ", 1.0), ("ZI", 1.0), ("XX", 0.5)]),
        )
        n_runs = 200
        estimates, variances = [], []
        for seed in range(n_runs):
            # Independent shot noise per run, or the spread understates it.
            sampler = make_seeded_sampler(2000, seed)
            env = PipelineEnv(
                backend=sampler, rng=np.random.default_rng(seed), collect_variance=True
            )
            estimates.append(
                build_measurement_pipeline(meta, grouping_strategy=strategy)
                .run("ignored", env)
                .value
            )
            variances.append(read_cost_variance(env))

        # Four standard errors of a sample variance; dropping the never-submitted
        # empty draws (zero samples) misstates the ratio by about 3x.
        assert np.mean(variances) / np.var(estimates, ddof=1) == pytest.approx(
            1.0, abs=4 * np.sqrt(2 / (n_runs - 1))
        )

    def test_biased_bases_lower_the_variance_of_a_skewed_hamiltonian(
        self, make_seeded_sampler
    ):
        meta = _make_shadow_meta(
            SparsePauliOp.from_list(
                [("ZZZ", 1.0), ("ZZI", 0.8), ("IZZ", 0.6), ("XXX", 0.1)]
            )
        )
        sampler = make_seeded_sampler(4000, 3)
        variances = {}
        for strategy in ("shadows", "biased_shadows"):
            env = PipelineEnv(
                backend=sampler, rng=np.random.default_rng(3), collect_variance=True
            )
            build_measurement_pipeline(meta, grouping_strategy=strategy).run(
                "ignored", env
            )
            variances[strategy] = read_cost_variance(env)

        # Measured about 8x lower; the uniform draws rarely cover ZZZ.
        assert variances["biased_shadows"] < variances["shadows"] / 3

    def test_derandomised_bases_repeat_and_average_each_term_over_its_covers(
        self, make_sampling_env
    ):
        stage = MeasurementStage(grouping_strategy="derandomised_shadows")
        pipeline = CircuitPipeline(
            stages=[DummySpecStage(meta=_make_shadow_meta()), stage]
        )

        traces = [
            pipeline.run_forward_pass(
                "ignored",
                make_sampling_env(60, seed=seed),
            )
            for seed in (0, 1)
        ]
        nodes = [get_first_node(trace) for trace in traces]
        (plan,) = _shot_plans(traces[0].stage_tokens[1])

        assert not stage.volatile
        assert not plan.is_selection_random
        assert nodes[0].measurement_groups == nodes[1].measurement_groups
        assert nodes[0].group_shots == nodes[1].group_shots
        (allocation,) = nodes[0].group_shots
        assert sum(allocation.values()) == 60
        # Each term's group factors sum to one: the mean over its covering bases.
        factor_sums: dict[str, float] = {}
        for idx, group in enumerate(nodes[0].measurement_groups):
            for label, weight in zip(group, plan.term_weights_by_group[idx]):
                factor_sums[label] = (
                    factor_sums.get(label, 0.0) + plan.scales_by_group[idx] * weight
                )
        assert factor_sums == pytest.approx(dict.fromkeys(factor_sums, 1.0))

    def test_derandomised_bases_warn_about_unmeasured_terms(self, make_sampling_env):
        env = make_sampling_env(1)
        meta = _make_shadow_meta(SparsePauliOp.from_list([("ZZZ", 0.8), ("XXX", -0.5)]))

        with pytest.warns(
            UserWarning,
            match=exact_match(
                "Derandomised shadows measured 1/2 term(s) of spec "
                "(('spec', 'circ'),) in no basis; those terms contribute zero to "
                "the estimate. Raise the shot count to cover them."
            ),
        ):
            build_measurement_pipeline(
                meta, grouping_strategy="derandomised_shadows"
            ).run_forward_pass("ignored", env)

    def test_derandomised_bases_reject_estimator_budgets(self, make_sampling_env):
        env = _make_estimator_env(make_sampling_env, (5, 40))

        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "Random estimator sampling cannot be combined with "
                "grouping_strategy='derandomised_shadows', whose bases are fixed."
            ),
        ):
            build_measurement_pipeline(
                _make_shadow_meta(), grouping_strategy="derandomised_shadows"
            ).run_forward_pass("ignored", env)

    @_EACH_RANDOM_SHADOW_STRATEGY
    def test_estimator_budgets_draw_each_parameter_set(
        self, make_sampling_env, strategy
    ):
        env = _make_estimator_env(make_sampling_env, (5, 40), seed=8)
        meta = _make_shadow_meta(SparsePauliOp.from_list([("ZZI", 0.8), ("XIX", -0.5)]))

        trace = build_measurement_pipeline(
            meta, grouping_strategy=strategy
        ).run_forward_pass("ignored", env)
        node = get_first_node(trace)
        plans = _shot_plans(trace.stage_tokens[1])

        for param_idx, budget in enumerate((5, 40)):
            plan = plans[param_idx]
            drawn = node.group_shots[param_idx]
            assert sum(drawn.values()) + plan.empty_draws == budget
            assert set(plan.missing_group_results) == (
                set(range(len(node.measurement_groups))) - set(drawn)
            )

    @_EACH_RANDOM_SHADOW_STRATEGY
    def test_parameter_set_with_only_empty_draws_still_submits_a_circuit(
        self, make_sampling_env, strategy
    ):
        """Results exist only for submitted circuits, so a parameter set whose
        snapshots all measured nothing runs one zero-weight shot instead."""
        env = _make_estimator_env(make_sampling_env, (1,) * 8, seed=4)
        # Conflicting bases on every qubit: most single draws cover nothing.
        meta = _make_shadow_meta(SparsePauliOp.from_list([("ZZZ", 0.8), ("XXX", -0.5)]))

        trace = build_measurement_pipeline(
            meta, grouping_strategy=strategy
        ).run_forward_pass("ignored", env)
        plans = _shot_plans(trace.stage_tokens[1])

        assert any(not plan.term_weights_by_group[0].any() for plan in plans)
        for plan in plans:
            assert sum(plan.shots_by_group.values()) + plan.empty_draws == 1
            assert plan.shots_by_group

    @_EACH_SHADOW_STRATEGY
    def test_rejects_shot_distribution(self, strategy):
        with pytest.raises(
            ValueError,
            match=exact_match(
                f"shot_distribution cannot be combined with grouping_strategy="
                f"'{strategy}': the shadow measurement bases already decide each "
                "circuit's shots."
            ),
        ):
            MeasurementStage(grouping_strategy=strategy, shot_distribution="weighted")

    @_EACH_SHADOW_STRATEGY
    @pytest.mark.parametrize(
        "override", [ResultFormat.COUNTS, ResultFormat.PROBS], ids=["counts", "probs"]
    )
    def test_rejects_raw_result_formats(self, strategy, override):
        with pytest.raises(
            ValueError,
            match=exact_match(
                f"result_format_override={override!r} cannot be combined with "
                f"grouping_strategy='{strategy}': each shadow circuit measures a "
                "different basis, so their raw outcomes do not form one "
                "distribution."
            ),
        ):
            MeasurementStage(
                grouping_strategy=strategy, result_format_override=override
            )

    @_EACH_SHADOW_STRATEGY
    def test_analytic_backend_computes_the_exact_value_with_a_warning(
        self, dummy_expval_backend, strategy
    ):
        env = PipelineEnv(backend=dummy_expval_backend)

        with pytest.warns(
            UserWarning,
            match=_analytic_backend_message(
                f"grouping_strategy='{strategy}'",
                dummy_expval_backend,
                "the exact result is returned and no shadow is measured",
            ),
        ):
            trace = build_measurement_pipeline(
                _make_shadow_meta(), grouping_strategy=strategy
            ).run_forward_pass("ignored", env)

        assert trace.stage_tokens[1].effective_strategy == BACKEND_EXPVAL

    def test_no_snapshot_measuring_a_term_estimates_the_identity_offset(
        self, make_sampling_env
    ):
        """One snapshot rarely covers ``ZZZ``; when it misses, the estimate is the
        exact identity part plus zero, from one zero-weight circuit."""

        def make_env():
            return make_sampling_env(1, seed=0)

        meta = _make_shadow_meta(SparsePauliOp.from_list([("ZZZ", 1.0), ("III", 0.5)]))
        pipeline = build_measurement_pipeline(meta, grouping_strategy="shadows")

        trace = pipeline.run_forward_pass("ignored", make_env())
        (plan,) = _shot_plans(trace.stage_tokens[1])
        result = pipeline.run("ignored", make_env())

        assert not plan.term_weights_by_group[0].any()
        assert result.value == pytest.approx(0.5)


class TestMeasurementStageIdentityOnlyObservable:
    """An identity-only observable's expectation is its exact constant, so no
    circuit runs for it."""

    @pytest.mark.parametrize(
        "grouping_strategy, shot_distribution",
        [
            ("qwc", None),
            ("wires", None),
            (None, None),
            ("qwc", "weighted"),
            ("shadows", None),
        ],
    )
    def test_sampling_backend_returns_the_constant_without_running(
        self, grouping_strategy, shot_distribution
    ):
        backend = RecordingBackend(shots=100)
        meta = _make_shadow_meta(SparsePauliOp.from_list([("III", 2.0), ("III", 0.5)]))
        pipeline = build_measurement_pipeline(
            meta,
            grouping_strategy=grouping_strategy,
            shot_distribution=shot_distribution,
        )

        result = pipeline.run("ignored", PipelineEnv(backend=backend))

        assert result.value == 2.5
        assert backend.last_circuits is None

    def test_analytic_backend_returns_the_constant_without_running(
        self, dummy_expval_backend, mocker
    ):
        submit = mocker.spy(dummy_expval_backend, "submit_circuits")
        meta = _make_shadow_meta(SparsePauliOp.from_list([("III", -1.5)]))

        result = build_measurement_pipeline(meta).run(
            "ignored", PipelineEnv(backend=dummy_expval_backend)
        )

        assert result.value == -1.5
        submit.assert_not_called()

    def test_an_identity_only_member_of_several_observables_is_its_constant(self):
        meta = _make_shadow_meta(
            (SparsePauliOp.from_list([("III", 3.0)]), SparsePauliOp("ZII"))
        )

        result = build_measurement_pipeline(meta).run(
            "ignored", PipelineEnv(backend=ShotsBackendSpy(shots=100))
        )

        # The spy reads "000" on 80 of 100 shots and "111" on 20, so <ZII> = 0.6.
        (value,) = result.values()
        assert value == [3.0, pytest.approx(0.6)]

    def test_an_identity_only_node_beside_a_measured_one(self):
        env = PipelineEnv(backend=ShotsBackendSpy(shots=100), collect_variance=True)
        pipeline = CircuitPipeline(stages=[CircuitSpecStage(), MeasurementStage()])

        result = pipeline.run(
            {
                "constant": meta_with_observable(SparsePauliOp("I", 2.0)),
                "measured": meta_with_observable(SparsePauliOp("Z")),
            },
            env,
        )

        # The spy measures 0 on 80 of 100 shots, so <Z> = 0.6.
        assert result[()] == [[2.0], [pytest.approx(0.6)]]
        assert env.artifacts["cost_variance"] == {
            (("circuit", "constant"),): 0.0,
            (("circuit", "measured"),): pytest.approx((1 - 0.6**2) / 100),
        }

    def test_cost_variance_of_constants_is_zero_as_a_scalar_or_a_matrix(self):
        env = PipelineEnv(backend=ShotsBackendSpy(shots=100), collect_variance=True)
        single = meta_with_observable(SparsePauliOp("I", 2.0))
        pair = replace(
            single, observable=(SparsePauliOp("I", 1.0), SparsePauliOp("I", 4.0))
        )
        pipeline = CircuitPipeline(stages=[CircuitSpecStage(), MeasurementStage()])

        result = pipeline.run({"single": single, "pair": pair}, env)

        assert result[()] == [[2.0], [1.0, 4.0]]
        variance = env.artifacts["cost_variance"]
        assert variance[(("circuit", "single"),)] == 0.0
        np.testing.assert_array_equal(
            variance[(("circuit", "pair"),)], np.zeros((2, 2))
        )
        assert len(variance) == 2

    def test_cost_variance_is_keyed_per_parameter_set(self):
        env = PipelineEnv(
            backend=ShotsBackendSpy(shots=100),
            param_sets=np.array([[0.0], [np.pi]]),
            collect_variance=True,
        )
        single = replace(
            _parametric_identity_offset_meta(), observable=SparsePauliOp("I", 2.0)
        )
        pair = replace(
            single, observable=(SparsePauliOp("I", 1.0), SparsePauliOp("I", 4.0))
        )
        pipeline = CircuitPipeline(
            stages=[CircuitSpecStage(), MeasurementStage(), ParameterBindingStage()]
        )

        pipeline.run({"single": single, "pair": pair}, env)

        variance = env.artifacts["cost_variance"]
        assert len(variance) == 4
        for index in (0, 1):
            assert variance[(("circuit", "single"), ("param_set", index))] == 0.0
            np.testing.assert_array_equal(
                variance[(("circuit", "pair"), ("param_set", index))], np.zeros((2, 2))
            )

    def test_identity_coefficients_sum_without_cancellation_error(self):
        observable = SparsePauliOp(["I", "I", "I", "Z"], [1e16, 1.0, -1e16, 0.0])
        result = build_measurement_pipeline(meta_with_observable(observable)).run(
            "ignored", PipelineEnv(backend=ShotsBackendSpy(shots=100))
        )

        assert result.value == pytest.approx(1.0, abs=0)

    def test_dry_run_reports_no_group_and_the_sampling_strategy(self):
        stage = MeasurementStage()
        env = PipelineEnv(backend=ShotsBackendSpy(shots=100))
        trace = CircuitPipeline(
            stages=[
                DummySpecStage(meta=meta_with_observable(SparsePauliOp("I"))),
                stage,
            ]
        ).run_forward_pass("ignored", env, dry=True)

        info = stage.introspect(trace.final_batch, env, trace.stage_tokens[1])

        assert info == {"strategy": "qwc", "n_groups": 0, "n_pauli_terms": 0}


class TestExecuteFnForwardsShotGroups:
    """When MeasurementStage produces per_group_shots, execute fn forwards shot_groups."""

    def test_uniform_forwards_evenly_split_shot_groups(self):
        backend = RecordingBackend(shots=300)
        env = PipelineEnv(backend=backend)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="uniform"
        )
        pipeline.run(initial_spec="ignored", env=env)
        assert "shot_groups" in backend.last_kwargs
        assert backend.last_kwargs["shot_groups"] == [[0, 3, 100]]

    def test_weighted_produces_distinct_ranges(self):
        backend = RecordingBackend(shots=1000)
        env = PipelineEnv(backend=backend)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="weighted"
        )
        pipeline.run(initial_spec="ignored", env=env)
        groups = backend.last_kwargs["shot_groups"]
        assert sum(end - start for start, end, _ in groups) == 3
        total_shots = sum((end - start) * shots for start, end, shots in groups)
        assert total_shots == 1000
        per_circuit = []
        for start, end, shots in groups:
            per_circuit.extend([shots] * (end - start))
        assert per_circuit[0] > per_circuit[2]

    def test_dropped_groups_not_submitted(self):
        backend = RecordingBackend(shots=11)
        env = PipelineEnv(backend=backend)
        pipeline = build_measurement_pipeline(
            _make_three_group_meta(), shot_distribution="weighted"
        )
        with pytest.warns(UserWarning):
            pipeline.run(initial_spec="ignored", env=env)
        assert len(backend.last_circuits) == 2
        groups = backend.last_kwargs["shot_groups"]
        assert sum(end - start for start, end, _ in groups) == 2

    def test_no_distribution_means_no_shot_groups_in_kwargs(self):
        backend = RecordingBackend(shots=300)
        env = PipelineEnv(backend=backend)
        pipeline = build_measurement_pipeline(_make_three_group_meta())
        pipeline.run(initial_spec="ignored", env=env)
        assert "shot_groups" not in backend.last_kwargs
