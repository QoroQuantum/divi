# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for divi.pipeline.abc: PipelineEnv, PipelineTrace, ExpansionResult."""

import numpy as np
import pytest

from divi.pipeline import CircuitPipeline, PipelineEnv, StageOutput
from divi.pipeline.abc import (
    BundleStage,
    ContractViolation,
    PipelineResult,
    _resolve_estimator_samples,
    average_values,
)
from divi.pipeline.stages import CircuitSpecStage, MeasurementStage
from tests._helpers import exact_match

from ._helpers import (
    DummySpecStage,
    FanoutAndSumStage,
    fill_measurement_groups,
    ones_execute_fn,
    two_group_meta,
    two_group_pipeline_stages,
)


class TestPipelineTypes:
    """Spec: PipelineEnv, PipelineTrace, ExpansionResult have expected attributes."""

    def test_pipeline_env_has_backend_and_optional_attrs(self, dummy_expval_backend):
        env = PipelineEnv(backend=dummy_expval_backend)

        assert env.backend is dummy_expval_backend
        # One set with no free parameters — the default has to satisfy the 2D
        # contract that ParameterBindingStage enforces.
        assert np.asarray(env.param_sets).shape == (1, 0)

    def test_pipeline_trace_has_initial_final_batch_and_expansions(
        self, dummy_pipeline_env
    ):
        pipeline = CircuitPipeline(stages=two_group_pipeline_stages())
        trace = pipeline.run_forward_pass("x", dummy_pipeline_env)
        spec_circ_key = (("spec", "circ"),)

        assert set(trace.initial_batch.keys()) == {spec_circ_key}
        assert set(trace.final_batch.keys()) == {spec_circ_key}
        assert len(trace.stage_expansions) == 1
        assert len(trace.stage_tokens) == 2
        assert len(trace.stage_expansions) == len(trace.stage_tokens) - 1
        assert trace.stage_expansions[0].stage_name == "MeasurementStage"
        assert set(trace.stage_expansions[0].batch.keys()) == {spec_circ_key}


@pytest.mark.parametrize(
    "value, expected",
    [
        pytest.param(np.int64(5), (5, 5, 5), id="numpy-integer"),
        pytest.param(np.array(5), (5, 5, 5), id="zero-dimensional-array"),
        pytest.param(np.array([4, 5, 6]), (4, 5, 6), id="integer-array"),
        pytest.param(np.array([4, 5, 6], dtype=np.uint8), (4, 5, 6), id="uint8-array"),
        pytest.param((np.int64(4), 5, 6), (4, 5, 6), id="mixed-tuple"),
    ],
)
def test_resolve_estimator_samples_accepts_numpy_budgets(value, expected):
    budgets = _resolve_estimator_samples(value, 3)

    assert budgets == expected
    assert all(type(budget) is int for budget in budgets)


@pytest.mark.parametrize(
    "value, message",
    [
        pytest.param(
            np.array([True, True, True]),
            "estimator_samples values must be positive integers.",
            id="bool-array",
        ),
        pytest.param(
            np.array([1.0, 2.0, 3.0]),
            "estimator_samples values must be positive integers.",
            id="float-array",
        ),
        pytest.param(
            np.array([1, 0, 3]),
            "estimator_samples values must be positive integers.",
            id="non-positive-array",
        ),
        pytest.param(
            np.array([1, 2]),
            "estimator_samples must contain one value per parameter set.",
            id="wrong-length-array",
        ),
        pytest.param(
            np.array(True),
            "estimator_samples must be a positive integer.",
            id="bool-0d",
        ),
    ],
)
def test_resolve_estimator_samples_rejects_invalid_arrays(value, message):
    with pytest.raises(ValueError, match=exact_match(message)):
        _resolve_estimator_samples(value, 3)


def test_pipeline_env_validates_estimator_samples_against_param_sets(
    dummy_expval_backend,
):
    env = PipelineEnv(
        backend=dummy_expval_backend,
        param_sets=[[0.1], [0.2]],
        estimator_samples=(4, 5),
    )

    assert env.estimator_samples == (4, 5)
    with pytest.raises(
        ValueError,
        match=exact_match(
            "estimator_samples must contain one value per parameter set."
        ),
    ):
        PipelineEnv(
            backend=dummy_expval_backend,
            param_sets=[[0.1], [0.2]],
            estimator_samples=(4, 5, 6),
        )


@pytest.mark.parametrize("value", [4, [4, 5]], ids=["int", "list"])
def test_pipeline_env_requires_a_tuple_of_estimator_samples(
    dummy_expval_backend, value
):
    with pytest.raises(
        TypeError,
        match=exact_match(
            "estimator_samples must be a tuple with one budget per parameter set."
        ),
    ):
        PipelineEnv(
            backend=dummy_expval_backend,
            param_sets=[[0.1], [0.2]],
            estimator_samples=value,
        )


@pytest.mark.parametrize(
    "raw, expected",
    [
        pytest.param([0.5], 0.5, id="list"),
        pytest.param(np.array([0.5]), 0.5, id="array"),
        pytest.param((0.5,), 0.5, id="tuple"),
    ],
)
def test_pipeline_result_value_squeezes_a_single_observable(raw, expected):
    assert PipelineResult({(): raw}).value == expected


def test_pipeline_result_value_leaves_probability_dicts_alone():
    histogram = {"00": 0.5, "11": 0.5}

    assert PipelineResult({(): histogram}).value is histogram


def test_effective_shots_is_a_plain_int_for_a_numpy_override(dummy_expval_backend):
    env = PipelineEnv(backend=dummy_expval_backend, shots_override=np.int64(7))

    assert env.effective_shots == 7
    assert type(env.effective_shots) is int


def test_plain_bundle_stages_pass():
    """Spec: stages without validate overrides do not block pipeline construction."""
    CircuitPipeline(
        stages=[
            DummySpecStage(meta=two_group_meta()),
            FanoutAndSumStage("x", 2),
            MeasurementStage(),
        ]
    )


class _EnvEchoStage(BundleStage):
    """Returns its input batch unchanged with the env as its token."""

    def __init__(self):
        super().__init__(name=type(self).__name__)

    def expand(self, batch, env):
        return StageOutput(batch=batch, token=env)


def test_default_dry_expand_is_the_real_expand(dummy_pipeline_env):
    batch = {(("spec", "circ"),): two_group_meta()}

    output = _EnvEchoStage().dry_expand(batch, dummy_pipeline_env)

    assert output.batch is batch
    assert output.token is dummy_pipeline_env


class _PassThroughFanoutStage(FanoutAndSumStage):
    """Fans out like its parent but keeps the base class's ``reduce``."""

    reduce = BundleStage.reduce


def test_a_stage_without_reduce_passes_its_results_through(dummy_pipeline_env):
    """A stage without reduce keeps one result per child (calling the base reduce
    would raise), the measurement below it reducing each child's groups."""
    pipeline = CircuitPipeline(
        stages=[
            DummySpecStage(meta=two_group_meta()),
            MeasurementStage(),
            _PassThroughFanoutStage("x", 2),
        ]
    )

    result = pipeline.run("x", dummy_pipeline_env, execute_fn=ones_execute_fn)

    assert result == {
        (("spec", "circ"), ("x", i)): pytest.approx([1.3]) for i in (0, 1)
    }


def test_a_stage_with_reduce_combines_each_circuits_own_group(dummy_pipeline_env):
    pipeline = CircuitPipeline(
        stages=[CircuitSpecStage(), MeasurementStage(), FanoutAndSumStage("x", 2)]
    )

    result = pipeline.run(
        {"a": two_group_meta(), "b": two_group_meta()},
        dummy_pipeline_env,
        execute_fn=lambda trace, env: fill_measurement_groups(
            trace, lambda key: 1.0 + (dict(key)["circuit"] == "b")
        ),
    )

    assert result == {(): [pytest.approx([2 * 1.3]), pytest.approx([2 * 2 * 1.3])]}


class TestPipelineResultGroupByParamSet:
    def test_orders_results_by_parameter_set(self):
        result = PipelineResult({(("param_set", 2),): "c", (("param_set", 0),): "a"})

        assert list(result.group_by_param_set().items()) == [(0, "a"), (2, "c")]

    def test_a_key_without_a_parameter_set_is_set_zero(self):
        assert PipelineResult({(("ham", 0),): "a"}).group_by_param_set() == {0: "a"}

    def test_dict_values_that_cannot_be_compared_keep_their_order(self):
        result = PipelineResult(
            {(("param_set", 1),): {"a": 1}, (("param_set", 0),): {"a": 0}}
        )

        assert list(result.group_by_param_set()) == [0, 1]

    def test_two_branches_sharing_a_set_are_refused(self):
        result = PipelineResult(
            {
                (("ham", 0), ("param_set", 0)): [1.0],
                (("ham", 1), ("param_set", 0)): [3.0],
            }
        )

        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "Several results belong to parameter set 0, including those of "
                "branch (('ham', 1),); group them with group_by_branch_and_param_set "
                "instead."
            ),
        ):
            result.group_by_param_set()

    def test_groups_by_branch_then_parameter_set(self):
        result = PipelineResult(
            {
                (("ham", 0), ("param_set", 1)): [2.0],
                (("ham", 0), ("param_set", 0)): [1.0],
                (("ham", 1), ("param_set", 0)): [3.0],
            }
        )

        assert result.group_by_branch_and_param_set() == {
            (("ham", 0),): {0: [1.0], 1: [2.0]},
            (("ham", 1),): {0: [3.0]},
        }

    def test_one_branch_with_two_results_for_a_set_is_refused(self):
        result = PipelineResult(
            {(("ham", 0),): [1.0], (("ham", 0), ("param_set", 0)): [2.0]}
        )

        with pytest.raises(
            ContractViolation,
            match=exact_match(
                "Branch (('ham', 0),) holds two results for parameter set 0."
            ),
        ):
            result.group_by_branch_and_param_set()


class TestAverageValues:
    def test_averages_scalars(self):
        assert average_values([1.0, 2.0, 3.0]) == pytest.approx(2.0)

    def test_averages_per_observable_lists_elementwise(self):
        assert average_values([[1.0, 5.0], [3.0, 7.0]]) == pytest.approx([2.0, 6.0])
        assert average_values([[2.0, 4.0, -2.0], [4.0, 0.0, 2.0]]) == pytest.approx(
            [3.0, 2.0, 0.0]
        )

    @pytest.mark.parametrize(
        "rows",
        [
            pytest.param([np.array([1.0, 5.0]), np.array([3.0, 7.0])], id="ndarray"),
            pytest.param([(1.0, 5.0), (3.0, 7.0)], id="tuple"),
        ],
    )
    def test_averages_any_per_observable_row_elementwise(self, rows):
        assert average_values(rows) == pytest.approx([2.0, 6.0])

    @pytest.mark.parametrize(
        "histograms, expected",
        [
            pytest.param(
                [{"00": 0.8, "11": 0.2}, {"00": 0.6, "11": 0.4}],
                {"00": 0.7, "11": 0.3},
                id="two_histograms",
            ),
            pytest.param(
                [{"00": 0.7, "11": 0.3}],
                {"00": 0.7, "11": 0.3},
                id="single_histogram_identity",
            ),
            pytest.param(
                [{"00": 0.8, "11": 0.2}, {"01": 0.6, "10": 0.4}],
                {"00": 0.4, "11": 0.1, "01": 0.3, "10": 0.2},
                id="disjoint_bitstrings_count_as_zero",
            ),
        ],
    )
    def test_averages_histograms_over_their_union(self, histograms, expected):
        result = average_values(histograms)

        assert set(result) == set(expected)
        for bitstring, probability in expected.items():
            assert result[bitstring] == pytest.approx(probability)

    def test_averaged_histogram_sums_to_one(self):
        histograms = [
            {"00": 0.5, "01": 0.3, "10": 0.15, "11": 0.05},
            {"00": 0.2, "01": 0.4, "10": 0.1, "11": 0.3},
            {"00": 0.3, "01": 0.3, "10": 0.2, "11": 0.2},
        ]

        assert sum(average_values(histograms).values()) == pytest.approx(1.0)
