# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the compiled reduction chain: what it computes against each stage's own
``reduce``, what it reuses, and what it refuses to compile."""

import warnings
from collections import defaultdict
from collections.abc import Mapping
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterVector
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import SparsePauliOp

from divi.circuits import MetaCircuit, quepp
from divi.circuits.qem import QEMProtocol, _NoMitigation
from divi.circuits.quepp import QuEPP
from divi.circuits.zne import ZNE, LinearExtrapolator, RichardsonExtrapolator
from divi.hamiltonians.trotterization import (
    TrotterizationResult,
    TrotterizationStrategy,
    TrotterSpec,
)
from divi.pipeline import CircuitPipeline, ContractViolation, PipelineEnv, _chain
from divi.pipeline._chain import (
    _Affine,
    _Centre,
    _Dense,
    _Pointwise,
)
from divi.pipeline._compilation import batch_lineage
from divi.pipeline._execution import _default_execute_fn
from divi.pipeline._layout import gather_slots
from divi.pipeline.abc import PARAM_SET_AXIS, _read_param_set_index
from divi.pipeline.stages import (
    CircuitSpecStage,
    DataBindingStage,
    MeasurementStage,
    ParameterBindingStage,
    PauliTwirlStage,
    QEMStage,
    TrotterSpecStage,
    resolve_loss_reduction,
    resolve_sample_loss,
)
from divi.pipeline.stages._data_binding_stage import DATA_AXIS
from divi.pipeline.stages._measurement_stage import MeasurementToken
from divi.pipeline.stages._qem_stage import _ExactReduction
from tests._helpers import (
    build_two_qubit_rotation_circuit,
    compute_central_difference_gradient,
    exact_match,
)

from ._helpers import (
    FOUR_QUBIT_HAMILTONIAN,
    RICHARDSON_WEIGHTS,
    DummySpecStage,
    FanoutAndSumStage,
    MaxExtrapolator,
    build_zne_pipeline,
    fill_measurement_groups,
    histogram_execute_fn,
    meta_from_circuit,
    meta_with_observable,
    ones_execute_fn,
    run_differentially,
    two_group_meta,
)

_THETA = ParameterVector("t", 4)
_PARAM_SETS = np.random.default_rng(0).normal(size=(3, 4))
_PARAM_SETS.setflags(write=False)

_OBSERVABLE_NORM = float(np.abs(FOUR_QUBIT_HAMILTONIAN.coeffs).sum())
_SKEWED_OBSERVABLE = SparsePauliOp.from_list([("ZZ", 10.0), ("XX", 1.0), ("YY", 0.1)])

#: Magnitude of the sums the chain takes, for the tolerance of a comparison: the
#: observable's L1 norm, times the largest shot factor.
_SCALE = 2 * _OBSERVABLE_NORM
_EXTRAPOLATION_SCALE = 4 * _OBSERVABLE_NORM
_SKEWED_SCALE = 12 * float(np.abs(_SKEWED_OBSERVABLE.coeffs).sum())
_SHADOW_SCALE = 1000 * _OBSERVABLE_NORM
_DATA_SCALE = 4.0


def _build_ansatz_meta(observable=FOUR_QUBIT_HAMILTONIAN) -> MetaCircuit:
    """A layer of ``ry`` then a ``cx`` chain over four qubits, parametrised by ``t``."""
    qc = QuantumCircuit(4)
    for qubit in range(4):
        qc.ry(_THETA[qubit], qubit)
    for qubit in range(3):
        qc.cx(qubit, qubit + 1)
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        parameters=tuple(_THETA),
        observable=observable,
    )


def read_levels(pipeline) -> list[_Affine | _Dense]:
    """The operations of the pipeline's most recently compiled chain, bottom stage
    first."""
    return next(reversed(pipeline._chain_cache.values())).levels


def assert_ops(pipeline, *expected: type) -> None:
    """The pipeline's latest chain is made of operations of the ``expected`` types."""
    levels = read_levels(pipeline)
    assert len(levels) == len(expected)
    assert all(isinstance(level, kind) for level, kind in zip(levels, expected))


def _build_ansatz_pipeline(
    *middle, measurement=None, binding="last", observable=FOUR_QUBIT_HAMILTONIAN
):
    """The ansatz's spec, the ``middle`` stages, a measurement, and a parameter
    binding ``"last"``, ``"first"`` (before the measurement) or not at all."""
    measure = [measurement or MeasurementStage()]
    bind = [ParameterBindingStage()] if binding else []
    return CircuitPipeline(
        stages=[
            DummySpecStage(meta=_build_ansatz_meta(observable)),
            *middle,
            *(bind + measure if binding == "first" else measure + bind),
        ]
    )


def _build_twirled_pipeline(shot_distribution=None):
    return _build_ansatz_pipeline(
        PauliTwirlStage(n_twirls=3),
        measurement=MeasurementStage(
            grouping_strategy="qwc", shot_distribution=shot_distribution
        ),
    )


def _build_skewed_pipeline(shot_distribution):
    return CircuitPipeline(
        stages=[
            DummySpecStage(meta=meta_with_observable(_SKEWED_OBSERVABLE)),
            MeasurementStage(shot_distribution=shot_distribution),
        ]
    )


def _build_ansatz_zne_pipeline(extrapolator):
    return build_zne_pipeline(extrapolator, DummySpecStage(meta=_build_ansatz_meta()))


def _build_data_pipeline(reduction, *, stage_cls=DataBindingStage, **stage_kwargs):
    data, weight = Parameter("x"), Parameter("w")
    qc = QuantumCircuit(1)
    qc.rx(data, 0)
    qc.ry(weight, 0)
    meta = MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        parameters=(data, weight),
        observable=SparsePauliOp("Z"),
    )
    return CircuitPipeline(
        stages=[
            DummySpecStage(meta=meta),
            stage_cls((data,), resolve_loss_reduction(reduction), **stage_kwargs),
            MeasurementStage(),
            ParameterBindingStage(),
        ]
    )


def _build_data_env(make_sampling_env, **env_kwargs):
    return make_sampling_env(
        100,
        seed=1,
        param_sets=np.array([[0.2], [0.9]]),
        feature_batch=np.array([[0.1], [0.5], [1.3]]),
        **env_kwargs,
    )


def _build_twirl_case(make_sampling_env):
    return (
        _build_twirled_pipeline(),
        make_sampling_env(1000, seed=1, param_sets=_PARAM_SETS),
    )


def _build_loss_case(make_sampling_env, *, reduction="mean", labelled=True, **kwargs):
    labels = {"labels": np.array([0.0, 0.5, 1.0])} if labelled else {}
    return (
        _build_data_pipeline(reduction, **kwargs),
        _build_data_env(make_sampling_env, **labels),
    )


def _absolute_error(prediction: float, label: float) -> float:
    return abs(prediction - label)


def _execute_dropping(trace, env, axis, index, param_set):
    """The histograms of every branch but those at one ``axis`` value of one
    parameter set."""
    return {
        key: counts
        for key, counts in histogram_execute_fn(trace, env).items()
        if dict(key).get(axis) != index or dict(key).get("param_set") != param_set
    }


def _execute_nan_in_param_set_one(trace, env):
    """``1.0`` everywhere but ``nan`` in parameter set 1."""
    return fill_measurement_groups(
        trace,
        lambda key: np.nan if _read_param_set_index(key) == 1 else 1.0,
        len(env.param_sets),
    )


def _execute_nan_in_first_row(trace, env):
    """``1.0`` everywhere but ``nan`` in the first branch."""
    rows = fill_measurement_groups(trace, lambda key: 1.0)
    first = next(iter(rows))
    rows[first] = dict.fromkeys(rows[first], np.nan)
    return rows


def _execute_first_row(trace, env):
    """The histogram of the first branch alone."""
    rows = histogram_execute_fn(trace, env)
    first = next(iter(rows))
    return {first: rows[first]}


def _execute_circuit_a_only(trace, env):
    """``1.0`` for the branches of circuit ``"a"`` alone."""
    return {
        key: value
        for key, value in ones_execute_fn(trace, env).items()
        if ("circuit", "a") in key
    }


def _execute_by_row_index(trace, env):
    """``1.0``, ``2.0``, ... for the branches in order."""
    scores = {
        row: 1.0 + index
        for index, row in enumerate(batch_lineage(trace.final_batch).values())
    }
    return fill_measurement_groups(trace, scores.__getitem__)


def _run_with_param_sets(pipeline, make_sampling_env, n_param_sets):
    """Run ``pipeline`` over the first ``n_param_sets`` parameter sets."""
    env = make_sampling_env(1000, seed=1, param_sets=_PARAM_SETS[:n_param_sets])
    return pipeline.run("x", env, execute_fn=histogram_execute_fn)


def _capture_reduction(mocker, pipeline, env):
    """The raw results and trace that ``pipeline``'s run reduces."""
    reduction = mocker.spy(CircuitPipeline, "_reduce")
    pipeline.run("x", env, execute_fn=histogram_execute_fn)
    _, raw, _, plan = reduction.call_args.args
    return raw, plan


@pytest.fixture
def compile_spy(mocker):
    return mocker.spy(_chain, "compile_chain")


class _CopyStrategy(TrotterizationStrategy):
    """Returns the Hamiltonian unchanged, ``n`` times."""

    def __init__(self, n: int = 3):
        self.n_hamiltonians_per_iteration = n

    def process_hamiltonian(self, spec, *, n_steps=1, rng=None):
        return TrotterizationResult(spec.hamiltonian)


_BUDGETS = {"estimator_samples": (40, 60, 80)}


def _build_case(pipeline, env_of, *, shots=1000, env_kwargs=None, **case):
    """A parity case: ``pipeline``, an env of ``shots`` over :data:`_PARAM_SETS`
    from ``env_of(shots, **kwargs)``, and the case's run options."""
    kwargs = {"param_sets": _PARAM_SETS, **(env_kwargs or {})}
    return dict(pipeline=pipeline, env=env_of(shots, seed=1, **kwargs), **case)


def _build_single_set_case(pipeline, env_of, *, shots=1000, **case):
    """A parity case of ``pipeline`` with no parameter sets."""
    return dict(pipeline=pipeline, env=env_of(shots, seed=1), **case)


_PARITY_CASES = [
    pytest.param(
        lambda env_of, _: _build_case(
            _build_twirled_pipeline(), env_of, shots=10000, ops=[_Affine] * 3
        ),
        id="twirl-and-measurement",
    ),
    *(
        pytest.param(
            lambda env_of, _, distribution=distribution: _build_case(
                _build_twirled_pipeline(distribution),
                env_of,
                shots=10000,
                ops=[_Affine] * 3,
            ),
            id=f"{distribution}-shots".replace("_", "-"),
        )
        for distribution in ("weighted", "weighted_random")
    ),
    pytest.param(
        lambda env_of, _: _build_case(
            _build_twirled_pipeline(),
            env_of,
            shots=10000,
            env_kwargs=_BUDGETS,
            ops=[_Affine] * 3,
        ),
        id="estimator-budgets",
    ),
    pytest.param(
        lambda env_of, _: _build_case(
            _build_ansatz_pipeline(binding="first"), env_of, ops=[_Affine]
        ),
        id="binding-before-measurement",
    ),
    pytest.param(
        lambda env_of, _: _build_case(
            _build_ansatz_pipeline(binding="first"),
            env_of,
            env_kwargs=_BUDGETS,
            ops=[_Affine],
        ),
        id="estimator-budgets-with-binding-first",
    ),
    *(
        pytest.param(
            lambda env_of, _, extrapolator=extrapolator: _build_case(
                _build_ansatz_zne_pipeline(extrapolator),
                env_of,
                scale=_EXTRAPOLATION_SCALE,
                ops=[_Affine] * 3,
            ),
            id=f"{name}-extrapolation",
        )
        for name, extrapolator in (
            ("linear", LinearExtrapolator()),
            ("richardson", RichardsonExtrapolator()),
        )
    ),
    pytest.param(
        lambda env_of, _: _build_single_set_case(
            _build_skewed_pipeline("weighted"),
            env_of,
            shots=11,
            scale=_SKEWED_SCALE,
            warning="zero shots",
            ops=[_Affine],
        ),
        id="measurement-groups-given-no-shots",
    ),
    pytest.param(
        lambda env_of, _: _build_single_set_case(
            _build_skewed_pipeline("weighted_random"),
            env_of,
            shots=11,
            scale=_SKEWED_SCALE,
            ops=[_Affine],
        ),
        id="randomly-drawn-measurement-groups-missed",
    ),
    *(
        pytest.param(
            lambda env_of, _, grouping=grouping: _build_single_set_case(
                _build_ansatz_pipeline(
                    measurement=MeasurementStage(grouping_strategy=grouping),
                    binding=None,
                ),
                env_of,
                scale=_SHADOW_SCALE,
                ops=[_Affine],
            ),
            id=grouping.replace("_", "-"),
        )
        for grouping in ("shadows", "biased_shadows", "derandomised_shadows")
    ),
    pytest.param(
        lambda env_of, _: _build_single_set_case(
            CircuitPipeline(
                stages=[
                    DummySpecStage(
                        meta=meta_with_observable(
                            SparsePauliOp.from_list([("ZZ", 0.9), ("XX", 0.4)])
                        )
                    ),
                    QEMStage(ZNE([1, 1.0001, 3], extrapolator=LinearExtrapolator())),
                    MeasurementStage(),
                ]
            ),
            env_of,
            scale=_EXTRAPOLATION_SCALE,
            warning="collapse to effective scales",
            ops=[_Affine, _Affine],
        ),
        id="zne-repeated-scale",
    ),
    pytest.param(
        lambda env_of, _: _build_case(
            CircuitPipeline(
                stages=[CircuitSpecStage(), MeasurementStage(), ParameterBindingStage()]
            ),
            env_of,
            scale=2 * _SCALE,
            initial_spec={
                "a": _build_ansatz_meta(),
                "b": _build_ansatz_meta(FOUR_QUBIT_HAMILTONIAN * 2),
            },
            ops=[_Affine] * 3,
        ),
        id="several-circuits",
    ),
    pytest.param(
        lambda env_of, _: _build_case(
            _build_ansatz_pipeline(
                observable=[FOUR_QUBIT_HAMILTONIAN, FOUR_QUBIT_HAMILTONIAN * 2]
            ),
            env_of,
            scale=2 * _SCALE,
        ),
        id="observable-tuple",
    ),
    pytest.param(
        lambda env_of, _: _build_case(
            _build_ansatz_pipeline(observable=SparsePauliOp.from_list([("IIII", 3.0)])),
            env_of,
        ),
        id="unmeasured-constant",
    ),
    pytest.param(
        lambda env_of, _: _build_single_set_case(
            CircuitPipeline(stages=[CircuitSpecStage(), MeasurementStage()]),
            env_of,
            initial_spec={
                "constant": meta_with_observable(SparsePauliOp.from_list([("I", 2.0)])),
                "measured": two_group_meta(),
            },
        ),
        id="measured-and-constant-circuits",
    ),
    pytest.param(
        lambda _, expval_backend: dict(
            pipeline=CircuitPipeline(
                stages=[
                    TrotterSpecStage(
                        _CopyStrategy(),
                        meta_circuit_factory=lambda *_: _build_ansatz_meta(),
                    ),
                    MeasurementStage(),
                ]
            ),
            env=PipelineEnv(backend=expval_backend),
            execute_fn=_execute_by_row_index,
            scale=3 * _OBSERVABLE_NORM,
            initial_spec=TrotterSpec(FOUR_QUBIT_HAMILTONIAN),
            ops=[_Affine, _Affine],
        ),
        id="sampled-hamiltonians",
    ),
]


@pytest.mark.parametrize("build_case", _PARITY_CASES)
def test_built_in_weights_match_each_stages_own_reduce(
    mocker, make_sampling_env, dummy_expval_backend, build_case
):
    case = build_case(make_sampling_env, dummy_expval_backend)
    pipeline, env, ops = case.pop("pipeline"), case.pop("env"), case.pop("ops", None)
    warning = case.pop("warning", None)
    case.setdefault("scale", _SCALE)

    with pytest.warns(UserWarning, match=warning) if warning else nullcontext():
        run_differentially(mocker, pipeline, env, **case)

    if ops is not None:
        assert_ops(pipeline, *ops)


def test_a_preserved_axis_passes_through_in_key_order(mocker, make_sampling_env):
    pipeline = _build_twirled_pipeline()
    env = make_sampling_env(
        1000, seed=1, param_sets=_PARAM_SETS, axes_to_preserve=("twirl",)
    )

    result = run_differentially(mocker, pipeline, env, scale=_SCALE)

    assert len(result) == 9
    assert {dict(key)["twirl"] for key in result} == {0, 1, 2}


def test_term_results_of_a_preserved_group_axis_extrapolate_per_observable(
    mocker, make_sampling_env
):
    pipeline = _build_ansatz_zne_pipeline(LinearExtrapolator())
    env = make_sampling_env(
        1000, seed=1, param_sets=_PARAM_SETS, axes_to_preserve=("obs_group",)
    )

    result = run_differentially(mocker, pipeline, env, scale=_EXTRAPOLATION_SCALE)

    first = next(iter(result.values()))
    assert all(isinstance(value, list) for value in first.values())
    assert any(isinstance(level, _Affine) for level in read_levels(pipeline))


@pytest.mark.parametrize(
    ("reduction", "stage_kwargs", "env_kwargs", "ops"),
    [
        pytest.param("mean", {}, {}, [_Affine] * 3, id="mean"),
        pytest.param("sum", {}, {}, [_Affine] * 3, id="sum"),
        pytest.param(
            "mean",
            {"sample_loss": resolve_sample_loss("squared_error")},
            {"labels": np.array([0.0, 0.5, 1.0])},
            [_Affine, _Affine, _Pointwise, _Affine],
            id="supervised-loss",
        ),
        pytest.param(
            "mean",
            {"sample_loss": resolve_sample_loss("squared_error"), "fit_bias": True},
            {"labels": np.array([0.0, 0.5, 1.0])},
            [_Affine, _Affine, _Centre, _Pointwise, _Affine],
            id="fitted-bias",
        ),
        pytest.param(
            "sum",
            {"sample_loss": resolve_sample_loss(_absolute_error)},
            {"labels": np.array([0.0, 0.5, 1.0])},
            [_Affine, _Affine, _Pointwise, _Affine],
            id="custom-sample-loss",
        ),
        pytest.param(np.median, {}, {}, [_Affine, _Affine, _Dense], id="custom"),
    ],
)
def test_data_reductions_match_each_stages_own_reduce(
    mocker, make_sampling_env, reduction, stage_kwargs, env_kwargs, ops
):
    pipeline = _build_data_pipeline(reduction, **stage_kwargs)
    env = _build_data_env(make_sampling_env, **env_kwargs)

    run_differentially(mocker, pipeline, env, scale=_DATA_SCALE)

    assert_ops(pipeline, *ops)


class _ShiftedZNE(ZNE):
    """A ZNE whose ``reduce`` is not the built-in one."""

    def reduce(self, quantum_results, context):
        return [value + 1.0 for value in super().reduce(quantum_results, context)]


@pytest.mark.parametrize(
    "protocol",
    [
        pytest.param(_NoMitigation(), id="no-mitigation"),
        pytest.param(
            ZNE([1, 3, 5], extrapolator=MaxExtrapolator()),
            id="non-linear-extrapolator",
        ),
        pytest.param(
            _ShiftedZNE([1, 3, 5], extrapolator=LinearExtrapolator()), id="subclass"
        ),
    ],
)
def test_a_protocol_without_a_linear_map_stays_dense(
    mocker, make_sampling_env, protocol
):
    pipeline = _build_ansatz_pipeline(QEMStage(protocol))
    env = make_sampling_env(1000, seed=1, param_sets=_PARAM_SETS)

    run_differentially(mocker, pipeline, env, scale=_EXTRAPOLATION_SCALE)

    assert_ops(pipeline, _Affine, _Affine, _Dense)


def _double(value):
    """``value`` with every number doubled."""
    if isinstance(value, Mapping):
        return {key: _double(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_double(item) for item in value]
    return 2 * value


class _Doubled:
    """Doubles every number its stage's own ``reduce`` gives."""

    def reduce(self, results, env, token, *, key):
        return _double(super().reduce(results, env, token, key=key))


def _doubled(stage_cls):
    """``stage_cls`` with every number its ``reduce`` gives doubled."""
    return type(f"Doubled{stage_cls.__name__}", (_Doubled, stage_cls), {})


@pytest.mark.parametrize(
    ("build_pipeline", "initial_spec", "env_kwargs"),
    [
        pytest.param(
            lambda: CircuitPipeline(
                stages=[_doubled(CircuitSpecStage)(), MeasurementStage()]
            ),
            {"a": _build_ansatz_meta(), "b": _build_ansatz_meta()},
            {},
            id="circuit-spec",
        ),
        pytest.param(
            lambda: CircuitPipeline(
                stages=[
                    _doubled(TrotterSpecStage)(
                        _CopyStrategy(),
                        meta_circuit_factory=lambda *_: _build_ansatz_meta(),
                    ),
                    MeasurementStage(),
                ]
            ),
            TrotterSpec(FOUR_QUBIT_HAMILTONIAN),
            {},
            id="trotter-spec",
        ),
        pytest.param(
            lambda: _build_ansatz_pipeline(_doubled(PauliTwirlStage)(n_twirls=3)),
            "x",
            {"param_sets": _PARAM_SETS},
            id="twirl",
        ),
        pytest.param(
            lambda: _build_ansatz_pipeline(
                _doubled(QEMStage)(ZNE([1, 3, 5], extrapolator=LinearExtrapolator()))
            ),
            "x",
            {"param_sets": _PARAM_SETS},
            id="qem",
        ),
        pytest.param(
            lambda: _build_data_pipeline("mean", stage_cls=_doubled(DataBindingStage)),
            "x",
            {
                "param_sets": np.array([[0.2], [0.9]]),
                "feature_batch": np.array([[0.1], [0.5], [1.3]]),
            },
            id="data-binding",
        ),
        pytest.param(
            lambda: _build_ansatz_pipeline(measurement=_doubled(MeasurementStage)()),
            "x",
            {"param_sets": _PARAM_SETS},
            id="measurement",
        ),
    ],
)
def test_a_subclass_that_overrides_reduce_keeps_its_own_numbers(
    mocker, make_sampling_env, build_pipeline, initial_spec, env_kwargs
):
    pipeline = build_pipeline()
    env = make_sampling_env(1000, seed=1, **env_kwargs)

    run_differentially(
        mocker, pipeline, env, scale=8 * _SCALE, initial_spec=initial_spec
    )


class _FnFanoutStage(FanoutAndSumStage):
    """A stage whose ``reduce`` is ``fn`` of its two children's values."""

    def __init__(self, fn):
        super().__init__("x", 2)
        self.fn = fn

    def reduce(self, results, env, token, *, key):
        return self.fn(list(results.values()))


def _build_fanout_pipeline(stage):
    return CircuitPipeline(
        stages=[DummySpecStage(meta=two_group_meta()), stage, MeasurementStage()]
    )


def _run_fanout(pipeline, dummy_expval_backend):
    """The value of ``pipeline``'s run, each child worth ``[1.3]``."""
    result = pipeline.run(
        "x", PipelineEnv(backend=dummy_expval_backend), execute_fn=ones_execute_fn
    )
    return next(iter(result.values()))


@pytest.mark.parametrize(
    ("fn", "expected"),
    [
        pytest.param(
            lambda values: [2 * values[0][0] - values[1][0] / 4 + 1],
            [2 * 1.3 - 1.3 / 4 + 1],
            id="scaled-sum",
        ),
        pytest.param(lambda values: [1.0 if values[0][0] else 0.0], [1.0], id="truth"),
        pytest.param(
            lambda values: [np.exp(values[0][0])], [np.exp(1.3)], id="numpy-function"
        ),
    ],
)
def test_a_custom_stage_reduces_through_its_own_reduce(
    dummy_expval_backend, fn, expected
):
    pipeline = _build_fanout_pipeline(_FnFanoutStage(fn))

    assert _run_fanout(pipeline, dummy_expval_backend) == pytest.approx(expected)
    assert_ops(pipeline, _Affine, _Dense)


def test_a_custom_stage_returning_text_reduces_through_its_own_reduce(
    dummy_expval_backend,
):
    pipeline = _build_fanout_pipeline(_FnFanoutStage(lambda values: ["text"]))

    assert _run_fanout(pipeline, dummy_expval_backend) == ["text"]
    assert not pipeline._chain_cache


def _raise_boom(values):
    raise RuntimeError("boom")


def test_a_custom_stage_that_raises_surfaces_its_own_error(dummy_expval_backend):
    with pytest.raises(RuntimeError, match=exact_match("boom")):
        _run_fanout(
            _build_fanout_pipeline(_FnFanoutStage(_raise_boom)), dummy_expval_backend
        )


@pytest.mark.parametrize(
    ("changed", "expected", "compiles"),
    [
        pytest.param(lambda values: [2 * values[0][0]], [2.6], 1, id="same-shape"),
        pytest.param(lambda values: [values[0][0]] * 2, [1.3, 1.3], 2, id="new-shape"),
    ],
)
def test_a_custom_stage_changed_between_runs_gives_its_real_result(
    dummy_expval_backend, compile_spy, changed, expected, compiles
):
    """A changed ``reduce`` of the same output shape reuses the chain; one of
    another shape compiles again."""
    stage = _FnFanoutStage(lambda values: [values[0][0]])
    pipeline = _build_fanout_pipeline(stage)

    first = _run_fanout(pipeline, dummy_expval_backend)
    stage.fn = changed
    second = _run_fanout(pipeline, dummy_expval_backend)

    assert first == pytest.approx([1.3])
    assert second == pytest.approx(expected)
    assert compile_spy.call_count == compiles


def test_a_repeated_structure_is_compiled_once(make_sampling_env, compile_spy):
    pipeline = _build_twirled_pipeline()
    env = make_sampling_env(1000, seed=1, param_sets=_PARAM_SETS)

    first = pipeline.run("x", env, execute_fn=partial(histogram_execute_fn, seed=0))
    chain = next(iter(pipeline._chain_cache.values()))
    second = pipeline.run("x", env, execute_fn=partial(histogram_execute_fn, seed=1))

    assert compile_spy.call_count == 1
    assert next(iter(pipeline._chain_cache.values())) is chain
    assert list(first) == list(second)
    assert first != second


def test_a_different_parameter_set_count_alone_compiles_again(
    dummy_expval_backend, compile_spy
):
    pipeline = CircuitPipeline(
        stages=[DummySpecStage(meta=two_group_meta()), MeasurementStage()]
    )

    for n_param_sets in (1, 2):
        env = PipelineEnv(
            backend=dummy_expval_backend, param_sets=np.zeros((n_param_sets, 0))
        )
        pipeline.run("x", env, execute_fn=ones_execute_fn)

    assert compile_spy.call_count == 2
    assert len(pipeline._chain_cache) == 2


def test_preserving_an_axis_alone_compiles_again(make_sampling_env, compile_spy):
    pipeline = CircuitPipeline(
        stages=[DummySpecStage(meta=two_group_meta()), MeasurementStage()]
    )
    results = [
        pipeline.run(
            "x",
            make_sampling_env(1000, seed=1, axes_to_preserve=axes),
            execute_fn=histogram_execute_fn,
        )
        for axes in ((), ("obs_group",))
    ]

    assert compile_spy.call_count == 2
    assert [len(result) for result in results] == [1, 2]


def test_supervision_alone_compiles_again(make_sampling_env, compile_spy):
    pipeline = _build_data_pipeline(
        "mean", sample_loss=resolve_sample_loss("squared_error")
    )

    pipeline.run(
        "x", _build_data_env(make_sampling_env), execute_fn=histogram_execute_fn
    )
    assert_ops(pipeline, _Affine, _Affine, _Affine)
    pipeline.run(
        "x",
        _build_data_env(make_sampling_env, labels=np.array([0.0, 0.5, 1.0])),
        execute_fn=histogram_execute_fn,
    )

    assert compile_spy.call_count == 2
    assert_ops(pipeline, _Affine, _Affine, _Pointwise, _Affine)


def test_a_redrawn_shot_plan_compiles_again(make_sampling_env, compile_spy):
    pipeline = _build_twirled_pipeline("weighted_random")
    env = make_sampling_env(1000, seed=1, param_sets=_PARAM_SETS)

    pipeline.run("x", env, execute_fn=histogram_execute_fn)
    pipeline.run("x", env, execute_fn=histogram_execute_fn)

    assert compile_spy.call_count == 2


def test_different_rows_present_compile_again(dummy_expval_backend, compile_spy):
    pipeline = CircuitPipeline(stages=[CircuitSpecStage(), MeasurementStage()])
    env = PipelineEnv(backend=dummy_expval_backend)
    batch = {"a": two_group_meta(), "b": two_group_meta()}

    both = pipeline.run(batch, env, execute_fn=ones_execute_fn)
    one = pipeline.run(batch, env, execute_fn=_execute_circuit_a_only)
    again = pipeline.run(batch, env, execute_fn=ones_execute_fn)

    assert len(both.value) == 2
    assert len(one) == 1
    assert list(again) == list(both)
    assert compile_spy.call_count == 2


def test_the_least_recently_used_chain_is_dropped_past_the_size_limit(
    mocker, make_sampling_env, compile_spy
):
    """After runs over 1, 2, 1 and 3 parameter sets with room for two chains, the
    one for 2 sets is gone, not the older one for 1: a first-in-first-out cache
    would have dropped that."""
    mocker.patch.object(_chain, "CHAIN_CACHE_SIZE", 2)
    pipeline = _build_twirled_pipeline()

    for n_param_sets in (1, 2, 1, 3):
        _run_with_param_sets(pipeline, make_sampling_env, n_param_sets)
    assert (len(pipeline._chain_cache), compile_spy.call_count) == (2, 3)
    _run_with_param_sets(pipeline, make_sampling_env, 1)
    assert compile_spy.call_count == 3
    _run_with_param_sets(pipeline, make_sampling_env, 2)

    assert compile_spy.call_count == 4


def test_different_labels_compile_again_and_each_reduces_correctly(
    mocker, make_sampling_env, compile_spy
):
    pipeline = _build_data_pipeline(
        "mean", sample_loss=resolve_sample_loss("squared_error")
    )

    for labels in (np.array([0.0, 0.5, 1.0]), np.array([1.0, -0.5, 0.25])):
        env = _build_data_env(make_sampling_env, labels=labels)
        run_differentially(mocker, pipeline, env, scale=_DATA_SCALE)

    assert compile_spy.call_count == 2


def test_a_new_initial_spec_of_the_same_structure_compiles_again(
    dummy_expval_backend, compile_spy
):
    pipeline = CircuitPipeline(stages=[CircuitSpecStage(), MeasurementStage()])
    env = PipelineEnv(backend=dummy_expval_backend)

    first = pipeline.run(
        meta_with_observable(FOUR_QUBIT_HAMILTONIAN), env, execute_fn=ones_execute_fn
    )
    second = pipeline.run(
        meta_with_observable(2 * FOUR_QUBIT_HAMILTONIAN),
        env,
        execute_fn=ones_execute_fn,
    )

    assert compile_spy.call_count == 2
    assert second.value == pytest.approx(2 * first.value)


@pytest.mark.parametrize(
    ("build_case", "axis", "index", "param_set", "scale"),
    [
        pytest.param(_build_twirl_case, "twirl", 2, 1, _SCALE, id="twirl"),
        pytest.param(
            partial(_build_loss_case, labelled=False),
            DATA_AXIS,
            1,
            0,
            _DATA_SCALE,
            id="data-sample",
        ),
    ],
)
def test_a_missing_row_averages_over_the_rows_left(
    mocker, make_sampling_env, build_case, axis, index, param_set, scale
):
    pipeline, env = build_case(make_sampling_env)

    run_differentially(
        mocker,
        pipeline,
        env,
        partial(_execute_dropping, axis=axis, index=index, param_set=param_set),
        scale=scale,
    )


def test_a_nan_in_one_parameter_set_stays_in_it(mocker, dummy_expval_backend):
    pipeline = _build_ansatz_pipeline()
    env = PipelineEnv(backend=dummy_expval_backend, param_sets=_PARAM_SETS)

    result = run_differentially(
        mocker,
        pipeline,
        env,
        _execute_nan_in_param_set_one,
        scale=_OBSERVABLE_NORM,
        nan_ok=True,
    )

    assert [np.isnan(value).all() for value in result.values()] == [False, True, False]


def test_non_finite_extrapolation_inputs_still_raise(dummy_expval_backend):
    pipeline = _build_ansatz_pipeline(
        QEMStage(ZNE([1, 3, 5], extrapolator=LinearExtrapolator())), binding=None
    )
    env = PipelineEnv(backend=dummy_expval_backend)
    message = "LinearExtrapolator: results contains NaN or Inf values."

    with pytest.raises(ValueError, match=exact_match(message)):
        pipeline.run("x", env, execute_fn=_execute_nan_in_first_row)
    pipeline.run("x", env, execute_fn=ones_execute_fn)
    assert_ops(pipeline, _Affine, _Affine)
    with pytest.raises(ValueError, match=exact_match(message)):
        pipeline.run("x", env, execute_fn=_execute_nan_in_first_row)


def test_probability_dicts_into_a_qem_stage_still_raise(make_sampling_env, mocker):
    pipeline = _build_ansatz_pipeline(
        QEMStage(ZNE([1, 3], extrapolator=LinearExtrapolator())), binding=None
    )
    env = make_sampling_env(1000, seed=1, axes_to_preserve=("obs_group",))
    raw, plan = _capture_reduction(mocker, pipeline, env)
    pipeline._chain_cache.clear()
    histograms = dict.fromkeys(raw, {"0000": 0.5, "1111": 0.5})

    with pytest.raises(
        TypeError,
        match=exact_match(
            "QEMStage expects scalar expectation values, but received probability "
            "dicts. ZNE is not supported for probability-based measurements."
        ),
    ):
        pipeline._reduce(histograms, env, plan)

    assert not pipeline._chain_cache


def test_a_missing_measurement_group_still_raises(make_sampling_env):
    pipeline = CircuitPipeline(
        stages=[DummySpecStage(meta=two_group_meta()), MeasurementStage()]
    )

    with pytest.raises(
        RuntimeError, match=exact_match("Expected 2 grouped results, got 1.")
    ):
        pipeline.run(
            "x", make_sampling_env(1000, seed=1), execute_fn=_execute_first_row
        )


def test_a_missing_token_entry_still_raises(make_sampling_env, mocker):
    pipeline = CircuitPipeline(
        stages=[DummySpecStage(meta=two_group_meta()), MeasurementStage()]
    )
    env = make_sampling_env(1000, seed=1)
    raw, plan = _capture_reduction(mocker, pipeline, env)
    emptied = replace(plan, stage_tokens=(plan.stage_tokens[0], MeasurementToken()))

    with pytest.raises(
        ContractViolation,
        match=exact_match(
            "MeasurementStage has no token entry for the input item of result "
            "(('spec', 'circ'), ('obs_group', 0)); known items: []."
        ),
    ):
        pipeline._reduce(raw, env, emptied)


def test_a_supervised_loss_with_the_wrong_label_count_still_raises(
    make_sampling_env,
):
    pipeline = _build_data_pipeline(
        "mean", sample_loss=resolve_sample_loss("squared_error")
    )
    env = _build_data_env(make_sampling_env, labels=np.array([0.0, 0.5]))

    with pytest.raises(
        ValueError, match=exact_match("got 3 per-sample predictions but 2 labels.")
    ):
        pipeline.run("x", env, execute_fn=histogram_execute_fn)


def test_a_fitted_bias_without_labels_still_raises(make_sampling_env):
    pipeline = _build_data_pipeline("mean", fit_bias=True)

    with pytest.raises(
        ValueError, match=exact_match("fit_bias requires env.labels to be set.")
    ):
        pipeline.run(
            "x", _build_data_env(make_sampling_env), execute_fn=histogram_execute_fn
        )


def _quartic_error(prediction: float, label: float) -> float:
    return (prediction - label) ** 4


def _run_and_capture_chain(mocker, pipeline, env, execute_fn=histogram_execute_fn):
    """The chain, level values and run env of ``pipeline``'s run on
    ``execute_fn``."""
    prepare = mocker.spy(CircuitPipeline, "_prepare_chain")
    pipeline.run("x", env, execute_fn=execute_fn)
    chain, values = prepare.spy_return
    run_env = prepare.call_args.args[2]
    mocker.stop(prepare)
    return chain, values, run_env


def _mean_square(values) -> float:
    return float(np.mean(values**2))


class _ProductProtocol(QEMProtocol):
    """Multiplies the values of two copies of the circuit, with the exact Jacobian
    of that product."""

    @property
    def name(self) -> str:
        return "product"

    def expand(self, dag, observable=None, *, rng=None):
        return (dag, deepcopy(dag)), {}

    def reduce(self, quantum_results, context):
        first, second = np.asarray(quantum_results, dtype=float).reshape(2, -1)
        return (first * second).tolist()

    def compute_jacobian(self, quantum_results, context):
        first, second = np.asarray(quantum_results, dtype=float).reshape(2, -1)
        diagonal = np.arange(len(first))
        jacobian = np.zeros((len(first), 2, len(first)))
        jacobian[diagonal, 0, diagonal] = second
        jacobian[diagonal, 1, diagonal] = first
        return jacobian.reshape(len(first), *np.shape(quantum_results))


@pytest.mark.parametrize(
    ("protocol", "spied", "check"),
    [
        pytest.param(
            QuEPP(sampling="exhaustive", truncation_order=2, n_twirls=0),
            (quepp, "_compute_eta"),
            lambda spy: all(eta is not None for eta, _ in spy.spy_return_list),
            id="quepp-follows-its-median",
        ),
        pytest.param(
            _ProductProtocol(),
            (_ProductProtocol, "compute_jacobian"),
            lambda spy: spy.called,
            id="custom-protocol",
        ),
    ],
)
@pytest.mark.usefixtures("suppress_quepp_warnings")
def test_an_exact_reduction_pulls_back_through_its_jacobian_on_sampled_results(
    mocker, sampling_test_simulator, protocol, spied, check
):
    meta = meta_from_circuit(
        build_two_qubit_rotation_circuit(),
        observable=SparsePauliOp.from_list([("ZZ", 0.9), ("XI", 0.25), ("IZ", -0.4)]),
    )
    pipeline = CircuitPipeline(
        stages=[DummySpecStage(meta=meta), QEMStage(protocol), MeasurementStage()],
        suppress_performance_warnings=True,
    )
    chain, values, env = _run_and_capture_chain(
        mocker,
        pipeline,
        PipelineEnv(backend=sampling_test_simulator),
        execute_fn=_default_execute_fn,
    )
    spy = mocker.spy(*spied)
    cotangent = np.random.default_rng(0).normal(size=len(values[-1]))

    pulled = chain.pull_back(values, cotangent, env)[0]

    assert any(isinstance(level, _ExactReduction) for level in chain.levels)
    assert check(spy)
    np.testing.assert_allclose(
        pulled,
        compute_central_difference_gradient(
            lambda points: [cotangent @ chain.forward(p, env)[-1] for p in points],
            values[0],
            1e-6,
        ),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("build_case", "operation"),
    [
        pytest.param(_build_twirl_case, _Affine, id="affine"),
        pytest.param(
            partial(
                _build_loss_case,
                sample_loss=resolve_sample_loss("squared_error"),
                fit_bias=True,
            ),
            _Centre,
            id="centring",
        ),
        pytest.param(
            partial(_build_loss_case, sample_loss=resolve_sample_loss("squared_error")),
            _Pointwise,
            id="pointwise-squared-error",
        ),
        pytest.param(
            partial(_build_loss_case, sample_loss=resolve_sample_loss(_quartic_error)),
            _Pointwise,
            id="pointwise-custom-loss",
        ),
        pytest.param(
            partial(_build_loss_case, reduction=_mean_square, labelled=False),
            _Dense,
            id="dense",
        ),
    ],
)
def test_chain_derivatives_match_finite_differences_of_the_forward(
    mocker, make_sampling_env, build_case, operation
):
    pipeline, env = build_case(make_sampling_env)
    chain, values, run_env = _run_and_capture_chain(mocker, pipeline, env)
    assert any(isinstance(level, operation) for level in chain.levels)
    rng = np.random.default_rng(0)
    tangents = rng.normal(size=(2, len(values[0])))
    cotangent = rng.normal(size=len(values[-1]))
    step = 1e-3

    def seeded(shift):
        return cotangent @ chain.forward(values[0] + shift, run_env)[-1]

    def forward(shift):
        return chain.forward(values[0] + shift, run_env)[-1]

    pulled = chain.pull_back(values, cotangent, run_env)
    pushed = chain.push_forward(values, tangents, run_env)
    curvature = chain.compute_curvature(values, pushed, pulled, run_env)
    expected_curvature = np.array(
        [
            [
                (
                    seeded(step * (a + b))
                    - seeded(step * (a - b))
                    - seeded(step * (b - a))
                    + seeded(-step * (a + b))
                )
                / (4 * step**2)
                for b in tangents
            ]
            for a in tangents
        ]
    )

    np.testing.assert_allclose(
        pulled[0],
        [
            (seeded(step * e) - seeded(-step * e)) / (2 * step)
            for e in np.eye(len(pulled[0]))
        ],
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        pushed[-1],
        [(forward(step * t) - forward(-step * t)) / (2 * step) for t in tangents],
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        sum(curvature.values(), np.zeros((2, 2))),
        expected_curvature,
        rtol=1e-4,
        atol=1e-5,
    )
    if operation is _Affine:
        assert curvature == {}


class _WarningSquaredSumStage(FanoutAndSumStage):
    """A non-linear stage that warns every time it reduces."""

    def reduce(self, results, env, token, *, key):
        warnings.warn("reduced", UserWarning)
        return [sum(value**2 for value in column) for column in zip(*results.values())]


def test_a_dense_stages_derivative_probes_do_not_repeat_its_warnings(
    make_sampling_env, recwarn
):
    warnings.simplefilter("always")
    pipeline = _build_ansatz_pipeline(_WarningSquaredSumStage("copy", 2))

    def env():
        return make_sampling_env(1000, seed=1, param_sets=_PARAM_SETS)

    def count_warnings():
        count = sum(str(warning.message) == "reduced" for warning in recwarn.list)
        recwarn.clear()
        return count

    pipeline.run("x", env(), execute_fn=histogram_execute_fn)
    plain = count_warnings()
    pipeline.run_gradient("x", env(), np.ones((3, 1)))

    assert plain >= len(_PARAM_SETS)
    assert count_warnings() == plain


def _build_measured_blocks(chain, variance_of_key):
    """An independent block of what the measurement stage leaves for each of its
    rows."""
    table = chain.measured_table
    keys = (table.build_key(row) for row in range(table.n_rows))
    return {(key,): variance_of_key(key) for key in keys}


def _vary_by_scale_and_set(key):
    """A variance that differs for every ZNE scale and parameter set."""
    labels = dict(key)
    return 0.01 * (1 + labels["qem_zne"] + 3 * labels[PARAM_SET_AXIS])


def _index_by_param_set(covariances):
    """``covariances`` keyed by their parameter set alone."""
    return {_read_param_set_index(key): value for key, value in covariances.items()}


def _build_zne_chain(mocker, make_sampling_env, extrapolator):
    pipeline = _build_ansatz_pipeline(
        QEMStage(ZNE([1, 3, 5], extrapolator=extrapolator))
    )
    env = make_sampling_env(1000, seed=1, param_sets=_PARAM_SETS)
    return _run_and_capture_chain(mocker, pipeline, env)


def test_zne_covariance_is_the_extrapolation_weights_squared(mocker, make_sampling_env):
    chain, values, env = _build_zne_chain(
        mocker, make_sampling_env, RichardsonExtrapolator()
    )
    blocks = _build_measured_blocks(chain, _vary_by_scale_and_set)

    covariances = chain.propagate_covariance(values, blocks, env)

    expected = np.zeros(len(_PARAM_SETS))
    for (key,), variance in blocks.items():
        labels = dict(key)
        expected[labels[PARAM_SET_AXIS]] += (
            RICHARDSON_WEIGHTS[labels["qem_zne"]] ** 2 * variance
        )
    assert chain.find_numerical_stage() is None
    assert _index_by_param_set(covariances) == (
        pytest.approx(dict(enumerate(expected)), rel=1e-12)
    )


def test_a_nan_block_reaches_only_the_outputs_that_read_it(mocker, make_sampling_env):
    chain, values, env = _build_zne_chain(
        mocker, make_sampling_env, RichardsonExtrapolator()
    )
    blocks = _build_measured_blocks(
        chain, lambda key: np.nan if _read_param_set_index(key) == 1 else 0.01
    )

    covariances = chain.propagate_covariance(values, blocks, env)

    by_set = _index_by_param_set(covariances)
    assert np.isnan(by_set[1])
    assert np.isfinite(by_set[0]) and np.isfinite(by_set[2])


def test_a_cached_chain_propagates_the_same_covariance(mocker, make_sampling_env):
    pipeline = _build_ansatz_pipeline(
        QEMStage(ZNE([1, 3, 5], extrapolator=RichardsonExtrapolator()))
    )

    def propagate():
        env = make_sampling_env(1000, seed=1, param_sets=_PARAM_SETS)
        chain, values, run_env = _run_and_capture_chain(mocker, pipeline, env)
        blocks = _build_measured_blocks(chain, _vary_by_scale_and_set)
        return chain, chain.propagate_covariance(values, blocks, run_env)

    first_chain, first = propagate()
    second_chain, second = propagate()

    assert second_chain is first_chain
    assert second == first


def test_a_numerical_dense_stage_is_named_instead_of_propagated(
    mocker, make_sampling_env
):
    chain, _, _ = _build_zne_chain(mocker, make_sampling_env, MaxExtrapolator())

    assert isinstance(chain.find_numerical_stage(), QEMStage)


def test_a_squared_error_loss_matches_the_closed_form_variance(
    mocker, make_sampling_env
):
    pipeline = _build_data_pipeline(
        "mean", sample_loss=resolve_sample_loss("squared_error")
    )
    env = _build_data_env(make_sampling_env, labels=np.array([0.0, 0.5, 1.0]))
    chain, values, run_env = _run_and_capture_chain(mocker, pipeline, env)
    shot_variance = 0.04
    blocks = _build_measured_blocks(chain, lambda _: shot_variance)

    covariances = chain.propagate_covariance(values, blocks, run_env)

    index = next(
        i for i, level in enumerate(chain.levels) if isinstance(level, _Pointwise)
    )
    residuals = values[index] - chain.levels[index].args[0]
    labels = chain.levels[index].labels
    n_samples = 3
    expected = {
        int(label): max(
            0.0,
            float(
                np.sum(
                    4 * residuals[labels == label] ** 2 * shot_variance
                    - 2 * shot_variance**2
                )
            )
            / n_samples**2,
        )
        for label in np.unique(labels)
    }
    assert _index_by_param_set(covariances) == (pytest.approx(expected, rel=1e-10))


_PAIR_OF_OBSERVABLES = (
    FOUR_QUBIT_HAMILTONIAN,
    SparsePauliOp.from_list([("ZIII", 0.7), ("IXXI", -0.4)]),
)


def _build_zne_pair_case(make_sampling_env, simulator):
    pipeline = _build_ansatz_pipeline(
        QEMStage(ZNE([1, 3, 5])), observable=_PAIR_OF_OBSERVABLES
    )
    env = make_sampling_env(1000, seed=1, param_sets=_PARAM_SETS)
    return pipeline, env, histogram_execute_fn


def _build_twirl_variance_case(make_sampling_env, simulator):
    return *_build_twirl_case(make_sampling_env), histogram_execute_fn


def _build_twirled_quepp_pair_case(make_sampling_env, simulator):
    meta = meta_from_circuit(
        build_two_qubit_rotation_circuit(),
        observable=(
            SparsePauliOp.from_list([("ZZ", 0.9), ("XI", 0.25), ("IZ", -0.4)]),
            SparsePauliOp.from_list([("XX", 0.6), ("ZI", 0.3)]),
        ),
    )
    pipeline = CircuitPipeline(
        stages=[
            DummySpecStage(meta=meta),
            QEMStage(QuEPP(sampling="exhaustive", truncation_order=2, n_twirls=0)),
            PauliTwirlStage(n_twirls=2, seed=1),
            MeasurementStage(),
        ],
        suppress_performance_warnings=True,
    )
    return pipeline, PipelineEnv(backend=simulator), _default_execute_fn


def _build_blocks_by_param_set(chain):
    """One block per parameter set over all of its measured rows, with a random
    covariance, so every number of a set covaries with the others."""
    table, layout = chain.measured_table, chain.measured_layout
    keys_by_set = defaultdict(list)
    for row in range(table.n_rows):
        key = table.build_key(row)
        keys_by_set[_read_param_set_index(key)].append((key, layout.sizes[row]))
    rng = np.random.default_rng(5)
    blocks = {}
    for members in keys_by_set.values():
        size = sum(int(row_size) for _, row_size in members)
        spread = rng.normal(size=(size, size)) * 0.03
        blocks[tuple(key for key, _ in members)] = spread @ spread.T
    return blocks


@pytest.mark.parametrize(
    "build_case",
    [
        pytest.param(_build_zne_pair_case, id="zne-pair-of-observables"),
        pytest.param(_build_twirl_variance_case, id="twirls"),
        pytest.param(_build_twirled_quepp_pair_case, id="twirled-quepp-pair"),
    ],
)
@pytest.mark.usefixtures("suppress_quepp_warnings")
def test_covariance_is_the_measured_covariance_through_the_jacobian(
    mocker, make_sampling_env, sampling_test_simulator, build_case
):
    pipeline, env, execute_fn = build_case(make_sampling_env, sampling_test_simulator)
    chain, values, run_env = _run_and_capture_chain(
        mocker, pipeline, env, execute_fn=execute_fn
    )
    blocks = _build_blocks_by_param_set(chain)
    stop = chain.measured_level

    covariances = chain.propagate_covariance(values, blocks, run_env)

    jacobian = compute_central_difference_gradient(
        lambda points: [
            _chain._apply_in_turn(chain.levels[stop:], x, run_env)[-1] for x in points
        ],
        values[stop],
        1e-6,
    )
    table = chain.measured_table
    row_of = {frozenset(table.build_key(row)): row for row in range(table.n_rows)}
    measured = np.zeros((len(values[stop]),) * 2)
    for keys, covariance in blocks.items():
        rows = np.array([row_of[frozenset(key)] for key in keys])
        numbers = gather_slots(chain.measured_layout, rows)
        measured[np.ix_(numbers, numbers)] = covariance
    expected = jacobian @ measured @ jacobian.T
    offsets = chain.layout.offsets
    assert chain.find_numerical_stage() is None
    for row in range(chain.table.n_rows):
        numbers = slice(int(offsets[row]), int(offsets[row + 1]))
        np.testing.assert_allclose(
            np.atleast_2d(covariances[chain.table.build_key(row)]),
            expected[numbers, numbers],
            rtol=1e-6,
            atol=1e-10,
        )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        pytest.param(
            lambda blocks: dict(list(blocks.items())[1:]),
            "No shot-noise variance for result {key!r}.",
            id="missing",
        ),
        pytest.param(
            lambda blocks: {keys: np.eye(2) for keys in blocks},
            "The shot-noise variance of results {keys!r} has shape (2, 2), but "
            "they hold 1 numbers.",
            id="wrong-shape",
        ),
    ],
)
def test_blocks_that_do_not_match_the_measured_rows_are_refused(
    mocker, make_sampling_env, change, message
):
    chain, values, env = _build_zne_chain(
        mocker, make_sampling_env, RichardsonExtrapolator()
    )
    blocks = _build_measured_blocks(chain, lambda _: 0.01)
    (first,) = next(iter(blocks))

    with pytest.raises(
        ContractViolation,
        match=exact_match(message.format(key=first, keys=(first,))),
    ):
        chain.propagate_covariance(values, change(blocks), env)
