# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Quantum Natural Gradient optimizer and its pullback metric."""

import itertools
from dataclasses import replace

import networkx as nx
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import CXGate, RYGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import SparsePauliOp

from divi.circuits import MetaCircuit
from divi.hamiltonians.trotterization import QDrift
from divi.pipeline import CircuitPreprocessor
from divi.pipeline.abc import ContractViolation
from divi.qprog import StopReason, VariationalQuantumAlgorithm
from divi.qprog.algorithms import (
    PCE,
    QAOA,
    VQE,
    CustomVQA,
    CVaRObjective,
    DenseEncoding,
    GenericLayerAnsatz,
    HartreeFockAnsatz,
    MultiBasisEncoding,
)
from divi.qprog.checkpointing import CheckpointConfig
from divi.qprog.optimizers import QNGOptimizer
from divi.qprog.optimizers.metrics import (
    METRIC_ROUTINE,
    FubiniStudyMetricEstimator,
    PullbackMetricEstimator,
    StochasticFidelityMetricEstimator,
    _all_terms_preprocessor,
    _build_fs_block_layouts,
    _compute_fs_block_covariance,
    _fs_block_from_expectations,
    _fs_blocks,
    _fs_needed_labels,
    _fs_prefix_labels_preprocessor,
    _memoize_by_ansatz,
    _select_fs_block_layout,
    _split_into_terms,
    _split_observable_into_terms,
    _term_expectations,
)
from divi.qprog.problems import (
    BinaryOptimizationProblem,
    HamiltonianProblem,
    MaxCutProblem,
    MolecularProblem,
)
from tests._helpers import exact_match
from tests.qprog._helpers import build_unknown_frequencies_message
from tests.qprog.optimizers._helpers import (
    NO_FINITE_COST,
    ZERO_ITERATIONS,
    bowl_jac,
    bowl_metric,
    data_bound_custom_vqa,
    inject_term_expectations,
    make_one_qubit_meta,
    program_with_cost_circuit,
)


def test_optimizer_contract(gradient_optimizer_contract):
    optimizer = QNGOptimizer(step_size=0.2)
    optimize_kwargs = {
        "jac": lambda x: 2 * x,
        "metric_fn": lambda x: np.eye(len(x)),
    }
    gradient_optimizer_contract(optimizer, optimize_kwargs)


def test_noisy_optimizer_contract(noisy_optimizer_contract):
    noisy_optimizer_contract(
        lambda: QNGOptimizer(step_size=0.1, regularization=1e-2, max_step_norm=1.0),
        {"jac": bowl_jac, "metric_fn": bowl_metric},
        ceiling=0.05,
    )


# --------------------------------------------------------------------------- #
# Optimizer numerics (no quantum backend)
# --------------------------------------------------------------------------- #


def test_natural_gradient_identity_metric_is_gradient_descent():
    opt = QNGOptimizer(regularization=0.0, scale_regularization=False)
    grad = np.array([1.0, -2.0, 0.5])
    delta = opt._compute_natural_gradient(grad, np.eye(3))
    np.testing.assert_allclose(delta, grad)


def test_natural_gradient_diagonal_metric_scales_gradient():
    opt = QNGOptimizer(regularization=0.0, scale_regularization=False)
    grad = np.array([2.0, 3.0])
    delta = opt._compute_natural_gradient(grad, np.diag([4.0, 9.0]))
    np.testing.assert_allclose(delta, [0.5, 1.0 / 3.0])


def test_natural_gradient_tikhonov_singular_metric_raises_actionably():
    opt = QNGOptimizer(regularization=0.0, scale_regularization=False)
    singular = np.outer([1.0, 0.0], [1.0, 0.0])
    message = (
        "Regularised natural-gradient solve failed: the damped metric (G + λI) is "
        "not positive-definite. λ must exceed the most negative eigenvalue of G, "
        "which a rank-deficient metric leaves at zero and a shot-noisy one can push "
        "below it. Raise `regularization` or use solver='pinv'."
    )
    with pytest.raises(np.linalg.LinAlgError, match=exact_match(message)):
        opt._compute_natural_gradient(np.array([1.0, 1.0]), singular)


def test_max_step_norm_clips_update():
    opt = QNGOptimizer(
        step_size=1.0, regularization=0.0, scale_regularization=False, max_step_norm=1.0
    )
    delta = opt._compute_natural_gradient(np.array([3.0, 4.0]), np.eye(2))
    update = opt.step_size * delta
    assert np.linalg.norm(update) == pytest.approx(1.0)
    # Direction is preserved.
    np.testing.assert_allclose(delta / np.linalg.norm(delta), [0.6, 0.8])


_REQUIRES_EVALUATORS = (
    "QNGOptimizer requires both a gradient function (`jac`) and a metric "
    "function (`metric_fn`). It is driven by VariationalQuantumAlgorithm.run(), "
    "which supplies both."
)


def _zero_jac(p):
    return np.zeros(len(p))


def _identity_metric(p):
    return np.eye(len(p))


@pytest.mark.parametrize(
    "evaluators",
    [
        {"jac": None, "metric_fn": _identity_metric},
        {"jac": _zero_jac, "metric_fn": None},
        {"metric_fn": _identity_metric},
        {"jac": _zero_jac},
    ],
    ids=["jac-none", "metric-none", "jac-missing", "metric-missing"],
)
def test_optimize_requires_jac_and_metric(evaluators):
    with pytest.raises(ValueError, match=exact_match(_REQUIRES_EVALUATORS)):
        QNGOptimizer().optimize(
            cost_fn=lambda x: 0.0, initial_params=np.zeros(2), **evaluators
        )


def test_optimize_requires_initial_params():
    with pytest.raises(
        ValueError, match=exact_match("QNGOptimizer requires initial_params.")
    ):
        QNGOptimizer().optimize(
            cost_fn=lambda x: 0.0, jac=_zero_jac, metric_fn=_identity_metric
        )


def test_optimize_reports_iteration_progress_and_termination():
    """Each step reaches the callback numbered from 1 as a successful in-progress
    result, the default step size of 0.1 drives the update, and the final result
    reports the iteration budget."""
    records = []
    result = QNGOptimizer(regularization=0.0).optimize(
        cost_fn=lambda x: float(x @ x),
        initial_params=np.array([1.0, -2.0]),
        callback_fn=records.append,
        max_iterations=3,
        jac=lambda x: 2 * x,
        metric_fn=_identity_metric,
    )

    assert [r.nit for r in records] == [1, 2, 3]
    assert all("success" not in r for r in records)
    assert [r.message for r in records] == ["Optimisation in progress."] * 3
    np.testing.assert_allclose(
        np.vstack([r.x for r in records]),
        [[1.0, -2.0], [0.8, -1.6], [0.64, -1.28]],
    )
    assert result.nit == 3
    assert result.success is False
    assert result.message == "Optimisation terminated: reached max_iterations."


def test_optimize_keeps_the_first_of_tied_best_iterates():
    initial = np.array([0.3, 0.7])
    result = QNGOptimizer(regularization=0.0).optimize(
        cost_fn=lambda x: 1.0,
        initial_params=initial,
        max_iterations=3,
        jac=lambda x: np.ones(2),
        metric_fn=_identity_metric,
    )
    np.testing.assert_array_equal(result.x, initial)


def test_overshoot_guard_is_silent_up_to_pi_over_4_and_once_warned(recwarn):
    opt = QNGOptimizer()
    assert opt._warn_if_overshooting(np.array([np.pi / 4]), False) is False
    assert opt._warn_if_overshooting(np.array([0.1]), False) is False
    assert opt._warn_if_overshooting(np.array([10.0]), True) is True
    assert len(recwarn) == 0


_OVERSHOOT_WARNING = (
    "QNGOptimizer: a step moved a parameter by 1 rad (more than pi/4), so the "
    "update is likely overshooting. Lower `step_size`, raise `regularization`, "
    "or set `max_step_norm`."
)


def _small_then_large_step_kwargs():
    grads = iter([np.array([0.1]), np.array([1.0])])
    return {
        "cost_fn": lambda x: 0.0,
        "initial_params": np.zeros(1),
        "max_iterations": 2,
        "jac": lambda x: next(grads),
        "metric_fn": _identity_metric,
    }


def _unit_step_qng():
    return QNGOptimizer(step_size=1.0, regularization=0.0, scale_regularization=False)


def test_overshooting_step_warns_once_at_the_optimize_caller():
    with pytest.warns(UserWarning, match=exact_match(_OVERSHOOT_WARNING)) as record:
        _unit_step_qng().optimize(**_small_then_large_step_kwargs())
    assert len(record) == 1
    assert record[0].filename == __file__


@pytest.mark.parametrize(
    "kwargs, metric, expected",
    [
        ({}, np.diag([1.0, 1e-4]), [1.0, 1e4]),
        ({"rcond": 1e-3}, np.diag([1.0, 1e-4]), [1.0, 0.0]),
        ({"rcond": 1e-9}, np.diag([1.0, 0.0]), [1.0, 0.0]),
    ],
    ids=["default-rcond", "custom-rcond", "singular-metric"],
)
def test_pinv_solver_applies_rcond_cutoff(kwargs, metric, expected):
    opt = QNGOptimizer(solver="pinv", **kwargs)
    delta = opt._compute_natural_gradient(np.array([1.0, 1.0]), metric)
    np.testing.assert_allclose(delta, expected)


@pytest.mark.parametrize(
    "kwargs, scale, expected",
    [
        ({}, 4.0, 0.125),
        ({"scale_regularization": False}, 4.0, 0.2),
        ({}, 0.25, 0.8),
    ],
    ids=["scaled-by-default", "unscaled", "scale-floored-at-one"],
)
def test_tikhonov_damping_scales_with_metric_diagonal(kwargs, scale, expected):
    opt = QNGOptimizer(regularization=1.0, **kwargs)
    delta = opt._compute_natural_gradient(np.ones(2), scale * np.eye(2))
    np.testing.assert_allclose(delta, [expected, expected])


@pytest.mark.parametrize(
    "grad, step_size, message",
    [
        (
            np.array([np.inf, 0.0]),
            0.1,
            "QNGOptimizer received a non-finite gradient or metric. The iterate "
            "has diverged, or the cost function returned a non-finite value. "
            "Lower `step_size`, raise `regularization`, or set `max_step_norm`.",
        ),
        (
            np.array([1e308, 0.0]),
            10.0,
            "QNGOptimizer produced a non-finite parameter update; the pullback "
            "metric is severely ill-conditioned. Raise `regularization` or lower "
            "`step_size`.",
        ),
    ],
    ids=["non-finite-input", "non-finite-update"],
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_non_finite_natural_gradient_raises(grad, step_size, message):
    opt = QNGOptimizer(
        step_size=step_size, regularization=0.0, scale_regularization=False
    )
    with pytest.raises(FloatingPointError, match=exact_match(message)):
        opt._compute_natural_gradient(grad, np.eye(2))


def test_rejects_a_fidelity_sampling_estimator():
    message = (
        "StochasticFidelityMetricEstimator estimates the metric from sampled "
        "fidelity overlaps and supplies no closed-form metric function, which "
        "QNGOptimizer requires. Use QNSPSAOptimizer for the stochastic-fidelity "
        "metric, or pass a closed-form estimator (PullbackMetricEstimator, "
        "FubiniStudyMetricEstimator)."
    )
    with pytest.raises(ValueError, match=exact_match(message)):
        QNGOptimizer(metric_estimator=StochasticFidelityMetricEstimator())


def test_optimize_converges_on_quadratic():
    # f(x) = 0.5 x^T A x; grad = A x. With metric == A, one full natural-gradient
    # step lands exactly on the minimum (Newton step).
    a_matrix = np.array([[3.0, 0.0], [0.0, 1.0]])

    opt = QNGOptimizer(step_size=1.0, regularization=1e-9, scale_regularization=False)
    result = opt.optimize(
        cost_fn=lambda x: 0.5 * x @ a_matrix @ x,
        initial_params=np.array([0.5, 0.5]),
        max_iterations=20,
        jac=lambda x: a_matrix @ x,
        metric_fn=lambda x: a_matrix,
    )

    np.testing.assert_allclose(result.x.squeeze(), [0.0, 0.0], atol=1e-8)
    assert result.fun[0] == pytest.approx(0.0, abs=1e-12)


def test_an_indefinite_metric_stops_the_run_at_its_best_iterate():
    """Without damping, a metric that is not positive-definite fails the solve;
    the run ends there instead of raising."""
    with pytest.warns(UserWarning, match="QNGOptimizer stopped at iteration 1"):
        result = QNGOptimizer(regularization=0.0, scale_regularization=False).optimize(
            cost_fn=lambda x: float(x @ x),
            initial_params=np.array([1.0, -2.0]),
            max_iterations=5,
            jac=lambda x: 2 * x,
            metric_fn=lambda _x: -np.eye(2),
        )

    assert result.success is False
    assert result.stop_reason is StopReason.NON_FINITE
    assert result.nit == 1
    np.testing.assert_array_equal(result.x, [1.0, -2.0])
    assert result.message.startswith(
        "Optimisation stopped: Regularised natural-gradient solve failed"
    )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"step_size": 0.0}, "step_size must be positive, got 0.0."),
        ({"regularization": -1.0}, "regularization must be non-negative, got -1.0."),
        ({"solver": "bogus"}, "solver must be 'tikhonov' or 'pinv', got 'bogus'."),
        ({"max_step_norm": 0}, "max_step_norm must be positive or None, got 0."),
    ],
)
def test_invalid_constructor_args(kwargs, match):
    with pytest.raises(ValueError, match=exact_match(match)):
        QNGOptimizer(**kwargs)


def test_qng_zero_iterations_raises():
    """Zero steps would return success with an infinite loss — reject it."""
    with pytest.raises(ValueError, match=ZERO_ITERATIONS):
        QNGOptimizer().optimize(
            lambda x: 0.0,
            initial_params=np.zeros(2),
            max_iterations=0,
            jac=lambda x: np.zeros(2),
            metric_fn=lambda x: np.eye(2),
        )


def test_qng_runs_ten_iterations_by_default():
    result = QNGOptimizer().optimize(
        lambda x: 0.0,
        initial_params=np.zeros(2),
        jac=_zero_jac,
        metric_fn=_identity_metric,
    )
    assert result.nit == 10


def test_qng_returns_float_parameters_for_integer_initial_params():
    result = QNGOptimizer().optimize(
        lambda x: 1.0,
        initial_params=np.array([1, 2]),
        max_iterations=1,
        jac=_zero_jac,
        metric_fn=_identity_metric,
    )
    assert result.x.dtype == np.float64


def test_qng_run_without_a_finite_cost_reports_failure():
    initial = np.array([0.3, 0.7])
    result = QNGOptimizer().optimize(
        lambda x: np.nan,
        initial_params=initial,
        max_iterations=2,
        jac=_zero_jac,
        metric_fn=_identity_metric,
    )

    np.testing.assert_array_equal(result.x, initial)
    assert not result.success
    assert result.stop_reason is StopReason.NON_FINITE
    assert result.message == NO_FINITE_COST.format(nit=2)


# --------------------------------------------------------------------------- #
# Pullback metric: assembly + integration
# --------------------------------------------------------------------------- #


_COEFFS = np.array([0.5, -0.3, 0.2])


def _cosine_terms(coeffs):
    return lambda param_sets: (np.cos(param_sets[:, : len(coeffs)]), coeffs)


def test_pullback_metric_assembly(injectable_vqe, monkeypatch):
    """grad and G are assembled correctly from the per-term Jacobian; the
    measurement seam is injected, so only the assembly maths is under test."""
    n_params = injectable_vqe.n_params
    fake = np.random.default_rng(0).standard_normal((2 * n_params, len(_COEFFS)))
    inject_term_expectations(monkeypatch, lambda _param_sets: (fake, _COEFFS))

    evaluators = PullbackMetricEstimator().bind(injectable_vqe)
    grad = evaluators["jac"](np.zeros(n_params))
    metric = evaluators["metric_fn"](np.zeros(n_params))

    jac = 0.5 * (fake[0::2] - fake[1::2])
    np.testing.assert_allclose(grad, jac @ _COEFFS)
    np.testing.assert_allclose(metric, (jac * np.abs(_COEFFS)) @ jac.T)
    np.testing.assert_allclose(metric, metric.T, atol=1e-12)
    assert np.linalg.eigvalsh(metric).min() >= -1e-9


def test_pullback_shares_one_measurement_per_parameter_point(
    injectable_vqe, monkeypatch
):
    n_params = injectable_vqe.n_params
    calls = inject_term_expectations(monkeypatch, _cosine_terms(_COEFFS))
    evaluators = PullbackMetricEstimator().bind(injectable_vqe)
    first, second = np.full(n_params, 0.3), np.full(n_params, 1.1)

    grad_first = evaluators["jac"](first)
    evaluators["metric_fn"](first)
    assert len(calls) == 1

    grad_second = evaluators["jac"](second)
    assert len(calls) == 2
    assert not np.allclose(grad_first, grad_second)


def test_pullback_metric_with_all_zero_coefficients_is_zero(
    injectable_vqe, monkeypatch
):
    n_params = injectable_vqe.n_params
    inject_term_expectations(monkeypatch, _cosine_terms(np.zeros(3)))
    metric = PullbackMetricEstimator().bind(injectable_vqe)["metric_fn"](
        np.full(n_params, 0.3)
    )
    np.testing.assert_array_equal(metric, np.zeros((n_params, n_params)))


def test_pullback_with_constant_slopes_measures_only_the_shifted_points(
    toy_vqe, mocker
):
    evaluate = mocker.spy(toy_vqe, "evaluate_by_branch")
    theta = np.full(toy_vqe.n_params, 0.4)

    PullbackMetricEstimator().bind(toy_vqe)["jac"](theta)

    assert evaluate.call_count == 1
    [param_sets, *_] = evaluate.call_args.args
    np.testing.assert_allclose(param_sets, toy_vqe._grad_shift_rule[0] + theta)


def test_pullback_scales_gradient_and_metric_by_the_programs_slopes(
    toy_vqe, monkeypatch
):
    """A slope of -2.5 scales the gradient by -2.5 and the |c|-weighted metric
    by 2.5."""
    theta = np.linspace(0.1, 1.0, toy_vqe.n_params)
    default = PullbackMetricEstimator().bind(toy_vqe)
    grad, metric = default["jac"](theta), default["metric_fn"](theta)
    monkeypatch.setattr(
        toy_vqe,
        "_loss_gradients_by_observable",
        lambda _param_sets: np.array([[-2.5]]),
    )
    sloped = PullbackMetricEstimator().bind(toy_vqe)

    np.testing.assert_allclose(sloped["jac"](theta), -2.5 * grad)
    np.testing.assert_allclose(sloped["metric_fn"](theta), 2.5 * metric)


@pytest.mark.parametrize(
    "slopes", [np.array([np.nan]), np.array([1j])], ids=["nan", "complex"]
)
def test_pullback_rejects_slopes_that_are_not_finite_and_real(
    toy_vqe, monkeypatch, slopes
):
    monkeypatch.setattr(
        toy_vqe, "_loss_gradients_by_observable", lambda _param_sets: slopes[None]
    )
    message = (
        f"The loss gradient by observable must be finite and real, got {slopes!r}."
    )
    with pytest.raises(ContractViolation, match=exact_match(message)):
        PullbackMetricEstimator().bind(toy_vqe)["jac"](np.zeros(toy_vqe.n_params))


@pytest.mark.parametrize(
    "observable, expected",
    [
        (None, []),
        ((SparsePauliOp("Z"),), [1.0]),
        ((SparsePauliOp("Z"), SparsePauliOp("X"), SparsePauliOp("Y")), [1.0, 0, 0]),
    ],
    ids=["none", "one", "three"],
)
def test_default_loss_gradient_is_one_for_the_first_observable(
    mocker, observable, expected
):
    program = program_with_cost_circuit(
        mocker, mocker.MagicMock(spec=MetaCircuit, observable=observable)
    )
    slopes = VariationalQuantumAlgorithm._loss_gradients_by_observable(
        program, np.array([[0.3, 1.2], [0.5, 0.7]])
    )
    np.testing.assert_array_equal(slopes, [expected, expected])


def test_metric_pipeline_terms_sum_to_energy(toy_vqe):
    """sum_r a_r <P_r> from the metric pipeline reproduces the summed energy."""
    toy_vqe.backend.set_seed(1997)
    n_params = toy_vqe.n_layers * toy_vqe.n_params_per_layer
    params = np.random.default_rng(1).uniform(0, 2 * np.pi, size=(1, n_params))

    terms = _split_into_terms(toy_vqe.cost_hamiltonian)
    coeffs = np.real(toy_vqe.cost_hamiltonian.coeffs)
    preprocessor = CircuitPreprocessor(
        "metric",
        preprocess=lambda meta: replace(
            meta, observable=tuple(terms), _was_multi_obs=True
        ),
    )
    indexed = toy_vqe.evaluate(params, preprocessor)
    reconstructed = float(np.asarray(indexed[0], dtype=np.float64) @ coeffs)

    energy = toy_vqe._evaluate_cost_param_sets(params)[0]
    assert reconstructed == pytest.approx(energy, abs=1e-10)


def test_fubini_study_metric_smoke(default_test_simulator, default_optimizer):
    """The FS metric runs end-to-end and is a symmetric PSD matrix."""
    vqe = VQE(
        HamiltonianProblem(SparsePauliOp.from_list([("ZI", 0.5), ("IZ", 0.5)])),
        ansatz=GenericLayerAnsatz([RYGate]),
        n_layers=2,
        backend=default_test_simulator,
        optimizer=default_optimizer,
        seed=1997,
    )
    vqe.backend.set_seed(1997)
    n_params = vqe.n_layers * vqe.n_params_per_layer
    metric_fn = FubiniStudyMetricEstimator().bind(vqe)["metric_fn"]
    g = metric_fn(np.linspace(0.1, 1.0, n_params))

    assert g.shape == (n_params, n_params)
    np.testing.assert_allclose(g, g.T, atol=1e-8)
    assert np.linalg.eigvalsh(g).min() >= -1e-6


#: ``(gate, wires, weight index)`` tapes; ``None`` marks a fixed gate.
_RY_CNOT_LAYERS = tuple(
    op
    for layer in range(2)
    for op in (
        *(("ry", (q,), layer * 3 + q) for q in range(3)),
        ("cx", (0, 1), None),
        ("cx", (1, 2), None),
    )
)
#: Later blocks see non-zero generator expectations.
_MIXED_ROTATIONS = (
    ("rx", (0,), 0),
    ("ry", (1,), 1),
    ("cx", (0, 1), None),
    ("rz", (0,), 2),
    ("ry", (1,), 3),
    ("rx", (0,), 4),
    ("cx", (1, 0), None),
    ("rz", (1,), 5),
    ("ry", (0,), 6),
)


def _apply_qiskit_tape(qc, tape, weights):
    for gate, wires, index in tape:
        args = () if index is None else (weights[index],)
        getattr(qc, gate)(*args, *wires)


#: A fixed gate on wires 2-3 written between the commuting rotations w2 and w3.
_UNRELATED_GATE_BETWEEN = (
    ("ry", (0,), 0),
    ("ry", (1,), 1),
    ("cx", (0, 1), None),
    ("h", (2,), None),
    ("ry", (0,), 2),
    ("cx", (2, 3), None),
    ("ry", (1,), 3),
)
#: The same circuit with the fixed gate written after w3.
_UNRELATED_GATE_AFTER = (
    *_UNRELATED_GATE_BETWEEN[:5],
    *_UNRELATED_GATE_BETWEEN[6:],
    _UNRELATED_GATE_BETWEEN[5],
)


def _apply_pennylane_tape(qp, tape, weights):
    gates = {
        "rx": qp.RX,
        "ry": qp.RY,
        "rz": qp.RZ,
        "cx": qp.CNOT,
        "h": qp.Hadamard,
    }
    for gate, wires, index in tape:
        args = () if index is None else (weights[index],)
        gates[gate](*args, wires=list(wires))


def _rebuild(qc):
    """The same circuit, rewritten in the DAG's dependency order."""
    return dag_to_circuit(circuit_to_dag(qc))


@pytest.mark.parametrize(
    "tape, n_qubits, rewrite, expected_blocks",
    [
        (_RY_CNOT_LAYERS, 3, None, [[0, 1, 2], [3, 4, 5]]),
        (_RY_CNOT_LAYERS, 3, _rebuild, [[0, 1, 2], [3, 4, 5]]),
        (_MIXED_ROTATIONS, 2, None, [[0, 1], [2, 3], [4], [5, 6]]),
        (_MIXED_ROTATIONS, 2, _rebuild, [[0, 1], [2, 3], [4], [5, 6]]),
        (_UNRELATED_GATE_BETWEEN, 4, None, [[0, 1], [2, 3]]),
        (_UNRELATED_GATE_AFTER, 4, None, [[0, 1], [2, 3]]),
    ],
    ids=[
        "ry-cnot-layers",
        "ry-cnot-layers-rebuilt",
        "mixed-rotations",
        "mixed-rotations-rebuilt",
        "unrelated-gate-between",
        "unrelated-gate-after",
    ],
)
def test_fubini_study_blocks_match_the_exact_metric(
    qp,
    default_test_simulator,
    default_optimizer,
    tape,
    n_qubits,
    rewrite,
    expected_blocks,
):
    """Blocks are dependency layers whatever the gate order; in-block entries equal
    the full metric and the rest are zero."""
    m = 1 + max(index for _, _, index in tape if index is not None)
    weights = [Parameter(f"w{i}") for i in range(m)]
    qc = QuantumCircuit(n_qubits, n_qubits)
    _apply_qiskit_tape(qc, tape, weights)
    qc.measure(range(n_qubits), range(n_qubits))
    if rewrite is not None:
        qc = rewrite(qc)

    program = CustomVQA(
        qscript=qc, backend=default_test_simulator, optimizer=default_optimizer
    )

    dev = qp.device("default.qubit", wires=n_qubits + 1)

    @qp.qnode(dev)
    def circuit(w):
        _apply_pennylane_tape(qp, tape, w)
        return qp.expval(qp.Z(0))

    values = np.linspace(0.2, 1.5, m)
    exact = np.array(
        qp.metric_tensor(circuit, approx=None)(
            qp.numpy.array(values, requires_grad=True)
        )
    )

    # Align divi's parameter order to the logical weight index before comparing.
    order = [int(p.name[1:]) for p in program.cost_circuit.parameters]
    divi_metric = FubiniStudyMetricEstimator().bind(program)["metric_fn"](values[order])
    blocks = [
        sorted(order[index] for index in layout[1])
        for layout in _build_fs_block_layouts(program.cost_circuit)
    ]

    assert sorted(blocks) == expected_blocks
    in_block = np.zeros((m, m), dtype=bool)
    for block in blocks:
        in_block[np.ix_(block, block)] = True
    exact = exact[np.ix_(order, order)]
    in_block = in_block[np.ix_(order, order)]
    np.testing.assert_allclose(divi_metric[in_block], exact[in_block], atol=1e-8)
    assert np.all(divi_metric[~in_block] == 0.0)


def test_fubini_study_prefix_preprocessor_uses_incoming_branch_meta():
    """The FS preprocessor measures the labels the incoming branch's block needs
    in one multi-observable pass, and the block covariance reads that branch's
    structure from the cost cohort."""
    layouts_for = _memoize_by_ansatz(_build_fs_block_layouts)
    preprocess = _fs_prefix_labels_preprocessor(0, (), layouts_for).preprocess

    prefix_metas = [
        preprocess(make_one_qubit_meta(((rotation, "a"),))) for rotation in ("rx", "ry")
    ]
    blocks = _compute_fs_block_covariance(
        {(("ham", 0),): {0: np.array([0.25])}},
        {(("ham", 0),): layouts_for(make_one_qubit_meta((("rx", "a"),)))},
        0,
        (),
    )

    assert all(meta._was_multi_obs for meta in prefix_metas)
    assert [[str(o.paulis[0]) for o in meta.observable] for meta in prefix_metas] == [
        ["X"],
        ["Y"],
    ]
    indices, block = blocks[(("ham", 0),)]
    assert indices == (0,)
    np.testing.assert_allclose(block, [[0.25 * (1 - 0.25**2)]])


def test_memoize_by_ansatz_is_keyed_on_ansatz_structure():
    """Rebuilt parameter objects with the same names reuse the cached build; any
    change of gate, gate-parameter assignment or parameter order builds a new
    one."""
    gates = (("rx", "a"), ("ry", "b"))
    lookup = _memoize_by_ansatz(lambda meta: object())
    reference = lookup(make_one_qubit_meta(gates))

    assert lookup(make_one_qubit_meta(gates)) is reference
    variants = [
        make_one_qubit_meta((("rx", "a"), ("rz", "b"))),
        make_one_qubit_meta((("rx", "b"), ("ry", "a")), order=["a", "b"]),
        make_one_qubit_meta(gates, order=["b", "a"]),
    ]
    assert all(lookup(variant) is not reference for variant in variants)


def test_memoize_by_ansatz_clears_once_full(monkeypatch):
    monkeypatch.setattr("divi.qprog.optimizers.metrics._ANSATZ_CACHE_CAP", 2)
    lookup = _memoize_by_ansatz(lambda meta: object())
    metas = [make_one_qubit_meta(((rotation, "a"),)) for rotation in ("rx", "ry", "rz")]

    first, _, last = (lookup(meta) for meta in metas)

    assert lookup(metas[0]) is not first
    assert lookup(metas[2]) is last


# --------------------------------------------------------------------------- #
# Optimizer ↔ program compatibility gate
# --------------------------------------------------------------------------- #


def _small_pce(backend, optimizer):
    return PCE(
        problem=BinaryOptimizationProblem(np.array([[1.0, 0.2], [0.2, 2.0]])),
        ansatz=GenericLayerAnsatz([RYGate]),
        n_layers=1,
        backend=backend,
        optimizer=optimizer,
    )


@pytest.mark.parametrize(
    "encoding", [DenseEncoding(), MultiBasisEncoding()], ids=["dense", "multi-basis"]
)
def test_pce_pullback_gradient_is_the_exact_chain_rule_gradient(
    make_maestro_simulator, default_optimizer, encoding
):
    """Weighting each variable's term by the objective's slope makes the
    pullback's loss gradient J @ c equal PCE's chain-rule gradient."""
    pce = PCE(
        problem=BinaryOptimizationProblem(
            np.array([[1.0, -2.0, 0.5], [0.0, 3.0, 1.5], [0.0, 0.0, -1.0]])
        ),
        encoding=encoding,
        ansatz=GenericLayerAnsatz([RYGate, RZGate], entangler=CXGate),
        n_layers=2,
        backend=make_maestro_simulator(),
        optimizer=default_optimizer,
    )
    params = np.random.default_rng(3).uniform(0, 2 * np.pi, pce.n_params)

    estimator = PullbackMetricEstimator()
    estimator.check_compatible(pce)
    evaluators = estimator.bind(pce)

    (gradient,) = pce._evaluate_gradients(params)
    np.testing.assert_allclose(evaluators["jac"](params), gradient, atol=1e-9)
    metric = evaluators["metric_fn"](params)
    assert np.all(np.linalg.eigvalsh(metric) >= -1e-12)


def test_pce_cvar_rejects_pullback_metric(dummy_simulator, default_optimizer):
    pce = PCE(
        problem=BinaryOptimizationProblem(np.array([[1.0, 0.2], [0.2, 2.0]])),
        objective=CVaRObjective(),
        ansatz=GenericLayerAnsatz([RYGate]),
        n_layers=1,
        backend=dummy_simulator,
        optimizer=default_optimizer,
    )
    message = (
        "The pullback metric requires a loss built from expectation values, but "
        "this program's cost reads raw counts. Use the Fubini–Study estimator "
        "(FubiniStudyMetricEstimator) instead."
    )
    with pytest.raises(ContractViolation, match=exact_match(message)):
        QNGOptimizer().validate_program(pce)


def test_pce_accepts_fubini_study_metric(dummy_simulator, default_optimizer):
    """FS is observable-agnostic, so it is valid for PCE."""
    pce = _small_pce(dummy_simulator, default_optimizer)
    QNGOptimizer(metric_estimator=FubiniStudyMetricEstimator()).validate_program(pce)


def test_supervised_custom_vqa_rejects_pullback_metric(
    dummy_simulator, default_optimizer
):
    """A supervised data-binding loss is non-linear in the expectations, so the
    pullback metric is rejected."""
    program = data_bound_custom_vqa(
        dummy_simulator, default_optimizer, labels=[1.0, -1.0]
    )
    message = (
        "The pullback metric is invalid for a supervised data-binding loss: the "
        "per-sample loss is a non-linear function of the expectation values. No "
        "metric estimator supports this case — the Fubini–Study estimators reject "
        "data-bound programs outright — so use a non-metric optimizer such as "
        "SPSAOptimizer."
    )
    with pytest.raises(ContractViolation, match=exact_match(message)):
        QNGOptimizer().validate_program(program)


def test_custom_reduction_rejects_pullback_metric(dummy_simulator, default_optimizer):
    program = data_bound_custom_vqa(
        dummy_simulator,
        default_optimizer,
        loss_reduction=lambda values: float(np.sum(values**2)),
    )
    message = (
        "The pullback metric needs a data-binding loss_reduction of 'mean' or "
        "'sum'; a custom reduction is a non-linear function of the expectation "
        "values. Use a non-metric optimizer such as SPSAOptimizer."
    )
    with pytest.raises(ContractViolation, match=exact_match(message)):
        QNGOptimizer().validate_program(program)


@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_linear_reduction_accepts_pullback_metric(
    dummy_simulator, default_optimizer, reduction
):
    program = data_bound_custom_vqa(
        dummy_simulator, default_optimizer, loss_reduction=reduction
    )

    QNGOptimizer().validate_program(program)


def test_fubini_study_rejects_composite_angle(dummy_simulator, default_optimizer):
    """FS needs a bare-parameter Pauli rotation; a composite angle is rejected."""
    x = Parameter("x")
    qc = QuantumCircuit(1, 1)
    qc.rx(2 * x, 0)
    qc.measure(0, 0)
    program = CustomVQA(
        qscript=qc, backend=dummy_simulator, optimizer=default_optimizer
    )
    with pytest.raises(ContractViolation, match="Fubini"):
        QNGOptimizer(metric_estimator=FubiniStudyMetricEstimator()).validate_program(
            program
        )


@pytest.fixture
def two_qubit_vqe(dummy_simulator, default_optimizer):
    return VQE(
        HamiltonianProblem(
            SparsePauliOp.from_list([("ZI", 0.5), ("IZ", -0.3), ("XX", 0.2)])
        ),
        ansatz=GenericLayerAnsatz([RYGate]),
        n_layers=1,
        backend=dummy_simulator,
        optimizer=default_optimizer,
    )


def test_metric_pipelines_are_cacheable(two_qubit_vqe):
    """The consolidated metric transforms are pure, so their preprocessors carry
    stable cache keys and ``_build_preprocessor_pipeline`` reuses one pipeline
    object across iterations (its forward cache survives)."""
    assert _all_terms_preprocessor().cache_key == (METRIC_ROUTINE, "terms")
    fs_preprocessor = _fs_prefix_labels_preprocessor(
        0, (), _memoize_by_ansatz(_build_fs_block_layouts)
    )
    assert fs_preprocessor.cache_key == (METRIC_ROUTINE, 0)
    assert fs_preprocessor.consumes_dag_bodies is True

    # Fresh-but-equal preprocessors hit the cache -> same pipeline object.
    p1 = two_qubit_vqe._build_preprocessor_pipeline(_all_terms_preprocessor())
    p2 = two_qubit_vqe._build_preprocessor_pipeline(_all_terms_preprocessor())
    assert p1 is p2


def test_overlap_and_term_metric_pipelines_stay_apart(two_qubit_vqe):
    """The fidelity overlap and the pullback's term split are different
    transforms, so one program must not hand either the other's pipeline."""
    terms = two_qubit_vqe._build_preprocessor_pipeline(_all_terms_preprocessor())
    overlap = two_qubit_vqe._build_preprocessor_pipeline(
        StochasticFidelityMetricEstimator()._build_overlap_preprocessor()
    )

    assert overlap is not terms


def _meta_from(qc: QuantumCircuit, observable=None) -> MetaCircuit:
    return MetaCircuit(
        circuit_bodies=(((), circuit_to_dag(qc)),),
        parameters=tuple(qc.parameters),
        observable=observable,
    )


@pytest.mark.parametrize("block_id", [1, 5])
def test_select_fs_block_layout_rejects_out_of_range_block(block_id):
    """A branch with fewer FS blocks than the requested index fails loudly."""
    message = (
        "A sampled metric branch has fewer Fubini-Study blocks than the "
        "reference ansatz."
    )
    with pytest.raises(ContractViolation, match=exact_match(message)):
        _select_fs_block_layout(
            _build_fs_block_layouts(make_one_qubit_meta((("ry", "a"),))),
            block_id=block_id,
            reference_prefix_param_names=(),
        )


def test_select_fs_block_layout_rejects_prefix_param_layout_mismatch():
    """A branch whose prefix-parameter layout differs from the reference ansatz
    fails loudly rather than mis-aligning the metric."""
    message = (
        "A sampled metric branch has a different Fubini-Study prefix parameter "
        "layout than the reference ansatz."
    )
    with pytest.raises(ContractViolation, match=exact_match(message)):
        _select_fs_block_layout(
            _build_fs_block_layouts(make_one_qubit_meta((("ry", "a"),))),
            block_id=0,
            reference_prefix_param_names=("z",),
        )


_FS_GATE_HINT = (
    ". Use the pullback metric (PullbackMetricEstimator) or a non-metric optimizer."
)


@pytest.mark.parametrize(
    "build, used",
    [
        (lambda qc, x: qc.p(x, 0), "'p'"),
        (lambda qc, x: qc.p(2 * x, 0), "'p'"),
        (
            lambda qc, x: qc.rx(2 * x, 0),
            "'rx' with the angle expression '2*x', which is not a bare trainable "
            "parameter",
        ),
    ],
    ids=["unsupported-gate", "unsupported-gate-composite-angle", "composite-angle"],
)
def test_fs_blocks_rejects_unsupported_rotations(build, used):
    qc = QuantumCircuit(1)
    build(qc, Parameter("x"))
    message = (
        "The Fubini–Study metric supports only single-parameter Pauli-rotation "
        "gates (rx/ry/rz/rxx/rzz) with a bare parameter as the angle; this "
        f"ansatz uses {used}{_FS_GATE_HINT}"
    )
    with pytest.raises(ContractViolation, match=exact_match(message)):
        _fs_blocks(_meta_from(qc))


def test_split_into_terms_keeps_every_term_in_order():
    hamiltonian = SparsePauliOp.from_list([("ZI", 0.5), ("II", 1.0), ("IZ", -0.3)])
    terms = _split_into_terms(hamiltonian)
    assert [term.paulis.to_labels() for term in terms] == [["ZI"], ["II"], ["IZ"]]
    assert all(term.coeffs[0] == 1.0 for term in terms)


def test_fubini_study_metric_sums_shared_parameters_and_averages_branches(
    dummy_simulator, default_optimizer, monkeypatch
):
    """Block entries of a parameter driving several gates add; per-branch metrics
    are averaged."""
    qc = QuantumCircuit(1, 1)
    qc.rx(Parameter("a"), 0)
    qc.measure(0, 0)
    program = CustomVQA(
        qscript=qc, backend=dummy_simulator, optimizer=default_optimizer
    )
    monkeypatch.setattr(
        "divi.qprog.optimizers.metrics._compute_fs_block_covariance",
        lambda *_: {
            (("ham", 0),): ((0, 0), np.array([[1.0, 2.0], [2.0, 4.0]])),
            (("ham", 1),): ((0, 0), np.array([[0.0, 0.0], [0.0, 1.0]])),
        },
    )
    metric = FubiniStudyMetricEstimator().bind(program)["metric_fn"](np.array([0.3]))
    np.testing.assert_allclose(metric, [[5.0]])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fs_block_closed_form_matches_anticommutator_algebra(seed):
    """For disjoint-wire generators ``0.5 * P`` the block and its measured labels
    equal the ones the full Pauli algebra gives on a random state."""
    rng = np.random.default_rng(seed)
    n_qubits = 4
    generators = tuple(
        SparsePauliOp.from_sparse_list(
            [("XYZ"[int(rng.integers(3))], [wire], 0.5)], num_qubits=n_qubits
        )
        for wire in range(n_qubits)
    )
    state = rng.normal(size=2**n_qubits) + 1j * rng.normal(size=2**n_qubits)
    state /= np.linalg.norm(state)

    def expectation(operator: SparsePauliOp) -> float:
        return float(np.real(state.conj() @ operator.to_matrix() @ state))

    anticommutators = {
        (i, j): (generators[i] @ generators[j] + generators[j] @ generators[i])
        for i, j in itertools.product(range(n_qubits), repeat=2)
    }
    single = [expectation(generator) for generator in generators]
    reference = np.array(
        [
            [
                0.5 * expectation(anticommutators[i, j]) - single[i] * single[j]
                for j in range(n_qubits)
            ]
            for i in range(n_qubits)
        ]
    )
    reference_labels = {
        label
        for spo in (*generators, *(op.simplify() for op in anticommutators.values()))
        for label in spo.paulis.to_labels()
        if set(label) != {"I"}
    }

    labels = _fs_needed_labels(generators)
    assert set(labels) == reference_labels
    exp = {label: expectation(SparsePauliOp(label)) for label in labels}
    np.testing.assert_allclose(
        _fs_block_from_expectations(generators, exp), reference, atol=1e-12
    )


def _single_rx_program(mocker, source_batch):
    """Stand-in program whose cost ansatz is ``rx(theta)`` and whose cost cohort
    is ``source_batch``."""
    theta = Parameter("theta")
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    meta = _meta_from(qc)
    program = program_with_cost_circuit(mocker, meta)
    program._post_spec_batch.return_value = source_batch(meta)
    return program, theta


@pytest.mark.parametrize(
    "source_batch, measured, message",
    [
        (
            lambda meta: {},
            [0.25],
            "A measured Fubini-Study branch is absent from the cost cohort.",
        ),
        (
            lambda meta: {(("ham", 0),): meta},
            [0.25, 0.5],
            "Fubini-Study per-label measurement count does not match the "
            "branch's label count.",
        ),
    ],
    ids=["branch-absent", "label-count-mismatch"],
)
def test_fs_block_covariance_rejects_inconsistent_measurements(
    source_batch, measured, message
):
    meta = make_one_qubit_meta((("ry", "a"),))
    layouts_by_branch = {
        branch_key: _build_fs_block_layouts(source_meta)
        for branch_key, source_meta in source_batch(meta).items()
    }
    with pytest.raises(ContractViolation, match=exact_match(message)):
        _compute_fs_block_covariance(
            {(("ham", 0),): {0: np.array(measured)}}, layouts_by_branch, 0, ()
        )


def _expval_program(mocker, observable):
    program = program_with_cost_circuit(
        mocker, mocker.MagicMock(spec=MetaCircuit, observable=observable)
    )
    program.cost_preprocessor.return_value = CircuitPreprocessor("cost")
    return program


def test_pullback_requires_a_loss_observable(mocker):
    message = (
        "The pullback metric requires the cost circuit to carry a loss observable."
    )
    with pytest.raises(ContractViolation, match=exact_match(message)):
        PullbackMetricEstimator().check_compatible(_expval_program(mocker, None))


@pytest.mark.parametrize(
    "observable",
    [(SparsePauliOp("Z"),), (SparsePauliOp("Z"), SparsePauliOp("X"))],
    ids=["one-observable", "two-observables"],
)
def test_pullback_accepts_any_cost_observables(mocker, observable):
    PullbackMetricEstimator().check_compatible(_expval_program(mocker, observable))


_DATA_BOUND_SUPERVISED = (
    "The {} metric does not support data-bound programs, and no metric estimator "
    "supports a supervised (labelled) data-binding loss: the per-sample loss is a "
    "non-linear function of the expectation values. Use a non-metric optimizer "
    "such as SPSAOptimizer or a gradient-free ScipyOptimizer method."
)
_DATA_BOUND_UNSUPERVISED = (
    "The {} metric does not support data-bound programs: the ansatz state depends "
    "on the data input, so the metric is data-dependent. Use QNGOptimizer with its "
    "default pullback metric, which supports an unlabelled data-bound loss, or a "
    "non-metric optimizer such as SPSAOptimizer."
)


@pytest.mark.parametrize(
    "estimator, metric",
    [
        (FubiniStudyMetricEstimator, "Fubini–Study"),
        (StochasticFidelityMetricEstimator, "stochastic-fidelity"),
    ],
    ids=["fubini-study", "stochastic-fidelity"],
)
@pytest.mark.parametrize(
    "labels, template",
    [(None, _DATA_BOUND_UNSUPERVISED), ([1.0, -1.0], _DATA_BOUND_SUPERVISED)],
    ids=["unsupervised", "supervised"],
)
def test_state_metrics_reject_data_bound_programs(
    dummy_simulator, default_optimizer, estimator, metric, labels, template
):
    program = data_bound_custom_vqa(dummy_simulator, default_optimizer, labels)
    with pytest.raises(ContractViolation, match=exact_match(template.format(metric))):
        estimator().check_compatible(program)


def _one_term_vqe(backend, optimizer) -> VQE:
    return VQE(
        HamiltonianProblem(SparsePauliOp.from_list([("ZI", 0.5)])),
        ansatz=GenericLayerAnsatz([RYGate]),
        n_layers=1,
        backend=backend,
        optimizer=optimizer,
    )


def test_term_expectations_rejects_term_count_mismatch(
    dummy_simulator, default_optimizer, monkeypatch
):
    """A branch whose measured term count disagrees with its coefficient count
    fails loudly rather than mis-assembling the metric."""
    vqe = _one_term_vqe(dummy_simulator, default_optimizer)
    branch_key = next(iter(vqe._post_spec_batch()))
    monkeypatch.setattr(
        "divi.qprog.optimizers.metrics._run_metric_by_branch",
        lambda _p, _prep, _ps: {branch_key: {0: np.array([0.5, 0.3])}},
    )
    param_sets = np.zeros((1, vqe.n_params))
    message = (
        "Per-term measurement count does not match the branch's coefficient count."
    )
    with pytest.raises(ContractViolation, match=exact_match(message)):
        _term_expectations(vqe, param_sets, np.ones(1))


@pytest.mark.parametrize("n_entries", [0, 2], ids=["too-short", "too-long"])
def test_term_expectations_rejects_a_loss_gradient_of_the_wrong_length(
    dummy_simulator, default_optimizer, n_entries
):
    vqe = _one_term_vqe(dummy_simulator, default_optimizer)
    param_sets = np.zeros((1, vqe.n_params))
    message = (
        "The loss gradient has one entry per cost observable; this branch has 1 "
        f"observables and {n_entries} entries."
    )
    with pytest.raises(ContractViolation, match=exact_match(message)):
        _term_expectations(vqe, param_sets, np.ones(n_entries))


def test_term_expectations_weights_each_observables_terms_by_its_slope(
    mocker, monkeypatch
):
    """Each term, identity terms included, weighs its coefficient times its
    observable's slope."""
    qc = QuantumCircuit(1)
    qc.rx(Parameter("theta"), 0)
    meta = _meta_from(
        qc,
        (
            SparsePauliOp.from_list([("Z", 0.5), ("I", 0.7)]),
            SparsePauliOp.from_list([("I", 2.0)]),
            SparsePauliOp.from_list([("X", -0.4), ("Y", 0.1)]),
        ),
    )
    program = mocker.MagicMock(spec=VariationalQuantumAlgorithm)
    program._post_spec_batch.return_value = {(("ham", 0),): meta}
    measured = {
        0: np.array([0.9, 1.0, 1.0, -0.2, 0.3]),
        1: np.array([0.1, 1.0, 1.0, 0.4, -0.6]),
    }
    monkeypatch.setattr(
        "divi.qprog.optimizers.metrics._run_metric_by_branch",
        lambda *_: {(("ham", 0),): measured},
    )

    [(rows, weights)] = _term_expectations(
        program, np.zeros((2, 1)), np.array([2.0, 5.0, -3.0])
    ).values()

    np.testing.assert_allclose(weights, [1.0, 1.4, 10.0, 1.2, -0.3])
    np.testing.assert_allclose(rows, [measured[0], measured[1]])


@pytest.mark.parametrize(
    "source_batch",
    [
        lambda meta: {},
        lambda meta: {(("ham", 0),): replace(meta, observable=None)},
    ],
    ids=["branch-absent", "branch-without-observable"],
)
def test_term_expectations_rejects_an_unusable_source_branch(
    mocker, monkeypatch, source_batch
):
    program, theta = _single_rx_program(mocker, source_batch)
    monkeypatch.setattr(
        "divi.qprog.optimizers.metrics._run_metric_by_branch",
        lambda *_: {(("ham", 0),): {0: np.array([0.5])}},
    )
    message = (
        "A measured metric branch is absent from the cost cohort or carries no "
        "observable."
    )
    with pytest.raises(ContractViolation, match=exact_match(message)):
        _term_expectations(program, np.zeros((1, 1)), np.ones(1))


def test_all_terms_preprocessor_rejects_branch_without_observable():
    """The pullback term-expansion transform raises on a branch that carries no
    single loss observable, rather than silently producing a wrong metric."""
    qc = QuantumCircuit(1)
    qc.rx(Parameter("a"), 0)
    meta = MetaCircuit(circuit_bodies=(((), circuit_to_dag(qc)),), observable=None)

    message = (
        "The pullback metric requires each cost branch to carry a loss observable."
    )
    with pytest.raises(ContractViolation, match=exact_match(message)):
        _split_observable_into_terms(meta)


def test_all_terms_preprocessor_expands_into_a_multi_observable_meta():
    qc = QuantumCircuit(2)
    qc.rx(Parameter("a"), 0)
    meta = _meta_from(qc, SparsePauliOp.from_list([("ZI", 0.5), ("XX", -0.2)]))

    expanded = _split_observable_into_terms(meta)

    assert expanded._was_multi_obs is True
    assert [o.paulis.to_labels() for o in expanded.observable] == [["ZI"], ["XX"]]


def test_all_terms_preprocessor_keeps_identity_terms():
    qc = QuantumCircuit(1)
    qc.rx(Parameter("a"), 0)
    meta = _meta_from(qc, (SparsePauliOp.from_list([("I", 2.0)]), SparsePauliOp("Z")))

    expanded = _split_observable_into_terms(meta)

    assert [o.paulis.to_labels() for o in expanded.observable] == [["I"], ["Z"]]


def test_pullback_metric_of_an_identity_only_cost_is_zero(toy_vqe):
    toy_vqe.cost_hamiltonian = SparsePauliOp("II", 2.0)
    evaluators = PullbackMetricEstimator().bind(toy_vqe)
    params = np.full(toy_vqe.n_params, 0.4)

    np.testing.assert_allclose(evaluators["jac"](params), 0.0, atol=1e-12)
    np.testing.assert_allclose(evaluators["metric_fn"](params), 0.0, atol=1e-12)


def test_vqe_runs_under_fubini_study_qng(toy_vqe):
    """VQE optimizes end-to-end under QNG with the FS metric (gradient from the
    program's parameter-shift, metric from FS)."""
    toy_vqe.backend.set_seed(1997)
    toy_vqe.optimizer = QNGOptimizer(
        metric_estimator=FubiniStudyMetricEstimator(), step_size=0.2
    )
    toy_vqe.max_iterations = 5
    toy_vqe.run(perform_final_computation=False)
    assert len(toy_vqe.losses_history) == 5
    assert np.isfinite(toy_vqe.best_loss)


def test_qaoa_qdrift_qng_reuses_cost_cohort(dummy_simulator):
    """The cost pipeline exposes the same cached QDrift cohort within one
    evaluation, instead of resampling when the source batch is inspected."""
    qaoa = QAOA(
        MaxCutProblem(nx.bull_graph()),
        n_layers=1,
        trotterization_strategy=QDrift(
            sampling_budget=2,
            n_hamiltonians_per_iteration=3,
            seed=42,
        ),
        optimizer=QNGOptimizer(),
        max_iterations=1,
        backend=dummy_simulator,
    )
    pipeline = qaoa._build_preprocessor_pipeline(qaoa.cost_preprocessor())
    env = qaoa._build_pipeline_env()
    cost_trace = pipeline.run_forward_pass(qaoa._initial_spec(), env)

    sourced = qaoa._post_spec_batch()

    assert sourced is cost_trace.initial_batch


def test_qaoa_qdrift_pullback_uses_sampled_branch_observables(dummy_simulator):
    """Pullback term coefficients come from each sampled QDrift branch, not the
    static reference cost circuit."""
    qaoa = QAOA(
        MaxCutProblem(nx.bull_graph()),
        n_layers=1,
        trotterization_strategy=QDrift(
            sampling_budget=2,
            n_hamiltonians_per_iteration=3,
            seed=42,
        ),
        optimizer=QNGOptimizer(),
        max_iterations=1,
        backend=dummy_simulator,
    )
    assert qaoa.cost_circuit.observable is not None
    param_sets = np.zeros((1, len(qaoa.cost_circuit.parameters)))

    branch_payloads = _term_expectations(qaoa, param_sets, np.ones(1))
    sourced = qaoa._post_spec_batch()

    assert set(branch_payloads) == set(sourced)
    for branch_key, meta in sourced.items():
        assert meta.observable is not None
        np.testing.assert_allclose(
            branch_payloads[branch_key][1], np.real(meta.observable[0].coeffs)
        )


def test_qaoa_qdrift_qng_refuses_upfront(dummy_simulator):
    """QNG needs a gradient, and QAOA has no exact parameter-shift rule.

    This ran to completion while the two-term rule returned a near-zero gradient
    for both layer angles, so the natural-gradient step was a null step.
    """
    qaoa = QAOA(
        MaxCutProblem(nx.bull_graph()),
        n_layers=1,
        trotterization_strategy=QDrift(
            sampling_budget=2, n_hamiltonians_per_iteration=3, seed=42
        ),
        optimizer=QNGOptimizer(),
        max_iterations=1,
        backend=dummy_simulator,
    )
    message = exact_match(build_unknown_frequencies_message([0]))
    with pytest.raises(ContractViolation, match=message):
        qaoa.dry_run()
    with pytest.raises(ContractViolation, match=message):
        qaoa.run()


def test_qng_run_with_checkpointing_raises_upfront(toy_vqe, tmp_path):
    # A non-checkpointable optimizer + a checkpoint_dir must fail before any
    # optimization, not mid-run at the first checkpoint attempt.
    toy_vqe.optimizer = QNGOptimizer(metric_estimator=FubiniStudyMetricEstimator())
    with pytest.raises(ValueError, match="does not support checkpointing"):
        toy_vqe.run(checkpoint_config=CheckpointConfig(checkpoint_dir=tmp_path))


def test_pce_runs_under_fubini_study_qng(default_test_simulator):
    """PCE — whose loss is a classical QUBO, not <cost_hamiltonian> — optimizes
    end-to-end under QNG with the FS metric."""
    default_test_simulator.set_seed(1997)
    pce = PCE(
        problem=BinaryOptimizationProblem(np.array([[1.0, 0.2], [0.2, 2.0]])),
        ansatz=GenericLayerAnsatz([RYGate]),
        n_layers=1,
        backend=default_test_simulator,
        optimizer=QNGOptimizer(
            metric_estimator=FubiniStudyMetricEstimator(), step_size=0.1
        ),
        max_iterations=3,
        seed=1997,
    )
    pce.run(perform_final_computation=False)
    assert len(pce.losses_history) == 3
    assert np.isfinite(pce.best_loss)


def test_pullback_metric_is_symmetric_psd_low_rank(toy_vqe):
    """The metric computed on a real backend is symmetric, PSD, and rank <= v."""
    toy_vqe.backend.set_seed(7)
    n_params = toy_vqe.n_params
    params = np.linspace(0.1, 1.0, n_params)

    evaluators = PullbackMetricEstimator().bind(toy_vqe)
    grad = evaluators["jac"](params)
    metric = evaluators["metric_fn"](params)

    assert metric.shape == (n_params, n_params)
    np.testing.assert_allclose(metric, metric.T, atol=1e-10)
    assert np.linalg.eigvalsh(metric).min() >= -1e-8
    assert np.linalg.matrix_rank(metric, tol=1e-6) <= len(toy_vqe.cost_hamiltonian)

    # Fused energy gradient agrees with the standard parameter-shift gradient
    # (both analytic on an expval backend).
    (grad_ref,) = toy_vqe._evaluate_gradients(params)
    np.testing.assert_allclose(grad, grad_ref, atol=1e-3)


# --------------------------------------------------------------------------- #
# End-to-end convergence
# --------------------------------------------------------------------------- #


@pytest.mark.e2e
def test_qng_vqe_h2_converges(qp, default_test_simulator):
    """QNG drives a HartreeFock-ansatz VQE to the H2 ground-state energy."""
    seed = 1997
    default_test_simulator.set_seed(seed)
    molecule = qp.qchem.Molecule(
        ["H", "H"], np.array([[0.0, 0.0, -0.6614], [0.0, 0.0, 0.6614]])
    )

    vqe = VQE(
        MolecularProblem.from_molecule(molecule),
        ansatz=HartreeFockAnsatz(),
        n_layers=1,
        optimizer=QNGOptimizer(),
        max_iterations=15,
        backend=default_test_simulator,
        seed=seed,
    )
    vqe.run()

    hartree_fock_energy = vqe.losses_history[0]["0"]
    exact_energy = np.linalg.eigvalsh(vqe.cost_hamiltonian.to_matrix()).min()
    assert len(vqe.losses_history) == 15
    assert vqe.best_loss < hartree_fock_energy - 0.01
    assert vqe.best_loss == pytest.approx(exact_energy, abs=1e-6)
