# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from threadpoolctl import threadpool_info, threadpool_limits

from divi.qprog.optimizers import (
    ScipyMethod,
    ScipyOptimizer,
)
from tests._helpers import exact_match
from tests.qprog.optimizers._helpers import (
    sphere_cost_fn_single,
)


def _blas_threads():
    return {
        lib["num_threads"] for lib in threadpool_info() if lib["user_api"] == "blas"
    }


def _minimise(cost_fn, method=ScipyMethod.NELDER_MEAD, max_iterations=2):
    return ScipyOptimizer(method=method).optimize(
        cost_fn, np.array([0.5, -0.5]), max_iterations=max_iterations
    )


def _failing_cost(x):
    raise RuntimeError("cost failed")


def _plainly(cost_fn, method):
    _minimise(cost_fn, method)


def _nested_in_another(cost_fn, method):
    def outer_cost(x):
        _minimise(sphere_cost_fn_single, ScipyMethod.COBYLA)
        return cost_fn(x)

    _minimise(outer_cost, method)


def _after_a_failed_run(cost_fn, method):
    with pytest.raises(RuntimeError, match="cost failed"):
        _minimise(_failing_cost, method)
    _minimise(cost_fn, method)


@pytest.fixture(
    params=[
        ScipyMethod.BFGS,
        ScipyMethod.L_BFGS_B,
        ScipyMethod.SLSQP,
        ScipyMethod.COBYLA,
        ScipyMethod.NELDER_MEAD,
    ],
    ids=lambda method: method.value,
)
def scipy_contract_optimizer(request):
    return ScipyOptimizer(method=request.param)


def test_optimizer_contract(scipy_contract_optimizer, optimizer_contract):
    optimizer_contract(scipy_contract_optimizer)


class TestScipyOptimizer:
    """Specific tests for ScipyOptimizer features."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.n_params = 4
        self.rng = np.random.default_rng(42)

    def test_optimize_without_initial_params_raises(self):
        """ScipyOptimizer cannot resume, so initial_params is always required."""
        optimizer = ScipyOptimizer(method=ScipyMethod.L_BFGS_B)

        with pytest.raises(
            ValueError, match=exact_match("ScipyOptimizer requires initial_params.")
        ):
            optimizer.optimize(sphere_cost_fn_single, max_iterations=3)

    def test_optimize_without_max_iterations_runs_to_convergence(self):
        result = ScipyOptimizer(method=ScipyMethod.NELDER_MEAD).optimize(
            sphere_cost_fn_single, np.array([0.5, -0.5])
        )

        assert result.success
        np.testing.assert_allclose(result.x, [0.0, 0.0], atol=1e-3)

    @pytest.mark.parametrize(
        ("method", "expects_jac"),
        [
            (ScipyMethod.BFGS, True),
            (ScipyMethod.L_BFGS_B, True),
            (ScipyMethod.SLSQP, True),
            (ScipyMethod.NELDER_MEAD, False),
            (ScipyMethod.COBYLA, False),
        ],
    )
    def test_optimize_passes_jac_only_to_gradient_methods(
        self, method: ScipyMethod, expects_jac: bool, monkeypatch
    ):
        """Ensure jacobian callbacks are only forwarded when supported."""
        recorded = {}

        def fake_minimize(cost_fn, x0, **kwargs):
            recorded["jac"] = kwargs.get("jac")
            recorded["method"] = kwargs.get("method")
            recorded["callback"] = kwargs.get("callback")
            return OptimizeResult(x=x0, fun=0.0)

        monkeypatch.setattr("divi.qprog.optimizers._scipy.minimize", fake_minimize)

        optimizer = ScipyOptimizer(method=method)

        def jac_fn(x):
            return x

        initial_params = self.rng.random((1, self.n_params)) * 0.1

        optimizer.optimize(
            sphere_cost_fn_single,
            initial_params,
            jac=jac_fn,
            max_iterations=5,
        )

        if expects_jac:
            assert recorded["jac"] is jac_fn
        else:
            assert recorded["jac"] is None
        assert recorded["method"] == method.value

    @pytest.mark.parametrize(
        ("method", "expected_fun", "expected_jac"),
        [
            pytest.param(ScipyMethod.BFGS, "value_and_jac", True, id="bfgs"),
            pytest.param(ScipyMethod.L_BFGS_B, "value_and_jac", True, id="l-bfgs-b"),
            pytest.param(ScipyMethod.SLSQP, "cost_fn", "jac", id="slsqp"),
            pytest.param(ScipyMethod.COBYLA, "cost_fn", None, id="cobyla"),
            pytest.param(ScipyMethod.NELDER_MEAD, "cost_fn", None, id="nelder-mead"),
        ],
    )
    def test_optimize_hands_each_method_the_evaluators_it_asks_for(
        self, mocker, method, expected_fun, expected_jac
    ):
        minimize = mocker.patch(
            "divi.qprog.optimizers._scipy.minimize",
            return_value=OptimizeResult(x=np.zeros(2), fun=0.0),
        )
        handed = {
            "cost_fn": mocker.sentinel.cost_fn,
            "jac": mocker.sentinel.jac,
            "value_and_jac": mocker.sentinel.value_and_jac,
        }

        ScipyOptimizer(method=method).optimize(
            handed["cost_fn"],
            np.array([0.5, -0.5]),
            jac=handed["jac"],
            value_and_jac=handed["value_and_jac"],
            max_iterations=3,
        )

        (fun, _x0), kwargs = minimize.call_args
        assert fun is handed[expected_fun]
        assert kwargs["jac"] == (
            handed[expected_jac] if isinstance(expected_jac, str) else expected_jac
        )
        assert "value_and_jac" not in kwargs
        assert "value_and_jac" not in kwargs["options"]

    def test_bfgs_converges_sooner_from_the_exact_inverse_hessian(self):
        curvature = np.diag([1.0, 10.0, 100.0])

        def minimise(**kwargs):
            return ScipyOptimizer(ScipyMethod.BFGS).optimize(
                lambda x: 0.5 * x @ curvature @ x,
                np.ones(3),
                jac=lambda x: curvature @ x,
                **kwargs,
            )

        cold = minimise()
        warm = minimise(initial_inverse_hessian=np.linalg.inv(curvature))

        assert warm.nit < cold.nit
        np.testing.assert_allclose(warm.x, np.zeros(3), atol=1e-10)
        assert warm.hess_inv.shape == (3, 3)

    def test_an_initial_inverse_hessian_is_rejected_outside_bfgs(self):
        message = "initial_inverse_hessian applies only to BFGS; got L-BFGS-B."

        with pytest.raises(ValueError, match=exact_match(message)):
            ScipyOptimizer(ScipyMethod.L_BFGS_B).optimize(
                sphere_cost_fn_single,
                np.array([0.5, -0.5]),
                initial_inverse_hessian=np.eye(2),
            )

    def test_callback_shapes_are_normalized(self, monkeypatch):
        """Callbacks should always observe 2D parameters and 1D losses."""
        captured_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

        def fake_minimize(cost_fn, x0, **kwargs):
            callback = kwargs.get("callback")
            assert callback is not None
            callback(OptimizeResult(x=np.ones(self.n_params), fun=1.23))
            return OptimizeResult(x=x0, fun=0.0)

        monkeypatch.setattr("divi.qprog.optimizers._scipy.minimize", fake_minimize)

        optimizer = ScipyOptimizer(method=ScipyMethod.NELDER_MEAD)
        initial_params = self.rng.random((1, self.n_params)) * 0.1

        def tracking_callback(result: OptimizeResult):
            captured_shapes.append((result.x.shape, result.fun.shape))

        optimizer.optimize(
            sphere_cost_fn_single,
            initial_params,
            max_iterations=3,
            callback_fn=tracking_callback,
        )

        assert captured_shapes == [((1, self.n_params), (1,))]

    def test_a_callback_stop_propagates(self, scipy_contract_optimizer):
        """scipy swallows a callback's StopIteration; it must reach the caller,
        as from every other optimizer."""
        calls = []

        def stop_at_second_call(result: OptimizeResult):
            calls.append(result)
            if len(calls) == 2:
                raise StopIteration

        with pytest.raises(StopIteration):
            scipy_contract_optimizer.optimize(
                sphere_cost_fn_single,
                np.array([0.5, -0.5, 0.25]),
                callback_fn=stop_at_second_call,
                max_iterations=10,
            )
        assert len(calls) == 2

    @pytest.mark.parametrize("with_callback", [True, False], ids=["callback", "none"])
    def test_cobyla_stops_unconverged_at_max_iterations(self, with_callback):
        calls = []
        result = ScipyOptimizer(ScipyMethod.COBYLA).optimize(
            sphere_cost_fn_single,
            np.array([0.5, -0.5, 0.25]),
            callback_fn=calls.append if with_callback else None,
            max_iterations=3,
        )

        assert result.success is False
        assert result.message == "Optimisation terminated: reached max_iterations."
        assert len(calls) == (3 if with_callback else 0)

    @pytest.mark.parametrize(
        "run",
        [_plainly, _nested_in_another, _after_a_failed_run],
        ids=["plain", "nested", "after-a-failure"],
    )
    @pytest.mark.parametrize("method", list(ScipyMethod), ids=lambda m: m.value)
    def test_blas_is_single_threaded_only_while_minimising(self, method, run):
        """A thread per core in every process would starve concurrent runs."""
        observed = []

        def cost_fn(x):
            observed.append(_blas_threads())
            return sphere_cost_fn_single(x)

        with threadpool_limits(limits=2, user_api="blas"):
            before = _blas_threads()
            run(cost_fn, method)
            assert _blas_threads() == before

        assert 2 in before
        assert observed and all(threads == {1} for threads in observed)

    def test_copy_returns_fresh_optimizer(self):
        optimizer = ScipyOptimizer(method=ScipyMethod.COBYLA)
        copied = optimizer.copy()

        assert isinstance(copied, ScipyOptimizer)
        assert copied.method == optimizer.method
