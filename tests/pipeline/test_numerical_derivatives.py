# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for divi.pipeline._numerical_derivatives."""

from types import SimpleNamespace

import numpy as np
import pytest

from divi.pipeline._numerical_derivatives import (
    DerivativeConvergenceWarning,
    check_convergence,
    compute_curvature_numerically,
    compute_elementwise_curvatures,
    compute_elementwise_slopes,
    compute_numeric_loss_curvature,
    compute_numeric_loss_slopes,
    pull_back_numerically,
    push_forward_numerically,
)
from tests._helpers import exact_match

_POINT = 0.3
_JACOBIAN_ROW = np.ones((1, 1))


def _log_elementwise(x):
    """``log`` where positive, NaN beyond its domain edge at zero."""
    return np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), np.nan)


def _nan_elementwise(x):
    return np.full_like(x, np.nan)


def _slopes_of(elementwise):
    return compute_numeric_loss_slopes(
        lambda values: float(elementwise(values[0])), np.array([[_POINT]])
    )[0, 0]


def _curvature_of(elementwise):
    return compute_numeric_loss_curvature(
        lambda values: float(elementwise(values[0])),
        np.array([_POINT]),
        _JACOBIAN_ROW,
    )[0, 0]


def _elementwise_slope_of(elementwise):
    return compute_elementwise_slopes(elementwise, np.array([_POINT]), ())[0]


def _elementwise_curvature_of(elementwise):
    return compute_elementwise_curvatures(elementwise, np.array([_POINT]), ())[0]


@pytest.mark.parametrize(
    ("differentiate", "expected"),
    [
        pytest.param(_slopes_of, 1 / _POINT, id="loss-slope"),
        pytest.param(_curvature_of, -1 / _POINT**2, id="loss-curvature"),
        pytest.param(_elementwise_slope_of, 1 / _POINT, id="elementwise-slope"),
        pytest.param(
            _elementwise_curvature_of, -1 / _POINT**2, id="elementwise-curvature"
        ),
    ],
)
def test_a_loss_with_its_domain_edge_inside_the_first_step_is_differentiated_exactly(
    differentiate, expected
):
    assert differentiate(_log_elementwise) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    ("differentiate", "quantity"),
    [
        pytest.param(_slopes_of, "slope", id="loss-slope"),
        pytest.param(_curvature_of, "curvature", id="loss-curvature"),
        pytest.param(_elementwise_slope_of, "slope", id="elementwise-slope"),
        pytest.param(
            _elementwise_curvature_of, "curvature", id="elementwise-curvature"
        ),
    ],
)
def test_a_loss_that_is_not_finite_near_the_point_raises(differentiate, quantity):
    with pytest.raises(
        ValueError,
        match=exact_match(
            f"The loss's {quantity} could not be computed: the loss was not finite "
            "at the points it was evaluated."
        ),
    ):
        differentiate(_nan_elementwise)


@pytest.mark.parametrize(
    "differentiate", [compute_elementwise_slopes, compute_elementwise_curvatures]
)
def test_an_elementwise_loss_leaving_its_domain_raises_no_numpy_warning(
    recwarn, differentiate
):
    differentiate(np.log, np.array([_POINT]), ())

    assert not recwarn


def test_entries_that_did_not_converge_warn_with_their_count():
    result = SimpleNamespace(status=np.array([0, 0]), success=np.array([True, False]))

    with pytest.warns(
        DerivativeConvergenceWarning,
        match=exact_match(
            "1 of 2 entries of the loss's slope did not converge; the loss may not "
            "be smooth there."
        ),
    ):
        check_convergence(result, "slope")


def test_entries_that_converged_raise_no_warning(recwarn):
    check_convergence(
        SimpleNamespace(status=np.array([0]), success=np.array([True])), "slope"
    )

    assert not recwarn


def _sum_children(children):
    return [float(sum(np.sum(value) for value in children.values()))]


def _product_plus_square(children):
    """``a * b + d**2`` of the first child's ``[a, d]`` and the second's ``[b]``."""
    (a, d), (b,) = children[0], children[1]
    return [a * b + d**2]


_SMOOTH_CHILDREN = {0: [0.5, 1.0], 1: [2.0]}
_SMOOTH_TANGENTS = {
    0: np.array([[1.0, 0.0], [0.0, 1.0]]),
    1: np.array([[0.0], [1.0]]),
}
_COTANGENT = [3.0]


def test_a_smooth_reduction_is_pulled_back_to_its_analytic_cotangents():
    pulled = pull_back_numerically(_product_plus_square, _SMOOTH_CHILDREN, _COTANGENT)

    np.testing.assert_allclose(pulled[0], [6.0, 6.0], rtol=1e-6)
    np.testing.assert_allclose(pulled[1], [1.5], rtol=1e-6)


def test_a_smooth_reduction_pushes_tangents_forward_to_its_analytic_ones():
    pushed = push_forward_numerically(
        _product_plus_square, _SMOOTH_CHILDREN, _SMOOTH_TANGENTS
    )

    np.testing.assert_allclose(pushed, [[2.0], [2.5]], rtol=1e-6)


def test_a_smooth_reduction_curves_along_tangents_as_its_analytic_hessian_does():
    curvature = compute_curvature_numerically(
        _product_plus_square, _SMOOTH_CHILDREN, _SMOOTH_TANGENTS, _COTANGENT
    )

    np.testing.assert_allclose(
        curvature, [[0.0, 3.0], [3.0, 6.0]], rtol=1e-4, atol=1e-6
    )


def test_numeric_defaults_handle_children_without_numbers():
    children = {0: [], 1: []}
    tangents = {0: np.zeros((2, 0)), 1: np.zeros((2, 0))}

    assert pull_back_numerically(_sum_children, children, [1.0]) == {
        0: pytest.approx([]),
        1: pytest.approx([]),
    }
    np.testing.assert_array_equal(
        push_forward_numerically(_sum_children, children, tangents), np.zeros((2, 1))
    )
    np.testing.assert_array_equal(
        compute_curvature_numerically(_sum_children, children, tangents, [1.0]),
        np.zeros((2, 2)),
    )


def test_numeric_defaults_handle_no_directions():
    children = {0: [0.5], 1: [1.5]}
    tangents = {0: np.zeros((0, 1)), 1: np.zeros((0, 1))}

    assert push_forward_numerically(_sum_children, children, tangents).shape == (0, 1)
    assert compute_curvature_numerically(
        _sum_children, children, tangents, [1.0]
    ).shape == (0, 0)
