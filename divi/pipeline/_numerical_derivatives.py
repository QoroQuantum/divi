# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Numerical derivatives of loss functions and of stages' group reductions."""

from collections.abc import Callable, Mapping
from typing import Any
from warnings import warn

import numpy as np
import numpy.typing as npt
from scipy.differentiate import derivative, hessian, jacobian

from divi._warnings import find_outside_divi_stacklevel

from ._layout import build_value, count_numbers, flatten_value, scan_value

#: Absolute tolerance of numerical loss derivatives; without it an entry that is
#: exactly zero never converges.
DERIVATIVE_ATOL = 1e-10

#: ``scipy.differentiate`` status for a non-finite function value.
_NON_FINITE_STATUS = -3

#: ``scipy.differentiate``'s default first step, and how many times a non-finite
#: result retries it at a tenth.
_INITIAL_STEP = 0.5
_MAX_STEP_RETRIES = 3


class DerivativeConvergenceWarning(RuntimeWarning):
    """A numerical derivative that did not converge, as where a loss is not smooth."""


def check_convergence(result, quantity: str) -> None:
    """Check a :mod:`scipy.differentiate` result.

    Warns when entries did not converge, as where a loss is not smooth.

    Raises:
        ValueError: If the loss was not finite where it was evaluated.
    """
    if np.any(np.asarray(result.status) == _NON_FINITE_STATUS):
        raise ValueError(
            f"The loss's {quantity} could not be computed: the loss was not "
            "finite at the points it was evaluated."
        )
    failed = int(np.count_nonzero(~np.asarray(result.success)))
    if failed:
        warn(
            f"{failed} of {np.size(result.success)} entries of the loss's "
            f"{quantity} did not converge; the loss may not be smooth there.",
            DerivativeConvergenceWarning,
            stacklevel=find_outside_divi_stacklevel(),
        )


def differentiate_with_retries(attempt: Callable[[float], Any], quantity: str) -> Any:
    """``attempt(initial_step)``, checked by :func:`check_convergence`, retried with
    a tenth of the step while the loss is not finite where it was evaluated, as
    near the edge of its domain."""
    step = _INITIAL_STEP
    result = attempt(step)
    for _ in range(_MAX_STEP_RETRIES):
        if not np.any(np.asarray(result.status) == _NON_FINITE_STATUS):
            break
        step /= 10
        result = attempt(step)
    check_convergence(result, quantity)
    return result


def compute_numeric_loss_slopes(
    loss: Callable[[npt.NDArray[np.float64]], float],
    expectations: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """``loss``'s slopes, one row per set of expectation values, by numerical
    differentiation."""

    def compute_losses(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.apply_along_axis(loss, 0, x)

    return np.array(
        [
            differentiate_with_retries(
                lambda step: jacobian(
                    compute_losses,
                    values,
                    initial_step=step,
                    tolerances={"atol": DERIVATIVE_ATOL},
                ),
                "slope",
            ).df
            for values in expectations
        ]
    )


def compute_numeric_loss_curvature(
    loss: Callable[[npt.NDArray[np.float64]], float],
    expectations: npt.NDArray[np.float64],
    jacobian_rows: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """``loss``'s curvature at ``expectations`` carried through the Jacobian
    rows, by numerical differentiation."""

    def compute_loss_along(u: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        moved = np.tensordot(jacobian_rows.T, u, axes=1)
        moved += expectations.reshape(expectations.shape + (1,) * (u.ndim - 1))
        return np.apply_along_axis(loss, 0, moved)

    return differentiate_with_retries(
        lambda step: hessian(
            compute_loss_along,
            np.zeros(len(jacobian_rows)),
            initial_step=step,
            tolerances={"atol": DERIVATIVE_ATOL},
        ),
        "curvature",
    ).ddf


def compute_elementwise_slopes(
    fn: Callable[..., npt.NDArray[np.float64]],
    points: npt.NDArray[np.float64],
    args: tuple[npt.NDArray[np.float64], ...],
) -> npt.NDArray[np.float64]:
    """The derivative of an elementwise ``fn(x, *args)`` in ``x`` at
    ``points``, numerically."""
    with np.errstate(all="ignore"):
        return differentiate_with_retries(
            lambda step: derivative(
                fn,
                points,
                args=args,
                initial_step=step,
                tolerances={"atol": DERIVATIVE_ATOL},
            ),
            "slope",
        ).df


def compute_elementwise_curvatures(
    fn: Callable[..., npt.NDArray[np.float64]],
    points: npt.NDArray[np.float64],
    args: tuple[npt.NDArray[np.float64], ...],
) -> npt.NDArray[np.float64]:
    """The second derivative of an elementwise ``fn(x, *args)`` in ``x`` at
    ``points``, numerically."""

    def differentiate_twice(step: float) -> Any:
        def compute_slopes(
            x: npt.NDArray[np.float64], *slope_args
        ) -> npt.NDArray[np.float64]:
            return derivative(
                fn,
                x,
                args=slope_args,
                initial_step=step,
                tolerances={"atol": DERIVATIVE_ATOL},
            ).df

        return derivative(
            compute_slopes,
            points,
            args=args,
            initial_step=step,
            tolerances={"atol": DERIVATIVE_ATOL},
        )

    with np.errstate(all="ignore"):
        return differentiate_with_retries(differentiate_twice, "curvature").df


def _flatten_children(
    children: Mapping[Any, Any],
) -> tuple[
    npt.NDArray[np.float64], list[int], Callable[[npt.NDArray[np.float64]], dict]
]:
    """Every child's numbers concatenated, where each child's end, and the
    children rebuilt from such numbers."""
    leaves: list = []
    shapes = {key: scan_value(child, leaves) for key, child in children.items()}
    sizes = [count_numbers(shape) for shape in shapes.values()]
    splits = [int(end) for end in np.cumsum(sizes)[:-1]]

    def rebuild(values: npt.NDArray[np.float64]) -> dict:
        numbers = iter(np.asarray(values, dtype=np.float64).tolist())
        return {key: build_value(shape, numbers) for key, shape in shapes.items()}

    return np.asarray(leaves, dtype=np.float64), splits, rebuild


def _stack_directions(
    children: Mapping[Any, Any], tangents: Mapping[Any, npt.NDArray[np.float64]]
) -> npt.NDArray[np.float64]:
    """The children's tangents side by side, ``(n_directions, n_numbers)``."""
    n_directions = len(next(iter(tangents.values()))) if tangents else 0
    parts = [np.asarray(tangents[key], dtype=np.float64) for key in children]
    return np.hstack(parts) if parts else np.zeros((n_directions, 0))


def pull_back_numerically(
    reduce_children: Callable[[Mapping[Any, Any]], Any],
    children: Mapping[Any, Any],
    cotangent: npt.ArrayLike,
) -> dict[Any, npt.NDArray[np.float64]]:
    """Each child's cotangent under ``reduce_children``: the slope of
    ``cotangent`` times the reduced value, by numerical differentiation."""
    flat, splits, rebuild = _flatten_children(children)
    if not flat.size:
        return {key: np.zeros(0) for key in children}
    cotangent = np.ravel(np.asarray(cotangent, dtype=np.float64))
    slopes = compute_numeric_loss_slopes(
        lambda values: float(
            cotangent @ flatten_value(reduce_children(rebuild(values)))
        ),
        flat[None],
    )[0]
    return dict(zip(children, np.split(slopes, splits)))


def push_forward_numerically(
    reduce_children: Callable[[Mapping[Any, Any]], Any],
    children: Mapping[Any, Any],
    tangents: Mapping[Any, npt.NDArray[np.float64]],
) -> npt.NDArray[np.float64]:
    """The reduced value's ``(n_directions, size)`` tangents under
    ``reduce_children``, by numerical differentiation along each direction."""
    flat, _, rebuild = _flatten_children(children)
    directions = _stack_directions(children, tangents)
    if not (flat.size and len(directions)):
        return np.zeros(
            (len(directions), len(flatten_value(reduce_children(children))))
        )

    def compute_outputs(t: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.apply_along_axis(
            lambda step: flatten_value(
                reduce_children(rebuild(flat + step @ directions))
            ),
            0,
            t,
        )

    return differentiate_with_retries(
        lambda step: jacobian(
            compute_outputs,
            np.zeros(len(directions)),
            initial_step=step,
            tolerances={"atol": DERIVATIVE_ATOL},
        ),
        "tangent",
    ).df.T


def compute_curvature_numerically(
    reduce_children: Callable[[Mapping[Any, Any]], Any],
    children: Mapping[Any, Any],
    tangents: Mapping[Any, npt.NDArray[np.float64]],
    cotangent: npt.ArrayLike,
) -> npt.NDArray[np.float64]:
    """``cotangent`` times the reduced value's second derivative along the
    children's ``(n_directions, size)`` tangents, numerically."""
    flat, _, rebuild = _flatten_children(children)
    directions = _stack_directions(children, tangents)
    if not (flat.size and len(directions)):
        return np.zeros((len(directions), len(directions)))
    cotangent = np.ravel(np.asarray(cotangent, dtype=np.float64))
    return compute_numeric_loss_curvature(
        lambda values: float(
            cotangent @ flatten_value(reduce_children(rebuild(values)))
        ),
        flat,
        directions,
    )
