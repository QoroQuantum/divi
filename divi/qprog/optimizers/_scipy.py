# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from enum import Enum
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import OptimizeResult, minimize

from divi._thread_limits import SingleThreadedSection

from ._base import Optimizer

_SINGLE_THREADED_BLAS = SingleThreadedSection(user_api="blas")


class ScipyMethod(Enum):
    """Supported optimisation methods from scipy.optimize."""

    NELDER_MEAD = "Nelder-Mead"
    """Gradient-free simplex method (Nelder & Mead, *The Computer Journal*, 7(4),
    1965)."""

    COBYLA = "COBYLA"
    """Gradient-free local method that refines linear approximations of the
    objective inside a trust region (Powell, 1994)."""

    BFGS = "BFGS"
    """Quasi-Newton method that keeps a dense inverse-Hessian estimate (Nocedal &
    Wright, *Numerical Optimization*, 2006, §6.1). Uses the program's gradient,
    and can start from a given inverse Hessian."""

    L_BFGS_B = "L-BFGS-B"
    """Limited-memory quasi-Newton method with bound constraints (Zhu et al.,
    *ACM Transactions on Mathematical Software*, 23(4), 1997). Uses the program's
    gradient."""

    SLSQP = "SLSQP"
    """Sequential least-squares programming, a quasi-Newton method. Uses the same
    gradient as L-BFGS-B."""


_GRADIENT_METHODS = frozenset(
    {ScipyMethod.BFGS, ScipyMethod.L_BFGS_B, ScipyMethod.SLSQP}
)

#: Methods that ask for the loss and gradient at every point they evaluate;
#: SLSQP asks for the loss alone at some.
_FUSED_METHODS = frozenset({ScipyMethod.BFGS, ScipyMethod.L_BFGS_B})


class ScipyOptimizer(Optimizer):
    """
    Optimizer wrapper for scipy.optimize methods.

    Supports gradient-free and gradient-based optimisation algorithms from scipy:
    Nelder-Mead simplex and COBYLA, which use only loss values, and BFGS,
    L-BFGS-B and SLSQP, which also use the program's gradient (see
    :ref:`optimizer-gradient-source`). Where the gradient is near zero at the
    start, as on small or barren-plateau circuits, L-BFGS-B can reach its
    ``gtol`` and stop after a few iterations, leaving a flat loss trajectory.
    Select the method with :class:`ScipyMethod`. Does not support checkpointing.
    """

    def __init__(self, method: ScipyMethod):
        """
        Initialise a scipy-based optimizer.

        Args:
            method (ScipyMethod): The optimisation algorithm to use.
        """
        super().__init__()

        self.method = method

    @property
    def n_param_sets(self) -> int:
        """
        Get the number of parameter sets used by this optimizer.

        Returns:
            int: Always returns 1, as scipy optimizers use single-point optimisation.
        """
        return 1

    # pyrefly: ignore[bad-override]
    def optimize(
        self,
        cost_fn: Callable[[npt.NDArray[np.float64]], float],
        initial_params: npt.NDArray[np.float64] | None = None,
        callback_fn: Callable[[OptimizeResult], Any] | None = None,
        **kwargs,
    ) -> OptimizeResult:
        """
        Run the scipy optimisation algorithm.

        Args:
            cost_fn: Function to minimise. Should accept a 1D array of
                parameters and return a scalar cost value.
            initial_params: Initial parameter values as a 1D or 2D array.
                If 2D with shape (1, n_params), it will be squeezed to 1D.
            callback_fn: Function called after each iteration
                with an `OptimizeResult` object. Defaults to None. A
                ``StopIteration`` it raises ends the run and propagates.
            **kwargs: Additional keyword arguments:

                - max_iterations: Iterations to run. Defaults to None, which
                  leaves each method to its own stopping rules.
                - jac: Gradient function (used by BFGS, L-BFGS-B and
                  SLSQP).
                - value_and_jac: Function returning the loss and its gradient
                  from one evaluation. BFGS and L-BFGS-B use it in place of
                  ``cost_fn`` and ``jac``.
                - initial_inverse_hessian: BFGS's starting
                  inverse Hessian, ``(n_params, n_params)``. Defaults to the
                  identity.

        Returns:
            OptimizeResult: scipy's result, with ``success`` ``True`` only when the
            method's own convergence test passed; BFGS also returns its final
            inverse Hessian as ``hess_inv``.

        Raises:
            ValueError: If ``initial_inverse_hessian`` is given to a method other
                than BFGS.
        """
        max_iterations = kwargs.pop("max_iterations", None)
        initial_inverse_hessian = kwargs.pop("initial_inverse_hessian", None)
        if initial_inverse_hessian is not None and self.method != ScipyMethod.BFGS:
            raise ValueError(
                f"initial_inverse_hessian applies only to BFGS; got {self.method.value}."
            )
        if initial_params is None:
            raise ValueError("ScipyOptimizer requires initial_params.")

        # COBYLA reads ``maxiter`` as a cost-evaluation limit, so its iterations
        # are counted here instead.
        cap = max_iterations if self.method == ScipyMethod.COBYLA else None
        iterations = 0
        caller_stop: StopIteration | None = None

        def callback_wrapper(intermediate_result: OptimizeResult):
            nonlocal iterations, caller_stop
            iterations += 1
            if callback_fn is not None:
                # Normalize x/fun to 2D/1D for the callback contract.
                result = dict(intermediate_result)
                result["x"] = np.atleast_2d(intermediate_result.x)
                result["fun"] = np.atleast_1d(intermediate_result.fun)
                try:
                    callback_fn(OptimizeResult(**result))
                except StopIteration as stop:
                    caller_stop = stop
                    raise
            if cap is not None and iterations >= cap:
                raise StopIteration

        if max_iterations is None or self.method == ScipyMethod.COBYLA:
            maxiter = None
        else:
            # Nelder-Mead's simplex initialisation takes one iteration with no callback.
            maxiter = (
                max_iterations + 1
                if self.method == ScipyMethod.NELDER_MEAD
                else max_iterations
            )

        value_and_jac = kwargs.pop("value_and_jac", None)
        jac = kwargs.pop("jac", None) if self.method in _GRADIENT_METHODS else None
        if value_and_jac is not None and self.method in _FUSED_METHODS:
            cost_fn, jac = value_and_jac, True

        options: dict[str, Any] = {"maxiter": maxiter}
        if initial_inverse_hessian is not None:
            options["hess_inv0"] = initial_inverse_hessian

        # The optimisers' BLAS calls are tiny; a thread per core in every process
        # would spin and starve concurrent simulations.
        with _SINGLE_THREADED_BLAS.hold():
            result = minimize(
                cost_fn,
                initial_params.reshape(-1),
                method=self.method.value,
                jac=jac,
                callback=callback_wrapper,
                options=options,
            )

        if caller_stop is not None:
            raise caller_stop
        if cap is not None and iterations >= cap:
            result.message = "Optimisation terminated: reached max_iterations."
        return result

    def reset(self) -> None:
        """Reset the optimizer's internal state.

        ScipyOptimizer does not maintain internal state between optimisation runs,
        so this method is a no-op.
        """
