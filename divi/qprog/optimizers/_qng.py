# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import warnings
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from scipy.optimize import OptimizeResult

from divi._warnings import find_outside_divi_stacklevel
from divi.qprog._early_stopping import StopReason

from ._base import Optimizer, build_unconverged_result
from ._linalg import _solve_regularized
from .metrics import (
    MetricEstimator,
    PullbackMetricEstimator,
    _MetricOptimizerMixin,
)

#: Per-parameter update above which a step is reported as overshooting.
_OVERSHOOT_WARN_STEP = np.pi / 4


class QNGOptimizer(_MetricOptimizerMixin, Optimizer):
    """Quantum Natural Gradient optimizer.

    Performs regularised natural-gradient descent

    .. math::
        \\theta \\leftarrow \\theta - \\eta \\, (G + \\lambda I)^{-1} \\nabla L,

    where :math:`\\nabla L` is the parameter-shift gradient and :math:`G` is a
    positive-semidefinite metric tensor. The optimizer is **metric-agnostic**:
    the metric is produced by an injected
    :class:`~divi.qprog.optimizers.metrics.MetricEstimator` strategy
    (default :class:`~divi.qprog.optimizers.metrics.PullbackMetricEstimator`), bound to the program's
    capabilities via :meth:`~divi.qprog.optimizers.Optimizer.build_evaluators`.
    Swapping the estimator changes the metric without changing the optimizer.

    Because the default pullback metric is only PSD — and singular whenever the
    number of parameters exceeds the number of Hamiltonian terms — Tikhonov
    damping is applied before solving the linear system.

    This is a single-point optimizer (``n_param_sets == 1``). The variational
    algorithm wires the estimator's gradient and metric in via
    :meth:`~divi.qprog.optimizers.Optimizer.build_evaluators`; calling
    ``optimize`` directly without ``jac`` and ``metric_fn`` raises ``ValueError``.
    A program with a parameter of unknown frequency, such as a QAOA under
    stochastic or approximate trotterisation, has no parameter-shift rule and
    raises :class:`~divi.pipeline.ContractViolation`: with the default pullback
    metric from ``run()`` and :meth:`~divi.qprog.QuantumProgram.dry_run`, with
    the Fubini–Study metric at the first gradient that adjoint differentiation
    cannot supply. The Fubini–Study metric rejects gate angles that are
    expressions of a parameter rather than the bare parameter. QNG does not
    support checkpointing.

    Args:
        step_size: Learning rate :math:`\\eta` for the parameter update.
        regularization: Tikhonov damping :math:`\\lambda` added to the metric
            diagonal before solving; non-negative. With the ``"tikhonov"``
            solver, ``0`` leaves a singular metric undamped, which ends the run
            with a warning, so use a positive value that is large relative to
            the metric's own scale: the step along a null direction grows as
            :math:`1/\\lambda`, so ``1e-12`` yields a finite but enormous
            update.
        scale_regularization: When ``True``, scale :math:`\\lambda` by
            ``max(1, mean(diag(G)))`` so the damping tracks the metric's
            magnitude instead of being fixed in absolute terms.
        solver: ``"tikhonov"`` solves ``(G + lambda I) delta = grad`` via a
            Cholesky-based symmetric solve (exploits PSD structure).
            ``"pinv"`` instead applies the Moore-Penrose pseudo-inverse of the
            raw (undamped) metric with cutoff ``rcond``.
        rcond: Singular-value cutoff for the ``"pinv"`` solver.
        max_step_norm: If set, clip the L2 norm of the per-iteration parameter
            update ``step_size * (G + lambda I)^-1 grad`` to this value. ``None``
            (default) applies no clip.
        metric_estimator: The strategy that builds the metric ``G`` from the
            program's capabilities. Defaults to
            :class:`~divi.qprog.optimizers.metrics.PullbackMetricEstimator` (the
            Hamiltonian-aware pullback metric). Inject a different estimator to
            change the metric without touching the optimizer.

    .. note::
        Because the pullback metric is only PSD (and singular whenever the
        parameter count exceeds the number of Hamiltonian terms), the
        preconditioned step can grow large along weakly-curved directions when
        ``regularization`` is small relative to the metric scale. A step larger
        than :math:`\\pi/4` in any parameter is reported once per run. A
        non-finite gradient, metric or update, or a damped metric that is not
        positive-definite, ends the run with a warning at the best iterate so far,
        with ``stop_reason=StopReason.NON_FINITE``.
    """

    def __init__(
        self,
        step_size: float = 0.1,
        regularization: float = 1e-3,
        scale_regularization: bool = True,
        solver: Literal["tikhonov", "pinv"] = "tikhonov",
        rcond: float = 1e-6,
        max_step_norm: float | None = None,
        metric_estimator: MetricEstimator | None = None,
    ):
        super().__init__()

        if step_size <= 0:
            raise ValueError(f"step_size must be positive, got {step_size}.")
        if regularization < 0:
            raise ValueError(
                f"regularization must be non-negative, got {regularization}."
            )
        if solver not in ("tikhonov", "pinv"):
            raise ValueError(f"solver must be 'tikhonov' or 'pinv', got {solver!r}.")
        if max_step_norm is not None and max_step_norm <= 0:
            raise ValueError(
                f"max_step_norm must be positive or None, got {max_step_norm}."
            )

        self.step_size = step_size
        self.regularization = regularization
        self.scale_regularization = scale_regularization
        self.solver: Literal["tikhonov", "pinv"] = solver
        self.rcond = rcond
        self.max_step_norm = max_step_norm
        self.metric_estimator = metric_estimator or PullbackMetricEstimator()
        if self.metric_estimator.uses_fidelity_sampling:
            raise ValueError(
                f"{type(self.metric_estimator).__name__} estimates the metric from "
                "sampled fidelity overlaps and supplies no closed-form metric "
                "function, which QNGOptimizer requires. Use QNSPSAOptimizer for "
                "the stochastic-fidelity metric, or pass a closed-form estimator "
                "(PullbackMetricEstimator, FubiniStudyMetricEstimator)."
            )

    @property
    def n_param_sets(self) -> int:
        """Number of parameter sets per step — always ``1`` (single-point)."""
        return 1

    def _compute_natural_gradient(
        self,
        grad: npt.NDArray[np.float64],
        metric: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Precondition ``grad`` with the (regularised) inverse metric.

        Raises :class:`FloatingPointError` when ``grad`` or ``metric`` is
        non-finite, and when the resulting update is.
        """
        if not (np.all(np.isfinite(grad)) and np.all(np.isfinite(metric))):
            raise FloatingPointError(
                "QNGOptimizer received a non-finite gradient or metric. The "
                "iterate has diverged, or the cost function returned a "
                "non-finite value. Lower `step_size`, raise `regularization`, "
                "or set `max_step_norm`."
            )

        delta = _solve_regularized(
            grad,
            metric,
            solver=self.solver,
            regularization=self.regularization,
            scale_regularization=self.scale_regularization,
            rcond=self.rcond,
        )

        update = self.step_size * delta
        if not np.all(np.isfinite(update)):
            raise FloatingPointError(
                "QNGOptimizer produced a non-finite parameter update; the "
                "pullback metric is severely ill-conditioned. Raise "
                "`regularization` or lower `step_size`."
            )

        if self.max_step_norm is not None:
            update_norm = float(np.linalg.norm(update))
            if update_norm > self.max_step_norm:
                delta = delta * (self.max_step_norm / update_norm)
        return delta

    def _warn_if_overshooting(
        self, update: npt.NDArray[np.float64], already_warned: bool
    ) -> bool:
        """Warn once when an update moves any parameter by more than
        :math:`\\pi/4`."""
        if already_warned:
            return True
        largest = float(np.max(np.abs(update)))
        if largest <= _OVERSHOOT_WARN_STEP:
            return False
        warnings.warn(
            f"{type(self).__name__}: a step moved a parameter by {largest:.3g} rad "
            "(more than pi/4), so the update is likely overshooting. Lower "
            "`step_size`, raise `regularization`, or set `max_step_norm`.",
            stacklevel=find_outside_divi_stacklevel(),
        )
        return True

    def optimize(
        self,
        cost_fn: Callable[[npt.NDArray[np.float64]], float | npt.NDArray[np.float64]],
        initial_params: npt.NDArray[np.float64] | None = None,
        callback_fn: Callable[[OptimizeResult], Any] | None = None,
        **kwargs,
    ) -> OptimizeResult:
        """Run natural-gradient descent for ``max_iterations`` steps.

        Args:
            cost_fn: Scalar cost function; called once per iteration at the
                current parameters to record the loss.
            initial_params: Starting parameters (1D, or 2D with a single row).
            callback_fn: Called after each step with an ``OptimizeResult`` whose
                ``x`` is 2D and ``fun`` is 1D, matching the variational-algorithm
                callback contract. May raise ``StopIteration`` for early stopping.
            **kwargs: ``max_iterations`` (default 10), ``jac`` (required gradient
                function), ``metric_fn`` (required metric function). ``rng`` is
                accepted and ignored — QNG is deterministic.

        Returns:
            OptimizeResult: Best evaluated iterate over the run.
        """
        max_iterations = self._resolve_max_iterations(kwargs)
        jac = kwargs.pop("jac", None)
        metric_fn = kwargs.pop("metric_fn", None)
        kwargs.pop("rng", None)  # QNG is deterministic; ignore any provided RNG.

        if jac is None or metric_fn is None:
            raise ValueError(
                "QNGOptimizer requires both a gradient function (`jac`) and a "
                "metric function (`metric_fn`). It is driven by "
                "VariationalQuantumAlgorithm.run(), which supplies both."
            )
        if initial_params is None:
            raise ValueError("QNGOptimizer requires initial_params.")

        theta = np.atleast_1d(np.asarray(initial_params, dtype=np.float64).squeeze())

        best_x = theta.copy()
        best_fun = np.inf
        overshoot_warned = False

        for it in range(max_iterations):
            fun = float(np.asarray(cost_fn(theta)).reshape(-1)[0])
            grad = jac(theta)
            metric = metric_fn(theta)

            if fun < best_fun:
                best_fun = fun
                best_x = theta.copy()

            if callback_fn is not None:
                # StopIteration (early stopping) is intentionally NOT caught —
                # VariationalQuantumAlgorithm.run() handles it.
                callback_fn(
                    OptimizeResult(
                        x=np.atleast_2d(theta.copy()),
                        fun=np.atleast_1d(fun),
                        nit=it + 1,
                        message="Optimisation in progress.",
                    )
                )

            try:
                update = self.step_size * self._compute_natural_gradient(grad, metric)
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                warnings.warn(
                    f"QNGOptimizer stopped at iteration {it + 1} and returned its "
                    f"best iterate: {exc}",
                    stacklevel=find_outside_divi_stacklevel(),
                )
                return build_unconverged_result(
                    best_x,
                    best_fun,
                    it + 1,
                    stop_reason=StopReason.NON_FINITE,
                    message=f"Optimisation stopped: {exc}",
                )
            overshoot_warned = self._warn_if_overshooting(update, overshoot_warned)
            theta = theta - update

        return build_unconverged_result(best_x, best_fun, max_iterations)

    def reset(self) -> None:
        """No-op: QNGOptimizer maintains no internal state between runs."""
