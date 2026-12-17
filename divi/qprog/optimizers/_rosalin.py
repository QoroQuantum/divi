# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Shot-adaptive ROSALIN optimisation."""

from collections.abc import Callable
from numbers import Integral
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from scipy.optimize import OptimizeResult

from divi.pipeline import ContractViolation
from divi.qprog._early_stopping import StopReason
from divi.qprog._parameter_space import ParameterSpace
from divi.qprog.mixins import DataBindingMixin

from ._base import (
    CheckpointableOptimizer,
    FloatArray,
    IntArray,
    OptimizerState,
    build_unconverged_result,
)


def _compute_icans_shots_and_gains(
    gradient_ema: npt.NDArray[np.float64],
    variance_ema: npt.NDArray[np.float64],
    *,
    learning_rate: float,
    lipschitz: float,
    bias_term: float,
    min_shots: int,
    evaluation_counts: npt.NDArray[np.int64] | None = None,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Compute the iCANS allocation and expected gain from paper equations 10–11."""
    factor = 2 * lipschitz * learning_rate / (2 - lipschitz * learning_rate)
    denominator = np.square(gradient_ema) + bias_term
    raw_shots = factor * variance_ema / denominator
    finite_shots = np.nan_to_num(
        raw_shots,
        nan=float(min_shots),
        posinf=float(np.iinfo(np.int32).max),
        neginf=float(min_shots),
    )
    shots = np.maximum(np.ceil(finite_shots), min_shots).astype(np.int64)

    gains = (
        (learning_rate - lipschitz * learning_rate**2 / 2) * np.square(gradient_ema)
        - lipschitz * learning_rate**2 * variance_ema / (2 * shots)
    ) / shots

    # ``smax`` is the shot count at the best-gain coordinate, not that
    # coordinate's integer index.
    gains_per_evaluation = (
        gains if evaluation_counts is None else gains / evaluation_counts
    )
    smax = int(shots[int(np.nanargmax(gains_per_evaluation))])
    return np.clip(shots, min_shots, smax), gains


def _compute_gcans_shots(
    gradient_ema: npt.NDArray[np.float64],
    variance_ema: npt.NDArray[np.float64],
    *,
    learning_rate: float,
    lipschitz: float,
    bias_term: float,
    min_shots: int,
    evaluation_counts: npt.NDArray[np.int64] | None = None,
) -> npt.NDArray[np.int64]:
    """Compute paper equation 13, generalised to unequal shift-rule costs."""
    factor = 2 * lipschitz * learning_rate / (2 - lipschitz * learning_rate)
    standard_deviations = np.sqrt(np.maximum(variance_ema, 0.0))
    costs = (
        np.ones_like(standard_deviations)
        if evaluation_counts is None
        else np.asarray(evaluation_counts, dtype=np.float64)
    )
    if np.any(costs <= 0):
        raise ValueError("evaluation_counts must be positive.")

    weighted_deviation = np.sum(standard_deviations * np.sqrt(costs))
    denominator = float(gradient_ema @ gradient_ema) + bias_term
    raw_shots = (
        factor
        * standard_deviations
        * weighted_deviation
        / (np.sqrt(costs) * denominator)
    )
    finite_shots = np.nan_to_num(
        raw_shots,
        nan=float(min_shots),
        posinf=float(np.iinfo(np.int32).max),
        neginf=float(min_shots),
    )
    return np.maximum(np.ceil(finite_shots), min_shots).astype(np.int64)


def _fit_shots_to_budget(
    shots: npt.NDArray[np.int64],
    *,
    evaluation_counts: npt.NDArray[np.int64],
    max_cost: int,
    min_shots: int,
) -> npt.NDArray[np.int64]:
    """Scale an iCANS allocation down while preserving its relative excess."""
    if int(shots @ evaluation_counts) <= max_cost:
        return shots

    minimum = np.full_like(shots, min_shots)
    excess = shots - minimum
    capacity = max_cost - int(minimum @ evaluation_counts)
    scaled = excess * (capacity / int(excess @ evaluation_counts))
    allocated = np.floor(scaled).astype(np.int64)
    remainder = capacity - int(allocated @ evaluation_counts)
    if remainder > 0:
        fractional_order = np.argsort(-(scaled - allocated), kind="stable")
        costs = evaluation_counts.tolist()
        for index in fractional_order:
            evaluation_cost = costs[index]
            if evaluation_cost <= remainder:
                allocated[index] += 1
                remainder -= evaluation_cost
    return minimum + allocated


def _resolve_shift_rule_layout(
    shifts: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
    n_params: int,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
]:
    """Validate a shift rule and identify each evaluation's parameter."""
    shifts = np.asarray(shifts, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if shifts.ndim != 2 or shifts.shape[1] != n_params:
        raise ValueError("shift_rule shifts must have shape (n_evaluations, n_params).")
    if weights.shape != (n_params, shifts.shape[0]):
        raise ValueError(
            "shift_rule weights must have shape (n_params, n_evaluations)."
        )

    active = weights != 0
    active_per_evaluation = np.sum(active, axis=0)
    if np.any(active_per_evaluation != 1):
        raise ValueError(
            "RosalinOptimizer requires each shift-rule evaluation to contribute "
            "to exactly one gradient coordinate."
        )
    evaluation_counts = np.sum(active, axis=1).astype(np.int64)
    if np.any(evaluation_counts == 0):
        raise ValueError("shift_rule must estimate every gradient coordinate.")
    owners = np.argmax(active, axis=0).astype(np.int64)
    return shifts, weights, owners, evaluation_counts


class RosalinState(OptimizerState):
    """ROSALIN run state, kept between runs and saved in checkpoints."""

    theta: FloatArray
    shots: IntArray
    gradient_ema: FloatArray
    variance_ema: FloatArray
    last_x: FloatArray
    last_fun: float
    shots_used: int
    nit: int


class RosalinOptimizer(CheckpointableOptimizer):
    r"""ROSALIN with random operator sampling and adaptive shot allocation.

    Each iteration evaluates the current loss and the program's complete
    parameter-shift recipe in one batch. The gradient coordinates receive
    independent adaptive sample counts; generalised rules may use more than two
    evaluations per coordinate. The current loss uses ``min_shots`` as
    iteration telemetry; noisy current-point estimates are never compared to
    select a best iterate. All samples count toward ``total_shots``. When the
    cost function declares ``default_shots``, as a variational program's does
    (the backend's shot count), the run ends by measuring its final iterate
    with that many samples, outside ``total_shots``; that point and loss are the
    result. A run ended by :class:`~divi.qprog.EarlyStopping` keeps the last
    telemetry loss instead.

    ``allocation="icans"`` is the individual CANS rule (Kübler et al., *Quantum*
    4, 263, 2020) used by ROSALIN (Arrasmith et al., arXiv:2004.06252);
    ``allocation="gcans"`` is the global gain-per-shot rule (Gu et al.,
    arXiv:2108.10434). Supports checkpointing, restoring the iterate, shots used
    and adaptive allocation state. See :ref:`rosalin-optimizer` for
    the backends and measurement settings it accepts.

    Args:
        learning_rate: Constant gradient-descent step size :math:`\alpha`.
        total_shots: Maximum estimator-sample budget for the whole run. This is
            distinct from the backend's per-circuit ``shots`` setting. It is a
            hard ceiling for the optimisation, not a target: ``max_iterations``
            may terminate the run with budget remaining. The final measurement
            is not counted against it.
        lipschitz: Gradient Lipschitz bound :math:`L`. The ROSALIN paper
            recommends the Hamiltonian coefficient L1 norm.
        min_shots: Persistent minimum samples allocated to every expectation
            estimate. Must be at least two to estimate variance.
        ema_decay: Exponential-moving-average decay :math:`\mu`.
        bias: Positive stabiliser :math:`b` in the allocation denominator.
        allocation: Adaptive allocation rule. ``"icans"`` optimises each
            gradient coordinate independently and retains the original ``smax``
            cap; ``"gcans"`` optimises expected improvement per total gradient
            shot across the complete gradient and does not use that cap.
    """

    #: Always ``True``: :meth:`optimize` needs a cost function that returns
    #: shot-noise variances alongside its values.
    requires_variance = True
    _state_model = RosalinState
    _state: RosalinState | None = None

    def __init__(
        self,
        learning_rate: float,
        total_shots: int,
        lipschitz: float,
        min_shots: int = 2,
        ema_decay: float = 0.99,
        bias: float = 1e-6,
        allocation: Literal["icans", "gcans"] = "icans",
    ):
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}.")
        if isinstance(total_shots, bool) or not isinstance(total_shots, Integral):
            raise TypeError("total_shots must be an integer.")
        if total_shots < 1:
            raise ValueError(f"total_shots must be positive, got {total_shots}.")
        if lipschitz <= 0:
            raise ValueError(f"lipschitz must be positive, got {lipschitz}.")
        if learning_rate >= 2 / lipschitz:
            raise ValueError(
                "learning_rate must be strictly smaller than 2 / lipschitz."
            )
        if isinstance(min_shots, bool) or not isinstance(min_shots, Integral):
            raise TypeError("min_shots must be an integer.")
        if min_shots < 2:
            raise ValueError(f"min_shots must be >= 2, got {min_shots}.")
        if not 0 <= ema_decay < 1:
            raise ValueError(
                f"ema_decay must satisfy 0 <= ema_decay < 1, got {ema_decay}."
            )
        if bias <= 0:
            raise ValueError(f"bias must be positive, got {bias}.")
        if allocation not in ("icans", "gcans"):
            raise ValueError(
                f"allocation must be either 'icans' or 'gcans', got {allocation!r}."
            )

        self.learning_rate = float(learning_rate)
        self.total_shots = int(total_shots)
        self.lipschitz = float(lipschitz)
        self.min_shots = int(min_shots)
        self.ema_decay = float(ema_decay)
        self.bias = float(bias)
        self.allocation = allocation

    @property
    def n_param_sets(self) -> int:
        """Number of independent iterates optimised at once."""
        return 1

    def validate_program(self, program) -> None:
        """Require known frequencies for every parameter, a loss linear in the
        cost values, a data-binding loss that is the mean or sum of predictions,
        and a measurement stage that random estimator samples can run through on
        the program's backend."""
        program.parameter_space.require_known_frequencies()
        if not program._has_constant_slopes:
            raise ContractViolation(
                f"RosalinOptimizer applies the parameter-shift rule to the loss, "
                f"but {type(program).__name__}'s loss is not linear in the measured "
                "expectation values. Use SPSAOptimizer or a gradient-free optimizer."
            )
        if (
            isinstance(program, DataBindingMixin)
            and program.feature_batch is not None
            and (
                program.sample_loss is not None
                or program.loss_reduction not in ("mean", "sum")
            )
        ):
            raise ContractViolation(
                "RosalinOptimizer needs a data-binding loss that is the mean or sum "
                "of the predictions, not a supervised loss or a custom "
                "loss_reduction. Use SPSAOptimizer or a gradient-free optimizer."
            )
        program._make_measurement_stage().check_estimator_sampling(program.backend)

    def build_evaluators(self, program) -> dict[str, Callable[..., Any]]:
        """Bind the program's generalised parameter-shift recipe."""
        return {"shift_rule": lambda: program._grad_shift_rule}

    def optimize(
        self,
        cost_fn: Callable[..., Any],
        initial_params: npt.NDArray[np.float64] | None = None,
        callback_fn: Callable[[OptimizeResult], Any] | None = None,
        **kwargs,
    ) -> OptimizeResult:
        """Optimise until the shot budget or ``max_iterations`` is exhausted.

        Args:
            cost_fn: Variance-aware loss. It must declare
                ``supports_variance=True``, and accept ``estimator_samples`` and
                ``return_variance``.
            initial_params: One parameter set, required on a fresh run.
            callback_fn: Called after each iteration with an
                :class:`~scipy.optimize.OptimizeResult`.
            **kwargs: ``max_iterations`` (at least 1; defaults to 10) and the
                ``shift_rule`` evaluator supplied by :meth:`build_evaluators`.
                Without a ``shift_rule``, the rule for frequency-1 parameters
                is used. ``rng``, ``jac`` and ``metric_fn`` are
                ignored.

        Returns:
            An :class:`~scipy.optimize.OptimizeResult` with the final iterate
            in ``x``, its loss in ``fun``, and ``shots_used``. ``stop_reason``
            is ``StopReason.SHOT_BUDGET_EXHAUSTED`` when the shot budget ended
            the run.

        Raises:
            TypeError: If ``cost_fn`` does not declare ``supports_variance``.
            ValueError: If ``initial_params`` is missing on a fresh run, is not
                one non-empty parameter set, or ``total_shots`` cannot cover
                one iteration.
        """
        max_iterations = self._resolve_max_iterations(kwargs)
        shift_rule = kwargs.pop("shift_rule", None)
        kwargs.pop("rng", None)
        kwargs.pop("jac", None)
        kwargs.pop("metric_fn", None)
        if not bool(getattr(cost_fn, "supports_variance", False)):
            raise TypeError(
                "RosalinOptimizer requires a variance-aware cost function that "
                "declares supports_variance=True."
            )

        if self._state is None:
            if initial_params is None:
                raise ValueError("RosalinOptimizer requires initial_params.")
            theta = np.atleast_1d(
                np.asarray(initial_params, dtype=np.float64).squeeze()
            )
            if theta.ndim != 1:
                raise ValueError(
                    "initial_params must contain exactly one parameter set."
                )
        else:
            theta = self._state.theta.copy()
        n_params = theta.size
        if n_params == 0:
            raise ValueError("initial_params must contain at least one parameter.")
        rule = (
            ParameterSpace(((1.0, 1),) * n_params).compute_shift_rule()
            if shift_rule is None
            else shift_rule()
        )
        rule_shifts, rule_weights = rule
        shifts, weights, owners, evaluation_counts = _resolve_shift_rule_layout(
            rule_shifts, rule_weights, n_params
        )
        uses = weights != 0
        squared_weights = np.square(weights)
        minimum_iteration_cost = self.min_shots * (1 + int(np.sum(evaluation_counts)))
        if self.total_shots < minimum_iteration_cost:
            raise ValueError(
                "total_shots is too small for one ROSALIN iteration: "
                f"need at least {minimum_iteration_cost}, got {self.total_shots}."
            )

        if self._state is None:
            shots = np.full(n_params, self.min_shots, dtype=np.int64)
            gradient_ema = np.zeros(n_params, dtype=np.float64)
            variance_ema = np.zeros(n_params, dtype=np.float64)
            last_x = theta.copy()
            last_fun = np.inf
            shots_used = 0
            nit = 0
        else:
            if self._state.shots.shape != (n_params,):
                raise ValueError(
                    "The resumed ROSALIN state does not match the parameter count."
                )
            shots = self._state.shots.copy()
            gradient_ema = self._state.gradient_ema.copy()
            variance_ema = self._state.variance_ema.copy()
            last_x = self._state.last_x.copy()
            last_fun = self._state.last_fun
            shots_used = self._state.shots_used
            nit = self._state.nit

        end_iteration = nit + max_iterations
        while nit < end_iteration:
            remaining_shots = self.total_shots - shots_used
            max_gradient_cost = remaining_shots - self.min_shots
            if max_gradient_cost < self.min_shots * int(np.sum(evaluation_counts)):
                break
            shots = _fit_shots_to_budget(
                shots,
                evaluation_counts=evaluation_counts,
                max_cost=max_gradient_cost,
                min_shots=self.min_shots,
            )
            evaluated_shots = shots.copy()
            evaluation_samples = shots[owners]
            iteration_cost = self.min_shots + int(np.sum(evaluation_samples))

            shifted = np.vstack((theta, shifts + theta))
            estimator_samples = (self.min_shots, *evaluation_samples.tolist())

            values, variances = cost_fn(
                shifted,
                estimator_samples=estimator_samples,
                return_variance=True,
            )

            values = np.asarray(values, dtype=np.float64).reshape(-1)
            variances = np.asarray(variances, dtype=np.float64).reshape(-1)
            if values.size != shifts.shape[0] + 1 or variances.size != values.size:
                raise ValueError(
                    "The ROSALIN cost function returned an unexpected number of "
                    "values or variances."
                )

            fun = float(values[0])
            # Mask before summing so one bad evaluation only invalidates the
            # coordinates whose shift rule uses it.
            evaluations, eval_variances = values[1:], variances[1:]
            gradient = weights @ np.where(np.isfinite(evaluations), evaluations, 0.0)
            gradient[uses @ ~np.isfinite(evaluations)] = np.nan
            single_shot_variance = squared_weights @ np.where(
                np.isfinite(eval_variances), evaluation_samples * eval_variances, 0.0
            )
            single_shot_variance[uses @ ~np.isfinite(eval_variances)] = np.nan
            finite_gradient = np.where(np.isfinite(gradient), gradient, 0.0)
            finite_variance = np.where(
                np.isfinite(single_shot_variance),
                np.maximum(single_shot_variance, 0.0),
                variance_ema,
            )

            shots_used += iteration_cost
            nit += 1
            last_fun = fun
            last_x = theta.copy()
            theta = theta - self.learning_rate * finite_gradient

            gradient_ema = (
                self.ema_decay * gradient_ema + (1 - self.ema_decay) * finite_gradient
            )
            variance_ema = (
                self.ema_decay * variance_ema + (1 - self.ema_decay) * finite_variance
            )
            correction = 1 - self.ema_decay**nit
            corrected_gradient = gradient_ema / correction
            corrected_variance = variance_ema / correction
            allocation_kwargs = {
                "learning_rate": self.learning_rate,
                "lipschitz": self.lipschitz,
                "bias_term": self.bias * self.ema_decay ** (nit - 1),
                "min_shots": self.min_shots,
                "evaluation_counts": evaluation_counts,
            }
            if self.allocation == "icans":
                shots, _ = _compute_icans_shots_and_gains(
                    corrected_gradient,
                    corrected_variance,
                    **allocation_kwargs,
                )
            else:
                shots = _compute_gcans_shots(
                    corrected_gradient,
                    corrected_variance,
                    **allocation_kwargs,
                )

            self._state = RosalinState.model_construct(
                config=self.get_config(),
                theta=theta.copy(),
                shots=shots.copy(),
                gradient_ema=gradient_ema.copy(),
                variance_ema=variance_ema.copy(),
                last_x=last_x.copy(),
                last_fun=last_fun,
                shots_used=shots_used,
                nit=nit,
            )

            if callback_fn is not None:
                callback_fn(
                    OptimizeResult(
                        x=np.atleast_2d(last_x.copy()),
                        fun=np.atleast_1d(fun),
                        jac=np.atleast_2d(finite_gradient.copy()),
                        gradient_variance=finite_variance.copy(),
                        shots_per_parameter=evaluated_shots,
                        shots_used=shots_used,
                        nit=nit,
                        track_best=False,
                        message="Optimisation in progress.",
                    )
                )

        final_samples = getattr(cost_fn, "default_shots", None)
        if nit and final_samples is not None:
            # Iteration losses are min_shots telemetry; measure the final iterate
            # with the backend's shot count, outside total_shots.
            values, _ = cost_fn(
                np.atleast_2d(theta),
                estimator_samples=(int(final_samples),),
                return_variance=True,
            )
            last_x = theta
            last_fun = float(np.asarray(values, dtype=np.float64).reshape(-1)[0])

        if self.total_shots - shots_used < minimum_iteration_cost and np.isfinite(
            last_fun
        ):
            return build_unconverged_result(
                last_x,
                last_fun,
                nit,
                stop_reason=StopReason.SHOT_BUDGET_EXHAUSTED,
                message="Optimisation terminated: total_shots budget exhausted.",
                shots_used=shots_used,
            )
        return build_unconverged_result(last_x, last_fun, nit, shots_used=shots_used)

    def get_config(self) -> dict[str, Any]:
        """Return constructor configuration for checkpoint reconstruction."""
        return {
            "learning_rate": self.learning_rate,
            "total_shots": self.total_shots,
            "lipschitz": self.lipschitz,
            "min_shots": self.min_shots,
            "ema_decay": self.ema_decay,
            "bias": self.bias,
            "allocation": self.allocation,
        }
