# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Early stopping and run budgets for variational quantum algorithms."""

import math
import time
import warnings
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from numbers import Integral, Real

import numpy as np

from divi._warnings import find_outside_divi_stacklevel
from divi.backends import CircuitRunner

__all__ = ["EarlyStopping", "RunBudget", "StopReason"]


class StopReason(str, Enum):
    """Why training ended early or failed, or why a growing ansatz stopped.

    The first three members come from :class:`EarlyStopping`.
    ``SHOT_BUDGET_EXHAUSTED`` and ``NON_FINITE`` come from the optimizer, and
    ``WALL_TIME_EXHAUSTED`` and ``DEVICE_SHOTS_EXHAUSTED`` from a
    :class:`RunBudget`.
    ``CONVERGED``, ``RESOLUTION_LIMITED``, ``CYCLE`` and ``MAX_STEPS`` end the
    growth of :class:`~divi.qprog.algorithms.AdaptVQE`, which can also stop on an
    :class:`EarlyStopping` reason across its steps.

    Inherits from ``str`` so that values serialise naturally to JSON
    and can be compared directly with plain strings.
    """

    PATIENCE_EXCEEDED = "patience_exceeded"
    """Cost did not improve by at least ``min_delta`` for ``patience`` consecutive iterations."""

    GRADIENT_BELOW_THRESHOLD = "gradient_below_threshold"
    """L2 norm of the gradient fell below ``grad_norm_threshold``."""

    COST_VARIANCE_SETTLED = "cost_variance_settled"
    """Variance of recent cost values dropped below ``variance_threshold``."""

    SHOT_BUDGET_EXHAUSTED = "shot_budget_exhausted"
    """The optimizer spent its shot budget, e.g. ROSALIN's ``total_shots``."""

    NON_FINITE = "non_finite"
    """The optimizer saw no finite cost, or could not take a finite step."""

    WALL_TIME_EXHAUSTED = "wall_time_exhausted"
    """The run spent its :class:`RunBudget` ``wall_time``."""

    DEVICE_SHOTS_EXHAUSTED = "device_shots_exhausted"
    """The run spent its :class:`RunBudget` ``device_shots``."""

    CONVERGED = "converged"
    """A growing ansatz found no candidate gradient that reaches its threshold."""

    RESOLUTION_LIMITED = "resolution_limited"
    """No candidate gradient was significant at the largest shot budget."""

    CYCLE = "cycle"
    """The growth choices started to repeat."""

    MAX_STEPS = "max_steps"
    """The growth used up ``max_steps``."""


#: Reasons that mean a convergence test passed, so the run counts as a success.
#: A stalled or settled loss is not one: it also stops on plateaus and noise.
CONVERGENCE_REASONS = frozenset(
    {StopReason.GRADIENT_BELOW_THRESHOLD, StopReason.CONVERGED}
)

#: Reasons a :class:`RunBudget` gives; iteration checkpoints do not record them.
BUDGET_REASONS = frozenset(
    {StopReason.WALL_TIME_EXHAUSTED, StopReason.DEVICE_SHOTS_EXHAUSTED}
)


@dataclass(frozen=True)
class RunBudget:
    """Limits for one ``run()`` call of a variational program or a
    :class:`~divi.qprog.ensembles.ProgramEnsemble`, passed as
    ``run(budget=...)``.

    Checked after each optimizer iteration: the first limit reached ends
    training with ``WALL_TIME_EXHAUSTED`` or ``DEVICE_SHOTS_EXHAUSTED``, and
    the final computation runs. The stop is final for that program object,
    but checkpoints leave training open, so
    :meth:`~divi.qprog.VariationalQuantumAlgorithm.load_state` continues from
    the last iteration, finishing a depth or step the budget interrupted.

    Attributes:
        wall_time: Seconds of wall-clock time, queue waits included.
        device_shots: Device shots submitted by every measurement of the run.
            For sampling backends; ``run()`` warns on an analytic one.

    Raises:
        ValueError: If ``wall_time`` is not a positive finite number, or
            ``device_shots`` is not an integer of at least 1.
    """

    wall_time: float | None = None
    device_shots: int | None = None

    def __post_init__(self) -> None:
        if self.wall_time is not None and (
            isinstance(self.wall_time, bool)
            or not isinstance(self.wall_time, Real)
            or not math.isfinite(self.wall_time)
            or self.wall_time <= 0
        ):
            raise ValueError(
                f"wall_time must be a positive finite number; got {self.wall_time!r}."
            )
        if self.device_shots is not None and (
            isinstance(self.device_shots, bool)
            or not isinstance(self.device_shots, Integral)
            or self.device_shots < 1
        ):
            raise ValueError(
                "device_shots must be an integer of at least 1; got "
                f"{self.device_shots!r}."
            )

    def _track(
        self, backend: CircuitRunner, device_shots: Callable[[], int]
    ) -> Callable[[], StopReason | None]:
        """Start the budget and return its check; warn if ``backend`` submits no shots."""
        if self.device_shots is not None and backend.supports_expval:
            warnings.warn(
                f"RunBudget(device_shots=...) is set but backend "
                f"{type(backend).__name__} computes expectation values "
                "analytically (supports_expval=True), so training submits no "
                "device shots. Use a sampling backend, e.g. "
                "MaestroSimulator(force_sampling=True), to budget them.",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
        started = time.perf_counter()
        start_shots = device_shots()

        def check() -> StopReason | None:
            if (
                self.wall_time is not None
                and time.perf_counter() - started >= self.wall_time
            ):
                return StopReason.WALL_TIME_EXHAUSTED
            if (
                self.device_shots is not None
                and device_shots() - start_shots >= self.device_shots
            ):
                return StopReason.DEVICE_SHOTS_EXHAUSTED
            return None

        return check


def validate_run_budget(budget: object) -> RunBudget | None:
    """Return ``budget`` unchanged.

    Raises:
        TypeError: If it is neither ``None`` nor a :class:`RunBudget`.
    """
    if budget is not None and not isinstance(budget, RunBudget):
        raise TypeError(f"budget must be a RunBudget; got {type(budget).__name__}.")
    return budget


class EarlyStopping:
    """Early stopping controller for variational quantum algorithm optimisation.

    Tracks optimisation progress and signals when to stop based on
    configurable criteria.  A single instance is created before the
    optimisation loop and :meth:`check` is called once per iteration.

    Criteria are evaluated in priority order and the first to fire stops the
    loop: patience (always active), then gradient norm, then cost variance.
    Each reports its :class:`StopReason`.

    Args:
        patience: Number of consecutive iterations with no improvement
            (by at least ``min_delta``) before stopping. Must be ≥ 1.
        min_delta: Minimum absolute decrease in ``best_loss`` that counts
            as an improvement.  Must be ≥ 0.
        grad_norm_threshold: If not ``None``, stop when the L2 norm of the
            gradient drops below this value.  Applies to optimizers that compute
            the program's gradient or report one in their callback ``jac``; it
            has no effect otherwise.
        variance_window: Number of recent cost values used to compute the
            rolling variance.  Must be ≥ 2.
        variance_threshold: If not ``None``, stop when the variance of
            the last ``variance_window`` cost values drops below this value.

    Raises:
        ValueError: If any parameter violates its constraints.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-4,
        grad_norm_threshold: float | None = None,
        variance_window: int = 20,
        variance_threshold: float | None = None,
    ) -> None:
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")
        if variance_window < 2:
            raise ValueError(f"variance_window must be >= 2, got {variance_window}")

        self.patience = patience
        self.min_delta = min_delta
        self.grad_norm_threshold = grad_norm_threshold
        self.variance_window = variance_window
        self.variance_threshold = variance_threshold

        # --- Internal state ---
        self._stale_count: int = 0
        self._tracked_best: float = float("inf")
        self._loss_history: deque[float] = deque(maxlen=variance_window)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def check(
        self,
        current_loss: float,
        *,
        grad_norm: float | None = None,
    ) -> StopReason | None:
        """Evaluate all enabled stopping criteria.

        Must be called **once per iteration**, after loss (and optionally
        gradient) computation.

        Args:
            current_loss: The minimum loss value observed at this iteration.
            grad_norm: L2 norm of the current gradient vector, or ``None``
                if gradient information is not available.

        Returns:
            A :class:`StopReason` if any criterion triggered, otherwise
            ``None`` (meaning optimisation should continue).
        """
        # 1. Patience --------------------------------------------------
        if current_loss < self._tracked_best - self.min_delta:
            self._tracked_best = current_loss
            self._stale_count = 0
        else:
            self._stale_count += 1

        if self._stale_count >= self.patience:
            return StopReason.PATIENCE_EXCEEDED

        # 2. Gradient norm ---------------------------------------------
        if (
            self.grad_norm_threshold is not None
            and grad_norm is not None
            and grad_norm < self.grad_norm_threshold
        ):
            return StopReason.GRADIENT_BELOW_THRESHOLD

        # 3. Cost variance ---------------------------------------------
        if self.variance_threshold is not None:
            self._loss_history.append(current_loss)
            if len(self._loss_history) >= self.variance_window:
                variance = float(np.var(self._loss_history))
                if variance < self.variance_threshold:
                    return StopReason.COST_VARIANCE_SETTLED

        return None

    def reset(self) -> None:
        """Reset internal state so the instance can be reused."""
        self._stale_count = 0
        self._tracked_best = float("inf")
        self._loss_history.clear()
