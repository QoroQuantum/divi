# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import OptimizeResult

from divi.qprog._early_stopping import StopReason

from ._base import (
    CheckpointableOptimizer,
    FloatArray,
    OptimizerState,
    argmin_finite,
    build_unconverged_result,
)


class GridSearchState(OptimizerState):
    """Grid search results, kept after a run and saved in checkpoints."""

    all_losses: FloatArray | None
    best_params: FloatArray | None
    best_loss: float | None


class GridSearchOptimizer(CheckpointableOptimizer):
    """Exhaustive grid search optimizer.

    Evaluates all parameter combinations on a user-supplied grid in a
    single iteration and returns the best-performing parameters. Designed
    for low-dimensional parameter spaces like CE-QAOA (gamma, beta). The grid is
    evaluated in one pass regardless of ``max_iterations``. Supports
    checkpointing, restoring the grid and the losses already evaluated.
    """

    _state_model = GridSearchState
    _state: GridSearchState | None = None

    def __init__(
        self,
        param_grid: npt.NDArray[np.float64] | None = None,
        *,
        param_ranges: list[tuple[float, float]] | None = None,
        grid_points: int = 20,
    ):
        """Initialise a grid search optimizer.

        Provide either *param_grid* directly or *param_ranges* + *grid_points*
        to auto-generate the grid.

        Args:
            param_grid: Explicit 2D array of shape ``(n_points, n_params)``
                where each row is a parameter combination to evaluate.
            param_ranges: List of ``(low, high)`` tuples, one per parameter.
                Used with *grid_points* to generate a Cartesian-product grid.
            grid_points: Number of grid points per parameter dimension.
                Only used with *param_ranges*. The grid holds
                ``grid_points ** n_params`` points. Defaults to 20.

        Raises:
            ValueError: If neither *param_grid* nor *param_ranges* is provided,
                or if *param_grid* is not 2D.
        """
        super().__init__()

        if param_grid is not None:
            param_grid = np.asarray(param_grid, dtype=np.float64)
            if param_grid.ndim != 2:
                raise ValueError(f"param_grid must be 2D, got {param_grid.ndim}D.")
            self._param_grid = param_grid
        elif param_ranges is not None:
            axes = [np.linspace(lo, hi, grid_points) for lo, hi in param_ranges]
            mesh = np.meshgrid(*axes, indexing="ij")
            self._param_grid = np.column_stack([m.ravel() for m in mesh]).astype(
                np.float64
            )
        else:
            raise ValueError("Provide either param_grid or param_ranges.")

    @property
    def n_param_sets(self) -> int:
        """Number of parameter sets (grid size)."""
        return len(self._param_grid)

    @property
    def has_resume_state(self) -> bool:
        """Always ``False``: every run evaluates the whole grid again."""
        return False

    def optimize(
        self,
        cost_fn: Callable[[npt.NDArray[np.float64]], float | npt.NDArray[np.float64]],
        initial_params: npt.NDArray[np.float64] | None = None,
        callback_fn: Callable[[OptimizeResult], Any] | None = None,
        **kwargs,
    ) -> OptimizeResult:
        """Evaluate all grid points and return the best parameters.

        The *initial_params* argument is ignored in favour of the grid.
        The optimizer always runs for exactly 1 iteration regardless of
        *max_iterations*.

        Args:
            cost_fn: Cost function accepting a 2D array of parameter sets and
                returning an array of losses.
            initial_params: Ignored (grid is used instead).
            callback_fn: Optional callback with intermediate results.
            **kwargs: Accepts but ignores ``max_iterations`` and ``rng``.

        Returns:
            OptimizeResult with the parameters of the smallest finite loss and
            ``success=True``, since the search is complete. If no grid point has a
            finite loss, the result holds the first grid point, ``fun=inf``,
            ``success=False`` and ``stop_reason=StopReason.NON_FINITE``.
        """
        kwargs.pop("max_iterations", None)
        kwargs.pop("rng", None)

        all_losses = np.atleast_1d(cost_fn(self._param_grid)).astype(np.float64)

        best_idx = argmin_finite(all_losses)
        if best_idx is None:
            best_params, best_loss = None, None
            result = build_unconverged_result(
                self._param_grid[0].copy(),
                np.inf,
                1,
                stop_reason=StopReason.NON_FINITE,
                message="No grid point produced a finite loss.",
            )
        else:
            best_params = self._param_grid[best_idx].copy()
            best_loss = float(all_losses[best_idx])
            result = OptimizeResult(
                x=best_params,
                fun=best_loss,
                nit=1,
                success=True,
                message="Optimisation terminated: every grid point was evaluated.",
            )
        self._state = GridSearchState.model_construct(
            config=self.get_config(),
            all_losses=all_losses,
            best_params=best_params,
            best_loss=best_loss,
        )

        if callback_fn:
            callback_fn(OptimizeResult(x=self._param_grid, fun=all_losses))

        return result

    def get_config(self) -> dict[str, Any]:
        """Return constructor configuration for checkpoint reconstruction."""
        return {"param_grid": self._param_grid.tolist()}
