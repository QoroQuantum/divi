# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import copy
import logging
import math
from collections.abc import Sequence
from dataclasses import replace
from numbers import Real

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

from divi.backends import CircuitRunner
from divi.circuits import MetaCircuit
from divi.hamiltonians.trotterization import (
    ExactTrotterization,
    QDrift,
    TrotterizationStrategy,
)
from divi.qprog.algorithms import TimeEvolution
from divi.qprog.algorithms._time_evolution import (
    _IncrementalTrajectory,
    _validate_trotter_settings,
)
from divi.qprog.initial_states import InitialState

from ._base import ProgramEnsemble, ReportingLevel, _derive_child_seed

logger = logging.getLogger(__name__)

# Below this many time points the cost of building the parametric template
# (one symbolic ``_build_meta_circuit`` call) outweighs the savings from
# sharing it across programs.
_CACHE_MIN_TIME_POINTS = 4

_INCREMENTAL_PROGRAM_KEY = "trajectory"


def _count_steps(time_points: Sequence[float], dt: float) -> list[int]:
    """Count the steps of ``dt`` that reach each time point.

    Raises:
        ValueError: If ``dt`` is not a positive finite number, or a time point
            is not a non-negative whole multiple of it.
    """
    if isinstance(dt, bool) or not isinstance(dt, Real) or not 0 < dt < math.inf:
        raise ValueError(f"dt must be a positive finite number, got {dt!r}.")
    steps = []
    for t in time_points:
        ratio = t / dt
        if not (
            0 <= ratio < math.inf
            and math.isclose(round(ratio) * dt, t, rel_tol=1e-6, abs_tol=1e-12)
        ):
            raise ValueError(
                f"Time point {t!r} is not a non-negative whole multiple of dt={dt!r}."
            )
        steps.append(round(ratio))
    if len(set(steps)) != len(steps):
        raise ValueError(f"Several time points fall on the same step of dt={dt!r}.")
    return steps


def _time_point_seed(seed: int | None, time: float) -> int | None:
    """Child seed of ``seed`` keyed by ``time``; ``None`` stays unseeded."""
    return _derive_child_seed(seed, int(np.float64(time).view(np.uint64)))


class TimeEvolutionTrajectory(ProgramEnsemble):
    """Run TimeEvolution across multiple time points in parallel.

    Creates one :class:`~divi.qprog.algorithms.TimeEvolution` program per
    time point, executes them via :class:`~divi.qprog.ensembles.ProgramEnsemble` (with optional
    batch-merged circuit submission), and aggregates results into a
    time-ordered mapping.

    Example::

        trajectory = TimeEvolutionTrajectory(
            hamiltonian=to_spo({"XI": 1.0, "IX": 1.0}),
            time_points=[0.0, 0.5, 1.0, 1.5],
            backend=backend,
        )
        trajectory.run()
        results = trajectory.aggregate_results()
        # results: {0.0: {...}, 0.5: {...}, 1.0: {...}, 1.5: {...}}
    """

    def __init__(
        self,
        hamiltonian: SparsePauliOp,
        time_points: Sequence[float] | npt.NDArray[np.floating],
        *,
        backend: CircuitRunner,
        trotterization_strategy: TrotterizationStrategy | None = None,
        n_steps: int | None = None,
        dt: float | None = None,
        order: int = 1,
        initial_state: InitialState | None = None,
        observable: SparsePauliOp | Sequence[SparsePauliOp] | None = None,
        seed: int | None = None,
        **kwargs,
    ):
        """Initialise TimeEvolutionTrajectory.

        Args:
            hamiltonian: Hamiltonian to evolve under.
            time_points: List of evolution times. One program is created per
                time point, unless the trajectory evolves incrementally.
            backend: Quantum circuit execution backend.
            trotterization_strategy: Strategy for term selection
                (``ExactTrotterization``, ``QDrift``). Defaults to ``ExactTrotterization()``.
                Copied per program for thread safety; a seeded ``QDrift`` gets
                an independent seed derived from its own and the time value,
                so each time point's draws do not depend on the other points.
            n_steps: Number of Trotter steps per time point. Defaults to 1.
            dt: Fixed Trotter step instead of ``n_steps``; every time point must
                be a non-negative whole multiple of it. Requires
                ``ExactTrotterization``. With an ``observable``, no
                ``qem_protocol`` and a backend that
                :attr:`~divi.backends.CircuitRunner.supports_incremental_evolution`,
                one program evolves the state through every time point in a
                single submission; otherwise each time point runs on its own.
                A checkpoint restores only onto a backend that makes the same
                choice.
            order: Suzuki-Trotter order (1 or even).
            initial_state: Initial state preparation (:class:`~divi.qprog.initial_states.InitialState` instance).
                Defaults to ``ZerosState()`` if None.
            observable: If None, measure probabilities; else the expectation
                value of one observable, or of each observable in a sequence.
            seed: Random seed for reproducible results. Each time point runs
                with an independent seed derived from it and the time value.
            **kwargs: Forwarded verbatim to every program the trajectory
                creates.  Use this for
                ``grouping_strategy``, ``shot_distribution``, ``precision``,
                and any other ``QuantumProgram`` / ``ObservableMeasuringMixin``
                kwarg that should apply uniformly across the trajectory.
                ``reporting_level`` is consumed here rather than forwarded,
                and accepts a
                :class:`~divi.qprog.ensembles.ReportingLevel` controlling how much
                live progress is shown.

        Raises:
            ValueError: If ``time_points`` is empty or has duplicates; if both
                ``n_steps`` and ``dt`` are given, or ``dt`` is given with a
                non-``ExactTrotterization`` strategy; if ``dt`` is not a
                positive finite number or a time point is not a non-negative
                whole multiple of it; or if ``n_steps`` is not a positive
                integer or ``order`` is neither 1 nor an even integer.
        """
        super().__init__(
            backend=backend,
            reporting_level=kwargs.pop("reporting_level", ReportingLevel.COMPACT),
        )

        time_points = list(time_points)
        if len(time_points) == 0:
            raise ValueError("time_points must not be empty.")
        if len(set(time_points)) != len(time_points):
            raise ValueError("time_points must not contain duplicates.")
        if dt is not None:
            if n_steps is not None:
                raise ValueError("Pass either n_steps or dt, not both.")
            if not isinstance(trotterization_strategy, ExactTrotterization | None):
                raise ValueError("dt requires ExactTrotterization.")
        n_steps, order = _validate_trotter_settings(
            1 if n_steps is None else n_steps, order
        )

        self._hamiltonian = hamiltonian
        self._time_points = time_points
        self._trotterization_strategy = trotterization_strategy
        self._n_steps = n_steps
        self._fixed_step = None if dt is None else (dt, _count_steps(time_points, dt))
        self._order = order
        self._initial_state = initial_state
        self._observable = observable
        self._seed = seed
        self._extra_kwargs = kwargs

    def create_programs(self, state=None):
        """Create one program per time point, or one for an incremental trajectory."""
        super().create_programs()

        if self._fixed_step is not None and self._can_evolve_incrementally():
            dt, step_counts = self._fixed_step
            self._programs[_INCREMENTAL_PROGRAM_KEY] = _IncrementalTrajectory(
                trotterization_strategy=copy.deepcopy(self._trotterization_strategy),
                time=dt,
                seed=self._seed,
                steps=step_counts,
                **self._build_program_kwargs(),
            )
            return

        template_meta = self._maybe_build_template()
        if self._fixed_step is None:
            n_steps = [self._n_steps] * len(self._time_points)
        else:
            # t = 0 still needs one (zero-length) step.
            n_steps = [max(k, 1) for k in self._fixed_step[1]]

        for t, steps in zip(self._time_points, n_steps):
            program = TimeEvolution(
                trotterization_strategy=self._strategy_for(t),
                time=t,
                n_steps=steps,
                seed=_time_point_seed(self._seed, t),
                **self._build_program_kwargs(),
            )
            program._template_meta = template_meta
            self._programs[f"t={t}"] = program

    def _build_program_kwargs(self) -> dict:
        """Build the keyword arguments every program of this trajectory shares."""
        return {
            "hamiltonian": self._hamiltonian,
            "order": self._order,
            "initial_state": self._initial_state,
            "observable": self._observable,
            "backend": self.backend,
            **self._extra_kwargs,
        }

    def _can_evolve_incrementally(self) -> bool:
        """Whether the fixed-step trajectory can run as one evolution."""
        return (
            self._observable is not None
            and self._extra_kwargs.get("qem_protocol") is None
            and self.backend.supports_incremental_evolution
        )

    def _strategy_for(self, time: float) -> TrotterizationStrategy | None:
        """The strategy for the program at ``time``, reseeded when it samples
        with a fixed seed."""
        strategy = self._trotterization_strategy
        # A budgetless QDrift samples nothing, and ``replace`` would repeat its warning.
        if (
            isinstance(strategy, QDrift)
            and strategy.seed is not None
            and strategy.sampling_budget is not None
        ):
            return replace(strategy, seed=_time_point_seed(strategy.seed, time))
        return copy.deepcopy(strategy)

    def _maybe_build_template(self) -> MetaCircuit | None:
        """Build a parametric MetaCircuit, with the evolution time as its one
        parameter, shared across all time-point programs, or return ``None``
        when caching does not apply.

        The template is built only when the trotterization strategy is
        :class:`ExactTrotterization` (QDrift's per-program random sampling
        means each program's circuit topology differs), there is no ``dt``,
        and the number of time points clears :data:`_CACHE_MIN_TIME_POINTS`.
        Any exception raised by the symbolic-time probe is logged at WARNING
        and the trajectory falls back to per-program circuit construction.
        """
        strategy = self._trotterization_strategy
        if strategy is not None and not isinstance(strategy, ExactTrotterization):
            return None
        if self._fixed_step is not None:
            return None
        if len(self._time_points) < _CACHE_MIN_TIME_POINTS:
            return None

        t_param = Parameter("t")
        try:
            probe = TimeEvolution(
                trotterization_strategy=copy.deepcopy(self._trotterization_strategy),
                time=t_param,
                n_steps=self._n_steps,
                seed=self._seed,
                **self._build_program_kwargs(),
            )
            result = probe.trotterization_strategy.process_hamiltonian(
                probe._initial_spec()
            )
            template = probe._build_meta_circuit(result, ham_id=0)
        except Exception:
            logger.warning(
                "TimeEvolutionTrajectory: parametric template build failed; "
                "falling back to per-program circuit construction.",
                exc_info=True,
            )
            return None

        if not template.circuit_bodies:
            logger.warning(
                "TimeEvolutionTrajectory: probe produced an empty MetaCircuit; "
                "falling back to per-program circuit construction."
            )
            return None

        return replace(template, parameters=(t_param,))

    def aggregate_results(self) -> dict[float, dict | float | list[float]]:
        """Aggregate results into a time-ordered mapping.

        Returns:
            dict mapping each time point to its result. The value is a
            ``dict[str, float]`` of probabilities when no observable is set,
            a ``float`` expectation value for one observable, or a
            ``list[float]`` with one value per observable for a sequence.
        """
        self._check_ready_for_aggregation()
        if (trajectory := self._programs.get(_INCREMENTAL_PROGRAM_KEY)) is not None:
            return {
                float(t): value
                for t, value in zip(self._time_points, trajectory.results, strict=True)
            }
        return {float(t): self._programs[f"t={t}"].results for t in self._time_points}

    def visualize_results(self):
        """Plot the expectation-value trajectory over time.

        Requires that the trajectory was run with an ``observable``. A
        sequence of observables is drawn as one line per observable.

        Raises:
            RuntimeError: If no observable was set (probability mode).
        """
        if self._observable is None:
            raise RuntimeError(
                "visualize_results() requires an observable. "
                "Set observable= when creating the trajectory."
            )

        results = self.aggregate_results()
        times = list(results.keys())
        series = np.atleast_2d(np.asarray(list(results.values()), dtype=float).T)

        for index, values in enumerate(series):
            plt.plot(
                times,
                values,
                marker="o",
                label=f"Observable {index}" if len(series) > 1 else None,
            )
        if len(series) > 1:
            plt.legend()
        plt.xlabel("Time")
        plt.ylabel("Expectation value")
        plt.title("Time Evolution Trajectory")
        plt.show()
