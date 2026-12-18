# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import logging
import os
import shutil
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import (
    Callable,
    Container,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from numbers import Integral
from pathlib import Path
from threading import Event
from typing import Any, Self
from warnings import warn

import numpy as np
import numpy.typing as npt

from divi._warnings import find_outside_divi_stacklevel
from divi.backends import CircuitRunner
from divi.exceptions import ExecutionCancelledError
from divi.pipeline import EnsembleReports
from divi.qprog import (
    QuantumProgram,
    RunBudget,
    StopReason,
    VariationalQuantumAlgorithm,
)
from divi.qprog._batch_coordinator import (
    BatchConfig,
    BatchMode,
    _BatchCoordinator,
    _ProxyBackend,
)
from divi.qprog._early_stopping import BUDGET_REASONS, validate_run_budget
from divi.qprog._program_checkpoint import ProgramCheckpoint, VQACheckpoint
from divi.qprog.checkpointing import (
    CheckpointConfig,
    CheckpointCorruptedError,
    CheckpointNotFoundError,
)
from divi.qprog.checkpointing.names import PROGRAM_COMPLETION_FILE
from divi.qprog.checkpointing.write import atomic_write, write_program_completion
from divi.qprog.ensembles._checkpoint import (
    ROUND_COMPLETION_FILE,
    ROUND_START_FILE,
    ProgramRoundRecord,
    RoundCompletionCheckpoint,
    RoundStartCheckpoint,
    _encode_program_id,
    _find_ensemble_checkpoint,
    _list_round_candidates,
    _load_round,
    _program_checkpoint_path,
    _round_dir,
)
from divi.qprog.mixins import SolutionSamplingMixin
from divi.qprog.optimizers import CheckpointableOptimizer
from divi.reporting._events import (
    AdvanceEvent,
    FinishEvent,
    ProgressEmitter,
    ProgressScope,
    RegisterEvent,
    ShowEvent,
    TerminalStatus,
    discard_progress_event,
)
from divi.reporting._rich import render_failure
from divi.reporting._session import (
    DEFAULT_FINISHED_DETAIL,
    ProgressSession,
    RunScope,
    _environment_disables_progress,
    bind_run_scope,
)
from divi.reporting._state import ProgressState

_MAX_PANEL_PROGRAMS = 3


logger = logging.getLogger(__name__)

# Non-blocking runs not yet joined, cancelled at exit.
_UNJOINED_ENSEMBLES: "set[ProgramEnsemble]" = set()


def _clean_up_unjoined_ensembles() -> None:
    """Cancel every non-blocking run still unjoined at exit."""
    for ensemble in list(_UNJOINED_ENSEMBLES):
        ensemble._clean_up_unjoined_run()


# A threading exit hook runs before the thread pools' own one, which would
# otherwise wait for every queued program first.
# pyrefly: ignore[missing-attribute]
threading._register_atexit(_clean_up_unjoined_ensembles)


def _find_budget_stop(programs: Iterable[QuantumProgram]) -> StopReason | None:
    """The :class:`~divi.qprog.RunBudget` limit that stopped one of ``programs``."""
    return next(
        (
            program.stop_reason
            for program in programs
            if isinstance(program, VariationalQuantumAlgorithm)
            and program.stop_reason in BUDGET_REASONS
        ),
        None,
    )


def _records_budget_stop(program: QuantumProgram, completion_file: Path) -> bool:
    """Whether ``completion_file`` records a :class:`~divi.qprog.RunBudget` stop
    of the variational ``program``."""
    if not isinstance(program, VariationalQuantumAlgorithm):
        return False
    checkpoint = VQACheckpoint.model_validate_json(
        completion_file.read_text(), extra="ignore"
    )
    return checkpoint.stop_reason in BUDGET_REASONS


def _derive_child_seed(seed: int | None, key: int) -> int | None:
    """63-bit seed for an ensemble's child ``key``, derived from the ensemble's
    ``seed`` so children draw independent streams; ``None`` stays unseeded."""
    if seed is None:
        return None
    state = np.random.SeedSequence(seed, spawn_key=(key,)).generate_state(1, np.uint64)
    return int(state[0] >> np.uint64(1))


@dataclass
class _RoundCheckpointSession:
    checkpoint_path_by_program: dict[QuantumProgram, Path]
    iterative_config_by_program: dict[QuantumProgram, CheckpointConfig]
    # Restored from their program_completion.json; nothing left to run.
    completed_programs: set[QuantumProgram] = field(default_factory=set)
    # Restored at their iteration limit; only ``_finalize`` is left to run.
    unfinalised_programs: set[QuantumProgram] = field(default_factory=set)
    recovered_circuit_count: int = 0
    recovered_device_shots: int = 0
    recovered_run_time: float = 0.0

    @classmethod
    def inactive(cls) -> Self:
        """Session for a round that is not being checkpointed."""
        return cls({}, {})

    @classmethod
    def prepare(
        cls,
        *,
        checkpoint_config: CheckpointConfig,
        round_path: Path,
        ensemble_type: str,
        round_index: int,
        ensemble_state: Mapping[str, Any],
        programs: Sequence[QuantumProgram],
        child_recovery_states: list[ProgramRoundRecord],
        interrupted_checkpoint: RoundStartCheckpoint | None,
    ) -> Self:
        round_path.mkdir(parents=True, exist_ok=True)
        restoring_children = interrupted_checkpoint is not None
        if interrupted_checkpoint is None:
            interrupted_checkpoint = RoundStartCheckpoint(
                ensemble_type=ensemble_type,
                round_index=round_index,
                checkpoint_interval=checkpoint_config.checkpoint_interval,
                keep_last_n=checkpoint_config.keep_last_n,
                ensemble_state=ensemble_state,
                programs=child_recovery_states,
            )
            atomic_write(
                round_path / ROUND_START_FILE,
                interrupted_checkpoint.model_dump_json(exclude_none=True),
            )
        else:
            cls._validate_structure(interrupted_checkpoint, child_recovery_states)
            if (
                interrupted_checkpoint.checkpoint_interval
                != checkpoint_config.checkpoint_interval
                or interrupted_checkpoint.keep_last_n != checkpoint_config.keep_last_n
            ):
                interrupted_checkpoint = interrupted_checkpoint.model_copy(
                    update={
                        "checkpoint_interval": checkpoint_config.checkpoint_interval,
                        "keep_last_n": checkpoint_config.keep_last_n,
                    }
                )
                atomic_write(
                    round_path / ROUND_START_FILE,
                    interrupted_checkpoint.model_dump_json(exclude_none=True),
                )

        recovery_state_by_program = dict(zip(programs, interrupted_checkpoint.programs))
        checkpoint_path_by_program = {
            program: _program_checkpoint_path(round_path, slot)
            for slot, program in enumerate(programs)
        }
        for path in checkpoint_path_by_program.values():
            path.mkdir(parents=True, exist_ok=True)

        session = cls(
            checkpoint_path_by_program=checkpoint_path_by_program,
            iterative_config_by_program={
                program: replace(
                    checkpoint_config,
                    checkpoint_dir=checkpoint_path_by_program[program],
                )
                for program in programs
                if cls._supports_iterative(program)
            },
        )
        if restoring_children:
            session._recover(programs, recovery_state_by_program)
        return session

    @staticmethod
    def _validate_structure(
        persisted_checkpoint: RoundStartCheckpoint,
        child_recovery_states: Sequence[ProgramRoundRecord],
    ) -> None:
        persisted_states = persisted_checkpoint.programs
        if len(persisted_states) != len(child_recovery_states):
            raise ValueError(
                f"The round checkpoint holds {len(persisted_states)} programs but "
                f"the ensemble rebuilt {len(child_recovery_states)}; the "
                "ensemble's inputs differ from the checkpointed run."
            )
        for slot, (saved, fresh) in enumerate(
            zip(persisted_states, child_recovery_states)
        ):
            saved_key = (saved.program_id, saved.program_type)
            fresh_key = (fresh.program_id, fresh.program_type)
            if saved_key != fresh_key:
                raise ValueError(
                    f"Program slot {slot} was checkpointed with "
                    f"program_id={saved.program_id!r}, "
                    f"program_type={saved.program_type!r} but rebuilt with "
                    f"program_id={fresh.program_id!r}, "
                    f"program_type={fresh.program_type!r}; the ensemble's inputs "
                    "differ from the checkpointed run."
                )

    @staticmethod
    def _supports_iterative(program: QuantumProgram) -> bool:
        return (
            isinstance(program, VariationalQuantumAlgorithm)
            and isinstance(program.optimizer, CheckpointableOptimizer)
            and program._early_stopping is None
        )

    def _recover(
        self,
        programs: Sequence[QuantumProgram],
        recovery_state_by_program: Mapping[QuantumProgram, ProgramRoundRecord],
    ) -> None:
        circuits = shots = 0
        runtime = 0.0
        for slot, program in enumerate(programs):
            recovery_state = recovery_state_by_program[program]
            path = self.checkpoint_path_by_program[program]

            completion_file = path / PROGRAM_COMPLETION_FILE
            if completion_file.is_file():
                try:
                    if not _records_budget_stop(program, completion_file):
                        metadata = program._restore_completion(path)
                        (
                            recovered_circuits,
                            recovered_shots,
                            recovered_runtime,
                        ) = self._recovered_accounting(recovery_state, metadata)
                        self.completed_programs.add(program)
                        circuits += recovered_circuits
                        shots += recovered_shots
                        runtime += recovered_runtime
                        continue
                except Exception:
                    logger.warning(
                        "Could not restore completed ensemble child in slot %d; "
                        "trying iterative recovery.",
                        slot,
                        exc_info=True,
                    )

            if (
                not isinstance(program, VariationalQuantumAlgorithm)
                or program not in self.iterative_config_by_program
            ):
                continue
            try:
                checkpoint_path, checkpoint = type(program)._load_checkpoint_state(path)
                recovered_circuits, recovered_shots, recovered_runtime = (
                    self._recovered_accounting(recovery_state, checkpoint)
                )
                program._restore_loaded_checkpoint(checkpoint_path, checkpoint)
            except Exception:
                logger.warning(
                    "Could not restore iterative ensemble child in slot %d; "
                    "restarting it.",
                    slot,
                    exc_info=True,
                )
                # The restarted child writes fresh checkpoints here.
                shutil.rmtree(path)
                path.mkdir(parents=True)
            else:
                circuits += recovered_circuits
                shots += recovered_shots
                runtime += recovered_runtime
                if program._training_finished:
                    self.unfinalised_programs.add(program)

        self.recovered_circuit_count = circuits
        self.recovered_device_shots = shots
        self.recovered_run_time = runtime

    @staticmethod
    def _recovered_accounting(
        recovery_state: ProgramRoundRecord, checkpoint: ProgramCheckpoint
    ) -> tuple[int, int, float]:
        """Circuits, device shots and run time a child spent this round before
        the checkpoint."""
        circuits = (
            checkpoint.total_circuit_count - recovery_state.circuit_count_at_round_start
        )
        shots = (
            checkpoint.total_device_shots - recovery_state.device_shots_at_round_start
        )
        runtime = checkpoint.total_run_time - recovery_state.run_time_at_round_start
        if circuits < 0 or shots < 0 or runtime < 0:
            raise ValueError("Recovered child accounting is negative.")
        return circuits, shots, runtime

    def child_config(self, program: QuantumProgram) -> CheckpointConfig | None:
        return self.iterative_config_by_program.get(program)

    def commit_completed(self, program: QuantumProgram) -> None:
        write_program_completion(program, self.checkpoint_path_by_program.get(program))


class ReportingLevel(str, Enum):
    """Amount of live progress shown for an ensemble workflow."""

    OFF = "off"
    """No live progress."""
    COMPACT = "compact"
    """Workflow-level progress, without a row per program."""
    FULL = "full"
    """Workflow-level progress and one row per program."""


class WorkflowStatus(str, Enum):
    """How a workflow round, or a whole workflow run, ended.

    :attr:`RoundRecord.status` takes ``COMPLETE``, ``FAILED``, ``CANCELLED``
    or a ``*_EXHAUSTED`` budget member.
    :attr:`~divi.qprog.ensembles.ProgramEnsemble.stop_reason`
    takes those plus ``MAX_ROUNDS``, which describes the run rather than any
    single round.
    """

    COMPLETE = "complete"
    """The round or workflow finished normally."""
    FAILED = "failed"
    """A program or the state update raised."""
    CANCELLED = "cancelled"
    """The run was cancelled."""
    MAX_ROUNDS = "max_rounds"
    """The ``max_rounds`` limit stopped the run."""
    WALL_TIME_EXHAUSTED = "wall_time_exhausted"
    """The run's :class:`~divi.qprog.RunBudget` ``wall_time`` ended it."""
    DEVICE_SHOTS_EXHAUSTED = "device_shots_exhausted"
    """The run's :class:`~divi.qprog.RunBudget` ``device_shots`` ended it."""


@dataclass(frozen=True)
class RoundRecord:
    """Immutable accounting summary for one ensemble round.

    ``circuit_count`` and ``run_time`` are per-round deltas, not cumulative
    totals. ``error`` carries the formatted exception for failed rounds,
    followed by the exception that caused it when there is one, and is
    ``None`` otherwise.
    """

    #: Round number, counting from 1.
    number: int
    #: Programs the round ran.
    program_count: int
    #: Circuits the round submitted.
    circuit_count: int
    #: Backend execution time the round added, in seconds.
    run_time: float
    #: How the round ended.
    status: WorkflowStatus
    #: Formatted exception of a failed round, ``None`` otherwise.
    error: str | None = None
    #: Seconds the round took in this process, excluding an interrupted attempt;
    #: ``None`` if restored from a checkpoint that predates the field.
    wall_time: float | None = None


#: Largest ensemble size for which :meth:`ProgramEnsemble.run` will allocate
#: one executor thread per program under the default wait-for-all barrier.
_BARRIER_PROGRAM_LIMIT = 256

#: Above this many ``max_concurrent_programs``, ``run`` warns to flag a
#: likely misuse of the knob (e.g. the user wanted ``max_batch_size``).
_CONCURRENT_PROGRAMS_SOFT_CAP = 1024


def _resolve_worker_count(batch_config: BatchConfig, n_programs: int) -> int:
    """Size the executor pool for one dispatch.

    In barrier mode the pool must let the barrier predicate fill a batch.
    When ``max_batch_size`` is set the pool is capped at
    ``min(max_batch_size, n_programs)`` so the barrier and the batch size
    align (one full wave per flush), no more threads are spawned than needed
    (avoiding macOS's per-process thread cap on large ensembles), and threads
    recycle for the next wave after each flush.

    Raises:
        RuntimeError: If the default wait-for-all barrier would need more than
            :data:`_BARRIER_PROGRAM_LIMIT` threads.
    """
    default_workers = (os.cpu_count() or 1) + 4
    if batch_config.mode is not BatchMode.MERGED:
        return default_workers

    if batch_config.max_concurrent_programs is not None:
        if batch_config.max_concurrent_programs == -1:
            if batch_config.max_batch_size is not None:
                return min(batch_config.max_batch_size, n_programs)
            return n_programs
        n_workers = batch_config.max_concurrent_programs
        if n_workers > _CONCURRENT_PROGRAMS_SOFT_CAP:
            warn(
                f"max_concurrent_programs={n_workers} spawns that many "
                f"executor threads; if you meant to merge submissions, "
                f"set max_batch_size on BatchConfig instead.",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
        return n_workers

    if batch_config.max_batch_size is not None:
        return min(batch_config.max_batch_size, n_programs)
    if n_programs <= _BARRIER_PROGRAM_LIMIT:
        return max(n_programs, default_workers)
    raise RuntimeError(
        f"Ensemble has {n_programs} programs, exceeding the "
        f"wait-for-all barrier limit ({_BARRIER_PROGRAM_LIMIT}). Set "
        f"BatchConfig(max_batch_size=N) for early-flush, "
        f"BatchConfig(max_concurrent_programs=N) to bypass the cap, or "
        f"BatchConfig(mode=BatchMode.OFF)."
    )


def _validate_sampling_programs(
    programs: Mapping[Any, QuantumProgram], *, action: str
) -> dict[Any, VariationalQuantumAlgorithm]:
    """Require variational programs that expose solution sampling."""
    validated: dict[Any, VariationalQuantumAlgorithm] = {}
    for prog_id, program in programs.items():
        if not isinstance(program, VariationalQuantumAlgorithm) or not isinstance(
            program, SolutionSamplingMixin
        ):
            raise TypeError(
                f"{action} requires variational solution-sampling sub-programs "
                f"(VariationalQuantumAlgorithm + SolutionSamplingMixin); program "
                f"{prog_id!r} is {type(program).__name__}."
            )
        validated[prog_id] = program
    return validated


def _resolve_sampling_params(
    programs: Mapping[Any, QuantumProgram],
    params_per_program: Mapping[Any, npt.NDArray[np.float64]] | None,
    *,
    suppress_strict_warning: bool,
) -> dict[Any, npt.NDArray[np.float64]]:
    """Resolve one parameter array per program for :meth:`sample_solution`.

    Entries in ``params_per_program`` win; programs missing from it fall back
    to their own ``_best_params``.

    Raises:
        RuntimeError: If ``programs`` is empty, or a program has neither an
            explicit entry nor stored parameters.
        ValueError: If ``params_per_program`` names unknown programs, or a
            resolved array's last axis does not match the program's
            ``n_layers * n_params_per_layer``.
        TypeError: If any program is not a
            :class:`~divi.qprog.VariationalQuantumAlgorithm` with
            :class:`~divi.qprog.mixins.SolutionSamplingMixin`.
    """
    if len(programs) == 0:
        raise RuntimeError("No programs to sample.")

    sampling_programs = _validate_sampling_programs(programs, action="sample_solution")

    if params_per_program is not None:
        unknown = set(params_per_program) - set(programs)
        if unknown:
            raise ValueError(
                f"params_per_program contains keys not in this ensemble: "
                f"{list(unknown)!r}. Valid program IDs: "
                f"{list(programs.keys())!r}."
            )

    resolved: dict[Any, npt.NDArray[np.float64]] = {}
    fallbacks: list[Any] = []
    for prog_id, program in sampling_programs.items():
        if params_per_program is not None and prog_id in params_per_program:
            arr = np.asarray(params_per_program[prog_id], dtype=np.float64)
        else:
            arr = np.asarray(program._best_params, dtype=np.float64)
            if params_per_program is not None:
                fallbacks.append(prog_id)

        if arr.size == 0:
            raise RuntimeError(
                f"Program {prog_id!r}: no parameters available. "
                f"Pass params_per_program[{prog_id!r}]=... or call "
                f"run() on the ensemble first."
            )

        expected = program.n_layers * program.n_params_per_layer
        if arr.shape[-1] != expected:
            raise ValueError(
                f"Program {prog_id!r}: params last-axis size "
                f"({arr.shape[-1]}) does not match "
                f"n_layers * n_params_per_layer ({expected})."
            )

        resolved[prog_id] = arr

    if fallbacks and not suppress_strict_warning:
        warn(
            f"params_per_program is missing keys for programs "
            f"{list(fallbacks)!r}; falling back to each program's "
            f"_best_params. Pass suppress_strict_warning=True to silence.",
            UserWarning,
            stacklevel=find_outside_divi_stacklevel(),
        )

    return resolved


class ProgramEnsemble(ABC):
    """This abstract class provides the basic scaffolding for higher-order
    computations that require more than one quantum program to achieve its goal.

    :meth:`run` executes the ensemble as a loop of *rounds*. Each round
    materialises a fresh program map, runs those programs in parallel, and
    folds their results into a workflow state the next round can use. The loop
    ends when :meth:`is_complete` returns ``True`` or a ``max_rounds`` limit is
    hit.

    Subclasses must implement:
        1. `create_programs(state)`: Generates the independent programs needed
            for the coming round, keyed by program identifier. It receives the
            current workflow state, so an adaptive ensemble can choose this
            round's programs from what the last round measured.

        2. `aggregate_results`: Aggregates the results of the programs after
            they are done executing. This function should be aware of the
            different formats the programs might have (counts dictionary,
            expectation value, etc) and handle such cases accordingly. Only the
            final round's programs remain in ``self.programs``.

    Three further hooks are optional and default to single-round behaviour:
    :meth:`initial_state`, :meth:`update_state`, and :meth:`is_complete`.
    """

    @staticmethod
    def _check_circuit_runner(name: str, value: Any, *, optional: bool = False) -> None:
        if (value is None and optional) or isinstance(value, CircuitRunner):
            return
        allowed = "a CircuitRunner or None" if optional else "a CircuitRunner"
        raise TypeError(f"{name} must be {allowed}; got {type(value).__name__}.")

    def __init__(
        self,
        backend: CircuitRunner,
        *,
        sampling_backend: CircuitRunner | None = None,
        reporting_level: ReportingLevel = ReportingLevel.COMPACT,
    ):
        """Initialise the ensemble.

        Args:
            backend: Backend used to execute every sub-program's circuits.
            sampling_backend: Backend used for the ensemble's final sampling
                phase. ``None`` reuses ``backend``.
            reporting_level: How much live progress to render, as a
                :class:`~divi.qprog.ensembles.ReportingLevel` or its string value.
                Defaults to ``COMPACT``.
                The ``DIVI_DISABLE_PROGRESS`` environment variable suppresses
                all visual output regardless of this setting.

        Raises:
            TypeError: If ``backend`` is not a
                :class:`~divi.backends.CircuitRunner`, or ``sampling_backend``
                is neither one nor ``None``.
            ValueError: If ``reporting_level`` is not a reporting level.
        """
        self._check_circuit_runner("backend", backend)
        self._check_circuit_runner("sampling_backend", sampling_backend, optional=True)
        super().__init__()

        self.backend = backend
        self._sampling_backend = sampling_backend
        self._executor = None
        self._programs = {}
        self._coordinator: _BatchCoordinator | None = None
        # Real backend per program, saved before batching swaps in a proxy.
        self._program_original_backend: dict[QuantumProgram, CircuitRunner] = {}
        # Per-program circuits, device shots and run time at each dispatch start.
        self._dispatch_count_baseline: dict[QuantumProgram, tuple[int, int, float]] = {}
        self.futures: list[Future] = []

        self._total_circuit_count = 0
        self._total_device_shots = 0
        self._total_run_time = 0.0
        # Normalize so a plain string works wherever the enum does.
        self.reporting_level = ReportingLevel(reporting_level)
        self._workflow_state: Any = None
        self._stop_reason: WorkflowStatus | None = None
        self._round_history: list[RoundRecord] = []
        self._round_index = 0
        # ``(round_number, max_rounds)`` while a workflow round is dispatching;
        # ``None`` for a standalone ``run_one_round``.
        self._round_context: tuple[int, int | None] | None = None
        # True between ``create_programs()`` and the dispatch that consumes the
        # resulting map. Lets ``run()`` distinguish a caller-materialised first
        # round from the previous round's spent programs.
        self._programs_pending = False
        # Set by join() when a round is cut short by KeyboardInterrupt, so
        # run() can stop the workflow instead of starting another round.
        self._round_cancelled = False
        self._resumed_from_checkpoint = False
        self._interrupted_checkpoint: RoundStartCheckpoint | None = None
        self._restored_checkpoint_config: CheckpointConfig | None = None

        self._progress_session: ProgressSession | None = None
        self._progress_emitter: ProgressEmitter = discard_progress_event
        self._preparation_registered = False
        self._workflow_registered = False
        self._workflow_message: str | None = None
        self._cancellation_event = Event()
        self._budget_check: Callable[[], StopReason | None] | None = None
        self._future_to_program: dict[Future, QuantumProgram] = {}

    @property
    def sampling_backend(self) -> CircuitRunner | None:
        """Backend dedicated to final solution sampling, when configured."""
        return self._sampling_backend

    @property
    def total_circuit_count(self):
        """
        Get the total number of circuits executed across all programs in the ensemble.

        Returns:
            int: Cumulative count of circuits submitted by all programs.
        """
        return self._total_circuit_count

    @property
    def total_device_shots(self) -> int:
        """Cumulative device shots submitted by all programs in the ensemble."""
        return self._total_device_shots

    @property
    def total_run_time(self):
        """
        Get the total runtime across all programs in the ensemble.

        Returns:
            float: Cumulative execution time in seconds across all programs.
        """
        return self._total_run_time

    @property
    def round_history(self) -> tuple[RoundRecord, ...]:
        """Completed workflow rounds, in execution order."""
        return tuple(self._round_history)

    @property
    def workflow_state(self) -> Any:
        """Latest state produced by :meth:`update_state`, or whatever
        :meth:`initial_state` returned if no round has completed yet. Reset at
        the start of every :meth:`run`.
        """
        return self._workflow_state

    @property
    def stop_reason(self) -> WorkflowStatus | None:
        """Why the most recent :meth:`run` stopped, or ``None`` before the
        first run. See :class:`WorkflowStatus`.
        """
        return self._stop_reason

    @property
    def programs(self) -> dict:
        """
        Get a copy of the programs dictionary.

        Returns:
            dict: Copy of the programs dictionary mapping program IDs to
                QuantumProgram instances. Modifications to this dict will not
                affect the internal state.
        """
        return self._programs.copy()

    @programs.setter
    def programs(self, value: dict):
        """Set the programs dictionary; :meth:`run` uses it for its first round.

        Raises:
            RuntimeError: While an ensemble round is running.
        """
        if self._executor is not None:
            raise RuntimeError(
                "Cannot replace programs while an ensemble round is running."
            )
        self._programs = dict(value)
        self._programs_pending = bool(self._programs)

    def dry_run(self, *, force_circuit_generation: bool = False) -> EnsembleReports:
        """Preview every sub-program's circuit fan-out without executing anything.

        Calls :meth:`~divi.qprog.QuantumProgram.dry_run` on each program and
        keys the results by program identifier. Pass the returned dict to
        :func:`~divi.pipeline.format_dry_run` for the tree output.

        Args:
            force_circuit_generation: Forwarded to each sub-program's
                :meth:`~divi.qprog.QuantumProgram.dry_run`. If ``True``, every
                stage runs its full ``expand`` path so the trace contains real
                DAGs and QASM strings. Defaults to ``False``.

        Raises:
            RuntimeError: If no programs exist. A sub-program's dry-run error
                propagates unchanged, with a note naming the program.

        Example:
            >>> from divi.pipeline import format_dry_run
            >>> ensemble.create_programs()
            >>> reports = ensemble.dry_run()
            >>> format_dry_run(reports, style="grouped")  # pretty-print to stdout
        """
        if len(self._programs) == 0:
            raise RuntimeError("No programs to dry-run. Call create_programs() first.")
        reports: EnsembleReports = {}
        for program_id, program in self._programs.items():
            try:
                reports[program_id] = program.dry_run(
                    force_circuit_generation=force_circuit_generation
                )
            except Exception as exc:
                exc.add_note(f"Dry run failed for program {program_id!r}.")
                raise
        return reports

    def initial_state(self) -> Any:
        """Return the state supplied to the first workflow round."""
        return None

    def save_workflow_state(
        self, state: Any, round_dir: Path, stem: str
    ) -> dict[str, Any]:
        """Write the workflow state to a checkpoint; override when the state is
        not ``None``.

        Args:
            state: The state :meth:`initial_state` or :meth:`update_state` made.
            round_dir: The round's checkpoint directory, for any files written.
            stem: ``"input_state"`` or ``"output_state"``, to name those files.

        Returns:
            A JSON-serialisable payload, passed back to
            :meth:`load_workflow_state`.
        """
        if state is not None:
            raise NotImplementedError(
                f"{type(self).__name__} has workflow state to checkpoint; "
                "implement save_workflow_state and load_workflow_state."
            )
        return {}

    def load_workflow_state(
        self, payload: Mapping[str, Any], round_dir: Path, stem: str
    ) -> Any:
        """Read the state :meth:`save_workflow_state` wrote, from its ``payload``
        and files in ``round_dir`` named by ``stem``."""
        if payload:
            raise NotImplementedError(
                f"{type(self).__name__} has workflow state to checkpoint; "
                "implement save_workflow_state and load_workflow_state."
            )
        return None

    def update_state(self, state: Any) -> Any:
        """Reduce the finished round's results into the next round's state.

        Read the results off ``self.programs``, which still holds the round
        that just completed. Anything later rounds need must be folded into
        the returned state — the program map is replaced each round.
        """
        return state

    def is_complete(self, state: Any) -> bool:
        """Return whether the workflow should stop before running another round.

        Checked at the top of every iteration, including before the first
        round — a ``state`` that already satisfies this runs zero rounds. The
        default stops after one round, which is what the one-shot built-in
        ensembles need. Overrides that need a round count should read
        ``len(self.round_history)``, which is reset on every new
        :meth:`run`.
        """
        return self._round_index >= 1

    @abstractmethod
    def create_programs(self, state: Any = None):
        """Generate and populate the programs dictionary for ensemble execution.

        This method must be implemented by subclasses to create the quantum programs
        that will be executed as part of the ensemble. The method operates via side effects:
        it populates ``self.programs`` with a dictionary mapping
        program identifiers to `QuantumProgram` instances.

        Implementation Notes:
            - Subclasses should call `super().create_programs()` first to
              validate that no programs already exist.
            - An override must accept the state argument; `run()` passes the
              current workflow state positionally on every round.
            - After calling super(), subclasses should populate `self.programs`
              with their program instances.
            - Program identifiers can be any hashable type (e.g., strings, tuples).
              Common patterns include strings like "program_1", "program_2" or tuples like
              ('A', 5) for partitioned problems.

        Side Effects:
            - Populates ``self.programs`` with program instances.

        Raises:
            RuntimeError: If programs already exist (should call `reset()` first).

        Example:
            >>> def create_programs(self, state=None):
            ...     super().create_programs()
            ...     self.programs = {
            ...         "prog1": QAOA(...),
            ...         "prog2": QAOA(...),
            ...     }
        """
        if self._executor is not None:
            raise RuntimeError(
                "Cannot create programs while an ensemble round is running."
            )
        if self._programs:
            raise RuntimeError(
                "Some programs already exist. Complete the pending round with run() "
                "or call reset() before creating a new program map."
            )
        self._programs_pending = True

    def _clear_completed_round(self) -> None:
        """Discard program instances only after their round has completed."""
        self._programs.clear()

    def _reset_workflow_state(self) -> None:
        """Clear per-workflow state without touching programs or lifetime totals.

        Called at the start of every :meth:`run` so a repeated workflow starts
        from round zero. Cumulative circuit, device-shot and runtime counters
        survive, as does any program map the caller materialised itself.
        """
        self._workflow_state = None
        self._stop_reason = None
        self._round_history.clear()
        self._round_index = 0
        self._round_context = None
        self._resumed_from_checkpoint = False
        self._interrupted_checkpoint = None
        self._restored_checkpoint_config = None

    def reset(self):
        """
        Reset the ensemble to its initial state.

        Clears all programs, cancels any running ones as a user cancel would,
        and closes the queued progress session. This allows the
        ensemble to be reused for a new set of programs. Also clears
        :attr:`workflow_state`, :attr:`stop_reason` and
        :attr:`round_history`; the lifetime :attr:`total_circuit_count`,
        :attr:`total_device_shots` and :attr:`total_run_time` counters survive.

        Note:
            Any running programs will be forcefully stopped. Results from incomplete
            programs will be lost.
        """
        self._stop_remaining_programs()
        self._finish_workflow_progress(TerminalStatus.CANCELLED, "reset")
        self._end_dispatch(cancel=True)

        self._programs.clear()
        self._programs_pending = False
        self._reset_workflow_state()

    def _restore_program_backends(self) -> None:
        """Undo the backend swap done for a dispatch with a backend override.

        Batched dispatch replaces each sub-program's ``backend`` with a
        ``_ProxyBackend`` bound to the coordinator; an un-batched dispatch
        with a ``backend`` override swaps in that backend directly. Either
        way, restore the original so each program is usable directly or in a
        later dispatch. Idempotent: the snapshot is cleared after restoring.
        """
        for program, backend in self._program_original_backend.items():
            program.backend = backend
        self._program_original_backend.clear()

    def _end_dispatch(self, *, cancel: bool) -> None:
        """Stop the workers, then add their work to the totals and restore the
        programs' backends. ``cancel`` signals running workers and drops queued
        ones."""
        if cancel:
            self._cancellation_event.set()
        try:
            coordinator, self._coordinator = self._coordinator, None
            if coordinator is not None:
                coordinator.shutdown()
        finally:
            try:
                executor, self._executor = self._executor, None
                if executor is not None:
                    executor.shutdown(wait=True, cancel_futures=cancel)
            finally:
                circuits, shots, run_time = self._sum_dispatch_usage()
                self._total_circuit_count += circuits
                self._total_device_shots += shots
                self._total_run_time += run_time
                self._dispatch_count_baseline = {}
                self.futures.clear()
                self._future_to_program.clear()
                self._restore_program_backends()
                self._teardown_progress_session()
                _UNJOINED_ENSEMBLES.discard(self)

    def _sum_dispatch_usage(self) -> tuple[int, int, float]:
        """Circuits, device shots and run time the current dispatch has added."""
        circuits = shots = 0
        run_time = 0.0
        for program, (c0, s0, t0) in self._dispatch_count_baseline.items():
            circuits += program._total_circuit_count - c0
            shots += program._total_device_shots - s0
            run_time += program._total_run_time - t0
        return circuits, shots, run_time

    def _clean_up_unjoined_run(self) -> None:
        """Warn about, and cancel, a non-blocking run never joined before exit."""
        warn(
            "A non-blocking ProgramEnsemble run was not explicitly closed with "
            "'join()'. The batch was cleaned up automatically on exit.",
            UserWarning,
        )
        self.reset()

    def _add_program_to_executor(
        self,
        executor: ThreadPoolExecutor,
        program: QuantumProgram,
        task_fn: Callable[..., Any],
    ) -> Future:
        """
        Submit a quantum program's task to the thread pool executor.

        The task runs in a scope sharing the ensemble's cancellation event
        and progress emitter, and deregisters the program from the batch
        coordinator when it finishes.

        Args:
            executor: The pool the task runs on.
            program (QuantumProgram): The quantum program to execute.
            task_fn: The callable that consumes the program and produces the
                per-program result. Provided by the caller (e.g. ``run()`` or
                ``sample_solution()``).

        Returns:
            Future: A Future object representing the program's execution.
        """
        coordinator = self._coordinator
        program_key = program._progress_key
        scope = RunScope(
            self._cancellation_event, self._progress_emitter, self._budget_check
        )

        def _run_coordinated_task(prog):
            try:
                with bind_run_scope(scope):
                    return task_fn(prog)
            finally:
                if coordinator is not None:
                    coordinator.deregister_program(program_key)

        return executor.submit(_run_coordinated_task, program)

    def run_one_round(
        self,
        blocking: bool = False,
        *,
        batch_config: BatchConfig = BatchConfig(),
    ):
        """
        Execute the currently materialised programs once.

        Prefer :meth:`run`, which materialises programs and drives rounds for
        you. Reach for this only to dispatch without blocking, or to drive
        rounds yourself.

        Starts all quantum programs in parallel using a thread pool. Can run in
        blocking or non-blocking mode.

        Args:
            blocking (bool, optional): If True, waits for all programs to complete
                before returning. If False, returns immediately and programs run in
                the background. Defaults to False.
            batch_config (BatchConfig): Configuration for circuit batching.
                Controls whether submissions are merged and how.  Defaults to
                ``BatchConfig()`` which merges all submissions via a wait-for-all
                barrier.  Use ``BatchConfig(mode=BatchMode.OFF)`` to let each
                program submit independently, or
                ``BatchConfig(max_batch_size=50)`` to flush once 50 circuits
                are pending.

                The default barrier requires one executor thread per program,
                so more than ``256`` programs raise :class:`RuntimeError`.
                Larger ensembles must opt into ``max_batch_size`` (bounded pool, smaller merges),
                ``max_concurrent_programs`` (explicit pool size, ideal for
                cloud submission of one large merged job), or
                ``BatchMode.OFF``.

        Returns:
            ProgramEnsemble: Returns self for method chaining.

        Raises:
            RuntimeError: If an ensemble is already running, if no programs
                have been created, or if the ensemble exceeds 256 programs
                without an explicit batching strategy.
            ValueError: If ``blocking=False`` while ``sampling_backend`` is
                configured — the sampling phase needs training to finish first
                and so cannot be split across a non-blocking dispatch.

        Note:
            In non-blocking mode, call `join()` later to wait for completion and
            collect results.
        """
        if self._sampling_backend is not None and not blocking:
            raise ValueError(
                "run_one_round(blocking=False) can't honour sampling_backend: "
                "sampling needs training to finish first. Pass blocking=True, "
                "or unset sampling_backend."
            )
        return self._start_round(blocking, batch_config, None)

    def _start_round(
        self,
        blocking: bool,
        batch_config: BatchConfig,
        checkpoint_session: _RoundCheckpointSession | None,
    ):
        """Dispatch the materialised programs and mark them submitted."""
        dispatched = self._dispatch_round(
            blocking=blocking,
            batch_config=batch_config,
            checkpoint_session=checkpoint_session,
        )
        # Submitted — a later run() must not treat this map as pending.
        self._programs_pending = False
        return dispatched

    def _dispatch_round(
        self,
        *,
        blocking: bool,
        batch_config: BatchConfig,
        checkpoint_session: _RoundCheckpointSession | None = None,
    ) -> Self:
        """Dispatch the currently materialised programs for one round.

        Without ``sampling_backend`` this is a plain dispatch. With it,
        training runs to completion first with each program's final sampling
        disabled, then a separate sampling-only dispatch runs on
        ``sampling_backend`` — so the first dispatch is always blocking
        regardless of ``blocking``.
        """
        session = checkpoint_session or _RoundCheckpointSession.inactive()

        if self._sampling_backend is None:

            def task_fn(program: QuantumProgram):
                if program in session.completed_programs:
                    return program
                child_config = session.child_config(program)
                if (
                    isinstance(program, VariationalQuantumAlgorithm)
                    and program in session.unfinalised_programs
                ):
                    program._finalize(True)
                    result = program
                elif child_config is None:
                    result = program.run()
                else:
                    # The child writes its own completion file into child_config.
                    return program.run(checkpoint_config=child_config)
                session.commit_completed(program)
                return result

            return self._dispatch(
                task_fn=task_fn,
                blocking=blocking,
                batch_config=batch_config,
            )

        _validate_sampling_programs(self._programs, action="sampling_backend workflow")

        def _train_without_sampling(program: QuantumProgram):
            if (
                program in session.completed_programs
                or program in session.unfinalised_programs
            ):
                return program
            return program.run(
                perform_final_computation=False,
                checkpoint_config=session.child_config(program),
            )

        self._dispatch(
            task_fn=_train_without_sampling, blocking=True, batch_config=batch_config
        )
        if (
            self._round_cancelled
            or _find_budget_stop(self._programs.values()) is not None
        ):
            return self
        resolved = _resolve_sampling_params(
            self._programs, None, suppress_strict_warning=False
        )
        return self._dispatch_sample_solution(
            resolved,
            backend=self._sampling_backend,
            blocking=blocking,
            batch_config=batch_config,
            completed_programs=session.completed_programs,
            on_sampled=session.commit_completed,
        )

    def run(
        self,
        *,
        max_rounds: int | None = None,
        batch_config: BatchConfig = BatchConfig(),
        checkpoint_config: CheckpointConfig | None = None,
        budget: RunBudget | None = None,
    ) -> Self:
        """Run this ensemble's state-dependent workflow to completion.

        Each round materialises a fresh program map, runs it synchronously,
        then lets the subclass reduce its results into the next workflow state.
        ``run_one_round`` remains available for callers needing direct control
        of a previously materialised program map.

        A program map materialised by the caller before this call is used
        as-is for the first round; later rounds always come from
        :meth:`create_programs`.

        Args:
            max_rounds: Stop after this many rounds even if
                :meth:`is_complete` is still false. ``None`` runs until
                convergence. Rounds restored by :meth:`restore_state` count
                toward it, so it is a cumulative limit.
            batch_config: Forwarded to each round's dispatch.
            checkpoint_config: Checkpoint directory, child VQA checkpoint
                interval and ``keep_last_n``. The ensemble writes workflow
                state at every round boundary. ``None`` uses the settings
                restored by :meth:`restore_state`, or no checkpointing on a
                fresh run; an explicit config replaces them, taking the
                restored directory when it has none.
            budget: Limits on what this call spends across all programs,
                checked before each round and after every iteration of each
                variational program. A program still queued when the budget is
                spent trains nothing, and a program the budget stops skips its
                final computation, but programs in flight can overshoot by
                about one iteration each. A program without iterations, such
                as a time evolution, finishes its round. A round the budget
                interrupts is not reduced into the workflow state, and
                :attr:`stop_reason` names the limit (``WALL_TIME_EXHAUSTED`` or
                ``DEVICE_SHOTS_EXHAUSTED``); with checkpointing,
                :meth:`restore_state` resumes that round, its variational
                programs from their last iteration.

        Returns:
            ProgramEnsemble: Returns self for method chaining. The terminal
            reason is in :attr:`stop_reason` and the latest state in
            :attr:`workflow_state`.

        Raises:
            ValueError: If ``max_rounds`` is given and is not an integer of at
                least 1.
            TypeError: If ``batch_config`` is not a :class:`BatchConfig`, or
                ``budget`` is not a :class:`~divi.qprog.RunBudget`.
            RuntimeError: If a round's programs fail. :attr:`stop_reason` and
                :attr:`round_history` are populated before the exception
                propagates, so catch it and inspect them to see which round
                failed and why. Also raised if an ensemble is already running,
                or if a round has more than 256 programs and ``batch_config``
                sets none of ``max_batch_size``, ``max_concurrent_programs``
                or ``BatchMode.OFF``.
            Exception: Anything :meth:`create_programs` or :meth:`update_state`
                raises propagates as its own type and is recorded the same
                way. A round that fails in :meth:`update_state` has still
                executed its circuits.
        """
        if max_rounds is not None and (
            not isinstance(max_rounds, Integral) or max_rounds < 1
        ):
            raise ValueError(
                f"max_rounds must be an integer of at least 1; got {max_rounds!r}."
            )
        if not isinstance(batch_config, BatchConfig):
            raise TypeError(
                f"batch_config must be a BatchConfig; got {type(batch_config).__name__}."
            )
        budget = validate_run_budget(budget)
        if self._executor is not None:
            raise RuntimeError("An ensemble is already being run.")

        interrupted_checkpoint = self._interrupted_checkpoint
        self._interrupted_checkpoint = None

        if self._resumed_from_checkpoint:
            restored = self._restored_checkpoint_config or CheckpointConfig()
            if checkpoint_config is None:
                checkpoint_config = restored
            elif checkpoint_config.checkpoint_dir is None:
                checkpoint_config = replace(
                    checkpoint_config, checkpoint_dir=restored.checkpoint_dir
                )
            state = self._workflow_state
            self._resumed_from_checkpoint = False
        else:
            checkpoint_config = checkpoint_config or CheckpointConfig()
            if (
                checkpoint_config.checkpoint_dir is not None
                and _find_ensemble_checkpoint(checkpoint_config.checkpoint_dir)
                is not None
            ):
                raise RuntimeError(
                    "Checkpoint directory already contains an ensemble "
                    "checkpoint. Restore it or use a fresh directory."
                )
            self._reset_workflow_state()
            state = self.initial_state()
            self._workflow_state = state
        use_caller_programs = self._programs_pending and bool(self._programs)
        checkpoint_root = checkpoint_config.checkpoint_dir

        budget_check = None
        if budget is not None:
            budget_check = budget._track(
                self.backend,
                lambda: self._total_device_shots + self._sum_dispatch_usage()[1],
            )

        while True:
            if self.is_complete(state):
                self._stop_reason = WorkflowStatus.COMPLETE
                break
            if max_rounds is not None and self._round_index >= max_rounds:
                self._stop_reason = WorkflowStatus.MAX_ROUNDS
                break
            if budget_check is not None and (reason := budget_check()) is not None:
                self._stop_reason = WorkflowStatus(reason.value)
                break

            # Claim the round number up front so every outcome records the
            # same index.
            self._round_index += 1
            circuits_before = self.total_circuit_count
            runtime_before = self.total_run_time
            round_started = time.perf_counter()
            self._round_context = (self._round_index, max_rounds)
            self._round_cancelled = False
            program_count = len(self._programs) if use_caller_programs else 0
            round_target = None
            try:
                if checkpoint_root is not None:
                    if interrupted_checkpoint is not None:
                        round_target = (
                            _round_dir(
                                checkpoint_root, interrupted_checkpoint.round_index
                            ),
                            interrupted_checkpoint.ensemble_state,
                        )
                    else:
                        round_target = self._save_round_input_state(
                            state, checkpoint_root
                        )
                if not use_caller_programs:
                    self._clear_completed_round()
                    self.create_programs(state)
                use_caller_programs = False
                program_count = len(self._programs)
                checkpoint_session = self._prepare_checkpoint_session(
                    checkpoint_config, round_target, interrupted_checkpoint
                )
                interrupted_checkpoint = None
                self._total_circuit_count += checkpoint_session.recovered_circuit_count
                self._total_device_shots += checkpoint_session.recovered_device_shots
                self._total_run_time += checkpoint_session.recovered_run_time
                self._budget_check = budget_check
                self._start_round(True, batch_config, checkpoint_session)
                stopped = _find_budget_stop(self._programs.values())
                if stopped is not None:
                    # The budget interrupted the round: don't reduce it into the state.
                    self._stop_reason = WorkflowStatus(stopped.value)
                    self._record_round(
                        program_count,
                        circuits_before,
                        runtime_before,
                        round_started,
                        status=self._stop_reason,
                    )
                    break
                if self._round_cancelled:
                    # Ctrl-C during the round: don't reduce partial results
                    # into the state, and don't start another round.
                    self._stop_reason = WorkflowStatus.CANCELLED
                    self._record_round(
                        program_count,
                        circuits_before,
                        runtime_before,
                        round_started,
                        status=WorkflowStatus.CANCELLED,
                    )
                    break
                state = self.update_state(state)
                completed_record = self._round_record(
                    program_count,
                    circuits_before,
                    runtime_before,
                    round_started,
                    status=WorkflowStatus.COMPLETE,
                )
                if checkpoint_root is not None:
                    self._save_completed_round_checkpoint(
                        checkpoint_config,
                        checkpoint_root,
                        state,
                        [*self._round_history, completed_record],
                    )
            except KeyboardInterrupt:
                # Ctrl-C outside the dispatch, most likely in update_state's
                # classical reduction. Leave the state at its last complete
                # round rather than reducing a partial one.
                self._stop_reason = WorkflowStatus.CANCELLED
                self._programs_pending = False
                self._record_round(
                    program_count,
                    circuits_before,
                    runtime_before,
                    round_started,
                    status=WorkflowStatus.CANCELLED,
                )
                break
            except Exception as exc:
                self._stop_reason = WorkflowStatus.FAILED
                self._programs_pending = False
                error = f"{type(exc).__name__}: {exc}"
                if (cause := exc.__cause__) is not None:
                    error += f" Caused by {type(cause).__name__}: {cause}"
                self._record_round(
                    program_count,
                    circuits_before,
                    runtime_before,
                    round_started,
                    status=WorkflowStatus.FAILED,
                    error=error,
                )
                raise
            finally:
                self._round_context = None
                self._budget_check = None

            self._workflow_state = state
            self._round_history.append(completed_record)

        self._workflow_state = state
        return self

    def _child_recovery_states(self) -> list[ProgramRoundRecord]:
        return [
            ProgramRoundRecord(
                program_id=_encode_program_id(program_id),
                program_type=type(program).__name__,
                circuit_count_at_round_start=program.total_circuit_count,
                device_shots_at_round_start=program.total_device_shots,
                run_time_at_round_start=program.total_run_time,
            )
            for program_id, program in self._programs.items()
        ]

    def _prepare_checkpoint_session(
        self,
        checkpoint_config: CheckpointConfig,
        round_target: tuple[Path, dict[str, Any]] | None,
        interrupted_checkpoint: RoundStartCheckpoint | None = None,
    ) -> _RoundCheckpointSession:
        """``round_target`` is the round's directory and ensemble state; ``None``
        when the run is not checkpointing."""
        if round_target is None:
            return _RoundCheckpointSession.inactive()
        round_path, ensemble_state_payload = round_target

        child_recovery_states = self._child_recovery_states()
        return _RoundCheckpointSession.prepare(
            checkpoint_config=checkpoint_config,
            round_path=round_path,
            ensemble_type=type(self).__name__,
            round_index=self._round_index,
            ensemble_state=ensemble_state_payload,
            programs=list(self._programs.values()),
            child_recovery_states=child_recovery_states,
            interrupted_checkpoint=interrupted_checkpoint,
        )

    def _save_round_input_state(
        self, state: Any, checkpoint_root: Path
    ) -> tuple[Path, dict[str, Any]]:
        """Snapshot round input before program construction consumes RNG state."""
        round_path = _round_dir(checkpoint_root, self._round_index)
        round_path.mkdir(parents=True, exist_ok=True)
        ensemble_state_payload = self.save_workflow_state(
            state, round_path, "input_state"
        )
        return round_path, ensemble_state_payload

    @staticmethod
    def _serialize_round_history(
        history: Sequence[RoundRecord],
    ) -> list[dict[str, Any]]:
        return [asdict(record) for record in history]

    def _save_completed_round_checkpoint(
        self,
        checkpoint_config: CheckpointConfig,
        checkpoint_root: Path,
        state: Any,
        history: Sequence[RoundRecord],
    ) -> Path:
        round_path = _round_dir(checkpoint_root, self._round_index)
        round_path.mkdir(parents=True, exist_ok=True)
        ensemble_state_payload = self.save_workflow_state(
            state, round_path, "output_state"
        )
        completed = RoundCompletionCheckpoint(
            ensemble_type=type(self).__name__,
            round_index=self._round_index,
            checkpoint_interval=checkpoint_config.checkpoint_interval,
            keep_last_n=checkpoint_config.keep_last_n,
            ensemble_state=ensemble_state_payload,
            round_history=self._serialize_round_history(history),
            total_circuit_count=self.total_circuit_count,
            total_device_shots=self.total_device_shots,
            total_run_time=self.total_run_time,
        )
        atomic_write(
            round_path / ROUND_COMPLETION_FILE,
            completed.model_dump_json(exclude_none=True),
        )
        return round_path

    @staticmethod
    def _deserialize_round_history(
        history: Sequence[dict[str, Any]],
    ) -> list[RoundRecord]:
        return [
            RoundRecord(
                number=record["number"],
                program_count=record["program_count"],
                circuit_count=record["circuit_count"],
                run_time=record["run_time"],
                status=WorkflowStatus(record["status"]),
                error=record.get("error"),
                wall_time=record.get("wall_time"),
            )
            for record in history
        ]

    def restore_state(
        self,
        checkpoint_dir: Path | str,
        subdirectory: str | None = None,
    ) -> Self:
        """Restore the latest ensemble checkpoint onto this instance.

        An interrupted round resumes on the next :meth:`run`. A completed
        checkpoint also rebuilds that round's programs from their completion
        files, so :meth:`aggregate_results` works without running again.

        Args:
            checkpoint_dir: Directory the ensemble checkpointed into.
            subdirectory: A specific round checkpoint to restore instead of the
                latest. Defaults to ``None``.

        Returns:
            ProgramEnsemble: Returns self for method chaining.

        Raises:
            RuntimeError: If the ensemble is running or already holds
                materialised programs.
            CheckpointNotFoundError: If no valid ensemble checkpoint is found.
            ValueError: If the checkpoint was written by another ensemble type.
        """
        if self._executor is not None:
            raise RuntimeError("Cannot restore an ensemble while it is running.")
        if self._programs:
            raise RuntimeError(
                "Cannot restore onto an ensemble with pre-materialized programs."
            )
        checkpoint = _find_ensemble_checkpoint(checkpoint_dir, subdirectory)
        if checkpoint is None:
            main_dir = Path(checkpoint_dir)
            candidates = _list_round_candidates(main_dir, subdirectory)
            raise CheckpointNotFoundError(
                f"No valid ensemble checkpoint found in {main_dir}.",
                main_dir=main_dir,
                available_directories=[path.name for path in candidates],
            )
        round_path = _round_dir(Path(checkpoint_dir), checkpoint.round_index)
        expected_type = type(self).__name__
        if checkpoint.ensemble_type != expected_type:
            raise ValueError(
                f"Checkpoint contains {checkpoint.ensemble_type}, not {expected_type}."
            )
        if isinstance(checkpoint, RoundCompletionCheckpoint):
            history = self._deserialize_round_history(checkpoint.round_history)
            total_circuit_count = checkpoint.total_circuit_count
            total_device_shots = checkpoint.total_device_shots
            total_run_time = checkpoint.total_run_time
            round_index = checkpoint.round_index
            interrupted_checkpoint = None
        else:
            interrupted_checkpoint = checkpoint
            history = []
            total_circuit_count = 0
            total_device_shots = 0
            total_run_time = 0.0
            for candidate_index in range(interrupted_checkpoint.round_index - 1, 0, -1):
                completed_checkpoint = _load_round(
                    _round_dir(Path(checkpoint_dir), candidate_index)
                )
                if isinstance(completed_checkpoint, RoundCompletionCheckpoint):
                    if completed_checkpoint.ensemble_type != expected_type:
                        raise ValueError(
                            "Checkpoint history contains an earlier completed round "
                            "from a different ensemble type."
                        )
                    history = self._deserialize_round_history(
                        completed_checkpoint.round_history
                    )
                    total_circuit_count = completed_checkpoint.total_circuit_count
                    total_device_shots = completed_checkpoint.total_device_shots
                    total_run_time = completed_checkpoint.total_run_time
                    break
            round_index = interrupted_checkpoint.round_index - 1

        completed = interrupted_checkpoint is None
        stem = "output_state" if completed else "input_state"
        # Rebuilding loads the round's input snapshot, so it goes first: the
        # snapshot loaded last is the one whose side effects a loader keeps.
        if completed:
            self._rebuild_completed_round(round_path)
        try:
            state = self.load_workflow_state(
                checkpoint.ensemble_state, round_path, stem
            )
        except BaseException:
            self._programs.clear()
            raise

        self._workflow_state = state
        self._round_history = history
        self._round_index = round_index
        self._total_circuit_count = total_circuit_count
        self._total_device_shots = total_device_shots
        self._total_run_time = total_run_time
        self._stop_reason = None
        self._programs_pending = False
        self._interrupted_checkpoint = interrupted_checkpoint
        self._restored_checkpoint_config = CheckpointConfig(
            checkpoint_dir=Path(checkpoint_dir),
            checkpoint_interval=checkpoint.checkpoint_interval,
            keep_last_n=checkpoint.keep_last_n,
        )
        self._resumed_from_checkpoint = True
        return self

    def _rebuild_completed_round(self, round_path: Path) -> None:
        """Rebuild a finished round's programs from their completion files, so
        its results can still be aggregated.

        Raises:
            CheckpointCorruptedError: If a checkpointing program's completion
                file is missing or cannot be restored; no programs are kept.
        """
        round_start = RoundStartCheckpoint.model_validate_json(
            (round_path / ROUND_START_FILE).read_text()
        )
        self.create_programs(
            self.load_workflow_state(
                round_start.ensemble_state, round_path, "input_state"
            )
        )
        try:
            for slot, program in enumerate(self._programs.values()):
                # Programs without checkpoint support never write one.
                if type(program)._make_checkpoint is QuantumProgram._make_checkpoint:
                    continue
                slot_path = _program_checkpoint_path(round_path, slot)
                try:
                    program._restore_completion(slot_path)
                except (OSError, ValueError, CheckpointCorruptedError) as exc:
                    raise CheckpointCorruptedError(
                        f"Program {slot} of the completed round cannot be "
                        f"restored: {exc}",
                        file_path=slot_path / PROGRAM_COMPLETION_FILE,
                    ) from exc
        except BaseException:
            self._programs.clear()
            raise

    def _round_record(
        self,
        program_count: int,
        circuits_before: int,
        runtime_before: float,
        started: float,
        *,
        status: WorkflowStatus,
        error: str | None = None,
    ) -> RoundRecord:
        return RoundRecord(
            number=self._round_index,
            program_count=program_count,
            circuit_count=self.total_circuit_count - circuits_before,
            run_time=self.total_run_time - runtime_before,
            status=status,
            error=error,
            wall_time=time.perf_counter() - started,
        )

    def _record_round(
        self,
        program_count: int,
        circuits_before: int,
        runtime_before: float,
        started: float,
        *,
        status: WorkflowStatus,
        error: str | None = None,
    ) -> None:
        """Append a :class:`RoundRecord` for the round now in progress."""
        self._round_history.append(
            self._round_record(
                program_count,
                circuits_before,
                runtime_before,
                started,
                status=status,
                error=error,
            )
        )

    def _dispatch(
        self,
        task_fn: Callable[..., Any],
        blocking: bool,
        batch_config: BatchConfig,
        backend: CircuitRunner | None = None,
        sampling: bool = False,
    ):
        """Drive the ensemble lifecycle using ``task_fn`` per sub-program.

        Shared by :meth:`run` (training) and :meth:`sample_solution` (sampling).
        Owns the executor, ``_BatchCoordinator``, queued progress session,
        submission loop, error cleanup, and the blocking/non-blocking return.
        """
        if self._executor is not None:
            raise RuntimeError("An ensemble is already being run.")

        if len(self._programs) == 0:
            raise RuntimeError("No programs to run.")

        batching_enabled = batch_config.mode is BatchMode.MERGED

        program_keys = [program._progress_key for program in self._programs.values()]
        if len(set(program_keys)) != len(program_keys):
            raise RuntimeError(
                "Two ensemble programs share an identity: the same instance, or a "
                "copied or pickle-restored one, which keeps its source's identity. "
                "QuantumProgram instances are stateful and not thread-safe; "
                "construct each ensemble program independently."
            )

        n_workers = _resolve_worker_count(batch_config, len(self._programs))

        self._cancellation_event = Event()
        self.futures.clear()
        self._future_to_program.clear()
        # Per-program counter values at dispatch start; _end_dispatch adds the delta.
        self._dispatch_count_baseline = {
            program: (
                program._total_circuit_count,
                program._total_device_shots,
                program._total_run_time,
            )
            for program in self._programs.values()
        }

        # Setup → registration → executor.submit happen sequentially on the
        # main thread.  If any of them raises after partial work is done
        # (e.g. some programs registered with the coordinator but the
        # remainder didn't reach _add_program_to_executor), the barrier
        # invariant ``len(_pending) >= len(_active_programs)`` would never
        # hold for survivors and they'd hang forever.  Tear everything
        # down on failure so the caller can retry cleanly.
        try:
            self._start_progress_session(batching_enabled, sampling=sampling)
            executor = ThreadPoolExecutor(max_workers=n_workers)
            self._executor = executor
            if batching_enabled:
                self._install_coordinator(batch_config, n_workers, backend)
            elif backend is not None:
                for program in self._programs.values():
                    self._program_original_backend[program] = program.backend
                    program.backend = backend

            for program in self._programs.values():
                future = self._add_program_to_executor(executor, program, task_fn)
                self.futures.append(future)
                self._future_to_program[future] = program

        except BaseException:
            self._end_dispatch(cancel=True)
            raise

        if not blocking:
            _UNJOINED_ENSEMBLES.add(self)
        else:
            self.join()

        return self

    def _dispatch_sample_solution(
        self,
        resolved: Mapping[Any, npt.NDArray[np.float64]],
        *,
        backend: CircuitRunner | None,
        blocking: bool,
        batch_config: BatchConfig,
        completed_programs: Container[QuantumProgram] = frozenset(),
        on_sampled: Callable[[QuantumProgram], None] | None = None,
    ) -> Self:
        program_to_id = {program: pid for pid, program in self._programs.items()}

        def _sample_solution_task(program: SolutionSamplingMixin):
            # A completion file written before sampling holds no samples.
            if program in completed_programs and "best_probs" in program._results:
                return program
            result = program.sample_solution(
                resolved[program_to_id[program]], backend=program.backend
            )
            if on_sampled is not None:
                on_sampled(program)
            return result

        return self._dispatch(
            task_fn=_sample_solution_task,
            blocking=blocking,
            batch_config=batch_config,
            backend=backend,
            sampling=True,
        )

    def sample_solution(
        self,
        params_per_program: Mapping[Any, npt.NDArray[np.float64]] | None = None,
        *,
        backend: CircuitRunner | None = None,
        blocking: bool = False,
        batch_config: BatchConfig = BatchConfig(),
        suppress_strict_warning: bool = False,
    ) -> Self:
        """Sample every sub-program's circuit with trained parameters.

        Runs only the final measurement step on each sub-program — no
        EXPECTATION jobs are dispatched. Two usage paths:

        * ``params_per_program=None``: each sub-program uses its own
          ``best_params`` (typically populated by a prior ``run()`` or a
          loaded checkpoint). A program with no trained parameters raises
          :class:`RuntimeError` upfront with the program ID.
        * ``params_per_program={program_id: params, ...}``: per-program
          parameter sets. Unknown program IDs raise :class:`ValueError`.
          Program IDs that are present in the ensemble but missing from
          the dict fall back to that program's own ``best_params`` and
          emit a :class:`UserWarning` listing the fallbacks (silence with
          ``suppress_strict_warning=True``).

        Mirrors :meth:`run` for everything else — executor pool sizing,
        merged batching, progress UI,
        cancellation, and the blocking / non-blocking return contract.
        No optimizer state on any sub-program is mutated.

        Args:
            params_per_program: Optional mapping from program ID to
                parameter set. See above for resolution semantics.
            backend: Backend used for this sampling dispatch. ``None`` uses the
                configured sampling backend, falling back to the ensemble's
                primary backend.
            blocking: If ``True``, waits for all programs to complete
                before returning. Defaults to ``False``.
            batch_config: Same semantics as :meth:`run`.
            suppress_strict_warning: When ``True``, silences the
                fallback warning emitted when ``params_per_program`` is
                missing entries for some programs.

        Returns:
            ProgramEnsemble: ``self`` for method chaining.

        Raises:
            RuntimeError: If the ensemble has no programs, if it is
                already running, or if a sub-program has no parameters
                available (no dict entry and no ``best_params``).
            ValueError: If ``params_per_program`` contains unknown program
                IDs, or any resolved parameter set has the wrong shape
                for its sub-program's ``n_layers * n_params_per_layer``.
            TypeError: If any sub-program is not a
                :class:`~divi.qprog.VariationalQuantumAlgorithm` with
                :class:`~divi.qprog.mixins.SolutionSamplingMixin`.
        """
        resolved = _resolve_sampling_params(
            self._programs,
            params_per_program,
            suppress_strict_warning=suppress_strict_warning,
        )

        selected_backend = backend if backend is not None else self._sampling_backend
        return self._dispatch_sample_solution(
            resolved,
            backend=selected_backend,
            blocking=blocking,
            batch_config=batch_config,
        )

    def check_all_done(self) -> bool:
        """
        Check if all programs in the ensemble have completed execution.

        Returns:
            bool: True if all programs are finished (successfully or with errors),
                False if any are still running.
        """
        if not self.futures:
            warn(
                "check_all_done called with no dispatch in flight; start one "
                "with run_one_round(blocking=False) first.",
                UserWarning,
                stacklevel=find_outside_divi_stacklevel(),
            )
        return all(future.done() for future in self.futures)

    def _install_coordinator(
        self,
        batch_config: BatchConfig,
        n_workers: int,
        backend: CircuitRunner | None = None,
    ) -> None:
        """Create the batch coordinator and route every program through it."""
        selected_backend = self.backend if backend is None else backend
        self._coordinator = _BatchCoordinator(
            selected_backend,
            progress_emitter=self._progress_emitter,
            batch_config=batch_config,
            preparation_key=(
                ("preparation", id(self)) if self._preparation_registered else None
            ),
            n_workers=n_workers,
            cancellation_event=self._cancellation_event,
        )
        # The slot, as checkpoints use, is the program's identity across runs.
        for slot, program in enumerate(self._programs.values()):
            program_key = program._progress_key
            self._coordinator.register_program(program_key, route_key=slot)
            self._program_original_backend[program] = program.backend
            program.backend = _ProxyBackend(
                selected_backend, self._coordinator, program_key
            )

    def _start_progress_session(
        self, batching_enabled: bool, *, sampling: bool = False
    ) -> None:
        """Create one dispatch session and register its progress rows;
        ``sampling`` marks the round's row as its sampling dispatch."""
        self._teardown_progress_session()
        self._preparation_registered = False
        self._workflow_registered = False
        self._workflow_message = None

        if (
            self.reporting_level is ReportingLevel.OFF
            or _environment_disables_progress()
        ):
            self._progress_session = None
            progress_emitter = discard_progress_event
        else:
            state = ProgressState(
                hide_successful_programs=(
                    self.reporting_level is ReportingLevel.COMPACT
                )
            )
            self._progress_session = ProgressSession.queued(state)
            progress_emitter = self._progress_session.emit

        self._progress_emitter = progress_emitter
        try:
            if self._progress_session is None:
                return

            if self._round_context is not None:
                round_number, max_rounds = self._round_context
                round_label = (
                    f"Round {round_number}/{max_rounds}"
                    if max_rounds is not None
                    else f"Round {round_number}"
                )
                phase = "sampling " if sampling else ""
                self._workflow_message = (
                    f"{round_label} — {phase}{len(self._programs)} program(s)"
                )
                workflow_key = ("workflow", id(self))
                progress_emitter(
                    RegisterEvent(
                        workflow_key,
                        ProgressScope.WORKFLOW,
                        "Workflow",
                        None,
                    )
                )
                progress_emitter(ShowEvent(workflow_key, self._workflow_message))
                self._workflow_registered = True

            if self.reporting_level is ReportingLevel.COMPACT and batching_enabled:
                progress_emitter(
                    RegisterEvent(
                        ("preparation", id(self)),
                        ProgressScope.PREPARATION,
                        "Submitting circuits",
                        len(self._programs),
                    )
                )
                self._preparation_registered = True

            for map_key, program in self._programs.items():
                total, done = (
                    (program._expected_total_iterations, program._completed_iterations)
                    if isinstance(program, VariationalQuantumAlgorithm)
                    else (1, 0)
                )
                progress_emitter(
                    RegisterEvent(
                        program._progress_key,
                        ProgressScope.PROGRAM,
                        f"Program {map_key}",
                        total,
                        visible=self.reporting_level is ReportingLevel.FULL,
                    )
                )
                # A restored program resumes its bar where it stopped.
                if done:
                    progress_emitter(AdvanceEvent(program._progress_key, amount=done))
        except BaseException:
            self._teardown_progress_session()
            raise

    def _teardown_progress_session(self) -> None:
        """Drain and close the session, then silence the ensemble's emitter."""
        session = self._progress_session
        try:
            if session is not None:
                session.close()
        finally:
            self._progress_emitter = discard_progress_event

    def _emit_progress_message(
        self,
        program_key: Hashable,
        *,
        final_status: TerminalStatus | None = None,
        message: str | None = None,
    ) -> None:
        """Emit typed program feedback through the dispatch's single writer."""
        if message is not None:
            self._progress_emitter(ShowEvent(program_key, message))
        if final_status is not None:
            self._progress_emitter(
                FinishEvent(
                    program_key,
                    final_status,
                    detail=message,
                )
            )

    def _emit_workflow_stage(self, message: str, *, final: bool = False) -> None:
        """Name the stage a multi-stage ``update_state`` is currently in.

        Active dispatches route the phase through their queued session;
        classical reduction after dispatch, and ``final`` messages, are logged.
        """
        if final or not self._workflow_registered:
            logger.info(message)
            return
        self._progress_emitter(ShowEvent(("workflow", id(self)), message))

    def _finish_workflow_progress(
        self, final_status: TerminalStatus, reason: str | None = None
    ) -> None:
        """Finish the registered standing rows for this workflow round,
        appending ``reason`` to the round's detail."""
        if self._preparation_registered:
            self._progress_emitter(
                FinishEvent(
                    ("preparation", id(self)),
                    final_status,
                )
            )
            self._preparation_registered = False
        if self._workflow_registered:
            detail = self._workflow_message
            if reason is not None:
                detail = f"{detail}; {reason}"
            self._progress_emitter(
                FinishEvent(
                    ("workflow", id(self)),
                    final_status,
                    detail=detail,
                )
            )
            self._workflow_registered = False

    def _stop_remaining_programs(self, failure: Exception | None = None) -> None:
        """Stop every unfinished program, wait for the running ones, and render
        a panel for each failed program.

        The batch coordinator is cancelled first: that unblocks programs waiting
        on its barrier and cancels the real backend jobs. Programs that did not
        start are dropped; running ones see the cancellation event, or the
        coordinator's ``ExecutionCancelledError``, and exit.

        A user cancel, which :meth:`reset` is too, marks the programs
        ``CANCELLED``. A ``failure``, the exception :meth:`join` re-raises,
        marks unstarted ones ``CANCELLED`` and running ones ``ABORTED``.
        """
        pending_status = TerminalStatus.CANCELLED
        if failure is None:
            pending_message = "Cancelled by user"
            running_status = TerminalStatus.CANCELLED
            running_message = "Stopped after current iteration"
        else:
            pending_message = "Cancelled due to failure"
            running_status = TerminalStatus.ABORTED
            running_message = "Aborted due to failure"

        self._cancellation_event.set()

        # Cancel the coordinator first — it unblocks all programs waiting
        # on the barrier and cancels real backend jobs.
        if self._coordinator is not None:
            self._coordinator.cancel()

        successfully_cancelled = []
        unstoppable_futures = []

        for future, program in self._future_to_program.items():
            if future.done():
                if not future.cancelled():
                    exc = future.exception()
                    if exc is None:
                        status, message = (
                            TerminalStatus.SUCCESS,
                            DEFAULT_FINISHED_DETAIL,
                        )
                    elif isinstance(exc, ExecutionCancelledError):
                        status, message = running_status, running_message
                    else:
                        status, message = TerminalStatus.FAILED, "Job failed"
                    self._emit_progress_message(
                        program._progress_key,
                        final_status=status,
                        message=message,
                    )
                continue

            cancel_result = future.cancel()
            if cancel_result:
                successfully_cancelled.append(program)
            else:
                # A running program cancels its own job when it sees the event.
                unstoppable_futures.append(future)
                self._emit_progress_message(
                    program._progress_key,
                    message="Finishing... ⏳",
                )

        # Immediately mark successfully cancelled tasks
        for program in successfully_cancelled:
            self._emit_progress_message(
                program._progress_key,
                final_status=pending_status,
                message=pending_message,
            )

        # Wait for running tasks to finish
        for future in as_completed(unstoppable_futures):
            program = self._future_to_program[future]
            self._emit_progress_message(
                program._progress_key,
                final_status=running_status,
                message=running_message,
            )

        # Every failure gets a panel, not just the one join() spotted first.
        self._report_failed_programs(failure)

    def _report_failed_programs(self, chained: BaseException | None = None) -> None:
        """Render a Rich panel + traceback for any future that finished with
        a non-cancellation exception.

        Called from the cancellation path so users still see what crashed
        — otherwise the failure detail disappears into the progress row.
        Failures that happened before the cancel was requested still get
        the same panel treatment the no-cancel failure path produces. Nothing
        is printed under ``ReportingLevel.OFF``; the failure still raises.

        ``chained`` is the exception the caller re-raises as ``__cause__``;
        the panel for its cause omits the traceback, which the raised error
        already prints.
        """
        if self.reporting_level is ReportingLevel.OFF:
            return
        failures: list[tuple[QuantumProgram, BaseException]] = []
        for future, program in self._future_to_program.items():
            if not future.done() or future.cancelled():
                continue
            exc = future.exception()
            if exc is None or isinstance(exc, ExecutionCancelledError):
                continue
            failures.append((program, exc))

        if not failures:
            return

        console = (
            self._progress_session.console
            if self._progress_session is not None
            else None
        )
        # One panel per distinct cause: a shared backend error fails every child.
        causes: dict[tuple[type, str], tuple[BaseException, list]] = {}
        key_by_program = {program: key for key, program in self._programs.items()}
        for program, exc in failures:
            _, keys = causes.setdefault((type(exc), str(exc)), (exc, []))
            keys.append(key_by_program[program])
        chained_cause = None if chained is None else (type(chained), str(chained))
        for cause, (exc, keys) in causes.items():
            shown = ", ".join(map(str, keys[:_MAX_PANEL_PROGRAMS]))
            if len(keys) > _MAX_PANEL_PROGRAMS:
                shown += f" and {len(keys) - _MAX_PANEL_PROGRAMS} more"
            noun = "Program" if len(keys) == 1 else "Programs"
            render_failure(
                exc,
                label=f" ({noun} {shown})",
                console=console,
                show_traceback=cause != chained_cause,
            )

    def join(self):
        """
        Wait for all programs in the ensemble to complete and collect results.

        Blocks until all programs finish execution, aggregating their circuit counts
        and run times. Handles keyboard interrupts gracefully by attempting to cancel
        remaining programs.

        Returns:
            bool or None: Returns False if interrupted by KeyboardInterrupt, None otherwise.

        Raises:
            RuntimeError: If any program fails with an exception, after cancelling
                remaining programs.

        Note:
            This method should be called after `run_one_round(blocking=False)`
            to wait for completion. It's automatically called by `run()` and by
            `run_one_round(blocking=True)`.
        """
        if self._executor is None:
            return

        try:
            # The as_completed iterator will yield futures as they finish.
            # If a task fails, future.result() will raise the exception immediately.
            for future in as_completed(self.futures):
                future.result()
                self._progress_emitter(
                    FinishEvent(
                        self._future_to_program[future]._progress_key,
                        TerminalStatus.SUCCESS,
                        detail=DEFAULT_FINISHED_DETAIL,
                    )
                )
            self._finish_workflow_progress(TerminalStatus.SUCCESS)

        except KeyboardInterrupt:
            # First, so a second Ctrl+C during the cleanup cannot skip it.
            self._cancellation_event.set()
            self._round_cancelled = True
            if self._workflow_registered:
                self._progress_emitter(
                    ShowEvent(
                        ("workflow", id(self)),
                        "Shutdown signal received; waiting for programs to finish",
                    )
                )
            self._stop_remaining_programs()
            self._finish_workflow_progress(
                TerminalStatus.CANCELLED, "stopped by Ctrl+C"
            )
            return False

        except Exception as e:
            # Count programs that finished successfully *before* we stop
            # anything — programs interrupted by the cancellation event
            # should not count as "completed".
            n_already_done = sum(
                1
                for f in self.futures
                if f.done() and not f.cancelled() and f.exception() is None
            )

            self._stop_remaining_programs(e)
            self._finish_workflow_progress(
                TerminalStatus.FAILED, "stopped after a program failed"
            )

            n_total = len(self._programs)
            raise RuntimeError(
                f"Ensemble execution failed: {n_already_done}/{n_total} programs "
                f"completed before failure."
            ) from e

        finally:
            self._end_dispatch(cancel=False)

    def _check_ready_for_aggregation(self):
        """Validate that programs exist, are complete, and results are ready."""
        if len(self._programs) == 0:
            raise RuntimeError("No programs to aggregate. Run create_programs() first.")

        self.join()

        for program in self._programs.values():
            if not program.has_results():
                raise RuntimeError(
                    "Some/All programs have no results. "
                    "Did you call run() or sample_solution()?"
                )

    @abstractmethod
    def aggregate_results(self) -> Any:
        """
        Aggregate results from all programs in the ensemble after execution.

        This is an abstract method that must be implemented by subclasses. The base
        implementation performs validation checks:
        - Ensures programs have been created
        - Waits for any running programs to complete (calls join() if needed)
        - Verifies that every program has results, sampled or trained

        Subclasses should call super().aggregate_results() first, then implement
        their own aggregation logic to combine results from all programs. The
        aggregation should handle different result formats (counts dictionary,
        expectation values, etc.) as appropriate for the specific use case.

        Returns:
            The aggregated result, format depends on the subclass implementation.

        Raises:
            RuntimeError: If no programs exist, or if a program has no
                results yet.
        """
        self._check_ready_for_aggregation()
