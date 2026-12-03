# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Batch coordinator for ProgramEnsemble circuit submission.

Provides a proxy backend and coordinator that merge circuit submissions
from multiple QuantumProgram instances into single backend calls,
improving backend utilization.
"""

import logging
from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from enum import Enum
from threading import Event, Lock, Thread
from typing import Any, NamedTuple

from divi.backends import (
    CircuitBatch,
    CircuitRunner,
    ExecutionResult,
    JobStatus,
    QoroJobError,
)
from divi.backends._base import PerCircuitKwarg
from divi.backends._cancellation import (
    _cancel_job_best_effort,
    _cancel_job_on_abort,
    _require_async_backend,
    raise_if_cancelled,
)
from divi.circuits import CircuitPayload, flatten_bound_payloads
from divi.exceptions import ExecutionCancelledError
from divi.reporting._events import (
    AdvanceEvent,
    FinishEvent,
    ProgressEmitter,
    ProgressScope,
    RegisterEvent,
    TerminalStatus,
    build_polling_event,
    discard_progress_event,
)

logger = logging.getLogger(__name__)

_BATCH_COLORS = ("green", "cyan", "magenta", "yellow", "red", "blue")


class BatchMode(Enum):
    """Controls whether circuit submissions are merged across programs.

    Attributes:
        MERGED: Circuit submissions from all programs are merged into single
            backend calls via the batch coordinator.
        OFF: Each program submits circuits independently to the backend.
    """

    MERGED = "merged"
    OFF = "off"


@dataclass(frozen=True)
class BatchConfig:
    """Configuration for circuit batching in :meth:`ProgramEnsemble.run`.

    **Choosing values**

    The two main knobs — ``max_concurrent_programs`` and ``max_batch_size``
    — work together to shape merged backend submissions:

    - ``max_concurrent_programs`` controls how many programs run at once.
      It sizes the executor pool and the wait-for-all barrier.
    - ``max_batch_size`` caps the number of circuits in a single merged
      backend call.

    The default (both unset) sizes the pool to fit every program (up to
    256) and waits for all to submit — one merged call.  For larger
    ensembles or to bound the merged-call payload, set the relevant knob.

    *Cloud submission* (e.g. :class:`~divi.backends.QoroService`) typically
    benefits from one large merged job to amortise HTTP round trips.
    Pass ``-1`` to unleash every program concurrently::

        ensemble.run(
            batch_config=BatchConfig(max_concurrent_programs=-1),
        )

    *Local simulators* benefit from smaller merges that overlap circuit
    construction with execution.  The default settings already do this.

    Attributes:
        mode: Whether to merge circuit submissions across programs.
            Defaults to :attr:`~divi.qprog.ensembles.BatchMode.MERGED`.
        max_batch_size: Flush-trigger threshold on the pending circuit
            count, **not** a hard cap on merged-call size.  When set, the
            coordinator fires a flush as soon as pending circuits reach
            this value, and the flush includes every circuit pending at
            that moment — so an actual merged submission may exceed
            ``max_batch_size`` when programs submit multiple circuits per
            call.  ``None`` (the default) preserves the wait-for-all
            barrier behaviour.  Setting this value also couples the
            executor pool size to it (when ``max_concurrent_programs``
            is unset): the pool is sized to
            ``min(max_batch_size, len(programs))`` so the barrier
            predicate can fill the batch in one wave.  Only meaningful
            when ``mode`` is :attr:`~divi.qprog.ensembles.BatchMode.MERGED`.
        max_concurrent_programs: Maximum number of programs running
            concurrently.  When set to a positive integer, sizes the
            executor pool to that value and bypasses the default
            ensemble-size cap, letting the wait-for-all barrier admit
            a single merged submission of up to this many programs.
            Pass ``-1`` to size the pool to the entire ensemble — the
            cloud-merge recipe — without having to query
            ``len(ensemble.programs)`` yourself; when combined with
            ``max_batch_size`` the pool is capped at
            ``min(max_batch_size, len(programs))`` so the barrier and
            batch size align (one full wave per flush, no surplus
            threads).  ``None`` (the default) auto-sizes the pool:
            ``max(len(programs), cpu_count + 4)`` in barrier mode
            (capped at 256), or ``min(max_batch_size, len(programs))``
            when ``max_batch_size`` is set.  Explicit values above 1024
            emit a :class:`UserWarning`; the ``-1`` form is silent
            because it's an intentional opt-in.  Only meaningful when
            ``mode`` is :attr:`~divi.qprog.ensembles.BatchMode.MERGED`.
        _sort_programs: Whether to sort programs by key before merging their
            circuits into a single backend call.  Defaults to ``False``.

            When ``False`` (default), circuits are merged in submission-arrival
            order — the order in which program threads reach the flush barrier.
            This preserves backward-compatible behaviour.

            Set to ``True`` to merge circuits in a consistent, key-sorted order
            regardless of thread scheduling.  This ensures that
            position-dependent seeds (e.g. ``seed + circuit_index`` in
            :class:`~divi.backends.QiskitSimulator` deterministic mode)
            map to the same circuit on every run, making seeded experiments
            fully reproducible.  Only meaningful when ``mode`` is
            :attr:`~divi.qprog.ensembles.BatchMode.MERGED`.
    """

    mode: BatchMode = BatchMode.MERGED
    max_batch_size: int | None = None
    max_concurrent_programs: int | None = None
    _sort_programs: bool = False

    def __post_init__(self):
        if self.max_batch_size is not None and self.max_batch_size < 1:
            raise ValueError(
                f"max_batch_size must be >= 1 or None, got {self.max_batch_size}"
            )
        if (
            self.max_concurrent_programs is not None
            and self.max_concurrent_programs != -1
            and self.max_concurrent_programs < 1
        ):
            raise ValueError(
                "max_concurrent_programs must be >= 1, -1 (resolves to the "
                "ensemble size), or None, got "
                f"{self.max_concurrent_programs}"
            )
        if self.mode is BatchMode.OFF and self.max_batch_size is not None:
            raise ValueError("max_batch_size has no effect when mode is BatchMode.OFF.")
        if self.mode is BatchMode.OFF and self.max_concurrent_programs is not None:
            raise ValueError(
                "max_concurrent_programs has no effect when mode is BatchMode.OFF."
            )
        if self.mode is BatchMode.OFF and self._sort_programs:
            raise ValueError("_sort_programs has no effect when mode is BatchMode.OFF.")


class _PendingEntry(NamedTuple):
    """A single program's pending submission awaiting the flush barrier."""

    circuits: dict[str, str]
    kwargs: dict
    future: Future


# Batch dict type used throughout the coordinator.
_Batch = dict[Hashable, _PendingEntry]


def _route_batch_circuits(
    batch: _Batch,
    route_keys: Mapping[Hashable, Hashable],
) -> tuple[_Batch, dict[str, tuple[Hashable, str]]]:
    """Prefix circuit labels with their program's route key and retain their
    routes.

    Tokens depend only on the route key and circuit, never on merge order or
    on the program's identity in memory, so backends that seed per label draw
    the same stream on every run.
    """
    routed_batch: _Batch = {}
    circuit_routes: dict[str, tuple[Hashable, str]] = {}
    for program_key, entry in batch.items():
        routed_circuits = {}
        route_key = route_keys[program_key]
        for original_label, qasm in entry.circuits.items():
            token = f"{route_key!r}/{original_label}"
            if token in circuit_routes:
                raise ValueError(
                    f"Two circuits in one batch share the label {token!r}."
                )
            routed_circuits[token] = qasm
            circuit_routes[token] = (program_key, original_label)
        routed_batch[program_key] = _PendingEntry(
            routed_circuits,
            entry.kwargs,
            entry.future,
        )
    return routed_batch, circuit_routes


class _FlushGroup:
    """Tracks one merged submission: its programs and the backend job."""

    __slots__ = ("execution_result", "color", "program_keys", "label")

    def __init__(self, program_keys: tuple[Hashable, ...], color: str, label: str = ""):
        self.program_keys = program_keys
        self.color = color
        self.label = label
        self.execution_result: ExecutionResult | None = None


def _fail_futures(batch: _Batch, exc: BaseException) -> None:
    """Set *exc* on all unresolved futures in *batch*."""
    for entry in batch.values():
        if not entry.future.done():
            entry.future.set_exception(exc)


def _call_kwargs(kwargs: dict, per_circuit: Sequence[PerCircuitKwarg]) -> dict:
    """The submit kwargs that apply to a whole call, not one value per circuit."""
    names = {name for kwarg in per_circuit for name in kwarg.names}
    return {k: v for k, v in kwargs.items() if k not in names}


def _call_signature(
    kwargs: dict, per_circuit: Sequence[PerCircuitKwarg]
) -> tuple[dict, tuple[bool, ...]]:
    """What submissions sharing one call must agree on: their call-level kwargs,
    and which per-circuit kwargs without a fill value they set."""
    return _call_kwargs(kwargs, per_circuit), tuple(
        kwarg.is_set(kwargs) for kwarg in per_circuit if kwarg.fill is None
    )


def _job_status_from_backend_exception(exc: BaseException) -> JobStatus | None:
    """Recover a canonical terminal job status without masking ``exc``."""
    if not isinstance(exc, QoroJobError):
        return None
    return JobStatus.coerce(exc.status)


class _BatchCoordinator:
    """Coordinates circuit submissions from multiple programs into merged jobs.

    Programs register before execution and deregister when they finish.
    Each call to :meth:`submit` blocks until the barrier is met (all active
    programs have submitted) and the merged job returns results.  Multiple
    flush groups can be in-flight concurrently.

    Lock order:
        ``_lock`` first, then ``_in_flight_lock``.  Code that needs both must
        acquire them in that order; never invert.  Network I/O (e.g.
        ``cancel_job``) must run **outside** every coordinator lock — snapshot
        the relevant state under the appropriate lock, release it, then make
        the call.  ``cancel()`` follows this pattern.
    """

    def __init__(
        self,
        real_backend: CircuitRunner,
        progress_emitter: ProgressEmitter = discard_progress_event,
        batch_config: BatchConfig | None = None,
        *,
        preparation_key: Hashable | None = None,
        n_workers: int | None = None,
        cancellation_event: Event | None = None,
    ):
        self._real_backend = real_backend
        self._progress_emitter = progress_emitter
        self._preparation_key = preparation_key
        self._batch_config = batch_config or BatchConfig()
        self._lock = Lock()
        # Shared cancellation Event with the enclosing ProgramEnsemble so that
        # setting either side (KeyboardInterrupt path or coordinator.cancel())
        # is observed by the other.  When constructed standalone (no
        # ensemble), a private Event is created.
        self._cancelled = (
            cancellation_event if cancellation_event is not None else Event()
        )
        # Distinct from ``_cancelled``: this Event flips exactly once when
        # ``cancel()`` has finished its in-flight job teardown and pending
        # future cleanup.  We need both because ``_cancelled`` may be set
        # externally (via the ensemble) before ``cancel()`` runs its
        # cleanup, and we still need to ensure that work happens once.
        self._cancel_completed = Event()

        # Cap on the barrier predicate; ``None`` means wait for every
        # registered program.
        self._n_workers = n_workers

        # Programs currently executing (not yet finished their run()).
        self._active_programs: set[Hashable] = set()

        # Label prefix of each registered program's circuits in merged calls.
        self._route_keys: dict[Hashable, Hashable] = {}

        # Programs that have already emitted their prep-progress signal —
        # used to make the prep-row tick exactly once per program even
        # when a program submits multiple times during its lifetime.
        self._prep_emitted: set[Hashable] = set()

        # Pending submissions waiting for the barrier.
        self._pending: _Batch = {}

        # In-flight flush groups (background threads processing backend jobs).
        self._in_flight: list[_FlushGroup] = []
        self._in_flight_lock = Lock()

        # Flush thread handles, joined in ``shutdown``. Guarded by
        # ``_in_flight_lock``.
        self._flush_threads: list[Thread] = []

        # Color cycling for flush group indicators.
        self._color_index = 0
        self._batch_sequence = 0

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_program(self, program_key: Hashable, route_key: Hashable) -> None:
        """Register a program as active before it starts executing.

        ``route_key`` prefixes the program's circuit labels in merged calls,
        which backends that seed per label draw from, so it must be the same on
        every run and unique among the registered programs.
        """
        with self._lock:
            self._active_programs.add(program_key)
            self._route_keys[program_key] = route_key

    def deregister_program(self, program_key: Hashable) -> None:
        """Remove a program from the active set.

        If the reduced active set means the barrier is now met for the
        current pending batch, a flush is triggered.
        """
        with self._lock:
            self._active_programs.discard(program_key)
            if self._should_flush():
                self._trigger_flush()

    # ------------------------------------------------------------------
    # Submission (called from _ProxyBackend.submit_circuits)
    # ------------------------------------------------------------------

    def submit(
        self,
        program_key: Hashable,
        circuits: dict[str, str],
        **kwargs,
    ) -> tuple[list[dict], float]:
        """Submit circuits and block until the merged job returns results.

        Args:
            program_key: Unique identifier for the calling program.
            circuits: Bound circuits keyed by their original labels.
            **kwargs: Backend kwargs forwarded to ``submit_circuits``.

        Returns:
            Tuple of (demuxed results list, per-program runtime share).

        Raises:
            ExecutionCancelledError: If the coordinator has been cancelled.
        """
        future: Future = Future()

        with self._lock:
            if self._cancelled.is_set():
                raise ExecutionCancelledError("Batch coordinator has been cancelled.")

            self._pending[program_key] = _PendingEntry(circuits, kwargs, future)

            first_submit = program_key not in self._prep_emitted
            if first_submit:
                self._prep_emitted.add(program_key)

            if self._should_flush():
                self._trigger_flush()

        # Outside the lock: emit the prep-progress signal that lets the
        # ensemble's "Submitting circuits" row tick up.  Done per-program
        # on first submit so multi-iteration programs don't reset the
        # bar mid-run.
        if first_submit and self._preparation_key is not None:
            self._progress_emitter(AdvanceEvent(self._preparation_key))

        # Block until this program's results are ready.
        return future.result()

    # ------------------------------------------------------------------
    # Barrier & flush
    # ------------------------------------------------------------------

    def _pending_circuit_count(self) -> int:
        """Total circuits across all pending submissions (lock must be held)."""
        return sum(len(entry.circuits) for entry in self._pending.values())

    def _should_flush(self) -> bool:
        """Check whether the barrier condition is met (lock must be held)."""
        if not self._pending:
            return False
        # Barrier: every program that can concurrently submit has.
        effective_active = len(self._active_programs)
        if self._n_workers is not None:
            effective_active = min(effective_active, self._n_workers)
        if len(self._pending) >= effective_active:
            return True
        # Circuit-count cap: flush early when pending circuits hit the limit.
        if (
            self._batch_config.max_batch_size is not None
            and self._pending_circuit_count() >= self._batch_config.max_batch_size
        ):
            return True
        return False

    def _next_color(self) -> str:
        """Return the next color in the cycle (lock must be held)."""
        color = _BATCH_COLORS[self._color_index % len(_BATCH_COLORS)]
        self._color_index += 1
        return color

    def _trigger_flush(self) -> None:
        """Snapshot the pending batch and dispatch in a background thread.

        Must be called with ``self._lock`` held.
        """

        pending_items = (
            sorted(self._pending.items())
            if self._batch_config._sort_programs
            else list(self._pending.items())
        )
        batch = dict(pending_items)
        self._pending.clear()

        color = self._next_color()
        flush_group = _FlushGroup(program_keys=tuple(batch), color=color)
        with self._in_flight_lock:
            self._in_flight.append(flush_group)

        thread = Thread(
            target=self._do_flush,
            args=(batch, flush_group),
            daemon=True,
        )
        with self._in_flight_lock:
            self._flush_threads = [t for t in self._flush_threads if t.is_alive()]
            self._flush_threads.append(thread)
        thread.start()

    def _register_batch_progress(
        self,
        flush_group: _FlushGroup,
        *,
        n_circuits: int,
        n_programs: int,
    ) -> Hashable:
        """Register one dynamically discovered merged-submission progress key."""
        with self._lock:
            progress_key = ("batch", self._batch_sequence)
            self._batch_sequence += 1
        circuit_word = "circuit" if n_circuits == 1 else "circuits"
        program_word = "program" if n_programs == 1 else "programs"
        qualifier = f" {flush_group.label}" if flush_group.label else ""
        self._progress_emitter(
            RegisterEvent(
                progress_key,
                ProgressScope.BATCH,
                f"Batch{qualifier} ({n_circuits} {circuit_word}, "
                f"{n_programs} {program_word})",
                None,
                batch_color=flush_group.color,
                program_keys=flush_group.program_keys,
            )
        )
        return progress_key

    def _merge_circuits_and_kwargs(self, batch: _Batch) -> tuple[dict[str, str], dict]:
        """Merge one call's worth of programs into its circuits and submit kwargs.

        Circuits are concatenated in batch order. Each per-circuit kwarg is
        decoded to one value per circuit, concatenated, and encoded for the
        merged list; a program that leaves it unset contributes its fill value.
        Call-level kwargs, equal across the batch, are kept as they are.

        Returns:
            ``(merged_circuits, submit_kwargs)``
        """
        entries = list(batch.values())
        if len(entries) == 1:
            return dict(entries[0].circuits), dict(entries[0].kwargs)

        per_circuit_kwargs = self._real_backend.per_circuit_kwargs
        merged: dict[str, str] = {}
        for entry in entries:
            merged.update(entry.circuits)
        merged_kwargs = _call_kwargs(entries[0].kwargs, per_circuit_kwargs)
        for kwarg in per_circuit_kwargs:
            decoded = [
                kwarg.decode(entry.kwargs, len(entry.circuits)) for entry in entries
            ]
            if all(values is None for values in decoded):
                continue
            per_circuit: list = []
            for entry, values in zip(entries, decoded, strict=True):
                if values is None:
                    if kwarg.fill is None:
                        raise ValueError(
                            f"Programs that set {kwarg.names[0]!r} and programs "
                            "that do not cannot share a backend call."
                        )
                    values = [kwarg.fill] * len(entry.circuits)
                per_circuit.extend(values)
            merged_kwargs.update(kwarg.encode(per_circuit))
        return merged, merged_kwargs

    def _split_into_calls(self, batch: _Batch) -> list[_Batch]:
        """Split a batch into sub-batches that can each go in one backend call.

        Programs share a call when their call-level kwargs are equal and they
        set the same per-circuit kwargs that have no fill value; the
        sub-batches keep the order their first programs appear in.
        """
        per_circuit_kwargs = self._real_backend.per_circuit_kwargs
        calls: list[tuple[tuple, _Batch]] = []
        for prog_key, entry in batch.items():
            signature = _call_signature(entry.kwargs, per_circuit_kwargs)
            for call_signature, sub_batch in calls:
                if call_signature == signature:
                    sub_batch[prog_key] = entry
                    break
            else:
                calls.append((signature, {prog_key: entry}))
        return [sub_batch for _, sub_batch in calls]

    def _do_flush(self, batch: _Batch, flush_group: _FlushGroup) -> None:
        """Merge circuits, submit to real backend, demux results, resolve futures.

        Programs are first split into sub-batches that can each go in one
        backend call, then each sub-batch is merged and submitted.
        """
        sub_flush_groups: list[_FlushGroup] = []
        try:
            if self._cancelled.is_set():
                _fail_futures(
                    batch,
                    ExecutionCancelledError("Batch coordinator has been cancelled."),
                )
                return

            sub_batches = self._split_into_calls(batch)

            # Build (sub_batch, flush_group) pairs. When there's only one
            # sub-batch reuse the parent flush_group; otherwise create
            # labelled sub-groups so progress lines are distinct.
            sub_groups: list[tuple[_Batch, _FlushGroup]] = []
            if len(sub_batches) == 1:
                sub_groups.append((sub_batches[0], flush_group))
            else:
                for sub_batch in sub_batches:
                    kwargs = next(iter(sub_batch.values())).kwargs
                    label = " + ".join(
                        kwarg.label
                        for kwarg in self._real_backend.per_circuit_kwargs
                        if kwarg.label and kwarg.is_set(kwargs)
                    )
                    sub_fg = _FlushGroup(
                        program_keys=tuple(sub_batch),
                        color=flush_group.color,
                        label=label,
                    )
                    sub_flush_groups.append(sub_fg)
                    with self._in_flight_lock:
                        self._in_flight.append(sub_fg)
                    sub_groups.append((sub_batch, sub_fg))

            for sub_batch, sub_fg in sub_groups:
                self._submit_sub_batch(sub_batch, sub_fg)

        except ExecutionCancelledError:
            _fail_futures(
                batch, ExecutionCancelledError("Batch coordinator has been cancelled.")
            )
        except BaseException as exc:
            # BaseException, not Exception: any failure here must fail the
            # waiting futures, else their ``result()`` blocks forever.
            _fail_futures(batch, exc)
        finally:
            with self._in_flight_lock:
                for fg in [flush_group, *sub_flush_groups]:
                    if fg in self._in_flight:
                        self._in_flight.remove(fg)

    def _submit_sub_batch(self, sub_batch: _Batch, flush_group: _FlushGroup) -> None:
        """Merge, submit, poll, demux, and resolve a single compatible sub-batch.

        Each program's future resolves with its results and an even share of
        the backend's reported run time.
        """
        with self._lock:
            route_keys = dict(self._route_keys)
        routed_batch, circuit_routes = _route_batch_circuits(sub_batch, route_keys)
        merged_circuits, submit_kwargs = self._merge_circuits_and_kwargs(routed_batch)

        n_circuits = len(merged_circuits)
        n_programs = len(sub_batch)

        batch_progress_key = self._register_batch_progress(
            flush_group,
            n_circuits=n_circuits,
            n_programs=n_programs,
        )
        try:
            execution_result = self._real_backend.submit_circuits(
                merged_circuits, **submit_kwargs
            )
            flush_group.execution_result = execution_result

            with _cancel_job_on_abort(self._real_backend, execution_result):
                raise_if_cancelled(
                    self._cancelled, "Batch coordinator has been cancelled."
                )
                final_job_status = None
                if execution_result.is_async():
                    execution_result = self._poll_and_get_results(
                        execution_result, batch_progress_key
                    )
                    final_job_status = JobStatus.COMPLETED
            runtime = execution_result.run_time
            results_list = execution_result.results
            if results_list is None:
                raise ValueError("ExecutionResult has neither results nor job_id.")

            # Parse and account for the complete backend response before
            # declaring the batch successful. Future resolution stays after
            # the finish event so a waiting ensemble cannot close the session
            # before it observes the terminal batch lifecycle.
            program_results: defaultdict[Hashable, list[dict]] = defaultdict(list)
            for item in results_list:
                backend_label = item["label"]
                try:
                    program_key, original_label = circuit_routes[backend_label]
                except KeyError as exc:
                    raise ValueError(
                        f"Backend returned unknown circuit label {backend_label!r}."
                    ) from exc
                program_results[program_key].append(item | {"label": original_label})

            per_program_runtime = runtime / n_programs
        except ExecutionCancelledError as exc:
            self._progress_emitter(
                FinishEvent(
                    batch_progress_key,
                    TerminalStatus.CANCELLED,
                    detail=str(exc),
                )
            )
            raise
        except BaseException as exc:
            job_status = _job_status_from_backend_exception(exc)
            terminal_status = (
                TerminalStatus.CANCELLED
                if job_status is JobStatus.CANCELLED
                else TerminalStatus.FAILED
            )
            self._progress_emitter(
                FinishEvent(
                    batch_progress_key,
                    terminal_status,
                    job_status=job_status,
                    detail=f"{type(exc).__name__}: {exc}",
                )
            )
            raise
        else:
            self._progress_emitter(
                FinishEvent(
                    batch_progress_key,
                    TerminalStatus.SUCCESS,
                    job_status=final_job_status,
                )
            )

        # --- Resolve futures ---
        for prog_key, entry in sub_batch.items():
            if not entry.future.done():
                entry.future.set_result(
                    (program_results.get(prog_key, []), per_program_runtime)
                )

    # ------------------------------------------------------------------
    # Async backend helpers
    # ------------------------------------------------------------------

    def _poll_and_get_results(
        self,
        execution_result: ExecutionResult,
        batch_progress_key: Hashable,
    ) -> ExecutionResult:
        """Poll an async job to completion and return its fetched results."""
        backend = _require_async_backend(self._real_backend)
        job_id = execution_result.job_id
        if job_id is None:
            raise ValueError("Cannot poll an ExecutionResult without a job_id.")

        def _progress_callback(n_polls, job_status):
            self._progress_emitter(
                build_polling_event(
                    batch_progress_key,
                    job_id=job_id,
                    status=job_status,
                    attempt=n_polls,
                    limit=backend.max_retries,
                )
            )

        # The cancellation Event lets cancel() interrupt the polling sleep.
        status = backend.poll_job_status(
            execution_result,
            loop_until_complete=True,
            verbose=False,
            progress_callback=_progress_callback,
            cancellation_event=self._cancelled,
            cancel_on_abort=False,
        )

        if JobStatus.coerce(status) is not JobStatus.COMPLETED:
            raise RuntimeError(
                f"Merged batch job {execution_result.job_id} "
                f"returned unexpected status from poll_job_status: {status}"
            )

        completed = backend.get_job_results(execution_result)
        if completed.results is None:
            raise RuntimeError(
                f"Merged batch job {execution_result.job_id} completed but "
                "returned no results."
            )
        return completed

    # ------------------------------------------------------------------
    # Cancellation & shutdown
    # ------------------------------------------------------------------

    def cancel(self) -> None:
        """Cancel all pending and in-flight operations.

        Idempotent — subsequent calls after cleanup has run are no-ops, even
        if the cancellation Event was set externally (e.g. by the enclosing
        ensemble's ``_stop_remaining_programs`` path).
        """
        # Test-and-set under ``_lock`` so concurrent callers do the
        # cleanup work exactly once.  ``Event.is_set()`` + ``Event.set()``
        # are individually atomic but their combination is not — the lock
        # is what makes the gate exactly-once.
        with self._lock:
            if self._cancel_completed.is_set():
                return
            self._cancel_completed.set()
        self._cancelled.set()

        # Snapshot in-flight refs under the in-flight lock, then release it
        # before issuing network calls.  Holding the lock across cancel_job
        # would block concurrent _do_flush finalizers from removing groups
        # from _in_flight.
        with self._in_flight_lock:
            in_flight_snapshot = list(self._in_flight)

        for group in in_flight_snapshot:
            _cancel_job_best_effort(self._real_backend, group.execution_result)

        # Resolve any pending futures that haven't been flushed yet and
        # clear the active program set under the same lock so the barrier
        # invariants stay consistent.
        with self._lock:
            _fail_futures(
                self._pending,
                ExecutionCancelledError("Batch coordinator has been cancelled."),
            )
            self._pending.clear()
            self._active_programs.clear()

    def shutdown(self) -> None:
        """Clean up coordinator state.

        ``cancel()`` already clears ``_active_programs`` under ``_lock``;
        this method is kept as the public cleanup entry point so callers
        don't reach into ``cancel`` directly.
        """
        self.cancel()

        # Join the flush threads (bounded) so none resolves a future or emits
        # progress after the caller tears down its listener and executor.
        with self._in_flight_lock:
            threads = list(self._flush_threads)
            self._flush_threads.clear()
        for thread in threads:
            thread.join(timeout=5)


class _ProxyBackend(CircuitRunner):
    """Routes ``submit_circuits`` through a coordinator; every other attribute,
    read or written, is the real backend's.

    From the program's perspective this behaves like a synchronous backend:
    ``submit_circuits`` blocks until the coordinator has flushed the merged
    job and demultiplexed results back.
    """

    _OWN = frozenset(
        {
            "submit_circuits",
            "resolves_parameters",
            "_real",
            "_coordinator",
            "_program_key",
        }
    )

    def __init__(
        self,
        real_backend: CircuitRunner,
        coordinator: _BatchCoordinator,
        program_key: Hashable,
    ):
        self._real = real_backend
        self._coordinator = coordinator
        self._program_key = program_key

    def __getattribute__(self, name: str) -> Any:
        if name in _ProxyBackend._OWN or name.startswith("__"):
            return object.__getattribute__(self, name)
        return getattr(object.__getattribute__(self, "_real"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _ProxyBackend._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_real"), name, value)

    @property
    def resolves_parameters(self) -> bool:
        # Merged submissions are always bound: submit() carries a label -> qasm
        # mapping, so parameters must be resolved before they reach the proxy.
        return False

    def submit_circuits(
        self, payloads: Sequence[CircuitPayload] | CircuitBatch, **kwargs
    ) -> ExecutionResult:
        """Submit bound circuits to the coordinator and return sync results."""
        results, run_time = self._coordinator.submit(
            self._program_key, flatten_bound_payloads(payloads), **kwargs
        )
        return ExecutionResult(results=results, run_time=run_time)
