# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Run scopes and their direct and queued progress delivery."""

import logging
import os
from collections.abc import Callable, Generator, Hashable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from queue import Empty, Queue
from threading import Event, Lock, Thread
from time import monotonic
from types import TracebackType
from typing import Any, Concatenate, ParamSpec, Protocol, Self, TypeVar

from rich.console import Console

from divi.backends import JobStatus, QoroJobError
from divi.backends._cancellation import _funnel_sigint_to
from divi.exceptions import ExecutionCancelledError

from ._events import (
    ProgressEmitter,
    ProgressEvent,
    ProgressScope,
    TerminalStatus,
    discard_progress_event,
)
from ._logging import diagnose_reporting_failure, log_progress_state
from ._rich import (
    CloseViewFn,
    RenderFn,
    console_supports_live_rendering,
    make_ensemble_view,
    make_standalone_view,
)
from ._state import ProgressState

_LISTENER_DRAIN_TIMEOUT = 30.0
_LISTENER_JOIN_TIMEOUT = 5.0
_PROGRESS_DISABLE_ENV = "DIVI_DISABLE_PROGRESS"
_PROGRESS_DISABLE_TRUTHY = frozenset({"1", "true", "yes", "on"})

DEFAULT_FINISHED_DETAIL = "Finished successfully!"

_P = ParamSpec("_P")
_R = TypeVar("_R")
_S = TypeVar("_S", bound="_HasProgressKey")

logger = logging.getLogger("divi")


def _close_no_view() -> None:
    """Close function of a session that logs instead of rendering a view."""


def _environment_disables_progress() -> bool:
    """Return whether the process environment suppresses progress output."""
    value = os.getenv(_PROGRESS_DISABLE_ENV, "")
    return value.strip().lower() in _PROGRESS_DISABLE_TRUTHY


class ProgressSession:
    """Own progress state, delivery, rendering, and deterministic teardown."""

    def __init__(
        self,
        state: ProgressState,
        render: RenderFn,
        close_view: CloseViewFn,
        *,
        console: Console,
        event_queue: Queue[ProgressEvent] | None = None,
        done_event: Event | None = None,
    ) -> None:
        self.state = state
        self._console = console
        self._queue = event_queue
        self._done_event = done_event
        self._render = render
        self._close_view = close_view
        self._listener_thread: Thread | None = None
        self._lifecycle_lock = Lock()
        self._close_lock = Lock()
        self._accepting = True
        self._closed = False

    @property
    def console(self) -> Console:
        """Return the console owned by this rendering session."""
        return self._console

    @classmethod
    def direct(
        cls,
        state: ProgressState,
        *,
        console: Console | None = None,
    ) -> Self:
        """Create a session that applies events in the emitting thread."""
        resolved_console = console if console is not None else Console()
        if console_supports_live_rendering(resolved_console):
            render, close_view = make_standalone_view(resolved_console)
        else:
            render, close_view = log_progress_state, _close_no_view
        return cls(
            state,
            render,
            close_view,
            console=resolved_console,
        )

    @classmethod
    def queued(
        cls,
        state: ProgressState,
        *,
        console: Console | None = None,
        is_jupyter: bool = False,
    ) -> Self:
        """Create a session with one daemon listener as its state writer."""
        resolved_console = console if console is not None else Console()
        render_in_jupyter = is_jupyter or resolved_console.is_jupyter
        if console_supports_live_rendering(
            resolved_console, is_jupyter=render_in_jupyter
        ):
            render, close_view = make_ensemble_view(
                resolved_console, is_jupyter=render_in_jupyter
            )
        else:
            render, close_view = log_progress_state, _close_no_view

        event_queue: Queue[ProgressEvent] = Queue()
        done_event = Event()
        session = cls(
            state,
            render,
            close_view,
            console=resolved_console,
            event_queue=event_queue,
            done_event=done_event,
        )
        listener = Thread(
            target=session._listen,
            args=(event_queue, done_event),
            name="divi-progress-listener",
            daemon=True,
        )
        session._listener_thread = listener
        listener.start()
        return session

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        del exc_type, exc_value, traceback
        self.close()
        return False

    def emit(self, event: ProgressEvent) -> None:
        """Deliver one event unless the session has already closed."""
        with self._lifecycle_lock:
            if not self._accepting:
                return
            if self._queue is not None:
                self._queue.put(event)
                return
            self._process(event)

    def close(self) -> None:
        """Drain pending work, stop rendering, and close the session once."""
        with self._close_lock:
            if self._closed:
                return
            with self._lifecycle_lock:
                self._accepting = False

            self._shutdown_listener()

            try:
                self._close_view()
            except Exception as exc:
                self._record_failure(exc)
            self._closed = True

    def _shutdown_listener(self) -> None:
        if (
            self._queue is None
            or self._done_event is None
            or self._listener_thread is None
        ):
            return

        deadline = monotonic() + _LISTENER_DRAIN_TIMEOUT
        while self._queue.unfinished_tasks > 0:
            if not self._listener_thread.is_alive():
                break
            remaining = deadline - monotonic()
            if remaining <= 0:
                break
            self._done_event.wait(timeout=min(0.05, remaining))

        self._done_event.set()
        self._listener_thread.join(timeout=_LISTENER_JOIN_TIMEOUT)
        if self._listener_thread.is_alive():
            self._record_failure(
                RuntimeError("Progress listener did not terminate within timeout"),
                include_traceback=False,
            )
        elif self._queue.unfinished_tasks > 0:
            self._record_failure(
                RuntimeError(
                    "Progress listener terminated before acknowledging all events"
                ),
                include_traceback=False,
            )

    def _listen(self, event_queue: Queue[ProgressEvent], done_event: Event) -> None:
        while not done_event.is_set() or event_queue.unfinished_tasks > 0:
            try:
                event = event_queue.get(timeout=0.1)
            except Empty:
                continue
            try:
                self._apply_and_render(event)
            except Exception as exc:
                self._record_failure(exc)
            finally:
                event_queue.task_done()

    def _process(self, event: ProgressEvent) -> None:
        try:
            self._apply_and_render(event)
        except Exception as exc:
            self._record_failure(exc)

    def _apply_and_render(self, event: ProgressEvent) -> None:
        affected = self.state.apply(event)
        self._render(self.state, affected)

    def _record_failure(
        self,
        exc: Exception,
        *,
        include_traceback: bool | None = None,
    ) -> None:
        if include_traceback is None:
            include_traceback = logger.isEnabledFor(logging.DEBUG)
        diagnose_reporting_failure(exc, include_traceback=include_traceback)


class _HasProgressKey(Protocol):
    _progress_key: Hashable


@dataclass(frozen=True)
class RunScope:
    """What the running public call shares with everything beneath it."""

    cancellation_event: Event
    emit: ProgressEmitter


_CURRENT_RUN_SCOPE: ContextVar[RunScope] = ContextVar("divi_run_scope")


def get_current_run_scope() -> RunScope | None:
    """Return the run scope bound to this thread, or ``None`` outside one.

    A thread that runs no public call, such as a batch coordinator's flush
    thread, has none.
    """
    return _CURRENT_RUN_SCOPE.get(None)


@contextmanager
def bind_run_scope(scope: RunScope) -> Generator[RunScope]:
    """Make ``scope`` the current one for the block."""
    token = _CURRENT_RUN_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _CURRENT_RUN_SCOPE.reset(token)


def _map_exception_to_terminal_progress(
    exc: BaseException,
) -> tuple[TerminalStatus, JobStatus | None, str]:
    """Map an execution exception to its terminal status, job status and detail."""
    if isinstance(exc, ExecutionCancelledError):
        return TerminalStatus.CANCELLED, None, str(exc)

    detail = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, QoroJobError):
        job_status = JobStatus.coerce(exc.status)
        terminal_status = (
            TerminalStatus.CANCELLED
            if job_status is JobStatus.CANCELLED
            else TerminalStatus.FAILED
        )
        return terminal_status, job_status, detail

    if not isinstance(exc, Exception):
        return TerminalStatus.ABORTED, None, detail
    return TerminalStatus.FAILED, None, detail


@contextmanager
def open_run_scope(
    key: Hashable,
    label: str,
    total: int | None,
    finished: str = DEFAULT_FINISHED_DETAIL,
) -> Generator[None]:
    """Run one public call of the program ``key`` in its own scope.

    Inside another scope, such as one an ensemble bound, this does nothing: the
    enclosing scope's event and progress are shared. An outermost scope gets a
    fresh event that Ctrl+C sets and a direct progress session, which closes the
    row with ``finished`` on success unless the body already did.
    """
    if get_current_run_scope() is not None:
        yield
        return

    event = Event()
    with _funnel_sigint_to(event):
        if _environment_disables_progress():
            with bind_run_scope(RunScope(event, discard_progress_event)):
                yield
            return

        with (
            ProgressSession.direct(ProgressState()) as session,
            bind_run_scope(RunScope(event, session.emit)),
        ):
            session.emit(
                ProgressEvent.register(key, ProgressScope.PROGRAM, label, total)
            )
            terminal_status, job_status, detail = (
                TerminalStatus.SUCCESS,
                None,
                finished,
            )
            try:
                yield
            except BaseException as exc:
                terminal_status, job_status, detail = (
                    _map_exception_to_terminal_progress(exc)
                )
                raise
            finally:
                if session.state.get(key).terminal_status is None:
                    session.emit(
                        ProgressEvent.finish(
                            key, terminal_status, job_status=job_status, detail=detail
                        )
                    )


def run_in_scope(
    label: str,
    total: int | None | Callable[[Any, Mapping[str, Any]], int | None] = None,
    finished: str = DEFAULT_FINISHED_DETAIL,
) -> Callable[[Callable[Concatenate[_S, _P], _R]], Callable[Concatenate[_S, _P], _R]]:
    """Decorate a program's public method to run in its own scope.

    ``total`` may be a callable of ``(self, kwargs)``, where ``kwargs`` are the
    call's keyword arguments.
    """

    def decorate(
        method: Callable[Concatenate[_S, _P], _R],
    ) -> Callable[Concatenate[_S, _P], _R]:
        @wraps(method)
        def wrapped(self: _S, *args: _P.args, **kwargs: _P.kwargs) -> _R:
            with open_run_scope(
                self._progress_key,
                label,
                total(self, kwargs) if callable(total) else total,
                finished,
            ):
                return method(self, *args, **kwargs)

        return wrapped

    return decorate


__all__ = [
    "DEFAULT_FINISHED_DETAIL",
    "ProgressSession",
    "RunScope",
    "bind_run_scope",
    "get_current_run_scope",
    "open_run_scope",
    "run_in_scope",
]
