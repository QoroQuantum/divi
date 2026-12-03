# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Immutable progress events exchanged between producers and renderers."""

from collections.abc import Callable, Hashable
from dataclasses import KW_ONLY, dataclass
from enum import StrEnum

from divi.backends import JobStatus


class ProgressScope(StrEnum):
    """The reporting scope that owns a progress row."""

    PROGRAM = "program"
    BATCH = "batch"
    PREPARATION = "preparation"
    WORKFLOW = "workflow"


class TerminalStatus(StrEnum):
    """The terminal outcome of a progress row."""

    SUCCESS = "Success"
    FAILED = "Failed"
    CANCELLED = "Cancelled"
    ABORTED = "Aborted"


@dataclass(frozen=True, slots=True)
class RegisterEvent:
    """Registers a progress row."""

    progress_key: Hashable
    scope: ProgressScope
    label: str
    total: int | None
    _: KW_ONLY
    visible: bool = True
    batch_color: str = ""
    program_keys: tuple[Hashable, ...] = ()

    def __post_init__(self) -> None:
        if self.total is not None and self.total < 0:
            raise ValueError("total must be non-negative or None")
        if self.scope is not ProgressScope.BATCH and (
            self.batch_color or self.program_keys
        ):
            raise ValueError("batch metadata requires batch scope")


@dataclass(frozen=True, slots=True)
class AdvanceEvent:
    """Advances a progress row."""

    progress_key: Hashable
    _: KW_ONLY
    amount: int = 1
    loss: float | None = None

    def __post_init__(self) -> None:
        if self.amount <= 0:
            raise ValueError("amount must be positive")


@dataclass(frozen=True, slots=True)
class ShowEvent:
    """Displays a row message."""

    progress_key: Hashable
    message: str


@dataclass(frozen=True, slots=True)
class PollingEvent:
    """Reports a backend job's status while it is polled."""

    progress_key: Hashable
    _: KW_ONLY
    service_job_id: str
    job_status: JobStatus
    poll_attempt: int
    max_retries: int | None


@dataclass(frozen=True, slots=True)
class FinishEvent:
    """Marks a progress row as terminal."""

    progress_key: Hashable
    status: TerminalStatus
    _: KW_ONLY
    job_status: JobStatus | None = None
    detail: str | None = None


ProgressEvent = RegisterEvent | AdvanceEvent | ShowEvent | PollingEvent | FinishEvent


def build_polling_event(
    progress_key: Hashable,
    *,
    job_id: str,
    status: JobStatus | str,
    attempt: int,
    limit: int | None,
) -> PollingEvent | ShowEvent:
    """Report a polled job, or show the text of a status Divi does not know."""
    if not job_id:
        raise ValueError("job_id must not be empty")
    if attempt < 0:
        raise ValueError("attempt must be non-negative")
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative or None")
    if limit is not None and attempt > limit:
        raise ValueError("attempt must not exceed limit")
    known_status = JobStatus.coerce(status)
    if known_status is None:
        return ShowEvent(
            progress_key,
            f"Backend status {status} for job {job_id} (attempt {attempt})",
        )
    return PollingEvent(
        progress_key,
        service_job_id=job_id,
        job_status=known_status,
        poll_attempt=attempt,
        max_retries=limit,
    )


ProgressEmitter = Callable[[ProgressEvent], None]


def discard_progress_event(event: object) -> None:
    """Ignore a progress update when reporting is disabled."""
    del event


__all__ = [
    "AdvanceEvent",
    "FinishEvent",
    "PollingEvent",
    "ProgressEmitter",
    "ProgressEvent",
    "ProgressScope",
    "RegisterEvent",
    "ShowEvent",
    "TerminalStatus",
    "build_polling_event",
    "discard_progress_event",
]
