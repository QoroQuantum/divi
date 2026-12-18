# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from enum import StrEnum
from typing import Self

__all__ = [
    "InsufficientCreditsError",
    "JobCancelledError",
    "JobErrorCode",
    "JobFailedError",
    "JobStatus",
    "JobTimedOutError",
    "QoroJobError",
    "UnknownJobStatusError",
]


class JobStatus(StrEnum):
    """Status of a job on the Qoro Service."""

    PENDING = "PENDING"
    """Job is queued and waiting to be processed."""

    SCHEDULED = "SCHEDULED"
    """Job has been assigned to a scheduler."""

    RUNNING = "RUNNING"
    """Job is currently being executed."""

    PAUSED = "PAUSED"
    """Job execution is temporarily paused."""

    COMPLETED = "COMPLETED"
    """Job has finished successfully."""

    FAILED = "FAILED"
    """Job execution encountered an error."""

    CANCELLED = "CANCELLED"
    """Job was cancelled before completion."""

    INSUFFICIENT_CREDITS = "INSUFFICIENT_CREDITS"
    """Job could not run because the billing account lacks credits."""

    TIMED_OUT = "TIMED_OUT"
    """Job exceeded its server-side execution deadline."""

    @classmethod
    def coerce(cls, value: object) -> Self | None:
        """Return the canonical status for a known backend value."""
        try:
            return cls(value)
        except (TypeError, ValueError):
            return None


class JobErrorCode(StrEnum):
    """Why the Qoro Service ended a job unsuccessfully, as it reports it."""

    INVALID_INPUT = "INVALID_INPUT"
    """The job's input cannot be read; resubmitting it unchanged will not help."""

    BACKEND_REJECTED = "BACKEND_REJECTED"
    """The backend cannot run the job as asked, such as a gradient it cannot compute."""

    BACKEND_ERROR = "BACKEND_ERROR"
    """The backend failed while running the job."""

    TIMEOUT = "TIMEOUT"
    """The job ran out of time."""

    INTERNAL = "INTERNAL"
    """The service failed internally."""

    @classmethod
    def coerce(cls, value: object) -> Self | None:
        """Return the canonical code for a known service value."""
        try:
            return cls(value)
        except (TypeError, ValueError):
            return None


class QoroJobError(Exception):
    """Base class for an unsuccessful terminal Qoro job."""

    job_id: str
    """Identifier of the job that reached a terminal state."""

    status: JobStatus
    """Terminal status reported by the Qoro Service."""

    detail: str | None
    """Why the job ended this way, as the Qoro Service reports it; ``None`` when it gives no reason."""

    code: JobErrorCode | None
    """The Qoro Service's code for :attr:`detail`; ``None`` when it gives none this version of Divi knows."""

    reason = "did not complete successfully"

    def __init__(
        self,
        job_id: str,
        *,
        detail: str | None = None,
        code: JobErrorCode | None = None,
    ):
        self.job_id = job_id
        self.detail = detail
        self.code = code
        message = f"Qoro job {job_id} {self.reason} ({self.status})."
        super().__init__(f"{message} {detail}" if detail else message)


class JobFailedError(QoroJobError):
    """A Qoro job ended in the generic ``FAILED`` state."""

    status = JobStatus.FAILED
    reason = "failed"


class JobCancelledError(QoroJobError):
    """The Qoro scheduler cancelled a job without a local cancellation request."""

    status = JobStatus.CANCELLED
    reason = "was cancelled by the scheduler"


class InsufficientCreditsError(QoroJobError):
    """A Qoro job could not run because its billing account lacked credits."""

    status = JobStatus.INSUFFICIENT_CREDITS
    reason = "could not run because the billing account has insufficient credits"


class JobTimedOutError(QoroJobError):
    """A Qoro job exceeded its server-side execution deadline."""

    status = JobStatus.TIMED_OUT
    reason = "timed out during execution"


class UnknownJobStatusError(Exception):
    """The Qoro Service reported a job status this version of Divi does not know."""

    job_id: str
    """Identifier of the polled job."""

    status: object
    """The status as the Qoro Service reported it."""

    def __init__(self, job_id: str, status: object):
        self.job_id = job_id
        self.status = status
        super().__init__(
            f"Qoro job {job_id} reported status {status!r}, which this version of "
            "Divi does not know: the Qoro Service is newer than it. The job was not "
            "cancelled. Upgrade with `pip install --upgrade qoro-divi`."
        )
