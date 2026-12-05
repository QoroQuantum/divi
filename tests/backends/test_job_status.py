# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

from enum import StrEnum

import pytest

from divi.backends import (
    InsufficientCreditsError,
    JobCancelledError,
    JobErrorCode,
    JobFailedError,
    JobStatus,
    JobTimedOutError,
    QoroJobError,
)
from divi.backends._job_status import JobStatus as CanonicalJobStatus
from divi.backends.runners import JobStatus as RunnerJobStatus


def test_job_status_is_reexported_without_changing_identity():
    assert JobStatus is CanonicalJobStatus
    assert RunnerJobStatus is CanonicalJobStatus


def test_job_status_matches_api_contract():
    assert issubclass(JobStatus, StrEnum)
    assert {status.value for status in JobStatus} == {
        "PENDING",
        "SCHEDULED",
        "COMPLETED",
        "FAILED",
        "PAUSED",
        "RUNNING",
        "CANCELLED",
        "INSUFFICIENT_CREDITS",
        "TIMED_OUT",
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (JobStatus.RUNNING, JobStatus.RUNNING),
        ("RUNNING", JobStatus.RUNNING),
        ("BACKEND_SPECIFIC", None),
        (None, None),
    ],
)
def test_job_status_coerce_returns_known_status_or_none(value, expected):
    assert JobStatus.coerce(value) is expected


def test_job_error_code_matches_api_contract():
    assert issubclass(JobErrorCode, StrEnum)
    assert {code.value for code in JobErrorCode} == {
        "INVALID_INPUT",
        "BACKEND_REJECTED",
        "BACKEND_ERROR",
        "TIMEOUT",
        "INTERNAL",
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (JobErrorCode.BACKEND_REJECTED, JobErrorCode.BACKEND_REJECTED),
        ("BACKEND_REJECTED", JobErrorCode.BACKEND_REJECTED),
        ("NEWER_CODE", None),
        (None, None),
    ],
)
def test_job_error_code_coerce_returns_known_code_or_none(value, expected):
    assert JobErrorCode.coerce(value) is expected


@pytest.mark.parametrize(
    ("exception_type", "status"),
    [
        (JobFailedError, JobStatus.FAILED),
        (JobCancelledError, JobStatus.CANCELLED),
        (InsufficientCreditsError, JobStatus.INSUFFICIENT_CREDITS),
        (JobTimedOutError, JobStatus.TIMED_OUT),
    ],
)
def test_terminal_job_errors_are_tied_to_their_status(exception_type, status):
    error = exception_type("job-123")

    assert isinstance(error, QoroJobError)
    assert error.job_id == "job-123"
    assert error.status is status
    assert "job-123" in str(error)
    assert status in str(error)


def test_terminal_job_error_carries_the_services_reason():
    error = JobFailedError(
        "job-123", detail="1 of 2 circuits failed", code=JobErrorCode.BACKEND_ERROR
    )

    assert (error.detail, error.code) == (
        "1 of 2 circuits failed",
        JobErrorCode.BACKEND_ERROR,
    )
    assert str(error) == "Qoro job job-123 failed (FAILED). 1 of 2 circuits failed"


def test_terminal_job_error_without_a_reason_has_none():
    error = JobFailedError("job-123")

    assert (error.detail, error.code) == (None, None)
    assert str(error) == "Qoro job job-123 failed (FAILED)."
