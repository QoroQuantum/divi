# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from divi.backends._job_status import JobStatus
from divi.reporting._events import (
    AdvanceEvent,
    FinishEvent,
    PollingEvent,
    ProgressScope,
    RegisterEvent,
    ShowEvent,
    TerminalStatus,
    build_polling_event,
)


def test_register_keeps_progress_metadata():
    event = RegisterEvent(
        progress_key="batch-1",
        scope=ProgressScope.BATCH,
        label="Batch 1",
        total=12,
        visible=False,
        batch_color="cyan",
        program_keys=("program-1", "program-2"),
    )

    assert event.progress_key == "batch-1"
    assert event.scope is ProgressScope.BATCH
    assert event.label == "Batch 1"
    assert event.total == 12
    assert event.visible is False
    assert event.batch_color == "cyan"
    assert event.program_keys == ("program-1", "program-2")


def test_register_is_visible_by_default():
    event = RegisterEvent("p", ProgressScope.PROGRAM, "P", 1)

    assert event.visible is True


def test_show_keeps_an_explicit_empty_message_to_clear_a_phase():
    event = ShowEvent("program-1", "")

    assert event.message == ""


def test_polling_preserves_job_status_enum():
    event = build_polling_event(
        progress_key="program-1",
        job_id="abc-def",
        status=JobStatus.RUNNING,
        attempt=4,
        limit=None,
    )
    assert isinstance(event, PollingEvent)
    assert event.job_status is JobStatus.RUNNING
    assert event.poll_attempt == 4
    assert event.max_retries is None


@pytest.mark.parametrize(("attempt", "limit"), [(3, 3), (0, 0)])
def test_polling_accepts_an_attempt_equal_to_its_limit(attempt, limit):
    event = build_polling_event(
        "p", job_id="abc-def", status=JobStatus.RUNNING, attempt=attempt, limit=limit
    )

    assert event.poll_attempt == attempt
    assert event.max_retries == limit


def test_polling_normalizes_a_known_status_to_the_enum():
    event = build_polling_event(
        progress_key="program-1",
        job_id="abc-def",
        status="RUNNING",
        attempt=4,
        limit=None,
    )

    assert isinstance(event, PollingEvent)
    assert event.job_status is JobStatus.RUNNING


def test_polling_preserves_an_unknown_status_as_a_message():
    event = build_polling_event(
        progress_key="program-1",
        job_id="abc-def",
        status="BACKEND_SPECIFIC",
        attempt=4,
        limit=None,
    )

    assert isinstance(event, ShowEvent)
    assert event.message == (
        "Backend status BACKEND_SPECIFIC for job abc-def (attempt 4)"
    )


def test_finish_keeps_terminal_status_separate_from_job_status():
    event = FinishEvent(
        progress_key="program-1",
        status=TerminalStatus.FAILED,
        job_status=JobStatus.TIMED_OUT,
        detail="deadline exceeded",
    )
    assert event.status is TerminalStatus.FAILED
    assert event.job_status is JobStatus.TIMED_OUT
    assert event.detail == "deadline exceeded"


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (
            lambda: RegisterEvent("p", ProgressScope.PROGRAM, "P", total=-1),
            "total",
        ),
        (
            lambda: RegisterEvent(
                "p",
                ProgressScope.PROGRAM,
                "P",
                total=1,
                program_keys=("other",),
            ),
            "batch metadata",
        ),
        (lambda: AdvanceEvent("p", amount=0), "amount"),
        (
            lambda: build_polling_event(
                "p", job_id="", status=JobStatus.RUNNING, attempt=1, limit=3
            ),
            "job_id",
        ),
        (
            lambda: build_polling_event(
                "p", job_id="j", status=JobStatus.RUNNING, attempt=-1, limit=3
            ),
            "attempt",
        ),
        (
            lambda: build_polling_event(
                "p", job_id="j", status=JobStatus.RUNNING, attempt=1, limit=-1
            ),
            "limit",
        ),
        (
            lambda: build_polling_event(
                "p", job_id="j", status=JobStatus.RUNNING, attempt=4, limit=3
            ),
            "attempt",
        ),
    ],
)
def test_invalid_event_arguments_fail_at_construction(factory, match):
    with pytest.raises(ValueError, match=match):
        factory()
