# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for divi.backends._cancellation."""

import logging
import signal
import threading
from http import HTTPStatus

import pytest
import requests

from divi.backends import (
    AsyncJobBackend,
    ExecutionResult,
    JobFailedError,
    UnknownJobStatusError,
)
from divi.backends._cancellation import (
    _cancel_job_best_effort,
    _cancel_job_on_abort,
    _funnel_sigint_to,
    _require_async_backend,
)
from divi.exceptions import ExecutionCancelledError
from tests._helpers import exact_match, press_ctrl_c


class TestCancelJobBestEffort:
    """Tests for the helper that funnels in-flight async-job cancellation."""

    def test_calls_backend_cancel_for_async_backend_with_job_id(self, mocker):
        backend = mocker.Mock(spec=AsyncJobBackend)
        result = ExecutionResult(job_id="job_x")
        _cancel_job_best_effort(backend, result)
        backend.cancel_job.assert_called_once_with(result)

    def test_noop_for_sync_backend(self, mocker):
        sync_backend = mocker.Mock(spec=["cancel_job"])
        _cancel_job_best_effort(sync_backend, ExecutionResult(job_id="job_y"))
        sync_backend.cancel_job.assert_not_called()

    def test_noop_when_no_job_id(self, mocker):
        backend = mocker.Mock(spec=AsyncJobBackend)
        _cancel_job_best_effort(backend, ExecutionResult(results=[]))
        backend.cancel_job.assert_not_called()

    def test_warns_instead_of_raising_when_cancel_fails(self, mocker, caplog):
        backend = mocker.Mock(spec=AsyncJobBackend)
        backend.cancel_job.side_effect = RuntimeError("server says no")
        result = ExecutionResult(job_id="job_z")
        with caplog.at_level(logging.DEBUG, logger="divi.backends._cancellation"):
            _cancel_job_best_effort(backend, result)
        backend.cancel_job.assert_called_once_with(result)
        (record,) = caplog.records
        assert record.levelno == logging.WARNING
        assert record.getMessage() == "Could not cancel job job_z: server says no"

    def test_a_job_that_already_stopped_is_not_a_warning(self, mocker, caplog):
        backend = mocker.Mock(spec=AsyncJobBackend)
        conflict = requests.Response()
        conflict.status_code = HTTPStatus.CONFLICT
        backend.cancel_job.side_effect = requests.HTTPError(response=conflict)
        with caplog.at_level(logging.DEBUG, logger="divi.backends._cancellation"):
            _cancel_job_best_effort(backend, ExecutionResult(job_id="job_z"))
        (record,) = caplog.records
        assert record.levelno == logging.DEBUG


class TestFunnelSigintTo:
    """Tests for the SIGINT → cancellation-event funnel."""

    def test_noop_outside_main_thread(self, sigint_handler):
        """``signal.signal`` rejects non-main threads; the context manager
        must yield without installing a handler."""
        observed: dict = {}

        def runner():
            with _funnel_sigint_to(threading.Event()):
                observed["installed"] = signal.getsignal(signal.SIGINT)

        thread = threading.Thread(target=runner)
        thread.start()
        thread.join()
        assert observed["installed"] is sigint_handler

    def test_first_press_sets_the_event_and_second_raises(self, sigint_handler):
        event = threading.Event()
        with pytest.raises(KeyboardInterrupt):
            with _funnel_sigint_to(event):
                press_ctrl_c()
                assert event.is_set()
                press_ctrl_c()

        assert signal.getsignal(signal.SIGINT) is sigint_handler

    def test_restores_the_handler_after_a_single_press(self, sigint_handler):
        with _funnel_sigint_to(threading.Event()):
            press_ctrl_c()

        assert signal.getsignal(signal.SIGINT) is sigint_handler

    def test_defers_to_existing_non_default_handler(self, mocker, sigint_handler):
        custom = mocker.stub()
        signal.signal(signal.SIGINT, custom)
        with _funnel_sigint_to(threading.Event()):
            assert signal.getsignal(signal.SIGINT) is custom

    def test_keeps_a_handler_installed_inside_the_block(self, mocker, sigint_handler):
        custom = mocker.stub()
        with _funnel_sigint_to(threading.Event()):
            signal.signal(signal.SIGINT, custom)
        assert signal.getsignal(signal.SIGINT) is custom

    def test_runs_the_block_where_signals_cannot_be_installed(self, mocker):
        mocker.patch.object(signal, "signal", side_effect=ValueError)

        with pytest.raises(RuntimeError, match="block failed") as raised:
            with _funnel_sigint_to(threading.Event()):
                raise RuntimeError("block failed")

        assert raised.value.__context__ is None


class TestCancelJobOnAbort:
    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(RuntimeError("poll failed"), id="error"),
            pytest.param(ExecutionCancelledError("stop"), id="cancelled"),
            pytest.param(KeyboardInterrupt(), id="interrupt"),
        ],
    )
    def test_cancels_the_job_on_a_non_terminal_exit(self, mocker, error):
        backend = mocker.Mock(spec=AsyncJobBackend)
        result = ExecutionResult(job_id="job_x")

        with pytest.raises(type(error)):
            with _cancel_job_on_abort(backend, result):
                raise error

        backend.cancel_job.assert_called_once_with(result)

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(JobFailedError("job_x"), id="terminal"),
            pytest.param(UnknownJobStatusError("job_x", "NEWER_STATE"), id="unknown"),
        ],
    )
    def test_leaves_a_job_that_was_not_aborted_alone(self, mocker, error):
        backend = mocker.Mock(spec=AsyncJobBackend)

        with pytest.raises(type(error)):
            with _cancel_job_on_abort(backend, ExecutionResult(job_id="job_x")):
                raise error

        backend.cancel_job.assert_not_called()

    def test_does_not_cancel_when_the_block_succeeds(self, mocker):
        backend = mocker.Mock(spec=AsyncJobBackend)

        with _cancel_job_on_abort(backend, ExecutionResult(job_id="job_x")):
            pass

        backend.cancel_job.assert_not_called()


class TestRequireAsyncBackend:
    def test_returns_an_async_backend(self, async_backend):
        assert _require_async_backend(async_backend) is async_backend

    def test_rejects_a_backend_that_is_not_asynchronous(self, dummy_simulator):
        with pytest.raises(
            RuntimeError,
            match=exact_match(
                "Backend DummySimulator returned an ExecutionResult with a job_id "
                "but is not an AsyncJobBackend."
            ),
        ):
            _require_async_backend(dummy_simulator)
