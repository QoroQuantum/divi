# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import base64
import gzip
import inspect
import json
import logging
import pickle
import re
import signal
import threading
import warnings
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from threading import Event, Thread

import maestro
import numpy as np
import pytest
import requests
from qiskit.circuit import Parameter

import divi.backends.runners._qoro as _qoro_service
from divi.backends import (
    AsyncJobBackend,
    DeviceConfig,
    ExecutionResult,
    InsufficientCreditsError,
    JobCancelledError,
    JobConfig,
    JobErrorCode,
    JobFailedError,
    JobStatus,
    JobTimedOutError,
    JobType,
    MaestroConfig,
    QoroService,
    QPUSystem,
    SimulatorCluster,
    UnknownJobStatusError,
)
from divi.backends._pauli_serde import compress_ham_ops, compress_text
from divi.backends._saved_defaults import save_defaults
from divi.backends._shot_allocation import expand_shot_groups
from divi.backends._systems import (
    get_available_qpu_systems,
    get_available_simulator_clusters,
    get_qpu_system,
    get_simulator_cluster,
    parse_qpu_systems,
    parse_simulator_clusters,
    update_qpu_systems_cache,
    update_simulator_clusters_cache,
)
from divi.backends.runners._maestro_payload import maestro_config_to_payload
from divi.backends.runners._qoro import MaxRetriesReachedError
from divi.circuits._payloads import CircuitPayload
from divi.exceptions import (
    CircuitTooWideError,
    ExecutionCancelledError,
    VJPUnavailableError,
)
from tests._helpers import exact_match
from tests.backends._circuit_runner_contracts import (
    CONTRACT_TEST_SHOTS,
    QASM_MINIMAL,
    QASM_X_ON_FIRST_QUBIT,
    AsyncRunnerContractsBase,
)
from tests.backends._helpers import (
    UNMEASURED_QASM,
    VJP_COTANGENTS,
    build_qhist,
    build_qhist_envelope,
    build_unmeasured_message,
    create_failed_job,
    http_response,
    make_execution_result,
    make_mock_add_response,
    make_mock_init_response,
    make_mock_status_response,
    make_qasm_payload,
    make_vjp_payload,
    parametric_payload,
    patch_transport,
)

SAVED_DEFAULTS_HINT = (
    "Fix or remove it (divi-config-helper writes a new one), or pass "
    "use_saved_defaults=False."
)
_QASM_3Q_HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\n'
_SIMULATOR_TARGET = {"simulator_cluster": SimulatorCluster(name="qoro_maestro")}
_QPU_TARGET = {"qpu_system": QPUSystem(name="qpu")}

_PARAMETRIC_2Q_PAYLOAD = CircuitPayload(
    circuit=QASM_X_ON_FIRST_QUBIT.replace("x q[0]", "ry(theta_0) q[0]"),
    parameters=(Parameter("theta_0"),),
    parameter_sets=(("set0", (0.1,)), ("set1", (0.2,))),
)
_TWO_ROW_2Q_PAYLOAD = CircuitPayload(
    circuit=QASM_X_ON_FIRST_QUBIT,
    parameters=(),
    parameter_sets=(("r0", ()), ("r1", ())),
)
_ONE_ROW_3Q_PAYLOAD = CircuitPayload(
    circuit='OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[3];\ncreg c[3];\nmeasure q -> c;\n',
    parameters=(),
    parameter_sets=(("r2", ()),),
)

_LIVE_MAESTRO_CONFIG = MaestroConfig(
    max_bond_dimension=16,
    simulator_type="QCSim",
    simulation_type="MatrixProductState",
)
_CONFIG_GETTERS = (QoroService.get_maestro_config, QoroService.get_device_config)
_QPU_JOB_CONFIG = JobConfig(qpu_system=QPUSystem(name="hw", supports_expval=False))
_API = _qoro_service.API_URL
RESULTS_PAGE_SIZE = _qoro_service._RESULTS_PAGE_SIZE


def _init_payload(mock_make_request) -> dict:
    """The JSON body of the ``job/init/`` call a submission made."""
    _, called_kwargs = mock_make_request.call_args_list[0]
    return called_kwargs.get("json", {})


def _serve_job_results(mocker, service, pages, run_time=None, qpu_system_name=None):
    """Serve ``pages`` by offset with their total ``count``, plus ``run_time`` (if given) and ``qpu_system_name``."""
    total = sum(len(page["results"]) for page in pages)
    status = {"status": "COMPLETED"}
    if run_time is not None:
        status["run_time"] = run_time
    meta = {"qpu_system_name": qpu_system_name}

    def respond(_method, endpoint, **_kwargs):
        if endpoint.endswith("/status/"):
            body = status
        elif endpoint.endswith("/meta/"):
            body = meta
        else:
            offset = int(re.search(r"offset=(\d+)", endpoint).group(1))
            body = {"count": total} | pages[offset // RESULTS_PAGE_SIZE]
        return mocker.MagicMock(status_code=HTTPStatus.OK, json=lambda: body)

    return mocker.patch.object(service, "_make_request", side_effect=respond)


def _serve_rows(mocker, service, rows, *, page_size=RESULTS_PAGE_SIZE, count=None):
    """Serve ``rows`` in pages of ``page_size`` whatever the requested limit, declaring ``count`` (default: all rows)."""
    declared = len(rows) if count is None else count

    def respond(_method, endpoint, **_kwargs):
        if endpoint.endswith("/status/"):
            body = {"status": "COMPLETED"}
        else:
            offset = int(re.search(r"offset=(\d+)", endpoint).group(1))
            body = {"count": declared, "results": rows[offset : offset + page_size]}
        return mocker.MagicMock(status_code=HTTPStatus.OK, json=lambda: body)

    return mocker.patch.object(service, "_make_request", side_effect=respond)


def _qhist_row(label, n_bits, index):
    """A ``resultsV2`` row whose qhist histogram holds ``index`` three times."""
    return {
        "label": label,
        "results": build_qhist_envelope(build_qhist(n_bits, [(index, 3)])),
    }


def _mock_config_endpoint(mocker, service, response_data):
    return mocker.patch.object(
        service,
        "_make_request",
        return_value=mocker.MagicMock(
            status_code=HTTPStatus.OK, json=lambda: response_data
        ),
    )


class TestQoroJobStatusAPI:
    def test_single_poll_returns_a_known_nonterminal_status(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory(auth_token="test_token")
        response = mocker.Mock()
        response.json.return_value = {"status": "SCHEDULED"}
        mocker.patch.object(service, "_make_request", return_value=response)

        assert service.poll_job_status(make_execution_result()) is JobStatus.SCHEDULED

    def test_looping_poll_waits_through_every_nonterminal_status(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory(
            auth_token="test_token", max_retries=4, polling_interval=0
        )
        responses = []
        for status in ["PENDING", "SCHEDULED", "PAUSED", "COMPLETED"]:
            response = mocker.Mock()
            response.json.return_value = {"status": status}
            responses.append(response)
        mocker.patch.object(service, "_make_request", side_effect=responses)

        status = service.poll_job_status(
            make_execution_result(), loop_until_complete=True, verbose=False
        )

        assert status is JobStatus.COMPLETED

    @pytest.mark.parametrize(
        ("status", "exception_type"),
        [
            ("FAILED", JobFailedError),
            ("CANCELLED", JobCancelledError),
            ("INSUFFICIENT_CREDITS", InsufficientCreditsError),
            ("TIMED_OUT", JobTimedOutError),
        ],
    )
    def test_looping_poll_raises_the_terminal_status_error(
        self, mocker, qoro_service_factory, status, exception_type
    ):
        service = qoro_service_factory(auth_token="test_token")
        response = mocker.Mock()
        response.json.return_value = {"status": status}
        mocker.patch.object(service, "_make_request", return_value=response)
        execution_result = make_execution_result(job_id="failed-job")

        with pytest.raises(exception_type) as exc_info:
            service.poll_job_status(
                execution_result, loop_until_complete=True, verbose=False
            )

        assert exc_info.value.job_id == "failed-job"
        assert exc_info.value.status == JobStatus(status)

    @pytest.mark.parametrize("loop_until_complete", [False, True])
    def test_a_status_divi_does_not_know_raises_and_leaves_the_job_running(
        self, mocker, qoro_service_factory, loop_until_complete
    ):
        service = qoro_service_factory(auth_token="test_token")
        response = mocker.Mock()
        response.json.return_value = {"status": "NEWER_STATE"}
        mocker.patch.object(service, "_make_request", return_value=response)
        cancel_spy = mocker.patch.object(service, "cancel_job")

        with pytest.raises(
            UnknownJobStatusError,
            match=exact_match(
                "Qoro job new-job reported status 'NEWER_STATE', which this version "
                "of Divi does not know: the Qoro Service is newer than it. The job "
                "was not cancelled. Upgrade with `pip install --upgrade qoro-divi`."
            ),
        ) as exc_info:
            service.poll_job_status(
                make_execution_result(job_id="new-job"),
                loop_until_complete=loop_until_complete,
                verbose=False,
            )

        assert (exc_info.value.job_id, exc_info.value.status) == (
            "new-job",
            "NEWER_STATE",
        )
        cancel_spy.assert_not_called()

    @pytest.mark.parametrize(
        ("error", "code", "message"),
        [
            pytest.param(
                {"code": "BACKEND_ERROR", "message": "1 of 1 circuits failed; 7: boom"},
                JobErrorCode.BACKEND_ERROR,
                "Qoro job failed-job failed (FAILED). 1 of 1 circuits failed; 7: boom",
                id="with-reason",
            ),
            pytest.param(
                {"code": "NEWER_CODE", "message": "boom"},
                None,
                "Qoro job failed-job failed (FAILED). boom",
                id="unknown-code",
            ),
            pytest.param(
                None, None, "Qoro job failed-job failed (FAILED).", id="without-reason"
            ),
        ],
    )
    def test_terminal_status_error_carries_the_services_reason(
        self, mocker, qoro_service_factory, error, code, message
    ):
        service = qoro_service_factory(auth_token="test_token")
        response = mocker.Mock()
        response.json.return_value = {"status": "FAILED"} | (
            {"error": error} if error else {}
        )
        mocker.patch.object(service, "_make_request", return_value=response)

        with pytest.raises(JobFailedError) as exc_info:
            service.poll_job_status(
                make_execution_result(job_id="failed-job"),
                loop_until_complete=True,
                verbose=False,
            )

        assert exc_info.value.detail == (error or {}).get("message")
        assert exc_info.value.code is code
        assert str(exc_info.value) == message

    def test_capped_polling_makes_exactly_max_retries_requests(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory(max_retries=3, polling_interval=0)
        mock_request = mocker.patch.object(
            service,
            "_make_request",
            return_value=make_mock_status_response(mocker, JobStatus.RUNNING),
        )

        with pytest.raises(MaxRetriesReachedError) as exc_info:
            service.poll_job_status(
                make_execution_result("job_1"), loop_until_complete=True, verbose=False
            )

        assert [call.args for call in mock_request.call_args_list] == [
            *[("get", "job/job_1/status/")] * 3,
            ("post", "job/job_1/cancel/"),
        ]
        message = "Maximum retries reached: 3 retries attempted for job job_1"
        assert (exc_info.value.job_id, exc_info.value.retries) == ("job_1", 3)
        assert exc_info.value.message == message
        assert str(exc_info.value) == message

    def test_polling_defaults_to_unlimited_every_three_seconds(self):
        parameters = inspect.signature(QoroService.__init__).parameters

        assert parameters["max_retries"].default is None
        assert parameters["polling_interval"].default == 3.0

    def test_polling_settings_come_from_the_constructor(self, qoro_service_factory):
        service = qoro_service_factory(max_retries=5, polling_interval=0.5)

        assert isinstance(service, AsyncJobBackend)
        assert (service.max_retries, service.polling_interval) == (5, 0.5)

    def test_unlimited_polling_runs_until_terminal_under_an_infinite_cap(
        self, mocker, qoro_service_factory
    ):
        """With ``max_retries=None`` the loop never raises MaxRetriesReachedError,
        and the spinner shows the cap as infinite."""
        service = qoro_service_factory(max_retries=None, polling_interval=0)
        responses = [make_mock_status_response(mocker, JobStatus.RUNNING)] * 50
        responses.append(make_mock_status_response(mocker, JobStatus.COMPLETED))
        mocker.patch.object(service, "_make_request", side_effect=responses)
        console = mocker.patch(f"{_qoro_service.__name__}.Console")

        status = service.poll_job_status(
            make_execution_result(), loop_until_complete=True
        )

        assert status is JobStatus.COMPLETED
        spinner = console.return_value.status.return_value
        assert spinner.update.call_args.args[0].endswith("Polling attempt 50 / ∞")
        spinner.stop.assert_called_once_with()

    def test_polling_reports_each_attempt_and_status(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory(polling_interval=0)
        mocker.patch.object(
            service,
            "_make_request",
            side_effect=[
                make_mock_status_response(mocker, status)
                for status in (
                    JobStatus.RUNNING,
                    JobStatus.PENDING,
                    JobStatus.COMPLETED,
                )
            ],
        )
        progress_callback = mocker.MagicMock()

        service.poll_job_status(
            make_execution_result(),
            loop_until_complete=True,
            progress_callback=progress_callback,
        )

        assert progress_callback.call_args_list == [
            mocker.call(1, "RUNNING"),
            mocker.call(2, "PENDING"),
        ]

    def test_a_cancelled_event_stops_polling_before_any_request(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        mock_request = mocker.patch.object(service, "_make_request")
        event = Event()
        event.set()

        with pytest.raises(
            ExecutionCancelledError,
            match=exact_match("Polling cancelled for job job_1."),
        ):
            service.poll_job_status(
                make_execution_result("job_1"),
                loop_until_complete=True,
                cancellation_event=event,
                cancel_on_abort=False,
            )

        mock_request.assert_not_called()

    def test_ctrl_c_cancels_the_job_a_direct_caller_waits_on(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory(max_retries=10, polling_interval=0.01)
        cancel_spy = mocker.patch.object(service, "cancel_job")

        def press_ctrl_c(*args, **kwargs):
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            return make_mock_status_response(mocker, JobStatus.RUNNING)

        mocker.patch.object(service, "_make_request", side_effect=press_ctrl_c)

        result = make_execution_result()
        with pytest.raises(ExecutionCancelledError):
            service.poll_job_status(result, loop_until_complete=True)
        cancel_spy.assert_called_once_with(result)

    @pytest.mark.parametrize(
        ("cancellation_event", "cancel_on_abort", "cancels"),
        [
            (None, True, True),
            (Event(), True, True),
            (None, False, False),
            (Event(), False, False),
        ],
        ids=[
            "own-event-cancels",
            "caller-event-cancels",
            "own-event-caller-cleans-up",
            "caller-event-caller-cleans-up",
        ],
    )
    def test_a_failed_wait_cancels_the_job_only_when_asked_to(
        self,
        mocker,
        qoro_service_factory,
        cancellation_event,
        cancel_on_abort,
        cancels,
    ):
        service = qoro_service_factory()
        mocker.patch.object(service, "_make_request", side_effect=RuntimeError("down"))
        cancel_spy = mocker.patch.object(service, "cancel_job")

        with pytest.raises(RuntimeError, match="down"):
            service.poll_job_status(
                make_execution_result(),
                loop_until_complete=True,
                cancellation_event=cancellation_event,
                cancel_on_abort=cancel_on_abort,
            )

        assert cancel_spy.called is cancels

    def test_ctrl_c_ends_the_wait_without_cancelling_when_the_caller_cleans_up(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory(max_retries=10, polling_interval=0.01)
        cancel_spy = mocker.patch.object(service, "cancel_job")

        def press_ctrl_c(*args, **kwargs):
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            return make_mock_status_response(mocker, JobStatus.RUNNING)

        mocker.patch.object(service, "_make_request", side_effect=press_ctrl_c)

        with pytest.raises(ExecutionCancelledError):
            service.poll_job_status(
                make_execution_result(), loop_until_complete=True, cancel_on_abort=False
            )
        cancel_spy.assert_not_called()

    def test_the_cancellation_event_interrupts_the_sleep(
        self, mocker, qoro_service_factory
    ):
        """Setting the event must wake the loop and raise
        ``ExecutionCancelledError`` rather than wait out ``polling_interval``,
        which is long enough here to outlast the join timeout."""
        service = qoro_service_factory(max_retries=10, polling_interval=5.0)
        polled = Event()

        def report_running(*args, **kwargs):
            polled.set()
            return make_mock_status_response(mocker, JobStatus.RUNNING)

        mocker.patch.object(service, "_make_request", side_effect=report_running)

        cancel_event = Event()
        captured: dict = {}

        def _runner():
            try:
                service.poll_job_status(
                    make_execution_result(),
                    loop_until_complete=True,
                    cancellation_event=cancel_event,
                )
            except ExecutionCancelledError as exc:
                captured["exc"] = exc
            except BaseException as exc:  # noqa: BLE001 - capture for assertion
                captured["unexpected"] = exc

        t = Thread(target=_runner)
        t.start()

        assert polled.wait(timeout=2)
        cancel_event.set()

        t.join(timeout=2)
        assert not t.is_alive(), "poll_job_status did not honor cancellation_event"
        assert "unexpected" not in captured, captured.get("unexpected")
        assert isinstance(captured.get("exc"), ExecutionCancelledError)

    @pytest.mark.parametrize(
        "reported, cancelled",
        [(JobStatus.CANCELLED, True), (JobStatus.COMPLETED, False)],
        ids=["cancelled-response", "completed-response"],
    )
    def test_a_cancel_during_the_request_yields_to_a_completed_job(
        self, mocker, qoro_service_factory, reported, cancelled
    ):
        """A local cancel during the in-flight request stays cooperative
        cancellation, unless the response confirms the job already completed."""
        service = qoro_service_factory()
        cancel_event = Event()

        def cancel_during_request(*args, **kwargs):
            cancel_event.set()
            return make_mock_status_response(mocker, reported)

        mocker.patch.object(service, "_make_request", side_effect=cancel_during_request)

        def poll():
            return service.poll_job_status(
                make_execution_result(),
                loop_until_complete=True,
                cancellation_event=cancel_event,
            )

        if cancelled:
            with pytest.raises(ExecutionCancelledError):
                poll()
        else:
            assert poll() is JobStatus.COMPLETED


def make_vjp_transport(
    mocker, status=JobStatus.COMPLETED, metadata=None, n_rows=2, error=None
):
    """A ``_make_request`` stand-in for a job whose first ``n_rows`` rows each
    report the gradient ``[±1, ±3]`` over their gate angles, or ``metadata``
    instead; a terminal ``status`` reports ``error``."""
    rows = [
        {
            "label": f"row_{i}",
            "results": {"ZZ": 0.5, "XI": 0.25},
            "metadata": (
                {"vjp": [sign * 1.0, sign * 3.0]} if metadata is None else metadata
            ),
        }
        for i, sign in enumerate((1, -1)[:n_rows])
    ]
    status_body = {"status": status.value, "run_time": 0.5}
    if error is not None:
        status_body["error"] = error

    def respond(method, path, **kwargs):
        if path == "job/init/":
            return make_mock_init_response(mocker)
        if path.endswith("add_circuits/"):
            return make_mock_add_response(mocker)
        if "resultsV2" in path:
            return mocker.MagicMock(
                json=lambda: {"count": len(rows), "results": rows, "next": None}
            )
        return mocker.MagicMock(json=lambda: status_body)

    return respond


class TestQoroServiceMock:
    """Test suite for QoroService with mocked dependencies."""

    # --- Tests for initialization ---

    def test_initialization_without_api_key_and_no_env_file(self, mocker, monkeypatch):
        """Test initialization without API key, no .env, and no os.environ."""
        mock_dotenv = mocker.patch("divi.backends.runners._qoro.dotenv_values")
        mock_dotenv.return_value = {}
        monkeypatch.delenv("QORO_API_KEY", raising=False)

        mocker.patch.object(QoroService, "fetch_qpu_systems", return_value=[])
        mocker.patch.object(QoroService, "fetch_simulator_clusters", return_value=[])
        with pytest.raises(
            ValueError,
            match="Qoro API key not provided nor found in the QORO_API_KEY "
            "environment variable or a .env file",
        ):
            QoroService(auth_token=None)

    @pytest.mark.parametrize(
        "dotenv, environ, auth_token, expected",
        [
            pytest.param(
                {"QORO_API_KEY": "env_api_key"}, {}, None, "env_api_key", id="dotenv"
            ),
            pytest.param(
                {}, {"QORO_API_KEY": "os_env_key"}, None, "os_env_key", id="os-environ"
            ),
            pytest.param(
                {"QORO_API_KEY": "env_api_key"},
                {"QORO_API_KEY": "os_env_key"},
                None,
                "os_env_key",
                id="os-environ-wins",
            ),
            pytest.param(
                {"QORO_API_KEY": "env_api_key"},
                {"QORO_API_KEY": "os_env_key"},
                "explicit_key",
                "explicit_key",
                id="explicit-token-wins",
            ),
        ],
    )
    def test_api_key_source(
        self,
        mocker,
        monkeypatch,
        qoro_service_factory,
        dotenv,
        environ,
        auth_token,
        expected,
    ):
        """An explicit token beats os.environ, which beats .env."""
        mocker.patch("divi.backends.runners._qoro.dotenv_values", return_value=dotenv)
        monkeypatch.delenv("QORO_API_KEY", raising=False)
        mocker.patch.dict("os.environ", environ)

        service = qoro_service_factory(auth_token=auth_token)
        assert service.auth_token == f"Bearer {expected}"

    def test_qoro_service_init_defaults_with_warning(self, qoro_service_factory):
        """Tests that QoroService defaults to qoro_maestro simulator cluster with a warning."""
        with pytest.warns(match="No simulator_cluster or qpu_system specified"):
            service = qoro_service_factory(job_config=JobConfig(shots=1000))
        assert service.job_config.simulator_cluster.name == "qoro_maestro"

    # --- Tests for core functionality ---

    @pytest.mark.parametrize(
        "method, kwargs, extra_headers",
        [
            pytest.param("get", {}, {}, id="get"),
            pytest.param(
                "get",
                {"headers": {"Custom": "Header"}},
                {"Custom": "Header"},
                id="custom-headers-merged",
            ),
        ],
    )
    def test_make_request_builds_url_and_headers(
        self, mocker, qoro_service_factory, method, kwargs, extra_headers
    ):
        service = qoro_service_factory(auth_token="test_token")
        mock_request, _ = patch_transport(
            mocker, session=[mocker.MagicMock(status_code=200, url=f"{_API}/test")]
        )

        service._make_request(method, "test", **kwargs)

        sent = {key: value for key, value in kwargs.items() if key != "headers"}
        mock_request.assert_called_once_with(
            method,
            f"{_API}/test",
            headers={
                "Authorization": "Bearer test_token",
                "User-Agent": _qoro_service.USER_AGENT,
                **extra_headers,
            },
            **sent,
        )

    def test_user_agent_identifies_divi_python_and_requests(self):
        """User-Agent names divi, its version, Python and python-requests."""
        version = re.escape(metadata.version("qoro-divi"))
        assert re.fullmatch(
            rf"divi/{version} \(python=\d+\.\d+\.\d+\) python-requests/\S+",
            _qoro_service.USER_AGENT,
        )

    def test_fetch_qpu_systems(self, mocker, qoro_service_factory):
        """Fetched systems are parsed and become resolvable by name."""
        mock_json_data = [
            {
                "name": "test_qpu",
                "qpus": [
                    {
                        "nickname": "qpu1",
                        "q_bits": 5,
                        "status": "active",
                        "system_kind": "superconducting",
                    },
                    {
                        "nickname": "qpu2",
                        "q_bits": 7,
                        "status": "active",
                        "system_kind": "trapped_ion",
                    },
                ],
            }
        ]

        service = qoro_service_factory()
        _mock_config_endpoint(mocker, service, mock_json_data)

        result = service.fetch_qpu_systems()

        assert result == parse_qpu_systems(mock_json_data)
        assert [qpu.nickname for qpu in result[0].qpus] == ["qpu1", "qpu2"]
        assert get_qpu_system("test_qpu") == result[0]

    def test_update_qpu_systems_cache(self):
        """Test that the cache is correctly updated, including special handling."""
        systems = [
            QPUSystem(name="system1"),
            QPUSystem(name="qoro_maestro", supports_expval=False),
        ]
        update_qpu_systems_cache(systems)

        cached_systems = get_available_qpu_systems()
        assert len(cached_systems) == 2

        # Verify that `supports_expval` was correctly updated for `qoro_maestro`
        maestro = get_qpu_system("qoro_maestro")
        assert maestro.supports_expval is True

        # Verify that other systems were not affected
        system1 = get_qpu_system("system1")
        assert system1.supports_expval is False

    def test_get_qpu_system(self):
        """Test get_qpu_system functionality with caching."""
        update_qpu_systems_cache([])
        with pytest.raises(
            ValueError,
            match=exact_match(
                "QPU system 'system1' is not in the cache, which holds []. "
                "Call `QoroService.fetch_qpu_systems()` to refresh it."
            ),
        ):
            get_qpu_system("system1")

        update_qpu_systems_cache([QPUSystem(name="system2"), QPUSystem(name="system1")])
        assert get_qpu_system("system1").name == "system1"

        with pytest.raises(
            ValueError,
            match=exact_match(
                "QPU system 'system3' is not in the cache, which holds "
                "['system1', 'system2']. "
                "Call `QoroService.fetch_qpu_systems()` to refresh it."
            ),
        ):
            get_qpu_system("system3")

    def test_fetch_simulator_clusters(self, mocker, qoro_service_factory):
        """Test fetch_simulator_clusters."""
        mock_json_data = [
            {"name": "qoro_maestro", "minimum_tier": "FREE"},
            {"name": "gpu_cluster", "minimum_tier": "PRO"},
        ]

        service = qoro_service_factory()

        mock_response = mocker.MagicMock()
        mock_response.json.return_value = mock_json_data
        mocker.patch.object(service, "_make_request", return_value=mock_response)
        mock_update_cache = mocker.patch.object(
            _qoro_service, "update_simulator_clusters_cache"
        )

        result = service.fetch_simulator_clusters()
        assert len(result) == 2
        assert result[0].name == "qoro_maestro"
        assert result[1].minimum_tier == "PRO"
        mock_update_cache.assert_called_once_with(result)

    def test_fetch_vendor_blueprints(self, mocker, qoro_service_factory):
        """Test fetch_vendor_blueprints returns the payload keyed by vendor."""
        mock_json_data = {
            "ibm": {
                "label": "IBM",
                "credentials": [
                    {
                        "name": "IBM_TOKEN",
                        "kind": "text",
                        "required": True,
                        "secret": True,
                        "choices": [],
                        "default": None,
                    }
                ],
                "device": [
                    {
                        "name": "TRANSPILE_OPTIMIZATION_LEVEL",
                        "kind": "number",
                        "required": False,
                        "secret": False,
                        "choices": [],
                        "default": 2,
                    },
                    {
                        "name": "TWIRLING_ENABLE_GATES",
                        "kind": "toggle",
                        "required": False,
                        "secret": False,
                        "choices": ["true", "false"],
                        "default": "false",
                        # Not one of the documented five: the reshape must pass
                        # unrecognised spec fields through untouched.
                        "help_text": "Enable Pauli twirling.",
                    },
                ],
            },
            "braket": {"label": "BRAKET", "credentials": [], "device": []},
        }

        service = qoro_service_factory()

        mock_response = mocker.MagicMock()
        mock_response.json.return_value = mock_json_data
        mock_request = mocker.patch.object(
            service, "_make_request", return_value=mock_response
        )

        result = service.fetch_vendor_blueprints()

        mock_request.assert_called_once_with(
            "get", "vendor-config-blueprint/", timeout=10
        )
        assert result == {
            "ibm": {
                "label": "IBM",
                "credentials": {
                    "IBM_TOKEN": {
                        "kind": "text",
                        "required": True,
                        "secret": True,
                        "choices": [],
                        "default": None,
                    }
                },
                "device": {
                    "TRANSPILE_OPTIMIZATION_LEVEL": {
                        "kind": "number",
                        "required": False,
                        "secret": False,
                        "choices": [],
                        "default": 2,
                    },
                    "TWIRLING_ENABLE_GATES": {
                        "kind": "toggle",
                        "required": False,
                        "secret": False,
                        "choices": ["true", "false"],
                        "default": "false",
                        "help_text": "Enable Pauli twirling.",
                    },
                },
            },
            "braket": {"label": "BRAKET", "credentials": {}, "device": {}},
        }

    def test_parse_simulator_clusters(self):
        """Test parse_simulator_clusters handles various JSON shapes."""
        clusters = parse_simulator_clusters(
            [
                {"name": "c1", "minimum_tier": "PRO"},
                {"name": "c2"},  # optional fields should default
            ]
        )
        assert clusters == [
            SimulatorCluster(name="c1", minimum_tier="PRO"),
            SimulatorCluster(name="c2", minimum_tier="FREE"),
        ]

    @pytest.mark.parametrize(
        "parse, payload",
        [
            (parse_qpu_systems, {"name": "s", "access_level": "PUBLIC"}),
            (parse_simulator_clusters, {"name": "c", "access_level": "PUBLIC"}),
        ],
        ids=["qpu_system", "simulator_cluster"],
    )
    def test_the_retired_access_level_is_not_a_field(self, parse, payload):
        (target,) = parse([payload])

        assert not hasattr(target, "access_level")

    def test_update_simulator_clusters_cache(self):
        """Test that the simulator clusters cache is correctly updated."""
        clusters = [
            SimulatorCluster(name="cluster1"),
            SimulatorCluster(name="cluster2", minimum_tier="PRO"),
        ]
        update_simulator_clusters_cache(clusters)

        cached = get_available_simulator_clusters()
        assert len(cached) == 2

        c1 = get_simulator_cluster("cluster1")
        assert c1.name == "cluster1"
        assert c1.supports_expval is True

    def test_get_simulator_cluster(self):
        """Test get_simulator_cluster functionality with caching."""
        update_simulator_clusters_cache([])
        with pytest.raises(
            ValueError,
            match=exact_match(
                "Simulator cluster 'cluster1' is not in the cache, which holds []. "
                "Call `QoroService.fetch_simulator_clusters()` to refresh it."
            ),
        ):
            get_simulator_cluster("cluster1")

        update_simulator_clusters_cache([SimulatorCluster(name="cluster1")])
        assert get_simulator_cluster("cluster1").name == "cluster1"

        with pytest.raises(
            ValueError,
            match=exact_match(
                "Simulator cluster 'missing' is not in the cache, which holds "
                "['cluster1']. "
                "Call `QoroService.fetch_simulator_clusters()` to refresh it."
            ),
        ):
            get_simulator_cluster("missing")

    # --- Tests for test_connection ---

    def test_fail_submit_circuits(self, mocker, circuits, qoro_service_factory):
        """Tests that submitting circuits with an invalid token raises an HTTPError."""
        service = qoro_service_factory(auth_token="invalid_token")
        patch_transport(
            mocker,
            plain=[
                http_response(
                    mocker,
                    HTTPStatus.UNAUTHORIZED,
                    body={"detail": "Invalid token."},
                    reason="Unauthorized",
                )
            ],
        )
        with pytest.raises(requests.exceptions.HTTPError, match="401 Unauthorized"):
            service.submit_circuits(circuits)

    def test_service_connection_test_mock(self, mocker, qoro_service_factory):
        """Tests the connection test functionality with a mock."""
        qoro_service_mock = qoro_service_factory()
        # Test for failure
        mock_response_fail = mocker.MagicMock()
        mock_response_fail.status_code = 401
        mock_response_fail.reason = "Unauthorized"
        mocker.patch.object(
            qoro_service_mock,
            "_make_request",
            side_effect=requests.exceptions.HTTPError("401: Unauthorized"),
        )

        with pytest.raises(requests.exceptions.HTTPError, match="401: Unauthorized"):
            qoro_service_mock.test_connection()

        # Test for success
        mock_response_success = mocker.MagicMock()
        mock_response_success.status_code = 200
        mocker.patch.object(
            qoro_service_mock, "_make_request", return_value=mock_response_success
        )

        response = qoro_service_mock.test_connection()
        assert response.status_code == 200

    # --- Tests for submit_circuits ---

    def test_submit_circuits_single_chunk(self, submit_circuits_mock):
        """Test submitting circuits in a single chunk."""
        qoro_service_mock, mock_make_request = submit_circuits_mock
        result = qoro_service_mock.submit_circuits({"circuit_1": QASM_MINIMAL})

        assert isinstance(result, ExecutionResult)
        assert result.job_id == "mock_job_id"
        assert result.results is None
        assert mock_make_request.call_count == 2
        # Check init call
        init_call = mock_make_request.call_args_list[0]
        assert init_call.args == ("post", "job/init/")
        assert init_call.kwargs["timeout"] == 100
        # Check add_circuits call
        add_circuits_call = mock_make_request.call_args_list[1]
        assert add_circuits_call.args == ("post", "job/mock_job_id/add_circuits/")
        assert add_circuits_call.kwargs["json"]["finalized"] == "true"

    def test_submit_circuits_multiple_chunks(
        self, mocker, qoro_service_factory, submit_circuits_mock
    ):
        """Test submitting circuits that are split into multiple chunks."""
        qoro_service_mock = qoro_service_factory()
        _, mock_make_request = submit_circuits_mock
        mocker.patch.object(qoro_service_mock, "_make_request", new=mock_make_request)
        _cap_circuits_per_request(mocker, 1)

        result = qoro_service_mock.submit_circuits(
            {"circuit_1": QASM_MINIMAL, "circuit_2": QASM_MINIMAL}
        )

        assert isinstance(result, ExecutionResult)
        assert result.job_id == "mock_job_id"
        assert result.backend_jobs == 2
        assert mock_make_request.call_count == 3  # 1 for init, 2 for add_circuits

        # Check that the first add_circuits call is not finalized
        first_add_payload = mock_make_request.call_args_list[1].kwargs["json"]
        assert first_add_payload["finalized"] == "false"

        # Check that the second (last) add_circuits call is finalized
        second_add_payload = mock_make_request.call_args_list[2].kwargs["json"]
        assert second_add_payload["finalized"] == "true"

    def test_submit_circuits_with_custom_options(self, submit_circuits_mock):
        """Circuits without ham_ops run as an EXECUTE job under the given tag."""
        qoro_service_mock, mock_make_request = submit_circuits_mock
        qoro_service_mock.submit_circuits(
            {"c1": QASM_MINIMAL},
            job_config=qoro_service_mock.job_config.override(tag="my_custom_tag"),
        )

        # The parameters should be in the first (init) call
        _, called_kwargs = mock_make_request.call_args_list[0]
        payload = called_kwargs.get("json", {})
        assert payload.get("tag") == "my_custom_tag"
        assert payload.get("job_type") == JobType.EXECUTE.value

    def test_simulator_submission_sends_its_maestro_config(self, submit_circuits_mock):
        qoro_service_mock, mock_make_request = submit_circuits_mock
        maestro_config = MaestroConfig(max_bond_dimension=64)
        qoro_service_mock.submit_circuits(
            {"c1": QASM_MINIMAL}, maestro_config=maestro_config
        )

        payload = _init_payload(mock_make_request)
        assert payload["maestro_config"] == maestro_config_to_payload(maestro_config)
        assert "device_config" not in payload

    def test_qpu_submission_sends_its_device_config_and_skips_the_default(
        self, submit_circuits_mock
    ):
        """A service-wide Maestro default must not leak into hardware jobs."""
        qoro_service_mock, mock_make_request = submit_circuits_mock
        qoro_service_mock.maestro_config = MaestroConfig(max_bond_dimension=64)
        qoro_service_mock.submit_circuits(
            {"c1": QASM_MINIMAL},
            device_config=DeviceConfig(
                transpile_optimization_level=2, use_mitigation=True
            ),
            job_config=_QPU_JOB_CONFIG,
        )

        payload = _init_payload(mock_make_request)
        assert payload["device_config"] == {
            "TRANSPILE_OPTIMIZATION_LEVEL": 2,
            "USE_MITIGATION": True,
        }
        assert "maestro_config" not in payload

    def test_the_service_device_config_applies_to_qpu_jobs_only(
        self, submit_circuits_mock
    ):
        service, mock_request = submit_circuits_mock
        service.device_config = DeviceConfig(transpile_optimization_level=2)

        service.submit_circuits({"c1": QASM_MINIMAL}, job_config=_QPU_JOB_CONFIG)
        assert _init_payload(mock_request)["device_config"] == {
            "TRANSPILE_OPTIMIZATION_LEVEL": 2
        }

    def test_the_service_device_config_is_skipped_for_simulator_jobs(
        self, submit_circuits_mock
    ):
        service, mock_request = submit_circuits_mock
        service.device_config = DeviceConfig(transpile_optimization_level=2)

        service.submit_circuits({"c1": QASM_MINIMAL})
        assert "device_config" not in _init_payload(mock_request)

    def test_a_per_call_device_config_replaces_the_default(self, submit_circuits_mock):
        service, mock_request = submit_circuits_mock
        service.device_config = DeviceConfig(transpile_optimization_level=2)

        service.submit_circuits(
            {"c1": QASM_MINIMAL},
            device_config=DeviceConfig(use_mitigation=True),
            job_config=_QPU_JOB_CONFIG,
        )
        assert _init_payload(mock_request)["device_config"] == {"USE_MITIGATION": True}

    def test_a_non_device_config_default_is_refused(self, qoro_service_factory):
        with pytest.raises(TypeError, match="must be a DeviceConfig"):
            qoro_service_factory(device_config={"transpile_optimization_level": 2})

    def test_a_refused_device_config_stops_at_job_init(self, submit_circuits_mock):
        """The service validates device options: nothing is sent before job/init or after its refusal."""
        service, mock_request = submit_circuits_mock
        mock_request.side_effect = requests.exceptions.HTTPError("400 Bad Request")

        with pytest.raises(requests.exceptions.HTTPError):
            service.submit_circuits(
                {"c1": QASM_MINIMAL},
                device_config=DeviceConfig(transpilation_level=2),
                job_config=_QPU_JOB_CONFIG,
            )

        mock_request.assert_called_once()
        assert mock_request.call_args.args == ("post", "job/init/")

    def test_submission_without_configs_sends_neither(self, submit_circuits_mock):
        qoro_service_mock, mock_make_request = submit_circuits_mock
        qoro_service_mock.submit_circuits({"c1": QASM_MINIMAL})

        payload = _init_payload(mock_make_request)
        assert "maestro_config" not in payload
        assert "device_config" not in payload

    @pytest.mark.parametrize(
        "submit_kwargs, match",
        [
            (
                {
                    "maestro_config": MaestroConfig(),
                    "job_config": _QPU_JOB_CONFIG,
                },
                "applies to simulator targets",
            ),
            ({"device_config": DeviceConfig()}, "applies to QPU targets"),
        ],
        ids=["maestro-on-qpu", "device-on-simulator"],
    )
    def test_a_config_for_the_other_target_is_rejected(
        self, submit_circuits_mock, submit_kwargs, match
    ):
        qoro_service_mock, mock_make_request = submit_circuits_mock
        with pytest.raises(ValueError, match=match):
            qoro_service_mock.submit_circuits({"c1": QASM_MINIMAL}, **submit_kwargs)
        mock_make_request.assert_not_called()

    # --- Tests for job_config / maestro_config setters ---

    @pytest.mark.parametrize(
        "target_kwargs, force_sampling, expected",
        [
            pytest.param(
                {"simulator_cluster": SimulatorCluster(name="s", supports_expval=True)},
                False,
                True,
                id="sim_expval_no_force",
            ),
            pytest.param(
                {"simulator_cluster": SimulatorCluster(name="s", supports_expval=True)},
                True,
                False,
                id="sim_expval_force_sampling",
            ),
            pytest.param(
                {
                    "simulator_cluster": SimulatorCluster(
                        name="s", supports_expval=False
                    )
                },
                False,
                False,
                id="sim_no_expval_no_force",
            ),
            pytest.param(
                {"qpu_system": QPUSystem(name="q", supports_expval=True)},
                False,
                True,
                id="qpu_expval_no_force",
            ),
            pytest.param(
                {"qpu_system": QPUSystem(name="q", supports_expval=True)},
                True,
                False,
                id="qpu_expval_force_sampling",
            ),
            pytest.param(
                {"qpu_system": QPUSystem(name="q", supports_expval=False)},
                False,
                False,
                id="qpu_no_expval_no_force",
            ),
        ],
    )
    def test_supports_expval_with_target_and_force_sampling_combos(
        self, qoro_service_factory, target_kwargs, force_sampling, expected
    ):
        """supports_expval is target.supports_expval AND NOT force_sampling."""
        service = qoro_service_factory()
        service.job_config = JobConfig(
            shots=1000, force_sampling=force_sampling, **target_kwargs
        )
        assert service.supports_expval is expected

    def test_set_job_config_resolves_string_qpu(self, qoro_service_factory):
        """Setting job_config with a string qpu_system resolves it to QPUSystem."""
        service = qoro_service_factory()
        update_qpu_systems_cache([QPUSystem(name="qoro_maestro", supports_expval=True)])
        service.job_config = JobConfig(shots=100, qpu_system="qoro_maestro")
        assert isinstance(service.job_config.qpu_system, QPUSystem)
        assert service.job_config.qpu_system.name == "qoro_maestro"

    def test_set_job_config_resolves_string_simulator_cluster(
        self, qoro_service_factory
    ):
        """Setting job_config with a string simulator_cluster resolves it."""
        service = qoro_service_factory()
        update_simulator_clusters_cache([SimulatorCluster(name="qoro_maestro")])
        service.job_config = JobConfig(shots=100, simulator_cluster="qoro_maestro")
        assert isinstance(service.job_config.simulator_cluster, SimulatorCluster)
        assert service.job_config.simulator_cluster.name == "qoro_maestro"

    def test_set_job_config_defaults_no_target(self, qoro_service_factory):
        """Setting job_config with no target defaults with a warning."""
        service = qoro_service_factory()

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            service.job_config = JobConfig(shots=500)
            assert len(w) == 1
            assert "Defaulting to" in str(w[0].message)
        assert isinstance(service.job_config.simulator_cluster, SimulatorCluster)

    def test_shots_follow_the_job_config(self, qoro_service_factory):
        service = qoro_service_factory()
        service.job_config = service.job_config.override(shots=2000)
        assert service.shots == 2000

    def test_a_non_job_config_is_refused(self, qoro_service_factory):
        service = qoro_service_factory()
        with pytest.raises(TypeError, match="must be a JobConfig"):
            service.job_config = None

    @pytest.mark.parametrize(
        "job_config, match",
        [
            (
                JobConfig(
                    simulator_cluster=SimulatorCluster(
                        name="qoro_maestro", supports_expval=True
                    ),
                    force_sampling=True,
                ),
                "force_sampling=True",
            ),
            (_QPU_JOB_CONFIG, "'hw' does not estimate expectation values"),
        ],
        ids=["force-sampling", "sampling-only-target"],
    )
    def test_ham_ops_on_a_job_that_cannot_estimate_is_refused(
        self, submit_circuits_mock, job_config, match
    ):
        service, mock_request = submit_circuits_mock
        with pytest.raises(ValueError, match=match):
            service.submit_circuits({"c1": "qasm"}, ham_ops="Z", job_config=job_config)
        mock_request.assert_not_called()

    def test_a_simulator_config_default_is_refused(self, qoro_service_factory):
        with pytest.raises(TypeError, match="from_simulator_config"):
            qoro_service_factory(maestro_config=maestro.SimulatorConfig())

    def test_a_simulator_config_override_is_refused(self, submit_circuits_mock):
        service, _ = submit_circuits_mock
        with pytest.raises(TypeError, match="from_simulator_config"):
            service.submit_circuits(
                {"c1": QASM_MINIMAL}, maestro_config=maestro.SimulatorConfig()
            )

    def _submit_on(self, mocker, service, **submit_kwargs) -> dict:
        """Submit one circuit against a mocked API; return the init payload."""
        mocker.patch(f"{_qoro_service.__name__}.validate_qasm")
        mock_init_resp = mocker.MagicMock(status_code=HTTPStatus.CREATED)
        mock_init_resp.json.return_value = {"job_id": "test_id"}
        mock_req = mocker.patch.object(
            service,
            "_make_request",
            side_effect=[mock_init_resp, mocker.MagicMock(status_code=HTTPStatus.OK)],
        )
        service.submit_circuits({"c1": QASM_MINIMAL}, **submit_kwargs)
        return _init_payload(mock_req)

    def test_submit_uses_default_maestro_config(self, mocker, qoro_service_factory):
        default = MaestroConfig(max_bond_dimension=128, simulator_type="QCSim")
        service = qoro_service_factory(maestro_config=default)

        payload = self._submit_on(mocker, service)
        assert payload["maestro_config"] == maestro_config_to_payload(default)

    def test_a_per_call_maestro_config_replaces_the_default(
        self, mocker, qoro_service_factory
    ):
        default = MaestroConfig(max_bond_dimension=128, simulator_type="QiskitAer")
        service = qoro_service_factory(maestro_config=default)
        per_call = MaestroConfig(max_bond_dimension=256)

        payload = self._submit_on(mocker, service, maestro_config=per_call)
        assert payload["maestro_config"] == maestro_config_to_payload(per_call)

    def test_submit_circuits_with_packing_override(self, submit_circuits_mock):
        """Test submitting circuits with circuit packing override."""
        qoro_service_mock, mock_make_request = submit_circuits_mock
        circuits = {"circuit_1": QASM_MINIMAL}
        qoro_service_mock.submit_circuits(
            circuits,
            job_config=qoro_service_mock.job_config.override(use_circuit_packing=True),
        )
        _, called_kwargs = mock_make_request.call_args_list[0]
        assert called_kwargs.get("json", {}).get("use_packing") is True

    def test_submit_circuits_with_job_config_override(
        self, mocker, qoro_service_factory
    ):
        """A per-call job_config's shots reach the add_circuits payload."""
        # Create a service with default config
        service_with_default = qoro_service_factory(
            auth_token="test_token", max_retries=3, polling_interval=0.01
        )

        mocker.patch(f"{_qoro_service.__name__}.validate_qasm")
        mock_make_request = mocker.patch.object(
            service_with_default,
            "_make_request",
            side_effect=[
                make_mock_init_response(mocker),
                make_mock_add_response(mocker),
            ],
        )

        # Override shots in submit_circuits
        service_with_default.submit_circuits(
            {"circuit_1": QASM_MINIMAL},
            job_config=service_with_default.job_config.override(shots=2000),
        )

        # Verify init payload is minimal (no shots/ham_ops)
        _, init_kwargs = mock_make_request.call_args_list[0]
        assert "shots" not in init_kwargs.get("json", {})
        assert "observables" not in init_kwargs.get("json", {})

        # Verify add_circuits payload includes shots
        _, add_kwargs = mock_make_request.call_args_list[1]
        assert add_kwargs.get("json", {}).get("shots") == 2000

    @pytest.mark.parametrize(
        "target, cache, sent_key, absent_key",
        [
            pytest.param(
                {"qpu_system": QPUSystem(name="override_qpu")},
                None,
                ("qpu_system_name", "override_qpu"),
                "simulator_cluster",
                id="qpu-object",
            ),
            pytest.param(
                {"qpu_system": "override_qpu"},
                lambda: update_qpu_systems_cache([QPUSystem(name="override_qpu")]),
                ("qpu_system_name", "override_qpu"),
                "simulator_cluster",
                id="qpu-name",
            ),
            pytest.param(
                {"simulator_cluster": "override_cluster"},
                lambda: update_simulator_clusters_cache(
                    [SimulatorCluster(name="override_cluster")]
                ),
                ("simulator_cluster", "override_cluster"),
                "qpu_system_name",
                id="cluster-name",
            ),
        ],
    )
    def test_override_job_config_target_reaches_init(
        self, submit_circuits_mock, target, cache, sent_key, absent_key
    ):
        """A per-call target, given as an object or a cached name, is what init sends."""
        service, mock_make_request = submit_circuits_mock
        if cache is not None:
            cache()

        service.submit_circuits({"c1": QASM_MINIMAL}, job_config=JobConfig(**target))

        init_payload = mock_make_request.call_args_list[0].kwargs["json"]
        assert init_payload[sent_key[0]] == sent_key[1]
        assert absent_key not in init_payload

    def test_expectation_submission_sends_observables_not_shots(
        self, submit_circuits_mock
    ):
        """ham_ops makes an EXPECTATION job whose observables ride on add_circuits."""
        service, mock_make_request = submit_circuits_mock
        service.submit_circuits({"circuit_1": "mock_qasm"}, ham_ops="XII;ZII")

        init_body = mock_make_request.call_args_list[0].kwargs["json"]
        assert init_body["job_type"] == JobType.EXPECTATION.value
        assert "shots" not in init_body
        assert "observables" not in init_body

        add_body = mock_make_request.call_args_list[1].kwargs["json"]
        assert add_body["observables"] == compress_ham_ops("XII;ZII")
        assert "shots" not in add_body

    @pytest.mark.parametrize(
        "payloads, ham_ops, circuit_ham_map, expected",
        [
            ({"c1": QASM_X_ON_FIRST_QUBIT}, "Z", None, "ZI"),
            ({"c1": QASM_X_ON_FIRST_QUBIT}, "XX;Z", None, "XX;ZI"),
            ([_PARAMETRIC_2Q_PAYLOAD], "Z", None, "ZI"),
            (
                [_TWO_ROW_2Q_PAYLOAD, _ONE_ROW_3Q_PAYLOAD],
                "Z|X",
                [[0, 2], [2, 3]],
                "ZI|XII",
            ),
        ],
        ids=[
            "bound",
            "bound-mixed-lengths",
            "parametric",
            "payload-rows-of-different-widths",
        ],
    )
    def test_short_observables_are_padded_before_sending(
        self, mocker, qoro_service_factory, payloads, ham_ops, circuit_ham_map, expected
    ):
        """A term shorter than its circuit is sent padded on the trailing qubits."""
        service = qoro_service_factory()
        mock_make_request = mocker.patch.object(
            service,
            "_make_request",
            side_effect=[
                make_mock_init_response(mocker),
                make_mock_add_response(mocker),
            ],
        )

        with pytest.warns(UserWarning, match="padded onto"):
            service.submit_circuits(
                payloads, ham_ops=ham_ops, circuit_ham_map=circuit_ham_map
            )

        add_payload = mock_make_request.call_args_list[1].kwargs["json"]
        assert add_payload["observables"] == compress_ham_ops(expected)
        assert add_payload.get("circuit_ham_map") == circuit_ham_map

    @pytest.mark.parametrize(
        "ham_ops, error_msg",
        [
            ("XX;YYY", "All Hamiltonian operators must have the same length"),
            (
                "XYZ;ABC",
                "Hamiltonian operators must contain only I, X, Y, Z characters",
            ),
            ("", "non-empty semicolon-separated"),
            (";", "non-empty semicolon-separated"),
            ("ZZ;", "non-empty semicolon-separated"),
            (";ZZ", "non-empty semicolon-separated"),
        ],
    )
    def test_submit_circuits_ham_ops_validation_errors(
        self, mocker, qoro_service_factory, ham_ops, error_msg
    ):
        """Test ham_ops validation for various invalid inputs."""
        qoro_service_mock = qoro_service_factory()
        mocker.patch(f"{_qoro_service.__name__}.validate_qasm")
        with pytest.raises(ValueError, match=error_msg):
            qoro_service_mock.submit_circuits({"c1": "qasm"}, ham_ops=ham_ops)

    def test_submit_circuits_ham_ops_with_shot_groups_raises(
        self, mocker, qoro_service_factory
    ):
        """ham_ops + shot_groups must be rejected at the API boundary."""
        qoro_service_mock = qoro_service_factory()
        mocker.patch(f"{_qoro_service.__name__}.validate_qasm")
        with pytest.raises(ValueError, match="incompatible with ham_ops"):
            qoro_service_mock.submit_circuits(
                {"c1": "qasm"},
                ham_ops="XII",
                shot_groups=[[0, 1, 100]],
            )

    def test_sampling_an_unmeasured_circuit_is_refused_before_any_request(
        self, submit_circuits_mock
    ):
        service, mock_request = submit_circuits_mock
        with pytest.raises(
            ValueError, match=exact_match(build_unmeasured_message(["c2"]))
        ):
            service.submit_circuits({"c1": QASM_MINIMAL, "c2": UNMEASURED_QASM})
        mock_request.assert_not_called()

    def test_submit_circuits_invalid_qasm_constraints_and_api_errors(
        self, mocker, qoro_service_factory
    ):
        """Test submit_circuits with invalid QASM, constraints, and API errors."""
        qoro_service_mock = qoro_service_factory()

        # Test 1: Invalid QASM
        with pytest.raises(ValueError, match="Circuit 'circuit_1' is not valid QASM"):
            qoro_service_mock.submit_circuits({"circuit_1": "invalid_qasm"})

        # Test 2: API error during init
        mocker.patch(f"{_qoro_service.__name__}.validate_qasm")
        mocker.patch.object(
            qoro_service_mock,
            "_make_request",
            side_effect=requests.exceptions.HTTPError(
                "API Error: 500 Internal Server Error for URL http://mock.url"
            ),
        )

        with pytest.raises(requests.exceptions.HTTPError):
            qoro_service_mock.submit_circuits({"c1": QASM_MINIMAL})

        # Test 3: API error during add_circuits
        mocker.patch.object(
            qoro_service_mock,
            "_make_request",
            side_effect=[
                make_mock_init_response(mocker),
                requests.exceptions.HTTPError("API Error: 500"),
            ],
        )

        with pytest.raises(requests.exceptions.HTTPError, match="API Error: 500"):
            qoro_service_mock.submit_circuits({"c1": QASM_MINIMAL})

    @pytest.mark.parametrize(
        ("gate", "target", "reason"),
        [
            pytest.param(
                "foo q[0];",
                _QPU_TARGET,
                "<input>:5,0: 'foo' is not defined in this scope",
                id="unknown-on-a-qpu",
            ),
            pytest.param(
                "ryy(0.5) q[0],q[1];",
                _SIMULATOR_TARGET,
                "<input>:5,0: 'ryy' is not defined in this scope",
                id="qiskit-lacks-it-on-a-simulator",
            ),
            pytest.param(
                "rccx q[0],q[1],q[2];",
                _SIMULATOR_TARGET,
                "Failed to parse QASM string: Unsupported gate without parameters: rccx",
                id="maestro-lacks-it-on-a-simulator",
            ),
        ],
    )
    def test_submit_circuits_reports_what_the_target_cannot_parse(
        self, mocker, qoro_service_factory, gate, target, reason
    ):
        service = qoro_service_factory()
        mock_make_request = mocker.patch.object(service, "_make_request")
        qasm = f"{_QASM_3Q_HEADER}h q[0];\n{gate}\n"

        with pytest.raises(
            ValueError, match=exact_match(f"Circuit 'c' is not valid QASM: {reason}")
        ):
            service.submit_circuits({"c": qasm}, job_config=JobConfig(**target))

        mock_make_request.assert_not_called()

    def test_qpu_submission_accepts_a_gate_only_maestro_lacks(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        mocker.patch.object(
            service,
            "_make_request",
            side_effect=[
                make_mock_init_response(mocker),
                make_mock_add_response(mocker),
            ],
        )

        service.submit_circuits(
            {
                "c": f"{_QASM_3Q_HEADER}creg c[3];\nrccx q[0],q[1],q[2];\nmeasure q -> c;\n"
            },
            job_config=JobConfig(**_QPU_TARGET),
        )

    def test_failed_upload_cancels_the_job_it_opened(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        mocker.patch(f"{_qoro_service.__name__}.validate_qasm")
        make_request = mocker.patch.object(
            service,
            "_make_request",
            side_effect=[
                make_mock_init_response(mocker, "job-9"),
                requests.exceptions.HTTPError("API Error: 500"),
                make_mock_add_response(mocker),
            ],
        )

        with pytest.raises(requests.exceptions.HTTPError, match="API Error: 500"):
            service.submit_circuits({"c1": QASM_MINIMAL})

        assert make_request.call_args_list[-1].args == ("post", "job/job-9/cancel/")

    @pytest.mark.parametrize(
        ("message", "limit"),
        [
            pytest.param(
                "Circuit 'c1' exceeds qubit limit 156.", 156, id="circuit-text"
            ),
            pytest.param("Template exceeds qubit limit 30.", 30, id="template-text"),
        ],
    )
    def test_qubit_limit_rejection_raises_circuit_too_wide(
        self, mocker, qoro_service_factory, message, limit
    ):
        service = qoro_service_factory()
        mocker.patch(f"{_qoro_service.__name__}.validate_qasm")
        _, plain = patch_transport(
            mocker,
            plain=[
                http_response(mocker, body={"job_id": "job-9"}),
                http_response(
                    mocker,
                    HTTPStatus.BAD_REQUEST,
                    body={"circuits": [message]},
                    reason="Bad Request",
                ),
                http_response(mocker, body={}),
            ],
        )

        with pytest.raises(CircuitTooWideError, match=re.escape(message)) as exc:
            service.submit_circuits({"c1": QASM_MINIMAL})

        assert exc.value.limit == limit
        assert exc.value.response.status_code == HTTPStatus.BAD_REQUEST
        assert plain.call_args_list[-1].args == ("post", f"{_API}/job/job-9/cancel/")

    def test_interrupted_upload_cancels_the_job_it_opened(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        mocker.patch(f"{_qoro_service.__name__}.validate_qasm")
        make_request = mocker.patch.object(
            service,
            "_make_request",
            side_effect=[
                make_mock_init_response(mocker, "job-9"),
                KeyboardInterrupt,
                make_mock_add_response(mocker),
            ],
        )

        with pytest.raises(KeyboardInterrupt):
            service.submit_circuits({"c1": QASM_MINIMAL})

        assert make_request.call_args_list[-1].args == ("post", "job/job-9/cancel/")

    def test_circuit_too_wide_survives_pickling(self):
        error = CircuitTooWideError(
            "400 Bad Request: exceeds qubit limit 30.",
            limit=30,
            response=requests.Response(),
        )

        restored = pickle.loads(pickle.dumps(error))

        assert (restored.limit, str(restored)) == (30, str(error))

    @pytest.mark.parametrize(
        ("status", "message"),
        [
            pytest.param(HTTPStatus.BAD_REQUEST, "Payload too large.", id="other-400"),
            pytest.param(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "Circuit 'c1' exceeds qubit limit 30.",
                id="matching-text-wrong-status",
            ),
        ],
    )
    def test_other_failures_stay_plain_http_errors(
        self, mocker, qoro_service_factory, status, message
    ):
        service = qoro_service_factory()
        mocker.patch(f"{_qoro_service.__name__}.validate_qasm")
        patch_transport(
            mocker,
            plain=[
                http_response(mocker, body={"job_id": "job-9"}),
                http_response(
                    mocker, status, body={"circuits": [message]}, reason=status.phrase
                ),
                http_response(mocker, body={}),
            ],
        )

        with pytest.raises(requests.exceptions.HTTPError) as exc:
            service.submit_circuits({"c1": QASM_MINIMAL})

        assert type(exc.value) is requests.exceptions.HTTPError

    # --- Tests for parametric CircuitPayload submission ---

    def test_parametric_submission_single_payload(self, mocker, qoro_service_factory):
        """Single template → one init call plus one finalized add_circuits/ call."""
        service = qoro_service_factory()
        mock_make_request = mocker.patch.object(
            service,
            "_make_request",
            side_effect=[
                make_mock_init_response(mocker),
                make_mock_add_response(mocker),
            ],
        )

        result = service.submit_circuits([make_qasm_payload()])

        assert isinstance(result, ExecutionResult)
        assert result.job_id == "mock_job_id"
        assert mock_make_request.call_count == 2

        init_call = mock_make_request.call_args_list[0]
        assert init_call.args == ("post", "job/init/")

        add_call = mock_make_request.call_args_list[1]
        assert add_call.args == ("post", "job/mock_job_id/add_circuits/")
        payload = add_call.kwargs["json"]
        assert payload["finalized"] == "true"
        assert payload["parameter_names"] == ["theta_0", "theta_1"]
        assert [s["label"] for s in payload["parameter_sets"]] == [
            "iter_0",
            "iter_1",
        ]
        assert payload["parameter_sets"][0]["values"] == [0.0, 1.0]
        # No ham_ops → shots populated.
        assert "shots" in payload
        assert "observables" not in payload

        decoded = gzip.decompress(
            base64.b64decode(payload["circuit_template"])
        ).decode()
        sent_entry = make_qasm_payload()
        assert decoded == sent_entry.circuit

    @pytest.mark.parametrize(
        ("body", "parameters"),
        [
            pytest.param(
                "rx(x) q[0];\ncx q[0],q[1];\n", ("x",), id="inside-a-gate-name"
            ),
            pytest.param("rx(q) q[0];\n", ("q",), id="a-register-name"),
            pytest.param(
                "rx(aβ[0]) q[0];\n", ("β[0]",), id="no-match-after-identifier"
            ),
        ],
    )
    def test_parametric_submission_rejects_a_name_text_substitution_would_misplace(
        self, mocker, qoro_service_factory, body, parameters
    ):
        """The cloud substitutes values by name as plain text, so a template
        whose substitution breaks the circuit is refused before any job is created."""
        service = qoro_service_factory()
        mock_make_request = mocker.patch.object(service, "_make_request")
        rows = (tuple(0.5 for _ in parameters),)
        payload = parametric_payload(body, rows=rows, parameters=parameters, n_qubits=2)

        with pytest.raises(ValueError, match="Circuit template is not valid QASM"):
            service.submit_circuits([payload])

        mock_make_request.assert_not_called()

    def test_parametric_submission_rejects_a_name_a_value_could_complete(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        mock_make_request = mocker.patch.object(service, "_make_request")
        payload = parametric_payload(
            "rx(theta) q[0];\nrz(nf) q[0];\n",
            rows=((0.5, 0.1), (0.25, 0.2)),
            parameters=("theta", "nf"),
            n_qubits=1,
        )

        with pytest.raises(
            ValueError,
            match=exact_match(
                "Parameter 'nf' cannot be sent: the service substitutes values "
                "into the template as text, and some value's text could complete "
                "that name. Rename the parameter."
            ),
        ):
            service.submit_circuits([payload])

        mock_make_request.assert_not_called()

    @pytest.mark.parametrize(
        ("body", "parameters"),
        [
            pytest.param(
                "rx(w_1) q[0];\nrx(w_10) q[0];\nrz(phi) q[0];\n",
                ("w_1", "w_10", "phi"),
                id="name-inside-a-longer-one",
            ),
            pytest.param(
                "rz(theta[0]) q[0];\nrx(theta) q[0];\n",
                ("theta", "theta[0]"),
                id="prefix-name-longest-first",
            ),
        ],
    )
    def test_parametric_submission_accepts_names_safe_to_substitute(
        self, mocker, qoro_service_factory, body, parameters
    ):
        service = qoro_service_factory()
        mocker.patch.object(
            service,
            "_make_request",
            side_effect=[
                make_mock_init_response(mocker),
                make_mock_add_response(mocker),
            ],
        )
        rows = (tuple(0.5 for _ in parameters),)

        service.submit_circuits(
            [parametric_payload(body, rows=rows, parameters=parameters, n_qubits=1)]
        )

    def test_parametric_submission_accepts_a_gate_maestro_runs(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        mocker.patch.object(
            service,
            "_make_request",
            side_effect=[
                make_mock_init_response(mocker),
                make_mock_add_response(mocker),
            ],
        )
        payload = parametric_payload(
            "p(w_0) q[0];\ncp(w_0) q[0],q[1];\n",
            rows=((0.5,),),
            parameters=("w_0",),
            n_qubits=2,
        )

        service.submit_circuits([payload])

    def test_parametric_submission_multiple_payloads(
        self, mocker, qoro_service_factory
    ):
        """N templates → 1 init + N add_circuits/ calls; only the last is finalized."""
        service = qoro_service_factory()
        mock_make_request = mocker.patch.object(
            service,
            "_make_request",
            side_effect=[
                make_mock_init_response(mocker),
                make_mock_add_response(mocker),
                make_mock_add_response(mocker),
                make_mock_add_response(mocker),
            ],
        )

        service.submit_circuits(
            [
                make_qasm_payload(label_prefix="t0"),
                make_qasm_payload(label_prefix="t1"),
                make_qasm_payload(label_prefix="t2"),
            ]
        )

        assert mock_make_request.call_count == 4
        finalized_flags = [
            call.kwargs["json"]["finalized"]
            for call in mock_make_request.call_args_list[1:]
        ]
        assert finalized_flags == ["false", "false", "true"]

    def test_parametric_submission_records_one_depth_per_row(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory(track_depth=True)
        mocker.patch.object(
            service,
            "_make_request",
            side_effect=[
                make_mock_init_response(mocker),
                make_mock_add_response(mocker),
                make_mock_add_response(mocker),
            ],
        )

        service.submit_circuits(
            [make_qasm_payload(n_param_sets=2), make_qasm_payload(n_param_sets=3)]
        )

        assert [len(batch) for batch in service.depth_history] == [5]

    def test_parametric_submission_splits_rows_over_the_circuit_cap(
        self, mocker, qoro_service_factory
    ):
        """Every request reuses the template; only the last is finalized."""
        _cap_circuits_per_request(mocker, 3)
        service = qoro_service_factory()
        mock_make_request = _answer_every_request(mocker, service)
        entry = make_qasm_payload(n_param_sets=8, n_params=3)

        service.submit_circuits([entry])

        bodies = _add_circuits_bodies(mock_make_request)
        assert [len(body["parameter_sets"]) for body in bodies] == [3, 3, 2]
        assert [body["finalized"] for body in bodies] == ["false", "false", "true"]
        assert {body["circuit_template"] for body in bodies} == {
            compress_text(entry.circuit)
        }
        assert {tuple(body["parameter_names"]) for body in bodies} == {
            tuple(entry.parameter_names)
        }
        assert [row["label"] for body in bodies for row in body["parameter_sets"]] == [
            label for label, _ in entry.parameter_sets
        ]

    def test_parametric_submission_finalizes_only_very_last_call(
        self, mocker, qoro_service_factory
    ):
        """With several templates each split, every request carries the
        observables and only the submission's last one is finalized."""
        _cap_circuits_per_request(mocker, 4)
        service = qoro_service_factory()
        mock_make_request = _answer_every_request(mocker, service)
        templates = [
            make_qasm_payload(n_param_sets=10, n_params=3, label_prefix="t0"),
            make_qasm_payload(n_param_sets=10, n_params=3, label_prefix="t1"),
        ]

        service.submit_circuits(templates, ham_ops="ZZ;XX")

        bodies = _add_circuits_bodies(mock_make_request)
        assert [body["finalized"] for body in bodies] == ["false"] * 5 + ["true"]
        assert {body["observables"] for body in bodies} == {compress_ham_ops("ZZ;XX")}

    def test_parametric_submission_validates_the_template_once(
        self, mocker, qoro_service_factory
    ):
        """The rows differ only in substituted values, so the template is
        checked once however many parameter sets ride on it."""
        service = qoro_service_factory()
        mocker.patch.object(
            service,
            "_make_request",
            side_effect=[
                make_mock_init_response(mocker),
                make_mock_add_response(mocker),
            ],
        )
        spy = mocker.spy(_qoro_service, "validate_qasm")

        service.submit_circuits([make_qasm_payload(n_param_sets=50)])

        assert spy.call_count == 1

    def test_parametric_submission_rejects_a_malformed_template(
        self, mocker, qoro_service_factory
    ):
        """A broken template fails locally rather than server-side."""
        service = qoro_service_factory()
        mock_make_request = mocker.patch.object(service, "_make_request")
        payload = replace(make_qasm_payload(), circuit="OPENQASM 2.0;\nqreg q[1]\n")

        with pytest.raises(ValueError, match="Circuit template is not valid QASM"):
            service.submit_circuits([payload])

        mock_make_request.assert_not_called()

    def test_parametric_submission_with_ham_ops(self, mocker, qoro_service_factory):
        """ham_ops auto-infers EXPECTATION, goes in the add_circuits payload, and drops shots."""
        service = qoro_service_factory()
        mock_make_request = mocker.patch.object(
            service,
            "_make_request",
            side_effect=[
                make_mock_init_response(mocker),
                make_mock_add_response(mocker),
            ],
        )

        service.submit_circuits([make_qasm_payload()], ham_ops="XX;ZZ")

        init_payload = mock_make_request.call_args_list[0].kwargs["json"]
        assert init_payload["job_type"] == JobType.EXPECTATION.value
        assert "shots" not in init_payload

        add_payload = mock_make_request.call_args_list[1].kwargs["json"]
        assert add_payload["observables"].startswith("@gzs")
        assert "shots" not in add_payload

    @pytest.mark.parametrize(
        "force_sampling, make_config, expected",
        [
            pytest.param(False, lambda: None, True, id="native-noiseless"),
            pytest.param(True, lambda: None, False, id="force-sampling"),
            pytest.param(
                False,
                lambda: MaestroConfig(noise_model=maestro.NoiseModel()),
                False,
                id="noise-model",
            ),
        ],
    )
    def test_vjp_needs_native_noiseless_estimation(
        self, qoro_service_factory, force_sampling, make_config, expected
    ):
        service = qoro_service_factory(maestro_config=make_config())
        service.job_config = JobConfig(
            shots=1000,
            force_sampling=force_sampling,
            simulator_cluster=SimulatorCluster(name="s", supports_expval=True),
        )

        assert service.supports_vjp is expected

    def test_vjp_submits_one_expectation_job_with_each_rows_cotangent(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        transport = mocker.patch.object(
            service, "_make_request", side_effect=make_vjp_transport(mocker)
        )

        service.submit_vjp(
            [make_vjp_payload()], ham_ops="ZZ;XI", cotangents=VJP_COTANGENTS
        )

        init, add = (call.kwargs["json"] for call in transport.call_args_list[:2])
        assert init["job_type"] == JobType.EXPECTATION.value
        assert [row["cotangent"] for row in add["parameter_sets"]] == [
            [1.0, 0.5],
            [-0.3, 2.0],
        ]
        assert [row["label"] for row in add["parameter_sets"]] == ["row_0", "row_1"]
        assert add["observables"] == compress_ham_ops("ZZ;XI")

    def test_vjp_rows_split_over_the_circuit_cap_keep_their_cotangents(
        self, mocker, qoro_service_factory
    ):
        _cap_circuits_per_request(mocker, 1)

        bodies = _vjp_add_bodies(mocker, qoro_service_factory())

        assert len(bodies) == 2
        assert all(body["observables"] == compress_ham_ops("ZZ;XI") for body in bodies)
        assert [
            row["cotangent"] for body in bodies for row in body["parameter_sets"]
        ] == [[1.0, 0.5], [-0.3, 2.0]]

    def test_vjp_maps_gradients_back_through_scaled_angles(
        self, mocker, qoro_service_factory
    ):
        """The service differentiates gate angles; ry(2*w_0) doubles w_0's share."""
        service = qoro_service_factory()
        mocker.patch.object(
            service, "_make_request", side_effect=make_vjp_transport(mocker)
        )

        result = service.submit_vjp(
            [make_vjp_payload("ry(2*w_0) q[0];\nrz(w_1) q[1];\n")],
            ham_ops="ZZ;XI",
            cotangents=VJP_COTANGENTS,
        )

        first, second = result.results
        assert first["label"] == "row_0"
        assert first["results"] == {"ZZ": 0.5, "XI": 0.25}
        np.testing.assert_allclose(first["metadata"]["vjp"], [2.0, 3.0])
        np.testing.assert_allclose(second["metadata"]["vjp"], [-2.0, -3.0])
        assert result.run_time == pytest.approx(0.5)

    @pytest.mark.parametrize(
        ("error", "code"),
        [
            pytest.param(None, None, id="no-reason"),
            pytest.param(
                {
                    "code": "BACKEND_ERROR",
                    "message": "1 of 2 circuits failed; 7: crash",
                },
                JobErrorCode.BACKEND_ERROR,
                id="backend-error",
            ),
        ],
    )
    def test_a_vjp_job_the_service_fails_raises_its_failure(
        self, mocker, qoro_service_factory, error, code
    ):
        service = qoro_service_factory()
        mocker.patch.object(
            service,
            "_make_request",
            side_effect=make_vjp_transport(
                mocker, status=JobStatus.FAILED, error=error
            ),
        )

        with pytest.raises(JobFailedError) as exc_info:
            service.submit_vjp(
                [make_vjp_payload()], ham_ops="ZZ;XI", cotangents=VJP_COTANGENTS
            )

        assert exc_info.value.code is code

    def test_a_vjp_job_the_service_rejects_makes_vjp_unavailable(
        self, mocker, qoro_service_factory
    ):
        reason = "1 of 2 circuits failed; 7: Maestro cannot differentiate the circuit"
        service = qoro_service_factory()
        mocker.patch.object(
            service,
            "_make_request",
            side_effect=make_vjp_transport(
                mocker,
                status=JobStatus.FAILED,
                error={"code": "BACKEND_REJECTED", "message": reason},
            ),
        )

        with pytest.raises(VJPUnavailableError) as exc_info:
            service.submit_vjp(
                [make_vjp_payload()], ham_ops="ZZ;XI", cotangents=VJP_COTANGENTS
            )

        message = str(exc_info.value)
        assert message.startswith(
            "The service cannot differentiate the circuits: Qoro job "
        )
        assert message.endswith(f"failed (FAILED). {reason}")

    @pytest.mark.parametrize(
        ("transport", "message"),
        [
            pytest.param({"metadata": {}}, "returned no gradient", id="no-gradient"),
            pytest.param({"n_rows": 1}, "returned no gradient", id="row-missing"),
            pytest.param(
                {"metadata": {"vjp": [1.0]}}, "different circuit", id="too-short"
            ),
            pytest.param(
                {"metadata": {"vjp": [1.0, 2.0, 3.0]}},
                "different circuit",
                id="too-long",
            ),
        ],
    )
    def test_a_gradient_that_does_not_fit_the_compiled_circuit_raises(
        self, mocker, qoro_service_factory, transport, message
    ):
        service = qoro_service_factory()
        mocker.patch.object(
            service,
            "_make_request",
            side_effect=make_vjp_transport(mocker, **transport),
        )

        with pytest.raises(RuntimeError, match=message):
            service.submit_vjp(
                [make_vjp_payload()], ham_ops="ZZ;XI", cotangents=VJP_COTANGENTS
            )

    def test_a_cancel_arriving_first_dispatches_no_vjp_job(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        transport = mocker.patch.object(service, "_make_request")
        event = Event()
        event.set()

        with pytest.raises(ExecutionCancelledError):
            service.submit_vjp(
                [make_vjp_payload()],
                ham_ops="ZZ;XI",
                cotangents=VJP_COTANGENTS,
                cancellation_event=event,
            )

        transport.assert_not_called()

    def test_submission_rejects_empty_payload_list(self, qoro_service_factory):
        service = qoro_service_factory()
        with pytest.raises(ValueError, match="at least one payload"):
            service.submit_circuits([])

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            pytest.param(
                {"circuit_ham_map": [[0, 1]]},
                "circuit_ham_map is not supported",
                id="circuit-ham-map",
            ),
            pytest.param(
                {"shot_groups": [[0, 1, 100]]},
                "shot_groups is not supported",
                id="shot-groups",
            ),
        ],
    )
    def test_parametric_submission_rejects(self, qoro_service_factory, kwargs, match):
        service = qoro_service_factory()
        with pytest.raises(ValueError, match=match):
            service.submit_circuits([make_qasm_payload()], **kwargs)

    def test_parametric_rows_without_a_map_are_measured_on_every_group(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        mock_make_request = _answer_every_request(mocker, service)

        service.submit_circuits([make_qasm_payload()], ham_ops="XX|ZZ")

        (body,) = _add_circuits_bodies(mock_make_request)
        assert body["observables"] == compress_ham_ops("XX;ZZ")

    def test_payload_validates_param_set_arity(self):
        """Each parameter set must have exactly len(parameters) values."""
        with pytest.raises(ValueError, match="declares 2 parameter"):
            CircuitPayload(
                circuit="OPENQASM 2.0;\n",
                parameters=(Parameter("theta_0"), Parameter("theta_1")),
                parameter_sets=(("only_one", (0.5,)),),
            )

    def test_payload_rejects_empty_parameter_sets(self):
        """A CircuitPayload with zero parameter_sets has nothing to resolve."""
        with pytest.raises(ValueError, match="at least one parameter set"):
            CircuitPayload(
                circuit="OPENQASM 2.0;\n",
                parameters=(Parameter("theta_0"),),
                parameter_sets=(),
            )

    # --- Tests for job management ---

    def test_delete_job_sends_a_delete_for_the_job(self, mocker, qoro_service_factory):
        service = qoro_service_factory()
        response = mocker.MagicMock(status_code=HTTPStatus.NO_CONTENT)
        mock_make_request = mocker.patch.object(
            service, "_make_request", return_value=response
        )

        assert service.delete_job(make_execution_result("job_1")) is response
        mock_make_request.assert_called_once_with("delete", "job/job_1", timeout=50)

    @pytest.mark.parametrize(
        "results",
        [
            pytest.param([], id="no-results"),
            pytest.param([{"label": "c0", "results": None}], id="null-results"),
            pytest.param(
                [{"label": "c0", "results": {"ZZ": 0.5, "XI": -0.25}}],
                id="expectation-values",
            ),
        ],
    )
    def test_get_job_results_decodes_nothing_without_a_payload(
        self, mocker, qoro_service_factory, results
    ):
        service = qoro_service_factory()
        _serve_job_results(mocker, service, [{"next": None, "results": results}])
        decode = mocker.patch("divi.backends.runners._qoro._decode_histogram_b64")

        result = service.get_job_results(make_execution_result("job_1"))

        assert result.results == results
        decode.assert_not_called()

    def test_get_job_results_empty_envelope_is_empty_histogram(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        results = [{"label": "c0", "results": {"encoding": "qhist", "payload": ""}}]
        _serve_job_results(mocker, service, [{"next": None, "results": results}])

        result = service.get_job_results(make_execution_result("job_1"))

        assert result.results == [{"label": "c0", "results": {}}]

    def test_get_job_results_raises_a_decoding_error(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        page = {
            "next": None,
            "results": [
                {"label": "c0", "results": {"encoding": "qhist", "payload": "..."}}
            ],
        }
        _serve_job_results(mocker, service, [page])
        mocker.patch(
            "divi.backends.runners._qoro._decode_histogram_b64",
            side_effect=ValueError("corrupt stream"),
        )

        with pytest.raises(ValueError, match=exact_match("corrupt stream")):
            service.get_job_results(make_execution_result("job_1"))

    def test_get_job_results_still_running_mock(self, mocker, qoro_service_factory):
        """Tests handling of a 'still running' job."""
        qoro_service_mock = qoro_service_factory()
        # Create a mock response object to attach to the error
        mock_response = mocker.MagicMock()
        mock_response.status_code = 400

        # Create an HTTPError instance with the response attached
        http_error = requests.exceptions.HTTPError(response=mock_response)

        mocker.patch.object(
            qoro_service_mock,
            "_make_request",
            side_effect=http_error,  # Use side_effect to raise the error
        )

        with pytest.raises(requests.exceptions.HTTPError, match="400 Bad Request"):
            qoro_service_mock.get_job_results(make_execution_result("job_1"))

    def test_get_job_results_api_error_mock(self, mocker, qoro_service_factory):
        """Tests API error handling when fetching job results."""
        qoro_service_mock = qoro_service_factory()
        # Create a mock response with a different error code (e.g., 404)
        mock_response = mocker.MagicMock()
        mock_response.status_code = 404
        mock_response.reason = "Not Found"
        mock_response.url = "http://mock.url"

        # Create an HTTPError that includes the response
        http_error = requests.exceptions.HTTPError(
            "API Error: 404 Not Found for URL http://mock.url",
            response=mock_response,
        )

        mocker.patch.object(qoro_service_mock, "_make_request", side_effect=http_error)

        with pytest.raises(requests.exceptions.HTTPError, match="API Error: 404"):
            qoro_service_mock.get_job_results(make_execution_result("job_1"))

    # --- Tests for get_job_results pagination ---

    def test_get_job_results_single_page(self, mocker, qoro_service_factory):
        """Results fit in one page — next is None, no further requests."""
        service = qoro_service_factory()
        page = {
            "count": 2,
            "next": None,
            "results": [
                {"label": "c0", "results": {"a": 1}},
                {"label": "c1", "results": {"b": 2}},
            ],
        }
        mock_request = _serve_job_results(mocker, service, [page], run_time=4.5)

        result = service.get_job_results(make_execution_result("job_1"))

        assert [c.args[1] for c in mock_request.call_args_list] == [
            "job/job_1/resultsV2/?limit=100&offset=0&encoding=qhist",
            "job/job_1/status/",
        ]
        assert len(result.results) == 2
        assert result.run_time == 4.5

    @pytest.mark.parametrize("layout", [0, 1], ids=["gaps", "trie"])
    def test_get_job_results_decodes_wide_qhist_histogram(
        self, mocker, qoro_service_factory, layout
    ):
        """The service decodes a real wide histogram from the cloud envelope."""
        service = qoro_service_factory()
        n_bits = 300
        blob = build_qhist(n_bits, [(1 << (n_bits - 1), 2)], layout=layout)
        page = {
            "count": 1,
            "next": None,
            "results": [{"label": "wide", "results": build_qhist_envelope(blob)}],
        }
        _serve_job_results(mocker, service, [page])

        result = service.get_job_results(make_execution_result("job_1"))

        assert result.results == [
            {"label": "wide", "results": {"1" + "0" * (n_bits - 1): 2}}
        ]

    @pytest.mark.parametrize(
        ("qpu_system_name", "expected"),
        [(None, {"001": 3}), ("qpu_x", {"100": 3})],
        ids=["simulator", "qpu"],
    )
    def test_get_job_results_keys_counts_with_c0_leftmost(
        self, mocker, qoro_service_factory, qpu_system_name, expected
    ):
        """QPU counts arrive with c[0] rightmost, simulator counts leftmost."""
        service = qoro_service_factory()
        page = {"next": None, "results": [_qhist_row("c0", 3, 1)]}
        _serve_job_results(mocker, service, [page], qpu_system_name=qpu_system_name)

        result = service.get_job_results(make_execution_result("job_1"))

        assert result.results == [{"label": "c0", "results": expected}]

    def test_get_job_results_reverses_qpu_counts_on_every_page_with_one_meta_call(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        pages = [
            {"results": [_qhist_row(f"c{i}", 3, 1) for i in range(RESULTS_PAGE_SIZE)]},
            {"results": [_qhist_row("last", 3, 6)]},
        ]
        mock_request = _serve_job_results(
            mocker, service, pages, qpu_system_name="qpu_x"
        )

        result = service.get_job_results(make_execution_result("job_1"))

        assert len(result.results) == RESULTS_PAGE_SIZE + 1
        assert result.results[0] == {"label": "c0", "results": {"100": 3}}
        assert result.results[-1] == {"label": "last", "results": {"011": 3}}
        endpoints = [call.args[1] for call in mock_request.call_args_list]
        assert endpoints.count("job/job_1/meta/") == 1

    def test_get_job_results_leaves_qpu_expectation_values_alone(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        page = {"next": None, "results": [{"label": "c0", "results": {"ZI": 0.5}}]}
        mock_request = _serve_job_results(
            mocker, service, [page], qpu_system_name="qpu_x"
        )

        result = service.get_job_results(make_execution_result("job_1"))

        assert result.results == [{"label": "c0", "results": {"ZI": 0.5}}]
        assert "job/job_1/meta/" not in [
            call.args[1] for call in mock_request.call_args_list
        ]

    def test_get_job_results_paginates_multiple_pages(
        self, mocker, qoro_service_factory
    ):
        """160 results across two pages — all are collected."""
        service = qoro_service_factory()

        page1_results = [{"label": f"c{i}", "results": {"v": i}} for i in range(100)]
        page2_results = [
            {"label": f"c{i}", "results": {"v": i}} for i in range(100, 160)
        ]
        page1 = {
            "count": 160,
            "next": "http://api.example.com/job/job_1/resultsV2/?limit=100&offset=100",
            "results": page1_results,
        }
        page2 = {"count": 160, "next": None, "results": page2_results}

        mock_request = _serve_job_results(mocker, service, [page1, page2])

        result = service.get_job_results(make_execution_result("job_1"))

        assert mock_request.call_count == 3
        assert len(result.results) == 160
        # Verify offset incremented correctly
        first_call_endpoint = mock_request.call_args_list[0][0][1]
        second_call_endpoint = mock_request.call_args_list[1][0][1]
        assert "offset=0" in first_call_endpoint
        assert "offset=100" in second_call_endpoint

    def test_get_job_results_pagination_error_on_second_page(
        self, mocker, qoro_service_factory
    ):
        """HTTP error on the second page propagates correctly."""
        service = qoro_service_factory()

        page1 = {
            "count": 160,
            "next": "http://api.example.com/job/job_1/resultsV2/?limit=100&offset=100",
            "results": [{"label": f"c{i}", "results": {"v": i}} for i in range(100)],
        }
        page1_response = mocker.MagicMock(status_code=200, json=lambda: page1)

        mock_error_response = mocker.MagicMock()
        mock_error_response.status_code = 500
        http_error = requests.exceptions.HTTPError(
            "Server Error", response=mock_error_response
        )

        mocker.patch.object(
            service,
            "_make_request",
            side_effect=[page1_response, http_error],
        )

        with pytest.raises(requests.exceptions.HTTPError, match="Server Error"):
            service.get_job_results(make_execution_result("job_1"))

    def test_get_job_results_fetches_every_page_from_the_count(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        rows = [{"label": f"c{i}", "results": {}} for i in range(250)]
        pages = [
            {"results": rows[start : start + RESULTS_PAGE_SIZE]}
            for start in (0, 100, 200)
        ]
        mock_request = _serve_job_results(mocker, service, pages)

        result = service.get_job_results(make_execution_result("job_1"))

        endpoints = [call.args[1] for call in mock_request.call_args_list]
        assert endpoints[0] == "job/job_1/resultsV2/?limit=100&offset=0&encoding=qhist"
        assert sorted(endpoints[1:3]) == [
            "job/job_1/resultsV2/?limit=100&offset=100&encoding=qhist",
            "job/job_1/resultsV2/?limit=100&offset=200&encoding=qhist",
        ]
        assert endpoints[3:] == ["job/job_1/status/"]
        assert result.results == rows
        assert result.run_time == 0.0

    def test_get_job_results_strides_by_a_shorter_server_page(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        rows = [{"label": f"c{i}", "results": {}} for i in range(120)]
        mock_request = _serve_rows(mocker, service, rows, page_size=50)

        result = service.get_job_results(make_execution_result("job_1"))

        offsets = sorted(
            int(match.group(1))
            for call in mock_request.call_args_list
            if (match := re.search(r"offset=(\d+)", call.args[1]))
        )
        assert offsets == [0, 50, 100]
        assert result.results == rows

    def test_get_job_results_raises_when_pages_miss_rows(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        rows = [{"label": f"c{i}", "results": {}} for i in range(120)]
        _serve_rows(mocker, service, rows, count=150)

        with pytest.raises(
            RuntimeError, match=exact_match("Job job_1 returned 120 of its 150 results")
        ):
            service.get_job_results(make_execution_result("job_1"))

    def test_get_job_results_fetches_pages_concurrently_in_page_order(
        self, mocker, qoro_service_factory
    ):
        """The second page answers only once the third has: a sequential fetch would time out."""
        service = qoro_service_factory()
        rows = [{"label": f"c{i}", "results": {}} for i in range(201)]
        third_page_served = threading.Event()

        def respond(_method, endpoint, **_kwargs):
            if endpoint.endswith("/status/"):
                body = {"status": "COMPLETED"}
            else:
                offset = int(re.search(r"offset=(\d+)", endpoint).group(1))
                if offset == 100:
                    assert third_page_served.wait(timeout=5)
                body = {
                    "count": len(rows),
                    "results": rows[offset : offset + RESULTS_PAGE_SIZE],
                }
                if offset == 200:
                    third_page_served.set()
            return mocker.MagicMock(status_code=HTTPStatus.OK, json=lambda: body)

        mocker.patch.object(service, "_make_request", side_effect=respond)

        result = service.get_job_results(make_execution_result("job_1"))

        assert result.results == rows

    def test_get_job_results_raises_a_page_error_without_waiting_for_other_pages(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        rows = [{"label": f"c{i}", "results": {}} for i in range(201)]
        release, third_page_done = threading.Event(), threading.Event()
        error = requests.exceptions.HTTPError(
            "Server Error", response=mocker.MagicMock(status_code=500)
        )

        def respond(_method, endpoint, **_kwargs):
            offset = int(re.search(r"offset=(\d+)", endpoint).group(1))
            if offset == 100:
                raise error
            if offset == 200:
                release.wait(timeout=5)
                third_page_done.set()
            body = {
                "count": len(rows),
                "results": rows[offset : offset + RESULTS_PAGE_SIZE],
            }
            return mocker.MagicMock(status_code=HTTPStatus.OK, json=lambda: body)

        mocker.patch.object(service, "_make_request", side_effect=respond)

        with pytest.raises(requests.exceptions.HTTPError, match="Server Error"):
            service.get_job_results(make_execution_result("job_1"))
        assert not third_page_done.is_set()
        release.set()

    # --- Tests for cancel_job ---

    def test_cancel_job_posts_to_the_cancel_endpoint(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        response = mocker.MagicMock(status_code=HTTPStatus.OK)
        mock_make_request = mocker.patch.object(
            service, "_make_request", return_value=response
        )

        assert service.cancel_job(make_execution_result("job_1")) is response
        mock_make_request.assert_called_once_with(
            "post", "job/job_1/cancel/", timeout=50
        )

    @pytest.mark.parametrize(
        "status, reason, body",
        [
            pytest.param(
                HTTPStatus.FORBIDDEN,
                "Forbidden",
                {"detail": "You do not have permission to modify this job."},
                id="forbidden",
            ),
            pytest.param(
                HTTPStatus.CONFLICT,
                "Conflict",
                {"error": "Can only cancel a PENDING or RUNNING job"},
                id="not-cancellable",
            ),
        ],
    )
    def test_cancel_job_error_keeps_its_details(
        self, mocker, qoro_service_factory, status, reason, body
    ):
        service = qoro_service_factory()
        patch_transport(
            mocker, plain=[http_response(mocker, status, body=body, reason=reason)]
        )

        with pytest.raises(
            requests.HTTPError,
            match=exact_match(f"{status.value} {reason}: {json.dumps(body)}"),
        ):
            service.cancel_job(make_execution_result("job_1"))

    # --- Tests for the job's Maestro and device configs ---

    @pytest.mark.parametrize(
        "getter, expected",
        [
            (
                QoroService.get_maestro_config,
                MaestroConfig(
                    max_bond_dimension=512, simulation_type="MatrixProductState"
                ),
            ),
            (
                QoroService.get_device_config,
                DeviceConfig(
                    transpile_optimization_level=2, twirling_enable_gates=True
                ),
            ),
        ],
        ids=["maestro", "device"],
    )
    def test_getter_rebuilds_its_config(
        self, mocker, qoro_service_factory, getter, expected
    ):
        service = qoro_service_factory()
        response_data = {
            "job_id": "job_1",
            "maestro_config": maestro_config_to_payload(
                MaestroConfig(
                    max_bond_dimension=512, simulation_type="MatrixProductState"
                )
            ),
            "device_config": {
                "TRANSPILE_OPTIMIZATION_LEVEL": 2,
                "TWIRLING_ENABLE_GATES": "true",
            },
        }
        mock_make_request = _mock_config_endpoint(mocker, service, response_data)

        result = getter(service, make_execution_result("job_1"))

        mock_make_request.assert_called_once_with(
            "get", "job/job_1/execution_config/", timeout=50
        )
        assert result == expected

    def test_an_empty_stored_device_config_is_rebuilt(
        self, mocker, qoro_service_factory
    ):
        service = qoro_service_factory()
        _mock_config_endpoint(
            mocker, service, {"maestro_config": None, "device_config": {}}
        )

        assert service.get_device_config(make_execution_result("j")) == DeviceConfig()

    @pytest.mark.parametrize("getter", _CONFIG_GETTERS, ids=["maestro", "device"])
    def test_getter_of_an_unconfigured_job(self, mocker, qoro_service_factory, getter):
        service = qoro_service_factory()
        _mock_config_endpoint(
            mocker,
            service,
            {"job_id": "j", "maestro_config": None, "device_config": None},
        )

        assert getter(service, make_execution_result("j")) is None

    @pytest.mark.parametrize("getter", _CONFIG_GETTERS, ids=["maestro", "device"])
    def test_getter_errors_propagate(self, mocker, qoro_service_factory, getter):
        service = qoro_service_factory()
        response = mocker.MagicMock(status_code=404, reason="Not Found")
        response.json.return_value = {"detail": "No such job."}
        mocker.patch.object(_qoro_service.session, "request", return_value=response)

        with pytest.raises(
            requests.exceptions.HTTPError, match="404 Not Found: .*No such job"
        ):
            getter(service, make_execution_result("job_1"))

    # --- Tests for credit endpoints ---

    def test_get_credit_balance(self, mocker, qoro_service_factory):
        """Tests get_credit_balance returns the expected dict."""
        service = qoro_service_factory()
        mock_response = mocker.MagicMock()
        mock_response.json.return_value = {
            "balance": "500.00",
            "total_used": "0",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
        }
        mock_make_request = mocker.patch.object(
            service, "_make_request", return_value=mock_response
        )

        result = service.get_credit_balance()

        mock_make_request.assert_called_once_with("get", "credits/", timeout=10)
        assert result["balance"] == "500.00"
        assert "total_used" in result
        assert "created_at" in result
        assert "updated_at" in result

    def test_get_credit_transactions(self, mocker, qoro_service_factory):
        """Tests get_credit_transactions returns the expected paginated dict."""
        service = qoro_service_factory()
        mock_response = mocker.MagicMock()
        mock_response.json.return_value = {
            "count": 1,
            "total_pages": 1,
            "next": None,
            "previous": None,
            "results": [
                {
                    "id": 1,
                    "amount": "500.00",
                    "balance_after": "500.00",
                    "transaction_type": "PURCHASE",
                    "description": "Credit addition",
                    "job_id": None,
                    "created_at": "2026-01-01T00:00:00Z",
                }
            ],
        }
        mock_make_request = mocker.patch.object(
            service, "_make_request", return_value=mock_response
        )

        result = service.get_credit_transactions()

        mock_make_request.assert_called_once_with(
            "get",
            "credits/transactions/",
            params={"page": 1, "page_size": 20},
            timeout=10,
        )
        assert result["count"] == 1
        assert len(result["results"]) == 1
        assert result["results"][0]["transaction_type"] == "PURCHASE"

    def test_get_credit_transactions_custom_pagination(
        self, mocker, qoro_service_factory
    ):
        """Tests that page and page_size are forwarded as query params."""
        service = qoro_service_factory()
        mock_response = mocker.MagicMock()
        mock_response.json.return_value = {
            "count": 0,
            "total_pages": 0,
            "next": None,
            "previous": None,
            "results": [],
        }
        mock_make_request = mocker.patch.object(
            service, "_make_request", return_value=mock_response
        )

        service.get_credit_transactions(page=3, page_size=5)

        mock_make_request.assert_called_once_with(
            "get",
            "credits/transactions/",
            params={"page": 3, "page_size": 5},
            timeout=10,
        )


# --- CircuitRunner contract tests ---


def _contract_qoro_runner(
    mocker,
    qoro_service_factory,
    *,
    track_depth: bool = False,
    shots: int = CONTRACT_TEST_SHOTS,
):
    """Create a QoroService with mocked API calls for contract tests."""
    service = qoro_service_factory(
        track_depth=track_depth,
        job_config=JobConfig(
            shots=shots,
            simulator_cluster=SimulatorCluster(name="qoro_maestro"),
        ),
    )

    mocker.patch(f"{_qoro_service.__name__}.validate_qasm")

    mock_init = mocker.MagicMock()
    mock_init.status_code = HTTPStatus.CREATED
    mock_init.json.return_value = {"job_id": "contract_test_job"}

    mock_add = mocker.MagicMock()
    mock_add.status_code = HTTPStatus.OK

    mocker.patch.object(
        service,
        "_make_request",
        side_effect=[mock_init, mock_add] * 20,
    )
    return service


class TestTransportRetries:
    """HTTP-level resends, separate from ``poll_job_status``' loop.

    ``poll_job_status`` retries a *job* that is still running; these retry the
    HTTP request itself on a transport failure or gateway error.
    """

    @pytest.mark.parametrize("scheme", ["http://", "https://"])
    def test_retry_policy_is_mounted_for_both_schemes(self, scheme):
        adapter = _qoro_service.session.get_adapter(scheme)
        assert adapter.max_retries is _qoro_service.retry_configuration

    def test_retry_policy_covers_transient_failures(self):
        retries = _qoro_service.retry_configuration
        assert retries.total == 5
        assert retries.backoff_factor > 0
        assert set(retries.status_forcelist) == {502, 503, 504, 520, 521, 522, 523, 524}
        assert set(retries.allowed_methods) == {"GET", "DELETE"}

    def test_a_post_retries_only_a_connection_that_never_opened(self):
        retries = _qoro_service.connect_retry_configuration
        assert retries.connect > 0
        assert retries.read is False
        assert retries.other == 0
        assert not retries.status_forcelist

    def test_a_gateway_error_on_a_read_is_retried_then_raised_with_details(
        self, qoro_service_factory, unavailable_api
    ):
        service = qoro_service_factory()

        with pytest.raises(requests.HTTPError, match=r"^503 Service Unavailable"):
            service._make_request("get", "job/job_1/status/", timeout=10)

        assert unavailable_api.hits == _qoro_service.retry_configuration.total + 1

    def test_a_post_answered_with_a_gateway_error_is_not_resent(
        self, qoro_service_factory, unavailable_api
    ):
        service = qoro_service_factory()

        with pytest.raises(requests.HTTPError, match=r"^503 Service Unavailable"):
            service._make_request("post", "job/init/", json={}, timeout=10)

        assert unavailable_api.hits == 1

    def test_posts_bypass_the_retrying_session(self, mocker, qoro_service_factory):
        """A 502 retried after the server applied a POST would apply it twice."""
        service = qoro_service_factory()
        session_request, plain_request = patch_transport(
            mocker,
            plain=[
                http_response(mocker, HTTPStatus.CREATED, body={"job_id": "job_1"}),
                http_response(mocker, body={}),
                http_response(mocker, body={"status": "cancelled"}),
            ],
        )

        service.cancel_job(service.submit_circuits({"c1": QASM_X_ON_FIRST_QUBIT}))

        session_request.assert_not_called()
        assert [call.args for call in plain_request.call_args_list] == [
            ("post", f"{_API}/job/init/"),
            ("post", f"{_API}/job/job_1/add_circuits/"),
            ("post", f"{_API}/job/job_1/cancel/"),
        ]

    def test_status_reads_keep_the_retrying_session(self, mocker, qoro_service_factory):
        service = qoro_service_factory()
        session_request, plain_request = patch_transport(
            mocker, session=[http_response(mocker, body={"status": "RUNNING"})]
        )

        service.poll_job_status(make_execution_result("job_1"))

        plain_request.assert_not_called()
        assert session_request.call_args.args == ("get", f"{_API}/job/job_1/status/")

    def test_a_post_carries_auth_and_json_headers(self, mocker, qoro_service_factory):
        service = qoro_service_factory(auth_token="test_token")
        session_request, plain_request = patch_transport(
            mocker, plain=[http_response(mocker, body={})]
        )

        service._make_request("post", "test", json={"data": 1})

        session_request.assert_not_called()
        plain_request.assert_called_once_with(
            "post",
            f"{_API}/test",
            headers={
                "Authorization": "Bearer test_token",
                "User-Agent": _qoro_service.USER_AGENT,
                "Content-Type": "application/json",
            },
            json={"data": 1},
        )


class _UnavailableServer(ThreadingHTTPServer):
    hits = 0


class _AnswerUnavailable(BaseHTTPRequestHandler):
    """Answers every request with 503, counting each on the server."""

    def _answer(self):
        self.server.hits += 1
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_GET = do_POST = _answer

    def log_message(self, format, *args):
        pass


@pytest.fixture
def unavailable_api(mocker):
    """A local API that answers 503 to everything, with retry backoff off."""
    server = _UnavailableServer(("127.0.0.1", 0), _AnswerUnavailable)
    Thread(target=server.serve_forever, daemon=True).start()
    mocker.patch.object(
        _qoro_service, "API_URL", f"http://127.0.0.1:{server.server_port}"
    )
    mocker.patch.object(_qoro_service.retry_configuration, "backoff_factor", 0)
    yield server
    server.shutdown()
    server.server_close()


def _answer_every_request(mocker, service):
    """Answer every request with a job id, so any number of chunks is accepted."""
    response = mocker.MagicMock(
        status_code=HTTPStatus.OK, json=lambda: {"job_id": "job_1"}
    )
    return mocker.patch.object(service, "_make_request", return_value=response)


def _add_circuits_bodies(mock_make_request) -> list[dict]:
    return [call.kwargs["json"] for call in mock_make_request.call_args_list[1:]]


def _cap_circuits_per_request(mocker, n_circuits: int) -> None:
    mocker.patch(f"{_qoro_service.__name__}._MAX_CIRCUITS_PER_REQUEST", new=n_circuits)


def _replay_as_service(bodies: list[dict]) -> list[tuple]:
    """Each circuit's ``(label, observables, shots)`` as usher's upload serializer
    stores them, with map ranges clipped to the request's circuits."""
    stored = []
    for body in bodies:
        labels = list(body["circuits"])
        n = len(labels)
        observables = [body.get("observables")] * n
        if body.get("circuit_ham_map"):
            groups = body["observables"].split("|")
            assert len(body["circuit_ham_map"]) == len(groups)
            observables = [None] * n
            for (start, end), group in zip(body["circuit_ham_map"], groups):
                for index in range(*slice(start, end).indices(n)):
                    observables[index] = group
        shots = [body.get("shots")] * n
        if "shot_groups" in body:
            assert "shots" not in body and body["shot_groups"]
            shots = expand_shot_groups(body["shot_groups"], n)
        stored += zip(labels, observables, shots, strict=True)
    return stored


def _vjp_add_bodies(mocker, service) -> list[dict]:
    """The ``add_circuits/`` bodies ``service`` sends for the test VJP payload."""
    transport = mocker.patch.object(
        service, "_make_request", side_effect=make_vjp_transport(mocker)
    )
    service.submit_vjp([make_vjp_payload()], ham_ops="ZZ;XI", cotangents=VJP_COTANGENTS)
    return [
        call.kwargs["json"]
        for call in transport.call_args_list
        if call.args[1].endswith("add_circuits/")
    ]


def test_add_circuits_answered_with_created_is_accepted(mocker, qoro_service_factory):
    service = qoro_service_factory()
    mocker.patch.object(
        service,
        "_make_request",
        side_effect=[
            make_mock_init_response(mocker),
            make_mock_add_response(mocker, HTTPStatus.CREATED),
        ],
    )

    assert service.submit_circuits({"c1": QASM_X_ON_FIRST_QUBIT}).job_id == (
        "mock_job_id"
    )


@pytest.mark.parametrize(
    "text, summary",
    [
        (
            "<!DOCTYPE html><HTML><body>Bad gateway</body></html>",
            f"(HTML error page from {_API}/endpoint; upstream may be down or timed out)",
        ),
        ("x" * 500, "x" * 500),
        ("x" * 501, "x" * 500 + "..."),
        ("", ""),
    ],
    ids=["html-page", "500-chars-kept", "longer-truncated", "empty-body"],
)
def test_non_json_error_bodies_are_summarised(
    mocker, qoro_service_factory, text, summary
):
    service = qoro_service_factory()
    response = http_response(
        mocker, HTTPStatus.BAD_GATEWAY, text=text, reason="Bad Gateway"
    )
    patch_transport(mocker, session=[response])

    with pytest.raises(
        requests.HTTPError, match=exact_match(f"502 Bad Gateway: {summary}")
    ) as exc_info:
        service.test_connection()

    assert exc_info.value.response is response


def test_a_400_on_results_means_the_job_is_still_running(mocker, qoro_service_factory):
    service = qoro_service_factory()
    patch_transport(
        mocker,
        session=[
            http_response(mocker, HTTPStatus.BAD_REQUEST, body={}, reason="Bad Request")
        ],
    )

    with pytest.raises(
        requests.HTTPError,
        match=exact_match(
            "400 Bad Request: Job results not available, likely job is still running"
        ),
    ):
        service.get_job_results(make_execution_result())


def test_other_result_errors_keep_their_details(mocker, qoro_service_factory):
    service = qoro_service_factory()
    patch_transport(
        mocker,
        session=[
            http_response(
                mocker,
                HTTPStatus.BAD_GATEWAY,
                body={"detail": "down"},
                reason="Bad Gateway",
            )
        ],
    )

    with pytest.raises(
        requests.HTTPError, match=exact_match('502 Bad Gateway: {"detail": "down"}')
    ) as exc_info:
        service.get_job_results(make_execution_result())

    assert exc_info.value.response.status_code == HTTPStatus.BAD_GATEWAY


def test_y_terms_are_submitted(submit_circuits_mock):
    service, mock_request = submit_circuits_mock
    service.submit_circuits({"c1": QASM_X_ON_FIRST_QUBIT}, ham_ops="XY;YZ")

    body = mock_request.call_args_list[1].kwargs["json"]
    assert body["observables"] == compress_ham_ops("XY;YZ")


def test_bound_circuits_are_appended_compressed(mocker, qoro_service_factory):
    service = qoro_service_factory()
    mock_request = mocker.patch.object(
        service,
        "_make_request",
        side_effect=[make_mock_init_response(mocker), make_mock_add_response(mocker)],
    )

    service.submit_circuits({"c1": QASM_X_ON_FIRST_QUBIT})

    assert _add_circuits_bodies(mock_request) == [
        {
            "circuits": {"c1": compress_text(QASM_X_ON_FIRST_QUBIT)},
            "mode": "append",
            "finalized": "true",
            "shots": service.shots,
        }
    ]


_SEVEN_CIRCUITS = {f"c{i}": QASM_X_ON_FIRST_QUBIT for i in range(7)}


@pytest.mark.parametrize(
    "submit_kwargs, observables, shots",
    [
        (
            {"shot_groups": [[0, 3, 100], [3, 4, 200], [4, 7, 300]]},
            [None] * 7,
            [100] * 3 + [200] + [300] * 3,
        ),
        (
            {"ham_ops": "ZZ;XX|YY|XZ", "circuit_ham_map": [[0, 3], [3, 4], [4, 7]]},
            [compress_ham_ops("ZZ;XX")] * 3
            + [compress_ham_ops("YY")]
            + [compress_ham_ops("XZ")] * 3,
            [None] * 7,
        ),
        ({"ham_ops": "ZZ;XX"}, [compress_ham_ops("ZZ;XX")] * 7, [None] * 7),
        ({"ham_ops": "ZZ|XX"}, [compress_ham_ops("ZZ;XX")] * 7, [None] * 7),
    ],
    ids=["shot-groups", "observable-groups", "one-observable", "groups-without-map"],
)
@pytest.mark.parametrize(
    "cap, request_sizes",
    [(None, [7]), (7, [7]), (1, [1] * 7), (3, [3, 3, 1])],
    ids=["one-request", "exactly-the-cap", "request-per-circuit", "uneven"],
)
def test_the_service_stores_each_circuit_with_its_own_values(
    mocker,
    qoro_service_factory,
    submit_kwargs,
    observables,
    shots,
    cap,
    request_sizes,
):
    if cap is not None:
        _cap_circuits_per_request(mocker, cap)
    service = qoro_service_factory()
    mock_request = _answer_every_request(mocker, service)

    service.submit_circuits(_SEVEN_CIRCUITS, **submit_kwargs)

    bodies = _add_circuits_bodies(mock_request)
    assert [len(body["circuits"]) for body in bodies] == request_sizes
    assert _replay_as_service(bodies) == list(zip(_SEVEN_CIRCUITS, observables, shots))


def test_every_split_request_carries_the_job_shots(mocker, qoro_service_factory):
    _cap_circuits_per_request(mocker, 3)
    service = qoro_service_factory()
    mock_request = _answer_every_request(mocker, service)

    service.submit_circuits(_SEVEN_CIRCUITS)

    bodies = _add_circuits_bodies(mock_request)
    assert [(body["mode"], body["shots"]) for body in bodies] == [
        ("append", service.job_config.shots)
    ] * 3


@pytest.mark.parametrize(
    "circuit_ham_map, message",
    [
        (
            [[0, 3]],
            "circuit_ham_map length (1) must match number of ham_ops groups (2).",
        ),
        (
            [[0, 1], [1, 2]],
            "circuit_ham_map does not cover every circuit; missing indices [2].",
        ),
    ],
    ids=["wrong-length", "gap"],
)
def test_a_malformed_circuit_ham_map_is_refused_before_any_request(
    mocker, qoro_service_factory, circuit_ham_map, message
):
    service = qoro_service_factory()
    transport = mocker.patch.object(service, "_make_request")
    circuits = {f"c{i}": QASM_X_ON_FIRST_QUBIT for i in range(3)}

    with pytest.raises(ValueError, match=exact_match(message)):
        service.submit_circuits(
            circuits, ham_ops="ZZ|XX", circuit_ham_map=circuit_ham_map
        )
    transport.assert_not_called()


def _random_ham_ops(n_terms: int, n_qubits: int) -> str:
    rng = np.random.default_rng(7)
    return ";".join(
        "".join(rng.choice(list("IXYZ"), size=n_qubits)) for _ in range(n_terms)
    )


@pytest.mark.parametrize(
    "n_param_sets, submit_kwargs, request_sizes",
    [
        (100, {}, [7] * 14 + [2]),
        (40, {"ham_ops": _random_ham_ops(30, 40)}, [7] * 5 + [5]),
    ],
    ids=["parametric", "parametric-ham-ops"],
)
def test_no_parametric_request_holds_more_rows_than_the_cap(
    mocker, qoro_service_factory, n_param_sets, submit_kwargs, request_sizes
):
    _cap_circuits_per_request(mocker, 7)
    service = qoro_service_factory()
    mock_request = _answer_every_request(mocker, service)

    service.submit_circuits(
        [make_qasm_payload(n_param_sets=n_param_sets, n_params=2)], **submit_kwargs
    )

    bodies = _add_circuits_bodies(mock_request)
    assert [len(body["parameter_sets"]) for body in bodies] == request_sizes


def test_numpy_shot_groups_are_sent_as_plain_json(mocker, qoro_service_factory):
    service = qoro_service_factory()
    mock_request = _answer_every_request(mocker, service)
    circuits = {f"c{i}": QASM_X_ON_FIRST_QUBIT for i in range(4)}

    service.submit_circuits(
        circuits, shot_groups=np.array([[0, 2, 100], [2, 4, 200]], dtype=np.int64)
    )

    (body,) = _add_circuits_bodies(mock_request)
    assert json.loads(json.dumps(body))["shot_groups"] == [[0, 2, 100], [2, 4, 200]]


def test_numpy_circuit_ham_map_is_sent_as_plain_json(mocker, qoro_service_factory):
    service = qoro_service_factory()
    mock_request = _answer_every_request(mocker, service)
    circuits = {f"c{i}": QASM_X_ON_FIRST_QUBIT for i in range(4)}

    service.submit_circuits(
        circuits,
        ham_ops="ZZ;XX|YY",
        circuit_ham_map=[[np.int64(0), np.int32(2)], [np.int64(2), np.int64(4)]],
    )

    (body,) = _add_circuits_bodies(mock_request)
    assert json.loads(json.dumps(body))["circuit_ham_map"] == [[0, 2], [2, 4]]


def test_numpy_parameter_values_are_sent_as_plain_json(mocker, qoro_service_factory):
    service = qoro_service_factory()
    mock_request = _answer_every_request(mocker, service)
    payload = replace(
        make_qasm_payload(n_param_sets=1, n_params=2),
        parameter_sets=(("iter_0", (np.float32(0.5), np.int64(2))),),
    )

    service.submit_circuits([payload])

    (body,) = _add_circuits_bodies(mock_request)
    (row,) = json.loads(json.dumps(body))["parameter_sets"]
    assert row == {"label": "iter_0", "values": [0.5, 2.0]}


@pytest.mark.parametrize(
    "job_config",
    [None, JobConfig(simulator_cluster=SimulatorCluster(name="qoro_maestro"))],
    ids=["service-default", "unset-on-job-config"],
)
def test_packing_is_off_unless_asked_for(submit_circuits_mock, job_config):
    service, mock_request = submit_circuits_mock

    service.submit_circuits({"c1": QASM_MINIMAL}, job_config=job_config)

    assert _init_payload(mock_request) == {
        "tag": service.job_config.tag,
        "job_type": "EXECUTE",
        "use_packing": False,
        "simulator_cluster": "qoro_maestro",
    }


def test_construction_fetches_the_available_targets(mocker, qoro_service_factory):
    request = mocker.MagicMock(return_value=mocker.MagicMock(json=list))

    qoro_service_factory(construction_request=request)

    assert [call.args for call in request.call_args_list] == [
        ("get", "qpusystem/"),
        ("get", "simulatorcluster/"),
    ]
    assert all("timeout" in call.kwargs for call in request.call_args_list)


@pytest.mark.parametrize(
    "send, body, expected",
    [
        (lambda s: s.test_connection(), {}, ("get", "")),
        (lambda s: s.get_credit_balance(), {}, ("get", "credits/")),
        (lambda s: s.get_credit_transactions(), {}, ("get", "credits/transactions/")),
        (
            lambda s: s.fetch_vendor_blueprints(),
            {},
            ("get", "vendor-config-blueprint/"),
        ),
        (
            lambda s: s.delete_job(make_execution_result("job_1")),
            {},
            ("delete", "job/job_1"),
        ),
        (
            lambda s: s.cancel_job(make_execution_result("job_1")),
            {},
            ("post", "job/job_1/cancel/"),
        ),
        (
            lambda s: s.poll_job_status(make_execution_result("job_1")),
            {"status": "RUNNING"},
            ("get", "job/job_1/status/"),
        ),
        (
            lambda s: s.get_maestro_config(make_execution_result("job_1")),
            {"maestro_config": None},
            ("get", "job/job_1/execution_config/"),
        ),
    ],
    ids=[
        "test_connection",
        "credit_balance",
        "credit_transactions",
        "vendor_blueprints",
        "delete_job",
        "cancel_job",
        "job_status",
        "execution_config",
    ],
)
def test_each_request_targets_its_endpoint(
    mocker, qoro_service_factory, send, body, expected
):
    service = qoro_service_factory()
    mock_request = mocker.patch.object(
        service, "_make_request", return_value=mocker.MagicMock(json=lambda: body)
    )

    send(service)

    assert mock_request.call_args.args == expected
    assert "timeout" in mock_request.call_args.kwargs


@pytest.mark.parametrize("working_folder", [".", "sub"], ids=["here", "parent"])
def test_the_api_key_is_read_from_a_dotenv_in_the_working_folder_or_a_parent(
    tmp_path, monkeypatch, qoro_service_factory, working_folder
):
    (tmp_path / ".env").write_text("QORO_API_KEY=dotenv_key\n")
    (tmp_path / working_folder).mkdir(exist_ok=True)
    monkeypatch.chdir(tmp_path / working_folder)
    monkeypatch.delenv("QORO_API_KEY", raising=False)

    assert qoro_service_factory(auth_token=None).auth_token == "Bearer dotenv_key"


def test_user_agent_names_the_installed_version(mocker):
    version = mocker.patch.object(
        _qoro_service.metadata, "version", return_value="9.9.9"
    )

    assert _qoro_service._build_user_agent().startswith("divi/9.9.9 (python=")
    version.assert_called_once_with("qoro-divi")


def test_user_agent_without_package_metadata(mocker):
    mocker.patch.object(
        _qoro_service.metadata, "version", side_effect=metadata.PackageNotFoundError
    )

    assert _qoro_service._build_user_agent().startswith("divi/unknown (python=")


@pytest.fixture
def make_service_with_targets(mocker, qoro_service_factory):
    """Build a service whose key sees QPU system ``hw`` and clusters ``eon_cpu``, ``qoro_maestro``."""
    listings = {
        "qpusystem/": [{"name": "hw", "qpus": []}],
        "simulatorcluster/": [{"name": "eon_cpu"}, {"name": "qoro_maestro"}],
    }

    def answer(method, endpoint, **kwargs):
        return mocker.MagicMock(json=lambda: listings[endpoint])

    def _make(**kwargs):
        return qoro_service_factory(
            construction_request=mocker.MagicMock(side_effect=answer), **kwargs
        )

    return _make


def test_an_empty_saved_file_keeps_the_built_in_default(
    defaults_file, make_service_with_targets
):
    defaults_file.parent.mkdir(parents=True)
    defaults_file.write_text("{}")

    assert (
        make_service_with_targets().job_config.simulator_cluster.name == "qoro_maestro"
    )


def test_the_saved_target_and_shot_count_are_the_defaults(
    defaults_file, make_service_with_targets
):
    save_defaults(
        defaults_file,
        job_config=JobConfig(simulator_cluster="eon_cpu", shots=2000),
    )

    service = make_service_with_targets()

    assert service.job_config.simulator_cluster.name == "eon_cpu"
    assert service.shots == 2000


def test_passed_configs_replace_the_saved_ones(
    defaults_file, make_service_with_targets
):
    save_defaults(
        defaults_file,
        job_config=JobConfig(simulator_cluster="eon_cpu", shots=2000),
        maestro_config=MaestroConfig(max_bond_dimension=64, seed=7),
        device_config=DeviceConfig(use_mitigation=True),
    )
    passed = {
        "job_config": JobConfig(qpu_system="hw"),
        "maestro_config": MaestroConfig(max_bond_dimension=8),
        "device_config": DeviceConfig(transpile_optimization_level=1),
    }

    service = make_service_with_targets(**passed)

    assert service.job_config.qpu_system.name == "hw"
    assert service.job_config.shots == 1000
    assert service.maestro_config == passed["maestro_config"]
    assert service.device_config == passed["device_config"]


def test_a_passed_target_replaces_a_saved_one_the_key_can_no_longer_use(
    defaults_file, make_service_with_targets
):
    save_defaults(defaults_file, job_config=JobConfig(qpu_system="gone"))

    service = make_service_with_targets(
        job_config=JobConfig(simulator_cluster="eon_cpu")
    )

    assert service.job_config.simulator_cluster.name == "eon_cpu"


def test_saved_maestro_and_device_configs_become_the_defaults(
    defaults_file, make_service_with_targets
):
    save_defaults(
        defaults_file,
        maestro_config=MaestroConfig(max_bond_dimension=64),
        device_config=DeviceConfig(use_mitigation=True),
    )

    service = make_service_with_targets()

    assert service.maestro_config == MaestroConfig(max_bond_dimension=64)
    assert service.device_config == DeviceConfig(use_mitigation=True)


def test_an_unknown_saved_target_names_the_file_and_how_to_fix_it(
    defaults_file, make_service_with_targets
):
    save_defaults(defaults_file, job_config=JobConfig(qpu_system="gone"))

    with pytest.raises(ValueError) as exc_info:
        make_service_with_targets()

    message = str(exc_info.value)
    assert message.startswith(f"{defaults_file}: ")
    assert "'gone'" in message and "['hw']" in message
    assert message.endswith(f"\n{SAVED_DEFAULTS_HINT}")


def test_an_unknown_passed_target_does_not_blame_the_file(
    defaults_file, make_service_with_targets
):
    save_defaults(defaults_file, job_config=JobConfig(qpu_system="hw"))

    with pytest.raises(ValueError, match="nope") as exc_info:
        make_service_with_targets(job_config=JobConfig(qpu_system="nope"))

    assert str(defaults_file) not in str(exc_info.value)


def test_a_bad_saved_file_stops_construction(defaults_file, make_service_with_targets):
    defaults_file.parent.mkdir(parents=True)
    defaults_file.write_text("{not json")

    with pytest.raises(ValueError) as exc_info:
        make_service_with_targets()

    message = str(exc_info.value)
    assert message.startswith(str(defaults_file))
    assert message.count(str(defaults_file)) == 1
    assert message.endswith(f"\n{SAVED_DEFAULTS_HINT}")


def test_the_file_is_not_read_when_every_config_is_passed(
    defaults_file, make_service_with_targets
):
    defaults_file.parent.mkdir(parents=True)
    defaults_file.write_text("{not json")

    service = make_service_with_targets(
        job_config=JobConfig(simulator_cluster="eon_cpu"),
        maestro_config=MaestroConfig(),
        device_config=DeviceConfig(),
    )

    assert service.job_config.simulator_cluster.name == "eon_cpu"


def test_saved_defaults_can_be_turned_off(defaults_file, make_service_with_targets):
    defaults_file.parent.mkdir(parents=True)
    defaults_file.write_text("{not json")

    service = make_service_with_targets(use_saved_defaults=False)

    assert service.job_config.simulator_cluster.name == "qoro_maestro"


def test_the_saved_defaults_in_use_are_logged_with_the_file(
    defaults_file, make_service_with_targets, caplog
):
    save_defaults(
        defaults_file,
        job_config=JobConfig(simulator_cluster="eon_cpu", shots=2000),
        maestro_config=MaestroConfig(max_bond_dimension=64),
    )
    caplog.set_level(logging.INFO, logger="divi.backends.runners._qoro")

    make_service_with_targets(job_config=JobConfig(qpu_system="hw"))

    assert caplog.messages == [
        f"Using saved defaults from {defaults_file}: maestro_config"
    ]


def test_nothing_is_logged_without_saved_defaults(make_service_with_targets, caplog):
    caplog.set_level(logging.INFO, logger="divi.backends.runners._qoro")

    make_service_with_targets()

    assert caplog.messages == []


def test_circuit_packing_reads_the_same_with_and_without_saved_defaults(
    defaults_file, make_service_with_targets
):
    without = make_service_with_targets().job_config.use_circuit_packing
    save_defaults(defaults_file, job_config=JobConfig(simulator_cluster="eon_cpu"))

    with_saved = make_service_with_targets().job_config.use_circuit_packing

    assert without == with_saved


class TestContracts(AsyncRunnerContractsBase):
    """Shared :class:`~divi.backends.CircuitRunner` behavioural contracts."""

    @pytest.fixture()
    def contract_runner_disabled(self, mocker, qoro_service_factory):
        return _contract_qoro_runner(mocker, qoro_service_factory, track_depth=False)

    @pytest.fixture()
    def contract_runner_enabled(self, mocker, qoro_service_factory):
        return _contract_qoro_runner(mocker, qoro_service_factory, track_depth=True)


# --- Integration Tests (require API key) ---


@pytest.mark.requires_api_key
class TestQoroServiceWithApiKey:
    """Integration tests for the QoroService, requiring a valid API key."""

    @pytest.fixture(autouse=True)
    def auto_cleanup(self, qoro_service):
        """Automatically deletes all jobs submitted during a test."""
        jobs = []
        original_submit = qoro_service.submit_circuits

        def tracking_submit(*args, **kwargs):
            result = original_submit(*args, **kwargs)
            jobs.append(result)
            return result

        qoro_service.submit_circuits = tracking_submit
        yield
        for result in jobs:
            try:
                qoro_service.delete_job(result)
            except Exception:
                pass

    def test_initialization_with_deactivated_token(self, locked_account_key):
        """Test that initializing with a deactivated token raises 401."""
        with pytest.raises(requests.exceptions.HTTPError, match="401 Unauthorized"):
            QoroService(auth_token=locked_account_key)

    def test_service_connection_test(self, qoro_service):
        """Tests the connection to the live service."""
        response = qoro_service.test_connection()
        assert response.status_code == 200, "Connection should be successful"

    def test_submit_and_cancel_circuits(self, qoro_service, long_running_circuits):
        """Tests submitting and then cancelling circuits."""
        result = qoro_service.submit_circuits(long_running_circuits)

        assert isinstance(result, ExecutionResult), "Should return ExecutionResult"
        assert result.job_id is not None, "Job ID should be present"

        cancel_response = qoro_service.cancel_job(result)
        assert cancel_response.status_code == HTTPStatus.OK, (
            "Cancel should be successful"
        )
        cancel_result = cancel_response.json()
        assert isinstance(cancel_result, dict), "Cancel result should be a dict"
        assert cancel_result["status"] == "cancelled", "Status should be cancelled"
        assert cancel_result["job_id"] == result.job_id, "Job ID should match"
        assert "circuits_cancelled" in cancel_result, (
            "Should include circuits_cancelled"
        )

    def test_cancel_completed_job_fails(self, qoro_service, circuits):
        """Tests that cancelling a completed job fails with 409 Conflict."""
        # Use only one circuit for a quicker test
        single_circuit = {"circuit_1": circuits["circuit_0"]}
        result = qoro_service.submit_circuits(single_circuit)

        # Wait for job to complete
        status = qoro_service.poll_job_status(result, loop_until_complete=True)
        assert status == JobStatus.COMPLETED, "Job should complete"

        # Try to cancel completed job - should fail
        with pytest.raises(requests.exceptions.HTTPError) as exc_info:
            qoro_service.cancel_job(result)

        # Should be 409 Conflict
        assert exc_info.value.response.status_code == HTTPStatus.CONFLICT, (
            "Cancelling completed job should return 409 Conflict"
        )

    def test_cancel_nonexistent_job_fails(self, qoro_service):
        """Tests that cancelling a non-existent job fails."""
        fake_job_id = "nonexistent-job-id-12345"

        # Try to cancel non-existent job - should fail
        with pytest.raises(requests.exceptions.HTTPError) as exc_info:
            qoro_service.cancel_job(make_execution_result(fake_job_id))

        # Should be 404 Not Found or 403 Forbidden
        assert exc_info.value.response.status_code in [
            HTTPStatus.NOT_FOUND,
            HTTPStatus.FORBIDDEN,
        ], "Cancelling non-existent job should return 404 or 403"

    def test_get_job_status(self, qoro_service, circuits):
        """Tests retrieving the status of a submitted job."""
        result = qoro_service.submit_circuits(circuits)
        status = qoro_service.poll_job_status(result)

        assert status is not None, "Status should not be None"
        assert status in JobStatus, "Status should be a valid JobStatus"

    def test_retry_get_job_status(self, qoro_service, circuits):
        """Tests the retry mechanism for polling job status."""
        # Create the temp service BEFORE submitting so its constructor overhead
        # (fetch_qpu_systems, fetch_simulator_clusters) doesn't give the job
        # time to complete on the server.
        qoro_service_temp = QoroService(
            qoro_service.auth_token.split(" ")[1], max_retries=2, polling_interval=0.01
        )

        result = qoro_service.submit_circuits(circuits)

        with pytest.raises(MaxRetriesReachedError):
            qoro_service_temp.poll_job_status(result, loop_until_complete=True)

    def test_fetch_qpu_systems(self, qoro_service):
        """Tests fetching the list of QPU systems."""
        systems = qoro_service.fetch_qpu_systems()
        assert isinstance(systems, list)
        assert systems
        for system in systems:
            assert isinstance(system, QPUSystem)
            assert system.name
            assert all(qpu.q_bits > 0 for qpu in system.qpus)

    def test_qpu_listing_reports_each_qpus_vendor(self, qoro_service):
        vendors = set(qoro_service.fetch_vendor_blueprints())

        for system in qoro_service.fetch_qpu_systems():
            assert all(qpu.vendor_type in vendors for qpu in system.qpus)

    def test_fetch_vendor_blueprints(self, qoro_service):
        """Tests fetching the vendor config blueprints."""
        blueprints = qoro_service.fetch_vendor_blueprints()
        assert isinstance(blueprints, dict)
        for vendor, blueprint in blueprints.items():
            assert isinstance(vendor, str)
            assert isinstance(blueprint["label"], str)
            for section in ("credentials", "device"):
                assert all(isinstance(key, str) for key in blueprint[section])
                assert all("name" not in spec for spec in blueprint[section].values())

    def test_get_job_results(self, qoro_service, circuits):
        """Tests submitting a job, polling until complete, and fetching results."""
        # Use only one circuit for a quicker test
        single_circuit = {"circuit_1": circuits["circuit_0"]}
        result = qoro_service.submit_circuits(single_circuit)

        # Poll for completion
        status = qoro_service.poll_job_status(result, loop_until_complete=True)
        assert status == JobStatus.COMPLETED

        # Fetch results
        completed_result = qoro_service.get_job_results(result)
        assert isinstance(completed_result, ExecutionResult)
        assert completed_result.results is not None
        results = completed_result.results
        assert isinstance(results, list)
        assert len(results) == 1
        assert "label" in results[0]
        assert "results" in results[0]
        assert isinstance(results[0]["results"], dict)

    def test_get_job_results_expectation_value(self, qoro_service, circuits):
        """Tests submitting an expectation value job and fetching results."""
        # Use only one circuit for a quicker test
        single_circuit = {"circuit_1": circuits["circuit_0"]}
        ham_ops = "ZIII;IZII;IIZI;IIIZ"
        result = qoro_service.submit_circuits(single_circuit, ham_ops=ham_ops)

        # Poll for completion
        status = qoro_service.poll_job_status(result, loop_until_complete=True)
        assert status == JobStatus.COMPLETED

        # Fetch results
        completed_result = qoro_service.get_job_results(result)
        assert isinstance(completed_result, ExecutionResult)
        assert completed_result.results is not None
        results = completed_result.results
        assert isinstance(results, list)
        assert len(results) == 1
        assert "label" in results[0]
        assert "results" in results[0]

        # For expectation value jobs, results should be a dict of {str: float}
        exp_values = results[0]["results"]
        assert isinstance(exp_values, dict)
        ham_terms = ham_ops.split(";")
        assert len(exp_values) == len(ham_terms)
        assert set(exp_values.keys()) == set(ham_terms)
        # Values should be numeric (float or int)
        assert all(isinstance(val, (float, int)) for val in exp_values.values()), (
            "Expectation values should be numeric"
        )

    def test_a_split_upload_measures_what_one_upload_does(self, mocker, qoro_service):
        """Every circuit keeps its group when the job is split mid-group."""
        header = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n'
        idle = header + "id q[0];\nid q[1];\n"
        hadamards = header + "h q[0];\nh q[1];\n"
        circuits = {f"c{i}": idle if i < 3 else hadamards for i in range(5)}
        observables = {"ham_ops": "ZI;IZ|XX;ZZ", "circuit_ham_map": [[0, 3], [3, 5]]}

        def measure() -> tuple[int, dict]:
            result = qoro_service.submit_circuits(circuits, **observables)
            qoro_service.poll_job_status(result, loop_until_complete=True)
            entries = qoro_service.get_job_results(result).results
            return result.backend_jobs, {e["label"]: e["results"] for e in entries}

        whole_jobs, whole = measure()
        _cap_circuits_per_request(mocker, 2)
        split_jobs, split = measure()

        assert whole_jobs == 1
        assert split_jobs == 3
        assert split == whole
        assert whole["c0"] == pytest.approx({"ZI": 1.0, "IZ": 1.0})
        assert whole["c4"] == pytest.approx({"XX": 1.0, "ZZ": 0.0})

    def test_get_job_results_wide_register(self, qoro_service):
        """Regression test: circuits with >64 qubits must return properly
        decoded bitstrings.

        An earlier version of the histogram decoder used a signed ``int64``
        accumulator, so any histogram index ``>= 2**63`` overflowed and
        rendered either with a ``-`` prefix (length ``n_qubits + 1``) or
        silently-truncated content.  This end-to-end test pushes a
        70-qubit job through the live backend and verifies the client
        decode path produces well-formed bitstrings.

        The circuit X's qubits 5 and 64, which are symmetric around the
        70-qubit register's midpoint, so the integer value of each
        returned bitstring is ``2**64 + 2**5`` regardless of the
        backend's bit endianness — guaranteeing that the wide-register
        decode path is actually exercised.
        """
        n_qubits = 70
        qasm_lines = [
            "OPENQASM 2.0;",
            'include "qelib1.inc";',
            f"qreg q[{n_qubits}];",
            f"creg c[{n_qubits}];",
            "h q[0];",  # give the histogram more than one outcome
            "x q[5];",
            "x q[64];",
        ]
        qasm_lines.extend(f"measure q[{i}] -> c[{i}];" for i in range(n_qubits))
        qasm = "\n".join(qasm_lines) + "\n"

        result = qoro_service.submit_circuits(
            {"wide_register_circuit": qasm},
            maestro_config=_LIVE_MAESTRO_CONFIG,
        )

        status = qoro_service.poll_job_status(result, loop_until_complete=True)
        assert status == JobStatus.COMPLETED

        completed = qoro_service.get_job_results(result)
        assert isinstance(completed, ExecutionResult)
        assert completed.results is not None
        results = completed.results
        assert len(results) == 1

        hist = results[0]["results"]
        assert isinstance(hist, dict)
        assert len(hist) >= 1, "Expected at least one bitstring outcome"

        for key, count in hist.items():
            assert isinstance(key, str)
            assert len(key) == n_qubits, (
                f"Bitstring width mismatch: got {len(key)}, expected {n_qubits}"
            )
            assert set(key) <= {
                "0",
                "1",
            }, f"Bitstring contains non-binary chars: {key!r}"
            assert isinstance(count, int) and count > 0

        # Confirm the wide-decoder path was actually exercised: at least
        # one returned index must exceed ``2**63``.
        max_index = max(int(key, 2) for key in hist)
        assert max_index >= (1 << 63), (
            f"Expected max index >= 2**63 to exercise the wide-decoder path, "
            f"got {max_index}"
        )

    def test_partial_measurement_returns_full_width_keys(self, qoro_service):
        """Contract for the measure-only-relevant-qubits optimization: a circuit
        that declares ``creg c[n]`` but measures a subset of qubits must still
        return full-width ``n``-bit histogram keys, with the unmeasured
        classical bits reading 0 — never narrowed to only the measured clbits.

        Positional decoding in ``_batched_expectation`` (expval path) and the
        PCE parity decoder assumes each qubit sits at a fixed bitstring
        position; a narrowed key would silently misalign every position. The circuit X's
        all three qubits but measures only q0 and q2, so a full-width result is
        ``2`` ones (the measured qubits) and ``1`` zero (unmeasured c1).
        """
        n_qubits = 3
        qasm = (
            'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
            f"qreg q[{n_qubits}];\ncreg c[{n_qubits}];\n"
            "x q[0];\nx q[1];\nx q[2];\n"
            "measure q[0] -> c[0];\nmeasure q[2] -> c[2];\n"
        )
        result = qoro_service.submit_circuits({"partial_meas": qasm})

        status = qoro_service.poll_job_status(result, loop_until_complete=True)
        assert status == JobStatus.COMPLETED

        completed = qoro_service.get_job_results(result)
        hist = completed.results[0]["results"]
        assert isinstance(hist, dict) and hist

        for key, count in hist.items():
            assert len(key) == n_qubits, (
                f"expected full-width {n_qubits}-bit keys, got {key!r}"
            )
            assert set(key) <= {"0", "1"}
            assert isinstance(count, int) and count > 0
            # Endianness-agnostic: measured q0,q2 = 1, unmeasured c1 = 0.
            assert key.count("1") == 2 and key.count("0") == 1

    def test_noise_model_round_trips_through_the_service(self, qoro_service, circuits):
        """The service stores a noise model's calls exactly as sent."""
        noise_model = maestro.NoiseModel()
        noise_model.set_all_depolarizing(2, 0.02)
        noise_model.set_multi_correlated_ou(1, [(15.0, 0.5), (3.0, 2.0)], 1e-7)
        sent = MaestroConfig(noise_model=noise_model)
        result = qoro_service.submit_circuits(
            {"circuit_1": circuits["circuit_0"]}, maestro_config=sent
        )

        stored = qoro_service.get_maestro_config(result)
        assert maestro_config_to_payload(stored) == maestro_config_to_payload(sent)

    def test_submit_with_maestro_config(self, qoro_service, circuits):
        single_circuit = {"circuit_1": circuits["circuit_0"]}
        result = qoro_service.submit_circuits(
            single_circuit, maestro_config=_LIVE_MAESTRO_CONFIG
        )

        assert qoro_service.get_maestro_config(result) == _LIVE_MAESTRO_CONFIG
        assert qoro_service.get_device_config(result) is None

    @pytest.fixture()
    def qpu_job_config(self, qoro_service):
        systems = qoro_service.fetch_qpu_systems()
        if not systems:
            pytest.skip("The API key sees no QPU system.")
        return JobConfig(qpu_system=systems[0])

    def test_device_config_round_trips_through_the_service(
        self, mocker, qoro_service, circuits, qpu_job_config
    ):
        """Every option kind is stored as sent; the job stays unfinalised, so no QPU runs it."""
        live_request = qoro_service._make_request

        def init_only(method, endpoint, **kwargs):
            if endpoint.endswith("add_circuits/"):
                return mocker.Mock()
            return live_request(method, endpoint, **kwargs)

        mocker.patch.object(qoro_service, "_make_request", side_effect=init_only)
        sent = DeviceConfig(
            transpile_optimization_level=1,
            transpile_approximation_degree=0.5,
            transpile_initial_layout=[0, 1],
            twirling_enable_gates=True,
            twirling_num_randomizations="auto",
            twirling_strategy="active-accum",
            execution_max_time=3600,
            aggressive_compiling=False,
            device_max_shots_per_batch=100,
        )

        result = qoro_service.submit_circuits(
            {"circuit_1": circuits["circuit_0"]},
            device_config=sent,
            job_config=qpu_job_config,
        )

        assert qoro_service.get_device_config(result) == sent
        assert qoro_service.poll_job_status(result) == JobStatus.PENDING

    @pytest.mark.parametrize(
        "device_config, key",
        [
            (DeviceConfig(transpilation_level=2), "TRANSPILATION_LEVEL"),
            (
                DeviceConfig(transpile_optimization_level=9),
                "TRANSPILE_OPTIMIZATION_LEVEL",
            ),
            (
                DeviceConfig(transpile_optimization_level="high"),
                "TRANSPILE_OPTIMIZATION_LEVEL",
            ),
            (DeviceConfig(use_mitigation="maybe"), "USE_MITIGATION"),
        ],
        ids=["unknown_key", "out_of_range_value", "wrong_type", "bad_toggle"],
    )
    def test_the_service_refuses_a_bad_device_config(
        self, qoro_service, circuits, qpu_job_config, device_config, key
    ):
        with pytest.raises(requests.exceptions.HTTPError) as exc_info:
            qoro_service.submit_circuits(
                {"circuit_1": circuits["circuit_0"]},
                device_config=device_config,
                job_config=qpu_job_config,
            )

        response = exc_info.value.response
        assert response.status_code == HTTPStatus.BAD_REQUEST
        assert key in response.json()["device_config"]

    def test_parametric_submission_resolves_one_circuit_per_param_set(
        self, qoro_service
    ):
        """Each row in ``parameter_sets`` should resolve to one Circuit on
        the backend with the caller-supplied label, so result-label routing
        through :func:`_collapse_to_parent_results` keeps working unchanged."""
        entry = make_qasm_payload(n_param_sets=4, n_params=2, label_prefix="real")
        result = qoro_service.submit_circuits([entry])

        status = qoro_service.poll_job_status(result, loop_until_complete=True)
        assert status == JobStatus.COMPLETED

        raw = qoro_service.get_job_results(result)
        result_labels = {r["label"] for r in raw.results}
        expected_labels = {label for label, _ in entry.parameter_sets}
        assert result_labels == expected_labels

    def test_get_credit_balance(self, qoro_service):
        """Tests fetching credit balance from the live service."""
        result = qoro_service.get_credit_balance()
        assert isinstance(result, dict)
        assert "balance" in result
        assert "total_used" in result
        assert "created_at" in result
        assert "updated_at" in result

    def test_get_credit_transactions(self, qoro_service):
        """Tests fetching credit transactions from the live service."""
        result = qoro_service.get_credit_transactions(page=1, page_size=5)
        assert isinstance(result, dict)
        assert "count" in result
        assert "total_pages" in result
        assert "results" in result
        assert isinstance(result["results"], list)
        if result["results"]:
            tx = result["results"][0]
            assert "id" in tx
            assert "amount" in tx
            assert "transaction_type" in tx
            assert "created_at" in tx

    @pytest.fixture
    def failed_job(self, qoro_service):
        """Creates a pre-failed job and deletes it after the test."""
        result = create_failed_job(qoro_service)
        yield result
        try:
            qoro_service.delete_job(result)
        except Exception:
            pass

    def test_poll_failed_job_status(self, qoro_service, failed_job):
        """Tests that polling a pre-failed job returns FAILED status."""
        status = qoro_service.poll_job_status(failed_job)
        assert status == JobStatus.FAILED

    def test_get_results_of_failed_job(self, qoro_service, failed_job):
        """Tests that fetching results of a failed job raises an error."""
        with pytest.raises(requests.exceptions.HTTPError):
            qoro_service.get_job_results(failed_job)

    def test_cancel_failed_job(self, qoro_service, failed_job):
        """Tests that cancelling a failed job returns 409 Conflict."""
        with pytest.raises(requests.exceptions.HTTPError) as exc_info:
            qoro_service.cancel_job(failed_job)
        assert exc_info.value.response.status_code == HTTPStatus.CONFLICT, (
            "Cancelling a failed job should return 409 Conflict"
        )
