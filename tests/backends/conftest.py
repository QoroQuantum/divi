# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for backend tests."""

import weakref
from contextlib import ExitStack
from http import HTTPStatus

import pytest

import divi.backends.runners._qoro as _qoro_service
from divi.backends import QoroService, QRMIBackend
from tests.backends._helpers import close_if_alive


@pytest.fixture
def qoro_service(api_key):
    """Provides a QoroService instance with a real API token for integration tests."""
    return QoroService(auth_token=api_key)


@pytest.fixture
def qoro_service_factory(mocker):
    """Provides a factory to create mocked QoroService instances.

    Temporarily replaces ``_make_request`` during construction with
    ``construction_request`` (by default a mock answering every request with an
    empty list), so ``fetch_qpu_systems`` and ``fetch_simulator_clusters`` see
    empty responses and a test can inspect the requests construction made. The
    original method is restored immediately after construction, so tests can
    set up their own mocks freely.
    """

    def _factory(*, construction_request=None, **kwargs):
        config = {
            "auth_token": "mock_token",
            "max_retries": 3,
            "polling_interval": 0.01,
        }
        config.update(kwargs)
        if construction_request is None:
            construction_request = mocker.MagicMock(
                return_value=mocker.MagicMock(json=list)
            )

        original = QoroService._make_request
        QoroService._make_request = construction_request
        try:
            service = QoroService(**config)
        finally:
            QoroService._make_request = original
        return service

    return _factory


@pytest.fixture
def submit_circuits_mock(mocker, qoro_service_factory):
    """Mocks the dependencies for submit_circuits and returns the make_request mock."""
    mocker.patch(f"{_qoro_service.__name__}.validate_qasm")

    mock_init_response = mocker.MagicMock()
    mock_init_response.status_code = HTTPStatus.CREATED
    mock_init_response.json.return_value = {"job_id": "mock_job_id"}

    mock_add_response = mocker.MagicMock()
    mock_add_response.status_code = HTTPStatus.OK

    service_instance = qoro_service_factory()
    mock_make_request = mocker.patch.object(
        service_instance,
        "_make_request",
        side_effect=[mock_init_response, mock_add_response, mock_add_response],
    )

    return service_instance, mock_make_request


@pytest.fixture
def circuits():
    """Provides a dictionary of test circuits."""
    test_qasm = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\ncreg c[4];\n'
        "x q[0];\nx q[1];\nry(0) q[2];\ncx q[2],q[3];\ncx q[2],q[0];"
        "cx q[3],q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];"
        "\nmeasure q[2] -> c[2];\nmeasure q[3] -> c[3];\n"
    )
    return {f"circuit_{i}": test_qasm for i in range(10)}


@pytest.fixture
def long_running_circuits():
    """Circuits the cloud takes several seconds to run, so a job can be cancelled
    before it completes."""
    n_qubits, n_layers = 24, 10
    layer = "".join(
        f"h q[{i}];\nrz({0.1 * (k + 1)}) q[{i}];\ncx q[{i}],q[{(i + 1) % n_qubits}];\n"
        for k in range(n_layers)
        for i in range(n_qubits)
    )
    measures = "".join(f"measure q[{i}] -> c[{i}];\n" for i in range(n_qubits))
    qasm = (
        f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[{n_qubits}];\n'
        f"creg c[{n_qubits}];\n{layer}{measures}"
    )
    return {f"circuit_{i}": qasm for i in range(10)}


@pytest.fixture
def make_qrmi_backend():
    """Build a ``QRMIBackend`` on a QRMI resource, closed at teardown if a test
    still holds it."""
    with ExitStack() as stack:

        def _make(resource, **kwargs):
            backend = QRMIBackend(resource, **kwargs)
            stack.callback(close_if_alive, weakref.ref(backend))
            return backend

        yield _make
