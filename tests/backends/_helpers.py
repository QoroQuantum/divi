# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for backend tests."""

import base64
import weakref
import zlib
from collections.abc import Callable
from http import HTTPStatus

import numpy as np
import pytest
from pydantic import ValidationError
from qiskit.circuit import Parameter

from divi.backends import ExecutionResult, JobStatus
from divi.backends.runners import _qoro
from divi.backends.runners._qoro import API_URL
from divi.circuits._payloads import CircuitPayload
from divi.circuits._qasm_template import bind_template, build_template

SHOT_GROUPS_WITH_HAM_OPS_MESSAGE = (
    "shot_groups is incompatible with ham_ops: expectation-value mode is "
    "analytical and ignores shot counts. Pass exactly one."
)

UNMEASURED_QASM = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\n'


def build_unmeasured_message(labels: list[str]) -> str:
    """The error raised when sampling the unmeasured circuits ``labels``."""
    return (
        f"Sampling returns measurement counts, but circuits {labels} have no "
        "classical bits."
    )


def padding_warning(short: str, padded: str) -> str:
    """The warning raised when ``short`` is padded to ``padded`` (first example)."""
    return (
        "Observables shorter than their circuit are padded onto its first "
        f"qubits, e.g. {short!r} -> {padded!r}."
    )


def close_if_alive(reference: weakref.ref) -> None:
    """Close the backend ``reference`` points to, if it still exists."""
    if (backend := reference()) is not None:
        backend.close()


def reset_unknown_message(name: str, suggestion: str) -> str:
    return f"Cannot reset unknown fields {name!r} (did you mean {suggestion!r}?)."


def uncovered_circuits_message(missing: list[int]) -> str:
    return f"Shot ranges do not cover every circuit; missing indices {missing}."


def validation_error_message(build: Callable[[], object]) -> str:
    """The message of the one error a validator raised while ``build`` ran."""
    with pytest.raises(ValidationError) as exc_info:
        build()
    (error,) = exc_info.value.errors()
    return str(error["ctx"]["error"])


def make_execution_result(job_id: str = "test_job") -> ExecutionResult:
    """Helper to create ExecutionResult instances."""
    return ExecutionResult(job_id=job_id)


def make_mock_init_response(mocker, job_id: str = "mock_job_id"):
    """Helper to create mock init response."""
    mock = mocker.MagicMock()
    mock.status_code = HTTPStatus.CREATED
    mock.json.return_value = {"job_id": job_id}
    return mock


def make_mock_add_response(mocker, status_code: int = HTTPStatus.OK):
    """Helper to create mock add_circuits response."""
    mock = mocker.MagicMock()
    mock.status_code = status_code
    return mock


def make_mock_status_response(mocker, status: JobStatus):
    """Helper to create mock status response."""
    return mocker.MagicMock(json=lambda: {"status": status.value})


def http_response(
    mocker, status_code=HTTPStatus.OK, *, body=None, text="", reason="OK"
):
    """A ``requests`` response; ``body=None`` makes ``json()`` fail as on an HTML page."""
    response = mocker.MagicMock(
        status_code=status_code, reason=reason, url=f"{API_URL}/endpoint", text=text
    )
    if body is None:
        response.json.side_effect = ValueError("not JSON")
    else:
        response.json.return_value = body
    return response


def patch_transport(mocker, *, session=None, plain=None):
    """Patch the retrying session and the send-once path POSTs take."""
    return (
        mocker.patch.object(_qoro.session, "request", side_effect=session),
        mocker.patch.object(_qoro, "_send_once", side_effect=plain),
    )


def create_failed_job(service):
    """Create a job pre-marked as FAILED via the create_failed endpoint.

    This is a test-only helper; the endpoint is not part of the public SDK.
    """
    response = service._make_request(
        "post", "job/create_failed/", json={"tag": "test"}, timeout=10
    )
    job_id = response.json()["job_id"]
    return ExecutionResult(job_id=job_id)


def parametric_payload(
    body: str,
    *,
    rows: tuple[tuple[float, ...], ...],
    parameters: tuple[str, ...],
    n_qubits: int,
) -> CircuitPayload:
    """A payload over ``parameters``, one set per row labelled ``row_<i>``,
    whose register is measured at the end."""
    header = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\n'
        f"qreg q[{n_qubits}];\ncreg c[{n_qubits}];\n"
    )
    measures = "".join(f"measure q[{i}] -> c[{i}];\n" for i in range(n_qubits))
    return CircuitPayload(
        circuit=header + body + measures,
        parameters=tuple(Parameter(name) for name in parameters),
        parameter_sets=tuple((f"row_{i}", row) for i, row in enumerate(rows)),
    )


def bind_row(payload: CircuitPayload, values: tuple[float, ...]) -> str:
    """``payload``'s circuit with ``values`` bound to its parameters."""
    template = build_template(payload.circuit, payload.parameter_names)
    return bind_template(template, values)


VJP_COTANGENTS = {"row_0": np.array([1.0, 0.5]), "row_1": np.array([-0.3, 2.0])}


def make_vjp_payload(body="ry(w_0) q[0];\nrz(w_1) q[1];\n") -> CircuitPayload:
    """A two-row payload over ``w_0`` and ``w_1`` that ``VJP_COTANGENTS`` weights."""
    return parametric_payload(
        body,
        rows=((0.3, -0.7), (-1.2, 0.4)),
        parameters=("w_0", "w_1"),
        n_qubits=2,
    )


def make_qasm_payload(
    n_param_sets: int = 2, n_params: int = 2, label_prefix: str = "iter"
) -> CircuitPayload:
    """Build a QASM-encoded CircuitPayload whose parameter values are derived from the
    set/param indices, making per-set assertions deterministic."""
    parameters = tuple(Parameter(f"theta_{i}") for i in range(n_params))
    sets = tuple(
        (f"{label_prefix}_{i}", tuple(float(i + j) for j in range(n_params)))
        for i in range(n_param_sets)
    )
    return CircuitPayload(
        circuit=(
            'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\n'
            "ry(theta_0) q[0];\nrz(theta_1) q[0];\nmeasure q[0] -> c[0];\n"
        ),
        parameters=parameters,
        parameter_sets=sets,
    )


def encode_uleb128(value: int) -> bytes:
    """Encode a non-negative integer as ULEB128."""
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def encode_shuffled_gaps(gaps: list[int]) -> bytes:
    """The byte-shuffled gap section: the byte width, then byte ``j`` of every gap, for each ``j``."""
    width = max(1, (max(gaps).bit_length() + 7) // 8) if gaps else 1
    rows = [gap.to_bytes(width, "big") for gap in gaps]
    return encode_uleb128(width) + bytes(row[j] for j in range(width) for row in rows)


def encode_qhist_gap_body(n_bits: int, entries: list[tuple[int, int]]) -> bytes:
    """A qhist body in the byte-shuffled gap layout for ``(index, count)`` entries."""
    entries = sorted(entries)
    indices = [index for index, _ in entries]
    gaps = [b - a - 1 for a, b in zip([-1, *indices], indices)]
    return b"".join(
        [
            encode_uleb128(n_bits),
            encode_uleb128(len(entries)),
            encode_uleb128(sum(count for _, count in entries)),
            encode_shuffled_gaps(gaps),
            *(encode_uleb128(count - 1) for _, count in entries),
        ]
    )


def encode_qhist_trie_body(n_bits: int, entries: list[tuple[int, int]]) -> bytes:
    """A qhist body in the binary-trie layout for ``(index, count)`` entries."""
    entries = sorted(entries)
    bits: list[str] = []

    def walk(indices: list[int], depth: int) -> None:
        if not indices or depth == n_bits:
            return
        if len(indices) == 1:
            width = n_bits - depth
            bits.append(format(indices[0] & ((1 << width) - 1), f"0{width}b"))
            return
        bit = 1 << (n_bits - depth - 1)
        left = [index for index in indices if not index & bit]
        bits.append(format(len(left), f"0{len(indices).bit_length()}b"))
        walk(left, depth + 1)
        walk([index for index in indices if index & bit], depth + 1)

    walk([index for index, _ in entries], 0)
    stream = "".join(bits)
    stream += "0" * (-len(stream) % 8)
    trie = int(stream, 2).to_bytes(len(stream) // 8, "big") if stream else b""
    return b"".join(
        [
            encode_uleb128(n_bits),
            encode_uleb128(len(entries)),
            encode_uleb128(sum(count for _, count in entries)),
            encode_uleb128(len(trie)),
            trie,
            *(encode_uleb128(count - 1) for _, count in entries),
        ]
    )


def build_qhist_payload(
    body: bytes,
    layout: int,
    *,
    stored: bool = False,
    version: int = 1,
    magic: bytes = b"QHST",
) -> bytes:
    """A qhist payload: header bytes, then ``body`` zlib-compressed, or as is when ``stored``."""
    if stored:
        return magic + bytes([version, layout | 0x80]) + body
    return magic + bytes([version, layout]) + zlib.compress(body, 9)


def build_qhist(
    n_bits: int, entries: list[tuple[int, int]], layout: int | None = None
) -> bytes:
    """A qhist payload for ``(index, count)`` entries; ``None`` keeps the smaller layout."""
    if layout is not None:
        body = (encode_qhist_gap_body, encode_qhist_trie_body)[layout](n_bits, entries)
        return build_qhist_payload(body, layout)
    gaps, trie = build_qhist(n_bits, entries, 0), build_qhist(n_bits, entries, 1)
    return trie if len(trie) < len(gaps) else gaps


def build_qhist_envelope(blob: bytes) -> dict:
    """The ``resultsV2`` envelope carrying a qhist payload."""
    return {"encoding": "qhist", "payload": base64.b64encode(blob).decode("ascii")}
