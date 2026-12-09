# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from divi.qasm import (
    count_clbits,
    count_qubits,
    find_unsafe_parameter,
    substitute_parameters,
    validate_qasm,
)
from tests._helpers import exact_match


@pytest.mark.parametrize(
    ("qasm", "qubits", "clbits"),
    [
        pytest.param(
            "OPENQASM 2.0;\nqreg a[2];\nqreg b [ 3 ];\ncreg c[5];\ncreg d [ 1 ];\n",
            5,
            6,
            id="registers",
        ),
        pytest.param(
            "OPENQASM 3.0;\nqubit[4] q;\nqubit anc;\nbit[4] c;\nbit flag;\n",
            5,
            5,
            id="openqasm3-declarations",
        ),
        pytest.param(
            "OPENQASM 2.0;\n// qreg ghost[9];\n/* creg ghost[9]; */\nqreg q[1];\n"
            "creg c[1];\n",
            1,
            1,
            id="commented-out",
        ),
        pytest.param("OPENQASM 2.0;\nqreg q[3];\n", 3, 0, id="no-classical-bits"),
        pytest.param(
            "OPENQASM 2.0;\nqreg qubit[5];\ncreg bit[2];\nx qubit[2];\n"
            "measure qubit[3] -> bit[0];\n",
            5,
            2,
            id="registers-named-like-keywords",
        ),
        pytest.param(
            "OPENQASM 2.0;\nqreg\nqubit[3];\ncreg\nbit[2];\n",
            3,
            2,
            id="registers-named-like-keywords-on-the-next-line",
        ),
        pytest.param(
            "OPENQASM 2.0;qreg a[2];creg c[1];qreg b[3];", 5, 1, id="one-line"
        ),
        pytest.param(
            "OPENQASM 3.0;\nqubit[2] q;\nbit[2] c;\nmyqreg x[4];\nxqubit[3] y;\n"
            "orbit z;\ncreg_x e[4];\nc[0] = measure q[0];\n",
            2,
            2,
            id="keyword-inside-identifier",
        ),
        pytest.param(
            "OPENQASM 2.0;\nqreg q[2];\n  ;  creg d [ 3 ] ;\n",
            2,
            3,
            id="empty-statement-and-spacing",
        ),
        pytest.param(
            "OPENQASM 2.0;\r\n\tqreg a[2];\r\n\tcreg b[3];\r\n", 2, 3, id="crlf-and-tab"
        ),
        pytest.param(
            "OPENQASM 2.0;\n\v\fqreg b[3];\n\v\fcreg c[1];\n",
            3,
            1,
            id="vertical-tab-and-form-feed",
        ),
        pytest.param(
            "OPENQASM 2.0;\n/* ancillas */ qreg a[2];\nqreg b[1]; /* x */ qreg c[3];\n"
            "/* flags */ creg f[2];\n",
            6,
            2,
            id="after-block-comment",
        ),
        pytest.param(
            "OPENQASM 2.0;\n\xa0qreg a[2];\n　qreg b[3];\n\xa0creg c[1];\n",
            5,
            1,
            id="unicode-whitespace",
        ),
    ],
)
def test_count_qubits_and_clbits_read_declarations(qasm, qubits, clbits):
    assert (count_qubits(qasm), count_clbits(qasm)) == (qubits, clbits)


_HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\ncreg c[4];\n'


@pytest.mark.parametrize("simulator", [False, True], ids=["qpu", "simulator"])
@pytest.mark.parametrize(
    "body",
    [
        "p(0.9) q[0];",
        "cp(0.7) q[0],q[1];",
        "CX q[0],q[1];",
        "measure q[0] -> c[0];",
        "c3x q[0],q[1],q[2],q[3];",
    ],
    ids=["p", "cp", "CX", "measure", "c3x-qiskit-expands-for-maestro"],
)
def test_validate_qasm_accepts_what_the_service_runs(body, simulator):
    validate_qasm(f"{_HEADER}{body}\n", simulator=simulator)


@pytest.mark.parametrize("simulator", [False, True], ids=["qpu", "simulator"])
@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("ryy(0.5) q[0],q[1];", "<input>:5,0: 'ryy' is not defined in this scope"),
        ("foo q[0];", "<input>:5,0: 'foo' is not defined in this scope"),
    ],
    ids=["gate-qiskit-lacks", "unknown-gate"],
)
def test_validate_qasm_rejects_what_qiskit_cannot_parse(body, reason, simulator):
    with pytest.raises(ValueError, match=exact_match(reason)):
        validate_qasm(f"{_HEADER}{body}\n", simulator=simulator)


def test_validate_qasm_rejects_on_a_simulator_what_maestro_cannot_parse():
    qasm = f"{_HEADER}rccx q[0],q[1],q[2];\n"
    validate_qasm(qasm, simulator=False)

    with pytest.raises(
        ValueError,
        match=exact_match(
            "Failed to parse QASM string: Unsupported gate without parameters: rccx"
        ),
    ):
        validate_qasm(qasm, simulator=True)


def test_substitute_parameters_replaces_the_longest_name_first():
    template = "rx(w_1) q[0];\nrx(w_10) q[0];\n"

    resolved = substitute_parameters(template, ["w_1", "w_10"], [0.5, -2])

    assert resolved == "rx(0.5) q[0];\nrx(-2.0) q[0];\n"


def test_substitute_parameters_keeps_the_given_order_among_equal_lengths():
    resolved = substitute_parameters("ab1", ["ab", "b1"], [0.5, 2.0])

    assert resolved == "0.51"


@pytest.mark.parametrize(
    ("template", "names", "unsafe"),
    [
        pytest.param(
            "rx(w_0) q[0];\nrz(w_10) q[0];\nrz(θ_1) q[0];\nrx(theta) q[0];\n",
            ["w_0", "w_10", "θ_1", "theta"],
            None,
            id="names-no-value-can-complete",
        ),
        pytest.param(
            "rx(theta) q[0];\nrz(e) q[0];\n", ["theta", "e"], "e", id="exponent"
        ),
        pytest.param("rx(x_0) q[0];\nrz(nf) q[0];\n", ["x_0", "nf"], "nf", id="inf"),
        pytest.param(
            "rz(x_0-y) q[0];\n",
            ["x_0", "1-y"],
            "1-y",
            id="across-a-value-and-the-template",
        ),
        pytest.param(
            "rz(x_0) q[0];\n",
            ["x_0", "1-y"],
            None,
            id="no-template-text-to-complete-it",
        ),
    ],
)
def test_find_unsafe_parameter_finds_a_name_a_value_could_complete(
    template, names, unsafe
):
    assert find_unsafe_parameter(template, names) == unsafe
