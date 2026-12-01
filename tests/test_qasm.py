# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from divi.qasm import (
    count_clbits,
    count_qubits,
    is_valid_qasm,
    validate_qasm,
    validate_qasm_count_qubits,
)
from tests._helpers import exact_match

VALID_QASM = {
    "argvalues": [
        """OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    creg c[2];
    h q[0];
    """,
        """OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[1];
    gate my_gate(a, b, c) q {
        U(a, b, c) q;
    }
    my_gate(pi/2, 0, 0) q[0];
    """,
        """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    creg c[2];
    x q[0];
    barrier q;
    measure q[0] -> c[0];
    if(c==1) h q[1];
    """,
        """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg a[2];
    qreg b[2];
    cx a, b;
    """,
        """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[3];
    barrier q[0], q[2];
    """,
        """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[1];
    ry(cos(pi)) q[0];
    """,
        """
    OPENQASM 2.0;
    qubit[2] q;
    bit[2] c;
    measure q[0] -> c[0];
    """,
        """
    OPENQASM 2.0;
    qreg q[1];
    reset q[0];
    """,
        """
    OPENQASM 2.0;
    gate my_gate q {
        h q;
    }
    qreg q[1];
    my_gate q[0];
    """,
        """
    OPENQASM 2.0;
    qreg q[1];
    ry((2*pi)/3) q[0];
    """,
        """
    OPENQASM 2.0;
    // line comment
    qreg q[1];
    /* block
       comment */
    h q[0];
    """,
        """
    OPENQASM 2.0;
    qubit q;
    bit c;
    measure q -> c;
    """,
        """
    OPENQASM 2.0;
    qreg r[1];
    gate g1 q {}
    gate g2 q { g1 q; }
    g2 r[0];
    """,
        """
    OPENQASM 2.0;
    qreg q[1];
    ry(-2*((-pi+1)/3)^4) q[0];
    """,
        """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[4];
    creg c[4];
    x q[0];
    x q[1];
    ry(1e-2) q[2];
    cx q[2],q[3];
    cx q[2],q[0];
    cx q[3],q[1];
    measure q[0] -> c[0];
    measure q[1] -> c[1];
    measure q[2] -> c[2];
    measure q[3] -> c[3];
    """,
        """OPENQASM 2.0;
    qreg q[2];
    gate g(t) a,b { rx(2*t+cos(t)-(t)^2) a; cx a,b; }
    g(1) q[0],q[1];
    """,
        "OPENQASM 2.0; qreg a[2]; qreg b[3]; cx a[0], b;",
        "OPENQASM 2.0; qreg q[1]; ry(pi-1) q[0];",
        "OPENQASM 2.0; qreg q[1]; rx(+pi) q[0];",
        "OPENQASM 2; qreg q[1]; h q[0];",
        "OPENQASM 2.0; qreg q[1]; creg c[2]; if(c==3) h q[0];",
    ],
    "ids": [
        "Simple",
        "GateDef",
        "BarrierConditional",
        "Broadcast",
        "ParamBarrier",
        "Math",
        "QubitBitDecl",
        "Reset",
        "GateDefNoParams",
        "ComplexMath",
        "WithComments",
        "QubitBitNoSize",
        "UserGateInBody",
        "ComplexExpr",
        "ScientificNotation",
        "GateParamExpr",
        "BroadcastBitAgainstRegister",
        "BinaryMinus",
        "UnaryPlus",
        "IntegerVersion",
        "IfValAtCregWidth",
    ],
}

INVALID_QASM = {
    "argvalues": [
        # Missing header
        """qreg q[2];
    creg c[2];
    h q[0];""",
        # Incorrect register name
        """OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    h my_qreg[0];""",
        # Missing semicolon
        """OPENQASM 2.0
    include "qelib1.inc";
    qreg q[2];
    h q[0];""",
        # Gate with an invalid parameter count
        """OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    cx q[0];""",
        # Invalid conditional statement (if on qreg)
        """OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    creg c[2];
    measure q[0] -> c[0];
    if(q==1) h q[1];""",
        # Invalid broadcast (mismatched register sizes)
        """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg a[2];
    qreg b[3];
    cx a, b;
    """,
        # Invalid redefinition of register
        """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    creg q[2];
    """,
        # Out of bounds index
        """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[2];
    h q[2];
    """,
        # Invalid parameter usage (undefined parameter)
        """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[1];
    gate my_rx(theta) q {
    rx(theta) q;
    }
    rx(theta) q[0];
    """,
        # Using a classical register in a quantum operation
        """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[1];
    creg c[1];
    h c[0];
    """,
        # Redefining a built-in gate
        """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[1];
    gate h q { U(pi/2, 0, pi/2) q; }
    h q[0];
    """,
        # Illegal character
        """OPENQASM 2.0;
    qreg q[1];
    $ q[0];
    """,
        # Unsupported QASM version
        """OPENQASM 1.0;
    qreg q[1];
    h q[0];
    """,
        # QASM 3.0 header alone is rejected (QoroService accepts only QASM 2.0)
        """OPENQASM 3.0;
    include "stdgates.inc";
    qubit[1] q;
    h q[0];
    """,
        # QASM 3.0 with QASM3-only constructs (input parameter)
        """OPENQASM 3.0;
    input angle[32] theta;
    qubit[1] q;
    ry(theta) q[0];
    """,
        # Statement not ending in semicolon
        """OPENQASM 2.0;
    qreg q[2]
    """,
        # Float where integer is expected
        """OPENQASM 2.0;
    qreg q[2.5];
    """,
        # If value too large for creg
        """OPENQASM 2.0;
    qreg q[1];
    creg c[2];
    if(c==4) h q[0];
    """,
        # Unknown symbol in expression
        """OPENQASM 2.0;
    qreg q[1];
    rx(alpha) q[0];
    """,
        # Invalid token in gate body
        """OPENQASM 2.0;
    gate bad_gate q {
        qreg r[1];
    }
    """,
        # Gate call in body with wrong qubit count
        """OPENQASM 2.0;
    gate my_gate q {
        cx q, q;
    }
    """,
        # --- NEW INVALID CASES ---
        # Duplicate qreg
        "OPENQASM 2.0; qreg q[1]; qreg q[1];",
        # Duplicate qubit
        "OPENQASM 2.0; qubit q; qubit q;",
        # Duplicate bit
        "OPENQASM 2.0; bit c; bit c;",
        # Duplicate gate
        "OPENQASM 2.0; gate g q {} gate g q {}",
        # Unknown gate top-level
        "OPENQASM 2.0; qreg q[1]; bad_gate q[0];",
        # Wrong param count top-level
        "OPENQASM 2.0; qreg q[1]; rx q[0];",
        # Unknown gate in body
        "OPENQASM 2.0; qreg q[1]; gate g q { bad_gate q; }",
        # Wrong param count in body
        "OPENQASM 2.0; qreg q[1]; gate g q { rx q; }",
        # Wrong qubit count in body
        "OPENQASM 2.0; qreg q[1]; gate g q { h q, q; }",
        # Unknown qubit in body
        "OPENQASM 2.0; qreg q[1]; gate g q { h r; }",
        # Measure size mismatch
        "OPENQASM 2.0; qreg q[2]; creg c[3]; measure q -> c;",
        # Measure unknown qreg
        "OPENQASM 2.0; creg c[1]; measure q -> c;",
        # Measure qubit out of bounds
        "OPENQASM 2.0; qreg q[1]; creg c[1]; measure q[1] -> c[0];",
        # Measure unknown creg
        "OPENQASM 2.0; qreg q[1]; measure q -> c;",
        # Measure bit out of bounds
        "OPENQASM 2.0; qreg q[1]; creg c[1]; measure q[0] -> c[1];",
        # Reset unknown qreg
        "OPENQASM 2.0; reset q;",
        # Reset out of bounds
        "OPENQASM 2.0; qreg q[1]; reset q[1];",
        # Unexpected token
        "OPENQASM 2.0; -> q[0];",
        # Invalid expression
        "OPENQASM 2.0; qreg q[1]; ry((pi) q[0];",
        # Unknown function call in expression
        "OPENQASM 2.0; qreg q[1]; rx(bogus(1)) q[0];",
        "OPENQASM 2.0; qreg q[1]; rx(bogus()) q[0];",
        # Non-natural numbers where a natural number is required
        "OPENQASM 2.0; qreg q[1e1];",
        "OPENQASM 2.0; qreg q[1]; h q[0.0];",
        "OPENQASM 2.0; qreg q[1]; h q[0e0];",
        "OPENQASM 2.0; qreg q[1]; creg c[1]; if(c==1e0) h q[0];",
        # Number as a gate-body qubit argument
        "OPENQASM 2.0; gate g a { h 1; }",
    ],
    "ids": [
        "MissingHeader",
        "IncorrectRegName",
        "MissingSemicolon",
        "InvalidGateParamCount",
        "InvalidConditional",
        "InvalidBroadcast",
        "RegRedefinition",
        "OutOfBoundsIndex",
        "UndefinedParam",
        "ClassicalInQuantumOp",
        "RedefineBuiltinGate",
        "IllegalChar",
        "UnsupportedVersion",
        "UnsupportedVersionQASM3Header",
        "UnsupportedVersionQASM3Input",
        "MissingStmtSemicolon",
        "FloatAsInt",
        "IfValTooLarge",
        "UnknownSymbolInExpr",
        "InvalidTokenInGateBody",
        "WrongQubitCountInGateBody",
        "DuplicateQreg",
        "DuplicateQubit",
        "DuplicateBit",
        "DuplicateGate",
        "UnknownGateTop",
        "WrongParamCountTop",
        "UnknownGateInBody",
        "WrongParamCountInBody",
        "WrongQubitCountInBody2",
        "UnknownQubitInBody",
        "MeasureSizeMismatch",
        "MeasureUnknownQreg",
        "MeasureQubitOOB",
        "MeasureUnknownCreg",
        "MeasureBitOOB",
        "ResetUnknownQreg",
        "ResetOOB",
        "UnexpectedToken",
        "InvalidExpr",
        "UnknownFunctionCall",
        "UnknownFunctionCallNoArgs",
        "ScientificQregSize",
        "FloatQubitIndex",
        "ScientificQubitIndex",
        "ScientificIfValue",
        "NumberGateBodyQubit",
    ],
}


@pytest.mark.parametrize("qasm", **VALID_QASM)
def test_validate_qasm_valid(qasm):
    """Test that valid QASM strings pass validation."""
    assert is_valid_qasm(qasm) is True
    # Also verify we can get qubit count
    qubit_count = validate_qasm_count_qubits(qasm)
    assert isinstance(qubit_count, int)
    assert qubit_count > 0
    assert count_qubits(qasm) == qubit_count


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


@pytest.mark.parametrize("qasm", **INVALID_QASM)
def test_validate_qasm_invalid(qasm):
    """Test that invalid QASM strings return False."""
    assert is_valid_qasm(qasm) is False
    # Also verify it raises when using validate_qasm
    with pytest.raises(SyntaxError):
        validate_qasm(qasm)


@pytest.mark.parametrize(
    "qasm, line, col, text",
    [
        pytest.param(
            "OPENQASM 2.0;\nqreg q[1];\nfoo q[0];\n",
            3,
            1,
            "foo q[0];",
            id="plain",
        ),
        pytest.param(
            "OPENQASM 2.0;\n/* two\nlines */ qreg q[1];\nh q[0]; foo q[0];\n",
            4,
            9,
            "h q[0]; foo q[0];",
            id="after-multi-line-block-comment",
        ),
        pytest.param(
            "OPENQASM 2.0;\nqreg q[1];\n/* c */ foo q[0];\n",
            3,
            9,
            "/* c */ foo q[0];",
            id="after-same-line-block-comment",
        ),
        pytest.param(
            "OPENQASM 2.0;\fqreg q[1];\nfoo q[0];\n",
            2,
            1,
            "foo q[0];",
            id="form-feed-is-not-a-line-break",
        ),
    ],
)
def test_syntax_errors_carry_their_source_location(qasm, line, col, text):
    with pytest.raises(SyntaxError) as info:
        validate_qasm(qasm)

    assert (info.value.msg, info.value.lineno, info.value.offset, info.value.text) == (
        "Unknown gate 'foo'",
        line,
        col,
        text,
    )


def test_an_out_of_range_measurement_is_located_at_its_index():
    qasm = "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nmeasure q[2] -> c[0];\n"

    with pytest.raises(SyntaxError) as info:
        validate_qasm(qasm)

    assert (info.value.msg, info.value.lineno, info.value.offset) == (
        "Qubit index 2 out of range for 'q[1]'",
        4,
        11,
    )


PARAMETRIC_TEMPLATE = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
ry(theta_0) q[0];
rz(theta_1) q[1];
cx q[0],q[1];
measure q[0] -> c[0];
"""


def test_declared_parameters_validate_a_template():
    """A template's placeholders are legal identifiers once declared."""
    assert is_valid_qasm(PARAMETRIC_TEMPLATE, ("theta_0", "theta_1")) is True


def test_undeclared_parameters_are_still_rejected():
    """Declaring one placeholder does not admit every bare identifier."""
    assert is_valid_qasm(PARAMETRIC_TEMPLATE, ("theta_0",)) is False


def test_template_without_declared_parameters_is_rejected():
    """Omitting ``parameters`` keeps the pre-existing strict behavior."""
    assert is_valid_qasm(PARAMETRIC_TEMPLATE) is False


def test_declared_parameters_do_not_mask_a_real_syntax_error():
    """The placeholder must not shadow the genuine fault: without declaring
    it, the unknown symbol is reported first and the arity error is hidden."""
    broken = PARAMETRIC_TEMPLATE.replace("cx q[0],q[1];", "cx q[0] q[1];")

    with pytest.raises(SyntaxError, match="qubit args"):
        validate_qasm(broken, ("theta_0", "theta_1"))


def test_declared_parameters_are_not_visible_inside_a_gate_body():
    """Gate bodies carry their own parameter scope, which must not inherit
    the caller's declarations."""
    qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
gate mygate(alpha) a { rx(theta_0) a; }
mygate(0.5) q[0];
"""

    assert is_valid_qasm(qasm, ("theta_0",)) is False


VECTOR_TEMPLATE = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
rz(1*β[0]) q[0];
cx q[1],q[0];
ry(2*w_0[1]+pi/2) q[1];
measure q[0] -> c[0];
"""


def test_subscripted_and_non_ascii_placeholders_validate():
    """``ParameterVector`` elements and Greek names are substitution tokens,
    not QASM identifiers, so they validate once declared."""
    assert is_valid_qasm(VECTOR_TEMPLATE, ("β[0]", "w_0[1]")) is True


def test_subscripted_placeholders_are_rejected_when_undeclared():
    assert is_valid_qasm(VECTOR_TEMPLATE, ("w_0[1]",)) is False


@pytest.mark.parametrize(
    "body, name, message",
    [
        pytest.param(
            "rx(x) q[0]; cx q[0],q[1];",
            "x",
            "Parameter name 'x' also occurs outside gate arguments. "
            "Rename the parameter.",
            id="inside-a-gate-name",
        ),
        pytest.param(
            "rx(q) q[0];",
            "q",
            "Parameter name 'q' also occurs outside gate arguments. "
            "Rename the parameter.",
            id="a-register-name",
        ),
        pytest.param(
            "rx(e) q[0];",
            "e",
            "Parameter name 'e' can occur inside a number's text. "
            "Rename the parameter.",
            id="inside-a-number",
        ),
        pytest.param(
            "rx(a) q[0];",
            "a",
            "Parameter name 'a' can occur inside a number's text. "
            "Rename the parameter.",
            id="inside-nan",
        ),
        pytest.param(
            "rx(θ+) q[0];",
            "θ+",
            "Parameter name 'θ+' contains whitespace or one of ( ) + - * / ^ ,. "
            "Rename the parameter.",
            id="an-operator",
        ),
    ],
)
def test_names_text_substitution_would_misplace_are_rejected(body, name, message):
    """Values are substituted as plain text, longest name first, so a name must
    occur only in its own gate arguments."""
    qasm = f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n{body}\n'

    with pytest.raises(SyntaxError, match=exact_match(message)):
        validate_qasm(qasm, (name,))


def test_names_safe_to_substitute_as_text_validate():
    """A name inside a longer one is fine: the longer one is substituted first."""
    qasm = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\n'
        "rx(w_1) q[0];\nrx(w_10) q[0];\nrz(fine) q[0];\n"
    )

    validate_qasm(qasm, ("w_1", "w_10", "fine"))


@pytest.mark.parametrize(
    "body, parameters, expected",
    [
        ("qreg q[1]; rz(theta[0]) q[0]; rx(theta) q[0];", ("theta", "theta[0]"), True),
        ("qreg q[1]; rx(aβ[0]) q[0];", ("β[0]",), False),
    ],
    ids=[
        "prefix-name-longest-first",
        "no-match-after-identifier",
    ],
)
def test_placeholder_boundaries(body, parameters, expected):
    assert is_valid_qasm(f"OPENQASM 2.0; {body}", parameters) is expected
