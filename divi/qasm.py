# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""QASM validation parser.

This module provides a lightweight, standalone QASM parser specifically designed
for validation purposes. While the codebase also uses Cirq's QASM parser (see
`divi.circuits._cirq._parser`) for actual circuit parsing and execution, this
validation parser serves distinct purposes:

1. **Performance**: This parser is optimized for fast validation without building
   full circuit representations. It performs syntax and semantic checks (symbol
   resolution, gate signatures, register bounds, etc.) without the overhead of
   constructing Cirq circuit objects.

2. **Dependency independence**: This parser has no external dependencies beyond
   the standard library, making it suitable for validation checks in contexts
   where Cirq may not be available or desired.

3. **Focused error reporting**: The parser is designed to provide clear, precise
   error messages for validation failures, including line and column numbers,
   which is useful for user-facing validation (e.g., before submitting circuits
   to a backend service).

4. **Use cases**: This parser is used for:
   - Pre-submission validation of QASM strings (e.g., in `QoroService.submit_circuits`)
   - Quick validity checks without full parsing (`is_valid_qasm`)
   - Counting qubits from QASM without parsing to circuits (`validate_qasm_count_qubits`)

The Cirq parser (`_parser.py`) remains the primary parser for converting QASM
to executable circuit representations, while this module handles validation-only
workloads efficiently.
"""

import re
from collections import Counter
from collections.abc import Collection
from typing import NamedTuple

# ---------- Lexer ----------
_WS_RE = re.compile(r"\s+")
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_NON_NEWLINE_RE = re.compile(r"[^\n]")

TOKEN_SPECS = [
    ("ARROW", r"->"),
    ("EQ", r"=="),
    ("LBRACE", r"\{"),
    ("RBRACE", r"\}"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("LBRACKET", r"\["),
    ("RBRACKET", r"\]"),
    ("COMMA", r","),
    ("SEMI", r";"),
    ("STAR", r"\*"),
    ("SLASH", r"/"),
    ("PLUS", r"\+"),
    ("MINUS", r"-"),
    ("CARET", r"\^"),
    ("STRING", r"\"[^\"\n]*\""),
    ("NUMBER", r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"),
    ("ID", r"[A-Za-z_][A-Za-z0-9_]*"),
]
TOKEN_REGEX = re.compile("|".join(f"(?P<{n}>{p})" for n, p in TOKEN_SPECS))

KEYWORDS = {
    "OPENQASM",
    "include",
    "qreg",
    "creg",
    "qubit",
    "bit",
    "gate",
    "barrier",
    "measure",
    "reset",
    "if",
    "pi",
    "sin",
    "cos",
    "tan",
    "exp",
    "ln",
    "sqrt",
    "acos",
    "atan",
    "asin",
}


class Tok(NamedTuple):
    type: str
    value: str
    line: int
    col: int

    def error(self, message: str) -> SyntaxError:
        """A ``SyntaxError`` located at this token."""
        return SyntaxError(message, (None, self.line, self.col, None))


def _strip_comments(src: str) -> str:
    """Blank out comments, keeping every newline so positions still match ``src``."""
    src = _BLOCK_COMMENT_RE.sub(lambda m: _NON_NEWLINE_RE.sub(" ", m.group()), src)
    return _LINE_COMMENT_RE.sub("", src)


def _param_regex(parameters: Collection[str]) -> re.Pattern[str] | None:
    """Match any declared parameter name verbatim inside gate arguments,
    longest name first.

    Placeholder names are substitution tokens, not QASM identifiers: a
    ``ParameterVector`` element is ``w_0[3]`` and Greek letters are common.
    :func:`divi.circuits._qasm_template.build_template` uses the same pattern,
    so the validator accepts exactly the occurrences that binding will replace.
    """
    if not parameters:
        return None
    escaped = sorted((re.escape(name) for name in parameters), key=len, reverse=True)
    return re.compile(
        r"(?<![A-Za-z0-9_])(?:"
        + "|".join(escaped)
        + r")(?![A-Za-z0-9_])(?!\s*\()(?=[^;\n]*\))"
    )


def _lex(src: str, parameters: Collection[str] = ()) -> list[Tok]:
    src = _strip_comments(src)
    param_re = _param_regex(parameters)
    i, n = 0, len(src)
    line, line_start = 1, 0
    out: list[Tok] = []
    while i < n:
        m = _WS_RE.match(src, i)
        if m:
            chunk = src[i : m.end()]
            nl = chunk.count("\n")
            if nl:
                line += nl
                line_start = m.end() - (len(chunk) - chunk.rfind("\n") - 1)
            i = m.end()
            continue
        if param_re is not None:
            m = param_re.match(src, i)
            if m:
                out.append(Tok("PARAM", m.group(0), line, i - line_start + 1))
                i = m.end()
                continue
        m = TOKEN_REGEX.match(src, i)
        if m is None or m.lastgroup is None:
            snippet = src[i : i + 20].replace("\n", "\\n")
            raise Tok("ILLEGAL", snippet, line, i - line_start + 1).error(
                f"Illegal character {snippet!r}"
            )
        kind = m.lastgroup
        val = m.group(kind)
        col = i - line_start + 1
        if kind == "ID" and val in KEYWORDS:
            kind = val.upper()
        out.append(Tok(kind, val, line, col))
        i = m.end()
    out.append(Tok("EOF", "", line, i - line_start + 1))
    return out


# ---------- Built-in gates (name -> (num_params, num_qubits)) ----------
BUILTINS: dict[str, tuple[int, int]] = {
    # 1q
    "id": (0, 1),
    "x": (0, 1),
    "y": (0, 1),
    "z": (0, 1),
    "h": (0, 1),
    "s": (0, 1),
    "sdg": (0, 1),
    "t": (0, 1),
    "tdg": (0, 1),
    "sx": (0, 1),
    "sxdg": (0, 1),
    "rx": (1, 1),
    "ry": (1, 1),
    "rz": (1, 1),
    "u1": (1, 1),
    "u2": (2, 1),
    "u3": (3, 1),
    "u": (3, 1),  # allow 'u' alias
    "U": (3, 1),
    # 2q
    "cx": (0, 2),
    "cy": (0, 2),
    "cz": (0, 2),
    "iswap": (0, 2),
    "swap": (0, 2),
    "rxx": (1, 2),
    "ryy": (1, 2),
    "rzz": (1, 2),
    "crx": (1, 2),
    "cry": (1, 2),
    "crz": (1, 2),
    "cu1": (1, 2),
    "cu3": (3, 2),
    "ch": (0, 2),
    # 3q
    "ccx": (0, 3),
    "cswap": (0, 3),
}

_MATH_FUNCS = {"SIN", "COS", "TAN", "EXP", "LN", "SQRT", "ACOS", "ATAN", "ASIN"}


# ---------- Parser with symbol checks ----------
class Parser:
    def __init__(self, toks: list[Tok], parameters: Collection[str] = ()):
        self.toks = toks
        self.i = 0
        # symbols
        self.qregs: dict[str, int] = {}
        self.cregs: dict[str, int] = {}
        self.user_gates: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
        # Parameters declared by the caller are in scope for top-level gate
        # arguments. ``gate_def`` saves and restores this set, so a gate body
        # still sees only its own parameters.
        self.in_gate_def = False
        self.g_params: set[str] = set(parameters)
        self.g_qubits: set[str] = set()

    # -- helpers --
    def peek(self, k=0) -> Tok:
        return self.toks[self.i + k]

    def match(self, *types: str) -> Tok:
        t = self.peek()
        if t.type in types:
            self.i += 1
            return t
        exp = " or ".join(types)
        raise t.error(f"Expected {exp}, got {t.type}")

    def accept(self, *types: str) -> Tok | None:
        if self.peek().type in types:
            return self.match(*types)
        return None

    # -- entry --
    def parse(self):
        self.header()
        while self.accept("INCLUDE"):
            self.include_stmt()
        while self.peek().type != "EOF":
            self.statement()
        self.match("EOF")

    # OPENQASM 2.0 ;
    def header(self):
        self.match("OPENQASM")
        v = self.match("NUMBER")
        if v.value not in ("2.0", "2"):
            raise v.error(
                f"Unsupported OPENQASM version '{v.value}'; only OPENQASM 2.0 is "
                "supported"
            )
        self.match("SEMI")

    def include_stmt(self):
        self.match("STRING")
        self.match("SEMI")

    def statement(self):
        t = self.peek().type
        if t == "QREG":
            self.qreg_decl()
        elif t == "CREG":
            self.creg_decl()
        elif t == "QUBIT":
            self.qubit_decl()
        elif t == "BIT":
            self.bit_decl()
        elif t == "GATE":
            self.gate_def()
        elif t == "MEASURE":
            self.measure_stmt()
        elif t == "RESET":
            self.reset_stmt()
        elif t == "BARRIER":
            self.barrier_stmt()
        elif t == "IF":
            self.if_stmt()
        elif t == "ID":
            self.gate_op_stmt_top()
        else:
            tok = self.peek()
            raise tok.error(f"Unexpected token {tok.type}")

    # ---- declarations ----
    def _register_decl(self, keyword: str, registers: dict[str, int]):
        """``<keyword> name[n];``"""
        self.match(keyword)
        name = self.match("ID").value
        self.match("LBRACKET")
        n = int(self.match_natural_number().value)
        self.match("RBRACKET")
        self.match("SEMI")
        self._add_register(registers, name, n)

    def _typed_register_decl(self, keyword: str, registers: dict[str, int]):
        """``<keyword>[n] name;`` or ``<keyword> name;``"""
        self.match(keyword)
        if self.accept("LBRACKET"):
            n = int(self.match_natural_number().value)
            self.match("RBRACKET")
            name = self.match("ID").value
        else:
            name = self.match("ID").value
            n = 1
        self.match("SEMI")
        self._add_register(registers, name, n)

    def _add_register(self, registers: dict[str, int], name: str, n: int):
        if name in self.qregs or name in self.cregs:
            self._dupe(name)
        registers[name] = n

    def qreg_decl(self):
        self._register_decl("QREG", self.qregs)

    def creg_decl(self):
        self._register_decl("CREG", self.cregs)

    def qubit_decl(self):
        self._typed_register_decl("QUBIT", self.qregs)

    def bit_decl(self):
        self._typed_register_decl("BIT", self.cregs)

    # ---- gate definitions ----
    def gate_def(self):
        self.match("GATE")
        gname_tok = self.match("ID")
        gname = gname_tok.value
        if gname in BUILTINS:
            raise gname_tok.error(f"Cannot redefine built-in gate '{gname}'")
        if gname in self.user_gates:
            self._dupe(gname)
        params: tuple[str, ...] = ()
        if self.accept("LPAREN"):
            params = self._id_list_tuple()
            self.match("RPAREN")
        qubits = self._id_list_tuple()
        # enter scope
        saved = (self.in_gate_def, self.g_params.copy(), self.g_qubits.copy())
        self.in_gate_def = True
        self.g_params = set(params)
        self.g_qubits = set(qubits)
        self.match("LBRACE")
        # body: only gate ops; they can use local qubit ids and local params in expr
        while self.peek().type == "ID":
            self.gate_op_stmt_in_body()
        self.match("RBRACE")
        # leave scope
        self.in_gate_def, self.g_params, self.g_qubits = saved
        self.user_gates[gname] = (params, qubits)

    def _id_list_tuple(self) -> tuple[str, ...]:
        ids = [self.match("ID").value]
        while self.accept("COMMA"):
            ids.append(self.match("ID").value)
        return tuple(ids)

    # ---- gate operations ----
    def match_gate_call(self) -> tuple[Tok, int]:
        """Match a gate name and its parameter list; return the name and arity."""
        name_tok = self.match("ID")
        gname = name_tok.value
        n_params = 0
        if self.accept("LPAREN"):
            # Declared parameters only; _expr_atom rejects any other bare ID,
            # so an empty declaration set means no free IDs at all.
            n_params = self._expr_list_count()
            self.match("RPAREN")

        if gname in BUILTINS:
            param_count, arity = BUILTINS[gname]
        elif gname in self.user_gates:
            params, qubits = self.user_gates[gname]
            param_count, arity = len(params), len(qubits)
        else:
            raise name_tok.error(f"Unknown gate '{gname}'")

        if n_params != param_count:
            raise name_tok.error(
                f"Gate '{gname}' expects {param_count} params, got {n_params}"
            )
        return name_tok, arity

    def gate_op_stmt_top(self):
        name_tok, arity = self.match_gate_call()
        reg_sizes = self.qarg_list_top(arity)
        # broadcast check: all full-register sizes must match if >1
        if len({s for s in reg_sizes if s > 1}) > 1:
            raise name_tok.error(
                f"Mismatched register sizes in arguments to '{name_tok.value}'"
            )
        self.match("SEMI")

    def gate_op_stmt_in_body(self):
        name_tok, arity = self.match_gate_call()
        gname = name_tok.value
        # In gate bodies, qargs must be local gate-qubit identifiers (no indexing)
        qids = [self._gate_body_qid()]
        while self.accept("COMMA"):
            qids.append(self._gate_body_qid())
        if len(qids) != arity:
            raise name_tok.error(
                f"Gate '{gname}' expects {arity} qubit args in body, got {len(qids)}"
            )
        if len(set(qids)) != len(qids):
            raise name_tok.error(f"Duplicate qubit arguments for gate '{gname}'")
        self.match("SEMI")

    def _gate_body_qid(self) -> str:
        t = self.peek()
        if t.type != "ID":
            raise t.error("Expected gate-qubit id")
        name = self.match("ID").value
        if name not in self.g_qubits:
            raise t.error(f"Unknown gate-qubit '{name}' in gate body")
        return name

    # qarg list at top-level: IDs may be full registers or indexed bits q[i]
    def qarg_list_top(self, expected_arity: int) -> list[int]:
        """Match the qubit arguments; return each one's size for broadcasting."""
        sizes = [self.qarg_top()]
        while self.accept("COMMA"):
            sizes.append(self.qarg_top())
        if len(sizes) != expected_arity:
            t = self.peek()
            raise t.error(f"Expected {expected_arity} qubit args, got {len(sizes)}")
        return sizes

    def qarg_top(self) -> int:
        """Match a qubit register or one of its qubits; return how many it names."""
        return self._register_arg(self.qregs, "qreg", "Qubit")

    def _register_arg(self, registers: dict[str, int], kind: str, element: str) -> int:
        """Match ``name`` or ``name[i]`` of ``registers``; return how many it names."""
        name_tok = self.match("ID")
        name = name_tok.value
        if name not in registers:
            raise name_tok.error(f"Unknown {kind} '{name}'")
        if not self.accept("LBRACKET"):
            return registers[name]
        idx_tok = self.match_natural_number()
        self.match("RBRACKET")
        if int(idx_tok.value) >= registers[name]:
            raise idx_tok.error(
                f"{element} index {idx_tok.value} out of range for "
                f"'{name}[{registers[name]}]'"
            )
        return 1

    # ---- measure/reset/barrier/if ----
    def measure_stmt(self):
        self.match("MEASURE")
        q_sz = self.qarg_top()
        self.match("ARROW")
        c_sz = self._register_arg(self.cregs, "creg", "Bit")
        if q_sz != c_sz:
            t = self.peek()
            raise t.error(f"Measurement size mismatch {q_sz} -> {c_sz}")
        self.match("SEMI")

    def reset_stmt(self):
        self.match("RESET")
        self.qarg_top()
        self.match("SEMI")

    def barrier_stmt(self):
        self.match("BARRIER")
        # barrier accepts one or more qargs (full regs and/or indices)
        self.qarg_top()
        while self.accept("COMMA"):
            self.qarg_top()
        self.match("SEMI")

    def if_stmt(self):
        self.match("IF")
        self.match("LPAREN")
        cname_tok = self.match("ID")
        cname = cname_tok.value
        if cname not in self.cregs:
            raise cname_tok.error(f"Unknown creg '{cname}'")
        self.match("EQ")
        val_tok = self.match_natural_number()
        self.match("RPAREN")
        if int(val_tok.value) >= (1 << self.cregs[cname]):
            raise val_tok.error(
                f"if() value {val_tok.value} exceeds creg width {self.cregs[cname]}"
            )
        # must be a single gate op
        self.gate_op_stmt_top()

    # ---- expressions (with symbol policy) ----
    def _expr_list_count(self) -> int:
        count = 0
        self._expr()
        count += 1
        while self.accept("COMMA"):
            self._expr()
            count += 1
        return count

    def _expr(self):
        self._expr_addsub()

    def _expr_addsub(self):
        self._expr_muldiv()
        while self.peek().type in ("PLUS", "MINUS"):
            self.match(self.peek().type)
            self._expr_muldiv()

    def _expr_muldiv(self):
        self._expr_power()
        while self.peek().type in ("STAR", "SLASH"):
            self.match(self.peek().type)
            self._expr_power()

    def _expr_power(self):
        self._expr_unary()
        if self.peek().type == "CARET":
            self.match("CARET")
            self._expr_power()

    def _expr_unary(self):
        while self.peek().type in ("PLUS", "MINUS"):
            self.match(self.peek().type)
        self._expr_atom()

    def _expr_atom(self):
        t = self.peek()
        if t.type == "PARAM":
            # Gate bodies see only their own formals, so a caller-declared
            # placeholder is an unknown symbol there.
            if self.in_gate_def and t.value not in self.g_params:
                raise t.error(f"Unknown symbol '{t.value}' in expression")
            self.match("PARAM")
            return
        if t.type == "NUMBER":
            self.match("NUMBER")
            return
        if t.type == "PI":
            self.match("PI")
            return
        if t.type in _MATH_FUNCS:
            self.match(t.type)  # Consume the function name (e.g., COS)
            self.match("LPAREN")
            self._expr()  # Parse the inner expression
            # Note: QASM 2.0 math functions only take one argument
            self.match("RPAREN")
            return
        if t.type == "ID":
            self.match("ID")
            if t.value not in self.g_params:
                raise t.error(f"Unknown symbol '{t.value}' in expression")
            return
        if t.type == "LPAREN":
            self.match("LPAREN")
            self._expr()
            self.match("RPAREN")
            return
        raise t.error(f"Unexpected token {t.type} in expression")

    # ---- numbers / errors ----
    def match_natural_number(self) -> Tok:
        t = self.match("NUMBER")
        if "." in t.value or "e" in t.value.lower():
            raise t.error(f"Expected natural number, got {t.value}")
        return t

    def _dupe(self, name: str):
        t = self.peek()
        raise t.error(f"Redefinition of '{name}'")


# ---------- Public API ----------
# Any stretch of a number's text, as ``str(float)`` writes it.
_FLOAT_TEXT_RE = re.compile(r"[+-]?\d*\.?\d*(?:e[+-]?\d*)?")

# Characters that can sit next to a parameter value inside a gate argument.
_EXPRESSION_CHARS = frozenset("()+-*/^, \t\n")

# Stands in for a substituted value; no parameter name may contain it.
_SUBSTITUTED = chr(0xE000)


def _check_text_substitution(
    src: str, parameters: Collection[str], toks: list[Tok]
) -> None:
    """Raise ``SyntaxError`` unless replacing each parameter name's text with
    its value, longest name first, changes only that name's gate arguments."""
    for name in parameters:
        if _FLOAT_TEXT_RE.fullmatch(name) or name in "-inf" or name in "nan":
            raise SyntaxError(
                f"Parameter name {name!r} can occur inside a number's text. "
                "Rename the parameter."
            )
        if not _EXPRESSION_CHARS.isdisjoint(name) or _SUBSTITUTED in name:
            raise SyntaxError(
                f"Parameter name {name!r} contains whitespace or one of "
                "( ) + - * / ^ ,. Rename the parameter."
            )

    slots = Counter(tok.value for tok in toks if tok.type == "PARAM")
    resolved = src
    for name in sorted(parameters, key=len, reverse=True):
        if resolved.count(name) != slots[name]:
            raise SyntaxError(
                f"Parameter name {name!r} also occurs outside gate arguments. "
                "Rename the parameter."
            )
        resolved = resolved.replace(name, _SUBSTITUTED)


def _parse(src: str, parameters: Collection[str] = ()) -> Parser:
    """Lex and parse ``src``; a ``SyntaxError`` carries its source line as ``text``."""
    try:
        parser = Parser(_lex(src, parameters), parameters)
        parser.parse()
    except SyntaxError as exc:
        lines = src.split("\n")
        if exc.lineno is not None and exc.lineno <= len(lines):
            exc.text = lines[exc.lineno - 1]
        raise
    return parser


def validate_qasm(src: str, parameters: Collection[str] = ()) -> None:
    """Validate QASM syntax, raising SyntaxError on error.

    A located error carries the standard ``lineno``, ``offset`` and ``text``
    attributes.

    Args:
        src: The QASM source to validate.
        parameters: Placeholder names that may appear in gate arguments, for
            validating a parametric template before its values are
            substituted. They are matched verbatim rather than as QASM
            identifiers, so subscripted and non-ASCII names such as
            ``w_0[3]`` or ``β[0]`` are accepted. Any identifier not named
            here is still rejected as an unknown symbol. Values are
            substituted as plain text, longest name first, so a name must
            not occur outside its gate arguments, inside a number, or
            contain whitespace or an operator.
    """
    parser = _parse(src, parameters)
    _check_text_substitution(_strip_comments(src), parameters, parser.toks)


def validate_qasm_count_qubits(src: str) -> int:
    """Validate QASM and return the total number of qubits, raising SyntaxError on error."""
    return sum(_parse(src).qregs.values())


_QUBIT_DECL_RE = re.compile(
    r"(?:qreg\s+[A-Za-z_]\w*\s*\[\s*(\d+)\s*\]|qubit\b\s*(?:\[\s*(\d+)\s*\])?)"
)


_CLBIT_DECL_RE = re.compile(
    r"(?:creg\s+[A-Za-z_]\w*\s*\[\s*(\d+)\s*\]|bit\b\s*(?:\[\s*(\d+)\s*\])?)"
)


def _at_statement_start(src: str, index: int) -> bool:
    """Whether only whitespace lies between ``index`` and the previous ``;`` or line start."""
    if index and (src[index - 1].isalnum() or src[index - 1] == "_"):
        return False
    while index and src[index - 1] != "\n" and src[index - 1].isspace():
        index -= 1
    return index == 0 or src[index - 1] in ";\n"


def _declared_size(pattern: re.Pattern[str], src: str) -> int:
    src = _strip_comments(src)
    return sum(
        int(register_size or array_size or 1)
        for match in pattern.finditer(src)
        if _at_statement_start(src, match.start())
        for register_size, array_size in [match.groups()]
    )


def count_qubits(src: str) -> int:
    """Total qubits declared by the program's registers, read without validating it."""
    return _declared_size(_QUBIT_DECL_RE, src)


def count_clbits(src: str) -> int:
    """Total classical bits declared by the program's registers, read without
    validating it."""
    return _declared_size(_CLBIT_DECL_RE, src)


def is_valid_qasm(src: str, parameters: Collection[str] = ()) -> bool:
    """Check if QASM is valid, returning True/False without raising exceptions.

    ``parameters`` has the same meaning as in :func:`validate_qasm`.
    """
    try:
        validate_qasm(src, parameters)
        return True
    except SyntaxError:
        return False


def _format_syntax_error(exc: SyntaxError) -> str:
    """The error message with its line and column, then the offending source line."""
    if exc.lineno is None:
        return str(exc)
    message = f"{exc.msg} (line {exc.lineno}, column {exc.offset})"
    return f"{message}\n  {exc.text}" if exc.text else message
