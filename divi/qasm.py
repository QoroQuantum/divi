# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""QASM text: validation with Maestro's parser, which the simulators run,
parameter substitution, and register sizes read without parsing."""

import re
from collections.abc import Collection, Iterable

import maestro

_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_NON_NEWLINE_RE = re.compile(r"[^\n]")


def _strip_comments(src: str) -> str:
    """Blank out comments, keeping every newline so positions still match ``src``."""
    src = _BLOCK_COMMENT_RE.sub(lambda m: _NON_NEWLINE_RE.sub(" ", m.group()), src)
    return _LINE_COMMENT_RE.sub("", src)


def _param_regex(parameters: Collection[str]) -> re.Pattern[str] | None:
    """Match any declared parameter name verbatim inside gate arguments,
    longest name first.

    Placeholder names are substitution tokens, not QASM identifiers: a
    ``ParameterVector`` element is ``w_0[3]`` and Greek letters are common.
    :func:`divi.circuits._qasm_template.build_template` splits templates with it.
    """
    if not parameters:
        return None
    escaped = sorted((re.escape(name) for name in parameters), key=len, reverse=True)
    return re.compile(
        r"(?<![A-Za-z0-9_])(?:"
        + "|".join(escaped)
        + r")(?![A-Za-z0-9_])(?!\s*\()(?=[^;\n]*\))"
    )


def validate_qasm(src: str) -> None:
    """Raise ``ValueError`` unless Maestro's parser accepts ``src``."""
    maestro.QasmToCirc().parse_and_translate(src)


def substitute_parameters(
    src: str, names: Iterable[str], values: Iterable[float]
) -> str:
    """``src`` with each name's text, longest name first, replaced by its
    value's ``str``, as the Qoro Service substitutes a template's rows."""
    pairs = sorted(zip(names, values, strict=True), key=lambda pair: len(pair[0]))
    for name, value in reversed(pairs):
        src = src.replace(name, str(float(value)))
    return src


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
