# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""QASM text: validation as the Qoro Service reads it, parameter
substitution, and register sizes read without parsing."""

import re
from collections.abc import Collection, Iterable, Sequence

import maestro
import qiskit.qasm2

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


def validate_qasm(src: str, *, simulator: bool) -> None:
    """Raise ``ValueError`` unless the Qoro Service can read ``src``.

    The service parses every circuit with Qiskit; a simulator target then
    hands Qiskit's rewrite of it to Maestro's parser.
    """
    try:
        circuit = qiskit.qasm2.loads(
            src, custom_instructions=qiskit.qasm2.LEGACY_CUSTOM_INSTRUCTIONS
        )
        if simulator:
            maestro.QasmToCirc().parse_and_translate(qiskit.qasm2.dumps(circuit))
    except qiskit.qasm2.QASM2Error as e:
        raise ValueError(e.message) from e


_FLOAT_TEXT_CHARS = frozenset("0123456789.+-einfa")


def substitute_parameters(
    src: str, names: Iterable[str], values: Iterable[float]
) -> str:
    """``src`` with each name's text, longest name first, replaced by its
    value's ``str``, as the Qoro Service substitutes a template's rows."""
    pairs = sorted(
        zip(names, values, strict=True), key=lambda p: len(p[0]), reverse=True
    )
    for name, value in pairs:
        src = src.replace(name, str(float(value)))
    return src


def find_unsafe_parameter(src: str, names: Sequence[str]) -> str | None:
    """A name some value's ``str`` could complete once
    :func:`substitute_parameters` has put values into ``src``, or ``None``.

    Only float characters come from a value, so a name is unsafe only if a run
    of them in it can start and end where values do: after a character the
    substitution leaves before a value, or another value, and likewise after.
    """
    before: set[str] = set()
    after: set[str] = set()
    text = src
    for name in sorted(names, key=len, reverse=True):
        start = text.find(name)
        while start != -1:
            end = start + len(name)
            before.update(text[start - 1 : start])
            after.update(text[end : end + 1])
            start = text.find(name, end)
        text = text.replace(name, "\x00")
    before.discard("\x00")
    after.discard("\x00")
    return next(
        (name for name in names if _value_could_complete(name, before, after)), None
    )


def _value_could_complete(name: str, before: set[str], after: set[str]) -> bool:
    """Whether some run of float characters in ``name`` could be part of a
    value, with text giving way to values, possibly neighbouring ones, at a
    character ``before`` allows and resuming at one ``after`` allows."""
    floats = [char in _FLOAT_TEXT_CHARS for char in name]
    for start, is_float in enumerate(floats):
        if not is_float:
            continue
        lead = start
        while lead and floats[lead - 1]:
            lead -= 1
        if not any(p == 0 or name[p - 1] in before for p in range(lead, start + 1)):
            continue
        trail = start
        while trail < len(name) and floats[trail]:
            trail += 1
        if any(q == len(name) or name[q] in after for q in range(start + 1, trail + 1)):
            return True
    return False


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


def _declared_size(
    pattern: re.Pattern[str], keywords: tuple[str, ...], src: str
) -> int:
    """Total size declared by ``pattern``'s statements, which begin with one of
    ``keywords``; text inside an earlier match is never read as a declaration."""
    if "/" in src:
        src = _strip_comments(src)
    starts = []
    for keyword in keywords:
        start = src.find(keyword)
        while start != -1:
            starts.append(start)
            start = src.find(keyword, start + 1)
    total = end = 0
    for start in sorted(starts):
        if start < end or (match := pattern.match(src, start)) is None:
            continue
        end = match.end()
        if _at_statement_start(src, start):
            register_size, array_size = match.groups()
            total += int(register_size or array_size or 1)
    return total


def count_qubits(src: str) -> int:
    """Total qubits declared by the program's registers, read without validating it."""
    return _declared_size(_QUBIT_DECL_RE, ("qreg", "qubit"), src)


def count_clbits(src: str) -> int:
    """Total classical bits declared by the program's registers, read without
    validating it."""
    return _declared_size(_CLBIT_DECL_RE, ("creg", "bit"), src)
