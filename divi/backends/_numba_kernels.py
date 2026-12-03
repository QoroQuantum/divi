# SPDX-FileCopyrightText: 2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""Numba JIT kernels that parse the body of a qhist histogram payload.

Outcomes are rows of little-endian ``uint64`` limbs, so every width decodes the
same way, including circuits with more than 64 qubits. Every malformed stream
raises :class:`ValueError`.
"""

import numba
import numpy as np
import numpy.typing as npt

#: qhist layouts: the low seven bits of the layout byte.
_LAYOUT_GAPS = 0
_LAYOUT_TRIE = 1


@numba.njit(cache=True, nogil=True)
def _decode_uleb128_jit(data: npt.NDArray[np.uint8], pos: int) -> tuple[np.uint64, int]:
    """Decode one shortest-form ULEB128 value below 2**64; return it and the next offset."""
    value = np.uint64(0)
    start = pos
    shift = 0
    while pos < data.shape[0]:
        byte = data[pos]
        pos += 1
        payload = np.uint64(byte & 0x7F)
        if shift > 63 or (shift == 63 and payload > np.uint64(1)):
            raise ValueError("ULEB128 value exceeds 64 bits")
        value |= payload << np.uint64(shift)
        if byte < 0x80:
            if byte == 0 and pos - start > 1:
                raise ValueError("non-shortest ULEB128 varint")
            return value, pos
        shift += 7
    raise ValueError("truncated ULEB128 varint")


@numba.njit(cache=True, nogil=True)
def _set_bit_jit(row: npt.NDArray[np.uint64], index: int, value: int) -> None:
    """Set bit ``index`` of a little-endian limb row to ``value``."""
    mask = np.uint64(1) << np.uint64(index % 64)
    if value:
        row[index // 64] |= mask
    else:
        row[index // 64] &= ~mask


@numba.njit(cache=True, nogil=True)
def _add_limbs_jit(
    acc: npt.NDArray[np.uint64], addend: npt.NDArray[np.uint64], carry: np.uint64
) -> np.uint64:
    """Add ``addend`` and ``carry`` into ``acc`` in place; return the carry out of the top limb."""
    for j in range(acc.shape[0]):
        s1 = acc[j] + addend[j]
        c1 = np.uint64(1) if s1 < acc[j] else np.uint64(0)
        s2 = s1 + carry
        c2 = np.uint64(1) if s2 < s1 else np.uint64(0)
        acc[j] = s2
        carry = c1 + c2
    return carry


@numba.njit(cache=True, nogil=True)
def _check_rows_fit_jit(rows: npt.NDArray[np.uint64], n_bits: int) -> None:
    """Raise if any row sets a bit at or above ``n_bits`` in its top limb."""
    n_limbs = rows.shape[1]
    top_bits = n_bits - (n_limbs - 1) * 64
    if top_bits >= 64:
        return
    mask = (np.uint64(1) << np.uint64(top_bits)) - np.uint64(1)
    for i in range(rows.shape[0]):
        if (rows[i, n_limbs - 1] & ~mask) != np.uint64(0):
            raise ValueError("decoded index exceeds n_bits")


@numba.njit(cache=True, nogil=True)
def _decode_gap_outcomes_jit(
    data: npt.NDArray[np.uint8], pos: int, k: int, n_bits: int
) -> tuple[npt.NDArray[np.uint64], int]:
    """Decode ``k`` byte-shuffled gaps into ``(k, limbs)`` outcome rows; return them and the end offset.

    The section is the gap byte width, then byte ``j`` (most significant first)
    of every gap, for each ``j``.
    """
    declared, pos = _decode_uleb128_jit(data, pos)
    if declared == np.uint64(0):
        raise ValueError("gap width must be at least one byte")
    if declared > np.uint64(max(1, (n_bits + 7) // 8)):
        raise ValueError("gap width exceeds the register")
    width = int(declared)
    if pos + width * k > data.shape[0]:
        raise ValueError("truncated gap section")

    n_limbs = max(1, (n_bits + 63) // 64)
    rows = np.zeros((k, n_limbs), dtype=np.uint64)
    gap = np.zeros(n_limbs, dtype=np.uint64)
    acc = np.zeros(n_limbs, dtype=np.uint64)
    top_byte_used = False
    for i in range(k):
        gap[:] = 0
        for j in range(width):
            byte_index = width - 1 - j
            gap[byte_index // 8] |= np.uint64(data[pos + j * k + i]) << np.uint64(
                (byte_index % 8) * 8
            )
        top_byte_used = top_byte_used or data[pos + i] != 0
        carry = _add_limbs_jit(acc, gap, np.uint64(0 if i == 0 else 1))
        if carry != np.uint64(0):
            raise ValueError("accumulated index overflows limb buffer")
        rows[i, :] = acc
    if width > 1 and not top_byte_used:
        raise ValueError("non-minimal gap width")
    _check_rows_fit_jit(rows, n_bits)
    return rows, pos + width * k


@numba.njit(cache=True, nogil=True)
def _read_bit_jit(data: npt.NDArray[np.uint8], bitpos: int, limit: int) -> int:
    """The bit at ``bitpos`` (MSB first within each byte), below ``limit``."""
    if bitpos >= limit:
        raise ValueError("truncated trie stream")
    return (int(data[bitpos >> 3]) >> (7 - (bitpos & 7))) & 1


@numba.njit(cache=True, nogil=True)
def _decode_trie_outcomes_jit(
    data: npt.NDArray[np.uint8], pos: int, k: int, n_bits: int
) -> tuple[npt.NDArray[np.uint64], int]:
    """Decode ``k`` binary-trie outcomes into ``(k, limbs)`` rows; return them and the end offset."""
    length, pos = _decode_uleb128_jit(data, pos)
    if length > np.uint64(data.shape[0] - pos):
        raise ValueError("truncated trie stream")
    end = pos + int(length)
    limit = end * 8
    bitpos = pos * 8

    n_limbs = max(1, (n_bits + 63) // 64)
    rows = np.zeros((k, n_limbs), dtype=np.uint64)
    path = np.zeros(n_limbs, dtype=np.uint64)
    # Pending nodes: outcome count, depth, and the path bit that leads to them.
    stack_count = np.empty(n_bits + 2, dtype=np.int64)
    stack_depth = np.empty(n_bits + 2, dtype=np.int64)
    stack_branch = np.empty(n_bits + 2, dtype=np.int64)
    stack_count[0], stack_depth[0], stack_branch[0] = k, 0, 0
    top = 1
    row = 0
    while top > 0:
        top -= 1
        count, depth, branch = stack_count[top], stack_depth[top], stack_branch[top]
        if count == 0:
            continue
        if depth > 0:
            _set_bit_jit(path, n_bits - depth, branch)
        if count == 1:
            for index in range(n_bits - depth - 1, -1, -1):
                _set_bit_jit(path, index, _read_bit_jit(data, bitpos, limit))
                bitpos += 1
            rows[row, :] = path
            row += 1
            continue
        if depth == n_bits:
            raise ValueError("trie has duplicate outcomes")
        width = 0
        while (count >> width) > 0:
            width += 1
        left = 0
        for _ in range(width):
            left = (left << 1) | _read_bit_jit(data, bitpos, limit)
            bitpos += 1
        if left > count:
            raise ValueError("trie split exceeds node size")
        stack_count[top], stack_depth[top], stack_branch[top] = (
            count - left,
            depth + 1,
            1,
        )
        stack_count[top + 1], stack_depth[top + 1], stack_branch[top + 1] = (
            left,
            depth + 1,
            0,
        )
        top += 2

    used_bytes = (bitpos + 7) // 8
    for padding in range(bitpos, used_bytes * 8):
        if _read_bit_jit(data, padding, limit):
            raise ValueError("nonzero trie padding")
    if used_bytes != end:
        raise ValueError("trie stream length mismatch")
    return rows, end


@numba.njit(cache=True, nogil=True)
def _decode_counts_jit(
    data: npt.NDArray[np.uint8], pos: int, k: int, total: int
) -> tuple[npt.NDArray[np.int64], int]:
    """Decode ``k`` counts that must sum to ``total``; return them and the end offset."""
    counts = np.empty(k, dtype=np.int64)
    remaining = np.uint64(total)
    for i in range(k):
        value, pos = _decode_uleb128_jit(data, pos)
        if value >= remaining:
            raise ValueError("counts exceed total")
        remaining -= value + np.uint64(1)
        counts[i] = np.int64(value) + 1
    if remaining != np.uint64(0):
        raise ValueError("counts do not sum to total")
    return counts, pos


@numba.njit(cache=True, nogil=True)
def _decode_qhist_body_jit(
    data: npt.NDArray[np.uint8],
    pos: int,
    layout: int,
    n_bits: int,
    k: int,
    total: int,
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.int64], int]:
    """Decode the outcome and count sections that start at ``pos``.

    Returns:
        ``(rows, counts, end)``: ``(k, limbs)`` outcome rows, their counts, and
        the offset just past the counts section.
    """
    if layout == _LAYOUT_GAPS:
        rows, pos = _decode_gap_outcomes_jit(data, pos, k, n_bits)
    else:
        rows, pos = _decode_trie_outcomes_jit(data, pos, k, n_bits)
    counts, pos = _decode_counts_jit(data, pos, k, total)
    return rows, counts, pos
