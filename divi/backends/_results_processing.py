# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import base64
import binascii
import zlib
from collections.abc import Mapping
from typing import Any

import numpy as np

from ._numba_kernels import (
    _LAYOUT_GAPS,
    _LAYOUT_TRIE,
    _decode_qhist_body_jit,
    _decode_uleb128_jit,
)

#: Layout-byte bit marking a body sent without zlib.
_STORED_BODY = 0x80

#: Largest total shot count; counts are held as ``int64``.
_MAX_TOTAL = (1 << 63) - 1

_QHIST_MAGIC = b"QHST"
_QHIST_VERSION = 1
_HEADER_BYTES = 6

#: Maximum number of unpacked bit cells rendered per pass.
_RENDER_BLOCK_CELLS = 8 * 1024 * 1024


def _decode_histogram_b64(encoded: dict) -> dict[str, int]:
    """Decode a ``{"encoding": "qhist", "payload": base64}`` envelope into
    bitstring counts; an empty or missing payload is the empty histogram.

    Raises:
        ValueError: If the encoding is not ``qhist`` or the payload is malformed.
    """
    encoding = encoded.get("encoding")
    if encoding != "qhist":
        raise ValueError(f"Unsupported encoding: {encoding}")
    payload = encoded.get("payload")
    if not payload:
        return {}
    if not isinstance(payload, str):
        raise ValueError("payload must be a base64 string")
    try:
        blob = base64.b64decode(payload, validate=True)
    except binascii.Error as exc:
        raise ValueError("payload is not valid base64") from exc
    return _decode_qhist(blob)


def _inflate(stream: bytes) -> bytes:
    """Inflate exactly one complete zlib stream."""
    inflater = zlib.decompressobj()
    try:
        body = inflater.decompress(stream)
    except zlib.error as exc:
        raise ValueError("payload is not a valid zlib stream") from exc
    if not inflater.eof:
        raise ValueError("payload is not a valid zlib stream")
    if inflater.unused_data:
        raise ValueError("trailing data after the zlib stream")
    return body


def _decode_qhist(blob: bytes) -> dict[str, int]:
    """Decode a qhist payload into bitstring counts, ``s[0]`` the most significant bit.

    Raises:
        ValueError: If the payload is malformed or exceeds a decoder limit.
    """
    if len(blob) < _HEADER_BYTES:
        raise ValueError("truncated header")
    if blob[:4] != _QHIST_MAGIC:
        raise ValueError("bad magic")
    version, layout = blob[4], blob[5] & ~_STORED_BODY
    if version != _QHIST_VERSION:
        raise ValueError(f"unsupported qhist version {version}")
    if layout not in (_LAYOUT_GAPS, _LAYOUT_TRIE):
        raise ValueError(f"unsupported qhist layout {blob[5]}")

    if blob[5] & _STORED_BODY:
        body = blob[_HEADER_BYTES:]
    else:
        body = _inflate(blob[_HEADER_BYTES:])
    data = np.frombuffer(body, dtype=np.uint8)
    n_bits, pos = _decode_uleb128_jit(data, 0)
    k, pos = _decode_uleb128_jit(data, pos)
    total, pos = _decode_uleb128_jit(data, pos)
    n_bits, k, total = int(n_bits), int(k), int(total)
    if total > _MAX_TOTAL:
        raise ValueError(f"total exceeds {_MAX_TOTAL}")
    if k == 0 and total:
        raise ValueError("empty histogram must have zero total")
    if n_bits < 64 and k > 1 << n_bits:
        raise ValueError("more outcomes than the width allows")
    bytes_per_outcome = 2 if layout == _LAYOUT_GAPS else 1
    if k * bytes_per_outcome > len(body) - pos:
        raise ValueError("more outcomes than the payload can hold")

    rows, counts, end = _decode_qhist_body_jit(data, pos, layout, n_bits, k, total)
    if end != len(body):
        raise ValueError("trailing bytes after the body")
    keys = _limbs_to_bitstrings(rows, n_bits, rows.shape[1])
    return dict(zip(keys, counts.tolist()))


def _limbs_to_bitstrings(limbs: np.ndarray, n_bits: int, L: int) -> list[str]:
    """Render little-endian uint64 limb rows as ``n_bits``-wide binary strings.

    Args:
        limbs: ``(n_rows, L)`` uint64 array, limb ``k`` holding bits ``[64k, 64k+64)``.
        n_bits: Width of each rendered string.
        L: Number of limbs per row.
    """
    n_rows = limbs.shape[0]
    if n_bits < 0 or n_bits > L * 64:
        raise ValueError(f"width {n_bits} is not renderable from {L} limb(s)")

    out: list[str] = []
    rows_per_block = max(1, _RENDER_BLOCK_CELLS // (L * 64))
    for start in range(0, n_rows, rows_per_block):
        block = limbs[start : start + rows_per_block]
        # Most-significant limb first, big-endian bytes, then MSB-first bits.
        big_endian = np.ascontiguousarray(block[:, ::-1]).astype(">u8")
        bit_matrix = np.unpackbits(
            big_endian.view(np.uint8).reshape(block.shape[0], L * 8), axis=1
        )
        chars = bit_matrix[:, L * 64 - n_bits :] + np.uint8(ord("0"))
        flat = chars.tobytes().decode("ascii")
        out.extend(flat[i * n_bits : (i + 1) * n_bits] for i in range(block.shape[0]))
    return out


def _reverse_bitstrings(histogram: Mapping[str, Any]) -> dict[str, Any]:
    """``histogram`` with every bitstring key reversed."""
    return {bitstring[::-1]: value for bitstring, value in histogram.items()}


def _fit_counts_width(counts: Mapping[str, int], width: int) -> dict[str, int]:
    """Maestro's counts with each key fitted to ``width`` bits, c[0] leftmost.

    Maestro sizes keys by the highest qubit or classical bit a measurement touches.
    """
    if not width or all(len(bits) == width for bits in counts):
        return dict(counts)
    return {bits[:width].ljust(width, "0"): n for bits, n in counts.items()}


def convert_counts_to_probs(
    counts: Mapping[str, Mapping[str, int]], shots: int
) -> dict[str, dict[str, float]]:
    """Convert raw counts to probability distributions.

    Args:
        counts (dict[str, dict[str, int]]): The counts to convert to probabilities.
        shots (int): The number of shots.

    Returns:
        dict[str, dict[str, float]]: The probability distributions.
    """
    return {
        tag: {bitstring: count / shots for bitstring, count in probs.items()}
        for tag, probs in counts.items()
    }
