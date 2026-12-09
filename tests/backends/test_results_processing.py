# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from divi.backends import _results_processing as results_processing
from divi.backends import convert_counts_to_probs
from divi.backends._numba_kernels import _decode_uleb128_jit
from divi.backends._results_processing import (
    _decode_histogram_b64,
    _decode_qhist,
    _fit_counts_width,
    _limbs_to_bitstrings,
    _reverse_bitstrings,
)
from tests.backends._helpers import (
    build_qhist,
    build_qhist_envelope,
    build_qhist_payload,
    encode_qhist_gap_body,
    encode_qhist_trie_body,
    encode_shuffled_gaps,
    encode_uleb128,
)

# {"001": 1, "101": 3, "111": 1}: n=3, k=3, total=5; gaps 1, 3, 1 one byte wide; counts - 1 are 0, 2, 0.
HAND_HISTOGRAM = {"001": 1, "101": 3, "111": 1}
GAP_BODY = bytes.fromhex("03030501010301000200")
# Gaps 0x0102 and 0x0304 two bytes wide, high bytes first, then low bytes: outcomes 258 and 1031.
WIDE_GAP_HISTOGRAM = {format(258, "016b"): 1, format(1031, "016b"): 2}
WIDE_GAP_BODY = bytes.fromhex("10020302010302040001")
# Same histogram as a trie: split 1 of 3 ("01"), leaf "01", split 1 of 2 ("01"), leaves "1", "1": 0x57.
TRIE_BODY = bytes.fromhex("0303050157000200")
# {"000", "001", "010", "011"}: split 4 of 4 ("100"), "010", "01", "01"; 10 bits padded to 0x89 0x40.
TRIE_BODY_J4 = bytes.fromhex("03040402894000000000")


def encode_uleb128s(*values: int) -> bytes:
    return b"".join(encode_uleb128(value) for value in values)


class TestQoroServiceUtilities:
    """Decoding of qhist histogram payloads."""

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            pytest.param(GAP_BODY, HAND_HISTOGRAM, id="one-byte-gaps"),
            pytest.param(WIDE_GAP_BODY, WIDE_GAP_HISTOGRAM, id="two-byte-gaps"),
        ],
    )
    def test_decode_qhist_hand_vectors_gaps(self, body, expected):
        assert _decode_qhist(build_qhist_payload(body, 0)) == expected

    @pytest.mark.parametrize(
        ("body", "layout"), [(GAP_BODY, 0), (TRIE_BODY, 1)], ids=["gaps", "trie"]
    )
    def test_decode_qhist_stored_body(self, body, layout):
        """The layout byte's top bit marks a body sent without zlib."""
        payload = build_qhist_payload(body, layout, stored=True)
        assert _decode_qhist(payload) == HAND_HISTOGRAM

    def test_qhist_gap_body_matches_hand_vectors(self):
        assert encode_qhist_gap_body(3, [(1, 1), (5, 3), (7, 1)]) == GAP_BODY
        assert encode_qhist_gap_body(16, [(258, 1), (1031, 2)]) == WIDE_GAP_BODY

    @pytest.mark.parametrize(
        ("section", "match"),
        [
            pytest.param(
                encode_uleb128s(2) + bytes([0, 1]),
                "non-minimal gap width",
                id="non-minimal",
            ),
            pytest.param(
                encode_uleb128s(3) + bytes([1, 0, 0]),
                "gap width exceeds the register",
                id="wider-than-register",
            ),
            pytest.param(encode_uleb128s(2), "truncated gap section", id="truncated"),
            pytest.param(encode_uleb128s(0), "at least one byte", id="zero-width"),
        ],
    )
    def test_decode_qhist_gap_section_rejects(self, section, match):
        """A 16-bit histogram with one outcome: its gap is at most two bytes wide, minimal, and present."""
        body = encode_uleb128s(16, 1, 1) + section + encode_uleb128s(0)
        with pytest.raises(ValueError, match=match):
            _decode_qhist(build_qhist_payload(body, 0))

    def test_qhist_trie_body_matches_hand_vectors(self):
        assert encode_qhist_trie_body(3, [(1, 1), (5, 3), (7, 1)]) == TRIE_BODY
        assert encode_qhist_trie_body(3, [(i, 1) for i in range(4)]) == TRIE_BODY_J4

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            pytest.param(TRIE_BODY, HAND_HISTOGRAM, id="three-outcomes"),
            pytest.param(
                TRIE_BODY_J4,
                {"000": 1, "001": 1, "010": 1, "011": 1},
                id="four-outcome-split",
            ),
            pytest.param(bytes.fromhex("0001050004"), {"": 5}, id="zero-width"),
            pytest.param(bytes.fromhex("03000000"), {}, id="empty"),
        ],
    )
    def test_decode_qhist_hand_vectors_trie(self, body, expected):
        assert _decode_qhist(build_qhist_payload(body, 1)) == expected

    @pytest.mark.parametrize("n_bits", [63, 64, 65, 128, 129, 300])
    def test_decode_qhist_trie_wide(self, n_bits):
        top = 1 << (n_bits - 1)
        entries = [(0, 2), (1, 1), (top - 1, 4), (top, 3), ((1 << n_bits) - 1, 1)]
        assert _decode_qhist(build_qhist(n_bits, entries, layout=1)) == {
            format(i, f"0{n_bits}b"): c for i, c in entries
        }

    @pytest.mark.parametrize(
        ("body", "match"),
        [
            pytest.param(
                bytes.fromhex("02020201c00000"),
                "trie split exceeds node size",
                id="split-above-node",
            ),
            pytest.param(
                bytes.fromhex("03040402894100000000"),
                "nonzero trie padding",
                id="padding",
            ),
            pytest.param(
                bytes.fromhex("030404018900000000"),
                "truncated trie stream",
                id="truncated",
            ),
            pytest.param(
                bytes.fromhex("030305025700000200"),
                "trie stream length mismatch",
                id="spare-byte",
            ),
            pytest.param(
                bytes.fromhex("01020201800000"),
                "trie has duplicate outcomes",
                id="duplicate",
            ),
        ],
    )
    def test_decode_qhist_trie_rejects(self, body, match):
        with pytest.raises(ValueError, match=match):
            _decode_qhist(build_qhist_payload(body, 1))

    def test_build_qhist_picks_smaller_layout(self):
        rng = np.random.default_rng(0)
        n_bits = 300
        entries = sorted(
            {(int.from_bytes(rng.bytes(38), "big") >> 4, 1) for _ in range(50)}
        )
        chosen = build_qhist(n_bits, entries)
        assert chosen == min(
            build_qhist(n_bits, entries, 0), build_qhist(n_bits, entries, 1), key=len
        )
        assert _decode_qhist(chosen) == {
            format(i, f"0{n_bits}b"): c for i, c in entries
        }

    def test_decode_qhist_empty_histogram(self):
        assert _decode_qhist(build_qhist_payload(bytes.fromhex("03000001"), 0)) == {}
        with pytest.raises(ValueError, match="empty histogram must have zero total"):
            _decode_qhist(build_qhist_payload(bytes.fromhex("030005"), 0))

    def test_decode_qhist_zero_width(self):
        assert _decode_qhist(build_qhist_payload(bytes.fromhex("000105010004"), 0)) == {
            "": 5
        }
        with pytest.raises(ValueError, match="more outcomes than the width allows"):
            _decode_qhist(build_qhist_payload(encode_uleb128s(0, 2, 2, 0, 0, 0, 0), 0))

    @pytest.mark.parametrize("n_bits", [1, 63, 64, 65, 128, 129, 300])
    def test_decode_qhist_gap_top_bit_set(self, n_bits):
        """The top bit and the all-ones outcome decode at every limb boundary."""
        entries = dict([(1 << (n_bits - 1), 1), ((1 << n_bits) - 1, 2)])
        blob = build_qhist(n_bits, list(entries.items()), layout=0)
        assert _decode_qhist(blob) == {
            format(i, f"0{n_bits}b"): c for i, c in entries.items()
        }

    @pytest.mark.parametrize("n_bits", [64, 128])
    def test_decode_qhist_gap_carry_overflow_raises(self, n_bits):
        """A gap that carries past the top limb cannot wrap to a small index."""
        body = (
            encode_uleb128s(n_bits, 2, 2)
            + encode_shuffled_gaps([(1 << n_bits) - 1, 0])
            + encode_uleb128s(0, 0)
        )
        with pytest.raises(ValueError, match="overflows limb buffer"):
            _decode_qhist(build_qhist_payload(body, 0))

    def test_decode_qhist_gap_index_above_width_raises(self):
        with pytest.raises(ValueError, match="exceeds n_bits"):
            body = (
                encode_uleb128s(4, 1, 1)
                + encode_shuffled_gaps([16])
                + encode_uleb128s(0)
            )
            _decode_qhist(build_qhist_payload(body, 0))

    @pytest.mark.parametrize(
        ("total", "count_minus_one", "match"),
        [(2, 2, "counts exceed total"), (5, 0, "counts do not sum to total")],
    )
    def test_decode_qhist_counts_must_match_total(self, total, count_minus_one, match):
        with pytest.raises(ValueError, match=match):
            body = (
                encode_uleb128s(3, 1, total)
                + encode_shuffled_gaps([0])
                + encode_uleb128s(count_minus_one)
            )
            _decode_qhist(build_qhist_payload(body, 0))

    def test_decode_qhist_total_above_63_bits_raises(self):
        with pytest.raises(ValueError, match="total exceeds"):
            _decode_qhist(build_qhist_payload(encode_uleb128s(3, 1, 1 << 63, 0, 0), 0))

    def test_decode_qhist_non_shortest_uleb128_raises(self):
        body = b"\x83\x00" + encode_uleb128s(1, 1, 0, 0)
        with pytest.raises(ValueError, match="non-shortest"):
            _decode_qhist(build_qhist_payload(body, 0))

    def test_decode_qhist_huge_k_rejected_before_allocation(self):
        body = encode_uleb128s(300, 10**12, 10**12)
        with pytest.raises(ValueError, match="more outcomes than the payload can hold"):
            _decode_qhist(build_qhist_payload(body, 0))

    @pytest.mark.parametrize(
        ("blob", "match"),
        [
            pytest.param(
                build_qhist_payload(GAP_BODY, 0, magic=b"QHSX"), "bad magic", id="magic"
            ),
            pytest.param(
                build_qhist_payload(GAP_BODY, 0, version=2),
                "unsupported qhist version 2",
                id="version",
            ),
            pytest.param(
                build_qhist_payload(GAP_BODY, 7),
                "unsupported qhist layout 7",
                id="layout",
            ),
            pytest.param(
                build_qhist_payload(GAP_BODY, 0x40),
                "unsupported qhist layout 64",
                id="unknown-flag",
            ),
            pytest.param(
                build_qhist_payload(GAP_BODY, 0x82),
                "unsupported qhist layout 130",
                id="stored-unknown-layout",
            ),
            pytest.param(
                build_qhist_payload(GAP_BODY + b"\x00", 0, stored=True),
                "trailing bytes after the body",
                id="after-stored-body",
            ),
            pytest.param(
                build_qhist_payload(b"", 0, stored=True),
                "truncated ULEB128 varint",
                id="empty-stored-body",
            ),
            pytest.param(
                build_qhist_payload(GAP_BODY, 0)[:5],
                "truncated header",
                id="short-header",
            ),
            pytest.param(
                build_qhist_payload(GAP_BODY, 0)[:6]
                + b"\x00"
                + build_qhist_payload(GAP_BODY, 0)[7:],
                "not a valid zlib stream",
                id="corrupt-zlib",
            ),
            pytest.param(
                build_qhist_payload(GAP_BODY, 0)[:-3],
                "not a valid zlib stream",
                id="truncated-zlib",
            ),
            pytest.param(
                build_qhist_payload(GAP_BODY, 0) + b"\x00",
                "trailing data after the zlib stream",
                id="after-zlib",
            ),
            pytest.param(
                build_qhist_payload(GAP_BODY + b"\x00", 0),
                "trailing bytes after the body",
                id="after-body",
            ),
        ],
    )
    def test_decode_qhist_rejects_framing(self, blob, match):
        with pytest.raises(ValueError, match=match):
            _decode_qhist(blob)

    def test_decode_qhist_million_bit_width_decodes(self):
        n_bits = (1 << 20) + 1
        blob = build_qhist(n_bits, [(1, 2)])
        assert _decode_qhist(blob) == {"0" * (n_bits - 1) + "1": 2}

    @pytest.mark.parametrize(
        ("encoded", "expected"),
        [
            pytest.param(
                build_qhist_envelope(build_qhist_payload(GAP_BODY, 0)),
                HAND_HISTOGRAM,
                id="qhist",
            ),
            pytest.param(
                build_qhist_envelope(build_qhist_payload(GAP_BODY, 0)) | {"n_bits": 99},
                HAND_HISTOGRAM,
                id="extra-field-ignored",
            ),
            pytest.param({"encoding": "qhist", "payload": ""}, {}, id="empty"),
            pytest.param({"encoding": "qhist"}, {}, id="missing"),
        ],
    )
    def test_decode_histogram_b64(self, encoded, expected):
        assert _decode_histogram_b64(encoded) == expected

    @pytest.mark.parametrize(
        ("encoded", "match"),
        [
            pytest.param(
                {"encoding": "qh1", "payload": "AA=="},
                "Unsupported encoding: qh1",
                id="old-format",
            ),
            pytest.param(
                {"encoding": "qhist", "payload": "not base64!"},
                "payload is not valid base64",
                id="bad-base64",
            ),
            pytest.param(
                {"encoding": "qhist", "payload": 5},
                "payload must be a base64 string",
                id="not-a-string",
            ),
        ],
    )
    def test_decode_histogram_b64_rejects(self, encoded, match):
        with pytest.raises(ValueError, match=match):
            _decode_histogram_b64(encoded)

    @pytest.mark.parametrize(
        ("data", "start", "expected"),
        [
            pytest.param([0x05], 0, (5, 1), id="one-byte"),
            pytest.param([0x80, 0x01], 0, (128, 2), id="two-bytes"),
            pytest.param([0x00, 0x05], 1, (5, 2), id="offset"),
            pytest.param(
                list(encode_uleb128((1 << 64) - 1)), 0, ((1 << 64) - 1, 10), id="max"
            ),
        ],
    )
    def test_uleb128_decode(self, data, start, expected):
        value, pos = _decode_uleb128_jit(np.array(data, dtype=np.uint8), start)
        assert (int(value), pos) == expected

    @pytest.mark.parametrize(
        ("data", "match"),
        [
            pytest.param([0x80, 0x00], "non-shortest", id="non-shortest"),
            pytest.param(list(encode_uleb128(1 << 64)), "exceeds 64 bits", id="2**64"),
            pytest.param([0x80], "truncated", id="truncated-after-one-byte"),
            pytest.param([0x80, 0x80, 0x80], "truncated", id="truncated-mid-value"),
        ],
    )
    def test_uleb128_decode_rejects(self, data, match):
        with pytest.raises(ValueError, match=match):
            _decode_uleb128_jit(np.array(data, dtype=np.uint8), 0)

    @pytest.mark.parametrize("n_bits", [65, -3])
    def test_limbs_to_bitstrings_width_wider_than_limbs_raises(self, n_bits):
        """A width past the limb buffer would silently render a short slice."""
        with pytest.raises(ValueError, match="not renderable"):
            _limbs_to_bitstrings(np.zeros((1, 1), dtype=np.uint64), n_bits, 1)

    def test_limbs_to_bitstrings_spans_render_blocks(self, monkeypatch):
        """Rendering is chunked, so rows must not be dropped or reordered."""
        monkeypatch.setattr(results_processing, "_RENDER_BLOCK_CELLS", 40)
        n_rows = 7
        limbs = np.arange(n_rows, dtype=np.uint64).reshape(n_rows, 1)
        rendered = _limbs_to_bitstrings(limbs, 20, 1)
        assert rendered == [format(i, "020b") for i in range(n_rows)]

    def test_limbs_to_bitstring_zero_width(self):
        """Zero-width rows render as empty strings, whatever the limbs hold."""
        limbs = np.zeros((1, 1), dtype=np.uint64)
        assert _limbs_to_bitstrings(limbs, 0, 1) == [""]

        # Non-zero limb content must also be ignored at width 0.
        limbs[0, 0] = np.uint64(0xDEADBEEF)
        assert _limbs_to_bitstrings(limbs, 0, 1) == [""]

    def test_limbs_to_bitstring_multiple_of_64(self):
        """Width exactly a multiple of 64 must return the full concatenation."""
        limbs = np.array([[np.uint64(0x5), np.uint64(0x1)]], dtype=np.uint64)
        (result,) = _limbs_to_bitstrings(limbs, 128, 2)
        assert len(result) == 128
        # Top limb (0x1) -> bit 0 of limb[1] set -> bit 64 of the 128-bit value
        # -> position (128 - 1 - 64) = 63 from the left.
        assert result[63] == "1"
        # Low limb (0x5) -> bits 0 and 2 set -> positions 127 and 125 from left.
        assert result[127] == "1" and result[125] == "1"
        # All other bits zero.
        ones = {63, 125, 127}
        assert {i for i, c in enumerate(result) if c == "1"} == ones

    @pytest.mark.parametrize("n_bits", [7, 65, 130])
    def test_limbs_to_bitstrings_batch_matches_scalar_format(self, n_bits):
        """A batch render equals per-row big-endian formatting at any width."""
        rng = np.random.default_rng(0)
        n_limbs = (n_bits + 63) // 64
        limbs = rng.integers(
            0, 1 << 63, size=(5, n_limbs), dtype=np.uint64, endpoint=True
        )
        # Keep every value inside the declared width.
        top_bits = n_bits - (n_limbs - 1) * 64
        if top_bits < 64:
            limbs[:, -1] &= np.uint64((1 << top_bits) - 1)

        expected = [
            format(
                sum(int(limb) << (64 * j) for j, limb in enumerate(row)), f"0{n_bits}b"
            )
            for row in limbs
        ]
        assert _limbs_to_bitstrings(limbs, n_bits, n_limbs) == expected


@pytest.mark.parametrize(
    "inp, expected",
    [
        pytest.param({"100": 5, "011": 5}, {"001": 5, "110": 5}, id="asymmetric"),
        pytest.param({}, {}, id="empty"),
        pytest.param(
            {"010": 4, "111": 6}, {"010": 4, "111": 6}, id="palindromic_unchanged"
        ),
    ],
)
def test_reverse_bitstrings(inp, expected):
    assert _reverse_bitstrings(inp) == expected


@pytest.mark.parametrize(
    "counts, width, expected",
    [
        pytest.param({"1": 3}, 3, {"100": 3}, id="padded"),
        pytest.param({"101": 2}, 2, {"10": 2}, id="truncated"),
        pytest.param({"01": 4}, 0, {"01": 4}, id="no-register"),
        pytest.param({"01": 4, "10": 1}, 2, {"01": 4, "10": 1}, id="already-fitted"),
        pytest.param({"01": 4, "1": 1}, 2, {"01": 4, "10": 1}, id="mixed-widths"),
    ],
)
def test_fit_counts_width(counts, width, expected):
    """Keys are fitted to the classical register, c[0] leftmost."""
    assert _fit_counts_width(counts, width) == expected


@pytest.mark.parametrize(
    "counts, shots, expected",
    [
        pytest.param(
            {"tag0": {"00": 30, "11": 70}},
            100,
            {"tag0": {"00": 0.3, "11": 0.7}},
            id="basic",
        ),
        pytest.param(
            {"a": {"0": 5, "1": 5}, "b": {"0": 2, "1": 8}},
            10,
            {"a": {"0": 0.5, "1": 0.5}, "b": {"0": 0.2, "1": 0.8}},
            id="multiple_tags",
        ),
        pytest.param({}, 100, {}, id="empty"),
        pytest.param({"t": {"101": 1}}, 1, {"t": {"101": 1.0}}, id="single_shot"),
    ],
)
def test_convert_counts_to_probs(counts, shots, expected):
    """Counts are divided by shots independently within each tag."""
    assert convert_counts_to_probs(counts, shots=shots) == expected
