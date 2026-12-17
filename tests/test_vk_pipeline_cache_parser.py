#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""
Offline regression tests for the Vulkan pipeline-cache / pipeline-binary blob parser,
USC candidate-chunk scanner, instruction framer, and bitfield clusterer.

Existing fuzz coverage only asserts these entry points never raise; these tests pin the
decoded header fields, chunk boundaries, framing diagnostics, and hotspot ordering.

  python3 -m unittest tests.test_vk_pipeline_cache_parser -v
"""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "freeusc"))

import volcanic_bitdiff as vbd  # noqa: E402

UUID = bytes(range(16))
# Dense clean-room USC words used as high-entropy scanner payload.
DENSE = [0x4301E1E0, 0xD091A13A, 0x3380303E, 0x02400020, 0x820D0100, 0x1A316390, 0x95900808, 0x1A3DE390]


def _cache_header(header_size: int, version: int, vendor_id: int, extra: int | None = None) -> bytes:
    hdr = vbd.VK_CACHE_HEADER_V1.pack(header_size, version, vendor_id, 0x71022448, UUID)
    return hdr if extra is None else hdr + struct.pack("<I", extra)


def _words(values: list) -> bytes:
    return struct.pack(f"<{len(values)}I", *values)


class TestPipelineBlobHeader(unittest.TestCase):
    def test_img_cache_reports_36b_payload_offset_and_extra_u32(self) -> None:
        blob = _cache_header(32, 1, vbd.IMG_VENDOR_ID, extra=7) + b"\xaa" * 16
        hdr = vbd.parse_pipeline_blob_header(blob)
        self.assertEqual(hdr.format_kind, "vk_pipeline_cache")
        self.assertEqual(hdr.header_size, 32)
        self.assertEqual(hdr.vendor_id, vbd.IMG_VENDOR_ID)
        self.assertEqual(hdr.pvr_extra_u32, 7)
        self.assertEqual(hdr.payload_offset, vbd.VK_CACHE_PVR_HEADER_SIZE)
        self.assertEqual(hdr.payload_size, 16)
        self.assertEqual(hdr.uuid_hex, UUID.hex())

    def test_header_size_36_reads_extra_u32_for_any_vendor(self) -> None:
        hdr = vbd.parse_pipeline_blob_header(_cache_header(36, 1, 0x8086, extra=9) + b"\xaa" * 16)
        self.assertEqual(hdr.format_kind, "vk_pipeline_cache")
        self.assertEqual(hdr.header_size, 36)
        self.assertEqual(hdr.pvr_extra_u32, 9)
        self.assertEqual(hdr.payload_offset, 36)

    def test_non_img_32b_header_keeps_spec_payload_offset(self) -> None:
        hdr = vbd.parse_pipeline_blob_header(_cache_header(32, 1, 0x8086) + b"\xaa" * 16)
        self.assertEqual(hdr.format_kind, "vk_pipeline_cache")
        self.assertIsNone(hdr.pvr_extra_u32)
        self.assertEqual(hdr.payload_offset, 32)

    def test_pipeline_binary_key_is_32b_prefix(self) -> None:
        key = bytes(range(32))
        hdr = vbd.parse_pipeline_blob_header(key + struct.pack("<II", 3, 0xFFFFF) + b"\xaa" * 8)
        self.assertEqual(hdr.format_kind, "vk_pipeline_binary")
        self.assertEqual(hdr.header_size, 32)
        self.assertEqual(hdr.payload_offset, 32)
        self.assertEqual(hdr.payload_size, 16)
        self.assertEqual(hdr.uuid_hex, key.hex())
        self.assertEqual(hdr.pvr_extra_u32, 3)
        self.assertIsNone(hdr.header_version)

    def test_out_of_range_shader_type_or_field4_falls_back_to_raw(self) -> None:
        for shader_type, field4 in ((8, 0x100), (3, 0x100000)):
            with self.subTest(shader_type=shader_type, field4=field4):
                blob = bytes(range(32)) + struct.pack("<II", shader_type, field4) + b"\xaa" * 8
                self.assertEqual(vbd.parse_pipeline_blob_header(blob).format_kind, "raw_usc")

    def test_unsupported_cache_version_is_not_parsed_as_cache(self) -> None:
        blob = _cache_header(32, 2, vbd.IMG_VENDOR_ID) + struct.pack("<II", 3, 0x10) + b"\xaa" * 8
        self.assertNotEqual(vbd.parse_pipeline_blob_header(blob).format_kind, "vk_pipeline_cache")

    def test_short_blob_is_raw_usc_with_zero_offset(self) -> None:
        hdr = vbd.parse_pipeline_blob_header(b"\x01\x02\x03")
        self.assertEqual(hdr.format_kind, "raw_usc")
        self.assertEqual(hdr.payload_offset, 0)
        self.assertEqual(hdr.payload_size, 3)
        self.assertIsNone(hdr.uuid_hex)


class TestCandidateUscChunkScanner(unittest.TestCase):
    def test_zero_run_splits_payload_into_two_chunks(self) -> None:
        a = _words(DENSE)
        b = _words([w ^ 0x5A5A5A5A for w in DENSE])
        chunks = sorted(vbd.locate_candidate_usc_chunks(a + b"\x00" * 16 + b, 0), key=lambda c: c.offset)
        self.assertEqual([(c.offset, c.size) for c in chunks], [(0, 32), (48, 32)])

    def test_start_offset_is_added_to_reported_offsets(self) -> None:
        blob = b"\xff" * 36 + _words(DENSE)
        chunks = vbd.locate_candidate_usc_chunks(blob, 36)
        self.assertEqual([(c.offset, c.size) for c in chunks], [(36, 32)])

    def test_sparse_and_undersized_payloads_yield_no_candidates(self) -> None:
        for payload, label in ((b"\x00" * 256, "all-zero"), (b"\xff" * 256, "all-ff"), (_words(DENSE)[:20], "below-min")):
            with self.subTest(payload=label):
                self.assertEqual(vbd.locate_candidate_usc_chunks(payload, 0), [])

    def test_usc_end_terminator_scores_1_5x(self) -> None:
        # Both tails share a byte multiset, so entropy, zero ratio, and length match exactly
        # and the score ratio isolates the VOLCANIC_USC_END_VAL boost.
        terminated = vbd.locate_candidate_usc_chunks(_words(DENSE[:-1] + [0x8000001C]), 0)[0]
        plain = vbd.locate_candidate_usc_chunks(_words(DENSE[:-1] + [0x1C000080]), 0)[0]
        self.assertEqual(terminated.entropy_bits, plain.entropy_bits)
        self.assertEqual(terminated.zero_ratio, plain.zero_ratio)
        self.assertAlmostEqual(terminated.score / plain.score, 1.5, places=2)
        self.assertEqual(terminated.tail_u32_hex, "0x8000001c")


class TestVolcanicFraming(unittest.TestCase):
    def test_non_word_aligned_length_is_rejected(self) -> None:
        for data in (b"", b"\x01\x02\x03"):
            with self.subTest(size=len(data)):
                res = vbd.frame_volcanic_instructions(data)
                self.assertFalse(res["valid"])
                self.assertEqual(res["error"], "length_not_multiple_of_4")
                self.assertEqual(res["instruction_count"], 0)

    def test_missing_bit31_end_marker_is_reported(self) -> None:
        res = vbd.frame_volcanic_instructions(_words([0x00000000, 0x00000001]))
        self.assertFalse(res["valid"])
        self.assertEqual(res["instruction_count"], 0)
        self.assertIn("unterminated instruction", res["errors"][0])

    def test_packet_longer_than_family_maximum_is_reported(self) -> None:
        # ITR frames at most 3 dwords; bit 31 only lands on the 4th.
        res = vbd.frame_volcanic_instructions(_words([0x0000000C, 0, 0, 0x80000000]))
        self.assertFalse(res["valid"])
        self.assertEqual(res["errors"], ["word[0]: ITR packet length 4 > max 3"])

    def test_unknown_prefix_is_counted_but_still_framed(self) -> None:
        res = vbd.frame_volcanic_instructions(_words([0x80000004]))
        self.assertFalse(res["valid"])
        self.assertEqual(res["errors"], ["word[0]: unknown prefix UNK_0x04"])
        self.assertEqual(res["instruction_count"], 1)
        self.assertEqual(res["family_histogram"], {"UNK_0x04": 1})

    def test_only_four_even_prefixes_remain_unclassified(self) -> None:
        unknown = [p for p in range(64) if vbd.classify_volcanic_word0(p)[0].startswith("UNK_")]
        self.assertEqual(unknown, [0x04, 0x14, 0x24, 0x34])
        for p6 in range(64):
            fam, max_words = vbd.classify_volcanic_word0(p6)
            with self.subTest(prefix=p6):
                self.assertIn(max_words, (1, 2, 3, 4), fam)
        self.assertTrue(all(vbd.classify_volcanic_word0(p)[0] == "FOP" for p in range(1, 64, 2)))


class TestTwinDiffAndClustering(unittest.TestCase):
    def test_identical_buffers_report_full_prefix_and_no_diffs(self) -> None:
        d = vbd.diff_twin_bytes(b"\x01\x02\x03\x04", b"\x01\x02\x03\x04")
        self.assertTrue(d["identical"])
        self.assertEqual(d["common_prefix_bytes"], 4)
        self.assertEqual(d["word_diffs"], [])
        self.assertEqual(d["len_delta"], 0)

    def test_oversized_inner_region_uses_linear_bulk_alignment(self) -> None:
        # 1001 x 1000 inner words exceed _SEQMATCH_MAX_PRODUCT, forcing the linear path.
        a = _words([0x10000000 + i for i in range(1001)])
        b = _words([0x20000000 + i for i in range(1000)])
        d = vbd.diff_twin_bytes(a, b)
        self.assertEqual(d["common_prefix_bytes"], 0)
        self.assertEqual(d["common_suffix_bytes"], 0)
        self.assertEqual(d["diff_word_count"], 1000)
        self.assertEqual(d["insertions"], [])
        self.assertEqual(len(d["deletions"]), 1)
        self.assertEqual(d["deletions"][0]["word_count"], 1)
        self.assertEqual(d["deletions"][0]["byte_offset_a"], 4000)

    def test_hotspots_rank_by_pair_hits_and_cap_at_12(self) -> None:
        base = [0x11111111] * 20
        diffs = []
        for k in range(20):
            twin = list(base)
            twin[k] ^= 0xF
            diffs.append(vbd.diff_twin_bytes(_words(base), _words(twin)))
        for _ in range(2):
            twin = list(base)
            twin[7] ^= 0xF0
            diffs.append(vbd.diff_twin_bytes(_words(base), _words(twin)))

        cluster = vbd.cluster_group_diffs({"int_alu": diffs})["int_alu"]
        self.assertEqual(cluster["twin_pairs"], 22)
        self.assertEqual(len(cluster["bitfield_hotspots"]), 12)
        top = cluster["bitfield_hotspots"][0]
        self.assertEqual(top["byte_offset"], 28)
        self.assertEqual(top["pair_hits"], 3)
        self.assertEqual(top["combined_xor_mask"], "0x000000ff")
        self.assertEqual(top["bit_ranges"], ["[7:0]"])


if __name__ == "__main__":
    unittest.main()
