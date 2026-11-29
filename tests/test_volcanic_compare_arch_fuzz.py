#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""
Adversarial fuzz / property tests for `volcanic_bitdiff.py --compare-arch` (PR #13 hardening).

Throws thousands of malformed, truncated, mismatched-length, all-0x00, all-0xFF,
and randomized CXTP/DXT instruction streams at the framing parser, twin bit-diff,
header parser, candidate scanner, and compare-arch manifest loader. Every path
must be fail-closed: no unhandled exceptions, no crashes, no tracebacks, and
report renderers must never let manifest-controlled text inject lines or break
Markdown tables.

Runs cleanly on any laptop without a phone or vendor binaries:
  python3 -m unittest tests.test_volcanic_compare_arch_fuzz -v
"""

from __future__ import annotations

import json
import random
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "freeusc"))

import volcanic_bitdiff as vbd  # noqa: E402

SEED = 20261129
RNG = random.Random(SEED)
USC_BASE = struct.pack("<3I", 0x0414A76B, 0x80408808, 0x8000031C)


def _rand_bytes(max_len: int = 4096) -> bytes:
    style = RNG.randrange(6)
    if style == 0:
        return b""
    if style == 1:
        return bytes(RNG.randrange(256) for _ in range(RNG.randrange(0, max_len)))
    if style == 2:
        return b"\x00" * RNG.randrange(0, max_len)
    if style == 3:
        return b"\xff" * RNG.randrange(0, max_len)
    if style == 4:
        # truncated valid stream
        return USC_BASE[: RNG.randrange(0, len(USC_BASE))]
    # odd length
    n = RNG.randrange(0, max_len)
    if n % 2 == 0:
        n += 1
    return bytes(RNG.randrange(256) for _ in range(n))


def _rand_words(max_words: int = 512) -> bytes:
    n = RNG.randrange(0, max_words)
    return struct.pack(f"<{n}I", *[RNG.getrandbits(32) for _ in range(n)])


class TestFuzzParsers(unittest.TestCase):
    def test_frame_never_raises(self) -> None:
        for _ in range(1500):
            data = _rand_bytes() if RNG.random() < 0.5 else _rand_words()
            try:
                res = vbd.frame_volcanic_instructions(data)
            except Exception as exc:  # noqa: BLE001 - fuzz: any raise is a crash
                self.fail(f"frame_volcanic_instructions raised {type(exc).__name__}: {exc} for len {len(data)}")
            self.assertIsInstance(res, dict)
            self.assertIn("valid", res)
            self.assertIn("instruction_count", res)
            # valid streams must round-trip word counts
            if res["valid"]:
                total = sum(i["word_count"] for i in res["instructions"])
                self.assertEqual(total, len(data) // 4)

    def test_diff_never_raises_and_masks_sane(self) -> None:
        for _ in range(1000):
            a = _rand_bytes(1024) if RNG.random() < 0.5 else _rand_words(256)
            b = _rand_bytes(1024) if RNG.random() < 0.5 else _rand_words(256)
            try:
                d = vbd.diff_twin_bytes(a, b)
            except Exception as exc:  # noqa: BLE001
                self.fail(f"diff_twin_bytes raised {type(exc).__name__}: {exc}")
            self.assertEqual(d["len_a"], len(a))
            self.assertEqual(d["len_b"], len(b))
            for wd in d.get("word_diffs", []):
                self.assertEqual(wd["xor_mask"], wd["val_a"] ^ wd["val_b"])
                self.assertLessEqual(wd["xor_mask"], 0xFFFFFFFF)
                self.assertEqual(wd["hamming_weight"], bin(wd["xor_mask"]).count("1"))
                # bit ranges must exactly describe the mask
                rebuilt = 0
                for r in wd["bit_ranges"]:
                    hi_s, lo_s = r.strip("[]").split(":")
                    hi, lo = int(hi_s), int(lo_s)
                    for bit in range(lo, hi + 1):
                        rebuilt |= 1 << bit
                self.assertEqual(rebuilt, wd["xor_mask"])

    def test_parsers_never_raise(self) -> None:
        for _ in range(800):
            data = _rand_bytes()
            for fn in (
                lambda: vbd.parse_pipeline_blob_header(data),
                lambda: vbd.locate_candidate_usc_chunks(data, 0),
                lambda: vbd.locate_candidate_usc_chunks(data, RNG.randrange(0, 40)),
                lambda: vbd.bit_ranges_from_mask(RNG.getrandbits(32)),
                lambda: vbd.cluster_group_diffs({"g": [vbd.diff_twin_bytes(data, _rand_words(16))]}),
            ):
                try:
                    fn()
                except Exception as exc:  # noqa: BLE001
                    self.fail(f"parser raised {type(exc).__name__}: {exc}")

    def test_frame_extreme_lengths(self) -> None:
        for data in (
            b"", b"\x00", b"\x00" * 3, b"\x00" * 4, b"\xff" * 4,
            b"\x00" * 65536, b"\xff" * 65536, b"\x00" * 65537,
        ):
            res = vbd.frame_volcanic_instructions(data)
            self.assertIsInstance(res["valid"], bool)

    def test_large_shifted_diff_completes_linear(self) -> None:
        n = 100_000
        a_words = list(range(n))
        b_words = list(range(n // 2, n)) + list(range(n // 2))
        ba = struct.pack(f"<{n}I", *a_words)
        bb = struct.pack(f"<{n}I", *b_words)
        start = time.time()
        d = vbd.diff_twin_bytes(ba, bb)
        elapsed = time.time() - start
        self.assertLess(elapsed, 10.0, f"large shifted diff took {elapsed:.2f}s (quadratic DoS?)")
        self.assertFalse(d["identical"])

    def test_bit_ranges_roundtrip(self) -> None:
        for _ in range(500):
            mask = RNG.getrandbits(32)
            rebuilt = 0
            for r in vbd.bit_ranges_from_mask(mask):
                hi_s, lo_s = r.strip("[]").split(":")
                for bit in range(int(lo_s), int(hi_s) + 1):
                    rebuilt |= 1 << bit
            self.assertEqual(rebuilt, mask)
        self.assertEqual(vbd.bit_ranges_from_mask(0), [])
        self.assertEqual(vbd.bit_ranges_from_mask(0xFFFFFFFF), ["[31:0]"])


class TestFuzzCompareArch(unittest.TestCase):
    def test_compare_never_raises_on_evil_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for trial in range(250):
                probes_a, probes_b = [], []
                for i in range(RNG.randrange(0, 4)):
                    name = f"p{i}"
                    ka = RNG.randrange(4)
                    if ka == 0:
                        probes_a.append({"name": name, "usc_hex": _rand_bytes(512).hex()})
                    elif ka == 1:
                        probes_a.append({"name": name, "words": [RNG.getrandbits(32) for _ in range(RNG.randrange(0, 64))]})
                    elif ka == 2:
                        probes_a.append({"name": name, "words_hex": [f"0x{RNG.getrandbits(32):08x}" for _ in range(RNG.randrange(0, 16))]})
                    else:
                        probes_a.append({"name": name, "usc_hex": ""})
                    probes_b.append({"name": name, "usc_hex": _rand_bytes(512).hex()})
                pa, pb = d / "a.json", d / "b.json"
                pa.write_text(json.dumps({"device_name": "DXT-48-1536", "probes": probes_a}))
                pb.write_text(json.dumps({"device_name": "CXTP-48-1536", "probes": probes_b}))
                try:
                    rep = vbd.compare_arch_manifests(pa, pb)
                    txt = vbd.compare_report_to_text(rep)
                    md = vbd.compare_report_to_markdown(rep)
                    js = json.dumps(rep)
                except Exception as exc:  # noqa: BLE001
                    self.fail(f"trial {trial}: compare raised {type(exc).__name__}: {exc}")
                self.assertIn("Volcanic", txt)
                self.assertIn("Volcanic", md)
                self.assertEqual(json.loads(js)["schema_version"], 1)
                # every markdown table row must remain a single well-formed row
                for line in md.splitlines():
                    if line.startswith("| `"):
                        self.assertTrue(line.endswith("|"), line)
                        self.assertGreaterEqual(line.count("|"), 5, line)

    def test_report_escaping(self) -> None:
        evil = "p|ipe`tick`\nFAKE LINE: injected\r\nsecond"
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            blob = {"device_name": "DXT\nINJECTED", "probes": [{"name": evil, "usc_hex": USC_BASE.hex()}]}
            pa, pb = d / "a.json", d / "b.json"
            pa.write_text(json.dumps(blob))
            pb.write_text(json.dumps({"device_name": "CXTP", "probes": [{"name": evil, "usc_hex": USC_BASE.hex()}]}))
            rep = vbd.compare_arch_manifests(pa, pb)
            txt = vbd.compare_report_to_text(rep)
            md = vbd.compare_report_to_markdown(rep)
            self.assertNotIn("\nFAKE LINE", txt)
            self.assertNotIn("\nFAKE LINE", md)
            self.assertNotIn("`tick`", md)
            self.assertNotIn("INJECTED\n", txt.split("Arch A:")[1].splitlines()[0] + "\n")

    def test_file_refs_contained(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "sub").mkdir()
            (d / "outside.usc").write_bytes(USC_BASE)
            good = {"device_name": "CXTP-48-1536", "probes": [{"name": "p", "file": "outside.usc"}]}
            bad = {"device_name": "DXT-48-1536", "probes": [{"name": "p", "file": "../outside.usc"}]}
            pa = d / "sub" / "a.json"
            pb = d / "b.json"
            pa.write_text(json.dumps(bad))
            pb.write_text(json.dumps(good))
            with self.assertRaises(ValueError):
                vbd.compare_arch_manifests(pa, pb)
            # absolute path outside also blocked
            pa.write_text(json.dumps({"device_name": "X", "probes": [{"name": "p", "file": str(d / "outside.usc")}]}))
            with self.assertRaises(ValueError):
                vbd.compare_arch_manifests(pa, pb)

    def test_cli_fail_closed_no_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cli = [sys.executable, str(REPO_ROOT / "tools" / "freeusc" / "volcanic_bitdiff.py")]
            cases = [
                "{not json",
                json.dumps({"probes": [{"name": "p", "usc_hex": "zz"}]}),
                json.dumps({"no_list": 1}),
                json.dumps({"probes": [{"name": "p", "file": "../escape.bin"}]}),
                json.dumps({"probes": [{"useless": 1}]}),
                "[]",
            ]
            for i, body in enumerate(cases):
                m1, m2 = d / f"m1_{i}.json", d / f"m2_{i}.json"
                m1.write_text(body)
                m2.write_text(json.dumps({"device_name": "DXT-48-1536", "probes": [{"name": "p", "usc_hex": USC_BASE.hex()}]}))
                proc = subprocess.run(
                    cli + ["compare-arch", str(m2), str(m1)],
                    capture_output=True, text=True, timeout=60,
                )
                self.assertIn(proc.returncode, (0, 2), f"case {i} rc={proc.returncode} stderr={proc.stderr}")
                self.assertNotIn("Traceback", proc.stderr)

    def test_hex_and_word_forms_reject_garbage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            pa, pb = d / "a.json", d / "b.json"
            pb.write_text(json.dumps({"device_name": "B", "probes": [{"name": "p", "usc_hex": USC_BASE.hex()}]}))
            for probe in (
                {"name": "p", "usc_hex": "zz"},
                {"name": "p", "usc_hex": "0xzz"},
                {"name": "p", "words": ["a"]},
                {"name": "p", "words_hex": [None]},
                {"name": "p", "words": [0] * (vbd._MAX_WORDS_PER_PROBE + 1)},
            ):
                pa.write_text(json.dumps({"device_name": "A", "probes": [probe]}))
                with self.assertRaises(ValueError):
                    vbd.compare_arch_manifests(pa, pb)


if __name__ == "__main__":
    unittest.main()
