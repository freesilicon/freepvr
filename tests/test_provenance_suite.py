#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Offline unit tests for the Volcanic black-box provenance probe & manifest suite."""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "freepvr-twin"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "freeusc"))

import gen_provenance_probes as gpp  # noqa: E402
import verify_provenance_manifest as vpm  # noqa: E402


class TestProvenanceSuite(unittest.TestCase):
    def test_committed_provenance_corpus_coverage(self) -> None:
        corpus_path = REPO_ROOT / "probes" / "provenance" / "provenance_corpus.json"
        self.assertTrue(corpus_path.exists(), f"Missing {corpus_path}")
        data = json.loads(corpus_path.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "freepvr-provenance-corpus-v1")
        probes = data["probes"]

        sc_ids = {p["expected_sc"] for p in probes if p["category"] == "sc_table"}
        self.assertEqual(sc_ids, set(range(128)))

        ftst_ids = {p["expected_tst_type"] for p in probes if p["category"] == "fop_tst_swap"}
        self.assertEqual(ftst_ids, set(range(8)))

        cats = set(data["categories"])
        self.assertTrue({"sc_table", "fop_tst_swap", "af32_trig", "bit_lut16", "vmap_pck_conv_fmt", "smp_int_lod"}.issubset(cats))

        for p in probes:
            for key in ("comp_file", "vert_file", "frag_file"):
                rel = p.get(key)
                if rel:
                    src = REPO_ROOT / "probes" / "provenance" / rel
                    self.assertTrue(src.exists(), f"Missing GLSL source {src}")
                    self.assertIn("SPDX-License-Identifier: Apache-2.0", src.read_text(encoding="utf-8"))

    def test_fop_and_af32_evidence(self) -> None:
        manifest = json.loads((REPO_ROOT / "proof/volcanic-provenance/provenance_manifest.json").read_text())
        self.assertEqual([(e["tst_type"], e["name"], e["swapped_raw"]) for e in manifest["fop_tst_swap"]],
                         vpm.FOP_TST_META)
        guard = manifest["guards"]["af32_sqrt"]
        specs, files = gpp.build_provenance_specs()
        twins = [s for s in specs if s.category == "af32_sqrt"]
        self.assertEqual({s.probe_id for s in twins}, set(guard["words"]))
        for twin in twins:
            for rel in (twin.vert_file, twin.frag_file):
                self.assertEqual(files[rel], (REPO_ROOT / "probes/provenance" / rel).read_text())
        self.assertIn("invariant bits;", files["graphics/af32_sqrt.vert"])
        self.assertEqual(guard["words"]["af32_vs_sqrt"], ["0x8a00429a"])
        self.assertEqual(guard["vs_ulp"], {"0": 3743, "1": 337})
        self.assertEqual(guard["fs_ulp"], {"0": 2815, "1": 1258, "2": 7})

    def test_sqrt_readback_validation(self) -> None:
        manifest = json.loads((REPO_ROOT / "proof/volcanic-provenance/provenance_manifest.json").read_text())
        rows = [[int(word, 16) for word in line.split()] for line in manifest["guards"]["af32_sqrt"]["edge_bits"]]
        # Independent exact-result sweep; keep the captured edge cases.
        seed = 29
        for i in range(4096):
            for shift in (13, -17, 5):
                seed ^= (seed << shift if shift > 0 else seed >> -shift) & 0xffffffff
            if i >= 16:
                x = ((1 + i % 254) << 23) | (seed & 0x7fffff)
                value, = struct.unpack("<f", struct.pack("<I", x))
                ref, = struct.unpack("<I", struct.pack("<f", math.sqrt(value)))
                rows.append([x, ref, ref, ref])
        self.assertEqual(vpm.summarize_sqrt_rows(rows)["vs_ulp"], {"0": 4080})
        for index, channel, delta in ((1, 2, 0x80000000), (11, 3, 0x400000), (25, 1, 1), (26, 2, 4)):
            rows[index][channel] ^= delta
            with self.assertRaises(ValueError):
                vpm.summarize_sqrt_rows(rows)
            rows[index][channel] ^= delta

    def test_c_selftest_compiles_and_passes(self) -> None:
        cc = shutil.which("cc") or shutil.which("clang")
        if not cc:
            self.skipTest("no host C compiler found")
        with tempfile.TemporaryDirectory(prefix="freepvr_prov_selftest_") as td:
            bin_path = Path(td) / "vk_provenance_selftest"
            subprocess.run(
                [
                    cc,
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-std=c11",
                    "-DFREEPVR_PROVENANCE_SELFTEST",
                    "-I",
                    str(REPO_ROOT / "probes"),
                    str(REPO_ROOT / "probes" / "vk_provenance_verify.c"),
                    "-o",
                    str(bin_path),
                    "-lm",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            res = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
            self.assertIn("selftest PASS", res.stdout)

    def test_manifest_builder_handles_synthetic_report(self) -> None:
        with tempfile.TemporaryDirectory(prefix="freepvr_prov_manifest_") as td:
            cap_dir = Path(td) / "caps"
            cap_dir.mkdir()
            analysis = vpm.analyze_probe_captures([cap_dir])
            fake_hw = {
                "device_name": "Synthetic Test Device",
                "vendor_id": "0x1010",
                "device_id": "0x7124",
                "hw_sc_rom": {"pass": 128, "fail": 0},
                "hw_fop_tst": {"pass": 8, "fail": 0},
                "hw_af32_trig": {"pass": 6, "fail": 0},
                "hw_bit_lut16": {"pass": 7, "fail": 0},
                "hw_pck_conv_fmt": {"pass": 16, "fail": 0},
                "hw_smp_int_lod": {"pass": 5, "fail": 0},
                "hw_pvr_formats": {"queried": 15, "live_pass": 15, "live_fail": 0},
            }
            manifest = vpm.build_manifest(analysis, [fake_hw])
            self.assertTrue(manifest["zero_v_bin_entries"])
            self.assertEqual(manifest["summary"]["sc_table_total"], 128)
            self.assertEqual(manifest["summary"]["sc_table_tagged"], 128)
            self.assertEqual(manifest["summary"]["fop_tst_total"], 8)
            self.assertEqual(manifest["summary"]["fop_tst_tagged"], 8)
            md = vpm.render_proof_md(manifest)
            self.assertIn("pco_volcanic_sc_table", md)


if __name__ == "__main__":
    unittest.main()
