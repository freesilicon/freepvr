# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Offline G4.2/G4.3 smoke tests for FreePVR (3D validators + graphics USC, no hardware)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "freepvr-twin"))

from freepvr_twin.fixtures import (
    build_clear_color_fragment_words,
    build_valid_3d_job_bundle,
)
from freepvr_twin.freeusc_sim import evaluate_graphics_shader, validate_emitpix_sequence
from freepvr_twin.g3d import encode_vdm_stream_terminate, validate_3d_job_bundle


class TestG4Offline(unittest.TestCase):
    def test_valid_3d_bundle_passes(self):
        v = validate_3d_job_bundle(build_valid_3d_job_bundle(), workload="tests-valid-3d")
        self.assertTrue(v["pass"], v)

    def test_missing_vdm_terminate_fails(self):
        import copy

        b = copy.deepcopy(build_valid_3d_job_bundle())
        b["geom"]["vdm"] = b["geom"]["vdm"][:-1]
        v = validate_3d_job_bundle(b, workload="tests-neg-vdm")
        self.assertFalse(v["pass"])
        self.assertIn("VDM_MISSING_TERMINATE", [d["code"] for d in v["diagnostics"]])

    def test_clear_color_shader_passes(self):
        v = evaluate_graphics_shader(
            build_clear_color_fragment_words(0xFF112233),
            workload="tests-clear",
            expected_pixel={0: 0xFF112233},
        )
        self.assertTrue(v["pass"], v)

    def test_emitpix_sequence_guard(self):
        ok, _ = validate_emitpix_sequence(build_clear_color_fragment_words())
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
