# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Hardening regression tests for PR #16 adversarial red-team (FAIL-CLOSED)."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from freepvr_twin.g3d import validate_vdm_stream, validate_ppp_3d, validate_isp_3d, validate_pbe_3d, validate_3d_job_bundle
from freepvr_twin.freeusc_isa import decode_stream
from freepvr_twin.freeusc_sim import validate_uvsw_sequence, validate_emitpix_sequence, validate_smp
from freepvr_twin.reward import Diagnostic


def _diags(fn, *a, **k):
    d: list[Diagnostic] = []
    c: dict = {}
    fn(*a, diags=d, checks=c, **k)
    return d, c


class TestVDMFailClosed(unittest.TestCase):
    def test_non_iterable_inputs_fail_closed(self):
        for bad in (12345, None, 3.14, object()):
            d, c = _diags(validate_vdm_stream, bad)
            self.assertFalse(c["vdm_ok"])
            self.assertTrue(any(x.severity == "error" for x in d))

    def test_string_stream_fail_closed(self):
        d, c = _diags(validate_vdm_stream, "not-valid")
        self.assertFalse(c["vdm_ok"])

    def test_float_element_fail_closed(self):
        d, c = _diags(validate_vdm_stream, [1.5, 2])
        self.assertFalse(c["vdm_ok"])


class TestPPPFailClosed(unittest.TestCase):
    def test_non_list_fail_closed(self):
        for bad in (123, None, {}, "xxx"):
            d, c = _diags(validate_ppp_3d, bad, screen_width=1080, screen_height=2424)
            self.assertFalse(c.get("ppp_ok", False), f"bad {bad!r} should fail")


class TestISPPEFailClosed(unittest.TestCase):
    def test_isp_negative_aa_no_shift_crash(self):
        for aa in (-2, -1):
            d, c = _diags(validate_isp_3d, {"isp": {"isp_aa": aa, "te_aa": 0}})
            self.assertFalse(c["isp_3d_ok"])
            self.assertTrue(any(x.code == "ISP_AA_INVALID" for x in d))

    def test_isp_none_and_bad_int(self):
        d, c = _diags(validate_isp_3d, {"isp": None})
        self.assertFalse(c["isp_3d_ok"])
        d, c = _diags(validate_isp_3d, {"isp": {"isp_aa": "notint"}})
        self.assertFalse(c["isp_3d_ok"])

    def test_pbe_bad_specs_no_crash(self):
        for bad in (None, 123, {"state_words": 123}, {"state_words": None}):
            d, c = _diags(validate_pbe_3d, bad)
            self.assertFalse(c.get("pbe_3d_ok", False))


class TestBundleFailClosed(unittest.TestCase):
    def test_missing_qwords(self):
        v = validate_3d_job_bundle({"geom": {"dce": {"missing": 1}}})
        self.assertFalse(v["pass"])
        self.assertIn("DCE_MISSING_QWORDS", [d["code"] for d in v["diagnostics"]])

    def test_malformed_isp_none(self):
        v = validate_3d_job_bundle({"frag": {"isp": None}})
        self.assertFalse(v["pass"])

    def test_shaders_string_fail_closed(self):
        v = validate_3d_job_bundle({"shaders": {"vs_words": "notalist"}})
        self.assertFalse(v["pass"])


class TestUSCDecodeFailClosed(unittest.TestCase):
    def test_bad_stream_types(self):
        for bad in (123, None, "abc", [None, 1], [1.5, 2], [[1], 2]):
            insts, errs = decode_stream(bad)  # type: ignore[arg-type]
            self.assertTrue(errs, f"bad {bad!r} should produce decode error")
            self.assertEqual(insts, [])

    def test_random_fuzz_no_crash(self):
        rnd = random.Random(0xDEADBEEF)
        for _ in range(500):
            n = rnd.randint(0, 8)
            words = [rnd.getrandbits(32) for _ in range(n)]
            if words:
                words[-1] |= 0x80000000
            insts, errs = decode_stream(words)
            # validators must not raise
            d: list[Diagnostic] = []
            validate_uvsw_sequence(words, d)
            d2: list[Diagnostic] = []
            validate_emitpix_sequence(words, d2)
            d3: list[Diagnostic] = []
            validate_smp(words, d3)

    def test_eoi_framing(self):
        # unterminated packet
        insts, errs = decode_stream([0x0000003A])
        self.assertTrue(errs)


if __name__ == "__main__":
    unittest.main()
