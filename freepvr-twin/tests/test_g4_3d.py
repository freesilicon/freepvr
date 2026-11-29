# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Comprehensive offline unit tests for G4.2 (VDM/PPP/ISP/PBE 3D) + G4.3 (UVSW/SMP/EMITPIX)."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from freepvr_twin.fixtures import (
    build_clear_color_fragment_words,
    build_single_triangle_fragment_words,
    build_single_triangle_vertex_words,
    build_textured_quad_fragment_words,
    build_valid_3d_job_bundle,
)
from freepvr_twin.freeusc_isa import (
    Bank,
    Reg,
    decode_stream,
    encode_emi,
    encode_emitpix,
    encode_smp,
)
from freepvr_twin.freeusc_sim import (
    VolcanicUSCState,
    evaluate_graphics_shader,
    simulate_words,
    validate_emitpix_sequence,
    validate_smp,
    validate_uvsw_sequence,
)
from freepvr_twin.g3d import (
    encode_vdm_index_list,
    encode_vdm_pds_state,
    encode_vdm_ppp_state,
    encode_vdm_stream_terminate,
    validate_3d_job_bundle,
    validate_isp_3d,
    validate_pbe_3d,
    validate_ppp_3d,
    validate_vdm_stream,
)
from freepvr_twin.reward import Diagnostic, validate_verdict_schema


def _diags_for(fn, *args, **kwargs):
    d: list[Diagnostic] = []
    c: dict = {}
    fn(*args, diags=d, checks=c, **kwargs)
    return d, c


class TestVDMValidators(unittest.TestCase):
    def test_valid_vdm_stream_passes(self):
        words = (
            encode_vdm_ppp_state(0x8000300000)
            + encode_vdm_pds_state(0x8000300010, 0x8000300100)
            + encode_vdm_index_list(topology=4, prim_count=3)
            + encode_vdm_stream_terminate()
        )
        d, c = _diags_for(validate_vdm_stream, words)
        self.assertTrue(c["vdm_ok"], d)
        self.assertTrue(c["vdm_terminated"])

    def test_missing_terminate_fails(self):
        words = encode_vdm_ppp_state(0x8000300000) + encode_vdm_index_list(topology=4, prim_count=3)
        d, c = _diags_for(validate_vdm_stream, words)
        self.assertFalse(c["vdm_ok"])
        self.assertIn("VDM_MISSING_TERMINATE", [x["code"] for x in [y.to_dict() for y in d]])

    def test_bad_alignment_fails(self):
        # PDS data addr must be 16B-aligned
        d, c = _diags_for(validate_vdm_stream, [(1 << 30), 0x1004, 0x2000, 0xC0000000])
        self.assertFalse(c["vdm_ok"])
        self.assertIn("VDM_PDS_UNALIGNED", [y.code for y in d])
        # PPP addr must be 4B-aligned
        d2, c2 = _diags_for(validate_vdm_stream, [0, 0x1001, 0xC0000000])
        self.assertFalse(c2["vdm_ok"])
        self.assertIn("VDM_PPP_UNALIGNED", [y.code for y in d2])

    def test_invalid_topology_fails(self):
        d, c = _diags_for(validate_vdm_stream, [(2 << 30) | 3, 3, 0x8000400000, 1, 0, 0xC0000000])
        self.assertFalse(c["vdm_ok"])
        self.assertIn("VDM_TOPOLOGY_INVALID", [y.code for y in d])

    def test_zero_prim_count_fails(self):
        # manually craft index list with prim_count=0 (encoder refuses it)
        d, c = _diags_for(validate_vdm_stream, [(2 << 30) | 4, 0, 0x8000400000, 1, 0, 0xC0000000])
        self.assertFalse(c["vdm_ok"])
        self.assertIn("VDM_INDEXLIST_ZERO_COUNT", [y.code for y in d])

    def test_truncated_stream_fails(self):
        d, c = _diags_for(validate_vdm_stream, [0x00000000])
        self.assertFalse(c["vdm_ok"])
        self.assertIn("VDM_PPP_TRUNCATED", [y.code for y in d])

    def test_empty_stream_fails(self):
        d, c = _diags_for(validate_vdm_stream, [])
        self.assertFalse(c["vdm_ok"])


class TestPPP3DValidators(unittest.TestCase):
    def _base_ppp(self):
        return [0x00FF0D87] + [0] * 22

    def test_valid_ppp_passes(self):
        d, c = _diags_for(validate_ppp_3d, self._base_ppp(), screen_width=1080, screen_height=2424)
        self.assertTrue(c["ppp_ok"], d)

    def test_word_count_mismatch_fails(self):
        d, c = _diags_for(validate_ppp_3d, self._base_ppp()[:10], screen_width=1080, screen_height=2424)
        self.assertFalse(c["ppp_ok"])
        self.assertIn("PPP_WORD_COUNT_MISMATCH", [y.code for y in d])

    def test_region_clip_inverted_fails(self):
        words = self._base_ppp()
        # region clip lives after ispctl(1)+fa(1)+fb(1)+pds_data(1)+fsr(1) => cursor 6,7
        words[6] = (100 << 16) | 10
        words[7] = (50 << 16) | 5
        d, c = _diags_for(validate_ppp_3d, words, screen_width=1080, screen_height=2424)
        self.assertFalse(c["ppp_ok"])
        self.assertIn("PPP_REGION_CLIP_INVERTED", [y.code for y in d])

    def test_rogue_pds_bit_fails(self):
        words = self._base_ppp()
        words[0] |= 1 << 6
        d, c = _diags_for(validate_ppp_3d, words, screen_width=1080, screen_height=2424)
        self.assertFalse(c["ppp_ok"])
        self.assertIn("PPP_ROGUE_INLINE_PDS_BIT", [y.code for y in d])


class TestISP3DValidators(unittest.TestCase):
    def test_valid_isp_passes(self):
        d, c = _diags_for(validate_isp_3d, {"isp": {"isp_xtp_pipe_enable": 2, "isp_aa": 2, "te_aa": 5}})
        self.assertTrue(c["isp_3d_ok"], d)

    def test_aa_te_aa_mismatch_fails(self):
        # ISP_AA=2 (4x) requires TE_AA=5; TE_AA=0 is 1x
        d, c = _diags_for(validate_isp_3d, {"isp": {"isp_aa": 2, "te_aa": 0}})
        self.assertFalse(c["isp_3d_ok"])
        self.assertIn("ISP_AA_TE_AA_MISMATCH", [y.code for y in d])

    def test_isp_aa_out_of_range_fails(self):
        d, c = _diags_for(validate_isp_3d, {"isp": {"isp_aa": 9}})
        self.assertFalse(c["isp_3d_ok"])
        self.assertIn("ISP_AA_INVALID", [y.code for y in d])

    def test_isp_ctl_zero_tiles_fails(self):
        d, c = _diags_for(validate_isp_3d, {"isp": {"isp_ctl": 0x7500}})
        self.assertFalse(c["isp_3d_ok"])
        self.assertIn("ISP_CTL_ZERO_TILES", [y.code for y in d])

    def test_valid_isp_ctl_passes(self):
        d, c = _diags_for(validate_isp_3d, {"isp": {"isp_ctl": (64 << 16) | 0x7500}})
        self.assertTrue(c["isp_3d_ok"], d)


class TestPBE3DValidators(unittest.TestCase):
    def _valid_pbe(self):
        va = 0x8000100005
        sw = [va & 0xFFFFFFFF, (1 << 29) | (2 << 23) | (1 << 22) | ((va >> 32) & 0x1FFF), (1 << 2)]
        rw = [
            (2048 << 39) | (12 << 29) | (11 << 24) | (1 << 22) | (1 << 8) | (1 << 3),
            (0 << 48) | (1079 << 32) | (0 << 16) | 2423,
            3 << 32,
        ]
        return {"state_words": sw, "reg_words": rw, "expected_va": va, "fb_width": 1080, "fb_height": 2424}

    def test_valid_pbe_passes(self):
        d, c = _diags_for(validate_pbe_3d, self._valid_pbe())
        self.assertTrue(c["pbe_3d_ok"], d)

    def test_zero_va_fails(self):
        pbe = self._valid_pbe()
        pbe["state_words"] = [0, pbe["state_words"][1] & ~0x3FFF, pbe["state_words"][2]]
        del pbe["expected_va"]
        d, c = _diags_for(validate_pbe_3d, pbe)
        self.assertIn("PBE_ZERO_VA", [y.code for y in d])

    def test_clip_inverted_fails(self):
        pbe = self._valid_pbe()
        pbe["reg_words"] = [pbe["reg_words"][0], (0 << 48) | (0 << 32) | (100 << 16) | 10, pbe["reg_words"][2]]
        d, c = _diags_for(validate_pbe_3d, pbe)
        self.assertFalse(c["pbe_3d_ok"])
        self.assertIn("PBE_CLIP_BOUNDS", [y.code for y in d])

    def test_tile_oob_fails(self):
        pbe = self._valid_pbe()
        pbe["fb_width"], pbe["fb_height"] = 320, 240
        d, c = _diags_for(validate_pbe_3d, pbe)
        self.assertFalse(c["pbe_3d_ok"])
        self.assertIn("PBE_TILE_OOB", [y.code for y in d])

    def test_rogue_shift2_fails(self):
        pbe = self._valid_pbe()
        va = pbe["expected_va"]
        pbe["state_words"] = [(va >> 2) & 0xFFFFFFFF, (pbe["state_words"][1] & ~0x3FFF) | (((va >> 2) >> 32) & 0x1FFF), pbe["state_words"][2]]
        d, c = _diags_for(validate_pbe_3d, pbe)
        self.assertFalse(c["pbe_3d_ok"])
        self.assertIn("PBE_ROGUE_SHIFT2_VA", [y.code for y in d])

    def test_reserved_format_fails(self):
        pbe = self._valid_pbe()
        pbe["state_words"][2] = 1  # reserved source_format
        d, c = _diags_for(validate_pbe_3d, pbe)
        self.assertFalse(c["pbe_3d_ok"])
        self.assertIn("PBE_FORMAT_INVALID", [y.code for y in d])


class Test3DJobBundle(unittest.TestCase):
    def test_valid_triangle_bundle_passes(self):
        v = validate_3d_job_bundle(build_valid_3d_job_bundle(), workload="unit-valid-3d")
        self.assertTrue(v["pass"], v)
        self.assertEqual(validate_verdict_schema(v), [])
        self.assertTrue(v["checks"]["vdm_ok"])
        self.assertTrue(v["checks"]["ppp_ok"])
        self.assertTrue(v["checks"]["pbe_3d_ok"])

    def test_bundle_missing_terminate_fails(self):
        b = copy.deepcopy(build_valid_3d_job_bundle())
        b["geom"]["vdm"] = b["geom"]["vdm"][:4]  # only PPP state, no terminate
        v = validate_3d_job_bundle(b, workload="neg-bundle-vdm")
        self.assertFalse(v["pass"])
        self.assertIn("VDM_MISSING_TERMINATE", [d["code"] for d in v["diagnostics"]])

    def test_bundle_bad_pbe_clip_fails(self):
        b = copy.deepcopy(build_valid_3d_job_bundle())
        b["frag"]["pbe"]["fb_width"] = 100
        v = validate_3d_job_bundle(b, workload="neg-bundle-pbe")
        self.assertFalse(v["pass"])
        self.assertIn("PBE_TILE_OOB", [d["code"] for d in v["diagnostics"]])


class TestG4GraphicsISA(unittest.TestCase):
    def test_emi_roundtrip(self):
        r = lambda i: Reg(Bank.TEMP, i)
        imm = lambda v: Reg(Bank.IMM, v)
        for op, s0, s1 in [(14, imm(5), r(3)), (20, imm(9), r(7)), (16, Reg(Bank.NONE, 0), Reg(Bank.NONE, 0))]:
            words = encode_emi(op, s0, s1)
            insts, errs = decode_stream(words)
            self.assertEqual(errs, [], f"op {op}: {errs}")
            self.assertEqual(insts[0].family, "EMI")
            self.assertEqual(insts[0].fields["op"], op)
            self.assertEqual(insts[0].fields["src0"], s0)
            self.assertEqual(insts[0].fields["src1"], s1)

    def test_smp_roundtrip(self):
        r = lambda i: Reg(Bank.TEMP, i)
        words = encode_smp(r(1), r(0), img_base=Reg(Bank.SH, 0), smp_base=Reg(Bank.SH, 2), dmn=2, lodm=3)
        insts, errs = decode_stream(words)
        self.assertEqual(errs, [])
        self.assertEqual(insts[0].family, "SMP")
        self.assertEqual(insts[0].fields["dmn"], 2)
        self.assertEqual(insts[0].fields["lodm"], 3)
        self.assertEqual(insts[0].fields["dst"], r(1))
        self.assertEqual(insts[0].fields["coord"], r(0))

    def test_emitpix_roundtrip(self):
        r = lambda i: Reg(Bank.TEMP, i)
        words = encode_emitpix(3, r(2), end_flag=True)
        insts, errs = decode_stream(words)
        self.assertEqual(errs, [])
        self.assertEqual(insts[0].family, "PSB_WR")
        self.assertEqual(insts[0].fields["pout"], 3)
        self.assertEqual(insts[0].fields["src0"], r(2))
        self.assertTrue(insts[0].fields["end_flag"])

    def test_uvsw_valid_sequence_simulates(self):
        v = evaluate_graphics_shader(build_single_triangle_vertex_words(), workload="unit-tri-vs", state=VolcanicUSCState(num_lanes=4))
        self.assertTrue(v["pass"], v)

    def test_uvsw_missing_endtask_fails(self):
        from freepvr_twin.freeusc_isa import encode_ctrl, CtrlOp

        words = encode_emi(14, Reg(Bank.IMM, 0), Reg(Bank.TEMP, 0)) + encode_ctrl(CtrlOp.END)
        ok, d = validate_uvsw_sequence(words)
        self.assertFalse(ok)
        self.assertIn("UVSW_MISSING_ENDTASK", [x.code for x in d])

    def test_uvsw_write_after_endtask_fails(self):
        from freepvr_twin.freeusc_isa import encode_ctrl, CtrlOp

        words = (
            encode_emi(20, Reg(Bank.IMM, 0), Reg(Bank.TEMP, 0))
            + encode_emi(14, Reg(Bank.IMM, 1), Reg(Bank.TEMP, 0))
            + encode_ctrl(CtrlOp.END)
        )
        ok, d = validate_uvsw_sequence(words)
        self.assertFalse(ok)
        self.assertIn("UVSW_WRITE_AFTER_ENDTASK", [x.code for x in d])

    def test_smp_needs_descriptors(self):
        # NONE image/sampler base is illegal in the SMP operand slot and must fail at encode time.
        with self.assertRaises(ValueError):
            encode_smp(Reg(Bank.TEMP, 1), Reg(Bank.TEMP, 0))

    def test_smp_valid_passes(self):
        ok, d = validate_smp(build_textured_quad_fragment_words())
        self.assertTrue(ok, d)

    def test_emitpix_missing_end_flag_fails(self):
        from freepvr_twin.freeusc_isa import encode_ctrl, CtrlOp

        words = encode_emitpix(0, Reg(Bank.TEMP, 0), end_flag=False) + encode_ctrl(CtrlOp.END)
        ok, d = validate_emitpix_sequence(words)
        self.assertFalse(ok)
        self.assertIn("EMITPIX_MISSING_END_FLAG", [x.code for x in d])

    def test_emitpix_multiple_end_flags_fails(self):
        from freepvr_twin.freeusc_isa import encode_ctrl, CtrlOp

        words = (
            encode_emitpix(0, Reg(Bank.TEMP, 0), end_flag=True)
            + encode_emitpix(0, Reg(Bank.TEMP, 1), end_flag=True)
            + encode_ctrl(CtrlOp.END)
        )
        ok, d = validate_emitpix_sequence(words)
        self.assertFalse(ok)
        self.assertIn("EMITPIX_MULTIPLE_END_FLAGS", [x.code for x in d])

    def test_clear_color_smoke(self):
        v = evaluate_graphics_shader(build_clear_color_fragment_words(0xFF3366CC), workload="unit-clear", expected_pixel={0: 0xFF3366CC})
        self.assertTrue(v["pass"], v)
        self.assertEqual(validate_verdict_schema(v), [])

    def test_single_colored_triangle_smoke(self):
        vs = evaluate_graphics_shader(build_single_triangle_vertex_words(), workload="unit-tri-vs2", state=VolcanicUSCState(num_lanes=4))
        fs = evaluate_graphics_shader(build_single_triangle_fragment_words(0xFF00FF00), workload="unit-tri-fs", expected_pixel={0: 0xFF00FF00})
        self.assertTrue(vs["pass"], vs)
        self.assertTrue(fs["pass"], fs)

    def test_textured_quad_smoke(self):
        st = VolcanicUSCState(num_lanes=4)
        st.texture_pixels = {i: 0xAABB0000 | i for i in range(4)}
        v = evaluate_graphics_shader(build_textured_quad_fragment_words(), workload="unit-texquad", state=st)
        self.assertTrue(v["pass"], v)
        self.assertEqual(v["checks"]["smp_calls"], 1)

    def test_smp_invalid_reg_fails_decode(self):
        # dest NONE is illegal in the SMP dst slot and must fail at encode time.
        with self.assertRaises(ValueError):
            encode_smp(Reg(Bank.NONE, 0), Reg(Bank.TEMP, 0), img_base=Reg(Bank.SH, 0), smp_base=Reg(Bank.SH, 2))


if __name__ == "__main__":
    unittest.main()
