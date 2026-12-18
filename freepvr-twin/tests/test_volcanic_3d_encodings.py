# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Unit tests for silicon-verified Volcanic 3D encodings (DCE/PPP/PBE/ISP/FBCDC/TEXSTATE/USC)."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from freepvr_twin.fixtures import (  # noqa: E402
    build_bgnd_clear_mrt_shader,
    build_eot_mrt_shader,
    build_fs_atst_depth_savmsk_shader,
    build_fs_smp_shader,
    build_valid_freecs_bundle,
    build_vs_uvsw_pass_shader,
)
from freepvr_twin.freecs import (  # noqa: E402
    FBCDC_INDIRECT_BIT,
    REQUIRED_BUNDLE_SECTIONS,
    TEXSTATE_FMT_F10F11F11,
    TEXSTATE_LEGACY_F10F11F11,
    calc_volcanic_tiles_in_flight,
    fbcdc_calc_header_size,
    fbcdc_encode_vaddr,
    validate_bundle,
)
from freepvr_twin.freeusc_isa import (  # noqa: E402
    Bank,
    CC,
    CtrlOp,
    EmiOp,
    PSB_WR_MODE_DIRECT,
    PSB_WR_MODE_EMITPIX_FINAL,
    PSB_WR_MODE_EMITPIX_INTERMEDIATE,
    REG_NONE,
    Reg,
    SMP_SB_COEFFS,
    SMP_SB_NONE,
    SMP_SB_RAWDATA,
    TapDim,
    decode_stream,
    encode_ctrl,
    encode_emi,
    encode_psb_rd,
    encode_psb_wr,
    encode_smp,
    encode_tap,
    is_valid_psb_wr,
    validate_usc_3d_stream,
)
from freepvr_twin.freeusc_sim import VolcanicUSCState, simulate_words  # noqa: E402


class TestVolcanic3DUSCEncodings(unittest.TestCase):
    def test_golden_mesa_ctrl_wop_olchk_and_psb_wr_vectors(self) -> None:
        # Exact silicon-verified EOT / POUTWRITE words
        wop = encode_ctrl(CtrlOp.WOP)
        self.assertEqual(wop, [0x8000021C])
        olchk = encode_ctrl(CtrlOp.OLCHK, imm=1)
        self.assertEqual(olchk, [0x800101DC])
        end_fw1 = encode_ctrl(CtrlOp.END, fence_wait=1)
        self.assertEqual(end_fw1, [0x8000071C])

        # EOT PSB_WR wr_mode=3 src0=sh0 end_flag=1
        sh0 = Reg(Bank.SH, 0)
        eot_sh0 = encode_psb_wr(
            sh0,
            0,
            wr_mode=PSB_WR_MODE_EMITPIX_FINAL,
            end_flag=True,
            fmt_src0=2,
            fmt_src1=2,
            write_mask=1,
            cc=CC.ALWAYS,
            sf=1,
            fence_set=1,
            fence_wait=0,
        )
        self.assertEqual(eot_sh0, [0x000270AA, 0x09000030, 0x80001000])

        # EMITPIX.FREEP wr_mode=3 emit_tile_done=1 src0=sl0
        freep_sl0 = encode_psb_wr(
            Reg(Bank.SLOT, 0),
            0,
            wr_mode=PSB_WR_MODE_EMITPIX_FINAL,
            end_flag=False,
            emit_tile_done=True,
            fmt_src0=0,
            fmt_src1=0,
            write_mask=0,
            cc=CC.ALWAYS,
            sf=1,
            fence_set=1,
            fence_wait=0,
        )
        self.assertEqual(freep_sl0, [0x000050AA, 0x21000030, 0x8000000E])

        # Direct POUTWRITE wr_mode=1 src0=r0 end_flag=1 fset=1 fw=1 sf=1
        pout_r0 = encode_psb_wr(
            Reg(Bank.TEMP, 0),
            0,
            wr_mode=PSB_WR_MODE_DIRECT,
            end_flag=True,
            fmt_src0=2,
            fmt_src1=1,
            write_mask=2,
            cc=CC.ALWAYS,
            sf=1,
            fence_set=1,
            fence_wait=1,
        )
        self.assertEqual(pout_r0, [0x800076AA])

        insts, errs = decode_stream(wop + eot_sh0 + end_fw1)
        self.assertEqual(errs, [], errs)
        self.assertEqual([i.family for i in insts], ["CTRL", "PSB_WR", "CTRL"])
        self.assertEqual(insts[0].fields["op"], CtrlOp.WOP)
        self.assertIn("CTRL.WOP", insts[0].format_asm())
        self.assertEqual(insts[1].fields["src0"], sh0)
        self.assertTrue(insts[1].fields["end_flag"])

    def test_emi_smp_tap_psb_rd_roundtrips_and_negative_constraints(self) -> None:
        # EMI roundtrip + UVSW EXEC_MASK enforcement
        emi_w = encode_emi(
            EmiOp.UVSW_WRITE_EMIT_ENDTASK,
            src0=Reg(Bank.IMM, 3),
            src1=Reg(Bank.VI, 1),
            dst=REG_NONE,
            cc=CC.EXEC_MASK,
            sf=1,
            fence_set=1,
            fence_wait=1,
        )
        insts, errs = decode_stream(emi_w)
        self.assertEqual(errs, [], errs)
        self.assertEqual(insts[0].fields["op"], int(EmiOp.UVSW_WRITE_EMIT_ENDTASK))
        with self.assertRaises(ValueError):
            encode_emi(EmiOp.UVSW_WRITE_EMIT_ENDTASK, src0=Reg(Bank.IMM, 0), src1=Reg(Bank.VI, 0), cc=CC.ALWAYS)

        # SMP 1D/2D/3D/array/wrt/RAWDATA/COEFFS roundtrip
        for dmn, sb, arr, wrt in (
            (0, SMP_SB_RAWDATA, True, True),
            (1, SMP_SB_NONE, False, False),
            (2, SMP_SB_COEFFS, False, False),
        ):
            smp_w = encode_smp(
                Reg(Bank.SH, 8),
                Reg(Bank.SH, 12),
                Reg(Bank.VI, 2),
                Reg(Bank.TEMP, 4),
                dmn=dmn,
                sbmode=sb,
                array=arr,
                wrt=wrt,
                fcnorm=True,
                nncoords=wrt,
                img_off=(1, 0, 1, 0),
                smp_off=(0, 1, 1),
            )
            si, se = decode_stream(smp_w)
            self.assertEqual(se, [], se)
            f = si[0].fields
            self.assertEqual(f["dmn"], dmn)
            self.assertEqual(f["sbmode"], sb)
            self.assertEqual(f["array"], arr)
            self.assertEqual(f["wrt"], wrt)
            self.assertTrue(f["fcnorm"])
            self.assertEqual(f["img_off"], (1, 0, 1, 0))
            self.assertEqual(f["smp_off"], (0, 1, 1))

        with self.assertRaises(ValueError):
            encode_smp(Reg(Bank.SH, 0), Reg(Bank.SH, 4), Reg(Bank.VI, 0), Reg(Bank.TEMP, 0), dmn=3)
        with self.assertRaises(ValueError):
            encode_smp(Reg(Bank.SH, 0), Reg(Bank.SH, 4), Reg(Bank.VI, 0), Reg(Bank.TEMP, 0), sbmode=2)

        # TAP roundtrip across all valid dimensions
        for dim in (TapDim.DIM_2D, TapDim.DIM_2DA_OR_3D, TapDim.DIM_1D, TapDim.DIM_1DA):
            tap_w = encode_tap(
                Reg(Bank.TEMP, 6),
                Reg(Bank.SH, 4),
                Reg(Bank.IMM, 16),
                Reg(Bank.VI, 1),
                oob_pred_en=True,
                dim_flags=int(dim),
            )
            ti, te = decode_stream(tap_w)
            self.assertEqual(te, [], te)
            self.assertEqual(ti[0].family, "TAP")
            self.assertEqual(ti[0].fields["dim_flags"], int(dim))
            self.assertTrue(ti[0].fields["oob_pred_en"])
            self.assertEqual(ti[0].fields["dst"], Reg(Bank.TEMP, 6))
            self.assertEqual(ti[0].fields["img_off"], Reg(Bank.IMM, 16))

        # PSB_WR Silicon #37 & #55 constraints
        ok_slot, _ = is_valid_psb_wr(pout=0, wr_mode=PSB_WR_MODE_DIRECT, is_64bit=False, src0=Reg(Bank.SLOT, 0))
        self.assertFalse(ok_slot)
        ok_sc, _ = is_valid_psb_wr(pout=0, wr_mode=PSB_WR_MODE_DIRECT, is_64bit=False, src0=Reg(Bank.SC, 0))
        self.assertFalse(ok_sc)
        ok_odd64, _ = is_valid_psb_wr(pout=1, wr_mode=PSB_WR_MODE_DIRECT, is_64bit=True, src0=Reg(Bank.TEMP, 0))
        self.assertFalse(ok_odd64)

        # PSB_RD roundtrip & odd-64 rejection
        rd_w = encode_psb_rd(Reg(Bank.TEMP, 10), 4, is_64bit=True)
        ri, re = decode_stream(rd_w)
        self.assertEqual(re, [], re)
        self.assertEqual(ri[0].fields["pout"], 4)
        self.assertTrue(ri[0].fields["is_64bit"])
        self.assertEqual(ri[0].fields["dst"], Reg(Bank.TEMP, 10))
        with self.assertRaises(ValueError):
            encode_psb_rd(Reg(Bank.TEMP, 0), 3, is_64bit=True)

    def test_3d_stream_validation_and_simulation(self) -> None:
        shaders = [
            ("vs-uvsw", build_vs_uvsw_pass_shader()),
            ("fs-smp-2d", build_fs_smp_shader(dmn=1, sbmode=SMP_SB_NONE)),
            ("fs-smp-1d-raw-wrt-tap", build_fs_smp_shader(dmn=0, sbmode=SMP_SB_RAWDATA, wrt=True, use_tap=True)),
            ("fs-smp-3d-coeffs", build_fs_smp_shader(dmn=2, sbmode=SMP_SB_COEFFS)),
            ("fs-atst-savmsk", build_fs_atst_depth_savmsk_shader()),
            ("bgnd-mrt", build_bgnd_clear_mrt_shader([(0, 0x3F800000), (1, 0x00000000), (2, 0x3F000000)])),
            ("eot-mrt", build_eot_mrt_shader(rt_count=2)),
        ]
        for name, words in shaders:
            ok, errs = validate_usc_3d_stream(words)
            self.assertTrue(ok, f"{name} failed static 3D check: {errs}")
            st = VolcanicUSCState(num_lanes=8, vi_init={0: list(range(8)), 1: [1] * 8, 2: [2] * 8, 3: [3] * 8})
            res = simulate_words(words, st)
            self.assertTrue(res.passed, f"{name} sim failed: {res.fault_reason}")

        # Verify BGND MRT clear values landed in pout[0..2]
        bgnd_state = VolcanicUSCState(num_lanes=4)
        bgnd_res = simulate_words(build_bgnd_clear_mrt_shader([(0, 0x11223344), (1, 0xAABBCCDD)]), bgnd_state)
        self.assertTrue(bgnd_res.passed)
        self.assertEqual(bgnd_state.pout[0], [0x11223344] * 4)
        self.assertEqual(bgnd_state.pout[1], [0xAABBCCDD] * 4)

        # Verify EOT MRT emitted wr_mode=2 then wr_mode=3
        eot_state = VolcanicUSCState(num_lanes=4)
        eot_res = simulate_words(build_eot_mrt_shader(rt_count=2), eot_state)
        self.assertTrue(eot_res.passed)
        self.assertEqual([e["wr_mode"] for e in eot_state.eot_emits], [2, 3])
        self.assertFalse(eot_state.eot_emits[0]["end_flag"])
        self.assertTrue(eot_state.eot_emits[1]["end_flag"])

        # Negative sequencing: missing OLCHK before PSB_WR wr_mode=1
        bad_no_olchk = encode_psb_wr(Reg(Bank.TEMP, 0), 0, wr_mode=PSB_WR_MODE_DIRECT, end_flag=True) + encode_ctrl(CtrlOp.END)
        ok, errs = validate_usc_3d_stream(bad_no_olchk)
        self.assertFalse(ok)
        self.assertTrue(any("OLCHK" in e for e in errs))
        self.assertFalse(simulate_words(bad_no_olchk, VolcanicUSCState(num_lanes=4)).passed)

        # Negative sequencing: EMITPIX without WOP
        bad_no_wop = encode_psb_wr(Reg(Bank.SLOT, 0), 0, wr_mode=PSB_WR_MODE_EMITPIX_FINAL, end_flag=True) + encode_ctrl(CtrlOp.END)
        ok, errs = validate_usc_3d_stream(bad_no_wop)
        self.assertFalse(ok)
        self.assertTrue(any("WOP" in e for e in errs))

        # Negative sequencing: missing D0 drain between consecutive PSB_WRs
        bad_d0 = (
            encode_ctrl(CtrlOp.OLCHK, imm=1)
            + encode_psb_wr(Reg(Bank.TEMP, 0), 0, wr_mode=PSB_WR_MODE_DIRECT, sf=1, fence_set=1)
            + encode_psb_wr(Reg(Bank.TEMP, 0), 1, wr_mode=PSB_WR_MODE_DIRECT, end_flag=True, sf=1, fence_set=1)
            + encode_ctrl(CtrlOp.END)
        )
        ok, errs = validate_usc_3d_stream(bad_d0)
        self.assertFalse(ok)
        self.assertTrue(any("D0" in e for e in errs))


class TestVolcanic3DCSBAndFBCDC(unittest.TestCase):
    def setUp(self) -> None:
        self.base = build_valid_freecs_bundle()

    def test_dce_resident_desc_and_draw3_indirect_count(self) -> None:
        b = copy.deepcopy(self.base)
        b["dce"]["resident_desc"] = [
            (1 << 45) | (0x00100000 >> 3),
            (1 << 48) | ((0x00200000 >> 3) << 3),
        ]
        # Add an indirect-count draw (ind_cnt=1 -> 4 QWORDs with valid non-zero DRAW3)
        term = b["dce"]["qwords"].pop()
        draw0 = (0x06 << 56) | (4 << 19) | (1 << 1)
        draw1 = (1 << 55) | (0x8000400000 >> 3)
        draw2 = 0x8000400100 >> 2
        draw3_good = 0x8000400200 >> 2
        b["dce"]["qwords"].extend([draw0, draw1, draw2, draw3_good, term])
        v = validate_bundle(b, workload="dce-resident-indirect")
        self.assertTrue(v["pass"], v)

        b_bad = copy.deepcopy(b)
        b_bad["dce"]["resident_desc"][0] &= ~(1 << 45)
        b_bad["dce"]["qwords"][-2] = 0  # DRAW3 zero indirect_count_addr
        v_bad = validate_bundle(b_bad, workload="bad-dce-resident-draw3")
        self.assertFalse(v_bad["pass"])
        codes = {d["code"] for d in v_bad["diagnostics"]}
        self.assertIn("DCE_RESIDENT_DISABLE", codes)
        self.assertIn("DCE_DRAW_ZERO_INDIRECT_COUNT_ADDR", codes)

    def test_pstbl_opaque_silicon_layout_and_isp_tiles_in_flight(self) -> None:
        # Exact opaque Mesa PSTBL_ENTRY1 (prim_pack_en=1 bit 8, disable_tri_merge=0 bit 9)
        b = copy.deepcopy(self.base)
        b["ppp"]["pixel_shader_table"]["entries"][0][1] = 0x08400901 & ~(1 << 9)  # bit 8=1, bit 9=0, usc_unified=1
        v = validate_bundle(b, workload="opaque-pstbl")
        self.assertTrue(v["pass"], v)

        # CR_ISP_CTL[18:16] = 0 must fail
        b_zero_tif = copy.deepcopy(self.base)
        b_zero_tif["isp"]["isp_ctl"] = 0
        v_zero = validate_bundle(b_zero_tif, workload="zero-tif")
        self.assertFalse(v_zero["pass"])
        self.assertIn("ISP_TILES_IN_FLIGHT_ZERO", {d["code"] for d in v_zero["diagnostics"]})

        # CR_ISP_CTL[18:16] exceeding 4x MSAA / high-shared capacity must fail
        self.assertEqual(calc_volcanic_tiles_in_flight(128, pout_dwords=2, samples=1), 4)
        self.assertEqual(calc_volcanic_tiles_in_flight(64, pout_dwords=8, samples=1), 2)
        self.assertEqual(calc_volcanic_tiles_in_flight(64, pout_dwords=4, samples=4), 1)
        b_ovf_tif = copy.deepcopy(self.base)
        b_ovf_tif["isp"]["isp_ctl"] = 4 << 16  # isp_aa=2 (4x samples) -> cap is 2
        v_ovf = validate_bundle(b_ovf_tif, workload="ovf-tif")
        self.assertFalse(v_ovf["pass"])
        self.assertIn("ISP_TILES_IN_FLIGHT_OVERFLOW", {d["code"] for d in v_ovf["diagnostics"]})

    def test_pbe_gamma_reg_vs_sw1_linestride_and_mrt_targets(self) -> None:
        # 1. Catch PBESTATE_STATE_WORD1[29] 2x2 downscale hazard
        b_sw1 = copy.deepcopy(self.base)
        b_sw1["pbe"]["state_words"][1] |= 1 << 29
        v_sw1 = validate_bundle(b_sw1, workload="sw1-gamma-hazard")
        self.assertFalse(v_sw1["pass"])
        self.assertIn("PBE_SW1_GAMMA_DOWNSCALE_HAZARD", {d["code"] for d in v_sw1["diagnostics"]})

        # 2. Odd linear linestride (65 pixels -> linestride_m1=64) must pass; too-small must fail
        lin_rw = [
            (1 << 8) | (4 << 19) | (3 << 16) | (2 << 13) | (1 << 10) | (1 << 5),  # STRIDE (0), memlayout_en=1, gamma_reg=1
            (0 << 48) | (63 << 32) | (0 << 16) | 63,
            64 << 32,  # 65 px (odd!) >= 64 px maxclip_x+1
        ]
        lin_sw = [0x10000000, (0 << 23) | (1 << 22) | 0x8, 0]
        v_odd = validate_bundle(
            {"pbe": {"state_words": lin_sw, "reg_words": lin_rw}},
            workload="pbe-odd-stride",
            required_sections=("pbe",),
        )
        self.assertTrue(v_odd["pass"], v_odd)

        bad_lin_rw = list(lin_rw)
        bad_lin_rw[2] = 60 << 32  # 61 px < 64 px maxclip_x+1
        v_short = validate_bundle(
            {"pbe": {"state_words": lin_sw, "reg_words": bad_lin_rw}},
            workload="pbe-short-stride",
            required_sections=("pbe",),
        )
        self.assertFalse(v_short["pass"])
        self.assertIn("PBE_LINESTRIDE_TOO_SMALL", {d["code"] for d in v_short["diagnostics"]})

        # 3. MRT 2-RT & 4-RT (>4dw) validation (SW1[25:23]=source_pos, SW2[5:2]=mrt_index)
        rt0 = {"state_words": [0x10000000, (0 << 23) | (1 << 22) | 0x8, (0 << 2) | 2], "reg_words": lin_rw, "expected_mrt_index": 0, "expected_source_pos": 0}
        rt1 = {"state_words": [0x20000000, (2 << 23) | (1 << 22) | 0x8, (1 << 2) | 2], "reg_words": lin_rw, "expected_mrt_index": 1, "expected_source_pos": 2}
        v_mrt = validate_bundle({"pbe": {"targets": [rt0, rt1]}}, workload="pbe-mrt-ok", required_sections=("pbe",))
        self.assertTrue(v_mrt["pass"], v_mrt)

        # 4-RT >4dw MRTs require non-wrapping source_pos={0,2,4,6}, 8DW pixel_output_ctrl, and ISP_XTP_PIPE_ENABLE=2
        rt2 = {"state_words": [0x30000000, (4 << 23) | (1 << 22) | 0x8, (2 << 2) | 2], "reg_words": lin_rw, "expected_mrt_index": 2, "expected_source_pos": 4}
        rt3 = {"state_words": [0x40000000, (6 << 23) | (1 << 22) | 0x8, (3 << 2) | 2], "reg_words": lin_rw, "expected_mrt_index": 3, "expected_source_pos": 6}
        isp_8dw = copy.deepcopy(self.base["isp"])
        isp_8dw["isp_xtp_pipe_enable"] = 2
        isp_8dw["pout_dwords"] = 8
        isp_8dw["isp_ctl"] = 1 << 16
        v_mrt4 = validate_bundle(
            {
                "pbe": {"targets": [rt0, rt1, rt2, rt3], "pixel_output_ctrl": {"width": 2, "partition_mask": 0xF}},
                "isp": isp_8dw,
            },
            workload="pbe-mrt4-8dw-ok",
            required_sections=("pbe", "isp"),
        )
        self.assertTrue(v_mrt4["pass"], v_mrt4)

        rt1_dup = copy.deepcopy(rt1)
        rt1_dup["state_words"][1] = rt0["state_words"][1]
        rt1_dup["state_words"][2] = rt0["state_words"][2]
        del rt1_dup["expected_mrt_index"]
        del rt1_dup["expected_source_pos"]
        v_dup = validate_bundle({"pbe": {"targets": [rt0, rt1_dup]}}, workload="pbe-mrt-dup", required_sections=("pbe",))
        self.assertFalse(v_dup["pass"])
        codes = {d["code"] for d in v_dup["diagnostics"]}
        self.assertIn("PBE_DUPLICATE_MRT_INDEX", codes)
        self.assertIn("PBE_DUPLICATE_SOURCE_POS", codes)

    def test_fbcdc_v5_arch6_and_texstate_f10f11f11_and_word2_word3(self) -> None:
        # 1. FBCDC encoded vaddr bit 47 + 16B FBSC descriptor
        enc_va = fbcdc_encode_vaddr(slot_index=3, is_large=False)
        self.assertTrue(bool(enc_va & FBCDC_INDIRECT_BIT))
        self.assertEqual(fbcdc_calc_header_size(64 * 64 * 4), 256)

        data_addr = 0x8000200100
        desc = [
            (data_addr >> 8) & 0xFFFFFFFF,
            ((data_addr >> 40) & 0xFF) | (0x0C << 8) | (0x4 << 16) | (1 << 25) | (1 << 27),
            0,
            0,
        ]
        fbc_sw = [enc_va & 0xFFFFFFFF, (1 << 22) | ((enc_va >> 32) & 0x1FFF) | (((enc_va >> 47) & 1) << 13), 0]
        fbc_rw = [(1 << 8) | (1 << 3) | (1 << 22), (0 << 48) | (63 << 32) | (0 << 16) | 63, 0]
        v_fbc = validate_bundle(
            {"pbe": {"state_words": fbc_sw, "reg_words": fbc_rw, "expected_va": enc_va, "fbcdc_desc": desc}},
            workload="pbe-fbcdc-ok",
            required_sections=("pbe",),
        )
        self.assertTrue(v_fbc["pass"], v_fbc)

        # Missing bit 47 indirect address when fbc_mode != 0 must fail
        bad_fbc_sw = [0x10000000, (1 << 22) | 0x8, 0]
        v_bad_fbc = validate_bundle(
            {"pbe": {"state_words": bad_fbc_sw, "reg_words": fbc_rw}},
            workload="pbe-fbcdc-direct-fail",
            required_sections=("pbe",),
        )
        self.assertFalse(v_bad_fbc["pass"])
        self.assertIn("PBE_FBCDC_NOT_INDIRECT", {d["code"] for d in v_bad_fbc["diagnostics"]})

        # 2. TEXSTATE F10F11F11=61 vs legacy 58, plus IMAGE_WORD2/WORD3 & BUFFER_LOOKUP
        b_tex = copy.deepcopy(self.base)
        b_tex["texstate"]["image_words"][0] |= TEXSTATE_FMT_F10F11F11 << 15
        b_tex["texstate"]["image_words"][2] |= 5 << 10  # num_mip_levels=5
        b_tex["texstate"]["image_words"].append((1 << 48) | (0 << 49))  # IMAGE_WORD3 astc_flag=1, fbc=0
        b_tex["texstate"]["expected_texformat"] = TEXSTATE_FMT_F10F11F11
        b_tex["texstate"]["expected_num_mip_levels"] = 5
        v_tex = validate_bundle(b_tex, workload="tex-f10f11f11")
        self.assertTrue(v_tex["pass"], v_tex)
        self.assertLess(v_tex["eval_ms"], 5.0)

        b_bad_fmt = copy.deepcopy(self.base)
        b_bad_fmt["texstate"]["image_words"][0] |= TEXSTATE_LEGACY_F10F11F11 << 15
        v_bad_fmt = validate_bundle(b_bad_fmt, workload="tex-legacy-58")
        self.assertFalse(v_bad_fmt["pass"])
        self.assertIn("TEXSTATE_F10F11F11_WRONG_CODE", {d["code"] for d in v_bad_fmt["diagnostics"]})

        # BUFFER_LOOKUP textype=5
        b_buf = copy.deepcopy(self.base["texstate"])
        b_buf["image_words"] = [
            (0 << 42) | (255 << 27) | 5,  # textype=5 BUFFER_LOOKUP
            b_buf["image_words"][1],
            (255 << 31) | 0,  # buffer_width_m1=255, offset=0
        ]
        b_buf["expected_width"] = 256
        b_buf["expected_height"] = 1
        v_buf = validate_bundle({"texstate": b_buf}, workload="tex-buffer-lookup", required_sections=("texstate",))
        self.assertTrue(v_buf["pass"], v_buf)


if __name__ == "__main__":
    unittest.main()
