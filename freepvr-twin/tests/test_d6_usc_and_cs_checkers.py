# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""D6 executable checks in freeusc-sim and freecs-validate + randomized fence fuzzing."""

from __future__ import annotations

import copy
import random
import sys
import unittest
from pathlib import Path
from typing import List

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from freepvr_twin.arch_profile import audit_graphics_slot_rotation, audit_volcanic_stream  # noqa: E402
from freepvr_twin.fixtures import build_valid_freecs_bundle  # noqa: E402
from freepvr_twin.freecs import validate_bundle  # noqa: E402
from freepvr_twin.freeusc_isa import (  # noqa: E402
    Bank,
    CC,
    CondOp,
    CtrlOp,
    DmaOp,
    EmiOp,
    FopOp,
    IntOp,
    PSB_WR_MODE_DIRECT,
    PSB_WR_MODE_EMITPIX_FINAL,
    PSB_WR_MODE_EMITPIX_INTERMEDIATE,
    REG_NONE,
    REG_SC0,
    Reg,
    SMP_SB_NONE,
    TapDim,
    encode_ctrl,
    encode_cond,
    encode_dma,
    encode_emi,
    encode_fop,
    encode_int,
    encode_psb_wr,
    encode_smp,
    encode_tap,
    validate_usc_3d_stream,
    words_to_bytes,
)
from freepvr_twin.freeusc_sim import VolcanicUSCState, evaluate_compute_shader, simulate_words  # noqa: E402


class TestD6FreeUSCSimChecks(unittest.TestCase):
    def test_defaults_strict_poison_slot_regs(self) -> None:
        st = VolcanicUSCState(num_lanes=4)
        self.assertTrue(st.poison_uninit)
        self.assertEqual(st.temp[0][0], 0xA5A5A5A5)
        self.assertEqual(st.internal[0][0], 0xA5A5A5A5)
        self.assertEqual(st.slot[0], 0xA5A5A5A5)

        # Default enforce_slot_regs=True rejects sl4..sl15 in compute
        oob_words = (
            encode_ctrl(CtrlOp.LIMM, dst=4, imm=7, bcc=4)
            + encode_ctrl(CtrlOp.END)
        )
        res = simulate_words(oob_words, VolcanicUSCState(num_lanes=4))
        self.assertFalse(res.passed)
        self.assertEqual(res.diagnostics[0].code, "USC_SLOT_REG_OOB")

        # evaluate_compute_shader preserves strict_silicon/enforce_slot_regs/poison_uninit defaults
        ev = evaluate_compute_shader(oob_words, workload="d6-slot-oob", ssbo_va=0x8000000000, expected_u32=[0])
        self.assertFalse(ev["pass"])
        self.assertTrue((ev["fault_reason"] or "").startswith("USC_SLOT_REG_OOB"))

    def test_d6_a_self_wait_prohibitions(self) -> None:
        r0, r1, sh0, vi0 = Reg(Bank.TEMP, 0), Reg(Bank.TEMP, 1), Reg(Bank.SH, 0), Reg(Bank.VI, 0)

        # 1. DMA self-wait on D0 (sf=1) / D1 (sf=2) / W0 (sf=4) / W1 (sf=5)
        for sf, fw, expected_code in (
            (1, 1, "USC_DESCHED_FENCE_SELF_WAIT"),
            (2, 2, "USC_DESCHED_FENCE_SELF_WAIT"),
            (4, 1, "USC_WAIT_FENCE_SELF_WAIT"),
            (5, 2, "USC_WAIT_FENCE_SELF_WAIT"),
        ):
            bad_dma = encode_dma(DmaOp.LD, addr_base=sh0, dst=r0, burst_bytes=4, sf=sf, fence_set=0, fence_wait=fw) + encode_ctrl(CtrlOp.END)
            res = simulate_words(bad_dma, VolcanicUSCState(num_lanes=4))
            self.assertFalse(res.passed, (sf, fw))
            self.assertEqual(res.diagnostics[0].code, expected_code)
            ok, errs = validate_usc_3d_stream(bad_dma)
            self.assertFalse(ok)
            self.assertTrue(errs)

        # 2. SMP sf=1 (D0) with fence_set=1 (dfw self-wait) or fence_wait=1
        for fset, fw in ((1, 0), (0, 1)):
            bad_smp = (
                encode_smp(sh0, Reg(Bank.SH, 4), vi0, r0, sf=1, fence_set=fset, fence_wait=fw)
                + encode_ctrl(CtrlOp.NOP, fence_set=1)
                + encode_ctrl(CtrlOp.END)
            )
            res = simulate_words(bad_smp, VolcanicUSCState(num_lanes=4))
            self.assertFalse(res.passed)
            self.assertEqual(res.diagnostics[0].code, "USC_DESCHED_FENCE_SELF_WAIT")

        # 3. TAP sf=1 with fence_set=1 self-wait
        bad_tap = (
            encode_tap(r1, sh0, Reg(Bank.IMM, 0), vi0, dim_flags=int(TapDim.DIM_2D), sf=1, fence_set=1, fence_wait=0)
            + encode_ctrl(CtrlOp.END)
        )
        res_tap = simulate_words(bad_tap, VolcanicUSCState(num_lanes=4))
        self.assertFalse(res_tap.passed)
        self.assertEqual(res_tap.diagnostics[0].code, "USC_DESCHED_FENCE_SELF_WAIT")

        # 4. COND self-wait (sf=5 W1 + fw=2, sf=1 D0 + fw=1, sf=0 W0 + fw=1)
        for sf, fw, code in (
            (5, 2, "USC_WAIT_FENCE_SELF_WAIT"),
            (1, 1, "USC_DESCHED_FENCE_SELF_WAIT"),
            (0, 1, "USC_WAIT_FENCE_SELF_WAIT"),
        ):
            bad_cond = (
                encode_cond(CondOp.CNDST, sf=sf, fence_wait=fw, adj=1, min_words=2)
                + encode_cond(CondOp.CNDEND, adj=1)
                + encode_ctrl(CtrlOp.END)
            )
            res_c = simulate_words(bad_cond, VolcanicUSCState(num_lanes=4))
            self.assertFalse(res_c.passed)
            self.assertEqual(res_c.diagnostics[0].code, code)

        # 5. EMI UVSW_WRITE_EMIT_ENDTASK legally allows sf=1, fset=1, fw=1; UVSW_WRITE forbids it
        valid_uvsw = (
            encode_emi(EmiOp.UVSW_WRITE_EMIT_ENDTASK, src0=Reg(Bank.IMM, 0), src1=vi0, cc=CC.EXEC_MASK, sf=1, fence_set=1, fence_wait=1)
            + encode_ctrl(CtrlOp.END)
        )
        self.assertTrue(simulate_words(valid_uvsw, VolcanicUSCState(num_lanes=4), shader_stage="vertex").passed)
        bad_uvsw = (
            encode_emi(EmiOp.UVSW_WRITE, src0=Reg(Bank.IMM, 0), src1=vi0, cc=CC.EXEC_MASK, sf=1, fence_set=1, fence_wait=1)
            + encode_ctrl(CtrlOp.END)
        )
        res_u = simulate_words(bad_uvsw, VolcanicUSCState(num_lanes=4), shader_stage="vertex")
        self.assertFalse(res_u.passed)
        self.assertEqual(res_u.diagnostics[0].code, "USC_DESCHED_FENCE_SELF_WAIT")

        # 6. PSB_WR wr_mode=1 mov_d0_handoff legally allows sf=1, fset=1, fw=1, while wr_mode=2 forbids self-wait
        bad_eot_self = (
            encode_ctrl(CtrlOp.WOP)
            + encode_psb_wr(Reg(Bank.SLOT, 0), 0, wr_mode=PSB_WR_MODE_EMITPIX_INTERMEDIATE, sf=1, fence_set=1, fence_wait=1)
            + encode_ctrl(CtrlOp.WOP)
            + encode_psb_wr(Reg(Bank.SLOT, 0), 0, wr_mode=PSB_WR_MODE_EMITPIX_FINAL, end_flag=True, sf=1, fence_set=1, fence_wait=0)
            + encode_ctrl(CtrlOp.END)
        )
        res_psb = simulate_words(bad_eot_self, VolcanicUSCState(num_lanes=4), shader_stage="fragment")
        self.assertFalse(res_psb.passed)
        self.assertEqual(res_psb.diagnostics[0].code, "USC_DESCHED_FENCE_SELF_WAIT")

    def test_d6_b_d0_pending_before_isa_cond(self) -> None:
        r0, sh0, sh4, vi0 = Reg(Bank.TEMP, 0), Reg(Bank.SH, 0), Reg(Bank.SH, 4), Reg(Bank.VI, 0)
        smp_d0 = encode_smp(sh0, sh4, vi0, r0, dmn=1, sbmode=SMP_SB_NONE, sf=1, fence_set=0, fence_wait=0)
        cond_tail = (
            encode_cond(CondOp.CNDSM, cc=CC.ALWAYS, cc2=1, p0=0, adj=1)
            + encode_cond(CondOp.CNDEND, cc=CC.ALWAYS, adj=1)
            + encode_ctrl(CtrlOp.END)
        )
        # Missing CTRL.NOP (fence_set=1) before COND fails in sim, 3d validator, and arch audit
        bad = smp_d0 + cond_tail
        res_bad = simulate_words(bad, VolcanicUSCState(num_lanes=4), shader_stage="fragment")
        self.assertFalse(res_bad.passed)
        self.assertEqual(res_bad.diagnostics[0].code, "USC_D0_PENDING_BEFORE_COND")
        ok_3d, errs_3d = validate_usc_3d_stream(bad)
        self.assertFalse(ok_3d)
        self.assertTrue(any("ISA_COND" in e for e in errs_3d), errs_3d)
        audit_bad = audit_volcanic_stream(words_to_bytes(bad))
        self.assertFalse(audit_bad["pass"])
        self.assertEqual(audit_bad["diagnostics"][0]["code"], "USC_D0_PENDING_BEFORE_COND")

        # Waiting on W0 (fw=1) does NOT drain D0; only CTRL.NOP (fence_set=1) or DMA.IDF drains D0
        bad_wrong_drain = smp_d0 + encode_ctrl(CtrlOp.NOP, fence_wait=1) + cond_tail
        res_wd = simulate_words(bad_wrong_drain, VolcanicUSCState(num_lanes=4), shader_stage="fragment")
        self.assertFalse(res_wd.passed)
        self.assertEqual(res_wd.diagnostics[0].code, "USC_DESCHED_LIVE_WF_COLLISION")

        good = smp_d0 + encode_ctrl(CtrlOp.NOP, fence_set=1) + cond_tail
        res_good = simulate_words(good, VolcanicUSCState(num_lanes=4), shader_stage="fragment")
        self.assertTrue(res_good.passed, res_good.fault_reason)
        ok_g, errs_g = validate_usc_3d_stream(good)
        self.assertTrue(ok_g, errs_g)
        self.assertTrue(audit_volcanic_stream(words_to_bytes(good))["pass"])

    def test_d6_c_d_transitive_slot_ctrl_fence_and_graphics_slot_rotation(self) -> None:
        r0, r1, sl0, sl1, sc0 = Reg(Bank.TEMP, 0), Reg(Bank.TEMP, 1), Reg(Bank.SLOT, 0), Reg(Bank.SLOT, 1), REG_SC0
        # 1. Transitive W0 -> W1 forwarding on sl0 via intermediate ALU op that does not mention sl0
        setup_w1 = (
            encode_ctrl(CtrlOp.LIMM, dst=0, imm=0xBF000000, bcc=4)
            + encode_int(IntOp.IMOV, r0, sl0, fence_set=1)  # slot_ctrl_fence[0] = 1 (W0)
            + encode_fop(FopOp.FADD, r1, sc0, sc0, fence_wait=1, fence_set=2)  # forwards W0 -> W1: slot_ctrl_fence[0] = 2
        )
        # Buggy CTRL.LIMM sl0 (fw=0) clobbers sl0 while W1 dependency is live
        bad_clobber = setup_w1 + encode_ctrl(CtrlOp.LIMM, dst=0, imm=0x40800000, bcc=4) + encode_ctrl(CtrlOp.END, fence_wait=2)
        res_bad = simulate_words(bad_clobber, VolcanicUSCState(num_lanes=4), shader_stage="fragment")
        self.assertFalse(res_bad.passed)
        self.assertEqual(res_bad.diagnostics[0].code, "USC_SLOT_CTRL_FENCE_HAZARD")

        rot_bad = audit_graphics_slot_rotation(bad_clobber)
        self.assertFalse(rot_bad["pass"])
        self.assertEqual(rot_bad["fence_table_entries"], 16)
        self.assertEqual(rot_bad["diagnostics"][0]["code"], "USC_SLOT_CTRL_FENCE_HAZARD")

        # Fix A: wait on W1 explicitly on CTRL.LIMM
        good_wait = setup_w1 + encode_ctrl(CtrlOp.LIMM, dst=0, imm=0x40800000, bcc=4, fence_wait=2) + encode_ctrl(CtrlOp.END)
        self.assertTrue(simulate_words(good_wait, VolcanicUSCState(num_lanes=4), shader_stage="fragment").passed)
        self.assertTrue(audit_graphics_slot_rotation(good_wait)["pass"])

        # Fix B: rotate across sl0 -> sl1 -> sl2 -> sl3 and wait before reusing sl0
        rot_words = (
            encode_ctrl(CtrlOp.LIMM, dst=0, imm=1, bcc=4)
            + encode_int(IntOp.IMOV, r0, sl0, fence_set=1)
            + encode_ctrl(CtrlOp.LIMM, dst=1, imm=2, bcc=4)
            + encode_int(IntOp.IMOV, r0, Reg(Bank.SLOT, 1))
            + encode_ctrl(CtrlOp.LIMM, dst=2, imm=3, bcc=4)
            + encode_int(IntOp.IMOV, r0, Reg(Bank.SLOT, 2))
            + encode_ctrl(CtrlOp.LIMM, dst=3, imm=4, bcc=4)
            + encode_int(IntOp.IMOV, r0, Reg(Bank.SLOT, 3))
            + encode_ctrl(CtrlOp.LIMM, dst=0, imm=5, bcc=4, fence_wait=1)
            + encode_ctrl(CtrlOp.END)
        )
        res_rot = simulate_words(rot_words, VolcanicUSCState(num_lanes=4), shader_stage="fragment")
        self.assertTrue(res_rot.passed, res_rot.fault_reason)
        self.assertEqual(res_rot.state.slot_writes_seen, [0, 1, 2, 3, 0])
        rot_info = audit_graphics_slot_rotation(rot_words)
        self.assertTrue(rot_info["pass"])
        self.assertEqual(rot_info["fence_table_entries"], 16)
        self.assertEqual(rot_info["physical_slot_limit"], 4)

        # 2. CTRL.SAVL reserves sl3 -> physical slot limit narrows to sl0..sl2 while fence table stays 16 entries
        savl_oob = (
            encode_ctrl(CtrlOp.SAVL, dst=0, imm=0)
            + encode_ctrl(CtrlOp.LIMM, dst=3, imm=9, bcc=4)
            + encode_ctrl(CtrlOp.END)
        )
        res_savl = simulate_words(savl_oob, VolcanicUSCState(num_lanes=4), shader_stage="fragment")
        self.assertFalse(res_savl.passed)
        self.assertEqual(res_savl.diagnostics[0].code, "USC_SLOT_REG_OOB")
        savl_rot = audit_graphics_slot_rotation(savl_oob)
        self.assertFalse(savl_rot["pass"])
        self.assertTrue(savl_rot["savl_reserved_sl3"])
        self.assertEqual(savl_rot["physical_slot_limit"], 3)
        self.assertEqual(savl_rot["fence_table_entries"], 16)

    def test_randomized_control_flow_and_fence_sequences(self) -> None:
        """Seeded PRNG fuzzing of control-flow / fence / slot sequences against all D6 laws."""
        rng = random.Random(20261217)
        r0, r1, sh0, sh4, vi0, sc0 = (
            Reg(Bank.TEMP, 0),
            Reg(Bank.TEMP, 1),
            Reg(Bank.SH, 0),
            Reg(Bank.SH, 4),
            Reg(Bank.VI, 0),
            REG_SC0,
        )

        # 40 valid rotated / drained sequences + 80 hazard-injected mutations (self-wait, D0->COND, slot-fence, slot-OOB)
        for trial in range(40):
            words: List[int] = []
            slot_fences = [0] * 4
            live_wf = 0  # bitmask 1=W0, 2=W1
            cur_slot = trial % 4
            d0_live = False

            for step in range(rng.randint(3, 6)):
                kind = rng.choice(["smp_cond", "alu_slot_hop", "if_branch"])
                if kind == "smp_cond":
                    words += encode_smp(sh0, sh4, vi0, r0, sf=1, fence_set=0, fence_wait=0)
                    d0_live = True
                    if rng.random() < 0.7:
                        words += encode_int(IntOp.IADD, r1, r0, sc0)
                    words += encode_ctrl(CtrlOp.NOP, fence_set=1)
                    d0_live = False
                    words += encode_cond(CondOp.CNDSM, cc=CC.ALWAYS, cc2=0, adj=1)
                    words += encode_cond(CondOp.CNDEND, cc=CC.ALWAYS, adj=1)
                elif kind == "alu_slot_hop":
                    # Choose next physical slot; if fenced, drain first
                    cur_slot = (cur_slot + 1) % 4
                    drain_fw = slot_fences[cur_slot]
                    if drain_fw == 3:
                        words += encode_ctrl(CtrlOp.NOP, fence_wait=1)
                        words += encode_ctrl(CtrlOp.NOP, fence_wait=2)
                        live_wf = 0
                        for i in range(4):
                            slot_fences[i] = 0
                        drain_fw = 0
                    elif drain_fw:
                        for i in range(4):
                            slot_fences[i] &= ~drain_fw
                        live_wf &= ~drain_fw
                    words += encode_ctrl(CtrlOp.LIMM, dst=cur_slot, imm=step + 10, bcc=4, fence_wait=drain_fw)
                    wf_pick = 2 if (live_wf & 1) and not (live_wf & 2) else (1 if not (live_wf & 1) else 0)
                    words += encode_int(IntOp.IMOV, r0, Reg(Bank.SLOT, cur_slot), fence_set=wf_pick)
                    if wf_pick:
                        slot_fences[cur_slot] |= wf_pick
                        live_wf |= wf_pick
                else:
                    words += encode_cond(CondOp.CNDST, cc=CC.ALWAYS, cc2=0, adj=1)
                    words += encode_int(IntOp.IMOV, r1, sc0)
                    words += encode_cond(CondOp.CNDEND, cc=CC.ALWAYS, adj=1)

            if d0_live:
                words += encode_ctrl(CtrlOp.NOP, fence_set=1)
            # Drain any live wait-fences safely (never fw=3 on CTRL)
            if live_wf & 1:
                words += encode_ctrl(CtrlOp.NOP, fence_wait=1)
            if live_wf & 2:
                words += encode_ctrl(CtrlOp.NOP, fence_wait=2)
            words += encode_ctrl(CtrlOp.END)

            res_ok = simulate_words(words, VolcanicUSCState(num_lanes=4), shader_stage="fragment")
            self.assertTrue(res_ok.passed, f"fuzz trial {trial} unexpectedly failed: {res_ok.fault_reason}")

        # 80 deterministic seeded negative mutations across the 4 hazard classes
        for mut_idx in range(80):
            cls = mut_idx % 4
            if cls == 0:  # self-wait mutation
                mut = encode_smp(sh0, sh4, vi0, r0, sf=1, fence_set=1 if mut_idx % 2 == 0 else 0, fence_wait=0 if mut_idx % 2 == 0 else 1) + encode_ctrl(CtrlOp.END)
                expected_codes = {"USC_DESCHED_FENCE_SELF_WAIT"}
            elif cls == 1:  # D0 pending before COND
                mut = (
                    encode_smp(sh0, sh4, vi0, r0, sf=1, fence_set=0, fence_wait=0)
                    + encode_cond(CondOp.CNDSM, cc=CC.ALWAYS, cc2=0, adj=1)
                    + encode_cond(CondOp.CNDEND, cc=CC.ALWAYS, adj=1)
                    + encode_ctrl(CtrlOp.END)
                )
                expected_codes = {"USC_D0_PENDING_BEFORE_COND"}
            elif cls == 2:  # transitive slot_ctrl_fence clobber
                s_id = rng.randrange(0, 4)
                mut = (
                    encode_ctrl(CtrlOp.LIMM, dst=s_id, imm=mut_idx, bcc=4)
                    + encode_int(IntOp.IMOV, r0, Reg(Bank.SLOT, s_id), fence_set=1)
                    + encode_fop(FopOp.FADD, r1, sc0, sc0, fence_wait=1, fence_set=2)
                    + encode_ctrl(CtrlOp.LIMM, dst=s_id, imm=mut_idx + 1, bcc=4)
                    + encode_ctrl(CtrlOp.END, fence_wait=2)
                )
                expected_codes = {"USC_SLOT_CTRL_FENCE_HAZARD"}
            else:  # physical slot OOB (> sl3)
                bad_slot = rng.randint(4, 15)
                mut = encode_ctrl(CtrlOp.LIMM, dst=bad_slot, imm=mut_idx, bcc=4) + encode_ctrl(CtrlOp.END)
                expected_codes = {"USC_SLOT_REG_OOB"}

            res_bad = simulate_words(mut, VolcanicUSCState(num_lanes=4), shader_stage="fragment")
            self.assertFalse(res_bad.passed, f"fuzz mutation {mut_idx} (class {cls}) unexpectedly passed")
            self.assertIn(res_bad.diagnostics[0].code, expected_codes)


class TestD6FreeCSValidateChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.base = build_valid_freecs_bundle()

    def test_eot_wop_per_rt_and_fbcdc_and_spill_order(self) -> None:
        # Missing WOP on second RT writeout must fail
        bad_eot = (
            encode_ctrl(CtrlOp.WOP)
            + encode_psb_wr(Reg(Bank.SLOT, 0), 0, wr_mode=PSB_WR_MODE_EMITPIX_INTERMEDIATE, end_flag=False, emit_tile_done=True, sf=1, fence_set=1)
            + encode_ctrl(CtrlOp.NOP, fence_set=1)
            + encode_psb_wr(Reg(Bank.SLOT, 0), 0, wr_mode=PSB_WR_MODE_EMITPIX_FINAL, end_flag=True, sf=1, fence_set=1)
            + encode_ctrl(CtrlOp.END, fence_wait=1)
        )
        b_bad = copy.deepcopy(self.base)
        b_bad["eot_usc"] = {"words": bad_eot, "fbcdc_active": True}
        v_bad = validate_bundle(b_bad, workload="d6-bad-eot-wop")
        self.assertFalse(v_bad["pass"])
        self.assertIn("PBE_EOT_WOP_ORDER_INVALID", {d["code"] for d in v_bad["diagnostics"]})

        # Tile spill DMA.ST without IDF / NOP(fs=1) fails bgnd_usc check
        bad_spill = (
            encode_ctrl(CtrlOp.OLCHK, imm=1)
            + encode_dma(DmaOp.ST, addr_base=Reg(Bank.SH, 0), addr_off=Reg(Bank.TEMP, 0), data=Reg(Bank.TEMP, 1), burst_bytes=4)
            + encode_psb_wr(Reg(Bank.TEMP, 0), 0, wr_mode=PSB_WR_MODE_DIRECT, end_flag=True, sf=1, fence_set=1)
            + encode_ctrl(CtrlOp.END, fence_wait=1)
        )
        b_spill = copy.deepcopy(self.base)
        b_spill["bgnd_usc"] = {"words": bad_spill}
        v_spill = validate_bundle(b_spill, workload="d6-bad-spill")
        self.assertFalse(v_spill["pass"])
        self.assertIn("PBE_BGND_USC_INVALID", {d["code"] for d in v_spill["diagnostics"]})

    def test_zls_bgobjdepth_and_clear_attachments(self) -> None:
        b = copy.deepcopy(self.base)
        b["zls_v2"]["isp_zlsctl"] = 0
        b["zls_v2"]["isp_bgobjdepth"] = 0x3F800000  # F32Z 1.0f
        b["zls_v2"]["depth_clear_f32"] = 1.0
        b["clear_attachments"] = {
            "aspects": ["depth", "stencil"],
            "has_color0_draw": False,
            "tag_write_disable": True,
            "passtype": 1,
            "dwrite_disable": False,
            "stencil_test_enable": True,
            "stencil_dppass_op": "REPLACE",
            "swmask": 0xFF,
            "any_draw_writes_depth": True,
            "any_draw_writes_stencil": True,
        }
        v_ok = validate_bundle(b, workload="d6-zls-clear-ok")
        self.assertTrue(v_ok["pass"], v_ok)

        # D24S8 0x00ffffff when isp_zlsctl=0 (F32Z) must fail
        b_bad_z = copy.deepcopy(b)
        b_bad_z["zls_v2"]["isp_bgobjdepth"] = 0x00FFFFFF
        v_bad_z = validate_bundle(b_bad_z, workload="d6-bad-bgobjdepth")
        self.assertFalse(v_bad_z["pass"])
        self.assertIn("ZLS_BGOBJDEPTH_NOT_F32Z", {d["code"] for d in v_bad_z["diagnostics"]})

        # F32Z 0x3f800000 when zformat=1 (D24S8) must fail
        b_bad_d24 = copy.deepcopy(b)
        b_bad_d24["zls_v2"]["isp_zlsctl"] = 1 << 17
        b_bad_d24["zls_v2"]["isp_bgobjdepth"] = 0x3F800000
        v_bad_d24 = validate_bundle(b_bad_d24, workload="d6-bad-d24s8")
        self.assertFalse(v_bad_d24["pass"])
        self.assertIn("ZLS_BGOBJDEPTH_FORMAT_MISMATCH", {d["code"] for d in v_bad_d24["diagnostics"]})

        # Bad DS-only clear_attachments state
        b_bad_ca = copy.deepcopy(b)
        b_bad_ca["clear_attachments"]["tag_write_disable"] = False
        b_bad_ca["clear_attachments"]["passtype"] = 0
        b_bad_ca["clear_attachments"]["dwrite_disable"] = True
        b_bad_ca["clear_attachments"]["stencil_dppass_op"] = "KEEP"
        v_bad_ca = validate_bundle(b_bad_ca, workload="d6-bad-clear-ds")
        self.assertFalse(v_bad_ca["pass"])
        codes = {d["code"] for d in v_bad_ca["diagnostics"]}
        self.assertIn("ISP_CLEAR_DS_TAG_WRITE_ENABLED", codes)
        self.assertIn("ISP_CLEAR_DS_NOT_TRANSLUCENT", codes)
        self.assertIn("ISP_CLEAR_DEPTH_WRITE_DISABLED", codes)
        self.assertIn("ISP_CLEAR_STENCIL_STATE_INVALID", codes)

    def test_strict_shipping_pds_default_enabled(self) -> None:
        b = copy.deepcopy(self.base)
        b["pds"]["coeff_doutu_src0"] = (0x12340 >> 2) | (0 << 32)  # mode=0
        b["pds"]["main_usc_doutu_src0"] = (0x12400 >> 2) | (1 << 32)  # mode=1
        b["pds"]["end_inst"] = 0xF8001002
        v_ok = validate_bundle(b, workload="d6-shipping-pds-ok")
        self.assertTrue(v_ok["pass"], v_ok)
        self.assertTrue(v_ok["checks"]["strict_shipping_pds"])

        b_bad = copy.deepcopy(b)
        b_bad["pds"]["coeff_doutu_src0"] |= 1 << 32  # wrong mode=1 on coeff
        b_bad["pds"]["main_usc_doutu_src0"] &= ~(1 << 32)  # missing mode=1 barrier on main
        b_bad["pds"]["end_inst"] = 0xFC001002  # broken non-shipping end opcode
        v_bad = validate_bundle(b_bad, workload="d6-shipping-pds-bad")
        self.assertFalse(v_bad["pass"])
        codes = {d["code"] for d in v_bad["diagnostics"]}
        self.assertIn("PDS_COEFF_DOUTU_MODE_INVALID", codes)
        self.assertIn("PDS_MAIN_DOUTU_MODE_MISSING", codes)
        self.assertIn("PDS_SHIPPING_END_OPCODE_INVALID", codes)


if __name__ == "__main__":
    unittest.main()
