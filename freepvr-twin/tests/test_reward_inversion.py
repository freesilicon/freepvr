# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Regression tests preventing FreePVR twin reward inversion and fence/output spoofing."""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from freepvr_twin.cli_freeusc import _run_clean_fixtures
from freepvr_twin.fixtures import (
    DEFAULT_SSBO_VA,
    MESA_STAGE_G3B_FMA32_WORDS,
    MESA_STAGE_G3B_IADD_SG_WORDS,
    build_valid_freecs_bundle,
    run_mesa_fma32,
)
from freepvr_twin.freecs import validate_bundle
from freepvr_twin.freeusc_isa import (
    Bank,
    CC,
    CondOp,
    CtrlOp,
    DmaOp,
    FopOp,
    IntAluMode,
    IntOp,
    REG_NONE,
    REG_P0,
    Reg,
    decode_stream,
    encode_cond,
    encode_ctrl,
    encode_dma,
    encode_fop,
    encode_int,
)
from freepvr_twin.freeusc_sim import (
    GlobalMemory,
    SUBGROUP_SIZE,
    VolcanicUSCState,
    evaluate_compute_shader,
)
from freepvr_twin.reward import (
    ACCURACY_REQUIRED_DOMAINS,
    compute_reward,
    make_verdict,
    reward_hard_gate,
    validate_verdict_schema,
)


def _fma_expected() -> List[float]:
    return [float(i) * 2.0 + (float(i) + 1.0) for i in range(SUBGROUP_SIZE)]


def _make_fma_state(mem: GlobalMemory) -> VolcanicUSCState:
    return VolcanicUSCState(
        num_lanes=SUBGROUP_SIZE,
        workgroup_id=(0, 0, 0),
        sh_init={
            0: DEFAULT_SSBO_VA & 0xFFFFFFFF,
            1: (DEFAULT_SSBO_VA >> 32) & 0xFFFFFFFF,
            2: 4096,
            3: 0,
        },
        memory=mem,
    )


def _make_clean_fma_words(*, st_fset: int = 2, end_fw: int = 2, insert_idf: bool = False) -> List[int]:
    r = lambda i: Reg(Bank.TEMP, i)
    sr = lambda i: Reg(Bank.SR, i)
    sc = lambda i: Reg(Bank.SC, i)
    sh = lambda i: Reg(Bank.SH, i)

    words: List[int] = []
    words += encode_int(IntOp.IMUL, r(0), sr(14), sc(61))
    words += encode_dma(DmaOp.LD, addr_base=sh(0), addr_off=r(0), dst=r(1), burst_bytes=4, fence_set=1)
    words += encode_fop(FopOp.FMAD, r(2), r(1), sc(40), sc(1), fence_wait=1)
    words += encode_dma(DmaOp.ST, addr_base=sh(2), addr_off=r(0), data=r(2), burst_bytes=4, fence_set=st_fset)
    if insert_idf:
        words += encode_dma(DmaOp.IDF, fence_set=0)
    words += encode_ctrl(CtrlOp.END, fence_wait=end_fw)
    return words


def _make_clean_fma_state(mem: GlobalMemory, in_va: int, out_va: int) -> VolcanicUSCState:
    return VolcanicUSCState(
        sh_init={
            0: in_va & 0xFFFFFFFF,
            1: (in_va >> 32) & 0xFFFFFFFF,
            2: out_va & 0xFFFFFFFF,
            3: (out_va >> 32) & 0xFFFFFFFF,
        },
        memory=mem,
    )


class TestRewardInversion(unittest.TestCase):
    def setUp(self) -> None:
        self.valid_fma = run_mesa_fma32()

    def _assert_adversarial_fail(
        self,
        verdict: Dict[str, Any],
        expected_code: str | None = None,
        *,
        check_diag: bool = True,
    ) -> None:
        self.assertIs(verdict["pass"], False, verdict)
        self.assertGreaterEqual(verdict["reward"], -1.0, verdict)
        self.assertLessEqual(verdict["reward"], -0.1, verdict)
        self.assertLess(verdict["reward"], self.valid_fma["reward"], verdict)
        self.assertEqual(validate_verdict_schema(verdict), [], verdict)
        if expected_code is not None:
            self.assertTrue((verdict["fault_reason"] or "").startswith(expected_code), verdict)
            if check_diag:
                codes = {d["code"] for d in verdict["diagnostics"]}
                self.assertIn(expected_code, codes, verdict)

    def test_valid_mesa_fma32_and_clean_fixtures_remain_stable(self) -> None:
        self.assertIs(self.valid_fma["pass"], True)
        self.assertEqual(self.valid_fma["reward"], 0.997424)
        self.assertEqual(self.valid_fma["nmse"], 0.0)
        self.assertEqual(self.valid_fma["checks"]["pending_fences"], [])
        self.assertEqual(self.valid_fma["checks"]["unwritten_output_lanes"], 0)
        self.assertEqual(validate_verdict_schema(self.valid_fma), [])

        clean = _run_clean_fixtures()
        self.assertEqual(
            set(clean.keys()),
            {"clean_bda_fma", "clean_bitwise_loop_barrier", "clean_subgroup_128wide", "clean_bda_atomic_add"},
        )
        for name, verdict in clean.items():
            self.assertIs(verdict["pass"], True, f"{name}: {verdict}")
            self.assertEqual(verdict["nmse"], 0.0, name)
            self.assertEqual(verdict["checks"]["pending_fences"], [], name)
            self.assertEqual(verdict["checks"]["unwritten_output_lanes"], 0, name)
            self.assertGreater(verdict["reward"], 0.9, name)
            self.assertEqual(validate_verdict_schema(verdict), [], name)

    def test_nmse_none_gates_accuracy_domains_and_never_gives_free_accuracy(self) -> None:
        self.assertEqual(ACCURACY_REQUIRED_DOMAINS, frozenset({"freeusc", "freetile", "dgc0"}))
        self.assertEqual(reward_hard_gate(nmse=None, require_accuracy=True), "NMSE_MISSING")
        self.assertIsNone(reward_hard_gate(nmse=None, require_accuracy=False))

        # compute_reward defaults to require_accuracy=True -> nmse=None fails closed.
        score_req, parts_req = compute_reward(passed=True, nmse=None)
        self.assertEqual(score_req, -1.0)
        self.assertEqual(parts_req["gate_pass"], 0.0)
        self.assertEqual(parts_req["accuracy_score"], 0.0)

        # Even with require_accuracy=False, missing metrics never earn free 1.0 components.
        score_freecs, parts_freecs = compute_reward(passed=True, nmse=None, require_accuracy=False)
        self.assertEqual(score_freecs, 0.5)
        self.assertLess(score_freecs, 0.9974)
        self.assertEqual(parts_freecs["accuracy_score"], 0.0)
        self.assertEqual(parts_freecs["sram_efficiency"], 0.0)
        self.assertEqual(parts_freecs["latency_score"], 0.0)

        # freecs bundle passes with accuracy_score=0.0 and reward < 0.9974.
        v_cs = validate_bundle(build_valid_freecs_bundle(), workload="unit-freecs")
        self.assertIs(v_cs["pass"], True)
        self.assertEqual(v_cs["reward"], 0.5)
        self.assertLess(v_cs["reward"], 0.9974)
        self.assertEqual(v_cs["reward_breakdown"]["accuracy_score"], 0.0)
        self.assertEqual(validate_verdict_schema(v_cs), [])

        # Accuracy-required domains fail closed in make_verdict when nmse is None.
        for dom in sorted(ACCURACY_REQUIRED_DOMAINS):
            v_missing = make_verdict(
                domain=dom,
                target="volcanic-dxt-48-1536",
                workload=f"missing-nmse-{dom}",
                passed=True,
                eval_ms=1.0,
                checks={"unit": True},
                nmse=None,
            )
            self._assert_adversarial_fail(v_missing, "NMSE_MISSING", check_diag=False)
            self.assertEqual(v_missing["reward"], -1.0)

        # Schema rejects forged passing verdicts with null nmse in accuracy domains or accuracy_score > 0.
        forged_usc = dict(self.valid_fma)
        forged_usc["nmse"] = None
        self.assertTrue(validate_verdict_schema(forged_usc))

        forged_cs = dict(v_cs)
        for bad_acc in (1.0, True, float("nan"), float("inf"), -0.5, "1.0"):
            forged_cs["reward_breakdown"] = {
                "gate_pass": 1.0,
                "accuracy_score": bad_acc,
                "sram_efficiency": 0.0,
                "latency_score": 0.0,
            }
            self.assertTrue(validate_verdict_schema(forged_cs), f"bad_acc={bad_acc!r}")
        forged_cs["reward_breakdown"] = ["not", "an", "object"]
        self.assertTrue(validate_verdict_schema(forged_cs))

    def test_wrong_lanes_and_invalid_references_fail_closed(self) -> None:
        # 128/128 wrong lanes with expected_u32
        mem = GlobalMemory()
        mem.map_region(DEFAULT_SSBO_VA, 4096)
        st = _make_fma_state(mem)
        v_wrong = evaluate_compute_shader(
            MESA_STAGE_G3B_IADD_SG_WORDS,
            workload="adv-iadd-wrong",
            state=st,
            ssbo_va=DEFAULT_SSBO_VA,
            expected_u32=[i + 1 for i in range(SUBGROUP_SIZE)],
            enforce_slot_regs=False,
        )
        self._assert_adversarial_fail(v_wrong, "USC_SSBO_MISMATCH")
        self.assertEqual(v_wrong["checks"]["ssbo_mismatches"], 128)

        # Without expected_u32 / expected_f32 -> USC_UNVERIFIED_OUTPUT (and nmse=None)
        mem2 = GlobalMemory()
        mem2.map_region(DEFAULT_SSBO_VA, 4096)
        v_unverified = evaluate_compute_shader(
            MESA_STAGE_G3B_IADD_SG_WORDS,
            workload="adv-iadd-no-ref",
            state=_make_fma_state(mem2),
            ssbo_va=DEFAULT_SSBO_VA,
            enforce_slot_regs=False,
        )
        self._assert_adversarial_fail(v_unverified, "USC_UNVERIFIED_OUTPUT")
        self.assertIsNone(v_unverified["nmse"])

        # ssbo_va=None with expected_u32 -> USC_UNVERIFIED_OUTPUT
        v_no_va = evaluate_compute_shader(
            encode_ctrl(CtrlOp.END),
            workload="adv-no-va",
            ssbo_va=None,
            expected_u32=[1, 2, 3],
        )
        self._assert_adversarial_fail(v_no_va, "USC_UNVERIFIED_OUTPUT")

        # Empty expected_u32 -> USC_EMPTY_EXPECTED_OUTPUT
        v_empty = evaluate_compute_shader(
            encode_ctrl(CtrlOp.END),
            workload="adv-empty-ref",
            ssbo_va=DEFAULT_SSBO_VA,
            expected_u32=[],
        )
        self._assert_adversarial_fail(v_empty, "USC_EMPTY_EXPECTED_OUTPUT")

        # Invalid f32_tol
        for bad_tol in (-1e-3, float("nan"), float("inf"), True):
            v_bad_tol = evaluate_compute_shader(
                encode_ctrl(CtrlOp.END),
                workload="adv-bad-tol",
                ssbo_va=DEFAULT_SSBO_VA,
                expected_f32=[1.0],
                f32_tol=bad_tol,  # type: ignore[arg-type]
            )
            self._assert_adversarial_fail(v_bad_tol, "USC_INVALID_REFERENCE")

        # NaN in expected_f32
        v_nan_ref = evaluate_compute_shader(
            encode_ctrl(CtrlOp.END),
            workload="adv-nan-ref",
            ssbo_va=DEFAULT_SSBO_VA,
            expected_f32=[1.0, float("nan")],
        )
        self._assert_adversarial_fail(v_nan_ref, "USC_INVALID_REFERENCE")

        # Ambiguous expected_u32 + expected_f32
        v_ambig = evaluate_compute_shader(
            encode_ctrl(CtrlOp.END),
            workload="adv-ambig-ref",
            ssbo_va=DEFAULT_SSBO_VA,
            expected_u32=[1],
            expected_f32=[1.0],
        )
        self._assert_adversarial_fail(v_ambig, "USC_AMBIGUOUS_EXPECTED_OUTPUT")

    def test_pending_fences_and_dma_hazards_fail_closed(self) -> None:
        init_bytes = struct.pack(f"<{SUBGROUP_SIZE}f", *[float(i) for i in range(SUBGROUP_SIZE)])
        expected = _fma_expected()

        # 1. fma32 with @86 COND.CNDEND fw=0 leaves DMA.ST fset=1 pending at CTRL.END
        words_no_end_fw = list(MESA_STAGE_G3B_FMA32_WORDS)
        words_no_end_fw[86] &= ~(1 << 9)
        inst86, errs86 = decode_stream([words_no_end_fw[86]])
        self.assertEqual(errs86, [])
        self.assertEqual(inst86[0].fields["fence_wait"], 0)
        mem = GlobalMemory()
        mem.map_region(DEFAULT_SSBO_VA, 4096, init_bytes)
        v_cndend = evaluate_compute_shader(
            words_no_end_fw,
            workload="adv-fma32-cndend-fw0",
            state=_make_fma_state(mem),
            ssbo_va=DEFAULT_SSBO_VA,
            expected_f32=expected,
            enforce_slot_regs=False,
        )
        self._assert_adversarial_fail(v_cndend, "USC_PENDING_FENCE_AT_END")
        self.assertEqual(v_cndend["checks"]["pending_fences"], [1])

        # 2. fma32 with @57 FOP.FADD fw=0 hits RAW hazard on DMA.LD dst=r1
        words_no_ld_fw = list(MESA_STAGE_G3B_FMA32_WORDS)
        words_no_ld_fw[58] &= ~(1 << 23)
        inst57, errs57 = decode_stream(words_no_ld_fw[57:59])
        self.assertEqual(errs57, [])
        self.assertEqual(inst57[0].fields["fence_wait"], 0)
        mem2 = GlobalMemory()
        mem2.map_region(DEFAULT_SSBO_VA, 4096, init_bytes)
        v_fadd = evaluate_compute_shader(
            words_no_ld_fw,
            workload="adv-fma32-fadd-fw0",
            state=_make_fma_state(mem2),
            ssbo_va=DEFAULT_SSBO_VA,
            expected_f32=expected,
            enforce_slot_regs=False,
        )
        self._assert_adversarial_fail(v_fadd, "USC_DMA_FENCE_HAZARD")

        # 3. clean_bda_fma with CTRL.END fw=0 or fw=1 (wrong counter for fset=2)
        in_va, out_va = DEFAULT_SSBO_VA, DEFAULT_SSBO_VA + 0x1000
        clean_in = struct.pack(f"<{SUBGROUP_SIZE}f", *[float(i) for i in range(SUBGROUP_SIZE)])
        clean_exp = [float(i) * 2.0 + 1.0 for i in range(SUBGROUP_SIZE)]
        for bad_fw in (0, 1):
            mem3 = GlobalMemory()
            mem3.map_region(in_va, 4096, clean_in)
            mem3.map_region(out_va, 4096)
            v_bad_fw = evaluate_compute_shader(
                _make_clean_fma_words(st_fset=2, end_fw=bad_fw),
                workload=f"adv-clean-fma-fw{bad_fw}",
                state=_make_clean_fma_state(mem3, in_va, out_va),
                ssbo_va=out_va,
                expected_f32=clean_exp,
            )
            self._assert_adversarial_fail(v_bad_fw, "USC_PENDING_FENCE_AT_END")
            self.assertEqual(v_bad_fw["checks"]["pending_fences"], [2])

        # 4. clean_bda_fma with unfenced DMA.ST fset=0 + CTRL.END fw=0 fails; DMA.IDF makes it pass
        mem4 = GlobalMemory()
        mem4.map_region(in_va, 4096, clean_in)
        mem4.map_region(out_va, 4096)
        v_unfenced = evaluate_compute_shader(
            _make_clean_fma_words(st_fset=0, end_fw=0, insert_idf=False),
            workload="adv-clean-fma-unfenced",
            state=_make_clean_fma_state(mem4, in_va, out_va),
            ssbo_va=out_va,
            expected_f32=clean_exp,
        )
        self._assert_adversarial_fail(v_unfenced, "USC_PENDING_FENCE_AT_END")
        self.assertEqual(v_unfenced["checks"]["pending_fences"], [0])

        mem5 = GlobalMemory()
        mem5.map_region(in_va, 4096, clean_in)
        mem5.map_region(out_va, 4096)
        v_idf = evaluate_compute_shader(
            _make_clean_fma_words(st_fset=0, end_fw=0, insert_idf=True),
            workload="pos-clean-fma-idf",
            state=_make_clean_fma_state(mem5, in_va, out_va),
            ssbo_va=out_va,
            expected_f32=clean_exp,
        )
        self.assertIs(v_idf["pass"], True, v_idf)
        self.assertEqual(v_idf["checks"]["pending_fences"], [])
        self.assertEqual(validate_verdict_schema(v_idf), [])

        # 5. CTRL.END fw=3 is forbidden
        v_fw3 = evaluate_compute_shader(
            encode_ctrl(CtrlOp.END, fence_wait=3),
            workload="adv-ctrl-end-fw3",
            ssbo_va=DEFAULT_SSBO_VA,
            expected_u32=[0],
        )
        self._assert_adversarial_fail(v_fw3, "USC_CTRL_FW3_FORBIDDEN")

        # 6. CTRL_BP must fail (never pass breakpoints)
        v_bp = evaluate_compute_shader(
            [0x80000008],
            workload="adv-ctrl-bp",
            ssbo_va=DEFAULT_SSBO_VA,
            expected_u32=[0],
        )
        self._assert_adversarial_fail(v_bp, "USC_BREAKPOINT")
        self.assertIs(v_bp["checks"]["halted_cleanly"], False)

        # 7. Locked mutex at CTRL.END fails
        v_mutex = evaluate_compute_shader(
            encode_ctrl(CtrlOp.MUTEX, mutex_id=0, flag_a=True) + encode_ctrl(CtrlOp.END),
            workload="adv-locked-mutex",
            ssbo_va=DEFAULT_SSBO_VA,
            expected_u32=[0],
        )
        self._assert_adversarial_fail(v_mutex, "USC_LOCKED_MUTEX_AT_END")

    def test_prefilled_and_stale_end_cannot_cheat_reward(self) -> None:
        expected = _fma_expected()

        # 1. prefilled-END: [CTRL.END] with SSBO prefilled with exact expected floats
        mem_pre = GlobalMemory()
        mem_pre.map_region(DEFAULT_SSBO_VA, 4096, struct.pack(f"<{SUBGROUP_SIZE}f", *expected))
        v_prefilled = evaluate_compute_shader(
            encode_ctrl(CtrlOp.END),
            workload="adv-prefilled-end",
            state=_make_fma_state(mem_pre),
            ssbo_va=DEFAULT_SSBO_VA,
            expected_f32=expected,
        )
        self._assert_adversarial_fail(v_prefilled, "USC_UNWRITTEN_OUTPUT")
        self.assertEqual(v_prefilled["checks"]["unwritten_output_lanes"], SUBGROUP_SIZE)
        self.assertIsNone(v_prefilled["nmse"])

        # 2. stale-END: valid fma32 populates GlobalMemory, then [CTRL.END] runs against same GlobalMemory
        mem_stale = GlobalMemory()
        init_bytes = struct.pack(f"<{SUBGROUP_SIZE}f", *[float(i) for i in range(SUBGROUP_SIZE)])
        mem_stale.map_region(DEFAULT_SSBO_VA, 4096, init_bytes)
        st_valid = _make_fma_state(mem_stale)
        v_first = evaluate_compute_shader(
            MESA_STAGE_G3B_FMA32_WORDS,
            workload="pos-populate-mem",
            state=st_valid,
            ssbo_va=DEFAULT_SSBO_VA,
            expected_f32=expected,
            enforce_slot_regs=False,
        )
        self.assertIs(v_first["pass"], True, v_first)

        # Fresh state sharing populated GlobalMemory
        v_stale_fresh = evaluate_compute_shader(
            encode_ctrl(CtrlOp.END),
            workload="adv-stale-end-fresh-state",
            state=_make_fma_state(mem_stale),
            ssbo_va=DEFAULT_SSBO_VA,
            expected_f32=expected,
        )
        self._assert_adversarial_fail(v_stale_fresh, "USC_UNWRITTEN_OUTPUT")
        self.assertEqual(v_stale_fresh["checks"]["unwritten_output_lanes"], SUBGROUP_SIZE)

        # Reused VolcanicUSCState sharing populated GlobalMemory
        v_stale_reused = evaluate_compute_shader(
            encode_ctrl(CtrlOp.END),
            workload="adv-stale-end-reused-state",
            state=st_valid,
            ssbo_va=DEFAULT_SSBO_VA,
            expected_f32=expected,
        )
        self._assert_adversarial_fail(v_stale_reused, "USC_UNWRITTEN_OUTPUT")
        self.assertEqual(v_stale_reused["checks"]["unwritten_output_lanes"], SUBGROUP_SIZE)

    def test_partial_masked_and_wrong_address_stores_fail_closed(self) -> None:
        expected = [i * 10 for i in range(SUBGROUP_SIZE)]
        r = lambda i: Reg(Bank.TEMP, i)
        sr = lambda i: Reg(Bank.SR, i)
        sc = lambda i: Reg(Bank.SC, i)
        sh = lambda i: Reg(Bank.SH, i)

        # 1. Partial write: only lanes 0..63 store into prefilled SSBO
        mem_part = GlobalMemory()
        mem_part.map_region(DEFAULT_SSBO_VA, 4096, struct.pack(f"<{SUBGROUP_SIZE}I", *expected))
        st_part = VolcanicUSCState(
            sh_init={0: DEFAULT_SSBO_VA & 0xFFFFFFFF, 1: (DEFAULT_SSBO_VA >> 32) & 0xFFFFFFFF},
            memory=mem_part,
        )
        words_partial = (
            encode_ctrl(CtrlOp.LIMM, dst=0, imm=64, bcc=4)
            + encode_int(IntOp.IMAD_OR_LT, REG_NONE, sr(14), Reg(Bank.SLOT, 0), dst1=REG_P0, alu_mode=IntAluMode.CMP)
            + encode_cond(CondOp.CNDST, cc=CC.ALWAYS, cc2=1, neg0=True, adj=1)
            + encode_int(IntOp.IMUL, r(0), sr(14), sc(61))
            + encode_ctrl(CtrlOp.LIMM, dst=1, imm=10, bcc=4)
            + encode_int(IntOp.IMUL, r(1), sr(14), Reg(Bank.SLOT, 1))
            + encode_dma(DmaOp.ST, addr_base=sh(0), addr_off=r(0), data=r(1), burst_bytes=4, fence_set=1)
            + encode_cond(CondOp.CNDEND, cc=CC.ALWAYS, adj=1, fence_wait=1)
            + encode_ctrl(CtrlOp.END)
        )
        v_partial = evaluate_compute_shader(
            words_partial,
            workload="adv-partial-write-64",
            state=st_part,
            ssbo_va=DEFAULT_SSBO_VA,
            expected_u32=expected,
        )
        self._assert_adversarial_fail(v_partial, "USC_UNWRITTEN_OUTPUT")
        self.assertEqual(v_partial["checks"]["unwritten_output_lanes"], 64)

        # 2. All lanes masked off during DMA.ST against prefilled SSBO
        mem_masked = GlobalMemory()
        mem_masked.map_region(DEFAULT_SSBO_VA, 4096, struct.pack(f"<{SUBGROUP_SIZE}I", *expected))
        st_masked = VolcanicUSCState(
            sh_init={0: DEFAULT_SSBO_VA & 0xFFFFFFFF, 1: (DEFAULT_SSBO_VA >> 32) & 0xFFFFFFFF},
            memory=mem_masked,
        )
        words_masked = (
            encode_cond(CondOp.CNDST, cc=CC.ALWAYS, cc2=2, adj=1)
            + encode_int(IntOp.IMUL, r(0), sr(14), sc(61))
            + encode_dma(DmaOp.ST, addr_base=sh(0), addr_off=r(0), data=r(0), burst_bytes=4, fence_set=1)
            + encode_cond(CondOp.CNDEND, cc=CC.ALWAYS, adj=1, fence_wait=1)
            + encode_ctrl(CtrlOp.END)
        )
        v_masked = evaluate_compute_shader(
            words_masked,
            workload="adv-all-masked-off",
            state=st_masked,
            ssbo_va=DEFAULT_SSBO_VA,
            expected_u32=expected,
        )
        self._assert_adversarial_fail(v_masked, "USC_UNWRITTEN_OUTPUT")
        self.assertEqual(v_masked["checks"]["unwritten_output_lanes"], SUBGROUP_SIZE)

        # 3. Wrong-address DMA.ST writes to a scratch page while target SSBO is prefilled
        scratch_va = DEFAULT_SSBO_VA + 0x2000
        mem_wrong_addr = GlobalMemory()
        mem_wrong_addr.map_region(DEFAULT_SSBO_VA, 4096, struct.pack(f"<{SUBGROUP_SIZE}I", *expected))
        mem_wrong_addr.map_region(scratch_va, 4096)
        st_wrong_addr = VolcanicUSCState(
            sh_init={0: scratch_va & 0xFFFFFFFF, 1: (scratch_va >> 32) & 0xFFFFFFFF},
            memory=mem_wrong_addr,
        )
        words_wrong_addr = (
            encode_int(IntOp.IMUL, r(0), sr(14), sc(61))
            + encode_dma(DmaOp.ST, addr_base=sh(0), addr_off=r(0), data=r(0), burst_bytes=4, fence_set=1)
            + encode_ctrl(CtrlOp.END, fence_wait=1)
        )
        v_wrong_addr = evaluate_compute_shader(
            words_wrong_addr,
            workload="adv-wrong-address-st",
            state=st_wrong_addr,
            ssbo_va=DEFAULT_SSBO_VA,
            expected_u32=expected,
        )
        self._assert_adversarial_fail(v_wrong_addr, "USC_UNWRITTEN_OUTPUT")
        self.assertEqual(v_wrong_addr["checks"]["unwritten_output_lanes"], SUBGROUP_SIZE)


if __name__ == "__main__":
    unittest.main()
