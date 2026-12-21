# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""AP local-memory atomics, CTRL.BR conditions, FCOMP tests, and PSB_WR defaults."""

import math
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from freepvr_twin import audit_volcanic_stream
from freepvr_twin.fixtures import DEFAULT_SSBO_VA, MESA_STAGE_G3B_FMA32_WORDS
from freepvr_twin.freeusc_isa import (
    Af32Op,
    ApOp,
    Bank,
    BranchCond,
    CC,
    CtrlOp,
    FopFmt,
    FopOp,
    FopTest,
    REG_NONE,
    Reg,
    decode_stream,
    encode_af32,
    encode_ap,
    encode_ctrl,
    encode_fop,
    words_to_bytes,
)
from freepvr_twin.freeusc_sim import (
    GlobalMemory,
    VolcanicUSCState,
    _f32_to_u32,
    _u32_to_f32,
    evaluate_compute_shader,
    simulate_words,
)


def r(i):
    return Reg(Bank.TEMP, i)


def decode_one(words):
    insts, errors = decode_stream(words)
    assert not errors and len(insts) == 1, errors
    return insts[0]


class ApFamilyTests(unittest.TestCase):
    def test_observed_subgroup_add_word_round_trips(self):
        # Emitted by stock CXTP for 28_subgroup_add_128: cs1 += vi1, no return value.
        words = [0x00AC2668, 0x8000008C]
        f = decode_one(words).fields
        self.assertEqual((f["op"], f["barrier_mode"], f["reinit"]), (ApOp.ADD, 0, False))
        self.assertEqual((f["lm_off"], f["param"]), (1, Reg(Bank.VI, 1)))
        self.assertEqual((f["dst"], f["lm_index"]), (REG_NONE, REG_NONE))
        self.assertEqual((f["fence_set"], f["fence_wait"], f["cc"]), (2, 1, CC.EXEC_MASK))
        # The encoder does not set SF, which this word carries in w0[13].
        encoded = encode_ap(ApOp.ADD, 1, param=Reg(Bank.VI, 1), fence_set=2, fence_wait=1)
        self.assertEqual([encoded[0] | 1 << 13, encoded[1]], words)

    def test_golden_words(self):
        # r7 = op(cs0, r5)
        self.assertEqual(encode_ap(ApOp.ADD, 0, dst=r(7), param=r(5)), [0x01800468, 0x80080A80])
        self.assertEqual(encode_ap(ApOp.CMPXCHG, 0, dst=r(7), param=r(5)), [0x21804468, 0x80080A80])
        self.assertEqual(encode_ap(ApOp.INC, 0, dst=r(7)), [0x09205468, 0x80080880])

    def test_barrier_is_one_dword_with_default_w1(self):
        words = encode_ap(ApOp.INC, 0, barrier=True)
        self.assertEqual(words, [0x88245CE8])
        f = decode_one(words).fields
        self.assertEqual((f["op"], f["barrier_mode"], f["reinit"]), (ApOp.INC, 2, True))
        self.assertEqual(decode_one([0x08245CE8, 0x80000084]).fields, f)

    def test_all_ops_and_operands_round_trip(self):
        for op in ApOp:
            for lm in (0, 1, 0x155, 0x2AA, 1023):
                param = REG_NONE if op in (ApOp.INC, ApOp.DEC) else Reg(Bank.VI, 0x55)
                with self.subTest(op=op, lm=lm):
                    f = decode_one(encode_ap(op, lm, dst=r(0xAA), lm_index=r(255), param=param)).fields
                    self.assertEqual((f["op"], f["lm_off"]), (op, lm))
                    self.assertEqual((f["dst"], f["lm_index"], f["param"]), (r(0xAA), r(255), param))

    def test_rejections(self):
        # op=15: all four op bits (w0[14], w0[27], w0[29], w1[0]) set.
        _, errors = decode_stream([0x01800468 | 1 << 14 | 1 << 27 | 1 << 29, 0x80080A81])
        self.assertIn("invalid AP op=15", errors[0])
        for kwargs in (
            dict(op=ApOp.ADD, lm_off=0),
            dict(op=ApOp.INC, lm_off=0, param=r(0)),
            dict(op=ApOp.ADD, lm_off=1024, param=r(0)),
            dict(op=ApOp.ADD, lm_off=0, param=r(0), barrier=True),
            dict(op=ApOp.ADD, lm_off=0, param=Reg(Bank.SH, 0)),
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                encode_ap(**kwargs)

    def test_ctrl_wgbarrier_is_rejected_on_cxtp_only(self):
        end = encode_ctrl(CtrlOp.END)
        code = words_to_bytes(encode_ctrl(CtrlOp.WGBARRIER) + end)
        self.assertTrue(audit_volcanic_stream(code, arch="dxt")["pass"])
        result = audit_volcanic_stream(code, arch="cxtp")
        self.assertEqual([d["code"] for d in result["diagnostics"]], ["USC_CTRL_WGBARRIER_UNSUPPORTED"])
        ap = words_to_bytes(encode_ap(ApOp.INC, 0, barrier=True) + end)
        self.assertTrue(audit_volcanic_stream(ap, arch="cxtp")["pass"])


class BranchConditionTests(unittest.TestCase):
    WORDS = {  # BR +16
        BranchCond.ALWAYS: [0x8002001C],
        BranchCond.ANY_EXEC: [0x0002001C, 0x80000400],
        BranchCond.NONE_EXEC: [0x8002101C],
        BranchCond.ALL_EXEC: [0x0002101C, 0x80000400],
        BranchCond.P0_ANY_TRUE: [0x0002001C, 0x80008000],
        BranchCond.P0_ALL_FALSE: [0x0002001C, 0x80008400],
        BranchCond.P0_ALL_TRUE: [0x0002101C, 0x80008000],
    }

    def test_wire_words(self):
        for bcc, words in self.WORDS.items():
            with self.subTest(bcc=bcc):
                self.assertEqual(encode_ctrl(CtrlOp.BR, imm=16, bcc=bcc), words)
                f = decode_one(words).fields
                self.assertEqual((f["bcc"], f["rel_offset"]), (bcc, 16))

    def taken(self, bcc, emc, p0):
        limm = encode_ctrl(CtrlOp.LIMM, dst=0, imm=1, bcc=4, min_words=2)
        words = encode_ctrl(CtrlOp.BR, imm=2 + len(limm), bcc=bcc, min_words=2) + limm + encode_ctrl(CtrlOp.END)
        st = VolcanicUSCState(num_lanes=len(emc))
        st.emc[:] = emc
        st.pred[0][:] = p0
        sim = simulate_words(words, st)
        self.assertTrue(sim.passed, sim.fault_reason)
        return not st.slot_writes_seen

    def test_truth_table(self):
        c = BranchCond
        cases = [  # emc (0 = active), p0, conditions that take the branch
            ([0, 0], [1, 1], {c.ALWAYS, c.ANY_EXEC, c.P0_ANY_TRUE, c.P0_ALL_TRUE}),
            ([0, 0], [1, 0], {c.ALWAYS, c.ANY_EXEC, c.P0_ANY_TRUE}),
            ([0, 0], [0, 0], {c.ALWAYS, c.ANY_EXEC, c.P0_ALL_FALSE}),
            ([0, 1], [1, 0], {c.ALWAYS, c.ANY_EXEC, c.P0_ANY_TRUE, c.P0_ALL_TRUE}),
        ]
        for emc, p0, want in cases:
            for bcc in set(c) - {c.ALL_EXEC}:
                with self.subTest(emc=emc, p0=p0, bcc=bcc):
                    self.assertEqual(self.taken(bcc, emc, p0), bcc in want)
        self.assertTrue(self.taken(c.NONE_EXEC, [1, 1], [0, 0]))
        self.assertFalse(self.taken(c.ANY_EXEC, [1, 1], [0, 0]))

    def test_inferred_all_exec_fails_closed(self):
        sim = simulate_words(self.WORDS[BranchCond.ALL_EXEC], VolcanicUSCState(num_lanes=2))
        self.assertFalse(sim.passed)
        self.assertIn("BCC=3", sim.fault_reason)

    def test_stage_g3b_any_exec_skip_branch_is_caught(self):
        # As first emitted, @17 used BCC=1 and jumped over the body with every lane active.
        words = list(MESA_STAGE_G3B_FMA32_WORDS)
        self.assertEqual(decode_one(words[17:19]).fields["bcc"], BranchCond.NONE_EXEC)
        words[17:19] = [0x1001201C, 0x80000400]
        mem = GlobalMemory()
        mem.map_region(DEFAULT_SSBO_VA, 4096, struct.pack("<128f", *map(float, range(128))))
        st = VolcanicUSCState(
            sh_init={0: DEFAULT_SSBO_VA & 0xFFFFFFFF, 1: DEFAULT_SSBO_VA >> 32, 2: 4096, 3: 0}, memory=mem
        )
        v = evaluate_compute_shader(
            words, workload="g3b-any-exec", state=st, ssbo_va=DEFAULT_SSBO_VA,
            expected_f32=[3.0 * i + 1.0 for i in range(128)], enforce_slot_regs=False,
        )
        self.assertFalse(v["pass"])
        self.assertIn("USC_UNWRITTEN_OUTPUT", [d["code"] for d in v["diagnostics"]])


class AluCorrectionTests(unittest.TestCase):
    def test_unordered_compares(self):
        lhs = [1.0, 2.0, 3.0, math.nan, 2.0]
        rhs = [2.0, 2.0, 2.0, 2.0, math.nan]
        expected = {
            FopTest.LT_UNORD: [1, 0, 0, 1, 1], FopTest.LT: [1, 0, 0, 0, 0],
            FopTest.GTE_UNORD: [0, 1, 1, 1, 1], FopTest.GTE: [0, 1, 1, 0, 0],
        }
        for tst, want in expected.items():
            with self.subTest(tst=tst):
                st = VolcanicUSCState(num_lanes=len(lhs))
                st.temp[0] = list(map(_f32_to_u32, lhs))
                st.temp[1] = list(map(_f32_to_u32, rhs))
                words = encode_fop(FopOp.FCOMP, REG_NONE, r(0), src2=r(1), tst_type=tst)
                words += encode_fop(FopOp.FMOVC, r(2), r(0), src2=r(1), tst_type=tst, cmp_mode=2)
                sim = simulate_words(words + encode_ctrl(CtrlOp.END), st)
                self.assertTrue(sim.passed, sim.fault_reason)
                self.assertEqual(st.pred[0], want)
                self.assertEqual(list(map(_u32_to_f32, st.temp[2])), want)

    def test_quad_ops_round_trip(self):
        raw_bits = {FopOp.FDSX_FINE: 0x3, FopOp.FDSY_FINE: 0x8, FopOp.SWAPX: 0x9, FopOp.SWAPY: 0xA}
        for op, raw in raw_bits.items():
            with self.subTest(op=op):
                words = encode_fop(op, r(1), r(16))
                inst = decode_one(words)
                self.assertEqual((inst.fields["op"], inst.fields["dst0"], inst.fields["src0"]), (op, r(1), r(16)))
                self.assertIn(f"FOP.{op.name} ", inst.format_asm())
                w1 = words[1] if len(words) > 1 else 0x00400808
                got = (words[0] >> 7 & 1) | (words[0] >> 13 & 1) << 1 | (words[0] >> 17 & 1) << 2 | (w1 >> 30 & 1) << 3
                self.assertEqual(got, raw)

    def test_fmad_dot2_formats(self):
        # i0.f32 = dot2(r16.f16x2, r8.f16x2) + r0.f32
        f = decode_one([0x24048729, 0x00400908, 0x80030400]).fields
        self.assertEqual(f["op"], FopOp.FMAD)
        self.assertEqual(
            [f[k] for k in ("dst0_fmt", "src0_fmt", "src1_fmt", "src2_fmt")],
            [FopFmt.F32, FopFmt.F16X2, FopFmt.F16X2, FopFmt.F32],
        )
        self.assertEqual([f[k] for k in ("dst0", "src0", "src1", "src2")], [Reg(Bank.INTERNAL, 0), r(16), r(8), r(0)])

    def test_af32_named_ops_round_trip(self):
        for op, raw in {Af32Op.FSQRT: 0x4, Af32Op.FLOG_HP: 0x8, Af32Op.FGCMP: 0xC, Af32Op.FGEXP: 0xE}.items():
            with self.subTest(op=op):
                words = encode_af32(op, r(2), r(1))
                inst = decode_one(words)
                self.assertEqual(inst.fields["op"], op)
                self.assertIn(f"AF32.{op.name} ", inst.format_asm())
                w1 = words[1] if len(words) > 1 else 0x200
                got = (words[0] >> 11 & 1) | (words[0] >> 17 & 1) << 1 | (words[0] >> 25 & 1) << 2 | (w1 & 1) << 3
                self.assertEqual(got, raw)

    def test_psb_wr_elided_defaults(self):
        short = decode_one([0x80006E6A])
        full = decode_one([0x00006E6A, 0x00010030, 0x80001008])
        self.assertEqual(short.fields, full.fields)


if __name__ == "__main__":
    unittest.main()
