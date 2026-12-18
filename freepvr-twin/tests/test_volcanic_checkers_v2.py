# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Offline Volcanic v2 checkers: AF32 FSQRT, SH/const-pool budgets, and CSB invariants."""

from __future__ import annotations

import math
import struct
import sys
import unittest
from pathlib import Path
from typing import List

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from freepvr_twin.freecs import (  # noqa: E402
    VOLCANIC_TA_ISPA_DWRITE_DISABLE_BIT,
    VOLCANIC_TA_ISPA_PASSTYPE_SHIFT,
    VOLCANIC_TA_ISPA_TAGWRITE_DISABLE_BIT,
    VOLCANIC_TA_ISPCTL_VISREG_SHIFT,
    VOLCANIC_TA_ISPCTL_VISTEST_BIT,
    VOLCANIC_VISREG_MASK,
    validate_bundle,
)
from freepvr_twin.freeusc_isa import (  # noqa: E402
    AF32_DFMT_BITS,
    Af32Op,
    Bank,
    CC,
    CtrlOp,
    DmaOp,
    Reg,
    SR_VALID_MASK,
    _vput,
    decode_stream,
    encode_af32,
    encode_bit06,
    encode_ctrl,
    encode_dma,
    encode_mov,
)
from freepvr_twin.freeusc_sim import (  # noqa: E402
    VOLCANIC_CANONICAL_QNAN_U32,
    VOLCANIC_CONST_POOL_HEADROOM,
    VOLCANIC_MAX_CONST_POOL,
    VOLCANIC_MAX_SHARED_REGS,
    VolcanicUSCState,
    audit_usc_shader_budgets,
    simulate_words,
    ulp_distance_f32,
    volcanic_af32_fsqrt_u32,
)


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def _codes(verdict: dict, severity: str = "error") -> List[str]:
    return [d["code"] for d in verdict["diagnostics"] if d["severity"] == severity]


def _make_ppp_ispa_ispctl(ispctl: int, ispa: int) -> List[int]:
    # PPP header bit 0 = pres_ispctl, bit 1 = pres_ispctl_fa.
    return [0x3, ispctl & 0xFFFFFFFF, ispa & 0xFFFFFFFF]


class TestVolcanicAf32FsqrtV2(unittest.TestCase):
    def test_fsqrt_special_cases_and_subnormal_flush(self) -> None:
        cases = [
            (0x00000000, 0x00000000),  # +0
            (0x80000000, 0x80000000),  # -0
            (0x7F800000, 0x7F800000),  # +inf
            (0xFF800000, VOLCANIC_CANONICAL_QNAN_U32),  # -inf
            (0x7FC00000, VOLCANIC_CANONICAL_QNAN_U32),  # qNaN
            (0x7FC12345, VOLCANIC_CANONICAL_QNAN_U32),  # qNaN payload
            (0xBF800000, VOLCANIC_CANONICAL_QNAN_U32),  # -1.0
            (_f32_bits(1e-40), 0x00000000),             # subnormal +flush
            (0x00000001, 0x00000000),                   # smallest +subnormal
            (0x007FFFFF, 0x00000000),                   # largest +subnormal
            (0x80000001, 0x80000000),                   # smallest -subnormal
            (0x00800000, 0x20000000),                   # FLT_MIN -> 2^-63
            (_f32_bits(1.0), 0x3F800000),
            (_f32_bits(2.0), 0x3FB504F3),
            (_f32_bits(3.0), 0x3FDDB3D7),
            (_f32_bits(4.0), 0x40000000),
            (_f32_bits(0.25), 0x3F000000),
            (_f32_bits(1e-20), 0x2EDBE6FF),
            (_f32_bits(1e20), 0x501502F9),
        ]
        for inp, exp in cases:
            self.assertEqual(volcanic_af32_fsqrt_u32(inp), exp, f"input=0x{inp:08x}")

    def test_fsqrt_normal_sweep_within_1_ulp(self) -> None:
        seed = 29
        max_ulp = 0
        for exp in range(1, 255):
            for _ in range(4):
                seed ^= (seed << 13) & 0xFFFFFFFF
                seed ^= seed >> 17
                seed ^= (seed << 5) & 0xFFFFFFFF
                inp = (exp << 23) | (seed & 0x7FFFFF)
                got = volcanic_af32_fsqrt_u32(inp)
                ref = _f32_bits(math.sqrt(struct.unpack("<f", struct.pack("<I", inp))[0]))
                max_ulp = max(max_ulp, ulp_distance_f32(got, ref))
        self.assertLessEqual(max_ulp, 1)

    def test_fsqrt_sim_encode_decode_and_modifiers(self) -> None:
        st = VolcanicUSCState(num_lanes=4)
        st.vi[1][0] = _f32_bits(9.0)
        st.vi[1][1] = 0x80000000  # -0
        st.vi[1][2] = 0x007FFFFF  # largest +subnormal
        st.vi[1][3] = 0xBF800000  # -1.0

        words: List[int] = []
        words.extend(encode_af32(Af32Op.FSQRT, Reg(Bank.TEMP, 1), Reg(Bank.VI, 1)))
        words.extend(encode_af32(Af32Op.FSQRT, Reg(Bank.TEMP, 2), Reg(Bank.VI, 1), src_abs=True))
        words.extend(encode_ctrl(CtrlOp.END))
        insts, errs = decode_stream(words)
        self.assertEqual(errs, [])
        self.assertEqual(int(insts[0].fields["op"]), Af32Op.FSQRT)
        self.assertEqual(int(insts[0].fields["dst_fmt"]), 0)

        sim = simulate_words(words, st, strict_silicon=True)
        self.assertTrue(sim.passed, sim.fault_reason)
        self.assertEqual(st.temp[1][0], _f32_bits(3.0))
        self.assertEqual(st.temp[1][1], 0x80000000)
        self.assertEqual(st.temp[1][2], 0x00000000)
        self.assertEqual(st.temp[1][3], VOLCANIC_CANONICAL_QNAN_U32)
        self.assertEqual(st.temp[2][3], _f32_bits(1.0))  # abs(-1.0) -> 1.0

    def test_fsqrt_rejects_nonzero_dst_fmt(self) -> None:
        # Fault-inject non-zero AF32_DFMT_BITS on FSQRT.
        w = list(encode_af32(Af32Op.FSQRT, Reg(Bank.TEMP, 1), Reg(Bank.VI, 1)))
        w[0] &= 0x7FFFFFFF  # clear EOI on word 0 if single-word
        if len(w) == 1:
            w.append(0x80000000)
        else:
            w[1] &= 0x7FFFFFFF
            w[0] &= 0x7FFFFFFF
        # Set dst_fmt bit cleanly by clearing/setting AF32_DFMT_BITS on raw packet.
        raw = [w[0] & 0x7FFFFFFF, (w[1] & 0x7FFFFFFF)]
        _vput(raw, AF32_DFMT_BITS, 1)
        raw[-1] |= 0x80000000
        words = raw + encode_ctrl(CtrlOp.END)
        st = VolcanicUSCState(num_lanes=1)
        st.vi[1][0] = _f32_bits(4.0)
        sim = simulate_words(words, st, strict_silicon=True)
        self.assertFalse(sim.passed)
        self.assertIn("USC_AF32_BAD_DST_FMT", [d.code for d in sim.diagnostics])


class TestShAndConstPoolBudgets(unittest.TestCase):
    def test_valid_compute_and_graphics_budgets(self) -> None:
        compute_spec = {
            "stage": "compute",
            "base_shareds": 16,
            "shareds": 80,
            "uses_workgroup_id": True,
            "ubo_sh_spans": [
                {
                    "sh_start": 16,
                    "dword_count": 32,
                    "ubo_dword_offset": 0,
                    "ubo_byte_offset": 0,
                    "ubo_base_addr": 0x10000,
                    "ubo_size_bytes": 128,
                    "has_zero_tail": False,
                },
            ],
            "const_pool_sh_start": 48,
            "const_pool_count": 32,
            "folded_imm_count": 32,
            "enforce_fold_headroom": True,
        }
        v = validate_bundle({"sh_const_pool": compute_spec}, required_sections=())
        self.assertTrue(v["pass"], _codes(v))

        gfx_spec = {
            "stage": "fragment",
            "base_shareds": 16,
            "shareds": 32,
            "ubo_sh_spans": [
                {
                    "desc_sh": 4,
                    "sh_start": 16,
                    "dword_count": 16,
                    "ubo_dword_offset": 2,
                    "ubo_byte_offset": 8,
                    "ubo_base_addr": 0x20000,
                    "ubo_size_bytes": 40,
                    "has_zero_tail": True,
                }
            ],
        }
        vg = validate_bundle({"sh_const_pool": gfx_spec}, required_sections=())
        self.assertTrue(vg["pass"], _codes(vg))

    def test_negative_sh_and_const_pool_faults(self) -> None:
        # Const-pool headroom breach under compute folding (> 224).
        res = audit_usc_shader_budgets({
            "stage": "compute",
            "base_shareds": 16,
            "shareds": 280,
            "const_pool_sh_start": 16,
            "const_pool_count": VOLCANIC_MAX_CONST_POOL - VOLCANIC_CONST_POOL_HEADROOM + 1,
            "enforce_fold_headroom": True,
        })
        self.assertFalse(res["ok"])
        self.assertIn("USC_CONST_POOL_HEADROOM_BREACH", [d.code for d in res["diagnostics"]])

        # WGID sh4..sh7 clobber + SH overlap + missing zero tail + unaligned offset + >64 dw burst.
        res2 = audit_usc_shader_budgets({
            "stage": "compute",
            "base_shareds": 16,
            "shareds": VOLCANIC_MAX_SHARED_REGS + 1,
            "uses_workgroup_id": True,
            "const_pool_sh_start": 4,
            "const_pool_count": 8,
            "ubo_sh_spans": [
                {
                    "sh_start": 12,
                    "dword_count": 65,
                    "ubo_byte_offset": 2,
                    "ubo_base_addr": 0x10000,
                    "ubo_size_bytes": 8,
                    "has_zero_tail": False,
                },
                {
                    "sh_start": 470,
                    "dword_count": 16,
                },
            ],
        })
        codes = {d.code for d in res2["diagnostics"]}
        self.assertFalse(res2["ok"])
        for exp in (
            "USC_SH_BUDGET_EXCEEDED",
            "USC_CONST_POOL_CLOBBERS_WGID",
            "USC_SH_RANGE_OVERLAP",
            "USC_UBO_SH_BURST_SIZE_INVALID",
            "USC_UBO_SH_UNALIGNED_OFFSET",
            "USC_UBO_BOUNDED_LOAD_MISSING_ZERO_TAIL",
            "USC_UBO_SH_EXCEEDS_HEADROOM",
        ):
            self.assertIn(exp, codes)

        # Graphics stage forbids compute SH const_pool and out-of-base desc_sh.
        res3 = audit_usc_shader_budgets({
            "stage": "vertex",
            "base_shareds": 8,
            "shareds": 24,
            "const_pool_count": 4,
            "ubo_sh_spans": [{"desc_sh": 6, "sh_start": 8, "dword_count": 4}],
        })
        codes3 = {d.code for d in res3["diagnostics"]}
        self.assertIn("USC_CONST_POOL_GRAPHICS_FORBIDDEN", codes3)
        self.assertIn("USC_UBO_SH_DESC_OUTSIDE_BASE", codes3)

        # Too many spans and DOUTD bursts.
        spans = [{"sh_start": 8 + i * 2, "dword_count": 2, "has_zero_tail": True} for i in range(25)]
        res4 = audit_usc_shader_budgets({
            "stage": "compute",
            "base_shareds": 8,
            "shareds": 64,
            "ubo_sh_spans": spans,
        })
        codes4 = {d.code for d in res4["diagnostics"]}
        self.assertIn("USC_UBO_SH_TOO_MANY_SPANS", codes4)
        self.assertIn("USC_DOUTD_BURST_BUDGET_EXCEEDED", codes4)

    def test_sim_sh_index_oob_fault(self) -> None:
        # Directly inject an instruction referencing sh511+1 via simulated 2-word read or mock check.
        res = audit_usc_shader_budgets(
            {"stage": "compute", "base_shareds": 8, "shareds": 8},
            words=encode_mov(Reg(Bank.TEMP, 0), Reg(Bank.SH, 12)) + encode_ctrl(CtrlOp.END),
        )
        self.assertFalse(res["ok"])
        self.assertIn("USC_SH_UNDECLARED_REF", [d.code for d in res["diagnostics"]])

        # Runtime check in simulate_words guards SH >= 512 on multi-dword SH DMA reads (sh510 + offset=2).
        st = VolcanicUSCState(num_lanes=1)
        st.mem.map_region(0x10000, 64)
        st.sh[510] = 0x10000
        st.sh[511] = 0
        words = (
            encode_dma(
                DmaOp.ST,
                addr_base=Reg(Bank.SH, 510),
                data=Reg(Bank.SH, 510),
                burst_bytes=16,
            )
            + encode_ctrl(CtrlOp.END)
        )
        sim = simulate_words(words, st, strict_silicon=True)
        self.assertFalse(sim.passed)
        self.assertIn("USC_SH_BUDGET_EXCEEDED", [d.code for d in sim.diagnostics])


class TestVolcanicCsbCheckersV2(unittest.TestCase):
    def test_depth_only_no_fs_pass_and_faults(self) -> None:
        ispa_ok = (0 << VOLCANIC_TA_ISPA_PASSTYPE_SHIFT) | (1 << VOLCANIC_TA_ISPA_TAGWRITE_DISABLE_BIT)
        good = {
            "has_fs_pds": False,
            "passtype": 0,
            "tag_write_disable": True,
            "depth_write_enable": True,
            "fs_pds_data_addr": 0x10000,
            "fs_pds_data_size_bytes": 32,
            "fs_pds_code_size_bytes": 4,
            "ppp_words": _make_ppp_ispa_ispctl(0, ispa_ok),
        }
        v_ok = validate_bundle({"depth_only_no_fs": good}, required_sections=())
        self.assertTrue(v_ok["pass"], _codes(v_ok))

        # Negative: translucent passtype, tag_write_disable=False, code-only NOP PDS, depth-write conflict.
        ispa_bad = (1 << VOLCANIC_TA_ISPA_PASSTYPE_SHIFT) | (1 << VOLCANIC_TA_ISPA_DWRITE_DISABLE_BIT)
        bad = {
            "has_fs_pds": False,
            "depth_write_enable": True,
            "fs_pds_data_addr": 0x10004,
            "fs_pds_data_size_bytes": 0,
            "fs_pds_code_size_bytes": 4,
            "is_code_only_nop_offset": True,
            "ppp_words": _make_ppp_ispa_ispctl(0, ispa_bad),
        }
        v_bad = validate_bundle({"depth_only_no_fs": bad}, required_sections=())
        codes = set(_codes(v_bad))
        self.assertFalse(v_bad["pass"])
        for exp in (
            "ISP_NOFS_INVALID_PASSTYPE",
            "ISP_NOFS_TAG_WRITE_ENABLED",
            "PPP_NOFS_INVALID_PDS_NOP",
            "ISP_NOFS_DEPTH_WRITE_CONFLICT",
        ):
            self.assertIn(exp, codes)

    def test_mrt_tilebuf_bgnd_and_pixel_merging(self) -> None:
        good = {
            "attachments": [4, 4, 4, 4, 1, 1, 1, 1],
            "pout_dwords": 20,
            "pout_ctrl_width": 2,
            "isp_xtp_pipe_enable": 2,
            "tile_buffer_count": 2,
            "tile_buffer_regs": 12,
            "tile_data_bytes": 1024,
            "eot_usc_dwords": 256,
            "eot_dma_elem_count": 2,
            "eot_uscs_per_tile": 1,
            "bgnd_usc_dwords": 512,
            "bgnd_tilebuf_clear": True,
            "isp_ctl_mode": 0x7540,
            "has_clear_or_resolve": True,
            "samples": 1,
            "fs_uses_depth_feedback": True,
            "disable_pixel_merging": False,
        }
        v_ok = validate_bundle({"mrt_tilebuf_bgnd": good}, required_sections=())
        self.assertTrue(v_ok["pass"], _codes(v_ok))

        # Negative: 9 RTs, 4DW mode, underallocated tile buffers, EOT/BGND overflow,
        # bad slab elem_count, uscs_per_tile=2, sr48 clear mask, empty-tile skip, unsafe MSAA pixel merge.
        bad = {
            "rt_count": 9,
            "pout_dwords": 20,
            "pout_ctrl_width": 1,
            "isp_xtp_pipe_enable": 1,
            "tile_buffer_count": 1,
            "tile_buffer_regs": 12,
            "tile_data_bytes": 1024,
            "eot_usc_dwords": 1025,
            "eot_dma_elem_count": 1,
            "eot_uscs_per_tile": 2,
            "bgnd_usc_words": (
                encode_bit06(Reg(Bank.TEMP, 0), Reg(Bank.SC, 0), Reg(Bank.SR, SR_VALID_MASK), 0xCCCCCCCC)
                + encode_ctrl(CtrlOp.END)
            ),
            "bgnd_tilebuf_clear": True,
            "isp_ctl_mode": 0x7500,
            "has_clear_or_resolve": True,
            "samples": 4,
            "disable_pixel_merging": False,
        }
        v_bad = validate_bundle({"mrt_tilebuf_bgnd": bad}, required_sections=())
        codes = set(_codes(v_bad))
        self.assertFalse(v_bad["pass"])
        for exp in (
            "MRT_RT_COUNT_EXCEEDED",
            "MRT_8DW_POUT_WIDTH_MISMATCH",
            "MRT_8DW_ISP_PIPE_MISMATCH",
            "MRT_TILE_BUFFER_UNDERALLOCATED",
            "PBE_EOT_USC_OVERFLOW",
            "PBE_EOT_SLAB_COUNT_MISMATCH",
            "PBE_EOT_USCS_PER_TILE_INVALID",
            "PBE_BGND_WRONG_CLEAR_MASK",
            "ISP_EMPTY_TILES_SKIP_WITH_CLEAR",
            "ISP_PIXEL_MERGING_UNSAFE_JOB",
        ):
            self.assertIn(exp, codes)

        # Single-sample feedback over-serialization produces advisory warning.
        warn_case = validate_bundle(
            {
                "mrt_tilebuf_bgnd": {
                    "rt_count": 1,
                    "pout_dwords": 4,
                    "bgnd_usc_dwords": 2049,
                    "samples": 1,
                    "fs_writes_memory": True,
                    "disable_pixel_merging": True,
                }
            },
            required_sections=(),
        )
        self.assertIn("PBE_BGND_USC_OVERFLOW", _codes(warn_case, "error"))
        self.assertIn("ISP_PIXEL_MERGING_OVER_SERIALIZED", _codes(warn_case, "warning"))

    def test_tess_limits_overflow_replay_and_occlusion_queries(self) -> None:
        v_ok = validate_bundle(
            {
                "tess": {
                    "patch_count": 100,
                    "tes_stride_bytes": 48,
                    "grid_level": 0,
                    "alloc_vtx": 28900,
                    "alloc_idx": 153600,
                    "draw_cmd_header_bytes": 64,
                    "overflow_replay": True,
                    "replay_private_header": True,
                    "gpu_ordered_chunks": True,
                    "tess_triangles": 100000,
                },
                "occlusion": {
                    "vis_test": True,
                    "vis_test_base": 0x40000,
                    "query_index": 0x1005,
                    "vis_reg": 0x1005 & VOLCANIC_VISREG_MASK,
                    "queries": [0x1000, 0x1005, 0x1FFF],
                    "has_deferred_draws": True,
                    "ppp_reemit_after_deferred_draw": True,
                    "ppp_words": _make_ppp_ispa_ispctl(
                        (1 << VOLCANIC_TA_ISPCTL_VISTEST_BIT) | (5 << VOLCANIC_TA_ISPCTL_VISREG_SHIFT),
                        0,
                    ),
                },
            },
            required_sections=(),
        )
        self.assertTrue(v_ok["pass"], _codes(v_ok))
        self.assertEqual(v_ok["checks"]["tess_expected_vtx"], 28900)
        self.assertEqual(v_ok["checks"]["tess_expected_idx"], 153600)

        # Grid mode valid check (level=16 -> 17*17=289 verts/patch, batch=226 <= 65536).
        v_grid_ok = validate_bundle(
            {
                "tess": {
                    "patch_count": 200,
                    "grid_mode": True,
                    "grid_level": 16,
                    "grid_batch_patches": 200,
                    "alloc_vtx": 200 * 289,
                    "alloc_idx": 0,
                }
            },
            required_sections=(),
        )
        self.assertTrue(v_grid_ok["pass"], _codes(v_grid_ok))

        # Negative tess + occlusion faults.
        v_bad = validate_bundle(
            {
                "tess": {
                    "patch_count": 10,
                    "tes_stride_bytes": 128,
                    "grid_mode": False,
                    "point_mode": True,
                    "alloc_vtx": 1000,
                    "alloc_idx": 64,
                    "draw_cmd_header_bytes": 48,
                    "overflow_replay": True,
                    "replay_private_header": False,
                    "gpu_ordered_chunks": True,
                    "has_gs": True,
                    "gs_stride_bytes": 128,
                    "gs_verts_per_prim": 3,
                    "gs_vtx_limit": 5,
                    "tess_triangles": 3_000_000,
                },
                "occlusion": {
                    "vis_test": True,
                    "rasterizer_discard": True,
                    "vis_test_base": 0x40002,
                    "query_index": 0x1005,
                    "vis_reg": 0x0007,
                    "queries": [0x0FFF, 0x1000],
                    "has_deferred_draws": True,
                    "ppp_reemit_after_deferred_draw": False,
                },
            },
            required_sections=(),
        )
        codes = set(_codes(v_bad))
        self.assertFalse(v_bad["pass"])
        for exp in (
            "TESS_VTX_UNDER_MIN_PATCH",
            "TESS_NONZERO_IDX_BUDGET",
            "TESS_DRAW_CMD_SIZE_MISMATCH",
            "TESS_REPLAY_SHARED_HEADER",
            "TESS_REPLAY_UNSUPPORTED_WITH_GS_XFB",
            "TESS_KICK_TRIANGLE_BUDGET_EXCEEDED",
            "TESS_GS_LIMIT_INVALID",
            "ISP_VIS_WITH_RASTERIZER_DISCARD",
            "ISP_VIS_BASE_UNALIGNED",
            "ISP_VIS_REG_MISMATCH",
            "ISP_VIS_BASE_ALIAS_IN_SUBCMD",
            "ISP_VIS_STALE_PPP_CACHE",
        ):
            self.assertIn(exp, codes)

        # Negative grid_mode faults (GS/XFB, level out of range, u16 index overflow).
        v_grid_bad = validate_bundle(
            {
                "tess": {
                    "patch_count": 100,
                    "grid_mode": True,
                    "grid_level": 64,
                    "grid_batch_patches": 20,
                    "has_gs": True,
                    "alloc_idx": 12,
                }
            },
            required_sections=(),
        )
        gcodes = set(_codes(v_grid_bad))
        for exp in ("TESS_GRID_FORBIDDEN_WITH_GS_XFB", "TESS_GRID_INDEX16_OVERFLOW", "TESS_NONZERO_IDX_BUDGET"):
            self.assertIn(exp, gcodes)

        # Nonzero vis_reg when vis_test=False.
        v_off = validate_bundle(
            {"occlusion": {"vis_test": False, "vis_reg": 3}},
            required_sections=(),
        )
        self.assertIn("ISP_VIS_REG_NONZERO_WHEN_OFF", _codes(v_off))


if __name__ == "__main__":
    unittest.main()
