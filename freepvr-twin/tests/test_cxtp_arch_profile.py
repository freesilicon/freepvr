# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Synthetic fixtures for the Volcanic architecture audit and OPP analyzer."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TWIN_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TWIN_DIR))

from freepvr_twin import (
    VolcanicArchProfile,
    audit_volcanic_stream,
    get_arch_profile,
    load_arch_overlay,
    select_gpu_opp,
)
from freepvr_twin.arch_profile import apply_arch_overlays
from freepvr_twin.freeusc_isa import (
    Bank,
    CtrlOp,
    DmaOp,
    FopOp,
    Reg,
    encode_ctrl,
    encode_dma,
    encode_fop,
    words_to_bytes,
)

DOT8 = [0x80000058]  # DOT8 prefix with EOI and default operands.


def overlay(**fields):
    return {"profile_version": "freesilicon.profile.v1", **fields}


def fop(**fences):
    return encode_fop(FopOp.FADD, Reg(Bank.TEMP, 1), Reg(Bank.SC, 0), **fences)


def load(counter=0):
    return encode_dma(
        DmaOp.LD, addr_base=Reg(Bank.SH, 0), dst=Reg(Bank.TEMP, 0),
        burst_bytes=2, fence_set=counter + 1,
    )


def audit(words, **kwargs):
    return audit_volcanic_stream(words_to_bytes(words), **kwargs)


class VolcanicScoreboardTests(unittest.TestCase):
    def test_profiles(self):
        for alias in ("dxt", "cxtp"):
            with self.subTest(alias=alias):
                profile = get_arch_profile(alias)
                self.assertIsInstance(profile, VolcanicArchProfile)
                self.assertEqual(profile, get_arch_profile(f"{alias}-48-1536"))
                self.assertEqual(
                    (profile.subgroup_size, profile.max_slot_regs, profile.max_wait_fence_depth), (128, 4, 1)
                )
                self.assertTrue(profile.forbid_ctrl_fw3)
                self.assertTrue(profile.forbid_counter_collision)
                self.assertTrue(profile.supports_native_2b_dma_ld)
                self.assertTrue(profile.supports_f16x2_paired_mma)
                self.assertTrue(profile.supports_s8888_mov_unpack)
                self.assertEqual(profile.prefer_fp16_over_int8_dot, alias == "cxtp")

    def test_ctrl_fw3_is_forbidden(self):
        for op in (CtrlOp.NOP, CtrlOp.END):
            result = audit(fop() + encode_ctrl(op, fence_wait=3))
            self.assertFalse(result["pass"])
            self.assertEqual(result["diagnostics"][0]["code"], "USC_CTRL_FW3_FORBIDDEN")
            self.assertEqual(result["diagnostics"][0]["offset"], len(fop()) * 4)
            self.assertTrue(audit(encode_ctrl(op, fence_wait=2))["pass"])
        self.assertTrue(audit(fop(fence_set=1) + fop(fence_set=2) + fop(fence_wait=3))["pass"])

    def test_wait_fence_depth_and_drain_order(self):
        for fset in (1, 2):
            with self.subTest(fset=fset):
                first = fop(fence_set=fset)
                result = audit(first + first)
                self.assertFalse(result["pass"])
                self.assertEqual(result["diagnostics"][0]["code"], "USC_WF_COUNTER_OVERFLOW")
                self.assertTrue(audit(first + fop(fence_set=fset, fence_wait=fset))["pass"])

    def test_dma_batch_wait_fence_collision_in_both_issue_orders(self):
        for counter in (0, 1):
            dma = load(counter)
            signal = fop(fence_set=counter + 1)
            for words in (dma + signal, signal + dma):
                with self.subTest(counter=counter, words=words):
                    result = audit(words)
                    self.assertFalse(result["pass"])
                    self.assertEqual(result["diagnostics"][0]["code"], "USC_DESCHED_LIVE_WF_COLLISION")
            self.assertTrue(audit(dma + fop(fence_set=2 - counter))["pass"])
            self.assertTrue(audit(dma + fop(fence_set=counter + 1, fence_wait=counter + 1))["pass"])
            self.assertTrue(audit(signal + encode_dma(DmaOp.IDF, fence_set=0) + dma)["diagnostics"])

    def test_ctrl_nop_fw1_in_d0_batch(self):
        nop = encode_ctrl(CtrlOp.NOP, fence_wait=1)
        result = audit(load() + nop)
        self.assertFalse(result["pass"])
        self.assertEqual(result["diagnostics"][0]["code"], "USC_DESCHED_LIVE_WF_COLLISION")
        self.assertTrue(audit(load(1) + nop)["pass"])
        self.assertTrue(audit(load() + encode_dma(DmaOp.IDF, fence_set=0) + nop)["pass"])

    def test_histogram(self):
        # Extend the FOP through W2 and set the two destination format bits to F16X2.
        packed_fop = [(fop()[0] & 0x7FFFFFFF) | (1 << 3), 0x00400808, 0x80000500]
        result = audit(load() + load() + fop(fence_wait=1) + packed_fop + DOT8 + encode_ctrl(CtrlOp.NOP))
        self.assertTrue(result["pass"], result["diagnostics"])
        self.assertEqual(result["histogram"], {
            "fop_count": 2, "f16x2_count": 1, "dot8_count": 1,
            "dma_ld_count": 2, "dma_ld_waits": 1, "ctrl_nop_count": 1,
        })

    def test_malformed_stream_fails_the_audit(self):
        for code in (b"\x00", words_to_bytes([0x00000018])):
            result = audit_volcanic_stream(code)
            self.assertFalse(result["pass"])
            self.assertEqual(result["diagnostics"][0]["code"], "USC_DECODE_ERROR")

    def test_dot8_advisory_and_overlay_precision(self):
        for arch, overlays, advised in (
            ("cxtp", (), True),
            ("dxt", (), False),
            ("dxt", (overlay(gpu_gflops=100, gpu_gops_int8_dot4x8=60),), True),
            ("dxt", (overlay(gpu_gflops=100, gpu_gops_int8_dot4x8=120),), False),
        ):
            with self.subTest(arch=arch, overlays=overlays):
                result = audit(DOT8, arch=arch, overlays=overlays)
                self.assertTrue(result["pass"])
                self.assertEqual(
                    [item["code"] for item in result["advisories"]],
                    ["CXTP_DOT8_SUBOPTIMAL"] if advised else [],
                )
                if overlays:
                    self.assertEqual(result["precision_recommendation"], "fp16_dequant" if advised else "int8_dot")
        self.assertFalse(audit(fop(), arch="cxtp")["advisories"])


class OverlayTests(unittest.TestCase):
    def test_opp_policies_choose_distinct_points(self):
        ladder = overlay(gpu_opp_ladder=[
            {"gpu_freq_mhz": 400, "gpu_gflops": 40, "gpu_watts": 1},
            {"gpu_freq_mhz": 600, "gpu_gflops": 60, "gpu_watts": 1.25},
            {"gpu_freq_hz": 800_000_000, "kernels": {"fp16": {"metric_value": 80, "gpu_watts": 2}}},
            {"gpu_freq_mhz": 1000, "gpu_gflops": 100, "gpu_watts": 5},
        ])
        for policy, freq in (("peak", 1000), ("efficiency", 600), ("balanced", 800)):
            result = select_gpu_opp(ladder, policy)
            self.assertEqual(result["gpu_freq_mhz"], freq)
        result = audit(fop(), overlays=[ladder], opp_policy="balanced")
        self.assertEqual(result["selected_opp_mhz"], 800)
        self.assertEqual(result["opp_policy"], "balanced")
        self.assertEqual(result["est_watts"], 2)

    def test_serial_mif_floor_skips_half_rate_point(self):
        ladder = overlay(
            mif_floor_characterization={"bus_bw_gbps": {"fabric": 24, "controller": 20, "memory": 32}},
            gpu_opp_ladder=[
                {"gpu_freq_mhz": 300, "mem_bw_gbps": 32, "gpu_watts": 0.8,
                 "bus_bw_gbps": {"fabric": 22, "controller": 19, "memory": 9}},
                {"gpu_freq_mhz": 500, "mem_bw_gbps": 29, "gpu_watts": 1.5},
                {"gpu_freq_mhz": 900, "mem_bw_gbps": 30, "gpu_watts": 2},
            ],
        )
        for policy in ("peak", "efficiency", "balanced"):
            result = select_gpu_opp(ladder, policy, memory_bound=True)
            self.assertEqual(result["gpu_freq_mhz"], 500)
            self.assertEqual(result["throughput"], 20)
            self.assertAlmostEqual(result["efficiency"], 20 / 1.5)

    def test_overlay_composition_is_ordered_and_preserves_architecture(self):
        nominal = get_arch_profile("cxtp")
        first = overlay(gpu_gflops=100, gpu_watts=3, subgroup_size=32)
        second = overlay(gpu_gflops=110, thermal_power_model={"gpu": {"p0_w": 2}})
        profile = apply_arch_overlays(nominal, [first, second])
        self.assertEqual((profile.gpu_gflops, profile.gpu_watts, profile.subgroup_size), (110, 3, 128))
        self.assertEqual(profile.thermal_power_model, second["thermal_power_model"])
        second["thermal_power_model"]["gpu"]["p0_w"] = 4
        self.assertEqual(profile.thermal_power_model["gpu"]["p0_w"], 2)
        self.assertIsNone(nominal.gpu_gflops)

    def test_invalid_overlay_is_rejected(self):
        for invalid in (
            [], {}, overlay(gpu_gflops=True), overlay(eff_bw_ratio="0.5"),
            overlay(thermal_power_model=[]), overlay(mif_floor_characterization={"bus_bw_gbps": {}}),
            overlay(gpu_opp_ladder={}), overlay(gpu_opp_ladder=[{"gpu_freq_mhz": -1}]),
            overlay(gpu_opp_ladder=[{"gpu_freq_mhz": 500, "gpu_gflops": 100, "gpu_watts": 0}]),
            overlay(thermal_power_model={"nested": [float("inf")]}),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                select_gpu_opp(invalid)
        with self.assertRaises(ValueError):
            select_gpu_opp(overlay(), "unknown")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "overlay.json"
            for payload in ('{"broken":', '{"duplicated": 1, "duplicated": 2}', json.dumps(overlay(gpu_watts=float("nan")))):
                path.write_text(payload, encoding="utf-8")
                with self.subTest(payload=payload), self.assertRaises(ValueError):
                    load_arch_overlay(path)
            data = overlay(gpu_gflops=50)
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(load_arch_overlay(path), data)

    def test_cli_audit(self):
        cli = [sys.executable, str(TWIN_DIR / "freeusc-sim"), "--audit-arch", "--arch", "cxtp-48-1536"]
        result = subprocess.run(cli + ["--hex", "80000058"], check=True, capture_output=True, text=True)
        verdict = json.loads(result.stdout)
        self.assertEqual(verdict["arch"], "cxtp-48-1536")
        self.assertTrue(verdict["pass"])
        self.assertEqual(verdict["advisories"][0]["code"], "CXTP_DOT8_SUBOPTIMAL")
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "shader.bin"
            binary.write_bytes(words_to_bytes(load() + encode_ctrl(CtrlOp.NOP, fence_wait=1)))
            result = subprocess.run(cli + ["--bin", str(binary)], check=False, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(json.loads(result.stdout)["diagnostics"][0]["code"], "USC_DESCHED_LIVE_WF_COLLISION")
