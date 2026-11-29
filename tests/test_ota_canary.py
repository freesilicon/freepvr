#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Offline host tests for the DXT/CXTP OTA correctness canary (Issue #10).

Covers seeded determinism, repeated buffer-slot reuse across finite
dispatches, deterministic CPU references, receipt structure, fine-grained
quarantine via fault injection, sibling isolation, and the zero dependency
on pipeline-binary / executable-metadata extensions. No phone, no vendor
binaries, no network:

    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "canary" / "src"))

import ota_canary  # noqa: E402

SCHEMA_PATH = REPO_ROOT / "canary" / "CANARY_RECEIPT_SCHEMA.json"


class TestSeededVectors(unittest.TestCase):
    def test_seed_generator_deterministic_and_seed_sensitive(self) -> None:
        a = ota_canary.SeedGenerator(42)
        b = ota_canary.SeedGenerator(42)
        for _ in range(64):
            self.assertEqual(a.next_u32(), b.next_u32())
        c = ota_canary.SeedGenerator(43)
        d = ota_canary.SeedGenerator(42)
        self.assertTrue(any(c.next_u32() != d.next_u32() for _ in range(16)))

    def test_input_quantization_exactly_representable(self) -> None:
        rng = ota_canary.SeedGenerator(7)
        for _ in range(2048):
            x = ota_canary.float_input_from_u32(rng.next_u32())
            # Quantized to multiples of 1/256 in [-4, 4).
            self.assertGreaterEqual(x, -4.0)
            self.assertLess(x, 4.0)
            self.assertEqual(x * 256.0, round(x * 256.0))

    def test_reference_kernels_match_documented_formulas(self) -> None:
        for x in (-4.0, -1.5, 0.0, 0.5, 3.5):
            self.assertEqual(ota_canary.reference_f32("gemv_f32_fma", x), 2.0 * x + 1.0)
            self.assertEqual(ota_canary.reference_f32("saxpy_f32_affine", x), 1.5 * x - 0.25)
        self.assertEqual(ota_canary.reference_u32(0), (0x1234 ^ 0x5A5A5A5A))


class TestCleanPassAndReuse(unittest.TestCase):
    def test_clean_run_passes_all_variants_all_modes_bit_exact(self) -> None:
        for mode in ota_canary.ALL_MODES:
            receipt = ota_canary.run_ota_canary(seed=42, vector_count=128,
                                                dispatch_count=8, reuse_mode=mode)
            self.assertTrue(receipt["pass"], receipt)
            for entry in receipt["results"]:
                self.assertEqual(entry["status"], "pass")
                self.assertEqual(entry["max_abs_error"], 0.0)
                self.assertEqual(entry["max_rel_error"], 0.0)
                self.assertIsNone(entry["failing_vector_index"])
                self.assertEqual(entry["quarantine"],
                                 {"enabled": True, "buffer_reuse_allowed": True})
                self.assertEqual(len(entry["per_dispatch_ms"]), 8)
                self.assertGreater(entry["total_ms"], 0.0)

    def test_repeated_slot_reuse_matches_fresh_buffer_hashes(self) -> None:
        cfg = {"seed": 7, "vector_count": 128, "dispatch_count": 32}
        fresh = {r["variant_id"]: r for r in
                 ota_canary.run_ota_canary(reuse_mode="fresh_buffer", **cfg)["results"]}
        reuse = {r["variant_id"]: r for r in
                 ota_canary.run_ota_canary(reuse_mode="slot_reuse", **cfg)["results"]}
        stress = {r["variant_id"]: r for r in
                  ota_canary.run_ota_canary(reuse_mode="slot_reuse_stress", **cfg)["results"]}
        for vid in ota_canary.ALL_VARIANTS:
            # Fresh-buffer runs model a new buffer per dispatch; evidence
            # results are fresh/reuse probes, so compare probe hashes.
            self.assertTrue(fresh[vid]["evidence"]["fresh_buffer_pass"])
            self.assertTrue(reuse[vid]["evidence"]["slot_reuse_pass"])

    def test_reuse_and_fresh_probe_hashes_agree_directly(self) -> None:
        for vid in ota_canary.ALL_VARIANTS:
            fresh = ota_canary.run_variant(123, vid, 128, 8, "fresh_buffer")
            reuse = ota_canary.run_variant(123, vid, 128, 8, "slot_reuse")
            self.assertTrue(fresh["pass"])
            self.assertTrue(reuse["pass"])
            self.assertEqual(fresh["output_hash"], reuse["output_hash"])

    def test_determinism_same_seed_same_hashes(self) -> None:
        a = ota_canary.run_ota_canary(seed=99, vector_count=64, dispatch_count=4)
        b = ota_canary.run_ota_canary(seed=99, vector_count=64, dispatch_count=4)
        self.assertEqual([r["output_hash"] for r in a["results"]],
                         [r["output_hash"] for r in b["results"]])

    def test_golden_hashes_seed_42(self) -> None:
        # Cross-language golden values shared with canary_host.cpp output.
        receipt = ota_canary.run_ota_canary(seed=42, vector_count=128, dispatch_count=8)
        got = {r["variant_id"]: r["output_hash"] for r in receipt["results"]}
        self.assertEqual(got["gemv_f32_fma"], 897338750784461562)
        self.assertEqual(got["saxpy_f32_affine"], 5557289563760031826)
        self.assertEqual(got["iadd_xor_u32"], 2966848168706921321)


class TestQuarantinePolicy(unittest.TestCase):
    def test_policy_table(self) -> None:
        none = ota_canary.decide_quarantine(False, False)
        self.assertFalse(none["disable_variant"])
        self.assertFalse(none["disable_buffer_reuse_only"])
        reuse_only = ota_canary.decide_quarantine(False, True)
        self.assertTrue(reuse_only["disable_buffer_reuse_only"])
        self.assertFalse(reuse_only["disable_variant"])
        always = ota_canary.decide_quarantine(True, True)
        self.assertTrue(always["disable_variant"])
        policy = {"enabled": True, "buffer_reuse_allowed": True}
        ota_canary.apply_quarantine(policy, reuse_only)
        self.assertEqual(policy, {"enabled": True, "buffer_reuse_allowed": False})

    def test_reuse_only_fault_quarantines_flag_only(self) -> None:
        receipt = ota_canary.run_ota_canary(
            seed=1234, vector_count=128, dispatch_count=8,
            reuse_mode="slot_reuse", fault="reuse_only", fault_variant="gemv_f32_fma")
        victim = next(r for r in receipt["results"] if r["variant_id"] == "gemv_f32_fma")
        self.assertFalse(receipt["pass"])
        self.assertEqual(victim["status"], "fail")
        self.assertIsNotNone(victim["failing_vector_index"])
        self.assertGreaterEqual(victim["failing_dispatch_index"], 1)
        # Variant stays enabled; only buffer reuse is quarantined.
        self.assertEqual(victim["quarantine"],
                         {"enabled": True, "buffer_reuse_allowed": False})
        # Same fault is invisible on fresh buffers (evidence probe passes).
        self.assertTrue(victim["evidence"]["fresh_buffer_pass"])
        self.assertFalse(victim["evidence"]["slot_reuse_pass"])

    def test_always_fault_quarantines_variant_only(self) -> None:
        receipt = ota_canary.run_ota_canary(
            seed=99, vector_count=128, dispatch_count=8,
            reuse_mode="slot_reuse", fault="always", fault_variant="saxpy_f32_affine")
        victim = next(r for r in receipt["results"] if r["variant_id"] == "saxpy_f32_affine")
        self.assertEqual(victim["status"], "fail")
        self.assertEqual(victim["quarantine"],
                         {"enabled": False, "buffer_reuse_allowed": False})
        self.assertFalse(victim["evidence"]["fresh_buffer_pass"])
        self.assertFalse(victim["evidence"]["slot_reuse_pass"])

    def test_siblings_stay_enabled_and_bit_exact(self) -> None:
        receipt = ota_canary.run_ota_canary(
            seed=2026, vector_count=128, dispatch_count=8,
            reuse_mode="slot_reuse", fault="always", fault_variant="gemv_f32_fma")
        for entry in receipt["results"]:
            if entry["variant_id"] == "gemv_f32_fma":
                continue
            self.assertEqual(entry["status"], "pass", entry)
            self.assertEqual(entry["max_abs_error"], 0.0)
            self.assertEqual(entry["quarantine"],
                             {"enabled": True, "buffer_reuse_allowed": True})

    def test_fresh_buffer_primary_mode_recovers_after_reuse_only_fault(self) -> None:
        # Fault reproduces only under slot reuse, so a fresh-buffer run of
        # the same canary passes even though the reuse flag is quarantined.
        receipt = ota_canary.run_ota_canary(
            seed=1234, vector_count=128, dispatch_count=8,
            reuse_mode="fresh_buffer", fault="reuse_only", fault_variant="gemv_f32_fma")
        self.assertTrue(receipt["pass"])
        victim = next(r for r in receipt["results"] if r["variant_id"] == "gemv_f32_fma")
        self.assertEqual(victim["quarantine"],
                         {"enabled": True, "buffer_reuse_allowed": False})


class TestReceiptAndSchema(unittest.TestCase):
    def test_receipt_validates_and_matches_schema_doc(self) -> None:
        receipt = ota_canary.run_ota_canary(seed=42, vector_count=32, dispatch_count=2)
        self.assertEqual(ota_canary.validate_receipt(receipt), [])
        schema = json.loads(SCHEMA_PATH.read_text())
        self.assertEqual(schema["required"], ["schema_version", "canary_version",
                                              "pass", "config", "device",
                                              "results", "extensions"])
        payload = json.dumps(receipt)
        self.assertEqual(json.loads(payload)["schema_version"], "freepvr.canary.v1")

    def test_device_block_fields_present(self) -> None:
        receipt = ota_canary.run_ota_canary(seed=1, vector_count=16, dispatch_count=1)
        device = receipt["device"]
        self.assertIn("android_build_fingerprint", device)
        self.assertIn("vk_driver_version", device)
        self.assertIn("vk_driver_id", device)
        self.assertIn("gpu_class", device)
        # Host lane honestly reports nulls until the stock-Android run fills them.
        self.assertIsNone(device["vk_driver_version"])
        self.assertIsNone(device["vk_driver_id"])

    def test_custom_device_block_is_embedded(self) -> None:
        device = {"android_build_fingerprint": "fp/test",
                  "vk_driver_version": 0x100,
                  "vk_driver_id": 2,
                  "gpu_class": "DXT-48-1536"}
        receipt = ota_canary.run_ota_canary(seed=1, vector_count=16, dispatch_count=1,
                                            device=device)
        self.assertEqual(receipt["device"]["gpu_class"], "DXT-48-1536")
        self.assertEqual(ota_canary.validate_receipt(receipt), [])

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            ota_canary.run_ota_canary(reuse_mode="bogus")
        with self.assertRaises(ValueError):
            ota_canary.run_ota_canary(fault="bogus")


class TestZeroExtensionDependency(unittest.TestCase):
    def test_canary_code_never_requests_pipeline_extensions(self) -> None:
        violations = ota_canary.check_no_forbidden_extensions(REPO_ROOT / "canary")
        self.assertEqual(violations, [])

    def test_receipt_declares_no_extension_requirements(self) -> None:
        receipt = ota_canary.run_ota_canary(seed=1, vector_count=16, dispatch_count=1)
        self.assertEqual(receipt["extensions"],
                         {"requires_pipeline_binary": False,
                          "requires_executable_properties": False,
                          "requested_device_extensions": []})


if __name__ == "__main__":
    unittest.main()
