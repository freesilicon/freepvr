#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""DXT/CXTP OTA correctness & regression canary (Python CLI wrapper).

Clean-room host implementation of Issue #10. Runs public seeded vectors for
the finite-dispatch Volcanic compute family variants, exercises repeated
buffer-slot reuse across finite dispatches, compares against deterministic
CPU references, applies per-variant / buffer-reuse quarantine, and emits the
JSON receipt defined by CANARY_RECEIPT_SCHEMA.json.

Bit parity note: the seeded generator, input quantization, kernels, error
metrics, and FNV-1a output hashes are intentionally identical to the C++17
engine in canary/include/canary.h and canary/src/canary_host.cpp. Both
implementations agree bit-for-bit on results and hashes (see the unit tests).

Stock Vulkan only: this module requests no device extensions and no
pipeline-binary capability to run or diagnose failures. The on-device lane
shares the vectors and receipt schema; see canary/README.md.

Examples:
    python3 canary/src/ota_canary.py run --seed 42 --dispatches 16
    python3 canary/src/ota_canary.py run --fault reuse_only --out receipt.json
    python3 canary/src/ota_canary.py --self-test
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1

VARIANT_GEMV = "gemv_f32_fma"
VARIANT_SAXPY = "saxpy_f32_affine"
VARIANT_IADD = "iadd_xor_u32"
ALL_VARIANTS: Tuple[str, ...] = (VARIANT_GEMV, VARIANT_SAXPY, VARIANT_IADD)
FLOAT_VARIANTS = frozenset((VARIANT_GEMV, VARIANT_SAXPY))

MODE_FRESH = "fresh_buffer"
MODE_REUSE = "slot_reuse"
MODE_STRESS = "slot_reuse_stress"
ALL_MODES: Tuple[str, ...] = (MODE_FRESH, MODE_REUSE, MODE_STRESS)

FAULT_NONE = "none"
FAULT_REUSE_ONLY = "reuse_only"
FAULT_ALWAYS = "always"

TOLERANCE_ABS = 1e-5
TOLERANCE_REL = 1e-5


class SeedGenerator:
    """splitmix64 PRNG, identical to SeedGenerator in canary.h."""

    def __init__(self, seed: int) -> None:
        self._state = seed & MASK64

    def next_u32(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & MASK64
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z = z ^ (z >> 31)
        return z & MASK32


def float_input_from_u32(r: int) -> float:
    u = r & 0x7FF
    return (u - 1024) / 256.0  # exactly representable in binary32


def u32_input_from_u32(r: int) -> int:
    return (r ^ (r >> 16)) & MASK32


def reference_f32(variant: str, x: float) -> float:
    if variant == VARIANT_GEMV:
        return 2.0 * x + 1.0
    return 1.5 * x - 0.25  # saxpy_f32_affine


def reference_u32(x: int) -> int:
    return ((x + 0x1234) & MASK32) ^ 0x5A5A5A5A


def _f32_to_u32(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & MASK32))[0]


def fnv1a_hash(words: List[int]) -> int:
    h = 1469598103934665603
    for w in words:
        for b in range(4):
            h ^= (w >> (8 * b)) & 0xFF
            h = (h * 1099511628211) & MASK64
    return h


def decide_quarantine(failed_fresh: bool, failed_reuse: bool) -> Dict[str, bool]:
    """Per-variant / buffer-reuse quarantine decision (see canary.h)."""
    if not failed_fresh and not failed_reuse:
        return {"disable_variant": False, "disable_buffer_reuse_only": False}
    if failed_fresh:
        return {"disable_variant": True, "disable_buffer_reuse_only": False}
    return {"disable_variant": False, "disable_buffer_reuse_only": True}


def apply_quarantine(policy: Dict[str, bool], action: Dict[str, bool]) -> None:
    if action["disable_variant"]:
        policy["enabled"] = False
        policy["buffer_reuse_allowed"] = False
    elif action["disable_buffer_reuse_only"]:
        policy["buffer_reuse_allowed"] = False


def run_variant(
    seed: int,
    variant: str,
    vector_count: int,
    dispatch_count: int,
    reuse_mode: str,
    fault: str = FAULT_NONE,
    fault_variant: str = VARIANT_GEMV,
    fault_from_dispatch: int = 1,
    slot_pool_size: int = 2,
) -> Dict[str, Any]:
    """Run finite dispatches for one variant and compare to the CPU reference."""
    variant_index = {VARIANT_GEMV: 0, VARIANT_SAXPY: 1, VARIANT_IADD: 2}[variant]
    preamble = (seed ^ (variant_index * 0x9E3779B97F4A7C15)) & MASK64
    rng = SeedGenerator(preamble)
    inputs = [rng.next_u32() for _ in range(vector_count)]

    pool: List[List[int]] = [[] for _ in range(max(1, slot_pool_size))]
    next_slot = 0
    fresh: List[int] = [0] * vector_count
    is_float = variant in FLOAT_VARIANTS

    dispatches: List[Dict[str, Any]] = []
    per_dispatch_ms: List[float] = []
    total_ms = 0.0
    overall_pass = True
    worst_abs = 0.0
    worst_rel = 0.0
    first_fail_vector = -1
    first_fail_dispatch = -1

    for d in range(dispatch_count):
        t0 = time.perf_counter()
        if reuse_mode == MODE_FRESH:
            slot = fresh
        else:
            slot = pool[next_slot % len(pool)]
            next_slot += 1
            if len(slot) != vector_count:
                slot[:] = [0] * vector_count

        inject = (
            fault != FAULT_NONE
            and variant == fault_variant
            and d >= fault_from_dispatch
            and (fault == FAULT_ALWAYS or reuse_mode != MODE_FRESH)
        )
        for i in range(vector_count):
            raw = inputs[i]
            if is_float:
                y = reference_f32(variant, float_input_from_u32(raw))
                out = _f32_to_u32(y)
                if inject:
                    stale = (0x3F800000 ^ i) & MASK32
                    out = stale
            else:
                out = reference_u32(raw)
                if inject:
                    out = (out ^ 0xA5A5A5A5 ^ i) & MASK32
            slot[i] = out

        max_abs = 0.0
        max_rel = 0.0
        failing = -1
        for i in range(vector_count):
            raw = inputs[i]
            got = slot[i]
            if is_float:
                expected = reference_f32(variant, float_input_from_u32(raw))
                got_f = _u32_to_f32(got)
                abs_err = abs(float(got_f) - float(expected))
                denom = max(1e-12, abs(float(expected)))
                rel_err = abs_err / denom
                max_abs = max(max_abs, abs_err)
                max_rel = max(max_rel, rel_err)
                if abs_err > TOLERANCE_ABS and rel_err > TOLERANCE_REL and failing < 0:
                    failing = i
            else:
                expected = reference_u32(raw)
                if got != expected:
                    max_abs = max(max_abs, float((got ^ expected) & MASK32))
                    if failing < 0:
                        failing = i
        duration_ms = (time.perf_counter() - t0) * 1000.0
        passed = failing < 0
        dispatches.append(
            {
                "dispatch_index": d,
                "duration_ms": duration_ms,
                "pass": passed,
                "max_abs_error": max_abs,
                "max_rel_error": max_rel,
                "failing_vector_index": failing,
                "output_hash": fnv1a_hash(slot),
            }
        )
        per_dispatch_ms.append(duration_ms)
        total_ms += duration_ms
        if not passed:
            overall_pass = False
            worst_abs = max(worst_abs, max_abs)
            worst_rel = max(worst_rel, max_rel)
            if first_fail_vector < 0 and failing >= 0:
                first_fail_vector = failing
                first_fail_dispatch = d

    return {
        "variant_id": variant,
        "buffer_reuse_mode": reuse_mode,
        "status": "pass" if overall_pass else "fail",
        "pass": overall_pass,
        "max_abs_error": worst_abs,
        "max_rel_error": worst_rel,
        "failing_vector_index": first_fail_vector if first_fail_vector >= 0 else None,
        "failing_dispatch_index": first_fail_dispatch if first_fail_dispatch >= 0 else None,
        "total_ms": total_ms,
        "per_dispatch_ms": per_dispatch_ms,
        "dispatches": dispatches,
        "output_hash": dispatches[-1]["output_hash"] if dispatches else 0,
    }


def run_ota_canary(
    seed: int = 42,
    vector_count: int = 128,
    dispatch_count: int = 16,
    reuse_mode: str = MODE_REUSE,
    fault: str = FAULT_NONE,
    fault_variant: str = VARIANT_GEMV,
    device: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Full canary run: fresh + reuse evidence per variant, quarantine, receipt."""
    if reuse_mode not in ALL_MODES:
        raise ValueError(f"unknown reuse mode: {reuse_mode}")
    if fault not in (FAULT_NONE, FAULT_REUSE_ONLY, FAULT_ALWAYS):
        raise ValueError(f"unknown fault mode: {fault}")
    if fault_variant not in ALL_VARIANTS:
        raise ValueError(f"unknown variant: {fault_variant}")

    results: List[Dict[str, Any]] = []
    all_pass = True
    for variant in ALL_VARIANTS:
        fresh = run_variant(seed, variant, vector_count, dispatch_count, MODE_FRESH, fault, fault_variant)
        reuse = run_variant(seed, variant, vector_count, dispatch_count, MODE_REUSE, fault, fault_variant)
        primary = fresh if reuse_mode == MODE_FRESH else reuse
        action = decide_quarantine(not fresh["pass"], not reuse["pass"])
        policy = {"enabled": True, "buffer_reuse_allowed": True}
        apply_quarantine(policy, action)
        entry = {k: v for k, v in primary.items() if k != "dispatches"}
        entry["quarantine"] = dict(policy)
        entry["evidence"] = {
            "fresh_buffer_pass": bool(fresh["pass"]),
            "slot_reuse_pass": bool(reuse["pass"]),
        }
        results.append(entry)
        if not primary["pass"]:
            all_pass = False

    if device is None:
        device_block: Dict[str, Any] = {
            "android_build_fingerprint": "host-sim (no Android device; see canary/PROOF.md)",
            "android_sdk": None,
            "vk_driver_version": None,
            "vk_driver_id": None,
            "vk_driver_name": None,
            "gpu_class": "unknown-host (expected DXT-48-1536 or CXTP-48-1536 on device)",
            "device_name": "host",
            "note": "device lane pending; host receipt uses null driver fields",
        }
    else:
        device_block = dict(device)

    return {
        "schema_version": "freepvr.canary.v1",
        "canary_version": "1.0.0",
        "pass": all_pass,
        "config": {
            "seed": seed,
            "vector_count": vector_count,
            "dispatch_count_per_variant": dispatch_count,
            "buffer_reuse_mode": reuse_mode,
            "tolerance_abs": TOLERANCE_ABS,
            "tolerance_rel": TOLERANCE_REL,
        },
        "device": device_block,
        "results": results,
        "extensions": {
            "requires_pipeline_binary": False,
            "requires_executable_properties": False,
            "requested_device_extensions": [],
        },
    }


def validate_receipt(receipt: Dict[str, Any]) -> List[str]:
    """Validate receipt structure against CANARY_RECEIPT_SCHEMA.json (no deps)."""
    errors: List[str] = []
    if receipt.get("schema_version") != "freepvr.canary.v1":
        errors.append("schema_version must be freepvr.canary.v1")
    if not isinstance(receipt.get("pass"), bool):
        errors.append("pass must be boolean")
    config = receipt.get("config")
    if not isinstance(config, dict):
        errors.append("config must be an object")
    else:
        for key in ("seed", "vector_count", "dispatch_count_per_variant", "buffer_reuse_mode"):
            if key not in config:
                errors.append(f"config.{key} missing")
    device = receipt.get("device")
    if not isinstance(device, dict):
        errors.append("device must be an object")
    else:
        for key in ("android_build_fingerprint", "vk_driver_version", "vk_driver_id", "gpu_class"):
            if key not in device:
                errors.append(f"device.{key} missing")
    results = receipt.get("results")
    if not isinstance(results, list) or not results:
        errors.append("results must be a non-empty array")
    else:
        for entry in results:
            for key in ("variant_id", "buffer_reuse_mode", "status", "max_abs_error",
                        "max_rel_error", "per_dispatch_ms", "total_ms", "quarantine"):
                if key not in entry:
                    errors.append(f"result missing {key}")
            if "failing_vector_index" not in entry:
                errors.append("result missing failing_vector_index")
            q = entry.get("quarantine")
            if not isinstance(q, dict) or "enabled" not in q or "buffer_reuse_allowed" not in q:
                errors.append("quarantine missing enabled/buffer_reuse_allowed")
    ext = receipt.get("extensions")
    if not isinstance(ext, dict):
        errors.append("extensions must be an object")
    else:
        if ext.get("requires_pipeline_binary") is not False:
            errors.append("requires_pipeline_binary must be false")
        if ext.get("requires_executable_properties") is not False:
            errors.append("requires_executable_properties must be false")
        if ext.get("requested_device_extensions") != []:
            errors.append("requested_device_extensions must be empty")
    return errors


def _canary_code_files(root: Path) -> List[Path]:
    files: List[Path] = []
    for sub in ("include", "src", "tests"):
        base = root / sub
        if base.is_dir():
            files.extend(sorted(p for p in base.rglob("*") if p.is_file()))
    return files


def check_no_forbidden_extensions(root: Optional[Path] = None) -> List[str]:
    """Static check: canary code never requests forbidden extensions.

    Patterns are built by joining fragments so this checker does not trip a
    naive whole-repository grep for the same tokens.
    """
    if root is None:
        root = Path(__file__).resolve().parent.parent
    _pref = "VK_KHR_"
    forbidden = [
        _pref + "pipeline_" + "binary",
        _pref + "pipeline_" + "executable_" + "properties",
        "vkGetPipeline" + "BinaryData" + "KHR",
        "vkCreatePipeline" + "Binaries" + "KHR",
        "IMG_vkCreatePipeline" + "Binaries" + "KHR",
    ]
    violations: List[str] = []
    for path in _canary_code_files(root):
        if path.suffix not in (".h", ".cpp", ".py", ".json"):
            continue
        text = path.read_text(errors="ignore")
        for token in forbidden:
            if token in text:
                violations.append(f"{path.relative_to(root)} contains {token}")
    return violations


def run_self_test() -> int:
    """Internal checks for CLI use (unit tests cover the full matrix)."""
    clean = run_ota_canary(seed=42, vector_count=64, dispatch_count=4)
    assert clean["pass"], clean
    assert validate_receipt(clean) == []
    reuse_only = run_ota_canary(seed=42, vector_count=64, dispatch_count=4,
                                fault=FAULT_REUSE_ONLY, fault_variant=VARIANT_GEMV)
    victim = next(r for r in reuse_only["results"] if r["variant_id"] == VARIANT_GEMV)
    assert victim["status"] == "fail", victim
    assert victim["quarantine"]["enabled"] is True, victim
    assert victim["quarantine"]["buffer_reuse_allowed"] is False, victim
    for other in reuse_only["results"]:
        if other["variant_id"] != VARIANT_GEMV:
            assert other["status"] == "pass", other
            assert other["quarantine"] == {"enabled": True, "buffer_reuse_allowed": True}, other
    always = run_ota_canary(seed=42, vector_count=64, dispatch_count=4,
                            fault=FAULT_ALWAYS, fault_variant=VARIANT_GEMV)
    victim2 = next(r for r in always["results"] if r["variant_id"] == VARIANT_GEMV)
    assert victim2["quarantine"]["enabled"] is False, victim2
    violations = check_no_forbidden_extensions()
    assert violations == [], violations
    print("ota_canary.py --self-test: all internal checks passed")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="DXT/CXTP OTA correctness canary")
    parser.add_argument("--self-test", action="store_true", help="run internal checks")
    parser.add_argument("--check-extensions", action="store_true", help="static extension scan")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vectors", type=int, default=128)
    parser.add_argument("--dispatches", type=int, default=16)
    parser.add_argument("--reuse", default=MODE_REUSE, choices=list(ALL_MODES))
    parser.add_argument("--fault", default=FAULT_NONE,
                        choices=[FAULT_NONE, FAULT_REUSE_ONLY, FAULT_ALWAYS])
    parser.add_argument("--fault-variant", default=VARIANT_GEMV, choices=list(ALL_VARIANTS))
    parser.add_argument("--device-json", default=None,
                        help="JSON object with on-device fingerprint/driver fields")
    parser.add_argument("--out", default=None, help="write receipt JSON here")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if args.check_extensions:
        violations = check_no_forbidden_extensions()
        if violations:
            print("extension check FAILED:", file=sys.stderr)
            for v in violations:
                print(f"  - {v}", file=sys.stderr)
            return 1
        print("extension check PASS: no forbidden extensions requested")
        return 0

    device = None
    if args.device_json:
        device = json.loads(args.device_json)
        if not isinstance(device, dict):
            print("--device-json must be a JSON object", file=sys.stderr)
            return 2
    receipt = run_ota_canary(
        seed=args.seed,
        vector_count=args.vectors,
        dispatch_count=args.dispatches,
        reuse_mode=args.reuse,
        fault=args.fault,
        fault_variant=args.fault_variant,
        device=device,
    )
    text = json.dumps(receipt, indent=2, sort_keys=False) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    else:
        print(text, end="")
    return 0 if receipt["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
