#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Adversarial fuzzing / fail-closed tests for the DXT/CXTP OTA canary.

Every malformed input below must be rejected fail-closed (ValueError on the
API, exit 2 on the CLIs) or produce a failing verdict -- never a vacuous
pass, never a crash, never an invalid-JSON receipt. No phone, no vendor
binaries, no network:

    python3 -m unittest tests.test_ota_canary_adversarial -v
"""

from __future__ import annotations

import copy
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "canary" / "src"))

import ota_canary  # noqa: E402

PY_CLI = REPO_ROOT / "canary" / "src" / "ota_canary.py"
VALID_DEVICE_JSON = (
    '{"android_build_fingerprint":"fp/adversarial-test",'
    '"android_sdk":33,"vk_driver_version":123,"vk_driver_id":2,'
    '"vk_driver_name":"TestDriver","gpu_class":"DXT-48-1536",'
    '"device_name":"TestDevice"}'
)


def _raise_constant(value: str):  # strict JSON parse: reject NaN/Infinity
    raise ValueError(f"invalid JSON constant: {value}")


def strict_loads(text: str):
    return json.loads(text, parse_constant=_raise_constant)


def run_cli(args, timeout=60):
    proc = subprocess.run(
        [sys.executable, str(PY_CLI), *args],
        capture_output=True, text=True, timeout=timeout, cwd=str(REPO_ROOT),
    )
    return proc.returncode, proc.stdout, proc.stderr


class TestApiInputFuzz(unittest.TestCase):
    """Malformed API inputs raise ValueError; valid boundary inputs work."""

    def test_bad_vector_counts_raise(self):
        for bad in (0, -1, -100, ota_canary.MAX_VECTORS + 1, 2**31,
                    "128", 12.5, None, True):
            with self.subTest(vector_count=bad):
                with self.assertRaises(ValueError):
                    ota_canary.run_ota_canary(seed=42, vector_count=bad,
                                              dispatch_count=2)

    def test_bad_dispatch_counts_raise(self):
        for bad in (0, -1, ota_canary.MAX_DISPATCHES + 1, 10**9,
                    "2", 2.0, None, False):
            with self.subTest(dispatch_count=bad):
                with self.assertRaises(ValueError):
                    ota_canary.run_ota_canary(seed=42, vector_count=16,
                                              dispatch_count=bad)

    def test_bad_seeds_raise(self):
        for bad in (-1, -(2**63), 2**64, 2**100, "42", None, 4.2, True, 1.0):
            with self.subTest(seed=bad):
                with self.assertRaises(ValueError):
                    ota_canary.run_ota_canary(seed=bad, vector_count=16,
                                              dispatch_count=1)

    def test_bad_enums_raise(self):
        with self.assertRaises(ValueError):
            ota_canary.run_ota_canary(reuse_mode="bogus")
        with self.assertRaises(ValueError):
            ota_canary.run_ota_canary(reuse_mode="")
        with self.assertRaises(ValueError):
            ota_canary.run_ota_canary(fault="bogus")
        with self.assertRaises(ValueError):
            ota_canary.run_ota_canary(fault="NONE")
        with self.assertRaises(ValueError):
            ota_canary.run_ota_canary(fault_variant="GEMV_F32_FMA")
        with self.assertRaises(ValueError):
            ota_canary.run_ota_canary(fault_variant="gemv_f32_fma ")
        with self.assertRaises(ValueError):
            ota_canary.run_variant(42, "nope", 16, 2, "slot_reuse")
        with self.assertRaises(ValueError):
            ota_canary.run_variant(42, "gemv_f32_fma", 16, 2, "bogus")
        with self.assertRaises(ValueError):
            ota_canary.run_variant(42, "gemv_f32_fma", 16, 2, "slot_reuse",
                                   "bogus-fault")

    def test_bad_device_types_raise(self):
        for bad in ([1, 2], "x", 42, True, 3.5):
            with self.subTest(device=bad):
                with self.assertRaises(ValueError):
                    ota_canary.run_ota_canary(device=bad)

    def test_valid_boundaries_still_pass(self):
        for seed in (0, 1, 2**64 - 1):
            receipt = ota_canary.run_ota_canary(seed=seed, vector_count=1,
                                                dispatch_count=1)
            self.assertTrue(receipt["pass"], receipt)
            self.assertEqual(ota_canary.validate_receipt(receipt), [])
        receipt = ota_canary.run_ota_canary(seed=42, vector_count=1024,
                                            dispatch_count=2)
        self.assertTrue(receipt["pass"], receipt)

    def test_slot_pool_extremes_never_crash(self):
        # 0/negative clamp like the C++ engine; huge clamps to MAX_SLOT_POOL.
        for pool in (0, -7, 10**9, 2**40):
            with self.subTest(slot_pool_size=pool):
                result = ota_canary.run_variant(42, "gemv_f32_fma", 16, 2,
                                                "slot_reuse", "none",
                                                "gemv_f32_fma", 1, pool)
                self.assertTrue(result["pass"])
        with self.assertRaises(ValueError):
            ota_canary.run_variant(42, "gemv_f32_fma", 16, 2, "slot_reuse",
                                   "none", "gemv_f32_fma", 1, "2")


class TestToleranceHelper(unittest.TestCase):
    """The comparison predicate is fail-closed on NaN/Inf."""

    def test_combined_tolerance_semantics(self):
        h = ota_canary._error_exceeds_tolerance
        self.assertFalse(h(0.0, 0.0))
        self.assertFalse(h(1e-5, 1e-5))          # exactly at tolerance passes
        self.assertFalse(h(2e-5, 0.0))           # one side within tolerance
        self.assertFalse(h(0.0, 2e-5))
        self.assertTrue(h(2e-5, 2e-5))           # both over -> fail
        self.assertFalse(h(0.0, 0.0, 0.0, 0.0))  # zero error passes zero tol
        self.assertTrue(h(1e-9, 1e-9, 0.0, 0.0))

    def test_nan_inf_always_exceed(self):
        h = ota_canary._error_exceeds_tolerance
        nan = float("nan")
        inf = float("inf")
        self.assertTrue(h(nan, nan))
        self.assertTrue(h(nan, 0.0))
        self.assertTrue(h(0.0, nan))
        self.assertTrue(h(inf, inf))
        self.assertTrue(h(inf, 0.0))
        self.assertTrue(h(0.0, 0.0, nan, nan))   # NaN tolerance fails closed

    def test_sentinel_is_finite(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            sentinel = ota_canary._finite_or_sentinel(bad)
            self.assertTrue(math.isfinite(sentinel))
            self.assertGreater(sentinel, 0.0)
        self.assertEqual(ota_canary._finite_or_sentinel(0.0), 0.0)
        self.assertEqual(ota_canary._finite_or_sentinel(3.25), 3.25)


class TestNonFiniteOutputEndToEnd(unittest.TestCase):
    """A dispatch output that decodes to NaN/Inf must FAIL, not pass."""

    def _run_with_broken_decode(self, broken):
        original = ota_canary._u32_to_f32
        ota_canary._u32_to_f32 = lambda bits: broken
        try:
            return ota_canary.run_ota_canary(seed=42, vector_count=16,
                                             dispatch_count=2)
        finally:
            ota_canary._u32_to_f32 = original

    def test_nan_output_fails_with_valid_receipt(self):
        # The broken decode only reaches float variants; the integer
        # variant stays bit-exact, so the top-level verdict fails while
        # the integer entry correctly keeps passing.
        receipt = self._run_with_broken_decode(float("nan"))
        self.assertFalse(receipt["pass"])
        for entry in receipt["results"]:
            self.assertTrue(math.isfinite(entry["max_abs_error"]))
            self.assertTrue(math.isfinite(entry["max_rel_error"]))
            if entry["variant_id"] in ota_canary.FLOAT_VARIANTS:
                self.assertEqual(entry["status"], "fail")
            else:
                self.assertEqual(entry["status"], "pass")
        self.assertEqual(ota_canary.validate_receipt(receipt), [])
        # Must serialize as strict JSON (no NaN tokens).
        text = json.dumps(receipt, allow_nan=False)
        strict_loads(text)

    def test_inf_output_fails_with_valid_receipt(self):
        receipt = self._run_with_broken_decode(float("inf"))
        self.assertFalse(receipt["pass"])
        by_variant = {e["variant_id"]: e for e in receipt["results"]}
        self.assertEqual(by_variant["gemv_f32_fma"]["status"], "fail")
        self.assertEqual(ota_canary.validate_receipt(receipt), [])
        strict_loads(json.dumps(receipt, allow_nan=False))

    def test_single_nan_vector_fails_run(self):
        original = ota_canary._u32_to_f32
        calls = {"n": 0}

        def located(bits):
            calls["n"] += 1
            if calls["n"] == 50:  # NaN for exactly one decoded vector
                return float("nan")
            return original(bits)

        ota_canary._u32_to_f32 = located
        try:
            result = ota_canary.run_variant(42, "gemv_f32_fma", 32, 2,
                                            "slot_reuse")
        finally:
            ota_canary._u32_to_f32 = original
        self.assertGreater(calls["n"], 50)
        self.assertEqual(result["status"], "fail")
        self.assertFalse(result["pass"])
        self.assertTrue(math.isfinite(result["max_abs_error"]))
        self.assertIsNotNone(result["failing_vector_index"])


class TestReceiptTamperBattery(unittest.TestCase):
    """Tampered / truncated receipts never validate."""

    def setUp(self):
        self.clean = ota_canary.run_ota_canary(seed=42, vector_count=16,
                                               dispatch_count=2)
        self.faulted = ota_canary.run_ota_canary(
            seed=42, vector_count=16, dispatch_count=2, fault="always",
            fault_variant="gemv_f32_fma")
        self.assertEqual(ota_canary.validate_receipt(self.clean), [])
        self.assertEqual(ota_canary.validate_receipt(self.faulted), [])

    def assert_invalid(self, receipt):
        self.assertNotEqual(ota_canary.validate_receipt(receipt), [],
                            f"tampered receipt validated: {receipt}")

    def test_flipped_top_level_pass(self):
        r = copy.deepcopy(self.clean)
        r["pass"] = False
        self.assert_invalid(r)
        r = copy.deepcopy(self.faulted)
        r["pass"] = True
        self.assert_invalid(r)
        r = copy.deepcopy(self.clean)
        r["pass"] = "true"
        self.assert_invalid(r)

    def test_missing_duplicate_unknown_variants(self):
        r = copy.deepcopy(self.clean)
        r["results"] = r["results"][:2]
        self.assert_invalid(r)
        r = copy.deepcopy(self.clean)
        r["results"][2] = copy.deepcopy(r["results"][1])
        self.assert_invalid(r)
        r = copy.deepcopy(self.clean)
        r["results"][0]["variant_id"] = "unknown_variant"
        self.assert_invalid(r)
        r = copy.deepcopy(self.clean)
        r["results"] = []
        self.assert_invalid(r)

    def test_bad_metric_values(self):
        for key, bad in (
                ("max_abs_error", float("nan")), ("max_abs_error", float("inf")),
                ("max_abs_error", -1.0), ("max_abs_error", "x"),
                ("max_abs_error", True), ("max_rel_error", float("nan")),
                ("max_rel_error", -0.5), ("total_ms", -1.0),
                ("total_ms", float("nan"))):
            r = copy.deepcopy(self.clean)
            r["results"][0][key] = bad
            self.assert_invalid(r)

    def test_missing_result_keys(self):
        for key in ("variant_id", "buffer_reuse_mode", "status",
                    "max_abs_error", "max_rel_error", "per_dispatch_ms",
                    "total_ms", "quarantine", "failing_vector_index"):
            r = copy.deepcopy(self.clean)
            del r["results"][0][key]
            self.assert_invalid(r)

    def test_bad_status_values(self):
        for bad in ("PASS", "error", "", None, 0):
            r = copy.deepcopy(self.clean)
            r["results"][0]["status"] = bad
            self.assert_invalid(r)

    def test_verdict_index_inconsistency(self):
        # Passing entry claiming a failing vector.
        r = copy.deepcopy(self.clean)
        r["results"][0]["failing_vector_index"] = 0
        self.assert_invalid(r)
        # Passing entry with nonzero error.
        r = copy.deepcopy(self.clean)
        r["results"][0]["max_abs_error"] = 0.5
        self.assert_invalid(r)
        # Failing entry with no failing vector and zero error.
        r = copy.deepcopy(self.faulted)
        victim = next(e for e in r["results"] if e["variant_id"] == "gemv_f32_fma")
        victim["failing_vector_index"] = None
        victim["max_abs_error"] = 0.0
        self.assert_invalid(r)
        # Non-integer failing index.
        r = copy.deepcopy(self.faulted)
        victim = next(e for e in r["results"] if e["variant_id"] == "gemv_f32_fma")
        victim["failing_vector_index"] = "0"
        self.assert_invalid(r)

    def test_bad_per_dispatch_ms(self):
        r = copy.deepcopy(self.clean)
        r["results"][0]["per_dispatch_ms"] = [1.0]  # length != config count
        self.assert_invalid(r)
        r = copy.deepcopy(self.clean)
        r["results"][0]["per_dispatch_ms"] = [float("nan"), 1.0]
        self.assert_invalid(r)
        r = copy.deepcopy(self.clean)
        r["results"][0]["per_dispatch_ms"] = "nope"
        self.assert_invalid(r)
        r = copy.deepcopy(self.clean)
        r["results"][0]["per_dispatch_ms"] = [-1.0, 1.0]
        self.assert_invalid(r)

    def test_bad_quarantine(self):
        for bad in ({"enabled": "yes", "buffer_reuse_allowed": True},
                    {"enabled": True},
                    {"enabled": True, "buffer_reuse_allowed": 1},
                    [], None):
            r = copy.deepcopy(self.clean)
            r["results"][0]["quarantine"] = bad
            self.assert_invalid(r)

    def test_bad_config(self):
        for key, bad in (
                ("seed", -1), ("seed", "42"), ("seed", 2.5),
                ("vector_count", 0), ("vector_count", "128"),
                ("dispatch_count_per_variant", 0),
                ("buffer_reuse_mode", "bogus"),
                ("tolerance_abs", float("nan")), ("tolerance_rel", -1.0)):
            r = copy.deepcopy(self.clean)
            r["config"][key] = bad
            self.assert_invalid(r)
        r = copy.deepcopy(self.clean)
        del r["config"]["seed"]
        self.assert_invalid(r)

    def test_bad_device(self):
        r = copy.deepcopy(self.clean)
        del r["device"]["gpu_class"]
        self.assert_invalid(r)
        for key, bad in (
                ("vk_driver_version", "x"), ("vk_driver_id", 1.5),
                ("android_sdk", "33"), ("gpu_class", 123),
                ("android_build_fingerprint", 5)):
            r = copy.deepcopy(self.clean)
            r["device"][key] = bad
            self.assert_invalid(r)
        for bad in ([], "x", None, 42):
            r = copy.deepcopy(self.clean)
            r["device"] = bad
            self.assert_invalid(r)

    def test_bad_extensions_and_schema(self):
        r = copy.deepcopy(self.clean)
        r["extensions"]["requires_pipeline_binary"] = True
        self.assert_invalid(r)
        r = copy.deepcopy(self.clean)
        r["extensions"]["requested_device_extensions"] = ["something"]
        self.assert_invalid(r)
        r = copy.deepcopy(self.clean)
        r["schema_version"] = "other.schema.v9"
        self.assert_invalid(r)
        r = copy.deepcopy(self.clean)
        del r["extensions"]
        self.assert_invalid(r)

    def test_non_dict_receipts_rejected_not_crash(self):
        for bad in (None, [], "x", 42, True):
            self.assertNotEqual(ota_canary.validate_receipt(bad), [])


class TestPythonCliExitCodes(unittest.TestCase):
    """CLI exit-code contract: 0 pass / 1 fail / 2 usage / never crash."""

    def assert_usage_error(self, args):
        rc, _out, err = run_cli(args)
        self.assertEqual(rc, 2, f"args={args} rc={rc} err={err}")
        self.assertTrue(err.strip(), f"expected stderr for {args}")

    def assert_ok_or_fail(self, args, want_rc):
        rc, out, _err = run_cli(args)
        self.assertEqual(rc, want_rc, f"args={args}")
        receipt = strict_loads(out)
        self.assertEqual(ota_canary.validate_receipt(receipt), [])
        return receipt

    def test_bad_numeric_args_are_usage_errors(self):
        for args in (
                ["--vectors", "0"], ["--vectors=-3"], ["--vectors", "abc"],
                ["--dispatches", "0"], ["--dispatches=-1"],
                ["--seed=-1"], ["--seed=18446744073709551616"],
                ["--seed=12x"], ["--vectors", "12.5"],
                ["--vectors", str(ota_canary.MAX_VECTORS + 1)],
                ["--dispatches", "10001"], ["--vectors"],
                ["--unknown-flag"], ["--vectors", "1", "--vectors"]):
            self.assert_usage_error(args)

    def test_bad_enum_args_are_usage_errors(self):
        for args in (
                ["--reuse", "bogus"], ["--reuse", "FRESH_BUFFER"],
                ["--fault", "bogus"], ["--fault", "NONE"],
                ["--fault-variant", "bogus"]):
            self.assert_usage_error(args)

    def test_bad_device_json_is_usage_error_never_crash(self):
        for blob in ("", "not json", "{", "[1,2]", '"x"', "null",
                     '{"x":1}',
                     '{"android_build_fingerprint":"x","vk_driver_version":NaN,'
                     '"vk_driver_id":1,"gpu_class":"g"}',
                     '{"android_build_fingerprint":"x","vk_driver_version":1,'
                     '"vk_driver_id":Infinity,"gpu_class":"g"}',
                     '{"android_build_fingerprint":"x","vk_driver_version":1,'
                     '"vk_driver_id":1,"gpu_class":"g"',
                     "[" * 5000 + "]" * 5000,
                     '{"android_build_fingerprint":' + "[" * 5000 + "1" +
                     "]" * 5000 + ',"vk_driver_version":1,"vk_driver_id":1,'
                     '"gpu_class":"g"}'):
            self.assert_usage_error(["--device-json", blob])

    def test_valid_device_json_ok(self):
        receipt = self.assert_ok_or_fail(
            ["--vectors", "16", "--dispatches", "2",
             "--device-json", VALID_DEVICE_JSON], 0)
        self.assertEqual(receipt["device"]["gpu_class"], "DXT-48-1536")

    def test_clean_and_fault_exit_codes(self):
        self.assert_ok_or_fail(["--vectors", "16", "--dispatches", "2"], 0)
        self.assert_ok_or_fail(
            ["--vectors", "16", "--dispatches", "2", "--fault", "always"], 1)

    def test_out_path_hardening(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            target = tmp_path / "receipt.json"
            rc, _out, err = run_cli(["--vectors", "16", "--dispatches", "2",
                                     "--out", str(target)])
            self.assertEqual(rc, 0, err)
            receipt = strict_loads(target.read_text())
            self.assertEqual(ota_canary.validate_receipt(receipt), [])
            self.assert_usage_error(
                ["--out", str(tmp_path / "missing-dir" / "x.json")])
            self.assert_usage_error(["--out", ""])
            self.assert_usage_error(["--out", "../outside.json"])
            self.assert_usage_error(["--out", "a/../../b.json"])
            link = tmp_path / "link.json"
            link.symlink_to(target)
            self.assert_usage_error(["--out", str(link)])

    def test_out_cannot_escape_via_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            escape = Path(tmp) / "escape.json"
            args = ["--vectors", "16", "--dispatches", "1",
                    "--out", f"../{escape.name}"]
            rc, _out, _err = run_cli(args)
            self.assertEqual(rc, 2)
            self.assertFalse(escape.exists())


class TestPythonCliFuzz(unittest.TestCase):
    """Seeded mutation fuzz: no crash, no signal, strict-JSON on 0/1."""

    def test_device_json_mutations_never_crash(self):
        rng = random.Random(20260214)
        base = VALID_DEVICE_JSON
        for _ in range(60):
            mutated = list(base)
            for _ in range(rng.randint(1, 3)):
                pos = rng.randrange(len(mutated))
                mutated[pos] = chr(rng.randint(32, 126))
            rc, out, _err = run_cli(["--vectors", "8", "--dispatches", "1",
                                     "--device-json", "".join(mutated)])
            self.assertIn(rc, (0, 1, 2), mutated)
            if rc in (0, 1):
                receipt = strict_loads(out)
                self.assertEqual(ota_canary.validate_receipt(receipt), [])

    def test_numeric_arg_mutations_are_usage_errors(self):
        bad_values = ["0", "-1", "1e3", "0x10", "--",
                      "999999999999999999999999999"]
        for value in bad_values:
            for flag in ("--vectors", "--dispatches"):
                rc, _out, _err = run_cli([flag, value, "--dispatches", "1"]
                                         if flag == "--vectors"
                                         else ["--vectors", "8", flag, value])
                self.assertEqual(rc, 2, f"{flag} {value!r}")
            rc, _out, _err = run_cli(["--seed", value, "--vectors", "8",
                                      "--dispatches", "1"])
            self.assertIn(rc, (0, 2), f"seed {value!r}")

    def test_whitespace_or_signed_ints_are_deterministic(self):
        # Python int() accepts surrounding whitespace and a leading '+';
        # the accepted values are exact, so the run is deterministic.
        for value in (" 16", "16 ", "+16"):
            rc, _out, _err = run_cli(["--vectors", value, "--dispatches", "1"])
            self.assertEqual(rc, 0, f"vectors {value!r}")
            rc, _out, _err = run_cli(["--seed", value, "--vectors", "8",
                                      "--dispatches", "1"])
            self.assertEqual(rc, 0, f"seed {value!r}")


@unittest.skipUnless(shutil.which("c++"),
                     "c++ compiler required for the host-binary battery")
class TestCppCliHardening(unittest.TestCase):
    """End-to-end exit-code battery against the compiled C++ host."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="canary_adv_host_")
        cls.binary = Path(cls.tmp) / "ota_canary_host"
        proc = subprocess.run(
            ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
             "-I", str(REPO_ROOT / "canary" / "include"),
             "-o", str(cls.binary),
             str(REPO_ROOT / "canary" / "src" / "canary_host.cpp")],
            capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            shutil.rmtree(cls.tmp, ignore_errors=True)
            raise unittest.SkipTest(f"host build failed: {proc.stderr[:500]}")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_host(self, args, timeout=60):
        proc = subprocess.run(
            [str(self.binary), *args], capture_output=True, text=True,
            timeout=timeout, cwd=str(REPO_ROOT))
        return proc.returncode, proc.stdout, proc.stderr

    def assert_usage_error(self, args):
        rc, _out, err = self.run_host(args)
        self.assertEqual(rc, 2, f"args={args} rc={rc} err={err}")
        self.assertTrue(err.strip())

    def test_bad_numeric_args(self):
        for args in (
                ["--vectors", "0"], ["--vectors", "-1"], ["--vectors", "abc"],
                ["--vectors", "12x"], ["--vectors", " 12"],
                ["--vectors", "2147483648"], ["--vectors", "1000001"],
                ["--dispatches", "0"], ["--dispatches", "-5"],
                ["--dispatches", "10001"], ["--seed", "-1"],
                ["--seed", "18446744073709551616"], ["--vectors"],
                ["--unknown-flag"]):
            self.assert_usage_error(args)

    def test_bad_enums_and_device_json(self):
        for args in (
                ["--reuse", "bogus"], ["--fault", "bogus"],
                ["--fault-variant", "bogus"],
                ["--device-json", "not json"], ["--device-json", ""],
                ["--device-json", '{"x":1}'], ["--device-json", "[1]"],
                ["--device-json", '{"android_build_fingerprint":"x"}']):
            self.assert_usage_error(args)

    def test_clean_fault_and_out(self):
        rc, out, _err = self.run_host(["--vectors", "32", "--dispatches", "2"])
        self.assertEqual(rc, 0)
        receipt = strict_loads(out)
        self.assertEqual(ota_canary.validate_receipt(receipt), [])
        rc, out, _err = self.run_host(["--vectors", "32", "--dispatches", "2",
                                       "--fault", "always"])
        self.assertEqual(rc, 1)
        self.assertEqual(ota_canary.validate_receipt(strict_loads(out)), [])
        rc, _out, _err = self.run_host(
            ["--vectors", "32", "--dispatches", "2", "--fault", "none"])
        self.assertEqual(rc, 0)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "receipt.json"
            rc, _out, err = self.run_host(
                ["--vectors", "16", "--dispatches", "1", "--out", str(target)])
            self.assertEqual(rc, 0, err)
            self.assertEqual(ota_canary.validate_receipt(
                strict_loads(target.read_text())), [])

    def test_out_path_hardening(self):
        self.assert_usage_error(["--out", "../outside.json"])
        self.assert_usage_error(["--out", "a/../b.json"])
        self.assert_usage_error(["--out", ""])
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "real.json"
            target.write_text("PRE-EXISTING")
            link = Path(tmp) / "link.json"
            link.symlink_to(target)
            self.assert_usage_error(["--out", str(link)])
            self.assertEqual(target.read_text(), "PRE-EXISTING")
            self.assert_usage_error(["--out", str(Path(tmp) / "missing" / "x.json")])


if __name__ == "__main__":
    unittest.main()
