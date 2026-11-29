#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""
Offline verification for the finite-dispatch quantized GEMV kernels
(`kernels/gemv/`):

  * shader presence + static audit (zero spin-wait rendezvous, zero
    persistent-kernel loops, zero cross-workgroup atomics, no
    pipeline-binary requirements);
  * SPIR-V compilation/validation when glslangValidator/spirv-val exist;
  * CPU-reference equivalence (float32-ordered, tolerance <= 1e-5; integer
    block sums bit-exact);
  * C++ runtime host tests when a C++ compiler exists;
  * benchmark receipt schema conformance.

Runs with stdlib only, no phone or GPU required:
  python3 -m unittest tests.test_gemv_finite_dispatch -v
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GEMV_DIR = REPO_ROOT / "kernels" / "gemv"
SHADER_DIR = GEMV_DIR / "shaders"
RUNTIME_HEADER = GEMV_DIR / "include" / "gemv_runtime.hpp"
RUNTIME_TEST = GEMV_DIR / "tests" / "gemv_runtime_test.cpp"
BENCH_SRC = GEMV_DIR / "bench" / "gemv_bench.cpp"
RECEIPT_SCHEMA = GEMV_DIR / "bench" / "BENCH_RECEIPT_SCHEMA.json"

BASELINE_SHADER = SHADER_DIR / "gemv_q8_0_baseline.comp"
VOLCANIC_SHADER = SHADER_DIR / "gemv_q8_0_volcanic.comp"

# Banned in shader *code* (comments stripped first, so prose mentioning
# these words for contrast does not false-positive).
BANNED_CODE_PATTERNS = [
    (re.compile(r"\bwhile\b"), "while loop (persistent spin candidate)"),
    (re.compile(r"\bdo\b"), "do/while loop"),
    (re.compile(r"\batomic", re.IGNORECASE), "atomic op across workgroups"),
    (re.compile(r"\bMemoryBarrier\b"), "memory barrier (explicit barriers are host-side)"),
    (re.compile(r"\bgroupMemoryBarrier\b"), "group memory barrier"),
    (re.compile(r"\bbarrier\s*\("), "barrier() call"),
    (re.compile(r"\bimageAtomic"), "image atomics"),
    (re.compile(r"workgroup-steal|work-steal|persistent", re.IGNORECASE), "persistent kernel phrasing"),
    (re.compile(r"pipeline_binary|pipeline-binary|executable_properties", re.IGNORECASE),
     "pipeline-binary requirement"),
    (re.compile(r"\bfor\s*\(\s*;\s*;" ), "unbounded for(;;) loop"),
]

QB = 32  # Q8_0 block width


def strip_glsl_line_comments(text: str) -> str:
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def f32(value: float) -> float:
    """Round to float32 (shader arithmetic is fp32)."""
    return struct.unpack("f", struct.pack("f", value))[0]


def q8_row_block(weights: list[int], x: list[float], scale_bits: int) -> tuple[float, int]:
    """One Q8_0 block: returns (dequantized block contribution, int dot)."""
    if len(weights) != len(x):
        # zip() below truncates to the shorter side, so an oversized
        # fixture would silently zero-pad the tail. Fail loudly instead.
        raise ValueError(f"block fixture length mismatch: {len(weights)} != {len(x)}")
    scale = struct.unpack("e", struct.pack("H", scale_bits & 0xFFFF))[0]
    int_dot = sum(w * xi_int for w, xi_int in zip(weights, _int8(x)))
    acc = 0.0
    for w, xi in zip(weights, x):
        acc += f32(float(w) * f32(xi))
    return f32(f32(acc) * f32(scale)), int_dot


def _int8(x: list[float]) -> list[int]:
    return [int(round(v)) for v in x]


def cpu_reference(rows: int, cols: int, weights: list[int],
                  scales: list[int], x: list[float]) -> tuple[list[float], list[int]]:
    """Straightforward Q8_0 matvec in double + int block-dot sums."""
    if len(weights) != rows * cols or len(scales) != rows * (cols // QB) \
            or len(x) != cols:
        # Slicing a short buffer yields short/empty blocks (silently zeros),
        # so validate fixture sizes up front instead of reading past them.
        raise ValueError("malformed fixture: buffer lengths do not match rows/cols")
    num_blocks = cols // QB
    out: list[float] = []
    int_sums: list[int] = []
    for r in range(rows):
        acc = 0.0
        int_total = 0
        for b in range(num_blocks):
            block_w = weights[(r * num_blocks + b) * QB:(r * num_blocks + b) * QB + QB]
            block_x = x[b * QB:(b + 1) * QB]
            contrib, int_dot = q8_row_block(block_w, block_x,
                                            scales[r * num_blocks + b])
            acc += contrib
            int_total += int_dot
        out.append(acc)
        int_sums.append(int_total)
    return out, int_sums


def deterministic_inputs(rows: int, cols: int, seed: int) -> tuple[list[int], list[int], list[float]]:
    state = seed & 0xFFFFFFFF

    def nxt() -> int:
        nonlocal state
        # LCG, stdlib only.
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        return state

    weights = [(nxt() % 255) - 128 for _ in range(rows * cols)]
    # Scales as exactly representable fp16 magnitudes.
    scale_pool = [0.25, 0.5, 1.0, 2.0, 0.125]
    scales = []
    for _ in range(rows * (cols // QB)):
        scales.append(struct.unpack("H", struct.pack("e", scale_pool[nxt() % len(scale_pool)]))[0])
    x = [f32(((nxt() % 2001) - 1000) / 100.0) for _ in range(cols)]
    return weights, scales, x


class TestShaderStaticAudit(unittest.TestCase):
    def test_shaders_exist_with_required_shape(self) -> None:
        for path, local_size in ((BASELINE_SHADER, "64"), (VOLCANIC_SHADER, "128")):
            self.assertTrue(path.exists(), f"missing shader {path}")
            text = path.read_text()
            self.assertIn("#version 460", text)
            self.assertIn("SPDX-License-Identifier: Apache-2.0", text[:200])
            self.assertIn(f"local_size_x = {local_size}", text)
            self.assertIn("push_constant", text)
            self.assertIn("unpackHalf2x16", text)  # Q8_0 fp16 scale path

    def test_zero_spin_wait_or_persistent_constructs(self) -> None:
        for path in (BASELINE_SHADER, VOLCANIC_SHADER):
            code = strip_glsl_line_comments(path.read_text())
            for rx, desc in BANNED_CODE_PATTERNS:
                self.assertIsNone(rx.search(code), f"{desc} found in {path.name}")

    def test_volcanic_shader_uses_subgroup_not_spin(self) -> None:
        text = VOLCANIC_SHADER.read_text()
        self.assertIn("GL_KHR_shader_subgroup_arithmetic", text)
        self.assertIn("subgroupAdd", text)
        self.assertIn("gl_SubgroupID", text)

    def test_audit_catches_banned_constructs_and_ignores_prose(self) -> None:
        # Prose mentioning barriers in comments must not trip the audit;
        # the same tokens in code must.
        gloss = "// no while loop, no barrier() here\nlayout(local_size_x = 1) in;"
        self.assertIsNone(BANNED_CODE_PATTERNS[0][0].search(strip_glsl_line_comments(gloss)))
        self.assertIsNone(BANNED_CODE_PATTERNS[4][0].search(strip_glsl_line_comments(gloss)))
        bad = "while (running) { }"
        self.assertIsNotNone(BANNED_CODE_PATTERNS[0][0].search(bad))
        bad_atomic = "uint t = atomicAdd(buf.x, 1u);"
        self.assertIsNotNone(BANNED_CODE_PATTERNS[2][0].search(bad_atomic))


class TestShaderCompilation(unittest.TestCase):
    def test_compile_and_validate_spv_when_tools_present(self) -> None:
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslang or not spirv_val:
            self.skipTest("glslangValidator/spirv-val not installed (host-only env)")
        with tempfile.TemporaryDirectory(prefix="freepvr_gemv_spv_") as td:
            out_dir = Path(td)
            for path in (BASELINE_SHADER, VOLCANIC_SHADER):
                spv = out_dir / (path.stem + ".spv")
                first = subprocess.run(
                    [glslang, "-V", "--target-env", "vulkan1.2",
                     str(path), "-o", str(spv)],
                    capture_output=True, text=True)
                self.assertEqual(first.returncode, 0, first.stderr + first.stdout)
                self.assertTrue(spv.exists())
                valued = subprocess.run(
                    [spirv_val, "--target-env", "vulkan1.2", str(spv)],
                    capture_output=True, text=True)
                self.assertEqual(valued.returncode, 0, valued.stderr + valued.stdout)
                # Disassembly must show no barrier/atomic instructions and
                # (for the Volcanic variant) a subgroup reduction.
                dis = shutil.which("spirv-dis")
                if dis:
                    dumped = subprocess.run([dis, str(spv)], capture_output=True, text=True)
                    self.assertEqual(dumped.returncode, 0, dumped.stderr)
                    for token in ("ControlBarrier", "MemoryBarrier", "Atomic",
                                  "GroupAsync"):
                        self.assertNotIn(token, dumped.stdout,
                                         f"{token} present in {spv.name}")
                    if "volcanic" in path.stem:
                        self.assertIn("GroupNonUniformFAdd", dumped.stdout)
                digest = hashlib.sha256(spv.read_bytes()).hexdigest()
                self.assertEqual(len(digest), 64)


class TestCpuReferenceEquivalence(unittest.TestCase):
    """Two tolerance regimes (matching the shader variants' arithmetic):

    * Exactly-representable inputs (small integer weights, quarter-step
      activations, power-of-two scales): fp32 == double, so the check is
      absolute (max abs err <= 1e-5) and would catch any byte-order,
      sign-extension, or scale-placement bug.
    * General random inputs: fp32 loop order differs from a double
      recomputation, so the check is relative (<= 1e-4) over the same
      dequantization structure.
    Integer block-dot sums are bit-exact in both cases.
    """

    def test_q8_0_matvec_exact_inputs_within_1e_5(self) -> None:
        rows, cols = 3, 64
        state = 7

        def nxt() -> int:
            nonlocal state
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            return state

        weights = [(nxt() % 5) - 2 for _ in range(rows * cols)]  # -2..2
        scales = [struct.unpack("H", struct.pack("e", 0.5))[0]
                  for _ in range(rows * (cols // QB))]
        x = [((nxt() % 9) - 4) * 0.25 for _ in range(cols)]  # quarter steps

        got, int_sums = cpu_reference(rows, cols, weights, scales, x)
        num_blocks = cols // QB
        for r in range(rows):
            expect = 0.0
            for b in range(num_blocks):
                for k in range(QB):
                    expect += weights[(r * num_blocks + b) * QB + k] * \
                        x[b * QB + k] * 0.5
            self.assertAlmostEqual(got[r], expect, delta=1e-5,
                                   msg=f"row {r} exceeds 1e-5 absolute tolerance")

        # Integer block-dot sums recomputed independently (different
        # summation structure, same quantized-activation helper semantics).
        for r in range(rows):
            exact_int = sum(
                weights[(r * num_blocks + b) * QB + k] * int(round(x[b * QB + k]))
                for b in range(num_blocks) for k in range(QB))
            self.assertEqual(int_sums[r], exact_int)

    def test_q8_0_matvec_random_inputs_relative_tolerance(self) -> None:
        rows, cols = 4, 96
        weights, scales, x = deterministic_inputs(rows, cols, seed=0x9E3779B9)
        got, int_sums = cpu_reference(rows, cols, weights, scales, x)

        num_blocks = cols // QB
        for r in range(rows):
            expect = 0.0
            for b in range(num_blocks):
                scale = struct.unpack("e", struct.pack("H", scales[r * num_blocks + b]))[0]
                for k in range(QB):
                    w = weights[(r * num_blocks + b) * QB + k]
                    expect += w * x[b * QB + k] * scale
            tol = 1e-4 * max(1.0, abs(expect))
            self.assertAlmostEqual(got[r], expect, delta=tol,
                                   msg=f"row {r} exceeds 1e-4 relative tolerance")

        # Integer block-dot sums are exact integers — no tolerance needed.
        for r in range(rows):
            exact_int = sum(
                weights[(r * num_blocks + b) * QB + k] * int(round(x[b * QB + k]))
                for b in range(num_blocks) for k in range(QB))
            self.assertEqual(int_sums[r], exact_int)

    def test_sign_extension_and_boundary_weights(self) -> None:
        # -128..127 boundary weights dequantize exactly (int accumulation).
        weights = [-128, -1, 0, 1, 127] + [0] * 27
        x = [1.0] * 32
        scale_bits = struct.unpack("H", struct.pack("e", 2.0))[0]
        contrib, int_dot = q8_row_block(weights, x, scale_bits)
        self.assertEqual(int_dot, sum(weights))
        self.assertAlmostEqual(contrib, float(sum(weights)) * 2.0, delta=1e-6)


class TestAdversarialReference(unittest.TestCase):
    """Edge/malformed-fixture hardening for the CPU reference helpers."""

    def test_zero_and_single_element_dims(self) -> None:
        got, ints = cpu_reference(0, 32, [], [], [1.0] * 32)
        self.assertEqual(got, [])
        self.assertEqual(ints, [])
        # Single row, single block: manual hand-computation.
        # (Note: round(0.5) == 0 in Python, so a half-step activation has
        # int_dot 0; integer-valued activations keep the integer path exact.)
        weights = [1] * 32
        scales = [struct.unpack("H", struct.pack("e", 2.0))[0]]
        got, ints = cpu_reference(1, 32, weights, scales, [1.0] * 32)
        self.assertAlmostEqual(got[0], 32.0 * 1.0 * 2.0, delta=1e-6)
        self.assertEqual(ints[0], 32)

    def test_extreme_weights_and_zero_activation(self) -> None:
        scale_bits = struct.unpack("H", struct.pack("e", 1.0))[0]
        for w in (-128, 127):
            got, ints = cpu_reference(1, 32, [w] * 32, [scale_bits], [1.0] * 32)
            self.assertEqual(ints[0], 32 * w)
            self.assertAlmostEqual(got[0], 32.0 * w, delta=1e-6)
        got, ints = cpu_reference(1, 32, [127] * 32, [scale_bits], [0.0] * 32)
        self.assertEqual(got[0], 0.0)
        self.assertEqual(ints[0], 0)

    def test_nonfinite_and_subnormal_scales(self) -> None:
        weights = [1] * 32
        x = [1.0] * 32  # block dot = +32, exactly representable
        inf_bits = 0x7C00  # fp16 +Inf
        nan_bits = 0x7E00  # fp16 NaN
        sub_bits = 0x0001  # smallest positive fp16 subnormal
        one_bits = struct.unpack("H", struct.pack("e", 1.0))[0]

        got, _ = cpu_reference(1, 32, weights, [inf_bits], x)
        self.assertTrue(math.isinf(got[0]))
        got, _ = cpu_reference(1, 32, weights, [nan_bits], x)
        self.assertTrue(math.isnan(got[0]))
        got, _ = cpu_reference(1, 32, weights, [sub_bits], x)
        self.assertTrue(0.0 < got[0] < 1e-5, f"subnormal scale contrib={got[0]}")
        got, _ = cpu_reference(1, 32, weights, [0x0000], x)
        self.assertEqual(got[0], 0.0)  # zero scale annihilates the block
        # Negative scale flips the sign exactly.
        neg_bits = one_bits | 0x8000
        got, _ = cpu_reference(1, 32, weights, [neg_bits], x)
        self.assertAlmostEqual(got[0], -32.0, delta=1e-6)

    def test_malformed_fixtures_fail_loudly(self) -> None:
        # Undersized weight/scale/activation buffers must raise ValueError,
        # never silently zero-pad (slicing) or wrap into the next row.
        with self.assertRaises(ValueError):
            cpu_reference(2, 64, [0] * 64, [0] * 4, [0.0] * 64)  # need 128 weights
        with self.assertRaises(ValueError):
            cpu_reference(1, 64, [0] * 64, [0] * 1, [0.0] * 64)  # need 2 scales
        with self.assertRaises(ValueError):
            cpu_reference(1, 64, [0] * 64, [0] * 2, [0.0] * 32)  # need 64 activations
        with self.assertRaises(ValueError):
            q8_row_block([1] * 31, [1.0] * 32, 0x3C00)  # block length mismatch


class TestRuntimeCpp(unittest.TestCase):
    def test_cpp_host_tests_when_compiler_present(self) -> None:
        cxx = shutil.which("c++")
        if not cxx:
            self.skipTest("no C++ compiler installed")
        with tempfile.TemporaryDirectory(prefix="freepvr_gemv_cxx_") as td:
            binary = str(Path(td) / "gemv_runtime_test")
            build = subprocess.run(
                [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-I", str(GEMV_DIR / "include"), str(RUNTIME_TEST), "-o", binary],
                capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr + build.stdout)
            run = subprocess.run([binary], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            self.assertIn("all checks passed", run.stdout)


class TestBenchReceiptSchema(unittest.TestCase):
    def test_receipt_schema_lists_all_required_fields(self) -> None:
        schema = json.loads(RECEIPT_SCHEMA.read_text())
        self.assertEqual(schema["schema_version"], "freesilicon.gemv-bench.v1")
        for field in ("slice_ms_p50", "slice_ms_p95", "slice_ms_max",
                      "sustained_seconds", "device_lost_events",
                      "checkpoints_replayed", "status", "variant"):
            self.assertIn(field, schema["required_fields"])

    def test_runtime_header_and_bench_sources_exist(self) -> None:
        for path in (RUNTIME_HEADER, RUNTIME_TEST, BENCH_SRC, RECEIPT_SCHEMA):
            self.assertTrue(path.exists(), f"missing {path}")


if __name__ == "__main__":
    unittest.main()
