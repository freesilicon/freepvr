#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Offline proof for the Volcanic routed-MoE kernel.

The stdlib reference covers scheduling, Q4_0, group-64 affine, and the DSpark
union. When a C++ compiler is present, the same fixture is recomputed by
kernels/moe/moe_host_reference.cpp. Shader tools, when present, must accept
the GLSL as Vulkan 1.2 SPIR-V.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "moe"))

import moe_reference as moe  # noqa: E402


def _require_or_skip(available: bool, name: str) -> None:
    if available:
        return
    if os.environ.get("FREEPVR_REQUIRE_TOOLCHAIN") == "1":
        raise AssertionError(name + " is required in this job")
    raise unittest.SkipTest(name + " is not installed")


def _run(cmd: list, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kwargs)


class TestMoeReference(unittest.TestCase):
    def test_self_test_covers_abi_scheduler_and_proof_vectors(self) -> None:
        self.assertEqual(moe.run_self_test(), 0)

    def test_mixed_batch_rows_and_claim_maps(self) -> None:
        hidden = moe.QK4_G64
        n_dim = 130

        def q_row(nibble0: int) -> list:
            row = [8] * hidden
            row[0] = nibble0
            return row

        def g_row(nibble0: int) -> list:
            row = [8] * hidden
            row[0] = nibble0
            return row

        q_rows = [q_row(8) for _ in range(n_dim)]
        g_rows = [g_row(8) for _ in range(n_dim)]
        q_rows[0] = q_row(9)
        q_rows[128] = q_row(10)
        g_rows[0] = g_row(10)
        g_rows[128] = g_row(12)
        x = [2.0] + [0.0] * (hidden - 1)
        problem = moe.Problem(
            hidden_dim=hidden,
            n_dim=n_dim,
            experts=[
                moe.ExpertIn(7, moe.FORMAT_Q4_0, moe.pack_q4_0_matrix(q_rows, 1.0)),
                moe.ExpertIn(9, moe.FORMAT_Q4_G64, moe.pack_q4_g64_matrix(g_rows, 0.5, 8.0)),
            ],
            routes=[
                [(7, 0.25), (7, 0.25), (9, 1.0)],
                [(9, 0.5), (7, 2.0)],
            ],
            activations=[list(x), list(x)],
        )
        built = moe.build_problem(problem, slice_budget=32, max_workgroups=2)
        self.assertEqual(built.union_ids, [7, 9])
        self.assertEqual(built.deduped[0], [(7, moe.f32(0.5)), (9, moe.f32(1.0))])
        self.assertEqual(built.deduped[1], [(9, moe.f32(0.5)), (7, moe.f32(2.0))])
        self.assertEqual(moe.f32_bits(built.y[0][0]), moe.f32_bits(3.0))
        self.assertEqual(moe.f32_bits(built.y[1][0]), moe.f32_bits(5.0))
        self.assertEqual(moe.f32_bits(built.y[0][128]), moe.f32_bits(6.0))
        self.assertEqual(moe.f32_bits(built.y[1][128]), moe.f32_bits(10.0))
        self.assertEqual(built.y[0][1], 0.0)
        self.assertEqual(built.y[1][50], 0.0)
        self.assertEqual(len(built.tiles), 4)
        self.assertEqual(built.dispatches, [moe.Dispatch(0, 4, 2, 2)])
        self.assertEqual(built.claim_rr[0], [[0, 2], [1, 3]])
        self.assertEqual(built.claim_ordered[0], [[0, 1], [2, 3]])
        for claims in (built.claim_rr[0], built.claim_ordered[0]):
            self.assertTrue(all(len(wg) <= 2 for wg in claims))
            self.assertEqual(sorted(tile for wg in claims for tile in wg), [0, 1, 2, 3])
        q_off = struct.unpack_from("<I", built.expert_descs[0], 16)[0]
        g_off = struct.unpack_from("<I", built.expert_descs[1], 16)[0]
        self.assertEqual(q_off, 0)
        self.assertEqual(q_off % 16, 0)
        self.assertEqual(g_off % 64, 0)
        self.assertGreater(g_off, q_off)
        self.assertEqual(len(built.expert_descs[0]), 64)
        self.assertEqual(len(built.token_descs[0]), 128)
        self.assertEqual(len(built.tile_descs[0]), 64)
        self.assertEqual(len(built.pushes[0]), 32)
        self.assertEqual(len(built.arena) % 64, 0)

    def test_shader_lint_rejects_unbounded_lock(self) -> None:
        bad = "void lock_loop() { while (true) { atomicCompSwap(counters.tile_cursor, 0u, 0u); } }\n"
        with self.assertRaises(moe.MoeError):
            moe.lint_shader_source(bad, "bad.comp")


class TestMoeToolchain(unittest.TestCase):
    def test_c11_header_and_cpp_fixture_parity(self) -> None:
        cc = shutil.which("gcc") or shutil.which("cc")
        _require_or_skip(cc is not None and shutil.which("g++") is not None, "gcc/g++")
        with tempfile.TemporaryDirectory(prefix="freepvr_moe_host_") as tmp:
            tmp_path = Path(tmp)
            c_src = tmp_path / "abi.c"
            c_src.write_text(
                "#include \"moe_abi.h\"\n"
                "int main(void) {\n"
                "    return sizeof(struct FreepvrMoePush) == 32\n"
                "        && sizeof(struct FreepvrMoeCounter) == 64\n"
                "        && sizeof(struct FreepvrMoeQ4G64Block) == 64 ? 0 : 1;\n"
                "}\n",
                encoding="utf-8",
            )
            c_bin = tmp_path / "abi_c"
            compiled = _run(
                [
                    cc,
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Werror=comment",
                    "-I",
                    str(REPO_ROOT / "kernels" / "moe"),
                    "-o",
                    str(c_bin),
                    str(c_src),
                ]
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            ran = _run([str(c_bin)])
            self.assertEqual(ran.returncode, 0, ran.stderr)

            host = os.environ.get("FREEPVR_MOE_HOST_BIN")
            if not host:
                host = str(tmp_path / "moe_host_reference")
                vulkan = _run(
                    ["g++", "-std=c++17", "-x", "c++", "-fsyntax-only", "-"],
                    input="#include <vulkan/vulkan.h>\nint main(){return 0;}\n",
                )
                cmd = [
                    "g++",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Werror=comment",
                    "-I",
                    str(REPO_ROOT / "kernels" / "moe"),
                    "-o",
                    host,
                    str(moe.HOST_SRC),
                ]
                if vulkan.returncode == 0:
                    cmd.append("-lvulkan")
                built = _run(cmd)
                self.assertEqual(built.returncode, 0, built.stderr)
            hidden = moe.QK4_G64
            n_dim = 130
            q_rows = []
            g_rows = []
            for row_index in range(n_dim):
                q_row = [8] * hidden
                g_row = [8] * hidden
                if row_index == 0:
                    q_row[0] = 9
                    g_row[0] = 10
                elif row_index == 128:
                    q_row[0] = 10
                    g_row[0] = 12
                q_rows.append(q_row)
                g_rows.append(g_row)
            x = [2.0] + [0.0] * (hidden - 1)
            problem = moe.Problem(
                hidden_dim=hidden,
                n_dim=n_dim,
                experts=[
                    moe.ExpertIn(7, moe.FORMAT_Q4_0, moe.pack_q4_0_matrix(q_rows, 1.0)),
                    moe.ExpertIn(9, moe.FORMAT_Q4_G64, moe.pack_q4_g64_matrix(g_rows, 0.5, 8.0)),
                ],
                routes=[
                    [(7, 0.25), (7, 0.25), (9, 1.0)],
                    [(9, 0.5), (7, 2.0)],
                ],
                activations=[list(x), list(x)],
            )
            built_ref = moe.build_problem(problem, slice_budget=32, max_workgroups=2)
            fixture = tmp_path / "case.txt"
            fixture.write_text(
                moe.write_fixture(
                    problem,
                    built_ref,
                    abs_tol="0",
                    slice_budget=32,
                    max_workgroups=2,
                ),
                encoding="utf-8",
            )
            checked = _run([host, "--fixture", str(fixture)])
            self.assertEqual(checked.returncode, 0, checked.stderr + checked.stdout)
            self.assertIn("PASS fixture", checked.stdout)

    def test_spirv_vulkan12_and_block_layout(self) -> None:
        have_compiler = shutil.which("glslangValidator") or shutil.which("glslc")
        _require_or_skip(bool(have_compiler and shutil.which("spirv-val")), "glslangValidator/spirv-val")
        self.assertEqual(moe.validate_spirv("vulkan1.2"), 0)
        if not shutil.which("spirv-dis"):
            return
        with tempfile.TemporaryDirectory(prefix="freepvr_moe_spv_") as tmp:
            spv = moe.compile_shader(Path(tmp))
            dis = _run(["spirv-dis", str(spv)])
            self.assertEqual(dis.returncode, 0, dis.stderr)
            text = dis.stdout
        for snippet in (
            "LocalSize 128 1 1",
            "OpMemberDecorate %Push 0 Offset 0",
            "OpMemberDecorate %Push 7 Offset 28",
            "OpMemberDecorate %ExpertDesc 4 Offset 16",
            "OpMemberDecorate %TokenRoute 3 Offset 40",
            "OpDecorate %_runtimearr_TileDesc ArrayStride 64",
            "OpDecorate %_runtimearr_TokenRoute ArrayStride 128",
            "OpDecorate %_runtimearr_ExpertDesc ArrayStride 64",
            "Binding 0",
            "Binding 6",
        ):
            self.assertIn(snippet, text)


if __name__ == "__main__":
    unittest.main()
