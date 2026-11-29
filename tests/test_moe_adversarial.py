#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Adversarial hardening tests for the Volcanic routed-MoE kernel.

Covers non-power-of-two and non-multiple hidden/expert dims, top-k
boundaries, empty/skewed routing buckets, NaN/Inf/subnormal scales,
and quantized nibble packing edges. All fixtures are deterministic.
"""

from __future__ import annotations

import math
import shutil
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "moe"))

import moe_reference as moe  # noqa: E402


def _lcg(seed: int):
    state = seed & 0xFFFFFFFF
    while True:
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        yield state


def _q_rows(n_dim: int, k_dim: int, nibble: int = 8) -> list:
    return [[nibble] * k_dim for _ in range(n_dim)]


def _one_hot_rows(n_dim: int, k_dim: int, pos: int, nibble: int) -> list:
    rows = _q_rows(n_dim, k_dim)
    rows[0][pos] = nibble
    return rows


class TestMoeAdversarialDims(unittest.TestCase):
    def test_non_multiple_and_empty_dims_rejected(self) -> None:
        for k_dim in (1, 31, 33, 63, 65, 127, 129, 255):
            for fmt in (moe.FORMAT_Q4_0, moe.FORMAT_Q4_G64):
                blob = b"\x00" * 64
                problem = moe.Problem(
                    hidden_dim=k_dim,
                    n_dim=1,
                    experts=[moe.ExpertIn(1, fmt, blob)],
                    routes=[[(1, 1.0)]],
                    activations=[[1.0] * k_dim],
                )
                with self.assertRaises(moe.MoeError, msg=f"K={k_dim} fmt={fmt}"):
                    moe.build_problem(problem)

    def test_zero_and_negative_dims_rejected(self) -> None:
        blob = moe.pack_q4_0_matrix([[8] * moe.QK4_0], 1.0)
        for hidden, n_dim in ((0, 1), (moe.QK4_0, 0), (0, 0)):
            with self.assertRaises(moe.MoeError):
                moe.build_problem(
                    moe.Problem(
                        hidden_dim=hidden,
                        n_dim=n_dim,
                        experts=[moe.ExpertIn(1, moe.FORMAT_Q4_0, blob)],
                        routes=[[(1, 1.0)]],
                        activations=[[1.0] * hidden],
                    )
                )
        with self.assertRaises(moe.MoeError):
            moe.build_problem(
                moe.Problem(
                    hidden_dim=moe.QK4_0,
                    n_dim=1,
                    experts=[moe.ExpertIn(1, 99, blob)],
                    routes=[[(1, 1.0)]],
                    activations=[[1.0] * moe.QK4_0],
                )
            )

    def test_dot_rejects_negative_and_short(self) -> None:
        blob = moe.pack_q4_0_matrix([[8] * moe.QK4_0], 1.0)
        x = [1.0] * moe.QK4_0
        with self.assertRaises(moe.MoeError):
            moe.dot_q4_0(blob, -18, 0, moe.QK4_0, x)
        with self.assertRaises(moe.MoeError):
            moe.dot_q4_0(blob, 0, -1, moe.QK4_0, x)
        with self.assertRaises(moe.MoeError):
            moe.dot_q4_0(blob, 0, 0, moe.QK4_0, [1.0] * 8)
        with self.assertRaises(moe.MoeError):
            moe.dot_q4_0(blob, 0, 0, 33, [1.0] * 33)
        gblob = moe.pack_q4_g64_matrix([[8] * moe.QK4_G64], 0.5, 8.0)
        gx = [1.0] * moe.QK4_G64
        with self.assertRaises(moe.MoeError):
            moe.dot_q4_g64(gblob, 0, 0, moe.QK4_G64, [1.0] * 8)
        with self.assertRaises(moe.MoeError):
            moe.dot_q4_g64(gblob, -64, 0, moe.QK4_G64, gx)

    def test_lookup_still_valid_for_multiples(self) -> None:
        for k_dim in (32, 64, 96, 128, 160, 256):
            blob = moe.pack_q4_0_matrix(_q_rows(1, k_dim), 1.0)
            value = moe.dot_q4_0(blob, 0, 0, k_dim, [1.0] * k_dim)
            self.assertEqual(value, 0.0)
        for k_dim in (64, 128, 192, 256):
            blob = moe.pack_q4_g64_matrix(_q_rows(1, k_dim), 1.0, 8.0)
            value = moe.dot_q4_g64(blob, 0, 0, k_dim, [1.0] * k_dim)
            self.assertEqual(value, 0.0)


class TestMoeAdversarialTopK(unittest.TestCase):
    def _problem(self, routes, n_dim: int = 1):
        k_dim = moe.QK4_0
        blob = moe.pack_q4_0_matrix(_q_rows(n_dim, k_dim), 1.0)
        ids = sorted({eid for token in routes for eid, _w in token})
        experts = [moe.ExpertIn(eid, moe.FORMAT_Q4_0, blob) for eid in ids]
        return moe.Problem(
            hidden_dim=k_dim,
            n_dim=n_dim,
            experts=experts,
            routes=[list(token) for token in routes],
            activations=[[1.0] * k_dim for _ in routes],
        )

    def test_eight_distinct_accepted_nine_rejected(self) -> None:
        eight = [[(i, 1.0) for i in range(8)]]
        built = moe.build_problem(self._problem(eight))
        self.assertEqual(len(built.deduped[0]), 8)
        nine = [[(i, 1.0) for i in range(9)]]
        with self.assertRaises(moe.MoeError):
            moe.build_problem(self._problem(nine))

    def test_duplicates_collapse_before_cap(self) -> None:
        dupes = [[(5, 1.0)] * 9]
        built = moe.build_problem(self._problem(dupes))
        self.assertEqual(built.deduped[0], [(5, moe.f32(9.0))])
        eight_distinct_plus_dupe = [[(i, 1.0) for i in range(8)] + [(3, 2.0)]]
        built = moe.build_problem(self._problem(eight_distinct_plus_dupe))
        self.assertEqual(len(built.deduped[0]), 8)
        self.assertIn((3, moe.f32(3.0)), built.deduped[0])

    def test_empty_route_yields_zero(self) -> None:
        built = moe.build_problem(self._problem([[]]))
        self.assertEqual(built.y, [[0.0]])
        self.assertEqual(built.union_ids, [])
        self.assertEqual(len(built.tiles), 1)


class TestMoeAdversarialRouting(unittest.TestCase):
    def test_empty_batch(self) -> None:
        built = moe.build_problem(moe.Problem(32, 1, [], [], []))
        self.assertEqual(built.y, [])
        self.assertEqual(built.tiles, [])
        self.assertEqual(built.dispatches, [])

    def test_all_empty_routes(self) -> None:
        blob = moe.pack_q4_0_matrix(_q_rows(3, moe.QK4_0), 1.0)
        x = [1.0] * moe.QK4_0
        built = moe.build_problem(
            moe.Problem(32, 3, [moe.ExpertIn(1, 0, blob)], [[], []], [list(x), list(x)])
        )
        self.assertEqual(built.union_ids, [])
        self.assertEqual(built.y, [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        self.assertEqual(len(built.tiles), 2)

    def test_skewed_routing(self) -> None:
        blob = moe.pack_q4_0_matrix(_one_hot_rows(2, moe.QK4_0, 0, 9), 1.0)
        x = [2.0] + [0.0] * (moe.QK4_0 - 1)
        routes = [[(1, 1.0), (1, 1.0)], [], [(1, 3.0)]]
        built = moe.build_problem(
            moe.Problem(32, 2, [moe.ExpertIn(1, 0, blob)], routes, [list(x) for _ in routes])
        )
        self.assertEqual(built.y[0], [4.0, 0.0])
        self.assertEqual(built.y[1], [0.0, 0.0])
        self.assertEqual(built.y[2], [6.0, 0.0])
        for disp_index in range(len(built.dispatches)):
            self.assertTrue(moe.claims_cover(built.claim_rr[disp_index], built.dispatches[disp_index].tile_begin, built.dispatches[disp_index].tile_count))
            self.assertTrue(moe.claims_cover(built.claim_ordered[disp_index], built.dispatches[disp_index].tile_begin, built.dispatches[disp_index].tile_count))


class TestMoeAdversarialTiles(unittest.TestCase):
    def test_n_dim_tile_edges(self) -> None:
        x = [1.0] * moe.QK4_0
        for n_dim in (1, 2, 127, 128, 129, 255, 256, 257):
            n_rows = _q_rows(n_dim, moe.QK4_0)
            expert_blob = moe.pack_q4_0_matrix(n_rows, 1.0)
            built = moe.build_problem(
                moe.Problem(32, n_dim, [moe.ExpertIn(1, 0, expert_blob)], [[(1, 1.0)]], [list(x)])
            )
            expect_tiles = (n_dim + 127) // 128
            self.assertEqual(len(built.tiles), expect_tiles, f"n_dim={n_dim}")
            covered = sorted(row for _t, begin, count in built.tiles for row in range(begin, begin + count))
            self.assertEqual(covered, list(range(n_dim)), f"n_dim={n_dim}")
            self.assertTrue(all(0 < count <= 128 for _t, _b, count in built.tiles))
            self.assertEqual(len(built.y[0]), n_dim)


class TestMoeAdversarialQuant(unittest.TestCase):
    def test_nibble_extremes_q4_0(self) -> None:
        x = [1.0] * moe.QK4_0
        self.assertEqual(moe.dot_q4_0(moe.pack_q4_0_matrix([[0] * 32], 1.0), 0, 0, 32, x), -256.0)
        self.assertEqual(moe.dot_q4_0(moe.pack_q4_0_matrix([[15] * 32], 1.0), 0, 0, 32, x), 224.0)
        self.assertEqual(moe.dot_q4_0(moe.pack_q4_0_matrix([[8] * 32], 1.0), 0, 0, 32, [5.0] * 32), 0.0)
        alt = [0, 15] * 16
        self.assertEqual(moe.dot_q4_0(moe.pack_q4_0_matrix([alt], 1.0), 0, 0, 32, x), -16.0)
        self.assertEqual(moe.dot_q4_0(moe.pack_q4_0_matrix([[15] * 32], 0.0), 0, 0, 32, x), 0.0)

    def test_nibble_extremes_g64(self) -> None:
        x = [1.0] * moe.QK4_G64
        self.assertEqual(moe.dot_q4_g64(moe.pack_q4_g64_matrix([[0] * 64], 1.0, 8.0), 0, 0, 64, x), -512.0)
        self.assertEqual(moe.dot_q4_g64(moe.pack_q4_g64_matrix([[15] * 64], 1.0, 8.0), 0, 0, 64, x), 448.0)
        self.assertEqual(moe.dot_q4_g64(moe.pack_q4_g64_matrix([[8] * 64], 1.0, 8.0), 0, 0, 64, x), 0.0)
        alt = [0, 15] * 32
        self.assertEqual(moe.dot_q4_g64(moe.pack_q4_g64_matrix([alt], 1.0, 8.0), 0, 0, 64, x), -32.0)
        self.assertEqual(moe.dot_q4_g64(moe.pack_q4_g64_matrix([[15] * 64], 2.0, 0.0), 0, 0, 64, x), 1920.0)

    def test_per_position_sweep(self) -> None:
        for pos in (0, 1, 15, 16, 17, 31):
            rows = _one_hot_rows(1, moe.QK4_0, pos, 9)
            x = [1.0] * moe.QK4_0
            self.assertEqual(moe.dot_q4_0(moe.pack_q4_0_matrix(rows, 1.0), 0, 0, 32, x), 1.0, f"pos={pos}")
        for pos in (0, 1, 2, 62, 63):
            rows = _one_hot_rows(1, moe.QK4_G64, pos, 9)
            x = [1.0] * moe.QK4_G64
            self.assertEqual(moe.dot_q4_g64(moe.pack_q4_g64_matrix(rows, 1.0, 8.0), 0, 0, 64, x), 1.0, f"pos={pos}")

    def test_subnormal_scales(self) -> None:
        self.assertEqual(moe.fp16_to_fp32(0x0001), 2.0**-24)
        self.assertEqual(moe.fp16_to_fp32(0x03FF), (1023.0 / 1024.0) * 2.0**-14)
        for half in (0x0001, 0x0002, 0x01FF, 0x03FF):
            value = moe.fp16_to_fp32(half)
            self.assertGreater(value, 0.0)
            self.assertLess(value, 2.0**-14)
            self.assertEqual(moe.fp32_to_fp16(value), half)
        tiny = moe.fp16_to_fp32(0x0001)
        blob = moe.pack_q4_0_matrix([[15] * 32], tiny)
        value = moe.dot_q4_0(blob, 0, 0, 32, [1.0] * 32)
        self.assertGreater(value, 0.0)

    def test_nonfinite_propagation_no_crash(self) -> None:
        x = [1.0] * moe.QK4_0
        nan_blob = moe.pack_q4_0_matrix([[9] * 32], float("nan"))
        self.assertTrue(math.isnan(moe.dot_q4_0(nan_blob, 0, 0, 32, x)))
        inf_blob = moe.pack_q4_0_matrix([[9] * 32], float("inf"))
        self.assertTrue(math.isinf(moe.dot_q4_0(inf_blob, 0, 0, 32, x)))
        blob = moe.pack_q4_0_matrix([[8] * 32], 1.0)
        built = moe.build_problem(
            moe.Problem(32, 1, [moe.ExpertIn(1, 0, blob)], [[(1, float("nan"))]], [[1.0] * 32])
        )
        self.assertTrue(math.isnan(built.y[0][0]))
        built = moe.build_problem(
            moe.Problem(32, 1, [moe.ExpertIn(1, 0, blob)], [[(1, float("inf"))]], [[1.0] * 32])
        )
        self.assertTrue(math.isinf(built.y[0][0]) or math.isnan(built.y[0][0]))


class TestMoeAdversarialClaimsAndShader(unittest.TestCase):
    def test_insufficient_cap_leaves_tiles_unclaimed(self) -> None:
        short = moe.claim_tiles_rr(10, 4, 2, 1)
        self.assertEqual(short, [[10], [11]])
        self.assertFalse(moe.claims_cover(short, 10, 4))
        exact = moe.claim_tiles_rr(10, 4, 2, 2)
        self.assertTrue(moe.claims_cover(exact, 10, 4))
        exact_ordered = moe.claim_tiles_ordered(10, 4, 2, 2)
        self.assertTrue(moe.claims_cover(exact_ordered, 10, 4))

    def test_plan_splits_and_caps(self) -> None:
        plan = moe.plan_dispatches(200, 32, 4)
        self.assertEqual(plan, [moe.Dispatch(0, 128, 32, 4), moe.Dispatch(128, 72, 18, 4)])
        self.assertEqual(moe.plan_dispatches(0, 32, 8), [])
        self.assertEqual(moe.plan_dispatches(5, 32, 8), [moe.Dispatch(0, 5, 1, 5)])

    def test_shader_contains_fail_closed_guards(self) -> None:
        text = moe.SHADER_PATH.read_text(encoding="utf-8")
        moe.lint_shader_source(text)
        for snippet in ("tiles.desc.length()", "token_buf.desc.length()", "experts.desc.length()", "weights.words.length()", "pc.batch_tokens"):
            self.assertIn(snippet, text)

    def test_spirv_still_validates_when_toolchain_present(self) -> None:
        if shutil.which("glslangValidator") or shutil.which("glslc"):
            if shutil.which("spirv-val"):
                self.assertEqual(moe.validate_spirv("vulkan1.2"), 0)

    def test_seeded_finite_fuzz_sweep(self) -> None:
        gen = _lcg(0x5EED1234)
        for trial in range(40):
            k_dim = 32 if (next(gen) % 2 == 0) else 64
            n_dim = 1 + (next(gen) % 65)
            n_tokens = 1 + (next(gen) % 3)
            n_experts = 1 + (next(gen) % 3)
            fmt = moe.FORMAT_Q4_0 if k_dim == 32 else moe.FORMAT_Q4_G64
            experts = []
            for e in range(n_experts):
                rows = [[next(gen) % 16 for _ in range(k_dim)] for _ in range(n_dim)]
                scale = ((next(gen) % 100) - 50) / 16.0
                if fmt == moe.FORMAT_Q4_0:
                    blob = moe.pack_q4_0_matrix(rows, scale)
                else:
                    blob = moe.pack_q4_g64_matrix(rows, scale, ((next(gen) % 8) + 4.0))
                experts.append(moe.ExpertIn(e, fmt, blob))
            routes = []
            for _t in range(n_tokens):
                weights = []
                for _r in range(next(gen) % 4):
                    eid = next(gen) % n_experts
                    w = ((next(gen) % 100) - 50) / 8.0
                    weights.append((eid, w))
                routes.append(weights)
            activations = [
                [((next(gen) % 100) - 50) / 16.0 for _ in range(k_dim)] for _ in range(n_tokens)
            ]
            built = moe.build_problem(
                moe.Problem(k_dim, n_dim, experts, routes, activations),
                slice_budget=8,
                max_workgroups=3,
            )
            self.assertEqual(len(built.y), n_tokens)
            for row in built.y:
                for value in row:
                    self.assertTrue(math.isfinite(value), f"trial={trial} y={value}")
            for disp_index, disp in enumerate(built.dispatches):
                self.assertLessEqual(disp.max_tiles_per_wg, 8)
                self.assertTrue(
                    moe.claims_cover(built.claim_rr[disp_index], disp.tile_begin, disp.tile_count)
                )
                self.assertTrue(
                    moe.claims_cover(built.claim_ordered[disp_index], disp.tile_begin, disp.tile_count)
                )


if __name__ == "__main__":
    unittest.main()
