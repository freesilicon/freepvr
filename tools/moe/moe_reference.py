#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""
CPU reference for the Volcanic routed-MoE kernel.

Mirrors kernels/moe/moe_routed_dispatch.comp and kernels/moe/moe_abi.h:
workgroup tile claims, Q4_0 and group-64 INT4 affine dots, per-token expert
dedupe, and the batched DSpark union expert table. Arithmetic is rounded to
FP32 after every mul and add so it matches the C++ host reference bit for bit
on the proof vectors.
"""

from __future__ import annotations

import argparse
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
HEADER_PATH = REPO_ROOT / "kernels" / "moe" / "moe_abi.h"
SHADER_PATH = REPO_ROOT / "kernels" / "moe" / "moe_routed_dispatch.comp"
HOST_SRC = REPO_ROOT / "kernels" / "moe" / "moe_host_reference.cpp"

_DEFINE_RE = re.compile(r"^#define\s+(FREEPVR_MOE_[A-Z0-9_]+)\s+(\d+)u\s*$", re.M)


def load_abi_constants(header_text: Optional[str] = None) -> Dict[str, int]:
    text = HEADER_PATH.read_text(encoding="utf-8") if header_text is None else header_text
    found = {name: int(value) for name, value in _DEFINE_RE.findall(text)}
    required = (
        "FREEPVR_MOE_LOCAL_SIZE_X",
        "FREEPVR_MOE_MAX_TOPK",
        "FREEPVR_MOE_CACHELINE_BYTES",
        "FREEPVR_MOE_ALIGN_BYTES",
        "FREEPVR_MOE_QK4_0",
        "FREEPVR_MOE_Q4_0_BLOCK_BYTES",
        "FREEPVR_MOE_QK4_G64",
        "FREEPVR_MOE_Q4_G64_BLOCK_BYTES",
        "FREEPVR_MOE_FORMAT_Q4_0",
        "FREEPVR_MOE_FORMAT_Q4_G64",
        "FREEPVR_MOE_DEFAULT_SLICE_TILES",
        "FREEPVR_MOE_DEFAULT_MAX_WORKGROUPS",
        "FREEPVR_MOE_PUSH_BYTES",
        "FREEPVR_MOE_EXAMPLE_TILE_US",
        "FREEPVR_MOE_EXAMPLE_SLICE_MS",
    )
    missing = [name for name in required if name not in found]
    if missing:
        raise RuntimeError("ABI header missing defines: " + ", ".join(missing))
    return found


ABI = load_abi_constants()
LOCAL_SIZE = ABI["FREEPVR_MOE_LOCAL_SIZE_X"]
MAX_TOPK = ABI["FREEPVR_MOE_MAX_TOPK"]
CACHELINE = ABI["FREEPVR_MOE_CACHELINE_BYTES"]
ALIGN16 = ABI["FREEPVR_MOE_ALIGN_BYTES"]
QK4_0 = ABI["FREEPVR_MOE_QK4_0"]
Q4_0_BLOCK_BYTES = ABI["FREEPVR_MOE_Q4_0_BLOCK_BYTES"]
QK4_G64 = ABI["FREEPVR_MOE_QK4_G64"]
Q4_G64_BLOCK_BYTES = ABI["FREEPVR_MOE_Q4_G64_BLOCK_BYTES"]
FORMAT_Q4_0 = ABI["FREEPVR_MOE_FORMAT_Q4_0"]
FORMAT_Q4_G64 = ABI["FREEPVR_MOE_FORMAT_Q4_G64"]
DEFAULT_SLICE_TILES = ABI["FREEPVR_MOE_DEFAULT_SLICE_TILES"]
DEFAULT_MAX_WORKGROUPS = ABI["FREEPVR_MOE_DEFAULT_MAX_WORKGROUPS"]
PUSH_BYTES = ABI["FREEPVR_MOE_PUSH_BYTES"]


class MoeError(ValueError):
    pass


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", f32(value)))[0]


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_sub(a: float, b: float) -> float:
    return f32(f32(a) - f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def hexfloat(value: float) -> str:
    return float(f32(value)).hex()


def fp16_to_fp32_bits(half: int) -> int:
    half &= 0xFFFF
    sign = (half & 0x8000) << 16
    rest = half & 0x7FFF
    if rest >= 0x7C00:
        mant = rest & 0x03FF
        return sign | 0x7F800000 | (mant << 13)
    if rest == 0:
        return sign
    if rest < 0x0400:
        mant = rest
        exp = 127 - 14
        while (mant & 0x0400) == 0:
            mant <<= 1
            exp -= 1
        mant &= 0x03FF
        return sign | (exp << 23) | (mant << 13)
    return sign | ((rest + ((127 - 15) << 10)) << 13)


def fp16_to_fp32(half: int) -> float:
    return struct.unpack("<f", struct.pack("<I", fp16_to_fp32_bits(half)))[0]


def fp32_to_fp16(value: float) -> int:
    bits = f32_bits(value)
    sign = (bits >> 16) & 0x8000
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if exp == 255:
        if mant == 0:
            return sign | 0x7C00
        nan_mant = mant >> 13
        if nan_mant == 0:
            nan_mant = 1
        return sign | 0x7C00 | nan_mant
    unbiased = exp - 127
    exp16 = unbiased + 15
    if exp16 >= 31:
        return sign | 0x7C00
    if exp16 <= 0:
        if exp16 < -10:
            return sign
        full = mant | 0x800000
        shift = 1 - exp16
        # Round-to-nearest-even into the 10-bit subnormal field.
        shifted = full >> (shift + 13)
        round_bit = (full >> (shift + 12)) & 1
        sticky_mask = (1 << (shift + 12)) - 1
        sticky = 1 if (full & sticky_mask) else 0
        if round_bit and (sticky or (shifted & 1)):
            shifted += 1
        return sign | (shifted & 0x3FF)
    half_mant = mant >> 13
    round_bit = (mant >> 12) & 1
    sticky = mant & 0xFFF
    if round_bit and (sticky or (half_mant & 1)):
        half_mant += 1
    if half_mant == 0x400:
        half_mant = 0
        exp16 += 1
        if exp16 >= 31:
            return sign | 0x7C00
    return sign | ((exp16 & 0x1F) << 10) | (half_mant & 0x3FF)


def align_up(value: int, alignment: int) -> int:
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise MoeError("alignment must be a power of two")
    return (value + alignment - 1) & ~(alignment - 1)


def slice_budget_for_tile_us(tile_us: int, slice_ms: int = 8) -> int:
    if tile_us <= 0 or slice_ms <= 0:
        raise MoeError("tile time and slice length must be positive")
    return max(1, (slice_ms * 1000) // tile_us)


def pack_q4_0_block(nibbles: Sequence[int], scale: float) -> bytes:
    if len(nibbles) != QK4_0:
        raise MoeError("Q4_0 block wants 32 nibbles")
    for nibble in nibbles:
        if not 0 <= int(nibble) <= 15:
            raise MoeError("nibble out of range")
    half = fp32_to_fp16(scale)
    out = bytearray(Q4_0_BLOCK_BYTES)
    out[0] = half & 0xFF
    out[1] = (half >> 8) & 0xFF
    for j in range(16):
        out[2 + j] = (int(nibbles[j]) & 0xF) | ((int(nibbles[j + 16]) & 0xF) << 4)
    return bytes(out)


def pack_q4_g64_block(nibbles: Sequence[int], scale: float, zero: float) -> bytes:
    if len(nibbles) != QK4_G64:
        raise MoeError("group-64 block wants 64 nibbles")
    for nibble in nibbles:
        if not 0 <= int(nibble) <= 15:
            raise MoeError("nibble out of range")
    qs = bytearray(32)
    for j in range(32):
        qs[j] = (int(nibbles[2 * j]) & 0xF) | ((int(nibbles[2 * j + 1]) & 0xF) << 4)
    blob = bytearray(Q4_G64_BLOCK_BYTES)
    struct.pack_into("<ffII", blob, 0, f32(scale), f32(zero), QK4_G64, 0)
    blob[16:48] = qs
    return bytes(blob)


def pack_q4_0_matrix(rows: Sequence[Sequence[int]], scale: float) -> bytes:
    """Each row is K nibbles, K a multiple of 32, packed in block order."""
    parts: List[bytes] = []
    for row in rows:
        if len(row) % QK4_0 != 0:
            raise MoeError("Q4_0 row is not a multiple of 32")
        for block in range(0, len(row), QK4_0):
            parts.append(pack_q4_0_block(row[block : block + QK4_0], scale))
    return b"".join(parts)


def pack_q4_g64_matrix(
    rows: Sequence[Sequence[int]], scale: float, zero: float
) -> bytes:
    """Each row is K nibbles, K a multiple of 64, one 64-byte block per group."""
    parts: List[bytes] = []
    for row in rows:
        if len(row) % QK4_G64 != 0:
            raise MoeError("group-64 row is not a multiple of 64")
        for block in range(0, len(row), QK4_G64):
            parts.append(pack_q4_g64_block(row[block : block + QK4_G64], scale, zero))
    return b"".join(parts)


def _q4_0_row_bytes(k_dim: int) -> int:
    if k_dim % QK4_0 != 0:
        raise MoeError("Q4_0 K must be a multiple of 32")
    return (k_dim // QK4_0) * Q4_0_BLOCK_BYTES


def _g64_row_bytes(k_dim: int) -> int:
    if k_dim % QK4_G64 != 0:
        raise MoeError("group-64 K must be a multiple of 64")
    return (k_dim // QK4_G64) * Q4_G64_BLOCK_BYTES


def dot_q4_0(blob: bytes, weight_off: int, row: int, k_dim: int, x_row: Sequence[float]) -> float:
    if weight_off < 0 or row < 0 or k_dim < 0:
        raise MoeError("Q4_0 dot offsets must be non-negative")
    if k_dim % QK4_0 != 0:
        raise MoeError("Q4_0 K must be a multiple of 32")
    if len(x_row) != k_dim:
        raise MoeError("Q4_0 activation width does not match K")
    nblocks = k_dim // QK4_0
    acc = f32(0.0)
    row_base = weight_off + row * nblocks * Q4_0_BLOCK_BYTES
    for b in range(nblocks):
        blk = row_base + b * Q4_0_BLOCK_BYTES
        if blk + Q4_0_BLOCK_BYTES > len(blob):
            raise MoeError("Q4_0 read past expert blob")
        half = blob[blk] | (blob[blk + 1] << 8)
        scale = fp16_to_fp32(half)
        for j in range(16):
            q = blob[blk + 2 + j]
            w0 = f32_mul(scale, f32_sub(float(q & 0xF), 8.0))
            w1 = f32_mul(scale, f32_sub(float(q >> 4), 8.0))
            k0 = b * QK4_0 + j
            acc = f32_add(acc, f32_mul(w0, x_row[k0]))
            acc = f32_add(acc, f32_mul(w1, x_row[k0 + 16]))
    return acc


def dot_q4_g64(blob: bytes, weight_off: int, row: int, k_dim: int, x_row: Sequence[float]) -> float:
    if weight_off < 0 or row < 0 or k_dim < 0:
        raise MoeError("group-64 dot offsets must be non-negative")
    if k_dim % QK4_G64 != 0:
        raise MoeError("group-64 K must be a multiple of 64")
    if len(x_row) != k_dim:
        raise MoeError("group-64 activation width does not match K")
    nblocks = k_dim // QK4_G64
    acc = f32(0.0)
    for b in range(nblocks):
        blk = weight_off + (row * nblocks + b) * Q4_G64_BLOCK_BYTES
        if blk + Q4_G64_BLOCK_BYTES > len(blob):
            raise MoeError("group-64 read past expert blob")
        scale, zero, nibble_count, reserved = struct.unpack_from("<ffII", blob, blk)
        if nibble_count != QK4_G64 or reserved != 0:
            raise MoeError("group-64 header is not the packed affine block")
        for i in range(QK4_G64):
            packed = blob[blk + 16 + (i >> 1)]
            nibble = (packed >> ((i & 1) * 4)) & 0xF
            weight = f32_mul(scale, f32_sub(float(nibble), zero))
            acc = f32_add(acc, f32_mul(weight, x_row[b * QK4_G64 + i]))
    return acc


def dedupe_routes(pairs: Sequence[Tuple[int, float]]) -> List[Tuple[int, float]]:
    """Sum weights for a repeated expert id. Keep the first-seen order."""
    order: List[int] = []
    acc: Dict[int, float] = {}
    for expert_id, weight in pairs:
        if expert_id not in acc:
            order.append(expert_id)
            acc[expert_id] = f32(0.0)
        acc[expert_id] = f32_add(acc[expert_id], weight)
    if len(order) > MAX_TOPK:
        raise MoeError("deduped expert list exceeds MAX_TOPK")
    return [(expert_id, acc[expert_id]) for expert_id in order]


def dspark_union(per_token: Sequence[Sequence[Tuple[int, float]]]) -> List[int]:
    """Batched union of deduped expert ids in first-seen token-major order."""
    seen: List[int] = []
    for routes in per_token:
        for expert_id, _weight in routes:
            if expert_id not in seen:
                seen.append(expert_id)
    return seen


@dataclass(frozen=True)
class Dispatch:
    tile_begin: int
    tile_count: int
    max_tiles_per_wg: int
    workgroups: int


def plan_dispatches(
    tile_count: int,
    slice_budget: int = DEFAULT_SLICE_TILES,
    max_workgroups: int = DEFAULT_MAX_WORKGROUPS,
) -> List[Dispatch]:
    if slice_budget < 1 or max_workgroups < 1 or tile_count < 0:
        raise MoeError("invalid dispatch plan inputs")
    if tile_count == 0:
        return []
    per_dispatch = slice_budget * max_workgroups
    plan: List[Dispatch] = []
    begin = 0
    while begin < tile_count:
        count = min(per_dispatch, tile_count - begin)
        workgroups = min(max_workgroups, count)
        max_tiles = (count + workgroups - 1) // workgroups
        if max_tiles < 1 or max_tiles > slice_budget:
            raise MoeError("slice cap was not honored")
        if workgroups * max_tiles < count:
            raise MoeError("dispatch does not cover its tiles")
        plan.append(Dispatch(begin, count, max_tiles, workgroups))
        begin += count
    return plan


def claim_tiles_rr(
    tile_begin: int, tile_count: int, workgroups: int, max_tiles_per_wg: int
) -> List[List[int]]:
    """Lockstep round-robin. One legal atomicAdd interleaving."""
    claims: List[List[int]] = [[] for _ in range(workgroups)]
    finished = [False] * workgroups
    cursor = 0
    for _round in range(max_tiles_per_wg):
        for wg in range(workgroups):
            if finished[wg]:
                continue
            claimed = cursor
            cursor += 1
            if claimed >= tile_count:
                finished[wg] = True
                continue
            claims[wg].append(tile_begin + claimed)
    return claims


def claim_tiles_ordered(
    tile_begin: int, tile_count: int, workgroups: int, max_tiles_per_wg: int
) -> List[List[int]]:
    """Each workgroup runs its capped loop before the next starts."""
    claims: List[List[int]] = [[] for _ in range(workgroups)]
    cursor = 0
    for wg in range(workgroups):
        if cursor >= tile_count:
            break
        for _step in range(max_tiles_per_wg):
            if cursor >= tile_count:
                break
            claims[wg].append(tile_begin + cursor)
            cursor += 1
    return claims


def claims_cover(claims: Sequence[Sequence[int]], tile_begin: int, tile_count: int) -> bool:
    got = [tile for wg in claims for tile in wg]
    return sorted(got) == list(range(tile_begin, tile_begin + tile_count))


def _check_claim_cap(claims: Sequence[Sequence[int]], cap: int) -> None:
    for wg in claims:
        if len(wg) > cap:
            raise MoeError("workgroup exceeded the tile cap")


@dataclass
class ExpertIn:
    expert_id: int
    format: int
    blob: bytes


@dataclass
class Problem:
    hidden_dim: int
    n_dim: int
    experts: List[ExpertIn]
    routes: List[List[Tuple[int, float]]]
    activations: List[List[float]]


@dataclass
class Built:
    deduped: List[List[Tuple[int, float]]]
    union_ids: List[int]
    arena: bytes
    expert_descs: List[bytes]
    token_descs: List[bytes]
    tile_descs: List[bytes]
    tiles: List[Tuple[int, int, int]]
    dispatches: List[Dispatch]
    pushes: List[bytes]
    claim_rr: List[List[List[int]]]
    claim_ordered: List[List[List[int]]]
    y: List[List[float]]


def _expected_blob_bytes(fmt: int, k_dim: int, n_dim: int) -> int:
    if fmt == FORMAT_Q4_0:
        return n_dim * _q4_0_row_bytes(k_dim)
    if fmt == FORMAT_Q4_G64:
        return n_dim * _g64_row_bytes(k_dim)
    raise MoeError("unknown expert format")


def _blocks_per_row(fmt: int, k_dim: int) -> int:
    if fmt == FORMAT_Q4_0:
        return k_dim // QK4_0
    if fmt == FORMAT_Q4_G64:
        return k_dim // QK4_G64
    raise MoeError("unknown expert format")


def _payload_align(fmt: int) -> int:
    if fmt == FORMAT_Q4_0:
        return ALIGN16
    if fmt == FORMAT_Q4_G64:
        return CACHELINE
    raise MoeError("unknown expert format")


def pack_expert_desc(
    expert_id: int,
    fmt: int,
    k_dim: int,
    n_dim: int,
    weight_offset: int,
    weight_bytes: int,
    blocks_per_row: int,
) -> bytes:
    blob = bytearray(CACHELINE)
    struct.pack_into(
        "<8I",
        blob,
        0,
        expert_id,
        fmt,
        k_dim,
        n_dim,
        weight_offset,
        weight_bytes,
        blocks_per_row,
        0,
    )
    return bytes(blob)


def pack_token_desc(indices: Sequence[int], weights: Sequence[float]) -> bytes:
    if len(indices) != len(weights) or len(indices) > MAX_TOPK:
        raise MoeError("token descriptor expert list is invalid")
    blob = bytearray(128)
    struct.pack_into("<2I", blob, 0, len(indices), 0)
    ids = list(indices) + [0] * (MAX_TOPK - len(indices))
    ws = [f32(w) for w in weights] + [f32(0.0)] * (MAX_TOPK - len(weights))
    struct.pack_into("<8I", blob, 8, *ids)
    struct.pack_into("<8f", blob, 40, *ws)
    return bytes(blob)


def pack_tile_desc(token_index: int, row_begin: int, row_count: int) -> bytes:
    blob = bytearray(CACHELINE)
    struct.pack_into("<4I", blob, 0, token_index, row_begin, row_count, 0)
    return bytes(blob)


def pack_push(
    tile_count: int,
    max_tiles_per_wg: int,
    hidden_dim: int,
    n_dim: int,
    batch_tokens: int,
) -> bytes:
    return struct.pack(
        "<8I",
        tile_count,
        max_tiles_per_wg,
        hidden_dim,
        n_dim,
        batch_tokens,
        LOCAL_SIZE,
        0,
        0,
    )


def build_problem(
    problem: Problem,
    slice_budget: int = DEFAULT_SLICE_TILES,
    max_workgroups: int = DEFAULT_MAX_WORKGROUPS,
) -> Built:
    if problem.hidden_dim <= 0 or problem.n_dim <= 0:
        raise MoeError("empty matvec")
    if len(problem.routes) != len(problem.activations):
        raise MoeError("route/activation batch mismatch")
    catalog: Dict[int, ExpertIn] = {}
    for expert in problem.experts:
        if expert.expert_id in catalog:
            raise MoeError("duplicate expert id in catalog")
        catalog[expert.expert_id] = expert
    deduped: List[List[Tuple[int, float]]] = []
    activations: List[List[float]] = []
    for token_routes, raw_x in zip(problem.routes, problem.activations):
        if len(raw_x) != problem.hidden_dim:
            raise MoeError("activation length does not match K")
        cleaned = dedupe_routes([(int(eid), f32(w)) for eid, w in token_routes])
        for expert_id, _weight in cleaned:
            if expert_id not in catalog:
                raise MoeError("route names an expert that has no weights")
        deduped.append(cleaned)
        activations.append([f32(v) for v in raw_x])
    union_ids = dspark_union(deduped)
    arena = bytearray()
    expert_descs: List[bytes] = []
    slot_of: Dict[int, int] = {}
    for expert_id in union_ids:
        expert = catalog[expert_id]
        align = _payload_align(expert.format)
        offset = align_up(len(arena), align)
        if offset != len(arena):
            arena.extend(b"\x00" * (offset - len(arena)))
        expect = _expected_blob_bytes(expert.format, problem.hidden_dim, problem.n_dim)
        if len(expert.blob) != expect:
            raise MoeError("expert blob size does not match K, N, and format")
        if expert.format == FORMAT_Q4_0 and offset % ALIGN16 != 0:
            raise MoeError("Q4_0 expert base is not 16-byte aligned")
        if expert.format == FORMAT_Q4_G64 and offset % CACHELINE != 0:
            raise MoeError("group-64 expert base is not 64-byte aligned")
        arena.extend(expert.blob)
        blocks = _blocks_per_row(expert.format, problem.hidden_dim)
        expert_descs.append(
            pack_expert_desc(
                expert.expert_id,
                expert.format,
                problem.hidden_dim,
                problem.n_dim,
                offset,
                len(expert.blob),
                blocks,
            )
        )
        slot_of[expert_id] = len(expert_descs) - 1
    arena.extend(b"\x00" * ((align_up(len(arena), CACHELINE) - len(arena))))
    token_descs = [
        pack_token_desc(
            [slot_of[expert_id] for expert_id, _w in routes],
            [w for _eid, w in routes],
        )
        for routes in deduped
    ]
    tiles: List[Tuple[int, int, int]] = []
    for token_index in range(len(deduped)):
        row = 0
        while row < problem.n_dim:
            count = min(LOCAL_SIZE, problem.n_dim - row)
            tiles.append((token_index, row, count))
            row += count
    tile_descs = [pack_tile_desc(*tile) for tile in tiles]
    dispatches = plan_dispatches(len(tiles), slice_budget, max_workgroups)
    pushes: List[bytes] = []
    claim_rr: List[List[List[int]]] = []
    claim_ordered: List[List[List[int]]] = []
    for disp in dispatches:
        if len(pack_push(0, 0, 0, 0, 0)) != PUSH_BYTES:
            raise MoeError("push constant size drifted")
        pushes.append(
            pack_push(
                disp.tile_count,
                disp.max_tiles_per_wg,
                problem.hidden_dim,
                problem.n_dim,
                len(deduped),
            )
        )
        rr = claim_tiles_rr(
            disp.tile_begin, disp.tile_count, disp.workgroups, disp.max_tiles_per_wg
        )
        ordered = claim_tiles_ordered(
            disp.tile_begin, disp.tile_count, disp.workgroups, disp.max_tiles_per_wg
        )
        _check_claim_cap(rr, disp.max_tiles_per_wg)
        _check_claim_cap(ordered, disp.max_tiles_per_wg)
        if not claims_cover(rr, disp.tile_begin, disp.tile_count):
            raise MoeError("round-robin claims missed a tile")
        if not claims_cover(ordered, disp.tile_begin, disp.tile_count):
            raise MoeError("ordered claims missed a tile")
        claim_rr.append(rr)
        claim_ordered.append(ordered)
    y = evaluate_rows(bytes(arena), expert_descs, deduped, slot_of, activations, problem.n_dim, problem.hidden_dim, catalog)
    return Built(
        deduped=deduped,
        union_ids=union_ids,
        arena=bytes(arena),
        expert_descs=expert_descs,
        token_descs=token_descs,
        tile_descs=tile_descs,
        tiles=tiles,
        dispatches=dispatches,
        pushes=pushes,
        claim_rr=claim_rr,
        claim_ordered=claim_ordered,
        y=y,
    )


def evaluate_rows(
    arena: bytes,
    expert_descs: Sequence[bytes],
    deduped: Sequence[Sequence[Tuple[int, float]]],
    slot_of: Dict[int, int],
    activations: Sequence[Sequence[float]],
    n_dim: int,
    hidden_dim: int,
    catalog: Dict[int, ExpertIn],
) -> List[List[float]]:
    offsets = []
    formats = []
    for desc in expert_descs:
        expert_id, fmt, k_dim, n_desc, weight_offset, weight_bytes, blocks, reserved = struct.unpack_from(
            "<8I", desc, 0
        )
        if k_dim != hidden_dim or n_desc != n_dim or reserved != 0:
            raise MoeError("expert descriptor does not match the problem")
        if weight_offset % ALIGN16 != 0:
            raise MoeError("weight_offset is not 16-byte aligned")
        if fmt == FORMAT_Q4_G64 and weight_offset % CACHELINE != 0:
            raise MoeError("group-64 weight_offset is not 64-byte aligned")
        if blocks != _blocks_per_row(fmt, hidden_dim):
            raise MoeError("blocks_per_row mismatch")
        if weight_bytes != _expected_blob_bytes(fmt, hidden_dim, n_dim):
            raise MoeError("weight_bytes mismatch")
        offsets.append(weight_offset)
        formats.append(fmt)
        if catalog[expert_id].format != fmt:
            raise MoeError("descriptor format drifted")
    y: List[List[float]] = []
    for token_index, routes in enumerate(deduped):
        row_out: List[float] = []
        x_row = activations[token_index]
        for row in range(n_dim):
            acc = f32(0.0)
            for expert_id, weight in routes:
                slot = slot_of[expert_id]
                if formats[slot] == FORMAT_Q4_0:
                    partial = dot_q4_0(arena, offsets[slot], row, hidden_dim, x_row)
                else:
                    partial = dot_q4_g64(arena, offsets[slot], row, hidden_dim, x_row)
                acc = f32_add(acc, f32_mul(weight, partial))
            row_out.append(acc)
        y.append(row_out)
    return y


def write_fixture(
    problem: Problem,
    built: Built,
    abs_tol: str = "0",
    slice_budget: int = DEFAULT_SLICE_TILES,
    max_workgroups: int = DEFAULT_MAX_WORKGROUPS,
) -> str:
    lines = [
        "FREEPVR_MOE_FIXTURE 1",
        f"hidden {problem.hidden_dim}",
        f"n_dim {problem.n_dim}",
        f"rows_per_tile {LOCAL_SIZE}",
        f"slice_budget {slice_budget}",
        f"max_workgroups {max_workgroups}",
        f"abs_tol {abs_tol}",
    ]
    for expert in problem.experts:
        lines.append(f"expert {expert.expert_id} {expert.format} {expert.blob.hex()}")
    for token_index, routes in enumerate(problem.routes):
        lines.append(f"token {token_index}")
        for expert_id, weight in routes:
            lines.append(f"route {expert_id} {hexfloat(weight)}")
        lines.append("x " + " ".join(hexfloat(v) for v in problem.activations[token_index]))
    lines.append("union " + " ".join(str(expert_id) for expert_id in built.union_ids))
    for token_index, routes in enumerate(built.deduped):
        for expert_id, weight in routes:
            lines.append(f"deduped {token_index} {expert_id} {hexfloat(weight)}")
    for index, disp in enumerate(built.dispatches):
        lines.append(
            f"dispatch {index} {disp.tile_begin} {disp.tile_count} "
            f"{disp.max_tiles_per_wg} {disp.workgroups}"
        )
        lines.append(f"push {index} {built.pushes[index].hex()}")
        for wg, claimed in enumerate(built.claim_rr[index]):
            body = " ".join(str(tile) for tile in claimed) if claimed else "-"
            lines.append(f"claim_rr {index} {wg} {body}")
        for wg, claimed in enumerate(built.claim_ordered[index]):
            body = " ".join(str(tile) for tile in claimed) if claimed else "-"
            lines.append(f"claim_ordered {index} {wg} {body}")
    for index, desc in enumerate(built.tile_descs):
        lines.append(f"tile {index} {desc.hex()}")
    for index, desc in enumerate(built.token_descs):
        lines.append(f"token_desc {index} {desc.hex()}")
    for index, desc in enumerate(built.expert_descs):
        lines.append(f"expert_desc {index} {desc.hex()}")
    lines.append(f"arena {built.arena.hex()}")
    lines.append(f"counter {'00' * CACHELINE}")
    for token_index, row in enumerate(built.y):
        lines.append(f"y {token_index} " + " ".join(hexfloat(v) for v in row))
    lines.append("end")
    return "\n".join(lines) + "\n"


def _strip_shader_comments(text: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    kept: List[str] = []
    for line in no_block.splitlines():
        if "//" in line:
            line = line[: line.find("//")]
        kept.append(line)
    return "\n".join(kept)


def lint_backslash_comments(text: str, label: str) -> None:
    for lineno, line in enumerate(text.splitlines(), 1):
        marker = line.find("//")
        if marker == -1:
            continue
        if line[marker:].endswith("\\"):
            raise MoeError(f"{label}:{lineno} has a backslash-continued // comment")


def lint_shader_source(text: str, label: str = "moe_routed_dispatch.comp") -> None:
    lint_backslash_comments(text, label)
    head = "\n".join(text.splitlines()[:5])
    if not text.startswith("#version 460\n"):
        raise MoeError("shader must start with #version 460")
    if "SPDX-License-Identifier: Apache-2.0" not in head:
        raise MoeError("shader is missing the SPDX header")
    code = _strip_shader_comments(text)
    if "local_size_x = 128" not in code:
        raise MoeError("shader is not a 128-wide workgroup")
    loop = re.search(
        r"for\s*\(\s*uint\s+claim_i\s*=\s*0u\s*;\s*claim_i\s*<\s*pc\.max_tiles_per_wg\s*;\s*claim_i\+\+\s*\)",
        code,
    )
    if loop is None:
        raise MoeError("claim loop is not capped by pc.max_tiles_per_wg")
    atomics = re.findall(r"\batomicAdd\s*\(", code)
    if atomics != ["atomicAdd("]:
        raise MoeError("shader must contain exactly one atomicAdd")
    if "atomicAdd(counters.tile_cursor, 1u)" not in code:
        raise MoeError("atomicAdd target is not the monotonic tile cursor")
    if code.count("barrier()") < 2:
        raise MoeError("claim loop needs a publish barrier and a reuse barrier")
    forbidden = (
        (r"\bwhile\b", "unbounded while"),
        (r"for\s*\(\s*;", "open-ended for"),
        (r"\batomicCompSwap\s*\(", "compare-swap lock"),
        (r"\batomicExchange\s*\(", "exchange lock"),
        (r"\bspin", "spin"),
        (r"\bdo\s*\{", "do loop"),
    )
    for pattern, message in forbidden:
        if re.search(pattern, code):
            raise MoeError("shader failed the bounded-loop lint: " + message)


def lint_repo_sources() -> None:
    lint_shader_source(SHADER_PATH.read_text(encoding="utf-8"), SHADER_PATH.name)
    for path in (HEADER_PATH, HOST_SRC):
        lint_backslash_comments(path.read_text(encoding="utf-8"), path.name)


def hand_q4_0_case() -> Tuple[Problem, List[float]]:
    """One token, duplicate routes summed, one nonzero Q4_0 weight. y = 6."""
    nibbles = [8] * QK4_0
    nibbles[0] = 9
    rows = [nibbles]
    # K = 32, one block. Scale 1, x0 = 3, merged route weight 2.
    # w0 = 1 * (9 - 8) = 1, dot = 3, y = 2 * 3 = 6.
    problem = Problem(
        hidden_dim=QK4_0,
        n_dim=1,
        experts=[ExpertIn(1, FORMAT_Q4_0, pack_q4_0_matrix(rows, 1.0))],
        routes=[[(1, 1.0), (1, 1.0)]],
        activations=[[3.0] + [0.0] * (QK4_0 - 1)],
    )
    return problem, [6.0]


def hand_g64_case() -> Tuple[Problem, List[float]]:
    """Group-64 affine. scale 0.5, zero 8, nibble0 12, route 0.5, x0 4. y = 4."""
    nibbles = [8] * QK4_G64
    nibbles[0] = 12
    problem = Problem(
        hidden_dim=QK4_G64,
        n_dim=1,
        experts=[ExpertIn(4, FORMAT_Q4_G64, pack_q4_g64_matrix([nibbles], 0.5, 8.0))],
        routes=[[(4, 0.5)]],
        activations=[[4.0] + [0.0] * (QK4_G64 - 1)],
    )
    return problem, [4.0]


def hand_dspark_case() -> Tuple[Problem, List[List[float]]]:
    """Two tokens. Union order is expert 4 then expert 1. y = [8, 12]."""
    g_nibbles = [8] * QK4_G64
    g_nibbles[0] = 12
    q_row = [8] * QK4_G64
    q_row[0] = 9
    g_blob = pack_q4_g64_matrix([g_nibbles], 0.5, 8.0)
    q_blob = pack_q4_0_matrix([q_row], 1.0)
    x = [4.0] + [0.0] * (QK4_G64 - 1)
    problem = Problem(
        hidden_dim=QK4_G64,
        n_dim=1,
        experts=[
            ExpertIn(1, FORMAT_Q4_0, q_blob),
            ExpertIn(4, FORMAT_Q4_G64, g_blob),
        ],
        routes=[
            [(4, 0.5), (4, 0.5)],
            [(4, 1.0), (1, 1.0)],
        ],
        activations=[list(x), list(x)],
    )
    return problem, [[8.0], [12.0]]


def check_hand_cases() -> None:
    q_problem, q_y = hand_q4_0_case()
    built = build_problem(q_problem)
    if built.deduped != [[(1, f32(2.0))]]:
        raise MoeError("Q4_0 duplicate routes were not summed in first-seen order")
    if built.union_ids != [1]:
        raise MoeError("single-expert union drifted")
    if built.y != [q_y] and built.y != [[f32(v) for v in q_y]]:
        raise MoeError(f"Q4_0 proof vector y {built.y} != {q_y}")
    if f32_bits(built.y[0][0]) != f32_bits(6.0):
        raise MoeError("Q4_0 proof vector is not bit-exact 6")
    g_problem, g_y = hand_g64_case()
    g_built = build_problem(g_problem)
    if f32_bits(g_built.y[0][0]) != f32_bits(g_y[0]):
        raise MoeError("group-64 proof vector is not bit-exact 4")
    d_problem, d_y = hand_dspark_case()
    d_built = build_problem(d_problem)
    if d_built.union_ids != [4, 1]:
        raise MoeError("DSpark union order is not first-seen token-major")
    if d_built.deduped[0] != [(4, f32(1.0))]:
        raise MoeError("DSpark token 0 did not dedupe expert 4")
    if [f32_bits(v) for row in d_built.y for v in row] != [f32_bits(v) for row in d_y for v in row]:
        raise MoeError(f"DSpark y {d_built.y} != {d_y}")
    if struct.unpack_from("<I", d_built.expert_descs[0], 16)[0] % CACHELINE != 0:
        raise MoeError("first group-64 payload is not cacheline aligned")
    q_off = struct.unpack_from("<I", d_built.expert_descs[1], 16)[0]
    if q_off % ALIGN16 != 0:
        raise MoeError("Q4_0 payload is not 16-byte aligned")
    if q_off != CACHELINE:
        raise MoeError("Q4_0 expert did not start on the next cache line after a 64-byte group")


def check_scheduler() -> None:
    if slice_budget_for_tile_us(ABI["FREEPVR_MOE_EXAMPLE_TILE_US"], ABI["FREEPVR_MOE_EXAMPLE_SLICE_MS"]) != DEFAULT_SLICE_TILES:
        raise MoeError("example 8 ms slice does not match the default tile cap")
    wide = plan_dispatches(4, DEFAULT_SLICE_TILES, 2)
    if len(wide) != 1 or wide[0] != Dispatch(0, 4, 2, 2):
        raise MoeError("4-tile plan drifted")
    rr = claim_tiles_rr(0, 4, 2, 2)
    ordered = claim_tiles_ordered(0, 4, 2, 2)
    if rr != [[0, 2], [1, 3]]:
        raise MoeError("round-robin claim map drifted")
    if ordered != [[0, 1], [2, 3]]:
        raise MoeError("ordered claim map drifted")
    short = claim_tiles_rr(0, 4, 2, 1)
    if short != [[0], [1]]:
        raise MoeError("capped round-robin should leave tiles 2 and 3 unclaimed")
    if claims_cover(short, 0, 4):
        raise MoeError("insufficient cap must not report full coverage")
    split = plan_dispatches(200, 32, 4)
    if split != [Dispatch(0, 128, 32, 4), Dispatch(128, 72, 18, 4)]:
        raise MoeError("200-tile slice split drifted")
    for disp in split:
        if disp.max_tiles_per_wg > 32:
            raise MoeError("slice exceeded the per-workgroup cap")


def check_fp16_and_sizes() -> None:
    vectors = {
        0x0000: 0.0,
        0x3C00: 1.0,
        0x3800: 0.5,
        0x4000: 2.0,
        0xC000: -2.0,
        0x0400: 2.0 ** -14,
    }
    for half, value in vectors.items():
        if f32_bits(fp16_to_fp32(half)) != f32_bits(value):
            raise MoeError(f"fp16 0x{half:04x} did not decode")
        if fp32_to_fp16(value) != half:
            raise MoeError(f"fp32 {value} did not encode to 0x{half:04x}")
    if fp16_to_fp32_bits(0x0001) == 0:
        raise MoeError("smallest fp16 subnormal collapsed to zero")
    if struct.calcsize("<8I") != PUSH_BYTES:
        raise MoeError("push struct size")
    if struct.calcsize("<16I") != CACHELINE:
        raise MoeError("cacheline struct size")
    if struct.calcsize("<2I8I8f14I") != 128:
        raise MoeError("token struct size")
    if struct.calcsize("<2I8I") != 40:
        raise MoeError("route_w offset")
    header = HEADER_PATH.read_text(encoding="utf-8")
    for snippet in (
        "sizeof(struct FreepvrMoePush) == FREEPVR_MOE_PUSH_BYTES",
        "sizeof(struct FreepvrMoeCounter) == 64",
        "sizeof(struct FreepvrMoeTile) == 64",
        "sizeof(struct FreepvrMoeToken) == 128",
        "sizeof(struct FreepvrMoeExpert) == 64",
        "sizeof(struct FreepvrMoeQ4G64Block) == 64",
        "offsetof(struct FreepvrMoeExpert, weight_offset) == 16",
        "offsetof(struct FreepvrMoeToken, route_w) == 40",
        "offsetof(struct FreepvrMoeQ4G64Block, qs) == 16",
    ):
        if snippet not in header:
            raise MoeError("ABI header missing " + snippet)


def check_negative_lints() -> None:
    bad = SHADER_PATH.read_text(encoding="utf-8") + "\nvoid lock_loop() { while (true) { atomicCompSwap(counters.tile_cursor, 0u, 0u); } }\n"
    try:
        lint_shader_source(bad, "bad.comp")
    except MoeError:
        return
    raise MoeError("linter accepted an unbounded lock loop")


def run_self_test() -> int:
    try:
        check_fp16_and_sizes()
        check_scheduler()
        check_hand_cases()
        lint_repo_sources()
        check_negative_lints()
    except (MoeError, OSError, RuntimeError) as exc:
        print(f"[moe-self-test] FAIL: {exc}", file=sys.stderr)
        return 1
    print("[moe-self-test] PASS: ABI, scheduler, Q4_0, group-64, DSpark union, shader lint")
    return 0


def tool_available(name: str) -> bool:
    return shutil.which(name) is not None


def compile_shader(out_dir: Path, target_env: str = "vulkan1.2") -> Path:
    compiler = "glslangValidator" if tool_available("glslangValidator") else "glslc"
    if compiler == "glslc" and not tool_available("glslc"):
        raise MoeError("neither glslangValidator nor glslc is installed")
    if not tool_available("spirv-val"):
        raise MoeError("spirv-val is not installed")
    out_dir.mkdir(parents=True, exist_ok=True)
    spv_path = out_dir / "moe_routed_dispatch.spv"
    if compiler == "glslangValidator":
        cmd = [
            "glslangValidator",
            "-V",
            "--target-env",
            target_env,
            "-o",
            str(spv_path),
            str(SHADER_PATH),
        ]
    else:
        cmd = [
            "glslc",
            "--target-env",
            target_env,
            "-fshader-stage=compute",
            "-o",
            str(spv_path),
            str(SHADER_PATH),
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise MoeError(f"{compiler} failed\n{proc.stdout}\n{proc.stderr}")
    val = subprocess.run(
        ["spirv-val", "--target-env", target_env, str(spv_path)],
        capture_output=True,
        text=True,
    )
    if val.returncode != 0:
        raise MoeError(f"spirv-val failed\n{val.stdout}\n{val.stderr}")
    magic = spv_path.read_bytes()[:4]
    if magic not in (b"\x03\x02\x23\x07", b"\x07\x23\x02\x03"):
        raise MoeError("compiled shader is not SPIR-V")
    return spv_path


def validate_spirv(target_env: str = "vulkan1.2") -> int:
    try:
        lint_shader_source(SHADER_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="freepvr_moe_spv_") as tmp:
            spv_path = compile_shader(Path(tmp), target_env)
            print(f"[moe-spirv] PASS: {spv_path.name} spirv-val --target-env {target_env}")
    except (MoeError, OSError) as exc:
        print(f"[moe-spirv] FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Volcanic routed-MoE host reference")
    parser.add_argument("--self-test", action="store_true", help="Run the stdlib proof vectors and shader lint")
    parser.add_argument("--validate-spirv", action="store_true", help="Compile the kernel and run spirv-val")
    parser.add_argument("--target-env", default="vulkan1.2")
    args = parser.parse_args(argv)
    if not args.self_test and not args.validate_spirv:
        parser.error("pass --self-test and/or --validate-spirv")
    status = 0
    if args.self_test:
        status = run_self_test()
    if status == 0 and args.validate_spirv:
        status = validate_spirv(args.target_env)
    return status


if __name__ == "__main__":
    sys.exit(main())
