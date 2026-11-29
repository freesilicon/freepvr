// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FreePVR Contributors
//
// CPU reference and ABI self-test for the Volcanic routed-MoE kernel.
// The Vulkan 1.2 feature chain is compiled when vulkan/vulkan.h is present.
// Device creation is not invoked by the self-test.

#include "moe_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(__has_include)
#if __has_include(<vulkan/vulkan.h>)
#include <vulkan/vulkan.h>
#define FREEPVR_MOE_HAS_VULKAN 1
#endif
#endif

namespace {

struct Status {
    bool ok;
    std::string error;
    Status() : ok(true), error() {}
    void fail(const std::string& message) {
        if (ok) {
            ok = false;
            error = message;
        }
    }
};

struct ExpertBlob {
    uint32_t expert_id;
    uint32_t format;
    std::vector<uint8_t> blob;
};

struct Problem {
    uint32_t hidden_dim;
    uint32_t n_dim;
    uint32_t slice_budget;
    uint32_t max_workgroups;
    std::vector<ExpertBlob> experts;
    std::vector<std::vector<std::pair<uint32_t, float> > > routes;
    std::vector<std::vector<float> > activations;
};

struct Dispatch {
    uint32_t tile_begin;
    uint32_t tile_count;
    uint32_t max_tiles_per_wg;
    uint32_t workgroups;
};

struct Built {
    std::vector<std::vector<std::pair<uint32_t, float> > > deduped;
    std::vector<uint32_t> union_ids;
    std::vector<uint8_t> arena;
    std::vector<std::vector<uint8_t> > expert_descs;
    std::vector<std::vector<uint8_t> > token_descs;
    std::vector<std::vector<uint8_t> > tile_descs;
    std::vector<Dispatch> dispatches;
    std::vector<std::vector<uint8_t> > pushes;
    std::vector<std::vector<std::vector<uint32_t> > > claim_rr;
    std::vector<std::vector<std::vector<uint32_t> > > claim_ordered;
    std::vector<std::vector<float> > y;
};

uint32_t f32_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float bits_to_f32(uint32_t bits) {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t fp16_to_fp32_bits(uint16_t half) {
    uint32_t sign = (uint32_t)(half & 0x8000u) << 16;
    uint32_t rest = (uint32_t)(half & 0x7FFFu);
    if (rest >= 0x7C00u) {
        uint32_t mant = rest & 0x03FFu;
        return sign | 0x7F800000u | (mant << 13);
    }
    if (rest == 0u) {
        return sign;
    }
    if (rest < 0x0400u) {
        uint32_t mant = rest;
        uint32_t exp = 127u - 14u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            exp -= 1u;
        }
        mant &= 0x03FFu;
        return sign | (exp << 23) | (mant << 13);
    }
    return sign | ((rest + ((127u - 15u) << 10)) << 13);
}

float fp16_to_fp32(uint16_t half) {
    return bits_to_f32(fp16_to_fp32_bits(half));
}

uint16_t fp32_to_fp16(float value) {
    uint32_t bits = f32_bits(value);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 255u) {
        if (mant == 0u) {
            return (uint16_t)(sign | 0x7C00u);
        }
        uint32_t nan_mant = mant >> 13;
        if (nan_mant == 0u) {
            nan_mant = 1u;
        }
        return (uint16_t)(sign | 0x7C00u | nan_mant);
    }
    int exp16 = (int)exp - 127 + 15;
    if (exp16 >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp16 <= 0) {
        if (exp16 < -10) {
            return (uint16_t)sign;
        }
        uint32_t full = mant | 0x800000u;
        uint32_t shift = (uint32_t)(1 - exp16);
        uint32_t shifted = full >> (shift + 13u);
        uint32_t round_bit = (full >> (shift + 12u)) & 1u;
        uint32_t sticky_mask = (1u << (shift + 12u)) - 1u;
        uint32_t sticky = (full & sticky_mask) != 0u ? 1u : 0u;
        if (round_bit != 0u && (sticky != 0u || (shifted & 1u) != 0u)) {
            shifted += 1u;
        }
        return (uint16_t)(sign | (shifted & 0x3FFu));
    }
    uint32_t half_mant = mant >> 13;
    uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t sticky = mant & 0xFFFu;
    if (round_bit != 0u && (sticky != 0u || (half_mant & 1u) != 0u)) {
        half_mant += 1u;
    }
    if (half_mant == 0x400u) {
        half_mant = 0u;
        exp16 += 1;
        if (exp16 >= 31) {
            return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)(exp16 & 0x1F) << 10) | (half_mant & 0x3FFu));
}

bool align_up_u32(uint32_t value, uint32_t alignment, uint32_t* out) {
    if (alignment == 0u || (alignment & (alignment - 1u)) != 0u) {
        return false;
    }
    uint64_t wide = (uint64_t)value + (uint64_t)alignment - 1u;
    wide &= ~((uint64_t)alignment - 1u);
    if (wide > 0xFFFFFFFFull) {
        return false;
    }
    *out = (uint32_t)wide;
    return true;
}

uint32_t payload_align(uint32_t format) {
    if (format == FREEPVR_MOE_FORMAT_Q4_G64) {
        return FREEPVR_MOE_CACHELINE_BYTES;
    }
    return FREEPVR_MOE_ALIGN_BYTES;
}

uint32_t blocks_per_row(uint32_t format, uint32_t k_dim) {
    if (format == FREEPVR_MOE_FORMAT_Q4_0) {
        return k_dim / FREEPVR_MOE_QK4_0;
    }
    return k_dim / FREEPVR_MOE_QK4_G64;
}

bool expected_blob_bytes(uint32_t format, uint32_t k_dim, uint32_t n_dim, uint32_t* out) {
    uint64_t bytes = 0;
    if (format == FREEPVR_MOE_FORMAT_Q4_0) {
        bytes = (uint64_t)n_dim * (uint64_t)blocks_per_row(format, k_dim) *
                (uint64_t)FREEPVR_MOE_Q4_0_BLOCK_BYTES;
    } else if (format == FREEPVR_MOE_FORMAT_Q4_G64) {
        bytes = (uint64_t)n_dim * (uint64_t)blocks_per_row(format, k_dim) *
                (uint64_t)FREEPVR_MOE_Q4_G64_BLOCK_BYTES;
    } else {
        return false;
    }
    if (bytes > 0xFFFFFFFFull) {
        return false;
    }
    *out = (uint32_t)bytes;
    return true;
}

std::vector<uint8_t> pack_q4_0_matrix(const std::vector<int>& row, float scale) {
    std::vector<uint8_t> out;
    if ((row.size() % FREEPVR_MOE_QK4_0) != 0u) {
        return out;
    }
    uint16_t half = fp32_to_fp16(scale);
    for (uint32_t base = 0; base < row.size(); base += FREEPVR_MOE_QK4_0) {
        uint8_t block[FREEPVR_MOE_Q4_0_BLOCK_BYTES];
        std::memset(block, 0, sizeof(block));
        block[0] = (uint8_t)(half & 0xFFu);
        block[1] = (uint8_t)((half >> 8) & 0xFFu);
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t lo = (uint32_t)row[base + j] & 0xFu;
            uint32_t hi = (uint32_t)row[base + j + 16u] & 0xFu;
            block[2u + j] = (uint8_t)(lo | (hi << 4));
        }
        out.insert(out.end(), block, block + FREEPVR_MOE_Q4_0_BLOCK_BYTES);
    }
    return out;
}

std::vector<uint8_t> pack_q4_g64_matrix(const std::vector<int>& row, float scale, float zero) {
    std::vector<uint8_t> out;
    if ((row.size() % FREEPVR_MOE_QK4_G64) != 0u) {
        return out;
    }
    for (uint32_t base = 0; base < row.size(); base += FREEPVR_MOE_QK4_G64) {
        FreepvrMoeQ4G64Block block;
        std::memset(&block, 0, sizeof(block));
        block.scale = scale;
        block.zero = zero;
        block.nibble_count = FREEPVR_MOE_QK4_G64;
        for (uint32_t j = 0; j < 32u; ++j) {
            uint32_t lo = (uint32_t)row[base + 2u * j] & 0xFu;
            uint32_t hi = (uint32_t)row[base + 2u * j + 1u] & 0xFu;
            block.qs[j] = (uint8_t)(lo | (hi << 4));
        }
        const uint8_t* raw = reinterpret_cast<const uint8_t*>(&block);
        out.insert(out.end(), raw, raw + sizeof(block));
    }
    return out;
}

float dot_q4_0(
    const std::vector<uint8_t>& arena,
    uint32_t weight_off,
    uint32_t row,
    uint32_t k_dim,
    const std::vector<float>& x_row,
    Status* status) {
    if ((k_dim % FREEPVR_MOE_QK4_0) != 0u) {
        status->fail("Q4_0 K is not a multiple of 32");
        return 0.0f;
    }
    if (x_row.size() != (size_t)k_dim) {
        status->fail("Q4_0 activation width does not match K");
        return 0.0f;
    }
    uint32_t nblocks = k_dim / FREEPVR_MOE_QK4_0;
    float acc = 0.0f;
    uint64_t row_base = (uint64_t)weight_off +
        (uint64_t)row * (uint64_t)nblocks * (uint64_t)FREEPVR_MOE_Q4_0_BLOCK_BYTES;
    for (uint32_t b = 0; b < nblocks; ++b) {
        uint64_t blk = row_base + (uint64_t)b * (uint64_t)FREEPVR_MOE_Q4_0_BLOCK_BYTES;
        if (blk > (uint64_t)arena.size() ||
            blk + FREEPVR_MOE_Q4_0_BLOCK_BYTES > (uint64_t)arena.size()) {
            status->fail("Q4_0 read past expert blob");
            return 0.0f;
        }
        uint16_t half = (uint16_t)(arena[blk] | (arena[blk + 1u] << 8));
        float scale = fp16_to_fp32(half);
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t q = arena[blk + 2u + j];
            float w0 = scale * (static_cast<float>(q & 0xFu) - 8.0f);
            float w1 = scale * (static_cast<float>(q >> 4) - 8.0f);
            uint32_t k0 = (b * FREEPVR_MOE_QK4_0) + j;
            acc += w0 * x_row[k0];
            acc += w1 * x_row[k0 + 16u];
        }
    }
    return acc;
}

float dot_q4_g64(
    const std::vector<uint8_t>& arena,
    uint32_t weight_off,
    uint32_t row,
    uint32_t k_dim,
    const std::vector<float>& x_row,
    Status* status) {
    if ((k_dim % FREEPVR_MOE_QK4_G64) != 0u) {
        status->fail("group-64 K is not a multiple of 64");
        return 0.0f;
    }
    if (x_row.size() != (size_t)k_dim) {
        status->fail("group-64 activation width does not match K");
        return 0.0f;
    }
    uint32_t nblocks = k_dim / FREEPVR_MOE_QK4_G64;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nblocks; ++b) {
        uint64_t blk = (uint64_t)weight_off +
            ((uint64_t)row * (uint64_t)nblocks + (uint64_t)b) *
                (uint64_t)FREEPVR_MOE_Q4_G64_BLOCK_BYTES;
        if (blk > (uint64_t)arena.size() ||
            blk + FREEPVR_MOE_Q4_G64_BLOCK_BYTES > (uint64_t)arena.size()) {
            status->fail("group-64 read past expert blob");
            return 0.0f;
        }
        float scale = 0.0f;
        float zero = 0.0f;
        uint32_t nibble_count = 0;
        uint32_t reserved = 0;
        std::memcpy(&scale, &arena[blk], 4);
        std::memcpy(&zero, &arena[blk + 4u], 4);
        std::memcpy(&nibble_count, &arena[blk + 8u], 4);
        std::memcpy(&reserved, &arena[blk + 12u], 4);
        if (nibble_count != FREEPVR_MOE_QK4_G64 || reserved != 0u) {
            status->fail("group-64 header is not the packed affine block");
            return 0.0f;
        }
        for (uint32_t i = 0; i < FREEPVR_MOE_QK4_G64; ++i) {
            uint32_t packed = arena[blk + 16u + (i >> 1)];
            uint32_t nibble = (packed >> ((i & 1u) * 4u)) & 0xFu;
            float weight = scale * (static_cast<float>(nibble) - zero);
            acc += weight * x_row[b * FREEPVR_MOE_QK4_G64 + i];
        }
    }
    return acc;
}

std::vector<std::pair<uint32_t, float> > dedupe_routes(
    const std::vector<std::pair<uint32_t, float> >& pairs, Status* status) {
    std::vector<uint32_t> order;
    std::map<uint32_t, float> acc;
    for (size_t i = 0; i < pairs.size(); ++i) {
        uint32_t expert_id = pairs[i].first;
        if (acc.find(expert_id) == acc.end()) {
            order.push_back(expert_id);
            acc[expert_id] = 0.0f;
        }
        acc[expert_id] += pairs[i].second;
    }
    if (order.size() > FREEPVR_MOE_MAX_TOPK) {
        status->fail("deduped expert list exceeds MAX_TOPK");
    }
    std::vector<std::pair<uint32_t, float> > out;
    for (size_t i = 0; i < order.size(); ++i) {
        out.push_back(std::make_pair(order[i], acc[order[i]]));
    }
    return out;
}

std::vector<uint32_t> dspark_union(
    const std::vector<std::vector<std::pair<uint32_t, float> > >& per_token) {
    std::vector<uint32_t> seen;
    for (size_t t = 0; t < per_token.size(); ++t) {
        for (size_t i = 0; i < per_token[t].size(); ++i) {
            uint32_t expert_id = per_token[t][i].first;
            bool found = false;
            for (size_t s = 0; s < seen.size(); ++s) {
                if (seen[s] == expert_id) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                seen.push_back(expert_id);
            }
        }
    }
    return seen;
}

std::vector<Dispatch> plan_dispatches(uint32_t tile_count, uint32_t slice_budget, uint32_t max_workgroups, Status* status) {
    std::vector<Dispatch> plan;
    if (slice_budget < 1u || max_workgroups < 1u) {
        status->fail("invalid dispatch plan inputs");
        return plan;
    }
    uint64_t per_dispatch = (uint64_t)slice_budget * (uint64_t)max_workgroups;
    if (per_dispatch > 0xFFFFFFFFull) {
        status->fail("dispatch plan overflows 32 bits");
        return plan;
    }
    uint32_t begin = 0;
    while (begin < tile_count) {
        uint32_t count = std::min((uint32_t)per_dispatch, tile_count - begin);
        uint32_t workgroups = std::min(max_workgroups, count);
        uint32_t max_tiles = (count + workgroups - 1u) / workgroups;
        uint64_t cover = (uint64_t)workgroups * (uint64_t)max_tiles;
        if (max_tiles < 1u || max_tiles > slice_budget ||
            cover < (uint64_t)count) {
            status->fail("slice cap was not honored");
            return plan;
        }
        Dispatch disp;
        disp.tile_begin = begin;
        disp.tile_count = count;
        disp.max_tiles_per_wg = max_tiles;
        disp.workgroups = workgroups;
        plan.push_back(disp);
        begin += count;
    }
    return plan;
}

std::vector<std::vector<uint32_t> > claim_tiles_rr(
    uint32_t tile_begin, uint32_t tile_count, uint32_t workgroups, uint32_t max_tiles_per_wg) {
    std::vector<std::vector<uint32_t> > claims(workgroups);
    std::vector<char> finished(workgroups, 0);
    uint32_t cursor = 0;
    for (uint32_t round = 0; round < max_tiles_per_wg; ++round) {
        for (uint32_t wg = 0; wg < workgroups; ++wg) {
            if (finished[wg]) {
                continue;
            }
            uint32_t claimed = cursor;
            cursor += 1u;
            if (claimed >= tile_count) {
                finished[wg] = 1;
                continue;
            }
            claims[wg].push_back(tile_begin + claimed);
        }
    }
    return claims;
}

std::vector<std::vector<uint32_t> > claim_tiles_ordered(
    uint32_t tile_begin, uint32_t tile_count, uint32_t workgroups, uint32_t max_tiles_per_wg) {
    std::vector<std::vector<uint32_t> > claims(workgroups);
    uint32_t cursor = 0;
    for (uint32_t wg = 0; wg < workgroups; ++wg) {
        if (cursor >= tile_count) {
            break;
        }
        for (uint32_t step = 0; step < max_tiles_per_wg; ++step) {
            if (cursor >= tile_count) {
                break;
            }
            claims[wg].push_back(tile_begin + cursor);
            cursor += 1u;
        }
    }
    return claims;
}

void store_u32(std::vector<uint8_t>* dst, uint32_t offset, uint32_t value) {
    std::memcpy(&(*dst)[offset], &value, 4);
}

void store_f32(std::vector<uint8_t>* dst, uint32_t offset, float value) {
    std::memcpy(&(*dst)[offset], &value, 4);
}

std::vector<uint8_t> pack_expert_desc(
    uint32_t expert_id,
    uint32_t format,
    uint32_t k_dim,
    uint32_t n_dim,
    uint32_t weight_offset,
    uint32_t weight_bytes,
    uint32_t blocks) {
    std::vector<uint8_t> blob(FREEPVR_MOE_CACHELINE_BYTES, 0);
    store_u32(&blob, 0, expert_id);
    store_u32(&blob, 4, format);
    store_u32(&blob, 8, k_dim);
    store_u32(&blob, 12, n_dim);
    store_u32(&blob, 16, weight_offset);
    store_u32(&blob, 20, weight_bytes);
    store_u32(&blob, 24, blocks);
    return blob;
}

std::vector<uint8_t> pack_token_desc(const std::vector<uint32_t>& indices, const std::vector<float>& weights) {
    std::vector<uint8_t> blob(128, 0);
    store_u32(&blob, 0, (uint32_t)indices.size());
    for (size_t i = 0; i < indices.size(); ++i) {
        store_u32(&blob, 8u + (uint32_t)i * 4u, indices[i]);
        store_f32(&blob, 40u + (uint32_t)i * 4u, weights[i]);
    }
    return blob;
}

std::vector<uint8_t> pack_tile_desc(uint32_t token_index, uint32_t row_begin, uint32_t row_count) {
    std::vector<uint8_t> blob(FREEPVR_MOE_CACHELINE_BYTES, 0);
    store_u32(&blob, 0, token_index);
    store_u32(&blob, 4, row_begin);
    store_u32(&blob, 8, row_count);
    return blob;
}

std::vector<uint8_t> pack_push(
    uint32_t tile_count, uint32_t max_tiles, uint32_t hidden_dim, uint32_t n_dim, uint32_t batch) {
    std::vector<uint8_t> blob(FREEPVR_MOE_PUSH_BYTES, 0);
    store_u32(&blob, 0, tile_count);
    store_u32(&blob, 4, max_tiles);
    store_u32(&blob, 8, hidden_dim);
    store_u32(&blob, 12, n_dim);
    store_u32(&blob, 16, batch);
    store_u32(&blob, 20, FREEPVR_MOE_LOCAL_SIZE_X);
    return blob;
}

bool build_problem(const Problem& problem, Built* built, Status* status) {
    if (problem.hidden_dim == 0u || problem.n_dim == 0u) {
        status->fail("empty matvec");
        return false;
    }
    std::map<uint32_t, ExpertBlob> catalog;
    for (size_t i = 0; i < problem.experts.size(); ++i) {
        catalog[problem.experts[i].expert_id] = problem.experts[i];
    }
    if (problem.routes.size() != problem.activations.size()) {
        status->fail("route/activation batch mismatch");
        return false;
    }
    for (size_t t = 0; t < problem.routes.size(); ++t) {
        if (problem.activations[t].size() != problem.hidden_dim) {
            status->fail("activation length does not match K");
            return false;
        }
        built->deduped.push_back(dedupe_routes(problem.routes[t], status));
        if (!status->ok) {
            return false;
        }
        for (size_t r = 0; r < built->deduped.back().size(); ++r) {
            if (catalog.find(built->deduped.back()[r].first) == catalog.end()) {
                status->fail("route names an expert that has no weights");
                return false;
            }
        }
    }
    built->union_ids = dspark_union(built->deduped);
    std::map<uint32_t, uint32_t> slot_of;
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> formats;
    for (size_t i = 0; i < built->union_ids.size(); ++i) {
        const ExpertBlob& expert = catalog[built->union_ids[i]];
        if (expert.format != FREEPVR_MOE_FORMAT_Q4_0 &&
            expert.format != FREEPVR_MOE_FORMAT_Q4_G64) {
            status->fail("unknown expert format");
            return false;
        }
        if (expert.format == FREEPVR_MOE_FORMAT_Q4_0 &&
            (problem.hidden_dim % FREEPVR_MOE_QK4_0) != 0u) {
            status->fail("Q4_0 K is not a multiple of 32");
            return false;
        }
        if (expert.format == FREEPVR_MOE_FORMAT_Q4_G64 &&
            (problem.hidden_dim % FREEPVR_MOE_QK4_G64) != 0u) {
            status->fail("group-64 K is not a multiple of 64");
            return false;
        }
        uint32_t align = payload_align(expert.format);
        if (built->arena.size() > 0xFFFFFFFFull - 64ull) {
            status->fail("weight arena overflows 32 bits");
            return false;
        }
        uint32_t offset = 0;
        if (!align_up_u32((uint32_t)built->arena.size(), align, &offset)) {
            status->fail("weight arena overflows 32 bits");
            return false;
        }
        if (offset != built->arena.size()) {
            built->arena.resize(offset, 0);
        }
        uint32_t expect = 0;
        if (!expected_blob_bytes(expert.format, problem.hidden_dim, problem.n_dim, &expect)) {
            status->fail("expert blob size overflows 32 bits");
            return false;
        }
        if (expert.blob.size() != (size_t)expect) {
            status->fail("expert blob size does not match K, N, and format");
            return false;
        }
        if ((expert.format == FREEPVR_MOE_FORMAT_Q4_0 && (offset % FREEPVR_MOE_ALIGN_BYTES) != 0u) ||
            (expert.format == FREEPVR_MOE_FORMAT_Q4_G64 && (offset % FREEPVR_MOE_CACHELINE_BYTES) != 0u)) {
            status->fail("expert base alignment failed");
            return false;
        }
        built->arena.insert(built->arena.end(), expert.blob.begin(), expert.blob.end());
        uint32_t blocks = blocks_per_row(expert.format, problem.hidden_dim);
        built->expert_descs.push_back(pack_expert_desc(
            expert.expert_id, expert.format, problem.hidden_dim, problem.n_dim, offset, (uint32_t)expert.blob.size(), blocks));
        slot_of[expert.expert_id] = (uint32_t)i;
        offsets.push_back(offset);
        formats.push_back(expert.format);
    }
    uint32_t padded = 0;
    if (!align_up_u32((uint32_t)built->arena.size(), FREEPVR_MOE_CACHELINE_BYTES, &padded)) {
        status->fail("weight arena overflows 32 bits");
        return false;
    }
    if (padded != built->arena.size()) {
        built->arena.resize(padded, 0);
    }
    for (size_t t = 0; t < built->deduped.size(); ++t) {
        std::vector<uint32_t> indices;
        std::vector<float> weights;
        for (size_t r = 0; r < built->deduped[t].size(); ++r) {
            indices.push_back(slot_of[built->deduped[t][r].first]);
            weights.push_back(built->deduped[t][r].second);
        }
        built->token_descs.push_back(pack_token_desc(indices, weights));
    }
    std::vector<std::pair<uint32_t, std::pair<uint32_t, uint32_t> > > tiles;
    for (uint32_t token = 0; token < built->deduped.size(); ++token) {
        uint32_t row = 0;
        while (row < problem.n_dim) {
            uint32_t count = std::min(FREEPVR_MOE_LOCAL_SIZE_X, problem.n_dim - row);
            built->tile_descs.push_back(pack_tile_desc(token, row, count));
            tiles.push_back(std::make_pair(token, std::make_pair(row, count)));
            row += count;
        }
    }
    (void)tiles;
    built->dispatches = plan_dispatches((uint32_t)built->tile_descs.size(), problem.slice_budget, problem.max_workgroups, status);
    if (!status->ok) {
        return false;
    }
    for (size_t d = 0; d < built->dispatches.size(); ++d) {
        const Dispatch& disp = built->dispatches[d];
        built->pushes.push_back(pack_push(
            disp.tile_count, disp.max_tiles_per_wg, problem.hidden_dim, problem.n_dim, (uint32_t)built->deduped.size()));
        built->claim_rr.push_back(claim_tiles_rr(disp.tile_begin, disp.tile_count, disp.workgroups, disp.max_tiles_per_wg));
        built->claim_ordered.push_back(
            claim_tiles_ordered(disp.tile_begin, disp.tile_count, disp.workgroups, disp.max_tiles_per_wg));
    }
    for (size_t t = 0; t < built->deduped.size(); ++t) {
        std::vector<float> row_out;
        for (uint32_t row = 0; row < problem.n_dim; ++row) {
            float acc = 0.0f;
            for (size_t r = 0; r < built->deduped[t].size(); ++r) {
                uint32_t slot = slot_of[built->deduped[t][r].first];
                float partial = 0.0f;
                if (formats[slot] == FREEPVR_MOE_FORMAT_Q4_0) {
                    partial = dot_q4_0(built->arena, offsets[slot], row, problem.hidden_dim, problem.activations[t], status);
                } else {
                    partial = dot_q4_g64(built->arena, offsets[slot], row, problem.hidden_dim, problem.activations[t], status);
                }
                if (!status->ok) {
                    return false;
                }
                acc += built->deduped[t][r].second * partial;
            }
            row_out.push_back(acc);
        }
        built->y.push_back(row_out);
    }
    return status->ok;
}

bool bits_equal(float got, float expect) {
    return f32_bits(got) == f32_bits(expect);
}

int fail_msg(const std::string& message) {
    std::fprintf(stderr, "[moe-host] FAIL: %s\n", message.c_str());
    return 1;
}

int self_test_math() {
    Status status;
    {
        std::vector<int> row(FREEPVR_MOE_QK4_0, 8);
        row[0] = 9;
        Problem problem;
        problem.hidden_dim = FREEPVR_MOE_QK4_0;
        problem.n_dim = 1;
        problem.slice_budget = FREEPVR_MOE_DEFAULT_SLICE_TILES;
        problem.max_workgroups = FREEPVR_MOE_DEFAULT_MAX_WORKGROUPS;
        ExpertBlob expert;
        expert.expert_id = 1;
        expert.format = FREEPVR_MOE_FORMAT_Q4_0;
        expert.blob = pack_q4_0_matrix(row, 1.0f);
        problem.experts.push_back(expert);
        std::vector<std::pair<uint32_t, float> > routes;
        routes.push_back(std::make_pair(1u, 1.0f));
        routes.push_back(std::make_pair(1u, 1.0f));
        problem.routes.push_back(routes);
        std::vector<float> x(FREEPVR_MOE_QK4_0, 0.0f);
        x[0] = 3.0f;
        problem.activations.push_back(x);
        Built built;
        if (!build_problem(problem, &built, &status)) {
            return fail_msg(status.error);
        }
        if (built.deduped.size() != 1u || built.deduped[0].size() != 1u || built.deduped[0][0].first != 1u ||
            !bits_equal(built.deduped[0][0].second, 2.0f)) {
            return fail_msg("Q4_0 duplicate routes were not summed");
        }
        if (built.y.size() != 1u || !bits_equal(built.y[0][0], 6.0f)) {
            return fail_msg("Q4_0 proof vector is not 6");
        }
    }
    {
        std::vector<int> row(FREEPVR_MOE_QK4_G64, 8);
        row[0] = 12;
        Problem problem;
        problem.hidden_dim = FREEPVR_MOE_QK4_G64;
        problem.n_dim = 1;
        problem.slice_budget = FREEPVR_MOE_DEFAULT_SLICE_TILES;
        problem.max_workgroups = FREEPVR_MOE_DEFAULT_MAX_WORKGROUPS;
        ExpertBlob expert;
        expert.expert_id = 4;
        expert.format = FREEPVR_MOE_FORMAT_Q4_G64;
        expert.blob = pack_q4_g64_matrix(row, 0.5f, 8.0f);
        problem.experts.push_back(expert);
        std::vector<std::pair<uint32_t, float> > routes;
        routes.push_back(std::make_pair(4u, 0.5f));
        problem.routes.push_back(routes);
        std::vector<float> x(FREEPVR_MOE_QK4_G64, 0.0f);
        x[0] = 4.0f;
        problem.activations.push_back(x);
        Built built;
        Status local;
        if (!build_problem(problem, &built, &local) || built.y.size() != 1u || !bits_equal(built.y[0][0], 4.0f)) {
            return fail_msg(local.ok ? "group-64 proof vector is not 4" : local.error);
        }
    }
    {
        std::vector<int> g_row(FREEPVR_MOE_QK4_G64, 8);
        g_row[0] = 12;
        std::vector<int> q_row(FREEPVR_MOE_QK4_G64, 8);
        q_row[0] = 9;
        Problem problem;
        problem.hidden_dim = FREEPVR_MOE_QK4_G64;
        problem.n_dim = 1;
        problem.slice_budget = FREEPVR_MOE_DEFAULT_SLICE_TILES;
        problem.max_workgroups = FREEPVR_MOE_DEFAULT_MAX_WORKGROUPS;
        ExpertBlob q_expert;
        q_expert.expert_id = 1;
        q_expert.format = FREEPVR_MOE_FORMAT_Q4_0;
        q_expert.blob = pack_q4_0_matrix(q_row, 1.0f);
        ExpertBlob g_expert;
        g_expert.expert_id = 4;
        g_expert.format = FREEPVR_MOE_FORMAT_Q4_G64;
        g_expert.blob = pack_q4_g64_matrix(g_row, 0.5f, 8.0f);
        problem.experts.push_back(q_expert);
        problem.experts.push_back(g_expert);
        std::vector<std::pair<uint32_t, float> > token0;
        token0.push_back(std::make_pair(4u, 0.5f));
        token0.push_back(std::make_pair(4u, 0.5f));
        std::vector<std::pair<uint32_t, float> > token1;
        token1.push_back(std::make_pair(4u, 1.0f));
        token1.push_back(std::make_pair(1u, 1.0f));
        problem.routes.push_back(token0);
        problem.routes.push_back(token1);
        std::vector<float> x(FREEPVR_MOE_QK4_G64, 0.0f);
        x[0] = 4.0f;
        problem.activations.push_back(x);
        problem.activations.push_back(x);
        Built built;
        Status local;
        if (!build_problem(problem, &built, &local)) {
            return fail_msg(local.error);
        }
        if (built.union_ids.size() != 2u || built.union_ids[0] != 4u || built.union_ids[1] != 1u) {
            return fail_msg("DSpark union order drifted");
        }
        if (built.y.size() != 2u || !bits_equal(built.y[0][0], 8.0f) || !bits_equal(built.y[1][0], 12.0f)) {
            return fail_msg("DSpark proof vector drifted");
        }
        uint32_t q_off = 0;
        std::memcpy(&q_off, &built.expert_descs[1][16], 4);
        if (q_off != FREEPVR_MOE_CACHELINE_BYTES) {
            return fail_msg("Q4_0 expert did not start on the next cache line");
        }
    }
    Status plan_status;
    std::vector<Dispatch> split = plan_dispatches(200, 32, 4, &plan_status);
    if (!plan_status.ok || split.size() != 2u || split[0].tile_count != 128u || split[0].max_tiles_per_wg != 32u ||
        split[1].tile_begin != 128u || split[1].tile_count != 72u || split[1].max_tiles_per_wg != 18u) {
        return fail_msg("200-tile slice split drifted");
    }
    std::vector<std::vector<uint32_t> > rr = claim_tiles_rr(0, 4, 2, 2);
    std::vector<std::vector<uint32_t> > ordered = claim_tiles_ordered(0, 4, 2, 2);
    if (rr.size() != 2u || rr[0].size() != 2u || rr[0][0] != 0u || rr[0][1] != 2u || rr[1][0] != 1u || rr[1][1] != 3u) {
        return fail_msg("round-robin claim map drifted");
    }
    if (ordered[0][0] != 0u || ordered[0][1] != 1u || ordered[1][0] != 2u || ordered[1][1] != 3u) {
        return fail_msg("ordered claim map drifted");
    }
    std::vector<std::vector<uint32_t> > short_rr = claim_tiles_rr(0, 4, 2, 1);
    if (short_rr[0].size() != 1u || short_rr[1].size() != 1u || short_rr[0][0] != 0u || short_rr[1][0] != 1u) {
        return fail_msg("capped claim map drifted");
    }
    if (fp32_to_fp16(1.0f) != 0x3C00u || fp32_to_fp16(0.5f) != 0x3800u || fp32_to_fp16(-2.0f) != 0xC000u) {
        return fail_msg("fp16 encoder drifted");
    }
    if (f32_bits(fp16_to_fp32(0x3C00u)) != f32_bits(1.0f)) {
        return fail_msg("fp16 decoder drifted");
    }
    {
        std::vector<int> bad(33, 8);
        if (!pack_q4_0_matrix(bad, 1.0f).empty() || !pack_q4_g64_matrix(bad, 1.0f, 8.0f).empty()) {
            return fail_msg("pack accepted a non-multiple row");
        }
    }
    {
        Problem problem;
        problem.hidden_dim = 0;
        problem.n_dim = 1;
        problem.slice_budget = 32;
        problem.max_workgroups = 8;
        Built built;
        Status local;
        if (build_problem(problem, &built, &local)) {
            return fail_msg("build accepted an empty hidden dimension");
        }
    }
    {
        Problem problem;
        problem.hidden_dim = 33;
        problem.n_dim = 1;
        problem.slice_budget = 32;
        problem.max_workgroups = 8;
        ExpertBlob expert;
        expert.expert_id = 1;
        expert.format = FREEPVR_MOE_FORMAT_Q4_0;
        expert.blob = std::vector<uint8_t>(18, 0);
        problem.experts.push_back(expert);
        std::vector<std::pair<uint32_t, float> > routes;
        routes.push_back(std::make_pair(1u, 1.0f));
        problem.routes.push_back(routes);
        std::vector<float> x(33, 0.0f);
        problem.activations.push_back(x);
        Built built;
        Status local;
        if (build_problem(problem, &built, &local)) {
            return fail_msg("build accepted Q4_0 K=33");
        }
    }
    {
        Problem problem;
        problem.hidden_dim = 32;
        problem.n_dim = 1;
        problem.slice_budget = 32;
        problem.max_workgroups = 8;
        ExpertBlob expert;
        expert.expert_id = 1;
        expert.format = 7u;
        expert.blob = std::vector<uint8_t>(64, 0);
        problem.experts.push_back(expert);
        std::vector<std::pair<uint32_t, float> > routes;
        routes.push_back(std::make_pair(1u, 1.0f));
        problem.routes.push_back(routes);
        std::vector<float> x(32, 0.0f);
        problem.activations.push_back(x);
        Built built;
        Status local;
        if (build_problem(problem, &built, &local)) {
            return fail_msg("build accepted an unknown expert format");
        }
    }
    {
        std::vector<uint8_t> arena(18, 0);
        std::vector<float> short_x(8, 0.0f);
        Status local;
        float ignored = dot_q4_0(arena, 0, 0, FREEPVR_MOE_QK4_0, short_x, &local);
        (void)ignored;
        if (local.ok) {
            return fail_msg("dot accepted a short activation row");
        }
    }
    {
        Status local;
        std::vector<Dispatch> overflow_plan = plan_dispatches(4, 0xFFFFFFFFu, 0xFFFFFFFFu, &local);
        (void)overflow_plan;
        if (local.ok) {
            return fail_msg("dispatch plan accepted an overflowing cap");
        }
    }
    return 0;
}

std::vector<std::string> split_ws(const std::string& line) {
    std::istringstream in(line);
    std::vector<std::string> tok;
    std::string word;
    while (in >> word) {
        tok.push_back(word);
    }
    return tok;
}

int hex_value(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

bool parse_hex(const std::string& hex, std::vector<uint8_t>* out, Status* status) {
    if ((hex.size() % 2u) != 0u) {
        status->fail("odd hex length");
        return false;
    }
    out->assign(hex.size() / 2u, 0);
    for (size_t i = 0; i < out->size(); ++i) {
        int hi = hex_value(hex[2u * i]);
        int lo = hex_value(hex[2u * i + 1u]);
        if (hi < 0 || lo < 0) {
            status->fail("bad hex digit");
            return false;
        }
        (*out)[i] = (uint8_t)((hi << 4) | lo);
    }
    return true;
}

bool parse_f32(const std::string& text, float* out, Status* status) {
    char* end = 0;
    float value = std::strtof(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0') {
        status->fail("bad float " + text);
        return false;
    }
    *out = value;
    return true;
}

std::vector<uint32_t> parse_u32_list(const std::vector<std::string>& tok, size_t begin) {
    std::vector<uint32_t> out;
    for (size_t i = begin; i < tok.size(); ++i) {
        if (tok[i] == "-") {
            continue;
        }
        out.push_back((uint32_t)std::strtoul(tok[i].c_str(), 0, 10));
    }
    return out;
}

bool bytes_equal(const std::vector<uint8_t>& got, const std::vector<uint8_t>& expect) {
    return got == expect;
}

int check_fixture(const char* path) {
    std::ifstream in(path);
    if (!in) {
        return fail_msg(std::string("cannot open fixture ") + path);
    }
    Status status;
    Problem problem;
    problem.hidden_dim = 0;
    problem.n_dim = 0;
    problem.slice_budget = FREEPVR_MOE_DEFAULT_SLICE_TILES;
    problem.max_workgroups = FREEPVR_MOE_DEFAULT_MAX_WORKGROUPS;
    float abs_tol = 0.0f;
    bool saw_header = false;
    int current_token = -1;
    std::vector<uint32_t> expect_union;
    std::vector<std::vector<std::pair<uint32_t, float> > > expect_deduped;
    std::vector<Dispatch> expect_dispatch;
    std::vector<std::vector<uint8_t> > expect_push;
    std::vector<std::vector<std::vector<uint32_t> > > expect_rr;
    std::vector<std::vector<std::vector<uint32_t> > > expect_ordered;
    std::vector<std::vector<uint8_t> > expect_tiles;
    std::vector<std::vector<uint8_t> > expect_tokens;
    std::vector<std::vector<uint8_t> > expect_experts;
    std::vector<uint8_t> expect_arena;
    std::vector<uint8_t> expect_counter;
    std::vector<std::vector<float> > expect_y;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line[line.size() - 1] == '\r') {
            line.erase(line.size() - 1);
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::vector<std::string> tok = split_ws(line);
        if (tok.empty()) {
            continue;
        }
        const std::string& op = tok[0];
        if (op == "FREEPVR_MOE_FIXTURE") {
            saw_header = tok.size() == 2u && tok[1] == "1";
        } else if (op == "hidden" && tok.size() == 2u) {
            problem.hidden_dim = (uint32_t)std::strtoul(tok[1].c_str(), 0, 10);
        } else if (op == "n_dim" && tok.size() == 2u) {
            problem.n_dim = (uint32_t)std::strtoul(tok[1].c_str(), 0, 10);
        } else if (op == "slice_budget" && tok.size() == 2u) {
            problem.slice_budget = (uint32_t)std::strtoul(tok[1].c_str(), 0, 10);
        } else if (op == "max_workgroups" && tok.size() == 2u) {
            problem.max_workgroups = (uint32_t)std::strtoul(tok[1].c_str(), 0, 10);
        } else if (op == "abs_tol" && tok.size() == 2u) {
            if (!parse_f32(tok[1], &abs_tol, &status)) {
                return fail_msg(status.error);
            }
        } else if (op == "expert" && tok.size() == 4u) {
            ExpertBlob expert;
            expert.expert_id = (uint32_t)std::strtoul(tok[1].c_str(), 0, 10);
            expert.format = (uint32_t)std::strtoul(tok[2].c_str(), 0, 10);
            if (!parse_hex(tok[3], &expert.blob, &status)) {
                return fail_msg(status.error);
            }
            problem.experts.push_back(expert);
        } else if (op == "token" && tok.size() == 2u) {
            current_token = (int)std::strtoul(tok[1].c_str(), 0, 10);
            if (current_token != (int)problem.routes.size()) {
                return fail_msg("token indices must be contiguous from zero");
            }
            problem.routes.push_back(std::vector<std::pair<uint32_t, float> >());
            problem.activations.push_back(std::vector<float>());
        } else if (op == "route" && tok.size() == 3u) {
            if (current_token < 0) {
                return fail_msg("route before token");
            }
            float weight = 0.0f;
            if (!parse_f32(tok[2], &weight, &status)) {
                return fail_msg(status.error);
            }
            problem.routes[(size_t)current_token].push_back(
                std::make_pair((uint32_t)std::strtoul(tok[1].c_str(), 0, 10), weight));
        } else if (op == "x") {
            if (current_token < 0 || tok.size() != (size_t)problem.hidden_dim + 1u) {
                return fail_msg("activation width does not match K");
            }
            for (size_t i = 1; i < tok.size(); ++i) {
                float value = 0.0f;
                if (!parse_f32(tok[i], &value, &status)) {
                    return fail_msg(status.error);
                }
                problem.activations[(size_t)current_token].push_back(value);
            }
        } else if (op == "union") {
            expect_union = parse_u32_list(tok, 1);
        } else if (op == "deduped" && tok.size() == 4u) {
            uint32_t token = (uint32_t)std::strtoul(tok[1].c_str(), 0, 10);
            if (token > 1000000u) {
                return fail_msg("deduped token index out of range");
            }
            float weight = 0.0f;
            if (!parse_f32(tok[3], &weight, &status)) {
                return fail_msg(status.error);
            }
            if (expect_deduped.size() <= token) {
                expect_deduped.resize(token + 1u);
            }
            expect_deduped[token].push_back(std::make_pair((uint32_t)std::strtoul(tok[2].c_str(), 0, 10), weight));
        } else if (op == "dispatch" && tok.size() == 6u) {
            Dispatch disp;
            disp.tile_begin = (uint32_t)std::strtoul(tok[2].c_str(), 0, 10);
            disp.tile_count = (uint32_t)std::strtoul(tok[3].c_str(), 0, 10);
            disp.max_tiles_per_wg = (uint32_t)std::strtoul(tok[4].c_str(), 0, 10);
            disp.workgroups = (uint32_t)std::strtoul(tok[5].c_str(), 0, 10);
            expect_dispatch.push_back(disp);
        } else if (op == "push" && tok.size() == 3u) {
            std::vector<uint8_t> blob;
            if (!parse_hex(tok[2], &blob, &status)) {
                return fail_msg(status.error);
            }
            expect_push.push_back(blob);
        } else if ((op == "claim_rr" || op == "claim_ordered") && tok.size() >= 3u) {
            uint32_t disp = (uint32_t)std::strtoul(tok[1].c_str(), 0, 10);
            if (disp > 1000000u) {
                return fail_msg("claim dispatch index out of range");
            }
            std::vector<std::vector<std::vector<uint32_t> > >* dst = op == "claim_rr" ? &expect_rr : &expect_ordered;
            if (dst->size() <= disp) {
                dst->resize(disp + 1u);
            }
            (*dst)[disp].push_back(parse_u32_list(tok, 3));
        } else if (op == "tile" && tok.size() == 3u) {
            std::vector<uint8_t> blob;
            if (!parse_hex(tok[2], &blob, &status)) {
                return fail_msg(status.error);
            }
            expect_tiles.push_back(blob);
        } else if (op == "token_desc" && tok.size() == 3u) {
            std::vector<uint8_t> blob;
            if (!parse_hex(tok[2], &blob, &status)) {
                return fail_msg(status.error);
            }
            expect_tokens.push_back(blob);
        } else if (op == "expert_desc" && tok.size() == 3u) {
            std::vector<uint8_t> blob;
            if (!parse_hex(tok[2], &blob, &status)) {
                return fail_msg(status.error);
            }
            expect_experts.push_back(blob);
        } else if (op == "arena" && tok.size() == 2u) {
            if (!parse_hex(tok[1], &expect_arena, &status)) {
                return fail_msg(status.error);
            }
        } else if (op == "counter" && tok.size() == 2u) {
            if (!parse_hex(tok[1], &expect_counter, &status)) {
                return fail_msg(status.error);
            }
        } else if (op == "y" && tok.size() >= 2u) {
            std::vector<float> row;
            for (size_t i = 2; i < tok.size(); ++i) {
                float value = 0.0f;
                if (!parse_f32(tok[i], &value, &status)) {
                    return fail_msg(status.error);
                }
                row.push_back(value);
            }
            expect_y.push_back(row);
        } else if (op == "end") {
            break;
        } else if (op == "rows_per_tile") {
            if (tok.size() != 2u || std::strtoul(tok[1].c_str(), 0, 10) != FREEPVR_MOE_LOCAL_SIZE_X) {
                return fail_msg("rows_per_tile must be 128");
            }
        } else {
            return fail_msg("unknown fixture op " + op);
        }
    }
    if (!saw_header) {
        return fail_msg("fixture header missing");
    }
    Built built;
    if (!build_problem(problem, &built, &status)) {
        return fail_msg(status.error);
    }
    if (built.union_ids != expect_union) {
        return fail_msg("union mismatch");
    }
    if (built.deduped.size() != expect_deduped.size()) {
        return fail_msg("deduped token count mismatch");
    }
    for (size_t t = 0; t < built.deduped.size(); ++t) {
        if (built.deduped[t].size() != expect_deduped[t].size()) {
            return fail_msg("deduped route count mismatch");
        }
        for (size_t r = 0; r < built.deduped[t].size(); ++r) {
            if (built.deduped[t][r].first != expect_deduped[t][r].first ||
                !bits_equal(built.deduped[t][r].second, expect_deduped[t][r].second)) {
                return fail_msg("deduped route mismatch");
            }
        }
    }
    if (built.dispatches.size() != expect_dispatch.size()) {
        return fail_msg("dispatch count mismatch");
    }
    for (size_t d = 0; d < built.dispatches.size(); ++d) {
        const Dispatch& got = built.dispatches[d];
        const Dispatch& expect = expect_dispatch[d];
        if (got.tile_begin != expect.tile_begin || got.tile_count != expect.tile_count ||
            got.max_tiles_per_wg != expect.max_tiles_per_wg || got.workgroups != expect.workgroups) {
            return fail_msg("dispatch tuple mismatch");
        }
        if (got.max_tiles_per_wg > problem.slice_budget) {
            return fail_msg("dispatch exceeds the slice cap");
        }
    }
    if (built.pushes != expect_push || built.tile_descs != expect_tiles || built.token_descs != expect_tokens ||
        built.expert_descs != expect_experts || !bytes_equal(built.arena, expect_arena)) {
        return fail_msg("descriptor or arena bytes mismatch");
    }
    if (expect_counter.size() != sizeof(FreepvrMoeCounter) ||
        expect_counter != std::vector<uint8_t>(sizeof(FreepvrMoeCounter), 0)) {
        return fail_msg("counter line is not a zeroed 64-byte cursor");
    }
    if (built.claim_rr != expect_rr || built.claim_ordered != expect_ordered) {
        return fail_msg("claim map mismatch");
    }
    if (built.y.size() != expect_y.size()) {
        return fail_msg("output batch mismatch");
    }
    for (size_t t = 0; t < built.y.size(); ++t) {
        if (built.y[t].size() != expect_y[t].size()) {
            return fail_msg("output width mismatch");
        }
        for (size_t r = 0; r < built.y[t].size(); ++r) {
            float delta = std::fabs(built.y[t][r] - expect_y[t][r]);
            if (delta > 1.0e-5f) {
                return fail_msg("output exceeds 1e-5");
            }
            if (abs_tol == 0.0f && !bits_equal(built.y[t][r], expect_y[t][r])) {
                return fail_msg("output is not bit-exact");
            }
            if (abs_tol > 0.0f && delta > abs_tol) {
                return fail_msg("output exceeds abs_tol");
            }
        }
    }
    std::printf("[moe-host] PASS fixture %s\n", path);
    return 0;
}

}  // namespace

#if defined(FREEPVR_MOE_HAS_VULKAN)

struct FreepvrMoeDeviceFeatureChain {
    VkPhysicalDeviceFeatures2 features2;
    VkPhysicalDeviceVulkan12Features vulkan12;
};

int freepvr_moe_select_device_features(
    const VkPhysicalDeviceFeatures2* queried, FreepvrMoeDeviceFeatureChain* enabled) {
    if (queried == 0 || enabled == 0) {
        return 1;
    }
    if (queried->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
        return 1;
    }
    const VkPhysicalDeviceVulkan12Features* queried12 =
        (const VkPhysicalDeviceVulkan12Features*)queried->pNext;
    if (queried12 == 0 || queried12->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
        return 1;
    }
    std::memset(enabled, 0, sizeof(*enabled));
    enabled->vulkan12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    enabled->vulkan12.pNext = 0;
    enabled->features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    enabled->features2.pNext = &enabled->vulkan12;
    // The kernel is core Vulkan 1.2 compute: storage buffers, one uint
    // atomicAdd, a workgroup barrier, and unpackHalf2x16. Optional 1.2 bits
    // stay off even when the device reports them. The same chain is valid on
    // a Vulkan 1.3 device.
    (void)queried12;
    return 0;
}

VkResult freepvr_moe_create_compute_device(
    VkPhysicalDevice physical_device,
    uint32_t compute_queue_family,
    const VkAllocationCallbacks* allocator,
    VkDevice* device) {
    if (device == 0 || physical_device == VK_NULL_HANDLE) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkPhysicalDeviceVulkan12Features queried12;
    std::memset(&queried12, 0, sizeof(queried12));
    queried12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceFeatures2 queried;
    std::memset(&queried, 0, sizeof(queried));
    queried.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    queried.pNext = &queried12;
    vkGetPhysicalDeviceFeatures2(physical_device, &queried);

    FreepvrMoeDeviceFeatureChain enabled;
    if (freepvr_moe_select_device_features(&queried, &enabled) != 0) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue;
    std::memset(&queue, 0, sizeof(queue));
    queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue.queueFamilyIndex = compute_queue_family;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;

    VkDeviceCreateInfo create;
    std::memset(&create, 0, sizeof(create));
    create.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    create.pNext = &enabled.features2;
    create.queueCreateInfoCount = 1;
    create.pQueueCreateInfos = &queue;
    create.pEnabledFeatures = 0;
    return vkCreateDevice(physical_device, &create, allocator, device);
}

int freepvr_moe_feature_chain_self_test() {
    VkPhysicalDeviceVulkan12Features queried12;
    std::memset(&queried12, 0, sizeof(queried12));
    queried12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    queried12.shaderFloat16 = VK_TRUE;
    queried12.bufferDeviceAddress = VK_TRUE;
    queried12.scalarBlockLayout = VK_TRUE;
    queried12.vulkanMemoryModel = VK_TRUE;
    VkPhysicalDeviceFeatures2 queried;
    std::memset(&queried, 0, sizeof(queried));
    queried.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    queried.pNext = &queried12;
    queried.features.shaderInt64 = VK_TRUE;

    FreepvrMoeDeviceFeatureChain enabled;
    if (freepvr_moe_select_device_features(&queried, &enabled) != 0) {
        return fail_msg("feature select rejected a valid Vulkan 1.2 chain");
    }
    if (enabled.features2.sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 ||
        enabled.features2.pNext != &enabled.vulkan12 ||
        enabled.vulkan12.sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES ||
        enabled.vulkan12.pNext != 0) {
        return fail_msg("Vulkan 1.2 pNext chain is not linked");
    }
    if (enabled.vulkan12.bufferDeviceAddress != VK_FALSE || enabled.vulkan12.shaderFloat16 != VK_FALSE ||
        enabled.vulkan12.scalarBlockLayout != VK_FALSE || enabled.vulkan12.vulkanMemoryModel != VK_FALSE ||
        enabled.features2.features.shaderInt64 != VK_FALSE) {
        return fail_msg("feature select enabled an optional bit the kernel does not use");
    }
    queried.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    if (freepvr_moe_select_device_features(&queried, &enabled) == 0) {
        return fail_msg("feature select accepted the wrong sType");
    }
    VkResult (*create_fn)(VkPhysicalDevice, uint32_t, const VkAllocationCallbacks*, VkDevice*) =
        freepvr_moe_create_compute_device;
    if (create_fn == 0) {
        return fail_msg("compute device helper missing");
    }
    std::printf("[moe-host] PASS Vulkan 1.2 feature chain\n");
    return 0;
}

#endif

int main(int argc, char** argv) {
    int status = self_test_math();
    if (status != 0) {
        return status;
    }
#if defined(FREEPVR_MOE_HAS_VULKAN)
    status = freepvr_moe_feature_chain_self_test();
    if (status != 0) {
        return status;
    }
#else
    std::printf("[moe-host] Vulkan headers not present; feature-chain check skipped\n");
#endif
    if (argc == 1) {
        std::printf("[moe-host] PASS self-test\n");
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--fixture") == 0) {
        return check_fixture(argv[2]);
    }
    std::fprintf(stderr, "usage: moe_host_reference [--fixture FILE]\n");
    return 2;
}
