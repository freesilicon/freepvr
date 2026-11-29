// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FreePVR Contributors
//
// Host ABI for the Volcanic routed-MoE compute kernel.
// Layout matches the std430 / push-constant blocks in moe_routed_dispatch.comp.
// Sub-tensor bases are 16-byte aligned. Group-64 payloads and the atomic tile
// cursor each occupy a 64-byte cache line. Q4_0 blocks stay the public 18-byte
// block-32 packing; only the expert base is aligned.

#ifndef FREEPVR_MOE_ABI_H
#define FREEPVR_MOE_ABI_H

#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
#define FREEPVR_ALIGNAS(n) alignas(n)
#define FREEPVR_ALIGNOF(t) alignof(t)
#define FREEPVR_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define FREEPVR_ALIGNAS(n) __attribute__((aligned(n)))
#define FREEPVR_ALIGNOF(t) _Alignof(t)
#define FREEPVR_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

#define FREEPVR_MOE_LOCAL_SIZE_X 128u
#define FREEPVR_MOE_MAX_TOPK 8u
#define FREEPVR_MOE_CACHELINE_BYTES 64u
#define FREEPVR_MOE_ALIGN_BYTES 16u
#define FREEPVR_MOE_QK4_0 32u
#define FREEPVR_MOE_Q4_0_BLOCK_BYTES 18u
#define FREEPVR_MOE_QK4_G64 64u
#define FREEPVR_MOE_Q4_G64_BLOCK_BYTES 64u
#define FREEPVR_MOE_FORMAT_Q4_0 0u
#define FREEPVR_MOE_FORMAT_Q4_G64 1u
#define FREEPVR_MOE_DEFAULT_SLICE_TILES 32u
#define FREEPVR_MOE_DEFAULT_MAX_WORKGROUPS 8u
#define FREEPVR_MOE_PUSH_BYTES 32u

/* Example host policy: a 250 us tile at a 32-tile cap is an 8 ms slice. */
#define FREEPVR_MOE_EXAMPLE_TILE_US 250u
#define FREEPVR_MOE_EXAMPLE_SLICE_MS 8u

/* Binding 0. One atomicAdd cursor, alone on a 64-byte line. Host zeroes it
 * before every dispatch. Workgroups never poll this word. */
struct FREEPVR_ALIGNAS(64) FreepvrMoeCounter {
    uint32_t tile_cursor;
    uint32_t pad[15];
};

/* Push constants, 32 bytes. Vulkan limit is 128. */
struct FreepvrMoePush {
    uint32_t tile_count;
    uint32_t max_tiles_per_wg;
    uint32_t hidden_dim;
    uint32_t n_dim;
    uint32_t batch_tokens;
    uint32_t rows_per_tile;
    uint32_t flags;
    uint32_t reserved0;
};

/* Binding 1. One tile owns a disjoint row range of one token. */
struct FREEPVR_ALIGNAS(64) FreepvrMoeTile {
    uint32_t token_index;
    uint32_t row_begin;
    uint32_t row_count;
    uint32_t reserved0;
    uint32_t pad[12];
};

/* Binding 2. expert_index[] selects the union table, not the caller id. */
struct FREEPVR_ALIGNAS(64) FreepvrMoeToken {
    uint32_t expert_count;
    uint32_t reserved0;
    uint32_t expert_index[FREEPVR_MOE_MAX_TOPK];
    float route_w[FREEPVR_MOE_MAX_TOPK];
    uint32_t pad[14];
};

/* Binding 3. weight_offset is a byte offset into binding 4. */
struct FREEPVR_ALIGNAS(64) FreepvrMoeExpert {
    uint32_t expert_id;
    uint32_t format;
    uint32_t k_dim;
    uint32_t n_dim;
    uint32_t weight_offset;
    uint32_t weight_bytes;
    uint32_t blocks_per_row;
    uint32_t reserved0;
    uint32_t pad[8];
};

/* Group-64 INT4 affine block. 16-byte header + 32 packed bytes + pad.
 * Dequant: scale * (nibble - zero), nibble 0..15, low nibble first.
 * Sequential pairs: qs[j] holds elements 2*j (low) and 2*j+1 (high). */
struct FREEPVR_ALIGNAS(16) FreepvrMoeQ4G64Block {
    float scale;
    float zero;
    uint32_t nibble_count;
    uint32_t reserved0;
    uint8_t qs[32];
    uint8_t pad[16];
};

FREEPVR_STATIC_ASSERT(sizeof(struct FreepvrMoeCounter) == 64, "counter size");
FREEPVR_STATIC_ASSERT(FREEPVR_ALIGNOF(struct FreepvrMoeCounter) == 64, "counter align");
FREEPVR_STATIC_ASSERT(sizeof(struct FreepvrMoePush) == FREEPVR_MOE_PUSH_BYTES, "push size");
FREEPVR_STATIC_ASSERT(sizeof(struct FreepvrMoePush) <= 128, "push limit");
FREEPVR_STATIC_ASSERT(sizeof(struct FreepvrMoeTile) == 64, "tile size");
FREEPVR_STATIC_ASSERT(FREEPVR_ALIGNOF(struct FreepvrMoeTile) == 64, "tile align");
FREEPVR_STATIC_ASSERT(sizeof(struct FreepvrMoeToken) == 128, "token size");
FREEPVR_STATIC_ASSERT(FREEPVR_ALIGNOF(struct FreepvrMoeToken) == 64, "token align");
FREEPVR_STATIC_ASSERT(sizeof(struct FreepvrMoeExpert) == 64, "expert size");
FREEPVR_STATIC_ASSERT(FREEPVR_ALIGNOF(struct FreepvrMoeExpert) == 64, "expert align");
FREEPVR_STATIC_ASSERT(sizeof(struct FreepvrMoeQ4G64Block) == 64, "g64 block size");
FREEPVR_STATIC_ASSERT(FREEPVR_ALIGNOF(struct FreepvrMoeQ4G64Block) == 16, "g64 align");
FREEPVR_STATIC_ASSERT(offsetof(struct FreepvrMoeExpert, weight_offset) == 16, "weight_offset");
FREEPVR_STATIC_ASSERT(offsetof(struct FreepvrMoeToken, expert_index) == 8, "expert_index");
FREEPVR_STATIC_ASSERT(offsetof(struct FreepvrMoeToken, route_w) == 40, "route_w");
FREEPVR_STATIC_ASSERT(offsetof(struct FreepvrMoeQ4G64Block, qs) == 16, "g64 qs");
FREEPVR_STATIC_ASSERT(FREEPVR_MOE_Q4_0_BLOCK_BYTES == 18, "q4_0 block");
FREEPVR_STATIC_ASSERT(FREEPVR_MOE_LOCAL_SIZE_X == 128, "subgroup width");
FREEPVR_STATIC_ASSERT(
    FREEPVR_MOE_DEFAULT_SLICE_TILES * FREEPVR_MOE_EXAMPLE_TILE_US ==
        FREEPVR_MOE_EXAMPLE_SLICE_MS * 1000u,
    "example slice");

#endif /* FREEPVR_MOE_ABI_H */
