# Volcanic routed MoE compute kernel

Clean-room GLSL 4.60 compute kernel and host reference for a routed mixture-of-experts
matvec on PowerVR Volcanic (`DXT-48-1536`, 2 SPU, 128-wide subgroup). No device,
firmware, or vendor blob is required to check it.

## Kernel

[`moe_routed_dispatch.comp`](moe_routed_dispatch.comp) is one compute dispatch:

- `local_size_x = 128` (one subgroup per workgroup).
- The host builds a finite tile list. A tile is one token and a disjoint output-row
  range of at most 128 rows.
- Invocation 0 claims the next tile with a single `atomicAdd` on a monotonic cursor.
- The claim loop is `for (claim_i = 0; claim_i < max_tiles_per_wg; claim_i++)`.
  A workgroup stops when the cursor passes `tile_count` or the cap is exhausted.
- There is no cross-workgroup poll, lock, or open-ended loop. Every workgroup
  exits after a finite number of tiles. The host resets the cursor before each
  dispatch and chooses `max_tiles_per_wg` so one dispatch stays a short slice.
- The default cap is 32 tiles per workgroup. At an example 250 us per tile, that
  cap is an 8 ms slice. The offline tests check the cap, not a device clock.
- Each output element is written by one tile, so experts accumulate in registers:
  `y[token, row] = sum_k route_w[k] * expert_k(x[token])`.

One dispatch covers a whole batch. The host does not submit a separate dispatch
per expert.

## DSpark union and dedupe

Per token, repeated expert ids keep the first-seen slot and sum their route
weights. Across the batch, the expert table is the first-seen token-major union
(the DSpark union). Weight bytes for an expert are stored once. Each token still
applies that expert to its own activation.

## Quantized experts

| Format | Code | Block | Dequant | Dot order |
| --- | --- | --- | --- | --- |
| Q4_0 block-32 | `0` | 18 bytes: fp16 scale, then 16 bytes of nibbles | `scale * (nibble - 8)` | `qs[j]` low nibble is element `j`, high nibble is element `j + 16` |
| Group-64 INT4 affine | `1` | 64 bytes, 16-byte aligned | `scale * (nibble - zero)` | low nibble of `qs[j]` is element `2j`, high nibble is `2j + 1` |

Q4_0 stays the 18-byte public block. The expert base is 16-byte aligned. A
group-64 expert base is 64-byte aligned, and every group-64 block is 64 bytes.
The atomic cursor sits alone on a 64-byte line.

## Descriptor set 0

| Binding | Block | Bytes |
| --- | --- | --- |
| 0 | `tile_cursor` plus pad | 64 |
| 1 | tile descriptors | 64 each |
| 2 | token routes (`expert_index[8]`, `route_w[8]`) | 128 each |
| 3 | expert descriptors (`weight_offset` at byte 16) | 64 each |
| 4 | weight arena, little-endian words | packed bytes |
| 5 | activations `x[token * K + k]` | fp32 |
| 6 | outputs `y[token * N + row]` | fp32 |

Push constants are 32 bytes (`tile_count`, `max_tiles_per_wg`, `hidden_dim`,
`n_dim`, `batch_tokens`, `rows_per_tile`, `flags`, `reserved0`). `rows_per_tile`
is 128. The C ABI is [`moe_abi.h`](moe_abi.h). The host device chain, when Vulkan
headers are available, is `VkPhysicalDeviceFeatures2` linked to
`VkPhysicalDeviceVulkan12Features`. The kernel uses core Vulkan 1.2 compute
only, so the enable set leaves the optional 1.2 bits off. That chain is valid
on a Vulkan 1.3 device.

Two legal claim interleavings are checked: lockstep round-robin, and one
workgroup running its capped loop before the next starts. With a sufficient
cap both cover every tile. Output values do not depend on which workgroup
claimed a tile.

## Offline check

```bash
python3 tools/moe/moe_reference.py --self-test
python3 -m unittest tests.test_moe_volcanic -v
```

SPIR-V regeneration (not committed) needs `glslangValidator` or `glslc`, plus
`spirv-val`:

```bash
python3 tools/moe/moe_reference.py --validate-spirv
```

The C++ reference recomputes a Python fixture when `g++` is available:

```bash
g++ -std=c++17 -Wall -Wextra -Werror -Werror=comment \
  -I kernels/moe -o build/moe_host_reference \
  kernels/moe/moe_host_reference.cpp
./build/moe_host_reference
```
