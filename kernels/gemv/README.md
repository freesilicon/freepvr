# Finite-Dispatch Quantized GEMV (FreePVR, Issue #9)

Clean-room GLSL 4.60 Q8_0 quantized GEMV kernels plus a host capability
gate, dispatch planner, and `VK_ERROR_DEVICE_LOST` recovery state machine —
for mobile tile-based Vulkan implementations (e.g. PowerVR Volcanic) that
give no forward-progress guarantee to unscheduled workgroups.

**There are no persistent workgroup loops and no cross-workgroup spin-wait
rendezvous here.** Every kernel is a finite dispatch whose loop counts come
from push constants. Slices are ordered by explicit host-side pipeline /
memory barriers.

## Layout

| Path | What |
| --- | --- |
| `shaders/gemv_q8_0_baseline.comp` | Portable variant: one thread per output row, no subgroup requirements. |
| `shaders/gemv_q8_0_volcanic.comp` | Optimized variant: one subgroup (128 lanes) per output row with `subgroupAdd`. |
| `include/gemv_runtime.hpp` | Pure host logic (no Vulkan headers): `SelectVariant` capability gate, `PlanSlices` budget planner, `DeviceLostSession` state machine. |
| `tests/gemv_runtime_test.cpp` | Host unit tests for the planner/gate/state machine (exit 0 = pass). |
| `bench/gemv_bench.cpp` | Device benchmark runner: runs slices, measures timings, emits a JSON receipt. |
| `bench/BENCH_RECEIPT_SCHEMA.json` | Receipt schema (`freesilicon.gemv-bench.v1`). |
| `PROOF.md` | What is host-verified vs pending on-device qualification. |

## Q8_0 data layout

Each weight row has `cols` elements (multiple of 32), split into blocks of
32 signed int8 values with one fp16 scale per block. Weights are packed
4-per-`uint32`, row-major then block-major: word `((row * numBlocks +
block) * 8) + laneWord`. Scales are raw fp16 bits in a `uint` array with
the same row/block order. Bindings: 0 weights, 1 scales, 2 activation
`float[]`, 3 output `float[]` (all `std430`). Push constants: `cols`,
`rowOffset`, `rowCount` (slice row window).

## Host build & verify (no device, no SDK beyond a C++17 compiler)

```bash
# C++ runtime tests (warning-clean, -Werror)
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Ikernels/gemv/include \
  kernels/gemv/tests/gemv_runtime_test.cpp -o build/gemv_runtime_test
./build/gemv_runtime_test

# Shaders (needs glslangValidator + spirv-tools)
mkdir -p build/gemv-spv
glslangValidator -V --target-env vulkan1.2 \
  kernels/gemv/shaders/gemv_q8_0_baseline.comp \
  -o build/gemv-spv/baseline.spv
glslangValidator -V --target-env vulkan1.2 \
  kernels/gemv/shaders/gemv_q8_0_volcanic.comp \
  -o build/gemv-spv/volcanic.spv
spirv-val --target-env vulkan1.2 build/gemv-spv/baseline.spv
spirv-val --target-env vulkan1.2 build/gemv-spv/volcanic.spv

# Full GEMV suite (Python; compiles shaders/C++ when tools exist)
python3 -m unittest tests.test_gemv_finite_dispatch -v
```

## On-device (device lane — out of scope for the host PR)

Compile the shaders to `gemv_q8_0_{baseline,volcanic}.spv`, build the
runner against a Vulkan 1.2+ SDK, and run the sustained benchmark:

```bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Ikernels/gemv/include \
  kernels/gemv/bench/gemv_bench.cpp -o build/gemv_bench -lvulkan
./build/gemv_bench --shader-dir build/gemv-spv --rows 8192 --cols 4096 \
  --seconds 600 --out receipt.json
```

The receipt (`freesilicon.gemv-bench.v1`) carries per-slice `p50/p95/max`
millisecond timings, device-lost counters, and a `PASS`/`FAIL` status. See
`bench/BENCH_RECEIPT_SCHEMA.json` and `PROOF.md`.
