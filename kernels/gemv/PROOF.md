# FreePVR Issue #9 — Finite-Dispatch Volcanic Vulkan Quantized GEMV: Proof & Handoff

## What landed

Original clean-room GLSL 4.60 Q8_0 quantized GEMV compute shaders (portable
baseline + subgroup-128 Volcanic-optimized variant), a pure-host capability
gate / dispatch planner / `VK_ERROR_DEVICE_LOST` state machine
(`include/gemv_runtime.hpp`), host unit tests, a device benchmark runner
with a JSON receipt schema, and a full Python verification suite. No
persistent workgroup loops, no cross-workgroup spin-wait rendezvous, no
atomics — both kernels are finite dispatches whose loop counts derive from
push constants, and all inter-slice ordering is explicit host-side
`vkCmdPipelineBarrier` (compute→compute with shader-write→shader-read
access, final slice also fenced to host reads).

## Host-verified (this PR)

| Check | Command | Result |
| --- | --- | --- |
| GLSL→SPIR-V (both variants) | `glslangValidator -V --target-env vulkan1.2` | **PASS** (Volcanic needs vulkan1.2/SPIR-V 1.5 for subgroup ops) |
| SPIR-V validation | `spirv-val --target-env vulkan1.2` | **PASS** both |
| SPIR-V barrier/atomic scan | `spirv-dis` grep for `ControlBarrier`/`MemoryBarrier`/`Atomic`/`GroupAsync` | **0 hits**; Volcanic shows `OpGroupNonUniformFAdd` |
| Static shader audit | `tests.test_gemv_finite_dispatch.TestShaderStaticAudit` | **PASS** — no `while`, atomics, barriers, pipeline-binary requirements; audit-negative fixture included |
| CPU-reference equivalence | `TestCpuReferenceEquivalence` | **PASS** — max abs err ≤ 1e-5 on exactly-representable inputs; ≤ 1e-4 relative on general random inputs; integer block-dot sums bit-exact |
| C++ planner/gate/state-machine | `c++ -std=c++17 -Wall -Wextra -Werror … gemv_runtime_test.cpp && ./build/gemv_runtime_test` | **PASS all checks** (gating fallbacks, <8ms slice budget, barrier descriptors, device-lost halt/teardown/resume on baseline after last checkpoint) |
| Python suite | `python3 -m unittest tests.test_gemv_finite_dispatch -v` | **PASS 15/15** (compiles shaders + C++ when tools are present, skips cleanly otherwise) |
| Adversarial hardening | hostile calibrations (NaN/Inf/denormal/1e30), UINT32_MAX rows, 65535 dispatch ceiling, `--seconds nan` rejection, stale-checkpoint reset, malformed-fixture `ValueError`s, ASan+UBSan host runs | **PASS** (this hardening commit; UBSan abort reproduced pre-fix is clean post-fix) |
| Bench runner syntax | compiled warning-clean against a stub Vulkan header | **PASS**; emits schema-conformant `freesilicon.gemv-bench.v1` receipt; full link runs in CI with real headers |
| Repo audit | `./scripts/clean-room-audit.sh` | **0 violations** |

## Pending: live Android OTA qualification (device lane, out of scope)

AC #4 hardware qualification — a 10-minute sustained on-device run of
`bench/gemv_bench` on Pixel-class hardware producing a `PASS` receipt
(`slice_ms_max ≤ 8.0`, zero or cleanly-resumed device-lost events) —
**cannot be performed in this host-only change set** (no USB/phone access,
no Vulkan SDK on the verifier host). The runner, planner, and receipt
schema are ready for the device lane to execute directly; see
`kernels/gemv/README.md` ("On-device" section) for the exact commands.

## Design notes

- **Capability gating:** the Volcanic variant is selected only when
  subgroup size control reports an effective subgroup size of 128,
  subgroup arithmetic is present, `bufferDeviceAddress` is enabled with
  4-byte alignment, and `shaderIntegerDotProduct` is enabled. Any gap
  selects the baseline variant; device init never fails on a missing
  optimized-path capability.
- **Finite slices:** `PlanSlices` sizes row windows from a rows-per-ms
  calibration input against a 5ms target / 8ms hard budget; every slice
  entry carries its post-dispatch `vkCmdPipelineBarrier` arguments.
- **Device loss:** `DeviceLostSession` walks Ready → Halted →
  Recreating → Resumed, restoring the last completed slice index and
  replaying only later slices on the baseline path. Invalid transitions
  fail closed (`kFailed`).
- The Volcanic kernel maps one subgroup to one output row, strides lanes
  within each 32-wide Q8_0 block, and reduces block partials with
  `subgroupAdd` under the block's shared scale — no cross-workgroup
  communication of any kind.
