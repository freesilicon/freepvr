# DXT/CXTP OTA Correctness & Regression Canary

Clean-room, host-verified regression canary for the finite-dispatch Volcanic
compute family (Issue #9) and its sibling variants on DXT-48-1536 /
CXTP-48-1536. The canary runs public seeded vectors across repeated
barrier-synchronized buffer-slot reuse, compares every dispatch against a
deterministic CPU reference, and quarantines only what broke.

An Android GPU driver OTA can corrupt one compute shader variant, or one
buffer-recycling pattern, without losing the Vulkan device (silent numerical
corruption after a reused `VkBuffer` slot). Disabling all GPU acceleration on
that signal hides which variant broke and punishes unaffected paths. This
canary keeps quarantine fine-grained: a reuse-only fault disables only the
`buffer_reuse` flag for that variant; a kernel-wide fault disables only that
variant; siblings keep running.

## Layout

```text
canary/
  include/canary.h              # C++17 engine: vectors, variants, reuse, quarantine
  src/canary_host.cpp           # C++ host driver + JSON receipt writer
  src/ota_canary.py             # Python CLI wrapper (bit-identical logic)
  tests/ota_canary_tests.cpp    # C++ unit tests (no framework, host only)
  CANARY_RECEIPT_SCHEMA.json    # Receipt contract (freepvr.canary.v1)
  README.md                     # This file
  PROOF.md                      # Host-verified proof vs. pending device lane
tests/test_ota_canary.py        # Python unittest suite (discoverable)
```

Nothing here touches `kernels/`; the only shared file is a scoped job at the
bottom of `.github/workflows/ci.yml`.

## Variants and vectors

Public seeded vectors come from a splitmix64 generator (seeded per variant).
Inputs are quantized to exact multiples of `1/256` in `[-4, 4)` so the float
kernels below are bit-exact on any IEEE-754 host; comparisons still use the
declared tolerance (`1e-5` absolute and relative).

| Variant ID | Kernel (clean-room description) | Reference |
|---|---|---|
| `gemv_f32_fma` | `y = 2*x + 1` | CPU float, exact |
| `saxpy_f32_affine` | `y = 1.5*x - 0.25` | CPU float, exact |
| `iadd_xor_u32` | `y = (x + 0x1234) ^ 0x5A5A5A5A` | CPU integer, exact |

Buffer-reuse modes: `fresh_buffer` (new buffer per dispatch), `slot_reuse`
(round-robin pool of barrier-synchronized slots across dispatches), and
`slot_reuse_stress` (same pool, heavier reuse). The reference pattern is
repeated buffer-slot reuse across finite dispatches: 128 vectors and 16
dispatches per variant by default.

## Quarantine policy

Each variant is probed twice: once on fresh buffers, once with slot reuse
(the fresh-buffer result and the slot-reuse result together decide policy).

- Pass in both: variant stays fully enabled.
- Fail only under slot reuse: disable only `buffer_reuse` for that variant
  (`enabled` stays true). Fresh-buffer dispatches keep matching bit-exact.
- Fail on fresh buffers (with or without reuse failing): disable the whole
  variant. The kernel itself regressed; reuse is not the differentiator.

Siblings are never touched by another variant's quarantine.

## Host run

```bash
# C++ engine
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Icanary/include \
  -o /tmp/ota_canary_host canary/src/canary_host.cpp
/tmp/ota_canary_host --seed 42 --vectors 128 --dispatches 16 --reuse slot_reuse

# C++ unit tests
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Icanary/include \
  -o /tmp/ota_canary_tests canary/tests/ota_canary_tests.cpp
/tmp/ota_canary_tests

# Python wrapper (same vectors, same verdicts, same hashes)
python3 canary/src/ota_canary.py --seed 42 --vectors 128 --dispatches 16 --reuse slot_reuse
python3 canary/src/ota_canary.py --self-test
python3 canary/src/ota_canary.py --check-extensions

# Full gates (this PR)
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s freepvr-twin/tests -v
./scripts/clean-room-audit.sh
```

Exit code is `0` when every enabled variant/mode passes, `1` on failure.

## Receipt

Every run emits one JSON receipt matching
[CANARY_RECEIPT_SCHEMA.json](CANARY_RECEIPT_SCHEMA.json) (`freepvr.canary.v1`):
Android build fingerprint, Vulkan driver version and driver ID, GPU class
(`DXT-48-1536` / `CXTP-48-1536` on device), variant ID, buffer-reuse mode,
pass/fail verdict, `max_abs_error`, `max_rel_error`, `failing_vector_index`
when present, and per-dispatch plus total timing. On-device runs pass the
fingerprint and driver fields with `--device-json '{"android_build_fingerprint":
"<adb getprop ro.build.fingerprint>","vk_driver_version":<decimal>,"vk_driver_id":<decimal>,
"vk_driver_name":"<string>","gpu_class":"DXT-48-1536"}'`.

## Stock Vulkan on device (pending lane)

The device lane runs the same vectors through stock Vulkan compute: one
storage buffer per slot, `vkCmdPipelineBarrier` between dispatches, finite
dispatch counts, no special capabilities and zero dependency on the
pipeline-binary or executable-properties extensions (checked statically by
`--check-extensions` and by the unittest suite). See
[PROOF.md](PROOF.md) for exact device-lane commands and what is still
pending. No USB or phone access is used for the host proof in this PR.

## Fault injection (self-check)

Both engines ship the same injectable faults for policy proof:

- `--fault reuse_only` corrupts only slot-reuse dispatches (stale-slot
  barrier fault). Expect: only the `buffer_reuse` flag quarantined.
- `--fault always` corrupts every dispatch (kernel regression). Expect: only
  the target variant quarantined; siblings pass bit-exact.
