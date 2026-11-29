# Canary Proof

## Host-verified (this PR, no phone)

All checks below ran on the host in this worktree with the exact commands
shown. Outputs are quoted; hashes match across implementations.

### 1. C++17 build (strict warnings, sanitizers)

```bash
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Icanary/include \
  -o /tmp/ota_canary_host canary/src/canary_host.cpp
c++ -std=c++17 -O2 -Wall -Wextra -Werror -Icanary/include \
  -o /tmp/ota_canary_tests canary/tests/ota_canary_tests.cpp
/tmp/ota_canary_tests
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
  -Icanary/include -o /tmp/ota_canary_tests_asan canary/tests/ota_canary_tests.cpp
/tmp/ota_canary_tests_asan
```

Result: `ota_canary_tests: all 197 checks passed` under both the strict
build and ASan/UBSan. Covers seeded determinism, clean passes in all three
reuse modes, repeated slot-reuse vs. fresh-buffer hash agreement, the
quarantine policy table, reuse-only and kernel-wide fault injection,
sibling isolation, slot-pool and JSON-escape helpers, plus adversarial
coverage: the fail-closed tolerance predicate (NaN/Inf always fail),
finite metric sentinels, invalid-config results never passing, slot-pool
clamping, and JSON control-character escaping.

### 2. Python CLI wrapper bit parity

```bash
/tmp/ota_canary_host --seed 42 --vectors 128 --dispatches 8 --reuse slot_reuse > /tmp/cpp_r.json
python3 canary/src/ota_canary.py --seed 42 --vectors 128 --dispatches 8 --reuse slot_reuse > /tmp/py_r.json
```

Result: identical `output_hash` per variant (seed 42, 128 vectors, 8
dispatches): `gemv_f32_fma=897338750784461562`,
`saxpy_f32_affine=5557289563760031826`, `iadd_xor_u32=2966848168706921321`.
`max_abs_error = 0` and `max_rel_error = 0` for every variant in every mode
clean runs; `failing_vector_index` is `null`.

### 3. Fine-grained quarantine (fault injection)

```bash
python3 canary/src/ota_canary.py --seed 42 --vectors 128 --dispatches 8 \
  --reuse slot_reuse --fault reuse_only --fault-variant gemv_f32_fma   # exit 1
python3 canary/src/ota_canary.py --seed 42 --vectors 128 --dispatches 8 \
  --reuse slot_reuse --fault always --fault-variant saxpy_f32_affine    # exit 1
```

Observed:

| Fault | Target variant | Verdict | Quarantine | Siblings |
|---|---|---|---|---|
| `reuse_only` | `gemv_f32_fma` | fail, `failing_vector_index=0`, `failing_dispatch_index>=1` | `enabled=true`, `buffer_reuse_allowed=false` | pass, bit-exact, fully enabled |
| `always` | `saxpy_f32_affine` | fail in both fresh and reuse evidence | `enabled=false`, `buffer_reuse_allowed=false` | pass, bit-exact, fully enabled |

The fresh-buffer evidence probe still passes after a reuse-only fault, so
the quarantined variant keeps running on fresh buffers. A fresh-buffer
primary run (`--reuse fresh_buffer`) with a reuse-only fault reports overall
pass with only the reuse flag quarantined.

### 4. Zero dependency on pipeline extensions

The canary never requests, enables, or diagnoses through the Vulkan
pipeline-binary extension (`VK_KHR_pipeline_binary`, including
`vkGetPipelineBinaryDataKHR` / `vkCreatePipelineBinariesKHR` entry points)
nor the executable-properties extension
(`VK_KHR_pipeline_executable_properties`). Evidence:

- `python3 canary/src/ota_canary.py --check-extensions` reports
  `extension check PASS: no forbidden extensions requested` (recursively
  scans `canary/include`, `canary/src`, `canary/tests` for those request
  tokens).
- `tests/test_ota_canary.py::TestZeroExtensionDependency` repeats the scan
  and additionally requires every receipt to declare
  `requires_pipeline_binary=false`, `requires_executable_properties=false`,
  and an empty `requested_device_extensions` list.
- Receipts therefore stay diagnosable on stock Android Vulkan with no
  special capabilities.

### 5. Full host gates

```bash
python3 -m unittest discover -s tests -v            # includes test_ota_canary.py
python3 -m unittest discover -s freepvr-twin/tests -v
./scripts/clean-room-audit.sh
```

All suites pass; the audit reports `0 violations`.

### 6. Adversarial hardening (fail-closed input handling)

Every malformed input is rejected fail-closed (API `ValueError`, CLI exit
`2`) or fails the canary — never a vacuous pass, never a crash, never an
invalid-JSON receipt. Verified by
`tests/test_ota_canary_adversarial.py` (39 tests) plus the C++ checks in
section 1:

- NaN/Inf dispatch output fails the canary (a NaN score can no longer
  pass as clean); recorded metrics stay finite so receipts remain strict
  JSON.
- Zero/negative/huge vector and dispatch counts, out-of-range seeds,
  unknown variants/faults/reuse modes, and unbounded slot pools are
  rejected instead of passing vacuously or allocating unbounded memory.
- `--device-json` must be a JSON object (NaN/Infinity literals, truncated
  JSON, and missing device keys are usage errors, exit `2`).
- Tampered receipts never validate: flipped top-level verdicts, missing
  or duplicate variants, non-finite or inconsistent metrics, and bad
  config/device/extension blocks are all rejected by `validate_receipt`.
- `--out` rejects `..` segments, symlinks, and non-regular files; write
  failures are usage errors (`2`), not tracebacks with code `1`.

## Pending: stock-Android OTA hardware execution

Not executed in this PR (zero USB/phone access by design). The device lane
below shares the same seeded vectors, CPU references, tolerances, and
receipt schema, and must fill the currently-null driver fields
(`android_build_fingerprint`, `vk_driver_version`, `vk_driver_id`,
`gpu_class` `DXT-48-1536` / `CXTP-48-1536`) from `VkPhysicalDeviceProperties`.

Exact device-lane run (Android companion app built with the NDK, run under
`adb shell`, or an on-device mode with a matching CLI):

```bash
adb getprop ro.build.fingerprint
adb getprop ro.build.version.sdk
adb shell dumpsys gpu 2>/dev/null | head -n 40
# In the app: stock Vulkan compute (no special capabilities),
# one storage buffer per slot, vkCmdPipelineBarrier between dispatches:
canary_host --seed 42 --vectors 128 --dispatches 16 --reuse slot_reuse \
  --device-json '{"android_build_fingerprint":"<adb output>","android_sdk":<sdk>,"vk_driver_version":<decimal>,"vk_driver_id":<decimal>,"vk_driver_name":"<driver name>","gpu_class":"DXT-48-1536","device_name":"<model>"}' \
  --out ota_receipt.json
python3 -m json.tool ota_receipt.json > /dev/null
```

Then attach the receipt plus `adb` model/fingerprint output to the OTA
ticket. Acceptance on device: every enabled variant passes within
`1e-5`/`1e-5` (bit-exact expected), and any regression reproduces the same
receipt shape as the host with the fault signature distinguishing
reuse-only from kernel-wide failures. Do not disable all GPU acceleration on
a single-variant failure; apply the quarantine from the receipt instead.
