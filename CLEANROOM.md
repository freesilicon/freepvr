# Clean-Room Provenance & Reproducible Verification Policy

`freesilicon/freepvr` publishes open hardware documentation (`spec/`), clean-room host validators/simulators (`freepvr-twin/`, `tools/`), and reproducible public Khronos Vulkan black-box probes (`probes/`) for Imagination PowerVR Volcanic GPUs (`DXT-48-1536` / `CXTP-48-1536`).

This repository **describes hardware protocols, packet layouts, and ISA encodings** rather than redistributing vendor software. All driver implementations upstream in Mesa (`src/imagination/`, MIT) or Linux (`drm/imagination`, MIT/GPL-2.0) consume these protocol specifications as independent clean-room implementations.

---

## 1. Provenance & Source Separation

| Provenance Tag | Source / Method | License & Separation Rule |
|---|---|---|
| **`[V-PROBE]`** | Public Khronos Vulkan APIs (`VK_KHR_pipeline_binary`, `vkGetPipelineCacheData`) differential GLSL/SPIR-V probes (`probes/spirv/`, `probes/graphics/`, `tools/freeusc/verify_blackbox_probes.py`) on stock Pixel 10/11 hardware | Pure black-box compiler/state observation; zero proprietary binaries required to reproduce. |
| **`[V-HW]`** | Live Vulkan `vkQueueSubmit` compute and 3D offscreen render execution with host readback (`probes/vk_blackbox_verify.c`) | Pure public Vulkan API functional verification on stock silicon (`18 PASS / 0 FAIL / 0 SKIP`). |
| **`[V-GPL]`** | Upstream Linux `drm/imagination` (dual MIT/GPL-2.0) and Google's public GPL-2.0 Pixel 10 `pvrsrvkm` kernel driver sources | Non-copyrightable hardware register offsets, reset masks, and firmware interface facts only. **Zero GPL code is copied into MIT Mesa.** |
| **`[V-BIN]`** | Binary interface cross-checks verifying field bit positions and lookup tables where public Vulkan state capsules opaque descriptors | Documented transparently in `spec/`; no decompiled or copied vendor source code, proprietary headers, or NDA/leaked Imagination materials exist anywhere in this repository or `freesilicon/mesa`. |
| **`[V-ROUNDTRIP]`** | Clean-room Python framing, decode, re-encode, and branch-landing checks (`freepvr-twin`) over shipping binaries & extracted `VK_KHR_pipeline_binary` streams | Verifies stream framing and round-trip invertibility without embedding vendor binaries. |

- **Upstream Mesa baseline**: Built alongside upstream `src/imagination/` (`pco/`, `vulkan/`, and MIT `src/imagination/csbgen/volcanic/*.xml`), documenting only observable hardware deltas (`spec/freecs/VDM-PPP-CLEANROOM-SPEC.md`).
- **Zero NDA / zero copied DDK code**: Neither `freesilicon/freepvr` nor `freesilicon/mesa` contains copied/decompiled proprietary DDK code, NDA documentation, or leaked Imagination sources.

---

## 2. Independent Black-Box Reproducer (`VK_KHR_pipeline_binary`)

Any contributor with a stock Pixel 10 or Pixel 11 phone (Developer Options + USB Debugging enabled, **no root or bootloader unlock required**) can independently capture and verify every Volcanic USC family and runtime behavior emitted by Mesa:

```bash
# 1. Compile the C11 Vulkan capture + hardware verification binaries & SPIR-V corpora
$ANDROID_NDK_CLANG -std=c11 -O2 -Wall -Wextra -Werror \
  -o vk_pipeline_cache_sweeper probes/vk_pipeline_cache_sweeper.c -lvulkan
$ANDROID_NDK_CLANG -std=c11 -O2 -Wall -Wextra -Werror \
  -o vk_blackbox_verify probes/vk_blackbox_verify.c -lvulkan -lm
python3 tools/freeusc/gen_spirv_probes.py --out-dir spv_compute --target-env vulkan1.2
python3 tools/freeusc/gen_graphics_probes.py --out-dir spv_graphics --target-env vulkan1.2

# 2. Run public Vulkan captures + 18 live compute/3D execution suites over ADB
adb shell mkdir -p /data/local/tmp/freepvr_blackbox/out_compute /data/local/tmp/freepvr_blackbox/out_gfx
adb push vk_pipeline_cache_sweeper vk_blackbox_verify spv_compute spv_graphics /data/local/tmp/freepvr_blackbox/
adb shell "/data/local/tmp/freepvr_blackbox/vk_pipeline_cache_sweeper --spv-dir /data/local/tmp/freepvr_blackbox/spv_compute --out-dir /data/local/tmp/freepvr_blackbox/out_compute"
adb shell "/data/local/tmp/freepvr_blackbox/vk_blackbox_verify --capture-graphics --run-hw --compute-spv-dir /data/local/tmp/freepvr_blackbox/spv_compute --graphics-spv-dir /data/local/tmp/freepvr_blackbox/spv_graphics --out-dir /data/local/tmp/freepvr_blackbox/out_gfx"

# 3. Extract USC streams cleanly offline and generate PROOF.md
python3 tools/freeusc/verify_blackbox_probes.py \
  --compute-capture out_compute --compute-manifest probes/spirv/corpus_manifest.json \
  --graphics-capture out_gfx --graphics-manifest probes/graphics/graphics_corpus_manifest.json \
  --hw-report out_gfx/hw_execution_report.json \
  --out-json kodiak_blackbox_summary.json --out-md PROOF.md
```

- Latest verified sanitized run (`PowerVR C-Series CXTP-48-1536 MC1`, driver `26.1@6967606`, `56/56` compute probes + `14/14` graphics shader pairs + `11` fixed-function state twins + `18/18` live GPU suites PASS): see [`proof/kodiak-blackbox-verification/PROOF.md`](proof/kodiak-blackbox-verification/PROOF.md).

---

## 3. Automated CI Clean-Room Gate

Every pull request and push runs `./scripts/clean-room-audit.sh` alongside host unit tests (`tests/` and `freepvr-twin/tests/`), rejecting:

1. Vendor binary blobs, SPIR-V `.spv` binaries, or proprietary symbol/string leakage;
2. Disassembler/reverse-engineering tool references inside deliverables;
3. Device serials, MACs, personal identifiers, or local workstation paths;
4. Missing `SPDX-License-Identifier: Apache-2.0` headers on source files;
5. Mocked or stubbed Vulkan harnesses under `probes/` or `canary/`.
