# FreePVR / FreeUSC — On-Device Vulkan Capture Manifest

Runbook and 1-command capture instructions to collect real PowerVR Volcanic compiled shader blobs and live GPU verification readbacks from Pixel 10 (`DXT-48-1536`, `BVNC 71.2.2448.1212`) and Pixel 11 (`CXTP-48-1536 MC1`) silicon using our **56-probe compute corpus** (`probes/spirv/`), **14-pair + 12-state graphics corpus** (`probes/graphics/`), and **18-suite live GPU verifier** (`probes/vk_blackbox_verify.c`).

> **Clean-Room Notice:** Keep all compiled `.spv` files and pulled device `.bin` captures strictly inside gitignored `local-captures/`. Host USC extraction, twin analysis, and sanitized `PROOF.md` generation run offline via `tools/freeusc/verify_blackbox_probes.py`. See [`CLEANROOM.md`](../CLEANROOM.md) for the provenance summary and [`proof/kodiak-blackbox-verification/PROOF.md`](../proof/kodiak-blackbox-verification/PROOF.md) for the latest Pixel 11 verification packet.

---

## 1. Stock `vulkan.powervr.so` Capture Surface Findings (Verified Offline)

Inspection of Pixel 10 stock `vulkan.powervr.so` (`DDK 25.3@6908880`) established:

| Vulkan Capture Surface | Supported on Pixel 10 `25.3@6908880`? | Notes |
| --- | --- | --- |
| `vkGetPipelineCacheData` | **YES** (`IMG_vkGetPipelineCacheData`) | Emits `36 B` header (`32 B` `VkPipelineCacheHeaderVersionOne` + `4 B` extra field at `+0x20`) + serialized pipeline cache payload. |
| `VK_KHR_pipeline_binary` | **YES** (`IMG_vkCreatePipelineBinariesKHR`, `IMG_vkGetPipelineBinaryDataKHR`, `IMG_vkGetPipelineKeyKHR`) | **Primary clean capture path**: extracts per-pipeline serialized shader binaries directly (`32 B` key + `CopyShader` payload) with zero cache overhead. |
| `VK_KHR_pipeline_executable_properties` | **NO** (`0` exported symbols/strings) | Probed dynamically at runtime by `vk_pipeline_cache_sweeper` in case Pixel 11 or future DDK builds enable it. |

---

## 2. Regenerate `.spv` Binaries & Build the ARM64 Sweeper (Host-Side, No Device Required)

### Step A — Compile & Validate All 56 Compute + 14 Graphics SPIR-V Probes Locally

```bash
# Requires glslangValidator + spirv-val (Vulkan SDK or glslang-tools + spirv-tools)
python3 tools/freeusc/gen_spirv_probes.py --out-dir local-captures/spv --keep-disasm
python3 tools/freeusc/gen_graphics_probes.py --out-dir local-captures/spv_graphics --keep-disasm
```

### Step B — Build ARM64 Sweeper & Graphics/HW Verifier (Option 1: Android NDK, recommended for Android `/data/local/tmp`)

```bash
# Requires Android NDK r26+ (ships Vulkan 1.3/1.4 headers and libvulkan.so stub)
$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang \
  -std=c11 -O2 -Wall -Wextra -Werror \
  -o local-captures/vk_pipeline_cache_sweeper_android_arm64 \
  probes/vk_pipeline_cache_sweeper.c \
  -lvulkan
$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang \
  -std=c11 -O2 -Wall -Wextra -Werror \
  -o local-captures/vk_blackbox_verify_android_arm64 \
  probes/vk_blackbox_verify.c \
  -lvulkan -lm
```

### Step B — Build Linux Host / ARM64 Container Binaries (Option 2: Native GCC)

```bash
gcc -std=c11 -O2 -Wall -Wextra -Werror \
  -o local-captures/vk_pipeline_cache_sweeper_linux_arm64 \
  probes/vk_pipeline_cache_sweeper.c -lvulkan
gcc -std=c11 -O2 -Wall -Wextra -Werror \
  -o local-captures/vk_blackbox_verify_linux_arm64 \
  probes/vk_blackbox_verify.c -lvulkan -lm
```

*(Note: Use Option 1's bionic-linked binary on stock Android; Option 2's glibc-linked binary is for Linux ARM64 chroot/Mesa host runs and CI compile verification.)*

---

## 3. 1-Command On-Device Capture

Replace `<SERIAL>` with your test Pixel 10 (`DXT-48-1536`) or Pixel 11 (`CXTP-48-1536 MC1`) ADB serial and `<TAG>` with e.g. `pixel10-dxt48` or `pixel11-cxtp48`:

```bash
SERIAL="<SERIAL>" TAG="<TAG>" && \
adb -s "$SERIAL" shell "rm -rf /data/local/tmp/freepvr_probes && mkdir -p /data/local/tmp/freepvr_probes/spv /data/local/tmp/freepvr_probes/spv_gfx /data/local/tmp/freepvr_probes/out_compute /data/local/tmp/freepvr_probes/out_gfx" && \
adb -s "$SERIAL" push local-captures/vk_pipeline_cache_sweeper_android_arm64 /data/local/tmp/freepvr_probes/sweeper && \
adb -s "$SERIAL" push local-captures/vk_blackbox_verify_android_arm64 /data/local/tmp/freepvr_probes/bb_verify && \
adb -s "$SERIAL" push local-captures/spv/. /data/local/tmp/freepvr_probes/spv/ && \
adb -s "$SERIAL" push local-captures/spv_graphics/. /data/local/tmp/freepvr_probes/spv_gfx/ && \
adb -s "$SERIAL" shell "chmod +x /data/local/tmp/freepvr_probes/sweeper /data/local/tmp/freepvr_probes/bb_verify && /data/local/tmp/freepvr_probes/sweeper --spv-dir /data/local/tmp/freepvr_probes/spv --out-dir /data/local/tmp/freepvr_probes/out_compute && /data/local/tmp/freepvr_probes/bb_verify --capture-graphics --run-hw --compute-spv-dir /data/local/tmp/freepvr_probes/spv --graphics-spv-dir /data/local/tmp/freepvr_probes/spv_gfx --out-dir /data/local/tmp/freepvr_probes/out_gfx" && \
mkdir -p "local-captures/captures/${TAG}/compute" "local-captures/captures/${TAG}/graphics" && \
adb -s "$SERIAL" pull /data/local/tmp/freepvr_probes/out_compute/. "local-captures/captures/${TAG}/compute/" && \
adb -s "$SERIAL" pull /data/local/tmp/freepvr_probes/out_gfx/. "local-captures/captures/${TAG}/graphics/" && \
adb -s "$SERIAL" shell "rm -rf /data/local/tmp/freepvr_probes"
```

### Expected Output Artifacts in `local-captures/captures/<TAG>/`

| Artifact Pattern | Count | Description |
| --- | --- | --- |
| `compute/capture_manifest.json` | 1 | Device metadata (`deviceName`, `vendorID=0x1010`, `deviceID`, `subgroupSize=128`, `dot8`, `BDA`) + per-probe status & sizes |
| `compute/<probe>.pipeline_cache.bin` | 56 | Isolated single-pipeline `vkGetPipelineCacheData` blob per compute SPIR-V twin |
| `compute/<probe>.pipeline_binary_0.bin` | 56 | Direct `VK_KHR_pipeline_binary` serialized shader binary per compute twin |
| `graphics/graphics_capture_manifest.json` | 1 | Graphics capture metadata across `14` shader pairs (`g00..g13`) and `12` state twins (`s00..s11`) |
| `graphics/<name>.pipeline_binary_*.bin` | N | Per-stage `VK_KHR_pipeline_binary` captures for VS/FS/PDS/state twins |
| `graphics/hw_execution_report.json` | 1 | Live GPU compute (`10`) + 64×64 offscreen 3D render-pass (`8`) pass/fail/checksum report (`[V-HW]`) |
| `*.exec_*.{txt,bin}` | 0 (stock) / N | Internal representations if `VK_KHR_pipeline_executable_properties` is supported |

> **Privacy & Clean-Room Guardrail:** Keep all pulled `.bin` captures strictly inside gitignored `local-captures/captures/<TAG>/`. Never commit captured driver binaries or device serial numbers.

---

## 4. Host Differential Analysis (Post-Capture)

Once the capture directory is pulled, run the offline FreeUSC bit-diff & opcode-cluster sweep:

```bash
# Generate full black-box USC coverage + twin diffs + sanitized PROOF.md:
python3 tools/freeusc/verify_blackbox_probes.py \
  --compute-capture local-captures/captures/<TAG>/compute \
  --compute-manifest probes/spirv/corpus_manifest.json \
  --graphics-capture local-captures/captures/<TAG>/graphics \
  --graphics-manifest probes/graphics/graphics_corpus_manifest.json \
  --hw-report local-captures/captures/<TAG>/graphics/hw_execution_report.json \
  --out-json proof/<TAG>/blackbox_summary.json \
  --out-md proof/<TAG>/PROOF.md

# Diff VK_KHR_pipeline_binary blobs across all 56 paired compute twins:
python3 tools/freeusc/volcanic_bitdiff.py diff-dir \
  local-captures/captures/<TAG>/compute \
  --manifest probes/spirv/corpus_manifest.json \
  --suffix .pipeline_binary_0.bin \
  > local-captures/captures/<TAG>/compute/bitdiff_pipeline_binary.json

# Cross-check against vkGetPipelineCacheData blobs:
python3 tools/freeusc/volcanic_bitdiff.py diff-dir \
  local-captures/captures/<TAG>/compute \
  --manifest probes/spirv/corpus_manifest.json \
  --suffix .pipeline_cache.bin \
  > local-captures/captures/<TAG>/compute/bitdiff_pipeline_cache.json

# Inspect a single paired twin (e.g., iadd32 vs isub32):
python3 tools/freeusc/volcanic_bitdiff.py diff \
  local-captures/captures/<TAG>/compute/04_iadd32.pipeline_binary_0.bin \
  local-captures/captures/<TAG>/compute/05_isub32.pipeline_binary_0.bin
```

---

## 5. Paired-Twin Corpus Inventory (`probes/spirv/` 56 Compute + `probes/graphics/` 14 Graphics Pairs & 12 State Twins)

All **56 compute** and **14 graphics VS+FS pairs** compile from GLSL 4.60 to SPIR-V 1.5 (`--target-env vulkan1.2`) and pass `spirv-val --target-env vulkan1.2`.

| Group | Probes | Isolated Hardware Dimension |
| --- | --- | --- |
| `baseline` | `00_empty_nop`, `01_store_const_0`, `02_store_const_imm`, `02b_store_const_imm_alt` | Prologue/epilogue, USC `END`, SSBO `ST`, zero special-constant vs `imm32` bit positions |
| `mem_burst` | `03a_mov_ssbo_1dw`, `03b_mov_ssbo_2dw`, `03c_mov_ssbo_4dw` | Backend `LD`/`ST` burst length (`1`, `2`, `4` dwords) |
| `int_alu` | `04_iadd32`, `05_isub32`, `06_imul32`, `07_imad32` | Integer ALU opcodes & 3-source MAD encoding |
| `fp_alu` | `08_fadd32`, `09_fmul32`, `10_fma32`, `11_fadd32_neg_abs` | FP32 opcodes, FMA, and `neg`/`abs` source modifier bits |
| `bitwise` | `12_and32`, `13_or32`, `14_xor32`, `15_shl32`, `16_shr_u32`, `17_shr_s32` | Bitwise logic & logical/arithmetic shift opcode bits |
| `control_flow` | `18_cmp_eq_sel`, `19_branch_if_else`, `20_loop_4` | Predication/select vs divergent CFG branch vs dynamic loop back-edge (`CTRL`/`COND`) |
| `sync` | `21_barrier_shared` | Workgroup shared memory addressing + control/memory `barrier()` (`LDMOV`/`STMOV`/`WGBARRIER`) |
| `atomics` | `22_atomic_add_ssbo`, `23_atomic_max_ssbo` | Backend atomic operation selector (`ADD` vs `UMAX`) |
| `bda` | `24_bda_load_store_u32`, `25_bda_load_store_u64` | 40/64-bit global `PhysicalStorageBuffer` (`GL_EXT_buffer_reference`) `LD`/`ST` width (`u32` vs `u64`) |
| `subgroup` | `26_subgroup_id_128` .. `33_subgroup_add_alt_128` | Volcanic 128-wide subgroup lane ID `sr14`, 128-bit ballot, reduction (`AP`), shuffle, and shuffle-XOR |
| `af32` | `34_af32_rcp` .. `39_af32_cos` | Transcendental unit `ISA_AF32` (`rcp`/`rsq`/`log2`/`exp2`/`sin`/`cos`) |
| `fp_pack` | `40_fop_fcomp_sel`, `41_mov_pck_unpck_f16`, `42_mov_pck_unpck_unorm8` | `FOP.FCOMP` + `MOV conv_fmt` F16x2 and UNORM8x4 pack/unpack |
| `bit_int_ext` | `43_bit_ubfe` .. `47_int_icmp_lt_s32` | `ISA_BIT` `UBFE`/`IBFE`/`BFI` + `ISA_INT` `umin`/`umax`/`s32<` |
| `atomics_sync_ext` | `48_atomic_and_or_xor`, `49_atomic_xchg_cmpxchg`, `50_dma_membarrier` | Complete `ATOM32` coverage + `ISA_DMA.MEMBARRIER3` |
| `sr_dot8` | `51_sr_wgid_xyz`, `52_dot8_u8_pack` | `gl_WorkGroupID.xyz` (`CS -> SLOT`) + `ISA_DOT8` (`dotPacked4x8AccSatEXT`) |
| `graphics_pairs` | `g00_min_vs_fs` .. `g13_vs_vtx_attrib` (`probes/graphics/`) | `EMI` (`UVSW`, ATST `op=4`, DEPTHF `op=6`), `ITR` (`persp_mode`), `FOP` derivatives, `SMP` (`lodm`), `PSB_WR`, `PSB_RD`, `sr8`/`sr27`/`sr29`, `VI` attribs |
| `state_twins` | `s00_base_tri_nocull` .. `s11_fmt_rgba16f` (`probes/graphics/`) | 1-state graphics pipeline twins isolating cull, winding, topology, depth/stencil/bias, alpha blend (`PSB_WR`), MSAA 4x, and `RGBA16F` |

### Dual-Silicon Comparison (`DXT-48-1536` vs `CXTP-48-1536 MC1`)

Running the exact same compute + graphics `.spv` corpora on Pixel 10 (`DXT-48-1536`) and Pixel 11 (`CXTP-48-1536 MC1`) and diffing `<p10>/...` against `<p11>/...` immediately proves whether `CXTP` introduces any USC ISA encoding deltas, register-bank shifts, or state-packing changes relative to `DXT`.
