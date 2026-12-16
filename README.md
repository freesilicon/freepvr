# FreePVR

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-3ECF8E?style=flat-square)](LICENSE)
[![Target: Volcanic DXT-48-1536 & CXTP-48-1536](https://img.shields.io/badge/silicon-DXT--48--1536%20%7C%20CXTP--48--1536-38BDF8?style=flat-square)](spec/freeusc/VOLCANIC-USC-ISA-MAP.md)
[![CI: Offline Tests & Clean-Room Audit](https://img.shields.io/badge/CI-Tests%20%26%20Clean--Room%20Audit-3ECF8E?style=flat-square)](.github/workflows/ci.yml)

**Clean-room PowerVR Volcanic GPU ISA specifications (`FreeUSC`), command-stream specs (`FreeCS`), offline shader/packet validators (`freepvr-twin`), and differential SPIR-V probe tooling for Google Pixel 10 (`DXT-48-1536`, `BVNC 71.2.2448.1212`) and Pixel 11 (`CXTP-48-1536 MC1`).**

FreePVR supplies the clean-room hardware specifications and offline validators powering [`freesilicon/mesa`](https://github.com/freesilicon/mesa) and [`freesilicon/linux`](https://github.com/freesilicon/linux), while staying clean and ready for upstream **Mesa (`pvr` / `pco` / `csbgen`)** and **Linux (`drm/imagination`)**.

---

## Non-Root Android Downloads & Living Compatibility Matrix

Run FreePVR on **unrooted Android 15/16/17+ (API 35+, 16 KiB page-aligned)** Pixel 10 (`DXT-48-1536`) and Pixel 11 (`CXTP-48-1536`) devices with no bootloader unlock, no root, and a 1-minute rollback to the stock system driver:

[![Download Latest Release: freepvr-android-7a070749](https://img.shields.io/badge/Download-freepvr--android--7a070749-2563EB?style=for-the-badge)](https://github.com/freesilicon/mesa/releases/tag/freepvr-android-7a070749)
[![Non-Root Install & Rollback Guide](https://img.shields.io/badge/Guide-1--Min%20Install%20%26%20Rollback-059669?style=for-the-badge)](docs/NON_ROOT_INSTALL.md)
[![Report a Game / App](https://img.shields.io/badge/Report%20a%20Game%20%2F%20App-Open%20Compat%20Form-D97706?style=for-the-badge)](https://github.com/freesilicon/freepvr/issues/new?template=game-app-report.yml)

- **Latest Prerelease:** [`freepvr-android-7a070749`](https://github.com/freesilicon/mesa/releases/tag/freepvr-android-7a070749) (`.adpkg.zip` for Dolphin / Winlator Cmod / GameHub, `.tar.gz` for Termux `aarch64`, plus `SHA256SUMS.txt` from CI run [`49187962442`](https://github.com/freesilicon/mesa/actions/runs/49187962442)).
- **Setup & Safe Rollback:** See [`docs/NON_ROOT_INSTALL.md`](docs/NON_ROOT_INSTALL.md) for checksum verification, per-app installation, and 1-minute rollback to the stock PowerVR DDK.
- **Contribute Test Results:** Click **[Report a Game / App](https://github.com/freesilicon/freepvr/issues/new?template=game-app-report.yml)** to submit structured compatibility reports with logcat or screenshots.

### Verified Core Compatibility Matrix

| App / Workload | Device | Android Build / DDK | FreePVR Tag | Status | Verified Result & Notes |
| --- | --- | --- | --- | --- | --- |
| **Dolphin `2609-358`** *(Vulkan, `2404×1080`)* | Pixel 11 Pro XL (`CXTP-48-1536 MC1`) | Android 16 / Stock PowerVR DDK | `freepvr-android-5b277d59` *(carried in `7a070749`)* | Verified | Sustained `4 × 305s` ABBA (`59,880` frames): **49.067 vs 48.786 FPS**, **-34.5% missed frames** (`213.5` vs `326.0`), static UI SSIM `0.9944–0.999992`, `0` faults. |
| **Winlator Cmod `v13.1.1`** *(`AIO-Graphics-Test v2.3.1 --cube vk`, `500×500`)* | Pixel 10 Pro Fold (`DXT-48-1536`, unrooted) | Android 17 `CP3A.261005.005` / DDK `25.3@6908880` | `0f13030b` *(carried in `7a070749`)* | Verified | Sustained `4 × 305s` unplugged ABBA: **2,022.94 vs 2,033.98 FPS** (`-0.54%` parity), **-8.75% power** (`5.234` vs `5.736 W`), **-8.25% gross / -9.75% net mJ/f**, **-3 to -4 °C GPU peak** (`53` vs `56–57 °C`), `0` faults. Tear-free paired SSIM **`0.9698`** (`≥ 0.95`; caveat: standalone Winlator DXVK `1.10.x` and Zink GL `3.3+` still await `geometryShader`). |
| **GameHub `6.3.2` DXVK D3D11 + Dear ImGui** *(`AIO-Graphics-Test v2.3.1`, `GAMESCOPE_DRIVER_PATH`)* | Pixel 10 Pro Fold (`DXT-48-1536`, unrooted) | Android 17 `CP3A.261005.005` / DDK `25.3@6908880` | `freepvr-android-7a070749` | Verified *(single-run)* | Live DXVK D3D11 + full Dear ImGui shell (`1172×689` AHB passthrough): **59.86 FPS** (`60 FPS` VSync-locked, `LaunchValidationTrace=Passed`, `0` stubs/faults; `--cube dx11` **59.89 FPS** @ `1.3–1.7 W`, `--cube vk` **60.02 FPS**). |
| **Termux `llama.cpp` Vulkan** *(`qwen2.5-0.5b-instruct-q4_0.gguf`, `-ngl 99 -fa 0`)* | Pixel 11 Pro XL (`CXTP-48-1536 MC1`, non-root) | Android 16 / `VK_ICD_FILENAMES` | `6ee2aa53` *(carried in `7a070749`)* | Verified | `llama-cli`: **29.5 pp / 10.2 tg t/s** coherent output (`llama-bench`: `pp128 = 4.67`, `tg32 = 9.95 t/s`; `test-backend-ops` `MUL_MAT q4_0`: `106/106` PASS, `0` faults). |
| **Switch Emulators** *(Vulkan `.adpkg.zip`)* | Pixel 10 / Pixel 11 (unrooted) | Android 15–17 (API 35+) | `freepvr-android-7a070749` | Community Testing Needed | Drop-in `.adpkg.zip` ready for testing; file results via the [Bug / Game Compatibility Report form](https://github.com/freesilicon/freepvr/issues/new?template=game-app-report.yml). |
| **Additional Direct3D 9 / 10 / 11 PC Titles** *(GameHub / Winlator)* | Pixel 10 / Pixel 11 (unrooted) | Android 15–17 (API 35+) | `freepvr-android-7a070749` | Community Testing Needed | GameHub DXVK D3D11 and Winlator WineD3D/Zink are ready for broader game tests (standalone Winlator DXVK `1.10.x` awaits `geometryShader`); attach logcat/screenshots when reporting. |

---

## Shipped Silicon Milestones

| Silicon | Verified Clean-Room Outcome | Downstream Consumer |
| --- | --- | --- |
| **Pixel 10 (`DXT-48-1536`, Tensor G5)** | Clean-room Volcanic Vulkan compute (`FP16`, paired `F16X2` MMA, wait-fence scoreboard, matvec) delivers **zero-env `151.22 t/s` prefill / `15.12 t/s` decode** (`0/0` faults) on `llama.cpp` — **beating Google stock Android 17 `DDX 25.3` (`14.89 t/s`)** — alongside GPU-accelerated `Hyprland`/Zink bring-up and 3-bus memory-fabric OPP (`3.66x` decode lift). | [`freesilicon/mesa`](https://github.com/freesilicon/mesa) (`#1`, `#2`), [`freesilicon/linux`](https://github.com/freesilicon/linux) (`#1`, `#2`, `#3`) |
| **Pixel 11 (`CXTP-48-1536 MC1`, Tensor G6)** | Non-root stock hardware calibration measured **`50.66 GB/s`** memory bandwidth (`74.5%` peak), **`3,197 GFLOPs` FP16** (`4.6x` faster than `INT8`), and `1,286 MHz` OPP; `freepvr-twin` now ships `DXT`/`CXTP` architecture profiles, static scoreboard audits, and OPP/precision analysis (`#18`). | [`freepvr-twin/`](freepvr-twin/), [`freesilicon/freesched`](https://github.com/freesilicon/freesched) |

---

## Plain-English Overview

Modern Pixel Tensor SoCs pair Google's custom CPU/TPU blocks with **Imagination PowerVR Volcanic** GPUs (`DXT-48-1536` on Tensor G5 / Pixel 10, `CXTP-48-1536 MC1` on Tensor G6 / Pixel 11). While upstream Linux (`drm/imagination`) and Mesa (`pvr` + `pco`) already support earlier PowerVR **Rogue** GPUs, Volcanic introduces major breaking hardware changes:

- **Completely new shader machine code (`FreeUSC`)**: Replaces Rogue's byte-aligned 3-phase instruction groups with variable-length 1–4 x 32-bit little-endian words framed by bit 31 (`EOI`), 17 opcode families, 16 canonical register banks, re-indexed special registers/constants, inline data fences, and **128-wide SIMD subgroups**.
- **Completely new geometry command stream & state descriptors (`FreeCS`)**: Replaces Rogue's 32-bit `VDMCTRL` stream with a two-level **64-bit QWORD Draw Call Engine (DCE)**, an indirect 16-byte Pixel Shader Descriptor Table, 32K (15-bit) texture/surface coordinates, raw byte-addressed 48-bit virtual addresses in `PBESTATE`/`TEXSTATE`, multi-word ZLS v2, and a new 6-step `RGX_CR_SOFT_RESET` sequence.

FreePVR packages these specifications, offline validators, and the 56-compute + 14-graphics black-box Vulkan verification suite into one standalone, zero-blob repository:

| Component | Path | Scope | Consumer |
| --- | --- | --- | --- |
| **`Clean-Room Provenance`** | [`CLEANROOM.md`](CLEANROOM.md) | Protocol/fact separation, zero-GPL-copy boundary, and 3-command black-box Pixel 10/11 reproducer | Upstream Mesa & Linux acceptance |
| **`FreeUSC` Specs** | [`spec/freeusc/`](spec/freeusc/VOLCANIC-USC-ISA-MAP.md) | 17-family (`+ AP`) Volcanic USC word framing, 16 canonical banks, `SR 0..60`, `SC 0..127`, `CTRL`/`COND`, full ALU/Bitwise/DMA/SMP/ITR/EMI/PSB opcodes, 40/64-bit BDA, 128-wide subgroups, active BRNs | `freesilicon/mesa` & upstream `src/imagination/pco/` |
| **`FreeCS` Specs** | [`spec/freecs/`](spec/freecs/VDM-PPP-CLEANROOM-SPEC.md) | 64-bit QWORD DCE (`vdm`), Volcanic `PPP_STATE` + 16B Pixel Shader Table, `RGX_CR_SOFT_RESET`, `S7_TOP` ISP/ZLS v2, `PBESTATE`, `TEXSTATE`, `CDM`/`PDS` deltas | `freesilicon/mesa` `csbgen/volcanic/`, `pvr/`, Linux `drm/imagination` |
| **Offline Validators (`freepvr-twin`)** | [`freepvr-twin/`](freepvr-twin/) | Volcanic CSB/FW-ABI validator, MMUv4 & CDM stack-state checks, 128-lane USC simulator, `DXT`/`CXTP` architecture profiles, static scoreboard audit & OPP/precision analyzer | Offline compiler & driver CI |
| **`FreeUSC` Tools** | [`tools/freeusc/`](tools/freeusc/volcanic_bitdiff.py) | Offline Volcanic USC instruction framer, Vulkan pipeline-cache / `VK_KHR_pipeline_binary` extractor (`verify_blackbox_probes.py`) & bit-differ, `rgx.sh` parser, compute & graphics SPIR-V generators | Offline host verification & compiler bring-up |
| **`FreeCS` Tools** | [`tools/freecs/`](tools/freecs/freecs_packet_validator.py) | Offline packer/decoder and proof-vector validator for DCE, `TA_STATE_HEADER`, `PBESTATE`, `TEXSTATE`, and `RGX_CR_SOFT_RESET` | `csbgen` XML cross-check |
| **Black-Box Probes & Proof** | [`probes/`](probes/CAPTURE-MANIFEST.md), [`proof/`](proof/kodiak-blackbox-verification/PROOF.md) | 56 compute + 14 graphics GLSL 4.60 twin pairs + 12 state twins, standalone C11 Vulkan capture sweeper & 18-suite live GPU verifier (`vk_blackbox_verify.c`), sanitized `CXTP-48-1536 MC1` proof report | Pixel 10 (`DXT`) / Pixel 11 (`CXTP`) independent silicon proof |

---

## 60-Second Offline Quickstart (No Phone Required)

Every validator, parser, packet check, and clean-room audit runs offline on any macOS or Linux laptop with Python 3.9+ (standard library only):

```bash
# 1. Run the clean-room boundary & SPDX audit (must pass with 0 violations)
./scripts/clean-room-audit.sh

# 2. Run the full offline unit test suite (FreeUSC + FreeCS + freepvr-twin + probe parity)
python3 -m unittest discover -s tests -v

# 3. Run individual CLI self-tests
python3 tools/freeusc/volcanic_bitdiff.py --self-test
python3 tools/freeusc/rgx_sh_parser.py --self-test
python3 tools/freeusc/gen_spirv_probes.py --self-test
python3 tools/freeusc/gen_graphics_probes.py --self-test
python3 tools/freeusc/verify_blackbox_probes.py --self-test
python3 tools/freecs/freecs_packet_validator.py --self-test
```

### Install via PyPI

Once published, install the pure-Python offline validators and CLI tools directly with:

```bash
pip install freepvr
```

Exposed CLI commands: `freecs-validate`, `freeusc-sim`, `volcanic-bitdiff`, `rgx-sh-parser`, `gen-spirv-probes`, and `freecs-validator`.

### Optional: Compile SPIR-V Probes & Vulkan Verification Binaries

Binary `.spv` files are intentionally **not committed** to this repository; only human-readable GLSL sources (`56` compute `.comp` under [`probes/spirv/`](probes/spirv/) and `14` graphics `.vert`/`.frag` pairs under [`probes/graphics/`](probes/graphics/)) are tracked. To regenerate and validate both SPIR-V 1.5 (`vulkan1.2`) corpora locally (requires `glslangValidator` and `spirv-val`):

```bash
python3 tools/freeusc/gen_spirv_probes.py --out-dir local-captures/spv --keep-disasm
python3 tools/freeusc/gen_graphics_probes.py --out-dir local-captures/spv_graphics --keep-disasm
```

To build the standalone C11 Vulkan capture sweeper and live black-box graphics/compute verifier (requires Vulkan headers, `libvulkan`, and `libm`):

```bash
gcc -std=c11 -O2 -Wall -Wextra -Werror \
  -o local-captures/vk_pipeline_cache_sweeper \
  probes/vk_pipeline_cache_sweeper.c -lvulkan
gcc -std=c11 -O2 -Wall -Wextra -Werror \
  -o local-captures/vk_blackbox_verify \
  probes/vk_blackbox_verify.c -lvulkan -lm
```

See [`CLEANROOM.md`](CLEANROOM.md) and [`probes/CAPTURE-MANIFEST.md`](probes/CAPTURE-MANIFEST.md) for the Android NDK cross-compile and on-device black-box reproduction workflow (`56/56` compute + `14/14` graphics + `18/18` live GPU suites verified on `CXTP-48-1536 MC1` in [`proof/kodiak-blackbox-verification/PROOF.md`](proof/kodiak-blackbox-verification/PROOF.md)).

---

## Mesa & Linux `drm/imagination` Handoff Highlights

All 13 hardware interface gaps needed for Volcanic Phase 4 bring-up are closed in the clean-room specifications with explicit provenance tags (`[V-GPL]`, `[V-BIN]`, `[V-ROUNDTRIP]`, `[V-PROBE]`, `[V-HW]`, `[OPEN]`):

1. **Critical `csbgen/volcanic/` Silicon Fixes Identified**:
   - `pbestate.xml`: `STATE_WORD0` is a raw byte address (`shift="0"`, NOT `shift="2"`); full `STATE_WORD0..2` + 64-bit `REG_WORD0..2` specified in [`VDM-PPP-CLEANROOM-SPEC.md`](spec/freecs/VDM-PPP-CLEANROOM-SPEC.md).
   - `texstate.xml` & `pco/usclib/tex.cl`: `DXT-48-1536` widens `IMAGE_WORD0` to 15-bit 32K dimensions (`width=[41:27]`, `height=[56:42]`), uses raw byte VA in `IMAGE_WORD1`, adds `IMAGE_WORD2[7:6]` = `smpcnt` (`1u << ((word2_lo >> 6u) & 3u)`), plus `IMAGE_WORD3` and `SAMPLER_WORD1`.
   - `cdm.xml`: 5 `DXT-48-1536` deltas (`KERNEL0.block_type=3`, 8-bit `usc_unified_size[19:12]`, `KERNEL1[1]`, `KERNEL8` common-store/event fields); `pds.xml` verified 100% clean.
2. **New `csbgen/volcanic/` Streams & Control Registers**:
   - Two-level 64-bit QWORD DCE (`Handle Buffer` + 10 opcodes `0x01..0x0c`), Volcanic `PPP_STATE` with indirect 16-byte Pixel Shader Descriptor Table (`0x00ff_0d87` = 23-dword single-viewport proof vector), `S7_TOP` ISP + 4-word ZLS v2, and the 6-step `RGX_CR_SOFT_RESET` (`0x0100`, mask `0x7fffffe0_007bdeff`, bit `37` = `GARTEN_EN`) boot sequence.
3. **Volcanic `pco` Shader Backend**:
   - Bit-exact 1–4 dword LE word framing (`bit 31` EOI, default-word elision, `CTRL.NOP` alignment, `CTRL.END = 0x8000031c`), 16 canonical register banks, Volcanic `SR 0..60` & `SC 0..127`, full execution families (`FOP`, `AF32`, `INT`, `DOT8`, `MOV`, `BIT`, `DMA`, `SMP`, `TAP`, `ITR`, `EMI`, `PSB_WR`/`RD`, `CTRL`, `COND`), 40/64-bit BDA, 128-wide `SLOT`-based subgroup lowering, and active Volcanic BRN catalog.
   - Framing and `ISA_CTRL` round-trip verified with **0 errors** across **1,927 real `DXT-48-1536` shaders (38,967 instructions)** (`4,587/4,587` `CTRL` round-trips, `139/139` valid relative `BR` target landings).

---

## Repository Layout

```text
.
├── CLEANROOM.md                             # Clean-room provenance, GPL boundary & black-box reproducer
├── CONTRIBUTING.md                          # Clean-room rules & contributor workflow
├── LICENSE                                  # Apache-2.0
├── README.md
├── .github/
│   ├── ISSUE_TEMPLATE/                      # Structured Bug / Game Compatibility Report form & config
│   └── workflows/ci.yml                     # Clean-room audit, offline tests, C11 & SPIR-V validation
├── docs/
│   └── NON_ROOT_INSTALL.md                  # Unrooted Android install & 1-minute rollback guide
├── freepvr-twin/                            # Offline Volcanic CSB/FW-ABI, MMUv4, 128-lane USC & DXT/CXTP validators
├── probes/
│   ├── CAPTURE-MANIFEST.md                  # On-device VK_KHR_pipeline_binary & live GPU proof runbook
│   ├── vk_blackbox_verify.c                 # C11 graphics pipeline capturer + 18-suite live GPU verifier
│   ├── vk_khr_pipeline_binary_compat.h      # Khronos Vulkan 1.4 VK_KHR_pipeline_binary compat defs
│   ├── vk_pipeline_cache_sweeper.c          # Standalone C11 Vulkan compute probe sweeper
│   ├── vk_probe_common.h                    # Shared confined file I/O & JSON helpers
│   ├── graphics/                            # 14 clean-room GLSL 4.60 .vert/.frag pairs + 12 state twins manifest
│   └── spirv/                               # 56 clean-room GLSL 4.60 .comp sources + manifest (zero .spv blobs)
├── proof/
│   └── kodiak-blackbox-verification/        # Sanitized Pixel 11 CXTP-48-1536 black-box PROOF.md & summary JSON
├── scripts/
│   └── clean-room-audit.sh                  # Enforces zero blobs, zero vendor code, zero PII/paths
├── spec/
│   ├── freecs/
│   │   └── VDM-PPP-CLEANROOM-SPEC.md        # FreeCS: DCE, PPP, CR, ISP/ZLS v2, PBE, TEXSTATE, CDM/PDS
│   └── freeusc/
│       ├── VOLCANIC-USC-ISA-MAP.md          # FreeUSC Core: framing, banks, SR/SC, CTRL, COND
│       ├── VOLCANIC-USC-OPCODES.md          # FreeUSC Ops: ALU, bitwise, DMA/BDA, SMP/ITR/EMI/PSB, subgroups
│       └── RGX-SH-INVENTORY.md              # Structural inventory of TQ shader container format
├── tests/                                   # Offline unittest/pytest suite (zero hardware needed)
└── tools/
    ├── freecs/
    │   └── freecs_packet_validator.py       # FreeCS packet/CR bitfield packer & proof-vector validator
    └── freeusc/
        ├── gen_graphics_probes.py           # 14 graphics pairs + 12 state twins GLSL/SPIR-V generator
        ├── gen_spirv_probes.py              # 56-probe 1-op paired-twin GLSL/SPIR-V generator
        ├── rgx_sh_parser.py                 # rgx.sh container parser & chunk extractor
        ├── verify_blackbox_probes.py        # Offline VK_KHR_pipeline_binary USC extractor & PROOF.md builder
        └── volcanic_bitdiff.py              # Pipeline-cache parser, USC framer & paired-twin bit-differ
```

---

## Clean-Room Policy

- **Zero proprietary artifacts**: This repository contains **zero** vendor binaries (`.so`, `.bin`, `.fw`, `.ko`, `rgx.sh.*`, `.spv`), zero vendor source code, zero proprietary headers, and zero verbatim decompiled output.
- **Automated enforcement**: Every commit and pull request is gated by [`scripts/clean-room-audit.sh`](scripts/clean-room-audit.sh) and [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
- **Local captures stay local**: Any user-extracted vendor files or on-device Vulkan pipeline captures belong strictly under gitignored `local-captures/` and must never be committed.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
