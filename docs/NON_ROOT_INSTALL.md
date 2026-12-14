# FreePVR Non-Root Android Install & Rollback Guide

Clean-room installation and rollback instructions for running **FreePVR** (Mesa PowerVR Volcanic Vulkan ICD) on **unrooted Android 15/16/17+ (API 35+, 16 KiB page-aligned)** devices with Imagination PowerVR Volcanic GPUs (`DXT-48-1536` on Pixel 10 series, `CXTP-48-1536` on Pixel 11 series).

**No root, no unlocked bootloader, and no system-partition modifications are required.** FreePVR loads strictly inside each app's user-space Vulkan loader (`libadrenotools` or `VK_ICD_FILENAMES`), so rolling back to the stock system PowerVR driver takes less than one minute and never alters Android OS state.

---

## 0. Download & Verify Checksums First

Download the latest preview release from [`freesilicon/mesa` Releases (`freepvr-android-7a070749`)](https://github.com/freesilicon/mesa/releases/tag/freepvr-android-7a070749):

- **Android apps (Dolphin, Winlator Cmod, GameHub):** `freepvr-volcanic-android-arm64-7a070749.adpkg.zip`
- **Termux `aarch64` CLI / `llama.cpp` Vulkan compute:** `freepvr-volcanic-termux-aarch64-7a070749.tar.gz`
- **Checksums:** `SHA256SUMS.txt`

Verify integrity before installing:

```sh
sha256sum -c SHA256SUMS.txt
```

Expected digests for `freepvr-android-7a070749` (CI run [`49187962442`](https://github.com/freesilicon/mesa/actions/runs/49187962442)):

| File | Size | SHA-256 |
| --- | ---: | --- |
| `freepvr-volcanic-android-arm64-7a070749.adpkg.zip` | 8,909,804 B | `d2b91c9d3b93483c3993e6b44c72b7f9c0d8619ef3086a0acf59b24226394db8` |
| `freepvr-volcanic-termux-aarch64-7a070749.tar.gz` | 2,677,209 B | `00953667d8b10e261e25a77cd811b757fac27d17a28dfe87c6609212f0bef858` |
| `libvulkan_powervr_mesa.so` *(inside both archives)* | 8,893,272 B | `fcb646acfb227a2fd1a3abad0df40e98bd9695d822a44b3bdc8a0c9d5980472c` |

---

## 1. Winlator Cmod (`.adpkg.zip` via Adrenotools)

### Install
1. Copy `freepvr-volcanic-android-arm64-7a070749.adpkg.zip` to your device's `Download` folder.
2. Open **Winlator Cmod -> Contents / Adrenotools Driver Manager -> Install Driver**, and select `freepvr-volcanic-android-arm64-7a070749.adpkg.zip`.
   - Confirm it registers as **FreePVR — FreeSilicon.org** (`driverVersion: 27.0.0-devel-7a070749`).
3. Edit your container (**Container Settings -> Graphics Driver**):
   - Set **Graphics Driver** to **Wrapper** (Adrenotools).
   - Select **FreePVR — FreeSilicon.org** as the active Vulkan driver.
   - *(Recommended after upgrading)* Clear the container's Mesa shader cache (`~/.cache/mesa_shader_cache*`) so stale shader binaries are not reused.
4. Launch your container and confirm the adapter reports `PowerVR D-Series DXT-48-1536 (FreePVR — FreeSilicon.org)` (Vulkan `1.2.368`, `99` device extensions).

### Rollback (Winlator Cmod)
1. Force-stop Winlator Cmod if running.
2. Open **Container Settings -> Graphics Driver** and switch from **FreePVR — FreeSilicon.org** back to **System** (Stock PowerVR DDK).
3. *(Optional)* Remove FreePVR in **Adrenotools Driver Manager** and clear `~/.cache/mesa_shader_cache*`.

---

## 2. GameHub (`6.3.2+`, `GAMESCOPE_DRIVER_PATH` / Custom Vulkan Driver)

### Install
1. Extract `libvulkan_powervr_mesa.so` from `freepvr-volcanic-android-arm64-7a070749.adpkg.zip` (`8,893,272` bytes, `SHA-256: fcb646ac...`).
2. Stage `libvulkan_powervr_mesa.so` into GameHub's user-accessible driver library path (via GameHub's custom GPU driver selector or container copy into `<app-data>/files/user/lib/libvulkan_powervr_mesa.so`) and configure `GAMESCOPE_DRIVER_PATH` to point to that `.so`.
3. Launch a Vulkan or DXVK D3D11 title and confirm Gamescope loads `Mesa 3D Vulkan HAL` cleanly (`gamescope: Using custom Vulkan driver path: .../libvulkan_powervr_mesa.so`).

### Rollback (GameHub)
1. Force-stop GameHub.
2. Open the game's **PC Engine -> Compatibility / GPU Driver** settings and switch **GPU Driver** back to **System / Default** (or remove the `GAMESCOPE_DRIVER_PATH` override).
3. *(Optional)* Delete the staged `libvulkan_powervr_mesa.so` from GameHub's user library directory.

---

## 3. Dolphin Emulator (`.adpkg.zip`, Unrooted Android)

### Install
1. Copy `freepvr-volcanic-android-arm64-7a070749.adpkg.zip` to your device's `Download` folder.
2. Open **Dolphin -> Settings -> Graphics Settings -> GPU Driver -> Install** and select `freepvr-volcanic-android-arm64-7a070749.adpkg.zip`.
3. Select **FreePVR — FreeSilicon.org** as the active GPU Driver.
4. Under **Settings -> Graphics Settings -> Video Backend**, select **Vulkan**.

### Rollback (Dolphin Emulator)
1. Open **Settings -> Graphics Settings -> GPU Driver** and switch back to **System GPU Driver**.
2. *(Optional)* Tap the delete icon next to **FreePVR — FreeSilicon.org** to remove the unpacked `.adpkg`.

---

## 4. Termux `aarch64` (`.tar.gz` for Vulkan CLI / `llama.cpp` Compute)

### Install
1. Download `freepvr-volcanic-termux-aarch64-7a070749.tar.gz` and `SHA256SUMS.txt` in Termux.
2. Verify checksum and extract into a user directory:

```sh
sha256sum -c SHA256SUMS.txt --ignore-missing
mkdir -p "$HOME/freepvr-7a070749"
tar -xzf freepvr-volcanic-termux-aarch64-7a070749.tar.gz -C "$HOME/freepvr-7a070749"
ls -la "$HOME/freepvr-7a070749"
# Contains: libvulkan_powervr_mesa.so + freepvr_icd.aarch64.json
```

3. Bind the Vulkan loader exclusively to FreePVR via `VK_ICD_FILENAMES`:

```sh
export VK_ICD_FILENAMES="$HOME/freepvr-7a070749/freepvr_icd.aarch64.json"
vulkaninfo --summary
```

Example non-root `llama.cpp` Vulkan compute run:

```sh
VK_ICD_FILENAMES="$HOME/freepvr-7a070749/freepvr_icd.aarch64.json" \
  ./llama-cli -m qwen2.5-0.5b-instruct-q4_0.gguf -ngl 99 -fa 0 -p "The capital of France is" -n 64
```

### Rollback (Termux)
1. Unset the loader override in your shell (and remove any `export VK_ICD_FILENAMES=...` line from `~/.bashrc` or `~/.zshrc`):

```sh
unset VK_ICD_FILENAMES
```

2. *(Optional)* Remove the extracted directory:

```sh
rm -rf "$HOME/freepvr-7a070749"
```

3. Run `vulkaninfo --summary` to confirm the system PowerVR DDK adapter (`PowerVR D-Series ... MC1`) is active again.

---

## Troubleshooting & Reporting
- **Stale shaders after upgrading:** Clear the app's shader cache (`~/.cache/mesa_shader_cache*` in Winlator/Termux, or Android **Settings -> Apps -> Storage -> Clear cache**).
- **Minimum OS requirement:** Android 15+ (`minApi: 35`, 16 KiB `LOAD` alignment, `BTI`+`PAC`) on PowerVR Volcanic (`DXT-48-1536` / `CXTP-48-1536`).
- **Found a working title or bug?** Submit a structured report via the [Bug / Game Compatibility Report form](https://github.com/freesilicon/freepvr/issues/new?template=game-app-report.yml).
