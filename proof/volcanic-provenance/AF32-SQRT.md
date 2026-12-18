# AF32 square root on CXTP-48-1536

Thanks to @meldrum11 for the DXT-48-1536 observations in [#29](https://github.com/freesilicon/freepvr/issues/29).
Stock PowerVR C-Series CXTP-48-1536 MC1, driver `26.1@6967606`:

| GLSL | `[V-PROBE]` pipeline binary words | Decoded AF32 operations |
|---|---|---|
| VS `inversesqrt(x)` | `8802429a` | 1 FRSQ |
| VS `sqrt(x)` | `8a00429a` | **2 FSQRT** |
| VS `log2(x)` | `8a02429a` | 3 FLOG |
| FS `sqrt(x)` | `8022449a 8000129a` | 1 FRSQ → 0 FRCP |

The VS twins have identical operands (`r1 ← vi1`) and differ only in the opcode bits.
The DXT word `8a80401a` uses `vi0 ← vi0`. Keep both VS `invariant` declarations:
without them this compiler also lowered VS `sqrt` to the two-op sequence.
The verifier checks the decoded instructions rather than assuming a lowering from the GLSL.

## `[V-HW]` results

The same two captured `sqrt` pipelines drew 4,096 points each via `vkQueueSubmit`.
Flat integer varyings and `R32G32_UINT` preserve the input echo and result bits.
Every input echo matched; two runs produced identical rows. The reference is device
`sqrtf`, independently checked against host square root rounded to binary32.

| Input | `sqrtf` bits | VS and FS bits | ULP distance each |
|---|---|---|---:|
| +0 | `00000000` | `00000000` | 0 |
| −0 | `80000000` | `80000000` | 0 |
| 1 | `3f800000` | `3f800000` | 0 |
| 2 | `3fb504f3` | `3fb504f3` | 0 |
| 3 | `3fddb3d7` | `3fddb3d7` | 0 |
| 4 | `40000000` | `40000000` | 0 |
| 0.25 | `3f000000` | `3f000000` | 0 |
| 1e−20 | `2edbe6ff` | `2edbe6ff` | 0 |
| 1e20 | `501502f9` | `501502f9` | 0 |
| FLT_MIN | `20000000` | `20000000` | 0 |
| 1e−40 | `1e3ce4e7` | `00000000` | 507307239 |
| −1 | `7fc00000` | `7fc00000` | NaN |
| +∞ | `7f800000` | `7f800000` | exact |
| qNaN | `7fc00000` | `7fc00000` | NaN |
| smallest positive subnormal | `1a3504f3` | `00000000` | 439682291 |
| largest positive subnormal | `1fffffff` | `00000000` | 536870911 |

Positive normal sweep: 4,080 distinct inputs, all 254 normal exponent fields,
xorshift32 mantissas (seed 29). Distances count representable FP32 steps.

| Comparison | Exact | 1 ULP | 2 ULP | Max ULP |
|---|---:|---:|---:|---:|
| VS vs `sqrtf` | 3743 | 337 | 0 | 1 |
| FS vs `sqrtf` | 2815 | 1258 | 7 | 2 |
| VS vs FS | 2769 | 1293 | 18 | 2 |

This is a sampled result, not a worst-case guarantee. Neither path demonstrated
subnormal preservation. The simulator models the observed flush and special cases,
not the hardware approximation error. Negative `sqrt` is a characterization, not a GLSL guarantee.

## Reproduce

Build outside the source tree. Use a fresh output directory on a stock Vulkan device with
`VK_KHR_pipeline_binary`. The SPIR-V, raw captures and readbacks are local only.

```sh
"$ANDROID_NDK_CLANG" -std=c11 -O2 -Wall -Wextra -Werror probes/vk_blackbox_verify.c -lvulkan -lm -o "$BUILD/vk_blackbox_verify"
python3 tools/freeusc/gen_provenance_probes.py --out-dir "$BUILD/src" --compile-spv "$BUILD/spv"
```

Transfer the executable and `spv/graphics` to the device, then run there:

```sh
mkdir measured
./vk_blackbox_verify --af32-sqrt --graphics-spv-dir graphics --out-dir measured
```

Copy `measured` back and check the sanitized result against `guards.af32_sqrt` in
[`provenance_manifest.json`](provenance_manifest.json):

```sh
PYTHONPATH=tools/freeusc python3 - "$BUILD/measured" <<'PY'
import json, sys
from pathlib import Path
from verify_provenance_manifest import verify_af32_sqrt
print(json.dumps(verify_af32_sqrt(Path(sys.argv[1])), indent=2))
PY
```

For full manifest regeneration, pass `--af32-dir "$BUILD/measured"` in addition to
the regular `--capture-dir` and `--hw-report` arguments.
