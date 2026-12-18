#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""
Clean-Room Volcanic Provenance Table-Derivation Probe Generator (`[V-PROBE]`).

Generates deterministic GLSL 4.60 compute and graphics shader probes under
`probes/provenance/` that isolate:
  1. All 128 hardware Special Constants (`sc0`..`sc127`) via Stock Vulkan
     `VK_KHR_pipeline_binary` / `vkGetPipelineCacheData` captures.
  2. All 8 `FOP` comparison / min-max test ops (`fop_tst_swap`:
     `NEQ`, `EQ`, `FMIN`, `FMAX`, `GT`, `GTE`, `LTE`, `LT`).
  3. `AF32` trigonometric source modifier behavior (`fsin`/`fcos` with `abs`/`neg`).
  4. `SMP` integer-coordinate `REPLACE` LOD behavior (`texelFetch` const & dynamic LOD).
  5. `BIT_LUT16` (`0x38`) coverage of 3-input mux and bitwise ops (confirming
     unshipped `BIT_LUT32` `0x06` is unnecessary).
  6. `MOV` `PCK`/`UNPCK` conversion formats (`vmap_pck_conv_fmt`) across compute
     and graphics vertex/fragment attachment pipelines.

Only human-readable GLSL sources and `provenance_corpus.json` are committed to git;
SPIR-V compilation targets an ephemeral `/tmp` (or caller-specified) directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "freepvr-twin"))

from freepvr_twin.freeusc_isa import SC_TABLE  # noqa: E402


@dataclass(frozen=True)
class ProvenanceProbeSpec:
    probe_id: str
    stage: str  # "compute" | "graphics"
    category: str
    target_symbol: str
    description: str
    comp_file: Optional[str] = None
    vert_file: Optional[str] = None
    frag_file: Optional[str] = None
    vtx_vk_format: Optional[str] = None
    color_vk_format: Optional[str] = None
    uses_sampler: bool = False
    uses_storage_image: bool = False
    image_glsl_fmt: Optional[str] = None
    expected_sc: Optional[int] = None
    expected_tst_type: Optional[int] = None


def _is_normal_f32(bits: int) -> bool:
    exp = (bits >> 23) & 0xFF
    return 0 < exp < 255


def _sc_shader_source(idx: int, bits: int) -> str:
    """
    Generate a clean GLSL compute shader whose non-folded ALU op references SC[idx].

    For IEEE-754 finite normals/zero we emit `float` ops (`FOP.FADD`/`FOP.FMUL`);
    for integer/bitmask/packed constants (including `0x00000000`, `0x80000000`,
    and `0x3f800000`-adjacent patterns) we also emit an integer/bitwise probe
    using SSBO-backed values so the compiler cannot constant-fold the literal out.
    """
    hex_lit = f"0x{bits:08x}u"
    if idx == 0:
        # sc0 = 0x00000000: FADD(in[i], 0.0) in float + FMA(a, b, 0.0) prevents folding
        return f"""#version 460
// SPDX-License-Identifier: Apache-2.0
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InA {{ float a[]; }};
layout(set = 0, binding = 1) readonly buffer InB {{ float b[]; }};
layout(set = 0, binding = 2) writeonly buffer Out {{ float o[]; }};
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    float z = uintBitsToFloat(0x00000000u);
    o[gid] = fma(a[gid], b[gid], z);
}}
"""
    if idx == 14:
        # sc14 = 0x80000000: bitwise XOR with sign-bit mask
        return f"""#version 460
// SPDX-License-Identifier: Apache-2.0
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InA {{ uint a[]; }};
layout(set = 0, binding = 1) readonly buffer InB {{ uint b[]; }};
layout(set = 0, binding = 2) writeonly buffer Out {{ uint o[]; }};
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    o[gid] = (a[gid] ^ 0x80000000u) + (b[gid] & 1u);
}}
"""
    if idx == 61:
        # sc61 = 0x00000004: explicit uint multiply/add
        return f"""#version 460
// SPDX-License-Identifier: Apache-2.0
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InA {{ uint a[]; }};
layout(set = 0, binding = 1) readonly buffer InB {{ uint b[]; }};
layout(set = 0, binding = 2) writeonly buffer Out {{ uint o[]; }};
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    o[gid] = (a[gid] * 4u) ^ b[gid];
}}
"""
    if _is_normal_f32(bits):
        val = struct.unpack("<f", struct.pack("<I", bits))[0]
        if math.isfinite(val) and val != 0.0:
            return f"""#version 460
// SPDX-License-Identifier: Apache-2.0
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InA {{ float a[]; }};
layout(set = 0, binding = 1) readonly buffer InB {{ float b[]; }};
layout(set = 0, binding = 2) writeonly buffer Out {{ float o[]; }};
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    float c = uintBitsToFloat({hex_lit});
    o[gid] = a[gid] + c + b[gid] * 0.5;
}}
"""
    return f"""#version 460
// SPDX-License-Identifier: Apache-2.0
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InA {{ uint a[]; }};
layout(set = 0, binding = 1) readonly buffer InB {{ uint b[]; }};
layout(set = 0, binding = 2) writeonly buffer Out {{ uint o[]; }};
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    o[gid] = (a[gid] ^ {hex_lit}) + (b[gid] & 1u);
}}
"""


def _fop_tst_shader(op_expr: str) -> str:
    return f"""#version 460
// SPDX-License-Identifier: Apache-2.0
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InA {{ float a[]; }};
layout(set = 0, binding = 1) readonly buffer InB {{ float b[]; }};
layout(set = 0, binding = 2) writeonly buffer Out {{ float o[]; }};
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    float x = a[gid];
    float y = b[gid];
    o[gid] = {op_expr};
}}
"""


def _af32_shader(expr: str) -> str:
    return f"""#version 460
// SPDX-License-Identifier: Apache-2.0
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InA {{ float a[]; }};
layout(set = 0, binding = 1) readonly buffer InB {{ float b[]; }};
layout(set = 0, binding = 2) writeonly buffer Out {{ float o[]; }};
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    float x = a[gid];
    float y = b[gid];
    o[gid] = {expr} + y * 0.0001;
}}
"""


def _bit_shader(expr: str) -> str:
    return f"""#version 460
// SPDX-License-Identifier: Apache-2.0
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InA {{ uint a[]; }};
layout(set = 0, binding = 1) readonly buffer InB {{ uint b[]; }};
layout(set = 0, binding = 2) writeonly buffer Out {{ uint o[]; }};
layout(set = 0, binding = 3) readonly buffer InC {{ uint c[]; }};
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    uint x = a[gid];
    uint y = b[gid];
    uint z = c[gid];
    o[gid] = {expr};
}}
"""


def _conv_compute_shader(body: str, header_ext: str = "") -> str:
    return f"""#version 460
// SPDX-License-Identifier: Apache-2.0
{header_ext}layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InA {{ uvec4 a[]; }};
layout(set = 0, binding = 1) readonly buffer InB {{ vec4 b[]; }};
layout(set = 0, binding = 2) writeonly buffer Out {{ uvec4 o[]; }};
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    uvec4 ua = a[gid];
    vec4 fb = b[gid];
{body}
}}
"""


VS_VTX_ATTR_VEC4 = """#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in vec4 a_attr;
layout(location = 0) out vec4 v_val;
void main() {
    const vec2 POS[3] = vec2[3](vec2(-0.9, -0.9), vec2(0.9, -0.9), vec2(0.0, 0.9));
    gl_Position = vec4(POS[gl_VertexIndex % 3], 0.5, 1.0);
    v_val = a_attr;
}
"""

VS_VTX_ATTR_UVEC4 = """#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in uvec4 a_attr;
layout(location = 0) flat out uvec4 v_uval;
void main() {
    const vec2 POS[3] = vec2[3](vec2(-0.9, -0.9), vec2(0.9, -0.9), vec2(0.0, 0.9));
    gl_Position = vec4(POS[gl_VertexIndex % 3], 0.5, 1.0);
    v_uval = a_attr;
}
"""

VS_VTX_ATTR_IVEC4 = """#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in ivec4 a_attr;
layout(location = 0) flat out ivec4 v_ival;
void main() {
    const vec2 POS[3] = vec2[3](vec2(-0.9, -0.9), vec2(0.9, -0.9), vec2(0.0, 0.9));
    gl_Position = vec4(POS[gl_VertexIndex % 3], 0.5, 1.0);
    v_ival = a_attr;
}
"""

VS_QUAD_UV = """#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) out vec2 v_uv;
void main() {
    const vec2 POS[4] = vec2[4](
        vec2(-1.0, -1.0), vec2(1.0, -1.0),
        vec2(-1.0,  1.0), vec2(1.0,  1.0)
    );
    const vec2 UV[4] = vec2[4](
        vec2(0.0, 0.0), vec2(1.0, 0.0),
        vec2(0.0, 1.0), vec2(1.0, 1.0)
    );
    uint i = uint(gl_VertexIndex) & 3u;
    gl_Position = vec4(POS[i], 0.0, 1.0);
    v_uv = UV[i];
}
"""

FS_OUT_VEC4 = """#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in vec4 v_val;
layout(location = 0) out vec4 o_col;
void main() {
    o_col = v_val;
}
"""

FS_OUT_UVEC4 = """#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) flat in uvec4 v_uval;
layout(location = 0) out uvec4 o_ucol;
void main() {
    o_ucol = v_uval;
}
"""

FS_OUT_IVEC4 = """#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) flat in ivec4 v_ival;
layout(location = 0) out ivec4 o_icol;
void main() {
    o_icol = v_ival;
}
"""

FS_TEXEL_FETCH_CONST = """#version 460
// SPDX-License-Identifier: Apache-2.0
layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_col;
void main() {
    ivec2 coord = ivec2(clamp(v_uv * 1.5, 0.0, 1.0));
    o_col = texelFetch(u_tex, coord, 1);
}
"""

FS_TEXEL_FETCH_DYN = """#version 460
// SPDX-License-Identifier: Apache-2.0
layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(set = 0, binding = 1) readonly buffer LodBuf { int lod_in[]; };
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_col;
void main() {
    ivec2 coord = ivec2(clamp(v_uv * 1.5, 0.0, 1.0));
    int lod = lod_in[0];
    o_col = texelFetch(u_tex, coord, lod);
}
"""


def build_provenance_specs() -> Tuple[List[ProvenanceProbeSpec], Dict[str, str]]:
    """Build deterministic provenance probe specifications and file contents."""
    specs: List[ProvenanceProbeSpec] = []
    files: Dict[str, str] = {}

    # 1. All 128 Special Constants (sc0..sc127)
    for idx, bits in enumerate(SC_TABLE):
        pid = f"sc_{idx:03d}"
        fname = f"compute/{pid}.comp"
        files[fname] = _sc_shader_source(idx, bits)
        specs.append(
            ProvenanceProbeSpec(
                probe_id=pid,
                stage="compute",
                category="sc_table",
                target_symbol=f"pco_volcanic_sc_table[{idx}]",
                description=f"Isolate SC[{idx}] = 0x{bits:08x}",
                comp_file=fname,
                expected_sc=idx,
            )
        )

    # 2. All 8 FOP test / min-max ops (fop_tst_swap)
    ftst_cases = [
        ("ftst_0_neq", 0, "(x != y) ? 1.0 : 0.0", "NEQ (tst_type=0)"),
        ("ftst_1_eq", 1, "(x == y) ? 1.0 : 0.0", "EQ (tst_type=1)"),
        ("ftst_2_fmin", 2, "min(x, y)", "FMIN (tst_type=2)"),
        ("ftst_3_fmax", 3, "max(x, y)", "FMAX (tst_type=3)"),
        ("ftst_4_gt", 4, "(x > y) ? 1.0 : 0.0", "GT (tst_type=4)"),
        ("ftst_5_gte", 5, "(x >= y) ? 1.0 : 0.0", "GTE (tst_type=5)"),
        ("ftst_6_lte", 6, "(x <= y) ? 1.0 : 0.0", "LTE (tst_type=6)"),
        ("ftst_7_lt", 7, "(x < y) ? 1.0 : 0.0", "LT (tst_type=7)"),
    ]
    for pid, tst_id, expr, desc in ftst_cases:
        fname = f"compute/{pid}.comp"
        files[fname] = _fop_tst_shader(expr)
        specs.append(
            ProvenanceProbeSpec(
                probe_id=pid,
                stage="compute",
                category="fop_tst_swap",
                target_symbol=f"fop_tst_swap[{tst_id}]",
                description=desc,
                comp_file=fname,
                expected_tst_type=tst_id,
            )
        )

    # 3. AF32 trigonometric abs/neg probes
    af32_cases = [
        ("af32_sin", "sin(x)", "AF32 FSIN base"),
        ("af32_sin_abs", "sin(abs(x))", "AF32 FSIN with abs(x)"),
        ("af32_sin_neg", "sin(-x)", "AF32 FSIN with -x"),
        ("af32_cos", "cos(x)", "AF32 FCOS base"),
        ("af32_cos_abs", "cos(abs(x))", "AF32 FCOS with abs(x)"),
        ("af32_cos_neg", "cos(-x)", "AF32 FCOS with -x"),
    ]
    for pid, expr, desc in af32_cases:
        fname = f"compute/{pid}.comp"
        files[fname] = _af32_shader(expr)
        specs.append(
            ProvenanceProbeSpec(
                probe_id=pid,
                stage="compute",
                category="af32_trig",
                target_symbol="pco_volcanic_encode_af32",
                description=desc,
                comp_file=fname,
            )
        )

    # 4. BIT_LUT16 (0x38) differential coverage probes (confirming BIT_LUT32 0x06 is unused)
    bit_cases = [
        ("bit_3in_mux", "(x & y) | (z & ~x)", "3-input bitwise mux emits BIT_LUT16 (0x38)"),
        ("bit_and", "x & y", "Bitwise AND emits BIT_LUT16"),
        ("bit_or", "x | y", "Bitwise OR emits BIT_LUT16"),
        ("bit_xor", "x ^ y", "Bitwise XOR emits BIT_LUT16"),
        ("bit_bfi", "bitfieldInsert(x, y, int(z & 15u), 8)", "BitfieldInsert emits BIT_LUT16"),
        ("bit_ubfe", "bitfieldExtract(x, int(y & 15u), 8)", "Unsigned BFE emits BIT_LUT16"),
        ("bit_ibfe", "uint(bitfieldExtract(int(x), int(y & 15u), 8))", "Signed BFE emits BIT_LUT16"),
    ]
    for pid, expr, desc in bit_cases:
        fname = f"compute/{pid}.comp"
        files[fname] = _bit_shader(expr)
        specs.append(
            ProvenanceProbeSpec(
                probe_id=pid,
                stage="compute",
                category="bit_lut16",
                target_symbol="PCO_VOLCANIC_FAM_BIT_LUT16",
                description=desc,
                comp_file=fname,
            )
        )

    # 5. Compute PCK/UNPCK conversion probes
    conv_compute_cases = [
        ("conv_pck_u8888_scale", "    o[gid] = uvec4(packUnorm4x8(fb), 0u, 0u, 0u);", "U8888 scaled pack"),
        ("conv_unpck_u8888_scale", "    o[gid] = floatBitsToUint(unpackUnorm4x8(ua.x));", "U8888 scaled unpack"),
        ("conv_pck_s8888_scale", "    o[gid] = uvec4(packSnorm4x8(fb), 0u, 0u, 0u);", "S8888 scaled pack"),
        ("conv_unpck_s8888_scale", "    o[gid] = floatBitsToUint(unpackSnorm4x8(ua.x));", "S8888 scaled unpack"),
        ("conv_pck_u1616_scale", "    o[gid] = uvec4(packUnorm2x16(fb.xy), 0u, 0u, 0u);", "U1616 scaled pack"),
        ("conv_unpck_u1616_scale", "    o[gid] = uvec4(floatBitsToUint(unpackUnorm2x16(ua.x)), 0u, 0u);", "U1616 scaled unpack"),
        ("conv_pck_s1616_scale", "    o[gid] = uvec4(packSnorm2x16(fb.xy), 0u, 0u, 0u);", "S1616 scaled pack"),
        ("conv_unpck_s1616_scale", "    o[gid] = uvec4(floatBitsToUint(unpackSnorm2x16(ua.x)), 0u, 0u);", "S1616 scaled unpack"),
        ("conv_pck_f16f16", "    o[gid] = uvec4(packHalf2x16(fb.xy), 0u, 0u, 0u);", "F16F16 packHalf2x16"),
        ("conv_unpck_f16f16", "    o[gid] = uvec4(floatBitsToUint(unpackHalf2x16(ua.x)), 0u, 0u);", "F16F16 unpackHalf2x16"),
        ("conv_pck_u32_rtz", "    o[gid] = uvec4(uint(fb.x), uint(fb.y), uint(fb.z), uint(fb.w));", "U32 RTZ f2u"),
        ("conv_pck_s32_rtz", "    o[gid] = uvec4(uvec4(ivec4(fb)));", "S32 RTZ f2i"),
        ("conv_unpck_u32", "    o[gid] = floatBitsToUint(vec4(ua));", "U32 u2f unpack"),
        ("conv_unpck_s32", "    o[gid] = floatBitsToUint(vec4(ivec4(ua)));", "S32 i2f unpack"),
        ("conv_pck_u32_rn", "    o[gid] = uvec4(uint(roundEven(fb.x)), uint(roundEven(fb.y)), uint(roundEven(fb.z)), uint(roundEven(fb.w)));", "U32 RN roundEven"),
        ("conv_pck_s32_rn", "    o[gid] = uvec4(ivec4(roundEven(fb)));", "S32 RN roundEven"),
    ]
    for pid, body, desc in conv_compute_cases:
        fname = f"compute/{pid}.comp"
        files[fname] = _conv_compute_shader(body)
        specs.append(
            ProvenanceProbeSpec(
                probe_id=pid,
                stage="compute",
                category="vmap_pck_conv_fmt",
                target_symbol="vmap_pck_conv_fmt",
                description=desc,
                comp_file=fname,
            )
        )

    # RTZ execution-mode float->int & int->float unpack compute probes
    rtz_ext = "#extension GL_KHR_shader_subgroup_basic : enable\n"
    _ = rtz_ext
    files["compute/conv_unpck_u32_rtz_exec.comp"] = """#version 460
// SPDX-License-Identifier: Apache-2.0
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InA { uvec4 a[]; };
layout(set = 0, binding = 1) readonly buffer InB { vec4 b[]; };
layout(set = 0, binding = 2) writeonly buffer Out { uvec4 o[]; };
void main() {
    uint gid = gl_GlobalInvocationID.x;
    vec4 f = vec4(a[gid]) + b[gid] * 0.0;
    o[gid] = floatBitsToUint(f);
}
"""
    specs.append(
        ProvenanceProbeSpec(
            probe_id="conv_unpck_u32_rtz_exec",
            stage="compute",
            category="vmap_pck_conv_fmt",
            target_symbol="vmap_pck_conv_fmt",
            description="U32 unpack with float ops",
            comp_file="compute/conv_unpck_u32_rtz_exec.comp",
        )
    )

    # Storage-image imageStore probes exercising vmap_pck_conv_fmt paths
    img_store_cases = [
        ("conv_img_rgba8", "rgba8", "vec4", "imageStore(u_img, ivec2(gid, 0), fb);", "U8888 scaled imageStore"),
        ("conv_img_rgba8_snorm", "rgba8_snorm", "vec4", "imageStore(u_img, ivec2(gid, 0), fb);", "S8888 scaled imageStore"),
        ("conv_img_rgba16", "rgba16", "vec4", "imageStore(u_img, ivec2(gid, 0), fb);", "U1616 scaled imageStore"),
        ("conv_img_rgba16_snorm", "rgba16_snorm", "vec4", "imageStore(u_img, ivec2(gid, 0), fb);", "S1616 scaled imageStore"),
        ("conv_img_rgba16f", "rgba16f", "vec4", "imageStore(u_img, ivec2(gid, 0), fb);", "F16F16 imageStore"),
        ("conv_img_r11f_g11f_b10f", "r11f_g11f_b10f", "vec4", "imageStore(u_img, ivec2(gid, 0), fb);", "F111110 imageStore"),
        ("conv_img_rgb10_a2", "rgb10_a2", "vec4", "imageStore(u_img, ivec2(gid, 0), fb);", "U1010102 scaled imageStore"),
        ("conv_img_rgba8ui", "rgba8ui", "uvec4", "imageStore(u_img, ivec2(gid, 0), ua);", "U8888 unscaled uint imageStore"),
        ("conv_img_rgba16ui", "rgba16ui", "uvec4", "imageStore(u_img, ivec2(gid, 0), ua);", "U1616 unscaled uint imageStore"),
    ]
    for pid, fmt_qual, vtype, stmt, desc in img_store_cases:
        fname = f"compute/{pid}.comp"
        img_prefix = "uimage2D" if vtype == "uvec4" else "image2D"
        files[fname] = f"""#version 460
// SPDX-License-Identifier: Apache-2.0
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InA {{ uvec4 a[]; }};
layout(set = 0, binding = 1) readonly buffer InB {{ vec4 b[]; }};
layout(set = 0, binding = 2, {fmt_qual}) writeonly uniform {img_prefix} u_img;
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    uvec4 ua = a[gid];
    vec4 fb = b[gid];
    {stmt}
}}
"""
        specs.append(
            ProvenanceProbeSpec(
                probe_id=pid,
                stage="compute",
                category="vmap_pck_conv_fmt",
                target_symbol="vmap_pck_conv_fmt",
                description=desc,
                comp_file=fname,
                uses_storage_image=True,
                image_glsl_fmt=fmt_qual,
            )
        )

    # 6. Graphics shared vertex/fragment shaders
    files["graphics/vs_attr_vec4.vert"] = VS_VTX_ATTR_VEC4
    files["graphics/vs_attr_uvec4.vert"] = VS_VTX_ATTR_UVEC4
    files["graphics/vs_attr_ivec4.vert"] = VS_VTX_ATTR_IVEC4
    files["graphics/vs_quad_uv.vert"] = VS_QUAD_UV
    files["graphics/fs_out_vec4.frag"] = FS_OUT_VEC4
    files["graphics/fs_out_uvec4.frag"] = FS_OUT_UVEC4
    files["graphics/fs_out_ivec4.frag"] = FS_OUT_IVEC4
    files["graphics/fs_texelfetch_const.frag"] = FS_TEXEL_FETCH_CONST
    files["graphics/fs_texelfetch_dyn.frag"] = FS_TEXEL_FETCH_DYN

    vtx_gfx_cases = [
        ("gfx_vtx_r8g8b8a8_unorm", "VK_FORMAT_R8G8B8A8_UNORM", "VK_FORMAT_R8G8B8A8_UNORM", "vec4"),
        ("gfx_vtx_r8g8b8a8_snorm", "VK_FORMAT_R8G8B8A8_SNORM", "VK_FORMAT_R8G8B8A8_SNORM", "vec4"),
        ("gfx_vtx_r8g8b8a8_uscaled", "VK_FORMAT_R8G8B8A8_USCALED", "VK_FORMAT_R16G16B16A16_SFLOAT", "vec4"),
        ("gfx_vtx_r8g8b8a8_sscaled", "VK_FORMAT_R8G8B8A8_SSCALED", "VK_FORMAT_R16G16B16A16_SFLOAT", "vec4"),
        ("gfx_vtx_r8g8b8a8_uint", "VK_FORMAT_R8G8B8A8_UINT", "VK_FORMAT_R8G8B8A8_UINT", "uvec4"),
        ("gfx_vtx_r8g8b8a8_sint", "VK_FORMAT_R8G8B8A8_SINT", "VK_FORMAT_R8G8B8A8_SINT", "ivec4"),
        ("gfx_vtx_r16g16_unorm", "VK_FORMAT_R16G16_UNORM", "VK_FORMAT_R16G16_UNORM", "vec4"),
        ("gfx_vtx_r16g16_snorm", "VK_FORMAT_R16G16_SNORM", "VK_FORMAT_R16G16_SNORM", "vec4"),
        ("gfx_vtx_r16g16_uscaled", "VK_FORMAT_R16G16_USCALED", "VK_FORMAT_R16G16_SFLOAT", "vec4"),
        ("gfx_vtx_r16g16_sscaled", "VK_FORMAT_R16G16_SSCALED", "VK_FORMAT_R16G16_SFLOAT", "vec4"),
        ("gfx_vtx_r16g16_sfloat", "VK_FORMAT_R16G16_SFLOAT", "VK_FORMAT_R16G16_SFLOAT", "vec4"),
        ("gfx_vtx_r16g16_uint", "VK_FORMAT_R16G16_UINT", "VK_FORMAT_R16G16_UINT", "uvec4"),
        ("gfx_vtx_r16g16_sint", "VK_FORMAT_R16G16_SINT", "VK_FORMAT_R16G16_SINT", "ivec4"),
        ("gfx_vtx_a2b10g10r10_unorm", "VK_FORMAT_A2B10G10R10_UNORM_PACK32", "VK_FORMAT_A2B10G10R10_UNORM_PACK32", "vec4"),
        ("gfx_vtx_a2b10g10r10_snorm", "VK_FORMAT_A2B10G10R10_SNORM_PACK32", "VK_FORMAT_R16G16B16A16_SFLOAT", "vec4"),
        ("gfx_vtx_a2b10g10r10_uscaled", "VK_FORMAT_A2B10G10R10_USCALED_PACK32", "VK_FORMAT_R16G16B16A16_SFLOAT", "vec4"),
        ("gfx_vtx_a2b10g10r10_sscaled", "VK_FORMAT_A2B10G10R10_SSCALED_PACK32", "VK_FORMAT_R16G16B16A16_SFLOAT", "vec4"),
        ("gfx_vtx_b10g11r11_ufloat", "VK_FORMAT_B10G11R11_UFLOAT_PACK32", "VK_FORMAT_B10G11R11_UFLOAT_PACK32", "vec4"),
    ]
    for pid, vfmt, cfmt, kind in vtx_gfx_cases:
        if kind == "vec4":
            vf, ff = "graphics/vs_attr_vec4.vert", "graphics/fs_out_vec4.frag"
        elif kind == "uvec4":
            vf, ff = "graphics/vs_attr_uvec4.vert", "graphics/fs_out_uvec4.frag"
        else:
            vf, ff = "graphics/vs_attr_ivec4.vert", "graphics/fs_out_ivec4.frag"
        specs.append(
            ProvenanceProbeSpec(
                probe_id=pid,
                stage="graphics",
                category="vmap_pck_conv_fmt",
                target_symbol="vmap_pck_conv_fmt",
                description=f"Vertex {vfmt} -> RT {cfmt}",
                vert_file=vf,
                frag_file=ff,
                vtx_vk_format=vfmt,
                color_vk_format=cfmt,
            )
        )

    # 7. SMP int-coords REPLACE LOD probes (BRN74247)
    specs.append(
        ProvenanceProbeSpec(
            probe_id="smp_texelfetch_const_lod",
            stage="graphics",
            category="smp_int_lod",
            target_symbol="vemit_smp_brn74247",
            description="Integer texelFetch with constant REPLACE LOD",
            vert_file="graphics/vs_quad_uv.vert",
            frag_file="graphics/fs_texelfetch_const.frag",
            color_vk_format="VK_FORMAT_R8G8B8A8_UNORM",
            uses_sampler=True,
        )
    )
    specs.append(
        ProvenanceProbeSpec(
            probe_id="smp_texelfetch_dyn_lod",
            stage="graphics",
            category="smp_int_lod",
            target_symbol="vemit_smp_brn74247",
            description="Integer texelFetch with dynamic REPLACE LOD",
            vert_file="graphics/vs_quad_uv.vert",
            frag_file="graphics/fs_texelfetch_dyn.frag",
            color_vk_format="VK_FORMAT_R8G8B8A8_UNORM",
            uses_sampler=True,
        )
    )

    # 8. One point per pixel in the 64x64 AF32 readback. Keep both the input
    # and result as flat uints across stages (no interpolation or conversion).
    for name, expr in (("rsq", "inversesqrt(x)"), ("sqrt", "sqrt(x)"), ("log2", "log2(x)"), ("pass", "x")):
        files[f"graphics/af32_{name}.vert"] = f"""#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in vec2 p;
layout(location = 0) flat out uvec2 bits;
invariant gl_Position;
invariant bits;
void main() {{
    vec2 pixel = vec2(gl_VertexIndex & 63, gl_VertexIndex >> 6);
    gl_Position = vec4((pixel + 0.5) / 32.0 - 1.0, 0.0, 1.0);
    gl_PointSize = 1.0;
    float x = p.x;
    bits = floatBitsToUint(vec2(x, {expr}));
}}
"""
    for name, expr in (("pass", "bits.y"), ("sqrt", "floatBitsToUint(sqrt(uintBitsToFloat(bits.x)))")):
        files[f"graphics/af32_{name}.frag"] = f"""#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) flat in uvec2 bits;
layout(location = 0) out uvec2 result;
void main() {{
    result = uvec2(bits.x, {expr});
}}
"""
    for vs, fs in (("rsq", "pass"), ("sqrt", "pass"), ("log2", "pass"), ("pass", "sqrt")):
        pid = f"af32_vs_{vs}" if fs == "pass" else "af32_fs_sqrt"
        specs.append(ProvenanceProbeSpec(
            probe_id=pid, stage="graphics", category="af32_sqrt",
            target_symbol="pco_volcanic_encode_af32", description=f"FP32 VS {vs}, FS {fs}",
            vert_file=f"graphics/af32_{vs}.vert", frag_file=f"graphics/af32_{fs}.frag",
            vtx_vk_format="VK_FORMAT_R32G32_SFLOAT", color_vk_format="VK_FORMAT_R32G32_UINT",
        ))

    return specs, files


def generate_corpus(out_dir: Path, spv_dir: Optional[Path] = None) -> Path:
    """Write GLSL sources + provenance_corpus.json to out_dir, and optionally compile SPIR-V."""
    specs, files = build_provenance_specs()
    out_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")

    manifest = {
        "schema": "freepvr-provenance-corpus-v1",
        "probe_count": len(specs),
        "categories": sorted({s.category for s in specs}),
        "probes": [asdict(s) for s in specs],
    }
    manifest_path = out_dir / "provenance_corpus.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    if spv_dir is not None:
        glslang = shutil.which("glslangValidator")
        if not glslang:
            raise RuntimeError("glslangValidator not found in PATH")
        spv_dir.mkdir(parents=True, exist_ok=True)
        compiled: set[str] = set()
        for spec in specs:
            for rel in (spec.comp_file, spec.vert_file, spec.frag_file):
                if rel is None or rel in compiled:
                    continue
                src = out_dir / rel
                dst = spv_dir / f"{rel}.spv"
                dst.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [glslang, "-V", "--target-env", "vulkan1.3", "-o", str(dst), str(src)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                compiled.add(rel)

    return manifest_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "probes" / "provenance",
        help="Destination directory for GLSL sources and provenance_corpus.json",
    )
    parser.add_argument(
        "--compile-spv",
        type=Path,
        default=None,
        help="Optional output directory for compiled SPIR-V binaries (ephemeral, never committed)",
    )
    args = parser.parse_args(argv)
    manifest_path = generate_corpus(args.out_dir, args.compile_spv)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:16]
    print(f"[gen_provenance_probes] wrote {data['probe_count']} probes to {manifest_path} (sha256:{sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
