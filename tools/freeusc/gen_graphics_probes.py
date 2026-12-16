#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""
Clean-Room GLSL 4.60 Graphics Shader & Fixed-Function State Probe Corpus Generator.

Generates paired-twin vertex/fragment GLSL 4.60 shaders covering Volcanic graphics
USC families (`EMI` UVSW/ATST/DEPTHF, `ITR` linear/flat/noperspective, `FOP.FDSX/FDSY`,
`SMP` normal/replace/bias LOD, `PSB_WR` MRT, `PSB_RD` subpassLoad, `SR_PIX_X/Y`,
`SR_FACE_ORIENT`) and fixed-function state twins (`s00`..`s11`) for `vk_blackbox_verify`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class GraphicsProbeSpec:
    name: str
    group: str
    twin_base: Optional[str]
    delta_desc: str
    vert_glsl: str
    frag_glsl: str
    uses_vertex_input: bool = False
    uses_sampler: bool = False
    uses_subpass_input: bool = False
    color_attachment_count: int = 1


@dataclass(frozen=True)
class StateTwinSpec:
    name: str
    twin_base: Optional[str]
    delta_desc: str
    shader_pair: str
    topology: str = "triangle_list"
    cull_mode: str = "none"
    front_face: str = "ccw"
    depth_test: bool = False
    depth_write: bool = False
    depth_compare: str = "less"
    depth_bias: bool = False
    stencil_test: bool = False
    blend_enable: bool = False
    samples: int = 1
    color_format: str = "r8g8b8a8_unorm"


VS_FULLSCREEN_BASE = """#version 460
// SPDX-License-Identifier: Apache-2.0
void main() {
    const vec2 POS[3] = vec2[3](
        vec2(-0.9, -0.9),
        vec2( 0.9, -0.9),
        vec2( 0.0,  0.9)
    );
    gl_Position = vec4(POS[gl_VertexIndex % 3], 0.5, 1.0);
}
"""


def _make_vs_varying(interp_qual: str = "") -> str:
    q = f"{interp_qual} " if interp_qual else ""
    return (
        "#version 460\n"
        "// SPDX-License-Identifier: Apache-2.0\n"
        f"layout(location = 0) {q}out vec4 v_color;\n"
        f"layout(location = 1) {q}out vec2 v_uv;\n"
        "void main() {\n"
        "    const vec2 POS[4] = vec2[4](\n"
        "        vec2(-0.85, -0.85),\n"
        "        vec2( 0.85, -0.85),\n"
        "        vec2(-0.85,  0.85),\n"
        "        vec2( 0.85,  0.85)\n"
        "    );\n"
        "    const vec4 COL[4] = vec4[4](\n"
        "        vec4(0.90, 0.20, 0.15, 1.0),\n"
        "        vec4(0.15, 0.85, 0.25, 1.0),\n"
        "        vec4(0.20, 0.30, 0.90, 1.0),\n"
        "        vec4(0.85, 0.80, 0.20, 1.0)\n"
        "    );\n"
        "    const vec2 UV[4] = vec2[4](\n"
        "        vec2(0.0, 0.0),\n"
        "        vec2(1.0, 0.0),\n"
        "        vec2(0.0, 1.0),\n"
        "        vec2(1.0, 1.0)\n"
        "    );\n"
        "    uint i = uint(gl_VertexIndex) & 3u;\n"
        "    gl_Position = vec4(POS[i], 0.4 + 0.1 * float(i & 1u), 1.0);\n"
        "    v_color = COL[i];\n"
        "    v_uv = UV[i];\n"
        "}\n"
    )


VS_VARYING_LINEAR = _make_vs_varying("")
VS_VARYING_FLAT = _make_vs_varying("flat")
VS_VARYING_NPC = _make_vs_varying("noperspective")

VS_VERTEX_ATTRIB = """#version 460
// SPDX-License-Identifier: Apache-2.0
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec4 in_col;
layout(location = 0) out vec4 v_color;
layout(location = 1) out vec2 v_uv;
void main() {
    gl_Position = vec4(in_pos, 0.5, 1.0);
    v_color = in_col + vec4(float(gl_VertexIndex & 3), float(gl_InstanceIndex & 3), 0.0, 0.0) * 0.05;
    v_uv = in_pos * 0.5 + 0.5;
}
"""


def _make_fs_varying(body: str, interp_qual: str = "", extra_decl: str = "", out_decl: str = "layout(location = 0) out vec4 out_color;\n") -> str:
    q = f"{interp_qual} " if interp_qual else ""
    return (
        "#version 460\n"
        "// SPDX-License-Identifier: Apache-2.0\n"
        f"layout(location = 0) {q}in vec4 v_color;\n"
        f"layout(location = 1) {q}in vec2 v_uv;\n"
        + extra_decl
        + out_decl
        + "void main() {\n"
        + body
        + "}\n"
    )


GRAPHICS_PROBES: List[GraphicsProbeSpec] = [
    GraphicsProbeSpec(
        name="g00_min_vs_fs",
        group="baseline",
        twin_base=None,
        delta_desc="Minimal VS position write (EMI UVSW) + constant color FS (PSB_WR)",
        vert_glsl=VS_FULLSCREEN_BASE,
        frag_glsl=(
            "#version 460\n"
            "// SPDX-License-Identifier: Apache-2.0\n"
            "layout(location = 0) out vec4 out_color;\n"
            "void main() {\n"
            "    out_color = vec4(0.25, 0.50, 0.75, 1.0);\n"
            "}\n"
        ),
    ),
    GraphicsProbeSpec(
        name="g01_varying_linear",
        group="varyings",
        twin_base="g00_min_vs_fs",
        delta_desc="Perspective-correct linear varying interpolation (ITR FITRP + TA_OUTPUT_SEL)",
        vert_glsl=VS_VARYING_LINEAR,
        frag_glsl=_make_fs_varying("    out_color = v_color;\n"),
    ),
    GraphicsProbeSpec(
        name="g02_varying_flat",
        group="varyings",
        twin_base="g01_varying_linear",
        delta_desc="Flat-shaded varying interpolation (1-mode twin isolating ITR/TA_STATE_VARYING0.f32_flat)",
        vert_glsl=VS_VARYING_FLAT,
        frag_glsl=_make_fs_varying("    out_color = v_color;\n", interp_qual="flat"),
    ),
    GraphicsProbeSpec(
        name="g03_varying_noperspective",
        group="varyings",
        twin_base="g01_varying_linear",
        delta_desc="Noperspective linear varying (1-mode twin isolating ITR/TA_STATE_VARYING0.f32_npc)",
        vert_glsl=VS_VARYING_NPC,
        frag_glsl=_make_fs_varying("    out_color = v_color;\n", interp_qual="noperspective"),
    ),
    GraphicsProbeSpec(
        name="g04_fs_derivatives",
        group="derivatives",
        twin_base="g01_varying_linear",
        delta_desc="Fragment screen-space derivatives dFdx/dFdy (isolates FOP.FDSX_FINE / FDSY_FINE)",
        vert_glsl=VS_VARYING_LINEAR,
        frag_glsl=_make_fs_varying("    out_color = abs(dFdx(v_color)) + abs(dFdy(v_color)) + vec4(0.0, 0.0, 0.0, 1.0);\n"),
    ),
    GraphicsProbeSpec(
        name="g05_fs_tex_sample2d",
        group="sampling",
        twin_base="g01_varying_linear",
        delta_desc="2D texture sample normal LOD (isolates ISA_SMP NORMAL + TEXSTATE)",
        vert_glsl=VS_VARYING_LINEAR,
        frag_glsl=_make_fs_varying(
            "    out_color = texture(u_tex, v_uv);\n",
            extra_decl="layout(set = 0, binding = 0) uniform sampler2D u_tex;\n",
        ),
        uses_sampler=True,
    ),
    GraphicsProbeSpec(
        name="g06_fs_tex_sample2d_lod",
        group="sampling",
        twin_base="g05_fs_tex_sample2d",
        delta_desc="2D texture sample explicit LOD 1.0 (1-op twin isolating ISA_SMP REPLACE LOD)",
        vert_glsl=VS_VARYING_LINEAR,
        frag_glsl=_make_fs_varying(
            "    out_color = textureLod(u_tex, v_uv, 1.0);\n",
            extra_decl="layout(set = 0, binding = 0) uniform sampler2D u_tex;\n",
        ),
        uses_sampler=True,
    ),
    GraphicsProbeSpec(
        name="g07_fs_tex_sample2d_bias",
        group="sampling",
        twin_base="g05_fs_tex_sample2d",
        delta_desc="2D texture sample LOD bias +0.5 (1-op twin isolating ISA_SMP BIAS LOD)",
        vert_glsl=VS_VARYING_LINEAR,
        frag_glsl=_make_fs_varying(
            "    out_color = texture(u_tex, v_uv, 0.5);\n",
            extra_decl="layout(set = 0, binding = 0) uniform sampler2D u_tex;\n",
        ),
        uses_sampler=True,
    ),
    GraphicsProbeSpec(
        name="g08_fs_discard_atst",
        group="isp_feedback",
        twin_base="g01_varying_linear",
        delta_desc="Conditional fragment discard (isolates EMI ISP_FEEDBACK_ATST)",
        vert_glsl=VS_VARYING_LINEAR,
        frag_glsl=_make_fs_varying("    if (v_color.r < 0.25) discard;\n    out_color = v_color;\n"),
    ),
    GraphicsProbeSpec(
        name="g09_fs_fragdepth",
        group="isp_feedback",
        twin_base="g01_varying_linear",
        delta_desc="Explicit gl_FragDepth write (isolates EMI ISP_FEEDBACK_DEPTH)",
        vert_glsl=VS_VARYING_LINEAR,
        frag_glsl=_make_fs_varying("    gl_FragDepth = clamp(v_color.r, 0.0, 1.0);\n    out_color = v_color;\n"),
    ),
    GraphicsProbeSpec(
        name="g10_fs_builtins",
        group="fs_builtins",
        twin_base="g01_varying_linear",
        delta_desc="Fragment built-ins gl_FragCoord.xy + gl_FrontFacing (isolates SR_PIX_X/Y + SR_FACE_ORIENT)",
        vert_glsl=VS_VARYING_LINEAR,
        frag_glsl=_make_fs_varying(
            "    out_color = vec4(gl_FragCoord.x / 64.0, gl_FragCoord.y / 64.0, gl_FrontFacing ? 1.0 : 0.0, 1.0);\n"
        ),
    ),
    GraphicsProbeSpec(
        name="g11_fs_subpass_psb_rd",
        group="pixel_io",
        twin_base="g01_varying_linear",
        delta_desc="Subpass input attachment load + color output (isolates PSB_RD + PSB_WR)",
        vert_glsl=VS_VARYING_LINEAR,
        frag_glsl=_make_fs_varying(
            "    out_color = subpassLoad(u_subpass) + v_color * 0.25;\n",
            extra_decl="layout(input_attachment_index = 0, set = 0, binding = 1) uniform subpassInput u_subpass;\n",
        ),
        uses_subpass_input=True,
    ),
    GraphicsProbeSpec(
        name="g12_fs_mrt_2rt",
        group="pixel_io",
        twin_base="g01_varying_linear",
        delta_desc="Dual color output MRT pout0 + pout1 (isolates multi-target PSB_WR)",
        vert_glsl=VS_VARYING_LINEAR,
        frag_glsl=_make_fs_varying(
            "    out_color0 = v_color;\n    out_color1 = vec4(1.0 - v_color.rgb, 1.0);\n",
            out_decl="layout(location = 0) out vec4 out_color0;\nlayout(location = 1) out vec4 out_color1;\n",
        ),
        color_attachment_count=2,
    ),
    GraphicsProbeSpec(
        name="g13_vs_vtx_attrib",
        group="vertex_input",
        twin_base="g01_varying_linear",
        delta_desc="Vertex buffer attributes + gl_VertexIndex + gl_InstanceIndex (isolates VI bank + DCE input_size_m1)",
        vert_glsl=VS_VERTEX_ATTRIB,
        frag_glsl=_make_fs_varying("    out_color = v_color;\n"),
        uses_vertex_input=True,
    ),
]


STATE_TWINS: List[StateTwinSpec] = [
    StateTwinSpec(
        name="s00_base_tri_nocull",
        twin_base=None,
        delta_desc="Baseline graphics pipeline state: TRIANGLE_LIST, CULL_NONE, CCW, RGBA8",
        shader_pair="g01_varying_linear",
    ),
    StateTwinSpec(
        name="s01_cull_back",
        twin_base="s00_base_tri_nocull",
        delta_desc="1-state twin: CULL_MODE_BACK_BIT (PPP_CTRL.cullmode)",
        shader_pair="g01_varying_linear",
        cull_mode="back",
    ),
    StateTwinSpec(
        name="s02_cull_front_cw",
        twin_base="s00_base_tri_nocull",
        delta_desc="1-state twin: CULL_MODE_FRONT_BIT + FRONT_FACE_CLOCKWISE (PPP_CTRL.cullmode + winding)",
        shader_pair="g01_varying_linear",
        cull_mode="front",
        front_face="cw",
    ),
    StateTwinSpec(
        name="s03_topo_strip",
        twin_base="s00_base_tri_nocull",
        delta_desc="1-state twin: PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP (DCE_DRAW0.primitive_topology)",
        shader_pair="g01_varying_linear",
        topology="triangle_strip",
    ),
    StateTwinSpec(
        name="s04_topo_line",
        twin_base="s00_base_tri_nocull",
        delta_desc="1-state twin: PRIMITIVE_TOPOLOGY_LINE_LIST (DCE_DRAW0.primitive_topology)",
        shader_pair="g01_varying_linear",
        topology="line_list",
    ),
    StateTwinSpec(
        name="s05_depth_less_write",
        twin_base="s00_base_tri_nocull",
        delta_desc="1-state twin: depthTestEnable=1, depthWriteEnable=1, LESS (ISPA.dcmpmode/dwritedisable)",
        shader_pair="g01_varying_linear",
        depth_test=True,
        depth_write=True,
        depth_compare="less",
    ),
    StateTwinSpec(
        name="s06_depth_greater_nowrite",
        twin_base="s05_depth_less_write",
        delta_desc="1-state twin: depthWriteEnable=0, GREATER (ISPA.dcmpmode/dwritedisable)",
        shader_pair="g01_varying_linear",
        depth_test=True,
        depth_write=False,
        depth_compare="greater",
    ),
    StateTwinSpec(
        name="s07_depth_bias",
        twin_base="s05_depth_less_write",
        delta_desc="1-state twin: depthBiasEnable=1 (ISPCTL.dbenable + DCE_DEPTH_BIAS0/1)",
        shader_pair="g01_varying_linear",
        depth_test=True,
        depth_write=True,
        depth_bias=True,
    ),
    StateTwinSpec(
        name="s08_stencil_two_sided",
        twin_base="s05_depth_less_write",
        delta_desc="1-state twin: stencilTestEnable=1 front/back distinct ops (ISPCTL.two_sided + ISPB)",
        shader_pair="g01_varying_linear",
        depth_test=True,
        depth_write=True,
        stencil_test=True,
    ),
    StateTwinSpec(
        name="s09_blend_alpha",
        twin_base="s00_base_tri_nocull",
        delta_desc="1-state twin: SRC_ALPHA/ONE_MINUS_SRC_ALPHA color blend (PSB_WR blend / PBE)",
        shader_pair="g01_varying_linear",
        blend_enable=True,
    ),
    StateTwinSpec(
        name="s10_msaa_4x",
        twin_base="s00_base_tri_nocull",
        delta_desc="1-state twin: VK_SAMPLE_COUNT_4_BIT (ISP_AA / TE_AA / DCE_SAMPLE_MASK)",
        shader_pair="g01_varying_linear",
        samples=4,
    ),
    StateTwinSpec(
        name="s11_fmt_rgba16f",
        twin_base="s00_base_tri_nocull",
        delta_desc="1-state twin: R16G16B16A16_SFLOAT color attachment (PBE packmode / PSB_WR fmt)",
        shader_pair="g01_varying_linear",
        color_format="r16g16b16a16_sfloat",
    ),
]


def run_cmd(cmd: List[str]) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(
            f"Command failed ({p.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    return p.stdout


def _compile_graphics_corpus(out_dir: Path, target_env: str, *, keep_disasm: bool) -> Dict[str, object]:
    probe_items = []
    for spec in GRAPHICS_PROBES:
        vert_path = out_dir / f"{spec.name}.vert"
        frag_path = out_dir / f"{spec.name}.frag"
        vert_spv = out_dir / f"{spec.name}.vert.spv"
        frag_spv = out_dir / f"{spec.name}.frag.spv"

        vert_path.write_text(spec.vert_glsl, encoding="utf-8")
        frag_path.write_text(spec.frag_glsl, encoding="utf-8")

        for src, spv in ((vert_path, vert_spv), (frag_path, frag_spv)):
            run_cmd(["glslangValidator", "-V", "--target-env", target_env, "-o", str(spv), str(src)])
            run_cmd(["spirv-val", "--target-env", target_env, str(spv)])
            if keep_disasm:
                dis = run_cmd(["spirv-dis", str(spv)])
                spv.with_suffix(".spvasm").write_text(dis, encoding="utf-8")

        v_bytes = vert_spv.read_bytes()
        f_bytes = frag_spv.read_bytes()
        probe_items.append(
            {
                "name": spec.name,
                "group": spec.group,
                "twin_base": spec.twin_base,
                "delta_desc": spec.delta_desc,
                "uses_vertex_input": spec.uses_vertex_input,
                "uses_sampler": spec.uses_sampler,
                "uses_subpass_input": spec.uses_subpass_input,
                "color_attachment_count": spec.color_attachment_count,
                "vert_file": vert_path.name,
                "frag_file": frag_path.name,
                "vert_spv_file": vert_spv.name,
                "frag_spv_file": frag_spv.name,
                "vert_spv_size_bytes": len(v_bytes),
                "frag_spv_size_bytes": len(f_bytes),
                "vert_spv_sha256": hashlib.sha256(v_bytes).hexdigest(),
                "frag_spv_sha256": hashlib.sha256(f_bytes).hexdigest(),
                "spirv_val_target_env": target_env,
                "spirv_val_status": "PASS",
            }
        )

    state_items = [
        {
            "name": s.name,
            "twin_base": s.twin_base,
            "delta_desc": s.delta_desc,
            "shader_pair": s.shader_pair,
            "topology": s.topology,
            "cull_mode": s.cull_mode,
            "front_face": s.front_face,
            "depth_test": s.depth_test,
            "depth_write": s.depth_write,
            "depth_compare": s.depth_compare,
            "depth_bias": s.depth_bias,
            "stencil_test": s.stencil_test,
            "blend_enable": s.blend_enable,
            "samples": s.samples,
            "color_format": s.color_format,
        }
        for s in STATE_TWINS
    ]

    return {
        "schema_version": 1,
        "target_env": target_env,
        "shader_pair_count": len(probe_items),
        "state_twin_count": len(state_items),
        "shader_pairs": probe_items,
        "state_twins": state_items,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate & validate paired-twin graphics SPIR-V probe corpus.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for .vert/.frag/.spv and manifest")
    ap.add_argument("--target-env", default="vulkan1.2", help="Target Vulkan env for glslangValidator & spirv-val")
    ap.add_argument("--keep-disasm", action="store_true", help="Emit .spvasm disassembly via spirv-dis")
    ap.add_argument("--emit-glsl-only", action="store_true", help="Write .vert/.frag sources without compiling")
    ap.add_argument(
        "--write-repo-sources",
        action="store_true",
        help="Compile to a temp dir for spirv-val/SHA256, then write clean sources + manifest (zero .spv) in probes/graphics/",
    )
    ap.add_argument("--self-test", action="store_true", help="Verify graphics shader & state-twin specs and repo parity offline")
    args = ap.parse_args()

    repo_gfx_dir = Path(__file__).resolve().parents[2] / "probes" / "graphics"

    if args.self_test:
        parity_dir = args.out_dir if args.out_dir is not None else (repo_gfx_dir if repo_gfx_dir.is_dir() else None)
        names = [p.name for p in GRAPHICS_PROBES]
        assert len(names) == 14, f"Expected 14 graphics shader pairs, got {len(names)}"
        assert len(set(names)) == len(names), "Duplicate graphics probe names"
        name_set = set(names)
        for p in GRAPHICS_PROBES:
            if p.twin_base is not None:
                assert p.twin_base in name_set, f"Missing twin_base {p.twin_base} for {p.name}"
            for src in (p.vert_glsl, p.frag_glsl):
                assert src.startswith("#version 460\n// SPDX-License-Identifier: Apache-2.0\n"), p.name
            if parity_dir is not None:
                vf = parity_dir / f"{p.name}.vert"
                ff = parity_dir / f"{p.name}.frag"
                assert vf.exists() and ff.exists(), f"Missing {vf} or {ff}"
                assert vf.read_text(encoding="utf-8") == p.vert_glsl, f"GLSL drift in {vf}"
                assert ff.read_text(encoding="utf-8") == p.frag_glsl, f"GLSL drift in {ff}"
        snames = [s.name for s in STATE_TWINS]
        assert len(snames) == 12, f"Expected 12 state twins, got {len(snames)}"
        assert len(set(snames)) == len(snames), "Duplicate state twin names"
        s_set = set(snames)
        for s in STATE_TWINS:
            assert s.shader_pair in name_set, f"Missing shader_pair {s.shader_pair}"
            if s.twin_base is not None:
                assert s.twin_base in s_set, f"Missing twin_base {s.twin_base}"
        mode = "repo parity OK" if parity_dir is not None else "embedded corpus OK"
        print(f"[self-test] PASS: {len(GRAPHICS_PROBES)} graphics shader pairs + {len(STATE_TWINS)} state twins verified ({mode})")
        return 0

    if args.write_repo_sources:
        repo_gfx_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="freepvr_gfx_") as td:
            manifest = _compile_graphics_corpus(Path(td), args.target_env, keep_disasm=False)
            for spec in GRAPHICS_PROBES:
                (repo_gfx_dir / f"{spec.name}.vert").write_text(spec.vert_glsl, encoding="utf-8")
                (repo_gfx_dir / f"{spec.name}.frag").write_text(spec.frag_glsl, encoding="utf-8")
            (repo_gfx_dir / "graphics_corpus_manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
        print(
            f"[ok] Updated {len(GRAPHICS_PROBES)} shader pairs + {len(STATE_TWINS)} state twins in {repo_gfx_dir}"
        )
        return 0

    out_dir: Path = args.out_dir if args.out_dir is not None else repo_gfx_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.emit_glsl_only:
        for spec in GRAPHICS_PROBES:
            (out_dir / f"{spec.name}.vert").write_text(spec.vert_glsl, encoding="utf-8")
            (out_dir / f"{spec.name}.frag").write_text(spec.frag_glsl, encoding="utf-8")
        print(f"[ok] Wrote {len(GRAPHICS_PROBES)} GLSL graphics pairs in {out_dir}")
        return 0

    manifest = _compile_graphics_corpus(out_dir, args.target_env, keep_disasm=args.keep_disasm)
    (out_dir / "graphics_corpus_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ok] Generated and validated {manifest['shader_pair_count']} graphics pairs in {out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
