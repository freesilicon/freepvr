#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""
Offline unit tests for FreePVR (`FreeUSC` + `FreeCS` + paired-twin probe corpus).

Runs cleanly on any laptop without a connected phone or proprietary vendor binaries:
  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "freepvr-twin"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "freeusc"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "freecs"))

from freepvr_twin.freeusc_isa import decode_stream  # noqa: E402
import freecs_packet_validator as freecs  # noqa: E402
import gen_graphics_probes as ggp  # noqa: E402
import gen_spirv_probes as gsp  # noqa: E402
import rgx_sh_parser as rgx  # noqa: E402
import verify_blackbox_probes as vbb  # noqa: E402
import volcanic_bitdiff as vbd  # noqa: E402


class TestFreeUscTools(unittest.TestCase):
    def test_volcanic_bitdiff_self_test(self) -> None:
        self.assertEqual(vbd.run_self_test(), 0)

    def test_documented_dxt48_hex_vectors_frame_cleanly(self) -> None:
        # Representative clean-room hex vectors from spec/freeusc/VOLCANIC-USC-OPCODES.md Section 5
        vectors = [
            ("FOP", [0x0600D641, 0x0000080C, 0x80000408]),
            ("FOP", [0x0414A76B, 0x80408808]),
            ("INT", [0x091023F0, 0x81854008]),
            ("BIT_NO_P0_LUT", [0x00069278, 0xA5B608A0]),
            ("MOV", [0x408381CA, 0x80531200]),
            ("DMA", [0x0005834E, 0x5808021E, 0x01000380, 0x83000004]),
            ("SMP", [0x3380303E, 0x02400020, 0x820D0100]),
            ("ITR", [0xA000804C]),
            ("PSB_WR", [0x80006E6A]),
            ("PSB_RD", [0x802000AC]),
            ("CTRL_LONG", [0x8000031C]),  # CTRL.END
        ]
        stream = [w for _, words in vectors for w in words]
        raw = struct.pack(f"<{len(stream)}I", *stream)
        framed = vbd.frame_volcanic_instructions(raw)

        self.assertTrue(framed["valid"], framed)
        self.assertTrue(framed["ends_with_ctrl_end"])
        self.assertEqual(framed["instruction_count"], len(vectors))
        for expected, decoded in zip(vectors, framed["instructions"]):
            self.assertEqual(decoded["family"], expected[0])
            self.assertEqual(decoded["word_count"], len(expected[1]))

    def test_rgx_sh_parser_self_test(self) -> None:
        self.assertEqual(rgx.run_self_test(), 0)

    def test_rgx_sh_parser_roundtrip_and_framing(self) -> None:
        pri = struct.pack("<3I", 0x0414A76B, 0x80408808, 0x8000031C)
        sec = struct.pack("<2I", 0x8000029C, 0x8000031C)
        blob = rgx.build_synthetic_rgx_sh([pri], [sec])

        with tempfile.TemporaryDirectory(prefix="freepvr_test_") as td:
            sh_path = Path(td) / "rgx.sh.71.2.2448.1212"
            sh_path.write_bytes(blob)
            info, entries, data = rgx.parse_rgx_sh(sh_path)
            self.assertEqual(info.unaccounted_usc_bytes, 0)
            self.assertEqual(info.total_usc_chunks, 2)
            out_dir = Path(td) / "extracted"
            manifest_path = rgx.extract_chunks(info, entries, data, out_dir)
            analysis = vbd.analyze_rgx_sh_chunks(manifest_path)
            self.assertEqual(analysis["framing_errors"], 0)
            self.assertEqual(analysis["ctrl_end_ok"], 2)


NEW_SUBGROUP_PROBES = {
    "30_subgroup_shuffle_alt_128": ("GL_KHR_shader_subgroup_shuffle", "subgroupShuffle"),
    "31_subgroup_shuffle_xor_128": ("GL_KHR_shader_subgroup_shuffle", "subgroupShuffleXor"),
    "32_subgroup_ballot_alt_128": ("GL_KHR_shader_subgroup_ballot", "subgroupBallot"),
    "33_subgroup_add_alt_128": ("GL_KHR_shader_subgroup_arithmetic", "subgroupAdd"),
}


class TestProbeCorpus(unittest.TestCase):
    def test_probe_corpus_56_glsl_sources_and_manifest_parity(self) -> None:
        spirv_dir = REPO_ROOT / "probes" / "spirv"
        manifest = json.loads((spirv_dir / "corpus_manifest.json").read_text())

        self.assertEqual(manifest["probe_count"], 56)
        self.assertEqual(len(manifest["probes"]), 56)
        self.assertEqual(len(gsp.PROBES), 56)
        self.assertEqual(manifest["workgroup_size"], [128, 1, 1])

        # Ensure zero compiled .spv binary blobs exist in probes/spirv/
        self.assertEqual(list(spirv_dir.glob("*.spv")), [])

        manifest_names = [item["name"] for item in manifest["probes"]]
        spec_names = [p.name for p in gsp.PROBES]
        self.assertEqual(manifest_names, spec_names)

        for spec in gsp.PROBES:
            comp = spirv_dir / f"{spec.name}.comp"
            self.assertTrue(comp.exists(), f"Missing {comp}")
            self.assertEqual(comp.read_text(), spec.glsl, f"Mismatch in {comp.name}")

    def test_subgroup_shuffle_ballot_probes_128(self) -> None:
        spirv_dir = REPO_ROOT / "probes" / "spirv"
        manifest = json.loads((spirv_dir / "corpus_manifest.json").read_text())
        by_name = {item["name"]: item for item in manifest["probes"]}
        spec_by_name = {p.name: p for p in gsp.PROBES}

        for name, (ext, fn) in NEW_SUBGROUP_PROBES.items():
            with self.subTest(probe=name):
                self.assertIn(name, by_name)
                self.assertIn(name, spec_by_name)
                item = by_name[name]
                self.assertEqual(item["group"], "subgroup")
                self.assertTrue(item["requires_subgroup"])
                self.assertIn(item["twin_base"], by_name)
                self.assertEqual(item["comp_file"], f"{name}.comp")
                self.assertEqual(item["spirv_val_target_env"], "vulkan1.2")
                self.assertEqual(item["spirv_val_status"], "PASS")

                src = (spirv_dir / f"{name}.comp").read_text()
                self.assertIn("layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;", src)
                self.assertIn(f"#extension {ext} : require", src)
                self.assertIn(f"{fn}(", src)
                self.assertIn("layout(std430, set = 0, binding = 0) buffer ProbeBuf", src)
                self.assertIn("uint out_v[256];", src)
                self.assertEqual(src, spec_by_name[name].glsl)

    def test_subgroup_probes_compile_and_expected_opcodes(self) -> None:
        if shutil.which("glslangValidator") is None or shutil.which("spirv-val") is None:
            self.skipTest("glslangValidator/spirv-val not installed")
        spirv_dir = REPO_ROOT / "probes" / "spirv"
        expected = {
            "30_subgroup_shuffle_alt_128": "OpGroupNonUniformShuffle",
            "31_subgroup_shuffle_xor_128": "OpGroupNonUniformShuffleXor",
            "32_subgroup_ballot_alt_128": "OpGroupNonUniformBallot",
            "33_subgroup_add_alt_128": "OpGroupNonUniformIAdd",
        }
        with tempfile.TemporaryDirectory(prefix="freepvr_subgroup_") as td:
            out = Path(td)
            for name, opcode in expected.items():
                with self.subTest(probe=name):
                    spv = out / f"{name}.spv"
                    subprocess.run(
                        ["glslangValidator", "-V", "--target-env", "vulkan1.2", "-o", str(spv), str(spirv_dir / f"{name}.comp")],
                        check=True, capture_output=True, text=True,
                    )
                    subprocess.run(
                        ["spirv-val", "--target-env", "vulkan1.2", str(spv)],
                        check=True, capture_output=True, text=True,
                    )
                    if shutil.which("spirv-dis") is not None:
                        dis = subprocess.run(["spirv-dis", str(spv)], capture_output=True, text=True, check=True).stdout
                        self.assertIn(opcode, dis)


class TestFreeCsValidator(unittest.TestCase):
    def test_freecs_self_test(self) -> None:
        self.assertEqual(freecs.run_self_test(), 0)

    def test_ppp_single_viewport_proof_vector(self) -> None:
        self.assertEqual(freecs.ppp_state_header_dword_count(0x00FF_0D87), 23)
        self.assertEqual(freecs.ppp_state_header_dword_count(0x0200_0000), 3)

    def test_pbe_and_texstate_silicon_fixes(self) -> None:
        va = 0x0000_0ABC_DEF0_1235
        packed = freecs.pack_pbe_state_va(va)
        self.assertEqual(packed["state_word0"], 0xDEF0_1235)
        self.assertEqual(freecs.unpack_pbe_state_va(packed["state_word0"], packed["state_word1_addr_bits"]), va)
        self.assertEqual(freecs.decode_texstate_sample_count(3 << 6), 8)


class TestBlackBoxGraphicsAndVerifier(unittest.TestCase):
    def test_graphics_corpus_and_state_twins_manifest_parity(self) -> None:
        gfx_dir = REPO_ROOT / "probes" / "graphics"
        manifest = json.loads((gfx_dir / "graphics_corpus_manifest.json").read_text())

        self.assertEqual(manifest["shader_pair_count"], 14)
        self.assertEqual(len(manifest["shader_pairs"]), 14)
        self.assertEqual(len(ggp.GRAPHICS_PROBES), 14)
        self.assertEqual(manifest["state_twin_count"], 12)
        self.assertEqual(len(manifest["state_twins"]), 12)
        self.assertEqual(len(ggp.STATE_TWINS), 12)
        self.assertEqual(list(gfx_dir.glob("*.spv")), [])

        self.assertEqual([item["name"] for item in manifest["shader_pairs"]], [p.name for p in ggp.GRAPHICS_PROBES])
        self.assertEqual([item["name"] for item in manifest["state_twins"]], [s.name for s in ggp.STATE_TWINS])

        for spec in ggp.GRAPHICS_PROBES:
            vert = gfx_dir / f"{spec.name}.vert"
            frag = gfx_dir / f"{spec.name}.frag"
            self.assertEqual(vert.read_text(), spec.vert_glsl)
            self.assertEqual(frag.read_text(), spec.frag_glsl)

    def test_verify_blackbox_probes_self_test(self) -> None:
        self.assertEqual(vbb.run_self_test(), 0)

    def test_freeusc_isa_decodes_blackbox_graphics_and_ap_vectors(self) -> None:
        # Clean-room observed instruction vectors from VK_KHR_pipeline_binary probes on CXTP-48-1536:
        # EMI uvsw.write + ITR linear + SMP + PSB_WR + PSB_RD + AP + DOT8 + CTRL.END
        words = [
            0x8144443A,                          # EMI op=14
            0x2011188C, 0xA1000090,              # ITR mode=0 cnt=4
            0xB388303E,                          # SMP dmn=1 lodm=3
            0x8012686A,                          # PSB_WR pout=0 mode=1
            0x8020226C,                          # PSB_RD pout=0 d=r4
            0x00AC2668, 0x8000008C,              # AP op=0 (28_subgroup_add_128)
            0x028E0258, 0xCC008060,              # DOT8 sm=0 (52_dot8_u8_pack)
            0x8000031C,                          # CTRL.END
        ]
        insts, errs = decode_stream(words)
        self.assertEqual(errs, [])
        self.assertEqual([i.family for i in insts], ["EMI", "ITR", "SMP", "PSB_WR", "PSB_RD", "AP", "DOT8", "CTRL"])
        self.assertIn("AP op=0", insts[5].format_asm())
        self.assertIn("DOT8 sm=0", insts[6].format_asm())

    def test_vk_blackbox_verify_c_selftest(self) -> None:
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            self.skipTest("C compiler not installed")
        with tempfile.TemporaryDirectory(prefix="freepvr_bb_c_") as td:
            exe = Path(td) / "bb_selftest"
            subprocess.run(
                [
                    cc,
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DFREEPVR_BLACKBOX_SELFTEST",
                    "-o",
                    str(exe),
                    str(REPO_ROOT / "probes" / "vk_blackbox_verify.c"),
                    "-lm",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            self.assertIn("PASS", res.stdout)

    def test_graphics_and_new_compute_spirv_validate(self) -> None:
        if shutil.which("glslangValidator") is None or shutil.which("spirv-val") is None:
            self.skipTest("glslangValidator/spirv-val not installed")
        with tempfile.TemporaryDirectory(prefix="freepvr_new_spv_") as td:
            out = Path(td)
            spirv_dir = REPO_ROOT / "probes" / "spirv"
            for name in ("34_af32_rcp", "42_mov_pck_unpck_unorm8", "50_dma_membarrier", "51_sr_wgid_xyz", "52_dot8_u8_pack"):
                spv = out / f"{name}.spv"
                subprocess.run(
                    ["glslangValidator", "-V", "--target-env", "vulkan1.2", "-o", str(spv), str(spirv_dir / f"{name}.comp")],
                    check=True, capture_output=True, text=True,
                )
                subprocess.run(["spirv-val", "--target-env", "vulkan1.2", str(spv)], check=True, capture_output=True, text=True)
            gfx_dir = REPO_ROOT / "probes" / "graphics"
            for name in ("g00_min_vs_fs", "g05_fs_tex_sample2d", "g11_fs_subpass_psb_rd", "g13_vs_vtx_attrib"):
                for ext in ("vert", "frag"):
                    spv = out / f"{name}.{ext}.spv"
                    subprocess.run(
                        ["glslangValidator", "-V", "--target-env", "vulkan1.2", "-o", str(spv), str(gfx_dir / f"{name}.{ext}")],
                        check=True, capture_output=True, text=True,
                    )
                    subprocess.run(["spirv-val", "--target-env", "vulkan1.2", str(spv)], check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
