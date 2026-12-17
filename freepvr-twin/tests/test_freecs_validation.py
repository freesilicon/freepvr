# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Adversarial semantic validation and fail-closed regression tests for FreeCS."""

from __future__ import annotations

import copy
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Iterable

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from freepvr_twin.fixtures import build_valid_freecs_bundle  # noqa: E402
from freepvr_twin.freecs import (  # noqa: E402
    MMUV4_AXCACHE_UNCACHED,
    REQUIRED_BUNDLE_SECTIONS,
    encode_mmuv4_pce,
    encode_mmuv4_pde,
    encode_mmuv4_pte,
    validate_bundle,
    validate_cdm_stream,
    validate_dce_stream,
    validate_ppp_state,
)
from freepvr_twin.reward import validate_verdict_schema  # noqa: E402


class TestFreeCSFailClosedValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.base = build_valid_freecs_bundle()

    def _assert_fails_cleanly(
        self,
        payload: Any,
        *,
        expected_code: str | None = None,
        workload: str = "adv-neg",
        required_sections: Iterable[str] | None = REQUIRED_BUNDLE_SECTIONS,
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"workload": workload}
        if required_sections is not REQUIRED_BUNDLE_SECTIONS:
            kwargs["required_sections"] = tuple(required_sections) if required_sections is not None else None
        verdict = validate_bundle(payload, **kwargs)
        self.assertIs(verdict["pass"], False, verdict)
        self.assertGreaterEqual(verdict["reward"], -1.0, verdict)
        self.assertLessEqual(verdict["reward"], -0.1, verdict)
        self.assertLess(verdict["eval_ms"], 5.0, verdict)
        self.assertEqual(validate_verdict_schema(verdict), [], verdict)
        if expected_code is not None:
            codes = [d["code"] for d in verdict["diagnostics"]]
            self.assertIn(expected_code, codes, f"expected {expected_code}, got {codes}")
        return verdict

    def test_valid_bundle_and_zero_fault_status_pass(self) -> None:
        v = validate_bundle(self.base, workload="valid-bundle")
        self.assertIs(v["pass"], True, v)
        self.assertGreater(v["reward"], 0.0)
        self.assertLess(v["eval_ms"], 5.0)
        self.assertEqual(validate_verdict_schema(v), [])

        with_zero_fault = copy.deepcopy(self.base)
        with_zero_fault["mmuv4"]["fault_status1"] = 0
        with_zero_fault["mmuv4"]["fault_status2"] = 0
        v2 = validate_bundle(with_zero_fault, workload="valid-zero-fault")
        self.assertIs(v2["pass"], True, v2)
        self.assertGreater(v2["reward"], 0.0)
        self.assertLess(v2["eval_ms"], 5.0)
        self.assertEqual(validate_verdict_schema(v2), [])
        self.assertFalse(v2["checks"]["mmuv4_decoded_fault"]["valid"])
        self.assertFalse(v2["checks"]["mmuv4_decoded_fault"]["fbm_fault"])

    def test_non_dict_and_empty_top_level_payloads_fail_closed(self) -> None:
        for bad in (None, [], [1, 2, 3], "bad", 42, True):
            with self.subTest(bad=bad):
                self._assert_fails_cleanly(bad, expected_code="FREECS_INVALID_PAYLOAD")

        self._assert_fails_cleanly({}, expected_code="FREECS_MISSING_REQUIRED_SECTION")
        self._assert_fails_cleanly({}, expected_code="FREECS_EMPTY_PAYLOAD", required_sections=())

    def test_deleting_any_required_section_fails_closed(self) -> None:
        self.assertEqual(len(REQUIRED_BUNDLE_SECTIONS), 10)
        for sec in REQUIRED_BUNDLE_SECTIONS:
            with self.subTest(section=sec):
                b = copy.deepcopy(self.base)
                del b[sec]
                v = self._assert_fails_cleanly(b, expected_code="FREECS_MISSING_REQUIRED_SECTION", workload=f"del-{sec}")
                self.assertIs(v["checks"][f"{sec}_present"], False)

    def test_emptying_or_corrupting_any_section_fails_closed(self) -> None:
        for sec in REQUIRED_BUNDLE_SECTIONS:
            for empty_val in ({}, [], None, 123, True, "bad"):
                with self.subTest(section=sec, empty_val=empty_val):
                    b = copy.deepcopy(self.base)
                    b[sec] = empty_val
                    self._assert_fails_cleanly(b, workload=f"corrupt-{sec}-{type(empty_val).__name__}")

    def test_fw_abi_required_fields_and_type_guards(self) -> None:
        fw_keys = (
            "cccb_hdr_size",
            "cccb_ctl_size",
            "cccb_stream",
            "config_flags",
            "hwperf_ctl_dma_addr",
            "soft_reset",
            "irq_os0_event_clear_offset",
            "cmd_cdm",
        )
        for key in fw_keys:
            for mode in ("delete", "none"):
                with self.subTest(key=key, mode=mode):
                    b = copy.deepcopy(self.base)
                    if mode == "delete":
                        del b["fw_abi"][key]
                    else:
                        b["fw_abi"][key] = None
                    self._assert_fails_cleanly(b, expected_code="FWABI_MISSING_FIELD")

        # Bool / negative / wrong-type guards
        for field, bad_val in (
            ("cccb_hdr_size", True),
            ("cccb_hdr_size", -16),
            ("cccb_ctl_size", False),
            ("cccb_ctl_size", "32"),
            ("config_flags", True),
            ("config_flags", -1),
            ("soft_reset", True),
            ("soft_reset", -1),
            ("irq_os0_event_clear_offset", True),
            ("irq_os0_event_clear_offset", "0x0be0"),
        ):
            with self.subTest(field=field, bad_val=bad_val):
                b = copy.deepcopy(self.base)
                b["fw_abi"][field] = bad_val
                self._assert_fails_cleanly(b)

        # cccb_stream invalid hex / type / negative elements
        for bad_stream in ("zzzz", 12345, [1, -1], [True, 16, 1, 2]):
            with self.subTest(bad_stream=bad_stream):
                b = copy.deepcopy(self.base)
                b["fw_abi"]["cccb_stream"] = bad_stream
                self._assert_fails_cleanly(b, expected_code="FWABI_CCCB_INVALID")

        # hwperf_ctl_dma_addr invalid forms
        for bad_dma, exp_code in (
            (0, "FWABI_HWPERF_DMA_INVALID"),
            (12345, "FWABI_HWPERF_DMA_INVALID"),
            ({}, "FWABI_HWPERF_DMA_INVALID"),
            ({"dev_addr": 0x8000010000}, "FWABI_HWPERF_DMA_INVALID"),
            ({"fw_addr": 0xC0010000}, "FWABI_HWPERF_DMA_INVALID"),
            ({"dev_addr": True, "fw_addr": 0xC0010000}, "FWABI_HWPERF_DMA_INVALID"),
            ({"dev_addr": -1, "fw_addr": 0xC0010000}, "FWABI_HWPERF_DMA_INVALID"),
            ({"dev_addr": 0, "fw_addr": 0xC0010000}, "FWABI_HWPERF_DMA_ZERO"),
            ({"dev_addr": 0x8000010000, "fw_addr": 0}, "FWABI_HWPERF_DMA_ZERO"),
        ):
            with self.subTest(bad_dma=bad_dma):
                b = copy.deepcopy(self.base)
                b["fw_abi"]["hwperf_ctl_dma_addr"] = bad_dma
                self._assert_fails_cleanly(b, expected_code=exp_code)

        # cmd_cdm invalid/missing inner fields
        for bad_cmd in (None, {}, [], "bad"):
            b = copy.deepcopy(self.base)
            b["fw_abi"]["cmd_cdm"] = bad_cmd
            if bad_cmd is not None:
                self._assert_fails_cleanly(b, expected_code="FWABI_CMDCDM_INVALID")
            else:
                self._assert_fails_cleanly(b, expected_code="FWABI_MISSING_FIELD")

        for k in ("size_bytes", "cdm_ctrl_stream_base", "cdm_context_state_base_addr"):
            b = copy.deepcopy(self.base)
            del b["fw_abi"]["cmd_cdm"][k]
            self._assert_fails_cleanly(b, expected_code="FWABI_CMDCDM_MISSING_FIELD")

        b_no_stack = copy.deepcopy(self.base)
        del b_no_stack["fw_abi"]["cmd_cdm"]["cdm_stack_state_base"]
        self._assert_fails_cleanly(b_no_stack, expected_code="CMDCDM_STACK_STATE_BASE_ZERO")

    def test_cdm_defensive_type_checks(self) -> None:
        b_missing = copy.deepcopy(self.base)
        del b_missing["cdm"]["words"]
        self._assert_fails_cleanly(b_missing, expected_code="CDM_MISSING_WORDS")

        for bad_words in (None,):
            b = copy.deepcopy(self.base)
            b["cdm"]["words"] = bad_words
            self._assert_fails_cleanly(b, expected_code="CDM_MISSING_WORDS")

        for bad_stream in ("not-bytes", 99, [True], [-1], [1 << 32]):
            b = copy.deepcopy(self.base)
            b["cdm"]["words"] = bad_stream
            self._assert_fails_cleanly(b, expected_code="CDM_INVALID_STREAM")

        diags = []
        checks: Dict[str, Any] = {}
        validate_cdm_stream("bad", diags, checks)
        self.assertFalse(checks["cdm_ok"])
        self.assertEqual(diags[0].code, "CDM_INVALID_STREAM")

    def test_dce_descriptors_and_cross_reference_checks(self) -> None:
        # Missing qwords
        b_no_qw = copy.deepcopy(self.base)
        del b_no_qw["dce"]["qwords"]
        self._assert_fails_cleanly(b_no_qw, expected_code="DCE_MISSING_QWORDS")

        # Missing / empty handle_entries
        b_no_he = copy.deepcopy(self.base)
        del b_no_he["dce"]["handle_entries"]
        self._assert_fails_cleanly(b_no_he, expected_code="DCE_MISSING_HANDLE_ENTRIES")

        b_empty_he = copy.deepcopy(self.base)
        b_empty_he["dce"]["handle_entries"] = []
        self._assert_fails_cleanly(b_empty_he, expected_code="DCE_HANDLE_EMPTY")

        # Missing / empty draw_arg_descs when draws exist
        b_no_descs = copy.deepcopy(self.base)
        del b_no_descs["dce"]["draw_arg_descs"]
        self._assert_fails_cleanly(b_no_descs, expected_code="DCE_MISSING_DRAW_ARG_DESCS")

        b_empty_descs = copy.deepcopy(self.base)
        b_empty_descs["dce"]["draw_arg_descs"] = []
        self._assert_fails_cleanly(b_empty_descs, expected_code="DCE_DRAW_ARG_DESCS_EMPTY")

        # Unresolved draw arg_desc_addr (points to unmapped VA)
        b_unres = copy.deepcopy(self.base)
        b_unres["dce"]["qwords"][8] = (2 << 55) | (0x8000400080 >> 3)
        self._assert_fails_cleanly(b_unres, expected_code="DCE_DRAW_ARG_DESC_UNRESOLVED")

        # Mode mismatch: draw says arg_desc_count=2 (indexed), descriptor at 0x8000400000 is non-indexed
        b_mismatch = copy.deepcopy(self.base)
        b_mismatch["dce"]["qwords"][8] = (2 << 55) | (0x8000400000 >> 3)
        self._assert_fails_cleanly(b_mismatch, expected_code="DCE_DRAW_ARG_DESC_MODE_MISMATCH")

        # Bad draw_arg_descs entries
        for mutator, exp_code in (
            (lambda d: d.__setitem__(1, "bad"), "DCE_ARG_DESC_INVALID"),
            (lambda d: d[1].__setitem__("addr", 0), "DCE_ARG_DESC_ZERO_ADDR"),
            (lambda d: d[1].__setitem__("addr", 0x8000400014), "DCE_ARG_DESC_UNALIGNED"),
            (lambda d: d[1].pop("size_bytes"), "DCE_DRAW_DATA_SIZE"),
            (lambda d: d[1].__setitem__("size_bytes", 16), "DCE_DRAW_DATA_SIZE"),
            (lambda d: d[1].pop("arg_desc_qwords"), "DCE_ARG_DESC_MISSING_WORDS"),
            (lambda d: d[1].__setitem__("arg_desc_qwords", []), "DCE_ARG_DESC_MISSING_WORDS"),
            (lambda d: d[1].pop("index_type"), "DCE_INDEX_TYPE_INVALID"),
            (lambda d: d[1].__setitem__("index_type", 5), "DCE_INDEX_TYPE_INVALID"),
        ):
            with self.subTest(exp_code=exp_code):
                b = copy.deepcopy(self.base)
                mutator(b["dce"]["draw_arg_descs"])
                self._assert_fails_cleanly(b, expected_code=exp_code)

        # Missing DCE terminate packet
        b_noterm = copy.deepcopy(self.base)
        b_noterm["dce"]["qwords"] = b_noterm["dce"]["qwords"][:-1]
        self._assert_fails_cleanly(b_noterm, expected_code="DCE_MISSING_TERMINATE")

        # Direct call on raw stream works with require_descriptors=False
        diags = []
        checks: Dict[str, Any] = {}
        validate_dce_stream(self.base["dce"]["qwords"], diags, checks)
        self.assertTrue(checks["dce_ok"])

    def test_ppp_descriptors_zero_pds_data_and_pstbl_oob(self) -> None:
        b_no_words = copy.deepcopy(self.base)
        del b_no_words["ppp"]["words"]
        self._assert_fails_cleanly(b_no_words, expected_code="PPP_MISSING_WORDS")

        b_zero_pds = copy.deepcopy(self.base)
        b_zero_pds["ppp"]["words"][4] = 0
        self._assert_fails_cleanly(b_zero_pds, expected_code="PPP_PDS_DATA_ZERO")

        b_no_tbl = copy.deepcopy(self.base)
        del b_no_tbl["ppp"]["pixel_shader_table"]
        self._assert_fails_cleanly(b_no_tbl, expected_code="PPP_MISSING_PIXEL_SHADER_TABLE")

        b_bad_tbl = copy.deepcopy(self.base)
        b_bad_tbl["ppp"]["pixel_shader_table"] = "bad"
        self._assert_fails_cleanly(b_bad_tbl, expected_code="PPP_PSTBL_INVALID")

        b_zero_base = copy.deepcopy(self.base)
        b_zero_base["ppp"]["pixel_shader_table"]["base_addr"] = 0
        self._assert_fails_cleanly(b_zero_base, expected_code="PPP_PSTBL_ZERO_BASE")

        b_empty_ent = copy.deepcopy(self.base)
        b_empty_ent["ppp"]["pixel_shader_table"]["entries"] = []
        self._assert_fails_cleanly(b_empty_ent, expected_code="PPP_PSTBL_EMPTY")

        b_oob = copy.deepcopy(self.base)
        b_oob["ppp"]["words"][5] = (1 << 29) | (0 << 27) | 1  # index 1 >= len(entries)=1
        self._assert_fails_cleanly(b_oob, expected_code="PPP_PSTBL_INDEX_OOB")

        diags = []
        checks: Dict[str, Any] = {}
        validate_ppp_state("bad", diags, checks)
        self.assertFalse(checks["ppp_ok"])
        self.assertEqual(diags[0].code, "PPP_INVALID_STATE")

    def test_pbe_isp_zls_pds_texstate_required_inner_descriptors(self) -> None:
        # Removing pbe.reg_words must NOT bypass validation
        b_no_rw = copy.deepcopy(self.base)
        del b_no_rw["pbe"]["reg_words"]
        self._assert_fails_cleanly(b_no_rw, expected_code="PBE_REG_WORDS_LEN")

        b_empty_rw = copy.deepcopy(self.base)
        b_empty_rw["pbe"]["reg_words"] = []
        self._assert_fails_cleanly(b_empty_rw, expected_code="PBE_REG_WORDS_LEN")

        # PBE zero VA with emptytile=False must not be bypassed by expected_va=None
        b_pbe_zero_va = copy.deepcopy(self.base)
        b_pbe_zero_va["pbe"]["state_words"] = [0, (1 << 29) | (2 << 23) | (1 << 22), 1 << 2]
        b_pbe_zero_va["pbe"]["expected_va"] = None
        self._assert_fails_cleanly(b_pbe_zero_va, expected_code="PBE_ZERO_VA")

        # ISP required fields
        for k in ("isp_xtp_pipe_enable", "isp_aa", "te_aa", "ppp_screen"):
            b = copy.deepcopy(self.base)
            del b["isp"][k]
            self._assert_fails_cleanly(b, expected_code="ISP_MISSING_FIELD")

        # ZLS required words
        b_empty_zls = copy.deepcopy(self.base)
        del b_empty_zls["zls_v2"]["zls_words"]
        self._assert_fails_cleanly(b_empty_zls, expected_code="ZLS_INVALID_SECTION")

        for bad_zw in ([], None, [1, 2]):
            b_bad_zls = copy.deepcopy(self.base)
            b_bad_zls["zls_v2"]["zls_words"] = bad_zw
            self._assert_fails_cleanly(b_bad_zls, expected_code="ZLS_WORDS_LEN")

        # PDS required fields, empty dout_insts, zero exe_addr
        for k in ("doutu_src0", "doutd_src0", "doutd_src1", "dout_insts"):
            b = copy.deepcopy(self.base)
            del b["pds"][k]
            self._assert_fails_cleanly(b, expected_code="PDS_MISSING_FIELD")

        b_empty_dout = copy.deepcopy(self.base)
        b_empty_dout["pds"]["dout_insts"] = []
        self._assert_fails_cleanly(b_empty_dout, expected_code="PDS_DOUT_INSTS_EMPTY")

        b_zero_exe = copy.deepcopy(self.base)
        b_zero_exe["pds"]["doutu_src0"] &= ~0x3FFFFFFF
        del b_zero_exe["pds"]["expected_exe_addr"]
        self._assert_fails_cleanly(b_zero_exe, expected_code="PDS_DOUTU_ZERO_EXE_ADDR")

        # TEXSTATE required sampler_word1
        b_no_samp = copy.deepcopy(self.base)
        del b_no_samp["texstate"]["sampler_word1"]
        self._assert_fails_cleanly(b_no_samp, expected_code="TEXSTATE_MISSING_SAMPLER_WORD1")

    def test_mmuv4_required_fields_active_faults_and_zero_pas(self) -> None:
        for k in ("gpu_dma_coherent", "pt_sync_flushed", "pc_base_pa", "walk_va", "pce", "pde", "pte"):
            b = copy.deepcopy(self.base)
            del b["mmuv4"][k]
            self._assert_fails_cleanly(b, expected_code="MMUV4_MISSING_FIELD")

        # Active hardware MMU faults (Retest #6, #7, #8, and FBM fault bit)
        fault_cases = (
            ("retest6", 0x9515008000068009, 0x80B0),
            ("retest7", 0x9B15000000000189, 0x8400),
            ("retest8", 0x9515000000000009, 0x8000),
            ("fbm", 0x0, 1 << 21),
        )
        for label, s1, s2 in fault_cases:
            with self.subTest(label=label):
                b = copy.deepcopy(self.base)
                b["mmuv4"]["fault_status1"] = s1
                b["mmuv4"]["fault_status2"] = s2
                v = self._assert_fails_cleanly(b, expected_code="MMUV4_FAULT_STATUS_ACTIVE")
                diag = next(d for d in v["diagnostics"] if d["code"] == "MMUV4_FAULT_STATUS_ACTIVE")
                self.assertIn("level=", diag["message"])
                self.assertIn("req=", diag["message"])
                self.assertIn("va=", diag["message"])
                self.assertIn("pc_ctx=", diag["message"])
                self.assertIn("fbm_fault=", diag["message"])

        # Invalid fault_status types
        for bad_fs in (None, -1, True, "0x1"):
            b = copy.deepcopy(self.base)
            b["mmuv4"]["fault_status1"] = bad_fs
            self._assert_fails_cleanly(b, expected_code="MMUV4_FAULT_STATUS_INVALID")

        # Zero base PAs decoded from pce/pde/pte even without expected_*_pa
        b_pce0 = copy.deepcopy(self.base)
        del b_pce0["mmuv4"]["expected_pd_pa"]
        b_pce0["mmuv4"]["pce"] = encode_mmuv4_pce(0)
        self._assert_fails_cleanly(b_pce0, expected_code="MMUV4_PCE_ZERO_PD_PA")

        b_pde0 = copy.deepcopy(self.base)
        del b_pde0["mmuv4"]["expected_pt_pa"]
        b_pde0["mmuv4"]["pde"] = encode_mmuv4_pde(0)
        self._assert_fails_cleanly(b_pde0, expected_code="MMUV4_PDE_ZERO_PT_PA")

        b_pte0 = copy.deepcopy(self.base)
        del b_pte0["mmuv4"]["expected_page_pa"]
        b_pte0["mmuv4"]["pte"] = encode_mmuv4_pte(0, axcache=MMUV4_AXCACHE_UNCACHED)
        self._assert_fails_cleanly(b_pte0, expected_code="MMUV4_PTE_ZERO_PAGE_PA")

        # Negative / over-width values
        for field, bad_val in (
            ("pc_base_pa", -4096),
            ("pc_base_pa", 1 << 40),
            ("walk_va", -1),
            ("walk_va", 1 << 40),
            ("pce", -1),
            ("pce", 1 << 32),
            ("pde", -1),
            ("pde", 1 << 64),
            ("pte", -1),
            ("pte", 1 << 64),
        ):
            with self.subTest(field=field, bad_val=bad_val):
                b = copy.deepcopy(self.base)
                b["mmuv4"][field] = bad_val
                self._assert_fails_cleanly(b)

    def test_cli_kind_cdm_single_stream_works(self) -> None:
        words = self.base["cdm"]["words"]
        raw = struct.pack(f"<{len(words)}I", *words)
        cli = Path(_PKG_ROOT) / "freecs-validate"
        with tempfile.NamedTemporaryFile(suffix=".bin") as tmp:
            tmp.write(raw)
            tmp.flush()
            proc = subprocess.run(
                [sys.executable, str(cli), "--kind", "cdm", "--input", tmp.name],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn('"pass": true', proc.stdout)


if __name__ == "__main__":
    unittest.main()
