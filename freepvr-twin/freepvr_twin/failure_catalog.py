# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""
Clean-room failure-class catalog and synthetic regression suite (`D2`).

Captures failure modes from Volcanic graphics/compute bring-up (`#58` through `#66`)
using only clean-room behavioral contracts, architectural registers, and synthetic
known-bad vs. fixed fixtures evaluated against the cheapest trustworthy oracle.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .arch_profile import audit_graphics_slot_rotation
from .fixtures import build_valid_freecs_bundle
from .freecs import validate_bundle
from .freeusc_isa import (
    Bank,
    CC,
    CondOp,
    CtrlOp,
    DmaOp,
    FopOp,
    IntOp,
    PSB_WR_MODE_DIRECT,
    PSB_WR_MODE_EMITPIX_FINAL,
    PSB_WR_MODE_EMITPIX_INTERMEDIATE,
    REG_P0,
    REG_SC0,
    Reg,
    SMP_SB_NONE,
    encode_ctrl,
    encode_cond,
    encode_dma,
    encode_fop,
    encode_int,
    encode_psb_wr,
    encode_smp,
    validate_usc_3d_stream,
)
from .freeusc_sim import VolcanicUSCState, simulate_words
from .reward import Diagnostic, make_verdict


@dataclass(frozen=True)
class FailureClassSpec:
    """Metadata and synthetic bad/good runner for a clean-room failure class."""

    id: str
    mesa_pr: int
    title: str
    hw_ddk_scope: str
    expected_behavior: str
    bad_signature: str
    fixed_signature: str
    cheapest_oracle: str
    evaluate_pair: Callable[[], Tuple[Dict[str, Any], Dict[str, Any]]]


def _verdict(
    *,
    domain: str,
    workload: str,
    passed: bool,
    code: Optional[str],
    message: str,
    checks: Dict[str, Any],
    field: Optional[str] = None,
) -> Dict[str, Any]:
    diags = [] if passed else [Diagnostic(code=code or "CATALOG_CHECK_FAILED", severity="error", message=message, field=field)]
    return make_verdict(
        domain=domain,
        target="volcanic-dxt-48-1536",
        workload=workload,
        passed=passed,
        eval_ms=0.05,
        checks=checks,
        diagnostics=diags,
        fault_reason=None if passed else f"{code}: {message}",
        fault_severity=0.0 if passed else 0.7,
    )


def validate_winsys_import_policy(case: Dict[str, Any]) -> Dict[str, Any]:
    """#58 contract: imported DMA-BUF / AHB scanout BOs require DDK25+ GPU_UNCACHED."""
    ddk = int(case.get("ddk_version", 25))
    flag = str(case.get("gpu_cache_flag", ""))
    scanout_external = bool(case.get("external_scanout", True))
    expected_flag = "GPU_UNCACHED" if ddk >= 25 else "GPU_CACHE_INCOHERENT"
    if scanout_external and ddk >= 25 and flag == "GPU_CACHE_COHERENT":
        return _verdict(
            domain="freecs",
            workload="fc-058-bad",
            passed=False,
            code="WINSYS_IMPORT_COHERENT_SCANOUT_HAZARD",
            message="Imported external/scanout DMA-BUF hardcoded GPU_CACHE_COHERENT on DDK25+ (must use GPU_UNCACHED)",
            checks={"ddk_version": ddk, "gpu_cache_flag": flag, "expected_flag": expected_flag},
            field="gpu_cache_flag",
        )
    if flag != expected_flag:
        return _verdict(
            domain="freecs",
            workload="fc-058-mismatch",
            passed=False,
            code="WINSYS_IMPORT_CACHE_FLAG_MISMATCH",
            message=f"gpu_cache_flag={flag!r} != expected {expected_flag!r} for ddk_version={ddk}",
            checks={"ddk_version": ddk, "gpu_cache_flag": flag, "expected_flag": expected_flag},
            field="gpu_cache_flag",
        )
    return _verdict(
        domain="freecs",
        workload="fc-058-fixed",
        passed=True,
        code=None,
        message="ok",
        checks={"ddk_version": ddk, "gpu_cache_flag": flag, "expected_flag": expected_flag},
    )


def validate_vulkan_memtype_contract(case: Dict[str, Any]) -> Dict[str, Any]:
    """#59 contract: expose DEVICE_LOCAL-only memoryTypes[0] + bounce views + UINT32_MAX allocs."""
    mem_types = list(case.get("memory_types", []))
    max_allocs = int(case.get("max_memory_allocation_count", 0))
    map_device_local_ok = bool(case.get("vk_map_device_local_succeeded", True))
    bounce_views = bool(case.get("gpu_bounce_views_for_internal", False))

    checks = {
        "memory_type_count": len(mem_types),
        "max_memory_allocation_count": max_allocs,
        "gpu_bounce_views_for_internal": bounce_views,
    }
    if not mem_types or mem_types[0].get("host_visible", True):
        return _verdict(
            domain="freecs",
            workload="fc-059-bad-memtype0",
            passed=False,
            code="VK_MEMTYPE0_NOT_DEVICE_LOCAL_ONLY",
            message="memoryTypes[0] must be DEVICE_LOCAL-only (!cpu_accessible)",
            checks=checks,
            field="memory_types[0]",
        )
    if map_device_local_ok:
        return _verdict(
            domain="freecs",
            workload="fc-059-bad-map",
            passed=False,
            code="VK_MAP_DEVICE_LOCAL_MUST_FAIL",
            message="vkMapMemory on DEVICE_LOCAL-only allocation must fail closed with VK_ERROR_MEMORY_MAP_FAILED",
            checks=checks,
            field="vk_map_device_local_succeeded",
        )
    if max_allocs != 0xFFFFFFFF:
        return _verdict(
            domain="freecs",
            workload="fc-059-bad-allocs",
            passed=False,
            code="VK_MAX_ALLOC_COUNT_TOO_SMALL",
            message=f"maxMemoryAllocationCount={max_allocs} != 0xffffffff",
            checks=checks,
            field="max_memory_allocation_count",
        )
    if not bounce_views:
        return _verdict(
            domain="freecs",
            workload="fc-059-bad-bounce",
            passed=False,
            code="VK_MISSING_GPU_BOUNCE_VIEWS",
            message="Internal allocations (FBCDC headers/queries/transfers) require GPU bounce views when DEVICE_LOCAL-only",
            checks=checks,
            field="gpu_bounce_views_for_internal",
        )
    return _verdict(
        domain="freecs",
        workload="fc-059-fixed",
        passed=True,
        code=None,
        message="ok",
        checks=checks,
    )


def validate_bcn_mip_upload(case: Dict[str, Any]) -> Dict[str, Any]:
    """#61 contract: partial mip transfer onto DEVICE_LOCAL-only image must preserve untouched mips."""
    dst_device_local_only = bool(case.get("dst_device_local_only", True))
    target_mip = int(case.get("target_mip", 1))
    preserve_out = bool(case.get("preserve_out", False))
    staging_bytes = int(case.get("staging_bytes", 0))
    required_buf_bytes = int(case.get("required_buf_bytes", 0))
    checks = {
        "target_mip": target_mip,
        "preserve_out": preserve_out,
        "staging_bytes": staging_bytes,
        "required_buf_bytes": required_buf_bytes,
    }
    if dst_device_local_only and target_mip > 0 and not preserve_out:
        return _verdict(
            domain="freecs",
            workload="fc-061-bad-preserve",
            passed=False,
            code="TRANSFER_MIP_CLOBBER_NO_PRESERVE",
            message="Staging partial mip copy onto DEVICE_LOCAL-only multi-mip image with preserve_out=False zeroes mip 0",
            checks=checks,
            field="preserve_out",
        )
    if staging_bytes < required_buf_bytes:
        return _verdict(
            domain="freecs",
            workload="fc-061-bad-span",
            passed=False,
            code="TRANSFER_STAGING_SPAN_UNDERRUN",
            message=f"staging_bytes={staging_bytes} < required_buf_bytes={required_buf_bytes}",
            checks=checks,
            field="staging_bytes",
        )
    return _verdict(
        domain="freecs",
        workload="fc-061-fixed",
        passed=True,
        code=None,
        message="ok",
        checks=checks,
    )


def validate_witcher3_pipeline_limits(case: Dict[str, Any]) -> Dict[str, Any]:
    """#66 contract: 396 FS coeff dwords (132 groups), tight RA unspillable remap + scalarize, >32 vi attribs."""
    fs_coeff_dwords = int(case.get("fs_coeff_dwords", 0))
    max_coeff_cap = int(case.get("max_coeff_dwords_limit", 131))
    allocable_temps = int(case.get("allocable_temps", 8))
    has_wg1024_barrier = bool(case.get("wg1024_barrier", False))
    remaps_unspillable = bool(case.get("remaps_unspillable_ssas", False))
    scalarizes_wide_spill = bool(case.get("scalarizes_wide_ld_st32", False))
    input_size_dwords = int(case.get("vertex_input_size_dwords", 4))
    dce_input_size_m1 = int(case.get("dce_input_size_m1", 3))
    dce_unified_size_dwords = int(case.get("dce_unified_size_dwords", 4))

    checks = {
        "fs_coeff_dwords": fs_coeff_dwords,
        "max_coeff_dwords_limit": max_coeff_cap,
        "allocable_temps": allocable_temps,
        "dce_input_size_m1": dce_input_size_m1,
        "dce_unified_size_dwords": dce_unified_size_dwords,
    }
    if fs_coeff_dwords > max_coeff_cap or max_coeff_cap < 396:
        return _verdict(
            domain="freecs",
            workload="fc-066-bad-coeff",
            passed=False,
            code="USC_FS_COEFF_LIMIT_EXCEEDED",
            message=f"FS coeff allocation {fs_coeff_dwords} exceeds bank cap {max_coeff_cap} (Volcanic requires 396 CF dwords / 132 groups)",
            checks=checks,
            field="fs_coeff_dwords",
        )
    if has_wg1024_barrier and allocable_temps <= 8 and (not remaps_unspillable or not scalarizes_wide_spill):
        return _verdict(
            domain="freecs",
            workload="fc-066-bad-ra",
            passed=False,
            code="USC_RA_SPILL_UNMAPPED_OR_WIDE",
            message="Tight RA (<=8 allocable temps with wg=1024+barrier) requires unspillable_ssas remap and wide LD/ST32 scalarization",
            checks=checks,
            field="allocable_temps",
        )
    expected_m1 = min(max(input_size_dwords, 1), 32) - 1
    if dce_input_size_m1 > 31 or dce_input_size_m1 != expected_m1 or dce_unified_size_dwords < input_size_dwords:
        return _verdict(
            domain="freecs",
            workload="fc-066-bad-vi",
            passed=False,
            code="DCE_INPUT_SIZE_CLAMP_OR_UNIFIED_MISMATCH",
            message=f"DCE input_size_m1={dce_input_size_m1} must clamp at 31 (expected {expected_m1}) while usc_unified_size={dce_unified_size_dwords} >= {input_size_dwords}",
            checks=checks,
            field="dce_input_size_m1",
        )
    return _verdict(
        domain="freecs",
        workload="fc-066-fixed",
        passed=True,
        code=None,
        message="ok",
        checks=checks,
    )


def _eval_fc058() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    bad = validate_winsys_import_policy({"ddk_version": 25, "gpu_cache_flag": "GPU_CACHE_COHERENT", "external_scanout": True})
    good = validate_winsys_import_policy({"ddk_version": 25, "gpu_cache_flag": "GPU_UNCACHED", "external_scanout": True})
    return bad, good


def _eval_fc059() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    bad = validate_vulkan_memtype_contract({
        "memory_types": [{"device_local": True, "host_visible": True, "host_coherent": True}],
        "max_memory_allocation_count": 4096,
        "vk_map_device_local_succeeded": True,
        "gpu_bounce_views_for_internal": False,
    })
    good = validate_vulkan_memtype_contract({
        "memory_types": [
            {"device_local": True, "host_visible": False, "gpu_cache": "GPU_CACHE_INCOHERENT"},
            {"device_local": True, "host_visible": True, "host_coherent": True, "gpu_cache": "GPU_UNCACHED"},
        ],
        "max_memory_allocation_count": 0xFFFFFFFF,
        "vk_map_device_local_succeeded": False,
        "gpu_bounce_views_for_internal": True,
    })
    return bad, good


def _eval_fc060() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    smp_d0 = encode_smp(
        Reg(Bank.SH, 0),
        Reg(Bank.SH, 4),
        Reg(Bank.VI, 0),
        Reg(Bank.TEMP, 0),
        dmn=1,
        sbmode=SMP_SB_NONE,
        sf=1,
        fence_set=0,
        fence_wait=0,
    )
    tail = (
        encode_cond(CondOp.CNDSM, cc=CC.ALWAYS, cc2=1, p0=0, adj=1)
        + encode_cond(CondOp.CNDEND, cc=CC.ALWAYS, adj=1)
        + encode_ctrl(CtrlOp.OLCHK, imm=1)
        + encode_psb_wr(Reg(Bank.TEMP, 0), 0, wr_mode=PSB_WR_MODE_DIRECT, end_flag=True, sf=1, fence_set=1)
        + encode_ctrl(CtrlOp.END, fence_wait=1)
    )
    bad_words = smp_d0 + tail
    good_words = smp_d0 + encode_ctrl(CtrlOp.NOP, fence_set=1) + tail

    bad_sim = simulate_words(bad_words, VolcanicUSCState(num_lanes=4))
    good_sim = simulate_words(good_words, VolcanicUSCState(num_lanes=4))
    bad_v = make_verdict(
        domain="freeusc",
        target="volcanic-dxt-48-1536",
        workload="fc-060-bad",
        passed=bad_sim.passed,
        eval_ms=0.1,
        checks={"d0_drained": False},
        diagnostics=bad_sim.diagnostics,
        fault_reason=bad_sim.fault_reason,
        fault_severity=0.8 if not bad_sim.passed else 0.0,
    )
    good_pout_ok = good_sim.passed and good_sim.state.pout[0] == [0x3F800000] * 4
    good_v = make_verdict(
        domain="freeusc",
        target="volcanic-dxt-48-1536",
        workload="fc-060-fixed",
        passed=good_pout_ok,
        nmse=0.0 if good_pout_ok else None,
        max_abs_err=0.0 if good_pout_ok else None,
        sram_bytes=good_sim.sram_bytes,
        est_hw_us=good_sim.est_hw_us,
        eval_ms=0.1,
        checks={"d0_drained": True, "steps": good_sim.steps},
        diagnostics=good_sim.diagnostics,
        fault_reason=good_sim.fault_reason,
    )
    return bad_v, good_v


def _eval_fc061() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    bad = validate_bcn_mip_upload({
        "dst_device_local_only": True,
        "target_mip": 2,
        "preserve_out": False,
        "staging_bytes": 65536,
        "required_buf_bytes": 65536,
    })
    good = validate_bcn_mip_upload({
        "dst_device_local_only": True,
        "target_mip": 2,
        "preserve_out": True,
        "staging_bytes": 65536,
        "required_buf_bytes": 65536,
    })
    return bad, good


def _eval_fc062() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # Bad: 2-RT EOT omits CTRL.WOP on RT1 and omits emit_tile_done on FBCDC intermediate emit
    bad_eot = (
        encode_ctrl(CtrlOp.WOP)
        + encode_psb_wr(Reg(Bank.SLOT, 0), 0, wr_mode=PSB_WR_MODE_EMITPIX_INTERMEDIATE, end_flag=False, emit_tile_done=False, sf=1, fence_set=1)
        + encode_ctrl(CtrlOp.NOP, fence_set=1)
        + encode_psb_wr(Reg(Bank.SLOT, 0), 0, wr_mode=PSB_WR_MODE_EMITPIX_FINAL, end_flag=True, sf=1, fence_set=1)
        + encode_ctrl(CtrlOp.END, fence_wait=1)
    )
    good_eot = (
        encode_ctrl(CtrlOp.WOP)
        + encode_psb_wr(Reg(Bank.SLOT, 0), 0, wr_mode=PSB_WR_MODE_EMITPIX_INTERMEDIATE, end_flag=False, emit_tile_done=True, sf=1, fence_set=1)
        + encode_ctrl(CtrlOp.NOP, fence_set=1)
        + encode_ctrl(CtrlOp.WOP)
        + encode_psb_wr(Reg(Bank.SLOT, 0), 0, wr_mode=PSB_WR_MODE_EMITPIX_FINAL, end_flag=True, sf=1, fence_set=1)
        + encode_ctrl(CtrlOp.END, fence_wait=1)
    )
    b = build_valid_freecs_bundle()
    b_bad = copy.deepcopy(b)
    b_bad["eot_usc"] = {"words": bad_eot, "fbcdc_active": True}
    b_good = copy.deepcopy(b)
    b_good["eot_usc"] = {"words": good_eot, "fbcdc_active": True}
    return validate_bundle(b_bad, workload="fc-062-bad"), validate_bundle(b_good, workload="fc-062-fixed")


def _eval_fc063() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # Transitive W0 -> W1 forwarding onto sl0 followed by CTRL.LIMM sl0 without waiting on W1
    r0, r1, sl0, sl1, sc0 = Reg(Bank.TEMP, 0), Reg(Bank.TEMP, 1), Reg(Bank.SLOT, 0), Reg(Bank.SLOT, 1), REG_SC0
    bad_words = (
        encode_ctrl(CtrlOp.LIMM, dst=0, imm=0xBF000000, bcc=4)
        + encode_int(IntOp.IMOV, r0, sl0, fence_set=1)  # sl0 guarded by W0
        + encode_fop(FopOp.FADD, r1, sc0, sc0, fence_wait=1, fence_set=2)  # forwards W0 -> W1
        + encode_ctrl(CtrlOp.LIMM, dst=0, imm=0x40800000, bcc=4)  # clobbers sl0 while W1 live!
        + encode_ctrl(CtrlOp.END, fence_wait=2)
    )
    good_words = (
        encode_ctrl(CtrlOp.LIMM, dst=0, imm=0xBF000000, bcc=4)
        + encode_int(IntOp.IMOV, r0, sl0, fence_set=1)
        + encode_fop(FopOp.FADD, r1, sc0, sc0, fence_wait=1, fence_set=2)
        + encode_ctrl(CtrlOp.LIMM, dst=1, imm=0x40800000, bcc=4)  # rotates to sl1
        + encode_int(IntOp.IMOV, r1, sl1)
        + encode_ctrl(CtrlOp.END, fence_wait=2)
    )
    bad_sim = simulate_words(bad_words, VolcanicUSCState(num_lanes=4), shader_stage="fragment")
    good_sim = simulate_words(good_words, VolcanicUSCState(num_lanes=4), shader_stage="fragment")
    rot_audit = audit_graphics_slot_rotation(good_words)
    assert rot_audit["pass"]
    bad_v = make_verdict(
        domain="freeusc",
        target="volcanic-dxt-48-1536",
        workload="fc-063-bad",
        passed=bad_sim.passed,
        eval_ms=0.1,
        checks={"slot_ctrl_fence": list(bad_sim.state.slot_ctrl_fence[:4])},
        diagnostics=bad_sim.diagnostics,
        fault_reason=bad_sim.fault_reason,
        fault_severity=0.8 if not bad_sim.passed else 0.0,
    )
    good_slot_ok = good_sim.passed and good_sim.state.temp[1] == [0x40800000] * 4
    good_v = make_verdict(
        domain="freeusc",
        target="volcanic-dxt-48-1536",
        workload="fc-063-fixed",
        passed=good_slot_ok,
        nmse=0.0 if good_slot_ok else None,
        max_abs_err=0.0 if good_slot_ok else None,
        sram_bytes=good_sim.sram_bytes,
        est_hw_us=good_sim.est_hw_us,
        eval_ms=0.1,
        checks={"slots_written": good_sim.state.slot_writes_seen, "fence_table_entries": rot_audit["fence_table_entries"]},
        diagnostics=good_sim.diagnostics,
        fault_reason=good_sim.fault_reason,
    )
    return bad_v, good_v


def _eval_fc064() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    b = build_valid_freecs_bundle()
    b_bad = copy.deepcopy(b)
    b_bad["zls_v2"]["isp_zlsctl"] = 0
    b_bad["zls_v2"]["isp_bgobjdepth"] = 0x00FFFFFF  # Bug: D24S8 when ZLS elided -> needs F32Z!
    b_bad["zls_v2"]["depth_clear_f32"] = 1.0
    b_bad["clear_attachments"] = {
        "aspects": ["depth", "stencil"],
        "has_color0_draw": False,
        "tag_write_disable": False,
        "passtype": 0,  # Bug: OPAQUE instead of TRANSLUCENT
        "dwrite_disable": True,
        "stencil_test_enable": False,
        "stencil_dppass_op": "KEEP",
        "swmask": 0,
        "any_draw_writes_depth": False,
        "any_draw_writes_stencil": False,
    }

    b_good = copy.deepcopy(b)
    b_good["zls_v2"]["isp_zlsctl"] = 0
    b_good["zls_v2"]["isp_bgobjdepth"] = 0x3F800000  # F32Z 1.0f
    b_good["zls_v2"]["depth_clear_f32"] = 1.0
    b_good["clear_attachments"] = {
        "aspects": ["depth", "stencil"],
        "has_color0_draw": False,
        "tag_write_disable": True,
        "passtype": 1,  # TRANSLUCENT
        "dwrite_disable": False,
        "stencil_test_enable": True,
        "stencil_dppass_op": "REPLACE",
        "swmask": 0xFF,
        "any_draw_writes_depth": True,
        "any_draw_writes_stencil": True,
    }
    return validate_bundle(b_bad, workload="fc-064-bad"), validate_bundle(b_good, workload="fc-064-fixed")


def _eval_fc065() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    lin_rw = [
        (1 << 8) | (4 << 19) | (3 << 16) | (2 << 13) | (1 << 10) | (1 << 5),
        (0 << 48) | (63 << 32) | (0 << 16) | 63,
        64 << 32,
    ]
    bad_spill_usc = (
        encode_ctrl(CtrlOp.OLCHK, imm=1)
        + encode_dma(DmaOp.ST, addr_base=Reg(Bank.SH, 0), addr_off=Reg(Bank.TEMP, 0), data=Reg(Bank.TEMP, 1), burst_bytes=4)
        # Missing DMA.IDF + CTRL.NOP(fs=1) before PSB_WR!
        + encode_psb_wr(Reg(Bank.TEMP, 0), 0, wr_mode=PSB_WR_MODE_DIRECT, end_flag=True, sf=1, fence_set=1)
        + encode_ctrl(CtrlOp.END, fence_wait=1)
    )
    good_spill_usc = (
        encode_ctrl(CtrlOp.OLCHK, imm=1)
        + encode_dma(DmaOp.ST, addr_base=Reg(Bank.SH, 0), addr_off=Reg(Bank.TEMP, 0), data=Reg(Bank.TEMP, 1), burst_bytes=4)
        + encode_dma(DmaOp.IDF, fence_set=0)
        + encode_ctrl(CtrlOp.NOP, fence_set=1)
        + encode_psb_wr(Reg(Bank.TEMP, 0), 0, wr_mode=PSB_WR_MODE_DIRECT, end_flag=True, sf=1, fence_set=1)
        + encode_ctrl(CtrlOp.END, fence_wait=1)
    )
    b = build_valid_freecs_bundle()
    b_bad = copy.deepcopy(b)
    b_bad["pbe"] = {
        "targets": [
            {"state_words": [0x10000000, (0 << 23) | (1 << 22) | 0x8, (0 << 2) | 2], "reg_words": lin_rw, "expected_mrt_index": 0, "expected_source_pos": 0},
            # Bug: swapped SW1[25:23]=mrt_index=1 and SW2[5:2]=source_pos=6!
            {"state_words": [0x20000000, (1 << 23) | (1 << 22) | 0x8, (6 << 2) | 2], "reg_words": lin_rw, "expected_mrt_index": 1, "expected_source_pos": 6},
        ],
        "pixel_output_ctrl": {"width": 1, "partition_mask": 0xF},
    }
    b_bad["isp"]["isp_xtp_pipe_enable"] = 1
    b_bad["bgnd_usc"] = {"words": bad_spill_usc}

    b_good = copy.deepcopy(b)
    b_good["pbe"] = {
        "targets": [
            {"state_words": [0x10000000, (0 << 23) | (1 << 22) | 0x8, (0 << 2) | 2], "reg_words": lin_rw, "expected_mrt_index": 0, "expected_source_pos": 0},
            {"state_words": [0x20000000, (2 << 23) | (1 << 22) | 0x8, (1 << 2) | 2], "reg_words": lin_rw, "expected_mrt_index": 1, "expected_source_pos": 2},
            {"state_words": [0x30000000, (4 << 23) | (1 << 22) | 0x8, (2 << 2) | 2], "reg_words": lin_rw, "expected_mrt_index": 2, "expected_source_pos": 4},
            {"state_words": [0x40000000, (6 << 23) | (1 << 22) | 0x8, (3 << 2) | 2], "reg_words": lin_rw, "expected_mrt_index": 3, "expected_source_pos": 6},
        ],
        "pixel_output_ctrl": {"width": 2, "partition_mask": 0xF},
    }
    b_good["isp"]["isp_xtp_pipe_enable"] = 2
    b_good["isp"]["pout_dwords"] = 8
    b_good["isp"]["isp_ctl"] = 1 << 16
    b_good["bgnd_usc"] = {"words": good_spill_usc}
    return validate_bundle(b_bad, workload="fc-065-bad"), validate_bundle(b_good, workload="fc-065-fixed")


def _eval_fc066() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    bad = validate_witcher3_pipeline_limits({
        "fs_coeff_dwords": 180,
        "max_coeff_dwords_limit": 131,
        "allocable_temps": 6,
        "wg1024_barrier": True,
        "remaps_unspillable_ssas": False,
        "scalarizes_wide_ld_st32": False,
        "vertex_input_size_dwords": 128,
        "dce_input_size_m1": 127,
        "dce_unified_size_dwords": 32,
    })
    good = validate_witcher3_pipeline_limits({
        "fs_coeff_dwords": 180,
        "max_coeff_dwords_limit": 396,
        "allocable_temps": 6,
        "wg1024_barrier": True,
        "remaps_unspillable_ssas": True,
        "scalarizes_wide_ld_st32": True,
        "vertex_input_size_dwords": 128,
        "dce_input_size_m1": 31,
        "dce_unified_size_dwords": 128,
    })
    return bad, good


FAILURE_CATALOG: Tuple[FailureClassSpec, ...] = (
    FailureClassSpec(
        id="FC-058-AHB-CACHE-COHERENCY",
        mesa_pr=58,
        title="Imported AHB/DMA-BUF scanout BO cache coherency on DDK25+",
        hw_ddk_scope="Volcanic winsys / DMA-BUF import (DDK 25+)",
        expected_behavior="External/scanout imports resolve via shared pvr_srv_get_gpu_cache_flag() -> GPU_UNCACHED on DDK25+.",
        bad_signature="WINSYS_IMPORT_COHERENT_SCANOUT_HAZARD (hardcoded GPU_CACHE_COHERENT causes stale SLC scanout)",
        fixed_signature="GPU_UNCACHED mapped cleanly for external/scanout imports on DDK25+",
        cheapest_oracle="validate_winsys_import_policy",
        evaluate_pair=_eval_fc058,
    ),
    FailureClassSpec(
        id="FC-059-DEVICE-LOCAL-MEMTYPE",
        mesa_pr=59,
        title="DEVICE_LOCAL-only memoryTypes[0] fail-closed vkMapMemory & internal bounce views",
        hw_ddk_scope="Volcanic Vulkan memory heap/allocator + GPU bounce views",
        expected_behavior="memoryTypes[0] is DEVICE_LOCAL-only (!cpu_accessible, vkMapMemory fails closed); UINT32_MAX alloc limit.",
        bad_signature="VK_MEMTYPE0_NOT_DEVICE_LOCAL_ONLY / VK_MAP_DEVICE_LOCAL_MUST_FAIL / 4096 alloc cap",
        fixed_signature="Split DEVICE_LOCAL-only + HOST_VISIBLE|HOST_COHERENT types with bounce views",
        cheapest_oracle="validate_vulkan_memtype_contract",
        evaluate_pair=_eval_fc059,
    ),
    FailureClassSpec(
        id="FC-060-DI2-QUAD-NONUNIFORM-D0",
        mesa_pr=60,
        title="Nonuniform quad SMP(D0) into ISA_COND (CNDSM) missing D0 drain",
        hw_ddk_scope="Volcanic USC TPU/COND scoreboard (DXT-48-1536)",
        expected_behavior="Drain pending D0 via CTRL.NOP (fence_set=1) before ISA_COND masks active lanes.",
        bad_signature="USC_D0_PENDING_BEFORE_COND (CNDSM executes before async TPU D0 writeback finishes)",
        fixed_signature="CTRL.NOP (fence_set=1) drains D0 prior to COND.CNDSM",
        cheapest_oracle="freeusc-sim",
        evaluate_pair=_eval_fc060,
    ),
    FailureClassSpec(
        id="FC-061-BCN-MIP-COPY-PRESERVE",
        mesa_pr=61,
        title="COPY_BUFFER_TO_IMAGE onto DEVICE_LOCAL-only multi-mip BCn image clobbers mip 0",
        hw_ddk_scope="Volcanic transfer / BC6H & BC7 multi-mip staging",
        expected_behavior="Sub-mip transfers onto DEVICE_LOCAL-only images preserve untouched mip levels (preserve_out=True).",
        bad_signature="TRANSFER_MIP_CLOBBER_NO_PRESERVE (staging BO overwrites mip 0 when uploading mip > 0)",
        fixed_signature="preserve_out=True with exact staging span verification",
        cheapest_oracle="validate_bcn_mip_upload",
        evaluate_pair=_eval_fc061,
    ),
    FailureClassSpec(
        id="FC-062-MRT-EOT-WOP-AND-FBCDC",
        mesa_pr=62,
        title="Multi-RT EOT missing per-RT CTRL.WOP and FBCDC intermediate emit_tile_done",
        hw_ddk_scope="Volcanic 3D EOT writeout / PBE + FBCDC",
        expected_behavior="Each PSB_WR EMITPIX is preceded by its own CTRL.WOP; FBCDC intermediate wr_mode=2 sets emit_tile_done=1.",
        bad_signature="PBE_EOT_WOP_ORDER_INVALID (missing WOP on RT1 or missing emit_tile_done=1 under FBCDC)",
        fixed_signature="Per-RT CTRL.WOP + emit_tile_done=1 on intermediate EMITPIX + CTRL.NOP(fs=1) D0 drain",
        cheapest_oracle="freecs-validate",
        evaluate_pair=_eval_fc062,
    ),
    FailureClassSpec(
        id="FC-063-T2-SLOT-FENCE-TRANSITIVE",
        mesa_pr=63,
        title="Transitive slot_ctrl_fence[16] clobber and missing graphics sl0..sl3 rotation",
        hw_ddk_scope="Volcanic USC graphics slot allocator & fence tracker",
        expected_behavior="Forward wait->prod fence deps transitively in slot_ctrl_fence[16]; wait or rotate sl0..sl3 before CTRL write.",
        bad_signature="USC_SLOT_CTRL_FENCE_HAZARD (CTRL.LIMM overwrites sl0 while transitive W1 dependency is live)",
        fixed_signature="Graphics slot rotation sl0..sl3 preferring slot_ctrl_fence[s]==0 (or explicit fw drain)",
        cheapest_oracle="freeusc-sim",
        evaluate_pair=_eval_fc063,
    ),
    FailureClassSpec(
        id="FC-064-DXVK-D24S8-AND-CLEAR-DS",
        mesa_pr=64,
        title="ISP bgobjdepth ZLS format mismatch and CmdClearAttachments DS state bugs",
        hw_ddk_scope="Volcanic ISP / ZLS v2 / CmdClearAttachments",
        expected_behavior="Elided ZLS (isp_zlsctl=0) encodes F32Z bgobjdepth; DS-only clear uses tagwritedisable=1, TRANSLUCENT, dwritedisable=0, stencil REPLACE.",
        bad_signature="ZLS_BGOBJDEPTH_NOT_F32Z / ISP_CLEAR_DS_TAG_WRITE_ENABLED / ISP_CLEAR_DS_NOT_TRANSLUCENT",
        fixed_signature="F32Z bgobjdepth (0x3f800000 for 1.0f) and valid DS clear ISP state",
        cheapest_oracle="freecs-validate",
        evaluate_pair=_eval_fc064,
    ),
    FailureClassSpec(
        id="FC-065-MRT-8DW-SW-AND-SPILL",
        mesa_pr=65,
        title="PBE STATE_WORD1/2 source_pos vs mrt_index swap, 8DW MRT pipe, and tile spill fence",
        hw_ddk_scope="Volcanic PBE / ISP 8DW MRT / tile-buffer DMA.ST spill",
        expected_behavior="SW1[25:23]=source_pos, SW2[5:2]=mrt_index, ISP_XTP_PIPE_ENABLE=2 for >4dw MRT, OLCHK->DMA.ST->IDF->NOP(fs=1)->PSB_WR.",
        bad_signature="PBE_MRT_INDEX_MISMATCH / PBE_SOURCE_POS_MISMATCH / PBE_MRT_8DW_PIPE_MISMATCH / PBE_BGND_USC_INVALID",
        fixed_signature="Corrected SW1/SW2 fields, 8DW pipe mode=2, width=2, ordered DMA.ST+IDF+NOP(fs=1) spill",
        cheapest_oracle="freecs-validate",
        evaluate_pair=_eval_fc065,
    ),
    FailureClassSpec(
        id="FC-066-WITCHER3-COEFF-RA-ATTRIB",
        mesa_pr=66,
        title="FS 396 CF dword cap, tight RA spill remap/scalarize, and >32 vi attrib DCE clamp",
        hw_ddk_scope="Volcanic compiler RA / DCE vertex input state / FS varying coeff bank",
        expected_behavior="FS coeff cap allows 396 dwords (132 groups); tight RA remaps unspillable SSAs & scalarizes; DCE input_size_m1 clamps at 31.",
        bad_signature="USC_FS_COEFF_LIMIT_EXCEEDED / USC_RA_SPILL_UNMAPPED_OR_WIDE / DCE_INPUT_SIZE_CLAMP_OR_UNIFIED_MISMATCH",
        fixed_signature="396 CF dwords, unspillable SSA remap + LD/ST32 scalarize, DCE input_size_m1=31 with full unified_size",
        cheapest_oracle="validate_witcher3_pipeline_limits",
        evaluate_pair=_eval_fc066,
    ),
)


def run_failure_catalog(pr_ids: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Execute the clean-room D2 failure-class regression catalog and return a summary report."""
    selected = FAILURE_CATALOG if pr_ids is None else tuple(spec for spec in FAILURE_CATALOG if spec.mesa_pr in set(pr_ids))
    results: List[Dict[str, Any]] = []
    all_ok = True
    for spec in selected:
        bad_v, good_v = spec.evaluate_pair()
        pair_ok = (bad_v.get("pass") is False) and (good_v.get("pass") is True)
        if not pair_ok:
            all_ok = False
        results.append({
            "id": spec.id,
            "mesa_pr": spec.mesa_pr,
            "title": spec.title,
            "hw_ddk_scope": spec.hw_ddk_scope,
            "expected_behavior": spec.expected_behavior,
            "bad_signature": spec.bad_signature,
            "fixed_signature": spec.fixed_signature,
            "cheapest_oracle": spec.cheapest_oracle,
            "pair_ok": pair_ok,
            "bad_pass": bad_v.get("pass"),
            "bad_fault_reason": bad_v.get("fault_reason"),
            "bad_codes": [d.get("code") for d in bad_v.get("diagnostics", [])],
            "good_pass": good_v.get("pass"),
            "good_verdict": good_v,
            "bad_verdict": bad_v,
        })
    return {
        "pass": all_ok and len(results) == len(selected) and len(results) > 0,
        "count": len(results),
        "results": results,
    }
