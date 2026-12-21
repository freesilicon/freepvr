# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Volcanic compute profiles, external calibration, and a static packet audit."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

from .freeusc_isa import (
    Bank,
    CtrlOp,
    DmaOp,
    FopFmt,
    Reg,
    bytes_to_words,
    check_usc_self_wait,
    decode_stream,
)
from .reward import Diagnostic

PROFILE_VERSION = "freesilicon.profile.v1"
OPP_POLICIES = ("peak", "efficiency", "balanced")


@dataclass(frozen=True)
class VolcanicArchProfile:
    name: str
    subgroup_size: int = 128
    max_slot_regs: int = 4
    max_wait_fence_depth: int = 1
    forbid_ctrl_fw3: bool = True
    forbid_counter_collision: bool = True
    supports_native_2b_dma_ld: bool = True
    supports_f16x2_paired_mma: bool = True
    supports_s8888_mov_unpack: bool = True
    supports_ctrl_wgbarrier: bool = True
    prefer_fp16_over_int8_dot: bool = False
    gpu_gflops: float | None = None
    gpu_gops_int8_dot4x8: float | None = None
    mem_bw_gbps: float | None = None
    eff_bw_ratio: float | None = None
    gpu_watts: float | None = None
    gpu_opp_ladder: list[dict] | None = None
    mif_floor_characterization: dict | None = None
    thermal_power_model: dict | None = None


_PROFILES = {
    "dxt": VolcanicArchProfile("dxt-48-1536"),
    "cxtp": VolcanicArchProfile("cxtp-48-1536", supports_ctrl_wgbarrier=False, prefer_fp16_over_int8_dot=True),
}
_PROFILES.update({profile.name: profile for profile in tuple(_PROFILES.values())})
_MEASUREMENTS = ("gpu_gflops", "gpu_gops_int8_dot4x8", "mem_bw_gbps", "eff_bw_ratio", "gpu_watts")
_MODELS = ("mif_floor_characterization", "thermal_power_model")
_OVERLAY_FIELDS = (*_MEASUREMENTS, *_MODELS, "gpu_opp_ladder")


def get_arch_profile(name: str) -> VolcanicArchProfile:
    """Resolve a full architecture name or its short alias."""
    try:
        return _PROFILES[name.lower()]
    except KeyError:
        raise ValueError(f"unknown Volcanic architecture: {name}") from None


def _number(value: object, field: str, *, positive: bool = False) -> float:
    try:
        number = float(value) if type(value) in (int, float) else math.nan
    except OverflowError:
        number = math.inf
    if not math.isfinite(number) or (positive and number <= 0):
        expected = "positive finite" if positive else "finite"
        raise ValueError(f"{field} must be a {expected} number")
    return number


def _validate_json(value: object) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("overlay object keys must be strings")
            _validate_json(item)
    elif isinstance(value, list):
        for item in value:
            _validate_json(item)
    elif type(value) in (int, float):
        _number(value, "overlay numeric value")
    elif value is not None and not isinstance(value, (str, bool)):
        raise ValueError("overlay values must be JSON data")


def _object(value: object, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return value


def _bus_floor(buses: object) -> float:
    buses = _object(buses, "bus_bw_gbps")
    if not buses:
        raise ValueError("bus_bw_gbps must contain at least one bus")
    return min(_number(rate, "bus_bw_gbps", positive=True) for rate in buses.values())


def _frequency_mhz(row: dict) -> float:
    if "gpu_freq_mhz" in row:
        freq = _number(row["gpu_freq_mhz"], "gpu_freq_mhz", positive=True)
        if "gpu_freq_hz" in row:
            hz = _number(row["gpu_freq_hz"], "gpu_freq_hz", positive=True)
            # Display MHz can be rounded to a whole MHz.
            if abs(hz / 1e6 - freq) > 0.5:
                raise ValueError("gpu_freq_hz and gpu_freq_mhz disagree")
        return freq
    freq = _number(row.get("gpu_freq_hz"), "gpu_freq_hz", positive=True) / 1e6
    return _number(freq, "GPU frequency in MHz", positive=True)


def _validate_overlay(overlay: object) -> dict:
    overlay = _object(overlay, "architecture overlay")
    try:
        _validate_json(overlay)
    except RecursionError as exc:
        raise ValueError("architecture overlay is nested too deeply") from exc
    version = overlay.get("profile_version", overlay.get("schema", overlay.get("schema_version")))
    if version != PROFILE_VERSION:
        raise ValueError(f"architecture overlay must declare {PROFILE_VERSION}")

    for field in _MEASUREMENTS:
        if field in overlay:
            rate = _number(overlay[field], field, positive=field != "gpu_gops_int8_dot4x8")
            if (field == "eff_bw_ratio" and rate > 1) or rate < 0:
                raise ValueError(f"invalid {field}")
    for field in _MODELS:
        if field in overlay:
            _object(overlay[field], field)
    mif = overlay.get("mif_floor_characterization", {})
    if "bus_bw_gbps" in mif:
        _bus_floor(mif["bus_bw_gbps"])

    ladder = overlay.get("gpu_opp_ladder", [])
    if not isinstance(ladder, list):
        raise ValueError("gpu_opp_ladder must be an array")
    frequencies = set()
    for entry in ladder:
        row = _object(entry, "GPU OPP")
        freq = _frequency_mhz(row)
        if freq in frequencies:
            raise ValueError("duplicate GPU OPP frequency")
        frequencies.add(freq)
        if "bus_bw_gbps" in row:
            _bus_floor(row["bus_bw_gbps"])
        for field in ("gpu_gflops", "mem_bw_gbps", "gpu_watts"):
            if field in row:
                _number(row[field], field, positive=True)
        kernels = _object(row.get("kernels", {}), "kernels")
        for metrics in kernels.values():
            metrics = _object(metrics, "kernel metrics")
            _number(metrics.get("metric_value"), "metric_value", positive=True)
            _number(metrics.get("gpu_watts"), "gpu_watts", positive=True)
        has_flat_rate = any(field in row for field in ("gpu_gflops", "mem_bw_gbps", "bus_bw_gbps"))
        if not kernels and not (has_flat_rate and "gpu_watts" in row):
            raise ValueError("GPU OPP needs kernel metrics or throughput and GPU watts")
    return overlay


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate overlay key: {key}")
        result[key] = value
    return result


def load_arch_overlay(path: str | Path) -> dict:
    """Read a versioned JSON object and validate its calibration fields."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return _validate_overlay(json.load(stream, object_pairs_hook=_unique_object))
    except RecursionError as exc:
        raise ValueError("architecture overlay is nested too deeply") from exc


def apply_arch_overlays(
    profile: VolcanicArchProfile, overlays: Iterable[dict]
) -> VolcanicArchProfile:
    """Compose calibration fields in order. A later field replaces the earlier value."""
    fields = {}
    for overlay in overlays:
        data = _validate_overlay(overlay)
        fields.update({key: deepcopy(data[key]) for key in _OVERLAY_FIELDS if key in data})
    return replace(profile, **fields)


def select_gpu_opp(overlay: dict, policy: str = "peak", memory_bound: bool = False) -> dict | None:
    """Rank measured throughput, throughput per GPU watt, or their product.

    Compute uses the packed FP16 measurement (FP32 as fallback). Memory uses
    measured GEMV bandwidth capped by the slowest serial bus when bus bandwidths
    are supplied, either per OPP or in mif_floor_characterization.bus_bw_gbps.
    A half-rate point with both lower throughput and lower efficiency loses
    to the higher-performing OPP under every policy.
    """
    profile = apply_arch_overlays(get_arch_profile("dxt"), (overlay,))
    return _select_gpu_opp(profile, policy, memory_bound)


def _select_gpu_opp(
    profile: VolcanicArchProfile, policy: str, memory_bound: bool = False
) -> dict | None:
    if policy not in OPP_POLICIES:
        raise ValueError(f"unknown GPU OPP policy: {policy}")

    candidates = []
    for row in profile.gpu_opp_ladder or ():
        kernels = row.get("kernels", {})
        if memory_bound:
            measurement = kernels.get("gemv", {})
            throughput = measurement.get("metric_value", row.get("mem_bw_gbps"))
            buses = row.get("bus_bw_gbps", (profile.mif_floor_characterization or {}).get("bus_bw_gbps"))
            if buses is not None:
                floor = _bus_floor(buses)
                throughput = floor if throughput is None else min(throughput, floor)
        else:
            measurement = kernels.get("fp16", kernels.get("fp32", {}))
            throughput = measurement.get("metric_value", row.get("gpu_gflops"))

        watts = measurement.get("gpu_watts", row.get("gpu_watts"))
        if throughput is None or watts is None:
            continue
        candidates.append({
            "gpu_freq_mhz": _frequency_mhz(row),
            "throughput": throughput,
            "gpu_watts": watts,
            "efficiency": _number(throughput / watts, "throughput per GPU watt", positive=True),
        })

    if not candidates:
        return None

    max_throughput = max(row["throughput"] for row in candidates)
    max_efficiency = max(row["efficiency"] for row in candidates)

    def rank(row: dict) -> tuple:
        throughput = row["throughput"] / max_throughput
        efficiency = row["efficiency"] / max_efficiency
        score = {"peak": throughput, "efficiency": efficiency, "balanced": throughput * efficiency}[policy]
        # Throughput breaks efficiency ties, including at a lower-clock floor.
        return score, row["throughput"], row["efficiency"], -row["gpu_freq_mhz"]

    return max(candidates, key=rank)


def _collect_slot_indices(inst_fields: dict) -> list[int]:
    out: list[int] = []
    for key in (
        "dst",
        "dst0",
        "dst1",
        "src",
        "src0",
        "src1",
        "src2",
        "src3",
        "data",
        "index",
        "addr_base",
        "addr_off",
        "stride_src",
        "img_base",
        "smp_base",
        "coord",
        "lod",
        "coff",
    ):
        val = inst_fields.get(key)
        if isinstance(val, Reg) and val.bank == Bank.SLOT:
            out.append(val.index)
    return out


def audit_graphics_slot_rotation(
    words: Iterable[int],
    *,
    max_slot_regs: int = 4,
    enforce_slot_regs: bool = True,
) -> dict:
    """Audit Volcanic graphics slot-reuse / rotation rules and 16-entry slot_ctrl_fence[16].

    Distinguishes the 16-entry software/compiler fence-tracking array (`slot_ctrl_fence[16]`)
    from physical hardware slot registers (`sl0..sl3`, or `sl0..sl2` when `CTRL.SAVL` reserves `sl3`).
    """
    instructions, errors = decode_stream(list(words))
    diagnostics = [Diagnostic("USC_DECODE_ERROR", "error", message) for message in errors]
    slot_ctrl_fence = [0] * 16
    savl_reserved = False
    slots_written: list[int] = []
    slots_referenced: set[int] = set()

    def fault(code: str, message: str, pc: int, field: str | None = None) -> None:
        diagnostics.append(Diagnostic(code, "error", message, offset=pc * 4, field=field))

    for inst in instructions:
        fam, f = inst.family, inst.fields
        op = f.get("op")
        fw = int(f.get("fence_wait", 0))
        limit = min(max_slot_regs, 3 if savl_reserved else 4)

        if fam == "CTRL":
            if fw:
                for i in range(16):
                    slot_ctrl_fence[i] &= ~fw
            if op in (CtrlOp.LIMM, CtrlOp.LAPC, CtrlOp.SAVL, CtrlOp.BRLT) or (
                op in (CtrlOp.BR, CtrlOp.BA) and f.get("link")
            ):
                dst_sl = int(f["dst"])
                slots_referenced.add(dst_sl)
                if op == CtrlOp.SAVL:
                    savl_reserved = True
                    limit = min(max_slot_regs, 3)
                if enforce_slot_regs and not (0 <= dst_sl < limit):
                    fault(
                        "USC_SLOT_REG_OOB",
                        f"Graphics SLOT write sl{dst_sl} exceeds physical slot limit sl0..sl{limit - 1}",
                        inst.pc,
                        "slot",
                    )
                if 0 <= dst_sl < 16 and slot_ctrl_fence[dst_sl] != 0:
                    fault(
                        "USC_SLOT_CTRL_FENCE_HAZARD",
                        f"CTRL.{CtrlOp(op).name} writes sl{dst_sl} while slot_ctrl_fence[{dst_sl}]=0x{slot_ctrl_fence[dst_sl]:x}",
                        inst.pc,
                        "fence_wait",
                    )
                if op != CtrlOp.BRLT:
                    slots_written.append(dst_sl)
            continue

        is_desched_d0 = (fam in ("SMP", "TAP", "EMI", "PSB_WR", "PSB_RD") and int(f.get("sf", 2)) == 1) or (
            fam == "DMA" and int(f.get("sf", 0)) == 1
        )
        prod_wf = 0 if (fam == "COND" or is_desched_d0) else (int(f.get("fence_set", 0)) & 0x3)
        wait_wf = fw & 0x3
        if wait_wf:
            for i in range(16):
                if slot_ctrl_fence[i] & wait_wf:
                    slot_ctrl_fence[i] = (slot_ctrl_fence[i] & ~wait_wf) | prod_wf
        for s_idx in _collect_slot_indices(f):
            slots_referenced.add(s_idx)
            if enforce_slot_regs and not (0 <= s_idx < limit):
                fault(
                    "USC_SLOT_REG_OOB",
                    f"Graphics SLOT operand sl{s_idx} exceeds physical slot limit sl0..sl{limit - 1}",
                    inst.pc,
                    "slot",
                )
            if prod_wf and 0 <= s_idx < 16:
                slot_ctrl_fence[s_idx] |= prod_wf

    return {
        "pass": not diagnostics,
        "diagnostics": [d.to_dict() for d in diagnostics],
        "fence_table_entries": 16,
        "physical_slot_limit": min(max_slot_regs, 3 if savl_reserved else 4),
        "savl_reserved_sl3": savl_reserved,
        "slots_written": slots_written,
        "slots_referenced": sorted(slots_referenced),
        "final_slot_ctrl_fence": list(slot_ctrl_fence),
    }


def audit_volcanic_stream(
    code_bytes: bytes,
    arch: str = "dxt-48-1536",
    overlays: Iterable[dict] | None = None,
    opp_policy: str = "peak",
    *,
    enforce_slot_regs: bool = False,
) -> dict:
    """Audit decoded packets in stream order and report static findings."""
    profile = get_arch_profile(arch)
    overlay_list = tuple(overlays) if overlays is not None else ()
    if overlay_list:
        profile = apply_arch_overlays(profile, overlay_list)
    opp = _select_gpu_opp(profile, opp_policy)

    histogram = dict.fromkeys(
        ("fop_count", "f16x2_count", "dot8_count", "dma_ld_count", "dma_ld_waits", "ctrl_nop_count"), 0
    )
    try:
        instructions, errors = decode_stream(bytes_to_words(code_bytes))
    except ValueError as exc:
        instructions, errors = [], [str(exc)]
    diagnostics = [Diagnostic("USC_DECODE_ERROR", "error", message) for message in errors]

    def fault(code: str, message: str, pc: int) -> None:
        diagnostics.append(Diagnostic(code, "error", message, offset=pc * 4))

    wait_depth = [0, 0]
    dma_open = [False, False]
    d0_pending = False
    slot_ctrl_fence = [0] * 16
    savl_reserved = False
    for inst in instructions:
        family, fields = inst.family, inst.fields
        op = fields.get("op")
        fw = int(fields.get("fence_wait", 0))
        fset = int(fields.get("fence_set", 0))
        dma_ld = family == "DMA" and op == DmaOp.LD
        idf = family == "DMA" and op == DmaOp.IDF
        ctrl_nop = family == "CTRL" and op == CtrlOp.NOP
        if family == "FOP":
            histogram["fop_count"] += 1
            histogram["f16x2_count"] += any(
                fields[key] == FopFmt.F16X2 for key in ("dst0_fmt", "src0_fmt", "src1_fmt", "src2_fmt")
            )
        histogram["dot8_count"] += family == "DOT8"
        histogram["dma_ld_count"] += dma_ld
        histogram["ctrl_nop_count"] += ctrl_nop

        if profile.forbid_ctrl_fw3 and family in ("CTRL", "CTRL_BP") and fw == 3:
            fault("USC_CTRL_FW3_FORBIDDEN", "CTRL fence_wait=3 is forbidden", inst.pc)
        if not profile.supports_ctrl_wgbarrier and family == "CTRL" and op == CtrlOp.WGBARRIER:
            fault("USC_CTRL_WGBARRIER_UNSUPPORTED", f"CTRL.WGBARRIER is rejected on {profile.name}; use the AP barrier", inst.pc)
        self_wait = check_usc_self_wait(inst)
        if self_wait is not None:
            fault(self_wait[0], self_wait[1], inst.pc)
        if profile.forbid_counter_collision and ctrl_nop and (fw & 1) and (dma_open[0] or d0_pending):
            fault("USC_DESCHED_LIVE_WF_COLLISION", "CTRL.NOP fw=1 inside an open D0 batch", inst.pc)
        if family == "COND" and d0_pending:
            fault("USC_D0_PENDING_BEFORE_COND", "Pending D0 fence must drain before ISA_COND", inst.pc)

        limit = min(profile.max_slot_regs, 3 if savl_reserved else 4)
        if family == "CTRL":
            if fw:
                for i in range(16):
                    slot_ctrl_fence[i] &= ~fw
            if op in (CtrlOp.LIMM, CtrlOp.LAPC, CtrlOp.SAVL, CtrlOp.BRLT) or (
                op in (CtrlOp.BR, CtrlOp.BA) and fields.get("link")
            ):
                dst_sl = int(fields["dst"])
                if op == CtrlOp.SAVL:
                    savl_reserved = True
                    limit = min(profile.max_slot_regs, 3)
                if enforce_slot_regs and not (0 <= dst_sl < limit):
                    fault("USC_SLOT_REG_OOB", f"SLOT write sl{dst_sl} exceeds sl0..sl{limit - 1}", inst.pc)
                if 0 <= dst_sl < 16 and slot_ctrl_fence[dst_sl] != 0:
                    fault(
                        "USC_SLOT_CTRL_FENCE_HAZARD",
                        f"CTRL.{CtrlOp(op).name} writes sl{dst_sl} while slot_ctrl_fence[{dst_sl}]=0x{slot_ctrl_fence[dst_sl]:x}",
                        inst.pc,
                    )
        else:
            is_d0 = (family in ("SMP", "TAP", "EMI", "PSB_WR", "PSB_RD") and int(fields.get("sf", 2)) == 1) or (
                family == "DMA" and int(fields.get("sf", 0)) == 1
            )
            prod_wf = 0 if (family == "COND" or is_d0) else (fset & 0x3)
            wait_wf = fw & 0x3
            if wait_wf:
                for i in range(16):
                    if slot_ctrl_fence[i] & wait_wf:
                        slot_ctrl_fence[i] = (slot_ctrl_fence[i] & ~wait_wf) | prod_wf
            for s_idx in _collect_slot_indices(fields):
                if enforce_slot_regs and not (0 <= s_idx < limit):
                    fault("USC_SLOT_REG_OOB", f"SLOT operand sl{s_idx} exceeds sl0..sl{limit - 1}", inst.pc)
                if prod_wf and 0 <= s_idx < 16:
                    slot_ctrl_fence[s_idx] |= prod_wf

        # The inline wait drains its counters before the instruction issues.
        waited_on_load = False
        for counter in range(2):
            if fw & (1 << counter):
                wait_depth[counter] = 0
            if idf or fw & (1 << counter):
                waited_on_load |= dma_open[counter]
                dma_open[counter] = False
        histogram["dma_ld_waits"] += waited_on_load

        if (ctrl_nop and (fset & 1)) or idf:
            d0_pending = False
        elif (family in ("SMP", "TAP") and int(fields.get("sf", 2)) == 1) or (
            family in ("EMI", "PSB_WR", "PSB_RD") and int(fields.get("sf", 2)) == 1 and (fset & 1)
        ) or (family == "DMA" and int(fields.get("sf", 0)) == 1):
            d0_pending = True

        # DMA load batches and execution fences use the same two counters.
        if fset in (1, 2):
            counter = fset - 1
            if dma_ld:
                dma_open[counter] = True
            elif family != "DMA":
                wait_depth[counter] += 1
                if wait_depth[counter] > profile.max_wait_fence_depth:
                    fault("USC_WF_COUNTER_OVERFLOW", f"W{counter} reached depth {wait_depth[counter]}", inst.pc)
            if profile.forbid_counter_collision and dma_open[counter] and wait_depth[counter]:
                fault("USC_DESCHED_LIVE_WF_COLLISION", f"D{counter} and W{counter} share counter {counter}", inst.pc)

    prefer_fp16 = profile.prefer_fp16_over_int8_dot or (
        profile.gpu_gops_int8_dot4x8 is not None
        and profile.gpu_gflops is not None
        and profile.gpu_gops_int8_dot4x8 < profile.gpu_gflops
    )
    advisories = []
    if prefer_fp16 and histogram["dot8_count"]:
        advisories.append(Diagnostic(
            "CXTP_DOT8_SUBOPTIMAL", "warning",
            "Prefer packed F16X2 dequantization over DOT8 for this architecture profile.",
        ).to_dict())
    result = {
        "arch": profile.name,
        "pass": not diagnostics,
        "diagnostics": [item.to_dict() for item in diagnostics],
        "advisories": advisories,
        "histogram": histogram,
    }
    if overlay_list:
        result.update(
            selected_opp_mhz=opp["gpu_freq_mhz"] if opp else None,
            opp_policy=opp_policy,
            precision_recommendation="fp16_dequant" if prefer_fp16 else "int8_dot",
            est_watts=opp["gpu_watts"] if opp else profile.gpu_watts,
        )
    return result
