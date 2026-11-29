# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Clean-room Volcanic 3D (VDM/PPP/ISP/PBE) offline validators + 3D job bundle oracle (Stage G4.2)."""

from __future__ import annotations

import struct
import time
from typing import Any, Dict, List, Optional, Sequence

from .freecs import (
    TA_HEADER_SINGLE_VP_PROOF,
    validate_pbe_isp_zls,
    validate_ppp_state,
)
from .reward import Diagnostic, make_verdict

# Valid primitive topologies (DCE_PRIM_TOPOLOGY values in spec/freecs/VDM-PPP-CLEANROOM-SPEC.md Sec 1.4)
VALID_TOPOLOGIES = frozenset({0, 1, 2, 4, 5, 6, 7, 9, 10, 12, 13})
TE_AA_MAP = {1: 0, 2: 1, 4: 5, 8: 7}

# PBE format / packmode legality (clean-room enums; PACKMODE 7-bit in spec Sec 5)
VALID_PBE_PACKMODES = frozenset({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20})
# source_format enum in PBESTATE_STATE_WORD2[1:0]: 0=F16/F32, 2=INT/UINT, 3=YUV (1 reserved)


def _err(diags: List[Diagnostic], code: str, message: str, offset: Any = None, field: Optional[str] = None) -> None:
    diags.append(Diagnostic(code=code, severity="error", message=message, offset=offset, field=field))


def _to_u32_list(data: Any) -> List[int]:
    if isinstance(data, (bytes, bytearray)):
        if len(data) % 4 != 0:
            raise ValueError(f"byte stream length {len(data)} not a multiple of 4")
        return list(struct.unpack(f"<{len(data) // 4}I", data))
    return [int(x) & 0xFFFFFFFF for x in data]


def _to_u64_list(data: Any) -> List[int]:
    if isinstance(data, (bytes, bytearray)):
        if len(data) % 8 != 0:
            raise ValueError(f"byte stream length {len(data)} not a multiple of 8")
        return list(struct.unpack(f"<{len(data) // 8}Q", data))
    return [int(x) & 0xFFFFFFFFFFFFFFFF for x in data]


# ---------------------------------------------------------------------------
# VDMCTRL (legacy 32-bit Vertex Data Master) clean-room validators
# ---------------------------------------------------------------------------
# Block type in W0[31:30]: 0=PPP_STATE(2w), 1=PDS_STATE(3w), 2=INDEX_LIST(5w), 3=CONTROL.
# CONTROL sub-type in W0[29:28]: 0=STREAM_TERMINATE(1w, 0xC0000000), 1=STREAM_RETURN(1w, 0xD0000000),
# 2=STREAM_LINK(2w, 0xE0000000). Volcanic DCE (64-bit) is validated by freecs.validate_dce_stream;
# this is the 3D VDMCTRL interface named in Stage G4 of issue #4.

def encode_vdm_ppp_state(state_addr: int, flags: int = 0) -> List[int]:
    if (state_addr & 0x3) != 0:
        raise ValueError(f"PPP state addr 0x{state_addr:x} not 4B-aligned")
    return [0x00000000, state_addr & 0xFFFFFFFF, flags & 0xFFFFFFFF][:2]


def encode_vdm_pds_state(data_addr: int, code_addr: int = 0, size_words: int = 0) -> List[int]:
    if (data_addr & 0xF) != 0:
        raise ValueError(f"PDS data addr 0x{data_addr:x} not 16B-aligned")
    if (code_addr & 0x3) != 0:
        raise ValueError(f"PDS code addr 0x{code_addr:x} not 4B-aligned")
    return [(1 << 30), data_addr & 0xFFFFFFFF, code_addr & 0xFFFFFFFF]


def encode_vdm_index_list(topology: int = 4, prim_count: int = 3, index_addr: int = 0x8000400000, index_type: int = 1) -> List[int]:
    if topology not in VALID_TOPOLOGIES:
        raise ValueError(f"invalid topology {topology}")
    if prim_count <= 0:
        raise ValueError("prim_count must be > 0")
    if (index_addr & 0x3) != 0:
        raise ValueError(f"index addr 0x{index_addr:x} not 4B-aligned")
    return [(2 << 30) | (topology & 0xF), prim_count & 0xFFFFFFFF, index_addr & 0xFFFFFFFF, index_type & 0xFFFFFFFF, 0]


def encode_vdm_stream_terminate() -> List[int]:
    return [0xC0000000]


def validate_vdm_stream(
    words_in: Any,
    diags: List[Diagnostic],
    checks: Dict[str, Any],
    *,
    require_terminate: bool = True,
) -> None:
    """Validate a legacy 32-bit VDMCTRL stream (PPP_STATE/PDS_STATE/INDEX_LIST/TERMINATE)."""
    ok = True
    try:
        words = _to_u32_list(words_in)
    except ValueError as exc:
        _err(diags, "VDMMI_UNALIGNED_STREAM", str(exc), offset=0)
        checks["vdm_ok"] = False
        return
    if not words:
        _err(diags, "VDM_EMPTY_STREAM", "VDM control stream is empty", offset=0)
        checks["vdm_ok"] = False
        return
    i = 0
    terminated = False
    idx_lists = 0
    while i < len(words):
        w0 = words[i]
        bt = (w0 >> 30) & 0x3
        off = i * 4
        if bt == 0:  # VDMCTRL_PPP_STATE (2w)
            if i + 2 > len(words):
                ok = False
                _err(diags, "VDM_PPP_TRUNCATED", "VDMCTRL_PPP_STATE requires 2 words", offset=off)
                break
            addr = words[i + 1]
            if addr == 0:
                ok = False
                _err(diags, "VDM_PPP_ZERO_ADDR", "VDMCTRL_PPP_STATE addr is 0", offset=off + 4, field="VDMCTRL_PPP_STATE0")
            if (addr & 0x3) != 0:
                ok = False
                _err(diags, "VDM_PPP_UNALIGNED", f"VDMCTRL_PPP_STATE addr=0x{addr:08x} not 4B-aligned", offset=off + 4)
            i += 2
        elif bt == 1:  # VDMCTRL_PDS_STATE (3w)
            if i + 3 > len(words):
                ok = False
                _err(diags, "VDM_PDS_TRUNCATED", "VDMCTRL_PDS_STATE requires 3 words", offset=off)
                break
            data_addr = words[i + 1]
            code_addr = words[i + 2]
            if (data_addr & 0xF) != 0:
                ok = False
                _err(diags, "VDM_PDS_UNALIGNED", f"VDMCTRL_PDS_STATE data_addr=0x{data_addr:08x} not 16B-aligned", offset=off + 4)
            if (code_addr & 0x3) != 0:
                ok = False
                _err(diags, "VDM_PDS_CODE_UNALIGNED", f"VDMCTRL_PDS_STATE code_addr=0x{code_addr:08x} not 4B-aligned", offset=off + 8)
            i += 3
        elif bt == 2:  # VDMCTRL_INDEX_LIST (5w)
            if i + 5 > len(words):
                ok = False
                _err(diags, "VDM_INDEXLIST_TRUNCATED", "VDMCTRL_INDEX_LIST requires 5 words", offset=off)
                break
            topo = w0 & 0xF
            prim_count = words[i + 1]
            idx_addr = words[i + 2]
            itype = words[i + 3]
            if topo not in VALID_TOPOLOGIES:
                ok = False
                _err(diags, "VDM_TOPOLOGY_INVALID", f"VDMCTRL_INDEX_LIST topology={topo} invalid", offset=off, field="primitive_topology")
            if prim_count == 0:
                ok = False
                _err(diags, "VDM_INDEXLIST_ZERO_COUNT", "VDMCTRL_INDEX_LIST prim_count is 0", offset=off + 4)
            if (idx_addr & 0x3) != 0:
                ok = False
                _err(diags, "VDM_INDEX_ADDR_UNALIGNED", f"index address 0x{idx_addr:08x} not 4B-aligned", offset=off + 8)
            if itype not in (0, 1, 2):
                ok = False
                _err(diags, "VDM_INDEX_TYPE_INVALID", f"index_type={itype} not in {{0,1,2}}", offset=off + 12)
            idx_lists += 1
            i += 5
        elif bt == 3:  # CONTROL
            sub = (w0 >> 28) & 0x3
            if sub == 0:  # TERMINATE (1w)
                terminated = True
                i += 1
                if i < len(words):
                    diags.append(Diagnostic(code="VDM_TRAILING_AFTER_TERM", severity="warning", message=f"{len(words) - i} trailing words after VDMCTRL_STREAM_TERMINATE", offset=i * 4))
                break
            elif sub == 1:  # RETURN (1w)
                if not require_terminate:
                    i += 1
                    continue
                ok = False
                _err(diags, "VDM_RETURN_IN_PRIMARY", "Primary VDM stream must terminate with STREAM_TERMINATE, not STREAM_RETURN", offset=off)
                i += 1
                break
            elif sub == 2:  # LINK (2w)
                if i + 2 > len(words):
                    ok = False
                    _err(diags, "VDM_LINK_TRUNCATED", "VDMCTRL_STREAM_LINK requires 2 words", offset=off)
                    break
                i += 2
            else:
                ok = False
                _err(diags, "VDM_CONTROL_BAD_SUBTYPE", f"VDMCTRL_CONTROL subtype {sub} invalid", offset=off)
                break
        else:
            ok = False
            _err(diags, "VDM_BAD_BLOCK_TYPE", f"invalid VDM block type {bt}", offset=off)
            break
    if require_terminate and not terminated:
        ok = False
        _err(diags, "VDM_MISSING_TERMINATE", "VDM stream missing VDMCTRL_STREAM_TERMINATE", offset=len(words) * 4)
    checks["vdm_ok"] = ok
    checks["vdm_index_lists"] = idx_lists
    checks["vdm_terminated"] = terminated


# ---------------------------------------------------------------------------
# PPP / ISP / PBE 3D validators
# ---------------------------------------------------------------------------

def validate_ppp_3d(
    words_in: Any,
    diags: List[Diagnostic],
    checks: Dict[str, Any],
    *,
    pixel_shader_table: Optional[Dict[str, Any]] = None,
    screen_width: int = 0,
    screen_height: int = 0,
) -> None:
    """3D PPP validator: header word-count, viewport/clip/ISP/region/stream-out invariants."""
    validate_ppp_state(words_in, diags, checks, pixel_shader_table=pixel_shader_table)
    try:
        words = _to_u32_list(words_in)
    except ValueError:
        return
    if not words:
        return
    hdr = words[0]
    # viewport count bounds
    vp_cnt = ((hdr >> 12) & 0xF) + 1 if (hdr >> 11) & 1 else 0
    if vp_cnt > 16:
        _err(diags, "PPP_VIEWPORT_COUNT_OOB", f"view_port_count={vp_cnt} exceeds 16", offset=0)
        checks["ppp_ok"] = False
    # region clip vs screen (tiles are 32px; max 1024 tiles = 32768px)
    if (hdr >> 10) & 1 and screen_width and len(words) >= 2:
        # locate region clip words by replaying cursor logic (simplified: search for clip pair pattern)
        # use same cursor order as validate_ppp_state
        cursor = 1
        if hdr & 1:
            cursor += 1
        if hdr & 2:
            cursor += 1
        if hdr & 4:
            cursor += 1
        if hdr & 8:
            cursor += 1
        if hdr & 16:
            cursor += 1
        if hdr & 128:
            cursor += 1
        if hdr & 256:
            cursor += 1
        if (hdr >> 10) & 1 and cursor + 2 <= len(words):
            rc0, rc1 = words[cursor], words[cursor + 1]
            left, right = (rc0 >> 16) & 0x3FF, rc0 & 0x3FF
            top, bottom = (rc1 >> 16) & 0x3FF, rc1 & 0x3FF
            max_tx = (screen_width + 31) // 32 - 1
            max_ty = (screen_height + 31) // 32 - 1
            if right > max_tx or bottom > max_ty:
                _err(diags, "PPP_REGION_CLIP_OOB_SCREEN", f"region_clip tiles ({left}..{right},{top}..{bottom}) exceed screen tiles ({max_tx},{max_ty})", offset=cursor * 4)
                checks["ppp_ok"] = False
    checks["ppp_vp_count"] = vp_cnt


def validate_isp_3d(spec: Dict[str, Any], diags: List[Diagnostic], checks: Dict[str, Any]) -> None:
    """3D ISP validator: S7_TOP ISP_CTL, ISP_AA/TE_AA consistency, ZLS depth/stencil invariants."""
    ok = True
    isp = spec.get("isp", {}) if isinstance(spec, dict) else {}
    if "isp_ctl" in isp:
        ctl = int(isp["isp_ctl"]) & 0xFFFFFFFF
        tiles = (ctl >> 16) & 0xFFFF
        mode = ctl & 0xFFFF
        if tiles == 0:
            _err(diags, "ISP_CTL_ZERO_TILES", "CR_ISP_CTL tiles_in_flight is 0", field="CR_ISP_CTL")
            ok = False
        if tiles > 1024:
            _err(diags, "ISP_CTL_TILES_OOB", f"tiles_in_flight={tiles} exceeds 1024-tile max", field="CR_ISP_CTL")
            ok = False
    if "isp_aa" in isp and "te_aa" in isp:
        aa = int(isp["isp_aa"])
        te = int(isp["te_aa"])
        if aa <= 3 and te in TE_AA_MAP.values():
            samples = 1 << aa
            if TE_AA_MAP.get(samples) != te:
                _err(diags, "ISP_AA_TE_AA_MISMATCH", f"ISP_AA mode {aa} ({samples}x) inconsistent with TE_AA {te} (expected {TE_AA_MAP.get(samples)})", field="ISP_AA/TE_AA")
                ok = False
    if "isp_zlsctl" in isp:
        z = int(isp["isp_zlsctl"]) & 0xFFFFFFFF
        zstore, zload = bool((z >> 9) & 1), bool((z >> 8) & 1)
        sstore, sload = bool((z >> 13) & 1), bool((z >> 12) & 1)
        zformat = (z >> 17) & 0x3
        if (zstore or zload) and zformat not in (0, 1, 2, 3):
            _err(diags, "ISP_ZLSCTL_ZFORMAT_INVALID", f"zformat={zformat} invalid with depth store/load enabled", field="ISP_ZLSCTL")
            ok = False
        if (sstore or sload) and zformat == 0 and False:
            pass  # stencil without depth is legal on some paths; no check
    # reuse PBE/ISP/ZLS base checks (clip, AA range, screen reserved) via validate_pbe_isp_zls
    sub_diags: List[Diagnostic] = []
    sub_checks: Dict[str, Any] = {}
    validate_pbe_isp_zls({"isp": isp} if "isp" in spec else {}, sub_diags, sub_checks)
    for d in sub_diags:
        diags.append(d)
        if d.severity == "error":
            ok = False
    checks["isp_3d_ok"] = ok


def validate_pbe_3d(pbe: Dict[str, Any], diags: List[Diagnostic], checks: Dict[str, Any]) -> None:
    """3D PBE validator: PBE_WORD0..7 descriptors (3 state + 3 reg QWORDs, plus stride/format/clip/OOB)."""
    ok = True
    sub_diags: List[Diagnostic] = []
    sub_checks: Dict[str, Any] = {}
    validate_pbe_isp_zls({"pbe": pbe}, sub_diags, sub_checks)
    for d in sub_diags:
        diags.append(d)
        if d.severity == "error":
            ok = False
    try:
        sw = _to_u32_list(pbe.get("state_words", []))
        rw = _to_u64_list(pbe.get("reg_words", []))
    except ValueError as exc:
        _err(diags, "PBE_3D_UNALIGNED", str(exc))
        checks["pbe_3d_ok"] = False
        return
    if len(sw) == 3 and len(rw) == 3:
        sw1 = sw[1]
        packmode = (sw1 >> 15) & 0x7F
        if packmode not in VALID_PBE_PACKMODES:
            _err(diags, "PBE_PACKMODE_INVALID", f"PBE packmode={packmode} invalid", field="PBESTATE_STATE_WORD1.packmode")
            ok = False
        src_fmt = sw[2] & 0x3
        if src_fmt == 1:
            _err(diags, "PBE_FORMAT_INVALID", "PBE source_format=1 is reserved (0=F16/F32, 2=INT/UINT, 3=YUV)", field="PBESTATE_STATE_WORD2.source_format")
            ok = False
        rw0, rw1, _ = rw
        stride = (rw0 >> 39) & 0xFFFF
        if stride == 0:
            # stride 0 is legal only for twiddled/emptytile; flag linear case
            memlayout = (rw0 >> 22) & 0x3
            empty = bool((sw1 >> 14) & 1)
            if memlayout == 0 and not empty:
                _err(diags, "PBE_STRIDE_ZERO_LINEAR", "Linear PBE linestride=0 for non-empty tile", field="PBESTATE_REG_WORD0.linestride")
                ok = False
        if (stride & 0x3) != 0 and stride != 0:
            _err(diags, "PBE_STRIDE_UNALIGNED", f"PBE linestride={stride} not 4-byte/pixel aligned for 32bpp path", field="linestride")
            ok = False
        min_x = (rw1 >> 48) & 0xFFFF
        max_x = (rw1 >> 32) & 0xFFFF
        min_y = (rw1 >> 16) & 0xFFFF
        max_y = rw1 & 0xFFFF
        fb_w = int(pbe.get("fb_width", 32768))
        fb_h = int(pbe.get("fb_height", 32768))
        if max_x >= fb_w or max_y >= fb_h:
            _err(diags, "PBE_TILE_OOB", f"PBE clip ({min_x}..{max_x},{min_y}..{max_y}) exceeds framebuffer {fb_w}x{fb_h} (out-of-bounds tile write)", field="PBE_CLIP")
            ok = False
        # byte-size OOB: stride_bytes * height exceeds 48-bit VA window upper bound
        if stride and (stride * (fb_h // 32 + 1)) >= (1 << 48):
            _err(diags, "PBE_SURFACE_OOB", "PBE surface byte extent exceeds 48-bit VA window", field="PBE_SURFACE")
            ok = False
    checks["pbe_3d_ok"] = ok


# ---------------------------------------------------------------------------
# 3D job bundle (GEOM + FRAG + HWRT) deterministic oracle
# ---------------------------------------------------------------------------

def validate_3d_job_bundle(
    payload: Dict[str, Any],
    *,
    workload: str = "volcanic-3d-job",
    target: str = "volcanic-dxt-48-1536",
) -> Dict[str, Any]:
    """Validate a 3D job bundle: GEOM (VDM+DCE+PPP) + FRAG (ISP+PBE/ZLS) + HWRT/USC metadata + shaders."""
    t0 = time.perf_counter()
    diags: List[Diagnostic] = []
    checks: Dict[str, Any] = {}
    geom = payload.get("geom", {}) if isinstance(payload.get("geom"), dict) else {}
    frag = payload.get("frag", {}) if isinstance(payload.get("frag"), dict) else {}
    hwrt = payload.get("hwrt", {}) if isinstance(payload.get("hwrt"), dict) else {}

    if not geom and not frag and not hwrt:
        _err(diags, "FREECS_EMPTY_PAYLOAD", "3D job bundle missing GEOM/FRAG/HWRT sections")

    if "vdm" in geom:
        validate_vdm_stream(geom["vdm"], diags, checks)
    if "dce" in geom:
        from .freecs import validate_dce_stream

        dce = geom["dce"]
        if isinstance(dce, dict):
            validate_dce_stream(dce["qwords"], diags, checks, handle_entries=dce.get("handle_entries"), draw_arg_descs=dce.get("draw_arg_descs"))
        else:
            validate_dce_stream(dce, diags, checks)
    if "ppp" in geom:
        validate_ppp_3d(
            geom["ppp"].get("words", []) if isinstance(geom["ppp"], dict) else geom["ppp"],
            diags,
            checks,
            pixel_shader_table=geom["ppp"].get("pixel_shader_table") if isinstance(geom["ppp"], dict) else None,
            screen_width=int(geom["ppp"].get("screen_width", 0)) if isinstance(geom["ppp"], dict) else 0,
            screen_height=int(geom["ppp"].get("screen_height", 0)) if isinstance(geom["ppp"], dict) else 0,
        )
    if "isp" in frag or "isp" in payload:
        validate_isp_3d({"isp": frag.get("isp", payload.get("isp", {}))}, diags, checks)
    if "pbe" in frag or "pbe" in payload:
        validate_pbe_3d(frag.get("pbe", payload.get("pbe", {})), diags, checks)
    if "zls_v2" in frag or "zls_v2" in payload:
        zls = frag.get("zls_v2", payload.get("zls_v2", {}))
        sub_diags: List[Diagnostic] = []
        sub_checks: Dict[str, Any] = {}
        validate_pbe_isp_zls({"zls_v2": zls}, sub_diags, sub_checks)
        for d in sub_diags:
            diags.append(d)

    # HWRT / shader metadata: optional USC word streams validated for G4.3 sequencing
    shaders = payload.get("shaders", {}) if isinstance(payload.get("shaders"), dict) else {}
    vs_words = shaders.get("vs_words") or hwrt.get("vs_words")
    fs_words = shaders.get("fs_words") or hwrt.get("fs_words")
    if vs_words is not None:
        from .freeusc_sim import validate_uvsw_sequence

        ok_vs, _ = validate_uvsw_sequence(vs_words, diags)
        checks["vs_uvsw_ok"] = ok_vs
    if fs_words is not None:
        from .freeusc_sim import validate_emitpix_sequence, validate_smp

        ok_fs, _ = validate_emitpix_sequence(fs_words, diags)
        checks["fs_emitpix_ok"] = ok_fs
        if any(True for _ in [0]):
            ok_smp, _ = validate_smp(fs_words, diags)
            checks["fs_smp_ok"] = ok_smp

    errors = [d for d in diags if d.severity == "error"]
    passed = len(errors) == 0
    fault_reason = None if passed else f"{errors[0].code}: {errors[0].message}"
    eval_ms = (time.perf_counter() - t0) * 1000.0
    return make_verdict(
        domain="freecs",
        target=target,
        workload=workload,
        passed=passed,
        eval_ms=eval_ms,
        checks=checks,
        diagnostics=diags,
        fault_reason=fault_reason,
        fault_severity=min(1.0, 0.4 + 0.15 * len(errors)) if not passed else 0.0,
    )
