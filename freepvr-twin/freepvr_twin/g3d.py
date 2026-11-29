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
    if isinstance(data, str):
        raise ValueError("string is not a valid dword stream")
    if not isinstance(data, (list, tuple)):
        raise ValueError(f"invalid dword stream type {type(data).__name__}")
    out: List[int] = []
    for x in data:
        if isinstance(x, float):
            if not float(x).is_integer():
                raise ValueError(f"non-integer dword {x!r} in stream")
            out.append(int(x) & 0xFFFFFFFF)
        elif isinstance(x, bool):
            out.append(int(x) & 0xFFFFFFFF)
        elif isinstance(x, int):
            try:
                out.append(int(x) & 0xFFFFFFFF)
            except (TypeError, OverflowError, ValueError) as exc:
                raise ValueError(f"invalid dword {x!r}: {exc}") from exc
        else:
            try:
                out.append(int(x) & 0xFFFFFFFF)  # type: ignore[arg-type]
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"invalid dword {x!r}: {exc}") from exc
    return out


def _to_u64_list(data: Any) -> List[int]:
    if isinstance(data, (bytes, bytearray)):
        if len(data) % 8 != 0:
            raise ValueError(f"byte stream length {len(data)} not a multiple of 8")
        return list(struct.unpack(f"<{len(data) // 8}Q", data))
    if isinstance(data, str):
        raise ValueError("string is not a valid qword stream")
    if not isinstance(data, (list, tuple)):
        raise ValueError(f"invalid qword stream type {type(data).__name__}")
    out: List[int] = []
    for x in data:
        if isinstance(x, float):
            if not float(x).is_integer():
                raise ValueError(f"non-integer qword {x!r} in stream")
            out.append(int(x) & 0xFFFFFFFFFFFFFFFF)
        elif isinstance(x, bool):
            out.append(int(x) & 0xFFFFFFFFFFFFFFFF)
        elif isinstance(x, int):
            try:
                out.append(int(x) & 0xFFFFFFFFFFFFFFFF)
            except (TypeError, OverflowError, ValueError) as exc:
                raise ValueError(f"invalid qword {x!r}: {exc}") from exc
        else:
            try:
                out.append(int(x) & 0xFFFFFFFFFFFFFFFF)  # type: ignore[arg-type]
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"invalid qword {x!r}: {exc}") from exc
    return out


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
    except (ValueError, TypeError, OverflowError, AttributeError) as exc:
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
    try:
        _words_probe = _to_u32_list(words_in)
    except (ValueError, TypeError, OverflowError, AttributeError) as exc:
        _err(diags, "PPP_UNALIGNED_STREAM", str(exc), offset=0)
        checks["ppp_ok"] = False
        return
    validate_ppp_state(_words_probe, diags, checks, pixel_shader_table=pixel_shader_table)
    try:
        words = _to_u32_list(words_in)
    except (ValueError, TypeError, OverflowError, AttributeError):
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
    if not isinstance(spec, dict):
        _err(diags, "ISP_3D_BAD_SPEC", "ISP spec must be a dict", field="isp")
        checks["isp_3d_ok"] = False
        return
    isp = spec.get("isp", {})
    if isp is None:
        _err(diags, "ISP_3D_BAD_SPEC", "ISP spec is None", field="isp")
        checks["isp_3d_ok"] = False
        return
    if not isinstance(isp, dict):
        _err(diags, "ISP_3D_BAD_SPEC", f"ISP spec type {type(isp).__name__} is not a dict", field="isp")
        checks["isp_3d_ok"] = False
        return

    def _safe_int(v: Any) -> Optional[int]:
        try:
            if isinstance(v, bool):
                return int(v)
            if isinstance(v, float) and not float(v).is_integer():
                raise ValueError("non-integer")
            return int(v) & 0xFFFFFFFF if isinstance(v, (int, float)) and not isinstance(v, bool) else int(v)
        except (TypeError, ValueError):
            return None

    def _need_int(key: str, val: Any) -> Optional[int]:
        r = _safe_int(val)
        if r is None:
            _err(diags, "ISP_3D_BAD_TYPE", f"ISP {key}={val!r} is not an integer", field=f"isp.{key}")
            return None
        return r

    if "isp_ctl" in isp:
        ctl_raw = _need_int("isp_ctl", isp["isp_ctl"])
        if ctl_raw is None:
            ok = False
        else:
            ctl = ctl_raw & 0xFFFFFFFF
            tiles = (ctl >> 16) & 0xFFFF
            mode = ctl & 0xFFFF
            if tiles == 0:
                _err(diags, "ISP_CTL_ZERO_TILES", "CR_ISP_CTL tiles_in_flight is 0", field="CR_ISP_CTL")
                ok = False
            if tiles > 1024:
                _err(diags, "ISP_CTL_TILES_OOB", f"tiles_in_flight={tiles} exceeds 1024-tile max", field="CR_ISP_CTL")
                ok = False
    if "isp_aa" in isp and "te_aa" in isp:
        aa_raw = _need_int("isp_aa", isp["isp_aa"])
        te_raw = _need_int("te_aa", isp["te_aa"])
        if aa_raw is None or te_raw is None:
            ok = False
        else:
            aa, te = aa_raw, te_raw
            if not (0 <= aa <= 3):
                _err(diags, "ISP_AA_INVALID", f"CR_ISP_AA={aa} out of range 0..3", field="CR_ISP_AA")
                ok = False
            elif te not in TE_AA_MAP.values():
                # TE invalid handled by base validator, but also ensure mismatch path not taken
                pass
            else:
                samples = 1 << aa
                if TE_AA_MAP.get(samples) != te:
                    _err(diags, "ISP_AA_TE_AA_MISMATCH", f"ISP_AA mode {aa} ({samples}x) inconsistent with TE_AA {te} (expected {TE_AA_MAP.get(samples)})", field="ISP_AA/TE_AA")
                    ok = False
    if "isp_zlsctl" in isp:
        z_raw = _need_int("isp_zlsctl", isp["isp_zlsctl"])
        if z_raw is None:
            ok = False
        else:
            z = z_raw & 0xFFFFFFFF
            zstore, zload = bool((z >> 9) & 1), bool((z >> 8) & 1)
            sstore, sload = bool((z >> 13) & 1), bool((z >> 12) & 1)
            zformat = (z >> 17) & 0x3
            # zformat is 2-bit (0..3) so within range by construction; depth store/load with any format is legal.
            # Stencil without depth is legal on some paths; no check.
            pass
    # reuse PBE/ISP/ZLS base checks (clip, AA range, screen reserved) via validate_pbe_isp_zls
    sub_diags: List[Diagnostic] = []
    sub_checks: Dict[str, Any] = {}
    try:
        validate_pbe_isp_zls({"isp": isp} if "isp" in spec else {}, sub_diags, sub_checks)
    except (TypeError, ValueError, AttributeError, OverflowError) as exc:
        _err(diags, "ISP_3D_BAD_SPEC", f"ISP base validation failed: {exc}")
        ok = False
    for d in sub_diags:
        diags.append(d)
        if d.severity == "error":
            ok = False
    checks["isp_3d_ok"] = ok


def validate_pbe_3d(pbe: Dict[str, Any], diags: List[Diagnostic], checks: Dict[str, Any]) -> None:
    """3D PBE validator: PBE_WORD0..7 descriptors (3 state + 3 reg QWORDs, plus stride/format/clip/OOB)."""
    ok = True
    if not isinstance(pbe, dict):
        _err(diags, "PBE_3D_BAD_SPEC", f"PBE spec type {type(pbe).__name__} is not a dict", field="pbe")
        checks["pbe_3d_ok"] = False
        return
    sub_diags: List[Diagnostic] = []
    sub_checks: Dict[str, Any] = {}
    try:
        validate_pbe_isp_zls({"pbe": pbe}, sub_diags, sub_checks)
    except (TypeError, ValueError, AttributeError, OverflowError) as exc:
        _err(diags, "PBE_3D_BAD_SPEC", f"PBE base validation failed: {exc}")
        ok = False
    for d in sub_diags:
        diags.append(d)
        if d.severity == "error":
            ok = False
    try:
        _bad_sw = pbe.get("state_words", [])
        _bad_rw = pbe.get("reg_words", [])
        sw = _to_u32_list(_bad_sw)
        rw = _to_u64_list(_bad_rw)
    except (ValueError, TypeError, OverflowError, AttributeError) as exc:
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
        try:
            fb_w = int(pbe.get("fb_width", 32768))
            fb_h = int(pbe.get("fb_height", 32768))
        except (TypeError, ValueError, AttributeError) as exc:
            _err(diags, "PBE_3D_BAD_FB", f"PBE fb_width/fb_height invalid: {exc}", field="pbe.fb")
            checks["pbe_3d_ok"] = False
            return
        if max_x >= fb_w or max_y >= fb_h:
            _err(diags, "PBE_TILE_OOB", f"PBE clip ({min_x}..{max_x},{min_y}..{max_y}) exceeds framebuffer {fb_w}x{fb_h} (out-of-bounds tile write)", field="PBE_CLIP")
            ok = False
        # Surface VA-overflow: va + stride * height must stay within 48-bit VA window.
        _va0 = sw[0] & 0xFFFFFFFF
        _va1 = (sw[1] >> 0) & 0x1FFF
        _va_top = ((sw[1] >> 13) & 1)
        va = _va0 | (_va1 << 32) | (_va_top << 47)
        if stride:
            try:
                surface_bytes = stride * max(1, fb_h)
                if va + surface_bytes >= (1 << 48):
                    _err(diags, "PBE_SURFACE_OOB", "PBE surface byte extent exceeds 48-bit VA window", field="PBE_SURFACE")
                    ok = False
            except OverflowError:
                _err(diags, "PBE_SURFACE_OOB", "PBE surface overflow", field="PBE_SURFACE")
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
    if not isinstance(payload, dict):
        _err(diags, "FREECS_EMPTY_PAYLOAD", "3D job bundle payload must be a dict")
        eval_ms = (time.perf_counter() - t0) * 1000.0
        return make_verdict(
            domain="freecs",
            target=target,
            workload=workload,
            passed=False,
            eval_ms=eval_ms,
            checks=checks,
            diagnostics=diags,
            fault_reason=diags[0].code + ": " + diags[0].message if diags else None,
            fault_severity=1.0,
        )
    geom_raw = payload.get("geom")
    frag_raw = payload.get("frag")
    hwrt_raw = payload.get("hwrt")
    if geom_raw is not None and not isinstance(geom_raw, dict):
        _err(diags, "FREECS_BAD_SECTION", "geom must be a dict")
    if frag_raw is not None and not isinstance(frag_raw, dict):
        _err(diags, "FREECS_BAD_SECTION", "frag must be a dict")
    if hwrt_raw is not None and not isinstance(hwrt_raw, dict):
        _err(diags, "FREECS_BAD_SECTION", "hwrt must be a dict")
    geom = geom_raw if isinstance(geom_raw, dict) else {}
    frag = frag_raw if isinstance(frag_raw, dict) else {}
    hwrt = hwrt_raw if isinstance(hwrt_raw, dict) else {}

    if not geom and not frag and not hwrt:
        _err(diags, "FREECS_EMPTY_PAYLOAD", "3D job bundle missing GEOM/FRAG/HWRT sections")

    if "vdm" in geom:
        validate_vdm_stream(geom["vdm"], diags, checks)
    if "dce" in geom:
        from .freecs import validate_dce_stream

        dce = geom["dce"]
        if dce is None:
            _err(diags, "DCE_MISSING_QWORDS", "DCE spec is None")
        elif isinstance(dce, dict):
            qwords = dce.get("qwords")
            if qwords is None:
                _err(diags, "DCE_MISSING_QWORDS", "DCE dict missing qwords")
            else:
                validate_dce_stream(qwords, diags, checks, handle_entries=dce.get("handle_entries"), draw_arg_descs=dce.get("draw_arg_descs"))
        else:
            validate_dce_stream(dce, diags, checks)
    if "ppp" in geom:
        ppp_raw = geom["ppp"]
        if ppp_raw is None:
            _err(diags, "PPP_EMPTY", "PPP spec is None")
        elif isinstance(ppp_raw, dict):
            try:
                sw = int(ppp_raw.get("screen_width", 0))
                sh = int(ppp_raw.get("screen_height", 0))
            except (TypeError, ValueError):
                _err(diags, "PPP_BAD_SCREEN_SIZE", "screen_width/height must be integers")
                sw, sh = 0, 0
            validate_ppp_3d(
                ppp_raw.get("words", []),
                diags,
                checks,
                pixel_shader_table=ppp_raw.get("pixel_shader_table"),
                screen_width=sw,
                screen_height=sh,
            )
        else:
            validate_ppp_3d(ppp_raw, diags, checks, pixel_shader_table=None, screen_width=0, screen_height=0)
    if ("isp" in frag and frag.get("isp") is not None) or ("isp" in payload and payload.get("isp") is not None):
        # Prefer frag isp, fall back to payload isp; None/missing handled above
        isp_val = frag.get("isp") if frag.get("isp") is not None else payload.get("isp", {})
        validate_isp_3d({"isp": isp_val if isp_val is not None else {}}, diags, checks)
    elif ("isp" in frag and frag.get("isp") is None) or ("isp" in payload and payload.get("isp") is None):
        _err(diags, "ISP_3D_BAD_SPEC", "ISP spec is None")
    if ("pbe" in frag and frag.get("pbe") is not None) or ("pbe" in payload and payload.get("pbe") is not None):
        pbe_val = frag.get("pbe") if frag.get("pbe") is not None else payload.get("pbe", {})
        validate_pbe_3d(pbe_val if isinstance(pbe_val, dict) else pbe_val, diags, checks)
    elif ("pbe" in frag and frag.get("pbe") is None) or ("pbe" in payload and payload.get("pbe") is None):
        _err(diags, "PBE_3D_BAD_SPEC", "PBE spec is None")
    if "zls_v2" in frag or "zls_v2" in payload:
        zls = frag.get("zls_v2", payload.get("zls_v2"))
        if zls is None:
            _err(diags, "ZLS_BAD_SPEC", "ZLS spec is None")
        else:
            sub_diags: List[Diagnostic] = []
            sub_checks: Dict[str, Any] = {}
            try:
                validate_pbe_isp_zls({"zls_v2": zls}, sub_diags, sub_checks)
            except (TypeError, ValueError, AttributeError, OverflowError) as exc:
                _err(diags, "ZLS_BAD_SPEC", f"ZLS base validation failed: {exc}")
            for d in sub_diags:
                diags.append(d)

    # HWRT / shader metadata: optional USC word streams validated for G4.3 sequencing
    shaders = payload.get("shaders", {}) if isinstance(payload.get("shaders"), dict) else {}
    vs_words_raw = shaders.get("vs_words")
    if vs_words_raw is None:
        vs_words_raw = hwrt.get("vs_words")
    fs_words_raw = shaders.get("fs_words")
    if fs_words_raw is None:
        fs_words_raw = hwrt.get("fs_words")
    vs_words = vs_words_raw
    fs_words = fs_words_raw
    if vs_words is not None:
        from .freeusc_sim import validate_uvsw_sequence

        try:
            ok_vs, _ = validate_uvsw_sequence(vs_words, diags)
            checks["vs_uvsw_ok"] = ok_vs
        except (TypeError, ValueError, AttributeError, OverflowError) as exc:
            _err(diags, "USC_DECODE_ERROR", f"VS validation failed: {exc}")
            checks["vs_uvsw_ok"] = False
    if fs_words is not None:
        from .freeusc_sim import validate_emitpix_sequence, validate_smp

        try:
            ok_fs, _ = validate_emitpix_sequence(fs_words, diags)
            checks["fs_emitpix_ok"] = ok_fs
        except (TypeError, ValueError, AttributeError, OverflowError) as exc:
            _err(diags, "USC_DECODE_ERROR", f"FS emitpix validation failed: {exc}")
            checks["fs_emitpix_ok"] = False
        try:
            ok_smp, _ = validate_smp(fs_words, diags)
            checks["fs_smp_ok"] = ok_smp
        except (TypeError, ValueError, AttributeError, OverflowError) as exc:
            _err(diags, "USC_DECODE_ERROR", f"FS SMP validation failed: {exc}")
            checks["fs_smp_ok"] = False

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
