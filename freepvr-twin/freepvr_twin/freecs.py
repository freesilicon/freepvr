# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""
Clean-room PowerVR Volcanic (DXT-48-1536 / CXTP-48-1536) Command-Stream & FW-ABI Validator.

Validates Volcanic command streams and Laguna DDK 25.3 firmware ABI descriptors against
the clean-room VDM/PPP/CDM/PBE/ISP/PDS/TEXSTATE and Laguna Stage G3 specifications:
  - FW-ABI / cCCB: 16B Laguna cCCB header vs 40B Rogue drift, 32B CCCB_CTL vs 16B Rogue,
    sysdata.config_flags (0x00020450), non-zero hwperf_ctl_dma_addr, SOFT_RESET mask & bit 37.
  - CDM: BLOCK_TYPE_COMPUTE_KERNEL_EXT=3, 8-bit usc_unified_size, usc_common_size,
    max_instances <= 128, CDMCTRL_STREAM_TERMINATE, aligned pointers.
  - VDM/DCE: 64-bit QWORD DCE opcodes {0x01, 0x03..0x0a, 0x0c}, handle buffer, 16B/36B draw args.
  - PPP / Pixel Shader Table: TA_STATE_HEADER (incl. 23-dw 0x00ff0d87 & removed inline PDS [6]/[9]/[5]),
    16B indirect Pixel Shader Table alignment & valid bit.
  - PBE / ISP / ZLS v2: PBE STATE_WORD0 raw byte VA (catching Rogue shift=2), ISP_CTL, ZLS v2 bounds.
  - PDS / TEXSTATE: Volcanic DOUTU/DOUTD (catching Rogue SLCMODE bit 62 & DOUTU shift),
    TEXSTATE 15-bit 32K width/height, raw byte VA, smpcnt[7:6].
"""

from __future__ import annotations

import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .freeusc_isa import Bank, Reg, SR_VALID_MASK, decode_stream, validate_usc_3d_stream
from .freeusc_sim import audit_usc_shader_budgets
from .reward import Diagnostic, make_verdict

# ---------------------------------------------------------------------------
# Authoritative Volcanic / Laguna DDK 25.3 Constants
# ---------------------------------------------------------------------------

LAGUNA_CCCB_HDR_SIZE = 16
ROGUE_CCCB_HDR_SIZE = 40
LAGUNA_CCCB_CTL_SIZE = 32
ROGUE_CCCB_CTL_SIZE = 16
LAGUNA_CMDCDM_SIZE = 120
VOLCANIC_CDM_CTX_STATE_SIZE = 0x400    # 1024 B, 128 B-aligned (CR 0x0498)
VOLCANIC_CDM_CTX_STATE_ALIGN = 0x80
VOLCANIC_CDM_STACK_STATE_SIZE = 0x800  # 2048 B, 256 B-aligned (CR 0x0598 / CMDCDM+0x20)
VOLCANIC_CDM_STACK_STATE_ALIGN = 0x100

LAGUNA_INICFG_HWPERF_EN = 1 << 2
LAGUNA_INICFG_POW_RASCALDUST = 1 << 4
LAGUNA_INICFG_FBCDC_V3_1_EN = 1 << 6
LAGUNA_INICFG_PIPELINED_DM = 1 << 10
LAGUNA_INICFG_CTXSWITCH_MEDIUM = 2 << 16
LAGUNA_INICFG_DEFAULT = (
    LAGUNA_INICFG_POW_RASCALDUST
    | LAGUNA_INICFG_FBCDC_V3_1_EN
    | LAGUNA_INICFG_PIPELINED_DM
    | LAGUNA_INICFG_CTXSWITCH_MEDIUM
)  # 0x00020450

VOLCANIC_SOFT_RESET_MASKFULL = 0x7FFFFFE0007BDEFF
VOLCANIC_SOFT_RESET_GARTEN_EN = 1 << 37
VOLCANIC_IRQ_OS0_EVENT_CLEAR_OFFSET = 0x0BE0

VALID_DCE_OPCODES = frozenset({0x01, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0C})
VALID_DCE_TOPOLOGIES = frozenset({0, 1, 2, 4, 5, 6, 7, 9, 10, 12, 13})

# Volcanic pipeline / CSB checker constants (matches Mesa volcanic csbgen + driver limits).
VOLCANIC_MAX_COLOR_ATTACHMENTS = 8
VOLCANIC_EOT_USC_MAX_DW = 1024
VOLCANIC_BGND_USC_MAX_DW = 2048
VOLCANIC_ISP_CTL_PROCESS_EMPTY_TILES = 0x40
VOLCANIC_TESS_KICK_TRIANGLES = 2 * 1024 * 1024
VOLCANIC_TESS_DRAW_CMD_BYTES = 64
VOLCANIC_TESS_MIN_PATCH_VERTS = 4225    # (64 + 1)^2
VOLCANIC_TESS_MIN_PATCH_IDXS = 24576    # 6 * 64^2
VOLCANIC_TESS_MAX_VERTS_CAP = 262144
VOLCANIC_TESS_MAX_IDXS_CAP = 1048576
VOLCANIC_TESS_ARENA_BYTES = 16 * 1024 * 1024
VOLCANIC_VISREG_MASK = 0xFFF            # BITFIELD_MASK(12)
VOLCANIC_TA_ISPCTL_VISTEST_BIT = 15
VOLCANIC_TA_ISPCTL_VISREG_SHIFT = 1
VOLCANIC_TA_ISPCTL_VISREG_MASK = 0x3FFF
VOLCANIC_TA_ISPA_PASSTYPE_SHIFT = 25
VOLCANIC_TA_ISPA_TAGWRITE_DISABLE_BIT = 24
VOLCANIC_TA_ISPA_DWRITE_DISABLE_BIT = 21
DCE_NON_INDEXED_ARG_DESC = 0x1000000000000000
DCE_INDEXED_ARG_DESC = (0x0000000000000000, 0x2000000000000004)
DCE_HANDLE_VA_LIMIT = 1 << 35  # 32 GiB lower window for (va >> 3) in [31:0]

# Volcanic FBCDC v5 / Arch 6 constants
FBCDC_VERSION = 5
FBCDC_ALGORITHM = 5
FBCDC_ARCHITECTURE = 6
FBCDC_DESC_SIZE = 16
FBCDC_DEFAULT_MAX_SLOTS = 2048
FBCDC_LARGE_MAX_SLOTS = 32
FBCDC_LARGE_THRESHOLD = 256 * 1024 * 1024
FBCDC_HEADER_ALIGN_BYTES = 256
FBCDC_TILE_BYTES = 256
FBCDC_INDIRECT_BIT = 1 << 47
FBCDC_LARGE_BIT = 1 << 39
FBCDC_DEFAULT_SLOT_SHIFT = 28
FBCDC_LARGE_SLOT_SHIFT = 34

TEXSTATE_FMT_F10F11F11 = 61
TEXSTATE_LEGACY_F10F11F11 = 58
PBE_VALID_SWIZ = frozenset(range(6))

# Valid Volcanic TA_STATE_HEADER mask (bits 5, 6, 9 removed on Volcanic!)
TA_HEADER_LEGACY_REMOVED_BITS = (1 << 5) | (1 << 6) | (1 << 9)
TA_HEADER_VALID_MASK = (
    (1 << 0)
    | (1 << 1)
    | (1 << 2)
    | (1 << 3)
    | (1 << 4)
    | (1 << 7)
    | (1 << 8)
    | (1 << 10)
    | (1 << 11)
    | (0xF << 12)
    | (1 << 16)
    | (1 << 17)
    | (1 << 18)
    | (1 << 19)
    | (1 << 20)
    | (1 << 21)
    | (1 << 22)
    | (1 << 23)
    | (1 << 25)
)
TA_HEADER_SINGLE_VP_PROOF = 0x00FF0D87
TA_HEADER_TERMINATE_PROOF = 0x02000000

VALID_TE_AA_MODES = frozenset({0, 1, 5, 7})
VALID_PDS_DOUT_OPCODES = frozenset({0xF0000000, 0xF0000001, 0xF0000002, 0xF0000003, 0xF0000004})
REQUIRED_BUNDLE_SECTIONS: Tuple[str, ...] = (
    "fw_abi",
    "cdm",
    "dce",
    "ppp",
    "pbe",
    "isp",
    "zls_v2",
    "pds",
    "texstate",
    "mmuv4",
)
REQUIRED_FWABI_FIELDS: Tuple[str, ...] = (
    "cccb_hdr_size",
    "cccb_ctl_size",
    "cccb_stream",
    "config_flags",
    "hwperf_ctl_dma_addr",
    "soft_reset",
    "irq_os0_event_clear_offset",
    "cmd_cdm",
)
REQUIRED_ISP_FIELDS: Tuple[str, ...] = ("isp_xtp_pipe_enable", "isp_aa", "te_aa", "ppp_screen")
REQUIRED_PDS_FIELDS: Tuple[str, ...] = ("doutu_src0", "doutd_src0", "doutd_src1", "dout_insts")
REQUIRED_MMUV4_FIELDS: Tuple[str, ...] = (
    "gpu_dma_coherent",
    "pt_sync_flushed",
    "pc_base_pa",
    "walk_va",
    "pce",
    "pde",
    "pte",
)


def _is_int(val: Any) -> bool:
    """Return True iff val is an int and NOT a bool."""
    return isinstance(val, int) and not isinstance(val, bool)


def _as_int(val: Any, *, min_val: Optional[int] = None, max_val: Optional[int] = None) -> Optional[int]:
    """Return val as int if it is a strict integer within optional [min_val, max_val], else None."""
    if not _is_int(val):
        return None
    if min_val is not None and val < min_val:
        return None
    if max_val is not None and val > max_val:
        return None
    return int(val)


def _safe_word_list(
    data: Any, *, width_bytes: int, max_val: int, type_label: str
) -> Tuple[Optional[List[int]], Optional[str], Optional[str]]:
    """Convert bytes/bytearray or list/tuple of strict unsigned ints into validated words."""
    if isinstance(data, (bytes, bytearray)):
        if len(data) % width_bytes != 0:
            return None, "unaligned", f"byte stream length {len(data)} not a multiple of {width_bytes}"
        fmt = "<{}I" if width_bytes == 4 else "<{}Q"
        return list(struct.unpack(fmt.format(len(data) // width_bytes), data)), None, None
    if not isinstance(data, (list, tuple)):
        return None, "invalid", f"expected bytes or list/tuple of {type_label}, got {type(data).__name__}"
    out: List[int] = []
    for idx, item in enumerate(data):
        v = _as_int(item, min_val=0, max_val=max_val)
        if v is None:
            return None, "invalid", f"invalid {type_label} element at index {idx}: {item!r}"
        out.append(v)
    return out, None, None


def _safe_u32_list(data: Any) -> Tuple[Optional[List[int]], Optional[str], Optional[str]]:
    """Safely decode bytes or list/tuple of strict 32-bit unsigned integers."""
    return _safe_word_list(data, width_bytes=4, max_val=0xFFFFFFFF, type_label="u32")


def _safe_u64_list(data: Any) -> Tuple[Optional[List[int]], Optional[str], Optional[str]]:
    """Safely decode bytes or list/tuple of strict 64-bit unsigned integers."""
    return _safe_word_list(data, width_bytes=8, max_val=0xFFFFFFFFFFFFFFFF, type_label="u64")


def _to_u32_list(data: Any) -> List[int]:
    words, _kind, msg = _safe_u32_list(data)
    if words is None:
        raise ValueError(msg or "invalid u32 stream")
    return words


def _to_u64_list(data: Any) -> List[int]:
    qwords, _kind, msg = _safe_u64_list(data)
    if qwords is None:
        raise ValueError(msg or "invalid u64 stream")
    return qwords


def _err(diags: List[Diagnostic], code: str, message: str, offset: Any = None, field: Optional[str] = None) -> None:
    diags.append(Diagnostic(code=code, severity="error", message=message, offset=offset, field=field))


def _warn(diags: List[Diagnostic], code: str, message: str, offset: Any = None, field: Optional[str] = None) -> None:
    diags.append(Diagnostic(code=code, severity="warning", message=message, offset=offset, field=field))


def _require_fields(
    obj: Dict[str, Any],
    fields: Sequence[str],
    diags: List[Diagnostic],
    *,
    code: str,
    prefix: str,
) -> bool:
    """Emit error diagnostics for any missing or None required fields; return True if all present."""
    all_ok = True
    for key in fields:
        if key not in obj or obj[key] is None:
            all_ok = False
            _err(diags, code, f"{prefix} missing required field '{key}'", field=f"{prefix}.{key}")
    return all_ok


# ---------------------------------------------------------------------------
# 1. FW-ABI / cCCB / Laguna SysData Validator
# ---------------------------------------------------------------------------

def validate_fw_abi(spec: Any, diags: List[Diagnostic], checks: Dict[str, Any]) -> None:
    """Validate Laguna DDK 25.3 FW-ABI descriptors & cCCB framing."""
    if not isinstance(spec, dict):
        _err(diags, "FWABI_INVALID_SECTION", f"fw_abi must be a dict, got {type(spec).__name__}", field="fw_abi")
        checks["fw_abi_ok"] = False
        return
    if not spec:
        _err(diags, "FWABI_EMPTY_SECTION", "fw_abi section is empty", field="fw_abi")
        checks["fw_abi_ok"] = False
        return

    ok = _require_fields(spec, REQUIRED_FWABI_FIELDS, diags, code="FWABI_MISSING_FIELD", prefix="fw_abi")

    if "cccb_hdr_size" in spec and spec["cccb_hdr_size"] is not None:
        hdr_sz = _as_int(spec["cccb_hdr_size"], min_val=0)
        if hdr_sz is None:
            ok = False
            _err(
                diags,
                "FWABI_CCCB_HDR_SIZE",
                f"cCCB header size invalid: {spec['cccb_hdr_size']!r}",
                field="cccb_hdr_size",
            )
        elif hdr_sz == ROGUE_CCCB_HDR_SIZE:
            ok = False
            _err(
                diags,
                "FWABI_CCCB_HDR_ROGUE_40B",
                "cCCB header size is 40B (Rogue layout with work_est_kick_data); Laguna DDK 25.3 requires 16B",
                field="cccb_hdr_size",
            )
        elif hdr_sz != LAGUNA_CCCB_HDR_SIZE:
            ok = False
            _err(
                diags,
                "FWABI_CCCB_HDR_SIZE",
                f"cCCB header size {hdr_sz} != 16B Laguna DDK 25.3 ABI",
                field="cccb_hdr_size",
            )

    if "cccb_ctl_size" in spec and spec["cccb_ctl_size"] is not None:
        ctl_sz = _as_int(spec["cccb_ctl_size"], min_val=0)
        if ctl_sz is None:
            ok = False
            _err(
                diags,
                "FWABI_CCCB_CTL_SIZE",
                f"CCCB_CTL size invalid: {spec['cccb_ctl_size']!r}",
                field="cccb_ctl_size",
            )
        elif ctl_sz == ROGUE_CCCB_CTL_SIZE:
            ok = False
            _err(
                diags,
                "FWABI_CCCB_CTL_ROGUE_16B",
                "CCCB_CTL size is 16B (Rogue layout); Laguna DDK 25.3 requires 32B",
                field="cccb_ctl_size",
            )
        elif ctl_sz != LAGUNA_CCCB_CTL_SIZE:
            ok = False
            _err(
                diags,
                "FWABI_CCCB_CTL_SIZE",
                f"CCCB_CTL size {ctl_sz} != 32B Laguna DDK 25.3 ABI",
                field="cccb_ctl_size",
            )

    if "cccb_stream" in spec and spec["cccb_stream"] is not None:
        raw_in = spec["cccb_stream"]
        raw: Optional[bytes] = None
        if isinstance(raw_in, (bytes, bytearray)):
            raw = bytes(raw_in)
        elif isinstance(raw_in, (list, tuple)):
            u32s, u_err, u_msg = _safe_u32_list(raw_in)
            if u_err is not None or u32s is None:
                ok = False
                _err(diags, "FWABI_CCCB_INVALID", f"Invalid cccb_stream words: {u_msg}", offset=0, field="cccb_stream")
            else:
                raw = struct.pack(f"<{len(u32s)}I", *u32s)
        elif isinstance(raw_in, str):
            try:
                raw = bytes.fromhex(raw_in.replace(" ", ""))
            except ValueError as exc:
                ok = False
                _err(diags, "FWABI_CCCB_INVALID", f"Invalid hex in cccb_stream: {exc}", offset=0, field="cccb_stream")
        else:
            ok = False
            _err(
                diags,
                "FWABI_CCCB_INVALID",
                f"cccb_stream must be bytes, hex str, or u32 list, got {type(raw_in).__name__}",
                offset=0,
                field="cccb_stream",
            )

        if raw is not None:
            buf_len = len(raw)
            if buf_len < LAGUNA_CCCB_HDR_SIZE or (buf_len % 4) != 0:
                ok = False
                _err(diags, "FWABI_CCCB_TRUNCATED", f"cCCB stream length {buf_len}B invalid", offset=0)
            else:
                off = 0
                cmd_count = 0
                raw_vct = spec.get("valid_cmd_types")
                if raw_vct is None:
                    valid_cmd_types = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 101, 102, 103}
                elif isinstance(raw_vct, (list, tuple, set, frozenset)) and all(_is_int(x) for x in raw_vct):
                    valid_cmd_types = set(raw_vct)
                else:
                    ok = False
                    _err(diags, "FWABI_CCCB_INVALID", "valid_cmd_types must be a collection of ints", field="valid_cmd_types")
                    valid_cmd_types = set()
                while off < buf_len:
                    if off + LAGUNA_CCCB_HDR_SIZE > buf_len:
                        ok = False
                        _err(diags, "FWABI_CCCB_HDR_OOB", "Truncated 16B cCCB header at end of stream", offset=off)
                        break
                    cmd_type, cmd_size, ext_ref, int_ref = struct.unpack_from("<IIII", raw, off)
                    if cmd_type == 0 or (cmd_type > 0xFFFF and cmd_type not in valid_cmd_types):
                        ok = False
                        _err(
                            diags,
                            "FWABI_CCCB_UNKNOWN_CMD",
                            f"Unknown cCCB cmd_type=0x{cmd_type:08x} (possible 40B-vs-16B header shift)",
                            offset=off,
                            field="cmd_type",
                        )
                        break
                    if (cmd_size % 4) != 0:
                        ok = False
                        _err(diags, "FWABI_CCCB_SIZE_ALIGN", f"cmd_size={cmd_size} not 4B-aligned", offset=off, field="cmd_size")
                        break
                    total = LAGUNA_CCCB_HDR_SIZE + cmd_size
                    if off + total > buf_len:
                        ok = False
                        _err(
                            diags,
                            "FWABI_CCCB_PAYLOAD_OOB",
                            f"cmd_size={cmd_size} exceeds remaining cCCB stream ({buf_len - off - LAGUNA_CCCB_HDR_SIZE}B)",
                            offset=off,
                            field="cmd_size",
                        )
                        break
                    # Detect accidental 40-byte Rogue header: 24 zero bytes inserted before payload when caller passes expected_payload_offset
                    if spec.get("detect_rogue_40b_padding", True) and cmd_size >= 24:
                        pad24 = raw[off + 16 : off + 40]
                        if all(b == 0 for b in pad24) and cmd_size > 24 and spec.get("expect_nonzero_payload_head", False):
                            ok = False
                            _err(
                                diags,
                                "FWABI_CCCB_ROGUE_40B_SHIFT",
                                "24 zero padding bytes after 16B header indicate Rogue 40B cCCB header drift",
                                offset=off + 16,
                                field="work_est_kick_data",
                            )
                    off += total
                    cmd_count += 1
                checks["cccb_commands_parsed"] = cmd_count

    if "config_flags" in spec and spec["config_flags"] is not None:
        cf = _as_int(spec["config_flags"], min_val=0, max_val=0xFFFFFFFF)
        if cf is None:
            ok = False
            _err(
                diags,
                "FWABI_CONFIG_FLAGS_INVALID",
                f"sysdata->config_flags invalid u32: {spec['config_flags']!r}",
                field="sysdata.config_flags",
            )
        else:
            required_set = LAGUNA_INICFG_POW_RASCALDUST | LAGUNA_INICFG_FBCDC_V3_1_EN | LAGUNA_INICFG_PIPELINED_DM
            missing = required_set & ~cf
            if missing:
                ok = False
                names = []
                if missing & LAGUNA_INICFG_POW_RASCALDUST:
                    names.append("POW_RASCALDUST(BIT4)")
                if missing & LAGUNA_INICFG_FBCDC_V3_1_EN:
                    names.append("FBCDC_V3_1_EN(BIT6)")
                if missing & LAGUNA_INICFG_PIPELINED_DM:
                    names.append("PIPELINED_DM(BIT10)")
                _err(
                    diags,
                    "FWABI_CONFIG_FLAGS_MISSING",
                    f"sysdata->config_flags=0x{cf:08x} missing {', '.join(names)} (expected 0x{LAGUNA_INICFG_DEFAULT:08x})",
                    field="sysdata.config_flags",
                )
            if cf & LAGUNA_INICFG_HWPERF_EN:
                ok = False
                _err(
                    diags,
                    "FWABI_HWPERF_EN_SET",
                    f"sysdata->config_flags=0x{cf:08x} sets HWPERF_EN(BIT2); must be clear (0x{LAGUNA_INICFG_DEFAULT:08x})",
                    field="sysdata.config_flags",
                )
            if cf != LAGUNA_INICFG_DEFAULT and not missing and not (cf & LAGUNA_INICFG_HWPERF_EN):
                _warn(
                    diags,
                    "FWABI_CONFIG_FLAGS_NONDEFAULT",
                    f"sysdata->config_flags=0x{cf:08x} differs from shipping default 0x{LAGUNA_INICFG_DEFAULT:08x}",
                    field="sysdata.config_flags",
                )

    if "hwperf_ctl_dma_addr" in spec and spec["hwperf_ctl_dma_addr"] is not None:
        dma = spec["hwperf_ctl_dma_addr"]
        if not isinstance(dma, dict) or not dma:
            ok = False
            _err(
                diags,
                "FWABI_HWPERF_DMA_INVALID",
                "hwperf_ctl_dma_addr must be a non-empty dict with dev_addr and fw_addr",
                field="hwperf_rtcfg.hwperf_ctl_dma_addr",
            )
        elif "dev_addr" not in dma or dma["dev_addr"] is None or "fw_addr" not in dma or dma["fw_addr"] is None:
            ok = False
            _err(
                diags,
                "FWABI_HWPERF_DMA_INVALID",
                "hwperf_ctl_dma_addr missing dev_addr or fw_addr",
                field="hwperf_rtcfg.hwperf_ctl_dma_addr",
            )
        else:
            dev_addr = _as_int(dma["dev_addr"], min_val=0)
            fw_addr = _as_int(dma["fw_addr"], min_val=0)
            if dev_addr is None or fw_addr is None:
                ok = False
                _err(
                    diags,
                    "FWABI_HWPERF_DMA_INVALID",
                    f"hwperf_ctl_dma_addr has invalid field (dev_addr={dma['dev_addr']!r}, fw_addr={dma['fw_addr']!r})",
                    field="hwperf_rtcfg.hwperf_ctl_dma_addr",
                )
            elif dev_addr == 0 or fw_addr == 0:
                ok = False
                _err(
                    diags,
                    "FWABI_HWPERF_DMA_ZERO",
                    f"hwperf_ctl_dma_addr has zero field (dev_addr=0x{dev_addr:x}, fw_addr=0x{fw_addr:x}); causes boot META DMA MMU fault",
                    field="hwperf_rtcfg.hwperf_ctl_dma_addr",
                )

    if "soft_reset" in spec and spec["soft_reset"] is not None:
        sr = _as_int(spec["soft_reset"], min_val=0, max_val=0xFFFFFFFFFFFFFFFF)
        if sr is None:
            ok = False
            _err(
                diags,
                "CR_SOFT_RESET_INVALID_BITS",
                f"RGX_CR_SOFT_RESET invalid: {spec['soft_reset']!r}",
                field="RGX_CR_SOFT_RESET",
            )
        else:
            invalid_bits = sr & ~VOLCANIC_SOFT_RESET_MASKFULL
            if invalid_bits:
                ok = False
                _err(
                    diags,
                    "CR_SOFT_RESET_INVALID_BITS",
                    f"RGX_CR_SOFT_RESET=0x{sr:016x} sets invalid bits 0x{invalid_bits:016x} outside MASKFULL 0x{VOLCANIC_SOFT_RESET_MASKFULL:016x}",
                    field="RGX_CR_SOFT_RESET",
                )

    if "irq_os0_event_clear_offset" in spec and spec["irq_os0_event_clear_offset"] is not None:
        irq_off = _as_int(spec["irq_os0_event_clear_offset"], min_val=0)
        if irq_off is None:
            ok = False
            _err(
                diags,
                "CR_IRQ_CLEAR_OFFSET_MISMATCH",
                f"IRQ_OS0_EVENT_CLEAR offset invalid: {spec['irq_os0_event_clear_offset']!r}",
                field="IRQ_OS0_EVENT_CLEAR",
            )
        elif irq_off != VOLCANIC_IRQ_OS0_EVENT_CLEAR_OFFSET:
            ok = False
            _err(
                diags,
                "CR_IRQ_CLEAR_OFFSET_MISMATCH",
                f"IRQ_OS0_EVENT_CLEAR offset 0x{irq_off:04x} != 0x{VOLCANIC_IRQ_OS0_EVENT_CLEAR_OFFSET:04x} (legacy 0x0BD8 drift)",
                field="IRQ_OS0_EVENT_CLEAR",
            )

    if "cmd_cdm" in spec and spec["cmd_cdm"] is not None:
        cmd_cdm = spec["cmd_cdm"]
        if not isinstance(cmd_cdm, dict) or not cmd_cdm:
            ok = False
            _err(diags, "FWABI_CMDCDM_INVALID", "cmd_cdm must be a non-empty dict", field="cmd_cdm")
        else:
            if not _require_fields(
                cmd_cdm,
                ("size_bytes", "cdm_ctrl_stream_base", "cdm_context_state_base_addr"),
                diags,
                code="FWABI_CMDCDM_MISSING_FIELD",
                prefix="cmd_cdm",
            ):
                ok = False
            if "size_bytes" in cmd_cdm and cmd_cdm["size_bytes"] is not None:
                sz = _as_int(cmd_cdm["size_bytes"], min_val=0)
                if sz is None or sz != LAGUNA_CMDCDM_SIZE:
                    ok = False
                    _err(
                        diags,
                        "FWABI_CMDCDM_SIZE",
                        f"CMDCDM payload size {cmd_cdm['size_bytes']!r} != {LAGUNA_CMDCDM_SIZE}B (136B with 16B Laguna cCCB header)",
                        field="cmd_cdm.size_bytes",
                    )
            if "cdm_ctrl_stream_base" in cmd_cdm and cmd_cdm["cdm_ctrl_stream_base"] is not None:
                cs_base = _as_int(cmd_cdm["cdm_ctrl_stream_base"], min_val=0)
                if cs_base is None or cs_base == 0 or (cs_base & 0x3) != 0 or cs_base >= (1 << 40):
                    ok = False
                    _err(
                        diags,
                        "CMDCDM_CTRL_STREAM_BASE_INVALID",
                        f"cdm_ctrl_stream_base={cmd_cdm['cdm_ctrl_stream_base']!r} must be non-zero 4B-aligned 40-bit GPU VA (CR 0x04e8)",
                        field="cmd_cdm.cdm_ctrl_stream_base",
                    )
            ctx_base_val: Optional[int] = None
            if "cdm_context_state_base_addr" in cmd_cdm and cmd_cdm["cdm_context_state_base_addr"] is not None:
                ctx_base = _as_int(cmd_cdm["cdm_context_state_base_addr"], min_val=0)
                if ctx_base is None or ctx_base == 0 or (ctx_base & (VOLCANIC_CDM_CTX_STATE_ALIGN - 1)) != 0 or ctx_base >= (1 << 40):
                    ok = False
                    _err(
                        diags,
                        "CMDCDM_CTX_STATE_BASE_INVALID",
                        f"cdm_context_state_base_addr={cmd_cdm['cdm_context_state_base_addr']!r} must be non-zero 128B-aligned 40-bit GPU VA (CR 0x0498)",
                        field="cmd_cdm.cdm_context_state_base_addr",
                    )
                else:
                    ctx_base_val = ctx_base
            # CMDCDM + 0x20 (regs + 0x18 -> CR 0x0598/0x059c): Volcanic CDM Stack State Base (2048B, 256B-aligned).
            # Leaving this 0 (Rogue non-UMQ cdm_cb_queue omission) faults hardware CDM(0x1b) at va=0x180!
            raw_stack = cmd_cdm.get("cdm_stack_state_base")
            if raw_stack is None:
                raw_stack = cmd_cdm.get("cdm_cb_queue")
            if raw_stack is None:
                stack_base: Optional[int] = 0
            else:
                stack_base = _as_int(raw_stack, min_val=0)
            if stack_base is None:
                ok = False
                _err(
                    diags,
                    "CMDCDM_STACK_STATE_UNALIGNED",
                    f"cdm_stack_state_base={raw_stack!r} must be non-negative 256B-aligned 40-bit GPU VA (CR 0x0598)",
                    field="cmd_cdm.cdm_stack_state_base",
                )
            elif stack_base == 0:
                ok = False
                _err(
                    diags,
                    "CMDCDM_STACK_STATE_BASE_ZERO",
                    "CMDCDM+0x20 (CR 0x0598 Volcanic CDM Stack State Base) is 0; hardware CDM(0x1b) faults at va=0x180 (non-zero 2048B, 256B-aligned GPU R/W scratchpad required)",
                    field="cmd_cdm.cdm_stack_state_base",
                )
                checks["cmd_cdm_stack_state_base"] = "0x0"
            else:
                if (stack_base & (VOLCANIC_CDM_STACK_STATE_ALIGN - 1)) != 0 or stack_base >= (1 << 40):
                    ok = False
                    _err(
                        diags,
                        "CMDCDM_STACK_STATE_UNALIGNED",
                        f"cdm_stack_state_base=0x{stack_base:x} must be 256B-aligned 40-bit GPU VA (CR 0x0598)",
                        field="cmd_cdm.cdm_stack_state_base",
                    )
                if ctx_base_val is not None:
                    ctx_end = ctx_base_val + VOLCANIC_CDM_CTX_STATE_SIZE
                    stack_end = stack_base + VOLCANIC_CDM_STACK_STATE_SIZE
                    if not (stack_end <= ctx_base_val or stack_base >= ctx_end):
                        ok = False
                        _err(
                            diags,
                            "CMDCDM_STACK_STATE_OVERLAPS_CTX_STATE",
                            f"CDM Stack State [0x{stack_base:x}, 0x{stack_end:x}) overlaps 1024B CDM Context State [0x{ctx_base_val:x}, 0x{ctx_end:x})",
                            field="cmd_cdm.cdm_stack_state_base",
                        )
                checks["cmd_cdm_stack_state_base"] = f"0x{stack_base:x}"

    checks["fw_abi_ok"] = ok


# ---------------------------------------------------------------------------
# 2. CDM (Compute Data Master) Stream Validator
# ---------------------------------------------------------------------------

def validate_cdm_stream(
    words_in: Any,
    diags: List[Diagnostic],
    checks: Dict[str, Any],
    require_terminate: bool = True,
    is_substream: bool = False,
) -> None:
    """Validate Volcanic CDM control stream dwords.

    On Volcanic (DXT-48-1536), CDMCTRL block_type=2 (0x80000000) is STREAM_RETURN
    (pops a return address from CR 0x0598 CDM Stack State + 0x180), NOT primary
    STREAM_TERMINATE. Primary CDM control streams MUST terminate via an 8-dword
    COMPUTE_KERNEL_EXT (block_type=3) + BIT(28) (event_object_present/terminate)
    dealloc-fence-and-terminate block (0xD0000000 / 0xD8000000).
    """
    ok = True
    words, err_kind, err_msg = _safe_u32_list(words_in)
    if err_kind == "unaligned":
        _err(diags, "CDM_UNALIGNED_STREAM", err_msg or "unaligned CDM stream", offset=0)
        checks["cdm_ok"] = False
        return
    if err_kind is not None or words is None:
        _err(diags, "CDM_INVALID_STREAM", err_msg or "invalid CDM stream", offset=0)
        checks["cdm_ok"] = False
        return

    if not words:
        _err(diags, "CDM_EMPTY_STREAM", "CDM control stream is empty", offset=0)
        checks["cdm_ok"] = False
        return

    i = 0
    kernels = 0
    ext_kernels = 0
    terminated = False
    returned = False

    while i < len(words):
        w0 = words[i]
        block_type = (w0 >> 30) & 0x3
        off_bytes = i * 4

        if block_type == 2:  # Volcanic CDMCTRL_STREAM_RETURN (0x80000000)
            if is_substream:
                returned = True
                terminated = True
                i += 1
                if i < len(words):
                    _warn(diags, "CDM_TRAILING_AFTER_TERM", f"{len(words) - i} trailing dwords after STREAM_RETURN", offset=i * 4)
                break
            if terminated:
                # Trailing legacy 0x80000000 after an explicit block_type=3 + BIT(28) terminate block
                _warn(diags, "CDM_TRAILING_AFTER_TERM", f"{len(words) - i} trailing dwords after primary terminate kernel", offset=off_bytes)
                break
            ok = False
            _err(
                diags,
                "CDM_PRIMARY_STREAM_RETURN_FAULT",
                "Primary CDM stream uses block_type=2 (0x80000000), which is STREAM_RETURN on Volcanic "
                "(pops zeroed entry from CR 0x0598 + 0x180 -> CDM(0x15) read fault at va=0x0); "
                "terminate primary streams with 8-dword block_type=3 + BIT(28) dealloc-fence kernel",
                offset=off_bytes,
                field="KERNEL0.block_type",
            )
            i += 1
            break

        if block_type == 1:  # STREAM_LINK (2 dwords)
            if i + 2 > len(words):
                ok = False
                _err(diags, "CDM_LINK_TRUNCATED", "Truncated CDM STREAM_LINK (requires 2 dwords)", offset=off_bytes)
                break
            w1 = words[i + 1]
            addr_lo = w1 & 0xFFFFFFFF
            if (addr_lo & 0x3) != 0:
                ok = False
                _err(diags, "CDM_LINK_UNALIGNED", f"STREAM_LINK addr_lo=0x{addr_lo:08x} not 4B-aligned", offset=off_bytes + 4, field="link_addr")
            i += 2
            continue

        if block_type in (0, 3):  # COMPUTE_KERNEL / COMPUTE_KERNEL_EXT
            indirect = (w0 >> 29) & 1
            event_obj = (w0 >> 28) & 1
            wg_mode = (w0 >> 20) & 0x3
            usc_unified_size = (w0 >> 12) & 0xFF
            pds_temp_size = (w0 >> 7) & 0x1F
            pds_data_size = (w0 >> 1) & 0x3F
            # Direct kernel: K0, K1, K2, K3, K4, K5, K8, K9 = 8 dwords (indirect: K0, K1, K2, K6, K7, K8, K9 = 7 dwords)
            needed = 7 if indirect else 8
            if i + needed > len(words):
                ok = False
                _err(
                    diags,
                    "CDM_KERNEL_TRUNCATED",
                    f"CDM kernel at byte +{off_bytes} requires {needed} dwords, only {len(words) - i} available",
                    offset=off_bytes,
                )
                break

            k1 = words[i + 1]
            k2 = words[i + 2]
            data_addr_lo = k1 & 0xFFFFFFF0
            sd_type = (k1 >> 2) & 0x3
            usc_common_shared = (k1 >> 1) & 1
            code_addr_lo = k2 & 0xFFFFFFF0

            if (k1 & 0x1) != 0:
                ok = False
                _err(diags, "CDM_K1_RESERVED_BIT0", f"KERNEL1 reserved bit[0] set (0x{k1:08x})", offset=off_bytes + 4, field="KERNEL1")
            if (k2 & 0xF) != 0:
                ok = False
                _err(diags, "CDM_K2_CODE_UNALIGNED", f"KERNEL2 code_addr=0x{k2:08x} not 16B-aligned", offset=off_bytes + 8, field="code_addr")
            if data_addr_lo == 0 and pds_data_size > 0:
                _warn(diags, "CDM_K1_ZERO_DATA_ADDR", "KERNEL1 data_addr is 0 with non-zero pds_data_size", offset=off_bytes + 4)

            if indirect:
                k6 = words[i + 3]
                k7 = words[i + 4]
                if (k7 & 0x3) != 0:
                    ok = False
                    _err(diags, "CDM_INDIRECT_UNALIGNED", f"KERNEL7 indirect_addr_lo=0x{k7:08x} not 4B-aligned", offset=off_bytes + 16)
                k8 = words[i + 5]
                k9 = words[i + 6]
            else:
                wg_x, wg_y, wg_z = words[i + 3], words[i + 4], words[i + 5]
                k8 = words[i + 6]
                k9 = words[i + 7]

            max_inst_raw = (k8 >> 25) & 0x7F
            max_instances = 128 if max_inst_raw == 0 else max_inst_raw
            event_type = (k8 >> 11) & 0x3
            usc_common_size = k8 & 0x7FF

            # Bit [24:13] of KERNEL8 are reserved
            if (k8 >> 13) & 0xFFF:
                ok = False
                _err(
                    diags,
                    "CDM_K8_RESERVED",
                    f"KERNEL8 reserved bits [24:13] non-zero (0x{k8:08x}); check max_instances <= 128",
                    offset=off_bytes + (5 if indirect else 6) * 4,
                    field="KERNEL8",
                )

            if max_instances > 128:
                ok = False
                _err(diags, "CDM_MAX_INSTANCES_OOB", f"max_instances={max_instances} > 128", offset=off_bytes, field="max_instances")

            ws_x = ((k9 >> 20) & 0x3FF) + 1
            ws_y = ((k9 >> 10) & 0x3FF) + 1
            ws_z = (k9 & 0x3FF) + 1
            if (k9 >> 30) != 0:
                ok = False
                _err(diags, "CDM_K9_RESERVED", f"KERNEL9 reserved bits [31:30] non-zero (0x{k9:08x})", offset=off_bytes + (needed - 1) * 4)
            if ws_x * ws_y * ws_z > 512 and not usc_common_shared:
                ok = False
                _err(
                    diags,
                    "CDM_WORKGROUP_INVOC_OOB",
                    f"workgroup_size ({ws_x}x{ws_y}x{ws_z}={ws_x*ws_y*ws_z}) exceeds Volcanic max 512 invocations",
                    offset=off_bytes + (needed - 1) * 4,
                    field="workgroup_size",
                )
            if block_type == 0 and not usc_common_shared and (ws_x * ws_y * ws_z) == 128 and wg_mode == 0:
                _warn(
                    diags,
                    "CDM_WG128_WG_MODE_ZERO",
                    "128-invocation compute kernel leaves KERNEL0.wg_mode=0 (Volcanic DXT-48-1536 expects wg_mode=1 / BIT(20) for 128-thread workgroups)",
                    offset=off_bytes,
                    field="KERNEL0.wg_mode",
                )

            kernels += 1
            if block_type == 3:
                ext_kernels += 1
                if event_obj:
                    terminated = True
                    if sd_type != 1 or not usc_common_shared:
                        _warn(
                            diags,
                            "CDM_TERM_KERNEL_DEALLOC_FENCE_FLAGS",
                            f"Primary terminate kernel (block_type=3 + BIT(28)) has sd_type={sd_type}, usc_common_shared={usc_common_shared} "
                            "(expected sd_type=1(PDS), usc_common_shared=1 for Volcanic dealloc-fence)",
                            offset=off_bytes + 4,
                            field="KERNEL1",
                        )
            i += needed
            if terminated and not is_substream and i < len(words):
                _warn(diags, "CDM_TRAILING_AFTER_TERM", f"{len(words) - i} trailing dwords after primary terminate kernel", offset=i * 4)
                break
            continue

    if require_terminate and not terminated:
        ok = False
        _err(
            diags,
            "CDM_MISSING_TERMINATE",
            "CDM stream missing primary terminate kernel (block_type=3 + BIT(28))"
            if not is_substream
            else "CDM sub-stream missing STREAM_RETURN (block_type=2 / 0x80000000)",
            offset=len(words) * 4,
        )

    checks["cdm_ok"] = ok
    checks["cdm_kernels"] = kernels
    checks["cdm_ext_kernels"] = ext_kernels
    checks["cdm_terminated"] = terminated
    checks["cdm_returned"] = returned


# ---------------------------------------------------------------------------
# 3. VDM / 64-bit QWORD DCE Stream & Handle Buffer Validator
# ---------------------------------------------------------------------------

def calc_volcanic_tiles_in_flight(
    max_fs_shared_dwords: int,
    pout_dwords: int = 2,
    samples: int = 1,
) -> int:
    """Compute per-SPU CR_ISP_CTL[18:16] tiles-in-flight cap from shared & POUT budgets."""
    default_tif = 4
    width_dwords = 8 if pout_dwords > 4 else (4 if pout_dwords > 2 else 2)
    eff_pout = width_dwords * max(int(samples), 1)
    pout_tif = 1 if eff_pout > 8 else (2 if eff_pout > 4 else default_tif)

    sh_tif = default_tif
    if max_fs_shared_dwords > 0:
        capped = min(int(max_fs_shared_dwords), 512)
        sh_dw = (capped + 15) & ~15
        sh_tif = 512 // max(sh_dw, 16)

    tif = min(pout_tif, sh_tif)
    return max(1, min(tif, 7))


def fbcdc_encode_vaddr(slot_index: int, is_large: bool = False) -> int:
    """Encode 48-bit Volcanic FBCDC v5/Arch 6 indirect descriptor virtual address."""
    if is_large:
        return (
            FBCDC_INDIRECT_BIT
            | FBCDC_LARGE_BIT
            | ((int(slot_index) & (FBCDC_LARGE_MAX_SLOTS - 1)) << FBCDC_LARGE_SLOT_SHIFT)
        )
    return FBCDC_INDIRECT_BIT | (
        (int(slot_index) & (FBCDC_DEFAULT_MAX_SLOTS - 1)) << FBCDC_DEFAULT_SLOT_SHIFT
    )


def fbcdc_calc_header_size(data_bytes: int) -> int:
    """Compute 256B-aligned FBCDC tile header region size in bytes."""
    num_tiles = (int(data_bytes) + (FBCDC_TILE_BYTES - 1)) >> 8
    return (num_tiles + (FBCDC_HEADER_ALIGN_BYTES - 1)) & 0x3FFFFF00


def validate_fbcdc_descriptor(
    desc_words_in: Any,
    diags: List[Diagnostic],
    *,
    expected_data_addr: Optional[int] = None,
    expected_tile_shape: Optional[int] = None,
    field_prefix: str = "fbcdc_desc",
) -> Optional[Dict[str, Any]]:
    """Validate a 16-byte (4x u32) Volcanic FBCDC v5/Arch 6 FBSC surface descriptor."""
    words, err_kind, err_msg = _safe_u32_list(desc_words_in)
    if err_kind is not None or words is None or len(words) != 4:
        _err(
            diags,
            "FBCDC_DESC_LEN",
            f"FBCDC descriptor requires 4 u32 words (16B): {err_msg or 'bad length'}",
            field=field_prefix,
        )
        return None
    d0, d1, d2, d3 = words
    data_addr = ((d0 | ((d1 & 0xFF) << 32)) << 8)
    pixfmt = (d1 >> 8) & 0xFF
    swizzle = (d1 >> 16) & 0xF
    lossy = bool((d1 >> 20) & 1)
    decorr_mode = (d1 >> 22) & 0x3
    tile_shape = (d1 >> 27) & 0x3
    msaa = (d1 >> 29) & 0x3
    desc_ok = True
    if data_addr == 0:
        desc_ok = False
        _err(diags, "FBCDC_DESC_ZERO_ADDR", "FBCDC descriptor data_addr is 0", field=f"{field_prefix}.data_addr")
    elif expected_data_addr is not None and data_addr != expected_data_addr:
        desc_ok = False
        _err(
            diags,
            "FBCDC_DESC_ADDR_MISMATCH",
            f"FBCDC descriptor data_addr=0x{data_addr:x} != expected 0x{expected_data_addr:x}",
            field=f"{field_prefix}.data_addr",
        )
    if tile_shape not in (1, 2, 3):
        desc_ok = False
        _err(
            diags,
            "FBCDC_DESC_BAD_TILE_SHAPE",
            f"FBCDC tile_shape={tile_shape} not in {{1(8x8),2(16x4),3(32x2)}}",
            field=f"{field_prefix}.tile_shape",
        )
    elif expected_tile_shape is not None and tile_shape != expected_tile_shape:
        desc_ok = False
        _err(
            diags,
            "FBCDC_DESC_TILE_SHAPE_MISMATCH",
            f"FBCDC tile_shape={tile_shape} != PBE/TEXSTATE fbc_mode={expected_tile_shape}",
            field=f"{field_prefix}.tile_shape",
        )
    if not desc_ok:
        return None
    return {
        "data_addr": data_addr,
        "pixfmt": pixfmt,
        "swizzle": swizzle,
        "lossy": lossy,
        "decorr_mode": decorr_mode,
        "twiddled": bool((d1 >> 25) & 1),
        "tile_shape": tile_shape,
        "msaa": msaa,
        "packed_8x8": bool((d1 >> 31) & 1),
        "clear_color": d2 | (d3 << 32),
    }


def validate_dce_stream(
    qwords_in: Any,
    diags: List[Diagnostic],
    checks: Dict[str, Any],
    *,
    handle_entries: Optional[Sequence[int]] = None,
    draw_arg_descs: Optional[Sequence[Dict[str, Any]]] = None,
    resident_desc: Optional[Sequence[int]] = None,
    require_descriptors: bool = False,
    require_terminate: bool = True,
) -> None:
    """Validate Volcanic 64-bit QWORD DCE component stream, resident descs, handles, and draws."""
    ok = True

    if resident_desc is not None:
        rd_qws, rd_err, rd_msg = _safe_u64_list(resident_desc)
        if rd_err is not None or rd_qws is None or len(rd_qws) != 2:
            ok = False
            _err(
                diags,
                "DCE_RESIDENT_DESC_LEN",
                f"DCE resident_desc must be 2 QWORDs (RESIDENT_DESC0..1): {rd_msg or 'bad length'}",
                field="dce.resident_desc",
            )
        else:
            rd0, rd1 = rd_qws
            if ((rd0 >> 45) & 1) == 0:
                ok = False
                _err(
                    diags,
                    "DCE_RESIDENT_DISABLE",
                    "DCE_RESIDENT_DESC0.resident_enable (bit 45) is 0",
                    field="dce.resident_desc",
                )
            hbuf_va = (rd0 & ((1 << 37) - 1)) << 3
            if hbuf_va == 0 or hbuf_va >= DCE_HANDLE_VA_LIMIT:
                ok = False
                _err(
                    diags,
                    "DCE_RESIDENT_HANDLE_ADDR",
                    f"DCE_RESIDENT_DESC0 handle_buf_addr=0x{hbuf_va:x} invalid",
                    field="dce.resident_desc",
                )
            if ((rd1 >> 48) & 1) == 0:
                ok = False
                _err(
                    diags,
                    "DCE_RESIDENT_DESC_INVALID",
                    "DCE_RESIDENT_DESC1.desc_valid (bit 48) is 0",
                    field="dce.resident_desc",
                )
            desc_va = ((rd1 >> 3) & ((1 << 37) - 1)) << 3
            if desc_va == 0:
                ok = False
                _err(
                    diags,
                    "DCE_RESIDENT_DESC_ZERO_ADDR",
                    "DCE_RESIDENT_DESC1 desc_addr is 0",
                    field="dce.resident_desc",
                )

    if handle_entries is None:
        if require_descriptors:
            ok = False
            _err(diags, "DCE_MISSING_HANDLE_ENTRIES", "DCE bundle missing handle_entries", field="dce.handle_entries")
    else:
        if not isinstance(handle_entries, (list, tuple)) or len(handle_entries) == 0:
            ok = False
            _err(
                diags,
                "DCE_HANDLE_EMPTY",
                "DCE handle_entries must be a non-empty list/tuple",
                field="dce.handle_entries",
            )
        else:
            for idx, he_raw in enumerate(handle_entries):
                he = _as_int(he_raw, min_val=0, max_val=0xFFFFFFFFFFFFFFFF)
                if he is None:
                    ok = False
                    _err(
                        diags,
                        "DCE_HANDLE_INVALID",
                        f"handle[{idx}] invalid u64 entry: {he_raw!r}",
                        offset=idx * 8,
                        field="dce.handle_entries",
                    )
                    continue
                qw_cnt = (he >> 32) & 0xFFFFFFFF
                addr_shifted = he & 0xFFFFFFFF
                dev_va = addr_shifted << 3
                if qw_cnt == 0:
                    ok = False
                    _err(diags, "DCE_HANDLE_ZERO_COUNT", f"handle[{idx}] has qword_count=0", offset=idx * 8, field="qword_count")
                if dev_va == 0 or dev_va >= DCE_HANDLE_VA_LIMIT:
                    ok = False
                    _err(
                        diags,
                        "DCE_HANDLE_VA_RANGE",
                        f"handle[{idx}] stream_addr=0x{dev_va:x} outside (0, 32GiB) 35-bit VDM/DCE heap window",
                        offset=idx * 8,
                        field="stream_addr",
                    )

    arg_desc_by_addr: Dict[int, Dict[str, Any]] = {}
    if draw_arg_descs is not None:
        if not isinstance(draw_arg_descs, (list, tuple)) or len(draw_arg_descs) == 0:
            ok = False
            _err(
                diags,
                "DCE_DRAW_ARG_DESCS_EMPTY",
                "DCE draw_arg_descs must be a non-empty list/tuple",
                field="dce.draw_arg_descs",
            )
        else:
            for idx, desc in enumerate(draw_arg_descs):
                if not isinstance(desc, dict):
                    ok = False
                    _err(diags, "DCE_ARG_DESC_INVALID", f"draw_arg_desc[{idx}] must be a dict", field="dce.draw_arg_descs")
                    continue
                indexed_raw = desc.get("indexed", False)
                if not isinstance(indexed_raw, bool):
                    ok = False
                    _err(diags, "DCE_ARG_DESC_INVALID", f"draw_arg_desc[{idx}].indexed must be a bool", field="dce.draw_arg_descs")
                    continue
                indexed = indexed_raw

                addr_raw = desc.get("addr")
                addr: Optional[int] = None
                if addr_raw is None:
                    ok = False
                    _err(diags, "DCE_ARG_DESC_ZERO_ADDR", f"draw_arg_desc[{idx}] missing addr", field="arg_desc_addr")
                else:
                    parsed_addr = _as_int(addr_raw, min_val=0)
                    if parsed_addr is None or parsed_addr >= (1 << 40):
                        ok = False
                        _err(
                            diags,
                            "DCE_ARG_DESC_INVALID",
                            f"draw_arg_desc[{idx}] addr={addr_raw!r} invalid 40-bit GPU VA",
                            field="arg_desc_addr",
                        )
                    elif parsed_addr == 0:
                        ok = False
                        _err(diags, "DCE_ARG_DESC_ZERO_ADDR", f"draw_arg_desc[{idx}] addr is 0", field="arg_desc_addr")
                    elif (parsed_addr & 0x7) != 0:
                        ok = False
                        _err(
                            diags,
                            "DCE_ARG_DESC_UNALIGNED",
                            f"draw_arg_desc[{idx}] addr=0x{parsed_addr:x} not 8B-aligned",
                            field="arg_desc_addr",
                        )
                    else:
                        addr = parsed_addr

                expected_sz = 36 if indexed else 16
                size_raw = desc.get("size_bytes")
                size_bytes = _as_int(size_raw, min_val=0) if size_raw is not None else None
                if size_bytes is None or size_bytes < expected_sz:
                    ok = False
                    _err(
                        diags,
                        "DCE_DRAW_DATA_SIZE",
                        f"draw_arg_desc[{idx}] draw_data size {size_raw!r} < {expected_sz}B ({'indexed' if indexed else 'non-indexed'})",
                        field="draw_data_size",
                    )

                words_raw = desc.get("arg_desc_qwords")
                if words_raw is None:
                    ok = False
                    _err(diags, "DCE_ARG_DESC_MISSING_WORDS", f"draw_arg_desc[{idx}] missing arg_desc_qwords", field="arg_desc")
                else:
                    qws, qw_err, _qw_msg = _safe_u64_list(words_raw)
                    if qw_err is not None or qws is None or len(qws) == 0:
                        ok = False
                        _err(diags, "DCE_ARG_DESC_MISSING_WORDS", f"draw_arg_desc[{idx}] arg_desc_qwords empty or invalid", field="arg_desc")
                    else:
                        if not indexed and qws != [DCE_NON_INDEXED_ARG_DESC]:
                            ok = False
                            _err(
                                diags,
                                "DCE_NON_INDEXED_ARG_DESC_BAD",
                                f"non-indexed arg_desc {[hex(x) for x in qws]} != [0x{DCE_NON_INDEXED_ARG_DESC:016x}]",
                                field="arg_desc",
                            )
                        if indexed and tuple(qws) != DCE_INDEXED_ARG_DESC:
                            ok = False
                            _err(
                                diags,
                                "DCE_INDEXED_ARG_DESC_BAD",
                                f"indexed arg_desc {[hex(x) for x in qws]} != {[hex(x) for x in DCE_INDEXED_ARG_DESC]}",
                                field="arg_desc",
                            )

                if indexed:
                    it_raw = desc.get("index_type")
                    it = _as_int(it_raw) if it_raw is not None else None
                    if it is None or it not in (0, 1, 2):
                        ok = False
                        _err(
                            diags,
                            "DCE_INDEX_TYPE_INVALID",
                            f"indexed draw index_type={it_raw!r} not in {{0(U16),1(U32),2(U8)}}",
                            field="index_type",
                        )

                if addr is not None:
                    arg_desc_by_addr[addr] = {"indexed": indexed}

    qwords, err_kind, err_msg = _safe_u64_list(qwords_in)
    if err_kind == "unaligned":
        _err(diags, "DCE_UNALIGNED_STREAM", err_msg or "unaligned DCE stream", offset=0)
        checks["dce_ok"] = False
        return
    if err_kind is not None or qwords is None:
        _err(diags, "DCE_INVALID_STREAM", err_msg or "invalid DCE stream", offset=0)
        checks["dce_ok"] = False
        return

    if not qwords:
        _err(diags, "DCE_EMPTY_STREAM", "DCE QWORD stream is empty", offset=0)
        checks["dce_ok"] = False
        return

    i = 0
    pkt_count = 0
    has_terminate = False
    draws: List[Tuple[int, int, int]] = []

    while i < len(qwords):
        qw0 = qwords[i]
        op = (qw0 >> 56) & 0xFF
        off_bytes = i * 8
        if op not in VALID_DCE_OPCODES:
            ok = False
            _err(
                diags,
                "DCE_INVALID_OPCODE",
                f"Invalid DCE QWORD opcode 0x{op:02x} (valid: 0x01, 0x03..0x0a, 0x0c)",
                offset=off_bytes,
                field="opcode",
            )
            break

        if op == 0x01:  # DCE_PPP_STATE_UPDATE (1 QW)
            wc = (qw0 >> 46) & 0x3FF
            addr = (qw0 & ((1 << 46) - 1)) << 2
            if wc == 0:
                ok = False
                _err(diags, "DCE_PPP_ZERO_WORDS", "DCE_PPP_STATE_UPDATE has word_count=0", offset=off_bytes, field="word_count")
            if addr == 0:
                ok = False
                _err(diags, "DCE_PPP_ZERO_ADDR", "DCE_PPP_STATE_UPDATE has addr=0", offset=off_bytes, field="addr")
            if wc == 3:
                has_terminate = True
            i += 1
        elif op == 0x03:  # DCE_TESS_DDM_CONFIG (1 QW)
            if (qw0 >> 6) & ((1 << 50) - 1):
                _warn(diags, "DCE_TESS_RESERVED_BITS", "DCE_TESS_DDM_CONFIG has non-zero bits above [5:0]", offset=off_bytes)
            i += 1
        elif op == 0x04:  # DCE_SHADER_STATE_UPDATE (3 QW)
            if i + 3 > len(qwords):
                ok = False
                _err(diags, "DCE_SHADER_TRUNCATED", "DCE_SHADER_STATE_UPDATE requires 3 QWORDs", offset=off_bytes)
                break
            stage = (qw0 >> 53) & 0x7
            max_inst_m1 = (qw0 >> 41) & 0xFF
            qw2 = qwords[i + 2]
            if stage > 4:
                ok = False
                _err(diags, "DCE_SHADER_BAD_STAGE", f"DCE_SHADER_STATE stage={stage} > 4", offset=off_bytes, field="stage")
            if max_inst_m1 > 127:
                ok = False
                _err(diags, "DCE_SHADER_MAX_INST", f"DCE_SHADER_STATE max_instances={max_inst_m1 + 1} > 128", offset=off_bytes, field="max_instances_m1")
            if (qw2 & 0xF) != 0 or (qw2 >> 32) != 0:
                ok = False
                _err(
                    diags,
                    "DCE_SHADER_PDS_DATA_ALIGN",
                    f"DCE_SHADER_STATE2=0x{qw2:016x} must be 16B-aligned in [31:4] with [63:32]==0",
                    offset=off_bytes + 16,
                    field="pds_data_addr",
                )
            i += 3
        elif op == 0x05:  # DCE_PREDICATE_WRAPPER (2 QW)
            if i + 2 > len(qwords):
                ok = False
                _err(diags, "DCE_PRED_TRUNCATED", "DCE_PREDICATE_WRAPPER requires 2 QWORDs", offset=off_bytes)
                break
            wrapped = (qwords[i + 1] >> 32) & 0xFFFFFFFF
            if i + 2 + wrapped > len(qwords):
                ok = False
                _err(
                    diags,
                    "DCE_PRED_WRAP_OOB",
                    f"DCE_PREDICATE_WRAPPER wrapped_qword_count={wrapped} exceeds stream",
                    offset=off_bytes + 8,
                    field="wrapped_qword_count",
                )
            i += 2
        elif op == 0x06:  # DCE_DRAW_COMMAND (3..5 QW)
            ind_cnt = (qw0 >> 1) & 1
            multi = qw0 & 1
            needed = 3 + ind_cnt + multi
            if i + needed > len(qwords):
                ok = False
                _err(diags, "DCE_DRAW_TRUNCATED", f"DCE_DRAW_COMMAND requires {needed} QWORDs", offset=off_bytes)
                break
            topo = (qw0 >> 19) & 0xF
            if topo not in VALID_DCE_TOPOLOGIES:
                ok = False
                _err(diags, "DCE_DRAW_BAD_TOPOLOGY", f"Invalid DCE_PRIM_TOPOLOGY={topo}", offset=off_bytes, field="primitive_topology")
            qw1 = qwords[i + 1]
            qw2 = qwords[i + 2]
            arg_cnt = (qw1 >> 55) & 0x7
            arg_addr = (qw1 & ((1 << 37) - 1)) << 3
            draw_addr = (qw2 & ((1 << 46) - 1)) << 2
            if arg_cnt not in (1, 2):
                ok = False
                _err(diags, "DCE_DRAW_BAD_ARG_COUNT", f"arg_desc_count={arg_cnt} not in {{1, 2}}", offset=off_bytes + 8, field="arg_desc_count")
            if arg_addr == 0:
                ok = False
                _err(diags, "DCE_DRAW_ZERO_ARG_ADDR", "arg_desc_addr is 0", offset=off_bytes + 8, field="arg_desc_addr")
            if draw_addr == 0:
                ok = False
                _err(diags, "DCE_DRAW_ZERO_DATA_ADDR", "draw_data_addr is 0", offset=off_bytes + 16, field="draw_data_addr")
            if ind_cnt == 1:
                qw3 = qwords[i + 3]
                ind_addr = (qw3 & ((1 << 46) - 1)) << 2
                if ind_addr == 0:
                    ok = False
                    _err(
                        diags,
                        "DCE_DRAW_ZERO_INDIRECT_COUNT_ADDR",
                        "DCE_DRAW3 indirect_count_addr is 0 while indirect_count_present=1",
                        offset=off_bytes + 24,
                        field="indirect_count_addr",
                    )
            draws.append((off_bytes, arg_addr, arg_cnt))
            i += needed
        elif op == 0x07:  # DCE_DEPTH_BIAS_UPDATE (2 QW)
            if i + 2 > len(qwords):
                ok = False
                _err(diags, "DCE_DBIAS_TRUNCATED", "DCE_DEPTH_BIAS_UPDATE requires 2 QWORDs", offset=off_bytes)
                break
            i += 2
        elif op == 0x08:  # DCE_SAMPLE_MASK_UPDATE (1 QW)
            i += 1
        elif op == 0x09:  # DCE_SCISSOR_ARRAY_UPDATE (1 + count QW)
            table_sel = qw0 & 0xF
            cnt = ((qw0 >> 4) & 0xF) + 1
            if table_sel > 1:
                ok = False
                _err(diags, "DCE_SCISSOR_BAD_TABLE", f"scissor table_select={table_sel} > 1", offset=off_bytes, field="table_select")
            if i + 1 + cnt > len(qwords):
                ok = False
                _err(diags, "DCE_SCISSOR_TRUNCATED", f"DCE_SCISSOR_ARRAY_UPDATE requires {1 + cnt} QWORDs", offset=off_bytes)
                break
            for r in range(cnt):
                rect = qwords[i + 1 + r]
                min_x = rect & 0xFFFF
                max_x = (rect >> 16) & 0xFFFF
                min_y = (rect >> 32) & 0xFFFF
                max_y = (rect >> 48) & 0xFFFF
                if min_x > max_x or min_y > max_y:
                    ok = False
                    _err(
                        diags,
                        "DCE_SCISSOR_INVERTED",
                        f"scissor[{r}] inverted ({min_x}..{max_x}, {min_y}..{max_y})",
                        offset=off_bytes + (1 + r) * 8,
                    )
            i += 1 + cnt
        elif op == 0x0A:  # DCE_SCISSOR_DBIAS_EMIT (1 QW)
            i += 1
        elif op == 0x0C:  # DCE_BARRIER (1 QW)
            if (qw0 & ((1 << 56) - 1)) != 0:
                ok = False
                _err(diags, "DCE_BARRIER_NONZERO_RSVD", f"DCE_BARRIER reserved bits [55:0] non-zero (0x{qw0:016x})", offset=off_bytes)
            i += 1
        pkt_count += 1

    if draws:
        if draw_arg_descs is None:
            if require_descriptors:
                ok = False
                _err(
                    diags,
                    "DCE_MISSING_DRAW_ARG_DESCS",
                    "DCE stream contains draws but draw_arg_descs is missing",
                    field="dce.draw_arg_descs",
                )
        elif isinstance(draw_arg_descs, (list, tuple)) and len(draw_arg_descs) > 0:
            for d_off, arg_addr, arg_cnt in draws:
                if arg_addr == 0:
                    continue
                matched = arg_desc_by_addr.get(arg_addr)
                if matched is None:
                    ok = False
                    _err(
                        diags,
                        "DCE_DRAW_ARG_DESC_UNRESOLVED",
                        f"DCE draw at +{d_off} arg_desc_addr=0x{arg_addr:x} does not match any entry in draw_arg_descs",
                        offset=d_off + 8,
                        field="arg_desc_addr",
                    )
                elif arg_cnt in (1, 2):
                    expected_indexed = arg_cnt == 2
                    if matched["indexed"] != expected_indexed:
                        ok = False
                        _err(
                            diags,
                            "DCE_DRAW_ARG_DESC_MODE_MISMATCH",
                            f"DCE draw at +{d_off} arg_desc_count={arg_cnt} ({'indexed' if expected_indexed else 'non-indexed'}) "
                            f"mismatches descriptor at 0x{arg_addr:x} (indexed={matched['indexed']})",
                            offset=d_off + 8,
                            field="arg_desc_count",
                        )

    if require_terminate and not has_terminate:
        ok = False
        _err(
            diags,
            "DCE_MISSING_TERMINATE",
            "DCE stream missing PPP terminate packet (op=0x01, word_count=3)",
            offset=len(qwords) * 8,
        )

    checks["dce_ok"] = ok
    checks["dce_packets"] = pkt_count
    checks["dce_has_terminate"] = has_terminate


# ---------------------------------------------------------------------------
# 4. PPP_STATE & Indirect 16B Pixel Shader Table Validator
# ---------------------------------------------------------------------------

def ppp_expected_dwords(header: int) -> int:
    """Compute expected Volcanic PPP_STATE dword count from TA_STATE_HEADER."""
    cnt = 1
    if header & (1 << 0):
        cnt += 1  # ISPCTL
    if header & (1 << 1):
        cnt += 1  # ISPA front
    if header & (1 << 2):
        cnt += 1  # ISPB front
    if header & (1 << 3):
        cnt += 1  # ISPA back
    if header & (1 << 4):
        cnt += 1  # ISPB back
    if header & (1 << 7):
        cnt += 1  # PDS_DATA_ADDR
    if header & (1 << 8):
        cnt += 1  # PDS_SHADER_TABLE_FSR
    if header & (1 << 10):
        cnt += 2  # REGION_CLIP0..1
    if header & (1 << 11):
        vp_cnt = ((header >> 12) & 0xF) + 1
        cnt += 6 * vp_cnt
    if header & (1 << 16):
        cnt += 1  # WCLAMP
    if header & (1 << 17):
        cnt += 1  # OUTPUT_SEL
    if header & (1 << 18):
        cnt += 1  # VARYING0
    if header & (1 << 19):
        cnt += 1  # VARYING1
    if header & (1 << 20):
        cnt += 1  # VARYING2
    if header & (1 << 21):
        cnt += 1  # PPP_CTRL
    if header & (1 << 22):
        cnt += 1  # STREAM_OUT0
    if header & (1 << 23):
        cnt += 2  # STREAM_OUT1..2
    if header & (1 << 25):
        cnt += 2  # TERMINATE0..1
    return cnt


def validate_ppp_state(
    words_in: Any,
    diags: List[Diagnostic],
    checks: Dict[str, Any],
    *,
    pixel_shader_table: Optional[Dict[str, Any]] = None,
    require_descriptors: bool = False,
) -> None:
    """Validate Volcanic PPP_STATE buffer & optional 16B indirect Pixel Shader Table."""
    ok = True
    words, err_kind, err_msg = _safe_u32_list(words_in)
    if err_kind == "unaligned":
        _err(diags, "PPP_UNALIGNED_STREAM", err_msg or "unaligned PPP stream", offset=0)
        checks["ppp_ok"] = False
        return
    if err_kind is not None or words is None:
        _err(diags, "PPP_INVALID_STATE", err_msg or "invalid PPP state", offset=0)
        checks["ppp_ok"] = False
        return

    if not words:
        _err(diags, "PPP_EMPTY", "PPP_STATE buffer is empty", offset=0)
        checks["ppp_ok"] = False
        return

    hdr = words[0]
    legacy = hdr & TA_HEADER_LEGACY_REMOVED_BITS
    if legacy:
        ok = False
        bits = [b for b in (5, 6, 9) if legacy & (1 << b)]
        _err(
            diags,
            "PPP_ROGUE_INLINE_PDS_BIT",
            f"TA_STATE_HEADER=0x{hdr:08x} sets removed Rogue bit(s) {bits} (inline PDS/DBSC dropped on Volcanic)",
            offset=0,
            field="TA_STATE_HEADER",
        )
    unknown = hdr & ~(TA_HEADER_VALID_MASK | TA_HEADER_LEGACY_REMOVED_BITS)
    if unknown:
        ok = False
        _err(diags, "PPP_HEADER_RESERVED_BITS", f"TA_STATE_HEADER=0x{hdr:08x} sets unknown bits 0x{unknown:08x}", offset=0, field="TA_STATE_HEADER")

    shader_table_index: Optional[int] = None
    exp_dw = ppp_expected_dwords(hdr)
    if len(words) != exp_dw:
        ok = False
        _err(
            diags,
            "PPP_WORD_COUNT_MISMATCH",
            f"PPP_STATE has {len(words)} dwords, header 0x{hdr:08x} requires {exp_dw} dwords",
            offset=0,
            field="word_count",
        )
    else:
        cursor = 1
        bpres = False
        passtype_front: Optional[int] = None
        coeff_prog_present = False
        if hdr & (1 << 0):
            ispctl = words[cursor]
            bpres = bool((ispctl >> 18) & 1)
            cursor += 1
        if hdr & (1 << 1):
            ispa = words[cursor]
            passtype_front = (ispa >> 25) & 0x7
            if passtype_front not in (0, 1, 2, 5):
                _warn(diags, "PPP_ISPA_UNUSUAL_PASSTYPE", f"TA_STATE_ISPA passtype={passtype_front}", offset=cursor * 4)
            cursor += 1
        if hdr & (1 << 2):
            cursor += 1
        if hdr & (1 << 3):
            if (hdr & 1) and not bpres:
                _warn(diags, "PPP_BACK_FACE_WITHOUT_BPRES", "pres_ispctl_ba set while ISPCTL.bpres=0", offset=cursor * 4)
            cursor += 1
        if hdr & (1 << 4):
            cursor += 1
        if hdr & (1 << 7):
            pds_data = words[cursor]
            if pds_data == 0:
                ok = False
                _err(
                    diags,
                    "PPP_PDS_DATA_ZERO",
                    "TA_STATE_PDS_DATA_ADDR is 0",
                    offset=cursor * 4,
                    field="pds_data_addr",
                )
            elif (pds_data & 0xF) != 0:
                ok = False
                _err(
                    diags,
                    "PPP_PDS_DATA_UNALIGNED",
                    f"TA_STATE_PDS_DATA_ADDR=0x{pds_data:08x} not 16B-aligned",
                    offset=cursor * 4,
                    field="pds_data_addr",
                )
            cursor += 1
        if hdr & (1 << 8):
            fsr = words[cursor]
            coeff_prog_present = bool((fsr >> 31) & 1)
            fw = (fsr >> 29) & 0x3
            fh = (fsr >> 27) & 0x3
            fc0 = (fsr >> 24) & 0x7
            fc1 = (fsr >> 21) & 0x7
            shader_table_index = fsr & 0x1FFFFF
            checks["ppp_coeff_prog_present"] = coeff_prog_present
            if fw > 2 or fh > 2:
                ok = False
                _err(diags, "PPP_FSR_SIZE_INVALID", f"FSR size log2 ({fw}, {fh}) > 2 (max 4px)", offset=cursor * 4, field="fsr_size")
            if fc0 > 4 or fc1 > 4:
                ok = False
                _err(diags, "PPP_FSR_COMBINER_INVALID", f"FSR combiner ({fc0}, {fc1}) > 4", offset=cursor * 4, field="fsr_combiner")
            cursor += 1
        if hdr & (1 << 10):
            rc0, rc1 = words[cursor], words[cursor + 1]
            left, right = (rc0 >> 16) & 0x3FF, rc0 & 0x3FF
            top, bottom = (rc1 >> 16) & 0x3FF, rc1 & 0x3FF
            if left > right or top > bottom:
                ok = False
                _err(diags, "PPP_REGION_CLIP_INVERTED", f"region_clip ({left}..{right}, {top}..{bottom}) inverted", offset=cursor * 4)
            cursor += 2

    if pixel_shader_table is None:
        if require_descriptors and (hdr & (1 << 8)):
            ok = False
            _err(
                diags,
                "PPP_MISSING_PIXEL_SHADER_TABLE",
                "PPP_STATE sets pres_pds_shader_table_fsr (bit 8) but pixel_shader_table is missing",
                field="ppp.pixel_shader_table",
            )
    elif not isinstance(pixel_shader_table, dict):
        ok = False
        _err(
            diags,
            "PPP_PSTBL_INVALID",
            f"pixel_shader_table must be a dict, got {type(pixel_shader_table).__name__}",
            field="ppp.pixel_shader_table",
        )
    else:
        base_raw = pixel_shader_table.get("base_addr")
        base_va = _as_int(base_raw, min_val=0) if base_raw is not None else None
        if base_raw is None:
            ok = False
            _err(diags, "PPP_PSTBL_ZERO_BASE", "Pixel Shader Table missing base_addr", field="pixel_shader_table.base_addr")
        elif base_va is None or base_va >= (1 << 40):
            ok = False
            _err(
                diags,
                "PPP_PSTBL_INVALID",
                f"Pixel Shader Table base_addr={base_raw!r} invalid 40-bit VA",
                field="pixel_shader_table.base_addr",
            )
        elif base_va == 0:
            ok = False
            _err(diags, "PPP_PSTBL_ZERO_BASE", "Pixel Shader Table base_addr is 0", field="pixel_shader_table.base_addr")
        elif (base_va & 0xF) != 0:
            ok = False
            _err(
                diags,
                "PPP_PSTBL_UNALIGNED",
                f"Pixel Shader Table base_addr=0x{base_va:x} not 16B-aligned",
                field="pixel_shader_table.base_addr",
            )

        entries = pixel_shader_table.get("entries")
        if not isinstance(entries, (list, tuple)) or len(entries) == 0:
            ok = False
            _err(
                diags,
                "PPP_PSTBL_EMPTY",
                "Pixel Shader Table entries must be a non-empty list/tuple",
                field="pixel_shader_table.entries",
            )
        else:
            max_usc_shared_dwords = 0
            for idx, ent in enumerate(entries):
                ent_qws, ent_err, _ent_msg = (
                    _safe_u64_list(ent) if isinstance(ent, (list, tuple)) else (None, "invalid", "not a sequence")
                )
                if ent_err is not None or ent_qws is None or len(ent_qws) != 2:
                    ok = False
                    _err(diags, "PPP_PSTBL_ENTRY_LEN", f"PS table entry[{idx}] must be 2 QWORDs (16B)", offset=idx * 16)
                    continue
                _e0, e1 = ent_qws[0], ent_qws[1]
                prim_pack_en = (e1 >> 8) & 1
                disable_tri_merge = (e1 >> 9) & 1
                usc_unified_chunks = e1 & 0x7F
                pds_coeff_data_size = (e1 >> 22) & 0x1F
                pds_coeff_code_base = ((e1 >> 36) & 0xFFFFFFF) << 4
                max_usc_shared_dwords = max(max_usc_shared_dwords, usc_unified_chunks * 16)
                if prim_pack_en == 0:
                    ok = False
                    _err(
                        diags,
                        "PPP_PSTBL_PRIM_PACK_CLEAR",
                        f"PS table entry[{idx}] prim_pack_en (bit 8) is 0 (must be 1 on Volcanic)",
                        offset=idx * 16 + 8,
                        field="prim_pack_en",
                    )
                if (hdr & (1 << 8)) and coeff_prog_present and pds_coeff_code_base == 0 and pds_coeff_data_size > 0:
                    ok = False
                    _err(
                        diags,
                        "PPP_PSTBL_COEFF_BASE_ZERO",
                        f"PS table entry[{idx}] has coeff_prog_present=1 and pds_coeff_data_size={pds_coeff_data_size} with zero pds_coeff_code_base",
                        offset=idx * 16 + 8,
                        field="pds_coeff_code_base",
                    )
                if passtype_front in (1, 2) and disable_tri_merge == 0 and shader_table_index == idx:
                    _warn(
                        diags,
                        "PPP_PSTBL_TRI_MERGE_HAZARD",
                        f"PS table entry[{idx}] disable_tri_merge (bit 9) is 0 on non-opaque passtype={passtype_front}",
                        offset=idx * 16 + 8,
                        field="disable_tri_merge",
                    )
            checks["ppp_pstbl_max_shared_dwords"] = max_usc_shared_dwords
            if shader_table_index is not None and shader_table_index >= len(entries):
                ok = False
                _err(
                    diags,
                    "PPP_PSTBL_INDEX_OOB",
                    f"shader_table_index={shader_table_index} >= len(entries)={len(entries)}",
                    field="shader_table_index",
                )

    checks["ppp_ok"] = ok
    checks["ppp_header"] = f"0x{hdr:08x}"
    checks["ppp_dwords"] = len(words)


# ---------------------------------------------------------------------------
# 5. PBE / ISP / ZLS v2 Validator
# ---------------------------------------------------------------------------

def _validate_pbe_target(
    pbe: Dict[str, Any],
    diags: List[Diagnostic],
    checks: Dict[str, Any],
    *,
    prefix: str = "pbe",
) -> Tuple[bool, Optional[Tuple[int, int]]]:
    """Validate one Volcanic PBE state/reg target; returns (ok, (mrt_index, source_pos))."""
    ok = True
    mrt_pos: Optional[Tuple[int, int]] = None
    sw_raw = pbe.get("state_words")
    emptytile = False
    va = 0

    if sw_raw is None:
        ok = False
        _err(diags, "PBE_STATE_WORDS_LEN", "PBE requires 3 state words (missing state_words)", field=f"{prefix}.state_words")
    else:
        sw, sw_err, sw_msg = _safe_u32_list(sw_raw)
        if sw_err is not None or sw is None:
            ok = False
            _err(diags, "PBE_STATE_WORDS_LEN", f"PBE state_words invalid: {sw_msg}", field=f"{prefix}.state_words")
        elif len(sw) != 3:
            ok = False
            _err(diags, "PBE_STATE_WORDS_LEN", f"PBE requires 3 state words, got {len(sw)}", field=f"{prefix}.state_words")
        else:
            sw0, sw1, sw2 = sw
            emptytile = bool((sw1 >> 14) & 1)
            sw1_gamma = bool((sw1 >> 29) & 1)
            source_pos = (sw1 >> 23) & 0x7
            mrt_index = (sw2 >> 2) & 0xF
            source_format = sw2 & 0x3
            mrt_pos = (mrt_index, source_pos)
            va = sw0 | ((sw1 & 0x1FFF) << 32) | (((sw1 >> 13) & 1) << 47)

            if sw1_gamma and not bool(pbe.get("allow_downscale_gamma", False)):
                ok = False
                _err(
                    diags,
                    "PBE_SW1_GAMMA_DOWNSCALE_HAZARD",
                    "PBESTATE_STATE_WORD1[29] gamma=1 triggers 2x2 downscale on Volcanic silicon; use PBESTATE_REG_WORD0[6:5] gamma_reg for linear-to-sRGB",
                    field="PBESTATE_STATE_WORD1.gamma",
                )
            if source_format == 1:
                ok = False
                _err(
                    diags,
                    "PBE_RESERVED_SOURCE_FORMAT",
                    "PBESTATE_STATE_WORD2.source_format=1 is reserved",
                    field="PBESTATE_STATE_WORD2.source_format",
                )
            if "expected_mrt_index" in pbe and pbe["expected_mrt_index"] is not None:
                exp_mrt = _as_int(pbe["expected_mrt_index"], min_val=0, max_val=7)
                if exp_mrt is None or mrt_index != exp_mrt:
                    ok = False
                    _err(
                        diags,
                        "PBE_MRT_INDEX_MISMATCH",
                        f"PBESTATE_STATE_WORD2.mrt_index={mrt_index} != expected {pbe['expected_mrt_index']!r}",
                        field="PBESTATE_STATE_WORD2.mrt_index",
                    )
            if "expected_source_pos" in pbe and pbe["expected_source_pos"] is not None:
                exp_pos = _as_int(pbe["expected_source_pos"], min_val=0, max_val=7)
                if exp_pos is None or source_pos != exp_pos:
                    ok = False
                    _err(
                        diags,
                        "PBE_SOURCE_POS_MISMATCH",
                        f"PBESTATE_STATE_WORD1.source_pos={source_pos} != expected {pbe['expected_source_pos']!r}",
                        field="PBESTATE_STATE_WORD1.source_pos",
                    )
            if "expected_va" in pbe and pbe["expected_va"] is not None:
                exp_va = _as_int(pbe["expected_va"], min_val=0)
                if exp_va is None:
                    ok = False
                    _err(diags, "PBE_VA_MISMATCH", f"PBE expected_va invalid: {pbe['expected_va']!r}", field="PBESTATE_STATE_WORD0")
                elif va == (exp_va >> 2) and exp_va != 0:
                    ok = False
                    _err(
                        diags,
                        "PBE_ROGUE_SHIFT2_VA",
                        f"PBE STATE_WORD0..1 VA=0x{va:x} equals expected_va>>2 (0x{exp_va:x}>>2); Volcanic PBE uses raw byte VA (shift=0)",
                        field="PBESTATE_STATE_WORD0",
                    )
                elif va != exp_va:
                    ok = False
                    _err(diags, "PBE_VA_MISMATCH", f"PBE VA=0x{va:x} != expected 0x{exp_va:x}", field="PBESTATE_STATE_WORD0")
            if emptytile and (sw0 != 0 or sw2 != 0):
                ok = False
                _err(diags, "PBE_EMPTYTILE_NONZERO", "PBE emptytile=1 requires STATE_WORD0=0 and STATE_WORD2=0", field="emptytile")
            if not emptytile and va == 0 and pbe.get("expected_va") is None:
                ok = False
                _err(diags, "PBE_ZERO_VA", "Non-empty PBE emit has zero surface VA", field="PBESTATE_STATE_WORD0")
            if (sw2 >> 6) != 0:
                _warn(diags, "PBE_SW2_EXTRA_BITS", f"STATE_WORD2 has bits above [5:0] set (0x{sw2:08x})", field="PBESTATE_STATE_WORD2")

    rw_raw = pbe.get("reg_words")
    if rw_raw is None:
        ok = False
        _err(diags, "PBE_REG_WORDS_LEN", "PBE requires 3 64-bit reg words (missing reg_words)", field=f"{prefix}.reg_words")
    else:
        rw, rw_err, rw_msg = _safe_u64_list(rw_raw)
        if rw_err is not None or rw is None:
            ok = False
            _err(diags, "PBE_REG_WORDS_LEN", f"PBE reg_words invalid: {rw_msg}", field=f"{prefix}.reg_words")
        elif len(rw) != 3:
            ok = False
            _err(diags, "PBE_REG_WORDS_LEN", f"PBE requires 3 64-bit reg words, got {len(rw)}", field=f"{prefix}.reg_words")
        else:
            rw0, rw1, rw2 = rw
            sx = (rw0 >> 24) & 0x1F
            sy = (rw0 >> 29) & 0x1F
            sz = (rw0 >> 34) & 0x1F
            memlayout = (rw0 >> 22) & 0x3
            memlayout_en = (rw0 >> 8) & 1
            gamma_reg = (rw0 >> 5) & 0x3
            fbc_mode = (rw0 >> 3) & 0x3
            swiz = [(rw0 >> sh) & 0x7 for sh in (10, 13, 16, 19)]
            if sx > 15 or sy > 15 or sz > 15:
                ok = False
                _err(diags, "PBE_LOG2_DIM_OOB", f"PBE log2 dims ({sx},{sy},{sz}) exceed 15 (32K)", field="PBESTATE_REG_WORD0")
            if any(s not in PBE_VALID_SWIZ for s in swiz):
                ok = False
                _err(diags, "PBE_INVALID_SWIZ", f"PBE swiz_chan0..3={swiz} has reserved value >= 6", field="PBESTATE_REG_WORD0")
            if memlayout != 3 and memlayout_en == 0:
                ok = False
                _err(diags, "PBE_MEMLAYOUT_DISABLED", f"PBESTATE_REG_WORD0.memlayout_en=0 while memlayout={memlayout}", field="PBESTATE_REG_WORD0.memlayout_en")
            if gamma_reg > 1:
                ok = False
                _err(diags, "PBE_REG_GAMMA_INVALID", f"PBESTATE_REG_WORD0.gamma={gamma_reg} > 1", field="PBESTATE_REG_WORD0.gamma")
            min_x = (rw1 >> 48) & 0xFFFF
            max_x = (rw1 >> 32) & 0xFFFF
            min_y = (rw1 >> 16) & 0xFFFF
            max_y = rw1 & 0xFFFF
            if min_x > max_x or min_y > max_y or max_x >= 32768 or max_y >= 32768:
                ok = False
                _err(
                    diags,
                    "PBE_CLIP_BOUNDS",
                    f"PBE clip ({min_x}..{max_x}, {min_y}..{max_y}) invalid or >= 32768",
                    field="PBESTATE_REG_WORD1",
                )
            linestride_m1 = (rw2 >> 32) & 0xFFFF
            if memlayout == 0 and linestride_m1 < max_x:
                ok = False
                _err(
                    diags,
                    "PBE_LINESTRIDE_TOO_SMALL",
                    f"Linear PBE linestride={linestride_m1 + 1}px < maxclip_x+1={max_x + 1}px",
                    field="PBESTATE_REG_WORD2.linestride",
                )
            if fbc_mode != 0 and not emptytile and sw_raw is not None:
                if (va & FBCDC_INDIRECT_BIT) == 0 and not bool(pbe.get("allow_direct_fbcdc", False)):
                    ok = False
                    _err(
                        diags,
                        "PBE_FBCDC_NOT_INDIRECT",
                        f"PBE fbc_mode={fbc_mode} requires FBCDC bit 47 indirect descriptor VA (got 0x{va:x})",
                        field="PBESTATE_STATE_WORD1.address_top",
                    )
            if "fbcdc_desc" in pbe and pbe["fbcdc_desc"] is not None:
                if (
                    validate_fbcdc_descriptor(
                        pbe["fbcdc_desc"],
                        diags,
                        expected_tile_shape=fbc_mode if fbc_mode != 0 else None,
                        field_prefix=f"{prefix}.fbcdc_desc",
                    )
                    is None
                ):
                    ok = False
            checks[f"{prefix}_gamma_reg"] = gamma_reg
            checks[f"{prefix}_fbc_mode"] = fbc_mode

    return ok, mrt_pos


def validate_pbe_isp_zls(spec: Dict[str, Any], diags: List[Diagnostic], checks: Dict[str, Any]) -> None:
    """Validate Volcanic PBE STATE_WORD0..2 + REG_WORD0..2, ISP_CTL, and ZLS v2."""
    ok = True
    if not isinstance(spec, dict):
        checks["pbe_isp_zls_ok"] = False
        return

    max_mrt_source_pos = 0
    if "pbe" in spec:
        pbe = spec["pbe"]
        if not isinstance(pbe, dict) or not pbe:
            ok = False
            _err(diags, "PBE_INVALID_SECTION", "pbe must be a non-empty dict", field="pbe")
        else:
            targets = pbe.get("targets")
            if targets is not None:
                if not isinstance(targets, (list, tuple)) or len(targets) == 0:
                    ok = False
                    _err(diags, "PBE_INVALID_SECTION", "pbe.targets must be a non-empty list", field="pbe.targets")
                else:
                    seen_mrt: set[int] = set()
                    seen_pos: set[int] = set()
                    for idx, tgt in enumerate(targets):
                        if not isinstance(tgt, dict):
                            ok = False
                            _err(diags, "PBE_INVALID_SECTION", f"pbe.targets[{idx}] must be a dict", field="pbe.targets")
                            continue
                        t_ok, mrt_pos = _validate_pbe_target(tgt, diags, checks, prefix=f"pbe_rt{idx}")
                        if not t_ok:
                            ok = False
                        if mrt_pos is not None:
                            mrt_idx, src_pos = mrt_pos
                            max_mrt_source_pos = max(max_mrt_source_pos, src_pos)
                            if mrt_idx in seen_mrt:
                                ok = False
                                _err(diags, "PBE_DUPLICATE_MRT_INDEX", f"Duplicate MRT index {mrt_idx} in pbe.targets", field="PBESTATE_STATE_WORD2.mrt_index")
                            seen_mrt.add(mrt_idx)
                            if src_pos in seen_pos:
                                ok = False
                                _err(diags, "PBE_DUPLICATE_SOURCE_POS", f"Overlapping POUT source_pos {src_pos} in pbe.targets", field="PBESTATE_STATE_WORD1.source_pos")
                            seen_pos.add(src_pos)
                    checks["pbe_rt_count"] = len(targets)
                    checks["pbe_max_source_pos"] = max_mrt_source_pos
            else:
                t_ok, mrt_pos = _validate_pbe_target(pbe, diags, checks, prefix="pbe")
                if not t_ok:
                    ok = False
                if mrt_pos is not None:
                    max_mrt_source_pos = mrt_pos[1]

            pout_ctrl = pbe.get("pixel_output_ctrl")
            if pout_ctrl is not None:
                if not isinstance(pout_ctrl, dict):
                    ok = False
                    _err(diags, "PBE_INVALID_SECTION", "pbe.pixel_output_ctrl must be a dict", field="pbe.pixel_output_ctrl")
                else:
                    width = _as_int(pout_ctrl.get("width"), min_val=0, max_val=3)
                    pmask = _as_int(pout_ctrl.get("partition_mask"), min_val=0, max_val=0xFFFFFFFF)
                    if max_mrt_source_pos >= 4 and (width is None or width < 2):
                        ok = False
                        _err(
                            diags,
                            "PBE_POUT_CTRL_WIDTH_MISMATCH",
                            f"MRT source_pos={max_mrt_source_pos} (>4 dwords/px) requires CR_USC_PIXEL_OUTPUT_CTRL.width=2 (8DW), got {pout_ctrl.get('width')!r}",
                            field="CR_USC_PIXEL_OUTPUT_CTRL.width",
                        )
                    if pmask == 0:
                        ok = False
                        _err(
                            diags,
                            "PBE_POUT_CTRL_EMPTY_PARTITION_MASK",
                            "CR_USC_PIXEL_OUTPUT_CTRL.partition_mask=0 disables all USC output partitions",
                            field="CR_USC_PIXEL_OUTPUT_CTRL.partition_mask",
                        )

    if "isp" in spec:
        isp = spec["isp"]
        if not isinstance(isp, dict):
            ok = False
            _err(diags, "ISP_INVALID_SECTION", f"isp must be a dict, got {type(isp).__name__}", field="isp")
        elif not isp:
            ok = False
            _err(diags, "ISP_EMPTY_SECTION", "isp section is empty", field="isp")
        else:
            if not _require_fields(isp, REQUIRED_ISP_FIELDS, diags, code="ISP_MISSING_FIELD", prefix="isp"):
                ok = False
            if "isp_xtp_pipe_enable" in isp and isp["isp_xtp_pipe_enable"] is not None:
                pipe_mode = _as_int(isp["isp_xtp_pipe_enable"], min_val=0)
                if pipe_mode is None or pipe_mode > 2:
                    ok = False
                    _err(
                        diags,
                        "ISP_XTP_PIPE_MODE_OOB",
                        f"CR_ISP_XTP_PIPE_ENABLE={isp['isp_xtp_pipe_enable']!r} invalid (valid 0..2)",
                        field="CR_ISP_XTP_PIPE_ENABLE",
                    )
                elif max_mrt_source_pos >= 4 and pipe_mode != 2:
                    ok = False
                    _err(
                        diags,
                        "PBE_MRT_8DW_PIPE_MISMATCH",
                        f"MRT source_pos={max_mrt_source_pos} (>4 dwords/px) requires CR_ISP_XTP_PIPE_ENABLE=2 (8DW mode), got {pipe_mode}",
                        field="CR_ISP_XTP_PIPE_ENABLE",
                    )
            if "isp_aa" in isp and isp["isp_aa"] is not None:
                isp_aa = _as_int(isp["isp_aa"], min_val=0)
                if isp_aa is None or isp_aa > 3:
                    ok = False
                    _err(diags, "ISP_AA_INVALID", f"CR_ISP_AA={isp['isp_aa']!r} invalid (valid 0..3)", field="CR_ISP_AA")
            if "te_aa" in isp and isp["te_aa"] is not None:
                te_aa = _as_int(isp["te_aa"], min_val=0)
                if te_aa is None or te_aa not in VALID_TE_AA_MODES:
                    ok = False
                    _err(diags, "TE_AA_INVALID", f"CR_TE_AA={isp['te_aa']!r} not in {{0,1,5,7}}", field="CR_TE_AA")
            if "ppp_screen" in isp and isp["ppp_screen"] is not None:
                ps = _as_int(isp["ppp_screen"], min_val=0, max_val=0xFFFFFFFF)
                if ps is None:
                    ok = False
                    _err(diags, "PPP_SCREEN_RESERVED", f"CR_PPP_SCREEN={isp['ppp_screen']!r} invalid u32", field="CR_PPP_SCREEN")
                elif (ps & (1 << 15)) or (ps & (1 << 31)):
                    ok = False
                    _err(diags, "PPP_SCREEN_RESERVED", f"CR_PPP_SCREEN=0x{ps:08x} sets reserved bit 15 or 31", field="CR_PPP_SCREEN")
            if "isp_ctl" in isp and isp["isp_ctl"] is not None:
                isp_ctl = _as_int(isp["isp_ctl"], min_val=0, max_val=0xFFFFFFFF)
                if isp_ctl is None:
                    ok = False
                    _err(diags, "ISP_CTL_INVALID", f"CR_ISP_CTL={isp['isp_ctl']!r} invalid u32", field="CR_ISP_CTL")
                else:
                    tif = (isp_ctl >> 16) & 0x7
                    checks["isp_tiles_in_flight"] = tif
                    if tif == 0:
                        ok = False
                        _err(
                            diags,
                            "ISP_TILES_IN_FLIGHT_ZERO",
                            "CR_ISP_CTL[18:16] tiles_in_flight_pipe_ctl=0 disables all ISP pipes and locks up the 3D DM",
                            field="CR_ISP_CTL.tiles_in_flight",
                        )
                    else:
                        sh_dw = _as_int(isp.get("max_fs_shared_dwords"), min_val=0)
                        if sh_dw is None:
                            sh_dw = int(checks.get("ppp_pstbl_max_shared_dwords", 0))
                        pout_dw = _as_int(isp.get("pout_dwords"), min_val=1) or 2
                        aa_samples = _as_int(isp.get("samples"), min_val=1)
                        if aa_samples is None:
                            aa_mode = _as_int(isp.get("isp_aa"), min_val=0) or 0
                            aa_samples = 1 << aa_mode
                        cap_tif = calc_volcanic_tiles_in_flight(sh_dw, pout_dw, aa_samples)
                        checks["isp_tiles_in_flight_cap"] = cap_tif
                        if tif > cap_tif:
                            ok = False
                            _err(
                                diags,
                                "ISP_TILES_IN_FLIGHT_OVERFLOW",
                                f"CR_ISP_CTL tiles_in_flight={tif} exceeds capacity cap {cap_tif} (shared_dw={sh_dw}, pout_dw={pout_dw}, samples={aa_samples})",
                                field="CR_ISP_CTL.tiles_in_flight",
                            )

    if "zls_v2" in spec:
        zls = spec["zls_v2"]
        if not isinstance(zls, dict) or not zls:
            ok = False
            _err(diags, "ZLS_INVALID_SECTION", "zls_v2 must be a non-empty dict", field="zls_v2")
        else:
            zw_raw = zls.get("zls_words")
            if zw_raw is None:
                ok = False
                _err(diags, "ZLS_WORDS_LEN", "ZLS v2 requires 3 64-bit words (missing zls_words)", field="zls_v2.zls_words")
            else:
                zwords, zw_err, zw_msg = _safe_u64_list(zw_raw)
                if zw_err is not None or zwords is None:
                    ok = False
                    _err(diags, "ZLS_WORDS_LEN", f"ZLS v2 zls_words invalid: {zw_msg}", field="zls_v2.zls_words")
                elif len(zwords) != 3:
                    ok = False
                    _err(diags, "ZLS_WORDS_LEN", f"ZLS v2 requires 3 64-bit words, got {len(zwords)}", field="zls_v2.zls_words")
                else:
                    zw0, zw1, zw2 = zwords
                    sx = (zw0 >> 24) & 0x1F
                    sy = (zw0 >> 29) & 0x1F
                    twiddled = bool((zw0 >> 22) & 1)
                    min_x = (zw1 >> 48) & 0xFFFF
                    max_x_m1 = (zw1 >> 32) & 0xFFFF
                    min_y = (zw1 >> 16) & 0xFFFF
                    max_y_m1 = zw1 & 0xFFFF
                    stride_m1 = (zw2 >> 32) & 0xFFFF
                    if sx > 15 or sy > 15:
                        ok = False
                        _err(diags, "ZLS_LOG2_DIM_OOB", f"ZLS_WORD0 log2 dims ({sx},{sy}) > 15 (32K)", field="CR_ZLS_WORD0")
                    if min_x > max_x_m1 or min_y > max_y_m1 or max_x_m1 >= 32768 or max_y_m1 >= 32768:
                        ok = False
                        _err(
                            diags,
                            "ZLS_CLIP_BOUNDS",
                            f"ZLS_WORD1 bounds ({min_x}..{max_x_m1}, {min_y}..{max_y_m1}) invalid or >= 32768",
                            field="CR_ZLS_WORD1",
                        )
                    if (not twiddled) and stride_m1 == 0 and max_x_m1 > 0:
                        ok = False
                        _err(diags, "ZLS_LINEAR_ZERO_STRIDE", "Linear ZLS_WORD2 has stride_m1=0 for width > 1", field="CR_ZLS_WORD2")

            if "isp_zlsctl" in zls and zls["isp_zlsctl"] is not None and "isp_bgobjdepth" in zls and zls["isp_bgobjdepth"] is not None:
                zlsctl = _as_int(zls["isp_zlsctl"], min_val=0, max_val=0xFFFFFFFFFFFFFFFF)
                bgobjdepth = _as_int(zls["isp_bgobjdepth"], min_val=0, max_val=0xFFFFFFFF)
                if zlsctl is None or bgobjdepth is None:
                    ok = False
                    _err(diags, "ZLS_BGOBJDEPTH_INVALID", "isp_zlsctl or isp_bgobjdepth invalid integer", field="zls_v2")
                else:
                    zformat = (zlsctl >> 17) & 0x3
                    depth_clear = zls.get("depth_clear_f32")
                    checks["zls_effective_zformat"] = 0 if zlsctl == 0 else zformat
                    if zlsctl == 0 or zformat == 0:
                        # ZLS elided or F32Z: isp_bgobjdepth must use IEEE-754 F32 bits, never 0x00ffffff D24S8.
                        if bgobjdepth == 0x00FFFFFF and (depth_clear is None or abs(float(depth_clear) - 1.0) > 1e-6):
                            ok = False
                            _err(
                                diags,
                                "ZLS_BGOBJDEPTH_NOT_F32Z",
                                "isp_bgobjdepth=0x00ffffff (D24S8) encoded when effective Z format is F32Z (CR_ISP_ZLSCTL=0 / zformat=0)",
                                field="CR_ISP_BGOBJDEPTH",
                            )
                        elif bgobjdepth == 0x00FFFFFF and (depth_clear is None or float(depth_clear) == 1.0):
                            # 1.0f in F32Z is 0x3f800000, whereas 0x00ffffff is D24S8 max!
                            ok = False
                            _err(
                                diags,
                                "ZLS_BGOBJDEPTH_NOT_F32Z",
                                "isp_bgobjdepth=0x00ffffff (D24S8) used for depth clear when F32Z (0x3f800000 for 1.0f) is required",
                                field="CR_ISP_BGOBJDEPTH",
                            )
                        elif depth_clear is not None:
                            exp_f32z = struct.unpack("<I", struct.pack("<f", float(depth_clear)))[0]
                            if bgobjdepth != exp_f32z:
                                ok = False
                                _err(
                                    diags,
                                    "ZLS_BGOBJDEPTH_NOT_F32Z",
                                    f"isp_bgobjdepth=0x{bgobjdepth:08x} != F32Z(0x{exp_f32z:08x}) for clear={depth_clear!r}",
                                    field="CR_ISP_BGOBJDEPTH",
                                )
                    elif zformat == 1:
                        # D24S8: 24-bit UNORM depth
                        if bgobjdepth > 0x00FFFFFF or bgobjdepth == 0x3F800000:
                            ok = False
                            _err(
                                diags,
                                "ZLS_BGOBJDEPTH_FORMAT_MISMATCH",
                                f"isp_bgobjdepth=0x{bgobjdepth:08x} exceeds 24-bit D24S8 range when zformat=1",
                                field="CR_ISP_BGOBJDEPTH",
                            )
                    elif zformat == 2:
                        if bgobjdepth > 0xFFFF:
                            ok = False
                            _err(
                                diags,
                                "ZLS_BGOBJDEPTH_FORMAT_MISMATCH",
                                f"isp_bgobjdepth=0x{bgobjdepth:08x} exceeds 16-bit U16 range when zformat=2",
                                field="CR_ISP_BGOBJDEPTH",
                            )

    if "clear_attachments" in spec:
        ca = spec["clear_attachments"]
        if not isinstance(ca, dict) or not ca:
            ok = False
            _err(diags, "ISP_CLEAR_INVALID_SECTION", "clear_attachments must be a non-empty dict", field="clear_attachments")
        else:
            aspects_raw = ca.get("aspects")
            if not isinstance(aspects_raw, (list, tuple, set)) or not aspects_raw:
                ok = False
                _err(diags, "ISP_CLEAR_INVALID_SECTION", "clear_attachments.aspects must be non-empty", field="clear_attachments.aspects")
            else:
                aspects = {str(a).lower() for a in aspects_raw}
                ds_only = bool(aspects & {"depth", "stencil"}) and not bool(ca.get("has_color0_draw", False))
                if ds_only:
                    if not bool(ca.get("tag_write_disable", False)):
                        ok = False
                        _err(
                            diags,
                            "ISP_CLEAR_DS_TAG_WRITE_ENABLED",
                            "Depth/stencil-only CmdClearAttachments without color0 draw must set TA_STATE_ISPA.tagwritedisable=1",
                            field="TA_STATE_ISPA.tagwritedisable",
                        )
                    passtype = _as_int(ca.get("passtype"), min_val=0)
                    if passtype != 1:
                        ok = False
                        _err(
                            diags,
                            "ISP_CLEAR_DS_NOT_TRANSLUCENT",
                            f"Depth/stencil-only CmdClearAttachments without color0 draw must use passtype=1 (TRANSLUCENT), got {ca.get('passtype')!r}",
                            field="TA_STATE_ISPA.passtype",
                        )
                if "depth" in aspects:
                    if bool(ca.get("dwrite_disable", True)):
                        ok = False
                        _err(
                            diags,
                            "ISP_CLEAR_DEPTH_WRITE_DISABLED",
                            "Depth CmdClearAttachments requires dwritedisable=0",
                            field="TA_STATE_ISPA.dwritedisable",
                        )
                    if ca.get("any_draw_writes_depth") is False:
                        ok = False
                        _err(
                            diags,
                            "ISP_CLEAR_DEPTH_FLAG_UNSET",
                            "Depth CmdClearAttachments must mark any_draw_writes_depth=True so ZLS store is not elided",
                            field="clear_attachments.any_draw_writes_depth",
                        )
                if "stencil" in aspects:
                    swmask = _as_int(ca.get("swmask"), min_val=0, max_val=0xFF)
                    if (
                        not bool(ca.get("stencil_test_enable", False))
                        or str(ca.get("stencil_dppass_op", "")).upper() != "REPLACE"
                        or swmask is None
                        or swmask == 0
                    ):
                        ok = False
                        _err(
                            diags,
                            "ISP_CLEAR_STENCIL_STATE_INVALID",
                            "Stencil CmdClearAttachments requires stencil_test_enable=True, stencil_dppass_op='REPLACE', and non-zero swmask",
                            field="TA_STATE_ISPB",
                        )
                    if ca.get("any_draw_writes_stencil") is False:
                        ok = False
                        _err(
                            diags,
                            "ISP_CLEAR_STENCIL_FLAG_UNSET",
                            "Stencil CmdClearAttachments must mark any_draw_writes_stencil=True so ZLS stencil store is not elided",
                            field="clear_attachments.any_draw_writes_stencil",
                        )

    for sec_name, code in (("eot_usc", "PBE_EOT_WOP_ORDER_INVALID"), ("bgnd_usc", "PBE_BGND_USC_INVALID")):
        if sec_name in spec:
            usc_sec = spec[sec_name]
            if isinstance(usc_sec, dict):
                words = usc_sec.get("words")
                fbcdc_flag = bool(usc_sec.get("fbcdc_active", False))
                req_end = bool(usc_sec.get("require_end", True))
            else:
                words = usc_sec
                fbcdc_flag = False
                req_end = True
            u_words, u_err, u_msg = _safe_u32_list(words)
            if u_err is not None or u_words is None:
                ok = False
                _err(diags, code, f"{sec_name} invalid u32 words: {u_msg}", field=sec_name)
            else:
                u_ok, u_errs = validate_usc_3d_stream(u_words, require_end=req_end, fbcdc_active=fbcdc_flag)
                if not u_ok:
                    ok = False
                    for e in u_errs:
                        _err(diags, code, f"{sec_name}: {e}", field=sec_name)

    checks["pbe_isp_zls_ok"] = ok


# ---------------------------------------------------------------------------
# 6. PDS & TEXSTATE Validator
# ---------------------------------------------------------------------------

def validate_pds_texstate(
    spec: Dict[str, Any],
    diags: List[Diagnostic],
    checks: Dict[str, Any],
    *,
    strict_shipping_pds: bool = True,
) -> None:
    """Validate Volcanic PDS DOUTU/DOUTD and TEXSTATE 32K / raw-byte-VA / smpcnt descriptors."""
    ok = True
    checks["strict_shipping_pds"] = strict_shipping_pds
    if not isinstance(spec, dict):
        checks["pds_texstate_ok"] = False
        return

    if "pds" in spec:
        pds = spec["pds"]
        if not isinstance(pds, dict):
            ok = False
            _err(diags, "PDS_INVALID_SECTION", f"pds must be a dict, got {type(pds).__name__}", field="pds")
        elif not pds:
            ok = False
            _err(diags, "PDS_EMPTY_SECTION", "pds section is empty", field="pds")
        else:
            if not _require_fields(pds, REQUIRED_PDS_FIELDS, diags, code="PDS_MISSING_FIELD", prefix="pds"):
                ok = False
            if "doutu_src0" in pds and pds["doutu_src0"] is not None:
                src0 = _as_int(pds["doutu_src0"], min_val=0, max_val=0xFFFFFFFFFFFFFFFF)
                if src0 is None:
                    ok = False
                    _err(diags, "PDS_INVALID_SECTION", f"pds.doutu_src0 invalid u64: {pds['doutu_src0']!r}", field="DOUTU_SRC0")
                else:
                    exe_addr = (src0 & 0x3FFFFFFF) << 2
                    temps = (src0 >> 33) & 0x7F
                    if exe_addr == 0:
                        ok = False
                        _err(diags, "PDS_DOUTU_ZERO_EXE_ADDR", "DOUTU SRC0 exe_addr is 0", field="DOUTU_SRC0.exe_addr")
                    if "expected_exe_addr" in pds and pds["expected_exe_addr"] is not None:
                        exp = _as_int(pds["expected_exe_addr"], min_val=0)
                        if exp is None:
                            ok = False
                            _err(diags, "PDS_DOUTU_ADDR_MISMATCH", f"invalid expected_exe_addr={pds['expected_exe_addr']!r}", field="doutu.exe_addr")
                        elif (exp & 0x3) != 0:
                            ok = False
                            _err(diags, "PDS_DOUTU_EXE_UNALIGNED", f"expected_exe_addr 0x{exp:x} not 4B-aligned", field="doutu.exe_addr")
                        elif exe_addr != exp:
                            # Catch Rogue [31:2] packing mistake where unshifted addr lands in [31:2]
                            if (src0 & 0xFFFFFFFF) == exp:
                                _err(
                                    diags,
                                    "PDS_DOUTU_ROGUE_UNSHIFTED",
                                    f"DOUTU SRC0=0x{src0:016x} placed raw unshifted exe_addr in [31:0] (Rogue layout); Volcanic requires exe_addr>>2 in [29:0]",
                                    field="DOUTU_SRC0",
                                )
                            else:
                                _err(diags, "PDS_DOUTU_ADDR_MISMATCH", f"DOUTU exe_addr=0x{exe_addr:x} != expected 0x{exp:x}", field="DOUTU_SRC0")
                            ok = False
                    if temps > 128:
                        ok = False
                        _err(diags, "PDS_DOUTU_TEMPS_OOB", f"DOUTU temps={temps} exceeds 7-bit range", field="DOUTU_SRC0.temps")

            if "doutd_src0" in pds and pds["doutd_src0"] is not None:
                d0 = _as_int(pds["doutd_src0"], min_val=0, max_val=0xFFFFFFFFFFFFFFFF)
                if d0 is None:
                    ok = False
                    _err(diags, "PDS_INVALID_SECTION", f"pds.doutd_src0 invalid u64: {pds['doutd_src0']!r}", field="DOUTD_SRC0")
                else:
                    # Rogue SLCMODE lives at bit 62 — must be 0 on Volcanic!
                    if (d0 >> 62) & 1:
                        ok = False
                        _err(
                            diags,
                            "PDS_DOUTD_ROGUE_SLCMODE_BIT62",
                            f"DOUTD SRC0=0x{d0:016x} sets bit 62 (Rogue SLCMODE); forbidden on Volcanic",
                            field="DOUTD_SRC0",
                        )
                    if (d0 >> 61) & 1:
                        ok = False
                        _err(diags, "PDS_DOUTD_RESERVED_BIT61", f"DOUTD SRC0=0x{d0:016x} sets reserved bit 61", field="DOUTD_SRC0")
                    sbase = d0 & ((1 << 48) - 1)
                    if sbase == 0:
                        ok = False
                        _err(diags, "PDS_DOUTD_ZERO_SBASE", "DOUTD SRC0 sbase[47:0] is 0", field="DOUTD_SRC0.sbase")

            if "doutd_src1" in pds and pds["doutd_src1"] is not None:
                d1 = _as_int(pds["doutd_src1"], min_val=0, max_val=0xFFFFFFFF)
                if d1 is None:
                    ok = False
                    _err(diags, "PDS_INVALID_SECTION", f"pds.doutd_src1 invalid u32: {pds['doutd_src1']!r}", field="DOUTD_SRC1")
                else:
                    bsize = d1 & 0xFFF
                    rsvd_bit12 = (d1 >> 12) & 1
                    rsvd_hi = (d1 >> 26) & 0x3
                    if bsize == 0:
                        ok = False
                        _err(diags, "PDS_DOUTD_ZERO_BSIZE", "DOUTD SRC1 bsize[11:0] is 0", field="DOUTD_SRC1.bsize")
                    if rsvd_bit12 != 0 or rsvd_hi != 0:
                        ok = False
                        _err(diags, "PDS_DOUTD_SRC1_RSVD", f"DOUTD SRC1 reserved bits [27:26,12] non-zero (0x{d1:08x})", field="DOUTD_SRC1")

            if "dout_insts" in pds and pds["dout_insts"] is not None:
                insts, inst_err, inst_msg = _safe_u32_list(pds["dout_insts"])
                if inst_err is not None or insts is None:
                    ok = False
                    _err(diags, "PDS_INVALID_SECTION", f"pds.dout_insts invalid: {inst_msg}", field="pds.dout_insts")
                elif len(insts) == 0:
                    ok = False
                    _err(diags, "PDS_DOUT_INSTS_EMPTY", "pds.dout_insts is empty", field="pds.dout_insts")
                else:
                    for idx, inst in enumerate(insts):
                        op = inst & 0xF0000007
                        if op not in VALID_PDS_DOUT_OPCODES:
                            ok = False
                            _err(
                                diags,
                                "PDS_DOUT_INVALID_OPCODE",
                                f"PDS DOUT inst[{idx}]=0x{inst:08x} opcode 0x{op:08x} not in DOUTD/DOUTW/DOUTU/DOUTC/DOUTI",
                                offset=idx * 4,
                            )

            if strict_shipping_pds:
                if "coeff_doutu_src0" in pds and pds["coeff_doutu_src0"] is not None:
                    c_src0 = _as_int(pds["coeff_doutu_src0"], min_val=0, max_val=0xFFFFFFFFFFFFFFFF)
                    if c_src0 is None:
                        ok = False
                        _err(diags, "PDS_COEFF_DOUTU_MODE_INVALID", "pds.coeff_doutu_src0 invalid u64", field="pds.coeff_doutu_src0")
                    else:
                        c_exe = (c_src0 & 0x3FFFFFFF) << 2
                        c_mode = (c_src0 >> 32) & 1
                        if c_exe == 0 or c_mode != 0:
                            ok = False
                            _err(
                                diags,
                                "PDS_COEFF_DOUTU_MODE_INVALID",
                                f"Shipping PDS coeff DOUTU requires non-zero exe_addr and mode=0 (got exe=0x{c_exe:x}, mode={c_mode})",
                                field="pds.coeff_doutu_src0",
                            )
                if "main_usc_doutu_src0" in pds and pds["main_usc_doutu_src0"] is not None:
                    m_src0 = _as_int(pds["main_usc_doutu_src0"], min_val=0, max_val=0xFFFFFFFFFFFFFFFF)
                    if m_src0 is None:
                        ok = False
                        _err(diags, "PDS_MAIN_DOUTU_MODE_MISSING", "pds.main_usc_doutu_src0 invalid u64", field="pds.main_usc_doutu_src0")
                    else:
                        m_exe = (m_src0 & 0x3FFFFFFF) << 2
                        m_mode = (m_src0 >> 32) & 1
                        if m_exe == 0 or m_mode != 1:
                            ok = False
                            _err(
                                diags,
                                "PDS_MAIN_DOUTU_MODE_MISSING",
                                f"Shipping PDS main USC DOUTU requires non-zero exe_addr and mode=1 barrier (got exe=0x{m_exe:x}, mode={m_mode})",
                                field="pds.main_usc_doutu_src0",
                            )
                if "end_inst" in pds and pds["end_inst"] is not None:
                    end_inst = _as_int(pds["end_inst"], min_val=0, max_val=0xFFFFFFFF)
                    if end_inst is None or end_inst != 0xF8001002:
                        ok = False
                        _err(
                            diags,
                            "PDS_SHIPPING_END_OPCODE_INVALID",
                            f"Shipping PDS requires HALT end instruction 0xf8001002, got {pds['end_inst']!r}",
                            field="pds.end_inst",
                        )

    if "texstate" in spec:
        ts = spec["texstate"]
        if not isinstance(ts, dict) or not ts:
            ok = False
            _err(diags, "TEXSTATE_INVALID_SECTION", "texstate must be a non-empty dict", field="texstate")
        else:
            img_raw = ts.get("image_words")
            if img_raw is None:
                ok = False
                _err(diags, "TEXSTATE_IMAGE_WORDS_LEN", "TEXSTATE requires 3 or 4 64-bit image words (missing image_words)", field="texstate.image_words")
            else:
                img, img_err, img_msg = _safe_u64_list(img_raw)
                if img_err is not None or img is None:
                    ok = False
                    _err(diags, "TEXSTATE_IMAGE_WORDS_LEN", f"TEXSTATE image_words invalid: {img_msg}", field="texstate.image_words")
                elif len(img) < 3 or len(img) > 4:
                    ok = False
                    _err(diags, "TEXSTATE_IMAGE_WORDS_LEN", f"TEXSTATE requires 3 or 4 64-bit image words, got {len(img)}", field="texstate.image_words")
                else:
                    w0, w1, w2 = img[0], img[1], img[2]
                    textype = w0 & 0x7
                    texformat = (w0 >> 15) & 0xFF
                    width_m1 = (w0 >> 27) & 0x7FFF
                    height_m1 = (w0 >> 42) & 0x7FFF
                    top_junk = (w0 >> 57) & 0x7F
                    if textype > 5:
                        ok = False
                        _err(diags, "TEXSTATE_BAD_TEXTYPE", f"IMAGE_WORD0 textype={textype} > 5", field="IMAGE_WORD0.textype")
                    if texformat == TEXSTATE_LEGACY_F10F11F11:
                        ok = False
                        _err(
                            diags,
                            "TEXSTATE_F10F11F11_WRONG_CODE",
                            "IMAGE_WORD0 texformat=58 is wrong for F10F11F11 on Volcanic (silicon enum is 61)",
                            field="IMAGE_WORD0.texformat",
                        )
                    if "expected_texformat" in ts and ts["expected_texformat"] is not None:
                        exp_fmt = _as_int(ts["expected_texformat"], min_val=0, max_val=255)
                        if exp_fmt is None or texformat != exp_fmt:
                            ok = False
                            _err(
                                diags,
                                "TEXSTATE_FORMAT_MISMATCH",
                                f"IMAGE_WORD0 texformat={texformat} != expected {ts['expected_texformat']!r}",
                                field="IMAGE_WORD0.texformat",
                            )
                    if top_junk != 0:
                        ok = False
                        _err(
                            diags,
                            "TEXSTATE_UPSTREAM_14B_WIDTH_HEIGHT_DRIFT",
                            f"IMAGE_WORD0 bits [63:57]=0x{top_junk:02x} non-zero; indicates upstream 14b [62:49] height packing instead of DXT-48-1536 15b [56:42]/[41:27]",
                            field="IMAGE_WORD0",
                        )
                    if "expected_width" in ts and ts["expected_width"] is not None:
                        exp_w = _as_int(ts["expected_width"], min_val=1)
                        if exp_w is None or (width_m1 + 1) != exp_w:
                            ok = False
                            _err(
                                diags,
                                "TEXSTATE_WIDTH_MISMATCH",
                                f"IMAGE_WORD0 width={width_m1 + 1} != expected {ts['expected_width']!r}",
                                field="IMAGE_WORD0.width",
                            )
                    if "expected_height" in ts and ts["expected_height"] is not None:
                        exp_h = _as_int(ts["expected_height"], min_val=1)
                        if exp_h is None or (height_m1 + 1) != exp_h:
                            ok = False
                            _err(
                                diags,
                                "TEXSTATE_HEIGHT_MISMATCH",
                                f"IMAGE_WORD0 height={height_m1 + 1} != expected {ts['expected_height']!r}",
                                field="IMAGE_WORD0.height",
                            )

                    texaddr = (w1 & ((1 << 45) - 1)) | (((w1 >> 45) & 1) << 47)
                    if "expected_va" in ts and ts["expected_va"] is not None:
                        exp_va = _as_int(ts["expected_va"], min_val=0)
                        if exp_va is None:
                            ok = False
                            _err(diags, "TEXSTATE_VA_MISMATCH", f"invalid expected_va={ts['expected_va']!r}", field="IMAGE_WORD1.texaddr")
                        elif texaddr == (exp_va >> 2) and exp_va != 0:
                            ok = False
                            _err(
                                diags,
                                "TEXSTATE_ROGUE_SHIFT2_VA",
                                f"IMAGE_WORD1 texaddr=0x{texaddr:x} equals expected_va>>2; DXT-48-1536 uses raw byte VA ([44:0]+[45]=VA[47])",
                                field="IMAGE_WORD1.texaddr",
                            )
                        elif texaddr != exp_va:
                            ok = False
                            _err(diags, "TEXSTATE_VA_MISMATCH", f"IMAGE_WORD1 texaddr=0x{texaddr:x} != expected 0x{exp_va:x}", field="IMAGE_WORD1.texaddr")
                    elif texaddr == 0:
                        ok = False
                        _err(diags, "TEXSTATE_ZERO_VA", "IMAGE_WORD1 texaddr is 0", field="IMAGE_WORD1.texaddr")

                    if textype == 5:  # BUFFER_LOOKUP
                        buf_off = w2 & 0x7FFFFFFF
                        buf_w_m1 = (w2 >> 31) & 0xFFFFFFFF
                        if (w2 >> 63) != 0:
                            ok = False
                            _err(diags, "TEXSTATE_BUFFER_RSVD_BIT63", "BUFFER_IMAGE_WORD2 bit 63 is reserved and must be 0", field="BUFFER_IMAGE_WORD2")
                        checks["texstate_buffer_offset"] = buf_off
                        checks["texstate_buffer_width"] = buf_w_m1 + 1
                    else:
                        baselevel = w2 & 0xF
                        twocomp_gamma = (w2 >> 4) & 0x3
                        smpcnt = (w2 >> 6) & 0x3
                        fmt_flags = (w2 >> 8) & 0x3
                        num_mip_levels = (w2 >> 10) & 0xF
                        checks["texstate_samples"] = 1 << smpcnt
                        checks["texstate_num_mip_levels"] = num_mip_levels
                        checks["texstate_fmt_flags"] = fmt_flags
                        checks["texstate_baselevel"] = baselevel
                        if twocomp_gamma == 2:
                            ok = False
                            _err(diags, "TEXSTATE_BAD_TWOCOMP_GAMMA", "IMAGE_WORD2.twocomp_gamma=2 is reserved (valid 0,1,3)", field="IMAGE_WORD2.twocomp_gamma")
                        if "expected_num_mip_levels" in ts and ts["expected_num_mip_levels"] is not None:
                            exp_m = _as_int(ts["expected_num_mip_levels"], min_val=0, max_val=15)
                            if exp_m is None or num_mip_levels != exp_m:
                                ok = False
                                _err(
                                    diags,
                                    "TEXSTATE_MIP_LEVELS_MISMATCH",
                                    f"IMAGE_WORD2.num_mip_levels={num_mip_levels} != expected {ts['expected_num_mip_levels']!r}",
                                    field="IMAGE_WORD2.num_mip_levels",
                                )
                        if "expected_samples" in ts and ts["expected_samples"] is not None:
                            exp_s = _as_int(ts["expected_samples"], min_val=1)
                            if exp_s is None or (1 << smpcnt) != exp_s:
                                ok = False
                                _err(
                                    diags,
                                    "TEXSTATE_SMPCNT_MISMATCH",
                                    f"IMAGE_WORD2.smpcnt[7:6] encodes {1 << smpcnt}x != expected {ts['expected_samples']!r}x",
                                    field="IMAGE_WORD2.smpcnt",
                                )
                    if len(img) == 4:
                        w3 = img[3]
                        img_fbc = (w3 >> 49) & 0x3
                        astc_flag = bool((w3 >> 48) & 1)
                        checks["texstate_fbc_mode"] = img_fbc
                        checks["texstate_astc"] = astc_flag
                        if img_fbc != 0 and ((w1 >> 45) & 1) == 0 and not bool(ts.get("allow_direct_fbcdc", False)):
                            ok = False
                            _err(
                                diags,
                                "TEXSTATE_FBCDC_NOT_INDIRECT",
                                f"IMAGE_WORD3.fbc_mode={img_fbc} requires IMAGE_WORD1 bit 45 (VA[47]) indirect FBCDC encoding",
                                field="IMAGE_WORD1.texaddr_top",
                            )
                        if "fbcdc_desc" in ts and ts["fbcdc_desc"] is not None:
                            if (
                                validate_fbcdc_descriptor(
                                    ts["fbcdc_desc"],
                                    diags,
                                    expected_tile_shape=img_fbc if img_fbc != 0 else None,
                                    field_prefix="texstate.fbcdc_desc",
                                )
                                is None
                            ):
                                ok = False

            if "sampler_word1" not in ts or ts["sampler_word1"] is None:
                ok = False
                _err(diags, "TEXSTATE_MISSING_SAMPLER_WORD1", "texstate missing required sampler_word1", field="texstate.sampler_word1")
            else:
                sw1 = _as_int(ts["sampler_word1"], min_val=0, max_val=0xFFFFFFFFFFFFFFFF)
                if sw1 is None:
                    ok = False
                    _err(diags, "TEXSTATE_SAMPLER1_RSVD", f"SAMPLER_WORD1={ts['sampler_word1']!r} invalid u64", field="SAMPLER_WORD1")
                elif (sw1 >> 12) != 0:
                    ok = False
                    _err(diags, "TEXSTATE_SAMPLER1_RSVD", f"SAMPLER_WORD1=0x{sw1:016x} has bits above [11:0] set", field="SAMPLER_WORD1")

    checks["pds_texstate_ok"] = ok


# ---------------------------------------------------------------------------
# 7. Volcanic MMUv4 Page-Table Walk, PxE Encoding & Laguna Coherency Validator
# ---------------------------------------------------------------------------

MMUV4_VA_BITS = 40
MMUV4_PA_BITS = 40
MMUV4_AXCACHE_SHIFT = 58
MMUV4_AXCACHE_MASK = 0xF << MMUV4_AXCACHE_SHIFT
MMUV4_AXCACHE_UNCACHED = 0x3  # Normal Non-Cacheable Bufferable
MMUV4_AXCACHE_CACHED = 0xF    # Write-Back Read/Write-Allocate

MMUV4_LEVEL_NAMES = {0: "PT", 1: "PD", 2: "PC", 3: "RSVD"}


def _jones_req_name(req_id: int) -> str:
    if req_id == 0x00:
        return "IPP"
    if 0x01 <= req_id <= 0x0E:
        return "DCE"
    if 0x0F <= req_id <= 0x13:
        return "TDM"
    if req_id == 0x14:
        return "PM"
    if 0x15 <= req_id <= 0x1F:
        return "CDM"
    if req_id == 0x20:
        return "FW"
    if req_id == 0x21:
        return "FW_DMA"
    if 0x22 <= req_id <= 0x31:
        return "TE"
    if 0x32 <= req_id <= 0x34:
        return "RCE"
    return f"REQ_0x{req_id:02x}"


def decode_mmu_fault_status(status1: int, status2: int) -> Dict[str, Any]:
    """Decode Volcanic S7_TOP MMU_FAULT_STATUS1 (0xE150) & STATUS2 (0xE158)."""
    s1 = int(status1) & 0xFFFFFFFFFFFFFFFF
    s2 = int(status2) & 0xFFFFFFFFFFFFFFFF
    level = (s1 >> 62) & 0x3
    req_id = (s1 >> 56) & 0x3F
    pc_ctx = (s1 >> 48) & 0xFF
    va = s1 & 0x0000FFFFFFFFFFF0
    rnw = bool((s1 >> 3) & 1)
    ftype = (s1 >> 1) & 0x3
    valid = bool(s1 & 1)
    bank = (s2 >> 12) & 0xFF
    wb = bool((s2 >> 20) & 1)
    fbm = bool((s2 >> 21) & 1)
    req_name = _jones_req_name(req_id) if bank == 8 else f"BANK{bank}_0x{req_id:02x}"
    return {
        "valid": valid,
        "read": rnw,
        "type": ftype,
        "va": va,
        "pc_ctx": pc_ctx,
        "req_id": req_id,
        "req_name": req_name,
        "level": level,
        "level_name": MMUV4_LEVEL_NAMES.get(level, "UNK"),
        "bank": bank,
        "writeback": wb,
        "fbm_fault": fbm,
    }


def encode_mmuv4_pce(pd_pa: int, *, valid: bool = True) -> int:
    """Encode 32-bit Volcanic MMUv4 L2 Page Catalogue Entry (PD_BASE[31:4] | VALID[0])."""
    return (((int(pd_pa) >> 12) & 0xFFFFFFF) << 4) | (1 if valid else 0)


def encode_mmuv4_pde(pt_pa: int, *, valid: bool = True) -> int:
    """Encode 64-bit Volcanic MMUv4 L1 Page Directory Entry (PT_BASE[39:12] | VALID[0])."""
    return (int(pt_pa) & 0xFFFFFFF000) | (1 if valid else 0)


def encode_mmuv4_pte(
    page_pa: int,
    *,
    valid: bool = True,
    read_only: bool = False,
    coherent: bool = False,
    pm_src: bool = False,
    pm_meta_protect: bool = False,
    axcache: int = MMUV4_AXCACHE_UNCACHED,
) -> int:
    """Encode 64-bit Volcanic MMUv4 L0 Page Table Entry with AXCACHE[61:58]."""
    val = int(page_pa) & 0xFFFFFFF000
    if valid:
        val |= 1 << 0
    if read_only:
        val |= 1 << 1
    if coherent:
        val |= 1 << 2
    if pm_src:
        val |= 1 << 4
    if pm_meta_protect:
        val |= 1 << 62
    val |= (int(axcache) & 0xF) << MMUV4_AXCACHE_SHIFT
    return val


def validate_mmuv4(
    mmu: Any,
    diags: List[Diagnostic],
    checks: Dict[str, Any],
) -> None:
    """Validate Volcanic MMUv4 PxE bitfields, Laguna non-coherent DMA, and 3-level VA walk."""
    if not isinstance(mmu, dict):
        _err(diags, "MMUV4_INVALID_SECTION", f"mmuv4 must be a dict, got {type(mmu).__name__}", field="mmuv4")
        checks["mmuv4_ok"] = False
        return
    if not mmu:
        _err(diags, "MMUV4_EMPTY_SECTION", "mmuv4 section is empty", field="mmuv4")
        checks["mmuv4_ok"] = False
        return

    ok = _require_fields(mmu, REQUIRED_MMUV4_FIELDS, diags, code="MMUV4_MISSING_FIELD", prefix="mmu")

    if "gpu_dma_coherent" in mmu and mmu["gpu_dma_coherent"] is not None:
        gdc = mmu["gpu_dma_coherent"]
        if gdc is True:
            ok = False
            _err(
                diags,
                "MMUV4_LAGUNA_FALSE_DMA_COHERENT",
                "gpu0 declares dma-coherent=true, but Laguna DXT-48-1536 has eCacheSnoopingMode=0 "
                "(non-coherent); ARM64 dma_sync becomes a no-op, leaving PC/PD/PT writes in CPU cache "
                "and causing immediate level=PC(2) translation faults",
                field="mmu.gpu_dma_coherent",
            )
        elif gdc is not False:
            ok = False
            _err(
                diags,
                "MMUV4_INVALID_SECTION",
                f"gpu_dma_coherent must be a bool (False), got {gdc!r}",
                field="mmu.gpu_dma_coherent",
            )

    if "pt_sync_flushed" in mmu and mmu["pt_sync_flushed"] is not None:
        psf = mmu["pt_sync_flushed"]
        if psf is False:
            ok = False
            _err(
                diags,
                "MMUV4_UNFLUSHED_PT_DRAM",
                "Page table updates not flushed to DRAM before GPU kick; non-coherent MMUv4 walker sees stale zeros",
                field="mmu.pt_sync_flushed",
            )
        elif psf is not True:
            ok = False
            _err(
                diags,
                "MMUV4_INVALID_SECTION",
                f"pt_sync_flushed must be a bool (True), got {psf!r}",
                field="mmu.pt_sync_flushed",
            )

    pc_base_pa = mmu.get("pc_base_pa")
    if pc_base_pa is not None:
        pa = _as_int(pc_base_pa, min_val=0)
        if pa is None or pa == 0 or (pa & 0xFFF) != 0 or pa >= (1 << MMUV4_PA_BITS):
            ok = False
            _err(
                diags,
                "MMUV4_PC_BASE_INVALID",
                f"pc_base_pa={pc_base_pa!r} must be non-zero, 4KiB-aligned, and within 40-bit PA",
                field="mmu.pc_base_pa",
            )

    if "fault_status1" in mmu or "fault_status2" in mmu:
        s1_raw = mmu["fault_status1"] if "fault_status1" in mmu else 0
        s2_raw = mmu["fault_status2"] if "fault_status2" in mmu else 0
        s1 = _as_int(s1_raw, min_val=0, max_val=0xFFFFFFFFFFFFFFFF)
        s2 = _as_int(s2_raw, min_val=0, max_val=0xFFFFFFFFFFFFFFFF)
        if s1 is None or s2 is None:
            ok = False
            _err(
                diags,
                "MMUV4_FAULT_STATUS_INVALID",
                f"Invalid fault_status values (fault_status1={s1_raw!r}, fault_status2={s2_raw!r})",
                field="mmu.fault_status1",
            )
        else:
            dec = decode_mmu_fault_status(s1, s2)
            checks["mmuv4_decoded_fault"] = dec
            if dec["valid"] or dec["fbm_fault"]:
                ok = False
                _err(
                    diags,
                    "MMUV4_FAULT_STATUS_ACTIVE",
                    f"Active MMU fault: level={dec['level_name']} req={dec['req_name']} "
                    f"va=0x{dec['va']:x} pc_ctx={dec['pc_ctx']} fbm_fault={dec['fbm_fault']}",
                    field="mmu.fault_status1",
                )

    pce_val = mmu.get("pce")
    pde_val = mmu.get("pde")
    pte_val = mmu.get("pte")

    walk_va = mmu.get("walk_va")
    if walk_va is not None:
        va = _as_int(walk_va, min_val=0)
        if va is None or va >= (1 << MMUV4_VA_BITS):
            ok = False
            _err(diags, "MMUV4_VA_OUT_OF_RANGE", f"walk_va={walk_va!r} out of 40-bit Volcanic VA range", field="mmu.walk_va")
        else:
            checks["mmuv4_walk_indices"] = {
                "pc_idx": (va >> 30) & 0x3FF,
                "pd_idx": (va >> 21) & 0x1FF,
                "pt_idx": (va >> 12) & 0x1FF,
                "page_off": va & 0xFFF,
            }

    if pce_val is not None:
        pce = _as_int(pce_val, min_val=0, max_val=0xFFFFFFFF)
        if pce is None:
            ok = False
            _err(diags, "MMUV4_PCE_WIDTH", f"MMUv4 PC entry must be 32-bit unsigned int, got {pce_val!r}", field="mmu.pce")
        else:
            if (pce & 1) == 0:
                ok = False
                _err(diags, "MMUV4_PC_FAULT_INVALID", f"PCE=0x{pce:08x} VALID bit 0 clear -> level=PC(2) fault", field="mmu.pce")
            if (pce >> 1) & 1:
                ok = False
                _err(diags, "MMUV4_PC_ROGUE_PENDING_BIT", f"PCE=0x{pce:08x} sets Rogue PENDING bit 1 (dropped in MMUv4)", field="mmu.pce")
            if (pce >> 2) & 0x3:
                ok = False
                _err(diags, "MMUV4_PC_RSVD_BITS", f"PCE=0x{pce:08x} has reserved bits [3:2] set", field="mmu.pce")
            pd_pa_from_pce = ((pce >> 4) & 0xFFFFFFF) << 12
            checks["mmuv4_pce_pd_pa"] = f"0x{pd_pa_from_pce:x}"
            if pd_pa_from_pce == 0:
                ok = False
                _err(diags, "MMUV4_PCE_ZERO_PD_PA", "PCE PD_BASE[31:4] is 0 (null page directory PA)", field="mmu.pce")
            if "expected_pd_pa" in mmu and mmu["expected_pd_pa"] is not None:
                exp_pd = _as_int(mmu["expected_pd_pa"], min_val=0)
                if exp_pd is None or pd_pa_from_pce != exp_pd:
                    ok = False
                    _err(
                        diags,
                        "MMUV4_PCE_PD_PA_MISMATCH",
                        f"PCE PD_BASE=0x{pd_pa_from_pce:x} != expected {mmu['expected_pd_pa']!r}",
                        field="mmu.pce",
                    )

    if pde_val is not None:
        pde = _as_int(pde_val, min_val=0, max_val=0xFFFFFFFFFFFFFFFF)
        if pde is None:
            ok = False
            _err(diags, "MMUV4_PDE_WIDTH", f"MMUv4 PD entry must be 64-bit unsigned int, got {pde_val!r}", field="mmu.pde")
        else:
            if (pde & 1) == 0:
                ok = False
                _err(diags, "MMUV4_PD_FAULT_INVALID", f"PDE=0x{pde:016x} VALID bit 0 clear -> level=PD(1) fault", field="mmu.pde")
            if (pde >> 40) & 1:
                ok = False
                _err(diags, "MMUV4_PD_ROGUE_PENDING_BIT", f"PDE=0x{pde:016x} sets Rogue ENTRY_PENDING bit 40 (dropped in MMUv4)", field="mmu.pde")
            if (pde >> 1) & 0x7:
                ok = False
                _err(
                    diags,
                    "MMUV4_PD_ROGUE_PAGESIZE_BITS",
                    f"PDE=0x{pde:016x} sets Rogue PAGE_SIZE[3:1]={((pde >> 1) & 0x7)} (MMUv4 uses MMU_PAGE_SIZE_RANGE)",
                    field="mmu.pde",
                )
            pt_pa_from_pde = pde & 0xFFFFFFFFF0
            if (pt_pa_from_pde & 0xFFF) != 0:
                ok = False
                _err(diags, "MMUV4_PDE_PT_PA_UNALIGNED", f"PDE PT_BASE=0x{pt_pa_from_pde:x} not 4KiB aligned", field="mmu.pde")
            checks["mmuv4_pde_pt_pa"] = f"0x{pt_pa_from_pde:x}"
            if pt_pa_from_pde == 0:
                ok = False
                _err(diags, "MMUV4_PDE_ZERO_PT_PA", "PDE PT_BASE[39:12] is 0 (null page table PA)", field="mmu.pde")
            if "expected_pt_pa" in mmu and mmu["expected_pt_pa"] is not None:
                exp_pt = _as_int(mmu["expected_pt_pa"], min_val=0)
                if exp_pt is None or pt_pa_from_pde != exp_pt:
                    ok = False
                    _err(
                        diags,
                        "MMUV4_PDE_PT_PA_MISMATCH",
                        f"PDE PT_BASE=0x{pt_pa_from_pde:x} != expected {mmu['expected_pt_pa']!r}",
                        field="mmu.pde",
                    )

    if pte_val is not None:
        pte = _as_int(pte_val, min_val=0, max_val=0xFFFFFFFFFFFFFFFF)
        if pte is None:
            ok = False
            _err(diags, "MMUV4_PTE_WIDTH", f"MMUv4 PT entry must be 64-bit unsigned int, got {pte_val!r}", field="mmu.pte")
        else:
            if (pte & 1) == 0:
                ok = False
                _err(diags, "MMUV4_PT_FAULT_INVALID", f"PTE=0x{pte:016x} VALID bit 0 clear -> level=PT(0) fault", field="mmu.pte")
            if (pte >> 3) & 1:
                ok = False
                _err(
                    diags,
                    "MMUV4_PT_ROGUE_SLC_BYPASS_BIT",
                    f"PTE=0x{pte:016x} sets Rogue SLC_BYPASS bit 3 (MMUv4 uses AXCACHE[61:58])",
                    field="mmu.pte",
                )
            if (pte >> 5) & 1:
                ok = False
                _err(diags, "MMUV4_PT_ROGUE_PENDING_BIT", f"PTE=0x{pte:016x} sets Rogue PENDING bit 5 (dropped in MMUv4)", field="mmu.pte")
            axcache = (pte >> MMUV4_AXCACHE_SHIFT) & 0xF
            if axcache not in (MMUV4_AXCACHE_UNCACHED, MMUV4_AXCACHE_CACHED):
                ok = False
                _err(
                    diags,
                    "MMUV4_PT_AXCACHE_INVALID",
                    f"PTE AXCACHE[61:58]=0x{axcache:x} not in {{0x3 (uncached), 0xf (cached)}}",
                    field="mmu.pte.axcache",
                )
            page_pa = pte & 0xFFFFFFF000
            checks["mmuv4_pte_page_pa"] = f"0x{page_pa:x}"
            checks["mmuv4_pte_axcache"] = f"0x{axcache:x}"
            if page_pa == 0:
                ok = False
                _err(diags, "MMUV4_PTE_ZERO_PAGE_PA", "PTE PAGE_BASE[39:12] is 0 (null page PA)", field="mmu.pte")
            if "expected_page_pa" in mmu and mmu["expected_page_pa"] is not None:
                exp_page = _as_int(mmu["expected_page_pa"], min_val=0)
                if exp_page is None or page_pa != exp_page:
                    ok = False
                    _err(
                        diags,
                        "MMUV4_PTE_PA_MISMATCH",
                        f"PTE page PA=0x{page_pa:x} != expected {mmu['expected_page_pa']!r}",
                        field="mmu.pte",
                    )

    checks["mmuv4_ok"] = ok


# ---------------------------------------------------------------------------
# 8. Volcanic Pipeline / CSB Invariant Checkers (v2)
# ---------------------------------------------------------------------------

def _calc_volcanic_tess_limits(patches: int, stride: int, level: int, points: bool) -> Tuple[int, int]:
    """Mirror Volcanic tessellation buffer sizing for dynamic or fixed-level patches."""
    n = level if level > 0 else 16
    vertices = patches * (n + 1) * (n + 1)
    indices = patches * 6 * n * n
    cap = max(VOLCANIC_TESS_MIN_PATCH_VERTS, min(VOLCANIC_TESS_MAX_VERTS_CAP, VOLCANIC_TESS_ARENA_BYTES // max(stride, 16)))
    alloc_vtx = min(max(vertices, VOLCANIC_TESS_MIN_PATCH_VERTS), cap)
    alloc_idx = 0 if points else min(max(indices, VOLCANIC_TESS_MIN_PATCH_IDXS), VOLCANIC_TESS_MAX_IDXS_CAP)
    return alloc_vtx, alloc_idx


def _decode_ppp_ispa_ispctl(words: Sequence[int]) -> Tuple[Optional[int], Optional[int]]:
    """Extract (ispctl, ispa_front) from a Volcanic PPP_STATE packet when present."""
    if not words:
        return None, None
    hdr = words[0]
    exp_dw = ppp_expected_dwords(hdr)
    if len(words) != exp_dw:
        return None, None
    cur = 1
    ispctl: Optional[int] = None
    ispa: Optional[int] = None
    if hdr & (1 << 0):
        ispctl = words[cur]
        cur += 1
    if hdr & (1 << 1):
        ispa = words[cur]
    return ispctl, ispa


def validate_depth_only_no_fs(spec: Any, diags: List[Diagnostic], checks: Dict[str, Any]) -> None:
    """Validate depth-only / no-FS (!has_fs_pds) tag-write, passtype, and NOP PDS invariants."""
    ok = True
    if not isinstance(spec, dict):
        _err(diags, "ISP_NOFS_INVALID_SECTION", "depth_only_no_fs must be a dict", field="depth_only_no_fs")
        checks["depth_only_no_fs_ok"] = False
        return

    has_fs_pds = bool(spec.get("has_fs_pds", False))
    rasterizer_discard = bool(spec.get("rasterizer_discard", False))
    passtype = _as_int(spec.get("passtype"), min_val=0, max_val=7) if "passtype" in spec else None
    tag_write_disable = spec.get("tag_write_disable")
    depth_write_disable = spec.get("depth_write_disable")

    # Cross-check raw Volcanic PPP_STATE words when supplied.
    if "ppp_words" in spec and spec["ppp_words"] is not None:
        ppp_w, ppp_err, ppp_msg = _safe_u32_list(spec["ppp_words"])
        if ppp_err is not None or ppp_w is None:
            ok = False
            _err(diags, "ISP_NOFS_INVALID_PPP", f"depth_only_no_fs.ppp_words invalid: {ppp_msg}", field="depth_only_no_fs.ppp_words")
        else:
            _, ispa = _decode_ppp_ispa_ispctl(ppp_w)
            if ispa is None:
                ok = False
                _err(diags, "ISP_NOFS_INVALID_PPP", "depth_only_no_fs.ppp_words missing valid TA_STATE_ISPA", field="depth_only_no_fs.ppp_words")
            else:
                raw_passtype = (ispa >> VOLCANIC_TA_ISPA_PASSTYPE_SHIFT) & 0x7
                raw_twd = bool((ispa >> VOLCANIC_TA_ISPA_TAGWRITE_DISABLE_BIT) & 1)
                raw_dwd = bool((ispa >> VOLCANIC_TA_ISPA_DWRITE_DISABLE_BIT) & 1)
                if passtype is not None and passtype != raw_passtype:
                    ok = False
                    _err(
                        diags,
                        "ISP_NOFS_PPP_MISMATCH",
                        f"TA_STATE_ISPA.passtype={raw_passtype} mismatches declared passtype={passtype}",
                        field="TA_STATE_ISPA.passtype",
                    )
                if tag_write_disable is not None and bool(tag_write_disable) != raw_twd:
                    ok = False
                    _err(
                        diags,
                        "ISP_NOFS_PPP_MISMATCH",
                        f"TA_STATE_ISPA.tagwritedisable={int(raw_twd)} mismatches declared tag_write_disable={bool(tag_write_disable)}",
                        field="TA_STATE_ISPA.tagwritedisable",
                    )
                passtype = raw_passtype
                tag_write_disable = raw_twd
                if depth_write_disable is None:
                    depth_write_disable = raw_dwd

    if not has_fs_pds or rasterizer_discard:
        if passtype != 0:
            ok = False
            _err(
                diags,
                "ISP_NOFS_INVALID_PASSTYPE",
                f"Depth-only/no-FS or rasterizer-discard draw must use passtype=0 (OPAQUE), got {passtype!r}",
                field="TA_STATE_ISPA.passtype",
            )
        if tag_write_disable is not True:
            ok = False
            _err(
                diags,
                "ISP_NOFS_TAG_WRITE_ENABLED",
                "Depth-only/no-FS or rasterizer-discard draw must set TA_STATE_ISPA.tagwritedisable=1 to avoid 3D DM lockup",
                field="TA_STATE_ISPA.tagwritedisable",
            )

    if not has_fs_pds:
        pds_data_addr = _as_int(spec.get("fs_pds_data_addr"), min_val=0)
        pds_data_bytes = _as_int(spec.get("fs_pds_data_size_bytes"), min_val=0)
        pds_code_bytes = _as_int(spec.get("fs_pds_code_size_bytes"), min_val=0)
        if (
            bool(spec.get("is_code_only_nop_offset", False))
            or pds_data_addr is None
            or pds_data_addr == 0
            or (pds_data_addr & 0xF) != 0
            or pds_data_bytes is None
            or pds_data_bytes < 32
            or pds_code_bytes is None
            or pds_code_bytes < 4
        ):
            ok = False
            _err(
                diags,
                "PPP_NOFS_INVALID_PDS_NOP",
                "No-FS draw PSTBL ENTRY0 must point to a 16B-aligned combined Fragment-Primary NOP PDS program (>=32B data + >=4B code)",
                field="depth_only_no_fs.fs_pds_data_addr",
            )

    if bool(spec.get("depth_write_enable", False)) and depth_write_disable is True:
        ok = False
        _err(
            diags,
            "ISP_NOFS_DEPTH_WRITE_CONFLICT",
            "Depth-write enabled draw has TA_STATE_ISPA.dwritedisable=1",
            field="TA_STATE_ISPA.dwritedisable",
        )
    if bool(spec.get("stencil_write_enable", False)) and spec.get("stencil_test_enable") is False:
        _warn(
            diags,
            "ISP_NOFS_STENCIL_DISABLED",
            "stencil_write_enable=True while stencil_test_enable=False",
            field="depth_only_no_fs.stencil_test_enable",
        )

    checks["depth_only_no_fs_ok"] = ok


def validate_mrt_tilebuf_bgnd(spec: Any, diags: List[Diagnostic], checks: Dict[str, Any]) -> None:
    """Validate Volcanic 8-RT MRT, tile-buffer EOT/BGND bounds, empty-tile flag, and pixel merging."""
    ok = True
    if not isinstance(spec, dict):
        _err(diags, "MRT_INVALID_SECTION", "mrt_tilebuf_bgnd must be a dict", field="mrt_tilebuf_bgnd")
        checks["mrt_tilebuf_bgnd_ok"] = False
        return

    rt_count_raw = spec.get("rt_count")
    attachments = spec.get("attachments")
    pout_dwords_raw = spec.get("pout_dwords")

    if attachments is not None:
        if not isinstance(attachments, (list, tuple)) or not attachments:
            ok = False
            _err(diags, "MRT_INVALID_SECTION", "attachments must be a non-empty list", field="mrt_tilebuf_bgnd.attachments")
            rt_count = 0
            calc_pout_dw = 0
        else:
            rt_count = len(attachments)
            calc_pout_dw = 0
            for idx_a, att in enumerate(attachments):
                dw = _as_int(att.get("dwords") if isinstance(att, dict) else att, min_val=1, max_val=4)
                if dw is None:
                    ok = False
                    _err(diags, "MRT_INVALID_SECTION", f"attachments[{idx_a}] dwords must be in 1..4", field=f"mrt_tilebuf_bgnd.attachments[{idx_a}]")
                else:
                    calc_pout_dw += dw
            if rt_count_raw is not None and _as_int(rt_count_raw, min_val=0) != rt_count:
                ok = False
                _err(diags, "MRT_RT_COUNT_MISMATCH", f"rt_count={rt_count_raw!r} != len(attachments)={rt_count}", field="mrt_tilebuf_bgnd.rt_count")
    else:
        rt_count = _as_int(rt_count_raw, min_val=1) or 0
        if rt_count_raw is None or rt_count == 0:
            ok = False
            _err(diags, "MRT_RT_COUNT_INVALID", f"rt_count must be in 1..{VOLCANIC_MAX_COLOR_ATTACHMENTS}, got {rt_count_raw!r}", field="mrt_tilebuf_bgnd.rt_count")
        calc_pout_dw = _as_int(pout_dwords_raw, min_val=0) or 0

    if rt_count > VOLCANIC_MAX_COLOR_ATTACHMENTS:
        ok = False
        _err(
            diags,
            "MRT_RT_COUNT_EXCEEDED",
            f"rt_count={rt_count} exceeds Volcanic max {VOLCANIC_MAX_COLOR_ATTACHMENTS}",
            field="mrt_tilebuf_bgnd.rt_count",
        )

    pout_dw = _as_int(pout_dwords_raw, min_val=0) if pout_dwords_raw is not None else calc_pout_dw
    if pout_dw is None:
        ok = False
        _err(diags, "MRT_INVALID_SECTION", f"pout_dwords={pout_dwords_raw!r} must be a non-negative int", field="mrt_tilebuf_bgnd.pout_dwords")
        pout_dw = calc_pout_dw
    elif attachments is not None and pout_dwords_raw is not None and pout_dw < calc_pout_dw:
        ok = False
        _err(diags, "MRT_POUT_DW_UNDERALLOCATED", f"pout_dwords={pout_dw} < sum(attachments.dwords)={calc_pout_dw}", field="mrt_tilebuf_bgnd.pout_dwords")

    if pout_dw > 4:
        if "pout_ctrl_width" in spec:
            pw = _as_int(spec["pout_ctrl_width"], min_val=0, max_val=3)
            if pw is None or pw < 2:
                ok = False
                _err(
                    diags,
                    "MRT_8DW_POUT_WIDTH_MISMATCH",
                    f"pout_dwords={pout_dw} (>4) requires CR_USC_PIXEL_OUTPUT_CTRL.width>=2 (8DW mode), got {spec['pout_ctrl_width']!r}",
                    field="CR_USC_PIXEL_OUTPUT_CTRL.width",
                )
        if "isp_xtp_pipe_enable" in spec:
            pm = _as_int(spec["isp_xtp_pipe_enable"], min_val=0)
            if pm != 2:
                ok = False
                _err(
                    diags,
                    "MRT_8DW_ISP_PIPE_MISMATCH",
                    f"pout_dwords={pout_dw} (>4) requires CR_ISP_XTP_PIPE_ENABLE=2 (8DW mode), got {spec['isp_xtp_pipe_enable']!r}",
                    field="CR_ISP_XTP_PIPE_ENABLE",
                )

    if pout_dw > 8 and "tile_buffer_count" in spec:
        needed_tb = (pout_dw - 8 + 7) // 8
        tb_cnt = _as_int(spec["tile_buffer_count"], min_val=0)
        if tb_cnt is None or tb_cnt < needed_tb:
            ok = False
            _err(
                diags,
                "MRT_TILE_BUFFER_UNDERALLOCATED",
                f"pout_dwords={pout_dw} requires >= {needed_tb} tile buffer(s), got {spec['tile_buffer_count']!r}",
                field="mrt_tilebuf_bgnd.tile_buffer_count",
            )

    # EOT USC size, stream validity, and multi-slab tile-buffer drain invariants.
    if "eot_usc_words" in spec and spec["eot_usc_words"] is not None:
        eot_w, eot_err, eot_msg = _safe_u32_list(spec["eot_usc_words"])
        if eot_err is not None or eot_w is None:
            ok = False
            _err(diags, "PBE_EOT_USC_OVERFLOW", f"eot_usc_words invalid: {eot_msg}", field="mrt_tilebuf_bgnd.eot_usc_words")
        else:
            if len(eot_w) > VOLCANIC_EOT_USC_MAX_DW:
                ok = False
                _err(
                    diags,
                    "PBE_EOT_USC_OVERFLOW",
                    f"eot_usc_words length {len(eot_w)} exceeds PVR_VOLCANIC_EOT_USC_MAX_DW={VOLCANIC_EOT_USC_MAX_DW}",
                    field="mrt_tilebuf_bgnd.eot_usc_words",
                )
            u_ok, u_errs = validate_usc_3d_stream(eot_w, require_end=True, fbcdc_active=bool(spec.get("fbcdc_active", False)))
            if not u_ok:
                ok = False
                for e in u_errs:
                    _err(diags, "PBE_EOT_WOP_ORDER_INVALID", f"eot_usc_words: {e}", field="mrt_tilebuf_bgnd.eot_usc_words")
    elif "eot_usc_dwords" in spec:
        eot_dw = _as_int(spec["eot_usc_dwords"], min_val=0)
        if eot_dw is None or eot_dw > VOLCANIC_EOT_USC_MAX_DW:
            ok = False
            _err(
                diags,
                "PBE_EOT_USC_OVERFLOW",
                f"eot_usc_dwords={spec['eot_usc_dwords']!r} exceeds PVR_VOLCANIC_EOT_USC_MAX_DW={VOLCANIC_EOT_USC_MAX_DW}",
                field="mrt_tilebuf_bgnd.eot_usc_dwords",
            )

    tile_tb_regs = _as_int(spec.get("tile_buffer_regs"), min_val=0) or 0
    tile_data_bytes = _as_int(spec.get("tile_data_bytes"), min_val=0) or 0
    if tile_tb_regs > 0 and tile_data_bytes > 512:
        exp_elems = (tile_data_bytes + 511) // 512
        if "eot_dma_elem_count" in spec:
            got_elems = _as_int(spec["eot_dma_elem_count"], min_val=0)
            if got_elems != exp_elems:
                ok = False
                _err(
                    diags,
                    "PBE_EOT_SLAB_COUNT_MISMATCH",
                    f"Multi-slab tile-buffer EOT elem_count={spec['eot_dma_elem_count']!r} != ceil({tile_data_bytes}/512)={exp_elems}",
                    field="mrt_tilebuf_bgnd.eot_dma_elem_count",
                )
        if "eot_uscs_per_tile" in spec:
            upt = _as_int(spec["eot_uscs_per_tile"], min_val=0)
            if upt != 1:
                ok = False
                _err(
                    diags,
                    "PBE_EOT_USCS_PER_TILE_INVALID",
                    f"Multi-slab tile-buffer EOT requires uscs_per_tile=1, got {spec['eot_uscs_per_tile']!r}",
                    field="mrt_tilebuf_bgnd.eot_uscs_per_tile",
                )

    # BGND USC size, stream validity, and CLEAR_ONLY tile-buffer mask predicate.
    if "bgnd_usc_words" in spec and spec["bgnd_usc_words"] is not None:
        bgnd_w, bgnd_err, bgnd_msg = _safe_u32_list(spec["bgnd_usc_words"])
        if bgnd_err is not None or bgnd_w is None:
            ok = False
            _err(diags, "PBE_BGND_USC_OVERFLOW", f"bgnd_usc_words invalid: {bgnd_msg}", field="mrt_tilebuf_bgnd.bgnd_usc_words")
        else:
            if len(bgnd_w) > VOLCANIC_BGND_USC_MAX_DW:
                ok = False
                _err(
                    diags,
                    "PBE_BGND_USC_OVERFLOW",
                    f"bgnd_usc_words length {len(bgnd_w)} exceeds PVR_VOLCANIC_BGND_USC_MAX_DW={VOLCANIC_BGND_USC_MAX_DW}",
                    field="mrt_tilebuf_bgnd.bgnd_usc_words",
                )
            u_ok, u_errs = validate_usc_3d_stream(bgnd_w, require_end=True, fbcdc_active=bool(spec.get("fbcdc_active", False)))
            if not u_ok:
                ok = False
                for e in u_errs:
                    _err(diags, "PBE_BGND_USC_INVALID", f"bgnd_usc_words: {e}", field="mrt_tilebuf_bgnd.bgnd_usc_words")
            if bool(spec.get("bgnd_tilebuf_clear", False)):
                insts, dec_errs = decode_stream(bgnd_w)
                if not dec_errs:
                    for inst in insts:
                        if any(
                            isinstance(fv, Reg) and fv.bank == Bank.SR and fv.index == SR_VALID_MASK
                            for fv in inst.fields.values()
                        ):
                            ok = False
                            _err(
                                diags,
                                "PBE_BGND_WRONG_CLEAR_MASK",
                                f"BGND tile-buffer clear references sr{SR_VALID_MASK} (VALID_MASK) at @{inst.pc}; predicate DMA.ST/IDF with EXEC_MASK",
                                offset=inst.pc * 4,
                                field="mrt_tilebuf_bgnd.bgnd_usc_words",
                            )
                            break
    elif "bgnd_usc_dwords" in spec:
        bgnd_dw = _as_int(spec["bgnd_usc_dwords"], min_val=0)
        if bgnd_dw is None or bgnd_dw > VOLCANIC_BGND_USC_MAX_DW:
            ok = False
            _err(
                diags,
                "PBE_BGND_USC_OVERFLOW",
                f"bgnd_usc_dwords={spec['bgnd_usc_dwords']!r} exceeds PVR_VOLCANIC_BGND_USC_MAX_DW={VOLCANIC_BGND_USC_MAX_DW}",
                field="mrt_tilebuf_bgnd.bgnd_usc_dwords",
            )

    if bool(spec.get("bgnd_uses_sr_valid_mask", False)) and bool(spec.get("bgnd_tilebuf_clear", True)):
        ok = False
        _err(
            diags,
            "PBE_BGND_WRONG_CLEAR_MASK",
            "BGND tile-buffer clear must predicate DMA.ST/IDF with EXEC_MASK, not sr48 (VALID_MASK)",
            field="mrt_tilebuf_bgnd.bgnd_uses_sr_valid_mask",
        )

    # CR_ISP_CTL.process_empty_tiles (0x40) consistency.
    if "isp_ctl_mode" in spec and "has_clear_or_resolve" in spec:
        isp_mode = _as_int(spec["isp_ctl_mode"], min_val=0)
        need_empty = bool(spec["has_clear_or_resolve"])
        if isp_mode is None:
            ok = False
            _err(diags, "ISP_EMPTY_TILES_INVALID", f"isp_ctl_mode={spec['isp_ctl_mode']!r} invalid", field="mrt_tilebuf_bgnd.isp_ctl_mode")
        else:
            has_bit = bool(isp_mode & VOLCANIC_ISP_CTL_PROCESS_EMPTY_TILES)
            if need_empty and not has_bit:
                ok = False
                _err(
                    diags,
                    "ISP_EMPTY_TILES_SKIP_WITH_CLEAR",
                    f"CR_ISP_CTL mode 0x{isp_mode:x} clears process_empty_tiles (0x40) despite active clear or resolve attachment",
                    field="CR_ISP_CTL.process_empty_tiles",
                )
            elif not need_empty and has_bit:
                _warn(
                    diags,
                    "ISP_EMPTY_TILES_WASTE",
                    f"CR_ISP_CTL mode 0x{isp_mode:x} sets process_empty_tiles (0x40) with no clear or resolve attachment",
                    field="CR_ISP_CTL.process_empty_tiles",
                )

    # Job-level disable_pixel_merging invariant.
    if "disable_pixel_merging" in spec:
        samples = _as_int(spec.get("samples", 1), min_val=1) or 1
        dpm = bool(spec["disable_pixel_merging"])
        fs_sample_rate = bool(spec.get("fs_sample_rate", False))
        a2c = bool(spec.get("alpha_to_coverage", False))
        must_disable = samples > 1 or fs_sample_rate or a2c
        if must_disable and not dpm:
            ok = False
            _err(
                diags,
                "ISP_PIXEL_MERGING_UNSAFE_JOB",
                f"disable_pixel_merging=False is unsafe with samples={samples}, fs_sample_rate={fs_sample_rate}, alpha_to_coverage={a2c}",
                field="mrt_tilebuf_bgnd.disable_pixel_merging",
            )
        elif not must_disable and dpm and (
            bool(spec.get("fs_uses_depth_feedback", False)) or bool(spec.get("fs_writes_memory", False))
        ):
            _warn(
                diags,
                "ISP_PIXEL_MERGING_OVER_SERIALIZED",
                "Single-sample depth-feedback or shader memory writes should keep job pixel merging enabled (DEPTH_FEEDBACK already disables triangle merging per draw)",
                field="mrt_tilebuf_bgnd.disable_pixel_merging",
            )

    checks["mrt_tilebuf_bgnd_ok"] = ok


def validate_sh_const_pool_budget(spec: Any, diags: List[Diagnostic], checks: Dict[str, Any]) -> None:
    """Validate compute/graphics SH-span budgets and const_pool caps via freeusc_sim."""
    res = audit_usc_shader_budgets(spec)
    diags.extend(res["diagnostics"])
    checks.update(res["checks"])


def validate_tess_and_occlusion(payload: Dict[str, Any], diags: List[Diagnostic], checks: Dict[str, Any]) -> None:
    """Validate Volcanic dynamic tessellation bounds/overflow-replay and ISP occlusion queries."""
    if "tess" in payload:
        ok_t = True
        tess = payload["tess"]
        if not isinstance(tess, dict):
            ok_t = False
            _err(diags, "TESS_INVALID_SECTION", "tess must be a dict", field="tess")
        else:
            patches = _as_int(tess.get("patch_count", 1), min_val=1)
            stride = _as_int(tess.get("tes_stride_bytes", 16), min_val=1)
            level = _as_int(tess.get("grid_level", 0), min_val=0)
            point_mode = bool(tess.get("point_mode", False))
            grid_mode = bool(tess.get("grid_mode", False))
            has_gs = bool(tess.get("has_gs", False))
            xfb_active = bool(tess.get("xfb_active", False))
            if patches is None or stride is None or level is None:
                ok_t = False
                _err(diags, "TESS_INVALID_SECTION", "patch_count, tes_stride_bytes, and grid_level must be valid ints", field="tess")
            else:
                exp_vtx, exp_idx = _calc_volcanic_tess_limits(patches, stride, level, point_mode)
                cap_vtx = max(
                    VOLCANIC_TESS_MIN_PATCH_VERTS,
                    min(VOLCANIC_TESS_MAX_VERTS_CAP, VOLCANIC_TESS_ARENA_BYTES // max(stride, 16)),
                )
                checks["tess_expected_vtx"] = exp_vtx
                checks["tess_expected_idx"] = exp_idx

                if grid_mode:
                    if has_gs or xfb_active:
                        ok_t = False
                        _err(
                            diags,
                            "TESS_GRID_FORBIDDEN_WITH_GS_XFB",
                            "Regular 16-bit tessellation grid path cannot be used with GS or transform feedback",
                            field="tess.grid_mode",
                        )
                    if not (2 <= level <= 64):
                        ok_t = False
                        _err(
                            diags,
                            "TESS_GRID_LEVEL_OUT_OF_RANGE",
                            f"Regular tessellation grid level={level} must be in 2..64",
                            field="tess.grid_level",
                        )
                    else:
                        edge = level + 1
                        verts_per_patch = edge * edge
                        max_batch = 65536 // verts_per_patch
                        batch = _as_int(tess.get("grid_batch_patches", min(patches, max_batch)), min_val=1)
                        if batch is None or batch * verts_per_patch > 65536:
                            ok_t = False
                            _err(
                                diags,
                                "TESS_GRID_INDEX16_OVERFLOW",
                                f"grid_batch_patches={tess.get('grid_batch_patches')!r} * {verts_per_patch} verts exceeds 16-bit index limit 65536",
                                field="tess.grid_batch_patches",
                            )
                        if "alloc_vtx" in tess:
                            got_vtx = _as_int(tess["alloc_vtx"], min_val=0)
                            if got_vtx != patches * verts_per_patch:
                                ok_t = False
                                _err(
                                    diags,
                                    "TESS_GRID_VTX_MISMATCH",
                                    f"grid alloc_vtx={tess['alloc_vtx']!r} != {patches} * ({edge}^2)={patches * verts_per_patch}",
                                    field="tess.alloc_vtx",
                                )
                        if "alloc_idx" in tess and _as_int(tess["alloc_idx"], min_val=0) != 0:
                            ok_t = False
                            _err(
                                diags,
                                "TESS_NONZERO_IDX_BUDGET",
                                f"grid_mode uses shared read-only IBO and must set alloc_idx=0, got {tess['alloc_idx']!r}",
                                field="tess.alloc_idx",
                            )
                else:
                    if "alloc_vtx" in tess:
                        got_vtx = _as_int(tess["alloc_vtx"], min_val=0)
                        if got_vtx is None or got_vtx < VOLCANIC_TESS_MIN_PATCH_VERTS:
                            ok_t = False
                            _err(
                                diags,
                                "TESS_VTX_UNDER_MIN_PATCH",
                                f"alloc_vtx={tess['alloc_vtx']!r} < {VOLCANIC_TESS_MIN_PATCH_VERTS} (one 64x64 patch minimum for replay)",
                                field="tess.alloc_vtx",
                            )
                        elif got_vtx > cap_vtx:
                            ok_t = False
                            _err(
                                diags,
                                "TESS_VTX_EXCEEDS_CAP",
                                f"alloc_vtx={got_vtx} exceeds arena cap {cap_vtx} (stride={stride}B)",
                                field="tess.alloc_vtx",
                            )
                    if "alloc_idx" in tess:
                        got_idx = _as_int(tess["alloc_idx"], min_val=0)
                        if point_mode and got_idx != 0:
                            ok_t = False
                            _err(
                                diags,
                                "TESS_NONZERO_IDX_BUDGET",
                                f"point_mode tessellation must set alloc_idx=0, got {tess['alloc_idx']!r}",
                                field="tess.alloc_idx",
                            )
                        elif not point_mode and (got_idx is None or got_idx > VOLCANIC_TESS_MAX_IDXS_CAP):
                            ok_t = False
                            _err(
                                diags,
                                "TESS_IDX_EXCEEDS_CAP",
                                f"alloc_idx={tess['alloc_idx']!r} exceeds cap {VOLCANIC_TESS_MAX_IDXS_CAP}",
                                field="tess.alloc_idx",
                            )

                if "draw_cmd_header_bytes" in tess:
                    hdr_b = _as_int(tess["draw_cmd_header_bytes"], min_val=0)
                    if hdr_b != VOLCANIC_TESS_DRAW_CMD_BYTES:
                        ok_t = False
                        _err(
                            diags,
                            "TESS_DRAW_CMD_SIZE_MISMATCH",
                            f"draw_cmd_header_bytes={tess['draw_cmd_header_bytes']!r} != cache-line size {VOLCANIC_TESS_DRAW_CMD_BYTES}",
                            field="tess.draw_cmd_header_bytes",
                        )

                if bool(tess.get("overflow_replay", False)):
                    if not bool(tess.get("replay_private_header", False)):
                        ok_t = False
                        _err(
                            diags,
                            "TESS_REPLAY_SHARED_HEADER",
                            "Overflow replay chunks must use private replay headers (replay_private_header=True)",
                            field="tess.replay_private_header",
                        )
                    if bool(tess.get("gpu_ordered_chunks", False)) and (has_gs or xfb_active):
                        ok_t = False
                        _err(
                            diags,
                            "TESS_REPLAY_UNSUPPORTED_WITH_GS_XFB",
                            "GPU-ordered overflow replay chunks are forbidden when GS or transform feedback is active",
                            field="tess.gpu_ordered_chunks",
                        )
                    if "alloc_vtx" in tess and (_as_int(tess["alloc_vtx"], min_val=0) or 0) < VOLCANIC_TESS_MIN_PATCH_VERTS:
                        ok_t = False
                        _err(
                            diags,
                            "TESS_VTX_UNDER_MIN_PATCH",
                            f"Overflow replay requires alloc_vtx >= {VOLCANIC_TESS_MIN_PATCH_VERTS}",
                            field="tess.alloc_vtx",
                        )

                if "tess_triangles" in tess:
                    tris = _as_int(tess["tess_triangles"], min_val=0)
                    if tris is not None and tris > VOLCANIC_TESS_KICK_TRIANGLES and not bool(tess.get("split_kick", False)):
                        ok_t = False
                        _err(
                            diags,
                            "TESS_KICK_TRIANGLE_BUDGET_EXCEEDED",
                            f"tess_triangles={tris} exceeds kick budget {VOLCANIC_TESS_KICK_TRIANGLES} without split_kick=True",
                            field="tess.tess_triangles",
                        )

                if has_gs and "gs_vtx_limit" in tess:
                    gs_stride = _as_int(tess.get("gs_stride_bytes", 16), min_val=1) or 16
                    gs_vpp = _as_int(tess.get("gs_verts_per_prim", 1), min_val=1) or 1
                    hard_gs_cap = max(gs_vpp, min(VOLCANIC_TESS_MAX_VERTS_CAP, VOLCANIC_TESS_ARENA_BYTES // max(gs_stride, 16)))
                    gs_lim = _as_int(tess["gs_vtx_limit"], min_val=0)
                    if gs_lim is None or gs_lim < gs_vpp or gs_lim > hard_gs_cap or (gs_lim % gs_vpp) != 0:
                        ok_t = False
                        _err(
                            diags,
                            "TESS_GS_LIMIT_INVALID",
                            f"gs_vtx_limit={tess['gs_vtx_limit']!r} invalid (must be in [{gs_vpp}, {hard_gs_cap}] and multiple of {gs_vpp})",
                            field="tess.gs_vtx_limit",
                        )
        checks["tess_ok"] = ok_t

    if "occlusion" in payload:
        ok_o = True
        occ = payload["occlusion"]
        if not isinstance(occ, dict):
            ok_o = False
            _err(diags, "ISP_VIS_INVALID_SECTION", "occlusion must be a dict", field="occlusion")
        else:
            vis_test = bool(occ.get("vis_test", False))
            vis_reg = _as_int(occ.get("vis_reg"), min_val=0) if "vis_reg" in occ else None
            vis_base = _as_int(occ.get("vis_test_base"), min_val=0) if "vis_test_base" in occ else None
            rasterizer_discard = bool(occ.get("rasterizer_discard", False))

            if "ppp_words" in occ and occ["ppp_words"] is not None:
                ppp_w, ppp_err, ppp_msg = _safe_u32_list(occ["ppp_words"])
                if ppp_err is not None or ppp_w is None:
                    ok_o = False
                    _err(diags, "ISP_VIS_INVALID_PPP", f"occlusion.ppp_words invalid: {ppp_msg}", field="occlusion.ppp_words")
                else:
                    ispctl, _ = _decode_ppp_ispa_ispctl(ppp_w)
                    if ispctl is None:
                        ok_o = False
                        _err(diags, "ISP_VIS_INVALID_PPP", "occlusion.ppp_words missing valid TA_STATE_ISPCTL", field="occlusion.ppp_words")
                    else:
                        raw_vt = bool((ispctl >> VOLCANIC_TA_ISPCTL_VISTEST_BIT) & 1)
                        raw_vr = (ispctl >> VOLCANIC_TA_ISPCTL_VISREG_SHIFT) & VOLCANIC_TA_ISPCTL_VISREG_MASK
                        if "vis_test" in occ and raw_vt != vis_test:
                            ok_o = False
                            _err(diags, "ISP_VIS_PPP_MISMATCH", f"TA_STATE_ISPCTL.vistest={int(raw_vt)} != declared {vis_test}", field="TA_STATE_ISPCTL.vistest")
                        if vis_reg is not None and raw_vr != vis_reg:
                            ok_o = False
                            _err(diags, "ISP_VIS_PPP_MISMATCH", f"TA_STATE_ISPCTL.visreg={raw_vr} != declared {vis_reg}", field="TA_STATE_ISPCTL.visreg")
                        vis_test = raw_vt
                        vis_reg = raw_vr

            if vis_test and rasterizer_discard:
                ok_o = False
                _err(
                    diags,
                    "ISP_VIS_WITH_RASTERIZER_DISCARD",
                    "TA_STATE_ISPCTL.vistest must be 0 when rasterizer_discard=True",
                    field="TA_STATE_ISPCTL.vistest",
                )
            if vis_test:
                if vis_base is None or vis_base == 0:
                    ok_o = False
                    _err(diags, "ISP_VIS_BASE_ZERO", "vis_test=True requires non-zero vis_test_base", field="occlusion.vis_test_base")
                elif (vis_base & 0x3) != 0:
                    ok_o = False
                    _err(diags, "ISP_VIS_BASE_UNALIGNED", f"vis_test_base=0x{vis_base:x} is not 4B-aligned", field="occlusion.vis_test_base")
                if "query_index" in occ:
                    q_idx = _as_int(occ["query_index"], min_val=0)
                    if q_idx is not None:
                        exp_vr = q_idx & VOLCANIC_VISREG_MASK
                        if vis_reg is None or vis_reg != exp_vr:
                            ok_o = False
                            _err(
                                diags,
                                "ISP_VIS_REG_MISMATCH",
                                f"vis_reg={vis_reg!r} != query_index & 0x{VOLCANIC_VISREG_MASK:x} ({exp_vr})",
                                field="TA_STATE_ISPCTL.visreg",
                            )
                elif vis_reg is not None and vis_reg > VOLCANIC_VISREG_MASK:
                    ok_o = False
                    _err(
                        diags,
                        "ISP_VIS_REG_OOB",
                        f"vis_reg={vis_reg} exceeds Volcanic VISREG mask 0x{VOLCANIC_VISREG_MASK:x}",
                        field="TA_STATE_ISPCTL.visreg",
                    )
            elif vis_reg is not None and vis_reg != 0:
                ok_o = False
                _err(
                    diags,
                    "ISP_VIS_REG_NONZERO_WHEN_OFF",
                    f"TA_STATE_ISPCTL.visreg must be 0 when vistest=0, got {vis_reg}",
                    field="TA_STATE_ISPCTL.visreg",
                )

            queries = occ.get("queries")
            if queries is not None:
                if not isinstance(queries, (list, tuple)):
                    ok_o = False
                    _err(diags, "ISP_VIS_INVALID_SECTION", "occlusion.queries must be a list/tuple", field="occlusion.queries")
                else:
                    windows = set()
                    for qi in queries:
                        q_int = _as_int(qi, min_val=0)
                        if q_int is None:
                            ok_o = False
                            _err(diags, "ISP_VIS_INVALID_SECTION", f"Invalid query index {qi!r}", field="occlusion.queries")
                        else:
                            windows.add(q_int & ~VOLCANIC_VISREG_MASK)
                    if len(windows) > 1 and not bool(occ.get("split_render", False)):
                        ok_o = False
                        _err(
                            diags,
                            "ISP_VIS_BASE_ALIAS_IN_SUBCMD",
                            f"Queries span multiple vis_test_base windows ({sorted(windows)}) in one sub-cmd without split_render=True",
                            field="occlusion.queries",
                        )

            if (
                bool(occ.get("has_deferred_draws", False))
                and ((vis_base is not None and vis_base != 0) or vis_test)
                and occ.get("ppp_reemit_after_deferred_draw") is False
            ):
                ok_o = False
                _err(
                    diags,
                    "ISP_VIS_STALE_PPP_CACHE",
                    "Sub-cmd with vis_test_base and deferred draws must invalidate last_ppp_valid (ppp_reemit_after_deferred_draw=True)",
                    field="occlusion.ppp_reemit_after_deferred_draw",
                )
        checks["occlusion_ok"] = ok_o


# ---------------------------------------------------------------------------
# Unified Validation Entrypoint
# ---------------------------------------------------------------------------

def validate_bundle(
    payload: Any,
    *,
    workload: str = "volcanic-cs-bundle",
    target: str = "volcanic-dxt-48-1536",
    required_sections: Optional[Sequence[str]] = REQUIRED_BUNDLE_SECTIONS,
    strict_shipping_pds: bool = True,
) -> Dict[str, Any]:
    """Validate any combination of FW-ABI, CDM, DCE, PPP, PBE/ISP/ZLS, PDS/TEXSTATE, MMUv4."""
    t0 = time.perf_counter()
    diags: List[Diagnostic] = []
    checks: Dict[str, Any] = {}

    if not isinstance(payload, dict):
        _err(
            diags,
            "FREECS_INVALID_PAYLOAD",
            f"payload must be a dict, got {type(payload).__name__}",
            field="payload",
        )
        checks["payload_valid"] = False
    else:
        for sec in required_sections or ():
            if sec not in payload:
                _err(
                    diags,
                    "FREECS_MISSING_REQUIRED_SECTION",
                    f"Missing required bundle section '{sec}'",
                    field=sec,
                )
                checks[f"{sec}_present"] = False

        if "fw_abi" in payload:
            validate_fw_abi(payload["fw_abi"], diags, checks)
        if "cdm" in payload:
            cdm_obj = payload["cdm"]
            if isinstance(cdm_obj, dict):
                if "words" not in cdm_obj or cdm_obj["words"] is None:
                    _err(diags, "CDM_MISSING_WORDS", "cdm dict missing 'words' field", field="cdm.words")
                    checks["cdm_ok"] = False
                else:
                    validate_cdm_stream(
                        cdm_obj["words"],
                        diags,
                        checks,
                        require_terminate=bool(cdm_obj.get("require_terminate", True)),
                        is_substream=bool(cdm_obj.get("is_substream", False)),
                    )
            elif isinstance(cdm_obj, (bytes, bytearray, list, tuple)):
                validate_cdm_stream(cdm_obj, diags, checks)
            else:
                _err(
                    diags,
                    "CDM_INVALID_SECTION",
                    f"cdm must be a dict or u32 stream, got {type(cdm_obj).__name__}",
                    field="cdm",
                )
                checks["cdm_ok"] = False

        if "dce" in payload:
            dce_obj = payload["dce"]
            if isinstance(dce_obj, dict):
                if "qwords" not in dce_obj or dce_obj["qwords"] is None:
                    _err(diags, "DCE_MISSING_QWORDS", "dce dict missing 'qwords' field", field="dce.qwords")
                    checks["dce_ok"] = False
                else:
                    validate_dce_stream(
                        dce_obj["qwords"],
                        diags,
                        checks,
                        handle_entries=dce_obj.get("handle_entries"),
                        draw_arg_descs=dce_obj.get("draw_arg_descs"),
                        resident_desc=dce_obj.get("resident_desc"),
                        require_descriptors=True,
                        require_terminate=bool(dce_obj.get("require_terminate", True)),
                    )
            elif isinstance(dce_obj, (bytes, bytearray, list, tuple)):
                validate_dce_stream(dce_obj, diags, checks, require_descriptors=False)
            else:
                _err(
                    diags,
                    "DCE_INVALID_SECTION",
                    f"dce must be a dict or u64 stream, got {type(dce_obj).__name__}",
                    field="dce",
                )
                checks["dce_ok"] = False

        if "ppp" in payload:
            ppp_obj = payload["ppp"]
            if isinstance(ppp_obj, dict):
                if "words" not in ppp_obj or ppp_obj["words"] is None:
                    _err(diags, "PPP_MISSING_WORDS", "ppp dict missing 'words' field", field="ppp.words")
                    checks["ppp_ok"] = False
                else:
                    validate_ppp_state(
                        ppp_obj["words"],
                        diags,
                        checks,
                        pixel_shader_table=ppp_obj.get("pixel_shader_table"),
                        require_descriptors=True,
                    )
            elif isinstance(ppp_obj, (bytes, bytearray, list, tuple)):
                validate_ppp_state(ppp_obj, diags, checks, require_descriptors=False)
            else:
                _err(
                    diags,
                    "PPP_INVALID_SECTION",
                    f"ppp must be a dict or u32 stream, got {type(ppp_obj).__name__}",
                    field="ppp",
                )
                checks["ppp_ok"] = False

        if any(k in payload for k in ("pbe", "isp", "zls_v2", "clear_attachments", "eot_usc", "bgnd_usc")):
            validate_pbe_isp_zls(payload, diags, checks)
        if any(k in payload for k in ("pds", "texstate")):
            validate_pds_texstate(payload, diags, checks, strict_shipping_pds=strict_shipping_pds)
        if "mmuv4" in payload:
            validate_mmuv4(payload["mmuv4"], diags, checks)
        if "depth_only_no_fs" in payload:
            validate_depth_only_no_fs(payload["depth_only_no_fs"], diags, checks)
        if "mrt_tilebuf_bgnd" in payload:
            validate_mrt_tilebuf_bgnd(payload["mrt_tilebuf_bgnd"], diags, checks)
        if "sh_const_pool" in payload:
            validate_sh_const_pool_budget(payload["sh_const_pool"], diags, checks)
        if any(k in payload for k in ("tess", "occlusion")):
            validate_tess_and_occlusion(payload, diags, checks)

        if not checks:
            _err(diags, "FREECS_EMPTY_PAYLOAD", "No recognized Volcanic command-stream sections in input")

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
