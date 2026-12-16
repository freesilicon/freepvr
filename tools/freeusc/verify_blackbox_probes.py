#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""
FreePVR / FreeUSC — Clean-Room Black-Box Volcanic Probe Verifier & Proof Generator.

Extracts Volcanic USC machine code streams purely from public Vulkan captures
(`VK_KHR_pipeline_binary` / `vkGetPipelineCacheData`) using the clean-room
`freepvr_twin.freeusc_isa` decoder, runs paired-twin differential bitfield analysis
over compute and graphics corpora, summarizes fixed-function state twin diffs,
cross-references live GPU execution results (`hw_execution_report.json`), and emits
sanitized JSON + Markdown proof reports.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "freepvr-twin"))
sys.path.insert(0, str(REPO_ROOT / "tools" / "freeusc"))

from freepvr_twin.freeusc_isa import (  # noqa: E402
    Af32Op,
    AtomOp,
    Bank,
    CondOp,
    CtrlOp,
    DecodedInst,
    DmaOp,
    FopOp,
    IntAluMode,
    IntOp,
    classify_w0,
    decode_stream,
    encode_af32,
    encode_bit06,
    encode_ctrl,
    encode_dma,
    encode_fop,
    encode_int,
    words_to_bytes,
)
import volcanic_bitdiff as vbd  # noqa: E402

CTRL_END_MASK = 0xFFFFF3FF
CTRL_END_VAL = 0x8000031C

# Subset of Mesa-emitted families and features checked against black-box probes.
MESA_ISA_FAMILIES = (
    "CTRL",
    "COND",
    "FOP",
    "AF32",
    "INT",
    "DOT8",
    "BIT_LUT32",
    "BIT_LUT16",
    "MOV",
    "DMA",
    "EMI",
    "ITR",
    "SMP",
    "PSB_WR",
    "PSB_RD",
    "AP",
)


def _decompress_candidates(raw: bytes) -> List[Tuple[str, bytes]]:
    """Return candidate payload buffers (raw, header-stripped, and any embedded zlib streams)."""
    out: List[Tuple[str, bytes]] = [("raw", raw)]
    hdr = vbd.parse_pipeline_blob_header(raw)
    if hdr.payload_offset > 0 and hdr.payload_offset < len(raw):
        out.append((f"{hdr.format_kind}_payload", raw[hdr.payload_offset:]))

    # Scan for standard zlib headers (0x78 0x01 / 0x5e / 0x9c / 0xda) if driver compresses binary data
    for off in range(0, max(0, len(raw) - 8)):
        if raw[off] == 0x78 and raw[off + 1] in (0x01, 0x5E, 0x9C, 0xDA):
            try:
                dec = zlib.decompress(raw[off:])
                if len(dec) >= 4:
                    out.append((f"zlib@{off}", dec))
                    break
            except zlib.error:
                continue
    return out


def extract_usc_streams_from_buffer(buf: bytes, min_insts: int = 1) -> List[Dict[str, Any]]:
    """
    Find maximal valid Volcanic USC instruction streams ending in CTRL.END
    using clean-room `freeusc_isa.decode_stream()` framing and slot validation.
    """
    results: List[Dict[str, Any]] = []
    seen_spans: set[Tuple[int, int]] = set()

    for align in (0, 2):
        if len(buf) - align < 4:
            continue
        word_count = (len(buf) - align) // 4
        words = struct.unpack_from(f"<{word_count}I", buf, align)

        # Precompute single valid packet at each word index
        pkt_end: List[Optional[int]] = [None] * word_count
        is_end: List[bool] = [((w & CTRL_END_MASK) == CTRL_END_VAL) for w in words]

        i = 0
        while i < word_count:
            w0 = words[i]
            if classify_w0(w0) == "INVALID":
                i += 1
                continue
            end_i = i
            while end_i < word_count and (end_i - i) < 4 and not (words[end_i] & 0x80000000):
                end_i += 1
            if end_i < word_count and (words[end_i] & 0x80000000):
                insts, errs = decode_stream(words[i : end_i + 1])
                if not errs and len(insts) == 1:
                    pkt_end[i] = end_i + 1
            i += 1

        # Backward DP: chain_len[k] = (inst_count, end_word_excl)
        chain_len: List[int] = [0] * word_count
        chain_tail: List[int] = [0] * word_count
        for k in range(word_count - 1, -1, -1):
            nxt = pkt_end[k]
            if nxt is None:
                continue
            if is_end[k]:
                chain_len[k] = 1
                chain_tail[k] = k + 1
            elif nxt < word_count and chain_len[nxt] > 0:
                chain_len[k] = 1 + chain_len[nxt]
                chain_tail[k] = chain_tail[nxt]

        # Collect non-suffix maximal chains
        best_by_tail: Dict[int, Tuple[int, int]] = {}
        for k in range(word_count):
            cnt = chain_len[k]
            if cnt < min_insts:
                continue
            tail = chain_tail[k]
            prev = best_by_tail.get(tail)
            if prev is None or cnt > prev[0]:
                best_by_tail[tail] = (cnt, k)

        for tail, (cnt, start_k) in sorted(best_by_tail.items(), key=lambda kv: (-kv[1][0], kv[1][1])):
            byte_start = align + start_k * 4
            byte_end = align + tail * 4
            if (byte_start, byte_end) in seen_spans:
                continue
            insts, errs = decode_stream(words[start_k:tail])
            if errs or not insts:
                continue
            # Require at least one CTRL.NOP/MOV/INT/FOP/DMA/EMI/PSB/ITR/SMP/BIT/AF32 or clean END
            seen_spans.add((byte_start, byte_end))
            results.append(
                {
                    "byte_offset": byte_start,
                    "byte_size": byte_end - byte_start,
                    "instruction_count": len(insts),
                    "word_count": tail - start_k,
                    "raw_bytes": buf[byte_start:byte_end],
                    "insts": insts,
                }
            )

    results.sort(key=lambda r: (r["instruction_count"], r["word_count"]), reverse=True)
    return results


def extract_best_usc_stream(raw: bytes) -> Optional[Dict[str, Any]]:
    """Extract the strongest clean-room decoded Volcanic USC stream from a Vulkan blob."""
    if len(raw) >= 52:
        stage_id, _flags, usc_sz, _w3 = struct.unpack_from("<IIII", raw, 32)
        if stage_id in (3, 4, 5, 6, 7, 8) and usc_sz >= 4 and (usc_sz % 4) == 0 and (48 + usc_sz) <= len(raw):
            words = struct.unpack_from(f"<{usc_sz // 4}I", raw, 48)
            if (words[-1] & CTRL_END_MASK) == CTRL_END_VAL:
                insts, errs = decode_stream(words)
                if not errs and insts:
                    return {
                        "byte_offset": 48,
                        "byte_size": usc_sz,
                        "instruction_count": len(insts),
                        "word_count": len(words),
                        "raw_bytes": raw[48 : 48 + usc_sz],
                        "insts": insts,
                        "source_layer": "pbin_header@48",
                    }

    best: Optional[Dict[str, Any]] = None
    for src_tag, buf in _decompress_candidates(raw):
        cands = extract_usc_streams_from_buffer(buf, min_insts=1)
        if not cands:
            continue
        top = cands[0]
        top["source_layer"] = src_tag
        if best is None or top["instruction_count"] > best["instruction_count"]:
            best = top
    return best


def summarize_decoded_insts(insts: Sequence[DecodedInst]) -> Dict[str, Any]:
    """Summarize families, opcodes, banks, SRs, and SCs observed in decoded instructions."""
    families = Counter()
    ops: Dict[str, Counter] = {}
    banks = Counter()
    srs = Counter()
    scs = Counter()

    def _rec_reg(val: object) -> None:
        if hasattr(val, "bank") and hasattr(val, "index"):
            b = val.bank
            banks[b.name] += 1
            if b == Bank.SR:
                srs[f"sr{val.index}"] += 1
            elif b == Bank.SC:
                scs[f"sc{val.index}"] += 1

    for inst in insts:
        fam = inst.family
        families[fam] += 1
        f = inst.fields
        fam_ops = ops.setdefault(fam, Counter())
        if fam == "CTRL":
            fam_ops[CtrlOp(f["op"]).name] += 1
        elif fam == "COND":
            fam_ops[CondOp(f["op"]).name] += 1
        elif fam == "FOP":
            fam_ops[FopOp(f["op"]).name] += 1
        elif fam == "AF32":
            fam_ops[Af32Op(f["op"]).name] += 1
        elif fam == "INT":
            fam_ops[f"{IntAluMode(f['alu_mode']).name}:{IntOp(f['op']).name}"] += 1
        elif fam == "DOT8":
            fam_ops[f"udot8_sm={f['sign_mode']}"] += 1
        elif fam == "MOV":
            fam_ops[f"mode={f['mov_mode']}:fmt={f['conv_fmt']}:bst={f['bst_len']}"] += 1
        elif fam == "DMA":
            nm = DmaOp(f["op"]).name
            if f["op"] in (DmaOp.ATOM32, DmaOp.ATOM64):
                nm = f"{nm}.{AtomOp(f['atomop']).name}"
            fam_ops[nm] += 1
        elif fam in ("BIT_LUT32", "BIT_LUT16"):
            fam_ops[f"sh_c={f['sh_c']}"] += 1
        elif fam == "EMI":
            fam_ops[f"op={f['op']}"] += 1
        elif fam == "ITR":
            fam_ops[f"mode={f['itr_mode']}"] += 1
        elif fam == "SMP":
            fam_ops[f"dmn={f['dmn']}:lodm={f['lodm']}"] += 1
        elif fam == "PSB_WR":
            fam_ops[f"mode={f['wr_mode']}:64b={int(f['is_64bit'])}"] += 1
        elif fam == "PSB_RD":
            fam_ops[f"64b={int(f['is_64bit'])}"] += 1
        elif fam == "AP":
            fam_ops[f"op={f['op']}"] += 1

        for v in f.values():
            _rec_reg(v)

    return {
        "families": dict(families),
        "opcodes": {k: dict(v) for k, v in ops.items()},
        "banks": dict(banks),
        "special_registers": dict(srs),
        "special_constants": dict(scs),
    }


def _load_capture_blob(capture_dir: Path, entry: Dict[str, Any]) -> Tuple[Optional[bytes], str]:
    pbins = entry.get("pipeline_binaries") or []
    for pb in pbins:
        fn = pb.get("file") or ""
        if fn and (capture_dir / fn).is_file():
            return (capture_dir / fn).read_bytes(), fn
    cfn = entry.get("pipeline_cache_file") or ""
    if cfn and (capture_dir / cfn).is_file():
        return (capture_dir / cfn).read_bytes(), cfn
    return None, ""


def _load_all_capture_blobs(capture_dir: Path, entry: Dict[str, Any]) -> List[Tuple[str, bytes]]:
    blobs: List[Tuple[str, bytes]] = []
    for pb in entry.get("pipeline_binaries") or []:
        fn = pb.get("file") or ""
        if fn and (capture_dir / fn).is_file():
            blobs.append((fn, (capture_dir / fn).read_bytes()))
    if not blobs:
        cfn = entry.get("pipeline_cache_file") or ""
        if cfn and (capture_dir / cfn).is_file():
            blobs.append((cfn, (capture_dir / cfn).read_bytes()))
    return blobs


def _merge_summaries(target: Dict[str, Counter], sub: Dict[str, Any]) -> None:
    target["families"].update(sub["families"])
    target["banks"].update(sub["banks"])
    target["special_registers"].update(sub["special_registers"])
    target["special_constants"].update(sub["special_constants"])
    for fam, ops in sub["opcodes"].items():
        target["opcodes"].setdefault(fam, Counter()).update(ops)


def analyze_captures(
    compute_dir: Path,
    compute_manifest_path: Path,
    graphics_dir: Optional[Path] = None,
    graphics_manifest_path: Optional[Path] = None,
    hw_report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run clean-room USC extraction, twin diffs, state twin diffs, and coverage audit."""
    comp_cap_manifest = json.loads((compute_dir / "capture_manifest.json").read_text(encoding="utf-8"))
    comp_corpus = json.loads(compute_manifest_path.read_text(encoding="utf-8"))

    comp_entries = {p["name"]: p for p in comp_cap_manifest.get("probes", [])}
    comp_streams: Dict[str, Dict[str, Any]] = {}
    comp_probe_records: List[Dict[str, Any]] = []

    agg: Dict[str, Any] = {
        "families": Counter(),
        "banks": Counter(),
        "special_registers": Counter(),
        "special_constants": Counter(),
        "opcodes": {},
    }

    for spec in comp_corpus.get("probes", []):
        name = spec["name"]
        entry = comp_entries.get(name, {})
        raw, blob_file = _load_capture_blob(compute_dir, entry)
        stream = extract_best_usc_stream(raw) if raw is not None else None
        rec: Dict[str, Any] = {
            "name": name,
            "group": spec.get("group"),
            "twin_base": spec.get("twin_base"),
            "capture_status": entry.get("status", "MISSING"),
            "blob_file": blob_file,
            "blob_size": len(raw) if raw is not None else 0,
            "usc_extracted": stream is not None,
        }
        if stream is not None:
            comp_streams[name] = stream
            summary = summarize_decoded_insts(stream["insts"])
            _merge_summaries(agg, summary)
            rec["usc_byte_offset"] = stream["byte_offset"]
            rec["usc_byte_size"] = stream["byte_size"]
            rec["usc_instruction_count"] = stream["instruction_count"]
            rec["source_layer"] = stream["source_layer"]
            rec["families"] = summary["families"]
            rec["opcodes"] = summary["opcodes"]
            rec["special_registers"] = summary["special_registers"]
        comp_probe_records.append(rec)

    compute_twin_diffs: List[Dict[str, Any]] = []
    for spec in comp_corpus.get("probes", []):
        name = spec["name"]
        base = spec.get("twin_base")
        if not base or name not in comp_streams or base not in comp_streams:
            continue
        diff = vbd.diff_twin_bytes(comp_streams[base]["raw_bytes"], comp_streams[name]["raw_bytes"])
        compute_twin_diffs.append(
            {
                "probe": name,
                "twin_base": base,
                "group": spec.get("group"),
                "identical": diff["identical"],
                "len_a": diff["len_a"],
                "len_b": diff["len_b"],
                "word_diff_count": len(diff["word_diffs"]),
                "union_bit_ranges": diff["union_bit_ranges"],
                "insertions": len(diff["insertions"]),
                "deletions": len(diff["deletions"]),
            }
        )

    gfx_probe_records: List[Dict[str, Any]] = []
    gfx_twin_diffs: List[Dict[str, Any]] = []
    state_twin_diffs: List[Dict[str, Any]] = []

    if graphics_dir is not None and graphics_manifest_path is not None:
        gfx_cap_manifest = json.loads((graphics_dir / "graphics_capture_manifest.json").read_text(encoding="utf-8"))
        gfx_corpus = json.loads(graphics_manifest_path.read_text(encoding="utf-8"))
        gfx_entries = {p["name"]: p for p in gfx_cap_manifest.get("pipelines", [])}
        gfx_stage_streams: Dict[str, List[Dict[str, Any]]] = {}
        gfx_raw_blobs: Dict[str, List[Tuple[str, bytes]]] = {}

        for spec in gfx_corpus.get("shader_pairs", []):
            name = spec["name"]
            entry = gfx_entries.get(name, {})
            blobs = _load_all_capture_blobs(graphics_dir, entry)
            gfx_raw_blobs[name] = blobs
            streams: List[Dict[str, Any]] = []
            for bname, bbytes in blobs:
                st = extract_best_usc_stream(bbytes)
                if st is not None:
                    st["blob_file"] = bname
                    streams.append(st)
                    summary = summarize_decoded_insts(st["insts"])
                    _merge_summaries(agg, summary)
            gfx_stage_streams[name] = streams
            gfx_probe_records.append(
                {
                    "name": name,
                    "group": spec.get("group"),
                    "twin_base": spec.get("twin_base"),
                    "capture_status": entry.get("status", "MISSING"),
                    "blob_count": len(blobs),
                    "usc_streams_decoded": len(streams),
                    "families": [
                        summarize_decoded_insts(s["insts"])["families"] for s in streams
                    ],
                }
            )

        for spec in gfx_corpus.get("shader_pairs", []):
            name = spec["name"]
            base = spec.get("twin_base")
            if not base or name not in gfx_stage_streams or base not in gfx_stage_streams:
                continue
            for idx, (sa, sb) in enumerate(zip(gfx_stage_streams[base], gfx_stage_streams[name])):
                diff = vbd.diff_twin_bytes(sa["raw_bytes"], sb["raw_bytes"])
                if not diff["identical"]:
                    gfx_twin_diffs.append(
                        {
                            "probe": name,
                            "twin_base": base,
                            "binary_index": idx,
                            "word_diff_count": len(diff["word_diffs"]),
                            "union_bit_ranges": diff["union_bit_ranges"],
                        }
                    )

        for st in gfx_corpus.get("state_twins", []):
            name = st["name"]
            base = st.get("twin_base")
            entry = gfx_entries.get(name, {})
            blobs = _load_all_capture_blobs(graphics_dir, entry)
            gfx_raw_blobs[name] = blobs
            if not base or base not in gfx_raw_blobs:
                continue
            base_blobs = gfx_raw_blobs[base]
            bin_diffs = []
            for idx, ((_, ba), (_, bb)) in enumerate(zip(base_blobs, blobs)):
                ha = vbd.parse_pipeline_blob_header(ba)
                hb = vbd.parse_pipeline_blob_header(bb)
                d = vbd.diff_twin_bytes(ba[ha.payload_offset:], bb[hb.payload_offset:])
                bin_diffs.append(
                    {
                        "binary_index": idx,
                        "identical": d["identical"],
                        "len_delta": d["len_delta"],
                        "word_diff_count": len(d["word_diffs"]),
                        "union_bit_ranges": d["union_bit_ranges"],
                    }
                )
            # Also compare pipeline cache payload if present
            ca_file = (gfx_entries.get(base, {}) or {}).get("pipeline_cache_file", "")
            cb_file = entry.get("pipeline_cache_file", "")
            cache_diff = None
            if ca_file and cb_file and (graphics_dir / ca_file).is_file() and (graphics_dir / cb_file).is_file():
                ca = (graphics_dir / ca_file).read_bytes()
                cb = (graphics_dir / cb_file).read_bytes()
                ha = vbd.parse_pipeline_blob_header(ca)
                hb = vbd.parse_pipeline_blob_header(cb)
                cd = vbd.diff_twin_bytes(ca[ha.payload_offset:], cb[hb.payload_offset:])
                cache_diff = {
                    "identical": cd["identical"],
                    "len_delta": cd["len_delta"],
                    "word_diff_count": len(cd["word_diffs"]),
                    "union_bit_ranges": cd["union_bit_ranges"],
                }
            state_twin_diffs.append(
                {
                    "state_twin": name,
                    "twin_base": base,
                    "delta_desc": st.get("delta_desc"),
                    "pipeline_binary_diffs": bin_diffs,
                    "pipeline_cache_diff": cache_diff,
                }
            )

    hw_report: Dict[str, Any] = {}
    if hw_report_path is not None and hw_report_path.is_file():
        hw_report = json.loads(hw_report_path.read_text(encoding="utf-8"))

    # Sanitize device dict (strip uuid/serials if any)
    dev_raw = comp_cap_manifest.get("device", {})
    dev_sanitized = {
        k: dev_raw[k]
        for k in (
            "device_name",
            "vendor_id",
            "device_id",
            "api_version",
            "driver_version",
            "driver_name",
            "driver_info",
            "subgroup_size",
            "shader_int64",
            "buffer_device_address",
            "shader_integer_dot_product",
            "has_pipeline_binary",
            "pipeline_binary_compressed_data",
            "has_pipeline_executable_properties",
        )
        if k in dev_raw
    }

    observed_fams = sorted(agg["families"].keys())
    mesa_coverage = {
        fam: {
            "observed_in_blackbox_probes": fam in agg["families"],
            "observed_inst_count": int(agg["families"].get(fam, 0)),
            "opcodes": dict(agg["opcodes"].get(fam, {})),
        }
        for fam in MESA_ISA_FAMILIES
    }

    return {
        "schema_version": 1,
        "device": dev_sanitized,
        "compute_corpus": {
            "probe_count": len(comp_probe_records),
            "decoded_count": sum(1 for r in comp_probe_records if r["usc_extracted"]),
            "twin_diff_count": len(compute_twin_diffs),
            "probes": comp_probe_records,
            "twin_diffs": compute_twin_diffs,
        },
        "graphics_corpus": {
            "shader_pair_count": len(gfx_probe_records),
            "decoded_pair_count": sum(1 for r in gfx_probe_records if r["usc_streams_decoded"] > 0),
            "shader_pairs": gfx_probe_records,
            "shader_twin_diffs": gfx_twin_diffs,
            "state_twin_diffs": state_twin_diffs,
        },
        "observed_isa": {
            "families": observed_fams,
            "banks": dict(agg["banks"]),
            "special_registers": dict(agg["special_registers"]),
            "special_constants_count": len(agg["special_constants"]),
            "mesa_family_coverage": mesa_coverage,
        },
        "hw_execution": hw_report,
    }


def render_proof_markdown(summary: Dict[str, Any]) -> str:
    dev = summary["device"]
    comp = summary["compute_corpus"]
    gfx = summary["graphics_corpus"]
    isa = summary["observed_isa"]
    hw = summary.get("hw_execution") or {}
    hw_sum = hw.get("summary") or {}

    lines: List[str] = [
        "# Black-Box Volcanic Verification Proof (`VK_KHR_pipeline_binary` & Live GPU Execution)",
        "",
        "> **Provenance**: Generated cleanly from public Khronos Vulkan API captures (`VK_KHR_pipeline_binary` / `vkGetPipelineCacheData`) and real `vkQueueSubmit` GPU execution readbacks — zero proprietary binary disassembly.",
        "",
        "## 1. Device & Driver Environment",
        "",
        f"- **GPU**: `{dev.get('device_name', 'unknown')}` (vendor `{dev.get('vendor_id')}`, device `{dev.get('device_id')}`, `subgroupSize = {dev.get('subgroup_size')}`)",
        f"- **Driver**: `{dev.get('driver_name', '')}` `{dev.get('driver_info', '')}` (Vulkan `{dev.get('api_version')}`, `driverVersion = {dev.get('driver_version')}`)",
        f"- **Capture Surface**: `VK_KHR_pipeline_binary={dev.get('has_pipeline_binary')}`, `compressed={dev.get('pipeline_binary_compressed_data')}`, `BDA={dev.get('buffer_device_address')}`, `shaderInt64={dev.get('shader_int64')}`, `dot8={dev.get('shader_integer_dot_product')}`",
        "",
        "## 2. Corpus & Execution Summary",
        "",
        "| Verification Suite | Result | Notes |",
        "| --- | --- | --- |",
        f"| Compute `VK_KHR_pipeline_binary` USC Extraction | **{comp['decoded_count']} / {comp['probe_count']}** decoded | `{comp['twin_diff_count']}` paired-twin differential bit-diffs |",
        f"| Graphics `VK_KHR_pipeline_binary` Shader Pairs | **{gfx['decoded_pair_count']} / {gfx['shader_pair_count']}** decoded | `{len(gfx['shader_twin_diffs'])}` differential stage diffs, `{len(gfx['state_twin_diffs'])}` fixed-function state twins |",
        f"| Live Vulkan GPU Execution (`vkQueueSubmit`) | **{hw_sum.get('pass', 0)} PASS / {hw_sum.get('fail', 0)} FAIL / {hw_sum.get('skip', 0)} SKIP** | Compute + 64x64 offscreen 3D render passes with host readback |",
        "",
        "## 3. Mesa-Emitted Volcanic ISA Family Coverage (`[V-PROBE]`)",
        "",
        "| Family | Observed? | Decoded Insts | Observed Opcodes / Modes |",
        "| --- | --- | ---: | --- |",
    ]
    for fam, info in isa["mesa_family_coverage"].items():
        obs = "YES (`[V-PROBE]`)" if info["observed_in_blackbox_probes"] else "Not emitted by stock probes"
        ops_str = ", ".join(f"`{k}` ({v})" for k, v in sorted(info["opcodes"].items(), key=lambda kv: (-kv[1], kv[0]))) or "—"
        lines.append(f"| `{fam}` | {obs} | {info['observed_inst_count']} | {ops_str} |")

    lines.extend([
        "",
        f"- **Canonical Banks Observed**: {', '.join(f'`{k}` ({v})' for k, v in sorted(isa['banks'].items()))}",
        f"- **Special Registers Observed**: {', '.join(f'`{k}` ({v})' for k, v in sorted(isa['special_registers'].items())) or '—'}",
        f"- **Special Constants Observed**: `{isa['special_constants_count']}` distinct SC entries referenced",
        "",
        "## 4. Graphics Fixed-Function State Twin Observation (`s00`..`s11`)",
        "",
        "| State Twin | Base | Pipeline Binary Diff? | Pipeline Cache Diff? | Delta Description |",
        "| --- | --- | --- | --- | --- |",
    ])
    for st in gfx["state_twin_diffs"]:
        pb_changed = any(not d["identical"] for d in st["pipeline_binary_diffs"])
        pc = st.get("pipeline_cache_diff")
        pc_str = "—" if pc is None else ("identical" if pc["identical"] else f"{pc['word_diff_count']} word diffs")
        pb_str = "differs" if pb_changed else "identical"
        lines.append(f"| `{st['state_twin']}` | `{st['twin_base']}` | {pb_str} | {pc_str} | {st.get('delta_desc', '')} |")

    if hw.get("tests"):
        lines.extend([
            "",
            "## 5. Live Hardware Execution Matrix (`[V-HW]`)",
            "",
            "| Test ID | Status | Checksum | Coverage |",
            "| --- | --- | --- | --- |",
        ])
        for t in hw["tests"]:
            lines.append(f"| `{t['name']}` | **{t['status']}** | `{t['checksum']}` | {t['detail']} |")

    lines.append("")
    return "\n".join(lines)


def run_self_test() -> int:
    """Offline synthetic verification of USC stream extraction and twin diff analysis."""
    # Build two synthetic VK_KHR_pipeline_binary blobs differing by one FOP opcode (FADD vs FMUL)
    r0 = vbd.struct.pack("<I", 0)
    from freepvr_twin.freeusc_isa import Reg
    r0_reg = Reg(Bank.TEMP, 0)
    r1_reg = Reg(Bank.TEMP, 1)
    sh0_reg = Reg(Bank.SH, 0)

    def make_pbin(op: FopOp) -> bytes:
        words = (
            encode_int(IntOp.IADD, r0_reg, Reg(Bank.VI, 0), Reg(Bank.SC, 1))
            + encode_fop(op, r1_reg, r0_reg, Reg(Bank.SC, 1))
            + encode_af32(Af32Op.FRCP, r1_reg, r1_reg)
            + encode_bit06(r0_reg, r0_reg, r1_reg, 0x00080008)
            + encode_dma(DmaOp.ST, addr_base=sh0_reg, data=r1_reg, burst_bytes=4)
            + encode_ctrl(CtrlOp.END)
        )
        key = b"\xAA" * 32
        pbin_hdr = struct.pack("<II", 1, len(words) * 4)
        return key + pbin_hdr + b"\x00" * 16 + words_to_bytes(words)

    blob_a = make_pbin(FopOp.FADD)
    blob_b = make_pbin(FopOp.FMUL)

    with tempfile.TemporaryDirectory(prefix="freepvr_bb_verify_") as td:
        root = Path(td)
        comp_dir = root / "compute"
        comp_dir.mkdir()
        (comp_dir / "08_fadd32.pipeline_binary_0.bin").write_bytes(blob_a)
        (comp_dir / "09_fmul32.pipeline_binary_0.bin").write_bytes(blob_b)
        cap_manifest = {
            "schema_version": 1,
            "device": {"device_name": "Synthetic Volcanic", "vendor_id": "0x1010", "has_pipeline_binary": True},
            "probes": [
                {"name": "08_fadd32", "status": "OK", "pipeline_binaries": [{"file": "08_fadd32.pipeline_binary_0.bin"}]},
                {"name": "09_fmul32", "status": "OK", "pipeline_binaries": [{"file": "09_fmul32.pipeline_binary_0.bin"}]},
            ],
        }
        (comp_dir / "capture_manifest.json").write_text(json.dumps(cap_manifest), encoding="utf-8")
        corpus = {
            "probes": [
                {"name": "08_fadd32", "group": "fp_alu", "twin_base": None},
                {"name": "09_fmul32", "group": "fp_alu", "twin_base": "08_fadd32"},
            ]
        }
        cman = root / "corpus_manifest.json"
        cman.write_text(json.dumps(corpus), encoding="utf-8")

        summary = analyze_captures(comp_dir, cman)
        assert summary["compute_corpus"]["decoded_count"] == 2, summary
        assert summary["compute_corpus"]["twin_diff_count"] == 1, summary
        assert summary["observed_isa"]["mesa_family_coverage"]["FOP"]["observed_in_blackbox_probes"]
        assert summary["observed_isa"]["mesa_family_coverage"]["AF32"]["observed_in_blackbox_probes"]
        assert summary["observed_isa"]["mesa_family_coverage"]["DMA"]["observed_in_blackbox_probes"]
        md = render_proof_markdown(summary)
        assert "Black-Box Volcanic Verification Proof" in md

    print("[self-test] PASS: black-box USC extractor, twin diff, and proof renderer verified offline")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze black-box Volcanic Vulkan captures and generate proof artifacts.")
    ap.add_argument("--compute-capture", type=Path, help="Compute sweeper capture directory")
    ap.add_argument("--compute-manifest", type=Path, help="Path to probes/spirv/corpus_manifest.json")
    ap.add_argument("--graphics-capture", type=Path, default=None, help="Graphics capture directory")
    ap.add_argument("--graphics-manifest", type=Path, default=None, help="Path to probes/graphics/graphics_corpus_manifest.json")
    ap.add_argument("--hw-report", type=Path, default=None, help="Path to hw_execution_report.json")
    ap.add_argument("--out-json", type=Path, default=None, help="Write sanitized summary JSON")
    ap.add_argument("--out-md", type=Path, default=None, help="Write sanitized PROOF.md")
    ap.add_argument("--self-test", action="store_true", help="Run offline deterministic self-test")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.compute_capture or not args.compute_manifest:
        ap.error("--compute-capture and --compute-manifest are required")

    summary = analyze_captures(
        args.compute_capture,
        args.compute_manifest,
        graphics_dir=args.graphics_capture,
        graphics_manifest_path=args.graphics_manifest,
        hw_report_path=args.hw_report,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_proof_markdown(summary), encoding="utf-8")
    if args.out_json is None and args.out_md is None:
        print(json.dumps(summary["observed_isa"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
