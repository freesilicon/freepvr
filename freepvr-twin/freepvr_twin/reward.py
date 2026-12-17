# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Deterministic freesilicon.twin.v1 verdict & GRPO reward contract."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = "freesilicon.twin.v1"
VALID_DOMAINS = ("freecs", "freeusc", "freetile", "dgc0")
ACCURACY_REQUIRED_DOMAINS = frozenset({"freeusc", "freetile", "dgc0"})
VALID_TARGETS = (
    "volcanic-dxt-48-1536",
    "volcanic-cxtp-48-1536",
    "buenos-a0",
    "malibu",
)
VALID_SEVERITIES = ("error", "warning", "info")
_CONTRACT_KEYS = frozenset(
    {
        "schema_version",
        "domain",
        "target",
        "workload",
        "pass",
        "reward",
        "nmse",
        "max_abs_err",
        "sram_bytes",
        "sram_limit_bytes",
        "est_hw_us",
        "eval_ms",
        "fault_reason",
        "diagnostics",
        "checks",
        "reward_breakdown",
    }
)


def _is_nonneg_finite(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    number = float(value)
    return math.isfinite(number) and number >= 0.0


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _store_nonneg_float(value: Optional[Any], places: int) -> Optional[float]:
    if value is None or not _is_nonneg_finite(value):
        return None
    return round(float(value), places)


def reward_hard_gate(
    *,
    nmse: Optional[float] = None,
    max_abs_err: Optional[float] = None,
    sram_bytes: Optional[int] = None,
    sram_limit_bytes: Optional[int] = None,
    est_hw_us: Optional[float] = None,
    require_accuracy: bool = False,
) -> Optional[str]:
    """Return a hard-gate code when a metric cannot legally score as a pass."""
    if require_accuracy and nmse is None:
        return "NMSE_MISSING"
    if nmse is not None and not _is_nonneg_finite(nmse):
        return "NMSE_INVALID"
    if max_abs_err is not None and not _is_nonneg_finite(max_abs_err):
        return "MAX_ABS_ERR_INVALID"
    if est_hw_us is not None and not _is_nonneg_finite(est_hw_us):
        return "EST_HW_US_INVALID"
    if sram_bytes is not None and not _is_nonneg_int(sram_bytes):
        return "SRAM_BYTES_INVALID"
    if sram_limit_bytes is not None and not _is_nonneg_int(sram_limit_bytes):
        return "SRAM_LIMIT_INVALID"
    if (
        sram_bytes is not None
        and sram_limit_bytes is not None
        and sram_bytes > sram_limit_bytes
    ):
        return "SRAM_LIMIT_EXCEEDED"
    return None


def _fail_penalty(fault_severity: float) -> float:
    if (
        isinstance(fault_severity, bool)
        or not isinstance(fault_severity, (int, float))
        or not math.isfinite(float(fault_severity))
    ):
        return 1.0
    return max(0.1, min(1.0, float(fault_severity)))

# Volcanic DXT-48-1536 per-USC on-chip unified/common-store budget (bytes):
# 256 temps * 128 lanes * 4B = 131072B + 1024 common-store dwords * 4B = 4096B + 512 shared * 4B = 2048B
VOLCANIC_USC_DEFAULT_SRAM_LIMIT = 137216


@dataclass
class Diagnostic:
    code: str
    severity: str
    message: str
    offset: Optional[Any] = None
    field: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "offset": self.offset,
            "field": self.field,
            "message": self.message,
        }


def compute_reward(
    *,
    passed: bool,
    fault_severity: float = 1.0,
    nmse: Optional[float] = None,
    sram_bytes: Optional[int] = None,
    sram_limit_bytes: Optional[int] = None,
    est_hw_us: Optional[float] = None,
    ref_hw_us: float = 10.0,
    require_accuracy: bool = True,
) -> tuple[float, Dict[str, float]]:
    """Compute deterministic scalar GRPO reward in [-1.0, 1.0]."""
    gate = reward_hard_gate(
        nmse=nmse,
        sram_bytes=sram_bytes,
        sram_limit_bytes=sram_limit_bytes,
        est_hw_us=est_hw_us,
        require_accuracy=require_accuracy,
    )
    if not passed or gate is not None:
        # Clamp failed hard-gate rewards strictly inside [-1.0, -0.1].
        # Negative NMSE, non-finite metrics, and SRAM over the limit are gates:
        # they must not score as perfect accuracy, latency, or efficiency.
        val = round(-_fail_penalty(fault_severity), 6)
        return val, {
            "gate_pass": 0.0,
            "accuracy_score": 0.0,
            "sram_efficiency": 0.0,
            "latency_score": 0.0,
        }

    # Passing kernels score in (0.0, 1.0]
    if nmse is None:
        acc = 0.0
    else:
        acc = 1.0 / (1.0 + max(0.0, float(nmse)) * 1e4)

    if sram_bytes is not None and sram_limit_bytes is not None and sram_limit_bytes > 0:
        util = max(0.0, min(1.0, float(sram_bytes) / float(sram_limit_bytes)))
        sram_eff = 1.0 - 0.5 * util
    else:
        sram_eff = 0.0

    if est_hw_us is not None and est_hw_us > 0.0:
        lat = 1.0 / (1.0 + float(est_hw_us) / max(1e-3, ref_hw_us))
    else:
        lat = 0.0

    score = 0.50 * 1.0 + 0.30 * acc + 0.10 * sram_eff + 0.10 * lat
    score = max(1e-6, min(1.0, round(score, 6)))
    return score, {
        "gate_pass": 1.0,
        "accuracy_score": round(acc, 6),
        "sram_efficiency": round(sram_eff, 6),
        "latency_score": round(lat, 6),
    }


def make_verdict(
    *,
    domain: str,
    target: str,
    workload: str,
    passed: bool,
    eval_ms: float,
    checks: Dict[str, Any],
    diagnostics: Optional[List[Diagnostic]] = None,
    fault_reason: Optional[str] = None,
    fault_severity: float = 1.0,
    nmse: Optional[float] = None,
    max_abs_err: Optional[float] = None,
    sram_bytes: Optional[int] = None,
    sram_limit_bytes: Optional[int] = None,
    est_hw_us: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if domain not in VALID_DOMAINS:
        raise ValueError(f"invalid domain: {domain}")
    if target not in VALID_TARGETS:
        raise ValueError(f"invalid target: {target}")
    if isinstance(eval_ms, bool) or not isinstance(eval_ms, (int, float)):
        raise ValueError("eval_ms must be a number")

    require_acc = domain in ACCURACY_REQUIRED_DOMAINS
    gate = reward_hard_gate(
        nmse=nmse,
        max_abs_err=max_abs_err,
        sram_bytes=sram_bytes,
        sram_limit_bytes=sram_limit_bytes,
        est_hw_us=est_hw_us,
        require_accuracy=require_acc,
    )
    eval_num = float(eval_ms)
    eval_gate = None
    if not math.isfinite(eval_num):
        eval_gate = "EVAL_MS_INVALID"
        stored_eval = 0.0
    else:
        stored_eval = round(max(0.0, eval_num), 6)
    effective_pass = bool(passed) and gate is None and eval_gate is None

    diags = diagnostics or []
    reward, breakdown = compute_reward(
        passed=effective_pass,
        fault_severity=fault_severity,
        nmse=nmse,
        sram_bytes=sram_bytes,
        sram_limit_bytes=sram_limit_bytes,
        est_hw_us=est_hw_us,
        require_accuracy=require_acc,
    )
    verdict: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "domain": domain,
        "target": target,
        "workload": workload,
        "pass": effective_pass,
        "reward": reward,
        "nmse": _store_nonneg_float(nmse, 12),
        "max_abs_err": _store_nonneg_float(max_abs_err, 12),
        "sram_bytes": sram_bytes if _is_nonneg_int(sram_bytes) else None,
        "sram_limit_bytes": sram_limit_bytes if _is_nonneg_int(sram_limit_bytes) else None,
        "est_hw_us": _store_nonneg_float(est_hw_us, 6),
        "eval_ms": stored_eval,
        "fault_reason": None
        if effective_pass
        else (fault_reason or gate or eval_gate or "VALIDATION_FAILED"),
        "diagnostics": [d.to_dict() for d in diags],
        "checks": checks,
        "reward_breakdown": breakdown,
    }
    if extra:
        clash = sorted(_CONTRACT_KEYS.intersection(extra))
        if clash:
            raise ValueError(f"extra overwrites verdict contract fields: {clash}")
        verdict.update(extra)
    return verdict


def validate_verdict_schema(verdict: Dict[str, Any]) -> List[str]:
    """Verify a verdict dictionary conforms strictly to REWARD-SCHEMA.json."""
    errs: List[str] = []
    req = (
        "schema_version",
        "domain",
        "target",
        "workload",
        "pass",
        "reward",
        "fault_reason",
        "eval_ms",
        "checks",
    )
    for k in req:
        if k not in verdict:
            errs.append(f"missing required key: {k}")
    if verdict.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"bad schema_version: {verdict.get('schema_version')}")
    if verdict.get("domain") not in VALID_DOMAINS:
        errs.append(f"bad domain: {verdict.get('domain')}")
    if verdict.get("target") not in VALID_TARGETS:
        errs.append(f"bad target: {verdict.get('target')}")
    if not isinstance(verdict.get("workload"), str) or not verdict["workload"]:
        errs.append("workload must be non-empty string")
    if not isinstance(verdict.get("pass"), bool):
        errs.append("pass must be bool")
    rew = verdict.get("reward")
    if (
        isinstance(rew, bool)
        or not isinstance(rew, (int, float))
        or not math.isfinite(float(rew))
        or not (-1.0 <= float(rew) <= 1.0)
    ):
        errs.append(f"reward out of [-1, 1]: {rew}")
    else:
        if verdict.get("pass") and float(rew) <= 0.0:
            errs.append(f"passing reward must be > 0: {rew}")
        if (not verdict.get("pass")) and not (-1.0 <= float(rew) <= -0.1):
            errs.append(f"failing reward must be in [-1.0, -0.1]: {rew}")
    if verdict.get("pass") and verdict.get("fault_reason") is not None:
        errs.append("fault_reason must be null on pass")
    if (not verdict.get("pass")) and not isinstance(verdict.get("fault_reason"), str):
        errs.append("fault_reason must be string on failure")
    eval_ms = verdict.get("eval_ms")
    if (
        isinstance(eval_ms, bool)
        or not isinstance(eval_ms, (int, float))
        or not math.isfinite(float(eval_ms))
        or float(eval_ms) < 0.0
    ):
        errs.append("eval_ms must be a finite number >= 0")
    for metric in ("nmse", "max_abs_err", "est_hw_us"):
        if metric not in verdict or verdict[metric] is None:
            continue
        if not _is_nonneg_finite(verdict[metric]):
            errs.append(f"{metric} must be a finite number >= 0")
    for metric in ("sram_bytes", "sram_limit_bytes"):
        if metric not in verdict or verdict[metric] is None:
            continue
        if not _is_nonneg_int(verdict[metric]):
            errs.append(f"{metric} must be an integer >= 0")
    sram_bytes = verdict.get("sram_bytes")
    sram_limit = verdict.get("sram_limit_bytes")
    if (
        verdict.get("pass") is True
        and _is_nonneg_int(sram_bytes)
        and _is_nonneg_int(sram_limit)
        and sram_bytes > sram_limit
    ):
        errs.append("passing verdict exceeds sram_limit_bytes")
    domain = verdict.get("domain")
    if (
        verdict.get("pass") is True
        and domain in ACCURACY_REQUIRED_DOMAINS
        and verdict.get("nmse") is None
    ):
        errs.append(f"passing verdict for domain {domain} requires non-null nmse")
    rb = verdict.get("reward_breakdown")
    if rb is not None and not isinstance(rb, dict):
        errs.append("reward_breakdown must be object")
    elif verdict.get("pass") is True and verdict.get("nmse") is None and isinstance(rb, dict):
        acc_score = rb.get("accuracy_score", 0.0)
        if not _is_nonneg_finite(acc_score) or float(acc_score) > 0.0:
            errs.append("passing verdict with null nmse cannot have non-zero or invalid accuracy_score")
    if not isinstance(verdict.get("checks"), dict):
        errs.append("checks must be object")
    for d in verdict.get("diagnostics", []):
        if not isinstance(d, dict):
            errs.append("diagnostic entry must be object")
            continue
        for dk in ("code", "severity", "message"):
            if dk not in d:
                errs.append(f"diagnostic missing {dk}")
        if d.get("severity") not in VALID_SEVERITIES:
            errs.append(f"bad diagnostic severity: {d.get('severity')}")
    return errs
