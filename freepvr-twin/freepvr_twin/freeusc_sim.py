# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""
Clean-room 128-lane PowerVR Volcanic USC Compute Shader Simulator (`freeusc-sim`).

Executes decoded Volcanic USC instruction streams across 128 lanes (`subgroupSize=128`)
with mock 40/64-bit byte-addressed global memory (BDA/SSBO), hardware `sr14` lane ID
(0..127), 16 cross-lane `SLOT` registers (`sl0..sl15`), `CS` workgroup shared memory,
hardware `EMC` execution masks (`COND`), `CTRL` branches/barriers/mutexes/LIMM,
`INT`/`FOP`/`AF32`/`BIT`/`MOV`/`DOT8`/`DMA` (LD/ST/ATOM32/ATOM64/IDF/MEMBARRIER).

Strictly honors `VOLCANIC-USC-ISA-MAP.md` and `VOLCANIC-USC-OPCODES.md` — never fudges
compiler encoding bugs to pass!
"""

from __future__ import annotations

import math
import operator
import struct
import time
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .freeusc_isa import (
    SC_TABLE,
    Af32Op,
    AtomOp,
    Bank,
    BranchCond,
    CC,
    CondOp,
    CtrlOp,
    DecodedInst,
    DmaOp,
    EmiOp,
    FopOp,
    FopTest,
    IntAluMode,
    IntFmt,
    IntOp,
    IntResFmt,
    PSB_WR_MODE_DIRECT,
    PSB_WR_MODE_EMITPIX_FINAL,
    PSB_WR_MODE_EMITPIX_INTERMEDIATE,
    Reg,
    SMP_VALID_SB_MODES,
    SR_INPUT_COV_MASK,
    SR_OUTPUT_COV_MASK,
    SR_PIX_X,
    SR_PIX_Y,
    SR_RENDER_TGT_ID,
    SR_VALID_MASK,
    check_usc_self_wait,
    decode_stream,
    is_valid_psb_wr,
)
from .reward import VOLCANIC_USC_DEFAULT_SRAM_LIMIT, Diagnostic, make_verdict

SUBGROUP_SIZE = 128
U32_MASK = 0xFFFFFFFF
U64_MASK = 0xFFFFFFFFFFFFFFFF

# Volcanic hardware register & upload budgets (matches Mesa PCO / Vulkan limits).
VOLCANIC_MAX_SHARED_REGS = 512
VOLCANIC_MAX_CONST_POOL = 256
VOLCANIC_CONST_POOL_HEADROOM = 32
VOLCANIC_MAX_UBO_SH_END = VOLCANIC_MAX_SHARED_REGS - VOLCANIC_CONST_POOL_HEADROOM  # 480
VOLCANIC_MAX_DOUTD_BURSTS = 32
VOLCANIC_MAX_UBO_SH_SPANS = 24
VOLCANIC_MAX_UBO_SH_BURST_DWORDS = 64
VOLCANIC_MAX_UBO_DWORDS = 16384
VOLCANIC_CANONICAL_QNAN_U32 = 0x7FC00000
VOLCANIC_MIN_NORMAL_F32 = 2.0**-126


def ulp_distance_f32(a_bits: int, b_bits: int) -> int:
    """Return distance in representable binary32 steps between two finite FP32 patterns."""
    a = a_bits & U32_MASK
    b = b_bits & U32_MASK
    if a == b:
        return 0
    oa = (a ^ U32_MASK) if (a & 0x80000000) else (a ^ 0x80000000)
    ob = (b ^ U32_MASK) if (b & 0x80000000) else (b ^ 0x80000000)
    return abs(oa - ob)


def volcanic_af32_fsqrt_u32(bits: int) -> int:
    """Model Volcanic AF32 op=2 (FSQRT) special cases and subnormal flush.

    Matches stock CXTP-48-1536 observations: exact +0/-0/+inf/NaN (canonical
    0x7fc00000), subnormals flushed to signed zero, negative non-zero -> qNaN,
    and mathematical sqrt rounded to binary32 for normals (hardware <= 1 ULP).
    """
    u = bits & U32_MASK
    exp = (u >> 23) & 0xFF
    frac = u & 0x7FFFFF
    sign = (u >> 31) & 1
    if exp == 0xFF:
        if frac != 0 or sign:
            return VOLCANIC_CANONICAL_QNAN_U32
        return u  # +inf
    if exp == 0:
        # Zero and subnormal inputs flush to signed zero.
        return 0x80000000 if sign else 0x00000000
    if sign:
        return VOLCANIC_CANONICAL_QNAN_U32
    val = _u32_to_f32(u)
    return _f32_to_u32(math.sqrt(val))


# IEEE comparisons: NEQ and the two *_UNORD codes are true for an unordered pair.
_FOP_COMPARE = {
    FopTest.NEQ: operator.ne, FopTest.EQ: operator.eq,
    FopTest.GT: operator.gt, FopTest.GTE: operator.ge,
    FopTest.LTE: operator.le, FopTest.LT: operator.lt,
    FopTest.LT_UNORD: lambda a, b: not a >= b,
    FopTest.GTE_UNORD: lambda a, b: not a < b,
}


def _u32_to_i32(v: int) -> int:
    v &= U32_MASK
    return v - 0x100000000 if (v & 0x80000000) else v


def _u32_to_f32(v: int) -> float:
    return struct.unpack("<f", struct.pack("<I", v & U32_MASK))[0]


def _f32_to_u32(f: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", float(f)))[0]
    except OverflowError:
        return 0x7F800000 if f > 0 else 0xFF800000


def _round_f32(f: float) -> float:
    return _u32_to_f32(_f32_to_u32(f))


class GlobalMemory:
    """Mock 40/64-bit byte-addressed global memory (BDA / SSBO regions)."""

    def __init__(self) -> None:
        self._regions: Dict[int, bytearray] = {}

    def map_region(self, base_va: int, size_bytes: int, init_data: Optional[bytes] = None) -> None:
        buf = bytearray(size_bytes)
        if init_data is not None:
            if len(init_data) > size_bytes:
                raise ValueError("init_data exceeds region size")
            buf[: len(init_data)] = init_data
        self._regions[int(base_va)] = buf

    def _locate(self, va: int, size: int) -> Tuple[bytearray, int]:
        for base, buf in self._regions.items():
            if base <= va and (va + size) <= (base + len(buf)):
                return buf, va - base
        raise MemoryError(f"Unmapped or out-of-bounds global VA 0x{va:012x} (size={size}B)")

    def read_bytes(self, va: int, size: int) -> bytes:
        buf, off = self._locate(va, size)
        return bytes(buf[off : off + size])

    def write_bytes(self, va: int, data: bytes) -> None:
        buf, off = self._locate(va, len(data))
        buf[off : off + len(data)] = data

    def read_u32(self, va: int) -> int:
        buf, off = self._locate(va, 4)
        return struct.unpack_from("<I", buf, off)[0]

    def write_u32(self, va: int, val: int) -> None:
        buf, off = self._locate(va, 4)
        struct.pack_into("<I", buf, off, val & U32_MASK)

    def read_u64(self, va: int) -> int:
        buf, off = self._locate(va, 8)
        return struct.unpack_from("<Q", buf, off)[0]

    def write_u64(self, va: int, val: int) -> None:
        buf, off = self._locate(va, 8)
        struct.pack_into("<Q", buf, off, val & U64_MASK)


@dataclass
class SimResult:
    passed: bool
    halted_cleanly: bool
    steps: int
    inst_counts: Dict[str, int]
    max_temp_reg: int
    max_sh_reg: int
    max_cs_reg: int
    sram_bytes: int
    est_hw_us: float
    fault_reason: Optional[str]
    diagnostics: List[Diagnostic]
    state: "VolcanicUSCState"
    pending_fences: Tuple[int, ...] = ()
    written_spans: Tuple[Tuple[int, int], ...] = ()


class _SimFault(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        offset: Optional[int] = None,
        field: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.offset = offset
        self.field = field


_UNFENCED_BANKS = frozenset(
    {Bank.NONE, Bank.IMM, Bank.SC, Bank.DMA_GLOBAL, Bank.BIT_PRED_DST, Bank.EMC}
)


def _merge_written_spans(spans: Sequence[Tuple[int, int]]) -> Tuple[List[int], List[int]]:
    valid = sorted((s, e) for s, e in spans if e > s)
    if not valid:
        return [], []
    starts: List[int] = [valid[0][0]]
    ends: List[int] = [valid[0][1]]
    for s, e in valid[1:]:
        if s <= ends[-1]:
            if e > ends[-1]:
                ends[-1] = e
        else:
            starts.append(s)
            ends.append(e)
    return starts, ends


class VolcanicUSCState:
    """128-lane Volcanic USC architectural state."""

    def __init__(
        self,
        *,
        num_lanes: int = SUBGROUP_SIZE,
        workgroup_id: Tuple[int, int, int] = (0, 0, 0),
        num_workgroups: Tuple[int, int, int] = (1, 1, 1),
        local_id_base: int = 0,
        sh_init: Optional[Dict[int, int]] = None,
        cs_init: Optional[Dict[int, int]] = None,
        vi_init: Optional[Dict[int, Sequence[int]]] = None,
        sr_init: Optional[Dict[int, Sequence[int]]] = None,
        pout_init: Optional[Dict[int, Sequence[int]]] = None,
        memory: Optional[GlobalMemory] = None,
        poison_uninit: bool = True,
    ) -> None:
        if not (1 <= num_lanes <= SUBGROUP_SIZE):
            raise ValueError(f"num_lanes must be in 1..{SUBGROUP_SIZE}")
        self.num_lanes = num_lanes
        self.mem = memory if memory is not None else GlobalMemory()
        self.poison_uninit = poison_uninit
        poison_val = 0xA5A5A5A5 if poison_uninit else 0

        # Per-lane register files (indexed [reg][lane])
        self.temp: List[List[int]] = [[poison_val] * num_lanes for _ in range(256)]
        self.internal: List[List[int]] = [[poison_val] * num_lanes for _ in range(8)]
        self.vi: List[List[int]] = [[0] * num_lanes for _ in range(128)]
        self.sr: List[List[int]] = [[0] * num_lanes for _ in range(64)]
        self.pred: List[List[int]] = [[0] * num_lanes for _ in range(7)]
        self.pout: List[List[int]] = [[0] * num_lanes for _ in range(32)]
        self.emc: List[int] = [0] * num_lanes

        # Uniform / shared register files
        self.slot: List[int] = [poison_val] * 16
        self.sh: List[int] = [0] * 512
        self.cs: List[int] = [0] * 1024

        # Initialize Vulkan compute inputs
        wg_x, wg_y, wg_z = workgroup_id
        nwg_x, nwg_y, nwg_z = num_workgroups
        self.cs[0] = wg_x & U32_MASK
        self.cs[1] = wg_y & U32_MASK
        self.cs[2] = wg_z & U32_MASK
        for lane in range(num_lanes):
            lid = (local_id_base + lane) & U32_MASK
            self.vi[0][lane] = lid
            self.sr[0][lane] = wg_x & U32_MASK
            self.sr[1][lane] = wg_y & U32_MASK
            self.sr[2][lane] = wg_z & U32_MASK
            self.sr[14][lane] = lane  # Volcanic sr14 = inst_num (0..127)
            self.sr[SR_PIX_X][lane] = lane & 0xF
            self.sr[SR_PIX_Y][lane] = (lane >> 4) & 0xF
            self.sr[SR_RENDER_TGT_ID][lane] = 0
            self.sr[SR_VALID_MASK][lane] = 1
            self.sr[SR_INPUT_COV_MASK][lane] = 1
            self.sr[SR_OUTPUT_COV_MASK][lane] = 1
            self.sr[56][lane] = lane  # local_addr_inst_num
            self.sr[58][lane] = 0     # cluster_num

        if sh_init:
            for k, v in sh_init.items():
                self.sh[k] = int(v) & U32_MASK
        if cs_init:
            for k, v in cs_init.items():
                self.cs[k] = int(v) & U32_MASK
        if vi_init:
            for k, vals in vi_init.items():
                for lane in range(min(num_lanes, len(vals))):
                    self.vi[k][lane] = int(vals[lane]) & U32_MASK
        if sr_init:
            for k, vals in sr_init.items():
                for lane in range(min(num_lanes, len(vals))):
                    self.sr[k][lane] = int(vals[lane]) & U32_MASK
        if pout_init:
            for k, vals in pout_init.items():
                for lane in range(min(num_lanes, len(vals))):
                    self.pout[k][lane] = int(vals[lane]) & U32_MASK

        # Track peak register usage and 3D stage outputs
        self.max_temp_used = 0
        self.max_sh_used = max(sh_init.keys(), default=-1) + 1 if sh_init else 0
        self.max_cs_used = 3
        self.fences_pending: set[int] = set()
        self.mutex_locked: set[int] = set()
        self.wg_barriers: int = 0
        self.olchk_executed: bool = False
        self.wop_executed: bool = False
        self.d0_pending: bool = False
        self.slot_ctrl_fence: List[int] = [0] * 16
        self.slot_writes_seen: List[int] = []
        self.uvsw_ended: bool = False
        self.uvsw_vertices: List[Dict[int, List[int]]] = [{}]
        self.isp_feedback: List[Dict[str, Any]] = []
        self.eot_emits: List[Dict[str, Any]] = []
        self.smp_trace: List[Dict[str, Any]] = []
        self.tap_trace: List[Dict[str, Any]] = []

    def active_lanes(self, cc: int) -> List[int]:
        if cc == CC.ALWAYS:
            return list(range(self.num_lanes))
        if cc == CC.EXEC_MASK:
            return [l for l in range(self.num_lanes) if self.emc[l] == 0]
        if cc == CC.NOT_P0:
            p0 = self.pred[0]
            return [l for l in range(self.num_lanes) if self.emc[l] == 0 and p0[l] == 0]
        if cc == CC.P0:
            p0 = self.pred[0]
            return [l for l in range(self.num_lanes) if self.emc[l] == 0 and p0[l] != 0]
        return []

    def read_reg(self, reg: Reg, lane: int, offset: int = 0) -> int:
        b = reg.bank
        idx = reg.index + offset
        if b == Bank.TEMP:
            self.max_temp_used = max(self.max_temp_used, idx + 1)
            return self.temp[idx][lane]
        if b == Bank.INTERNAL:
            return self.internal[idx][lane]
        if b == Bank.SLOT:
            return self.slot[idx]
        if b == Bank.VI:
            return self.vi[idx][lane]
        if b == Bank.SH:
            self.max_sh_used = max(self.max_sh_used, idx + 1)
            return self.sh[idx]
        if b == Bank.SC:
            return SC_TABLE[idx]
        if b == Bank.CS:
            self.max_cs_used = max(self.max_cs_used, idx + 1)
            return self.cs[idx]
        if b == Bank.SR:
            return self.sr[idx][lane]
        if b == Bank.POUT:
            return self.pout[idx][lane]
        if b == Bank.EMC:
            return self.emc[lane]
        if b == Bank.IMM:
            return idx & U32_MASK
        if b == Bank.NONE or b == Bank.DMA_GLOBAL:
            return 0
        raise ValueError(f"Unsupported read bank {b}")

    def write_reg(self, reg: Reg, lane: int, val: int, offset: int = 0) -> None:
        v = val & U32_MASK
        b = reg.bank
        idx = reg.index + offset
        if b == Bank.NONE:
            return
        if b == Bank.TEMP:
            self.max_temp_used = max(self.max_temp_used, idx + 1)
            self.temp[idx][lane] = v
        elif b == Bank.INTERNAL:
            self.internal[idx][lane] = v
        elif b == Bank.SLOT:
            self.slot[idx] = v
        elif b == Bank.VI:
            self.vi[idx][lane] = v
        elif b == Bank.SH:
            self.max_sh_used = max(self.max_sh_used, idx + 1)
            self.sh[idx] = v
        elif b == Bank.CS:
            self.max_cs_used = max(self.max_cs_used, idx + 1)
            self.cs[idx] = v
        elif b == Bank.POUT:
            self.pout[idx][lane] = v
        elif b == Bank.EMC:
            self.emc[lane] = v
        elif b == Bank.BIT_PRED_DST:
            self.pred[0][lane] = 1 if v else 0
        else:
            raise ValueError(f"Unsupported write bank {b}")


def _eval_lut5(lut: int, a0: int, a1: int, a2: int, a3: int, p0_bit: int) -> int:
    """Bit-exact 5-input truth-table LUT across 32 bits: idx = (p0<<4)|(a3<<3)|(a2<<2)|(a1<<1)|a0."""
    # Fast vector bitwise evaluation across all 32 bits simultaneously!
    res = 0
    base = 16 if p0_bit else 0
    # Optimize common 2-input cases (when a2==0 and a3==0)
    if a2 == 0 and a3 == 0:
        nibble = (lut >> base) & 0xF
        if nibble == 0xA:  # in0
            return a0 & U32_MASK
        if nibble == 0xC:  # in1
            return a1 & U32_MASK
        if nibble == 0x8:  # in0 & in1
            return (a0 & a1) & U32_MASK
        if nibble == 0x6:  # in0 ^ in1
            return (a0 ^ a1) & U32_MASK
        if nibble == 0xE:  # in0 | in1
            return (a0 | a1) & U32_MASK
        if nibble == 0x5:  # ~in0
            return (~a0) & U32_MASK
        if nibble == 0x7:  # ~(in0 & in1)
            return (~(a0 & a1)) & U32_MASK
        if nibble == 0x1:  # ~(in0 | in1)
            return (~(a0 | a1)) & U32_MASK
        if nibble == 0x9:  # ~(in0 ^ in1)
            return (~(a0 ^ a1)) & U32_MASK
        if nibble == 0x0:
            return 0
        if nibble == 0xF:
            return U32_MASK

    # Full general 4-input bitwise truth table over all 16 minterms
    na0 = (~a0) & U32_MASK
    na1 = (~a1) & U32_MASK
    na2 = (~a2) & U32_MASK
    na3 = (~a3) & U32_MASK
    sub = (lut >> base) & 0xFFFF
    for k in range(16):
        if (sub >> k) & 1:
            m = a0 if (k & 1) else na0
            m &= a1 if (k & 2) else na1
            m &= a2 if (k & 4) else na2
            m &= a3 if (k & 8) else na3
            res |= m
    return res & U32_MASK


def _apply_bit_post_shift(sh_c: int, val: int, amt_word: int) -> int:
    """Apply ISA_BIT post-shift sh_c (+0x74) to 32-bit LUT output."""
    val &= U32_MASK
    amt = amt_word & 0x1F
    if sh_c == 0:
        return val
    if sh_c == 1:  # LSL
        return (val << amt) & U32_MASK
    if sh_c == 2:  # UBFE (offset=amt_word[4:0], width=amt_word[12:8] or default 32)
        width = (amt_word >> 8) & 0x3F
        if width == 0 or width >= 32:
            return (val >> amt) & U32_MASK
        return (val >> amt) & ((1 << width) - 1)
    if sh_c == 3:  # LSR
        return (val >> amt) & U32_MASK
    if sh_c == 4:  # ASR
        return (_u32_to_i32(val) >> amt) & U32_MASK
    if sh_c == 5:  # IBFE
        width = (amt_word >> 8) & 0x3F
        if width == 0 or width >= 32:
            return (_u32_to_i32(val) >> amt) & U32_MASK
        extracted = (val >> amt) & ((1 << width) - 1)
        if extracted & (1 << (width - 1)):
            extracted |= (~((1 << width) - 1)) & U32_MASK
        return extracted & U32_MASK
    if sh_c == 6:  # ROL
        return ((val << amt) | (val >> ((32 - amt) & 31))) & U32_MASK
    return val


def _apply_atomic(atomop: int, old: int, val: int, cmp_val: int, bits: int) -> int:
    mask = U64_MASK if bits == 64 else U32_MASK
    sign_bit = 1 << (bits - 1)
    old &= mask
    val &= mask

    def to_signed(x: int) -> int:
        return x - (mask + 1) if (x & sign_bit) else x

    if atomop == AtomOp.ADD:
        return (old + val) & mask
    if atomop == AtomOp.SUB:
        return (old - val) & mask
    if atomop == AtomOp.XCHG:
        return val
    if atomop == AtomOp.CMPXCHG:
        return val if old == (cmp_val & mask) else old
    if atomop == AtomOp.UMIN:
        return min(old, val)
    if atomop == AtomOp.IMIN:
        return (min(to_signed(old), to_signed(val))) & mask
    if atomop == AtomOp.UMAX:
        return max(old, val)
    if atomop == AtomOp.IMAX:
        return (max(to_signed(old), to_signed(val))) & mask
    if atomop == AtomOp.AND:
        return (old & val) & mask
    if atomop == AtomOp.OR:
        return (old | val) & mask
    if atomop == AtomOp.XOR:
        return (old ^ val) & mask
    raise ValueError(f"Unsupported atomop={atomop}")


def _inst_slot_indices(inst: DecodedInst) -> List[int]:
    """Return all SLOT register indices referenced in operands of a decoded instruction."""
    indices: List[int] = []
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
        val = inst.fields.get(key)
        if isinstance(val, Reg) and val.bank == Bank.SLOT:
            indices.append(val.index)
    return indices


def simulate_words(
    words: Sequence[int],
    state: VolcanicUSCState,
    *,
    max_steps: int = 100_000,
    strict_silicon: bool = True,
    enforce_slot_regs: bool = True,
    max_slot_regs: int = 4,
    shader_stage: str = "compute",
) -> SimResult:
    """Decode and execute a Volcanic USC compute shader across 128 lanes."""
    insts, dec_errs = decode_stream(words)
    diags: List[Diagnostic] = []
    if dec_errs:
        for e in dec_errs:
            diags.append(Diagnostic(code="USC_DECODE_ERROR", severity="error", message=e))
        return SimResult(
            passed=False,
            halted_cleanly=False,
            steps=0,
            inst_counts={},
            max_temp_reg=0,
            max_sh_reg=0,
            max_cs_reg=0,
            sram_bytes=0,
            est_hw_us=0.0,
            fault_reason=f"USC_DECODE_ERROR: {dec_errs[0]}",
            diagnostics=diags,
            state=state,
        )

    pc_to_idx: Dict[int, int] = {inst.pc: idx for idx, inst in enumerate(insts)}
    inst_counts: Dict[str, int] = {}
    steps = 0
    idx = 0
    halted = False
    fault_reason: Optional[str] = None
    warned_pcs: set[int] = set()
    written_spans: List[Tuple[int, int]] = []
    pending_reg_fences: Dict[Tuple[Bank, int], int] = {}
    slot_dma_fence: List[int] = [0] * 16
    dma_d0_open = False
    savl_reserved = False

    # Latency weights in USC clock cycles (6 USCs @ 1 GHz, 128-wide wave)
    cycle_cost = 0

    def _effective_slot_limit() -> int:
        return min(max_slot_regs, 3 if savl_reserved else 4)

    def _check_slot_limit(slot_idx: int, pc: int) -> None:
        if not enforce_slot_regs:
            return
        limit = _effective_slot_limit()
        if slot_idx < 0 or slot_idx >= limit:
            raise _SimFault(
                "USC_SLOT_REG_OOB",
                f"SLOT register sl{slot_idx} exceeds physical slot limit sl0..sl{limit - 1} ({shader_stage}) at @{pc}",
                offset=pc * 4,
                field="slot",
            )

    def _check_slot_ctrl_hazard(slot_idx: int, pc: int, op_label: str) -> None:
        if not strict_silicon:
            return
        live_mask = (state.slot_ctrl_fence[slot_idx] | slot_dma_fence[slot_idx]) if 0 <= slot_idx < 16 else 0
        if live_mask:
            raise _SimFault(
                "USC_SLOT_CTRL_FENCE_HAZARD",
                f"{op_label} overwrites sl{slot_idx} while transitive wait-fence mask 0x{live_mask:x} is pending at @{pc}",
                offset=pc * 4,
                field="fence_wait",
            )

    def _check_reg_fence(reg: Reg, offset: int, access: str, pc: int) -> None:
        if reg.bank == Bank.SLOT:
            _check_slot_limit(reg.index + offset, pc)
        if reg.bank == Bank.SH:
            sh_idx = reg.index + offset
            if sh_idx < 0 or sh_idx >= VOLCANIC_MAX_SHARED_REGS:
                raise _SimFault(
                    "USC_SH_BUDGET_EXCEEDED",
                    f"SH register sh{sh_idx} exceeds hardware limit sh0..sh{VOLCANIC_MAX_SHARED_REGS - 1} ({shader_stage}) at @{pc}",
                    offset=pc * 4,
                    field="shareds",
                )
        if not pending_reg_fences or reg.bank in _UNFENCED_BANKS:
            return
        key = (reg.bank, reg.index + offset)
        if key in pending_reg_fences:
            f_id = pending_reg_fences[key]
            raise _SimFault(
                "USC_DMA_FENCE_HAZARD",
                f"Register {Reg(reg.bank, reg.index + offset)} {access} before pending fence {f_id} cleared at @{pc}",
                offset=pc * 4,
                field="fence_wait",
            )

    def _read_reg(reg: Reg, lane: int, offset: int = 0) -> int:
        _check_reg_fence(reg, offset, "read", inst.pc)
        return state.read_reg(reg, lane, offset)

    def _write_reg(reg: Reg, lane: int, val: int, offset: int = 0) -> None:
        _check_reg_fence(reg, offset, "written", inst.pc)
        state.write_reg(reg, lane, val, offset)

    try:
        while idx < len(insts):
            if steps >= max_steps:
                fault_reason = f"USC_STEP_LIMIT_EXCEEDED: exceeded {max_steps} dynamic instructions"
                diags.append(Diagnostic(code="USC_STEP_LIMIT_EXCEEDED", severity="error", message=fault_reason, offset=insts[idx].pc * 4))
                break

            inst = insts[idx]
            f = inst.fields
            fam = inst.family
            steps += 1
            inst_counts[fam] = inst_counts.get(fam, 0) + 1

            # Handle inline fence_wait scoreboard clear
            fw = int(f.get("fence_wait", 0))
            if fam in ("CTRL", "CTRL_BP") and fw == 3:
                raise _SimFault(
                    "USC_CTRL_FW3_FORBIDDEN",
                    f"{fam} fence_wait=3 is forbidden at @{inst.pc}",
                    offset=inst.pc * 4,
                    field="fence_wait",
                )
            if strict_silicon:
                self_wait = check_usc_self_wait(inst)
                if self_wait is not None:
                    raise _SimFault(
                        self_wait[0],
                        self_wait[1],
                        offset=inst.pc * 4,
                        field="fence_wait",
                    )

            is_ctrl_end = fam == "CTRL" and int(f.get("op", -1)) == CtrlOp.END
            is_ctrl_nop = fam == "CTRL" and int(f.get("op", -1)) == CtrlOp.NOP
            if strict_silicon and is_ctrl_nop and (fw & 1) and (state.d0_pending or dma_d0_open):
                raise _SimFault(
                    "USC_DESCHED_LIVE_WF_COLLISION",
                    f"CTRL.NOP fence_wait=1 issued inside an open D0 batch at @{inst.pc}",
                    offset=inst.pc * 4,
                    field="fence_wait",
                )
            if strict_silicon and fam == "COND" and state.d0_pending:
                raise _SimFault(
                    "USC_D0_PENDING_BEFORE_COND",
                    f"Pending D0 fence must drain via CTRL.NOP (fence_set=1) before ISA_COND at @{inst.pc}",
                    offset=inst.pc * 4,
                    field="sf",
                )

            if fw:
                for counter in (1, 2):
                    if fw & counter:
                        state.fences_pending.discard(counter)
                if fw & 1:
                    dma_d0_open = False
                if pending_reg_fences:
                    for reg_key in [k for k, c in pending_reg_fences.items() if c in (1, 2) and (fw & c)]:
                        del pending_reg_fences[reg_key]
                for s_idx in range(16):
                    slot_dma_fence[s_idx] &= ~fw
                if fam == "CTRL":
                    for s_idx in range(16):
                        state.slot_ctrl_fence[s_idx] &= ~fw
                cycle_cost += 4

            is_desched_d0 = (fam in ("SMP", "TAP", "EMI", "PSB_WR", "PSB_RD") and int(f.get("sf", 2)) == 1) or (
                fam == "DMA" and int(f.get("sf", 0)) == 1
            )
            if (
                fam not in ("DMA", "CTRL_BP")
                and not is_ctrl_end
                and not is_ctrl_nop
                and not is_desched_d0
            ):
                fset_non_dma = int(f.get("fence_set", 0))
                if fset_non_dma:
                    state.fences_pending.add(fset_non_dma)

            if fam not in ("CTRL", "CTRL_BP"):
                prod_wf = 0 if (fam == "COND" or is_desched_d0) else (int(f.get("fence_set", 0)) & 0x3)
                wait_wf = fw & 0x3
                if fam == "DMA":
                    if wait_wf:
                        for s_idx in range(16):
                            if state.slot_ctrl_fence[s_idx] & wait_wf:
                                state.slot_ctrl_fence[s_idx] = (state.slot_ctrl_fence[s_idx] & ~wait_wf) | prod_wf
                    if prod_wf:
                        for s_idx in _inst_slot_indices(inst):
                            _check_slot_limit(s_idx, inst.pc)
                            if 0 <= s_idx < 16:
                                slot_dma_fence[s_idx] |= prod_wf
                else:
                    if wait_wf:
                        for s_idx in range(16):
                            if state.slot_ctrl_fence[s_idx] & wait_wf:
                                state.slot_ctrl_fence[s_idx] = (state.slot_ctrl_fence[s_idx] & ~wait_wf) | prod_wf
                    for s_idx in _inst_slot_indices(inst):
                        _check_slot_limit(s_idx, inst.pc)
                        if prod_wf and 0 <= s_idx < 16:
                            state.slot_ctrl_fence[s_idx] |= prod_wf

            if strict_silicon and fam in ("SMP", "TAP"):
                if int(f.get("sf", 2)) == 1:
                    state.d0_pending = True
            elif strict_silicon and fam == "EMI":
                if int(f.get("sf", 2)) == 1 and (int(f.get("fence_set", 0)) & 1):
                    state.d0_pending = True
            elif strict_silicon and fam == "PSB_WR":
                if int(f.get("sf", 2)) == 1 and (int(f.get("fence_set", 0)) & 1):
                    if state.d0_pending:
                        raise _SimFault(
                            "USC_D0_PENDING_REARM",
                            f"PSB_WR re-armed D0 fence before prior D0 drained at @{inst.pc}",
                            offset=inst.pc * 4,
                            field="sf",
                        )
                    state.d0_pending = True
            elif strict_silicon and fam == "PSB_RD":
                if int(f.get("sf", 2)) == 1 and (int(f.get("fence_set", 0)) & 1):
                    state.d0_pending = True
            elif strict_silicon and fam == "DMA" and int(f.get("sf", 0)) == 1:
                state.d0_pending = True

            if fam == "CTRL":
                cycle_cost += 2
                op = int(f["op"])
                if op == CtrlOp.END:
                    fset_end = int(f.get("fence_set", 0))
                    if fset_end:
                        state.fences_pending.add(fset_end)
                    if state.fences_pending:
                        raise _SimFault(
                            "USC_PENDING_FENCE_AT_END",
                            f"CTRL.END reached with pending fences {sorted(state.fences_pending)} at @{inst.pc}",
                            offset=inst.pc * 4,
                            field="fence_wait",
                        )
                    if state.mutex_locked:
                        raise _SimFault(
                            "USC_LOCKED_MUTEX_AT_END",
                            f"CTRL.END reached with locked mutexes {sorted(state.mutex_locked)} at @{inst.pc}",
                            offset=inst.pc * 4,
                            field="mutex_id",
                        )
                    halted = True
                    break
                if op == CtrlOp.NOP:
                    if int(f.get("fence_set", 0)) & 1:
                        state.d0_pending = False
                    idx += 1
                    continue
                if op == CtrlOp.LIMM:
                    dst_sl = int(f["dst"])
                    _check_slot_limit(dst_sl, inst.pc)
                    _check_slot_ctrl_hazard(dst_sl, inst.pc, "CTRL.LIMM")
                    state.slot_writes_seen.append(dst_sl)
                    state.slot[dst_sl] = int(f["imm"]) & U32_MASK
                    idx += 1
                    continue
                if op == CtrlOp.WGBARRIER:
                    state.wg_barriers += 1
                    cycle_cost += 16
                    idx += 1
                    continue
                if op == CtrlOp.MUTEX:
                    mid = int(f["mutex_id"])
                    if f["flag_a"]:
                        state.mutex_locked.add(mid)
                    else:
                        state.mutex_locked.discard(mid)
                    idx += 1
                    continue
                if op == CtrlOp.LAPC:
                    dst_sl = int(f["dst"])
                    _check_slot_limit(dst_sl, inst.pc)
                    _check_slot_ctrl_hazard(dst_sl, inst.pc, "CTRL.LAPC")
                    state.slot_writes_seen.append(dst_sl)
                    state.slot[dst_sl] = (inst.pc + int(f["rel_offset"])) & U32_MASK
                    idx += 1
                    continue
                if op == CtrlOp.SAVL:
                    dst_sl = int(f["dst"])
                    _check_slot_limit(dst_sl, inst.pc)
                    _check_slot_ctrl_hazard(dst_sl, inst.pc, "CTRL.SAVL")
                    savl_reserved = True
                    state.slot_writes_seen.append(dst_sl)
                    state.slot[dst_sl] = int(f.get("imm", 0)) & U32_MASK
                    idx += 1
                    continue
                if op in (CtrlOp.BR, CtrlOp.BA, CtrlOp.BRLT):
                    bcc = int(f["bcc"])
                    take = False
                    if op == CtrlOp.BRLT:
                        dst_sl = int(f["dst"])
                        _check_slot_limit(dst_sl, inst.pc)
                        _check_slot_ctrl_hazard(dst_sl, inst.pc, "CTRL.BRLT")
                        cnt = (state.slot[dst_sl] - 1) & U32_MASK
                        state.slot[dst_sl] = cnt
                        take = cnt != 0
                    elif bcc == BranchCond.ALWAYS:
                        take = True
                    elif bcc == BranchCond.ANY_EXEC:
                        take = any(e == 0 for e in state.emc)
                    elif bcc == BranchCond.NONE_EXEC:
                        take = all(e > 0 for e in state.emc)
                    elif bcc in (BranchCond.P0_ANY_TRUE, BranchCond.P0_ALL_FALSE, BranchCond.P0_ALL_TRUE):
                        # Model assumption: masked-off lanes do not take part in the p0 test.
                        p0 = [state.pred[0][l] != 0 for l in range(state.num_lanes) if state.emc[l] == 0]
                        if bcc == BranchCond.P0_ALL_TRUE:
                            take = all(p0)
                        else:
                            take = any(p0) == (bcc == BranchCond.P0_ANY_TRUE)
                    else:
                        # ALL_EXEC (3) is only inferred, so fail closed.
                        raise ValueError(f"Unsupported CTRL branch BCC={bcc} at @{inst.pc}")
                    if take:
                        if f["link"]:
                            dst_sl = int(f["dst"])
                            _check_slot_limit(dst_sl, inst.pc)
                            _check_slot_ctrl_hazard(dst_sl, inst.pc, "CTRL.BR(link)")
                            state.slot_writes_seen.append(dst_sl)
                            state.slot[dst_sl] = (inst.pc + inst.length) & U32_MASK
                        target_pc = int(f["imm"]) if op == CtrlOp.BA else (inst.pc + int(f["rel_offset"]))
                        if target_pc not in pc_to_idx:
                            raise ValueError(f"Branch at @{inst.pc} landed on non-instruction dword @{target_pc}")
                        idx = pc_to_idx[target_pc]
                        continue
                    idx += 1
                    continue
                if op == CtrlOp.OLCHK:
                    state.olchk_executed = True
                    idx += 1
                    continue
                if op == CtrlOp.WOP:
                    state.wop_executed = True
                    idx += 1
                    continue
                if op == CtrlOp.PHAS:
                    idx += 1
                    continue
                raise ValueError(f"Unsupported CTRL op={op} at @{inst.pc}")

            elif fam == "CTRL_BP":
                raise _SimFault(
                    "USC_BREAKPOINT",
                    f"CTRL.BREAKPOINT at @{inst.pc}",
                    offset=inst.pc * 4,
                )

            elif fam == "COND":
                cycle_cost += 2
                op = int(f["op"])
                cc2 = int(f["cc2"])
                p0_idx = int(f["p0"])
                neg0 = bool(f["neg0"])
                adj = int(f["adj"])
                p0_arr = state.pred[p0_idx]

                for lane in range(state.num_lanes):
                    if cc2 == 0:
                        cond = True
                    elif cc2 == 1:
                        cond = bool(p0_arr[lane])
                    elif cc2 == 2:
                        cond = False
                    else:
                        cond = bool(p0_arr[lane]) and bool(state.pred[int(f["p1"])][lane])
                    if neg0:
                        cond = not cond

                    if op == CondOp.CNDST:
                        if state.emc[lane] > 0 or not cond:
                            state.emc[lane] += adj
                    elif op == CondOp.CNDEF:
                        if state.emc[lane] == 0:
                            state.emc[lane] = adj
                        elif state.emc[lane] == adj:
                            state.emc[lane] = 0
                    elif op == CondOp.CNDEND:
                        state.emc[lane] = max(0, state.emc[lane] - adj)
                    elif op == CondOp.CNDSM:
                        state.emc[lane] = 0 if cond else max(1, adj)
                    elif op in (CondOp.CNDLT, CondOp.CNDLTB):
                        if state.emc[lane] == 0 and not cond:
                            state.emc[lane] += max(1, adj)
                idx += 1
                continue

            elif fam == "INT":
                cycle_cost += 4
                op = int(f["op"])
                mode = int(f["alu_mode"])
                rf = int(f["res_fmt"])
                s0f = int(f["src0_fmt"])
                s1f = int(f["src1_fmt"])
                is_signed0 = s0f in (IntFmt.S8, IntFmt.S16, IntFmt.S32, IntFmt.S64)
                is_signed1 = s1f in (IntFmt.S8, IntFmt.S16, IntFmt.S32, IntFmt.S64)
                d0: Reg = f["dst0"]  # type: ignore[assignment]
                d1: Reg = f["dst1"]  # type: ignore[assignment]
                s0: Reg = f["src0"]  # type: ignore[assignment]
                s1: Reg = f["src1"]  # type: ignore[assignment]
                s2: Reg = f["src2"]  # type: ignore[assignment]
                s0_neg, s0_abs = bool(f["src0_neg"]), bool(f["src0_abs"])
                s1_neg, s1_abs = bool(f["src1_neg"]), bool(f["src1_abs"])

                lanes = state.active_lanes(int(f["cc"]))
                for lane in lanes:
                    if rf == IntResFmt.BITS64 and mode == IntAluMode.ALU and op == IntOp.IADD:
                        lo0 = _read_reg(s0, lane, 0)
                        hi0 = _read_reg(s0, lane, 1) if s0f in (IntFmt.U64, IntFmt.S64) else (0xFFFFFFFF if (is_signed0 and (lo0 & 0x80000000)) else 0)
                        v0_64 = lo0 | (hi0 << 32)
                        lo1 = _read_reg(s1, lane, 0)
                        hi1 = _read_reg(s1, lane, 1) if s1f in (IntFmt.U64, IntFmt.S64) else (0xFFFFFFFF if (is_signed1 and (lo1 & 0x80000000)) else 0)
                        v1_64 = lo1 | (hi1 << 32)
                        res64 = (v0_64 + v1_64) & U64_MASK
                        _write_reg(d0, lane, res64 & U32_MASK, 0)
                        _write_reg(d0, lane, (res64 >> 32) & U32_MASK, 1)
                        continue

                    a = _read_reg(s0, lane)
                    b = _read_reg(s1, lane)
                    c = _read_reg(s2, lane)
                    if is_signed0:
                        a_s = _u32_to_i32(a)
                        if s0_abs:
                            a_s = abs(a_s)
                        if s0_neg:
                            a_s = -a_s
                        a_val = a_s
                    else:
                        a_val = (-a) & U32_MASK if s0_neg else a
                    if is_signed1:
                        b_s = _u32_to_i32(b)
                        if s1_abs:
                            b_s = abs(b_s)
                        if s1_neg:
                            b_s = -b_s
                        b_val = b_s
                    else:
                        b_val = (-b) & U32_MASK if s1_neg else b

                    if mode == IntAluMode.CMP:
                        if op == IntOp.IMAD_OR_LT:
                            pred = a_val < b_val
                        elif op == IntOp.EQ_OR_MAX:
                            pred = (a & U32_MASK) == (b & U32_MASK)
                        elif op == IntOp.IMAD_ALT_OR_NEQ:
                            pred = (a & U32_MASK) != (b & U32_MASK)
                        elif op == IntOp.GTE:
                            pred = a_val >= b_val
                        elif op == IntOp.IMAD64_OR_GT_OR_MIN:
                            pred = a_val > b_val
                        elif op == IntOp.LTE:
                            pred = a_val <= b_val
                        else:
                            raise ValueError(f"Unsupported INT CMP op={op} at @{inst.pc}")
                        _write_reg(d1, lane, 1 if pred else 0)
                        if d0.bank != Bank.NONE:
                            _write_reg(d0, lane, U32_MASK if pred else 0)
                    elif mode == IntAluMode.MINMAX:
                        if op == IntOp.EQ_OR_MAX:
                            res = max(a_val, b_val)
                        elif op == IntOp.IMAD64_OR_GT_OR_MIN:
                            res = min(a_val, b_val)
                        else:
                            raise ValueError(f"Unsupported INT MINMAX op={op} at @{inst.pc}")
                        _write_reg(d0, lane, res & U32_MASK)
                    else:  # ALU
                        if op == IntOp.IMOV or op == IntOp.MOV_OR_TIMER:
                            res = a_val
                        elif op == IntOp.IADD:
                            res = a_val + b_val
                        elif op == IntOp.IMUL:
                            res = a_val * b_val
                        elif op in (IntOp.IMAD_OR_LT, IntOp.IMAD_ALT_OR_NEQ, IntOp.IMAD64_OR_GT_OR_MIN):
                            c_val = _u32_to_i32(c) if is_signed0 else c
                            res = a_val * b_val + c_val
                        else:
                            raise ValueError(f"Unsupported INT ALU op={op} at @{inst.pc}")
                        if rf == IntResFmt.BITS64:
                            _write_reg(d0, lane, res & U32_MASK, 0)
                            _write_reg(d0, lane, (res >> 32) & U32_MASK, 1)
                        else:
                            _write_reg(d0, lane, res & U32_MASK)
                idx += 1
                continue

            elif fam == "FOP":
                cycle_cost += 4
                op = int(f["op"])
                d0 = f["dst0"]  # type: ignore[assignment]
                d1 = f["dst1"]  # type: ignore[assignment]
                s0 = f["src0"]  # type: ignore[assignment]
                s1 = f["src1"]  # type: ignore[assignment]
                s2 = f["src2"]  # type: ignore[assignment]
                sat = bool(f["sat"])
                lanes = state.active_lanes(int(f["cc"]))

                for lane in lanes:
                    v0 = _u32_to_f32(_read_reg(s0, lane))
                    if f["src0_abs"]:
                        v0 = abs(v0)
                    if f["src0_neg"]:
                        v0 = -v0
                    if f["src0_flr"]:
                        v0 = math.floor(v0)
                    v1 = _u32_to_f32(_read_reg(s1, lane))
                    v2 = _u32_to_f32(_read_reg(s2, lane))
                    if f["src2_abs"]:
                        v2 = abs(v2)
                    if f["src2_neg"]:
                        v2 = -v2
                    if f["src2_flr"]:
                        v2 = math.floor(v2)

                    if op == FopOp.FMAD:
                        res_f = _round_f32(math.fma(v0, v1, v2) if hasattr(math, "fma") else (v0 * v1 + v2))
                    elif op == FopOp.FMUL:
                        res_f = _round_f32(v0 * v1)
                    elif op == FopOp.FADD:
                        res_f = _round_f32(v0 + v1)
                    elif op == FopOp.FMOV:
                        res_f = v0
                    elif op == FopOp.FFRC:
                        res_f = _round_f32(v0 - math.floor(v0))
                    elif op == FopOp.FMOVC_PRED:
                        res_f = v2 if state.pred[0][lane] else v0
                    elif op in (FopOp.FCOMP, FopOp.FMOVC):
                        # ftst_*: src1 is sc0, not the right-hand operand.
                        tst = FopTest(f["tst_type"])
                        if op == FopOp.FMOVC and f["cmp_mode"] == 1 and tst in (FopTest.FMIN, FopTest.FMAX):
                            # Model minNum/maxNum for one NaN.
                            select = min if tst == FopTest.FMIN else max
                            res_f = v2 if math.isnan(v0) else select(v0, v2)
                        else:
                            pred = _FOP_COMPARE[tst](v0, v2)
                            if op == FopOp.FCOMP:
                                state.pred[0][lane] = int(pred)
                                continue
                            if f["cmp_mode"] != 2:
                                raise ValueError(f"Unsupported FMOVC cmp_mode={f['cmp_mode']} at @{inst.pc}")
                            res_f = float(pred)
                    else:
                        raise ValueError(f"Unsupported FOP op={op} at @{inst.pc}")

                    if sat:
                        res_f = 0.0 if (math.isnan(res_f) or res_f < 0.0) else (1.0 if res_f > 1.0 else res_f)
                    bits = _f32_to_u32(res_f)
                    _write_reg(d0, lane, bits)
                    if d1.bank != Bank.NONE:
                        _write_reg(d1, lane, bits)
                idx += 1
                continue

            elif fam == "AF32":
                cycle_cost += 8
                op = int(f["op"])
                # Enforce hardware BRN73233: FSIN/FCOS must not fold abs/neg onto AF32
                if op in (Af32Op.FSIN, Af32Op.FSIN_HP, Af32Op.FCOS, Af32Op.FCOS_HP) and (f["src_abs"] or f["src_neg"]):
                    raise ValueError(f"BRN73233 violation at @{inst.pc}: AF32 {Af32Op(op).name} cannot fold abs/neg")
                if op == Af32Op.FSQRT and strict_silicon and int(f.get("dst_fmt", 0)) != 0:
                    raise _SimFault(
                        "USC_AF32_BAD_DST_FMT",
                        f"AF32.FSQRT requires dst_fmt=0 (F32), got {f.get('dst_fmt')} at @{inst.pc}",
                        offset=inst.pc * 4,
                        field="dst_fmt",
                    )
                d = f["dst"]  # type: ignore[assignment]
                s = f["src"]  # type: ignore[assignment]
                for lane in state.active_lanes(int(f["cc"])):
                    raw_s = _read_reg(s, lane) & U32_MASK
                    if op == Af32Op.FSQRT:
                        if f["src_abs"]:
                            raw_s &= 0x7FFFFFFF
                        if f["src_neg"]:
                            raw_s ^= 0x80000000
                        _write_reg(d, lane, volcanic_af32_fsqrt_u32(raw_s))
                        continue
                    v = _u32_to_f32(raw_s)
                    if f["src_abs"]:
                        v = abs(v)
                    if f["src_neg"]:
                        v = -v
                    if op == Af32Op.FRCP:
                        r = math.copysign(math.inf, v) if v == 0.0 else (1.0 / v)
                    elif op == Af32Op.FRSQ:
                        r = math.inf if v == 0.0 else (math.nan if v < 0.0 else 1.0 / math.sqrt(v))
                    elif op == Af32Op.FLOG:
                        r = -math.inf if v == 0.0 else (math.nan if v < 0.0 else math.log2(v))
                    elif op == Af32Op.FEXP:
                        r = math.pow(2.0, v) if v < 128.0 else math.inf
                    elif op in (Af32Op.FSIN, Af32Op.FSIN_HP):
                        r = math.sin(v)
                    elif op in (Af32Op.FCOS, Af32Op.FCOS_HP):
                        r = math.cos(v)
                    elif op == Af32Op.FATAN:
                        r = math.atan(v)
                    else:
                        raise ValueError(f"Unsupported AF32 op={op} at @{inst.pc}")
                    _write_reg(d, lane, _f32_to_u32(r))
                idx += 1
                continue

            elif fam in ("BIT_LUT32", "BIT_LUT16"):
                cycle_cost += 4
                d0 = f["dst0"]  # type: ignore[assignment]
                s0 = f["src0"]  # type: ignore[assignment]
                s1 = f["src1"]  # type: ignore[assignment]
                s2 = f["src2"]  # type: ignore[assignment]
                s3 = f["src3"]  # type: ignore[assignment]
                lut = int(f["lut"])
                sh_c = int(f["sh_c"])

                # Detect likely Mesa PCO_OP_SHIFT bug: LUT=0xcccccccc selects in1 (src1) while src2=sc0 & sh_c!=0
                if (
                    inst.pc not in warned_pcs
                    and sh_c in (1, 3, 4, 6)
                    and (lut & 0xFFFF) == 0xCCCC
                    and s2 == Reg(Bank.SC, 0)
                    and s0 != Reg(Bank.SC, 0)
                    and s1 != Reg(Bank.SC, 0)
                ):
                    warned_pcs.add(inst.pc)
                    diags.append(
                        Diagnostic(
                            code="USC_BIT_SHIFT_LUT_SRC_MISMATCH",
                            severity="warning",
                            offset=inst.pc * 4,
                            field="BIT.lut/src0/src1/src2",
                            message=(
                                f"PC @{inst.pc} ({' '.join(f'0x{w:08x}' for w in inst.raw_words)}): "
                                f"{fam} has sh_c={sh_c} with lut=0x{lut:08x} (which selects in1={s1}, discarding in0={s0}) "
                                f"and shift count src2={s2} (0). Hardware computes {s1} shift-by 0 = {s1}!"
                            ),
                        )
                    )

                for lane in state.active_lanes(int(f["cc"])):
                    a0 = _read_reg(s0, lane)
                    a1 = _read_reg(s1, lane)
                    a2 = _read_reg(s2, lane)
                    a3 = _read_reg(s3, lane)
                    p0_b = state.pred[0][lane] if f["use_lut32"] else 0
                    lut_out = _eval_lut5(lut, a0, a1, a2, a3, p0_b)
                    out_v = _apply_bit_post_shift(sh_c, lut_out, a2) if sh_c else lut_out
                    _write_reg(d0, lane, out_v)
                idx += 1
                continue

            elif fam == "MOV":
                cycle_cost += 4
                src: Reg = f["src"]  # type: ignore[assignment]
                dst: Reg = f["dst"]  # type: ignore[assignment]
                bst: Reg = f["bst_len"]  # type: ignore[assignment]
                cnt = bst.index if bst.bank == Bank.IMM else max(1, _read_reg(bst, 0))
                cnt = max(1, cnt)
                for lane in state.active_lanes(int(f["cc"])):
                    for k in range(cnt):
                        v = _read_reg(src, lane, k)
                        _write_reg(dst, lane, v, k)
                idx += 1
                continue

            elif fam == "DOT8":
                cycle_cost += 4
                sm = int(f["sign_mode"])
                s0_signed = sm in (1, 2)
                s1_signed = sm in (1, 3)
                for lane in state.active_lanes(int(f["cc"])):
                    a = _read_reg(f["src0"], lane)  # type: ignore[arg-type]
                    b = _read_reg(f["src1"], lane)  # type: ignore[arg-type]
                    c = _read_reg(f["src2"], lane)  # type: ignore[arg-type]
                    acc = c
                    for bi in range(4):
                        x = (a >> (bi * 8)) & 0xFF
                        y = (b >> (bi * 8)) & 0xFF
                        if s0_signed and x >= 128:
                            x -= 256
                        if s1_signed and y >= 128:
                            y -= 256
                        acc = (acc + x * y) & U32_MASK
                    _write_reg(f["dst0"], lane, acc)  # type: ignore[arg-type]
                idx += 1
                continue

            elif fam == "DMA":
                cycle_cost += 24
                op = int(f["op"])
                fset = int(f["fence_set"])
                if op == DmaOp.IDF:
                    state.fences_pending.clear()
                    pending_reg_fences.clear()
                    slot_dma_fence[:] = [0] * 16
                    dma_d0_open = False
                    state.d0_pending = False
                    if fset:
                        state.fences_pending.add(fset)
                    idx += 1
                    continue
                if op in (DmaOp.MEMBARRIER0, DmaOp.MEMBARRIER1, DmaOp.MEMBARRIER2, DmaOp.MEMBARRIER3):
                    if fset:
                        state.fences_pending.add(fset)
                    idx += 1
                    continue

                addr_base: Reg = f["addr_base"]  # type: ignore[assignment]
                addr_off: Reg = f["addr_off"]    # type: ignore[assignment]
                data_reg: Reg = f["data"]        # type: ignore[assignment]
                dst_reg: Reg = f["dst"]          # type: ignore[assignment]
                burst_reg: Reg = f["burst_bytes"]  # type: ignore[assignment]

                # Hardware invariant: SH 64-bit BDA base pair must be even-aligned!
                if addr_base.bank == Bank.SH and (addr_base.index & 1) != 0:
                    raise ValueError(f"DMA.ADDR_BASE SH register {addr_base} violates 2-reg even alignment at @{inst.pc}")

                nbytes = 2048 if (burst_reg.bank == Bank.IMM and burst_reg.index == 0) else (
                    burst_reg.index if burst_reg.bank == Bank.IMM else _read_reg(burst_reg, 0)
                )
                if nbytes <= 0:
                    raise _SimFault(
                        "USC_DMA_INVALID_SIZE",
                        f"DMA {DmaOp(op).name} requires nbytes > 0 (got {nbytes}) at @{inst.pc}",
                        offset=inst.pc * 4,
                        field="burst_bytes",
                    )
                ndwords = max(1, (nbytes + 3) // 4)
                lanes = state.active_lanes(int(f["cc"]))

                for lane in lanes:
                    lo = _read_reg(addr_base, lane, 0)
                    hi = _read_reg(addr_base, lane, 1) if addr_base.bank not in (Bank.NONE, Bank.DMA_GLOBAL) else 0
                    va = lo | (hi << 32)
                    if addr_off.bank != Bank.NONE:
                        va = (va + _read_reg(addr_off, lane)) & U64_MASK

                    if op == DmaOp.LD:
                        raw_b = state.mem.read_bytes(va, nbytes)
                        for k in range(ndwords):
                            chunk = raw_b[k * 4 : (k + 1) * 4].ljust(4, b"\x00")
                            _write_reg(dst_reg, lane, struct.unpack("<I", chunk)[0], k)
                    elif op == DmaOp.ST:
                        out_b = bytearray()
                        for k in range(ndwords):
                            out_b.extend(struct.pack("<I", _read_reg(data_reg, lane, k)))
                        state.mem.write_bytes(va, bytes(out_b[:nbytes]))
                        written_spans.append((va, va + nbytes))
                    elif op == DmaOp.ATOM32:
                        aop = int(f["atomop"])
                        old = state.mem.read_u32(va)
                        if aop == AtomOp.CMPXCHG:
                            cmp_v = _read_reg(data_reg, lane, 0)
                            swp_v = _read_reg(data_reg, lane, 1)
                            new = _apply_atomic(aop, old, swp_v, cmp_v, 32)
                        else:
                            new = _apply_atomic(aop, old, _read_reg(data_reg, lane, 0), 0, 32)
                        state.mem.write_u32(va, new)
                        written_spans.append((va, va + 4))
                        if dst_reg.bank != Bank.NONE:
                            _write_reg(dst_reg, lane, old)
                    elif op == DmaOp.ATOM64:
                        aop = int(f["atomop"])
                        old = state.mem.read_u64(va)
                        v_lo = _read_reg(data_reg, lane, 0)
                        v_hi = _read_reg(data_reg, lane, 1)
                        val64 = v_lo | (v_hi << 32)
                        if aop == AtomOp.CMPXCHG:
                            s_lo = _read_reg(data_reg, lane, 2)
                            s_hi = _read_reg(data_reg, lane, 3)
                            new = _apply_atomic(aop, old, s_lo | (s_hi << 32), val64, 64)
                        else:
                            new = _apply_atomic(aop, old, val64, 0, 64)
                        state.mem.write_u64(va, new)
                        written_spans.append((va, va + 8))
                        if dst_reg.bank != Bank.NONE:
                            _write_reg(dst_reg, lane, old & U32_MASK, 0)
                            _write_reg(dst_reg, lane, (old >> 32) & U32_MASK, 1)
                    else:
                        raise ValueError(f"Unsupported DMA op={op} at @{inst.pc}")

                if fset != 0:
                    state.fences_pending.add(fset)
                    if op == DmaOp.LD and fset == 1:
                        dma_d0_open = True
                elif lanes:
                    state.fences_pending.add(0)

                if lanes and op in (DmaOp.LD, DmaOp.ATOM32, DmaOp.ATOM64) and dst_reg.bank != Bank.NONE:
                    reg_cnt = ndwords if op == DmaOp.LD else (1 if op == DmaOp.ATOM32 else 2)
                    for k in range(reg_cnt):
                        pending_reg_fences[(dst_reg.bank, dst_reg.index + k)] = fset

                idx += 1
                continue

            elif fam == "EMI":
                cycle_cost += 4
                eop = int(f["op"])
                cc = int(f["cc"])
                lanes = state.active_lanes(cc)
                if eop == EmiOp.UVSW_WRITE_EMIT_ENDTASK and cc != int(CC.EXEC_MASK):
                    raise _SimFault(
                        "USC_EMI_UVSW_BAD_CC",
                        f"UVSW_WRITE_EMIT_ENDTASK requires CC.EXEC_MASK at @{inst.pc}",
                        offset=inst.pc * 4,
                    )
                if eop in (
                    EmiOp.UVSW_WRITE,
                    EmiOp.UVSW_EMIT,
                    EmiOp.UVSW_ENDTASK,
                    EmiOp.UVSW_EMIT_ENDTASK,
                    EmiOp.UVSW_CUT,
                    EmiOp.UVSW_EMIT_CUT,
                    EmiOp.UVSW_WRITE_EMIT_ENDTASK,
                ):
                    if state.uvsw_ended:
                        raise _SimFault(
                            "USC_UVSW_AFTER_ENDTASK",
                            f"UVSW write/emit after UVSW ENDTASK at @{inst.pc}",
                            offset=inst.pc * 4,
                        )
                    if eop in (EmiOp.UVSW_WRITE, EmiOp.UVSW_WRITE_EMIT_ENDTASK):
                        src0_reg = f["src0"]
                        src1_reg = f["src1"]
                        assert isinstance(src0_reg, Reg) and isinstance(src1_reg, Reg)
                        uvsw_slot = src0_reg.index
                        slot_vals = [
                            _read_reg(src1_reg, lane) if lane in lanes else 0
                            for lane in range(state.num_lanes)
                        ]
                        state.uvsw_vertices[-1][uvsw_slot] = slot_vals
                    if eop in (EmiOp.UVSW_EMIT, EmiOp.UVSW_EMIT_ENDTASK, EmiOp.UVSW_EMIT_CUT, EmiOp.UVSW_CUT):
                        state.uvsw_vertices.append({})
                    if eop in (EmiOp.UVSW_ENDTASK, EmiOp.UVSW_EMIT_ENDTASK, EmiOp.UVSW_WRITE_EMIT_ENDTASK):
                        state.uvsw_ended = True
                elif eop in (EmiOp.ISP_FEEDBACK_ATST, EmiOp.ISP_FEEDBACK_DEPTH, EmiOp.ISP_FEEDBACK_CFB):
                    if not state.olchk_executed:
                        raise _SimFault(
                            "USC_ISP_FEEDBACK_NO_OLCHK",
                            f"EMI ISP feedback before CTRL.OLCHK at @{inst.pc}",
                            offset=inst.pc * 4,
                        )
                    state.isp_feedback.append({"op": EmiOp(eop).name, "pc": inst.pc, "lanes": len(lanes)})
                elif eop in (EmiOp.ISP_READ_DEPTH, EmiOp.ISP_READ_STENCIL):
                    dst_reg = f["dst"]
                    assert isinstance(dst_reg, Reg)
                    if dst_reg.bank != Bank.NONE:
                        for lane in lanes:
                            _write_reg(dst_reg, lane, 0x3F800000 if eop == EmiOp.ISP_READ_DEPTH else 0)
                idx += 1
                continue

            elif fam == "SMP":
                cycle_cost += 8
                if int(f["dmn"]) > 2:
                    raise _SimFault(
                        "USC_SMP_BAD_DMN",
                        f"SMP invalid dmn={f['dmn']} at @{inst.pc}",
                        offset=inst.pc * 4,
                    )
                if int(f["sbmode"]) not in SMP_VALID_SB_MODES:
                    raise _SimFault(
                        "USC_SMP_BAD_SBMODE",
                        f"SMP invalid sbmode={f['sbmode']} at @{inst.pc}",
                        offset=inst.pc * 4,
                    )
                lanes = state.active_lanes(int(f["cc"]))
                dst_reg = f["dst"]
                assert isinstance(dst_reg, Reg)
                if dst_reg.bank != Bank.NONE:
                    for lane in lanes:
                        _write_reg(dst_reg, lane, 0x3F800000, 0)
                state.smp_trace.append({
                    "pc": inst.pc,
                    "dmn": int(f["dmn"]),
                    "sbmode": int(f["sbmode"]),
                    "wrt": bool(f.get("wrt", False)),
                    "array": bool(f.get("array", False)),
                })
                idx += 1
                continue

            elif fam == "TAP":
                cycle_cost += 4
                if int(f["dim_flags"]) not in (2, 3, 6, 7):
                    raise _SimFault(
                        "USC_TAP_BAD_DIM",
                        f"TAP invalid dim_flags={f['dim_flags']} at @{inst.pc}",
                        offset=inst.pc * 4,
                    )
                lanes = state.active_lanes(int(f["cc"]))
                dst_reg = f["dst"]
                assert isinstance(dst_reg, Reg)
                if dst_reg.bank != Bank.NONE:
                    for lane in lanes:
                        _write_reg(dst_reg, lane, 0)
                state.tap_trace.append({"pc": inst.pc, "dim_flags": int(f["dim_flags"])})
                idx += 1
                continue

            elif fam == "PSB_WR":
                cycle_cost += 4
                wr_mode = int(f["wr_mode"])
                pout = int(f["pout"])
                is_64 = bool(f["is_64bit"])
                src0_reg = f["src0"]
                src1_reg = f["src1"]
                assert isinstance(src0_reg, Reg) and isinstance(src1_reg, Reg)
                ok_psb, psb_err = is_valid_psb_wr(
                    pout=pout,
                    wr_mode=wr_mode,
                    is_64bit=is_64,
                    src0=src0_reg,
                    src1=src1_reg,
                    fmt_src0=int(f["fmt_src0"]),
                    fmt_src1=int(f["fmt_src1"]),
                )
                if not ok_psb:
                    raise _SimFault("USC_PSB_WR_INVALID", psb_err or "invalid PSB_WR", offset=inst.pc * 4)
                if wr_mode == PSB_WR_MODE_DIRECT and not state.olchk_executed:
                    raise _SimFault(
                        "USC_PSB_WR_NO_OLCHK",
                        f"PSB_WR wr_mode=1 direct POUTWRITE before CTRL.OLCHK at @{inst.pc}",
                        offset=inst.pc * 4,
                    )
                if wr_mode in (PSB_WR_MODE_EMITPIX_INTERMEDIATE, PSB_WR_MODE_EMITPIX_FINAL) and not state.wop_executed:
                    raise _SimFault(
                        "USC_EMITPIX_NO_WOP",
                        f"PSB_WR EMITPIX wr_mode={wr_mode} before CTRL.WOP at @{inst.pc}",
                        offset=inst.pc * 4,
                    )
                lanes = state.active_lanes(int(f["cc"]))
                if wr_mode in (0, PSB_WR_MODE_DIRECT):
                    for lane in lanes:
                        state.pout[pout][lane] = _read_reg(src0_reg, lane)
                        if is_64 and src1_reg.bank != Bank.NONE:
                            state.pout[pout + 1][lane] = _read_reg(src1_reg, lane)
                else:
                    state.eot_emits.append({
                        "pc": inst.pc,
                        "wr_mode": wr_mode,
                        "end_flag": bool(f["end_flag"]),
                        "emit_tile_done": bool(f["emit_tile_done"]),
                        "state_word0": _read_reg(src0_reg, lanes[0]) if lanes else 0,
                    })
                idx += 1
                continue

            elif fam == "PSB_RD":
                cycle_cost += 4
                pout = int(f["pout"])
                is_64 = bool(f["is_64bit"])
                if is_64 and (pout & 1) != 0:
                    raise _SimFault("USC_PSB_RD_ODD_POUT64", f"64-bit PSB_RD odd pout{pout}", offset=inst.pc * 4)
                dst_reg = f["dst"]
                assert isinstance(dst_reg, Reg)
                lanes = state.active_lanes(int(f["cc"]))
                for lane in lanes:
                    _write_reg(dst_reg, lane, state.pout[pout][lane], 0)
                    if is_64:
                        _write_reg(dst_reg, lane, state.pout[pout + 1][lane], 1)
                idx += 1
                continue

            else:
                raise ValueError(f"Unsupported family {fam} in compute simulator at @{inst.pc}")

        if not halted and fault_reason is None:
            fault_reason = "USC_MISSING_CTRL_END: shader fell off end without CTRL.END"
            diags.append(Diagnostic(code="USC_MISSING_CTRL_END", severity="error", message=fault_reason))

    except _SimFault as exc:
        fault_reason = f"{exc.code}: {exc.message}" if not exc.message.startswith(f"{exc.code}:") else exc.message
        diags.append(
            Diagnostic(
                code=exc.code,
                severity="error",
                message=exc.message,
                offset=exc.offset,
                field=exc.field,
            )
        )
    except Exception as exc:
        fault_reason = f"USC_EXEC_FAULT: {exc}"
        diags.append(Diagnostic(code="USC_EXEC_FAULT", severity="error", message=str(exc)))

    sram_bytes = (state.max_temp_used * state.num_lanes * 4) + (state.max_cs_used * 4) + (state.max_sh_used * 4)
    # 1.0 GHz USC clock -> cycles / 1000.0 us
    est_hw_us = cycle_cost / 1000.0
    return SimResult(
        passed=(fault_reason is None and halted),
        halted_cleanly=halted,
        steps=steps,
        inst_counts=inst_counts,
        max_temp_reg=state.max_temp_used,
        max_sh_reg=state.max_sh_used,
        max_cs_reg=state.max_cs_used,
        sram_bytes=sram_bytes,
        est_hw_us=est_hw_us,
        fault_reason=fault_reason,
        diagnostics=diags,
        state=state,
        pending_fences=tuple(sorted(state.fences_pending)),
        written_spans=tuple(written_spans),
    )


def evaluate_compute_shader(
    words: Sequence[int],
    *,
    workload: str,
    target: str = "volcanic-dxt-48-1536",
    state: Optional[VolcanicUSCState] = None,
    ssbo_va: Optional[int] = None,
    expected_u32: Optional[Sequence[int]] = None,
    expected_f32: Optional[Sequence[float]] = None,
    f32_tol: float = 1e-4,
    max_steps: int = 100_000,
    strict_silicon: bool = True,
    enforce_slot_regs: bool = True,
    max_slot_regs: int = 4,
    poison_uninit: bool = True,
    shader_stage: str = "compute",
) -> Dict[str, Any]:
    """Run a 128-lane Volcanic USC simulation and emit a freesilicon.twin.v1 verdict."""
    t0 = time.perf_counter()
    st = state if state is not None else VolcanicUSCState(poison_uninit=poison_uninit)
    sim = simulate_words(
        words,
        st,
        max_steps=max_steps,
        strict_silicon=strict_silicon,
        enforce_slot_regs=enforce_slot_regs,
        max_slot_regs=max_slot_regs,
        shader_stage=shader_stage,
    )

    diags = list(sim.diagnostics)
    passed = sim.passed
    fault_reason = sim.fault_reason
    nmse: Optional[float] = None
    max_abs_err: Optional[float] = None
    mismatches = 0
    unwritten_lanes = 0
    first_mismatches: List[Dict[str, Any]] = []

    def _fail_eval(code: str, msg: str, *, field: Optional[str] = None) -> None:
        nonlocal passed, fault_reason, nmse, max_abs_err
        passed = False
        nmse = None
        max_abs_err = None
        fault_reason = f"{code}: {msg}"
        diags.append(Diagnostic(code=code, severity="error", message=msg, field=field))

    if passed:
        if expected_u32 is not None and expected_f32 is not None:
            _fail_eval(
                "USC_AMBIGUOUS_EXPECTED_OUTPUT",
                "Both expected_u32 and expected_f32 were provided",
                field="expected",
            )
        elif ssbo_va is None or (expected_u32 is None and expected_f32 is None):
            _fail_eval(
                "USC_UNVERIFIED_OUTPUT",
                "Output verification requires ssbo_va and expected_u32 or expected_f32",
                field="ssbo_va",
            )
        elif isinstance(ssbo_va, bool) or not isinstance(ssbo_va, int) or ssbo_va < 0:
            _fail_eval(
                "USC_INVALID_REFERENCE",
                f"ssbo_va must be a non-negative int (got {ssbo_va!r})",
                field="ssbo_va",
            )
        elif expected_f32 is not None and (
            isinstance(f32_tol, bool)
            or not isinstance(f32_tol, (int, float))
            or not math.isfinite(float(f32_tol))
            or float(f32_tol) < 0.0
        ):
            _fail_eval(
                "USC_INVALID_REFERENCE",
                f"f32_tol must be a finite number >= 0 (got {f32_tol!r})",
                field="f32_tol",
            )
        else:
            expected_seq: Sequence[Any] = expected_u32 if expected_u32 is not None else expected_f32  # type: ignore[assignment]
            if len(expected_seq) == 0:
                _fail_eval(
                    "USC_EMPTY_EXPECTED_OUTPUT",
                    "Expected output sequence must be non-empty",
                    field="expected_u32" if expected_u32 is not None else "expected_f32",
                )
            else:
                ref_ok = True
                if expected_u32 is not None:
                    for idx_ref, exp in enumerate(expected_u32):
                        if isinstance(exp, bool) or not isinstance(exp, int) or not (0 <= exp <= U32_MASK):
                            _fail_eval(
                                "USC_INVALID_REFERENCE",
                                f"expected_u32[{idx_ref}]={exp!r} is not an int in [0, 0xffffffff]",
                                field="expected_u32",
                            )
                            ref_ok = False
                            break
                else:
                    assert expected_f32 is not None
                    for idx_ref, exp in enumerate(expected_f32):
                        if isinstance(exp, bool) or not isinstance(exp, (int, float)) or not math.isfinite(float(exp)):
                            _fail_eval(
                                "USC_INVALID_REFERENCE",
                                f"expected_f32[{idx_ref}]={exp!r} is not a finite number",
                                field="expected_f32",
                            )
                            ref_ok = False
                            break

                if ref_ok:
                    span_starts, span_ends = _merge_written_spans(sim.written_spans)
                    unwritten_sample: List[int] = []
                    for i in range(len(expected_seq)):
                        lo = ssbo_va + i * 4
                        hi = lo + 4
                        s_idx = bisect_right(span_starts, lo) - 1
                        if s_idx < 0 or span_ends[s_idx] < hi:
                            unwritten_lanes += 1
                            if len(unwritten_sample) < 4:
                                unwritten_sample.append(i)
                    if unwritten_lanes > 0:
                        _fail_eval(
                            "USC_UNWRITTEN_OUTPUT",
                            f"{unwritten_lanes}/{len(expected_seq)} expected SSBO lanes were not written during this run (sample_lanes={unwritten_sample})",
                            field="ssbo_va",
                        )
                    elif expected_u32 is not None:
                        try:
                            sq_err = 0.0
                            sq_ref = 0.0
                            max_e = 0.0
                            for i, exp in enumerate(expected_u32):
                                got = st.mem.read_u32(ssbo_va + i * 4)
                                diff = abs(int(got) - int(exp))
                                sq_err += float(diff * diff)
                                sq_ref += float(int(exp) * int(exp))
                                if diff > max_e:
                                    max_e = float(diff)
                                if got != (exp & U32_MASK):
                                    mismatches += 1
                                    if len(first_mismatches) < 4:
                                        first_mismatches.append({"lane": i, "got": f"0x{got:08x}", "expected": f"0x{exp:08x}"})
                            nmse = sq_err / max(1.0, sq_ref)
                            max_abs_err = max_e
                            if mismatches > 0:
                                passed = False
                                fault_reason = f"USC_SSBO_MISMATCH: {mismatches}/{len(expected_u32)} u32 lanes mismatched (max_abs_err={max_e:g})"
                                diags.append(
                                    Diagnostic(
                                        code="USC_SSBO_MISMATCH",
                                        severity="error",
                                        message=f"{fault_reason}; sample={first_mismatches}",
                                        field="ssbo_u32",
                                    )
                                )
                        except MemoryError as exc:
                            _fail_eval("USC_SSBO_UNMAPPED", str(exc), field="ssbo_va")
                    else:
                        assert expected_f32 is not None
                        try:
                            sq_err = 0.0
                            sq_ref = 0.0
                            max_e = 0.0
                            for i, exp in enumerate(expected_f32):
                                got = _u32_to_f32(st.mem.read_u32(ssbo_va + i * 4))
                                if math.isnan(got) or math.isinf(got):
                                    mismatches += 1
                                    max_e = float("inf")
                                    if len(first_mismatches) < 4:
                                        first_mismatches.append({"lane": i, "got": str(got), "expected": exp})
                                    continue
                                diff = abs(got - float(exp))
                                sq_err += diff * diff
                                sq_ref += float(exp) * float(exp)
                                if diff > max_e:
                                    max_e = diff
                                if diff > f32_tol:
                                    mismatches += 1
                                    if len(first_mismatches) < 4:
                                        first_mismatches.append({"lane": i, "got": got, "expected": float(exp)})
                            if math.isinf(max_e):
                                nmse = None
                                max_abs_err = None
                            else:
                                nmse = sq_err / max(1e-12, sq_ref)
                                max_abs_err = max_e
                            if mismatches > 0:
                                passed = False
                                fault_reason = f"USC_SSBO_MISMATCH: {mismatches}/{len(expected_f32)} f32 lanes mismatched (max_abs_err={max_e})"
                                diags.append(
                                    Diagnostic(
                                        code="USC_SSBO_MISMATCH",
                                        severity="error",
                                        message=f"{fault_reason}; sample={first_mismatches}",
                                        field="ssbo_f32",
                                    )
                                )
                        except MemoryError as exc:
                            _fail_eval("USC_SSBO_UNMAPPED", str(exc), field="ssbo_va")

    eval_ms = (time.perf_counter() - t0) * 1000.0
    checks: Dict[str, Any] = {
        "decode_ok": not any(d.code == "USC_DECODE_ERROR" for d in diags),
        "halted_cleanly": sim.halted_cleanly,
        "dynamic_steps": sim.steps,
        "lanes": st.num_lanes,
        "temps_used": sim.max_temp_reg,
        "shareds_used": sim.max_sh_reg,
        "common_store_used": sim.max_cs_reg,
        "wg_barriers": st.wg_barriers,
        "inst_histogram": sim.inst_counts,
        "ssbo_mismatches": mismatches,
        "pending_fences": list(sim.pending_fences),
        "unwritten_output_lanes": unwritten_lanes,
    }
    if first_mismatches:
        checks["first_mismatches"] = first_mismatches

    return make_verdict(
        domain="freeusc",
        target=target,
        workload=workload,
        passed=passed,
        eval_ms=eval_ms,
        checks=checks,
        diagnostics=diags,
        fault_reason=fault_reason,
        fault_severity=0.8 if mismatches > 0 else 1.0,
        nmse=nmse,
        max_abs_err=max_abs_err,
        sram_bytes=sim.sram_bytes,
        sram_limit_bytes=VOLCANIC_USC_DEFAULT_SRAM_LIMIT,
        est_hw_us=sim.est_hw_us,
    )


def _div_round_up(n: int, d: int) -> int:
    return (n + d - 1) // d if n > 0 else 0


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


_VALID_SHADER_STAGES = frozenset({"compute", "vertex", "fragment", "geometry", "tess_ctrl", "tess_eval"})
_SC_IMM_VALUES = frozenset(SC_TABLE)


def audit_usc_shader_budgets(
    spec: Dict[str, Any],
    *,
    words: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Audit Volcanic bounded UBO-to-SH spans, SH budgets, and const_pool caps."""
    diags: List[Diagnostic] = []
    checks: Dict[str, Any] = {}

    if not isinstance(spec, dict):
        diags.append(
            Diagnostic(
                code="USC_BUDGET_INVALID_SPEC",
                severity="error",
                message=f"sh_const_pool spec must be a dict, got {type(spec).__name__}",
                field="sh_const_pool",
            )
        )
        return {"ok": False, "diagnostics": diags, "checks": checks}

    stage = str(spec.get("stage", "compute")).lower()
    if stage not in _VALID_SHADER_STAGES:
        diags.append(
            Diagnostic(
                code="USC_BUDGET_INVALID_STAGE",
                severity="error",
                message=f"Unknown shader stage {stage!r} (expected one of {sorted(_VALID_SHADER_STAGES)})",
                field="stage",
            )
        )
    is_compute = stage == "compute"
    checks["budget_stage"] = stage

    headroom_raw = spec.get("const_pool_headroom", VOLCANIC_CONST_POOL_HEADROOM)
    if not _is_nonneg_int(headroom_raw) or headroom_raw >= VOLCANIC_MAX_CONST_POOL:
        diags.append(
            Diagnostic(
                code="USC_BUDGET_INVALID_HEADROOM",
                severity="error",
                message=f"const_pool_headroom={headroom_raw!r} must be an int in [0, {VOLCANIC_MAX_CONST_POOL - 1}]",
                field="const_pool_headroom",
            )
        )
        headroom = VOLCANIC_CONST_POOL_HEADROOM
    else:
        headroom = int(headroom_raw)
    max_ubo_sh_end = VOLCANIC_MAX_SHARED_REGS - headroom

    base_shareds_raw = spec.get("base_shareds", spec.get("shareds", 0))
    total_shareds_raw = spec.get("shareds", base_shareds_raw)
    if not _is_nonneg_int(base_shareds_raw) or not _is_nonneg_int(total_shareds_raw):
        diags.append(
            Diagnostic(
                code="USC_SH_BUDGET_EXCEEDED",
                severity="error",
                message=f"shareds/base_shareds must be non-negative ints (got shareds={total_shareds_raw!r}, base_shareds={base_shareds_raw!r})",
                field="shareds",
            )
        )
        base_shareds = 0
        total_shareds = 0
    else:
        base_shareds = int(base_shareds_raw)
        total_shareds = int(total_shareds_raw)
        if total_shareds > VOLCANIC_MAX_SHARED_REGS:
            diags.append(
                Diagnostic(
                    code="USC_SH_BUDGET_EXCEEDED",
                    severity="error",
                    message=f"shareds={total_shareds} exceeds Volcanic limit {VOLCANIC_MAX_SHARED_REGS}",
                    field="shareds",
                )
            )
        if base_shareds > total_shareds:
            diags.append(
                Diagnostic(
                    code="USC_SH_BASE_EXCEEDS_TOTAL",
                    severity="error",
                    message=f"base_shareds={base_shareds} exceeds declared shareds={total_shareds}",
                    field="base_shareds",
                )
            )

    allocated_ranges: List[Tuple[int, int, str]] = []
    if base_shareds > 0:
        allocated_ranges.append((0, base_shareds, "base_shareds"))

    # Optional const_pool checks (inline SH pool is compute-only on Volcanic; graphics uses LIMM).
    cp_count_raw = spec.get("const_pool_count")
    cp_imms = spec.get("const_pool_imms")
    if cp_imms is not None:
        if not isinstance(cp_imms, (list, tuple)):
            diags.append(
                Diagnostic(
                    code="USC_CONST_POOL_INVALID",
                    severity="error",
                    message="const_pool_imms must be a list/tuple of u32 ints",
                    field="const_pool_imms",
                )
            )
            cp_unique_non_sc = 0
        else:
            seen_non_sc: set[int] = set()
            for idx_imm, imm in enumerate(cp_imms):
                if not _is_nonneg_int(imm) or imm > U32_MASK:
                    diags.append(
                        Diagnostic(
                            code="USC_CONST_POOL_INVALID",
                            severity="error",
                            message=f"const_pool_imms[{idx_imm}]={imm!r} is not a u32 int",
                            field="const_pool_imms",
                        )
                    )
                    continue
                if imm not in _SC_IMM_VALUES:
                    seen_non_sc.add(int(imm))
            cp_unique_non_sc = len(seen_non_sc)
        cp_count = cp_unique_non_sc if cp_count_raw is None else int(cp_count_raw) if _is_nonneg_int(cp_count_raw) else -1
        if cp_count_raw is not None and cp_count != cp_unique_non_sc:
            diags.append(
                Diagnostic(
                    code="USC_CONST_POOL_COUNT_MISMATCH",
                    severity="error",
                    message=f"const_pool_count={cp_count_raw!r} != {cp_unique_non_sc} unique non-SC immediates",
                    field="const_pool_count",
                )
            )
    elif cp_count_raw is not None:
        if not _is_nonneg_int(cp_count_raw):
            diags.append(
                Diagnostic(
                    code="USC_CONST_POOL_INVALID",
                    severity="error",
                    message=f"const_pool_count={cp_count_raw!r} must be a non-negative int",
                    field="const_pool_count",
                )
            )
            cp_count = -1
        else:
            cp_count = int(cp_count_raw)
    else:
        cp_count = 0

    if cp_count > 0:
        if not is_compute:
            diags.append(
                Diagnostic(
                    code="USC_CONST_POOL_GRAPHICS_FORBIDDEN",
                    severity="error",
                    message=f"Stage {stage} must materialize inline constants via LIMM, not compute SH const_pool (count={cp_count})",
                    field="const_pool_count",
                )
            )
        if cp_count > VOLCANIC_MAX_CONST_POOL:
            diags.append(
                Diagnostic(
                    code="USC_CONST_POOL_OVERFLOW",
                    severity="error",
                    message=f"const_pool_count={cp_count} exceeds Volcanic max {VOLCANIC_MAX_CONST_POOL}",
                    field="const_pool_count",
                )
            )
        fold_count_raw = spec.get("folded_imm_count")
        if fold_count_raw is not None:
            if not _is_nonneg_int(fold_count_raw) or fold_count_raw > VOLCANIC_MAX_CONST_POOL - headroom:
                diags.append(
                    Diagnostic(
                        code="USC_CONST_POOL_HEADROOM_BREACH",
                        severity="error",
                        message=(
                            f"folded_imm_count={fold_count_raw!r} exceeds compute folding cap "
                            f"{VOLCANIC_MAX_CONST_POOL - headroom} (max={VOLCANIC_MAX_CONST_POOL}, headroom={headroom})"
                        ),
                        field="folded_imm_count",
                    )
                )
        elif bool(spec.get("enforce_fold_headroom", False)) and cp_count > VOLCANIC_MAX_CONST_POOL - headroom:
            diags.append(
                Diagnostic(
                    code="USC_CONST_POOL_HEADROOM_BREACH",
                    severity="error",
                    message=(
                        f"const_pool_count={cp_count} breaches reserve headroom "
                        f"(cap={VOLCANIC_MAX_CONST_POOL - headroom}, headroom={headroom})"
                    ),
                    field="const_pool_count",
                )
            )
        if bool(spec.get("enforce_fold_headroom", False)) and spec.get("pre_const_pool_shareds") is not None:
            pre_sh = spec["pre_const_pool_shareds"]
            if _is_nonneg_int(pre_sh) and pre_sh >= max_ubo_sh_end:
                diags.append(
                    Diagnostic(
                        code="USC_CONST_POOL_SH_HEADROOM_BREACH",
                        severity="error",
                        message=f"pre_const_pool_shareds={pre_sh} >= {max_ubo_sh_end} (512 - headroom={headroom})",
                        field="pre_const_pool_shareds",
                    )
                )
        cp_start_raw = spec.get("const_pool_sh_start")
        if cp_start_raw is not None:
            if not _is_nonneg_int(cp_start_raw):
                diags.append(
                    Diagnostic(
                        code="USC_CONST_POOL_INVALID",
                        severity="error",
                        message=f"const_pool_sh_start={cp_start_raw!r} must be a non-negative int",
                        field="const_pool_sh_start",
                    )
                )
            else:
                cp_start = int(cp_start_raw)
                if bool(spec.get("uses_workgroup_id", False)) and cp_start < 8:
                    diags.append(
                        Diagnostic(
                            code="USC_CONST_POOL_CLOBBERS_WGID",
                            severity="error",
                            message=f"const_pool_sh_start={cp_start} < 8 overlaps sh4..sh7 WorkGroupID spill layout",
                            field="const_pool_sh_start",
                        )
                    )
                if cp_start + cp_count > VOLCANIC_MAX_SHARED_REGS:
                    diags.append(
                        Diagnostic(
                            code="USC_SH_BUDGET_EXCEEDED",
                            severity="error",
                            message=f"const_pool SH range [{cp_start}, {cp_start + cp_count}) exceeds {VOLCANIC_MAX_SHARED_REGS}",
                            field="const_pool_sh_start",
                        )
                    )
                if cp_start + cp_count > total_shareds:
                    diags.append(
                        Diagnostic(
                            code="USC_SH_UNDECLARED_CONST_POOL",
                            severity="error",
                            message=f"const_pool SH end {cp_start + cp_count} exceeds declared shareds={total_shareds}",
                            field="const_pool_sh_start",
                        )
                    )
                allocated_ranges.append((cp_start, cp_start + cp_count, "const_pool"))
    checks["const_pool_count"] = max(0, cp_count)

    # Bounded UBO-to-SH span checks.
    spans_raw = spec.get("ubo_sh_spans", ())
    span_bursts = 0
    if not isinstance(spans_raw, (list, tuple)):
        diags.append(
            Diagnostic(
                code="USC_UBO_SH_SPAN_INVALID",
                severity="error",
                message="ubo_sh_spans must be a list/tuple",
                field="ubo_sh_spans",
            )
        )
        spans: Sequence[Any] = ()
    else:
        spans = spans_raw

    if len(spans) > VOLCANIC_MAX_UBO_SH_SPANS:
        diags.append(
            Diagnostic(
                code="USC_UBO_SH_TOO_MANY_SPANS",
                severity="error",
                message=f"{len(spans)} UBO-to-SH spans exceed limit {VOLCANIC_MAX_UBO_SH_SPANS}",
                field="ubo_sh_spans",
            )
        )

    for idx_s, sp in enumerate(spans):
        if not isinstance(sp, dict):
            diags.append(
                Diagnostic(
                    code="USC_UBO_SH_SPAN_INVALID",
                    severity="error",
                    message=f"ubo_sh_spans[{idx_s}] must be a dict",
                    field=f"ubo_sh_spans[{idx_s}]",
                )
            )
            continue
        sh_start = sp.get("sh_start")
        dw_count = sp.get("dword_count")
        ubo_dw_off = sp.get("ubo_dword_offset", 0)
        if not (_is_nonneg_int(sh_start) and _is_nonneg_int(dw_count) and _is_nonneg_int(ubo_dw_off)):
            diags.append(
                Diagnostic(
                    code="USC_UBO_SH_SPAN_INVALID",
                    severity="error",
                    message=f"ubo_sh_spans[{idx_s}] sh_start/dword_count/ubo_dword_offset must be non-negative ints",
                    field=f"ubo_sh_spans[{idx_s}]",
                )
            )
            continue
        sh_start_i, dw_count_i, ubo_dw_off_i = int(sh_start), int(dw_count), int(ubo_dw_off)
        if dw_count_i == 0 or dw_count_i > VOLCANIC_MAX_UBO_SH_BURST_DWORDS:
            diags.append(
                Diagnostic(
                    code="USC_UBO_SH_BURST_SIZE_INVALID",
                    severity="error",
                    message=f"ubo_sh_spans[{idx_s}] dword_count={dw_count_i} must be in 1..{VOLCANIC_MAX_UBO_SH_BURST_DWORDS}",
                    field=f"ubo_sh_spans[{idx_s}].dword_count",
                )
            )
        if "ubo_byte_offset" in sp:
            boff = sp["ubo_byte_offset"]
            if not _is_nonneg_int(boff) or (int(boff) & 3) != 0:
                diags.append(
                    Diagnostic(
                        code="USC_UBO_SH_UNALIGNED_OFFSET",
                        severity="error",
                        message=f"ubo_sh_spans[{idx_s}] ubo_byte_offset={boff!r} must be 4B-aligned",
                        field=f"ubo_sh_spans[{idx_s}].ubo_byte_offset",
                    )
                )
        if ubo_dw_off_i + dw_count_i > VOLCANIC_MAX_UBO_DWORDS:
            diags.append(
                Diagnostic(
                    code="USC_UBO_SH_OFFSET_OOB",
                    severity="error",
                    message=f"ubo_sh_spans[{idx_s}] end dword {ubo_dw_off_i + dw_count_i} exceeds {VOLCANIC_MAX_UBO_DWORDS}",
                    field=f"ubo_sh_spans[{idx_s}].ubo_dword_offset",
                )
            )
        sh_end_i = sh_start_i + dw_count_i
        if sh_end_i > max_ubo_sh_end:
            diags.append(
                Diagnostic(
                    code="USC_UBO_SH_EXCEEDS_HEADROOM",
                    severity="error",
                    message=f"ubo_sh_spans[{idx_s}] SH end {sh_end_i} exceeds {max_ubo_sh_end} (512 - headroom={headroom})",
                    field=f"ubo_sh_spans[{idx_s}].sh_start",
                )
            )
        if sh_end_i > total_shareds:
            diags.append(
                Diagnostic(
                    code="USC_SH_UNDECLARED_SPAN",
                    severity="error",
                    message=f"ubo_sh_spans[{idx_s}] SH end {sh_end_i} exceeds declared shareds={total_shareds}",
                    field=f"ubo_sh_spans[{idx_s}].sh_start",
                )
            )
        if "desc_sh" in sp and sp["desc_sh"] is not None:
            desc_sh = sp["desc_sh"]
            if not _is_nonneg_int(desc_sh) or (not is_compute and int(desc_sh) + 4 > base_shareds):
                diags.append(
                    Diagnostic(
                        code="USC_UBO_SH_DESC_OUTSIDE_BASE",
                        severity="error",
                        message=f"ubo_sh_spans[{idx_s}] desc_sh={desc_sh!r} (+4) exceeds graphics base_shareds={base_shareds}",
                        field=f"ubo_sh_spans[{idx_s}].desc_sh",
                    )
                )
        allocated_ranges.append((sh_start_i, sh_end_i, f"ubo_sh_spans[{idx_s}]"))

        # Bounded-load tail check: mirror pvr_volcanic_ubo_dma_dwords().
        needs_zero_tail = False
        if "ubo_size_bytes" in sp or "ubo_base_addr" in sp:
            base_addr = sp.get("ubo_base_addr", 1)
            ubo_size = sp.get("ubo_size_bytes")
            start_bytes = ubo_dw_off_i * 4
            if not _is_nonneg_int(base_addr) or int(base_addr) == 0 or (int(base_addr) & 3) != 0:
                valid_dw = 0
            elif not _is_nonneg_int(ubo_size) or int(ubo_size) <= start_bytes:
                valid_dw = 0
            else:
                valid_dw = min(dw_count_i, (int(ubo_size) - start_bytes) // 4)
            if valid_dw < dw_count_i:
                needs_zero_tail = True
                if not bool(sp.get("has_zero_tail", False)):
                    diags.append(
                        Diagnostic(
                            code="USC_UBO_BOUNDED_LOAD_MISSING_ZERO_TAIL",
                            severity="error",
                            message=(
                                f"ubo_sh_spans[{idx_s}] has valid_dwords={valid_dw} < dword_count={dw_count_i} "
                                "without has_zero_tail=True"
                            ),
                            field=f"ubo_sh_spans[{idx_s}].has_zero_tail",
                        )
                    )
        else:
            needs_zero_tail = bool(sp.get("has_zero_tail", is_compute))
        span_bursts += 2 if needs_zero_tail else 1

    # Detect overlapping SH allocations across base_shareds, spans, and const_pool.
    allocated_ranges.sort(key=lambda item: (item[0], item[1]))
    for prev, cur in zip(allocated_ranges, allocated_ranges[1:]):
        if cur[0] < prev[1]:
            diags.append(
                Diagnostic(
                    code="USC_SH_RANGE_OVERLAP",
                    severity="error",
                    message=f"SH range overlap: {prev[2]} [{prev[0]}, {prev[1]}) overlaps {cur[2]} [{cur[0]}, {cur[1]})",
                    field="shareds",
                )
            )

    # Worst-case DOUTD burst budget check (compute path reserves worst-case const_pool bursts + 1 slack).
    base_bursts = _div_round_up(max(base_shareds, 8 if is_compute else 0), 64)
    if "doutd_bursts" in spec and spec["doutd_bursts"] is not None:
        total_bursts_raw = spec["doutd_bursts"]
        if not _is_nonneg_int(total_bursts_raw):
            total_bursts = VOLCANIC_MAX_DOUTD_BURSTS + 1
            diags.append(
                Diagnostic(
                    code="USC_DOUTD_BURST_BUDGET_EXCEEDED",
                    severity="error",
                    message=f"doutd_bursts={total_bursts_raw!r} must be a non-negative int",
                    field="doutd_bursts",
                )
            )
        else:
            total_bursts = int(total_bursts_raw)
    elif is_compute:
        cp_bursts = _div_round_up(VOLCANIC_MAX_CONST_POOL, 64) if spec.get("reserve_worst_case_const_pool", True) else _div_round_up(max(0, cp_count), 64)
        slack = 1 if bool(spec.get("has_spill_or_gs_params", True)) else 0
        total_bursts = base_bursts + span_bursts + cp_bursts + slack
    else:
        total_bursts = base_bursts + span_bursts
    checks["doutd_bursts"] = total_bursts
    if total_bursts > VOLCANIC_MAX_DOUTD_BURSTS:
        diags.append(
            Diagnostic(
                code="USC_DOUTD_BURST_BUDGET_EXCEEDED",
                severity="error",
                message=f"DOUTD burst count {total_bursts} exceeds Volcanic limit {VOLCANIC_MAX_DOUTD_BURSTS}",
                field="doutd_bursts",
            )
        )

    # Optional decoded USC stream check: SH bounds + AF32.FSQRT dst_fmt.
    raw_words = words if words is not None else spec.get("words")
    if raw_words is not None:
        insts, dec_errs = decode_stream(raw_words)
        if dec_errs:
            for e in dec_errs:
                diags.append(Diagnostic(code="USC_DECODE_ERROR", severity="error", message=e, field="words"))
        else:
            max_sh_ref = 0
            for inst in insts:
                if inst.family == "AF32" and int(inst.fields["op"]) == Af32Op.FSQRT and int(inst.fields.get("dst_fmt", 0)) != 0:
                    diags.append(
                        Diagnostic(
                            code="USC_AF32_BAD_DST_FMT",
                            severity="error",
                            message=f"AF32.FSQRT requires dst_fmt=0 (F32), got {inst.fields.get('dst_fmt')} at @{inst.pc}",
                            offset=inst.pc * 4,
                            field="dst_fmt",
                        )
                    )
                for fv in inst.fields.values():
                    if isinstance(fv, Reg) and fv.bank == Bank.SH:
                        max_sh_ref = max(max_sh_ref, fv.index + 1)
            checks["max_sh_referenced"] = max_sh_ref
            if max_sh_ref > VOLCANIC_MAX_SHARED_REGS:
                diags.append(
                    Diagnostic(
                        code="USC_SH_BUDGET_EXCEEDED",
                        severity="error",
                        message=f"Instruction stream references sh{max_sh_ref - 1} >= {VOLCANIC_MAX_SHARED_REGS}",
                        field="words",
                    )
                )
            elif total_shareds > 0 and max_sh_ref > total_shareds:
                diags.append(
                    Diagnostic(
                        code="USC_SH_UNDECLARED_REF",
                        severity="error",
                        message=f"Instruction stream references sh{max_sh_ref - 1} beyond declared shareds={total_shareds}",
                        field="words",
                    )
                )

    ok = not any(d.severity == "error" for d in diags)
    checks["sh_const_pool_ok"] = ok
    return {"ok": ok, "diagnostics": diags, "checks": checks}
