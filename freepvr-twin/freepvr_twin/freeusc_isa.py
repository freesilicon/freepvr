# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""
Clean-room PowerVR Volcanic USC Shader ISA Framing, Decoder & Encoder.

Authoritative hardware specification:
  - VOLCANIC-USC-ISA-MAP.md  (17-family W0[6:0] prefix tree, bit-31 EOI framing,
    trailing default-word elision, 16 canonical banks, SR 0..60, SC 0..127,
    ISA_CTRL + 32-bit IMM permutation, ISA_COND)
  - VOLCANIC-USC-OPCODES.md  (FOP, AF32, INT, DOT8, MOV, BIT 0x38 & 0x06,
    DMA LD/ST/ATOM32/ATOM64/IDF/MEMBARRIER, EMI, ITR, PSB_WR, PSB_RD, SMP, TAP)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Sequence, Tuple

EOI_BIT = 0x80000000
PAYLOAD_MASK = 0x7FFFFFFF


class Bank(IntEnum):
    NONE = 0
    INTERNAL = 1      # i0..i7
    SLOT = 2          # sl0..sl15 (128-wide cross-lane uniform)
    POUT = 3          # pout0..pout31
    TEMP = 4          # r0..r255
    VI = 5            # vi0..vi127
    CF = 6            # cf0..cf131
    SH = 7            # sh0..sh511
    SC = 8            # sc0..sc127
    CS = 9            # cs0..cs1023 (common store / local memory)
    SR = 10           # sr0..sr60 (61 = UNDEF)
    EMC = 11          # execution mask counter
    IMM = 12          # inline immediate
    BIT_PRED_DST = 13 # p0 predicate destination
    DMA_GLOBAL = 14   # zero/unbased DMA sentinel
    INDEXED = 15


BANK_PREFIX = {
    Bank.NONE: "NONE",
    Bank.INTERNAL: "i",
    Bank.SLOT: "sl",
    Bank.POUT: "pout",
    Bank.TEMP: "r",
    Bank.VI: "vi",
    Bank.CF: "cf",
    Bank.SH: "sh",
    Bank.SC: "sc",
    Bank.CS: "cs",
    Bank.SR: "sr",
    Bank.EMC: "emc",
    Bank.IMM: "#",
    Bank.BIT_PRED_DST: "p0",
    Bank.DMA_GLOBAL: "global",
    Bank.INDEXED: "idx",
}


@dataclass(frozen=True)
class Reg:
    bank: Bank
    index: int = 0

    def __str__(self) -> str:
        if self.bank in (Bank.NONE, Bank.EMC, Bank.BIT_PRED_DST, Bank.DMA_GLOBAL):
            return BANK_PREFIX[self.bank]
        return f"{BANK_PREFIX[self.bank]}{self.index}"


REG_NONE = Reg(Bank.NONE, 0)
REG_SC0 = Reg(Bank.SC, 0)
REG_P0 = Reg(Bank.BIT_PRED_DST, 0)


class CC(IntEnum):
    ALWAYS = 0
    EXEC_MASK = 1
    NOT_P0 = 2
    P0 = 3


class CtrlOp(IntEnum):
    BR = 0
    BA = 1
    BRLT = 2
    LAPC = 3
    SAVL = 4
    BREAKPOINT = 5
    LIMM = 6
    OLCHK = 7
    WOP = 8
    OP8 = 8
    MUTEX = 9
    NOP = 10
    PHAS = 11
    END = 12
    WGBARRIER = 13  # rejected on CXTP-48-1536: use encode_ap(..., barrier=True)


class BranchCond(IntEnum):
    """CTRL.BR / CTRL.BA `BCC` branch-taken conditions."""

    ALWAYS = 0
    ANY_EXEC = 1
    NONE_EXEC = 2
    ALL_EXEC = 3  # inferred from the encoding pattern; never seen emitted
    P0_ANY_TRUE = 4
    P0_ALL_FALSE = 5
    P0_ALL_TRUE = 6


class ApOp(IntEnum):
    """AP (0x28/0x68) 32-bit local-memory atomics; 13/14 are legal but unnamed."""

    ADD = 0
    SUB = 1
    XCHG = 2
    INC = 3
    DEC = 4
    CMPXCHG = 5
    UMIN = 6
    IMIN = 7
    UMAX = 8
    IMAX = 9
    AND = 10
    OR = 11
    XOR = 12


class CondOp(IntEnum):
    CNDST = 0
    CNDEF = 1
    CNDSM = 2
    CNDLT = 3
    CNDEND = 4
    CNDLTB = 5


class FopOp(IntEnum):
    FMAD = 0
    FMUL = 1
    FADD = 2
    FDSX_FINE = 3
    FDSY_FINE = 4
    SWAPX = 5  # value from the horizontal quad neighbour
    SWAPY = 6  # value from the vertical quad neighbour
    FMOVC_PRED = 7
    FMOV = 8
    FCOMP = 9
    FMOVC = 10
    FFRC = 11


class FopTest(IntEnum):
    """Canonical selectors, before the FOP_TST_SWAP wire permutation.

    Codes 2/3 are the unordered `<` / `>=` compares; FMOVC with cmp_mode=1
    uses the same two codes to select the minimum / maximum operand.
    """

    NEQ = 0
    EQ = 1
    FMIN = 2
    LT_UNORD = 2
    FMAX = 3
    GTE_UNORD = 3
    GT = 4
    GTE = 5
    LTE = 6
    LT = 7


FOP_COMPARE_NAMES = {FopTest.LT_UNORD: "LT_UNORD", FopTest.GTE_UNORD: "GTE_UNORD"}


class FopFmt(IntEnum):
    F16_LO = 0
    F16_HI = 1
    F32 = 2
    F16X2 = 3


class Af32Op(IntEnum):
    FRCP = 0
    FRSQ = 1
    FSQRT = 2
    FLOG = 3
    FLOG_HP = 4
    FEXP = 5
    FGCMP = 6  # gamma compress
    FGEXP = 7  # gamma expand
    FSIN = 8
    FSIN_HP = 9
    FCOS = 10
    FCOS_HP = 11
    FATAN = 12


class IntOp(IntEnum):
    IMOV = 0
    IADD = 1
    IMUL = 2
    IMAD_OR_LT = 3
    EQ_OR_MAX = 4
    IMAD_ALT_OR_NEQ = 5
    GTE = 6
    IMAD64_OR_GT_OR_MIN = 7
    LTE = 8
    OP9 = 9
    OP10 = 10
    MOV_OR_TIMER = 11


class IntAluMode(IntEnum):
    ALU = 0
    CMP = 1
    MINMAX = 2
    SPECIAL = 3


class IntFmt(IntEnum):
    U8 = 0
    S8 = 1
    U16 = 2
    S16 = 3
    U32 = 4
    S32 = 5
    U64 = 6
    S64 = 7


class IntResFmt(IntEnum):
    BITS8 = 0
    BITS16 = 1
    BITS32 = 2
    BITS64 = 3
    F16_TO_U8 = 4
    UNORM8_TO_F16 = 5


class DmaOp(IntEnum):
    MEMBARRIER0 = 0
    MEMBARRIER1 = 1
    MEMBARRIER2 = 2
    MEMBARRIER3 = 3
    ST = 4
    LD = 5
    ATOM32 = 6
    ATOM64 = 7
    IDF = 8
    OP9 = 9
    OP10 = 10


class AtomOp(IntEnum):
    ADD = 0
    SUB = 1
    XCHG = 2
    CMPXCHG = 3
    UMIN = 4
    IMIN = 5
    UMAX = 6
    IMAX = 7
    AND = 8
    OR = 9
    XOR = 10


class EmiOp(IntEnum):
    ISP_FEEDBACK_OP0 = 0
    ISP_FEEDBACK_OP1 = 1
    ISP_FEEDBACK_CFB = 2
    ISP_FEEDBACK_OP3 = 3
    ISP_FEEDBACK_ATST = 4
    ISP_FEEDBACK_OP5 = 5
    ISP_FEEDBACK_DEPTH = 6
    ISP_FEEDBACK_OP7 = 7
    ISP_FEEDBACK_OP8 = 8
    ISP_FEEDBACK_OP9 = 9
    ISP_FEEDBACK_OP10 = 10
    ISP_FEEDBACK_OP11 = 11
    ISP_READ_DEPTH = 12
    ISP_READ_STENCIL = 13
    UVSW_WRITE = 14
    UVSW_EMIT = 15
    UVSW_ENDTASK = 16
    UVSW_EMIT_ENDTASK = 17
    UVSW_CUT = 18
    UVSW_EMIT_CUT = 19
    UVSW_WRITE_EMIT_ENDTASK = 20


class TapDim(IntEnum):
    DIM_2D = 2
    DIM_2DA_OR_3D = 3
    DIM_1D = 6
    DIM_1DA = 7


# Volcanic 3D Special Registers (SR) and PSB/SMP constants
SR_PIX_X = 33
SR_PIX_Y = 35
SR_RENDER_TGT_ID = 37
SR_VALID_MASK = 48
SR_INPUT_COV_MASK = 49
SR_OUTPUT_COV_MASK = 50

SMP_SB_COEFFS = 1
SMP_SB_NONE = 3
SMP_SB_RAWDATA = 4
SMP_VALID_SB_MODES = (SMP_SB_COEFFS, SMP_SB_NONE, SMP_SB_RAWDATA)

PSB_WR_MODE_BLENDED = 0
PSB_WR_MODE_DIRECT = 1
PSB_WR_MODE_EMITPIX_INTERMEDIATE = 2
PSB_WR_MODE_EMITPIX_FINAL = 3


# Complete 128-entry Volcanic Special Constant (SC) hardware table (bank 8)
SC_TABLE: Tuple[int, ...] = (
    0x00000000, 0x3F800000, 0x40003C00, 0x42003800,
    0x34000000, 0x1C000400, 0xBC004000, 0x49004400,
    0x4C005BF8, 0x3E004600, 0xBC004500, 0x48004D00,
    0x3C000000, 0x5C002C00, 0x80000000, 0x38003C00,
    0xC4804900, 0x30000001, 0x42485800, 0x3B461C04,
    0x10002E66, 0x3A003266, 0xB8004700, 0x389E0100,
    0x54000102, 0x28005640, 0x344A3C00, 0x8000C248,
    0x33F83C00, 0xC0002000, 0x211F3555, 0x410021B0,
    0x02041001, 0x00000001, 0x000000FF, 0x00001000,
    0xFFFFFFFF, 0x3F13CD3A, 0x38D1B717, 0x00000010,
    0x40000000, 0xFD400803, 0x3F000000, 0x3F3504F3,
    0x3ED105EC, 0x00000002, 0x00000008, 0x3DCCCCCD,
    0x00000018, 0x3E4CCCCD, 0x00000003, 0x3A83126F,
    0x0000FFFF, 0x3B808081, 0x3F5105EC, 0x20803C0C,
    0x3E99999A, 0x3C008081, 0xBF800000, 0x00000007,
    0x3D4CCCCD, 0x00000004, 0x3C23D70A, 0x3EAAAAAB,
    0x3D6147AE, 0x3ED55555, 0x414EB852, 0x3F870A3D,
    0x3B4D2E1C, 0x41700000, 0x3E800000, 0x41800000,
    0x42A00000, 0x501890A0, 0x3F333333, 0x48804480,
    0x3F19999A, 0x000000C8, 0x0000001F, 0x00000006,
    0x00000005, 0x3FB8AA3B, 0x3FB33333, 0x40400000,
    0x3EA8F5C3, 0x3ECCCCCD, 0x4019999A, 0x3E19999A,
    0x3F72A76F, 0x3D9E8391, 0x3D55891A, 0x3D25AEE6,
    0x3CBC2D0D, 0x3C37457C, 0x3BEE0683, 0x3B85DA0A,
    0x3B46FCA9, 0x3B2DD769, 0x3AFFFFFF, 0x7FFFFFFF,
    0x0730601C, 0x4B80E000, 0x00000F60, 0x400CCCCD,
    0x40A00000, 0x3FC90FDB, 0xFE281470, 0x41000000,
    0x40C90FDB, 0x3AA94F9A, 0x477FFF00, 0x0000000F,
    0x3CCCCCCD, 0x3F4CCCCD, 0x49800006, 0x00010000,
    0x40490FDB, 0x358637BD, 0x6424067C, 0x3CBD9B6C,
    0x3C9CF09C, 0x3C460B7D, 0x3C163B8B, 0x3BD3097D,
    0x3BCFDF10, 0x3B9DAFBE, 0x3B357A76, 0x3B09AA38,
)
SC_LOOKUP: Dict[int, int] = {v: i for i, v in enumerate(SC_TABLE)}

# 17-family max words & 31-bit trailing defaults (VOLCANIC-USC-ISA-MAP.md Sec 1.2)
FAMILY_SPEC: Dict[str, Tuple[int, Tuple[int, int, int, int]]] = {
    "FOP":       (3, (0, 0x00400808, 0x00000400, 0)),
    "DOT8":      (3, (0, 0x04048010, 0x00000000, 0)),
    "INT":       (4, (0, 0x01902008, 0x040C0A98, 0)),
    "BIT_LUT32": (4, (0, 0x78040A61, 0x4060080F, 0x01840301)),
    "BIT_LUT16": (4, (0, 0x25B60800, 0x1A008240, 0x00000200)),
    "MOV":       (4, (0, 0x00000800, 0x00400030, 0)),
    "ITR":       (3, (0, 0x21000080, 0x00002000, 0)),
    "DMA":       (4, (0, 0, 0, 0)),
    "EMI":       (2, (0, 0x0000304A, 0, 0)),
    "RSTORE":    (2, (0, 0, 0, 0)),
    "PSB_WR":    (3, (0, 0x00010030, 0x00001008, 0)),
    "PSB_RD":    (2, (0, 0, 0, 0)),
    "RLOAD":     (2, (0, 0, 0, 0)),
    "SMP":       (4, (0, 0x42400008, 0x000C0100, 0)),
    "AF32":      (2, (0, 0x00000200, 0, 0)),
    "CTRL_BP":   (4, (0, 0, 0, 0)),
    "CTRL":      (4, (0, 0, 0, 0)),
    "COND":      (4, (0, 0x00000020, 0, 0)),
    "TAP":       (2, (0, 0x00040024, 0, 0)),
    "AP":        (2, (0, 0x00000084, 0, 0)),
}


def classify_w0(w0: int) -> str:
    """Classify Volcanic USC family from W0[6:0] (exact 17-family prefix tree)."""
    p7 = w0 & 0x7F
    if p7 & 1:
        return "FOP"
    if (p7 & 0x0F) == 0x00:
        return "INT"
    if (p7 & 0x0F) == 0x06:
        return "BIT_LUT32"
    if p7 == 0x3A:
        return "EMI"
    if p7 == 0x3E:
        return "SMP"
    if p7 == 0x3C:
        return "TAP"
    p6 = p7 & 0x3F
    return {
        0x18: "DOT8",
        0x38: "BIT_LUT16",
        0x0A: "MOV",
        0x0C: "ITR",
        0x0E: "DMA",
        0x02: "RSTORE",
        0x2A: "PSB_WR",
        0x2C: "PSB_RD",
        0x12: "RLOAD",
        0x1A: "AF32",
        0x08: "CTRL_BP",
        0x1C: "CTRL",
        0x1E: "COND",
        0x28: "AP",
    }.get(p6, "INVALID")


# ---------------------------------------------------------------------------
# Bit scatter/gather and unified slot bank-offset codecs
# ---------------------------------------------------------------------------

def _vget(w: Sequence[int], bmap: Sequence[Tuple[int, int]]) -> int:
    val = 0
    for i, (wi, b) in enumerate(bmap):
        val |= ((w[wi] >> b) & 1) << i
    return val


def _vput(w: List[int], bmap: Sequence[Tuple[int, int]], val: int) -> None:
    for i, (wi, b) in enumerate(bmap):
        if (val >> i) & 1:
            w[wi] |= (1 << b)
        else:
            w[wi] &= ~(1 << b)


def _bit_set(w: List[int], wi: int, b: int, flag: bool) -> None:
    if flag:
        w[wi] |= (1 << b)
    else:
        w[wi] &= ~(1 << b)


def _pack_elide(fam: str, w: Sequence[int], min_words: int = 1) -> List[int]:
    max_w, defs = FAMILY_SPEC[fam]
    floor_w = max(1, min(min_words, max_w))
    length = max_w
    while length > floor_w and (w[length - 1] & PAYLOAD_MASK) == defs[length - 1]:
        length -= 1
    out = [w[i] & PAYLOAD_MASK for i in range(length)]
    out[-1] |= EOI_BIT
    return out


SlotRanges = Tuple[Tuple[Bank, int, int], ...]


def _slot_decode(ranges: SlotRanges, packed: int) -> Optional[Reg]:
    for bank, base, max_idx in ranges:
        if base <= packed <= base + max_idx:
            return Reg(bank, packed - base)
    return None


def _slot_encode(ranges: SlotRanges, reg: Reg) -> int:
    for bank, base, max_idx in ranges:
        if bank == reg.bank and 0 <= reg.index <= max_idx:
            return base + reg.index
    raise ValueError(f"Register {reg} not legal in target operand slot")


CC_SWAPPED_DEC = (CC.ALWAYS, CC.NOT_P0, CC.EXEC_MASK, CC.P0)
CC_SWAPPED_ENC = (0, 2, 1, 3)
SF_STD_DEC = (2, 1, 0, 3)  # raw -> canonical (2=NONE, 0=SF0, 1=SF1)
SF_STD_ENC = (2, 1, 0, 3)
SF_FOP_DEC = (2, 0, 1, 3)
SF_FOP_ENC = (1, 2, 0, 3)

# Slot range tables
FOP_DST0_RANGES: SlotRanges = (
    (Bank.TEMP, 0x000, 255),
    (Bank.VI, 0x100, 127),
    (Bank.SLOT, 0x180, 15),
    (Bank.NONE, 0x1A0, 0),
    (Bank.INTERNAL, 0x1C0, 7),
)
FOP_SRC_RANGES: SlotRanges = (
    (Bank.SH, 0x000, 511),
    (Bank.VI, 0x200, 127),
    (Bank.SLOT, 0x300, 15),
    (Bank.TEMP, 0x400, 255),
    (Bank.INTERNAL, 0x500, 7),
    (Bank.SC, 0x600, 127),
)
AF32_RANGES: SlotRanges = (
    (Bank.TEMP, 0x000, 255),
    (Bank.VI, 0x100, 127),
    (Bank.SLOT, 0x180, 15),
)
INT_DST0_RANGES: SlotRanges = (
    (Bank.SH, 0x000, 511),
    (Bank.TEMP, 0x200, 255),
    (Bank.VI, 0x300, 127),
    (Bank.SLOT, 0x380, 15),
    (Bank.NONE, 0x3A0, 0),
    (Bank.INTERNAL, 0x3C0, 7),
)
INT_DST1_RANGES: SlotRanges = (
    (Bank.SLOT, 0x00, 15),
    (Bank.INTERNAL, 0x10, 7),
    (Bank.BIT_PRED_DST, 0x18, 0),
    (Bank.NONE, 0x1C, 0),
)
INT_SRC01_RANGES: SlotRanges = (
    (Bank.SH, 0x000, 511),
    (Bank.VI, 0x200, 127),
    (Bank.SR, 0x300, 63),
    (Bank.TEMP, 0x400, 255),
    (Bank.SLOT, 0x500, 15),
    (Bank.SC, 0x600, 127),
    (Bank.INTERNAL, 0x700, 7),
)
INT_SRC2_RANGES: SlotRanges = (
    (Bank.TEMP, 0x000, 127),
    (Bank.VI, 0x080, 127),
    (Bank.SC, 0x100, 127),
    (Bank.SR, 0x180, 63),
    (Bank.SLOT, 0x1C0, 15),
    (Bank.INTERNAL, 0x1E0, 7),
)
INT_SRC3_RANGES: SlotRanges = (
    (Bank.SLOT, 0x00, 15),
    (Bank.INTERNAL, 0x10, 7),
    (Bank.SC, 0x18, 0),
)
BIT_SRC2_RANGES: SlotRanges = (
    (Bank.TEMP, 0x000, 255),
    (Bank.SC, 0x100, 127),
    (Bank.SLOT, 0x180, 15),
    (Bank.VI, 0x200, 127),
    (Bank.INTERNAL, 0x280, 7),
    (Bank.SR, 0x300, 63),
)
MOV_SRC_RANGES: SlotRanges = (
    (Bank.CS, 0x000, 1023),
    (Bank.TEMP, 0x400, 255),
    (Bank.VI, 0x600, 127),
    (Bank.SH, 0x800, 511),
    (Bank.EMC, 0xA00, 0),
    (Bank.CF, 0xC00, 131),
)
MOV_DST_RANGES: SlotRanges = (
    (Bank.CS, 0x000, 1023),
    (Bank.TEMP, 0x400, 255),
    (Bank.VI, 0x500, 127),
    (Bank.EMC, 0x580, 0),
    (Bank.CF, 0x600, 131),
    (Bank.SLOT, 0x700, 15),
    (Bank.NONE, 0x780, 0),
)
MOV_IDXADDR_RANGES: SlotRanges = (
    (Bank.IMM, 0x0000, 28671),
    (Bank.TEMP, 0x7000, 255),
    (Bank.NONE, 0x7800, 0),
)
MOV_IDXMOD_RANGES: SlotRanges = (
    (Bank.IMM, 0x000, 1023),
    (Bank.SH, 0x400, 511),
    (Bank.TEMP, 0x600, 255),
    (Bank.VI, 0x700, 127),
    (Bank.SLOT, 0x780, 15),
)
MOV_CONVFMT_RANGES: SlotRanges = (
    (Bank.SH, 0x000, 511),
    (Bank.IMM, 0x200, 255),
    (Bank.SLOT, 0x300, 15),
)
MOV_BSTLEN_RANGES: SlotRanges = (
    (Bank.SH, 0x000, 511),
    (Bank.IMM, 0x200, 63),
    (Bank.SLOT, 0x300, 15),
)
DMA_DATA_RANGES: SlotRanges = (
    (Bank.CS, 0x000, 1023),
    (Bank.SH, 0x400, 511),
    (Bank.TEMP, 0x600, 255),
    (Bank.VI, 0x700, 127),
    (Bank.NONE, 0x780, 0),
)
DMA_IDX_RANGES: SlotRanges = (
    (Bank.SLOT, 0x00, 15),
    (Bank.NONE, 0x10, 0),
)
DMA_ADDRBASE_RANGES: SlotRanges = (
    (Bank.SH, 0x000, 511),
    (Bank.TEMP, 0x200, 255),
    (Bank.VI, 0x300, 127),
    (Bank.SLOT, 0x380, 15),
    (Bank.NONE, 0x3A0, 0),
    (Bank.DMA_GLOBAL, 0x3C0, 0),
)
DMA_ADDROFF_RANGES: SlotRanges = (
    (Bank.TEMP, 0x000, 255),
    (Bank.VI, 0x100, 127),
    (Bank.NONE, 0x180, 0),
)
DMA_DST_RANGES: SlotRanges = (
    (Bank.CS, 0x000, 1023),
    (Bank.SH, 0x400, 511),
    (Bank.TEMP, 0x600, 255),
    (Bank.VI, 0x700, 127),
    (Bank.POUT, 0x780, 0),
    (Bank.NONE, 0x7C0, 0),
)
DMA_STRIDE_RANGES: SlotRanges = (
    (Bank.IMM, 0x000, 2047),
    (Bank.SH, 0x800, 511),
    (Bank.VI, 0xA00, 127),
    (Bank.NONE, 0xB00, 0),
    (Bank.TEMP, 0xC00, 255),
    (Bank.SLOT, 0xE00, 15),
)
DMA_AUX_RANGES: SlotRanges = (
    (Bank.SH, 0x000, 511),
    (Bank.SLOT, 0x200, 15),
    (Bank.NONE, 0x300, 0),
)

# Exact bitmaps per family
CTRL_IMM_MAP = (
    (0, 16), (0, 14), (0, 13), (0, 15), (0, 17), (0, 18), (0, 28), (1, 7),
    (1, 9), (1, 12), (1, 11), (1, 8), (1, 6), (1, 5), (1, 4), (1, 3),
    (0, 30), (0, 29), (0, 26), (0, 19), (0, 21), (0, 24), (0, 23), (0, 22),
    (0, 20), (0, 27), (0, 25), (1, 0), (1, 2), (1, 1), (1, 17), (1, 19),
)

FOP_DST0_BITS = ((0, 4), (0, 16), (0, 24), (1, 1), (1, 10), (1, 13), (0, 18), (0, 8), (0, 5))
FOP_SRC0_BITS = ((0, 6), (0, 12), (0, 20), (0, 19), (0, 29), (0, 28), (1, 14), (2, 0), (0, 30), (0, 11), (0, 15))
FOP_SRC1_BITS = ((0, 22), (1, 0), (1, 6), (1, 8), (1, 18), (1, 26), (2, 7), (2, 18), (1, 2), (0, 1), (1, 11))
FOP_SRC2_BITS = ((0, 14), (0, 21), (0, 25), (0, 27), (1, 5), (1, 7), (1, 19), (2, 2), (1, 4), (0, 2), (1, 3))
FOP_OP_BITS = ((0, 7), (0, 13), (0, 17), (1, 30))
FOP_CC_BITS = ((1, 27), (2, 10))
FOP_SF_BITS = ((0, 23), (1, 9))
FOP_FSET_BITS = ((2, 1), (2, 4), (2, 5))
FOP_FWAIT_BITS = ((1, 23), (1, 24))
FOP_TST_BITS = ((1, 12), (1, 16), (1, 17))
FOP_CMP_BITS = ((1, 21), (1, 29))
FOP_D0FMT_BITS = ((0, 3), (2, 8))
FOP_D1FMT_BITS = ((2, 9), (2, 12))
FOP_S0FMT_BITS = ((0, 9), (2, 17))
FOP_S1FMT_BITS = ((0, 10), (2, 16))
FOP_S2FMT_BITS = ((0, 26), (2, 15))
FOP_OP_TO_RAW = (0x0, 0x1, 0x2, 0x3, 0x8, 0x9, 0xA, 0xB, 0x4, 0x5, 0x6, 0x7)
FOP_RAW_TO_OP = (0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7)
FOP_FMT_SWAP = (0, 2, 1, 3)
FOP_TST_SWAP = (0, 2, 1, 3, 4, 6, 5, 7)

AF32_DST_BITS = ((0, 7), (0, 8), (0, 16), (0, 20), (0, 30), (1, 2), (1, 6), (0, 26), (0, 23))
AF32_SRC_BITS = ((0, 9), (0, 13), (0, 19), (0, 22), (1, 1), (1, 4), (1, 7), (0, 29), (0, 27))
AF32_OP_BITS = ((0, 11), (0, 17), (0, 25), (1, 0))
AF32_CC_BITS = ((1, 5), (1, 9))
AF32_SF_BITS = ((0, 14), (1, 11))
AF32_FSET_BITS = ((0, 21), (0, 24), (0, 28))
AF32_FWAIT_BITS = ((0, 10), (0, 15))
AF32_DFMT_BITS = ((0, 18), (1, 12))
AF32_OP_TO_RAW = (0x0, 0x2, 0x4, 0x6, 0x8, 0xA, 0xC, 0xE, 0x1, 0x3, 0x5, 0x7, 0x9)
AF32_RAW_TO_OP = {raw: i for i, raw in enumerate(AF32_OP_TO_RAW)}

INT_DST0_BITS = ((0, 19), (1, 9), (1, 21), (1, 27), (2, 6), (1, 14), (1, 11), (0, 9), (0, 4), (2, 3))
INT_DST1_BITS = ((2, 28), (3, 0), (1, 24), (2, 4), (2, 11))
INT_SRC0_BITS = ((0, 6), (0, 16), (0, 17), (1, 4), (1, 16), (0, 27), (2, 14), (2, 24), (0, 24), (0, 7), (0, 28))
INT_SRC1_BITS = ((0, 15), (1, 6), (1, 5), (1, 8), (1, 15), (1, 22), (2, 2), (2, 12), (0, 30), (0, 5), (0, 20))
INT_SRC2_BITS = ((1, 10), (1, 29), (1, 25), (2, 10), (2, 5), (0, 22), (1, 19), (1, 2), (1, 23))
INT_SRC3_BITS = ((2, 25), (3, 5), (3, 25), (2, 7), (2, 19))
INT_CC_BITS = ((2, 1), (2, 26))
INT_SF_BITS = ((0, 18), (1, 13))
INT_FSET_BITS = ((2, 22), (2, 23), (2, 30))
INT_FWAIT_BITS = ((0, 29), (1, 7))
INT_OP_BITS = ((0, 8), (0, 25), (1, 26), (1, 30))
INT_MOVC_BITS = ((3, 3), (3, 17), (3, 18))
INT_ALUMODE_BITS = ((0, 12), (0, 21))
INT_RESFMT_BITS = ((0, 13), (1, 3), (3, 21))
INT_SUBMODE_BITS = ((3, 11), (3, 16))
INT_S0FMT_BITS = ((0, 10), (2, 8), (2, 9))
INT_S1FMT_BITS = ((0, 14), (0, 23), (2, 13))
INT_S2FMT_BITS = ((1, 0), (2, 0), (2, 27))
INT_S3FMT_BITS = ((2, 16), (2, 17), (3, 8))
INT_S0ELEM_BITS = ((3, 1), (3, 7))
INT_S1ELEM_BITS = ((3, 6), (3, 10))
INT_S2ELEM_BITS = ((3, 12), (3, 15))
INT_S12FMT_ENC = (0, 2, 4, 6, 1, 3, 5, 7)
INT_S12FMT_DEC = (0, 4, 1, 5, 2, 6, 3, 7)
INT_S3FMT_ENC = (0, 1, 4, 5, 2, 3)
INT_S3FMT_DEC = (0, 1, 4, 5, 2, 3)
INT_MOVC_ENC = (0x0, 0x4, 0x1, 0x5, 0x2)
INT_MOVC_DEC = {v: i for i, v in enumerate(INT_MOVC_ENC)}

BIT06_DST0_BITS = ((1, 4), (1, 10), (1, 8), (1, 16), (1, 17), (0, 7), (0, 6), (1, 5), (1, 6), (1, 18))
BIT06_SRC0_BITS = ((1, 2), (2, 23), (2, 24), (2, 25), (2, 26), (1, 3), (2, 27), (2, 28), (2, 29), (2, 30), (3, 0))
BIT06_SRC1_BITS = ((0, 4), (3, 1), (3, 2), (3, 3), (3, 4), (0, 5), (3, 5), (3, 6), (3, 7), (3, 8), (3, 9))
BIT06_SRC2_BITS = tuple((3, 10 + i) for i in range(10))
BIT06_SRC3_BITS = tuple((3, 20 + i) for i in range(5))
BIT06_LUT_BITS = (
    (1, 19), (1, 20), (0, 9), (0, 10), (1, 21), (1, 22), (0, 11), (0, 12),
    (1, 23), (1, 24), (0, 13), (0, 14), (1, 25), (1, 26), (0, 15), (0, 16),
    (0, 17), (1, 27), (0, 18), (1, 28), (0, 19), (1, 29), (0, 20), (1, 30),
    (0, 21), (2, 0), (0, 22), (2, 1), (0, 23), (2, 2), (0, 24), (2, 3),
)
BIT06_CC_BITS = ((1, 11), (1, 12))
BIT06_SF_BITS = ((0, 30), (1, 9))
BIT06_FSET_BITS = ((1, 7), (3, 26), (3, 27))
BIT06_FWAIT_BITS = ((1, 0), (1, 1))
BIT06_SFT1_BITS = ((2, 4), (2, 5), (2, 6), (2, 7))
BIT06_MASKM_BITS = ((0, 25), (2, 8), (2, 9), (2, 10))
BIT06_SFT2_BITS = ((2, 16), (2, 17), (2, 18), (2, 19))
BIT06_TST0_BITS = ((0, 26), (0, 27), (2, 20))
BIT06_SRCSEL_BITS = ((2, 21), (2, 22))
BIT06_CNTOP_BITS = ((1, 14), (1, 15))
BIT06_SHC_BITS = ((2, 12), (2, 13), (2, 14))

BIT38_DST0_BITS = ((0, 8), (0, 14), (0, 19), (1, 1), (1, 9), (1, 10), (1, 8), (0, 20), (0, 16), (0, 6))
BIT38_DST1_BITS = ((3, 5), (3, 12), (2, 27), (2, 28), (3, 9))
BIT38_SRC0_BITS = ((0, 13), (0, 17), (1, 2), (0, 29), (1, 3), (1, 7), (1, 16), (3, 2), (0, 7), (0, 9), (1, 20))
BIT38_SRC1_BITS = ((0, 25), (1, 4), (1, 12), (1, 15), (2, 1), (2, 10), (3, 7), (3, 13), (1, 5), (0, 15), (1, 21))
BIT38_SRC2_BITS = ((1, 22), (1, 19), (1, 25), (2, 20), (2, 16), (2, 8), (3, 10), (2, 0), (1, 17), (2, 12))
BIT38_SRC3_BITS = ((2, 19), (3, 1), (3, 21), (1, 29), (2, 15))
BIT38_CC_BITS = ((1, 14), (2, 6))
BIT38_SF_BITS = ((0, 10), (0, 23))
BIT38_FSET_BITS = ((2, 7), (2, 11), (2, 13))
BIT38_FWAIT_BITS = ((0, 11), (0, 18))
BIT38_SHC_BITS = ((1, 13), (2, 21), (3, 0))
BIT38_SHC_SWAP = (0, 2, 1, 3, 4, 6, 5, 7)

MOV_SRC_BITS = ((0, 18), (0, 22), (0, 21), (0, 25), (1, 7), (1, 18), (1, 26), (1, 28), (2, 0), (1, 19), (0, 7), (0, 13))
MOV_DST_BITS = ((0, 9), (0, 10), (0, 23), (0, 24), (1, 15), (1, 24), (1, 27), (1, 29), (0, 14), (1, 5), (0, 30))
MOV_IDXADDR_BITS = ((0, 27), (0, 26), (0, 28), (1, 0), (1, 2), (1, 6), (1, 8), (1, 14), (1, 23), (1, 1), (1, 30), (0, 6), (0, 15), (0, 16), (0, 17))
# Verified against shipping DXT-48-1536 rgx.sh MOV vectors:
# 11b w2[23]..w2[12] is idx_mod (0 in shipping MOVs); 10b w1[22]..w2[5] is conv_fmt (0x255=U32 unpack, 0x232=U32 pack, 0x200=F32 identity)
MOV_IDXMOD_BITS = ((2, 23), (2, 10), (2, 24), (2, 25), (2, 26), (2, 27), (2, 11), (2, 28), (2, 29), (2, 30), (2, 12))
MOV_CONVFMT_BITS = ((1, 22), (1, 4), (1, 17), (1, 21), (1, 12), (2, 3), (1, 16), (2, 8), (2, 9), (2, 5))
MOV_BSTLEN_BITS = ((1, 11), (1, 25), (1, 20), (2, 16), (2, 17), (2, 18), (2, 19), (2, 20), (2, 21), (2, 22))
MOV_CC_BITS = ((2, 1), (2, 4))
MOV_SF_BITS = ((0, 11), (0, 19))
MOV_FSET_BITS = ((1, 3), (1, 9), (1, 13))
MOV_FWAIT_BITS = ((0, 20), (0, 29))
MOV_ELEMSZ_BITS = ((2, 2), (2, 6))
MOV_MODE_BITS = ((0, 12), (1, 10))
MOV_TSTOP_BITS = ((2, 13), (2, 14), (3, 1), (3, 2))

EMI_SRC0_RANGES: SlotRanges = (
    (Bank.SH, 0x000, 511),
    (Bank.IMM, 0x200, 255),
    (Bank.SLOT, 0x300, 15),
    (Bank.TEMP, 0x400, 255),
    (Bank.NONE, 0x500, 0),
    (Bank.VI, 0x600, 127),
)
EMI_SRC1_RANGES: SlotRanges = (
    (Bank.SH, 0x000, 511),
    (Bank.TEMP, 0x200, 255),
    (Bank.VI, 0x300, 127),
    (Bank.SLOT, 0x380, 15),
    (Bank.NONE, 0x3C0, 0),
)
EMI_SRC0_BITS = ((0, 7), (0, 8), (0, 9), (0, 19), (0, 28), (1, 7), (1, 9), (1, 11), (1, 0), (1, 1), (1, 2))
EMI_SRC1_BITS = ((0, 12), (0, 13), (0, 15), (0, 26), (0, 29), (1, 4), (0, 30), (0, 27), (0, 14), (0, 18))
EMI_DST_BITS = ((1, 15), (1, 16), (1, 14), (1, 17), (1, 18), (1, 19), (1, 20), (1, 12), (1, 13))
EMI_OP_BITS = ((0, 22), (0, 24), (0, 25), (1, 3), (1, 5))
EMI_CC_BITS = ((1, 6), (1, 10))
EMI_SF_BITS = ((0, 10), (1, 21))
EMI_FSET_BITS = ((0, 21), (0, 20), (0, 23))
EMI_FWAIT_BITS = ((0, 16), (0, 17))
EMI_OP_TO_RAW = (
    0x00, 0x10, 0x02, 0x12, 0x08, 0x18, 0x0A, 0x1A, 0x01, 0x11, 0x03, 0x13,
    0x09, 0x19, 0x0B, 0x1B, 0x04, 0x14, 0x06, 0x16, 0x0C,
)
EMI_RAW_TO_OP = {raw: i for i, raw in enumerate(EMI_OP_TO_RAW)}

ITR_CF_RANGES: SlotRanges = ((Bank.CF, 0x00, 131), (Bank.NONE, 0xC0, 0))
ITR_SH_RANGES: SlotRanges = ((Bank.SH, 0x000, 511), (Bank.NONE, 0x200, 0))
ITR_CC_BITS = ((0, 27), (0, 29))
ITR_SF_BITS = ((0, 12), (0, 15))
ITR_FSET_BITS = ((0, 9), (0, 30), (1, 3))
ITR_FWAIT_BITS = ((0, 19), (0, 28))
ITR_PERSP_BITS = ((0, 8), (0, 16))
ITR_MODE_BITS = ((1, 1), (1, 8))
ITR_CNT_BITS = ((0, 6), (0, 10), (0, 11), (0, 23))
ITR_CSRC_BITS = ((0, 20), (0, 18), (0, 21), (0, 24), (0, 26), (1, 2), (1, 6), (2, 18))
ITR_CIDX_BITS = ((2, 14), (2, 15), (2, 16), (2, 17), (1, 7))
ITR_WCF_BITS = ((1, 10), (1, 11), (1, 12), (1, 30), (2, 0), (2, 1), (2, 2), (2, 3))
ITR_WIDX_BITS = ((1, 25), (1, 26), (1, 27), (1, 28), (1, 29))
ITR_DST_BITS = ((0, 14), (0, 13), (0, 17), (0, 25), (1, 0), (1, 5), (1, 9), (1, 13), (1, 14))

SMP_SH_RANGES: SlotRanges = ((Bank.SH, 0x000, 511), (Bank.NONE, 0x200, 0))
SMP_BASE_RANGES: SlotRanges = (
    (Bank.SH, 0x000, 511),
    (Bank.TEMP, 0x200, 255),
    (Bank.VI, 0x300, 127),
    (Bank.SLOT, 0x380, 15),
    (Bank.NONE, 0x3C0, 0),
)
SMP_TEMP_VI_RANGES: SlotRanges = (
    (Bank.TEMP, 0x00, 255),
    (Bank.VI, 0x00, 127),
    (Bank.NONE, 0x00, 0),
)
SMP_LOD_RANGES: SlotRanges = ((Bank.SH, 0x000, 511), (Bank.SLOT, 0x200, 15), (Bank.NONE, 0x300, 0))
SMP_CC_BITS = ((1, 28), (2, 8))
SMP_SF_BITS = ((0, 28),)
SMP_FSET_BITS = ((1, 5), (1, 15), (1, 21))
SMP_FWAIT_BITS = ((0, 12), (0, 21))
SMP_DMN_BITS = ((1, 22), (1, 23))
SMP_LODM_BITS = ((1, 25), (0, 23))
SMP_CHAN_BITS = ((0, 13), (0, 29))
SMP_IMG_BITS = ((0, 20), (0, 11), (0, 7), (0, 9), (0, 27), (1, 7), (1, 18), (2, 0), (2, 5), (2, 17))
SMP_SMP_BITS = ((0, 19), (0, 14), (0, 8), (0, 10), (0, 30), (1, 9), (1, 19), (2, 2), (2, 6), (2, 21))
SMP_COORD_BITS = ((1, 2), (0, 16), (0, 18), (1, 1), (1, 16), (1, 29), (2, 11), (2, 29))
SMP_DST_BITS = ((1, 0), (0, 22), (0, 26), (1, 4), (1, 17), (1, 26), (2, 10), (2, 22))
SMP_LOD_BITS = ((1, 10), (1, 8), (1, 11), (1, 6), (1, 12), (1, 13), (1, 20), (2, 3), (0, 24), (0, 25))
SMP_IMGOFF_BITS = ((2, 4), (2, 23), (2, 26), (2, 30))
SMP_SMPOFF_BITS = ((2, 16), (2, 24), (2, 27))

TAP_DST_RANGES: SlotRanges = ((Bank.TEMP, 0x000, 255), (Bank.VI, 0x100, 127))
TAP_IMGOFF_RANGES: SlotRanges = (
    (Bank.IMM, 0x000, 1023),
    (Bank.TEMP, 0x400, 255),
    (Bank.NONE, 0x500, 0),
    (Bank.VI, 0x600, 127),
)
TAP_COORD_RANGES: SlotRanges = (
    (Bank.TEMP, 0x000, 255),
    (Bank.VI, 0x100, 127),
    (Bank.NONE, 0x180, 0),
)
TAP_CC_BITS = ((1, 18), (1, 19))
TAP_SF_BITS = ((0, 13), (1, 22))
TAP_FSET_BITS = ((0, 11), (0, 9), (0, 20))
TAP_FWAIT_BITS = ((0, 10), (0, 12))
TAP_DIM_BITS = ((0, 17), (1, 2), (1, 21))
TAP_DST_BITS = ((0, 26), (0, 28), (0, 23), (0, 25), (1, 4), (1, 14), (1, 8), (1, 20), (0, 14))
TAP_IMG_BITS = ((0, 8), (0, 7), (0, 18), (0, 24), (1, 1), (1, 10), (1, 16), (1, 9), (1, 23), (1, 17))
TAP_IMGOFF_BITS = (
    (1, 24), (0, 30), (1, 6), (1, 11), (1, 12), (1, 15),
    (1, 25), (1, 26), (1, 27), (1, 28), (1, 29),
)
TAP_COORD_BITS = ((0, 22), (0, 21), (0, 19), (0, 15), (0, 27), (1, 0), (1, 3), (1, 13), (0, 29))

PSBWR_SRC0_BITS = ((0, 24), (0, 15), (0, 25), (1, 3), (1, 17), (1, 30), (2, 0), (2, 1), (2, 2), (2, 3))
PSBWR_SRC1_BITS = ((2, 4), (2, 5), (1, 22), (2, 6), (2, 7), (2, 8), (2, 9), (2, 10), (1, 4), (1, 5))
PSBWR_POUT_BITS = ((0, 19), (0, 18), (1, 12), (1, 25), (1, 26))
PSBWR_CC_BITS = ((0, 8), (1, 23))
PSBWR_SF_BITS = ((0, 7), (1, 28))
PSBWR_FSET_BITS = ((0, 12), (0, 11), (0, 22))
PSBWR_FWAIT_BITS = ((0, 10), (0, 16))
PSBWR_MODE_BITS = ((0, 14), (1, 24))
PSBWR_FMT0_BITS = ((2, 11), (2, 12))
PSBWR_FMT1_BITS = ((0, 9), (1, 27))
PSBWR_WMASK_BITS = ((0, 17), (1, 16))

PSBRD_DST_RANGES: SlotRanges = ((Bank.TEMP, 0x000, 255), (Bank.VI, 0x100, 127))
PSBRD_DST_BITS = ((0, 12), (0, 8), (0, 13), (0, 17), (0, 23), (0, 24), (0, 25), (0, 26), (0, 27))
PSBRD_POUT_BITS = ((0, 15), (0, 14), (0, 20), (0, 28), (0, 29))
PSBRD_SF_BITS = ((0, 7), (0, 30))
PSBRD_FSET_BITS = ((0, 11), (0, 9), (0, 18))
PSBRD_FWAIT_BITS = ((0, 16), (0, 19))

AP_CC_BITS = ((1, 7), (0, 30))
AP_SF_BITS = ((0, 16), (0, 13), (1, 24))
AP_FSET_BITS = ((0, 20), (0, 19), (1, 6))
AP_FWAIT_BITS = ((0, 9), (0, 26))
AP_LM_BITS = ((1, 3), (1, 4), (0, 25), (1, 8), (0, 15), (1, 13), (1, 12), (1, 15), (1, 16), (1, 17))
AP_BM_BITS = ((1, 18), (0, 11))
AP_OP_BITS = ((0, 14), (0, 27), (0, 29), (1, 0))
AP_REG_RANGES: SlotRanges = (
    (Bank.TEMP, 0x000, 255),
    (Bank.VI, 0x100, 127),
    (Bank.NONE, 0x180, 0),
)
AP_DST_BITS = ((0, 24), (1, 11), (1, 19), (1, 20), (1, 21), (1, 22), (1, 23), (0, 18), (1, 2))
AP_INDEX_BITS = ((0, 8), (0, 17), (0, 22), (1, 1), (0, 28), (1, 10), (1, 14), (0, 6), (0, 10))
AP_PARAM_BITS = ((0, 23), (1, 5), (1, 9), (1, 25), (1, 26), (1, 27), (1, 28), (0, 12), (0, 21))


@dataclass
class DecodedInst:
    pc: int  # dword index
    length: int  # 1..4 dwords
    family: str
    raw_words: Tuple[int, ...]
    fields: Dict[str, object] = field(default_factory=dict)

    def format_asm(self) -> str:
        f = self.fields
        fam = self.family
        if fam == "CTRL":
            op = CtrlOp(f["op"]).name
            if f["op"] == CtrlOp.BR:
                rel = f["rel_offset"]
                return f"CTRL.BR bcc={f['bcc']} rel={rel:+d} (->@{self.pc + rel}) fw={f['fence_wait']}"
            if f["op"] == CtrlOp.LIMM:
                return f"CTRL.LIMM sl{f['dst']} = 0x{f['imm']:08x}"
            if f["op"] == CtrlOp.END:
                return f"CTRL.END fw={f['fence_wait']}"
            if f["op"] == CtrlOp.NOP:
                return f"CTRL.NOP ({self.length}w) fw={f['fence_wait']}"
            if f["op"] == CtrlOp.WOP:
                return f"CTRL.WOP fw={f['fence_wait']}"
            if f["op"] == CtrlOp.OLCHK:
                return f"CTRL.OLCHK imm={f['imm']} fw={f['fence_wait']}"
            if f["op"] == CtrlOp.MUTEX:
                return f"CTRL.MUTEX id={f['mutex_id']} {'LOCK' if f['flag_a'] else 'REL'}"
            return f"CTRL.{op} dst=sl{f['dst']} imm=0x{f['imm']:x} bcc={f['bcc']}"
        if fam == "COND":
            op = CondOp(f["op"]).name
            return f"COND.{op} cc={CC(f['cc']).name} cc2={f['cc2']} neg0={int(f['neg0'])} adj={f['adj']}"
        if fam == "INT":
            return (
                f"INT op={IntOp(f['op']).name} mode={IntAluMode(f['alu_mode']).name} "
                f"rf={IntResFmt(f['res_fmt']).name} d0={f['dst0']} d1={f['dst1']} "
                f"s0={f['src0']} s1={f['src1']} s2={f['src2']} cc={CC(f['cc']).name}"
            )
        if fam == "FOP":
            test = ""
            if f["op"] in (FopOp.FCOMP, FopOp.FMOVC):
                tst = FopTest(f["tst_type"])
                minmax = f["op"] == FopOp.FMOVC and f["cmp_mode"] == 1
                test = "." + (tst.name if minmax else FOP_COMPARE_NAMES.get(tst, tst.name))
            return (
                f"FOP.{FopOp(f['op']).name}{test} d0={f['dst0']} s0={f['src0']} s1={f['src1']} "
                f"s2={f['src2']} cc={CC(f['cc']).name} fw={f['fence_wait']}"
            )
        if fam == "AF32":
            return f"AF32.{Af32Op(f['op']).name} d={f['dst']} s={f['src']} cc={CC(f['cc']).name}"
        if fam in ("BIT_LUT32", "BIT_LUT16"):
            return (
                f"{fam} lut=0x{f['lut']:08x} sh_c={f['sh_c']} d0={f['dst0']} "
                f"s0={f['src0']} s1={f['src1']} s2={f['src2']} cc={CC(f['cc']).name}"
            )
        if fam == "DOT8":
            return (
                f"DOT8 sm={f['sign_mode']} d0={f['dst0']} d1={f['dst1']} "
                f"s0={f['src0']} s1={f['src1']} s2={f['src2']} cc={CC(f['cc']).name}"
            )
        if fam == "MOV":
            return f"MOV d={f['dst']} s={f['src']} fmt={f['conv_fmt']} bst={f['bst_len']} cc={CC(f['cc']).name}"
        if fam == "DMA":
            opn = DmaOp(f["op"]).name
            extra = f" atom={AtomOp(f['atomop']).name}" if f["op"] in (DmaOp.ATOM32, DmaOp.ATOM64) else ""
            return (
                f"DMA.{opn}{extra} data={f['data']} base={f['addr_base']} off={f['addr_off']} "
                f"dst={f['dst']} bytes={f['burst_bytes']} fset={f['fence_set']}"
            )
        if fam == "EMI":
            opn = EmiOp(int(f["op"])).name if 0 <= int(f["op"]) <= 20 else str(f["op"])
            return f"EMI.{opn} s0={f['src0']} s1={f['src1']} d={f['dst']} cc={CC(f['cc']).name}"
        if fam == "ITR":
            return f"ITR mode={f['itr_mode']} cnt={f['count']} cf={f['coeff_src']} d={f['dst']} cc={CC(f['cc']).name}"
        if fam == "SMP":
            return (
                f"SMP dmn={f['dmn']} lodm={f['lodm']} sb={f['sbmode']} d={f['dst']} "
                f"img={f['img_base']} smp={f['smp_base']} coord={f['coord']}"
            )
        if fam == "TAP":
            return (
                f"TAP dim={f['dim_flags']} d={f['dst']} img={f['img_base']} "
                f"off={f['img_off']} coord={f['coord']} cc={CC(f['cc']).name}"
            )
        if fam == "PSB_WR":
            return (
                f"PSB_WR pout={f['pout']} mode={f['wr_mode']} end={int(f['end_flag'])} "
                f"s0={f['src0']} s1={f['src1']} cc={CC(f['cc']).name}"
            )
        if fam == "PSB_RD":
            return f"PSB_RD pout={f['pout']} d={f['dst']} cc={CC(f['cc']).name}"
        if fam == "AP":
            return (
                f"AP op={f['op']} lm={f['lm_off']} bm={f['barrier_mode']} cc={CC(f['cc']).name} "
                f"d={f['dst']} idx={f['lm_index']} p={f['param']}"
            )
        return f"{fam} ({self.length}w)"


# ---------------------------------------------------------------------------
# Stream Framer & Full Instruction Decoder
# ---------------------------------------------------------------------------

def decode_stream(words: Sequence[int]) -> Tuple[List[DecodedInst], List[str]]:
    """Frame and decode a Volcanic USC dword stream strictly per hardware ISA spec."""
    insts: List[DecodedInst] = []
    errors: List[str] = []
    n = len(words)
    pc = 0
    while pc < n:
        w0 = int(words[pc]) & 0xFFFFFFFF
        fam = classify_w0(w0)
        if fam == "INVALID":
            errors.append(f"@{pc}: invalid W0[6:0] prefix 0x{w0 & 0x7F:02x} (W0=0x{w0:08x})")
            break
        max_w, defs = FAMILY_SPEC[fam]
        end = pc
        while end < n and (end - pc) < 4 and not (words[end] & EOI_BIT):
            end += 1
        if end >= n or not (words[end] & EOI_BIT):
            errors.append(f"@{pc}: unterminated {fam} packet (no EOI bit 31 within 4 dwords)")
            break
        length = (end - pc) + 1
        if length > max_w:
            errors.append(f"@{pc}: {fam} packet length {length} exceeds max_words {max_w}")
            break
        raw = tuple(int(words[pc + i]) & 0xFFFFFFFF for i in range(length))
        w = [(raw[i] & PAYLOAD_MASK) if i < length else defs[i] for i in range(4)]

        try:
            fields = _decode_family(fam, w, pc, length)
        except ValueError as exc:
            errors.append(f"@{pc} ({fam}): {exc}")
            break

        insts.append(DecodedInst(pc=pc, length=length, family=fam, raw_words=raw, fields=fields))
        pc += length
    return insts, errors


def _decode_family(fam: str, w: List[int], pc: int, length: int) -> Dict[str, object]:
    if fam == "CTRL":
        op = (w[0] >> 6) & 0xF
        if op > 13:
            raise ValueError(f"invalid CTRL op={op}")
        bcc = ((w[1] >> 10) & 1) | (((w[0] >> 12) & 1) << 1) | (((w[1] >> 15) & 1) << 2)
        if bcc > 6:
            raise ValueError(f"invalid CTRL bcc={bcc}")
        if (w[2] >> 2) != 0 or w[3] != 0:
            raise ValueError(f"non-zero reserved bits in CTRL W2/W3 (W2=0x{w[2]:08x}, W3=0x{w[3]:08x})")
        imm = _vget(w, CTRL_IMM_MAP)
        rel = imm - (1 << 30) if (imm & (1 << 29)) else (imm & 0x3FFFFFFF)
        return {
            "op": op,
            "fence_wait": (w[0] >> 10) & 0x3,
            "fence_set": ((w[1] >> 18) & 1) | (((w[1] >> 20) & 0x3) << 1),
            "bcc": bcc,
            "dst": ((w[1] >> 14) & 1) | (((w[1] >> 16) & 1) << 1) | ((w[2] & 0x3) << 2),
            "link": bool((w[1] >> 13) & 1),
            "phas_end": bool((w[1] >> 22) & 1),
            "flag_b": bool((w[1] >> 23) & 1),
            "mutex_id": (w[1] >> 24) & 0xF,
            "flag_a": bool((w[1] >> 28) & 1),
            "trigger": bool((w[1] >> 29) & 1),
            "phase_rate": bool((w[1] >> 30) & 1),
            "imm": imm,
            "rel_offset": rel,
        }

    if fam == "CTRL_BP":
        return {
            "op": int(CtrlOp.BREAKPOINT),
            "fence_wait": (w[0] >> 6) & 0x3,
            "fence_set": (w[0] >> 10) & 0x7,
            "bp_imm": (w[0] >> 13) & 0x3FFFF,
        }

    if fam == "COND":
        op = ((w[0] >> 10) & 1) | (((w[0] >> 15) & 1) << 1) | (((w[0] >> 7) & 1) << 2)
        p0 = ((w[0] >> 12) & 0x3) | (((w[0] >> 20) & 1) << 2)
        p1 = ((w[0] >> 18) & 1) | (((w[0] >> 22) & 0x3) << 1)
        sf = ((w[0] >> 8) & 1) | (((w[1] >> 4) & 0x3) << 1)
        if op > 5 or p0 > 6 or p1 > 6 or sf > 5 or (w[1] >> 9) != 0:
            raise ValueError(f"invalid COND fields op={op} p0={p0} p1={p1} sf={sf}")
        adj = (
            ((w[0] >> 21) & 1)
            | (((w[0] >> 19) & 1) << 1)
            | (((w[0] >> 24) & 0x1F) << 2)
            | ((w[1] & 0xF) << 7)
        )
        return {
            "op": op,
            "cc": (w[0] >> 29) & 0x3,
            "cc2": ((w[0] >> 6) & 1) | (((w[0] >> 14) & 1) << 1),
            "sf": sf,
            "fence_wait": ((w[0] >> 9) & 1) | (((w[0] >> 11) & 1) << 1),
            "fence_set": (w[1] >> 6) & 0x7,
            "p0": p0,
            "p1": p1,
            "neg0": bool((w[0] >> 16) & 1),
            "neg1": bool((w[0] >> 17) & 1),
            "adj": adj,
        }

    if fam == "FOP":
        op_raw = _vget(w, FOP_OP_BITS)
        if op_raw >= len(FOP_RAW_TO_OP):
            raise ValueError(f"invalid FOP raw op={op_raw}")
        dst0 = _slot_decode(FOP_DST0_RANGES, _vget(w, FOP_DST0_BITS))
        src0 = _slot_decode(FOP_SRC_RANGES, _vget(w, FOP_SRC0_BITS))
        src1 = _slot_decode(FOP_SRC_RANGES, _vget(w, FOP_SRC1_BITS))
        src2 = _slot_decode(FOP_SRC_RANGES, _vget(w, FOP_SRC2_BITS))
        if None in (dst0, src0, src1, src2):
            raise ValueError("invalid FOP operand slot encoding")
        dst1 = REG_NONE if ((w[1] >> 22) & 1) else Reg(Bank.INTERNAL, ((w[2] >> 3) & 1) | (((w[2] >> 19) & 0x3) << 1))
        return {
            "op": FOP_RAW_TO_OP[op_raw],
            "cc": int(CC_SWAPPED_DEC[_vget(w, FOP_CC_BITS)]),
            "sf": SF_FOP_DEC[_vget(w, FOP_SF_BITS)],
            "fence_set": _vget(w, FOP_FSET_BITS),
            "fence_wait": _vget(w, FOP_FWAIT_BITS),
            "tst_type": FOP_TST_SWAP[_vget(w, FOP_TST_BITS)],
            "cmp_mode": _vget(w, FOP_CMP_BITS),
            "dst0_fmt": FOP_FMT_SWAP[_vget(w, FOP_D0FMT_BITS)],
            "dst1_fmt": _vget(w, FOP_D1FMT_BITS),
            "src0_fmt": FOP_FMT_SWAP[_vget(w, FOP_S0FMT_BITS)],
            "src1_fmt": FOP_FMT_SWAP[_vget(w, FOP_S1FMT_BITS)],
            "src2_fmt": FOP_FMT_SWAP[_vget(w, FOP_S2FMT_BITS)],
            "sat": bool((w[2] >> 11) & 1),
            "rtz": bool((w[2] >> 22) & 1),
            "src0_neg": bool((w[1] >> 28) & 1),
            "src0_abs": bool((w[1] >> 15) & 1),
            "src0_flr": bool((w[2] >> 14) & 1),
            "src2_neg": bool((w[2] >> 6) & 1),
            "src2_abs": bool((w[1] >> 20) & 1),
            "src2_flr": bool((w[1] >> 25) & 1),
            "dst0": dst0,
            "dst1": dst1,
            "src0": src0,
            "src1": src1,
            "src2": src2,
        }

    if fam == "AF32":
        op_raw = _vget(w, AF32_OP_BITS)
        if op_raw not in AF32_RAW_TO_OP:
            raise ValueError(f"invalid AF32 raw op={op_raw}")
        dst = _slot_decode(AF32_RANGES, _vget(w, AF32_DST_BITS))
        src = _slot_decode(AF32_RANGES, _vget(w, AF32_SRC_BITS))
        if dst is None or src is None:
            raise ValueError("invalid AF32 operand slot encoding")
        return {
            "op": AF32_RAW_TO_OP[op_raw],
            "cc": int(CC_SWAPPED_DEC[_vget(w, AF32_CC_BITS)]),
            "sf": SF_STD_DEC[_vget(w, AF32_SF_BITS)],
            "fence_set": _vget(w, AF32_FSET_BITS),
            "fence_wait": _vget(w, AF32_FWAIT_BITS),
            "dst_fmt": _vget(w, AF32_DFMT_BITS),
            "src_f16": bool((w[0] >> 6) & 1),
            "src_elem_hi": bool((w[1] >> 10) & 1),
            "src_abs": bool((w[1] >> 3) & 1),
            "src_neg": bool((w[1] >> 8) & 1),
            "dst": dst,
            "src": src,
        }

    if fam == "INT":
        op = _vget(w, INT_OP_BITS)
        if op > 11:
            raise ValueError(f"invalid INT op={op}")
        dst0 = _slot_decode(INT_DST0_RANGES, _vget(w, INT_DST0_BITS))
        dst1 = _slot_decode(INT_DST1_RANGES, _vget(w, INT_DST1_BITS))
        src0 = _slot_decode(INT_SRC01_RANGES, _vget(w, INT_SRC0_BITS))
        src1 = _slot_decode(INT_SRC01_RANGES, _vget(w, INT_SRC1_BITS))
        src2 = _slot_decode(INT_SRC2_RANGES, _vget(w, INT_SRC2_BITS))
        src3 = _slot_decode(INT_SRC3_RANGES, _vget(w, INT_SRC3_BITS))
        if None in (dst0, dst1, src0, src1, src2, src3):
            raise ValueError("invalid INT operand slot encoding")
        s3f_raw = _vget(w, INT_S3FMT_BITS)
        return {
            "op": op,
            "cc": int(CC_SWAPPED_DEC[_vget(w, INT_CC_BITS)]),
            "sf": SF_STD_DEC[_vget(w, INT_SF_BITS)],
            "fence_set": _vget(w, INT_FSET_BITS),
            "fence_wait": _vget(w, INT_FWAIT_BITS),
            "alu_mode": int(CC_SWAPPED_DEC[_vget(w, INT_ALUMODE_BITS)]),
            "res_fmt": _vget(w, INT_RESFMT_BITS),
            "movc": INT_MOVC_DEC.get(_vget(w, INT_MOVC_BITS), 0),
            "sat": bool((w[3] >> 13) & 1),
            "carry_sel": bool((w[2] >> 15) & 1),
            "sub_mode": _vget(w, INT_SUBMODE_BITS),
            "src0_fmt": _vget(w, INT_S0FMT_BITS),
            "src1_fmt": INT_S12FMT_DEC[_vget(w, INT_S1FMT_BITS)],
            "src2_fmt": INT_S12FMT_DEC[_vget(w, INT_S2FMT_BITS)],
            "src3_fmt": INT_S3FMT_DEC[s3f_raw] if s3f_raw < len(INT_S3FMT_DEC) else 0,
            "src0_elem": _vget(w, INT_S0ELEM_BITS),
            "src1_elem": _vget(w, INT_S1ELEM_BITS),
            "src2_elem": _vget(w, INT_S2ELEM_BITS),
            "src0_neg": bool((w[2] >> 29) & 1),
            "src0_abs": bool((w[2] >> 21) & 1),
            "src1_neg": bool((w[3] >> 4) & 1),
            "src1_abs": bool((w[2] >> 20) & 1),
            "src2_neg": bool((w[3] >> 9) & 1),
            "src2_abs": bool((w[3] >> 2) & 1),
            "dst0": dst0,
            "dst1": dst1,
            "src0": src0,
            "src1": src1,
            "src2": src2,
            "src3": src3,
        }

    if fam == "BIT_LUT32":
        dst0 = _slot_decode(INT_DST0_RANGES, _vget(w, BIT06_DST0_BITS))
        src0 = _slot_decode(INT_SRC01_RANGES, _vget(w, BIT06_SRC0_BITS))
        src1 = _slot_decode(INT_SRC01_RANGES, _vget(w, BIT06_SRC1_BITS))
        src2 = _slot_decode(BIT_SRC2_RANGES, _vget(w, BIT06_SRC2_BITS))
        src3 = _slot_decode(INT_SRC3_RANGES, _vget(w, BIT06_SRC3_BITS))
        if None in (dst0, src0, src1, src2, src3):
            raise ValueError("invalid BIT_LUT32 operand slot encoding")
        return {
            "use_lut32": True,
            "cc": _vget(w, BIT06_CC_BITS),
            "sf": SF_STD_DEC[_vget(w, BIT06_SF_BITS)],
            "fence_set": _vget(w, BIT06_FSET_BITS),
            "fence_wait": _vget(w, BIT06_FWAIT_BITS),
            "sft1_mode": _vget(w, BIT06_SFT1_BITS),
            "mask_mode": _vget(w, BIT06_MASKM_BITS),
            "mask_en": bool((w[2] >> 11) & 1),
            "sft2_mode": _vget(w, BIT06_SFT2_BITS),
            "tst_op0": _vget(w, BIT06_TST0_BITS),
            "src_sel": _vget(w, BIT06_SRCSEL_BITS),
            "flag60": bool((w[0] >> 8) & 1),
            "cnt_en": bool((w[1] >> 13) & 1),
            "cnt_op": _vget(w, BIT06_CNTOP_BITS),
            "sh_c": _vget(w, BIT06_SHC_BITS),
            "lut": _vget(w, BIT06_LUT_BITS),
            "dst0": dst0,
            "dst1": REG_NONE,
            "src0": src0,
            "src1": src1,
            "src2": src2,
            "src3": src3,
        }

    if fam == "BIT_LUT16":
        dst0 = _slot_decode(INT_DST0_RANGES, _vget(w, BIT38_DST0_BITS))
        dst1 = _slot_decode(INT_DST1_RANGES, _vget(w, BIT38_DST1_BITS))
        src0 = _slot_decode(INT_SRC01_RANGES, _vget(w, BIT38_SRC0_BITS))
        src1 = _slot_decode(INT_SRC01_RANGES, _vget(w, BIT38_SRC1_BITS))
        src2 = _slot_decode(BIT_SRC2_RANGES, _vget(w, BIT38_SRC2_BITS))
        src3 = _slot_decode(INT_SRC3_RANGES, _vget(w, BIT38_SRC3_BITS))
        if None in (dst0, dst1, src0, src1, src2, src3):
            raise ValueError("invalid BIT_LUT16 operand slot encoding")
        return {
            "use_lut32": False,
            "cc": int(CC_SWAPPED_DEC[_vget(w, BIT38_CC_BITS)]),
            "sf": SF_STD_DEC[_vget(w, BIT38_SF_BITS)],
            "fence_set": _vget(w, BIT38_FSET_BITS),
            "fence_wait": _vget(w, BIT38_FWAIT_BITS),
            "mask_en": bool((w[1] >> 11) & 1),
            "cnt_en": bool((w[2] >> 26) & 1),
            "sh_c": BIT38_SHC_SWAP[_vget(w, BIT38_SHC_BITS)],
            "lut": 0xCCCCCCCC,  # default pass-through when 0x38 LUT bits are not individually unpacked
            "dst0": dst0,
            "dst1": dst1,
            "src0": src0,
            "src1": src1,
            "src2": src2,
            "src3": src3,
        }

    if fam == "MOV":
        src = _slot_decode(MOV_SRC_RANGES, _vget(w, MOV_SRC_BITS))
        dst = _slot_decode(MOV_DST_RANGES, _vget(w, MOV_DST_BITS))
        idx_addr = _slot_decode(MOV_IDXADDR_RANGES, _vget(w, MOV_IDXADDR_BITS))
        idx_mod = _slot_decode(MOV_IDXMOD_RANGES, _vget(w, MOV_IDXMOD_BITS))
        conv_fmt = _slot_decode(MOV_CONVFMT_RANGES, _vget(w, MOV_CONVFMT_BITS))
        bst_len = _slot_decode(MOV_BSTLEN_RANGES, _vget(w, MOV_BSTLEN_BITS))
        if None in (src, dst, idx_addr, idx_mod, conv_fmt, bst_len):
            raise ValueError("invalid MOV operand slot encoding")
        return {
            "cc": int(CC_SWAPPED_DEC[_vget(w, MOV_CC_BITS)]),
            "sf": SF_STD_DEC[_vget(w, MOV_SF_BITS)],
            "fence_set": _vget(w, MOV_FSET_BITS),
            "fence_wait": _vget(w, MOV_FWAIT_BITS),
            "elem_size": int(CC_SWAPPED_DEC[_vget(w, MOV_ELEMSZ_BITS)]),
            "mov_mode": _vget(w, MOV_MODE_BITS),
            "pck_dir": bool(w[3] & 1),
            "tst_op": _vget(w, MOV_TSTOP_BITS),
            "src": src,
            "dst": dst,
            "idx_addr": idx_addr,
            "idx_mod": idx_mod,
            "conv_fmt": conv_fmt,
            "bst_len": bst_len,
        }

    if fam == "DMA":
        op = (w[0] >> 16) & 0xF
        atomop = (w[0] >> 21) & 0xF
        if op > 10 or atomop > 10:
            raise ValueError(f"invalid DMA op={op} atomop={atomop}")
        data = _slot_decode(DMA_DATA_RANGES, ((w[0] >> 25) & 0x3F) | ((w[1] & 0x1F) << 6))
        idx = _slot_decode(DMA_IDX_RANGES, (w[1] >> 5) & 0x1F)
        base = _slot_decode(DMA_ADDRBASE_RANGES, (w[1] >> 10) & 0x3FF)
        aoff = _slot_decode(DMA_ADDROFF_RANGES, (w[1] >> 20) & 0x1FF)
        dst = _slot_decode(DMA_DST_RANGES, ((w[1] >> 29) & 0x3) | ((w[2] & 0x1FF) << 2))
        stride = _slot_decode(DMA_STRIDE_RANGES, (w[2] >> 9) & 0xFFF)
        burst = _slot_decode(DMA_STRIDE_RANGES, ((w[2] >> 21) & 0x3FF) | ((w[3] & 0x3) << 10))
        ecnt = _slot_decode(DMA_STRIDE_RANGES, (w[3] >> 2) & 0xFFF)
        aux = _slot_decode(DMA_AUX_RANGES, (w[3] >> 16) & 0x3FF)
        if None in (data, idx, base, aoff, dst, stride, burst, ecnt, aux):
            raise ValueError("invalid DMA operand slot encoding")
        return {
            "op": op,
            "atomop": atomop,
            "cc": (w[0] >> 6) & 0x3,
            "sf": (w[0] >> 8) & 0x7,
            "fence_set": (w[0] >> 11) & 0x7,
            "fence_wait": (w[0] >> 14) & 0x3,
            "op_flag": bool((w[0] >> 20) & 1),
            "cache_bypass": bool((w[3] >> 26) & 1),
            "cache_coherent": bool((w[3] >> 27) & 1),
            "persist": (w[3] >> 28) & 0x3,
            "data": data,
            "index": idx,
            "addr_base": base,
            "addr_off": aoff,
            "dst": dst,
            "stride_src": stride,
            "burst_bytes": burst,
            "elem_count": ecnt,
            "aux_state": aux,
        }

    if fam == "DOT8":
        dst0 = _slot_decode(FOP_DST0_RANGES, ((w[0] >> 11) & 0xFF) | (((w[0] >> 19) & 1) << 8))
        dst1 = REG_NONE if ((w[0] >> 6) & 1) else Reg(Bank.INTERNAL, (w[0] >> 20) & 0x7)
        s0_reg = ((w[0] >> 26) & 0x1F) | ((w[1] & 0xF) << 5)
        s0 = _slot_decode(FOP_SRC_RANGES, s0_reg | (((w[1] >> 4) & 0x3) << 9))
        s1 = _slot_decode(FOP_SRC_RANGES, ((w[1] >> 6) & 0x1FF) | (((w[1] >> 15) & 0x3) << 9))
        s2 = _slot_decode(FOP_SRC_RANGES, ((w[1] >> 17) & 0x1FF) | (((w[1] >> 26) & 0x3) << 9))
        if None in (dst0, s0, s1, s2):
            raise ValueError("invalid DOT8 operand slot encoding")
        return {
            "cc": (w[0] >> 9) & 0x3,
            "sign_mode": (w[0] >> 7) & 0x3,
            "fence_set": (w[1] >> 28) & 0x7,
            "fence_wait": w[2] & 0x3,
            "dst0": dst0,
            "dst1": dst1,
            "src0": s0,
            "src1": s1,
            "src2": s2,
        }

    if fam == "EMI":
        raw_op = _vget(w, EMI_OP_BITS)
        if raw_op not in EMI_RAW_TO_OP:
            raise ValueError(f"invalid EMI raw_op=0x{raw_op:02x}")
        src0 = _slot_decode(EMI_SRC0_RANGES, _vget(w, EMI_SRC0_BITS))
        src1 = _slot_decode(EMI_SRC1_RANGES, _vget(w, EMI_SRC1_BITS))
        dst = _slot_decode(DMA_ADDROFF_RANGES, _vget(w, EMI_DST_BITS))
        if None in (src0, src1, dst):
            raise ValueError("invalid EMI operand slot encoding")
        return {
            "op": EMI_RAW_TO_OP[raw_op],
            "cc": _vget(w, EMI_CC_BITS),
            "sf": SF_STD_DEC[_vget(w, EMI_SF_BITS)],
            "fence_set": _vget(w, EMI_FSET_BITS),
            "fence_wait": _vget(w, EMI_FWAIT_BITS),
            "isp_flag": (w[1] >> 8) & 0x1,
            "stream_id": (w[1] >> 22) & 0x3,
            "src0": src0,
            "src1": src1,
            "dst": dst,
        }

    if fam == "ITR":
        cnt_raw = _vget(w, ITR_CNT_BITS)
        cnt_val = (cnt_raw & ~3) | ((cnt_raw & 1) << 1) | ((cnt_raw >> 1) & 1)
        count = 16 if cnt_val == 0 else cnt_val
        itr_mode = int(CC_SWAPPED_DEC[_vget(w, ITR_MODE_BITS)])
        if itr_mode > 2:
            raise ValueError(f"invalid ITR mode={itr_mode}")
        coeff_src = _slot_decode(ITR_CF_RANGES, _vget(w, ITR_CSRC_BITS))
        coeff_idx = _slot_decode(DMA_IDX_RANGES, _vget(w, ITR_CIDX_BITS))
        w_coeff = _slot_decode(ITR_CF_RANGES, _vget(w, ITR_WCF_BITS))
        w_idx = _slot_decode(DMA_IDX_RANGES, _vget(w, ITR_WIDX_BITS))
        dst = _slot_decode(DMA_ADDROFF_RANGES, _vget(w, ITR_DST_BITS))
        sample_mask = _slot_decode(ITR_SH_RANGES, (w[2] >> 4) & 0x3FF)
        fsc = _slot_decode(ITR_SH_RANGES, (w[1] >> 15) & 0x3FF)
        if None in (coeff_src, coeff_idx, w_coeff, w_idx, dst, sample_mask, fsc):
            raise ValueError("invalid ITR operand slot encoding")
        return {
            "cc": int(CC_SWAPPED_DEC[_vget(w, ITR_CC_BITS)]),
            "sf": SF_STD_DEC[_vget(w, ITR_SF_BITS)],
            "fence_set": _vget(w, ITR_FSET_BITS),
            "fence_wait": _vget(w, ITR_FWAIT_BITS),
            "persp_mode": int(CC_SWAPPED_DEC[_vget(w, ITR_PERSP_BITS)]),
            "sat": bool((w[0] >> 7) & 1),
            "itr_mode": itr_mode,
            "count": count,
            "coeff_src": coeff_src,
            "coeff_idx": coeff_idx,
            "w_coeff": w_coeff,
            "w_idx": w_idx,
            "dst": dst,
            "sample_mask": sample_mask,
            "fsc": fsc,
        }

    if fam == "SMP":
        img_raw = _vget(w, SMP_IMG_BITS)
        smp_raw = _vget(w, SMP_SMP_BITS)
        img_base = _slot_decode(SMP_BASE_RANGES, img_raw)
        smp_base = _slot_decode(SMP_BASE_RANGES, smp_raw)
        lod = _slot_decode(SMP_LOD_RANGES, _vget(w, SMP_LOD_BITS))
        if None in (img_base, smp_base, lod):
            raise ValueError("invalid SMP operand slot encoding")
        coord_idx = _vget(w, SMP_COORD_BITS)
        dst_idx = _vget(w, SMP_DST_BITS)
        coord = Reg(Bank.VI if ((w[2] >> 9) & 1) else Bank.TEMP, coord_idx)
        dst = Reg(Bank.VI if ((w[2] >> 13) & 1) else Bank.TEMP, dst_idx)
        return {
            "cc": int(CC_SWAPPED_DEC[_vget(w, SMP_CC_BITS)]),
            "sf": SF_STD_DEC[_vget(w, SMP_SF_BITS)],
            "fence_set": _vget(w, SMP_FSET_BITS),
            "fence_wait": _vget(w, SMP_FWAIT_BITS),
            "dmn": _vget(w, SMP_DMN_BITS),
            "lodm": _vget(w, SMP_LODM_BITS),
            "chan": _vget(w, SMP_CHAN_BITS),
            "sbmode": (w[2] >> 18) & 0x7,
            "fcnorm": bool((w[1] >> 30) & 1),
            "int_coords": bool((w[1] >> 27) & 1),
            "wrt": bool((w[1] >> 3) & 1),
            "nncoords": bool((w[2] >> 25) & 1),
            "proj": bool((w[2] >> 14) & 1),
            "pplod": bool((w[2] >> 12) & 1),
            "array": bool((w[2] >> 1) & 1),
            "lod_mode": (w[0] >> 24) & 0x3,
            "lod_high": bool((w[0] >> 24) & 1),
            "img_base": img_base,
            "smp_base": smp_base,
            "coord": coord,
            "dst": dst,
            "lod": lod,
            "img_off": tuple((w[wi] >> b) & 1 for wi, b in SMP_IMGOFF_BITS),
            "smp_off": tuple((w[wi] >> b) & 1 for wi, b in SMP_SMPOFF_BITS),
        }

    if fam == "TAP":
        dst = _slot_decode(TAP_DST_RANGES, _vget(w, TAP_DST_BITS))
        img_base = _slot_decode(SMP_BASE_RANGES, _vget(w, TAP_IMG_BITS))
        img_off = _slot_decode(TAP_IMGOFF_RANGES, _vget(w, TAP_IMGOFF_BITS))
        coord = _slot_decode(TAP_COORD_RANGES, _vget(w, TAP_COORD_BITS))
        if None in (dst, img_base, img_off, coord):
            raise ValueError("invalid TAP operand slot encoding")
        return {
            "cc": _vget(w, TAP_CC_BITS),
            "sf": SF_STD_DEC[_vget(w, TAP_SF_BITS)],
            "fence_set": _vget(w, TAP_FSET_BITS),
            "fence_wait": _vget(w, TAP_FWAIT_BITS),
            "oob_pred_en": bool((w[1] >> 5) & 1),
            "dim_flags": _vget(w, TAP_DIM_BITS),
            "dst": dst,
            "img_base": img_base,
            "img_off": img_off,
            "coord": coord,
        }

    if fam == "PSB_WR":
        src0 = _slot_decode(EMI_SRC1_RANGES, _vget(w, PSBWR_SRC0_BITS))
        src1 = _slot_decode(DMA_AUX_RANGES, _vget(w, PSBWR_SRC1_BITS))
        if None in (src0, src1):
            raise ValueError("invalid PSB_WR operand slot encoding")
        return {
            "cc": _vget(w, PSBWR_CC_BITS),
            "sf": SF_STD_DEC[_vget(w, PSBWR_SF_BITS)],
            "fence_set": _vget(w, PSBWR_FSET_BITS),
            "fence_wait": _vget(w, PSBWR_FWAIT_BITS),
            "wr_mode": _vget(w, PSBWR_MODE_BITS),
            "is_64bit": bool((w[0] >> 20) & 1),
            "end_flag": bool((w[0] >> 13) & 1),
            "emit_tile_done": bool((w[1] >> 29) & 1),
            "fmt_src0": _vget(w, PSBWR_FMT0_BITS),
            "fmt_src1": _vget(w, PSBWR_FMT1_BITS),
            "write_mask": _vget(w, PSBWR_WMASK_BITS),
            "pout": _vget(w, PSBWR_POUT_BITS),
            "src0": src0,
            "src1": src1,
        }

    if fam == "PSB_RD":
        dst = _slot_decode(PSBRD_DST_RANGES, _vget(w, PSBRD_DST_BITS))
        if dst is None:
            raise ValueError("invalid PSB_RD dst operand slot encoding")
        return {
            "cc": (w[0] >> 21) & 0x3,
            "sf": SF_STD_DEC[_vget(w, PSBRD_SF_BITS)],
            "fence_set": _vget(w, PSBRD_FSET_BITS),
            "fence_wait": _vget(w, PSBRD_FWAIT_BITS),
            "is_64bit": bool((w[0] >> 10) & 1),
            "pout": _vget(w, PSBRD_POUT_BITS),
            "dst": dst,
        }

    if fam == "AP":
        sf_raw = _vget(w, AP_SF_BITS)
        op = _vget(w, AP_OP_BITS)
        if op > 14:
            raise ValueError(f"invalid AP op={op}")
        dst = _slot_decode(AP_REG_RANGES, _vget(w, AP_DST_BITS))
        lm_index = _slot_decode(AP_REG_RANGES, _vget(w, AP_INDEX_BITS))
        param = _slot_decode(AP_REG_RANGES, _vget(w, AP_PARAM_BITS))
        if None in (dst, lm_index, param):
            raise ValueError("invalid AP operand slot encoding")
        return {
            "cc": _vget(w, AP_CC_BITS),
            "sf_raw": sf_raw,
            "fence_set": _vget(w, AP_FSET_BITS),
            "fence_wait": _vget(w, AP_FWAIT_BITS),
            "lm_off": _vget(w, AP_LM_BITS),
            "barrier_mode": _vget(w, AP_BM_BITS),
            "op": op,
            "reinit": bool((w[0] >> 7) & 1),
            "dst": dst,
            "lm_index": lm_index,
            "param": param,
        }

    # Remaining families (RLOAD/RSTORE): framed cleanly
    return {"raw_w": tuple(w[:length])}


# ---------------------------------------------------------------------------
# Clean-room Volcanic USC Instruction Encoders (for test shaders & round-trips)
# ---------------------------------------------------------------------------

def encode_ctrl(
    op: CtrlOp,
    *,
    imm: int = 0,
    dst: int = 0,
    bcc: int = 0,
    link: bool = False,
    mutex_id: int = 0,
    flag_a: bool = False,
    flag_b: bool = False,
    fence_wait: int = 0,
    fence_set: int = 0,
    min_words: int = 1,
) -> List[int]:
    w = [0x1C, 0, 0, 0]
    w[0] |= (int(op) & 0xF) << 6
    w[0] |= (fence_wait & 0x3) << 10
    _bit_set(w, 0, 12, bool((bcc >> 1) & 1))
    _bit_set(w, 1, 10, bool(bcc & 1))
    _bit_set(w, 1, 15, bool((bcc >> 2) & 1))
    _vput(w, CTRL_IMM_MAP, imm & 0xFFFFFFFF)
    _bit_set(w, 1, 13, link)
    _bit_set(w, 1, 14, bool(dst & 1))
    _bit_set(w, 1, 16, bool((dst >> 1) & 1))
    _bit_set(w, 1, 18, bool(fence_set & 1))
    w[1] |= ((fence_set >> 1) & 0x3) << 20
    _bit_set(w, 1, 23, flag_b)
    w[1] |= (mutex_id & 0xF) << 24
    _bit_set(w, 1, 28, flag_a)
    w[2] |= (dst >> 2) & 0x3
    return _pack_elide("CTRL", w, min_words)


def encode_cond(
    op: CondOp,
    *,
    cc: CC = CC.ALWAYS,
    cc2: int = 0,
    p0: int = 0,
    p1: int = 0,
    neg0: bool = False,
    neg1: bool = False,
    adj: int = 1,
    sf: int = 4,
    fence_wait: int = 0,
    fence_set: int = 0,
    min_words: int = 1,
) -> List[int]:
    w = [0x1E, 0, 0, 0]
    _bit_set(w, 0, 6, bool(cc2 & 1))
    _bit_set(w, 0, 14, bool((cc2 >> 1) & 1))
    _bit_set(w, 0, 10, bool(int(op) & 1))
    _bit_set(w, 0, 15, bool((int(op) >> 1) & 1))
    _bit_set(w, 0, 7, bool((int(op) >> 2) & 1))
    _bit_set(w, 0, 8, bool(sf & 1))
    w[1] |= ((sf >> 1) & 0x3) << 4
    _bit_set(w, 0, 9, bool(fence_wait & 1))
    _bit_set(w, 0, 11, bool((fence_wait >> 1) & 1))
    w[0] |= (p0 & 0x3) << 12
    _bit_set(w, 0, 20, bool((p0 >> 2) & 1))
    _bit_set(w, 0, 16, neg0)
    _bit_set(w, 0, 17, neg1)
    _bit_set(w, 0, 18, bool(p1 & 1))
    w[0] |= ((p1 >> 1) & 0x3) << 22
    _bit_set(w, 0, 21, bool(adj & 1))
    _bit_set(w, 0, 19, bool((adj >> 1) & 1))
    w[0] |= ((adj >> 2) & 0x1F) << 24
    w[1] |= (adj >> 7) & 0xF
    w[0] |= (int(cc) & 0x3) << 29
    w[1] |= (fence_set & 0x7) << 6
    return _pack_elide("COND", w, min_words)


def encode_int(
    op: IntOp,
    dst0: Reg,
    src0: Reg,
    src1: Reg = REG_SC0,
    src2: Reg = REG_SC0,
    *,
    dst1: Reg = REG_NONE,
    src3: Reg = REG_SC0,
    alu_mode: IntAluMode = IntAluMode.ALU,
    res_fmt: IntResFmt = IntResFmt.BITS32,
    src0_fmt: IntFmt = IntFmt.U32,
    src1_fmt: IntFmt = IntFmt.U32,
    src2_fmt: IntFmt = IntFmt.U32,
    src3_fmt: IntFmt = IntFmt.U32,
    cc: CC = CC.EXEC_MASK,
    src0_neg: bool = False,
    src1_neg: bool = False,
    src0_abs: bool = False,
    src1_abs: bool = False,
    sat: bool = False,
    fence_wait: int = 0,
    fence_set: int = 0,
) -> List[int]:
    w = [0, 0, 0, 0]
    _vput(w, INT_CC_BITS, CC_SWAPPED_ENC[int(cc)])
    _vput(w, INT_SF_BITS, SF_STD_ENC[2])
    _vput(w, INT_FSET_BITS, fence_set)
    _vput(w, INT_FWAIT_BITS, fence_wait)
    _vput(w, INT_OP_BITS, int(op))
    _vput(w, INT_MOVC_BITS, INT_MOVC_ENC[0])
    _vput(w, INT_ALUMODE_BITS, CC_SWAPPED_ENC[int(alu_mode)])
    _vput(w, INT_RESFMT_BITS, int(res_fmt))
    _bit_set(w, 3, 13, sat)
    _vput(w, INT_S0FMT_BITS, int(src0_fmt))
    _bit_set(w, 2, 29, src0_neg)
    _bit_set(w, 2, 21, src0_abs)
    _vput(w, INT_S1FMT_BITS, INT_S12FMT_ENC[int(src1_fmt)])
    _bit_set(w, 3, 4, src1_neg)
    _bit_set(w, 2, 20, src1_abs)
    _vput(w, INT_S2FMT_BITS, INT_S12FMT_ENC[int(src2_fmt)])
    _vput(w, INT_S3FMT_BITS, INT_S3FMT_ENC[int(src3_fmt)])
    _vput(w, INT_DST0_BITS, _slot_encode(INT_DST0_RANGES, dst0))
    _vput(w, INT_DST1_BITS, _slot_encode(INT_DST1_RANGES, dst1))
    _vput(w, INT_SRC0_BITS, _slot_encode(INT_SRC01_RANGES, src0))
    _vput(w, INT_SRC1_BITS, _slot_encode(INT_SRC01_RANGES, src1))
    _vput(w, INT_SRC2_BITS, _slot_encode(INT_SRC2_RANGES, src2))
    _vput(w, INT_SRC3_BITS, _slot_encode(INT_SRC3_RANGES, src3))
    return _pack_elide("INT", w, 1)


def encode_fop(
    op: FopOp,
    dst0: Reg,
    src0: Reg,
    src1: Reg = REG_SC0,
    src2: Reg = REG_SC0,
    *,
    cc: CC = CC.EXEC_MASK,
    tst_type: int = 0,
    cmp_mode: int = 0,
    sat: bool = False,
    src0_neg: bool = False,
    src0_abs: bool = False,
    src0_flr: bool = False,
    src2_neg: bool = False,
    fence_wait: int = 0,
    fence_set: int = 0,
) -> List[int]:
    w = [1, 0, 0, 0]
    _vput(w, FOP_CC_BITS, CC_SWAPPED_ENC[int(cc)])
    _vput(w, FOP_SF_BITS, SF_FOP_ENC[2])
    _vput(w, FOP_FSET_BITS, fence_set)
    _vput(w, FOP_FWAIT_BITS, fence_wait)
    _vput(w, FOP_OP_BITS, FOP_OP_TO_RAW[int(op)])
    _vput(w, FOP_TST_BITS, FOP_TST_SWAP[FopTest(tst_type)])
    _vput(w, FOP_CMP_BITS, cmp_mode & 3)
    f32_enc = FOP_FMT_SWAP[int(FopFmt.F32)]
    _vput(w, FOP_D0FMT_BITS, f32_enc)
    _vput(w, FOP_S0FMT_BITS, f32_enc)
    _vput(w, FOP_S1FMT_BITS, f32_enc)
    _vput(w, FOP_S2FMT_BITS, f32_enc)
    _bit_set(w, 2, 11, sat)
    _bit_set(w, 1, 28, src0_neg)
    _bit_set(w, 1, 15, src0_abs)
    _bit_set(w, 2, 14, src0_flr)
    _bit_set(w, 2, 6, src2_neg)
    _bit_set(w, 1, 22, True)  # dst1 = NONE
    _vput(w, FOP_DST0_BITS, _slot_encode(FOP_DST0_RANGES, dst0))
    _vput(w, FOP_SRC0_BITS, _slot_encode(FOP_SRC_RANGES, src0))
    _vput(w, FOP_SRC1_BITS, _slot_encode(FOP_SRC_RANGES, src1))
    _vput(w, FOP_SRC2_BITS, _slot_encode(FOP_SRC_RANGES, src2))
    return _pack_elide("FOP", w, 1)


def encode_af32(
    op: Af32Op,
    dst: Reg,
    src: Reg,
    *,
    cc: CC = CC.EXEC_MASK,
    src_abs: bool = False,
    src_neg: bool = False,
    fence_wait: int = 0,
    fence_set: int = 0,
    sf: int = 2,
) -> List[int]:
    w = [0x1A, 0, 0, 0]
    _vput(w, AF32_CC_BITS, CC_SWAPPED_ENC[int(cc)])
    _vput(w, AF32_SF_BITS, SF_STD_ENC[sf])
    _vput(w, AF32_FSET_BITS, fence_set)
    _vput(w, AF32_FWAIT_BITS, fence_wait)
    _vput(w, AF32_DFMT_BITS, 0)  # AF32 F32, not the FOP format code
    _bit_set(w, 1, 3, src_abs)
    _bit_set(w, 1, 8, src_neg)
    _vput(w, AF32_OP_BITS, AF32_OP_TO_RAW[int(op)])
    _vput(w, AF32_DST_BITS, _slot_encode(AF32_RANGES, dst))
    _vput(w, AF32_SRC_BITS, _slot_encode(AF32_RANGES, src))
    return _pack_elide("AF32", w, 1)


def encode_bit06(
    dst0: Reg,
    src0: Reg,
    src1: Reg,
    lut: int,
    *,
    src2: Reg = REG_SC0,
    src3: Reg = REG_SC0,
    sh_c: int = 0,
    cc: CC = CC.EXEC_MASK,
    fence_wait: int = 0,
    fence_set: int = 0,
) -> List[int]:
    w = [0x06, 0, 0, 0]
    _vput(w, BIT06_CC_BITS, int(cc) & 3)
    _vput(w, BIT06_SF_BITS, SF_STD_ENC[2])
    _vput(w, BIT06_FSET_BITS, fence_set)
    _vput(w, BIT06_FWAIT_BITS, fence_wait)
    _vput(w, BIT06_SHC_BITS, sh_c & 7)
    _vput(w, BIT06_LUT_BITS, lut & 0xFFFFFFFF)
    _vput(w, BIT06_DST0_BITS, _slot_encode(INT_DST0_RANGES, dst0))
    _vput(w, BIT06_SRC0_BITS, _slot_encode(INT_SRC01_RANGES, src0))
    _vput(w, BIT06_SRC1_BITS, _slot_encode(INT_SRC01_RANGES, src1))
    _vput(w, BIT06_SRC2_BITS, _slot_encode(BIT_SRC2_RANGES, src2))
    _vput(w, BIT06_SRC3_BITS, _slot_encode(INT_SRC3_RANGES, src3))
    return _pack_elide("BIT_LUT32", w, 1)


def encode_mov(
    dst: Reg,
    src: Reg,
    *,
    conv_fmt: int = 0,
    bst_len: int = 1,
    cc: CC = CC.EXEC_MASK,
    fence_wait: int = 0,
    fence_set: int = 0,
) -> List[int]:
    w = [0x0A, 0, 0, 0]
    _vput(w, MOV_CC_BITS, CC_SWAPPED_ENC[int(cc)])
    _vput(w, MOV_SF_BITS, SF_STD_ENC[2])
    _vput(w, MOV_FSET_BITS, fence_set)
    _vput(w, MOV_FWAIT_BITS, fence_wait)
    _vput(w, MOV_SRC_BITS, _slot_encode(MOV_SRC_RANGES, src))
    _vput(w, MOV_DST_BITS, _slot_encode(MOV_DST_RANGES, dst))
    _vput(w, MOV_IDXADDR_BITS, _slot_encode(MOV_IDXADDR_RANGES, REG_NONE))
    _vput(w, MOV_IDXMOD_BITS, _slot_encode(MOV_IDXMOD_RANGES, Reg(Bank.IMM, 0)))
    _vput(w, MOV_CONVFMT_BITS, _slot_encode(MOV_CONVFMT_RANGES, Reg(Bank.IMM, conv_fmt)))
    _vput(w, MOV_BSTLEN_BITS, _slot_encode(MOV_BSTLEN_RANGES, Reg(Bank.IMM, bst_len)))
    return _pack_elide("MOV", w, 1)


def encode_dma(
    op: DmaOp,
    *,
    addr_base: Reg = REG_NONE,
    addr_off: Reg = REG_NONE,
    data: Reg = REG_NONE,
    dst: Reg = REG_NONE,
    burst_bytes: int = 4,
    atomop: AtomOp = AtomOp.ADD,
    cc: CC = CC.EXEC_MASK,
    sf: int = 0,
    fence_wait: int = 0,
    fence_set: int = 1,
    cache_bypass: bool = False,
    cache_coherent: bool = False,
) -> List[int]:
    if sf < 0 or sf > 5:
        raise ValueError(f"invalid DMA sf={sf} (valid 0..5)")
    w = [0x0E, 0, 0, 0]
    w[0] |= (int(cc) & 0x3) << 6
    w[0] |= (sf & 0x7) << 8
    w[0] |= (fence_set & 0x7) << 11
    w[0] |= (fence_wait & 0x3) << 14
    w[0] |= (int(op) & 0xF) << 16
    w[0] |= (int(atomop) & 0xF) << 21

    d_enc = _slot_encode(DMA_DATA_RANGES, data)
    idx_enc = _slot_encode(DMA_IDX_RANGES, REG_NONE)
    base_enc = _slot_encode(DMA_ADDRBASE_RANGES, addr_base)
    aoff_enc = _slot_encode(DMA_ADDROFF_RANGES, addr_off)
    dst_enc = _slot_encode(DMA_DST_RANGES, dst)
    stride_enc = _slot_encode(DMA_STRIDE_RANGES, Reg(Bank.IMM, 1))
    b_imm = 0 if burst_bytes == 2048 else burst_bytes
    burst_enc = _slot_encode(DMA_STRIDE_RANGES, Reg(Bank.IMM, b_imm))
    ecnt_enc = _slot_encode(DMA_STRIDE_RANGES, Reg(Bank.IMM, 1))
    aux_enc = _slot_encode(DMA_AUX_RANGES, REG_NONE)

    w[0] |= (d_enc & 0x3F) << 25
    w[1] |= (d_enc >> 6) & 0x1F
    w[1] |= (idx_enc & 0x1F) << 5
    w[1] |= (base_enc & 0x3FF) << 10
    w[1] |= (aoff_enc & 0x1FF) << 20
    w[1] |= (dst_enc & 0x3) << 29
    w[2] |= (dst_enc >> 2) & 0x1FF
    w[2] |= (stride_enc & 0xFFF) << 9
    w[2] |= (burst_enc & 0x3FF) << 21
    w[3] |= (burst_enc >> 10) & 0x3
    w[3] |= (ecnt_enc & 0xFFF) << 2
    w[3] |= (aux_enc & 0x3FF) << 16
    _bit_set(w, 3, 26, cache_bypass)
    _bit_set(w, 3, 27, cache_coherent)
    return _pack_elide("DMA", w, 1)


def encode_emi(
    op: EmiOp,
    *,
    src0: Reg = REG_NONE,
    src1: Reg = REG_NONE,
    dst: Reg = REG_NONE,
    cc: CC = CC.EXEC_MASK,
    sf: int = 2,
    fence_set: int = 0,
    fence_wait: int = 0,
    isp_flag: int = 0,
    stream_id: int = 0,
) -> List[int]:
    """Encode an EMI instruction (UVSW vertex emit or ISP feedback/read)."""
    op_i = int(op)
    if op_i < 0 or op_i >= len(EMI_OP_TO_RAW):
        raise ValueError(f"invalid EmiOp={op}")
    # Silicon rule: UVSW_WRITE_EMIT_ENDTASK must execute under CC.EXEC_MASK.
    if op_i == int(EmiOp.UVSW_WRITE_EMIT_ENDTASK) and int(cc) != int(CC.EXEC_MASK):
        raise ValueError("UVSW_WRITE_EMIT_ENDTASK requires cc=CC.EXEC_MASK")
    if sf not in (0, 1, 2):
        raise ValueError(f"invalid sf={sf} (valid 0, 1, 2)")
    w = [0x3A, 0, 0, 0]
    _vput(w, EMI_CC_BITS, int(cc) & 3)
    _vput(w, EMI_SF_BITS, SF_STD_ENC[sf])
    _vput(w, EMI_FSET_BITS, fence_set & 0x7)
    _vput(w, EMI_FWAIT_BITS, fence_wait & 0x3)
    _vput(w, EMI_OP_BITS, EMI_OP_TO_RAW[op_i])
    if op_i < int(EmiOp.ISP_READ_DEPTH):
        _bit_set(w, 1, 8, bool(isp_flag & 1))
    w[1] |= (stream_id & 0x3) << 22
    _vput(w, EMI_SRC0_BITS, _slot_encode(EMI_SRC0_RANGES, src0))
    _vput(w, EMI_SRC1_BITS, _slot_encode(EMI_SRC1_RANGES, src1))
    _vput(w, EMI_DST_BITS, _slot_encode(DMA_ADDROFF_RANGES, dst))
    return _pack_elide("EMI", w, 1)


def encode_smp(
    img_base: Reg,
    smp_base: Reg,
    coord: Reg,
    dst: Reg,
    *,
    lod: Reg = REG_NONE,
    dmn: int = 1,
    lodm: int = 3,
    chan: int = 0,
    sbmode: int = SMP_SB_NONE,
    fcnorm: bool = False,
    int_coords: bool = False,
    wrt: bool = False,
    nncoords: bool = False,
    proj: bool = False,
    pplod: bool = False,
    array: bool = False,
    img_off: Sequence[int] = (0, 0, 0, 0),
    smp_off: Sequence[int] = (0, 0, 0),
    cc: CC = CC.ALWAYS,
    sf: int = 1,
    fence_set: int = 0,
    fence_wait: int = 0,
) -> List[int]:
    """Encode a Volcanic SMP texture sample instruction."""
    if dmn < 0 or dmn > 2:
        raise ValueError(f"invalid SMP dmn={dmn} (Volcanic supports 0=1D, 1=2D, 2=3D)")
    if lodm < 0 or lodm > 3:
        raise ValueError(f"invalid SMP lodm={lodm} (valid 0..3)")
    if sbmode not in SMP_VALID_SB_MODES:
        raise ValueError(f"invalid SMP sbmode={sbmode} (valid {SMP_VALID_SB_MODES})")
    if sf not in (0, 1, 2):
        raise ValueError(f"invalid sf={sf}")
    if len(img_off) != 4 or len(smp_off) != 3:
        raise ValueError("img_off must have 4 elements and smp_off must have 3 elements")
    if coord.bank not in (Bank.TEMP, Bank.VI, Bank.NONE) or dst.bank not in (Bank.TEMP, Bank.VI, Bank.NONE):
        raise ValueError("SMP coord and dst must be TEMP, VI, or NONE")

    w = [0x3E, 0, 0, 0]
    _vput(w, SMP_CC_BITS, CC_SWAPPED_ENC[int(cc)])
    _vput(w, SMP_SF_BITS, SF_STD_ENC[sf])
    _vput(w, SMP_FSET_BITS, fence_set & 0x7)
    _vput(w, SMP_FWAIT_BITS, fence_wait & 0x3)
    _vput(w, SMP_DMN_BITS, dmn)
    _vput(w, SMP_LODM_BITS, lodm)
    _vput(w, SMP_CHAN_BITS, chan & 0x3)
    w[2] |= (sbmode & 0x7) << 18
    _bit_set(w, 1, 30, fcnorm)
    _bit_set(w, 1, 27, int_coords)
    _bit_set(w, 1, 3, wrt)
    _bit_set(w, 2, 25, nncoords)
    _bit_set(w, 2, 14, proj)
    _bit_set(w, 2, 12, pplod)
    _bit_set(w, 2, 1, array)
    _vput(w, SMP_IMG_BITS, _slot_encode(SMP_BASE_RANGES, img_base))
    _vput(w, SMP_SMP_BITS, _slot_encode(SMP_BASE_RANGES, smp_base))
    _vput(w, SMP_DST_BITS, _slot_encode(SMP_TEMP_VI_RANGES, dst))
    _vput(w, SMP_COORD_BITS, _slot_encode(SMP_TEMP_VI_RANGES, coord))
    _vput(w, SMP_LOD_BITS, _slot_encode(SMP_LOD_RANGES, lod))
    _bit_set(w, 2, 9, coord.bank == Bank.VI)
    _bit_set(w, 2, 13, dst.bank == Bank.VI)
    for (wi, b), bit_v in zip(SMP_IMGOFF_BITS, img_off):
        _bit_set(w, wi, b, bool(bit_v))
    for (wi, b), bit_v in zip(SMP_SMPOFF_BITS, smp_off):
        _bit_set(w, wi, b, bool(bit_v))
    return _pack_elide("SMP", w, 3)


def encode_tap(
    dst: Reg,
    img_base: Reg,
    img_off: Reg,
    coord: Reg,
    *,
    oob_pred_en: bool = False,
    dim_flags: int = int(TapDim.DIM_2D),
    cc: CC = CC.ALWAYS,
    sf: int = 2,
    fence_set: int = 0,
    fence_wait: int = 0,
) -> List[int]:
    """Encode a Volcanic TAP (0x3c) texture address calculation instruction."""
    if sf not in (0, 1, 2):
        raise ValueError(f"invalid sf={sf}")
    if dim_flags not in (2, 3, 6, 7):
        raise ValueError(f"invalid TAP dim_flags={dim_flags} (valid 2=2D, 3=2DA/3D, 6=1D, 7=1DA)")
    w = [0x3C, 0, 0, 0]
    _vput(w, TAP_CC_BITS, int(cc) & 3)
    _vput(w, TAP_SF_BITS, SF_STD_ENC[sf])
    _vput(w, TAP_FSET_BITS, fence_set & 0x7)
    _vput(w, TAP_FWAIT_BITS, fence_wait & 0x3)
    _bit_set(w, 1, 5, oob_pred_en)
    _bit_set(w, 0, 17, bool(dim_flags & 1))
    _bit_set(w, 1, 2, bool((dim_flags >> 1) & 1))
    _bit_set(w, 1, 21, bool((dim_flags >> 2) & 1))
    _vput(w, TAP_DST_BITS, _slot_encode(TAP_DST_RANGES, dst))
    _vput(w, TAP_IMG_BITS, _slot_encode(SMP_BASE_RANGES, img_base))
    _vput(w, TAP_IMGOFF_BITS, _slot_encode(TAP_IMGOFF_RANGES, img_off))
    _vput(w, TAP_COORD_BITS, _slot_encode(TAP_COORD_RANGES, coord))
    return _pack_elide("TAP", w, 1)


def is_valid_psb_wr(
    *,
    pout: int,
    wr_mode: int,
    is_64bit: bool,
    src0: Reg,
    src1: Reg = REG_NONE,
    fmt_src0: int = 2,
    fmt_src1: int = 1,
) -> Tuple[bool, Optional[str]]:
    """Validate silicon constraints for ISA_PSB_WR (direct POUTWRITE / EMITPIX)."""
    if pout < 0 or pout > 31:
        return False, f"pout={pout} out of range 0..31"
    if wr_mode < 0 or wr_mode > 3:
        return False, f"wr_mode={wr_mode} out of range 0..3"
    if fmt_src0 < 0 or fmt_src0 > 2 or fmt_src1 < 0 or fmt_src1 > 2:
        return False, f"fmt_src0={fmt_src0}/fmt_src1={fmt_src1} out of range 0..2"
    if is_64bit and (pout & 1) != 0:
        return False, f"64-bit PSB_WR requires even pout index (got pout{pout})"
    if wr_mode == PSB_WR_MODE_DIRECT and (
        src0.bank in (Bank.SLOT, Bank.SC) or src1.bank in (Bank.SLOT, Bank.SC)
    ):
        return (
            False,
            "PSB_WR wr_mode=1 (direct POUTWRITE) forbids SLOT/SC sources on silicon; stage in TEMP",
        )
    return True, None


def encode_psb_wr(
    src0: Reg,
    pout: int,
    *,
    src1: Reg = REG_NONE,
    wr_mode: int = PSB_WR_MODE_DIRECT,
    is_64bit: bool = False,
    end_flag: bool = False,
    emit_tile_done: bool = False,
    fmt_src0: int = 2,
    fmt_src1: int = 1,
    write_mask: int = 2,
    cc: CC = CC.ALWAYS,
    sf: int = 1,
    fence_set: int = 0,
    fence_wait: int = 0,
) -> List[int]:
    """Encode a Volcanic PSB_WR (0x2a) pixel output / EMITPIX instruction."""
    ok, err = is_valid_psb_wr(
        pout=pout,
        wr_mode=wr_mode,
        is_64bit=is_64bit,
        src0=src0,
        src1=src1,
        fmt_src0=fmt_src0,
        fmt_src1=fmt_src1,
    )
    if not ok:
        raise ValueError(err or "invalid PSB_WR")
    if sf not in (0, 1, 2):
        raise ValueError(f"invalid sf={sf}")
    w = [0x2A, 0, 0, 0]
    _vput(w, PSBWR_CC_BITS, int(cc) & 3)
    _vput(w, PSBWR_SF_BITS, SF_STD_ENC[sf])
    _vput(w, PSBWR_FSET_BITS, fence_set & 0x7)
    _vput(w, PSBWR_FWAIT_BITS, fence_wait & 0x3)
    _vput(w, PSBWR_MODE_BITS, wr_mode & 0x3)
    _bit_set(w, 0, 20, is_64bit)
    _bit_set(w, 0, 13, end_flag)
    _bit_set(w, 1, 29, emit_tile_done)
    _vput(w, PSBWR_FMT0_BITS, fmt_src0 & 0x3)
    _vput(w, PSBWR_FMT1_BITS, fmt_src1 & 0x3)
    _vput(w, PSBWR_WMASK_BITS, write_mask & 0x3)
    _vput(w, PSBWR_SRC0_BITS, _slot_encode(EMI_SRC1_RANGES, src0))
    _vput(w, PSBWR_SRC1_BITS, _slot_encode(DMA_AUX_RANGES, src1))
    _vput(w, PSBWR_POUT_BITS, pout & 0x1F)
    return _pack_elide("PSB_WR", w, 1)


def encode_psb_rd(
    dst: Reg,
    pout: int,
    *,
    is_64bit: bool = False,
    cc: CC = CC.EXEC_MASK,
    sf: int = 1,
    fence_set: int = 1,
    fence_wait: int = 0,
) -> List[int]:
    """Encode a Volcanic PSB_RD (0x2c) pixel output readback instruction."""
    if pout < 0 or pout > 31:
        raise ValueError(f"pout={pout} out of range 0..31")
    if is_64bit and (pout & 1) != 0:
        raise ValueError(f"64-bit PSB_RD requires even pout index (got pout{pout})")
    if sf not in (0, 1, 2):
        raise ValueError(f"invalid sf={sf}")
    w = [0x2C, 0, 0, 0]
    w[0] |= (int(cc) & 0x3) << 21
    _vput(w, PSBRD_SF_BITS, SF_STD_ENC[sf])
    _vput(w, PSBRD_FSET_BITS, fence_set & 0x7)
    _vput(w, PSBRD_FWAIT_BITS, fence_wait & 0x3)
    _bit_set(w, 0, 10, is_64bit)
    _vput(w, PSBRD_DST_BITS, _slot_encode(PSBRD_DST_RANGES, dst))
    _vput(w, PSBRD_POUT_BITS, pout & 0x1F)
    return _pack_elide("PSB_RD", w, 1)


def encode_ap(
    op: ApOp,
    lm_off: int,
    *,
    dst: Reg = REG_NONE,
    lm_index: Reg = REG_NONE,
    param: Reg = REG_NONE,
    barrier: bool = False,
    cc: CC = CC.EXEC_MASK,
    fence_set: int = 0,
    fence_wait: int = 0,
) -> List[int]:
    """Encode a CXTP AP (0x28) 32-bit local-memory atomic or workgroup barrier.

    `dst` receives the old value of cs[lm_off + lm_index]. `barrier=True` sets
    barrier_mode=2 and reinit=1, and is defined for ApOp.INC on a counter.
    """
    op = ApOp(op)
    if not 0 <= lm_off <= 1023:
        raise ValueError(f"lm_off={lm_off} out of range 0..1023")
    if (op in (ApOp.INC, ApOp.DEC)) != (param.bank == Bank.NONE):
        raise ValueError(f"AP {op.name} {'takes no' if op in (ApOp.INC, ApOp.DEC) else 'requires a'} param")
    if barrier and op != ApOp.INC:
        raise ValueError("AP workgroup barrier requires ApOp.INC")
    w = [0x28, 0, 0, 0]
    _vput(w, AP_CC_BITS, int(cc) & 3)
    _vput(w, AP_FSET_BITS, fence_set & 0x7)
    _vput(w, AP_FWAIT_BITS, fence_wait & 0x3)
    _vput(w, AP_LM_BITS, lm_off)
    _vput(w, AP_BM_BITS, 2 if barrier else 0)
    _bit_set(w, 0, 7, barrier)
    _vput(w, AP_OP_BITS, int(op))
    _vput(w, AP_DST_BITS, _slot_encode(AP_REG_RANGES, dst))
    _vput(w, AP_INDEX_BITS, _slot_encode(AP_REG_RANGES, lm_index))
    _vput(w, AP_PARAM_BITS, _slot_encode(AP_REG_RANGES, param))
    return _pack_elide("AP", w, 1)


def check_usc_self_wait(inst: DecodedInst) -> Optional[Tuple[str, str]]:
    """
    Detect hardware-forbidden self-wait / desched-fence hazards on a decoded USC instruction.

    Returns `(diag_code, human_message)` or `None` if valid.
    """
    fam = inst.family
    f = inst.fields
    pc = inst.pc
    fw = int(f.get("fence_wait", 0))
    fset = int(f.get("fence_set", 0))
    if "sf" not in f:
        return None
    sf = int(f["sf"])

    if fam == "DMA":
        # Raw 3-bit SF: 0=NONE, 1=D0, 2=D1, 4=W0, 5=W1.
        if sf == 1 and ((fw & 1) != 0 or (fset & 1) != 0):
            return (
                "USC_DESCHED_FENCE_SELF_WAIT",
                f"@{pc} (DMA): D0 self-wait (fence_wait={fw}, fence_set={fset}) is forbidden",
            )
        if sf == 2 and (fw & 2) != 0:
            return (
                "USC_DESCHED_FENCE_SELF_WAIT",
                f"@{pc} (DMA): D1 self-wait (fence_wait={fw}) is forbidden",
            )
        if sf == 4 and (fw & 1) != 0:
            return (
                "USC_WAIT_FENCE_SELF_WAIT",
                f"@{pc} (DMA): W0 self-wait (fence_wait={fw}) is forbidden",
            )
        if sf == 5 and (fw & 2) != 0:
            return (
                "USC_WAIT_FENCE_SELF_WAIT",
                f"@{pc} (DMA): W1 self-wait (fence_wait={fw}) is forbidden",
            )
        return None

    if fam == "COND":
        # Raw 3-bit SF: 4=NONE (elision default), 0=W0, 1=D0, 2=D1, 5=W1.
        if sf == 1 and (fw & 1) != 0:
            return (
                "USC_DESCHED_FENCE_SELF_WAIT",
                f"@{pc} (COND): D0 self-wait (fence_wait={fw}) is forbidden",
            )
        if sf == 2 and (fw & 2) != 0:
            return (
                "USC_DESCHED_FENCE_SELF_WAIT",
                f"@{pc} (COND): D1 self-wait (fence_wait={fw}) is forbidden",
            )
        if sf == 0 and (fw & 1) != 0:
            return (
                "USC_WAIT_FENCE_SELF_WAIT",
                f"@{pc} (COND): W0 self-wait (fence_wait={fw}) is forbidden",
            )
        if sf == 5 and (fw & 2) != 0:
            return (
                "USC_WAIT_FENCE_SELF_WAIT",
                f"@{pc} (COND): W1 self-wait (fence_wait={fw}) is forbidden",
            )
        return None

    # Standard 2-bit canonical SF families: 2=NONE, 1=D0, 0=W0, 3=W1.
    if fam in ("SMP", "TAP"):
        if sf == 1 and ((fw & 1) != 0 or (fset & 1) != 0):
            return (
                "USC_DESCHED_FENCE_SELF_WAIT",
                f"@{pc} ({fam}): D0 with fence_wait={fw} or dfw/fence_set={fset} is a self-wait hang",
            )
    elif fam == "EMI":
        if sf == 1 and (fw & 1) != 0 and int(f.get("op", -1)) != int(EmiOp.UVSW_WRITE_EMIT_ENDTASK):
            return (
                "USC_DESCHED_FENCE_SELF_WAIT",
                f"@{pc} (EMI): D0 self-wait (fence_wait={fw}) is forbidden outside UVSW_WRITE_EMIT_ENDTASK",
            )
    elif fam == "PSB_WR":
        # wr_mode=1 (direct POUTWRITE mov_d0_handoff) legally uses sf=1, fset=1, fw=1.
        if sf == 1 and (fw & 1) != 0 and int(f.get("wr_mode", -1)) != PSB_WR_MODE_DIRECT:
            return (
                "USC_DESCHED_FENCE_SELF_WAIT",
                f"@{pc} (PSB_WR): D0 self-wait (fence_wait={fw}) is forbidden for wr_mode={f.get('wr_mode')}",
            )
    else:
        if sf == 1 and (fw & 1) != 0:
            return (
                "USC_DESCHED_FENCE_SELF_WAIT",
                f"@{pc} ({fam}): D0 self-wait (fence_wait={fw}) is forbidden",
            )

    if sf == 0 and (fw & 1) != 0:
        return (
            "USC_WAIT_FENCE_SELF_WAIT",
            f"@{pc} ({fam}): W0 self-wait (fence_wait={fw}) is forbidden",
        )
    if sf == 3 and (fw & 2) != 0:
        return (
            "USC_WAIT_FENCE_SELF_WAIT",
            f"@{pc} ({fam}): W1 self-wait (fence_wait={fw}) is forbidden",
        )
    return None


def validate_usc_3d_stream(
    words: Sequence[int],
    *,
    require_end: bool = True,
    fbcdc_active: bool = False,
) -> Tuple[bool, List[str]]:
    """
    Validate silicon-verified Volcanic 3D USC sequencing and encoding constraints.

    Checks:
    - Stream frames and decodes cleanly (including CTRL.WOP, SMP, TAP, EMI, PSB_WR/RD).
    - No hardware self-wait hazards (D0/D1/W0/W1) across USC instruction families.
    - PSB_WR constraints: even pout on 64-bit, wr_mode=1 forbids SLOT/SC sources.
    - SMP constraints: dmn in 0..2, sbmode in {1=COEFFS, 3=NONE, 4=RAWDATA}, dfw=0 with D0.
    - TAP constraints: dim_flags in {2=2D, 3=2DA/3D, 6=1D, 7=1DA}.
    - Fragment pixel-output/ISP-feedback must be preceded by CTRL.OLCHK.
    - Pending D0 (SMP/TAP/DMA/PSB_WR/PSB_RD/EMI) must drain before ISA_COND or re-arming PSB_WR D0.
    - Every EOT shader EMITPIX (wr_mode=2/3) must be preceded by its own CTRL.WOP and end with wr_mode=3.
    - Intermediate MRT EMITPIX (wr_mode=2) requires emit_tile_done=1 when FBCDC is active.
    - Tile-buffer DMA.ST in 3D streams must be ordered with DMA.IDF and CTRL.NOP (fence_set=1) before writeout.
    - Vertex shader UVSW must execute under CC.EXEC_MASK for WRITE_EMIT_ENDTASK and never write after ENDTASK.
    """
    insts, decode_errs = decode_stream(words)
    errors = list(decode_errs)
    if not insts and not errors:
        errors.append("empty USC stream")

    saw_olchk = False
    saw_wop = False
    saw_end = False
    uvsw_ended = False
    d0_pending = False
    pending_emitpix_rt = False
    dma_st_needs_idf = False
    dma_st_needs_d0_drain = False

    for inst in insts:
        fam = inst.family
        f = inst.fields
        pc = inst.pc

        self_wait = check_usc_self_wait(inst)
        if self_wait is not None:
            errors.append(self_wait[1])

        if fam == "CTRL":
            op = int(f["op"])
            if op == CtrlOp.OLCHK:
                saw_olchk = True
            elif op == CtrlOp.WOP:
                saw_wop = True
            elif op == CtrlOp.END:
                if dma_st_needs_idf:
                    errors.append(f"@{pc} (CTRL.END): DMA.ST missing trailing DMA.IDF before END")
                    dma_st_needs_idf = False
                if dma_st_needs_d0_drain and saw_olchk:
                    errors.append(f"@{pc} (CTRL.END): DMA.ST/IDF missing CTRL.NOP (fence_set=1) before END")
                    dma_st_needs_d0_drain = False
                saw_end = True
            # Fence drain: CTRL.NOP / END / CTRL with fence_set or fence_wait clears pending D0 handoff
            if (int(f.get("fence_wait", 0)) & 1) or (op == CtrlOp.NOP and (int(f.get("fence_set", 0)) & 1)):
                d0_pending = False
                if op == CtrlOp.NOP and (int(f.get("fence_set", 0)) & 1):
                    dma_st_needs_d0_drain = False
            continue

        if fam == "COND":
            if d0_pending:
                errors.append(f"@{pc} (COND): pending D0 fence must drain before ISA_COND (CND*)")
            if int(f.get("fence_wait", 0)) & 1:
                d0_pending = False
            continue

        if fam == "EMI":
            op = int(f["op"])
            if op in (
                EmiOp.UVSW_WRITE,
                EmiOp.UVSW_EMIT,
                EmiOp.UVSW_ENDTASK,
                EmiOp.UVSW_EMIT_ENDTASK,
                EmiOp.UVSW_CUT,
                EmiOp.UVSW_EMIT_CUT,
                EmiOp.UVSW_WRITE_EMIT_ENDTASK,
            ):
                if uvsw_ended:
                    errors.append(f"@{pc} (EMI): UVSW instruction after UVSW ENDTASK")
                if op == EmiOp.UVSW_WRITE_EMIT_ENDTASK and int(f["cc"]) != int(CC.EXEC_MASK):
                    errors.append(f"@{pc} (EMI): UVSW_WRITE_EMIT_ENDTASK requires CC.EXEC_MASK")
                if op in (EmiOp.UVSW_ENDTASK, EmiOp.UVSW_EMIT_ENDTASK, EmiOp.UVSW_WRITE_EMIT_ENDTASK):
                    uvsw_ended = True
            elif op in (EmiOp.ISP_FEEDBACK_ATST, EmiOp.ISP_FEEDBACK_DEPTH, EmiOp.ISP_FEEDBACK_CFB):
                if not saw_olchk:
                    errors.append(f"@{pc} (EMI): ISP_FEEDBACK requires prior CTRL.OLCHK")
            if int(f.get("fence_wait", 0)) & 1:
                d0_pending = False
            if int(f.get("sf", 2)) == 1 and (int(f.get("fence_set", 0)) & 1):
                d0_pending = True

        elif fam == "DMA":
            op = int(f["op"])
            if int(f.get("sf", 0)) == 1:
                d0_pending = True
            if op == int(DmaOp.ST):
                dma_st_needs_idf = True
                dma_st_needs_d0_drain = True
            elif op == int(DmaOp.IDF):
                dma_st_needs_idf = False
                d0_pending = False

        elif fam == "SMP":
            if int(f["dmn"]) > 2:
                errors.append(f"@{pc} (SMP): invalid dimension dmn={f['dmn']} > 2")
            if int(f["sbmode"]) not in SMP_VALID_SB_MODES:
                errors.append(f"@{pc} (SMP): invalid sbmode={f['sbmode']} (valid {SMP_VALID_SB_MODES})")
            if int(f.get("fence_wait", 0)) & 1:
                d0_pending = False
            if int(f.get("sf", 2)) == 1:
                d0_pending = True

        elif fam == "TAP":
            if int(f["dim_flags"]) not in (2, 3, 6, 7):
                errors.append(f"@{pc} (TAP): invalid dim_flags={f['dim_flags']}")
            if int(f.get("fence_wait", 0)) & 1:
                d0_pending = False
            if int(f.get("sf", 2)) == 1:
                d0_pending = True

        elif fam == "PSB_WR":
            wr_mode = int(f["wr_mode"])
            ok_psb, psb_err = is_valid_psb_wr(
                pout=int(f["pout"]),
                wr_mode=wr_mode,
                is_64bit=bool(f["is_64bit"]),
                src0=f["src0"],  # type: ignore[arg-type]
                src1=f["src1"],  # type: ignore[arg-type]
                fmt_src0=int(f["fmt_src0"]),
                fmt_src1=int(f["fmt_src1"]),
            )
            if not ok_psb and psb_err:
                errors.append(f"@{pc} (PSB_WR): {psb_err}")

            if dma_st_needs_idf:
                errors.append(f"@{pc} (PSB_WR): prior DMA.ST requires DMA.IDF before PSB_WR")
                dma_st_needs_idf = False
            if dma_st_needs_d0_drain and saw_olchk:
                errors.append(f"@{pc} (PSB_WR): prior DMA.ST/IDF requires CTRL.NOP (fence_set=1) before PSB_WR")
                dma_st_needs_d0_drain = False

            if int(f.get("sf", 2)) == 1 and (int(f.get("fence_set", 0)) & 1):
                if d0_pending:
                    errors.append(
                        f"@{pc} (PSB_WR): Desched-Fence D0 still pending; drain D0 before re-arming"
                    )
                d0_pending = True
            elif int(f.get("fence_wait", 0)) & 1:
                d0_pending = False

            if wr_mode == PSB_WR_MODE_DIRECT:
                if not saw_olchk:
                    errors.append(f"@{pc} (PSB_WR): wr_mode=1 direct POUTWRITE requires prior CTRL.OLCHK")
            elif wr_mode == PSB_WR_MODE_EMITPIX_INTERMEDIATE:
                if not saw_wop:
                    errors.append(f"@{pc} (PSB_WR): EMITPIX wr_mode=2 requires prior CTRL.WOP")
                if bool(f["end_flag"]):
                    errors.append(f"@{pc} (PSB_WR): intermediate MRT EMITPIX wr_mode=2 must have end_flag=0")
                if fbcdc_active and not bool(f["emit_tile_done"]):
                    errors.append(f"@{pc} (PSB_WR): FBCDC intermediate MRT EMITPIX wr_mode=2 requires emit_tile_done=1")
                saw_wop = False
                pending_emitpix_rt = True
            elif wr_mode == PSB_WR_MODE_EMITPIX_FINAL:
                if not saw_wop:
                    errors.append(f"@{pc} (PSB_WR): EMITPIX wr_mode=3 requires prior CTRL.WOP")
                if not bool(f["end_flag"]) and not bool(f["emit_tile_done"]):
                    errors.append(f"@{pc} (PSB_WR): final EMITPIX wr_mode=3 requires end_flag=1 or emit_tile_done=1")
                saw_wop = False
                pending_emitpix_rt = False

        elif fam == "PSB_RD":
            if bool(f["is_64bit"]) and (int(f["pout"]) & 1) != 0:
                errors.append(f"@{pc} (PSB_RD): 64-bit PSB_RD requires even pout")
            if int(f.get("fence_wait", 0)) & 1:
                d0_pending = False
            if int(f.get("sf", 2)) == 1 and (int(f.get("fence_set", 0)) & 1):
                d0_pending = True
        else:
            if int(f.get("fence_wait", 0)) & 1:
                d0_pending = False

    if pending_emitpix_rt:
        errors.append("EOT shader emitted intermediate MRT EMITPIX (wr_mode=2) without final wr_mode=3")
    if require_end and insts and not saw_end:
        errors.append("3D USC stream missing trailing CTRL.END")

    return len(errors) == 0, errors


def bytes_to_words(data: bytes) -> List[int]:
    if len(data) % 4 != 0:
        raise ValueError(f"USC binary length {len(data)} is not a multiple of 4 bytes")
    return list(struct.unpack(f"<{len(data) // 4}I", data))


def words_to_bytes(words: Sequence[int]) -> bytes:
    return struct.pack(f"<{len(words)}I", *[int(w) & 0xFFFFFFFF for w in words])
