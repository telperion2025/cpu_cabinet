# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""arm backend for the SOPHIE inline assembler."""
from __future__ import annotations

import math
import re
import struct

from .common import (
    AsmError,
    Assembler,
    _AnyLabels,
    _int_value,
    _read_mem,
    _split_operands,
    _write_mem,
)

# ---------------------------------------------------------------------------
# ARM32 (ARMv6 / ARMv7)
# ---------------------------------------------------------------------------

_ARM_REGS = {("R%d" % i): i for i in range(16)}
_ARM_REGS.update({"SP": 13, "LR": 14, "PC": 15, "FP": 11})
_ARM_SENTINEL = 0xFFFFFFF0
_ARM_COND = {"EQ": 0x0, "NE": 0x1, "CS": 0x2, "HS": 0x2,
             "CC": 0x3, "LO": 0x3, "MI": 0x4, "PL": 0x5,
             "VS": 0x6, "VC": 0x7, "HI": 0x8, "LS": 0x9,
             "GE": 0xA, "LT": 0xB, "GT": 0xC, "LE": 0xD,
             "AL": 0xE}


def _split_cond(mn: str) -> tuple[str, int]:
    u = mn.upper()
    if u in ("B", "BL"):
        return u, 0xE
    if u.startswith("BL") and u[2:] in _ARM_COND:
        return "BL", _ARM_COND[u[2:]]
    if u.startswith("B") and u[1:] in _ARM_COND:
        return "B", _ARM_COND[u[1:]]
    if len(u) > 2 and u[-2:] in _ARM_COND:
        return u[:-2], _ARM_COND[u[-2:]]
    return u, 0xE


def _cond_true(cond: int, f: dict[str, int]) -> bool:
    z, c, n, v = f["z"], f["c"], f["n"], f["v"]
    return bool({
        0x0: z, 0x1: not z, 0x2: c, 0x3: not c,
        0x4: n, 0x5: not n, 0x6: v, 0x7: not v,
        0x8: c and not z, 0x9: (not c) or z,
        0xA: n == v, 0xB: n != v,
        0xC: (not z) and (n == v), 0xD: z or (n != v),
        0xE: True, 0xF: False,
    }[cond])


def _ror(x: int, n: int) -> int:
    n &= 31
    return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF


def _arm_imm(v: int) -> int:
    for rot in range(16):
        rotated = _ror(v, (-2 * rot) & 31)      # ROL(v, 2*rot)
        if rotated <= 0xFF:
            return (rot << 8) | rotated
    raise AsmError("ARM immediate not encodable")


def _arm_reg(x: str) -> int:
    r = _ARM_REGS.get(x.strip().upper())
    if r is None: raise AsmError("bad ARM register %r" % x)
    return r


_ARM_DP = {
    "AND": 0, "EOR": 1, "SUB": 2, "RSB": 3, "ADD": 4, "ADC": 5,
    "SBC": 6, "RSC": 7, "TST": 8, "TEQ": 9, "CMP": 10, "CMN": 11,
    "ORR": 12, "MOV": 13, "BIC": 14, "MVN": 15,
}
_ARM_DP_TEST = {"TST", "TEQ", "CMP", "CMN"}
_ARM_BASES = set(_ARM_DP) | {
    "MUL", "MLA", "MLS", "UMULL", "UMLAL", "SMULL", "SMLAL", "UMAAL",
    "SMULBB", "SMULBT", "SMULTB", "SMULTT",
    "SMLABB", "SMLABT", "SMLATB", "SMLATT",
    "SMLALBB", "SMLALBT", "SMLALTB", "SMLALTT",
    "SMLAWB", "SMLAWT", "SMULWB", "SMULWT",
    "QADD", "QSUB", "QDADD", "QDSUB",
    "SADD16", "SASX", "SSAX", "SSUB16", "SADD8", "SSUB8",
    "QADD16", "QASX", "QSAX", "QSUB16", "QADD8", "QSUB8",
    "SHADD16", "SHASX", "SHSAX", "SHSUB16", "SHADD8", "SHSUB8",
    "UADD16", "UASX", "USAX", "USUB16", "UADD8", "USUB8",
    "UQADD16", "UQASX", "UQSAX", "UQSUB16", "UQADD8", "UQSUB8",
    "UHADD16", "UHASX", "UHSAX", "UHSUB16", "UHADD8", "UHSUB8",
    "SEL", "PKHBT", "PKHTB",
    "SXTB", "SXTH", "SXTB16", "UXTB", "UXTH", "UXTB16",
    "SXTAB", "SXTAH", "SXTAB16", "UXTAB", "UXTAH", "UXTAB16",
    "WFI", "WFE", "SEV", "YIELD", "DMB", "DSB", "ISB", "CLREX",
    "SBFX", "UBFX", "BFI", "BFC", "SSAT", "USAT", "SSAT16", "USAT16",
    "SMUAD", "SMUADX", "SMUSD", "SMUSDX",
    "SMLAD", "SMLADX", "SMLSD", "SMLSDX",
    "SMLALD", "SMLALDX", "SMLSLD", "SMLSLDX",
    "SMMUL", "SMMULR", "SMMLA", "SMMLAR", "SMMLS", "SMMLSR",
    "USAD8", "USADA8",
    "LDREX", "STREX", "LDREXB", "STREXB", "LDREXH", "STREXH",
    "LDREXD", "STREXD", "PLD",
    "LDRD", "STRD",
    "LDR", "STR", "LDRB", "STRB", "LDRH", "STRH", "LDRSB", "LDRSH",
    "LDM", "LDMIA", "LDMIB", "LDMDA", "LDMDB",
    "LDMFD", "LDMED", "LDMFA", "LDMEA",
    "STM", "STMIA", "STMIB", "STMDA", "STMDB",
    "STMFD", "STMED", "STMFA", "STMEA",
    "LSL", "LSR", "ASR", "ROR",
    "B", "BL", "BX", "BLX", "MRS", "MSR", "SWI", "SVC", "BKPT",
    "SWP", "SWPB", "CLZ", "REV", "REV16", "REVSH", "RBIT",
    "UDIV", "SDIV", "MOVW", "MOVT", "NOP", "RET", "ADR",
}
_ARM_SHIFT = {"LSL": 0, "LSR": 1, "ASR": 2, "ROR": 3}
_ARM_ARCH_RANK = {"ARMv%d" % i: i for i in range(1, 8)}
_ARM_MODES = {0x10: "USR", 0x11: "FIQ", 0x12: "IRQ", 0x13: "SVC",
              0x17: "ABT", 0x1B: "UND", 0x1F: "SYS"}
_ARM_MIN = {
    "MUL": 2, "MLA": 2, "SWP": 2, "SWPB": 2,
    "UMULL": 3, "UMLAL": 3, "SMULL": 3, "SMLAL": 3,
    "MRS": 3, "MSR": 3,
    "LDRH": 4, "STRH": 4, "LDRSB": 4, "LDRSH": 4, "BX": 4,
    "BLX": 5, "CLZ": 5, "BKPT": 5,
    "LDRD": 5, "STRD": 5, "QADD": 5, "QSUB": 5, "QDADD": 5, "QDSUB": 5,
    "SMULBB": 5, "SMULBT": 5, "SMULTB": 5, "SMULTT": 5,
    "SMLABB": 5, "SMLABT": 5, "SMLATB": 5, "SMLATT": 5,
    "SMLALBB": 5, "SMLALBT": 5, "SMLALTB": 5, "SMLALTT": 5,
    "SMLAWB": 5, "SMLAWT": 5, "SMULWB": 5, "SMULWT": 5,
    "SADD16": 6, "SASX": 6, "SSAX": 6, "SSUB16": 6,
    "SADD8": 6, "SSUB8": 6, "QADD16": 6, "QASX": 6, "QSAX": 6,
    "QSUB16": 6, "QADD8": 6, "QSUB8": 6,
    "SHADD16": 6, "SHASX": 6, "SHSAX": 6, "SHSUB16": 6,
    "SHADD8": 6, "SHSUB8": 6,
    "UADD16": 6, "UASX": 6, "USAX": 6, "USUB16": 6,
    "UADD8": 6, "USUB8": 6, "UQADD16": 6, "UQASX": 6,
    "UQSAX": 6, "UQSUB16": 6, "UQADD8": 6, "UQSUB8": 6,
    "UHADD16": 6, "UHASX": 6, "UHSAX": 6, "UHSUB16": 6,
    "UHADD8": 6, "UHSUB8": 6, "SEL": 6, "PKHBT": 6, "PKHTB": 6,
    "SXTB": 6, "SXTH": 6, "SXTB16": 6, "UXTB": 6, "UXTH": 6,
    "UXTB16": 6, "SXTAB": 6, "SXTAH": 6, "SXTAB16": 6,
    "UXTAB": 6, "UXTAH": 6, "UXTAB16": 6,
    "WFI": 6, "WFE": 6, "SEV": 6, "YIELD": 6,
    "DMB": 7, "DSB": 7, "ISB": 7, "CLREX": 7,
    "SBFX": 7, "UBFX": 7, "BFI": 7, "BFC": 7,
    "SSAT": 6, "USAT": 6, "SSAT16": 6, "USAT16": 6,
    "SMUAD": 6, "SMUADX": 6, "SMUSD": 6, "SMUSDX": 6,
    "SMLAD": 6, "SMLADX": 6, "SMLSD": 6, "SMLSDX": 6,
    "SMLALD": 6, "SMLALDX": 6, "SMLSLD": 6, "SMLSLDX": 6,
    "SMMUL": 6, "SMMULR": 6, "SMMLA": 6, "SMMLAR": 6,
    "SMMLS": 6, "SMMLSR": 6, "USAD8": 6, "USADA8": 6,
    "LDREX": 7, "STREX": 7, "LDREXB": 7, "STREXB": 7,
    "LDREXH": 7, "STREXH": 7, "LDREXD": 7, "STREXD": 7,
    "PLD": 5,
    "MLS": 6, "UMAAL": 6, "REV": 6, "REV16": 6, "REVSH": 6,
    "UDIV": 7, "SDIV": 7, "MOVW": 7, "MOVT": 7, "RBIT": 7,
}


_SIMD_PREFIX = {
    "S": (1, True, False, False),
    "Q": (2, True, True, False),
    "SH": (3, True, False, True),
    "U": (5, False, False, False),
    "UQ": (6, False, True, False),
    "UH": (7, False, False, True),
}
_SIMD_MAIN = {
    "ADD16": (0, 16, 0),
    "ASX": (1, 16, 1),
    "SAX": (2, 16, 2),
    "SUB16": (3, 16, 3),
    "ADD8": (4, 8, 0),
    "SUB8": (7, 8, 3),
}
_ARM_MEDIA: dict[str, tuple[int, int, int, bool, bool, bool, int]] = {}
for _prefix, (_op1, _signed, _sat, _half) in _SIMD_PREFIX.items():
    for _main, (_op2, _size, _mode) in _SIMD_MAIN.items():
        if _size == 8 and _main not in ("ADD8", "SUB8"):
            continue
        _ARM_MEDIA[_prefix + _main] = (
            _op1, _op2, _size, _signed, _sat, _half, _mode)

_ARM_EXTEND = {
    "SXTB": (0x06A00070, False),
    "SXTH": (0x06B00070, False),
    "SXTB16": (0x06800070, False),
    "UXTB": (0x06E00070, False),
    "UXTH": (0x06F00070, False),
    "UXTB16": (0x06C00070, False),
    "SXTAB": (0x06A00070, True),
    "SXTAH": (0x06B00070, True),
    "SXTAB16": (0x06800070, True),
    "UXTAB": (0x06E00070, True),
    "UXTAH": (0x06F00070, True),
    "UXTAB16": (0x06C00070, True),
}

_ARM_HALF_MUL = {
    "SMULBB", "SMULBT", "SMULTB", "SMULTT",
    "SMLABB", "SMLABT", "SMLATB", "SMLATT",
    "SMLALBB", "SMLALBT", "SMLALTB", "SMLALTT",
    "SMLAWB", "SMLAWT", "SMULWB", "SMULWT",
}

_ARM_BARRIER_OPT = {
    "SY": 0xF, "ST": 0xE, "ISH": 0xB, "ISHST": 0xA,
    "NSH": 0x7, "NSHST": 0x6, "OSH": 0x3, "OSHST": 0x2,
}


def _split_arm32(mn: str) -> tuple[str, int, bool]:
    u = mn.upper()
    if u in _ARM_BASES:
        return u, 0xE, False
    if u.endswith("S"):
        rest = u[:-1]
        if rest in _ARM_BASES:
            return rest, 0xE, True
        if len(rest) > 2 and rest[-2:] in _ARM_COND and \
                rest[:-2] in _ARM_BASES:
            return rest[:-2], _ARM_COND[rest[-2:]], True
    if len(u) > 2 and u[-2:] in _ARM_COND and u[:-2] in _ARM_BASES:
        return u[:-2], _ARM_COND[u[-2:]], False
    return u, 0xE, False


def _parse_shift(text: str, labels: dict[str, int]) -> tuple[int, int | str | None]:
    t = text.strip()
    if t.upper() == "RRX":
        return 3, None
    m = re.fullmatch(r"(LSL|LSR|ASR|ROR)\s*(#?)\s*(.+)", t, re.I)
    if not m:
        raise AsmError("bad ARM shift %r" % text)
    typ = _ARM_SHIFT[m.group(1).upper()]
    amount = m.group(3).strip()
    if m.group(2) == "#" or amount.startswith("#"):
        return typ, _int_value(amount, labels) & 0xFF
    return typ, amount.upper()


def _encode_op2(ops: list[str], idx: int,
                labels: dict[str, int]) -> tuple[int, int]:
    text = ops[idx].strip()
    if text.startswith("#"):
        return 1, _arm_imm(_int_value(text, labels) & 0xFFFFFFFF)
    rm = _arm_reg(text)
    if len(ops) > idx + 1:
        typ, amount = _parse_shift(ops[idx + 1], labels)
        if amount is None:
            return 0, (3 << 5) | rm
        if isinstance(amount, int):
            return 0, ((amount & 31) << 7) | (typ << 5) | rm
        rs = _arm_reg(amount)
        return 0, (rs << 8) | (typ << 5) | (1 << 4) | rm
    return 0, rm


def _parse_mem32(ops: list[str], mem_idx: int, labels: dict[str, int]
                 ) -> tuple[int, int | None, int,
                        tuple[int, int | str | None] | None,
                        bool, bool, bool]:
    text = ops[mem_idx].strip()
    post = len(ops) > mem_idx + 1
    writeback = False
    if text.endswith("!"):
        writeback = True
        text = text[:-1].strip()
    if not text.startswith("[") or "]" not in text:
        raise AsmError("bad ARM memory operand %r" % text)
    close = text.index("]")
    inner = text[1:close]
    if text[close + 1:].strip():
        raise AsmError("bad ARM memory operand %r" % text)
    parts = _split_operands(inner)
    rn = _arm_reg(parts[0])
    up = True
    offset = 0
    rm: int | None = None
    shift: tuple[int, int | str | None] | None = None
    pre = not post
    if post:
        off_text = ops[mem_idx + 1].strip()
        if off_text.startswith("#"):
            offset = _int_value(off_text, labels)
            if offset < 0:
                up = False
                offset = -offset
        else:
            if off_text.startswith("-"):
                up = False
                off_text = off_text[1:].strip()
            elif off_text.startswith("+"):
                off_text = off_text[1:].strip()
            rm = _arm_reg(off_text)
            if len(ops) > mem_idx + 2:
                shift = _parse_shift(ops[mem_idx + 2], labels)
    elif len(parts) > 1:
        off_text = parts[1].strip()
        if off_text.startswith("#"):
            offset = _int_value(off_text, labels)
            if offset < 0:
                up = False
                offset = -offset
        else:
            if off_text.startswith("-"):
                up = False
                off_text = off_text[1:].strip()
            elif off_text.startswith("+"):
                off_text = off_text[1:].strip()
            rm = _arm_reg(off_text)
            if len(parts) > 2:
                shift = _parse_shift(parts[2], labels)
    return rn, rm, offset, shift, pre, up, writeback


def _parse_reglist(spec: str) -> tuple[int, bool]:
    text = spec.strip()
    s_bit = False
    if text.endswith("^"):
        s_bit = True
        text = text[:-1].strip()
    if not text.startswith("{") or not text.endswith("}"):
        raise AsmError("bad ARM register list")
    mask = 0
    for item in text[1:-1].split(","):
        part = item.strip().upper()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            ra, rb = _arm_reg(a), _arm_reg(b)
            for rr in range(ra, rb + 1):
                mask |= 1 << rr
        else:
            mask |= 1 << _arm_reg(part)
    return mask, s_bit


def _reg_offset_bits(rm: int,
                     shift: tuple[int, int | str | None] | None,
                     labels: dict[str, int]) -> int:
    if shift is None:
        return rm
    typ, amount = shift
    if amount is None or isinstance(amount, str):
        raise AsmError("ARM load/store register offset needs an immediate shift")
    return ((amount & 31) << 7) | (typ << 5) | rm


class AsmARM32(Assembler):
    arch = "ARMv7"

    def _size(self, mn: str, ops: list[str]) -> int:
        base, _cond, _s = _split_arm32(mn)
        if base == "ADR":
            return 4
        return len(self._encode(mn, ops, 0, _AnyLabels()))

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        base, cond, sflag = _split_arm32(mn)
        sizing = isinstance(labels, _AnyLabels)
        rank = _ARM_ARCH_RANK.get(self.arch, 7)
        if rank < _ARM_MIN.get(base, 1):
            raise AsmError("%s is not available on %s" % (base, self.arch))

        def val(x: str) -> int:
            return _int_value(x, labels)

        if base == "NOP":
            word = 0xE1A00000
        elif base == "RET":
            word = 0xE1A0F00E if rank < 4 else 0xE12FFF1E
        elif base == "BX":
            word = 0x012FFF10 | _arm_reg(ops[0])
        elif base == "BLX":
            op = ops[0].strip()
            if op.upper() in _ARM_REGS:
                word = 0x012FFF30 | _arm_reg(op)
            else:
                delta = val(op) - (pc + 8)
                if delta & 1:
                    raise AsmError("ARM BLX target must be halfword aligned")
                if not sizing and not -(1 << 25) <= delta < (1 << 25):
                    raise AsmError("ARM BLX branch out of range")
                cond = 0xF
                h = (delta >> 1) & 1
                word = 0xFA000000 | (h << 24) | ((delta >> 2) & 0xFFFFFF)
        elif base in ("B", "BL"):
            delta = val(ops[0]) - (pc + 8)
            if not sizing and not -(1 << 25) <= delta < (1 << 25):
                raise AsmError("ARM branch out of range")
            word = (0x0A000000 | (0x01000000 if base == "BL" else 0) |
                    ((delta >> 2) & 0xFFFFFF))
        elif base == "ADR":
            rd = _arm_reg(ops[0])
            delta = val(ops[1]) - (pc + 8)
            opcode = 4 if delta >= 0 else 2
            word = (opcode << 21) | (15 << 16) | (rd << 12) | (1 << 25) | \
                _arm_imm(abs(delta) & 0xFFFFFFFF)
        elif base in ("LSL", "LSR", "ASR", "ROR"):
            rd = _arm_reg(ops[0])
            rm = _arm_reg(ops[1])
            amount = val(ops[2]) & 0x1F
            word = (0x01A00000 | (int(sflag) << 20) | (rd << 12) |
                    ((amount & 31) << 7) | (_ARM_SHIFT[base] << 5) | rm)
        elif base in ("QADD", "QSUB", "QDADD", "QDSUB"):
            rd = _arm_reg(ops[0])
            rm = _arm_reg(ops[1])
            rn = _arm_reg(ops[2])
            opb = {"QADD": 0x01000050, "QSUB": 0x01200050,
                   "QDADD": 0x01400050, "QDSUB": 0x01600050}[base]
            word = opb | (rn << 16) | (rd << 12) | rm
        elif base in _ARM_HALF_MUL:
            if base.startswith("SMLAL"):
                group = 4
                suffix = base[5:]
            elif base.startswith("SMLAW"):
                group = 2
                suffix = base[5:]
            elif base.startswith("SMULW"):
                group = 2
                suffix = base[5:]
            elif base.startswith("SMLA"):
                group = 0
                suffix = base[4:]
            else:
                group = 6
                suffix = base[4:]
            if len(suffix) == 2 and suffix in ("BB", "BT", "TB", "TT"):
                x = 0 if suffix[0] == "B" else 1
                y = 0 if suffix[1] == "B" else 1
            elif len(suffix) == 1 and suffix in ("B", "T"):
                x = 0
                y = 0 if suffix[0] == "B" else 1
            else:
                raise AsmError("bad ARM halfword multiply %s" % base)
            opb = 0x01000080 | (group << 20)
            if base.startswith(("SMLAW", "SMULW")):
                opb |= y << 6
                if base.startswith("SMULW"):
                    opb |= 1 << 5
            else:
                opb |= (y << 6) | (x << 5)
            if base.startswith("SMUL"):
                rd = _arm_reg(ops[0])
                rm = _arm_reg(ops[1])
                rs = _arm_reg(ops[2])
                word = opb | (rd << 12) | (rs << 8) | rm
            elif base.startswith("SMLAL"):
                rdlo = _arm_reg(ops[0])
                rdhi = _arm_reg(ops[1])
                rm = _arm_reg(ops[2])
                rs = _arm_reg(ops[3])
                word = opb | (rdhi << 16) | (rdlo << 12) | (rs << 8) | rm
            else:
                rd = _arm_reg(ops[0])
                rm = _arm_reg(ops[1])
                rs = _arm_reg(ops[2])
                ra = _arm_reg(ops[3])
                word = opb | (ra << 16) | (rd << 12) | (rs << 8) | rm
        elif base in ("LDRD", "STRD"):
            rd = _arm_reg(ops[0])
            rd2 = _arm_reg(ops[1])
            if rd & 1 or rd == 14 or rd2 != ((rd + 1) & 0xF):
                raise AsmError("ARM LDRD/STRD needs an even register pair")
            rn, mem_rm, mem_offset, _mem_shift, pre, up, wb = \
                _parse_mem32(ops, 2, labels)
            P = 1 if pre else 0
            U = 1 if up else 0
            W = 1 if (pre and wb) else 0
            if mem_rm is None:
                if mem_offset % 4 or mem_offset > 0x3FF:
                    raise AsmError("ARM LDRD/STRD offset out of range")
                I = 1
                off8 = mem_offset >> 2
                hi = (off8 >> 4) & 0xF
                lo = off8 & 0xF
            else:
                I = 0
                hi = 0
                lo = mem_rm
            op2 = 0xD if base == "LDRD" else 0xF
            word = ((P << 24) | (U << 23) | (I << 22) | (W << 21) |
                    (rn << 16) | (rd << 12) | (hi << 8) | (op2 << 4) | lo)
        elif base in _ARM_MEDIA:
            op1, op2, _size, _signed, _sat, _half, _mode = _ARM_MEDIA[base]
            rd = _arm_reg(ops[0])
            rn = _arm_reg(ops[1])
            rm = _arm_reg(ops[2])
            word = (0x06000000 | (op1 << 20) | (rn << 16) | (rd << 12) |
                    (0xF << 8) | (op2 << 5) | (1 << 4) | rm)
        elif base == "SEL":
            rd = _arm_reg(ops[0])
            rn = _arm_reg(ops[1])
            rm = _arm_reg(ops[2])
            word = 0x068000B0 | (rn << 16) | (rd << 12) | rm
        elif base in ("PKHBT", "PKHTB"):
            rd = _arm_reg(ops[0])
            rn = _arm_reg(ops[1])
            rm = _arm_reg(ops[2])
            shift = 0
            if len(ops) > 3:
                m = re.fullmatch(r"(LSL|ASR)\s*#?\s*(\d+)", ops[3], re.I)
                if not m:
                    raise AsmError("bad ARM PKH shift")
                shift = int(m.group(2))
            if base == "PKHBT":
                if not 0 <= shift <= 31:
                    raise AsmError("bad ARM PKHBT shift")
                opb = 0x06800010
            else:
                if shift == 32:
                    shift = 0
                if not 0 <= shift <= 31:
                    raise AsmError("bad ARM PKHTB shift")
                opb = 0x06800050
            word = opb | (rn << 16) | (rd << 12) | \
                ((shift & 0x1F) << 7) | rm
        elif base in _ARM_EXTEND:
            baseval, addform = _ARM_EXTEND[base]
            if addform:
                rd = _arm_reg(ops[0])
                rn = _arm_reg(ops[1])
                rm = _arm_reg(ops[2])
                shift_idx = 3
            else:
                rd = _arm_reg(ops[0])
                rn = 15
                rm = _arm_reg(ops[1])
                shift_idx = 2
            rot = 0
            if len(ops) > shift_idx:
                m = re.fullmatch(r"ROR\s*#?\s*(\d+)",
                                 ops[shift_idx], re.I)
                if not m:
                    raise AsmError("bad ARM extend rotation")
                amount = int(m.group(1))
                if amount % 8 or amount > 24:
                    raise AsmError("bad ARM extend rotation")
                rot = amount // 8
            word = baseval | (rn << 16) | (rd << 12) | (rot << 10) | rm
        elif base in ("WFI", "WFE", "SEV", "YIELD"):
            word = {"WFI": 0xE320F003, "WFE": 0xE320F002,
                    "SEV": 0xE320F004, "YIELD": 0xE320F001}[base]
            cond = 0xE
        elif base in ("DMB", "DSB", "ISB"):
            option = 0xF
            if ops:
                opt = ops[0].strip().upper()
                if opt:
                    if opt not in _ARM_BARRIER_OPT:
                        raise AsmError("bad ARM barrier option")
                    option = _ARM_BARRIER_OPT[opt]
            word = {"DMB": 0xF57FF050, "DSB": 0xF57FF040,
                    "ISB": 0xF57FF060}[base] | option
            cond = 0xF
        elif base == "CLREX":
            word = 0xF57FF01F
            cond = 0xF
        elif base in ("SBFX", "UBFX", "BFI", "BFC"):
            rd = _arm_reg(ops[0])
            if base in ("SBFX", "UBFX"):
                rn = _arm_reg(ops[1])
                lsb = val(ops[2]) & 0x1F
                width = val(ops[3])
                if not 1 <= width <= 32 - lsb:
                    raise AsmError("bad ARM bit-field width")
                opb = 0x07A00050 if base == "SBFX" else 0x07E00050
                word = opb | (((width - 1) & 0x1F) << 16) | \
                    (rd << 12) | (lsb << 7) | rn
            else:
                if base == "BFI":
                    rn = _arm_reg(ops[1])
                    lsb = val(ops[2]) & 0x1F
                    width = val(ops[3])
                else:
                    rn = 15
                    lsb = val(ops[1]) & 0x1F
                    width = val(ops[2])
                if not 1 <= width <= 32 - lsb:
                    raise AsmError("bad ARM bit-field width")
                msb = lsb + width - 1
                word = 0x07C00010 | ((msb & 0x1F) << 16) | \
                    (rd << 12) | (lsb << 7) | rn
        elif base in ("SSAT", "USAT"):
            rd = _arm_reg(ops[0])
            sat = val(ops[1])
            rm = _arm_reg(ops[2])
            shift = 0
            asr = False
            if len(ops) > 3:
                m = re.fullmatch(r"(LSL|ASR)\s*#?\s*(\d+)", ops[3], re.I)
                if not m:
                    raise AsmError("bad ARM saturate shift")
                shift = int(m.group(2))
                asr = m.group(1).upper() == "ASR"
                if asr and shift == 32:
                    shift = 0
                if not 0 <= shift <= 31:
                    raise AsmError("bad ARM saturate shift")
            if base == "SSAT":
                if not 1 <= sat <= 32:
                    raise AsmError("bad ARM SSAT width")
                field = (sat - 1) & 0x1F
                opb = 0x06A00010 | (0x40 if asr else 0)
            else:
                if not 0 <= sat <= 31:
                    raise AsmError("bad ARM USAT width")
                field = sat & 0x1F
                opb = 0x06E00010 | (0x40 if asr else 0)
            word = opb | (field << 16) | (rd << 12) | \
                ((shift & 0x1F) << 7) | rm
        elif base in ("SSAT16", "USAT16"):
            rd = _arm_reg(ops[0])
            sat = val(ops[1])
            rm = _arm_reg(ops[2])
            if base == "SSAT16":
                if not 1 <= sat <= 16:
                    raise AsmError("bad ARM SSAT16 width")
                field = (sat - 1) & 0xF
                opb = 0x06A00F30
            else:
                if not 0 <= sat <= 15:
                    raise AsmError("bad ARM USAT16 width")
                field = sat & 0xF
                opb = 0x06E00F30
            word = opb | (field << 16) | (rd << 12) | rm
        elif base in ("SMUAD", "SMUADX", "SMUSD", "SMUSDX"):
            rd = _arm_reg(ops[0])
            rm = _arm_reg(ops[1])
            rs = _arm_reg(ops[2])
            opb = 0x0700F010 if base.startswith("SMUAD") else 0x0700F050
            if base.endswith("X"):
                opb |= 0x20
            word = opb | (rd << 16) | (rs << 8) | rm
        elif base in ("SMLAD", "SMLADX", "SMLSD", "SMLSDX"):
            rd = _arm_reg(ops[0])
            rm = _arm_reg(ops[1])
            rs = _arm_reg(ops[2])
            ra = _arm_reg(ops[3])
            opb = 0x07000010 if base.startswith("SMLAD") else 0x07000050
            if base.endswith("X"):
                opb |= 0x20
            word = opb | (rd << 16) | (ra << 12) | (rs << 8) | rm
        elif base in ("SMLALD", "SMLALDX", "SMLSLD", "SMLSLDX"):
            rdlo = _arm_reg(ops[0])
            rdhi = _arm_reg(ops[1])
            rm = _arm_reg(ops[2])
            rs = _arm_reg(ops[3])
            opb = 0x07400010 if base.startswith("SMLALD") else 0x07400050
            if base.endswith("X"):
                opb |= 0x20
            word = opb | (rdhi << 16) | (rdlo << 12) | (rs << 8) | rm
        elif base in ("SMMUL", "SMMULR", "SMMLA", "SMMLAR",
                      "SMMLS", "SMMLSR"):
            rd = _arm_reg(ops[0])
            rm = _arm_reg(ops[1])
            rs = _arm_reg(ops[2])
            if base.startswith("SMMUL"):
                opb = 0x0750F010
                ra = 0
            elif base.startswith("SMMLA"):
                opb = 0x07500010
                ra = _arm_reg(ops[3])
            else:
                opb = 0x075000D0
                ra = _arm_reg(ops[3])
            if base.endswith("R"):
                opb |= 0x20
            word = opb | (rd << 16) | (ra << 12) | (rs << 8) | rm
        elif base in ("USAD8", "USADA8"):
            rd = _arm_reg(ops[0])
            rm = _arm_reg(ops[1])
            rs = _arm_reg(ops[2])
            if base == "USAD8":
                word = 0x0780F010 | (rd << 16) | (rs << 8) | rm
            else:
                ra = _arm_reg(ops[3])
                word = 0x07800010 | (rd << 16) | (ra << 12) | \
                    (rs << 8) | rm
        elif base in ("LDREX", "LDREXB", "LDREXH", "LDREXD"):
            rd = _arm_reg(ops[0])
            m = re.fullmatch(r"\[\s*(R(?:1[0-5]|\d)|SP)\s*\]",
                             ops[1].strip(), re.I)
            if not m:
                raise AsmError("bad ARM exclusive address")
            rn = _arm_reg(m.group(1))
            opb = {"LDREX": 0x01900F9F, "LDREXB": 0x01D00F9F,
                   "LDREXH": 0x01F00F9F, "LDREXD": 0x01B00F9F}[base]
            word = opb | (rn << 16) | (rd << 12)
        elif base in ("STREX", "STREXB", "STREXH", "STREXD"):
            rd = _arm_reg(ops[0])
            rm = _arm_reg(ops[1])
            m = re.fullmatch(r"\[\s*(R(?:1[0-5]|\d)|SP)\s*\]",
                             ops[2].strip(), re.I)
            if not m:
                raise AsmError("bad ARM exclusive address")
            rn = _arm_reg(m.group(1))
            opb = {"STREX": 0x01800F90, "STREXB": 0x01C00F90,
                   "STREXH": 0x01E00F90, "STREXD": 0x01A00F90}[base]
            word = opb | (rn << 16) | (rd << 12) | rm
        elif base == "PLD":
            rn, mem_rm, mem_offset, _mem_shift, pre, up, wb = \
                _parse_mem32(ops, 0, labels)
            if mem_rm is not None or not pre or wb or mem_offset > 0xFFF:
                raise AsmError("bad ARM PLD address")
            word = 0xF550F000 | ((1 if up else 0) << 23) | \
                (rn << 16) | mem_offset
            cond = 0xF
        elif base in _ARM_DP:
            opcode = _ARM_DP[base]
            if base in ("MOV", "MVN"):
                rd = _arm_reg(ops[0])
                rn = 0
                op2_idx = 1
            elif base in _ARM_DP_TEST:
                rn = _arm_reg(ops[0])
                rd = 0
                op2_idx = 1
            else:
                rd = _arm_reg(ops[0])
                rn = _arm_reg(ops[1])
                op2_idx = 2
            imm, op2 = _encode_op2(ops, op2_idx, labels)
            s = 1 if (sflag or base in _ARM_DP_TEST) else 0
            word = (opcode << 21) | (s << 20) | (rn << 16) | (rd << 12) | \
                (imm << 25) | op2
        elif base in ("MUL", "MLA", "MLS"):
            rd = _arm_reg(ops[0])
            rm = _arm_reg(ops[1])
            rs = _arm_reg(ops[2])
            if base == "MUL":
                word = 0x00000090 | (int(sflag) << 20) | (rd << 16) | \
                    (rs << 8) | rm
            else:
                rn = _arm_reg(ops[3])
                opb = 0x00200090 if base == "MLA" else 0x00600090
                word = opb | (int(sflag) << 20) | (rd << 16) | \
                    (rn << 12) | (rs << 8) | rm
        elif base in ("UMULL", "UMLAL", "SMULL", "SMLAL", "UMAAL"):
            rdlo = _arm_reg(ops[0])
            rdhi = _arm_reg(ops[1])
            rm = _arm_reg(ops[2])
            rs = _arm_reg(ops[3])
            opb = {"UMULL": 0x00800090, "UMLAL": 0x00A00090,
                   "SMULL": 0x00C00090, "SMLAL": 0x00E00090,
                   "UMAAL": 0x00400090}[base]
            word = opb | (int(sflag and base != "UMAAL") << 20) | \
                (rdhi << 16) | (rdlo << 12) | (rs << 8) | rm
        elif base in ("LDR", "STR", "LDRB", "STRB"):
            rd = _arm_reg(ops[0])
            literal = not ops[1].strip().startswith("[")
            if literal:
                if base not in ("LDR", "LDRB"):
                    raise AsmError("ARM literal store is not supported")
                delta = val(ops[1]) - (pc + 8)
                if not sizing and delta & 3:
                    raise AsmError("ARM literal load must be word aligned")
                up = delta >= 0
                mem_offset = abs(delta)
                limit = 0xFFF
                if not sizing and mem_offset > limit:
                    raise AsmError("ARM literal load out of range")
                rn = 15
                pre = True
                wb = False
                mem_rm = None
                mem_shift = None
            else:
                rn, mem_rm, mem_offset, mem_shift, pre, up, wb = \
                    _parse_mem32(ops, 1, labels)
            P = 1 if pre else 0
            U = 1 if up else 0
            B = 1 if base in ("LDRB", "STRB") else 0
            L = 1 if base in ("LDR", "LDRB") else 0
            W = 1 if (pre and wb) else 0
            if mem_rm is None:
                limit = 0xFFF
                if not (literal and sizing) and \
                        not 0 <= mem_offset <= limit:
                    raise AsmError("ARM load/store offset out of range")
                I = 0
                offbits = mem_offset
            else:
                I = 1
                offbits = _reg_offset_bits(mem_rm, mem_shift, labels)
            word = (0x04000000 | (I << 25) | (P << 24) | (U << 23) |
                    (B << 22) | (W << 21) | (L << 20) | (rn << 16) |
                    (rd << 12) | offbits)
        elif base in ("LDRH", "STRH", "LDRSB", "LDRSH"):
            rd = _arm_reg(ops[0])
            rn, mem_rm, mem_offset, _mem_shift, pre, up, wb = \
                _parse_mem32(ops, 1, labels)
            P = 1 if pre else 0
            U = 1 if up else 0
            L = 1 if base.startswith("LDR") else 0
            W = 1 if (pre and wb) else 0
            hop = {"STRH": 0xB, "LDRH": 0xB,
                   "LDRSB": 0xD, "LDRSH": 0xF}[base]
            if mem_rm is None:
                if not 0 <= mem_offset <= 0xFF:
                    raise AsmError("ARM halfword offset out of range")
                I = 1
                offbits = ((mem_offset & 0xF0) << 4) | (mem_offset & 0xF)
            else:
                I = 0
                offbits = mem_rm
            word = ((P << 24) | (U << 23) | (I << 22) | (W << 21) |
                    (L << 20) | (rn << 16) | (rd << 12) | (hop << 4) |
                    offbits)
        elif base in ("LDM", "LDMIA", "LDMIB", "LDMDA", "LDMDB",
                      "LDMFD", "LDMED", "LDMFA", "LDMEA",
                      "STM", "STMIA", "STMIB", "STMDA", "STMDB",
                      "STMFD", "STMED", "STMFA", "STMEA"):
            load = base.startswith("LDM")
            mode = base[3:] if len(base) > 3 else "IA"
            aliases_load = {"FD": "IA", "ED": "IB", "FA": "DA", "EA": "DB"}
            aliases_store = {"FD": "DB", "ED": "DA", "FA": "IB", "EA": "IA"}
            mode = (aliases_load if load else aliases_store).get(mode, mode)
            if mode not in ("IA", "IB", "DA", "DB"):
                raise AsmError("bad ARM multiple-transfer mode")
            base_reg = ops[0].strip()
            wb = base_reg.endswith("!")
            if wb:
                base_reg = base_reg[:-1]
            rn = _arm_reg(base_reg)
            mask, sbit = _parse_reglist(ops[1])
            P = 1 if mode in ("IB", "DB") else 0
            U = 1 if mode in ("IA", "IB") else 0
            word = (0x08000000 | (P << 24) | (U << 23) |
                    (int(sbit) << 22) | (int(wb) << 21) |
                    (int(load) << 20) | (rn << 16) | mask)
        elif base == "MRS":
            rd = _arm_reg(ops[0])
            sr = ops[1].strip().upper()
            if sr not in ("CPSR", "SPSR"):
                raise AsmError("bad ARM MRS source")
            word = (0x014F0000 if sr == "SPSR" else 0x010F0000) | (rd << 12)
        elif base == "MSR":
            psr = ops[0].strip().upper()
            if psr.startswith("SPSR"):
                R = 1
                fields = psr[4:].lower()
            elif psr.startswith("CPSR"):
                R = 0
                fields = psr[4:].lower()
            else:
                raise AsmError("bad ARM MSR destination")
            mask = 0
            if not fields:
                mask = 0xF
            else:
                for ch in fields:
                    mask |= {"c": 1, "x": 2, "s": 4, "f": 8}.get(ch, 0)
            src = ops[1].strip()
            if src.startswith("#"):
                word = (0x0320F000 | (R << 22) | (mask << 16) |
                        _arm_imm(val(src) & 0xFFFFFFFF))
            else:
                word = (0x0120F000 | (R << 22) | (mask << 16) |
                        _arm_reg(src))
        elif base in ("SWI", "SVC"):
            word = 0x0F000000 | (val(ops[0]) & 0xFFFFFF)
        elif base == "BKPT":
            imm = val(ops[0]) & 0xFFFF if ops else 0
            word = 0xE1200070 | ((imm & 0xFFF0) << 4) | (imm & 0xF)
        elif base in ("SWP", "SWPB"):
            rd = _arm_reg(ops[0])
            rm = _arm_reg(ops[1])
            mem = ops[2].strip()
            if not mem.startswith("[") or not mem.endswith("]"):
                raise AsmError("bad ARM SWP address")
            parts = _split_operands(mem[1:-1])
            if len(parts) != 1:
                raise AsmError("bad ARM SWP address")
            rn = _arm_reg(parts[0])
            word = (0x01000090 | (int(base == "SWPB") << 22) |
                    (rn << 16) | (rd << 12) | rm)
        elif base in ("CLZ", "REV", "REV16", "REVSH", "RBIT"):
            rd = _arm_reg(ops[0])
            rm = _arm_reg(ops[1])
            opb = {"CLZ": 0x016F0F10, "REV": 0x06BF0F30,
                   "REV16": 0x06BF0FB0, "REVSH": 0x06FF0FB0,
                   "RBIT": 0x06FF0F30}[base]
            word = opb | (rd << 12) | rm
        elif base in ("UDIV", "SDIV"):
            rd = _arm_reg(ops[0])
            rn = _arm_reg(ops[1])
            rm = _arm_reg(ops[2])
            opb = 0x0730F010 if base == "UDIV" else 0x0710F010
            word = opb | (rd << 16) | (rm << 8) | rn
        elif base in ("MOVW", "MOVT"):
            rd = _arm_reg(ops[0])
            imm = val(ops[1]) & 0xFFFF
            opb = 0x03000000 if base == "MOVW" else 0x03400000
            word = opb | (((imm >> 12) & 0xF) << 16) | (rd << 12) | \
                (imm & 0xFFF)
        else:
            raise AsmError("unknown ARM instruction %s" % base)
        word = (word & 0x0FFFFFFF) | (cond << 28)
        return word.to_bytes(4, "little")


class EmuARM32:
    arch = "ARMv7"

    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def run(self, start: int, max_steps: int = 200000) -> int:
        rank = _ARM_ARCH_RANK.get(self.arch, 7)
        legacy26 = rank <= 2
        r = [0] * 16
        r[13] = 0x1000
        r[14] = _ARM_SENTINEL
        r[15] = start & 0xFFFFFFFF
        flags = {"n": 0, "z": 0, "c": 0, "v": 0, "q": 0, "ge": 0}
        psr_control = 0x10
        spsr = 0
        exclusive_addr: int | None = None
        current_mode = _ARM_MODES.get(psr_control & 0x1F, "USR")
        r_bank: dict[str, list[int]] = {}
        spsr_map: dict[str, int] = {m: 0 for m in _ARM_MODES.values()}

        def shift_carry(value: int, typ: int, amount: int,
                        imm: bool) -> tuple[int, int]:
            value &= 0xFFFFFFFF
            if typ == 0:
                if amount == 0:
                    return value, flags["c"]
                if amount < 32:
                    return (value << amount) & 0xFFFFFFFF, \
                        (value >> (32 - amount)) & 1
                if amount == 32:
                    return 0, value & 1
                return 0, 0
            if typ == 1:
                if amount == 0:
                    if imm:
                        amount = 32
                    else:
                        return value, flags["c"]
                if amount < 32:
                    return value >> amount, (value >> (amount - 1)) & 1
                if amount == 32:
                    return 0, (value >> 31) & 1
                return 0, 0
            if typ == 2:
                signed = value - 0x100000000 if value & 0x80000000 else value
                if amount == 0:
                    if imm:
                        amount = 32
                    else:
                        return value, flags["c"]
                if amount >= 32:
                    return (0xFFFFFFFF if signed < 0 else 0), \
                        (1 if signed < 0 else 0)
                return (signed >> amount) & 0xFFFFFFFF, \
                    (signed >> (amount - 1)) & 1
            if amount == 0:
                if imm:
                    carry = flags["c"]
                    return ((carry << 31) | (value >> 1)) & 0xFFFFFFFF, \
                        value & 1
                return value, flags["c"]
            return _ror(value, amount), (value >> (amount - 1)) & 1

        def sat_add(a: int, b: int) -> tuple[int, bool]:
            value = a + b
            if value > 0x7FFFFFFF:
                return 0x7FFFFFFF, True
            if value < -0x80000000:
                return -0x80000000, True
            return value, False

        def sat_sub(a: int, b: int) -> tuple[int, bool]:
            value = a - b
            if value > 0x7FFFFFFF:
                return 0x7FFFFFFF, True
            if value < -0x80000000:
                return -0x80000000, True
            return value, False

        def half(value: int, top: bool) -> int:
            part = (value >> 16) & 0xFFFF if top else value & 0xFFFF
            return part - 0x10000 if part & 0x8000 else part

        def simd_element(value: int, index: int, bits: int,
                         signed: bool) -> int:
            mask = (1 << bits) - 1
            part = (value >> (index * bits)) & mask
            if signed and part & (1 << (bits - 1)):
                part -= 1 << bits
            return part

        def simd_op(a: int, b: int, bits: int, signed: bool,
                    sat: bool, halve: bool, mode: int
                    ) -> tuple[int, int, int]:
            result = 0
            ge = 0
            q = 0
            elements = 4 if bits == 8 else 2
            b_top = simd_element(b, 1, bits, signed) if bits == 16 else 0
            b_bot = simd_element(b, 0, bits, signed)
            for i in range(elements):
                av = simd_element(a, i, bits, signed)
                bv = simd_element(b, i, bits, signed)
                if bits == 16 and mode in (1, 2):
                    other = b_top if i == 0 else b_bot
                    if mode == 1:
                        value = av - other if i == 0 else av + other
                    else:
                        value = av + other if i == 0 else av - other
                else:
                    value = av + bv if mode in (0, 1, 2) else av - bv
                if halve:
                    value >>= 1
                if sat:
                    if signed:
                        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
                    else:
                        lo, hi = 0, (1 << bits) - 1
                    if value < lo:
                        value = lo
                        q = 1
                    elif value > hi:
                        value = hi
                        q = 1
                else:
                    value &= (1 << bits) - 1
                    if signed and value & (1 << (bits - 1)):
                        value -= 1 << bits
                if signed:
                    if value >= 0:
                        ge |= 1 << i
                elif value != 0:
                    ge |= 1 << i
                result |= (value & ((1 << bits) - 1)) << (i * bits)
            return result, ge, q

        for _ in range(max_steps):
            instr_pc = r[15]
            if legacy26:
                if (instr_pc & 0x03FFFFFF) == \
                        (_ARM_SENTINEL & 0x03FFFFFF):
                    return r[0]
            elif instr_pc == _ARM_SENTINEL:
                return r[0]
            addr = instr_pc & 0xFFFF
            instr = _read_mem(self.mem, addr, 4, "little")
            r[15] = (instr_pc + 4) & 0xFFFFFFFF
            cond = instr >> 28
            if cond != 0xE and not _cond_true(cond, flags):
                continue

            def flag_word() -> int:
                return ((flags["n"] << 3) | (flags["z"] << 2) |
                        (flags["c"] << 1) | flags["v"]) << 28

            def reg(i: int) -> int:
                if i == 15:
                    value = (instr_pc + 8) & 0xFFFFFFFF
                    if legacy26:
                        value = (value & 0x03FFFFFF) | flag_word()
                    return value
                return r[i]

            def setreg(i: int, value: int) -> None:
                if i == 15:
                    if legacy26:
                        fbits = (value >> 28) & 0xF
                        flags["n"] = (fbits >> 3) & 1
                        flags["z"] = (fbits >> 2) & 1
                        flags["c"] = (fbits >> 1) & 1
                        flags["v"] = fbits & 1
                        r[15] = value & 0x03FFFFFC
                    else:
                        r[15] = value & ~3
                else:
                    r[i] = value & 0xFFFFFFFF

            def switch_mode(new_control: int) -> None:
                nonlocal current_mode, spsr
                if rank < 3:
                    return
                old = current_mode
                new = _ARM_MODES.get(new_control & 0x1F, "USR")
                if old == new:
                    return
                # Bank registers 8-14; FIQ gets its own 8-12, every
                # mode gets its own 13/14, plus a per-mode SPSR.
                r_bank[old] = r[8:15].copy()
                spsr_map[old] = spsr
                saved = r_bank.get(new)
                if saved is not None:
                    r[8:15] = saved
                spsr = spsr_map.get(new, 0)
                current_mode = new

            if (instr & 0xFE000000) == 0xFA000000:       # BLX immediate
                off = instr & 0xFFFFFF
                if off & 0x800000:
                    off -= 0x1000000
                h = (instr >> 24) & 1
                r[14] = (instr_pc + 4) & 0xFFFFFFFF
                r[15] = (instr_pc + 8 + (off << 2) + (h << 1)) & ~1
                continue
            if (instr & 0x0E000000) == 0x0A000000:       # B / BL
                off = instr & 0xFFFFFF
                if off & 0x800000:
                    off -= 0x1000000
                if instr & (1 << 24):
                    if legacy26:
                        r[14] = ((instr_pc + 4) & 0x03FFFFFF) | flag_word()
                    else:
                        r[14] = (instr_pc + 4) & 0xFFFFFFFF
                mask = 0x03FFFFFF if legacy26 else 0xFFFFFFFF
                r[15] = (instr_pc + 8 + (off << 2)) & mask
                continue
            if (instr & 0x0FFFFFF0) == 0x012FFF10:       # BX
                r[15] = r[instr & 0xF] & ~1
                continue
            if (instr & 0x0FFFFFF0) == 0x012FFF30:       # BLX register
                r[14] = (instr_pc + 4) & 0xFFFFFFFF
                r[15] = r[instr & 0xF] & ~1
                continue
            if (instr & 0x0FF00FFF) in (0x01900F9F, 0x01D00F9F,
                                        0x01F00F9F, 0x01B00F9F):
                kind = instr & 0x0FF00FFF
                rd = (instr >> 12) & 0xF
                rn = (instr >> 16) & 0xF
                address = r[rn] & 0xFFFF
                exclusive_addr = address
                if kind == 0x01900F9F:
                    setreg(rd, _read_mem(self.mem, address, 4, "little"))
                elif kind == 0x01D00F9F:
                    setreg(rd, _read_mem(self.mem, address, 1, "little"))
                elif kind == 0x01F00F9F:
                    setreg(rd, _read_mem(self.mem, address, 2, "little"))
                else:
                    r[rd] = _read_mem(self.mem, address, 4, "little")
                    r[(rd + 1) & 0xF] = _read_mem(
                        self.mem, (address + 4) & 0xFFFF, 4, "little")
                continue
            if (instr & 0x0FF00FF0) in (0x01800F90, 0x01C00F90,
                                        0x01E00F90, 0x01A00F90):
                kind = instr & 0x0FF00FF0
                rd = (instr >> 12) & 0xF
                rn = (instr >> 16) & 0xF
                rm = instr & 0xF
                address = r[rn] & 0xFFFF
                if exclusive_addr == address:
                    exclusive_addr = None
                    if kind == 0x01800F90:
                        _write_mem(self.mem, address,
                                   (r[rm] & 0xFFFFFFFF).to_bytes(
                                       4, "little"))
                    elif kind == 0x01C00F90:
                        _write_mem(self.mem, address,
                                   bytes([r[rm] & 0xFF]))
                    elif kind == 0x01E00F90:
                        _write_mem(self.mem, address,
                                   (r[rm] & 0xFFFF).to_bytes(
                                       2, "little"))
                    else:
                        _write_mem(self.mem, address,
                                   (r[rm] & 0xFFFFFFFF).to_bytes(
                                       4, "little"))
                        _write_mem(self.mem, (address + 4) & 0xFFFF,
                                   (r[(rm + 1) & 0xF] & 0xFFFFFFFF).to_bytes(
                                       4, "little"))
                    setreg(rd, 0)
                else:
                    exclusive_addr = None
                    setreg(rd, 1)
                continue
            if (instr & 0x0FB00FF0) == 0x01000090:       # SWP / SWPB
                byte = (instr >> 22) & 1
                rn = (instr >> 16) & 0xF
                rd = (instr >> 12) & 0xF
                rm = instr & 0xF
                address = r[rn] & 0xFFFF
                if byte:
                    old = _read_mem(self.mem, address, 1, "little")
                    _write_mem(self.mem, address, bytes([r[rm] & 0xFF]))
                    setreg(rd, old)
                else:
                    old = _read_mem(self.mem, address, 4, "little")
                    _write_mem(self.mem, address,
                               (r[rm] & 0xFFFFFFFF).to_bytes(4, "little"))
                    setreg(rd, old)
                continue
            if (instr & 0x0F0000F0) == 0x00000090:       # multiply group
                opbits = (instr >> 20) & 0xFF
                rd = (instr >> 16) & 0xF
                rn = (instr >> 12) & 0xF
                rs = (instr >> 8) & 0xF
                rm = instr & 0xF
                if opbits in (0x00, 0x01):
                    result = (r[rm] * r[rs]) & 0xFFFFFFFF
                    setreg(rd, result)
                    if instr & (1 << 20):
                        flags["n"] = (result >> 31) & 1
                        flags["z"] = int(result == 0)
                    continue
                if opbits in (0x02, 0x03):
                    result = (r[rm] * r[rs] + r[rn]) & 0xFFFFFFFF
                    setreg(rd, result)
                    if instr & (1 << 20):
                        flags["n"] = (result >> 31) & 1
                        flags["z"] = int(result == 0)
                    continue
                if opbits == 0x06:                        # MLS
                    setreg(rd, (r[rn] - r[rm] * r[rs]) & 0xFFFFFFFF)
                    continue
                if opbits == 0x04:                        # UMAAL
                    total = r[rm] * r[rs] + r[rd] + r[rn]
                    r[rn] = total & 0xFFFFFFFF
                    r[rd] = (total >> 32) & 0xFFFFFFFF
                    continue
                if 0x08 <= opbits <= 0x0F:
                    signed = bool(opbits & 0x04)
                    accumulate = bool(opbits & 0x02)
                    if signed:
                        a = r[rm] - 0x100000000 if r[rm] & 0x80000000 else r[rm]
                        b = r[rs] - 0x100000000 if r[rs] & 0x80000000 else r[rs]
                        total = a * b
                    else:
                        total = r[rm] * r[rs]
                    if accumulate:
                        total += (r[rd] << 32) | r[rn]
                    r[rn] = total & 0xFFFFFFFF
                    r[rd] = (total >> 32) & 0xFFFFFFFF
                    if instr & (1 << 20):
                        flags["n"] = (r[rd] >> 31) & 1
                        flags["z"] = int((total & 0xFFFFFFFFFFFFFFFF) == 0)
                    continue
            if (instr & 0x0E000090) == 0x00000090:       # halfword / signed
                op = (instr >> 4) & 0xF
                if op in (0xB, 0xD, 0xF):
                    P = (instr >> 24) & 1
                    U = (instr >> 23) & 1
                    I = (instr >> 22) & 1
                    W = (instr >> 21) & 1
                    L = (instr >> 20) & 1
                    rn = (instr >> 16) & 0xF
                    rd = (instr >> 12) & 0xF
                    if I:
                        raw_off = ((instr >> 4) & 0xF0) | (instr & 0xF)
                        if op in (0xD, 0xF) and L == 0:
                            off = raw_off << 2
                        else:
                            off = raw_off
                    else:
                        off = r[instr & 0xF]
                    base = r[rn]
                    if P:
                        address = (base + off if U else base - off) & 0xFFFFFFFF
                        if W:
                            setreg(rn, address)
                    else:
                        address = base
                        setreg(rn, (base + off if U else base - off) &
                               0xFFFFFFFF)
                    address &= 0xFFFF
                    if op == 0xB:
                        if L:
                            setreg(rd, _read_mem(self.mem, address, 2,
                                                 "little"))
                        else:
                            _write_mem(self.mem, address,
                                       (r[rd] & 0xFFFF).to_bytes(
                                           2, "little"))
                    elif op in (0xD, 0xF) and L == 0:
                        rd2 = (rd + 1) & 0xF
                        if op == 0xD:
                            r[rd] = _read_mem(self.mem, address, 4, "little")
                            r[rd2] = _read_mem(self.mem, (address + 4) &
                                               0xFFFF, 4, "little")
                        else:
                            _write_mem(self.mem, address,
                                       (r[rd] & 0xFFFFFFFF).to_bytes(
                                           4, "little"))
                            _write_mem(self.mem, (address + 4) & 0xFFFF,
                                       (r[rd2] & 0xFFFFFFFF).to_bytes(
                                           4, "little"))
                    else:
                        size = 1 if op == 0xD else 2
                        value = _read_mem(self.mem, address, size, "little")
                        sign = 1 << (size * 8 - 1)
                        if value & sign:
                            value -= 1 << (size * 8)
                        setreg(rd, value & 0xFFFFFFFF)
                    continue
            if (instr & 0x0F800F10) == 0x06000F10:       # parallel add/sub
                op1 = (instr >> 20) & 7
                op2 = (instr >> 5) & 7
                kinds = {1: (True, False, False), 2: (True, True, False),
                         3: (True, False, True), 5: (False, False, False),
                         6: (False, True, False), 7: (False, False, True)}
                mains = {0: (16, 0), 1: (16, 1), 2: (16, 2),
                         3: (16, 3), 4: (8, 0), 7: (8, 3)}
                if op1 in kinds and op2 in mains:
                    signed, sat, halve = kinds[op1]
                    bits, mode = mains[op2]
                    rn = (instr >> 16) & 0xF
                    rd = (instr >> 12) & 0xF
                    rm = instr & 0xF
                    result, ge, q = simd_op(r[rn], r[rm], bits, signed,
                                            sat, halve, mode)
                    setreg(rd, result)
                    flags["ge"] = ge
                    if q:
                        flags["q"] = 1
                    continue
            if (instr & 0x0FF00FF0) == 0x068000B0:       # SEL
                rn = (instr >> 16) & 0xF
                rd = (instr >> 12) & 0xF
                rm = instr & 0xF
                result = 0
                for i in range(4):
                    if (flags["ge"] >> i) & 1:
                        byte = (r[rn] >> (8 * i)) & 0xFF
                    else:
                        byte = (r[rm] >> (8 * i)) & 0xFF
                    result |= byte << (8 * i)
                setreg(rd, result)
                continue
            if (instr & 0x0FF00070) == 0x06800010:       # PKHBT
                rn = (instr >> 16) & 0xF
                rd = (instr >> 12) & 0xF
                rm = instr & 0xF
                shift = (instr >> 7) & 0x1F
                result = (r[rn] & 0xFFFF) | ((r[rm] << shift) & 0xFFFF0000)
                setreg(rd, result & 0xFFFFFFFF)
                continue
            if (instr & 0x0FF00070) == 0x06800050:       # PKHTB
                rn = (instr >> 16) & 0xF
                rd = (instr >> 12) & 0xF
                rm = instr & 0xF
                shift = (instr >> 7) & 0x1F
                if shift == 0:
                    shifted = 0xFFFFFFFF if r[rm] & 0x80000000 else 0
                else:
                    shifted = (r[rm] - 0x100000000 if r[rm] & 0x80000000
                               else r[rm]) >> shift
                result = (r[rn] & 0xFFFF0000) | (shifted & 0xFFFF)
                setreg(rd, result & 0xFFFFFFFF)
                continue
            if (instr & 0x0FF003F0) in (0x06800070, 0x06A00070,
                                        0x06B00070, 0x06C00070,
                                        0x06E00070, 0x06F00070):
                fixed = instr & 0x0FF003F0
                rn = (instr >> 16) & 0xF
                rd = (instr >> 12) & 0xF
                rm = instr & 0xF
                rot = (instr >> 10) & 3
                value = _ror(r[rm], rot * 8)
                add = rn != 15
                if fixed == 0x06800070:
                    lo = value & 0xFF
                    hi = (value >> 16) & 0xFF
                    if lo & 0x80:
                        lo -= 0x100
                    if hi & 0x80:
                        hi -= 0x100
                    result = (lo & 0xFFFF) | ((hi & 0xFFFF) << 16)
                elif fixed == 0x06C00070:
                    lo = value & 0xFF
                    hi = (value >> 16) & 0xFF
                    result = lo | (hi << 16)
                elif fixed == 0x06A00070:
                    lo = value & 0xFF
                    result = lo - 0x100 if lo & 0x80 else lo
                elif fixed == 0x06E00070:
                    result = value & 0xFF
                elif fixed == 0x06B00070:
                    lo = value & 0xFFFF
                    result = lo - 0x10000 if lo & 0x8000 else lo
                else:
                    result = value & 0xFFFF
                if add:
                    result = (result + r[rn]) & 0xFFFFFFFF
                setreg(rd, result & 0xFFFFFFFF)
                continue
            if instr in (0xE320F001, 0xE320F002, 0xE320F003,
                         0xE320F004):
                continue
            if instr == 0xF57FF01F:
                continue
            if (instr & 0xFFFFFFF0) in (0xF57FF040, 0xF57FF050,
                                        0xF57FF060):
                continue
            if (instr & 0x0FE000F0) in (0x07A00050, 0x07E00050):
                widthm1 = (instr >> 16) & 0x1F
                rd = (instr >> 12) & 0xF
                lsb = (instr >> 7) & 0x1F
                rn = instr & 0xF
                width = widthm1 + 1
                value = (r[rn] >> lsb) & ((1 << width) - 1)
                if (instr & 0x0FE00000) == 0x07A00000 and \
                        value & (1 << (width - 1)):
                    value -= 1 << width
                setreg(rd, value & 0xFFFFFFFF)
                continue
            if (instr & 0x0FE000F0) == 0x07C00010:
                msb = (instr >> 16) & 0x1F
                rd = (instr >> 12) & 0xF
                lsb = (instr >> 7) & 0x1F
                rn = instr & 0xF
                if msb >= lsb:
                    width = msb - lsb + 1
                    mask = ((1 << width) - 1) << lsb
                    src = 0 if rn == 15 else r[rn]
                    result = (r[rd] & ~mask) | ((src << lsb) & mask)
                    setreg(rd, result & 0xFFFFFFFF)
                continue
            if (instr & 0x0FE00070) in (0x06A00010, 0x06A00050,
                                        0x06E00010, 0x06E00050):
                ssat = (instr & 0x0FE00000) == 0x06A00000
                field = (instr >> 16) & 0x1F
                sat_bits = field + 1 if ssat else field
                shift = (instr >> 7) & 0x1F
                asr_shift = bool(instr & 0x40)
                rm = instr & 0xF
                rd = (instr >> 12) & 0xF
                value = r[rm]
                if asr_shift:
                    value = value - 0x100000000 if value & 0x80000000 \
                        else value
                    value >>= shift if shift else 32
                else:
                    value = (value << shift) & 0xFFFFFFFF
                    value = value - 0x100000000 if value & 0x80000000 \
                        else value
                lo, hi = (-(1 << (sat_bits - 1)),
                          (1 << (sat_bits - 1)) - 1) \
                    if ssat else (0, (1 << sat_bits) - 1)
                if value < lo:
                    value = lo
                    flags["q"] = 1
                elif value > hi:
                    value = hi
                    flags["q"] = 1
                setreg(rd, value & 0xFFFFFFFF)
                continue
            if (instr & 0x0FF00FF0) in (0x06A00F30, 0x06E00F30):
                ssat = (instr & 0x0FF00000) == 0x06A00000
                field = (instr >> 16) & 0xF
                sat_bits = field + 1 if ssat else field
                rd = (instr >> 12) & 0xF
                rm = instr & 0xF
                result = 0
                for index in (0, 1):
                    part = (r[rm] >> (16 * index)) & 0xFFFF
                    value = part - 0x10000 if part & 0x8000 else part
                    lo, hi = (-(1 << (sat_bits - 1)),
                              (1 << (sat_bits - 1)) - 1) \
                        if ssat else (0, (1 << sat_bits) - 1)
                    if value < lo:
                        value = lo
                        flags["q"] = 1
                    elif value > hi:
                        value = hi
                        flags["q"] = 1
                    result |= (value & 0xFFFF) << (16 * index)
                setreg(rd, result & 0xFFFFFFFF)
                continue
            if (instr & 0x0FF0F0D0) in (0x0700F010, 0x0700F050):
                rd = (instr >> 16) & 0xF
                rm = instr & 0xF
                rs = (instr >> 8) & 0xF
                xchange = bool(instr & 0x20)
                subtract = bool(instr & 0x40)
                if xchange:
                    p1 = half(r[rm], True) * half(r[rs], False)
                    p2 = half(r[rm], False) * half(r[rs], True)
                else:
                    p1 = half(r[rm], False) * half(r[rs], False)
                    p2 = half(r[rm], True) * half(r[rs], True)
                result = p1 - p2 if subtract else p1 + p2
                setreg(rd, result & 0xFFFFFFFF)
                continue
            if (instr & 0x0FF000D0) in (0x07000010, 0x07000050):
                rd = (instr >> 16) & 0xF
                ra = (instr >> 12) & 0xF
                rm = instr & 0xF
                rs = (instr >> 8) & 0xF
                xchange = bool(instr & 0x20)
                subtract = bool(instr & 0x40)
                if xchange:
                    p1 = half(r[rm], True) * half(r[rs], False)
                    p2 = half(r[rm], False) * half(r[rs], True)
                else:
                    p1 = half(r[rm], False) * half(r[rs], False)
                    p2 = half(r[rm], True) * half(r[rs], True)
                result = p1 - p2 if subtract else p1 + p2
                setreg(rd, (result + r[ra]) & 0xFFFFFFFF)
                continue
            if (instr & 0x0FF000D0) in (0x07400010, 0x07400050):
                rdhi = (instr >> 16) & 0xF
                rdlo = (instr >> 12) & 0xF
                rm = instr & 0xF
                rs = (instr >> 8) & 0xF
                xchange = bool(instr & 0x20)
                subtract = bool(instr & 0x40)
                if xchange:
                    p1 = half(r[rm], True) * half(r[rs], False)
                    p2 = half(r[rm], False) * half(r[rs], True)
                else:
                    p1 = half(r[rm], False) * half(r[rs], False)
                    p2 = half(r[rm], True) * half(r[rs], True)
                result = p1 - p2 if subtract else p1 + p2
                total = result + ((r[rdhi] << 32) | r[rdlo])
                r[rdlo] = total & 0xFFFFFFFF
                r[rdhi] = (total >> 32) & 0xFFFFFFFF
                continue
            if (instr & 0x0FF0F0D0) == 0x0750F010:
                rd = (instr >> 16) & 0xF
                rm = instr & 0xF
                rs = (instr >> 8) & 0xF
                a = r[rm] - 0x100000000 if r[rm] & 0x80000000 else r[rm]
                b = r[rs] - 0x100000000 if r[rs] & 0x80000000 else r[rs]
                product = a * b
                if instr & 0x20:
                    product += 0x80000000
                setreg(rd, (product >> 32) & 0xFFFFFFFF)
                continue
            if (instr & 0x0FF000D0) in (0x07500010, 0x075000D0):
                rd = (instr >> 16) & 0xF
                ra = (instr >> 12) & 0xF
                rm = instr & 0xF
                rs = (instr >> 8) & 0xF
                a = r[rm] - 0x100000000 if r[rm] & 0x80000000 else r[rm]
                b = r[rs] - 0x100000000 if r[rs] & 0x80000000 else r[rs]
                product = a * b
                if instr & 0x20:
                    product += 0x80000000
                high = (product >> 32) & 0xFFFFFFFF
                if (instr & 0x0FF000D0) == 0x075000D0:
                    result = (r[ra] - high) & 0xFFFFFFFF
                else:
                    result = (r[ra] + high) & 0xFFFFFFFF
                setreg(rd, result)
                continue
            if (instr & 0x0FF0F0F0) == 0x0780F010:
                rd = (instr >> 16) & 0xF
                ra = 15
                rm = instr & 0xF
                rs = (instr >> 8) & 0xF
                total = sum(abs(((r[rm] >> (8 * i)) & 0xFF) -
                                ((r[rs] >> (8 * i)) & 0xFF))
                            for i in range(4))
                setreg(rd, total & 0xFFFFFFFF)
                continue
            if (instr & 0x0FF000F0) == 0x07800010:
                rd = (instr >> 16) & 0xF
                ra = (instr >> 12) & 0xF
                rm = instr & 0xF
                rs = (instr >> 8) & 0xF
                total = sum(abs(((r[rm] >> (8 * i)) & 0xFF) -
                                ((r[rs] >> (8 * i)) & 0xFF))
                            for i in range(4))
                setreg(rd, (total + r[ra]) & 0xFFFFFFFF)
                continue
            if (instr & 0xFC70F000) == 0xF450F000:
                continue
            if (instr & 0x0FBF0FFF) in (0x010F0000, 0x014F0000):  # MRS
                rd = (instr >> 12) & 0xF
                if (instr & 0x00400000):
                    value = spsr
                else:
                    value = ((flags["n"] << 31) | (flags["z"] << 30) |
                             (flags["c"] << 29) | (flags["v"] << 28) |
                             (flags["q"] << 27) |
                             ((flags["ge"] & 0xF) << 16) | psr_control)
                setreg(rd, value)
                continue
            if (instr & 0x0FB0F000) in (0x0120F000, 0x0160F000,
                                        0x0320F000, 0x0360F000):  # MSR
                R = (instr >> 22) & 1
                mask = (instr >> 16) & 0xF
                if instr & (1 << 25):
                    value = _ror(instr & 0xFF, ((instr >> 8) & 0xF) * 2)
                else:
                    value = r[instr & 0xF]
                if R:
                    merged = spsr
                    if mask & 1:
                        merged = (merged & ~0xFF) | (value & 0xFF)
                    if mask & 2:
                        merged = (merged & ~0xFF00) | (value & 0xFF00)
                    if mask & 4:
                        merged = (merged & ~0xFF0000) | (value & 0xFF0000)
                    if mask & 8:
                        merged = (merged & ~0xF0000000) | \
                            (value & 0xF0000000)
                    spsr = merged & 0xFFFFFFFF
                    spsr_map[current_mode] = spsr
                else:
                    old_control = psr_control
                    if mask & 1:
                        psr_control = (psr_control & ~0xFF) | (value & 0xFF)
                    if mask & 2:
                        psr_control = (psr_control & ~0xFF00) | \
                            (value & 0xFF00)
                    if mask & 4:
                        psr_control = (psr_control & ~0xFF0000) | \
                            (value & 0xFF0000)
                    if mask & 8:
                        flags["n"] = (value >> 31) & 1
                        flags["z"] = (value >> 30) & 1
                        flags["c"] = (value >> 29) & 1
                        flags["v"] = (value >> 28) & 1
                        flags["q"] = (value >> 27) & 1
                        flags["ge"] = (value >> 16) & 0xF
                    if mask & 1 and (psr_control & 0x1F) != \
                            (old_control & 0x1F):
                        switch_mode(psr_control & 0x1F)
                continue
            if (instr & 0x0FFF0FF0) == 0x016F0F10:       # CLZ
                rd = (instr >> 12) & 0xF
                rm = instr & 0xF
                value = r[rm]
                setreg(rd, 32 - value.bit_length() if value else 32)
                continue
            if (instr & 0x0FFF0FF0) in (0x06BF0F30, 0x06BF0FB0,
                                        0x06FF0FB0, 0x06FF0F30):
                rd = (instr >> 12) & 0xF
                rm = instr & 0xF
                value = r[rm] & 0xFFFFFFFF
                kind = instr & 0x0FFF0FF0
                if kind == 0x06BF0F30:                   # REV
                    result = int.from_bytes(value.to_bytes(4, "little"),
                                            "big")
                elif kind == 0x06BF0FB0:                 # REV16
                    result = ((value & 0xFF) << 24) | \
                        ((value & 0xFF00) << 8) | \
                        ((value >> 8) & 0xFF00) | ((value >> 24) & 0xFF)
                elif kind == 0x06FF0FB0:                 # REVSH
                    low = value & 0xFFFF
                    if low & 0x8000:
                        low -= 0x10000
                    result = ((low & 0xFF) << 8) | ((low >> 8) & 0xFF)
                    result &= 0xFFFF
                    if result & 0x8000:
                        result |= 0xFFFF0000
                else:                                     # RBIT
                    result = int(format(value, "032b")[::-1], 2)
                setreg(rd, result & 0xFFFFFFFF)
                continue
            if (instr & 0x0FF0F0F0) in (0x0730F010, 0x0710F010):  # UDIV/SDIV
                rd = (instr >> 16) & 0xF
                rm = (instr >> 8) & 0xF
                rn = instr & 0xF
                divisor = r[rm]
                if divisor == 0:
                    setreg(rd, 0)
                elif not (instr & 0x00200000):
                    a = r[rn] - 0x100000000 if r[rn] & 0x80000000 else r[rn]
                    b = divisor - 0x100000000 if divisor & 0x80000000 else divisor
                    q = abs(a) // abs(b)
                    if (a < 0) != (b < 0):
                        q = -q
                    setreg(rd, q & 0xFFFFFFFF)
                else:
                    setreg(rd, r[rn] // divisor)
                continue
            if (instr & 0x0FF00000) in (0x03000000, 0x03400000):  # MOVW/T
                rd = (instr >> 12) & 0xF
                imm = (((instr >> 16) & 0xF) << 12) | (instr & 0xFFF)
                if (instr & 0x0FF00000) == 0x03000000:
                    setreg(rd, imm)
                else:
                    setreg(rd, (r[rd] & 0xFFFF) | (imm << 16))
                continue
            if (instr & 0x0C000000) == 0x04000000:       # LDR / STR
                P = (instr >> 24) & 1
                U = (instr >> 23) & 1
                B = (instr >> 22) & 1
                W = (instr >> 21) & 1
                L = (instr >> 20) & 1
                rn = (instr >> 16) & 0xF
                rd = (instr >> 12) & 0xF
                base = reg(rn) if rn == 15 else r[rn]
                if instr & (1 << 25):
                    rm = instr & 0xF
                    typ = (instr >> 5) & 3
                    amount = (instr >> 7) & 0x1F
                    rm_value = reg(rm) if rm == 15 else r[rm]
                    off, _ = shift_carry(rm_value, typ, amount, True)
                else:
                    off = instr & 0xFFF
                if P:
                    address = (base + off if U else base - off) & 0xFFFFFFFF
                    if W:
                        setreg(rn, address)
                else:
                    address = base
                    setreg(rn, (base + off if U else base - off) &
                           0xFFFFFFFF)
                address &= 0xFFFF
                size = 1 if B else 4
                if L:
                    setreg(rd, _read_mem(self.mem, address, size, "little"))
                else:
                    value = reg(rd)
                    _write_mem(self.mem, address,
                               (value & ((1 << (size * 8)) - 1)).to_bytes(
                                   size, "little"))
                continue
            if (instr & 0x0E000000) == 0x08000000:       # LDM / STM
                P = (instr >> 24) & 1
                U = (instr >> 23) & 1
                W = (instr >> 21) & 1
                L = (instr >> 20) & 1
                rn = (instr >> 16) & 0xF
                mask = instr & 0xFFFF
                count = mask.bit_count()
                if count == 0:
                    mask = 0x8000
                    count = 1
                base = reg(rn) if rn == 15 else r[rn]
                if U:
                    step = 4
                    pos = base + (4 if P else 0)
                else:
                    step = -4
                    pos = (base - 4 * count) if P else base
                loaded_pc = None
                for rr in range(16):
                    if mask & (1 << rr):
                        if L:
                            value = _read_mem(self.mem, pos & 0xFFFF, 4,
                                              "little")
                            if rr == 15:
                                loaded_pc = value
                            else:
                                r[rr] = value
                        else:
                            value = reg(rr)
                            _write_mem(self.mem, pos & 0xFFFF,
                                       (value & 0xFFFFFFFF).to_bytes(
                                           4, "little"))
                        pos += step
                if W:
                    setreg(rn, (base + 4 * count) if U else
                           (base - 4 * count))
                if loaded_pc is not None:
                    setreg(15, loaded_pc)
                continue
            if (instr & 0x0F0000F0) == 0x01000050:       # QADD group
                kind = (instr >> 21) & 3
                rn = (instr >> 16) & 0xF
                rd = (instr >> 12) & 0xF
                rm = instr & 0xF
                a = r[rm] - 0x100000000 if r[rm] & 0x80000000 else r[rm]
                b = r[rn] - 0x100000000 if r[rn] & 0x80000000 else r[rn]
                if kind == 0:
                    result, sat = sat_add(a, b)
                elif kind == 1:
                    result, sat = sat_sub(a, b)
                elif kind == 2:
                    doubled, sat1 = sat_add(b, b)
                    result, sat2 = sat_add(a, doubled)
                    sat = sat1 or sat2
                else:
                    doubled, sat1 = sat_add(b, b)
                    result, sat2 = sat_sub(a, doubled)
                    sat = sat1 or sat2
                if sat:
                    flags["q"] = 1
                setreg(rd, result & 0xFFFFFFFF)
                continue
            if (instr & 0x0F000090) == 0x01000080:       # halfword multiply
                group = (instr >> 21) & 3
                rd = (instr >> 12) & 0xF
                rs = (instr >> 8) & 0xF
                rm = instr & 0xF
                x = (instr >> 5) & 1
                y = (instr >> 6) & 1
                if group == 3:
                    result = half(r[rm], bool(x)) * half(r[rs], bool(y))
                    setreg(rd, result & 0xFFFFFFFF)
                elif group == 0:
                    ra = (instr >> 16) & 0xF
                    result = half(r[rm], bool(x)) * half(r[rs], bool(y))
                    setreg(rd, (result + r[ra]) & 0xFFFFFFFF)
                elif group == 2:
                    rdhi = (instr >> 16) & 0xF
                    rdlo = (instr >> 12) & 0xF
                    result = half(r[rm], bool(x)) * half(r[rs], bool(y))
                    total = result + ((r[rdhi] << 32) | r[rdlo])
                    r[rdlo] = total & 0xFFFFFFFF
                    r[rdhi] = (total >> 32) & 0xFFFFFFFF
                else:
                    ra = (instr >> 16) & 0xF
                    b = half(r[rs], bool(y))
                    result = (r[rm] - 0x100000000 if r[rm] & 0x80000000
                              else r[rm]) * b
                    result >>= 16
                    if instr & (1 << 5):
                        setreg(rd, result & 0xFFFFFFFF)
                    else:
                        setreg(rd, (result + r[ra]) & 0xFFFFFFFF)
                continue
            if (instr & 0x0C000000) == 0:               # data processing
                op = (instr >> 21) & 0xF
                s = (instr >> 20) & 1
                rn = (instr >> 16) & 0xF
                rd = (instr >> 12) & 0xF
                if instr & (1 << 25):
                    imm8 = instr & 0xFF
                    rot = ((instr >> 8) & 0xF) * 2
                    op2 = _ror(imm8, rot)
                    carry = flags["c"] if rot == 0 else (op2 >> 31) & 1
                else:
                    rm = instr & 0xF
                    typ = (instr >> 5) & 3
                    if instr & (1 << 4):
                        rs = (instr >> 8) & 0xF
                        amount = r[rs] & 0xFF
                        op2, carry = shift_carry(reg(rm), typ, amount, False)
                    else:
                        amount = (instr >> 7) & 0x1F
                        op2, carry = shift_carry(reg(rm), typ, amount, True)
                a = reg(rn)
                overflow = flags["v"]
                arithmetic = False
                if op == 13:
                    result = op2
                elif op == 15:
                    result = (~op2) & 0xFFFFFFFF
                elif op == 0:
                    result = a & op2
                elif op == 1:
                    result = a ^ op2
                elif op == 12:
                    result = a | op2
                elif op == 14:
                    result = a & (~op2)
                elif op == 8:
                    result = a & op2
                    s = 1
                elif op == 9:
                    result = a ^ op2
                    s = 1
                elif op == 10:
                    result = (a - op2) & 0xFFFFFFFF
                    carry = int(a >= op2)
                    overflow = int(((a ^ op2) & (a ^ result) &
                                    0x80000000) != 0)
                    s = 1
                    arithmetic = True
                elif op == 11:
                    total = a + op2
                    result = total & 0xFFFFFFFF
                    carry = int(total > 0xFFFFFFFF)
                    overflow = int((~(a ^ op2) & (a ^ result) &
                                    0x80000000) != 0)
                    s = 1
                    arithmetic = True
                elif op == 4:
                    total = a + op2
                    result = total & 0xFFFFFFFF
                    carry = int(total > 0xFFFFFFFF)
                    overflow = int((~(a ^ op2) & (a ^ result) &
                                    0x80000000) != 0)
                    arithmetic = True
                elif op == 5:
                    total = a + op2 + flags["c"]
                    result = total & 0xFFFFFFFF
                    carry = int(total > 0xFFFFFFFF)
                    overflow = int((~(a ^ op2) & (a ^ result) &
                                    0x80000000) != 0)
                    arithmetic = True
                elif op == 6:
                    total = a - op2 - (1 - flags["c"])
                    result = total & 0xFFFFFFFF
                    carry = int(total >= 0)
                    overflow = int(((a ^ op2) & (a ^ result) &
                                    0x80000000) != 0)
                    arithmetic = True
                elif op == 7:
                    total = op2 - a - (1 - flags["c"])
                    result = total & 0xFFFFFFFF
                    carry = int(total >= 0)
                    overflow = int(((op2 ^ a) & (op2 ^ result) &
                                    0x80000000) != 0)
                    arithmetic = True
                elif op == 2:
                    result = (a - op2) & 0xFFFFFFFF
                    carry = int(a >= op2)
                    overflow = int(((a ^ op2) & (a ^ result) &
                                    0x80000000) != 0)
                    arithmetic = True
                elif op == 3:
                    result = (op2 - a) & 0xFFFFFFFF
                    carry = int(op2 >= a)
                    overflow = int(((op2 ^ a) & (op2 ^ result) &
                                    0x80000000) != 0)
                    arithmetic = True
                else:
                    raise AsmError("unsupported ARM data-processing op")
                if s:
                    flags["n"] = (result >> 31) & 1
                    flags["z"] = int(result == 0)
                    if arithmetic:
                        flags["c"] = carry
                        flags["v"] = overflow
                    else:
                        flags["c"] = carry
                if op not in (8, 9, 10, 11):
                    setreg(rd, result)
                continue
            if (instr & 0x0FF000F0) == 0x01200070:       # BKPT
                return r[0]
            if (instr & 0x0F000000) == 0x0F000000:       # SWI / SVC
                continue
            raise AsmError("unsupported ARM instruction %08X" % instr)
        raise AsmError("ARM emulator step limit")


class AsmARM1(AsmARM32):
    arch = "ARMv1"


class AsmARM2(AsmARM32):
    arch = "ARMv2"


class AsmARM3(AsmARM32):
    arch = "ARMv3"


class AsmARM4(AsmARM32):
    arch = "ARMv4"


class AsmARM5(AsmARM32):
    arch = "ARMv5"


class AsmARM6(AsmARM32):
    arch = "ARMv6"


class AsmARM7(AsmARM32):
    arch = "ARMv7"


class EmuARM1(EmuARM32):
    arch = "ARMv1"


class EmuARM2(EmuARM32):
    arch = "ARMv2"


class EmuARM3(EmuARM32):
    arch = "ARMv3"


class EmuARM4(EmuARM32):
    arch = "ARMv4"


class EmuARM5(EmuARM32):
    arch = "ARMv5"


class EmuARM6(EmuARM32):
    arch = "ARMv6"


class EmuARM7(EmuARM32):
    arch = "ARMv7"


# ---------------------------------------------------------------------------
# ARMv8 AArch64
# ---------------------------------------------------------------------------

_A64_REGS = {("X%d" % i): i for i in range(31)}
_A64_REGS.update({("W%d" % i): i for i in range(31)})
_A64_REGS.update({"SP": 31, "WSP": 31, "XZR": 31, "WZR": 31,
                  "LR": 30, "FP": 29})
_A64_FPREGS = {("S%d" % i): (i, False) for i in range(32)}
_A64_FPREGS.update({("D%d" % i): (i, True) for i in range(32)})
_A64_SENTINEL = 0xFFFFFFF0
_A64_COND = {"EQ": 0, "NE": 1, "CS": 2, "HS": 2, "CC": 3, "LO": 3,
             "MI": 4, "PL": 5, "VS": 6, "VC": 7, "HI": 8, "LS": 9,
             "GE": 10, "LT": 11, "GT": 12, "LE": 13, "AL": 14,
             "NV": 15}
_A64_BARRIERS = {"SY": 0xF, "ST": 0xE, "LD": 0xD, "ISH": 0xB,
                 "ISHST": 0xA, "ISHLD": 0x9, "NSH": 0x7,
                 "NSHST": 0x6, "NSHLD": 0x5, "OSH": 0x3,
                 "OSHST": 0x2, "OSHLD": 0x1}
_A64_SYSREGS = {
    "NZCV": 0xD53B4200,
    "DAIF": 0xD53B4220,
    "FPCR": 0xD53B4400,
    "FPSR": 0xD53B4420,
    "TPIDR_EL0": 0xD53BD040,
    "TPIDRRO_EL0": 0xD53BD060,
    "CNTVCT_EL0": 0xD53BE040,
    "CNTFRQ_EL0": 0xD53BE000,
    "CURRENTEL": 0xD5384240,
    "SPSEL": 0xD5384200,
    "ELR_EL1": 0xD5384020,
    "SPSR_EL1": 0xD5384000,
    "VBAR_EL1": 0xD538C000,
    "TTBR0_EL1": 0xD5382000,
    "TCR_EL1": 0xD5382040,
    "MAIR_EL1": 0xD538A200,
    "SCTLR_EL1": 0xD5381000,
    "CPACR_EL1": 0xD5381040,
}
_A64_MRS = {word: name for name, word in _A64_SYSREGS.items()}
_A64_MSR = {word & ~(1 << 21): name
            for name, word in _A64_SYSREGS.items()}
_A64_FP_BIN = {
    0x1E202800: ("FADD", False), 0x1E602800: ("FADD", True),
    0x1E203800: ("FSUB", False), 0x1E603800: ("FSUB", True),
    0x1E200800: ("FMUL", False), 0x1E600800: ("FMUL", True),
    0x1E201800: ("FDIV", False), 0x1E601800: ("FDIV", True),
    0x1E205800: ("FMIN", False), 0x1E605800: ("FMIN", True),
    0x1E204800: ("FMAX", False), 0x1E604800: ("FMAX", True),
}
_A64_FP_UN = {
    0x1E20C000: ("FABS", False), 0x1E60C000: ("FABS", True),
    0x1E214000: ("FNEG", False), 0x1E614000: ("FNEG", True),
    0x1E21C000: ("FSQRT", False), 0x1E61C000: ("FSQRT", True),
}
# scalar FP conversion keys (mask rn/rd bits)
_A64_FP_CVTZS = {0x1E380000: False, 0x1E780000: False,
                 0x9E380000: True, 0x9E780000: True}
_A64_FP_CVTZU = {0x1E390000: False, 0x1E790000: False,
                 0x9E390000: True, 0x9E790000: True}
_A64_SCVTF = {0x1E220000: False, 0x1E620000: False,
              0x9E220000: True, 0x9E620000: True}
_A64_UCVTF = {0x1E230000: False, 0x1E630000: False,
              0x9E230000: True, 0x9E630000: True}


def _a64_reg(x: str) -> int:
    r = _A64_REGS.get(x.strip().upper())
    if r is None:
        raise AsmError("bad ARMv8 register %r" % x)
    return r


def _a64_64(x: str) -> bool:
    u = x.strip().upper()
    return u.startswith("X") or u in ("SP", "XZR", "LR", "FP")


def _a64_fp(x: str) -> tuple[int, bool]:
    r = _A64_FPREGS.get(x.strip().upper())
    if r is None:
        raise AsmError("bad ARMv8 FP register %r" % x)
    return r


def _a64_mem(spec: str, labels: dict[str, int]
             ) -> tuple[int, int, bool, bool, int | None, int, int | None]:
    s = spec.strip()
    pre = False
    if s.endswith("!"):
        pre = True
        s = s[:-1].strip()
    if not s.startswith("["):
        raise AsmError("bad ARMv8 memory operand")
    close = s.find("]")
    if close < 0:
        raise AsmError("bad ARMv8 memory operand")
    inner = [p.strip() for p in s[1:close].split(",")]
    if not inner or not inner[0]:
        raise AsmError("bad ARMv8 memory operand")
    if len(inner) > 3:
        raise AsmError("bad ARMv8 memory operand")
    rn = _a64_reg(inner[0])
    off = 0
    rm: int | None = None
    option = 3
    shift_amount: int | None = None
    if len(inner) >= 2:
        token = inner[1].strip()
        if token.upper() not in _A64_REGS:
            off = _int_value(token, labels)
            if len(inner) > 2:
                raise AsmError("bad ARMv8 memory operand")
        else:
            rm = _a64_reg(inner[1])
            option = 3 if _a64_64(inner[1]) else 2
            if len(inner) == 3:
                ext = inner[2].strip().upper()
                m = re.fullmatch(r"LSL\s*#?\s*(\d+)", ext)
                if m:
                    option = 3
                    shift_amount = int(m.group(1))
                else:
                    m = re.fullmatch(
                        r"(UXTW|SXTW|UXTX|SXTX)\s*(?:#?\s*(\d+))?",
                        ext)
                    if not m:
                        raise AsmError("bad ARMv8 extend")
                    option = {"UXTW": 2, "SXTW": 6,
                              "UXTX": 3, "SXTX": 7}[m.group(1)]
                    if m.group(2) is not None:
                        shift_amount = int(m.group(2))
                if option in (3, 7) and not _a64_64(inner[1]):
                    raise AsmError("bad ARMv8 extend register")
                if option in (2, 6) and _a64_64(inner[1]):
                    raise AsmError("bad ARMv8 extend register")
    rest = s[close + 1:].strip()
    post = False
    if rest:
        if pre or rm is not None:
            raise AsmError("bad ARMv8 memory operand")
        if rest.startswith(","):
            rest = rest[1:].strip()
        if not rest or len(inner) > 1:
            raise AsmError("bad ARMv8 memory operand")
        post = True
        off = _int_value(rest, labels)
    return rn, off, pre, post, rm, option, shift_amount


def _a64_sext(value: int, bits: int) -> int:
    if value & (1 << (bits - 1)):
        return value - (1 << bits)
    return value


def _a64_ror_width(value: int, amount: int, width: int) -> int:
    mask = (1 << width) - 1
    value &= mask
    amount %= width
    if amount == 0:
        return value
    return ((value >> amount) | (value << (width - amount))) & mask


def _a64_logical_imm(value: int, sf: bool) -> tuple[int, int, int]:
    width = 64 if sf else 32
    value &= (1 << width) - 1
    for esize in (2, 4, 8, 16, 32, 64):
        if esize > width:
            break
        pattern = value & ((1 << esize) - 1)
        repeated = 0
        for shift in range(0, width, esize):
            repeated |= pattern << shift
        if repeated != value:
            continue
        for ones in range(1, esize):
            base = (1 << ones) - 1
            for rot in range(esize):
                if _a64_ror_width(base, rot, esize) != pattern:
                    continue
                if esize == 64:
                    return 1, rot, ones - 1
                elem_bits = esize.bit_length() - 1
                imms = ((~((1 << (elem_bits + 1)) - 1)) & 0x3F) | \
                    (ones - 1)
                return 0, rot, imms
    raise AsmError("ARMv8 logical immediate not encodable")


def _a64_decode_logical_imm(n: int, immr: int, imms: int,
                            sf: bool) -> int | None:
    width = 64 if sf else 32
    if n and not sf:
        return None
    if n:
        elem_bits = 6
    else:
        inv = (~imms) & 0x3F
        if inv == 0:
            return None
        elem_bits = inv.bit_length() - 1
    esize = 1 << elem_bits
    if esize > width:
        return None
    levels = esize - 1
    s = imms & levels
    r = immr & levels
    if s == levels:
        return None
    welem = (1 << (s + 1)) - 1
    welem = _a64_ror_width(welem, r, esize)
    value = 0
    for shift in range(0, width, esize):
        value |= welem << shift
    return value


class AsmARM64(Assembler):
    def _normalize(self, mn: str, ops: list[str], state: object
                   ) -> list[str]:
        base, _cond = self._split(mn)
        if base in ("LDR", "STR", "LDRB", "STRB", "LDRH", "STRH",
                    "LDRSB", "LDRSH", "LDRSW", "LDUR", "STUR",
                    "LDURB", "STURB", "LDURH", "STURH", "LDURSB",
                    "LDURSH", "LDURSW"):
            index = 1
        elif base in ("LDP", "STP", "LDNP", "STNP"):
            index = 2
        else:
            return ops
        if index + 1 < len(ops) and ops[index].startswith("[") and \
                ops[index].endswith("]"):
            joined = ops[index] + "," + ops[index + 1]
            ops = ops[:index] + [joined] + ops[index + 2:]
        return ops

    def _size(self, mn: str, ops: list[str]) -> int:
        return len(self._encode(mn, ops, 0, _AnyLabels()))

    def _split(self, mn: str) -> tuple[str, int]:
        u = mn.upper()
        if u.startswith("B.") and u[2:] in _A64_COND:
            return "Bcond", _A64_COND[u[2:]]
        if u.startswith("B") and len(u) > 1 and u[1:] in _A64_COND:
            return "Bcond", _A64_COND[u[1:]]
        return u, 14

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        base, cond = self._split(mn)
        sizing = isinstance(labels, _AnyLabels)

        def val(x: str) -> int:
            return _int_value(x, labels)

        def w(*values: int) -> bytes:
            return b"".join((v & 0xFFFFFFFF).to_bytes(4, "little")
                            for v in values)

        def shift(text: str, sf: bool, ror: bool = True) -> tuple[int, int]:
            m = re.fullmatch(r"(LSL|LSR|ASR|ROR)\s*#?\s*(\d+)",
                             text.strip(), re.I)
            if not m:
                raise AsmError("bad ARMv8 shift")
            kind = m.group(1).upper()
            if kind == "ROR" and not ror:
                raise AsmError("bad ARMv8 shift")
            typ = {"LSL": 0, "LSR": 1, "ASR": 2, "ROR": 3}[kind]
            amount = int(m.group(2))
            if not 0 <= amount < (64 if sf else 32):
                raise AsmError("bad ARMv8 shift amount")
            return typ, amount

        def fixed_addr(spec: str) -> int:
            rn, off, pre, post, mem_rm, _option, _shift = \
                _a64_mem(spec, labels)
            if off or pre or post or mem_rm is not None:
                raise AsmError("bad ARMv8 exclusive address")
            return rn

        if base in ("MRS", "MSR"):
            if len(ops) != 2:
                raise AsmError("bad ARMv8 system-register operands")
            if base == "MRS":
                reg_name = ops[0]
                sys_name = ops[1].strip().upper()
            else:
                sys_name = ops[0].strip().upper()
                reg_name = ops[1]
            if not _a64_64(reg_name):
                raise AsmError("ARMv8 system registers use X registers")
            rt = _a64_reg(reg_name)
            base_word = _A64_SYSREGS.get(sys_name)
            if base_word is None:
                raise AsmError("unknown ARMv8 system register %s" % sys_name)
            if base == "MSR":
                base_word &= ~(1 << 21)
            return w(base_word | rt)
        if base in ("FADD", "FSUB", "FMUL", "FDIV", "FMIN", "FMAX"):
            rd, double = _a64_fp(ops[0])
            rn, rn_double = _a64_fp(ops[1])
            rm, rm_double = _a64_fp(ops[2])
            if not (double == rn_double == rm_double):
                raise AsmError("ARMv8 FP registers must match in size")
            opb = {"FADD": 0x1E202800, "FSUB": 0x1E203800,
                   "FMUL": 0x1E200800, "FDIV": 0x1E201800,
                   "FMIN": 0x1E205800, "FMAX": 0x1E204800}[base]
            if double:
                opb |= 0x00400000
            return w(opb | (rm << 16) | (rn << 5) | rd)
        if base in ("FABS", "FNEG", "FSQRT"):
            rd, double = _a64_fp(ops[0])
            rn, rn_double = _a64_fp(ops[1])
            if double != rn_double:
                raise AsmError("ARMv8 FP registers must match in size")
            opb = {"FABS": 0x1E20C000, "FNEG": 0x1E214000,
                   "FSQRT": 0x1E21C000}[base]
            if double:
                opb |= 0x00400000
            return w(opb | (rn << 5) | rd)
        if base in ("FCVTZS", "FCVTZU", "SCVTF", "UCVTF"):
            if len(ops) != 2:
                raise AsmError("bad ARMv8 conversion operands")
            if base in ("FCVTZS", "FCVTZU"):
                rd = _a64_reg(ops[0].strip().upper())
                rn, src_double = _a64_fp(ops[1].strip().upper())
                is64 = _a64_64(ops[0].strip().upper())
                opb = 0x1E380000 if base == "FCVTZS" else 0x1E390000
                if src_double:
                    opb |= 0x00400000
                if is64:
                    opb |= 0x80000000
                return w(opb | (rn << 5) | rd)
            rd, dst_double = _a64_fp(ops[0].strip().upper())
            rn = _a64_reg(ops[1].strip().upper())
            is64 = _a64_64(ops[1].strip().upper())
            opb = 0x1E220000 if base == "SCVTF" else 0x1E230000
            if dst_double:
                opb |= 0x00400000
            if is64:
                opb |= 0x80000000
            return w(opb | (rn << 5) | rd)
        if base == "FCVT":
            if len(ops) != 2:
                raise AsmError("bad ARMv8 FCVT operands")
            rd, dst_double = _a64_fp(ops[0].strip().upper())
            rn, src_double = _a64_fp(ops[1].strip().upper())
            if dst_double == src_double:
                raise AsmError("ARMv8 FCVT needs S/D conversion")
            opb = 0x1E22C000 if dst_double else 0x1E624000
            return w(opb | (rn << 5) | rd)
        if base == "FMOV":
            if len(ops) != 2:
                raise AsmError("bad ARMv8 FMOV operands")
            dst_fp = ops[0].strip().upper() in _A64_FPREGS
            src_fp = ops[1].strip().upper() in _A64_FPREGS
            if dst_fp and src_fp:
                rd, double = _a64_fp(ops[0])
                rn, rn_double = _a64_fp(ops[1])
                if double != rn_double:
                    raise AsmError("ARMv8 FP registers must match in size")
                opb = 0x1E204000
                if double:
                    opb |= 0x00400000
                return w(opb | (rn << 5) | rd)
            if dst_fp:
                rd, double = _a64_fp(ops[0])
                if _a64_64(ops[1]):
                    if not double:
                        raise AsmError("bad ARMv8 FMOV register pair")
                    return w(0x9E670000 | (_a64_reg(ops[1]) << 5) | rd)
                if double:
                    raise AsmError("bad ARMv8 FMOV register pair")
                return w(0x1E270000 | (_a64_reg(ops[1]) << 5) | rd)
            if src_fp:
                rn, double = _a64_fp(ops[1])
                if _a64_64(ops[0]):
                    if not double:
                        raise AsmError("bad ARMv8 FMOV register pair")
                    return w(0x9E660000 | (rn << 5) | _a64_reg(ops[0]))
                if double:
                    raise AsmError("bad ARMv8 FMOV register pair")
                return w(0x1E260000 | (rn << 5) | _a64_reg(ops[0]))
            raise AsmError("bad ARMv8 FMOV operands")
        if base == "FCMP":
            if len(ops) != 2:
                raise AsmError("bad ARMv8 FCMP operands")
            rn, double = _a64_fp(ops[0])
            if ops[1].strip().startswith("#"):
                try:
                    zero = float(ops[1].strip()[1:]) == 0.0
                except ValueError:
                    zero = False
                if not zero:
                    raise AsmError("FCMP only supports #0.0 immediates")
                opb = 0x1E202008
                if double:
                    opb |= 0x00400000
                return w(opb | (rn << 5))
            rm, rm_double = _a64_fp(ops[1])
            if double != rm_double:
                raise AsmError("ARMv8 FP registers must match in size")
            opb = 0x1E202000
            if double:
                opb |= 0x00400000
            return w(opb | (rm << 16) | (rn << 5))
        if base == "NOP":
            return w(0xD503201F)
        if base == "RET":
            rm = _a64_reg(ops[0]) if ops else 30
            return w(0xD65F0000 | (rm << 5))
        if base == "BR":
            return w(0xD61F0000 | (_a64_reg(ops[0]) << 5))
        if base == "BLR":
            return w(0xD63F0000 | (_a64_reg(ops[0]) << 5))
        if base in ("WFI", "WFE", "SEV", "YIELD"):
            return w({"WFI": 0xD503207F, "WFE": 0xD503205F,
                      "SEV": 0xD503209F, "YIELD": 0xD503203F}[base])
        if base in ("DMB", "DSB", "ISB"):
            option = 0xF
            if ops:
                opt = ops[0].strip().upper()
                if opt not in _A64_BARRIERS:
                    raise AsmError("bad ARMv8 barrier option")
                option = _A64_BARRIERS[opt]
            opb = {"DMB": 0xD50330BF, "DSB": 0xD503309F,
                   "ISB": 0xD50330DF}[base]
            return w(opb | (option << 8))
        if base == "SVC":
            return w(0xD4000001 | ((val(ops[0]) & 0xFFFF) << 5))
        if base == "BRK":
            return w(0xD4200000 | ((val(ops[0]) & 0xFFFF) << 5))
        if base in ("B", "BL"):
            off = val(ops[0]) - pc
            if not sizing and (off & 3 or not -(1 << 27) <= off < (1 << 27)):
                raise AsmError("ARMv8 branch out of range")
            return w((0x94000000 if base == "BL" else 0x14000000) |
                     ((off >> 2) & 0x3FFFFFF))
        if base == "Bcond":
            off = val(ops[0]) - pc
            if not sizing and (off & 3 or not -(1 << 20) <= off < (1 << 20)):
                raise AsmError("ARMv8 branch out of range")
            return w(0x54000000 | (((off >> 2) & 0x7FFFF) << 5) | cond)
        if base in ("CBZ", "CBNZ"):
            rt = _a64_reg(ops[0])
            off = val(ops[1]) - pc
            if not sizing and (off & 3 or not -(1 << 20) <= off < (1 << 20)):
                raise AsmError("ARMv8 compare branch out of range")
            opb = 0x34000000 if base == "CBZ" else 0x35000000
            if _a64_64(ops[0]):
                opb |= 0x80000000
            return w(opb | (((off >> 2) & 0x7FFFF) << 5) | rt)
        if base in ("TBZ", "TBNZ"):
            rt = _a64_reg(ops[0])
            bit = val(ops[1])
            off = val(ops[2]) - pc
            if not 0 <= bit < 64:
                raise AsmError("bad ARMv8 bit number")
            if not sizing and (off & 3 or not -(1 << 15) <= off < (1 << 15)):
                raise AsmError("bad ARMv8 test branch offset")
            opb = 0x36000000 if base == "TBZ" else 0x37000000
            return w(opb | ((bit & 0x1F) << 19) |
                     (((bit >> 5) & 1) << 31) |
                     (((off >> 2) & 0x3FFF) << 5) | rt)
        if base == "ADR":
            rd = _a64_reg(ops[0])
            delta = val(ops[1]) - pc
            if not sizing and not -(1 << 20) <= delta < (1 << 20):
                raise AsmError("bad ARMv8 ADR offset")
            return w(0x10000000 | ((delta & 3) << 29) |
                     (((delta >> 2) & 0x7FFFF) << 5) | rd)
        if base == "ADRP":
            rd = _a64_reg(ops[0])
            target = val(ops[1])
            delta = (target & ~0xFFF) - (pc & ~0xFFF)
            if not sizing and not -(1 << 32) <= delta < (1 << 32):
                raise AsmError("bad ARMv8 ADRP offset")
            imm = (delta >> 12) & 0x1FFFFF
            return w(0x90000000 | ((imm & 3) << 29) |
                     (((imm >> 2) & 0x7FFFF) << 5) | rd)
        if base in ("MOVZ", "MOVN", "MOVK"):
            rd = _a64_reg(ops[0])
            value = val(ops[1])
            shift_amount = 0
            if len(ops) > 2:
                m = re.fullmatch(r"LSL\s*#?\s*(\d+)", ops[2].strip(), re.I)
                if not m:
                    raise AsmError("bad ARMv8 move-wide shift")
                shift_amount = int(m.group(1))
            if shift_amount % 16 or shift_amount > 48:
                raise AsmError("bad ARMv8 move-wide shift")
            if not 0 <= value <= 0xFFFF:
                raise AsmError("bad ARMv8 move-wide immediate")
            opb = {"MOVZ": 0x52800000, "MOVN": 0x12800000,
                   "MOVK": 0x72800000}[base]
            if _a64_64(ops[0]):
                opb |= 0x80000000
            return w(opb | ((shift_amount // 16) << 21) |
                     ((value & 0xFFFF) << 5) | rd)
        if base == "MOV" and len(ops) == 2 and ops[1].startswith("#"):
            rd = _a64_reg(ops[0])
            value = val(ops[1])
            sf = _a64_64(ops[0])
            if value < 0 or value >= (1 << (64 if sf else 32)):
                raise AsmError("ARMv8 MOV immediate out of range")
            out = [0xD2800000 | ((value & 0xFFFF) << 5) | rd]
            if sf:
                out[0] |= 0x80000000
            for i in range(1, 4 if sf else 2):
                part = (value >> (16 * i)) & 0xFFFF
                if part:
                    out.append((0xF2800000 if sf else 0x72800000) |
                               ((i & 3) << 21) | (part << 5) | rd)
            return w(*out)
        if base == "MOV" and len(ops) == 2:
            rd, rm = _a64_reg(ops[0]), _a64_reg(ops[1])
            opb = 0xAA0003E0 if _a64_64(ops[0]) else 0x2A0003E0
            return w(opb | (rm << 16) | rd)
        if base == "MVN":
            rd, rm = _a64_reg(ops[0]), _a64_reg(ops[1])
            opb = 0xAA2003E0 if _a64_64(ops[0]) else 0x2A2003E0
            return w(opb | (rm << 16) | rd)
        if base == "NEG":
            rd, rm = _a64_reg(ops[0]), _a64_reg(ops[1])
            opb = 0xCB0003E0 if _a64_64(ops[0]) else 0x4B0003E0
            return w(opb | (rm << 16) | rd)
        if base in ("ADD", "SUB", "ADDS", "SUBS", "CMP", "CMN"):
            if base in ("CMP", "CMN"):
                rn = _a64_reg(ops[0])
                rd = 31
                op2 = ops[1]
                sf = _a64_64(ops[0])
                shift_index = 2
            else:
                rd = _a64_reg(ops[0])
                rn = _a64_reg(ops[1])
                op2 = ops[2]
                sf = _a64_64(ops[0])
                shift_index = 3
            if op2.startswith("#"):
                imm = val(op2)
                if not 0 <= imm <= 0xFFF:
                    raise AsmError("bad ARMv8 immediate")
                shifted = 0
                if len(ops) > shift_index:
                    m = re.fullmatch(r"LSL\s*#?\s*12",
                                     ops[shift_index].strip(), re.I)
                    if not m:
                        raise AsmError("bad ARMv8 immediate shift")
                    shifted = 1
                opb = {"ADD": 0x11000000, "ADDS": 0x31000000,
                       "SUB": 0x51000000, "SUBS": 0x71000000,
                       "CMP": 0x71000000, "CMN": 0x31000000}[base]
                if sf:
                    opb |= 0x80000000
                return w(opb | (shifted << 22) | (imm << 10) |
                         (rn << 5) | rd)
            rm = _a64_reg(op2)
            typ, amount = 0, 0
            if len(ops) > shift_index:
                typ, amount = shift(ops[-1], sf, ror=False)
            opb = {"ADD": 0x0B000000, "ADDS": 0x2B000000,
                   "SUB": 0x4B000000, "SUBS": 0x6B000000,
                   "CMP": 0x6B000000, "CMN": 0x2B000000}[base]
            if sf:
                opb |= 0x80000000
            return w(opb | (typ << 22) | (rm << 16) | (amount << 10) |
                     (rn << 5) | rd)
        if base in ("ADC", "ADCS", "SBC", "SBCS"):
            rd, rn, rm = _a64_reg(ops[0]), _a64_reg(ops[1]), _a64_reg(ops[2])
            opb = {"ADC": 0x1A000000, "ADCS": 0x3A000000,
                   "SBC": 0x5A000000, "SBCS": 0x7A000000}[base]
            if _a64_64(ops[0]):
                opb |= 0x80000000
            return w(opb | (rm << 16) | (rn << 5) | rd)
        if base in ("CCMP", "CCMN"):
            if len(ops) != 4:
                raise AsmError("bad ARMv8 conditional compare")
            rn = _a64_reg(ops[0])
            sf = _a64_64(ops[0])
            opb = 0x7A400000 if base == "CCMP" else 0x3A400000
            if sf:
                opb |= 0x80000000
            if ops[1].startswith("#"):
                imm = val(ops[1])
                if not 0 <= imm <= 31:
                    raise AsmError("bad ARMv8 conditional compare immediate")
                opb |= 0x800 | (imm << 16)
            else:
                opb |= _a64_reg(ops[1]) << 16
            nzcv = val(ops[2])
            if not 0 <= nzcv <= 15:
                raise AsmError("bad ARMv8 conditional compare flags")
            cnd = _A64_COND.get(ops[3].strip().upper())
            if cnd is None:
                raise AsmError("bad ARMv8 condition")
            return w(opb | (cnd << 12) | (rn << 5) | nzcv)
        if base in ("AND", "ORR", "EOR", "ANDS", "TST", "BIC",
                    "ORN", "EON", "BICS"):
            if base == "TST":
                rn = _a64_reg(ops[0])
                rd = 31
                sf = _a64_64(ops[0])
                op2 = ops[1]
                shift_index = 2
            else:
                rd = _a64_reg(ops[0])
                rn = _a64_reg(ops[1])
                sf = _a64_64(ops[0])
                op2 = ops[2]
                shift_index = 3
            if op2.startswith("#"):
                if len(ops) > shift_index:
                    raise AsmError("bad ARMv8 logical immediate")
                value = val(op2)
                mask = (1 << (64 if sf else 32)) - 1
                if base in ("BIC", "ORN", "EON", "BICS"):
                    value = (~value) & mask
                opc = {"AND": 0, "BIC": 0, "ORR": 1, "ORN": 1,
                       "EOR": 2, "EON": 2, "ANDS": 3, "BICS": 3,
                       "TST": 3}[base]
                n, immr, imms = _a64_logical_imm(value, sf)
                opb = 0x12000000 | (int(sf) << 31) | (opc << 29) | \
                    (n << 22) | (immr << 16) | (imms << 10)
                return w(opb | (rn << 5) | rd)
            if base == "TST":
                rm = _a64_reg(ops[1])
                typ, amount = 0, 0
                if len(ops) > 2:
                    typ, amount = shift(ops[2], sf)
            else:
                rm = _a64_reg(ops[2])
                typ, amount = 0, 0
                if len(ops) > 3:
                    typ, amount = shift(ops[3], sf)
            opb = {"AND": 0x0A000000, "BIC": 0x0A200000,
                   "ORR": 0x2A000000, "ORN": 0x2A200000,
                   "EOR": 0x4A000000, "EON": 0x4A200000,
                   "ANDS": 0x6A000000, "BICS": 0x6A200000,
                   "TST": 0x6A000000}[base]
            if sf:
                opb |= 0x80000000
            return w(opb | (typ << 22) | (rm << 16) | (amount << 10) |
                     (rn << 5) | rd)
        if base in ("MUL", "MADD", "MSUB"):
            if base == "MUL":
                rd, rn, rm = _a64_reg(ops[0]), _a64_reg(ops[1]), _a64_reg(ops[2])
                ra = 31
                opb = 0x1B000000
            else:
                rd, rn, rm, ra = (_a64_reg(ops[0]), _a64_reg(ops[1]),
                                  _a64_reg(ops[2]), _a64_reg(ops[3]))
                opb = 0x1B000000 if base == "MADD" else 0x1B008000
            if _a64_64(ops[0]):
                opb |= 0x80000000
            return w(opb | (rm << 16) | (ra << 10) | (rn << 5) | rd)
        if base in ("SMULH", "UMULH"):
            rd, rn, rm = _a64_reg(ops[0]), _a64_reg(ops[1]), _a64_reg(ops[2])
            if not all(_a64_64(x) for x in (ops[0], ops[1], ops[2])):
                raise AsmError("SMULH/UMULH need X registers")
            opb = 0x9B407C00 if base == "SMULH" else 0x9BC07C00
            return w(opb | (rm << 16) | (rn << 5) | rd)
        if base in ("SMADDL", "SMSUBL", "UMADDL", "UMSUBL"):
            rd, rn, rm, ra = (_a64_reg(ops[0]), _a64_reg(ops[1]),
                              _a64_reg(ops[2]), _a64_reg(ops[3]))
            if not _a64_64(ops[0]) or not _a64_64(ops[3]) or \
                    _a64_64(ops[1]) or _a64_64(ops[2]):
                raise AsmError("bad ARMv8 long multiply registers")
            opb = {"SMADDL": 0x9B200000, "SMSUBL": 0x9B208000,
                   "UMADDL": 0x9BA00000, "UMSUBL": 0x9BA08000}[base]
            return w(opb | (rm << 16) | (ra << 10) | (rn << 5) | rd)
        if base in ("UDIV", "SDIV", "LSLV", "LSRV", "ASRV", "RORV"):
            rd, rn, rm = _a64_reg(ops[0]), _a64_reg(ops[1]), _a64_reg(ops[2])
            opb = {"UDIV": 0x1AC00800, "SDIV": 0x1AC00C00,
                   "LSLV": 0x1AC02000, "LSRV": 0x1AC02400,
                   "ASRV": 0x1AC02800, "RORV": 0x1AC02C00}[base]
            if _a64_64(ops[0]):
                opb |= 0x80000000
            return w(opb | (rm << 16) | (rn << 5) | rd)
        if base in ("CSET", "CSETM"):
            rd = _a64_reg(ops[0])
            cnd = _A64_COND.get(ops[1].strip().upper())
            if cnd is None:
                raise AsmError("bad ARMv8 condition")
            opb = 0x1A800400 if base == "CSET" else 0x5A800000
            if _a64_64(ops[0]):
                opb |= 0x80000000
            return w(opb | (31 << 16) | ((cnd ^ 1) << 12) |
                     (31 << 5) | rd)
        if base in ("CINC", "CINV", "CNEG"):
            rd = _a64_reg(ops[0])
            rn = _a64_reg(ops[1])
            cnd = _A64_COND.get(ops[2].strip().upper())
            if cnd is None:
                raise AsmError("bad ARMv8 condition")
            opb = {"CINC": 0x1A800400, "CINV": 0x5A800000,
                   "CNEG": 0x5A800400}[base]
            if _a64_64(ops[0]):
                opb |= 0x80000000
            return w(opb | (rn << 16) | ((cnd ^ 1) << 12) |
                     (rn << 5) | rd)
        if base in ("CSEL", "CSINC", "CSINV", "CSNEG"):
            rd, rn, rm = _a64_reg(ops[0]), _a64_reg(ops[1]), _a64_reg(ops[2])
            cnd = _A64_COND.get(ops[3].strip().upper())
            if cnd is None:
                raise AsmError("bad ARMv8 condition")
            opb = {"CSEL": 0x1A800000, "CSINC": 0x1A800400,
                   "CSINV": 0x5A800000, "CSNEG": 0x5A800400}[base]
            if _a64_64(ops[0]):
                opb |= 0x80000000
            return w(opb | (rm << 16) | (cnd << 12) | (rn << 5) | rd)
        if base in ("SBFX", "UBFX", "BFI", "BFC"):
            rd = _a64_reg(ops[0])
            sf = _a64_64(ops[0])
            bits = 64 if sf else 32
            if base in ("SBFX", "UBFX"):
                rn = _a64_reg(ops[1])
                lsb = val(ops[2])
                width = val(ops[3])
                if not 0 <= lsb < bits or not 1 <= width <= bits - lsb:
                    raise AsmError("bad ARMv8 bit-field width")
                immr = lsb
                imms = lsb + width - 1
                opb = 0x13000000 if base == "SBFX" else 0x53000000
            elif base == "BFI":
                rn = _a64_reg(ops[1])
                lsb = val(ops[2])
                width = val(ops[3])
                if not 0 <= lsb < bits or not 1 <= width <= bits - lsb:
                    raise AsmError("bad ARMv8 bit-field width")
                immr = (-lsb) % bits
                imms = width - 1
                opb = 0x33000000
            else:
                rn = 31
                lsb = val(ops[1])
                width = val(ops[2])
                if not 0 <= lsb < bits or not 1 <= width <= bits - lsb:
                    raise AsmError("bad ARMv8 bit-field width")
                immr = (-lsb) % bits
                imms = width - 1
                opb = 0x33000000
            if sf:
                opb |= 0x80400000
            return w(opb | (immr << 16) | (imms << 10) |
                     (rn << 5) | rd)
        if base in ("SXTB", "SXTH", "SXTW", "UXTB", "UXTH"):
            rd, rn = _a64_reg(ops[0]), _a64_reg(ops[1])
            if base == "SXTB":
                opb, immr, imms = 0x13001C00, 0, 7
            elif base == "SXTH":
                opb, immr, imms = 0x13003C00, 0, 15
            elif base == "SXTW":
                opb, immr, imms = 0x93407C00, 0, 31
            elif base == "UXTB":
                opb, immr, imms = 0x53001C00, 0, 7
            else:
                opb, immr, imms = 0x53003C00, 0, 15
            if base in ("SXTB", "SXTH") and _a64_64(ops[0]):
                opb |= 0x80400000
            return w(opb | (immr << 16) | (imms << 10) |
                     (rn << 5) | rd)
        if base in ("LSL", "LSR", "ASR", "ROR", "EXTR"):
            rd, rn = _a64_reg(ops[0]), _a64_reg(ops[1])
            sf = _a64_64(ops[0])
            bits = 64 if sf else 32
            if base == "EXTR":
                rm = _a64_reg(ops[2])
                amount = val(ops[3])
            else:
                rm = rn
                amount = val(ops[2])
            if not 0 <= amount < bits:
                raise AsmError("bad ARMv8 shift amount")
            if base == "ROR" or base == "EXTR":
                opb = 0x13800000
                if sf:
                    opb |= 0x80400000
                return w(opb | (rm << 16) | (amount << 10) |
                         (rn << 5) | rd)
            if base == "LSL":
                immr = (-amount) % bits
                imms = bits - 1 - amount
                opb = 0x53000000
            elif base == "LSR":
                immr = amount
                imms = bits - 1
                opb = 0x53000000
            else:
                immr = amount
                imms = bits - 1
                opb = 0x13000000
            if sf:
                opb |= 0x80400000
            return w(opb | (immr << 16) | (imms << 10) |
                     (rn << 5) | rd)
        if base in ("REV", "REV16", "REV32", "RBIT", "CLZ"):
            rd, rn = _a64_reg(ops[0]), _a64_reg(ops[1])
            sf = _a64_64(ops[0])
            if base == "REV32" and not sf:
                raise AsmError("REV32 needs an X register")
            if base == "REV":
                opb = 0xDAC00C00 if sf else 0x5AC00800
            elif base == "REV16":
                opb = 0x5AC00400 | (0x80000000 if sf else 0)
            elif base == "REV32":
                opb = 0xDAC00800
            elif base == "RBIT":
                opb = 0x5AC00000 | (0x80000000 if sf else 0)
            else:
                opb = 0x5AC01000 | (0x80000000 if sf else 0)
            return w(opb | (rn << 5) | rd)
        if base in ("LDXR", "LDAXR"):
            if len(ops) != 2:
                raise AsmError("bad ARMv8 exclusive operands")
            rd = _a64_reg(ops[0])
            size = 3 if _a64_64(ops[0]) else 2
            rn = fixed_addr(ops[1])
            opb = {"LDXR": 0x085F7C00,
                   "LDAXR": 0x085FFC00}[base] | (size << 30)
            return w(opb | (rn << 5) | rd)
        if base in ("STXR", "STLXR"):
            if len(ops) != 3:
                raise AsmError("bad ARMv8 exclusive operands")
            rs = _a64_reg(ops[0])
            rt = _a64_reg(ops[1])
            if _a64_64(ops[0]):
                raise AsmError("STXR status must be a W register")
            size = 3 if _a64_64(ops[1]) else 2
            rn = fixed_addr(ops[2])
            opb = {"STXR": 0x08007C00,
                   "STLXR": 0x0800FC00}[base] | (size << 30)
            return w(opb | (rs << 16) | (rn << 5) | rt)
        if base in ("LDXP", "LDAXP"):
            if len(ops) != 3:
                raise AsmError("bad ARMv8 exclusive operands")
            rt = _a64_reg(ops[0])
            rt2 = _a64_reg(ops[1])
            if _a64_64(ops[0]) != _a64_64(ops[1]):
                raise AsmError("bad ARMv8 exclusive pair")
            size = 3 if _a64_64(ops[0]) else 2
            rn = fixed_addr(ops[2])
            opb = {"LDXP": 0x087F0000,
                   "LDAXP": 0x087F8000}[base] | (size << 30)
            return w(opb | (rt2 << 10) | (rn << 5) | rt)
        if base in ("STXP", "STLXP"):
            if len(ops) != 4:
                raise AsmError("bad ARMv8 exclusive operands")
            rs = _a64_reg(ops[0])
            rt = _a64_reg(ops[1])
            rt2 = _a64_reg(ops[2])
            if _a64_64(ops[0]):
                raise AsmError("STXP status must be a W register")
            if _a64_64(ops[1]) != _a64_64(ops[2]):
                raise AsmError("bad ARMv8 exclusive pair")
            size = 3 if _a64_64(ops[1]) else 2
            rn = fixed_addr(ops[3])
            opb = {"STXP": 0x08200000,
                   "STLXP": 0x08208000}[base] | (size << 30)
            return w(opb | (rs << 16) | (rt2 << 10) |
                     (rn << 5) | rt)
        if base in ("LDAR", "LDARB", "LDARH",
                    "STLR", "STLRB", "STLRH"):
            if len(ops) != 2:
                raise AsmError("bad ARMv8 acquire/release operands")
            rt = _a64_reg(ops[0])
            load = base.startswith("LD")
            suffix = base[4:] if load else base[4:]
            if suffix == "":
                size = 3 if _a64_64(ops[0]) else 2
            elif suffix == "B":
                if _a64_64(ops[0]):
                    raise AsmError("byte transfer needs a W register")
                size = 0
            else:
                if _a64_64(ops[0]):
                    raise AsmError("halfword transfer needs a W register")
                size = 1
            rn = fixed_addr(ops[1])
            opb = (0x08DFFC00 if load else 0x089FFC00) | (size << 30)
            return w(opb | (rn << 5) | rt)
        if base in ("LDUR", "STUR", "LDURB", "STURB", "LDURH",
                    "STURH", "LDURSB", "LDURSH", "LDURSW"):
            rt = _a64_reg(ops[0])
            if base == "LDURSW" and not _a64_64(ops[0]):
                raise AsmError("LDURSW needs an X register")
            rn, off, pre, post, mem_rm, _option, _shift = \
                _a64_mem(ops[1], labels)
            if pre or post or mem_rm is not None:
                raise AsmError("bad ARMv8 unscaled address")
            if not -256 <= off <= 255:
                raise AsmError("bad ARMv8 unscaled offset")
            if base in ("LDUR", "STUR"):
                size = 3 if _a64_64(ops[0]) else 2
                opc = 1 if base == "LDUR" else 0
            elif base in ("LDURB", "STURB"):
                size, opc = 0, (1 if base == "LDURB" else 0)
            elif base in ("LDURH", "STURH"):
                size, opc = 1, (1 if base == "LDURH" else 0)
            elif base == "LDURSW":
                size, opc = 2, 2
            elif base == "LDURSB":
                size, opc = 0, (2 if _a64_64(ops[0]) else 3)
            else:
                size, opc = 1, (2 if _a64_64(ops[0]) else 3)
            return w(0x38000000 | (size << 30) | (opc << 22) |
                     ((off & 0x1FF) << 12) | (rn << 5) | rt)
        if base in ("LDR", "STR", "LDRB", "STRB", "LDRH", "STRH",
                    "LDRSB", "LDRSH", "LDRSW"):
            rt = _a64_reg(ops[0])
            if base == "LDRSW" and not _a64_64(ops[0]):
                raise AsmError("LDRSW needs an X register")
            if not ops[1].strip().startswith("["):
                if base not in ("LDR", "LDRSW"):
                    raise AsmError("bad ARMv8 literal load")
                opc = 2 if base == "LDRSW" else (1 if _a64_64(ops[0]) else 0)
                off = val(ops[1]) - pc
                if not sizing and (off & 3 or not -(1 << 20) <= off < (1 << 20)):
                    raise AsmError("bad ARMv8 literal offset")
                return w((0x18000000 | (opc << 30)) |
                         (((off >> 2) & 0x7FFFF) << 5) | rt)
            rn, off, pre, post, mem_rm, mem_option, mem_shift = \
                _a64_mem(ops[1], labels)
            if base in ("LDR", "STR"):
                size = 3 if _a64_64(ops[0]) else 2
                opc = 1 if base == "LDR" else 0
            elif base in ("LDRB", "STRB"):
                size, opc = 0, (1 if base == "LDRB" else 0)
            elif base in ("LDRH", "STRH"):
                size, opc = 1, (1 if base == "LDRH" else 0)
            elif base == "LDRSW":
                size, opc = 2, 2
            elif base == "LDRSB":
                size, opc = 0, (2 if _a64_64(ops[0]) else 3)
            else:
                size, opc = 1, (2 if _a64_64(ops[0]) else 3)
            if mem_rm is not None:
                if pre or post:
                    raise AsmError("bad ARMv8 register offset")
                if mem_shift not in (None, 0, size):
                    raise AsmError("bad ARMv8 register offset shift")
                scaled = 1 if mem_shift else 0
                return w(0x38200800 | (size << 30) | (opc << 22) |
                         (mem_rm << 16) | (mem_option << 13) |
                         (scaled << 12) | (rn << 5) | rt)
            if pre or post:
                if not -256 <= off <= 255:
                    raise AsmError("bad ARMv8 load/store offset")
                opb = 0x38000400 | (size << 30) | (opc << 22)
                if pre:
                    opb |= 0x800
                return w(opb | ((off & 0x1FF) << 12) |
                         (rn << 5) | rt)
            scale = 1 << size
            if off < 0 or off % scale or off // scale > 0xFFF:
                if -256 <= off <= 255:
                    return w(0x38000000 | (size << 30) | (opc << 22) |
                             ((off & 0x1FF) << 12) | (rn << 5) | rt)
                raise AsmError("bad ARMv8 load/store offset")
            return w(0x39000000 | (size << 30) | (opc << 22) |
                     ((off // scale) << 10) | (rn << 5) | rt)
        if base in ("LDP", "STP", "LDNP", "STNP"):
            rt = _a64_reg(ops[0])
            rt2 = _a64_reg(ops[1])
            rn, off, pre, post, mem_rm, _option, _shift = \
                _a64_mem(ops[2], labels)
            if mem_rm is not None:
                raise AsmError("bad ARMv8 pair address")
            sf = _a64_64(ops[0])
            scale = 8 if sf else 4
            if off % scale or not -64 <= off // scale <= 63:
                raise AsmError("bad ARMv8 pair offset")
            if base in ("LDNP", "STNP"):
                if pre or post:
                    raise AsmError("bad ARMv8 non-temporal pair address")
                opb = (0xA8400000 if base == "LDNP" else 0xA8000000) \
                    if sf else (0x28400000 if base == "LDNP"
                                else 0x28000000)
            else:
                opb = {
                    ("LDP", False): 0x29400000,
                    ("STP", False): 0x29000000,
                    ("LDP", True): 0xA9400000,
                    ("STP", True): 0xA9000000,
                }[(base, sf)]
                if pre:
                    opb |= 0x00800000
                elif post:
                    opb |= 0x00800000
                    opb &= ~0x01000000
            return w(opb | (((off // scale) & 0x7F) << 15) |
                     (rt2 << 10) | (rn << 5) | rt)
        raise AsmError("unknown ARMv8 instruction %s" % base)


class EmuARM64:
    SENTINEL = _A64_SENTINEL

    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def run(self, start: int, max_steps: int = 200000) -> int:
        x = [0] * 31
        pc = start & 0xFFFFFFFF
        x[30] = self.SENTINEL
        n = z = c = v = 0
        exclusive_addr: int | None = None
        sysregs = {name: 0 for name in _A64_SYSREGS}
        sysregs["CURRENTEL"] = 4
        fpregs = [0] * 32

        def fread(i: int, double: bool) -> float:
            if double:
                raw = fpregs[i].to_bytes(8, "little")
                return struct.unpack("<d", raw)[0]
            raw = (fpregs[i] & 0xFFFFFFFF).to_bytes(4, "little")
            return struct.unpack("<f", raw)[0]

        def fwrite(i: int, value: float, double: bool) -> None:
            if double:
                fpregs[i] = int.from_bytes(struct.pack("<d", value), "little")
            else:
                fpregs[i] = int.from_bytes(struct.pack("<f", value), "little")

        def fcmp(a: float, b: float) -> None:
            nonlocal n, z, c, v
            if math.isnan(a) or math.isnan(b):
                n = z = 0
                c = v = 1
            elif a == b:
                n = 0
                z = 1
                c = 1
                v = 0
            elif a < b:
                n = 1
                z = 0
                c = 0
                v = 0
            else:
                n = 0
                z = 0
                c = 1
                v = 0

        def rx(i: int) -> int:
            return x[i] if i < 31 else 0

        def wx(i: int, value: int, bits: int = 64) -> None:
            if i < 31:
                x[i] = value & ((1 << bits) - 1)

        def setnz(value: int, bits: int = 64) -> None:
            nonlocal n, z
            mask = (1 << bits) - 1
            value &= mask
            n = (value >> (bits - 1)) & 1
            z = int(value == 0)

        def add(a: int, b: int, bits: int, flags: bool = True,
                carry: int = 0) -> int:
            nonlocal c, v
            mask = (1 << bits) - 1
            total = (a & mask) + (b & mask) + carry
            result = total & mask
            if flags:
                c = int(total > mask)
                v = int(_a64_sext(result, bits) !=
                        _a64_sext(a, bits) + _a64_sext(b, bits) + carry)
                setnz(result, bits)
            return result

        def sub(a: int, b: int, bits: int, flags: bool = True,
                carry: int = 1) -> int:
            nonlocal c, v
            mask = (1 << bits) - 1
            total = (a & mask) - (b & mask) - (1 - carry)
            result = total & mask
            if flags:
                c = int(total >= 0)
                v = int(_a64_sext(result, bits) !=
                        _a64_sext(a, bits) - _a64_sext(b, bits) -
                        (1 - carry))
                setnz(result, bits)
            return result

        def cond_true(code: int) -> bool:
            return {
                0: z == 1, 1: z == 0, 2: c == 1, 3: c == 0,
                4: n == 1, 5: n == 0, 6: v == 1, 7: v == 0,
                8: c == 1 and z == 0, 9: c == 0 or z == 1,
                10: n == v, 11: n != v,
                12: z == 0 and n == v, 13: z == 1 or n != v,
                14: True,
            }.get(code, False)

        def simm(value: int, bits: int) -> int:
            return _a64_sext(value, bits)

        def shift_value(value: int, kind: int, amount: int, bits: int) -> int:
            mask = (1 << bits) - 1
            value &= mask
            if kind == 0:
                return (value << amount) & mask
            if kind == 1:
                return value >> amount
            if kind == 2:
                signed = _a64_sext(value, bits)
                return (signed >> amount) & mask
            if amount == 0:
                return value
            return ((value >> amount) | (value << (bits - amount))) & mask

        def bitfield(value: int, immr: int, imms: int,
                     bits: int) -> tuple[int, int]:
            value &= (1 << bits) - 1
            if imms >= immr:
                width = imms - immr + 1
                return (value >> immr) & ((1 << width) - 1), width
            width = imms + 1
            return (value << (bits - immr)) & ((1 << width) - 1), width

        def load_store(instr: int) -> None:
            size = (instr >> 30) & 3
            opc = (instr >> 22) & 3
            is_load = opc != 0
            width = 1 << size
            if opc == 2:
                signed = 64
            elif opc == 3:
                signed = 32
            else:
                signed = 0
            rn = (instr >> 5) & 0x1F
            rt = instr & 0x1F
            if (instr & 0x3B200C00) == 0x38200800:
                rm = (instr >> 16) & 0x1F
                option = (instr >> 13) & 7
                if option == 3:
                    off = rx(rm)
                elif option == 2:
                    off = rx(rm) & 0xFFFFFFFF
                elif option == 6:
                    off = _a64_sext(rx(rm) & 0xFFFFFFFF, 32)
                elif option == 7:
                    off = _a64_sext(rx(rm), 64)
                else:
                    raise AsmError("bad ARMv8 register offset")
                if instr & 0x1000:
                    off <<= size
                addr = (rx(rn) + off) & 0xFFFF
            elif (instr & 0x3B000000) == 0x39000000:
                imm = ((instr >> 10) & 0xFFF) * (1 << size)
                addr = (rx(rn) + imm) & 0xFFFF
            elif (instr & 0x3B000000) == 0x38000000 and \
                    not (instr & 0x400):
                imm = simm((instr >> 12) & 0x1FF, 9)
                addr = (rx(rn) + imm) & 0xFFFF
            else:
                imm = simm((instr >> 12) & 0x1FF, 9)
                pre = bool(instr & 0x800)
                if pre:
                    addr = (rx(rn) + imm) & 0xFFFFFFFF
                    wx(rn, addr)
                else:
                    addr = rx(rn)
                    wx(rn, (rx(rn) + imm) & 0xFFFFFFFF)
                addr &= 0xFFFF
            if is_load:
                value = _read_mem(self.mem, addr, width, "little")
                if signed == 32:
                    value = _a64_sext(value, width * 8) & 0xFFFFFFFF
                elif signed == 64:
                    value = _a64_sext(value, width * 8)
                wx(rt, value)
            else:
                _write_mem(self.mem, addr,
                           (rx(rt) & ((1 << (width * 8)) - 1)).to_bytes(
                               width, "little"))

        for _ in range(max_steps):
            if pc == self.SENTINEL:
                return x[0]
            instr_pc = pc
            instr = _read_mem(self.mem, pc & 0xFFFF, 4, "little")
            pc = (pc + 4) & 0xFFFFFFFF
            if instr == 0xD503201F:
                continue
            if (instr & 0xFFFFFFE0) in _A64_MRS:
                rt = instr & 0x1F
                name = _A64_MRS[instr & 0xFFFFFFE0]
                if name == "NZCV":
                    value = ((n << 31) | (z << 30) |
                             (c << 29) | (v << 28))
                else:
                    value = sysregs[name]
                wx(rt, value)
                continue
            if (instr & 0xFFFFFFE0) in _A64_MSR:
                rt = instr & 0x1F
                name = _A64_MSR[instr & 0xFFFFFFE0]
                value = rx(rt)
                if name == "NZCV":
                    n = (value >> 31) & 1
                    z = (value >> 30) & 1
                    c = (value >> 29) & 1
                    v = (value >> 28) & 1
                else:
                    sysregs[name] = value & 0xFFFFFFFFFFFFFFFF
                continue
            fp_key = instr & 0xFFE0FC00
            if fp_key in _A64_FP_BIN:
                mn, double = _A64_FP_BIN[fp_key]
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                rm = (instr >> 16) & 0x1F
                a = fread(rn, double)
                b = fread(rm, double)
                if mn == "FADD":
                    result = a + b
                elif mn == "FSUB":
                    result = a - b
                elif mn == "FMUL":
                    result = a * b
                elif mn == "FDIV":
                    if b == 0.0:
                        if a == 0.0:
                            result = math.nan
                        else:
                            result = math.copysign(math.inf, a) * \
                                math.copysign(1.0, b)
                    else:
                        result = a / b
                elif mn == "FMIN":
                    result = min(a, b)
                else:
                    result = max(a, b)
                fwrite(rd, result, double)
                continue
            un_key = instr & 0xFFFFFC00
            conv_key = instr & 0xFFFFFC00
            rd = instr & 0x1F
            rn = (instr >> 5) & 0x1F
            if conv_key in _A64_FP_CVTZS or conv_key in _A64_FP_CVTZU:
                double_src = bool(instr & 0x00400000)
                is64 = bool(instr & 0x80000000)
                fp_value = fread(rn, double_src)
                if conv_key in _A64_FP_CVTZS:
                    iv = int(fp_value)
                else:
                    iv = int(fp_value)
                    if iv < 0:
                        iv = 0
                wx(rd, iv, bits=64 if is64 else 32)
                continue
            if conv_key in _A64_SCVTF or conv_key in _A64_UCVTF:
                dst_double = bool(instr & 0x00400000)
                is64 = bool(instr & 0x80000000)
                raw = rx(rn)
                if conv_key in _A64_SCVTF:
                    if is64 and raw & (1 << 63):
                        raw -= 1 << 64
                    elif not is64 and raw & (1 << 31):
                        raw -= 1 << 32
                    fvalue = float(raw)
                else:
                    fvalue = float(raw & ((1 << (64 if is64 else 32)) - 1))
                fwrite(rd, fvalue, dst_double)
                continue
            if un_key == 0x1E22C000:
                fwrite(rd, fread(rn, False), True)
                continue
            if un_key == 0x1E624000:
                fwrite(rd, fread(rn, True), False)
                continue
            if un_key in _A64_FP_UN:
                mn, double = _A64_FP_UN[un_key]
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                fp_value = fread(rn, double)
                if mn == "FABS":
                    result = abs(fp_value)
                elif mn == "FNEG":
                    result = -fp_value
                else:
                    result = math.sqrt(fp_value) if fp_value >= 0.0 \
                        else math.nan
                fwrite(rd, result, double)
                continue
            if un_key in (0x1E204000, 0x1E604000):
                double = un_key == 0x1E604000
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                mask = 0xFFFFFFFFFFFFFFFF if double else 0xFFFFFFFF
                fpregs[rd] = fpregs[rn] & mask
                continue
            if un_key == 0x1E270000:
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                fpregs[rd] = rx(rn) & 0xFFFFFFFF
                continue
            if un_key == 0x1E260000:
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                wx(rd, fpregs[rn] & 0xFFFFFFFF, 32)
                continue
            if un_key == 0x9E670000:
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                fpregs[rd] = rx(rn) & 0xFFFFFFFFFFFFFFFF
                continue
            if un_key == 0x9E660000:
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                wx(rd, fpregs[rn])
                continue
            if fp_key in (0x1E202000, 0x1E602000) and \
                    not (instr & 0x8):
                double = fp_key == 0x1E602000
                rn = (instr >> 5) & 0x1F
                rm = (instr >> 16) & 0x1F
                fcmp(fread(rn, double), fread(rm, double))
                continue
            zero_key = instr & 0xFFE0FC1F
            if zero_key in (0x1E202008, 0x1E602008):
                double = zero_key == 0x1E602008
                rn = (instr >> 5) & 0x1F
                fcmp(fread(rn, double), 0.0)
                continue
            if (instr & 0xFFFFFC1F) == 0xD65F0000:
                pc = rx((instr >> 5) & 0x1F) & ~3
                continue
            if (instr & 0xFFFFFC1F) == 0xD61F0000:
                pc = rx((instr >> 5) & 0x1F) & ~3
                continue
            if (instr & 0xFFFFFC1F) == 0xD63F0000:
                x[30] = pc
                pc = rx((instr >> 5) & 0x1F) & ~3
                continue
            if (instr & 0x7C000000) in (0x14000000, 0x94000000):
                off = instr & 0x3FFFFFF
                if off & 0x2000000:
                    off -= 0x4000000
                if instr & 0x80000000:
                    x[30] = pc
                pc = (instr_pc + (off << 2)) & 0xFFFFFFFF
                continue
            if (instr & 0xFF000010) == 0x54000000:
                off = simm((instr >> 5) & 0x7FFFF, 19)
                if cond_true(instr & 0xF):
                    pc = (instr_pc + (off << 2)) & 0xFFFFFFFF
                continue
            if (instr & 0x7F000000) in (0x34000000, 0x35000000):
                rt = instr & 0x1F
                off = simm((instr >> 5) & 0x7FFFF, 19)
                sf = bool(instr & 0x80000000)
                value = rx(rt) & ((1 << (64 if sf else 32)) - 1)
                take = (value == 0) if (instr & 0x7F000000) == 0x34000000 \
                    else (value != 0)
                if take:
                    pc = (instr_pc + (off << 2)) & 0xFFFFFFFF
                continue
            if (instr & 0x7F000000) in (0x36000000, 0x37000000):
                rt = instr & 0x1F
                bit = ((instr >> 26) & 0x20) | ((instr >> 19) & 0x1F)
                off = simm((instr >> 5) & 0x3FFF, 14)
                take = bool((rx(rt) >> bit) & 1)
                if (instr & 0x7F000000) == 0x36000000:
                    take = not take
                if take:
                    pc = (instr_pc + (off << 2)) & 0xFFFFFFFF
                continue
            if (instr & 0x9F000000) == 0x90000000:
                rd = instr & 0x1F
                imm = (((instr >> 5) & 0x7FFFF) << 2) | ((instr >> 29) & 3)
                imm = simm(imm, 21)
                wx(rd, ((instr_pc & ~0xFFF) + (imm << 12)) & 0xFFFFFFFF)
                continue
            if (instr & 0x9F000000) == 0x10000000:
                rd = instr & 0x1F
                imm = (((instr >> 5) & 0x7FFFF) << 2) | ((instr >> 29) & 3)
                imm = simm(imm, 21)
                wx(rd, (instr_pc + imm) & 0xFFFFFFFF)
                continue
            if (instr & 0x7F800000) in (0x52800000, 0x12800000,
                                        0x72800000):
                sf = bool(instr & 0x80000000)
                hw = (instr >> 21) & 3
                imm = ((instr >> 5) & 0xFFFF) << (hw * 16)
                rd = instr & 0x1F
                bits = 64 if sf else 32
                mask = (1 << bits) - 1
                op = instr & 0x7F800000
                if op == 0x52800000:
                    value = imm
                elif op == 0x12800000:
                    value = (~imm) & mask
                else:
                    value = (rx(rd) & ~(0xFFFF << (hw * 16))) | imm
                wx(rd, value, bits)
                continue
            if (instr & 0x3A000000) == 0x28000000:
                sf = bool(instr & 0x80000000)
                load = bool(instr & 0x00400000)
                index = (instr >> 23) & 3
                scale = 8 if sf else 4
                off = simm((instr >> 15) & 0x7F, 7) * scale
                rn = (instr >> 5) & 0x1F
                rt = instr & 0x1F
                rt2 = (instr >> 10) & 0x1F
                base = rx(rn)
                if index == 3:
                    addr = base + off
                    wx(rn, addr)
                elif index == 1:
                    addr = base
                    wx(rn, base + off)
                elif index in (0, 2):
                    addr = base + off
                else:
                    raise AsmError("bad ARMv8 pair addressing")
                addr &= 0xFFFF
                if load:
                    wx(rt, _read_mem(self.mem, addr, scale, "little"))
                    wx(rt2, _read_mem(self.mem, (addr + scale) & 0xFFFF,
                                      scale, "little"))
                else:
                    _write_mem(self.mem, addr,
                               (rx(rt) & ((1 << (scale * 8)) - 1)).to_bytes(
                                   scale, "little"))
                    _write_mem(self.mem, (addr + scale) & 0xFFFF,
                               (rx(rt2) & ((1 << (scale * 8)) - 1)).to_bytes(
                                   scale, "little"))
                continue
            if (instr & 0x3FE0FC00) in (0x08007C00, 0x0800FC00):
                sf = ((instr >> 30) & 3) == 3
                size = 8 if sf else 4
                rs = (instr >> 16) & 0x1F
                rt = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                addr = rx(rn) & 0xFFFF
                if exclusive_addr == addr:
                    _write_mem(self.mem, addr,
                               (rx(rt) & ((1 << (size * 8)) - 1)).to_bytes(
                                   size, "little"))
                    exclusive_addr = None
                    wx(rs, 0, 32)
                else:
                    exclusive_addr = None
                    wx(rs, 1, 32)
                continue
            if (instr & 0x3FE08000) in (0x08200000, 0x08208000):
                sf = ((instr >> 30) & 3) == 3
                size = 8 if sf else 4
                rs = (instr >> 16) & 0x1F
                rt = instr & 0x1F
                rt2 = (instr >> 10) & 0x1F
                rn = (instr >> 5) & 0x1F
                addr = rx(rn) & 0xFFFF
                if exclusive_addr == addr:
                    _write_mem(self.mem, addr,
                               (rx(rt) & ((1 << (size * 8)) - 1)).to_bytes(
                                   size, "little"))
                    _write_mem(self.mem, (addr + size) & 0xFFFF,
                               (rx(rt2) & ((1 << (size * 8)) - 1)).to_bytes(
                                   size, "little"))
                    exclusive_addr = None
                    wx(rs, 0, 32)
                else:
                    exclusive_addr = None
                    wx(rs, 1, 32)
                continue
            if (instr & 0x3FFFFC00) in (0x085F7C00, 0x085FFC00):
                sf = ((instr >> 30) & 3) == 3
                size = 8 if sf else 4
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                addr = rx(rn) & 0xFFFF
                wx(rd, _read_mem(self.mem, addr, size, "little"))
                exclusive_addr = addr
                continue
            if (instr & 0x3FFF8000) in (0x087F0000, 0x087F8000):
                sf = ((instr >> 30) & 3) == 3
                size = 8 if sf else 4
                rt = instr & 0x1F
                rt2 = (instr >> 10) & 0x1F
                rn = (instr >> 5) & 0x1F
                addr = rx(rn) & 0xFFFF
                wx(rt, _read_mem(self.mem, addr, size, "little"))
                wx(rt2, _read_mem(self.mem, (addr + size) & 0xFFFF,
                                  size, "little"))
                exclusive_addr = addr
                continue
            if (instr & 0xFFFFFC00) in (
                    0x88DFFC00, 0xC8DFFC00, 0x08DFFC00, 0x48DFFC00,
                    0x889FFC00, 0xC89FFC00, 0x089FFC00, 0x489FFC00):
                op = instr & 0xFFFFFC00
                rt = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                addr = rx(rn) & 0xFFFF
                if op in (0x88DFFC00, 0xC8DFFC00, 0x08DFFC00,
                          0x48DFFC00):
                    size = {0x88DFFC00: 4, 0xC8DFFC00: 8,
                            0x08DFFC00: 1, 0x48DFFC00: 2}[op]
                    wx(rt, _read_mem(self.mem, addr, size, "little"))
                else:
                    size = {0x889FFC00: 4, 0xC89FFC00: 8,
                            0x089FFC00: 1, 0x489FFC00: 2}[op]
                    _write_mem(self.mem, addr,
                               (rx(rt) & ((1 << (size * 8)) - 1)).to_bytes(
                                   size, "little"))
                continue
            if (instr & 0x3B000000) == 0x18000000:
                opc = (instr >> 30) & 3
                rt = instr & 0x1F
                off = simm((instr >> 5) & 0x7FFFF, 19) << 2
                addr = (instr_pc + off) & 0xFFFF
                if opc == 2:
                    value = _read_mem(self.mem, addr, 4, "little")
                    wx(rt, _a64_sext(value, 32))
                elif opc in (0, 1):
                    size = 8 if opc == 1 else 4
                    wx(rt, _read_mem(self.mem, addr, size, "little"))
                continue
            if (instr & 0x3B200C00) == 0x38200800 or \
                    (instr & 0x3B000000) in (0x38000000, 0x39000000):
                load_store(instr)
                continue
            if (instr & 0x7F800000) in (0x13000000, 0x33000000,
                                        0x53000000):
                sf = bool(instr & 0x80000000)
                bits = 64 if sf else 32
                opc = (instr >> 29) & 3
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                immr = (instr >> 16) & 0x3F
                imms = (instr >> 10) & 0x3F
                value = rx(rn) & ((1 << bits) - 1)
                if opc == 0:
                    field, width = bitfield(value, immr, imms, bits)
                    if field & (1 << (width - 1)):
                        field |= ((1 << bits) - 1) ^ ((1 << width) - 1)
                    wx(rd, field, bits)
                elif opc == 2:
                    field, _width = bitfield(value, immr, imms, bits)
                    wx(rd, field, bits)
                else:
                    lsb = (-immr) % bits
                    width = imms + 1
                    mask = ((1 << width) - 1) << lsb
                    wx(rd, (rx(rd) & ~mask) |
                       ((value << lsb) & mask), bits)
                continue
            if (instr & 0x1F000000) == 0x11000000:
                sf = bool(instr & 0x80000000)
                bits = 64 if sf else 32
                op = (instr >> 29) & 3
                flags = bool(op & 1)
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                imm = (instr >> 10) & 0xFFF
                if instr & 0x400000:
                    imm <<= 12
                if op < 2:
                    wx(rd, add(rx(rn), imm, bits, flags), bits)
                else:
                    wx(rd, sub(rx(rn), imm, bits, flags), bits)
                continue
            if (instr & 0x1F200000) == 0x0B000000:
                sf = bool(instr & 0x80000000)
                bits = 64 if sf else 32
                op = (instr >> 29) & 3
                flags = bool(op & 1)
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                rm = (instr >> 16) & 0x1F
                kind = (instr >> 22) & 3
                amount = (instr >> 10) & 0x3F
                if kind == 3:
                    raise AsmError("bad ARMv8 shifted operand")
                operand = shift_value(rx(rm), kind, amount, bits)
                if op < 2:
                    wx(rd, add(rx(rn), operand, bits, flags), bits)
                else:
                    wx(rd, sub(rx(rn), operand, bits, flags), bits)
                continue
            if (instr & 0x1F800000) == 0x12000000:
                sf = bool(instr & 0x80000000)
                bits = 64 if sf else 32
                mask = (1 << bits) - 1
                op = (instr >> 29) & 3
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                n = (instr >> 22) & 1
                immr = (instr >> 16) & 0x3F
                imms = (instr >> 10) & 0x3F
                bitmask = _a64_decode_logical_imm(n, immr, imms, sf)
                if bitmask is None:
                    raise AsmError("bad ARMv8 logical immediate")
                if op == 0:
                    result = rx(rn) & bitmask
                elif op == 1:
                    result = rx(rn) | bitmask
                elif op == 2:
                    result = rx(rn) ^ bitmask
                else:
                    result = rx(rn) & bitmask
                wx(rd, result, bits)
                if op == 3:
                    c = v = 0
                    setnz(result, bits)
                continue
            if (instr & 0x7F400800) in (0x3A400000, 0x3A400800,
                                        0x7A400000, 0x7A400800):
                sf = bool(instr & 0x80000000)
                bits = 64 if sf else 32
                rn = (instr >> 5) & 0x1F
                if instr & 0x800:
                    operand = (instr >> 16) & 0x1F
                else:
                    operand = rx((instr >> 16) & 0x1F)
                if cond_true((instr >> 12) & 0xF):
                    if instr & 0x40000000:
                        sub(rx(rn), operand, bits, True)
                    else:
                        add(rx(rn), operand, bits, True)
                else:
                    nzcv = instr & 0xF
                    n = (nzcv >> 3) & 1
                    z = (nzcv >> 2) & 1
                    c = (nzcv >> 1) & 1
                    v = nzcv & 1
                continue
            if (instr & 0x7FE0FC00) in (0x1A000000, 0x3A000000,
                                        0x5A000000, 0x7A000000):
                sf = bool(instr & 0x80000000)
                bits = 64 if sf else 32
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                rm = (instr >> 16) & 0x1F
                flags = bool(instr & 0x20000000)
                carry_in = c
                if instr & 0x40000000:
                    result = sub(rx(rn), rx(rm), bits, flags, carry_in)
                else:
                    result = add(rx(rn), rx(rm), bits, flags, carry_in)
                wx(rd, result, bits)
                continue
            if (instr & 0x1F000000) == 0x0A000000:
                sf = bool(instr & 0x80000000)
                bits = 64 if sf else 32
                mask = (1 << bits) - 1
                op = (instr >> 29) & 3
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                rm = (instr >> 16) & 0x1F
                kind = (instr >> 22) & 3
                amount = (instr >> 10) & 0x3F
                operand = shift_value(rx(rm), kind, amount, bits)
                if instr & 0x00200000:
                    operand = (~operand) & mask
                if op == 0:
                    result = rx(rn) & operand
                elif op == 1:
                    result = rx(rn) | operand
                elif op == 2:
                    result = rx(rn) ^ operand
                else:
                    result = rx(rn) & operand
                if rd != 31:
                    wx(rd, result, bits)
                if op == 3:
                    c = v = 0
                    setnz(result, bits)
                continue
            if (instr & 0x1FE00000) == 0x1B000000:
                sf = bool(instr & 0x80000000)
                bits = 64 if sf else 32
                mask = (1 << bits) - 1
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                rm = (instr >> 16) & 0x1F
                ra = (instr >> 10) & 0x1F
                product = (rx(rn) & mask) * (rx(rm) & mask)
                if instr & 0x8000:
                    result = (rx(ra) & mask) - product
                else:
                    result = (rx(ra) & mask) + product
                wx(rd, result, bits)
                continue
            if (instr & 0xFFE0FC00) in (0x9B407C00, 0x9BC07C00):
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                rm = (instr >> 16) & 0x1F
                if (instr & 0xFFE0FC00) == 0x9B407C00:
                    product = _a64_sext(rx(rn), 64) * _a64_sext(rx(rm), 64)
                else:
                    product = rx(rn) * rx(rm)
                wx(rd, (product >> 64) & 0xFFFFFFFFFFFFFFFF)
                continue
            if (instr & 0xFFE08000) in (0x9B200000, 0x9B208000,
                                        0x9BA00000, 0x9BA08000):
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                rm = (instr >> 16) & 0x1F
                ra = (instr >> 10) & 0x1F
                signed = (instr & 0x00C00000) == 0
                a = rx(rn) & 0xFFFFFFFF
                b = rx(rm) & 0xFFFFFFFF
                if signed:
                    a = _a64_sext(a, 32)
                    b = _a64_sext(b, 32)
                product = a * b
                if instr & 0x8000:
                    total = rx(ra) - product
                else:
                    total = rx(ra) + product
                wx(rd, total & 0xFFFFFFFFFFFFFFFF)
                continue
            if (instr & 0x7FE0FC00) in (0x1AC00800, 0x1AC00C00,
                                        0x1AC02000, 0x1AC02400,
                                        0x1AC02800, 0x1AC02C00):
                sf = bool(instr & 0x80000000)
                bits = 64 if sf else 32
                mask = (1 << bits) - 1
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                rm = (instr >> 16) & 0x1F
                a = rx(rn) & mask
                b = rx(rm) & mask
                op = instr & 0x7FE0FC00
                if op == 0x1AC00800:
                    result = 0 if b == 0 else a // b
                elif op == 0x1AC00C00:
                    sa = _a64_sext(a, bits)
                    sb = _a64_sext(b, bits)
                    result = 0 if sb == 0 else (
                        (abs(sa) // abs(sb)) *
                        (-1 if (sa < 0) != (sb < 0) else 1))
                elif op == 0x1AC02000:
                    result = (a << (b % bits)) & mask
                elif op == 0x1AC02400:
                    result = a >> (b % bits)
                elif op == 0x1AC02800:
                    result = (_a64_sext(a, bits) >> (b % bits)) & mask
                else:
                    shift = b % bits
                    result = ((a >> shift) |
                              (a << (bits - shift))) & mask if shift else a
                wx(rd, result, bits)
                continue
            if (instr & 0x7FE00C00) in (0x1A800000, 0x1A800400,
                                        0x5A800000, 0x5A800400):
                sf = bool(instr & 0x80000000)
                bits = 64 if sf else 32
                mask = (1 << bits) - 1
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                rm = (instr >> 16) & 0x1F
                if cond_true((instr >> 12) & 0xF):
                    result = rx(rn)
                else:
                    op = instr & 0x7FE00C00
                    if op == 0x1A800000:
                        result = rx(rm)
                    elif op == 0x1A800400:
                        result = rx(rm) + 1
                    elif op == 0x5A800000:
                        result = ~rx(rm)
                    else:
                        result = -rx(rm)
                wx(rd, result & mask, bits)
                continue
            if (instr & 0x7F800000) == 0x13800000:
                sf = bool(instr & 0x80000000)
                bits = 64 if sf else 32
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                rm = (instr >> 16) & 0x1F
                lsb = (instr >> 10) & 0x3F
                if lsb >= bits:
                    raise AsmError("bad ARMv8 EXTR amount")
                if lsb:
                    result = (rx(rn) >> lsb) | (rx(rm) << (bits - lsb))
                else:
                    result = rx(rn)
                wx(rd, result, bits)
                continue
            if (instr & 0xFFFFFC00) in (0x5AC00800, 0xDAC00C00,
                                        0x5AC00400, 0xDAC00400,
                                        0xDAC00800, 0x5AC00000,
                                        0xDAC00000, 0x5AC01000,
                                        0xDAC01000):
                rd = instr & 0x1F
                rn = (instr >> 5) & 0x1F
                sf = bool(instr & 0x80000000)
                bits = 64 if sf else 32
                value = rx(rn) & ((1 << bits) - 1)
                op = instr & 0xFFFFFC00
                if op in (0x5AC00800, 0xDAC00C00):
                    result = int.from_bytes(value.to_bytes(bits // 8, "little"),
                                            "big")
                elif op in (0x5AC00400, 0xDAC00400):
                    result = 0
                    for i in range(0, bits, 16):
                        half = (value >> i) & 0xFFFF
                        result |= ((half & 0xFF) << (i + 8)) | \
                            ((half >> 8) << i)
                elif op == 0xDAC00800:
                    result = 0
                    for i in (0, 32):
                        word = (value >> i) & 0xFFFFFFFF
                        result |= int.from_bytes(
                            word.to_bytes(4, "little"), "big") << i
                elif op in (0x5AC00000, 0xDAC00000):
                    result = int(format(value, "0%db" % bits)[::-1], 2)
                else:
                    result = bits - value.bit_length()
                wx(rd, result, bits)
                continue
            if instr in (0xD503207F, 0xD503205F, 0xD503209F,
                         0xD503203F):
                continue
            if (instr & 0xFFFFF0FF) in (0xD50330BF, 0xD503309F,
                                        0xD50330DF):
                continue
            if (instr & 0xFF000000) == 0xD4000000:
                continue
            raise AsmError("unsupported ARMv8 instruction %08X" % instr)
        raise AsmError("ARMv8 emulator step limit")
