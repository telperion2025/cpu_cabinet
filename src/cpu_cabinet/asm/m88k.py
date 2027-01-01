# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""m88k backend for the SOPHIE inline assembler.

The MC88100 integer core and its single/double-precision floating-point
unit are modelled: arithmetic, logical, bit-field, sized and indexed
load/store, control-register moves, conversions, compares, traps, and the
complete branch family.  Extended-precision and MC88110 additions are not
modelled.
"""
from __future__ import annotations

import math
import re
import struct

from .common import AsmError, Assembler, _int_value, _read_mem, _write_mem

# ---------------------------------------------------------------------------
# Motorola 88000
# ---------------------------------------------------------------------------

_M88K_REGS = {"R%d" % i: i for i in range(32)}
_M88K_SENTINEL = 0xFFFFFFF0
_M88K_SIZE = {"D": 0, "W": 1, "H": 2, "B": 3, "BU": 3, "HU": 2}
_M88K_IMM = {
    "AND": 0x40000000, "MASK": 0x48000000, "XOR": 0x50000000,
    "OR": 0x58000000, "ADDU": 0x60000000, "SUBU": 0x64000000,
    "DIVU": 0x68000000, "MUL": 0x6C000000, "MULU": 0x6C000000,
    "ADD": 0x70000000, "SUB": 0x74000000, "DIV": 0x78000000,
    "DIVS": 0x78000000, "CMP": 0x7C000000,
}
_M88K_REG = {
    "AND": 0x4000, "XOR": 0x5000, "OR": 0x5800,
    "ADDU": 0x6000, "SUBU": 0x6400, "DIVU": 0x6800, "MUL": 0x6C00,
    "MULU": 0x6C00, "MULS": 0x6E00, "ADD": 0x7000, "SUB": 0x7400,
    "DIV": 0x7800, "DIVS": 0x7800, "CMP": 0x7C00,
}
_M88K_BIT = {"CLR": 0x20, "SET": 0x22, "EXT": 0x24, "EXTU": 0x26,
             "MAK": 0x28, "ROT": 0x2A, "FF0": 0x3B, "FF1": 0x3A}
_M88K_CR_NAMES = {
    "PID": 0, "PSR": 1, "EPSR": 2, "SSBR": 3, "SXIP": 4, "SNIP": 5,
    "SFIP": 6, "VBR": 7, "DMTO": 8, "DMDO": 9, "DMAO": 10,
    "DMT1": 11, "DMD1": 12, "DMA1": 13, "DMT2": 14, "DMD2": 15,
    "DMA2": 16, "SR0": 17, "SR1": 18, "SR2": 19, "SR3": 20,
}
_M88K_CR = {**{"CR%d" % i: i for i in range(64)}, **_M88K_CR_NAMES,
            **{"FCR%d" % i: i for i in range(64)}}
_M88K_IDX = {
    ("LD", "B", False): 0xF4001C00, ("LD", "BU", False): 0xF4000C00,
    ("LD", "H", False): 0xF4001800, ("LD", "HU", False): 0xF4000800,
    ("LD", "W", False): 0xF4001400, ("LD", "D", False): 0xF4001000,
    ("LD", "H", True): 0xF4001A00, ("LD", "HU", True): 0xF4000A00,
    ("LD", "W", True): 0xF4001600, ("LD", "D", True): 0xF4001200,
    ("LD", "B", True): 0xF4001C00, ("LD", "BU", True): 0xF4000C00,
    ("ST", "B", False): 0xF4002C00, ("ST", "B", True): 0xF4002C00,
    ("ST", "H", False): 0xF4002800, ("ST", "W", False): 0xF4002400,
    ("ST", "D", False): 0xF4002000,
    ("ST", "H", True): 0xF4002A00, ("ST", "W", True): 0xF4002600,
    ("ST", "D", True): 0xF4002200,
    ("XMEM", "BU", False): 0xF4000000, ("XMEM", "W", False): 0xF4000400,
    ("XMEM", "W", True): 0xF4000600,
    ("LDA", "D", False): 0xF4003200, ("LDA", "W", False): 0xF4003600,
    ("LDA", "H", False): 0xF4003A00, ("LDA", "X", False): 0xF4003E00,
    ("LDA", "D", True): 0xF4003200, ("LDA", "W", True): 0xF4003600,
    ("LDA", "H", True): 0xF4003A00, ("LDA", "X", True): 0xF4003E00,
}
_IDX_BY_WORD = {v: (k[0], k[1], k[2], False)
                for k, v in _M88K_IDX.items()}
for _base, _key in list(_IDX_BY_WORD.items()):
    _IDX_BY_WORD[_base | 0x0100] = (_key[0], _key[1], _key[2], True)
# M5 condition masks (bits 24-21: max-negative, less, equal, greater).
_M88K_COND = {
    "GT0": 0x1, "EQ0": 0x2, "GE0": 0x3, "LT0": 0xC, "NE0": 0xD,
    "LE0": 0xE, "NEVER": 0x0,
}
_M88K_BCND = {
    "BEQ": 0x2, "BNE": 0xD, "BGT": 0x1, "BLT": 0xC, "BGE": 0x3,
    "BLE": 0xE,
}
_M88K_BCC = _M88K_BCND
_M88K_FP_ARITH = {
    "FMUL": 0x84000000, "FADD": 0x84002800, "FSUB": 0x84003000,
    "FDIV": 0x84007000,
}
_M88K_FP_UNARY = {
    "FLT": 0x84002000, "INT": 0x84004800, "NINT": 0x84005000,
    "TRNC": 0x84005800,
}
_M88K_FP_CMP = 0x84003800
_M88K_FPT = {"S": 0, "D": 1}
_M88K_FPT_NAME = {0: "S", 1: "D"}


def _m88k_reg(name: str) -> int:
    r = _M88K_REGS.get(name.strip().upper())
    if r is None:
        raise AsmError("bad 88000 register %r" % name)
    return r


def _m88k_cr(name: str) -> int:
    cr = _M88K_CR.get(name.strip().upper())
    if cr is None:
        raise AsmError("bad 88000 control register %r" % name)
    return cr


def _m88k_cond(name: str) -> int:
    key = name.strip().upper()
    if key in _M88K_COND:
        return _M88K_COND[key]
    try:
        return _int_value(key, {}) & 0x1F
    except AsmError:
        raise AsmError("bad 88000 condition %r" % name)


def _m88k_parse(mn: str) -> tuple[str, set[str]]:
    parts = mn.upper().split(".")
    return parts[0], set(parts[1:])


class AsmM88k(Assembler):
    endian = "big"

    def _mem(self, spec: str, labels: dict) -> tuple[int, int]:
        m = re.fullmatch(r"(.+)\(\s*(R\d+)\s*\)", spec.strip(), re.I)
        if not m:
            raise AsmError("bad 88000 memory operand %r" % spec)
        off = _int_value(m.group(1), labels)
        if not 0 <= off <= 0xFFFF:
            raise AsmError("88000 memory index out of range")
        return _m88k_reg(m.group(2)), off

    def _size(self, mn: str, ops: list[str]) -> int:
        return 4

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict) -> bytes:
        def val(x: str) -> int:
            return _int_value(x, labels)

        base, flags = _m88k_parse(mn)
        sizeflag = 1
        if "BU" in flags or "B" in flags:
            sizeflag = 3
        elif "HU" in flags or "H" in flags:
            sizeflag = 2
        elif "D" in flags:
            sizeflag = 0
        elif "W" in flags:
            sizeflag = 1
        if base == "NOP":
            word = 0xF4005800
        elif base == "RET":
            word = 0xF400C000 | 1
        elif base in ("BR", "BSR"):
            off = (val(ops[0]) - pc) >> 2
            if not -(1 << 25) <= off < (1 << 25):
                raise AsmError("88000 branch out of range")
            word = (0xC8000000 if base == "BSR" else 0xC0000000) | \
                (0x04000000 if "N" in flags else 0) | (off & 0x3FFFFFF)
        elif base in ("JMP", "JSR"):
            word = (0xF400C800 if base == "JSR" else 0xF400C000) | \
                (0x0400 if "N" in flags else 0) | _m88k_reg(ops[0])
        elif base in _M88K_BCND or base in ("BRA", "BCND"):
            if base == "BRA":
                off = (val(ops[0]) - pc) >> 2
                if not -(1 << 25) <= off < (1 << 25):
                    raise AsmError("88000 branch out of range")
                word = 0xC0000000 | (0x04000000 if "N" in flags else 0) | \
                    (off & 0x3FFFFFF)
            else:
                if base == "BCND":
                    mask = _m88k_cond(ops[0])
                    reg = _m88k_reg(ops[1])
                    target = ops[2]
                else:
                    if len(ops) == 1:
                        reg = 0
                        target = ops[0]
                    else:
                        reg = _m88k_reg(ops[0])
                        target = ops[1]
                    mask = _M88K_BCND[base]
                off = (val(target) - pc) >> 2
                if not -32768 <= off <= 32767:
                    raise AsmError("88000 conditional branch out of range")
                word = 0xE8000000 | (0x04000000 if "N" in flags else 0) | \
                    ((mask & 0x1F) << 21) | (reg << 16) | (off & 0xFFFF)
        elif base in ("BB0", "BB1"):
            if len(ops) == 2:
                bit = val(ops[0])
                reg = 0
                target = ops[1]
            else:
                bit = val(ops[0])
                reg = _m88k_reg(ops[1])
                target = ops[2]
            if not 0 <= bit <= 31:
                raise AsmError("88000 bit number out of range")
            off = (val(target) - pc) >> 2
            if not -32768 <= off <= 32767:
                raise AsmError("88000 bit branch out of range")
            word = (0xD8000000 if base == "BB1" else 0xD0000000) | \
                (0x04000000 if "N" in flags else 0) | \
                ((bit & 31) << 21) | (reg << 16) | (off & 0xFFFF)
        elif base in ("LD", "ST", "LDA", "XMEM"):
            if base == "LD":
                size_name = "BU" if "BU" in flags else (
                    "HU" if "HU" in flags else (
                        "B" if "B" in flags else (
                            "H" if "H" in flags else (
                                "D" if "D" in flags else "W"))))
            elif base == "XMEM":
                size_name = "BU" if "BU" in flags else "W"
            else:
                size_name = "B" if "B" in flags else (
                    "H" if "H" in flags else (
                        "D" if "D" in flags else (
                            "X" if base == "LDA" and "X" in flags else "W")))
            rd = _m88k_reg(ops[0])
            if len(ops) == 3:
                ra = _m88k_reg(ops[1])
                spec = ops[2].strip()
                scaled = spec.startswith("[") or spec.endswith("]")
                rb = _m88k_reg(spec.strip("[]"))
                key = (base, size_name, scaled)
                if key not in _M88K_IDX:
                    raise AsmError("bad 88000 indexed load/store")
                word = _M88K_IDX[key] | (rd << 21) | (ra << 16) | rb
                if "USR" in flags:
                    word |= 0x0100
            else:
                ra, off = self._mem(ops[1], labels)
                if base == "LD" and size_name == "BU":
                    opbase, sizebits = 0x0C000000, 0
                elif base == "LD" and size_name == "HU":
                    opbase, sizebits = 0x08000000, 0
                elif base == "XMEM" and size_name == "BU":
                    opbase, sizebits = 0x00000000, 0
                else:
                    opbase = {"XMEM": 0x00000000, "LD": 0x10000000,
                              "ST": 0x20000000,
                              "LDA": 0x30000000}[base]
                    sizebits = sizeflag << 26
                word = opbase | sizebits | (rd << 21) | \
                    (ra << 16) | off
        elif base in _M88K_IMM and len(ops) == 3 and \
                ops[2].startswith("#"):
            rd = _m88k_reg(ops[0])
            ra = _m88k_reg(ops[1])
            word = _M88K_IMM[base] | (rd << 21) | (ra << 16) | \
                (val(ops[2]) & 0xFFFF)
            if base in ("AND", "MASK", "XOR", "OR") and "U" in flags:
                word |= 0x04000000
        elif base in _M88K_REG:
            if base == "CMP" and len(ops) == 2:
                rdest, rsrc, rother = 0, _m88k_reg(ops[0]), ops[1]
            else:
                rdest = _m88k_reg(ops[0])
                rsrc = _m88k_reg(ops[1])
                rother = ops[2]
            word = 0xF4000000 | _M88K_REG[base] | (rdest << 21) | \
                (rsrc << 16) | _m88k_reg(rother)
            if base in ("AND", "XOR", "OR") and "C" in flags:
                word |= 0x0400
            if base in ("ADD", "ADDU", "SUB", "SUBU"):
                if "CI" in flags or "CIO" in flags:
                    word |= 0x0200
                if "CO" in flags or "CIO" in flags:
                    word |= 0x0100
        elif base in _M88K_FP_ARITH:
            suffix = mn.upper().split(".", 1)[1] if "." in mn else ""
            if len(suffix) != 3 or any(c not in _M88K_FPT for c in suffix):
                raise AsmError("88000 FP suffix must be three S/D types")
            td, t1, t2 = (_M88K_FPT[c] for c in suffix)
            word = _M88K_FP_ARITH[base] | (_m88k_reg(ops[0]) << 21) | \
                (_m88k_reg(ops[1]) << 16) | (t1 << 9) | (t2 << 7) | \
                (td << 5) | _m88k_reg(ops[2])
        elif base == "FCMP":
            suffix = mn.upper().split(".", 1)[1] if "." in mn else ""
            if len(suffix) != 2 or any(c not in _M88K_FPT for c in suffix):
                raise AsmError("88000 FCMP suffix must be two S/D types")
            t1, t2 = (_M88K_FPT[c] for c in suffix)
            word = _M88K_FP_CMP | (_m88k_reg(ops[0]) << 21) | \
                (_m88k_reg(ops[1]) << 16) | (t1 << 9) | (t2 << 7) | \
                _m88k_reg(ops[2])
        elif base in _M88K_FP_UNARY:
            suffix = mn.upper().split(".", 1)[1] if "." in mn else ""
            if base == "FLT":
                if len(suffix) not in (1, 2) or suffix[0] not in _M88K_FPT:
                    raise AsmError("88000 FLT suffix must name the result type")
                td = _M88K_FPT[suffix[0]]
                word = _M88K_FP_UNARY[base] | (_m88k_reg(ops[0]) << 21) | \
                    (td << 5) | _m88k_reg(ops[1])
            else:
                if len(suffix) not in (1, 2) or suffix[-1] not in _M88K_FPT:
                    raise AsmError("88000 FP conversion suffix must name the source type")
                t2 = _M88K_FPT[suffix[-1]]
                word = _M88K_FP_UNARY[base] | (_m88k_reg(ops[0]) << 21) | \
                    (t2 << 7) | _m88k_reg(ops[1])
        elif base in ("LDCR", "STCR", "XCR", "FLDCR", "FSTCR", "FXCR"):
            cr = _m88k_cr(ops[-1])
            fpu = base.startswith("F")
            op = base[-4:] if fpu else base
            flag = 0x0800 if fpu else 0
            if op == "LDCR":
                word = 0x80004000 | flag | (_m88k_reg(ops[0]) << 21) | \
                    (cr << 5)
            elif op == "STCR":
                word = 0x80008000 | flag | (_m88k_reg(ops[0]) << 16) | \
                    (cr << 5)
            else:
                rd = _m88k_reg(ops[0])
                ra = _m88k_reg(ops[1])
                word = 0x8000C000 | flag | (rd << 21) | (ra << 16) | \
                    (cr << 5)
        elif base in ("TB0", "TB1", "TCND"):
            if len(ops) == 2:
                field = _m88k_cond(ops[0]) if base == "TCND" else val(ops[0])
                reg = 0
                vec = val(ops[1])
            else:
                field = _m88k_cond(ops[0]) if base == "TCND" else val(ops[0])
                reg = _m88k_reg(ops[1])
                vec = val(ops[2])
            opcode = {"TB0": 0xF000D000, "TB1": 0xF000D800,
                      "TCND": 0xF000E800}[base]
            word = opcode | ((field & 31) << 21) | (reg << 16) | \
                (vec & 0x3FF)
        elif base == "TBND":
            if len(ops) == 2 and ops[1].startswith("#"):
                word = 0xF8000000 | (_m88k_reg(ops[0]) << 16) | \
                    (val(ops[1]) & 0xFFFF)
            else:
                word = 0xF400F800 | (_m88k_reg(ops[0]) << 16) | \
                    _m88k_reg(ops[1])
        elif base == "RTE":
            word = 0xF400FC00
        elif base == "ILLOP":
            word = 0x8400FC00
        elif base in _M88K_BIT:
            rd = _m88k_reg(ops[0])
            ra = _m88k_reg(ops[1])
            if base in ("FF0", "FF1"):
                word = 0xF4000000 | (_M88K_BIT[base] << 10) | \
                    (rd << 21) | (ra << 16) | _m88k_reg(ops[1])
            elif len(ops) == 3 and not ops[2].startswith("#"):
                rbreg = _m88k_reg(ops[2])
                word = 0xF4000000 | (_M88K_BIT[base] << 10) | \
                    (rd << 21) | (ra << 16) | rbreg
            else:
                raw = ops[2].lstrip("#")
                if base == "ROT":
                    width = 0
                    offset = val(raw)
                elif "<" in raw:
                    width = val(raw.split("<")[0])
                    offset = val(raw.split("<")[1].rstrip(">"))
                else:
                    width = val(raw)
                    offset = 0
                if not 0 <= width <= 31 or not 0 <= offset <= 31:
                    raise AsmError("88000 bit-field out of range")
                word = 0xF0000000 | (_M88K_BIT[base] << 10) | \
                    (rd << 21) | (ra << 16) | (width << 5) | offset
        else:
            raise AsmError("unknown 88000 instruction %s" % mn)
        return word.to_bytes(4, "big")


def _m88k_fp_get(r: list[int], reg: int, code: int) -> float:
    if code == 1:
        bits = (r[reg] << 32) | r[(reg + 1) & 31]
        return struct.unpack(">d", bits.to_bytes(8, "big"))[0]
    return struct.unpack(">f", r[reg].to_bytes(4, "big"))[0]


def _m88k_fp_set(r: list[int], reg: int, code: int, value: float) -> None:
    if code == 1:
        try:
            data = struct.pack(">d", value)
        except OverflowError:
            data = struct.pack(">d", math.copysign(math.inf, value))
        high = int.from_bytes(data[:4], "big")
        low = int.from_bytes(data[4:], "big")
        if reg:
            r[reg] = high
        if (reg + 1) & 31:
            r[(reg + 1) & 31] = low
    else:
        try:
            data = struct.pack(">f", value)
        except OverflowError:
            data = struct.pack(">f", math.copysign(math.inf, value))
        if reg:
            r[reg] = int.from_bytes(data, "big")


def _m88k_fp_div(a: float, b: float) -> float:
    if b == 0.0:
        if a == 0.0 or math.isnan(a):
            return math.nan
        return math.copysign(
            math.inf, math.copysign(1.0, a) * math.copysign(1.0, b))
    return a / b


def _m88k_fp_int(value: float, truncate: bool) -> int:
    if not math.isfinite(value):
        return 0
    if truncate:
        return int(value)
    return int(round(value))


def _m88k_fp_compare(a: float, b: float) -> int:
    # MC88100 fcmp result bits (88110-only bits are not produced).
    unordered = math.isnan(a) or math.isnan(b)
    if unordered:
        cc = 0x001
    elif a == b:
        cc = 0x004
    elif a < b:
        cc = 0x008 | 0x040
    else:
        cc = 0x008 | 0x010
    if cc & 0x001:
        cc |= 0x008
    if cc & 0x004:
        cc |= 0x020 | 0x080
    if cc & 0x010:
        cc |= 0x080
    if cc & 0x040:
        cc |= 0x020
    if cc & (0x010 | 0x040):
        cc |= 0x002
    if not unordered:
        if a == b or a == 0.0:
            cc |= 0x200 | 0x800
        elif b >= 0.0:
            if a > b:
                cc |= 0x100 | 0x800
            elif a > 0.0:
                cc |= 0x200 | 0x400
            else:
                cc |= 0x100 | 0x800
        else:
            if a < b:
                cc |= 0x100 | 0x800
            elif a <= 0.0:
                cc |= 0x200 | 0x400
            else:
                cc |= 0x100 | 0x800
    return cc


class EmuM88k:
    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def _read(self, addr: int, n: int) -> int:
        return _read_mem(self.mem, addr, n, "big")

    def _write(self, addr: int, n: int, v: int) -> None:
        _write_mem(self.mem, addr, (v & ((1 << (8 * n)) - 1)).to_bytes(n, "big"))

    def run(self, start: int, max_steps: int = 200000) -> int:
        r = [0] * 32
        r[1] = _M88K_SENTINEL
        pc = start & 0xFFFFFFFF
        carry = 0
        cmp_result = 0
        cr = [0] * 64
        fcr = [0] * 64
        link_stack: list[tuple[int, int]] = []

        def sx(value: int, bits: int) -> int:
            return value - (1 << bits) if value & (1 << (bits - 1)) else value

        def cond(mask: int, value: int) -> bool:
            n = bool(value & 0x80000000)
            z = value == 0
            maxneg = value == 0x80000000
            flags = ((0x1 if not n and not z else 0) |
                     (0x2 if not n and z else 0) |
                     (0x4 if n and not maxneg else 0) |
                     (0x8 if maxneg else 0))
            return bool(mask & flags)

        def bitfield(op: str, value: int, width: int, offset: int) -> int:
            w = width if width else 32
            mask = ((1 << w) - 1) << offset
            if op == "CLR":
                return value & ~mask
            if op == "SET":
                return value | mask
            if op == "EXT":
                field = (value >> offset) & ((1 << w) - 1)
                return sx(field, w) & 0xFFFFFFFF
            if op == "EXTU":
                return (value >> offset) & ((1 << w) - 1)
            if op == "MAK":
                return ((value & ((1 << w) - 1)) << offset) & 0xFFFFFFFF
            if op == "ROT":
                offset &= 31
                return ((value >> offset) | (value << (32 - offset))) \
                    & 0xFFFFFFFF
            return value

        for _ in range(max_steps):
            if pc == _M88K_SENTINEL:
                return r[0]
            instr_pc = pc
            instr = self._read(pc, 4)
            pc = (pc + 4) & 0xFFFFFFFF
            top = instr & 0xF8000000
            if top in (0xC0000000, 0xC8000000):
                off = instr & 0x3FFFFFF
                if off & 0x2000000:
                    off -= 0x4000000
                target = (instr_pc + (off << 2)) & 0xFFFFFFFF
                if top == 0xC8000000:
                    link_stack.append((pc, r[1]))
                    r[1] = pc
                pc = target
                continue
            if top in (0xD0000000, 0xD8000000):
                bit = (instr >> 21) & 31
                reg = (instr >> 16) & 31
                off = instr & 0xFFFF
                if off & 0x8000:
                    off -= 0x10000
                value = r[reg]
                test = bool(value & (1 << bit))
                if (top == 0xD8000000) == test:
                    pc = (instr_pc + (off << 2)) & 0xFFFFFFFF
                continue
            if top == 0xE8000000:
                mask = (instr >> 21) & 31
                reg = (instr >> 16) & 31
                off = instr & 0xFFFF
                if off & 0x8000:
                    off -= 0x10000
                if cond(mask, cmp_result if reg == 0 else r[reg]):
                    pc = (instr_pc + (off << 2)) & 0xFFFFFFFF
                continue
            idxkey = instr & 0xFC00FF00
            if idxkey in _IDX_BY_WORD:
                info = _IDX_BY_WORD[idxkey]
                mn, size_name, scaled = info[0], info[1], info[2]
                rd = (instr >> 21) & 31
                ra = (instr >> 16) & 31
                rb = instr & 31
                size = {"B": 1, "BU": 1, "H": 2, "HU": 2,
                        "W": 4, "D": 8, "X": 8}[size_name]
                scale = {1: 0, 2: 1, 4: 2, 8: 3}[size]
                addr = (r[ra] + ((r[rb] << scale) if scaled else r[rb])) & \
                    0xFFFFFFFF
                if mn == "LDA":
                    r[rd] = addr
                elif mn == "ST":
                    self._write(addr, size, r[rd])
                elif mn == "XMEM":
                    old = self._read(addr, size)
                    self._write(addr, size, r[rd])
                    r[rd] = old
                else:
                    value = self._read(addr, size)
                    if size_name in ("B", "H"):
                        value = sx(value, size * 8) & 0xFFFFFFFF
                    r[rd] = value
                continue
            if (instr & 0xFC000000) == 0x84000000:
                sub = (instr >> 11) & 0x1F
                rd = (instr >> 21) & 31
                ra = (instr >> 16) & 31
                rb = instr & 31
                t1 = (instr >> 9) & 3
                t2 = (instr >> 7) & 3
                td = (instr >> 5) & 3
                if sub in (0, 5, 6, 14):
                    if t1 > 1 or t2 > 1 or td > 1:
                        raise AsmError("unsupported 88000 FP operand type")
                    left = _m88k_fp_get(r, ra, t1)
                    right = _m88k_fp_get(r, rb, t2)
                    if sub == 0:
                        fresult = left * right
                    elif sub == 5:
                        fresult = left + right
                    elif sub == 6:
                        fresult = left - right
                    else:
                        fresult = _m88k_fp_div(left, right)
                    _m88k_fp_set(r, rd, td, fresult)
                elif sub == 4:                      # FLT
                    if td > 1:
                        raise AsmError("unsupported 88000 FP operand type")
                    _m88k_fp_set(r, rd, td, float(sx(r[rb], 32)))
                elif sub == 7:                      # FCMP
                    if t1 > 1 or t2 > 1:
                        raise AsmError("unsupported 88000 FP operand type")
                    cc = _m88k_fp_compare(_m88k_fp_get(r, ra, t1),
                                          _m88k_fp_get(r, rb, t2))
                    if rd:
                        r[rd] = cc
                elif sub in (9, 10, 11):            # INT/NINT/TRNC
                    if t2 > 1:
                        raise AsmError("unsupported 88000 FP operand type")
                    fvalue = _m88k_fp_get(r, rb, t2)
                    if rd:
                        r[rd] = _m88k_fp_int(fvalue, sub == 11) & 0xFFFFFFFF
                else:
                    raise AsmError("unsupported 88000 instruction %08X"
                                   % instr)
                continue
            if (instr & 0xFC000000) == 0x80000000:
                sub = (instr >> 14) & 3
                crn = (instr >> 5) & 63
                rd = (instr >> 21) & 31
                ra = (instr >> 16) & 31
                regs = fcr if instr & 0x0800 else cr
                if sub == 1:                        # LDCR / FLDCR
                    r[rd] = regs[crn]
                elif sub == 2:                      # STCR / FSTCR
                    regs[crn] = r[ra]
                else:                               # XCR / FXCR
                    regs[crn], r[rd] = r[rd], regs[crn]
                continue
            if (instr & 0xFC000000) == 0xF8000000:
                ra = (instr >> 16) & 31
                bound = instr & 0xFFFF
                if r[ra] > bound:
                    if cr[7] & 0xFFFFF000:
                        cr[4], cr[5] = instr_pc, pc
                        cr[6] = pc + 4
                        pc = (cr[7] & 0xFFFFF000) | 0x48
                        continue
                    return r[0]
                continue
            if (instr & 0xFC000000) == 0xF0000000 and \
                    (instr & 0x0000FC00) in (0xD000, 0xD800, 0xE800):
                field = (instr >> 21) & 31
                reg = (instr >> 16) & 31
                vec = instr & 0x3FF
                opcode = instr & 0x0000FC00
                if opcode == 0xD000:
                    trap = not (r[reg] & (1 << field))
                elif opcode == 0xD800:
                    trap = bool(r[reg] & (1 << field))
                else:
                    trap = cond(field, r[reg])
                if trap:
                    if cr[7] & 0xFFFFF000:
                        cr[4], cr[5] = instr_pc, pc
                        cr[6] = pc + 4
                        pc = (cr[7] & 0xFFFFF000) | \
                            ((vec & 0x1FF) << 3)
                        continue
                    return r[0]
                continue
            if instr == 0xF400FC00:                 # RTE
                if cr[5]:
                    pc = cr[5] & 0xFFFFFFFC
                    continue
                return r[0]
            if (instr & 0xFC00FC00) == 0xF400F800:  # TBND reg
                ra = (instr >> 16) & 31
                rb = instr & 31
                if r[ra] > r[rb]:
                    if cr[7] & 0xFFFFF000:
                        cr[4], cr[5] = instr_pc, pc
                        cr[6] = pc + 4
                        pc = (cr[7] & 0xFFFFF000) | 0x48
                        continue
                    return r[0]
                continue
            if instr == 0x8400FC00:                 # ILLOP
                if cr[7] & 0xFFFFF000:
                    cr[4], cr[5] = instr_pc, pc
                    cr[6] = pc + 4
                    pc = (cr[7] & 0xFFFFF000) | 0x28
                    continue
                return r[0]
            if (instr & 0xFC000000) == 0xF4000000:
                sub = (instr >> 10) & 0x3F
                rd = (instr >> 21) & 31
                ra = (instr >> 16) & 31
                rb = instr & 31
                if sub == 0x18:                     # ADDU
                    total = (r[ra] + r[rb] + (carry if instr & 0x200 else 0))
                    carry = int(total > 0xFFFFFFFF) if instr & 0x100 else carry
                    r[rd] = total & 0xFFFFFFFF
                elif sub == 0x19:                   # SUBU
                    total = (r[ra] - r[rb] -
                             (1 - carry if instr & 0x200 else 0))
                    carry = int(total >= 0) if instr & 0x100 else carry
                    r[rd] = total & 0xFFFFFFFF
                elif sub == 0x1A:                   # DIVU
                    if r[rb] == 0:
                        raise AsmError("88000 divide by zero")
                    r[rd] = r[ra] // r[rb]
                elif sub == 0x1B:                   # MULU / MULS
                    if instr & 0x0200:
                        r[rd] = (sx(r[ra], 32) * sx(r[rb], 32)) & 0xFFFFFFFF
                    else:
                        r[rd] = (r[ra] * r[rb]) & 0xFFFFFFFF
                elif sub == 0x1C:                   # ADD
                    total = (r[ra] + r[rb] + (carry if instr & 0x200 else 0))
                    carry = int(total > 0xFFFFFFFF) if instr & 0x100 else carry
                    r[rd] = total & 0xFFFFFFFF
                elif sub == 0x1D:                   # SUB
                    total = (r[ra] - r[rb] -
                             (1 - carry if instr & 0x200 else 0))
                    carry = int(total >= 0) if instr & 0x100 else carry
                    r[rd] = total & 0xFFFFFFFF
                elif sub == 0x1E:                   # DIV / DIVS
                    if r[rb] == 0:
                        raise AsmError("88000 divide by zero")
                    r[rd] = int(sx(r[ra], 32) / sx(r[rb], 32)) & 0xFFFFFFFF
                elif sub == 0x1F:                   # CMP
                    a = sx(r[ra], 32)
                    b = sx(r[rb], 32)
                    cmp_result = 0xFFFFFFFF if a < b else (
                        0 if a == b else 1)
                    if rd:
                        r[rd] = cmp_result
                elif sub == 0x10:                   # AND
                    b = (~r[rb]) & 0xFFFFFFFF if instr & 0x400 else r[rb]
                    r[rd] = r[ra] & b
                elif sub == 0x11:                   # MASK
                    r[rd] = r[ra] & r[rb]
                elif sub == 0x14:                   # XOR
                    b = (~r[rb]) & 0xFFFFFFFF if instr & 0x400 else r[rb]
                    r[rd] = r[ra] ^ b
                elif sub == 0x16:                   # OR
                    b = (~r[rb]) & 0xFFFFFFFF if instr & 0x400 else r[rb]
                    r[rd] = r[ra] | b
                elif sub == 0x20:                   # CLR
                    width = (r[rb] >> 5) & 31
                    offset = r[rb] & 31
                    r[rd] = bitfield("CLR", r[ra], width, offset)
                elif sub == 0x22:                   # SET
                    width = (r[rb] >> 5) & 31
                    offset = r[rb] & 31
                    r[rd] = bitfield("SET", r[ra], width, offset)
                elif sub == 0x24:                   # EXT
                    width = (r[rb] >> 5) & 31
                    offset = r[rb] & 31
                    r[rd] = bitfield("EXT", r[ra], width, offset)
                elif sub == 0x26:                   # EXTU
                    width = (r[rb] >> 5) & 31
                    offset = r[rb] & 31
                    r[rd] = bitfield("EXTU", r[ra], width, offset)
                elif sub == 0x28:                   # MAK
                    width = (r[rb] >> 5) & 31
                    offset = r[rb] & 31
                    r[rd] = bitfield("MAK", r[ra], width, offset)
                elif sub == 0x2A:                   # ROT
                    r[rd] = bitfield("ROT", r[ra], 32, r[rb] & 31)
                elif sub == 0x3B:                   # FF0
                    value = r[rb]
                    r[rd] = 32
                    for i in range(31, -1, -1):
                        if not value & (1 << i):
                            r[rd] = 31 - i
                            break
                elif sub == 0x3A:                   # FF1
                    value = r[rb]
                    r[rd] = 32
                    for i in range(31, -1, -1):
                        if value & (1 << i):
                            r[rd] = 31 - i
                            break
                elif sub in (0x30, 0x31, 0x32, 0x33):  # JMP / JSR
                    if sub in (0x32, 0x33):
                        link_stack.append((pc, r[1]))
                        r[1] = pc
                    if rb == 1 and link_stack:
                        ret, old = link_stack.pop()
                        r[1] = old
                        pc = ret
                    else:
                        pc = r[rb] & 0xFFFFFFFF
                else:
                    raise AsmError("unsupported 88000 instruction %08X"
                                   % instr)
                continue
            opi = instr & 0xFC000000
            immops = {
                0x1C000000: ("LD", 1, True), 0x0C000000: ("LD", 1, False),
                0x18000000: ("LD", 2, True), 0x08000000: ("LD", 2, False),
                0x14000000: ("LD", 4, True), 0x10000000: ("LD", 8, True),
                0x2C000000: ("ST", 1, False), 0x28000000: ("ST", 2, False),
                0x24000000: ("ST", 4, False), 0x20000000: ("ST", 8, False),
                0x00000000: ("XMEM", 1, False),
                0x04000000: ("XMEM", 4, False),
                0x30000000: ("LDA", 8, False), 0x34000000: ("LDA", 4, False),
                0x38000000: ("LDA", 2, False), 0x3C000000: ("LDA", 1, False),
            }
            if opi in immops:
                mn, n, signed = immops[opi]
                rd = (instr >> 21) & 31
                ra = (instr >> 16) & 31
                off = instr & 0xFFFF
                addr = (r[ra] + off) & 0xFFFFFFFF
                if mn == "LDA":
                    r[rd] = addr
                elif mn == "ST":
                    self._write(addr, n, r[rd])
                elif mn == "XMEM":
                    old = self._read(addr, n)
                    self._write(addr, n, r[rd])
                    r[rd] = old
                else:
                    value = self._read(addr, n)
                    if signed and n < 4:
                        value = sx(value, n * 8) & 0xFFFFFFFF
                    r[rd] = value
                continue
            opbase = instr & 0xFC000000
            logic_base = instr & 0xF8000000
            rd = (instr >> 21) & 31
            ra = (instr >> 16) & 31
            imm = instr & 0xFFFF
            if logic_base in (0x40000000, 0x48000000, 0x50000000,
                              0x58000000):
                opbase = logic_base
                upper = bool(instr & 0x04000000)
                source = r[ra]
                half = (source >> 16) & 0xFFFF if upper else \
                    source & 0xFFFF
                if opbase == 0x40000000:           # AND
                    result = half & imm
                elif opbase == 0x48000000:         # MASK
                    r[rd] = half & imm
                    continue
                elif opbase == 0x50000000:         # XOR
                    result = half ^ imm
                else:                              # OR
                    result = half | imm
                if upper:
                    r[rd] = (result << 16) | (source & 0xFFFF)
                else:
                    r[rd] = (source & 0xFFFF0000) | result
                continue
            if opbase in (0x60000000, 0x64000000, 0x68000000, 0x6C000000,
                          0x70000000, 0x74000000, 0x78000000, 0x7C000000):
                a = r[ra]
                if opbase == 0x60000000:
                    r[rd] = (a + imm) & 0xFFFFFFFF
                elif opbase == 0x64000000:
                    r[rd] = (a - imm) & 0xFFFFFFFF
                elif opbase == 0x68000000:
                    if imm == 0:
                        raise AsmError("88000 divide by zero")
                    r[rd] = (a // imm) & 0xFFFFFFFF
                elif opbase == 0x6C000000:
                    r[rd] = (a * imm) & 0xFFFFFFFF
                elif opbase == 0x70000000:
                    r[rd] = (sx(a, 32) + imm) & 0xFFFFFFFF
                elif opbase == 0x74000000:
                    r[rd] = (sx(a, 32) - imm) & 0xFFFFFFFF
                elif opbase == 0x78000000:
                    if imm == 0:
                        raise AsmError("88000 divide by zero")
                    r[rd] = int(sx(a, 32) / imm) & 0xFFFFFFFF
                else:
                    av = sx(a, 32)
                    bv = imm
                    cmp_result = 0xFFFFFFFF if av < bv else (
                        0 if av == bv else 1)
                    if rd:
                        r[rd] = cmp_result
                continue
            if (instr & 0xFC000000) == 0xF0000000:
                rd = (instr >> 21) & 31
                ra = (instr >> 16) & 31
                sub = (instr >> 10) & 0x3F
                name = {v: k for k, v in _M88K_BIT.items()}.get(sub)
                if name:
                    width = (instr >> 5) & 31
                    offset = instr & 31
                    r[rd] = bitfield(name, r[ra], width, offset)
                    continue
            raise AsmError("unsupported 88000 instruction %08X" % instr)
        raise AsmError("88000 emulator step limit")
