# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Zilog Z8000 assembler and Z8002-mode emulator driver.

The emulator delegates to the full MAME-derived Z8001/Z8002 core in
``cpu_cabinet.asm.z8001``, driven in non-segmented mode over SOPHIE's 64 KB
memory.  The assembler exposes the common dyadic encoding (high byte
``MM | base6``, low byte ``field | destination``) plus the added
multiply/divide, stack, bit, shift, rotate, exchange and control
families.  Segmented addressing and the Z80000 are not modelled.
"""
from __future__ import annotations

import re

from .common import AsmError, Assembler, _int_value
from .z8001 import F_SN, MachineError, Z8001Native

_REGS = {"R%d" % i: i for i in range(16)}
_REGS["SP"] = 15
# (immediate/indirect base, register base, direct/X base) per size.
_ALU_BASE = {
    "ADD": ((0x00, 0x80, 0x40), (0x01, 0x81, 0x41), (0x16, 0x96, 0x56)),
    "SUB": ((0x02, 0x82, 0x42), (0x03, 0x83, 0x43), (0x12, 0x92, 0x52)),
    "OR":  ((0x04, 0x84, 0x44), (0x05, 0x85, 0x45), None),
    "AND": ((0x06, 0x86, 0x46), (0x07, 0x87, 0x47), None),
    "XOR": ((0x08, 0x88, 0x48), (0x09, 0x89, 0x49), None),
    "CP":  ((0x0A, 0x8A, 0x4A), (0x0B, 0x8B, 0x4B), (0x10, 0x90, 0x50)),
    "LD":  ((0x20, 0xA0, 0x60), (0x21, 0xA1, 0x61), (0x14, 0x94, 0x54)),
}
_SINGLE = {"CLR": (0x0D, 8), "COM": (0x0D, 0), "NEG": (0x0D, 2),
           "TEST": (0x0D, 4), "INC": (0x29, 0), "DEC": (0x2B, 0)}
_CC = {"F": 0, "LT": 1, "LE": 2, "ULE": 3, "OV": 4, "MI": 5,
       "EQ": 6, "Z": 6, "C": 7, "T": 8, "GE": 9, "GT": 10,
       "UGT": 11, "NOV": 12, "PL": 13, "NE": 14, "NZ": 14, "NC": 15}
_Z8000_CC = _CC


def _reg(name: str) -> int:
    r = _REGS.get(name.strip().upper())
    if r is None:
        raise AsmError("bad Z8000 register %r" % name)
    return r


def _operand(spec: str, labels: dict[str, int]) -> tuple[str, int, list[int]]:
    s = spec.strip()
    if s.startswith("#"):
        return "IM", 0, [_int_value(s, labels) & 0xFFFF]
    m = re.fullmatch(r"@R(\d+)", s, re.I)
    if m:
        return "IR", int(m.group(1)), []
    m = re.fullmatch(r"([^()]+)\(R(\d+)\)", s, re.I)
    if m:
        off = _int_value(m.group(1), labels) & 0xFFFF
        return "X", int(m.group(2)), [off]
    if s.upper() in _REGS:
        return "R", _reg(s), []
    return "DA", 0, [_int_value(s, labels) & 0xFFFF]


def _mm(mode: str) -> int:
    if mode in ("IM", "IR"):
        return 0
    if mode == "R":
        return 2
    return 1


class AsmZ8000(Assembler):
    endian = "big"

    @staticmethod
    def _split(mn: str) -> tuple[str, str]:
        if "." in mn:
            base, suf = mn.split(".", 1)
            if suf not in ("B", "W", "L"):
                raise AsmError("bad Z8000 size %r" % suf)
            return base, suf
        return mn, "W"

    @staticmethod
    def _ext_len(spec: str, size: str = "W") -> int:
        s = spec.strip()
        if s.startswith("#"):
            return 4 if size == "L" else 2
        if re.fullmatch(r"@R\d+", s, re.I):
            return 0
        if re.fullmatch(r"[^()]+\(R\d+\)", s, re.I):
            return 2
        if s.upper() in _REGS:
            return 0
        return 2

    @staticmethod
    def _is_reg(spec: str) -> bool:
        return spec.strip().upper() in _REGS

    def _size(self, mn: str, ops: list[str]) -> int:
        base, size = self._split(mn)
        if base in _SINGLE:
            return 2 + self._ext_len(ops[0], size)
        if base in _ALU_BASE:
            if base == "LD" and not self._is_reg(ops[0]):
                return 2 + self._ext_len(ops[0], size)
            return 2 + self._ext_len(ops[1], size)
        if base in ("MULT", "MULTL", "DIV", "DIVL"):
            src = ops[1].strip()
            if src.startswith("#"):
                return 6 if base.endswith("L") else 4
            if re.fullmatch(r"@R\d+", src, re.I):
                return 2
            return 4
        if base in ("PUSH", "POP"):
            if base == "PUSH" and ops and ops[0].strip().startswith("#"):
                return 4
            return 2
        if base in ("PUSHL", "POPL"):
            return 2
        if base in ("BIT", "SET", "RES"):
            if len(ops) == 2 and self._is_reg(ops[1]):
                return 4
            return 2
        if base in ("SLL", "SRL", "SLA", "SRA", "SLLL", "SRLL",
                    "SLAL", "SRAL", "SLLB", "SRLB", "SLAB", "SRAB"):
            return 4
        if base in ("RL", "RR", "RLC", "RRC", "RLDB", "RRDB"):
            return 2
        if base in ("EX", "EXB", "TCC", "TCCB", "LDK"):
            return 2
        if base in ("DJNZ", "DBJNZ", "DI", "EI", "NOP", "HALT", "IRET"):
            return 2
        if base in ("INC", "DEC") and len(ops) == 2:
            return 2
        if base in ("JP", "CALL"):
            return 2 + self._ext_len(ops[-1], size)
        if base in ("JR", "RET", "SC"):
            return 2
        raise AsmError("unknown Z8000 instruction %s" % mn)

    def _encode_alu(self, base: str, size: str, ops: list[str],
                    labels: dict[str, int]) -> bytes:
        table = _ALU_BASE[base]
        idx = {"B": 0, "W": 1, "L": 2}[size]
        row = table[idx]
        if row is None:
            raise AsmError("Z8000 %s has no .%s form" % (base, size))
        imm_base, reg_base, addr_base = row
        ext_n = 4 if size == "L" else 2
        if base == "LD" and len(ops) == 2 and not self._is_reg(ops[0]):
            # store form: LD <ea>,Rn
            store_dst, store_src = ops[0].strip(), ops[1].strip()
            store_reg = _reg(store_src)
            m = re.fullmatch(r"@R(\d+)", store_dst, re.I)
            store = {"B": (0x2E, 0x6E), "W": (0x2F, 0x6F),
                     "L": (0x1D, 0x5D)}[size]
            if m:
                n = int(m.group(1))
                return ((store[0] << 8) | (n << 4) | store_reg).to_bytes(
                    2, "big")
            mode, field, ext = _operand(store_dst, labels)
            if mode == "DA":
                word = (store[1] << 8) | store_reg
            elif mode == "X":
                word = (store[1] << 8) | (field << 4) | store_reg
            else:
                raise AsmError("bad Z8000 LD destination")
            return word.to_bytes(2, "big") + b"".join(
                v.to_bytes(2, "big") for v in ext)
        dst = _reg(ops[0])
        src = ops[1].strip()
        if self._is_reg(src):
            if reg_base is None:
                raise AsmError("Z8000 %s has no register form" % base)
            s = _reg(src)
            return ((reg_base << 8) | (s << 4) | dst).to_bytes(2, "big")
        m_ir = re.fullmatch(r"@R(\d+)", src, re.I)
        if m_ir:
            s = int(m_ir.group(1))
            if s == 0:
                raise AsmError("Z8000 @R0 indirect cannot be encoded")
            return ((imm_base << 8) | (s << 4) | dst).to_bytes(2, "big")
        mode, field, ext = _operand(src, labels)
        if mode == "IM":
            word = (imm_base << 8) | dst
            val = _int_value(src.lstrip("#"), labels) & \
                ((1 << (8 * ext_n)) - 1)
            return word.to_bytes(2, "big") + val.to_bytes(ext_n, "big")
        if mode == "DA":
            word = (addr_base << 8) | dst
        elif mode == "X":
            word = (addr_base << 8) | (field << 4) | dst
        else:
            raise AsmError("bad Z8000 %s source" % base)
        return word.to_bytes(2, "big") + b"".join(
            v.to_bytes(2, "big") for v in ext)

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        base, size = self._split(mn)
        if base in _ALU_BASE:
            return self._encode_alu(base, size, ops, labels)
        if base in ("MULT", "MULTL", "DIV", "DIVL"):
            dst = _reg(ops[0])
            src = ops[1].strip()
            long_form = base.endswith("L")
            reg_base = {"MULT": 0x99, "DIV": 0x9B,
                        "MULTL": 0x98, "DIVL": 0x9A}[base]
            imm_base = {"MULT": 0x19, "DIV": 0x1B,
                        "MULTL": 0x18, "DIVL": 0x1A}[base]
            addr_base = {"MULT": 0x59, "DIV": 0x5B,
                         "MULTL": 0x58, "DIVL": 0x5A}[base]
            if self._is_reg(src):
                s = _reg(src)
                return ((reg_base << 8) | (s << 4) | dst).to_bytes(2, "big")
            m_ir = re.fullmatch(r"@R(\d+)", src, re.I)
            if m_ir:
                s = int(m_ir.group(1))
                if s == 0:
                    raise AsmError("Z8000 @R0 indirect cannot be encoded")
                return ((imm_base << 8) | (s << 4) | dst).to_bytes(2, "big")
            mode, field, ext = _operand(src, labels)
            if mode == "IM":
                n = 4 if long_form else 2
                val = _int_value(src.lstrip("#"), labels) & \
                    ((1 << (8 * n)) - 1)
                return ((imm_base << 8) | dst).to_bytes(2, "big") + \
                    val.to_bytes(n, "big")
            if mode == "DA":
                word = (addr_base << 8) | dst
            elif mode == "X":
                word = (addr_base << 8) | (field << 4) | dst
            else:
                raise AsmError("bad Z8000 %s source" % base)
            return word.to_bytes(2, "big") + b"".join(
                v.to_bytes(2, "big") for v in ext)
        if base in ("PUSH", "PUSHL", "POP", "POPL"):
            if base == "PUSH" and ops and ops[0].strip().startswith("#"):
                val = _int_value(ops[0].strip().lstrip("#"), labels) & 0xFFFF
                return b"\x0D\xF9" + val.to_bytes(2, "big")
            if len(ops) != 1 or not self._is_reg(ops[0]):
                raise AsmError("Z8000 %s needs a register" % base)
            r = _reg(ops[0])
            if base == "PUSH":
                word = 0x93F3 | 0
                word = (0x93 << 8) | (15 << 4) | r
            elif base == "PUSHL":
                word = (0x91 << 8) | (15 << 4) | r
            elif base == "POP":
                word = (0x97 << 8) | (15 << 4) | r
            else:
                word = (0x95 << 8) | (15 << 4) | r
            return word.to_bytes(2, "big")
        if base in ("BIT", "SET", "RES"):
            d = _reg(ops[0])
            src = ops[1].strip()
            fixed = {"BIT": (0xA7, 0x27, 0x67),
                     "SET": (0xA5, 0x25, 0x65),
                     "RES": (0xA3, 0x23, 0x63)}[base]
            if src.startswith("#"):
                n = _int_value(src.lstrip("#"), labels) & 0xF
                return ((fixed[0] << 8) | (d << 4) | n).to_bytes(2, "big")
            if self._is_reg(src):
                s = _reg(src)
                word1 = ((fixed[1] << 8) | s).to_bytes(2, "big")
                word2 = (d << 8).to_bytes(2, "big")
                return word1 + word2
            raise AsmError("Z8000 %s needs #bit or a register" % base)
        if base in ("SLL", "SRL", "SLA", "SRA", "SLLL", "SRLL",
                    "SLAL", "SRAL", "SLLB", "SRLB", "SLAB", "SRAB"):
            d = _reg(ops[0])
            count = _int_value(ops[1].strip().lstrip("#"), labels)
            right = base.startswith("SR")
            if right:
                count = -count
            if base in ("SLLB", "SRLB", "SLAB", "SRAB"):
                shift_high = 0xB2
                shift_fixed = 0x01 if base in ("SLLB", "SRLB") else 0x09
            elif base in ("SLLL", "SRLL", "SLAL", "SRAL"):
                shift_high = 0xB3
                shift_fixed = 0x05 if base in ("SLLL", "SRLL") else 0x0D
            else:
                shift_high = 0xB3
                shift_fixed = 0x01 if base in ("SLL", "SRL") else 0x09
            word = (shift_high << 8) | (d << 4) | shift_fixed
            return word.to_bytes(2, "big") + (count & 0xFFFF).to_bytes(
                2, "big")
        if base in ("RL", "RR", "RLC", "RRC"):
            d = _reg(ops[0])
            count = _int_value(ops[1].strip().lstrip("#"), labels)
            if count not in (1, 2):
                raise AsmError("Z8000 rotate count must be 1 or 2")
            rot = {"RL": 0x00, "RR": 0x04,
                   "RLC": 0x08, "RRC": 0x0C}[base] | ((count - 1) << 1)
            word = (0xB3 << 8) | (d << 4) | rot
            return word.to_bytes(2, "big")
        if base in ("RLDB", "RRDB"):
            a = _reg(ops[0])
            b = _reg(ops[1])
            word = ((0xBE if base == "RLDB" else 0xBC) << 8) | \
                (a << 4) | b
            return word.to_bytes(2, "big")
        if base in ("EX", "EXB"):
            d = _reg(ops[0])
            s = _reg(ops[1])
            word = ((0xAD if base == "EX" else 0xAC) << 8) | (s << 4) | d
            return word.to_bytes(2, "big")
        if base in ("TCC", "TCCB"):
            cc = _CC[ops[0].strip().upper()]
            d = _reg(ops[1])
            word = ((0xAF if base == "TCC" else 0xAE) << 8) | \
                (d << 4) | cc
            return word.to_bytes(2, "big")
        if base == "LDK":
            d = _reg(ops[0])
            n = _int_value(ops[1].strip().lstrip("#"), labels) & 0xF
            return ((0xBD << 8) | (d << 4) | n).to_bytes(2, "big")
        if base in ("DJNZ", "DBJNZ"):
            r = _reg(ops[0])
            jnz_target = _int_value(ops[1], labels)
            dsp = ((pc + 2 - jnz_target) & 0xFFFF) // 2
            if not 0 <= dsp <= 0x7F:
                raise AsmError("Z8000 %s target out of range" % base)
            word = 0xF000 | (r << 8) | \
                (0x80 if base == "DJNZ" else 0) | dsp
            return word.to_bytes(2, "big")
        if base in ("DI", "EI"):
            n = 0
            if ops:
                n = _int_value(ops[0].strip().lstrip("#"), labels) & 3
            word = (0x7C << 8) | (0x04 if base == "EI" else 0) | n
            return word.to_bytes(2, "big")
        if base == "NOP":
            return b"\x8D\x07"
        if base == "HALT":
            return b"\x7A\x00"
        if base == "IRET":
            return b"\x7B\x00"
        if base in _SINGLE:
            base_code, sub = _SINGLE[base]
            if len(ops) == 2 and base in ("INC", "DEC"):
                d = _reg(ops[0])
                n = _int_value(ops[1].strip().lstrip("#"), labels) & 0xF
                top = 0xA9 if base == "INC" else 0xAB
                word = (top << 8) | (d << 4) | ((n - 1) & 0xF)
                return word.to_bytes(2, "big")
            mode, field, ext = _operand(ops[0], labels)
            top = (_mm(mode) << 6) | base_code
            word = (top << 8) | (field << 4) | sub
            return word.to_bytes(2, "big") + b"".join(
                v.to_bytes(2, "big") for v in ext)
        if base in ("JP", "CALL"):
            cc = 8
            jump_target = ops[-1]
            if len(ops) == 2:
                if base == "CALL":
                    raise AsmError("Z8000 CALL is unconditional")
                cc = _CC[ops[0].upper()]
            mode, field, ext = _operand(jump_target, labels)
            top = (_mm(mode) << 6) | (0x1E if base == "JP" else 0x1F)
            low = cc if base == "JP" else 0
            word = (top << 8) | (field << 4) | low
            return word.to_bytes(2, "big") + b"".join(
                v.to_bytes(2, "big") for v in ext)
        if base == "JR":
            cc = 8
            jr_target = ops[-1]
            if len(ops) == 2:
                cc = _CC[ops[0].upper()]
            off = (_int_value(jr_target, labels) - (pc + 2)) // 2
            if not -128 <= off <= 127:
                raise AsmError("Z8000 JR out of range")
            return (0xE000 | (cc << 8) | (off & 0xFF)).to_bytes(2, "big")
        if base == "RET":
            cc = _CC[ops[0].upper()] if ops else 8
            return (0x9E00 | cc).to_bytes(2, "big")
        if base == "SC":
            return (0x7F00 | (_int_value(ops[0], labels) & 0xFF)).to_bytes(
                2, "big")
        raise AsmError("unknown Z8000 instruction %s" % mn)


class _Mem64k:
    """Bytearray adapter that gives the vendored core a 64 KB window."""

    __slots__ = ("mem",)

    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def __getitem__(self, addr: int) -> int:
        return self.mem[addr & 0xFFFF]

    def __setitem__(self, addr: int, value: int) -> None:
        self.mem[addr & 0xFFFF] = value & 0xFF


class EmuZ8000:
    """Non-segmented Z8002-mode driver for the vendored Z8001 core.

    The core is the full MAME-derived implementation; SOPHIE keeps its
    historical 64 KB flat memory and ``SC``-returns-to-BASIC convention.
    """

    def __init__(self, mem: bytearray) -> None:
        self.mem = mem
        self.core = Z8001Native(_Mem64k(mem))

    def run(self, start: int, max_steps: int = 200000) -> int:
        c = self.core
        c.regs = [0] * 16
        c.regs[15] = 0xFFFE
        c.fcw = F_SN
        c.pc = start & 0xFFFF
        c.pc_b15 = 0
        c.addr_b15 = 0
        c.halt = False
        c.trap_req = 0
        c.trap_tag = 0
        c.trap_op_word = 0
        c.vi_line = False
        c.step_count = 0
        for _ in range(max_steps):
            op = (self.mem[c.pc & 0xFFFF] << 8) | \
                self.mem[(c.pc + 1) & 0xFFFF]
            if (op & 0xFF00) == 0x7F00:       # SC #n: return to BASIC
                return c.regs[0]
            if c.halt:
                return c.regs[0]
            try:
                c.step()
            except MachineError as exc:
                raise AsmError("Z8000: %s" % exc) from exc
        raise AsmError("Z8000 emulator step limit")
