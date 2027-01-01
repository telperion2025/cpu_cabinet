# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""m6809 backend for the SOPHIE inline assembler.

The MC6809 instruction set is modelled: byte and word loads/stores,
arithmetic/logic, shifts and rotates, indexed addressing, stack
push/pull, EXG/TFR, long branches, and the interrupt/RETURN group.
"""
from __future__ import annotations

import re
from typing import Any

from .common import (
    AsmError,
    Assembler,
    _be16,
    _int_value,
    _read_mem,
)


def _op(pre: int, opcode: int, size: int = 1) -> tuple[int, int, int]:
    return pre, opcode, size


# mnemonic -> mode -> (prefix, opcode, operand size)
_M6809_FORMS: dict[str, dict[str, tuple[int, int, int]]] = {
    "LDA": {"imm": _op(0, 0x86), "dir": _op(0, 0x96),
            "idx": _op(0, 0xA6), "ext": _op(0, 0xB6)},
    "LDB": {"imm": _op(0, 0xC6), "dir": _op(0, 0xD6),
            "idx": _op(0, 0xE6), "ext": _op(0, 0xF6)},
    "STA": {"dir": _op(0, 0x97), "idx": _op(0, 0xA7),
            "ext": _op(0, 0xB7)},
    "STB": {"dir": _op(0, 0xD7), "idx": _op(0, 0xE7),
            "ext": _op(0, 0xF7)},
    "LDD": {"imm": _op(0, 0xCC, 2), "dir": _op(0, 0xDC, 2),
            "idx": _op(0, 0xEC, 2), "ext": _op(0, 0xFC, 2)},
    "STD": {"dir": _op(0, 0xDD, 2), "idx": _op(0, 0xED, 2),
            "ext": _op(0, 0xFD, 2)},
    "LDX": {"imm": _op(0, 0x8E, 2), "dir": _op(0, 0x9E, 2),
            "idx": _op(0, 0xAE, 2), "ext": _op(0, 0xBE, 2)},
    "STX": {"dir": _op(0, 0x9F, 2), "idx": _op(0, 0xAF, 2),
            "ext": _op(0, 0xBF, 2)},
    "LDY": {"imm": _op(0x10, 0x8E, 2), "dir": _op(0x10, 0x9E, 2),
            "idx": _op(0x10, 0xAE, 2), "ext": _op(0x10, 0xBE, 2)},
    "STY": {"dir": _op(0x10, 0x9F, 2), "idx": _op(0x10, 0xAF, 2),
            "ext": _op(0x10, 0xBF, 2)},
    "LDU": {"imm": _op(0, 0xCE, 2), "dir": _op(0, 0xDE, 2),
            "idx": _op(0, 0xEE, 2), "ext": _op(0, 0xFE, 2)},
    "STU": {"dir": _op(0, 0xDF, 2), "idx": _op(0, 0xEF, 2),
            "ext": _op(0, 0xFF, 2)},
    "LDS": {"imm": _op(0x10, 0xCE, 2), "dir": _op(0x10, 0xDE, 2),
            "idx": _op(0x10, 0xEE, 2), "ext": _op(0x10, 0xFE, 2)},
    "STS": {"dir": _op(0x10, 0xDF, 2), "idx": _op(0x10, 0xEF, 2),
            "ext": _op(0x10, 0xFF, 2)},
    "ADDA": {"imm": _op(0, 0x8B), "dir": _op(0, 0x9B),
             "idx": _op(0, 0xAB), "ext": _op(0, 0xBB)},
    "ADDB": {"imm": _op(0, 0xCB), "dir": _op(0, 0xDB),
             "idx": _op(0, 0xEB), "ext": _op(0, 0xFB)},
    "ADCA": {"imm": _op(0, 0x89), "dir": _op(0, 0x99),
             "idx": _op(0, 0xA9), "ext": _op(0, 0xB9)},
    "ADCB": {"imm": _op(0, 0xC9), "dir": _op(0, 0xD9),
             "idx": _op(0, 0xE9), "ext": _op(0, 0xF9)},
    "SUBA": {"imm": _op(0, 0x80), "dir": _op(0, 0x90),
             "idx": _op(0, 0xA0), "ext": _op(0, 0xB0)},
    "SUBB": {"imm": _op(0, 0xC0), "dir": _op(0, 0xD0),
             "idx": _op(0, 0xE0), "ext": _op(0, 0xF0)},
    "SBCA": {"imm": _op(0, 0x82), "dir": _op(0, 0x92),
             "idx": _op(0, 0xA2), "ext": _op(0, 0xB2)},
    "SBCB": {"imm": _op(0, 0xC2), "dir": _op(0, 0xD2),
             "idx": _op(0, 0xE2), "ext": _op(0, 0xF2)},
    "CMPA": {"imm": _op(0, 0x81), "dir": _op(0, 0x91),
             "idx": _op(0, 0xA1), "ext": _op(0, 0xB1)},
    "CMPB": {"imm": _op(0, 0xC1), "dir": _op(0, 0xD1),
             "idx": _op(0, 0xE1), "ext": _op(0, 0xF1)},
    "ANDA": {"imm": _op(0, 0x84), "dir": _op(0, 0x94),
             "idx": _op(0, 0xA4), "ext": _op(0, 0xB4)},
    "ANDB": {"imm": _op(0, 0xC4), "dir": _op(0, 0xD4),
             "idx": _op(0, 0xE4), "ext": _op(0, 0xF4)},
    "BITA": {"imm": _op(0, 0x85), "dir": _op(0, 0x95),
             "idx": _op(0, 0xA5), "ext": _op(0, 0xB5)},
    "BITB": {"imm": _op(0, 0xC5), "dir": _op(0, 0xD5),
             "idx": _op(0, 0xE5), "ext": _op(0, 0xF5)},
    "EORA": {"imm": _op(0, 0x88), "dir": _op(0, 0x98),
             "idx": _op(0, 0xA8), "ext": _op(0, 0xB8)},
    "EORB": {"imm": _op(0, 0xC8), "dir": _op(0, 0xD8),
             "idx": _op(0, 0xE8), "ext": _op(0, 0xF8)},
    "ORA": {"imm": _op(0, 0x8A), "dir": _op(0, 0x9A),
            "idx": _op(0, 0xAA), "ext": _op(0, 0xBA)},
    "ORB": {"imm": _op(0, 0xCA), "dir": _op(0, 0xDA),
            "idx": _op(0, 0xEA), "ext": _op(0, 0xFA)},
    "ADDD": {"imm": _op(0, 0xC3, 2), "dir": _op(0, 0xD3, 2),
             "idx": _op(0, 0xE3, 2), "ext": _op(0, 0xF3, 2)},
    "SUBD": {"imm": _op(0, 0x83, 2), "dir": _op(0, 0x93, 2),
             "idx": _op(0, 0xA3, 2), "ext": _op(0, 0xB3, 2)},
    "CMPX": {"imm": _op(0, 0x8C, 2), "dir": _op(0, 0x9C, 2),
             "idx": _op(0, 0xAC, 2), "ext": _op(0, 0xBC, 2)},
    "CMPY": {"imm": _op(0x10, 0x8C, 2), "dir": _op(0x10, 0x9C, 2),
             "idx": _op(0x10, 0xAC, 2), "ext": _op(0x10, 0xBC, 2)},
    "CMPD": {"imm": _op(0x10, 0x83, 2), "dir": _op(0x10, 0x93, 2),
             "idx": _op(0x10, 0xA3, 2), "ext": _op(0x10, 0xB3, 2)},
    "CMPU": {"imm": _op(0x11, 0x83, 2), "dir": _op(0x11, 0x93, 2),
             "idx": _op(0x11, 0xA3, 2), "ext": _op(0x11, 0xB3, 2)},
    "CMPS": {"imm": _op(0x11, 0x8C, 2), "dir": _op(0x11, 0x9C, 2),
             "idx": _op(0x11, 0xAC, 2), "ext": _op(0x11, 0xBC, 2)},
    "NEG": {"dir": _op(0, 0x00), "idx": _op(0, 0x60),
            "ext": _op(0, 0x70)},
    "COM": {"dir": _op(0, 0x03), "idx": _op(0, 0x63),
            "ext": _op(0, 0x73)},
    "LSR": {"dir": _op(0, 0x04), "idx": _op(0, 0x64),
            "ext": _op(0, 0x74)},
    "ROR": {"dir": _op(0, 0x06), "idx": _op(0, 0x66),
            "ext": _op(0, 0x76)},
    "ASR": {"dir": _op(0, 0x07), "idx": _op(0, 0x67),
            "ext": _op(0, 0x77)},
    "ASL": {"dir": _op(0, 0x08), "idx": _op(0, 0x68),
            "ext": _op(0, 0x78)},
    "ROL": {"dir": _op(0, 0x09), "idx": _op(0, 0x69),
            "ext": _op(0, 0x79)},
    "DEC": {"dir": _op(0, 0x0A), "idx": _op(0, 0x6A),
            "ext": _op(0, 0x7A)},
    "INC": {"dir": _op(0, 0x0C), "idx": _op(0, 0x6C),
            "ext": _op(0, 0x7C)},
    "TST": {"dir": _op(0, 0x0D), "idx": _op(0, 0x6D),
            "ext": _op(0, 0x7D)},
    "JMP": {"dir": _op(0, 0x0E), "idx": _op(0, 0x6E),
            "ext": _op(0, 0x7E)},
    "CLR": {"dir": _op(0, 0x0F), "idx": _op(0, 0x6F),
            "ext": _op(0, 0x7F)},
    "JSR": {"dir": _op(0, 0x9D), "idx": _op(0, 0xAD),
            "ext": _op(0, 0xBD)},
    "LEAX": {"idx": _op(0, 0x30)},
    "LEAY": {"idx": _op(0, 0x31)},
    "LEAS": {"idx": _op(0, 0x32)},
    "LEAU": {"idx": _op(0, 0x33)},
}

# Aliases used by 6809 assemblers.
_M6809_FORMS["LDAA"] = _M6809_FORMS["LDA"]
_M6809_FORMS["LDAB"] = _M6809_FORMS["LDB"]
_M6809_FORMS["ORAA"] = _M6809_FORMS["ORA"]
_M6809_FORMS["ORAB"] = _M6809_FORMS["ORB"]

# mnemonic -> (prefix, opcode, extra operand bytes)
_M6809_INH: dict[str, tuple[int, int, int]] = {
    "NOP": (0, 0x12, 0), "SYNC": (0, 0x13, 0), "DAA": (0, 0x19, 0),
    "SEX": (0, 0x1D, 0), "RTS": (0, 0x39, 0), "ABX": (0, 0x3A, 0),
    "RTI": (0, 0x3B, 0), "MUL": (0, 0x3D, 0), "SWI": (0, 0x3F, 0),
    "SWI2": (0x10, 0x3F, 0), "SWI3": (0x11, 0x3F, 0),
    "ORCC": (0, 0x1A, 1), "ANDCC": (0, 0x1C, 1),
    "CWAI": (0, 0x3C, 1), "EXG": (0, 0x1E, 1), "TFR": (0, 0x1F, 1),
    "PSHS": (0, 0x34, 1), "PULS": (0, 0x35, 1),
    "PSHU": (0, 0x36, 1), "PULU": (0, 0x37, 1),
}

_M6809_ACC = {
    "NEGA": 0x40, "COMA": 0x43, "LSRA": 0x44, "RORA": 0x46,
    "ASRA": 0x47, "ASLA": 0x48, "ROLA": 0x49, "DECA": 0x4A,
    "INCA": 0x4C, "TSTA": 0x4D, "CLRA": 0x4F,
    "NEGB": 0x50, "COMB": 0x53, "LSRB": 0x54, "RORB": 0x56,
    "ASRB": 0x57, "ASLB": 0x58, "ROLB": 0x59, "DECB": 0x5A,
    "INCB": 0x5C, "TSTB": 0x5D, "CLRB": 0x5F,
}
for _mn, _opc in _M6809_ACC.items():
    _M6809_INH[_mn] = (0, _opc, 0)

_M6809_BR8 = {
    "BRA": 0x20, "BRN": 0x21, "BHI": 0x22, "BLS": 0x23,
    "BCC": 0x24, "BHS": 0x24, "BCS": 0x25, "BLO": 0x25,
    "BNE": 0x26, "BEQ": 0x27, "BVC": 0x28, "BVS": 0x29,
    "BPL": 0x2A, "BMI": 0x2B, "BGE": 0x2C, "BLT": 0x2D,
    "BGT": 0x2E, "BLE": 0x2F, "BSR": 0x8D,
}
_M6809_BR16 = {
    "LBRA": (0, 0x16), "LBSR": (0, 0x17),
    "LBHI": (0x10, 0x22), "LBLS": (0x10, 0x23),
    "LBCC": (0x10, 0x24), "LBHS": (0x10, 0x24),
    "LBCS": (0x10, 0x25), "LBLO": (0x10, 0x25),
    "LBNE": (0x10, 0x26), "LBEQ": (0x10, 0x27),
    "LBVC": (0x10, 0x28), "LBVS": (0x10, 0x29),
    "LBPL": (0x10, 0x2A), "LBMI": (0x10, 0x2B),
    "LBGE": (0x10, 0x2C), "LBLT": (0x10, 0x2D),
    "LBGT": (0x10, 0x2E), "LBLE": (0x10, 0x2F),
}

_M6809_ALIASES = {"LDAA": "LDA", "LDAB": "LDB",
                  "ORAA": "ORA", "ORAB": "ORB"}
_M6809_DECODE = {(pre, op): (_M6809_ALIASES.get(mn, mn), mode)
                 for mn, forms in _M6809_FORMS.items()
                 for mode, (pre, op, _size) in forms.items()
                 if mn not in _M6809_ALIASES}
_M6809_INH_DECODE = {(pre, op): (mn, extra)
                     for mn, (pre, op, extra) in _M6809_INH.items()}

_IDX_REGS = {"X": 0, "Y": 1, "U": 2, "S": 3}
_IDX_NAMES = ("X", "Y", "U", "S")


def _signed(value: int, bits: int) -> int:
    return value - (1 << bits) if value & (1 << (bits - 1)) else value


def _looks_like_label(text: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text.strip()))


def _index_bytes(spec: str, labels: dict, pc: int | None = None,
                 opcode_len: int = 1) -> bytes:
    s = spec.strip()
    indirect = s.startswith("[") and s.endswith("]")
    if indirect:
        s = s[1:-1].strip()
    if "," in s:
        expr, reg = s.rsplit(",", 1)
        expr = expr.strip()
        reg = reg.strip().upper()
    else:
        expr = s
        reg = ""
    if not reg:
        if not indirect:
            raise AsmError("6809 indexed operand needs a register")
        return bytes([0x9F]) + _be16(_int_value(expr, labels))
    suffix = ""
    if reg.endswith("++"):
        suffix, reg = "++", reg[:-2]
    elif reg.endswith("+"):
        suffix, reg = "+", reg[:-1]
    elif reg.startswith("--"):
        suffix, reg = "--", reg[2:]
    elif reg.startswith("-"):
        suffix, reg = "-", reg[1:]
    if reg == "PCR":
        if suffix:
            raise AsmError("6809 PCR cannot auto-increment")
        indirect_bit = 0x10 if indirect else 0
        if _looks_like_label(expr):
            if pc is None:
                return bytes([0x8D | indirect_bit]) + b"\x00\x00"
            target = _int_value(expr, labels)
            base = pc + opcode_len + 3
            return bytes([0x8D | indirect_bit]) + _be16(target - base)
        value = _int_value(expr or "0", labels)
        mode = 0x8D if not -128 <= value <= 127 else 0x8C
        data = _be16(value) if mode & 1 else bytes([value & 0xFF])
        return bytes([mode | indirect_bit]) + data
    if reg not in _IDX_REGS:
        raise AsmError("bad 6809 index register %r" % reg)
    rr = _IDX_REGS[reg] << 5
    indbit = 0x10 if indirect else 0
    if suffix == "+":
        return bytes([0x80 | rr | indbit])
    if suffix == "++":
        return bytes([0x81 | rr | indbit])
    if suffix == "-":
        return bytes([0x82 | rr | indbit])
    if suffix == "--":
        return bytes([0x83 | rr | indbit])
    if expr == "":
        return bytes([0x84 | rr | indbit])
    up = expr.upper()
    if up == "A":
        return bytes([0x86 | rr | indbit])
    if up == "B":
        return bytes([0x85 | rr | indbit])
    if up == "D":
        return bytes([0x8B | rr | indbit])
    value = _int_value(expr, labels)
    force16 = _looks_like_label(expr)
    if not force16 and not indirect and -16 <= value <= 15:
        return bytes([rr | (value & 0x1F)])
    if not force16 and -128 <= value <= 127:
        mode = 0x88 | rr
        data = bytes([value & 0xFF])
    else:
        mode = 0x89 | rr
        data = _be16(value)
    if indirect:
        mode |= 0x10
    return bytes([mode]) + data


_EXG_CODES = {"D": 0, "X": 1, "Y": 2, "U": 3, "S": 4, "PC": 5,
              "A": 8, "B": 9, "CC": 10, "DP": 11}
_STACK_BITS = {"CC": 0, "A": 1, "B": 2, "DP": 3,
               "X": 4, "Y": 5, "PC": 7}


def _postbyte_operand(mn: str, text: str, labels: dict) -> int:
    if mn in ("EXG", "TFR"):
        parts = [p.strip().upper() for p in text.split(",")]
        if len(parts) != 2 or parts[0] not in _EXG_CODES or \
                parts[1] not in _EXG_CODES:
            raise AsmError("6809 EXG/TFR needs two registers")
        return (_EXG_CODES[parts[0]] << 4) | _EXG_CODES[parts[1]]
    if mn in ("PSHS", "PULS", "PSHU", "PULU"):
        bits = 0
        stack_reg = "U" if mn in ("PSHS", "PULS") else "S"
        for part in text.split(","):
            name = part.strip().upper()
            if not name:
                continue
            if name in ("U", "S") and name == stack_reg:
                bits |= 1 << 6
            elif name in _STACK_BITS:
                bits |= 1 << _STACK_BITS[name]
            else:
                raise AsmError("bad 6809 stack register %r" % name)
        return bits
    return _int_value(text.lstrip("#"), labels) & 0xFF


class Asm6809(Assembler):
    endian = "big"

    def _normalize(self, mn: str, ops: list[str], state: Any) -> list[str]:
        return [",".join(ops)] if ops else []

    def _mode(self, mn: str, operand: str) -> str:
        if operand.startswith("#"):
            return "imm"
        if "," in operand or (operand.startswith("[") and "]" in operand):
            return "idx"
        if _looks_like_label(operand):
            return "ext"
        value = _int_value(operand, {})
        return "dir" if 0 <= value <= 0xFF else "ext"

    def _size(self, mn: str, ops: list[str]) -> int:
        if mn in _M6809_INH:
            pre, _opc, extra = _M6809_INH[mn]
            return (1 if pre else 0) + 1 + extra
        if mn in _M6809_BR8:
            return 2
        if mn in _M6809_BR16:
            pre, _opc = _M6809_BR16[mn]
            return (1 if pre else 0) + 3
        if mn not in _M6809_FORMS:
            raise AsmError("unknown 6809 instruction %s" % mn)
        operand = ops[0] if ops else ""
        mode = self._mode(mn, operand)
        forms = _M6809_FORMS[mn]
        if mode not in forms:
            raise AsmError("%s does not support %s" % (mn, mode))
        pre, _opc, size = forms[mode]
        head = 1 if pre else 0
        if mode == "imm":
            return head + 1 + size
        if mode == "idx":
            return head + 1 + len(_index_bytes(operand, {}))
        return head + 1 + (1 if mode == "dir" else 2)

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict) -> bytes:
        if mn in _M6809_INH:
            pre, opcode, extra = _M6809_INH[mn]
            head = (bytes([pre]) if pre else b"") + bytes([opcode])
            if extra:
                value = _postbyte_operand(mn, ops[0], labels)
                head += bytes([value])
            return head
        if mn in _M6809_BR8:
            off = _int_value(ops[0], labels) - (pc + 2)
            if not -128 <= off <= 127:
                raise AsmError("6809 branch out of range")
            return bytes([_M6809_BR8[mn], off & 0xFF])
        if mn in _M6809_BR16:
            pre, opcode = _M6809_BR16[mn]
            size = (1 if pre else 0) + 3
            off = _int_value(ops[0], labels) - (pc + size)
            head = (bytes([pre]) if pre else b"") + bytes([opcode])
            return head + _be16(off & 0xFFFF)
        operand = ops[0] if ops else ""
        mode = self._mode(mn, operand)
        pre, opcode, size = _M6809_FORMS[mn][mode]
        head = (bytes([pre]) if pre else b"") + bytes([opcode])
        if mode == "imm":
            raw = operand.lstrip("#")
            if size == 2:
                return head + _be16(_int_value(raw, labels))
            return head + bytes([_int_value(raw, labels) & 0xFF])
        if mode == "idx":
            return head + _index_bytes(operand, labels, pc, len(head))
        value = _int_value(operand, labels)
        if mode == "dir":
            return head + bytes([value & 0xFF])
        return head + _be16(value)


# ---------------------------------------------------------------------------
# Emulator
# ---------------------------------------------------------------------------

_C = 0x01
_V = 0x02
_Z = 0x04
_N = 0x08
_I = 0x10
_H = 0x20
_F = 0x40
_E = 0x80

_PUSH_ORDER = ("CC", "A", "B", "DP", "X", "Y", "U", "PC")
_EXG_NAMES = {0: "D", 1: "X", 2: "Y", 3: "U", 4: "S", 5: "PC",
              8: "A", 9: "B", 10: "CC", 11: "DP"}
_UNDEF_EXG = {6, 7, 12, 13, 14, 15}


class Emu6809:
    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def _read(self, addr: int, n: int = 1) -> int:
        return _read_mem(self.mem, addr, n, "big")

    def _write(self, addr: int, v: int, n: int = 1) -> None:
        if n == 2:
            self.mem[addr & 0xFFFF] = (v >> 8) & 0xFF
            self.mem[(addr + 1) & 0xFFFF] = v & 0xFF
        else:
            self.mem[addr & 0xFFFF] = v & 0xFF

    def run(self, start: int, max_steps: int = 200000) -> int:
        a = b = 0
        x = y = u = 0
        s = 0xFFFF
        dp = 0
        cc = _I | _F
        pc = start & 0xFFFF

        def get_d() -> int:
            return (a << 8) | b

        def set_d(v: int) -> None:
            nonlocal a, b
            a = (v >> 8) & 0xFF
            b = v & 0xFF

        def push(v: int) -> None:
            nonlocal s
            s = (s - 1) & 0xFFFF
            self.mem[s] = v & 0xFF
            s = (s - 1) & 0xFFFF
            self.mem[s] = (v >> 8) & 0xFF

        def pop() -> int:
            nonlocal s
            hi = self.mem[s]
            s = (s + 1) & 0xFFFF
            lo = self.mem[s]
            s = (s + 1) & 0xFFFF
            return (hi << 8) | lo

        def imm() -> int:
            nonlocal pc
            v = self.mem[pc]
            pc = (pc + 1) & 0xFFFF
            return v

        def word() -> int:
            nonlocal pc
            v = self._read(pc, 2)
            pc = (pc + 2) & 0xFFFF
            return v

        def nz(v: int, bits: int = 8) -> None:
            nonlocal cc
            cc &= ~(_N | _Z)
            if v & (1 << (bits - 1)):
                cc |= _N
            if (v & ((1 << bits) - 1)) == 0:
                cc |= _Z

        def set_c(flag: bool) -> None:
            nonlocal cc
            if flag:
                cc |= _C
            else:
                cc &= ~_C

        def set_v(flag: bool) -> None:
            nonlocal cc
            if flag:
                cc |= _V
            else:
                cc &= ~_V

        def add8(r: int, m: int) -> int:
            nonlocal cc
            res = (r + m) & 0xFF
            if (r & 0xF) + (m & 0xF) > 0xF:
                cc |= _H
            else:
                cc &= ~_H
            set_c(r + m > 0xFF)
            set_v((~(r ^ m) & (r ^ res) & 0x80) != 0)
            nz(res)
            return res

        def adc8(r: int, m: int) -> int:
            nonlocal cc
            cy = 1 if cc & _C else 0
            res = (r + m + cy) & 0xFF
            if (r & 0xF) + (m & 0xF) + cy > 0xF:
                cc |= _H
            else:
                cc &= ~_H
            set_c(r + m + cy > 0xFF)
            set_v((~(r ^ m) & (r ^ res) & 0x80) != 0)
            nz(res)
            return res

        def sub8(r: int, m: int) -> int:
            res = (r - m) & 0xFF
            set_c(m > r)
            set_v(((r ^ m) & (r ^ res) & 0x80) != 0)
            nz(res)
            return res

        def sbc8(r: int, m: int) -> int:
            bw = 1 if cc & _C else 0
            res = (r - m - bw) & 0xFF
            set_c(m + bw > r)
            set_v(((r ^ m) & (r ^ res) & 0x80) != 0)
            nz(res)
            return res

        def add16(r: int, m: int) -> int:
            res = (r + m) & 0xFFFF
            set_c(r + m > 0xFFFF)
            set_v((~(r ^ m) & (r ^ res) & 0x8000) != 0)
            nz(res, 16)
            return res

        def sub16(r: int, m: int) -> int:
            res = (r - m) & 0xFFFF
            set_c(m > r)
            set_v(((r ^ m) & (r ^ res) & 0x8000) != 0)
            nz(res, 16)
            return res

        def logic_nz(v: int, bits: int = 8) -> None:
            set_v(False)
            nz(v, bits)

        def ea_indexed() -> int:
            nonlocal pc, x, y, u, s
            pb = imm()
            if not pb & 0x80:
                reg = (x, y, u, s)[(pb >> 5) & 3]
                return (reg + _signed(pb & 0x1F, 5)) & 0xFFFF
            rr = (pb >> 5) & 3
            ind = bool(pb & 0x10)
            mode = pb & 0x0F
            regs = [x, y, u, s]
            if mode == 0:
                ea = regs[rr]
                regs[rr] = (ea + 1) & 0xFFFF
            elif mode == 1:
                ea = regs[rr]
                regs[rr] = (ea + 2) & 0xFFFF
            elif mode == 2:
                ea = (regs[rr] - 1) & 0xFFFF
                regs[rr] = ea
            elif mode == 3:
                ea = (regs[rr] - 2) & 0xFFFF
                regs[rr] = ea
            elif mode == 4:
                ea = regs[rr]
            elif mode == 5:
                ea = (regs[rr] + _signed(b, 8)) & 0xFFFF
            elif mode == 6:
                ea = (regs[rr] + _signed(a, 8)) & 0xFFFF
            elif mode == 7:
                ea = regs[rr]
            elif mode == 8:
                ea = (regs[rr] + _signed(imm(), 8)) & 0xFFFF
            elif mode == 9:
                ea = (regs[rr] + _signed(word(), 16)) & 0xFFFF
            elif mode == 0xA:
                ea = regs[rr]
            elif mode == 0xB:
                ea = (regs[rr] + get_d()) & 0xFFFF
            elif mode == 0xC:
                off = _signed(imm(), 8)
                ea = (pc + off) & 0xFFFF
            elif mode == 0xD:
                off = _signed(word(), 16)
                ea = (pc + off) & 0xFFFF
            elif mode == 0xE:
                ea = regs[rr]
            else:
                ea = word()
            x, y, u, s = regs
            if ind:
                ea = self._read(ea, 2)
            return ea

        def ea(mode: str, size: int) -> tuple[int, int]:
            """Return (effective address, immediate value)."""
            if mode == "imm":
                return 0, (word() if size == 2 else imm())
            if mode == "dir":
                addr = (dp << 8) | imm()
            elif mode == "ext":
                addr = word()
            elif mode == "idx":
                addr = ea_indexed()
            else:
                return 0, 0
            return addr, self._read(addr, size)

        def cond(code: int) -> bool:
            ccv = cc
            if code == 0:
                return True
            if code == 1:
                return False
            if code == 2:
                return not ccv & (_C | _Z)
            if code == 3:
                return bool(ccv & (_C | _Z))
            if code == 4:
                return not ccv & _C
            if code == 5:
                return bool(ccv & _C)
            if code == 6:
                return not ccv & _Z
            if code == 7:
                return bool(ccv & _Z)
            if code == 8:
                return not ccv & _V
            if code == 9:
                return bool(ccv & _V)
            if code == 10:
                return not ccv & _N
            if code == 11:
                return bool(ccv & _N)
            if code == 12:
                return bool(ccv & _N) == bool(ccv & _V)
            if code == 13:
                return bool(ccv & _N) != bool(ccv & _V)
            if code == 14:
                return not ccv & _Z and bool(ccv & _N) == bool(ccv & _V)
            return bool(ccv & _Z) or bool(ccv & _N) != bool(ccv & _V)

        def set_cc(v: int) -> None:
            nonlocal cc
            cc = v & 0xFF

        def push_s(mask: int) -> None:
            nonlocal s, u
            for i in reversed(range(8)):
                if not mask & (1 << i):
                    continue
                name = _PUSH_ORDER[i]
                if name in ("CC", "A", "B", "DP"):
                    push({"CC": cc, "A": a, "B": b, "DP": dp}[name])
                else:
                    val = u if name == "U" else {
                        "X": x, "Y": y, "PC": pc}[name]
                    push(val)

        def pull_s(mask: int) -> None:
            nonlocal cc, a, b, dp, x, y, u, pc, s
            for i in range(8):
                if not mask & (1 << i):
                    continue
                name = _PUSH_ORDER[i]
                if name in ("CC", "A", "B", "DP"):
                    val = pop()
                    if name == "CC":
                        cc = val
                    elif name == "A":
                        a = val
                    elif name == "B":
                        b = val
                    else:
                        dp = val
                else:
                    val = pop()
                    if name == "PC":
                        pc = val
                    elif name == "X":
                        x = val
                    elif name == "Y":
                        y = val
                    else:
                        u = val

        def exg_tfr(pb: int, transfer: bool) -> None:
            nonlocal x, y, u, s, dp, pc, a, b
            src = (pb >> 4) & 0xF
            dst = pb & 0xF
            if src in _UNDEF_EXG or dst in _UNDEF_EXG:
                return

            def get(code: int) -> tuple[int, int]:
                name = _EXG_NAMES[code]
                if name == "D":
                    return get_d(), 16
                if code >= 8:
                    return {"A": a, "B": b, "CC": cc, "DP": dp}[name], 8
                return {"X": x, "Y": y, "U": u, "S": s,
                        "PC": pc}[name], 16

            def put(code: int, val: int) -> None:
                nonlocal x, y, u, s, dp, pc, a, b
                name = _EXG_NAMES[code]
                if name == "D":
                    set_d(val)
                elif code >= 8:
                    if name == "A":
                        a = val & 0xFF
                    elif name == "B":
                        b = val & 0xFF
                    elif name == "CC":
                        set_cc(val)
                    else:
                        dp = val & 0xFF
                elif name == "PC":
                    pc = val & 0xFFFF
                elif name == "X":
                    x = val & 0xFFFF
                elif name == "Y":
                    y = val & 0xFFFF
                elif name == "U":
                    u = val & 0xFFFF
                else:
                    s = val & 0xFFFF

            sval, sw = get(src)
            dval, dw = get(dst)

            def conv(v: int, fw: int, tw: int) -> int:
                if fw == tw:
                    return v
                if fw == 8 and tw == 16:
                    return (v << 8) | v
                return v & 0xFF

            put(dst, conv(sval, sw, dw))
            if not transfer:
                put(src, conv(dval, dw, sw))

        def rti() -> None:
            nonlocal cc, a, b, dp, x, y, u, pc
            cc = pop()
            if cc & _E:
                a = pop()
                b = pop()
                dp = pop()
                x = pop()
                y = pop()
                u = pop()
            pc = pop()

        def swi(vector: int) -> None:
            nonlocal cc, pc
            push(pc)
            for val in (u, y, x):
                push(val)
            push(dp)
            push(b)
            push(a)
            push(cc | _E)
            cc &= ~_E
            cc |= _I
            pc = self._read(vector, 2)

        for _ in range(max_steps):
            op = imm()
            pre = 0
            if op in (0x10, 0x11):
                pre = op
                op = imm()
            key = (pre, op)
            if key in _M6809_INH_DECODE:
                mn, extra = _M6809_INH_DECODE[key]
                if extra:
                    val = imm()
                if mn == "NOP":
                    pass
                elif mn == "SYNC":
                    pass
                elif mn == "DAA":
                    cor = 0
                    t = a
                    if (t & 0x0F) > 9 or cc & _H:
                        cor |= 0x06
                    if t > 0x99 or cc & _C:
                        cor |= 0x60
                    elif t > 0x8F and cor & 0x06:
                        cor |= 0x60
                    res = (t + cor) & 0xFF
                    set_c(bool(cor & 0x60) or bool(cc & _C))
                    nz(res)
                    a = res
                elif mn == "SEX":
                    b = 0xFF if a & 0x80 else 0
                    set_v(False)
                    nz(get_d(), 16)
                elif mn == "RTS":
                    if s == 0xFFFF:
                        return a
                    pc = pop()
                elif mn == "ABX":
                    x = (x + b) & 0xFFFF
                elif mn == "RTI":
                    rti()
                elif mn == "MUL":
                    d = a * b
                    set_d(d)
                    set_c(bool(d & 0x80))
                elif mn == "SWI":
                    swi(0xFFFA)
                elif mn == "SWI2":
                    swi(0xFFF4)
                elif mn == "SWI3":
                    swi(0xFFF2)
                elif mn == "ORCC":
                    cc |= val
                elif mn == "ANDCC":
                    cc &= val
                elif mn == "CWAI":
                    cc &= val
                elif mn == "EXG":
                    exg_tfr(val, False)
                elif mn == "TFR":
                    exg_tfr(val, True)
                elif mn == "PSHS":
                    push_s(val)
                elif mn == "PULS":
                    pull_s(val)
                elif mn == "PSHU":
                    old = s
                    s = u
                    push_s(val)
                    u = s
                    s = old
                elif mn == "PULU":
                    old = s
                    s = u
                    pull_s(val)
                    u = s
                    s = old
                else:
                    # accumulator and inherent shift/inc/dec group
                    if mn.endswith("A"):
                        reg = "a"
                    elif mn.endswith("B"):
                        reg = "b"
                    else:
                        raise AsmError("unsupported 6809 opcode %02X" % op)
                    cur = a if reg == "a" else b
                    if mn.startswith("NEG"):
                        res = (-cur) & 0xFF
                        set_c(res != 0)
                        set_v(cur == 0x80)
                        nz(res)
                    elif mn.startswith("COM"):
                        res = cur ^ 0xFF
                        set_c(True)
                        set_v(False)
                        nz(res)
                    elif mn.startswith("LSR"):
                        set_c(bool(cur & 1))
                        set_v(False)
                        res = cur >> 1
                        nz(res)
                    elif mn.startswith("ROR"):
                        cy = 1 if cc & _C else 0
                        set_c(bool(cur & 1))
                        res = (cur >> 1) | (cy << 7)
                        nz(res)
                    elif mn.startswith("ASR"):
                        set_c(bool(cur & 1))
                        res = (cur >> 1) | (cur & 0x80)
                        nz(res)
                    elif mn.startswith("ASL"):
                        res = (cur << 1) & 0xFF
                        set_c(bool(cur & 0x80))
                        set_v((res & 0x80) != (cur & 0x80))
                        nz(res)
                    elif mn.startswith("ROL"):
                        cy = 1 if cc & _C else 0
                        set_c(bool(cur & 0x80))
                        res = ((cur << 1) | cy) & 0xFF
                        set_v((res & 0x80) != (cur & 0x80))
                        nz(res)
                    elif mn.startswith("DEC"):
                        res = (cur - 1) & 0xFF
                        set_v(cur == 0x80)
                        nz(res)
                    elif mn.startswith("INC"):
                        res = (cur + 1) & 0xFF
                        set_v(cur == 0x7F)
                        nz(res)
                    elif mn.startswith("TST"):
                        set_v(False)
                        nz(cur)
                        res = cur
                    else:
                        res = 0
                        set_c(False)
                        set_v(False)
                        nz(0)
                    if reg == "a":
                        a = res
                    else:
                        b = res
                continue
            if key in _M6809_BR8_MAP:
                code = _M6809_BR8_MAP[key]
                off = _signed(imm(), 8)
                if code == 0x8D:
                    ret = pc
                    push(ret)
                    pc = (pc + off) & 0xFFFF
                elif cond(code & 0x0F):
                    pc = (pc + off) & 0xFFFF
                continue
            if key in _M6809_BR16_MAP:
                code = _M6809_BR16_MAP[key]
                off = _signed(word(), 16)
                if code == 0x17:
                    ret = pc
                    push(ret)
                    pc = (pc + off) & 0xFFFF
                elif code == 0x16:
                    pc = (pc + off) & 0xFFFF
                elif cond(code & 0x0F):
                    pc = (pc + off) & 0xFFFF
                continue
            if key not in _M6809_DECODE:
                raise AsmError("unsupported 6809 opcode %02X" % op)
            mn, mode = _M6809_DECODE[key]
            pre_op, _opc, size = _M6809_FORMS[mn][mode]
            addr, val = ea(mode, size)
            if mn in ("LDA", "LDAA"):
                a = val
                logic_nz(a)
            elif mn in ("LDB", "LDAB"):
                b = val
                logic_nz(b)
            elif mn in ("STA",):
                self._write(addr, a)
                logic_nz(a)
            elif mn in ("STB",):
                self._write(addr, b)
                logic_nz(b)
            elif mn == "LDD":
                set_d(val)
                logic_nz(val, 16)
            elif mn == "STD":
                self._write(addr, get_d(), 2)
                logic_nz(get_d(), 16)
            elif mn in ("LDX", "LDY", "LDU", "LDS"):
                if mn == "LDX":
                    x = val
                elif mn == "LDY":
                    y = val
                elif mn == "LDU":
                    u = val
                else:
                    s = val
                logic_nz(val, 16)
            elif mn in ("STX", "STY", "STU", "STS"):
                v = {"STX": x, "STY": y, "STU": u, "STS": s}[mn]
                self._write(addr, v, 2)
                logic_nz(v, 16)
            elif mn in ("ADDA", "ADDB", "ADCA", "ADCB", "SUBA", "SUBB",
                        "SBCA", "SBCB", "CMPA", "CMPB", "ANDA", "ANDB",
                        "BITA", "BITB", "EORA", "EORB", "ORA", "ORB"):
                if mn.endswith("A"):
                    cur = a
                else:
                    cur = b
                if mn.startswith("ADD"):
                    res = add8(cur, val)
                    if mn.endswith("A"):
                        a = res
                    else:
                        b = res
                elif mn.startswith("ADC"):
                    res = adc8(cur, val)
                    if mn.endswith("A"):
                        a = res
                    else:
                        b = res
                elif mn.startswith("SUB"):
                    res = sub8(cur, val)
                    if mn.endswith("A"):
                        a = res
                    else:
                        b = res
                elif mn.startswith("SBC"):
                    res = sbc8(cur, val)
                    if mn.endswith("A"):
                        a = res
                    else:
                        b = res
                elif mn.startswith("CMP"):
                    sub8(cur, val)
                elif mn.startswith("BIT"):
                    logic_nz(cur & val)
                elif mn.startswith("AND"):
                    res = cur & val
                    logic_nz(res)
                    if mn.endswith("A"):
                        a = res
                    else:
                        b = res
                elif mn.startswith("EOR"):
                    res = cur ^ val
                    logic_nz(res)
                    if mn.endswith("A"):
                        a = res
                    else:
                        b = res
                else:
                    res = cur | val
                    logic_nz(res)
                    if mn.endswith("A"):
                        a = res
                    else:
                        b = res
            elif mn in ("ADDD", "SUBD"):
                if mn == "ADDD":
                    set_d(add16(get_d(), val))
                else:
                    set_d(sub16(get_d(), val))
            elif mn in ("CMPX", "CMPY", "CMPU", "CMPS", "CMPD"):
                left = {"CMPX": x, "CMPY": y, "CMPU": u,
                        "CMPS": s, "CMPD": get_d()}[mn]
                sub16(left, val)
            elif mn in ("NEG", "COM", "LSR", "ROR", "ASR", "ASL",
                        "ROL", "DEC", "INC", "TST", "CLR"):
                cur = self._read(addr)
                if mn == "NEG":
                    res = (-cur) & 0xFF
                    set_c(res != 0)
                    set_v(cur == 0x80)
                    nz(res)
                elif mn == "COM":
                    res = cur ^ 0xFF
                    set_c(True)
                    set_v(False)
                    nz(res)
                elif mn == "LSR":
                    set_c(bool(cur & 1))
                    set_v(False)
                    res = cur >> 1
                    nz(res)
                elif mn == "ROR":
                    cy = 1 if cc & _C else 0
                    set_c(bool(cur & 1))
                    res = (cur >> 1) | (cy << 7)
                    nz(res)
                elif mn == "ASR":
                    set_c(bool(cur & 1))
                    res = (cur >> 1) | (cur & 0x80)
                    nz(res)
                elif mn == "ASL":
                    res = (cur << 1) & 0xFF
                    set_c(bool(cur & 0x80))
                    set_v((res & 0x80) != (cur & 0x80))
                    nz(res)
                elif mn == "ROL":
                    cy = 1 if cc & _C else 0
                    set_c(bool(cur & 0x80))
                    res = ((cur << 1) | cy) & 0xFF
                    set_v((res & 0x80) != (cur & 0x80))
                    nz(res)
                elif mn == "DEC":
                    res = (cur - 1) & 0xFF
                    set_v(cur == 0x80)
                    nz(res)
                elif mn == "INC":
                    res = (cur + 1) & 0xFF
                    set_v(cur == 0x7F)
                    nz(res)
                elif mn == "TST":
                    set_v(False)
                    nz(cur)
                    res = cur
                else:
                    res = 0
                    set_c(False)
                    set_v(False)
                    nz(0)
                self._write(addr, res)
            elif mn == "JMP":
                pc = addr
            elif mn == "JSR":
                push(pc)
                pc = addr
            elif mn in ("LEAX", "LEAY", "LEAS", "LEAU"):
                if mn == "LEAX":
                    x = addr
                    if x == 0:
                        cc |= _Z
                    else:
                        cc &= ~_Z
                elif mn == "LEAY":
                    y = addr
                    if y == 0:
                        cc |= _Z
                    else:
                        cc &= ~_Z
                elif mn == "LEAS":
                    s = addr
                else:
                    u = addr
            else:
                raise AsmError("unsupported 6809 instruction %s" % mn)
            continue
        raise AsmError("6809 emulator step limit")


_M6809_BR8_MAP: dict[tuple[int, int], int] = {
    (0, op): op for op in _M6809_BR8.values()}
_M6809_BR16_MAP: dict[tuple[int, int], int] = {}
for _name, (_pre, _opc) in _M6809_BR16.items():
    _M6809_BR16_MAP[(_pre, _opc)] = _opc
