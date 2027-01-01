# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""m6800 backend for the SOPHIE inline assembler."""
from __future__ import annotations

from typing import Any

from .common import (
    AsmError,
    Assembler,
    _be16,
    _combine_index,
    _int_value,
    _m6800_mode,
    _read_mem,
)

# ---------------------------------------------------------------------------
# 6800
# ---------------------------------------------------------------------------

_M6800_FORMS = {
    "LDAA": {"imm": 0x86, "dir": 0x96, "ext": 0xB6, "idx": 0xA6},
    "LDAB": {"imm": 0xC6, "dir": 0xD6, "ext": 0xF6, "idx": 0xE6},
    "STAA": {"dir": 0x97, "ext": 0xB7, "idx": 0xA7},
    "STAB": {"dir": 0xD7, "ext": 0xF7, "idx": 0xE7},
    "LDX": {"imm": 0xCE, "dir": 0xDE, "ext": 0xFE, "idx": 0xEE},
    "STX": {"dir": 0xDF, "ext": 0xFF, "idx": 0xEF},
    "ADDA": {"imm": 0x8B, "dir": 0x9B, "ext": 0xBB, "idx": 0xAB},
    "ADDB": {"imm": 0xCB, "dir": 0xDB, "ext": 0xFB, "idx": 0xEB},
    "SUBA": {"imm": 0x80, "dir": 0x90, "ext": 0xB0, "idx": 0xA0},
    "SUBB": {"imm": 0xC0, "dir": 0xD0, "ext": 0xF0, "idx": 0xE0},
    "CMPA": {"imm": 0x81, "dir": 0x91, "ext": 0xB1, "idx": 0xA1},
    "CMPB": {"imm": 0xC1, "dir": 0xD1, "ext": 0xF1, "idx": 0xE1},
    "ANDA": {"imm": 0x84, "dir": 0x94, "ext": 0xB4, "idx": 0xA4},
    "ANDB": {"imm": 0xC4, "dir": 0xD4, "ext": 0xF4, "idx": 0xE4},
    "ORAA": {"imm": 0x8A, "dir": 0x9A, "ext": 0xBA, "idx": 0xAA},
    "ORAB": {"imm": 0xCA, "dir": 0xDA, "ext": 0xFA, "idx": 0xEA},
    "EORA": {"imm": 0x88, "dir": 0x98, "ext": 0xB8, "idx": 0xA8},
    "EORB": {"imm": 0xC8, "dir": 0xD8, "ext": 0xF8, "idx": 0xE8},
    "JMP": {"ext": 0x7E, "idx": 0x6E},
    "JSR": {"ext": 0xBD, "idx": 0xAD},
}
_M6800_IMPLIED = {
    "NOP": 0x01, "CLRA": 0x4F, "CLRB": 0x5F, "INCA": 0x4C,
    "INCB": 0x5C, "DECA": 0x4A, "DECB": 0x5A, "INX": 0x08,
    "DEX": 0x09, "TAB": 0x16, "TBA": 0x17, "ABA": 0x1B,
    "CBA": 0x11, "SBA": 0x10, "NEGA": 0x40, "NEGB": 0x50,
    "COMA": 0x43, "COMB": 0x53, "LSRA": 0x44, "LSRB": 0x54,
    "ASLA": 0x48, "ASLB": 0x58, "ROLA": 0x49, "ROLB": 0x59,
    "RORA": 0x46, "RORB": 0x56, "TSTA": 0x4D, "TSTB": 0x5D,
    "SEI": 0x0F, "CLI": 0x0E, "CLC": 0x0C, "SEC": 0x0D,
    "CLV": 0x0A, "SEV": 0x0B, "RTS": 0x39,
}
_M6800_BRANCH = {
    "BRA": 0x20, "BHI": 0x22, "BLS": 0x23, "BCC": 0x24, "BCS": 0x25,
    "BNE": 0x26, "BEQ": 0x27, "BVC": 0x28, "BVS": 0x29, "BPL": 0x2A,
    "BMI": 0x2B, "BGE": 0x2C, "BLT": 0x2D, "BGT": 0x2E, "BLE": 0x2F,
}
_M6800_DECODE = {op: (mn, mode) for mn, forms in _M6800_FORMS.items()
                 for mode, op in forms.items()}
_M6800_IMPLIED_BY_OP = {op: mn for mn, op in _M6800_IMPLIED.items()}


class Asm6800(Assembler):
    endian = "big"

    def _normalize(self, mn: str, ops: list[str], state: Any) -> list[str]:
        return _combine_index(ops)

    def _size(self, mn: str, ops: list[str]) -> int:
        if mn in _M6800_IMPLIED:
            return 1
        if mn in _M6800_BRANCH:
            return 2
        if mn not in _M6800_FORMS:
            raise AsmError("unknown 6800 instruction %s" % mn)
        mode = _m6800_mode(ops[0])
        if mode not in _M6800_FORMS[mn]:
            raise AsmError("%s does not support %s" % (mn, mode))
        if mn == "LDX" and mode == "imm":
            return 3
        return 3 if mode == "ext" else 2

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict) -> bytes:
        if mn in _M6800_IMPLIED:
            return bytes([_M6800_IMPLIED[mn]])
        if mn in _M6800_BRANCH:
            off = _int_value(ops[0], labels) - (pc + 2)
            if not -128 <= off <= 127:
                raise AsmError("6800 branch out of range")
            return bytes([_M6800_BRANCH[mn], off & 0xFF])
        mode = _m6800_mode(ops[0])
        opcode = _M6800_FORMS[mn][mode]
        raw = ops[0].strip()
        if mode == "imm":
            if mn == "LDX":
                return bytes([opcode]) + _be16(_int_value(raw, labels))
            return bytes([opcode, _int_value(raw, labels) & 0xFF])
        if mode == "idx":
            inner = raw.rsplit(",", 1)[0].strip()
            return bytes([opcode, _int_value(inner, labels) & 0xFF])
        v = _int_value(raw, labels)
        if mode == "dir":
            return bytes([opcode, v & 0xFF])
        return bytes([opcode]) + _be16(v)



class Emu6800:
    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def _read(self, addr: int, n: int = 1) -> int:
        return _read_mem(self.mem, addr, n, "big")

    def _write(self, addr: int, v: int) -> None:
        self.mem[addr & 0xFFFF] = v & 0xFF

    def run(self, start: int, max_steps: int = 200000) -> int:
        a = b = 0
        x = 0
        sp = 0xFFFF
        pc = start & 0xFFFF
        n = z = v = c = 0

        def imm() -> int:
            nonlocal pc
            val = self.mem[pc]
            pc = (pc + 1) & 0xFFFF
            return val

        def word() -> int:
            nonlocal pc
            val = self._read(pc, 2)
            pc = (pc + 2) & 0xFFFF
            return val

        def push(vv: int) -> None:
            nonlocal sp
            sp = (sp - 1) & 0xFFFF
            self.mem[sp] = (vv >> 8) & 0xFF
            sp = (sp - 1) & 0xFFFF
            self.mem[sp] = vv & 0xFF

        def pop() -> int:
            nonlocal sp
            lo = self.mem[sp]
            sp = (sp + 1) & 0xFFFF
            hi = self.mem[sp]
            sp = (sp + 1) & 0xFFFF
            return (hi << 8) | lo

        def operand(mode: str) -> tuple[int, int]:
            if mode == "imm":
                return imm(), 0
            if mode == "dir":
                addr = imm()
                return self._read(addr), addr
            if mode == "ext":
                addr = word()
                return self._read(addr), addr
            off = imm()
            addr = (x + off) & 0xFFFF
            return self._read(addr), addr

        for _ in range(max_steps):
            op = imm()
            if op in _M6800_IMPLIED_BY_OP:
                mn = _M6800_IMPLIED_BY_OP[op]
                if mn == "NOP":
                    pass
                elif mn == "RTS":
                    if sp == 0xFFFF:
                        return a
                    pc = pop()
                elif mn == "CLRA":
                    a = 0; n = 0; z = 1; v = c = 0
                elif mn == "CLRB":
                    b = 0; n = 0; z = 1; v = c = 0
                elif mn == "INCA":
                    a = (a + 1) & 0xFF; n = a >> 7; z = int(a == 0)
                elif mn == "INCB":
                    b = (b + 1) & 0xFF; n = b >> 7; z = int(b == 0)
                elif mn == "DECA":
                    a = (a - 1) & 0xFF; n = a >> 7; z = int(a == 0)
                elif mn == "DECB":
                    b = (b - 1) & 0xFF; n = b >> 7; z = int(b == 0)
                elif mn == "INX":
                    x = (x + 1) & 0xFFFF
                elif mn == "DEX":
                    x = (x - 1) & 0xFFFF
                elif mn == "TAB":
                    b = a; n = b >> 7; z = int(b == 0)
                elif mn == "TBA":
                    a = b; n = a >> 7; z = int(a == 0)
                elif mn == "ABA":
                    a = (a + b) & 0xFF; n = a >> 7; z = int(a == 0)
                elif mn == "CBA":
                    r = (a - b) & 0xFF
                    n = r >> 7; z = int(r == 0); c = int(a < b)
                    v = int(((a ^ b) & (a ^ r) & 0x80) != 0)
                elif mn == "SBA":
                    r = (a - b) & 0xFF
                    c = int(a < b)
                    v = int(((a ^ b) & (a ^ r) & 0x80) != 0)
                    a = r; n = r >> 7; z = int(r == 0)
                elif mn == "NEGA":
                    a = (-a) & 0xFF; n = a >> 7; z = int(a == 0)
                elif mn == "NEGB":
                    b = (-b) & 0xFF; n = b >> 7; z = int(b == 0)
                elif mn == "COMA":
                    a ^= 0xFF; n = a >> 7; z = int(a == 0)
                elif mn == "COMB":
                    b ^= 0xFF; n = b >> 7; z = int(b == 0)
                elif mn == "LSRA":
                    c = a & 1; a >>= 1
                elif mn == "LSRB":
                    c = b & 1; b >>= 1
                elif mn == "ASLA":
                    c = a >> 7; a = (a << 1) & 0xFF
                elif mn == "ASLB":
                    c = b >> 7; b = (b << 1) & 0xFF
                elif mn == "ROLA":
                    oldc = c; c = a >> 7; a = ((a << 1) | oldc) & 0xFF
                elif mn == "ROLB":
                    oldc = c; c = b >> 7; b = ((b << 1) | oldc) & 0xFF
                elif mn == "RORA":
                    oldc = c; c = a & 1; a = ((a >> 1) | (oldc << 7)) & 0xFF
                elif mn == "RORB":
                    oldc = c; c = b & 1; b = ((b >> 1) | (oldc << 7)) & 0xFF
                elif mn == "TSTA":
                    n = a >> 7; z = int(a == 0)
                elif mn == "TSTB":
                    n = b >> 7; z = int(b == 0)
                elif mn == "SEI":
                    pass
                elif mn == "CLI":
                    pass
                elif mn == "CLC":
                    c = 0
                elif mn == "SEC":
                    c = 1
                elif mn == "CLV":
                    v = 0
                elif mn == "SEV":
                    v = 1
                continue
            if op in _M6800_BRANCH.values():
                off = imm()
                off = off - 256 if off & 0x80 else off
                taken = {
                    0x20: True, 0x22: not c and not z, 0x23: c or z,
                    0x24: not c, 0x25: c, 0x26: not z, 0x27: z,
                    0x28: not v, 0x29: v, 0x2A: not n, 0x2B: n,
                    0x2C: n == v, 0x2D: n != v,
                    0x2E: not z and n == v, 0x2F: z or n != v,
                }[op]
                if taken:
                    pc = (pc + off) & 0xFFFF
                continue
            if op not in _M6800_DECODE:
                raise AsmError("unsupported 6800 opcode %02X" % op)
            mn, mode = _M6800_DECODE[op]
            if mn in ("LDX", "STX", "JMP", "JSR"):
                if mode == "imm":
                    val = word()
                    addr = 0
                elif mode == "dir":
                    addr = imm()
                    val = self._read(addr, 2)
                elif mode == "ext":
                    addr = word()
                    val = self._read(addr, 2)
                else:
                    addr = (x + imm()) & 0xFFFF
                    val = self._read(addr, 2)
            else:
                val, addr = operand(mode)
            if mn == "LDAA":
                a = val; n = a >> 7; z = int(a == 0)
            elif mn == "LDAB":
                b = val; n = b >> 7; z = int(b == 0)
            elif mn == "STAA":
                self._write(addr, a)
            elif mn == "STAB":
                self._write(addr, b)
            elif mn == "LDX":
                x = val
            elif mn == "STX":
                self.mem[addr] = (x >> 8) & 0xFF
                self.mem[(addr + 1) & 0xFFFF] = x & 0xFF
            elif mn in ("ADDA", "ADDB"):
                cur = a if mn == "ADDA" else b
                r = (cur + val) & 0xFF
                c = int(cur + val > 0xFF)
                v = int((~(cur ^ val) & (cur ^ r) & 0x80) != 0)
                n = r >> 7; z = int(r == 0)
                if mn == "ADDA":
                    a = r
                else:
                    b = r
            elif mn in ("SUBA", "SUBB"):
                cur = a if mn == "SUBA" else b
                r = (cur - val) & 0xFF
                c = int(cur < val)
                v = int(((cur ^ val) & (cur ^ r) & 0x80) != 0)
                n = r >> 7; z = int(r == 0)
                if mn == "SUBA":
                    a = r
                else:
                    b = r
            elif mn in ("CMPA", "CMPB"):
                cur = a if mn == "CMPA" else b
                r = (cur - val) & 0xFF
                n = r >> 7; z = int(r == 0); c = int(cur < val)
                v = int(((cur ^ val) & (cur ^ r) & 0x80) != 0)
            elif mn in ("ANDA", "ANDB"):
                r = (a if mn == "ANDA" else b) & val
                n = r >> 7; z = int(r == 0)
                if mn == "ANDA":
                    a = r
                else:
                    b = r
            elif mn in ("ORAA", "ORAB"):
                r = (a if mn == "ORAA" else b) | val
                n = r >> 7; z = int(r == 0)
                if mn == "ORAA":
                    a = r
                else:
                    b = r
            elif mn in ("EORA", "EORB"):
                r = (a if mn == "EORA" else b) ^ val
                n = r >> 7; z = int(r == 0)
                if mn == "EORA":
                    a = r
                else:
                    b = r
            elif mn == "JMP":
                pc = addr
            elif mn == "JSR":
                push(pc)
                pc = addr
            continue
        raise AsmError("6800 emulator step limit")
