# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""mos6502 backend for the SOPHIE inline assembler."""
from __future__ import annotations

from typing import Any

from .common import AsmError, Assembler, _combine_index, _int_value, _word

# ---------------------------------------------------------------------------
# 6502
# ---------------------------------------------------------------------------

_6502_IMP = {
    "BRK": 0x00, "CLC": 0x18, "CLD": 0xD8, "CLI": 0x58, "CLV": 0xB8,
    "ASL": 0x0A, "LSR": 0x4A, "ROL": 0x2A, "ROR": 0x6A,
    "DEX": 0xCA, "DEY": 0x88, "INX": 0xE8, "INY": 0xC8, "NOP": 0xEA,
    "PHA": 0x48, "PHP": 0x08, "PLA": 0x68, "PLP": 0x28, "RTI": 0x40,
    "RTS": 0x60, "SEC": 0x38, "SED": 0xF8, "SEI": 0x78, "TAX": 0xAA,
    "TAY": 0xA8, "TSX": 0xBA, "TXA": 0x8A, "TXS": 0x9A, "TYA": 0x98,
    "KIL": 0x02,
}
_6502_IMM = {
    "ADC": 0x69, "AND": 0x29, "CMP": 0xC9, "CPX": 0xE0, "CPY": 0xC0,
    "EOR": 0x49, "LDA": 0xA9, "LDX": 0xA2, "LDY": 0xA0, "ORA": 0x09,
    "SBC": 0xE9, "ANC": 0x0B, "ALR": 0x4B, "ARR": 0x6B, "AXS": 0xCB,
}
_6502_ABS = {
    "ADC": 0x6D, "AND": 0x2D, "CMP": 0xCD, "CPX": 0xEC, "CPY": 0xCC,
    "DEC": 0xCE, "EOR": 0x4D, "INC": 0xEE, "JMP": 0x4C, "JSR": 0x20,
    "ASL": 0x0E, "BIT": 0x2C, "LSR": 0x4E, "ROL": 0x2E, "ROR": 0x6E,
    "LDA": 0xAD, "LDX": 0xAE, "LDY": 0xAC, "ORA": 0x0D, "SBC": 0xED,
    "STA": 0x8D, "STX": 0x8E, "STY": 0x8C,
    "LAX": 0xAF, "SAX": 0x8F,
}
_6502_ABSX = {
    "ADC": 0x7D, "AND": 0x3D, "CMP": 0xDD, "DEC": 0xDE, "EOR": 0x5D,
    "ASL": 0x1E, "BIT": 0x3C, "INC": 0xFE, "LDA": 0xBD, "LDY": 0xBC,
    "LSR": 0x5E, "ORA": 0x1D, "ROL": 0x3E, "ROR": 0x7E, "SBC": 0xFD,
    "STA": 0x9D, "SHY": 0x9C,
}
_6502_ABSY = {
    "ADC": 0x79, "AND": 0x39, "CMP": 0xD9, "EOR": 0x59, "LDA": 0xB9,
    "LDX": 0xBE, "ORA": 0x19, "SBC": 0xF9, "STA": 0x99,
    "LAX": 0xBF, "AHX": 0x9F, "SHX": 0x9E, "TAS": 0x9B, "LAS": 0xBB,
}
_6502_INDX = {
    "ADC": 0x61, "AND": 0x21, "CMP": 0xC1, "EOR": 0x41, "LDA": 0xA1,
    "ORA": 0x01, "SBC": 0xE1, "STA": 0x81,
    "LAX": 0xA3, "SAX": 0x83,
}
_6502_INDY = {
    "ADC": 0x71, "AND": 0x31, "CMP": 0xD1, "EOR": 0x51, "LDA": 0xB1,
    "ORA": 0x11, "SBC": 0xF1, "STA": 0x91,
    "LAX": 0xB3,
}
_6502_REL = {
    "BCC": 0x90, "BCS": 0xB0, "BEQ": 0xF0, "BMI": 0x30, "BNE": 0xD0,
    "BPL": 0x10, "BVC": 0x50, "BVS": 0x70,
}
_6502_ZP = {
    "ADC": 0x65, "AND": 0x25, "ASL": 0x06, "BIT": 0x24, "CMP": 0xC5,
    "CPX": 0xE4, "CPY": 0xC4, "DEC": 0xC6, "EOR": 0x45, "INC": 0xE6,
    "LDA": 0xA5, "LDX": 0xA6, "LDY": 0xA4, "LSR": 0x46, "ORA": 0x05,
    "ROL": 0x26, "ROR": 0x66, "SBC": 0xE5, "STA": 0x85, "STX": 0x86,
    "STY": 0x84, "LAX": 0xA7, "SAX": 0x87,
}
_6502_ZPX = {
    "ADC": 0x75, "AND": 0x35, "ASL": 0x16, "CMP": 0xD5, "DEC": 0xD6,
    "EOR": 0x55, "INC": 0xF6, "LDA": 0xB5, "LDY": 0xB4, "LSR": 0x56,
    "ORA": 0x15, "ROL": 0x36, "ROR": 0x76, "SBC": 0xF5, "STA": 0x95,
    "STY": 0x94,
}
_6502_ZPY = {"LDX": 0xB6, "STX": 0x96,
             "LAX": 0xB7, "SAX": 0x97}

# Common unofficial read-modify-write opcodes.  They share the official
# addressing tables so assembler and disassembler stay in step.
_6502_UNOFFICIAL = {
    0xC7: ("DCP", "zp"), 0xD7: ("DCP", "zpx"), 0xCF: ("DCP", "abs"),
    0xDF: ("DCP", "absx"), 0xDB: ("DCP", "absy"),
    0xC3: ("DCP", "indx"), 0xD3: ("DCP", "indy"),
    0xE7: ("ISC", "zp"), 0xF7: ("ISC", "zpx"), 0xEF: ("ISC", "abs"),
    0xFF: ("ISC", "absx"), 0xFB: ("ISC", "absy"),
    0xE3: ("ISC", "indx"), 0xF3: ("ISC", "indy"),
    0x07: ("SLO", "zp"), 0x17: ("SLO", "zpx"), 0x0F: ("SLO", "abs"),
    0x1F: ("SLO", "absx"), 0x1B: ("SLO", "absy"),
    0x03: ("SLO", "indx"), 0x13: ("SLO", "indy"),
    0x27: ("RLA", "zp"), 0x37: ("RLA", "zpx"), 0x2F: ("RLA", "abs"),
    0x3F: ("RLA", "absx"), 0x3B: ("RLA", "absy"),
    0x23: ("RLA", "indx"), 0x33: ("RLA", "indy"),
    0x47: ("SRE", "zp"), 0x57: ("SRE", "zpx"), 0x4F: ("SRE", "abs"),
    0x5F: ("SRE", "absx"), 0x5B: ("SRE", "absy"),
    0x43: ("SRE", "indx"), 0x53: ("SRE", "indy"),
    0x67: ("RRA", "zp"), 0x77: ("RRA", "zpx"), 0x6F: ("RRA", "abs"),
    0x7F: ("RRA", "absx"), 0x7B: ("RRA", "absy"),
    0x63: ("RRA", "indx"), 0x73: ("RRA", "indy"),
}
_6502_MODE_TABLE = {"zp": _6502_ZP, "zpx": _6502_ZPX,
                    "zpy": _6502_ZPY, "abs": _6502_ABS,
                    "absx": _6502_ABSX, "absy": _6502_ABSY,
                    "indx": _6502_INDX, "indy": _6502_INDY}
for _unoff_op, (_unoff_mn, _unoff_mode) in _6502_UNOFFICIAL.items():
    _6502_MODE_TABLE[_unoff_mode][_unoff_mn] = _unoff_op

_6502_DECODE: dict[int, tuple[str, str]] = {}
for _mn, _op in _6502_IMP.items():
    _6502_DECODE[_op] = (_mn, "imp")
for _mn, _op in _6502_IMM.items():
    _6502_DECODE[_op] = (_mn, "imm")
for _mn, _op in _6502_ABS.items():
    _6502_DECODE[_op] = (_mn, "abs")
for _mn, _op in _6502_ABSX.items():
    _6502_DECODE[_op] = (_mn, "absx")
for _mn, _op in _6502_ABSY.items():
    _6502_DECODE[_op] = (_mn, "absy")
for _mn, _op in _6502_INDX.items():
    _6502_DECODE[_op] = (_mn, "indx")
for _mn, _op in _6502_INDY.items():
    _6502_DECODE[_op] = (_mn, "indy")
for _mn, _op in _6502_ZP.items():
    _6502_DECODE[_op] = (_mn, "zp")
for _mn, _op in _6502_ZPX.items():
    _6502_DECODE[_op] = (_mn, "zpx")
for _mn, _op in _6502_ZPY.items():
    _6502_DECODE[_op] = (_mn, "zpy")
for _mn, _op in _6502_REL.items():
    _6502_DECODE[_op] = (_mn, "rel")
for _op, (_mn, _mode) in _6502_UNOFFICIAL.items():
    _6502_DECODE[_op] = (_mn, _mode)
_6502_DECODE.update({
    0x6C: ("JMP", "ind16"),
    0xEB: ("SBC", "imm"),
})


def _is_zp(op: str) -> bool:
    try:
        v = _int_value(op, {})
    except AsmError:
        return False
    return 0 <= v <= 0xFF


class Asm6502(Assembler):
    def _form(self, mnemonic: str, ops: list[str]) -> str:
        if mnemonic in ("ASL", "LSR", "ROL", "ROR") and ops and \
                ops[0].upper() == "A":
            ops = []
        if mnemonic in _6502_IMP and not ops:
            return "imp"
        if mnemonic in _6502_REL and len(ops) == 1:
            return "rel"
        if mnemonic in _6502_IMM and len(ops) == 1 and ops[0].startswith("#"):
            return "imm"
        if len(ops) == 1:
            op = ops[0]
            if mnemonic == "JMP" and op.startswith("(") and op.endswith(")"):
                return "ind"
            up = op.upper()
            if op.startswith("(") and up.endswith(",X)"):
                return "indx"
            if op.startswith("(") and up.endswith("),Y"):
                return "indy"
            if op.upper().endswith(",X"):
                base = op.rsplit(",", 1)[0]
                return "zpx" if _is_zp(base) else "absx"
            if op.upper().endswith(",Y"):
                base = op.rsplit(",", 1)[0]
                return "zpy" if _is_zp(base) else "absy"
            return "zp" if _is_zp(op) else "abs"
        raise AsmError("bad operands for %s" % mnemonic)

    def _size(self, mnemonic: str, ops: list[str]) -> int:
        form = self._form(mnemonic, ops)
        if form in ("imp", "rel"):
            return 1 if form == "imp" else 2
        if form in ("imm", "indx", "indy", "zp", "zpx", "zpy"):
            return 2
        return 3

    def _normalize(self, mn: str, ops: list[str], state: Any) -> list[str]:
        return _combine_index(ops)

    def _encode(self, mnemonic: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        form = self._form(mnemonic, ops)
        if form == "imp":
            return bytes([_6502_IMP[mnemonic]])
        if form == "rel":
            target = _int_value(ops[0], labels)
            off = target - (pc + 2)
            if not -128 <= off <= 127:
                raise AsmError("branch out of range")
            return bytes([_6502_REL[mnemonic], off & 0xFF])
        if form == "imm":
            return bytes([_6502_IMM[mnemonic],
                          _int_value(ops[0], labels) & 0xFF])
        if form == "ind":
            return bytes([0x6C]) + _word(_int_value(ops[0][1:-1], labels))
        if form == "indx":
            inner = ops[0][1:-1].rsplit(",", 1)[0]
            return bytes([_6502_INDX[mnemonic],
                          _int_value(inner, labels) & 0xFF])
        if form == "indy":
            inner = ops[0][1:].split(")", 1)[0]
            return bytes([_6502_INDY[mnemonic],
                          _int_value(inner, labels) & 0xFF])
        table = {"abs": _6502_ABS, "absx": _6502_ABSX, "absy": _6502_ABSY,
                 "zp": _6502_ZP, "zpx": _6502_ZPX,
                 "zpy": _6502_ZPY}[form]
        if mnemonic not in table:
            raise AsmError("%s does not support %s" % (mnemonic, form))
        op = ops[0]
        if form in ("absx", "absy", "zpx", "zpy"):
            op = op.rsplit(",", 1)[0]
        value = _int_value(op, labels)
        if form in ("zp", "zpx", "zpy"):
            if not 0 <= value <= 0xFF:
                raise AsmError("zero-page address out of range")
            return bytes([table[mnemonic], value])
        return bytes([table[mnemonic]]) + _word(value)




def _be16(v: int) -> bytes:
    return bytes([(v >> 8) & 0xFF, v & 0xFF])


class Emu6502:
    def __init__(self, mem: bytearray) -> None:
        self.mem = mem
        self.decode = _6502_DECODE
        self.cmos = False

    def run(self, start: int, max_steps: int = 500000) -> int:
        a = x = y = 0
        sp = 0xFD
        pc = start & 0xFFFF
        n = v = c = z = d = i = 0
        self.mem[0x1FE] = 0xFE
        self.mem[0x1FF] = 0xFF

        def fetch() -> int:
            nonlocal pc
            value = self.mem[pc]
            pc = (pc + 1) & 0xFFFF
            return value

        def fetch16() -> int:
            lo = fetch()
            return lo | (fetch() << 8)

        def read16_zp(ptr: int) -> int:
            return self.mem[ptr & 0xFF] | (self.mem[(ptr + 1) & 0xFF] << 8)

        def read16_ind(ptr: int) -> int:
            hi = self.mem[(ptr & 0xFF00) | ((ptr + 1) & 0xFF)]
            return self.mem[ptr] | (hi << 8)

        def read16_abs(ptr: int) -> int:
            return self.mem[ptr & 0xFFFF] | \
                (self.mem[(ptr + 1) & 0xFFFF] << 8)

        def address(mode: str) -> int:
            if mode == "zp":
                return fetch()
            if mode == "zpx":
                return (fetch() + x) & 0xFF
            if mode == "zpy":
                return (fetch() + y) & 0xFF
            if mode == "abs":
                return fetch16()
            if mode == "absx":
                return (fetch16() + x) & 0xFFFF
            if mode == "absy":
                return (fetch16() + y) & 0xFFFF
            if mode == "indx":
                return read16_zp((fetch() + x) & 0xFF)
            if mode == "indy":
                return (read16_zp(fetch()) + y) & 0xFFFF
            if mode == "ind":
                return read16_zp(fetch())
            if mode == "ind16":
                return read16_ind(fetch16())
            if mode == "ind16x":
                return read16_ind((fetch16() + x) & 0xFFFF)
            raise AsmError("bad 6502 addressing mode %s" % mode)

        def push(value: int) -> None:
            nonlocal sp
            self.mem[0x100 + sp] = value & 0xFF
            sp = (sp - 1) & 0xFF

        def pull() -> int:
            nonlocal sp
            sp = (sp + 1) & 0xFF
            return self.mem[0x100 + sp]

        def set_nz(value: int) -> None:
            nonlocal n, z
            n = (value >> 7) & 1
            z = int((value & 0xFF) == 0)

        def status_byte(brk: int) -> int:
            return ((n << 7) | (v << 6) | 0x20 | (brk << 4) |
                    (d << 3) | (i << 2) | (z << 1) | c)

        def do_adc(value: int) -> None:
            nonlocal a, c, v, n, z
            if d:
                binary = a + value + c
                n = (binary >> 7) & 1
                z = int((binary & 0xFF) == 0)
                v = int((~(a ^ value) & (a ^ binary) & 0x80) != 0)
                lo = (a & 0x0F) + (value & 0x0F) + c
                hi = (a >> 4) + (value >> 4)
                if lo > 9:
                    lo += 6
                    hi += 1
                if hi > 9:
                    hi += 6
                c = int(hi > 15)
                a = ((hi << 4) | (lo & 0x0F)) & 0xFF
            else:
                total = a + value + c
                c = int(total > 0xFF)
                v = int((~(a ^ value) & (a ^ total) & 0x80) != 0)
                a = total & 0xFF
                set_nz(a)

        def do_sbc(value: int) -> None:
            nonlocal a, c, v, n, z
            borrow = 1 - c
            binary = a - value - borrow
            v = int(((a ^ value) & (a ^ binary) & 0x80) != 0)
            if d:
                lo = (a & 0x0F) - (value & 0x0F) - borrow
                hi = (a >> 4) - (value >> 4)
                if lo & 0x10:
                    lo -= 6
                    hi -= 1
                if hi & 0x10:
                    hi -= 6
                c = int(binary >= 0)
                n = (binary >> 7) & 1
                z = int((binary & 0xFF) == 0)
                a = ((hi << 4) | (lo & 0x0F)) & 0xFF
            else:
                c = int(a >= value + borrow)
                a = binary & 0xFF
                set_nz(a)

        def compare(reg: int, value: int) -> None:
            nonlocal c, n, z
            result = (reg - value) & 0x1FF
            c = int(reg >= value)
            n = (result >> 7) & 1
            z = int((result & 0xFF) == 0)

        def shift(mn: str, value: int) -> int:
            nonlocal c, n, z
            if mn == "ASL":
                c = value >> 7
                value = (value << 1) & 0xFF
            elif mn == "LSR":
                c = value & 1
                value >>= 1
            elif mn == "ROL":
                old = c
                c = value >> 7
                value = ((value << 1) | old) & 0xFF
            else:
                old = c
                c = value & 1
                value = (value >> 1) | (old << 7)
            set_nz(value)
            return value

        for _ in range(max_steps):
            if pc == 0xFFFF:
                return a
            if self.mem[0xFF01]:
                self.mem[0xFF01] = 0
                push(pc >> 8)
                push(pc & 0xFF)
                push(status_byte(0))
                i = 1
                if self.cmos:
                    d = 0
                vector = read16_abs(0xFFFA)
                if vector == 0:
                    return a
                pc = vector
                continue
            if self.mem[0xFF00] and not i:
                self.mem[0xFF00] = 0
                push(pc >> 8)
                push(pc & 0xFF)
                push(status_byte(0))
                i = 1
                if self.cmos:
                    d = 0
                vector = read16_abs(0xFFFE)
                if vector == 0:
                    return a
                pc = vector
                continue
            op = self.mem[pc]
            pc = (pc + 1) & 0xFFFF
            info = self.decode.get(op)
            if info is None:
                raise AsmError("unsupported 6502 opcode $%02X" % op)
            mn, mode = info
            if mn == "BRK":
                pc = (pc + 1) & 0xFFFF
                push(pc >> 8)
                push(pc & 0xFF)
                push(status_byte(1))
                i = 1
                if self.cmos:
                    d = 0
                vector = read16_abs(0xFFFE)
                if vector == 0:
                    return a
                pc = vector
                continue
            if mn.startswith(("RMB", "SMB")):
                addr = fetch()
                bit = 1 << int(mn[3])
                if mn.startswith("RMB"):
                    self.mem[addr] &= ~bit & 0xFF
                else:
                    self.mem[addr] |= bit
                continue
            if mn.startswith(("BBR", "BBS")):
                addr = fetch()
                off = fetch()
                if off & 0x80:
                    off -= 0x100
                bit = 1 << int(mn[3])
                setbit = bool(self.mem[addr] & bit)
                if ((mn.startswith("BBR") and not setbit) or
                        (mn.startswith("BBS") and setbit)):
                    pc = (pc + off) & 0xFFFF
                continue
            if mode == "rel":
                off = fetch()
                if off & 0x80:
                    off -= 0x100
                taken = {
                    "BCC": not c, "BCS": c, "BEQ": z, "BNE": not z,
                    "BMI": n, "BPL": not n, "BVC": not v, "BVS": v,
                    "BRA": True,
                }[mn]
                if taken:
                    pc = (pc + off) & 0xFFFF
                continue
            if mn == "JMP":
                if mode == "abs":
                    pc = fetch16()
                elif mode == "ind16":
                    pc = read16_ind(fetch16())
                else:
                    pc = read16_ind((fetch16() + x) & 0xFFFF)
                continue
            if mn == "JSR":
                target = fetch16()
                ret = (pc - 1) & 0xFFFF
                push(ret >> 8)
                push(ret & 0xFF)
                pc = target
                continue
            if mn == "RTS":
                lo = pull()
                hi = pull()
                pc = ((lo | (hi << 8)) + 1) & 0xFFFF
                continue
            if mn == "RTI":
                flags = pull()
                n = (flags >> 7) & 1
                v = (flags >> 6) & 1
                d = (flags >> 3) & 1
                i = (flags >> 2) & 1
                z = (flags >> 1) & 1
                c = flags & 1
                lo = pull()
                hi = pull()
                pc = lo | (hi << 8)
                continue
            if mode == "imp" and mn in ("ASL", "LSR", "ROL", "ROR"):
                a = shift(mn, a)
                continue
            if mode == "imp":
                if mn == "CLC":
                    c = 0
                elif mn == "SEC":
                    c = 1
                elif mn == "CLI":
                    i = 0
                elif mn == "SEI":
                    i = 1
                elif mn == "CLD":
                    d = 0
                elif mn == "SED":
                    d = 1
                elif mn == "CLV":
                    v = 0
                elif mn == "TAX":
                    x = a
                    set_nz(x)
                elif mn == "TAY":
                    y = a
                    set_nz(y)
                elif mn == "TXA":
                    a = x
                    set_nz(a)
                elif mn == "TYA":
                    a = y
                    set_nz(a)
                elif mn == "TSX":
                    x = sp
                    set_nz(x)
                elif mn == "TXS":
                    sp = x
                elif mn == "INX":
                    x = (x + 1) & 0xFF
                    set_nz(x)
                elif mn == "INY":
                    y = (y + 1) & 0xFF
                    set_nz(y)
                elif mn == "DEX":
                    x = (x - 1) & 0xFF
                    set_nz(x)
                elif mn == "DEY":
                    y = (y - 1) & 0xFF
                    set_nz(y)
                elif mn == "PHA":
                    push(a)
                elif mn == "PLA":
                    a = pull()
                    set_nz(a)
                elif mn == "PHP":
                    flags = ((n << 7) | (v << 6) | 0x30 | (d << 3) |
                             (i << 2) | (z << 1) | c)
                    push(flags)
                elif mn == "PLP":
                    flags = pull()
                    n = (flags >> 7) & 1
                    v = (flags >> 6) & 1
                    d = (flags >> 3) & 1
                    i = (flags >> 2) & 1
                    z = (flags >> 1) & 1
                    c = flags & 1
                elif mn == "PHX":
                    push(x)
                elif mn == "PLX":
                    x = pull()
                    set_nz(x)
                elif mn == "PHY":
                    push(y)
                elif mn == "PLY":
                    y = pull()
                    set_nz(y)
                elif mn == "WAI":
                    if self.mem[0xFF01] or self.mem[0xFF00]:
                        continue
                    return a
                elif mn in ("KIL", "STP"):
                    return a
                elif mn == "NOP":
                    pass
                else:
                    raise AsmError("unsupported 6502 instruction %s" % mn)
                continue
            if mode == "acc":
                value = a
            elif mode == "imm":
                value = fetch()
            else:
                addr = address(mode)
                value = 0 if mn in ("STA", "STX", "STY", "STZ") \
                    else self.mem[addr]
            if mn == "LDA":
                a = value
                set_nz(a)
            elif mn == "LDX":
                x = value
                set_nz(x)
            elif mn == "LDY":
                y = value
                set_nz(y)
            elif mn == "STA":
                self.mem[addr] = a
            elif mn == "STX":
                self.mem[addr] = x
            elif mn == "STY":
                self.mem[addr] = y
            elif mn == "STZ":
                self.mem[addr] = 0
            elif mn == "ADC":
                do_adc(value)
            elif mn == "SBC":
                do_sbc(value)
            elif mn == "AND":
                a &= value
                set_nz(a)
            elif mn == "ORA":
                a |= value
                set_nz(a)
            elif mn == "EOR":
                a ^= value
                set_nz(a)
            elif mn == "CMP":
                compare(a, value)
            elif mn == "CPX":
                compare(x, value)
            elif mn == "CPY":
                compare(y, value)
            elif mn in ("INC", "DEC"):
                if mode == "acc":
                    a = (a + (1 if mn == "INC" else -1)) & 0xFF
                    set_nz(a)
                else:
                    result = (value + (1 if mn == "INC" else -1)) & 0xFF
                    self.mem[addr] = result
                    set_nz(result)
            elif mn in ("ASL", "LSR", "ROL", "ROR"):
                result = shift(mn, value)
                if mode == "acc":
                    a = result
                else:
                    self.mem[addr] = result
            elif mn == "BIT":
                if mode == "imm":
                    z = int((a & value) == 0)
                else:
                    z = int((a & value) == 0)
                    n = (value >> 7) & 1
                    v = (value >> 6) & 1
            elif mn in ("TSB", "TRB"):
                z = int((a & value) == 0)
                self.mem[addr] = ((value | a) if mn == "TSB"
                                  else (value & (~a & 0xFF)))
            elif mn == "LAX":
                a = x = value
                set_nz(a)
            elif mn == "SAX":
                self.mem[addr] = a & x
            elif mn == "AHX":
                self.mem[addr] = a & x & (((addr >> 8) + 1) & 0xFF)
            elif mn == "SHX":
                self.mem[addr] = x & (((addr >> 8) + 1) & 0xFF)
            elif mn == "SHY":
                self.mem[addr] = y & (((addr >> 8) + 1) & 0xFF)
            elif mn == "TAS":
                sp = a & x
                self.mem[addr] = sp & (((addr >> 8) + 1) & 0xFF)
            elif mn == "LAS":
                value = value & sp
                a = x = sp = value
                set_nz(a)
            elif mn == "DCP":
                value = (value - 1) & 0xFF
                self.mem[addr] = value
                compare(a, value)
            elif mn == "ISC":
                value = (value + 1) & 0xFF
                self.mem[addr] = value
                do_sbc(value)
            elif mn == "SLO":
                value = shift("ASL", value)
                self.mem[addr] = value
                a |= value
                set_nz(a)
            elif mn == "RLA":
                value = shift("ROL", value)
                self.mem[addr] = value
                a &= value
                set_nz(a)
            elif mn == "SRE":
                value = shift("LSR", value)
                self.mem[addr] = value
                a ^= value
                set_nz(a)
            elif mn == "RRA":
                value = shift("ROR", value)
                self.mem[addr] = value
                do_adc(value)
            elif mn == "ANC":
                a &= value
                set_nz(a)
                c = n
            elif mn == "ALR":
                a &= value
                c = a & 1
                a >>= 1
                set_nz(a)
            elif mn == "ARR":
                a &= value
                a = (a >> 1) | (c << 7)
                set_nz(a)
                c = (a >> 6) & 1
                v = ((a >> 6) ^ (a >> 5)) & 1
            elif mn == "AXS":
                result = (a & x) - value
                c = int((a & x) >= value)
                x = result & 0xFF
                set_nz(x)
            else:
                raise AsmError("unsupported 6502 instruction %s" % mn)
        raise AsmError("6502 emulator step limit")
