# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""w65816 backend for the SOPHIE inline assembler.

The emulator models the 64 KB bank-0 view used by the rest of the
cabinet.  Long addresses and bank bytes are assembled and decoded, but
memory accesses wrap within 64 KB rather than spanning all 16 MB.
"""
from __future__ import annotations

from typing import Any

from .common import (
    AsmError,
    Assembler,
    _combine_index,
    _int_value,
    _read_mem,
    _word,
    _write_mem,
)

# ---------------------------------------------------------------------------
# 65816
# ---------------------------------------------------------------------------

_65816_IMPLIED = {
    "BRK": 0x00, "CLC": 0x18, "CLD": 0xD8, "CLI": 0x58, "CLV": 0xB8,
    "DEX": 0xCA, "DEY": 0x88, "INX": 0xE8, "INY": 0xC8, "NOP": 0xEA,
    "PHA": 0x48, "PHP": 0x08, "PLA": 0x68, "PLP": 0x28,
    "PHX": 0xDA, "PHY": 0x5A, "PLX": 0xFA, "PLY": 0x7A,
    "PHB": 0x8B, "PHD": 0x0B, "PHK": 0x4B, "PLB": 0xAB, "PLD": 0x2B,
    "RTI": 0x40, "RTL": 0x6B, "RTS": 0x60, "SEC": 0x38, "SED": 0xF8,
    "SEI": 0x78, "TAX": 0xAA, "TAY": 0xA8, "TSX": 0xBA, "TXA": 0x8A,
    "TXS": 0x9A, "TYA": 0x98, "XCE": 0xFB, "XBA": 0xEB,
    "TCD": 0x5B, "TCS": 0x1B, "TDC": 0x7B, "TSC": 0x3B,
    "TXY": 0x9B, "TYX": 0xBB, "STP": 0xDB, "WAI": 0xCB,
}
_65816_FORMS = {
    "LDA": {"imm": 0xA9, "zp": 0xA5, "zpx": 0xB5,
            "indx": 0xA1, "indy": 0xB1, "ind": 0xB2,
            "sr": 0xA3, "sry": 0xB3,
            "indlong": 0xA7, "indlongy": 0xB7,
            "abs": 0xAD, "absx": 0xBD, "absy": 0xB9,
            "long": 0xAF, "longx": 0xBF},
    "LDX": {"imm": 0xA2, "zp": 0xA6, "zpy": 0xB6, "abs": 0xAE,
            "absy": 0xBE},
    "LDY": {"imm": 0xA0, "zp": 0xA4, "zpx": 0xB4, "abs": 0xAC,
            "absx": 0xBC},
    "STA": {"zp": 0x85, "zpx": 0x95, "indx": 0x81, "indy": 0x91,
            "ind": 0x92, "sr": 0x83, "sry": 0x93,
            "indlong": 0x87, "indlongy": 0x97,
            "abs": 0x8D, "absx": 0x9D, "absy": 0x99,
            "long": 0x8F, "longx": 0x9F},
    "STX": {"zp": 0x86, "zpy": 0x96, "abs": 0x8E},
    "STY": {"zp": 0x84, "zpx": 0x94, "abs": 0x8C},
    "STZ": {"zp": 0x64, "zpx": 0x74, "abs": 0x9C, "absx": 0x9E},
    "ADC": {"imm": 0x69, "zp": 0x65, "zpx": 0x75, "indx": 0x61,
            "indy": 0x71, "ind": 0x72, "sr": 0x63, "sry": 0x73,
            "indlong": 0x67, "indlongy": 0x77,
            "abs": 0x6D, "absx": 0x7D, "absy": 0x79,
            "long": 0x6F, "longx": 0x7F},
    "SBC": {"imm": 0xE9, "zp": 0xE5, "zpx": 0xF5, "indx": 0xE1,
            "indy": 0xF1, "ind": 0xF2, "sr": 0xE3, "sry": 0xF3,
            "indlong": 0xE7, "indlongy": 0xF7,
            "abs": 0xED, "absx": 0xFD, "absy": 0xF9,
            "long": 0xEF, "longx": 0xFF},
    "AND": {"imm": 0x29, "zp": 0x25, "zpx": 0x35, "indx": 0x21,
            "indy": 0x31, "ind": 0x32, "sr": 0x23, "sry": 0x33,
            "indlong": 0x27, "indlongy": 0x37,
            "abs": 0x2D, "absx": 0x3D, "absy": 0x39,
            "long": 0x2F, "longx": 0x3F},
    "ORA": {"imm": 0x09, "zp": 0x05, "zpx": 0x15, "indx": 0x01,
            "indy": 0x11, "ind": 0x12, "sr": 0x03, "sry": 0x13,
            "indlong": 0x07, "indlongy": 0x17,
            "abs": 0x0D, "absx": 0x1D, "absy": 0x19,
            "long": 0x0F, "longx": 0x1F},
    "EOR": {"imm": 0x49, "zp": 0x45, "zpx": 0x55, "indx": 0x41,
            "indy": 0x51, "ind": 0x52, "sr": 0x43, "sry": 0x53,
            "indlong": 0x47, "indlongy": 0x57,
            "abs": 0x4D, "absx": 0x5D, "absy": 0x59,
            "long": 0x4F, "longx": 0x5F},
    "CMP": {"imm": 0xC9, "zp": 0xC5, "zpx": 0xD5, "indx": 0xC1,
            "indy": 0xD1, "ind": 0xD2, "sr": 0xC3, "sry": 0xD3,
            "indlong": 0xC7, "indlongy": 0xD7,
            "abs": 0xCD, "absx": 0xDD, "absy": 0xD9,
            "long": 0xCF, "longx": 0xDF},
    "CPX": {"imm": 0xE0, "zp": 0xE4, "abs": 0xEC},
    "CPY": {"imm": 0xC0, "zp": 0xC4, "abs": 0xCC},
    "INC": {"acc": 0x1A, "zp": 0xE6, "zpx": 0xF6,
            "abs": 0xEE, "absx": 0xFE},
    "DEC": {"acc": 0x3A, "zp": 0xC6, "zpx": 0xD6,
            "abs": 0xCE, "absx": 0xDE},
    "BIT": {"imm": 0x89, "zp": 0x24, "zpx": 0x34,
            "abs": 0x2C, "absx": 0x3C},
    "TSB": {"zp": 0x04, "abs": 0x0C},
    "TRB": {"zp": 0x14, "abs": 0x1C},
    "ASL": {"acc": 0x0A, "zp": 0x06, "zpx": 0x16,
            "abs": 0x0E, "absx": 0x1E},
    "LSR": {"acc": 0x4A, "zp": 0x46, "zpx": 0x56,
            "abs": 0x4E, "absx": 0x5E},
    "ROL": {"acc": 0x2A, "zp": 0x26, "zpx": 0x36,
            "abs": 0x2E, "absx": 0x3E},
    "ROR": {"acc": 0x6A, "zp": 0x66, "zpx": 0x76,
            "abs": 0x6E, "absx": 0x7E},
}
_65816_DECODE = {op: (mn, mode) for mn, forms in _65816_FORMS.items()
                 for mode, op in forms.items()}
_65816_IMPLIED_BY_OP = {op: mn for mn, op in _65816_IMPLIED.items()}
_65816_REL = {
    "BCC": 0x90, "BCS": 0xB0, "BEQ": 0xF0, "BMI": 0x30, "BNE": 0xD0,
    "BPL": 0x10, "BVC": 0x50, "BVS": 0x70, "BRA": 0x80,
}
_65816_XREGS = ("LDX", "LDY", "CPX", "CPY", "STX", "STY")


def _65816_zp(spec: str) -> bool:
    try:
        v = _int_value(spec, {})
    except AsmError:
        return False
    return 0 <= v <= 0xFF


def _65816_long(spec: str) -> bool:
    try:
        v = _int_value(spec, {})
    except AsmError:
        return False
    return v > 0xFFFF


def _65816_mode(ops: list[str]) -> str:
    if not ops:
        return "imp"
    op = ops[0].strip()
    up = op.upper()
    if op.startswith("#"):
        return "imm"
    if up == "A":
        return "acc"
    if up.startswith("(") and up.endswith(",S),Y"):
        return "sry"
    if up.endswith(",S"):
        return "sr"
    if up.startswith("(") and up.endswith(",X)"):
        return "indx"
    if up.startswith("(") and up.endswith("),Y"):
        return "indy"
    if up.startswith("[") and up.endswith("],Y"):
        return "indlongy"
    if up.startswith("[") and up.endswith("]"):
        return "indlong"
    if up.startswith("(") and up.endswith(")"):
        return "ind"
    if up.endswith(",X"):
        base = op.rsplit(",", 1)[0]
        if _65816_long(base):
            return "longx"
        return "zpx" if _65816_zp(base) else "absx"
    if up.endswith(",Y"):
        base = op.rsplit(",", 1)[0]
        return "zpy" if _65816_zp(base) else "absy"
    if _65816_long(op):
        return "long"
    return "zp" if _65816_zp(op) else "abs"


class Asm65816(Assembler):
    def _size16(self, mn: str, ops: list[str], a16: bool, x16: bool) -> int:
        if mn == "BRK":
            return 2
        if mn in _65816_IMPLIED:
            return 1
        if mn in ("REP", "SEP", "COP", "WDM"):
            return 2
        if mn in ("JMP", "JSR"):
            return 3
        if mn in ("JML", "JSL"):
            return 4
        if mn in _65816_REL:
            return 2
        if mn in ("BRL", "PER"):
            return 3
        if mn == "PEA":
            return 3
        if mn == "PEI":
            return 2
        if mn in ("MVN", "MVP"):
            return 3
        if mn in _65816_FORMS:
            mode = _65816_mode(ops)
            if mode == "acc":
                return 1
            if mode == "imm":
                wide = x16 if mn in _65816_XREGS else a16
                return 3 if wide else 2
            if mode in ("zp", "zpx", "zpy", "indx", "indy",
                        "indlong", "indlongy", "sr", "sry", "ind"):
                return 2
            if mode in ("long", "longx"):
                return 4
            return 3
        raise AsmError("unknown 65816 instruction %s" % mn)

    def _encode16(self, mn: str, ops: list[str], pc: int,
                  labels: dict, a16: bool, x16: bool) -> bytes:
        def val(x: str) -> int:
            return _int_value(x, labels)

        if mn == "BRK":
            return bytes([0x00, val(ops[0]) & 0xFF if ops else 0])
        if mn in _65816_IMPLIED:
            return bytes([_65816_IMPLIED[mn]])
        if mn in ("REP", "SEP"):
            return bytes([0xC2 if mn == "REP" else 0xE2, val(ops[0]) & 0xFF])
        if mn == "COP":
            return bytes([0x02, val(ops[0]) & 0xFF if ops else 0])
        if mn == "WDM":
            return bytes([0x42, val(ops[0]) & 0xFF])
        if mn in _65816_REL:
            off = val(ops[0]) - (pc + 2)
            if not -128 <= off <= 127:
                raise AsmError("65816 branch out of range")
            return bytes([_65816_REL[mn], off & 0xFF])
        if mn == "BRL":
            off = val(ops[0]) - (pc + 3)
            if not -32768 <= off <= 32767:
                raise AsmError("65816 BRL out of range")
            return bytes([0x82]) + (off & 0xFFFF).to_bytes(2, "little")
        if mn == "PER":
            off = val(ops[0]) - (pc + 3)
            if not -32768 <= off <= 32767:
                raise AsmError("65816 PER out of range")
            return bytes([0x62]) + (off & 0xFFFF).to_bytes(2, "little")
        if mn == "PEA":
            return bytes([0xF4]) + _word(val(ops[0].lstrip("#")))
        if mn == "PEI":
            raw = ops[0].strip()
            if raw.startswith("(") and raw.endswith(")"):
                raw = raw[1:-1]
            return bytes([0xD4, val(raw) & 0xFF])
        if mn in ("MVN", "MVP"):
            src = val(ops[0]) & 0xFF
            dest = val(ops[1]) & 0xFF
            return bytes([0x54 if mn == "MVN" else 0x44, dest, src])
        if mn in ("JMP", "JSR"):
            op = ops[0].strip()
            up = op.upper()
            if mn == "JMP" and op.startswith("[") and op.endswith("]"):
                return bytes([0xDC]) + _word(val(op[1:-1]))
            if up.startswith("(") and up.endswith(",X)"):
                inner = op[1:up.rindex(")")].rsplit(",", 1)[0]
                return bytes([0x7C if mn == "JMP" else 0xFC]) + \
                    _word(val(inner))
            if op.startswith("(") and op.endswith(")"):
                return bytes([0x6C]) + _word(val(op[1:-1]))
            return bytes([0x4C if mn == "JMP" else 0x20]) + _word(val(op))
        if mn in ("JML", "JSL"):
            return bytes([0x5C if mn == "JML" else 0x22]) + \
                (val(ops[0]) & 0xFFFFFF).to_bytes(3, "little")
        forms = _65816_FORMS[mn]
        mode = _65816_mode(ops)
        if mode not in forms:
            raise AsmError("%s does not support %s" % (mn, mode))
        opcode = forms[mode]
        if mode == "acc":
            return bytes([opcode])
        if mode == "imm":
            wide = x16 if mn in _65816_XREGS else a16
            if wide:
                return bytes([opcode]) + _word(val(ops[0]))
            return bytes([opcode, val(ops[0]) & 0xFF])
        raw = ops[0].strip()
        if mode == "indx":
            inner = raw[1:raw.rindex(")")].rsplit(",", 1)[0]
            return bytes([opcode, val(inner) & 0xFF])
        if mode == "indy":
            inner = raw[1:raw.index(")")]
            return bytes([opcode, val(inner) & 0xFF])
        if mode == "ind":
            return bytes([opcode, val(raw[1:-1]) & 0xFF])
        if mode == "sr":
            return bytes([opcode, val(raw.rsplit(",", 1)[0]) & 0xFF])
        if mode == "sry":
            inner = raw[1:raw.upper().index(",S)")]
            return bytes([opcode, val(inner) & 0xFF])
        if mode == "indlong":
            return bytes([opcode, val(raw[1:-1]) & 0xFF])
        if mode == "indlongy":
            return bytes([opcode, val(raw[1:raw.index("]")]) & 0xFF])
        if mode in ("absx", "absy", "zpx", "zpy", "longx"):
            raw = raw.rsplit(",", 1)[0]
        if mode in ("zp", "zpx", "zpy"):
            return bytes([opcode, val(raw) & 0xFF])
        if mode in ("long", "longx"):
            return bytes([opcode]) + (val(raw) & 0xFFFFFF).to_bytes(3, "little")
        return bytes([opcode]) + _word(val(raw))

    def _initial_state(self) -> dict[str, bool]:
        return {"a16": False, "x16": False}

    def _normalize(self, mn: str, ops: list[str], state: Any) -> list[str]:
        if len(ops) == 2 and ops[1].upper() == "S":
            return [ops[0] + ",S"]
        return _combine_index(ops)

    def _before_size(self, mn: str, ops: list[str], state: Any,
                     labels: dict[str, int]) -> Any:
        if mn in ("REP", "SEP"):
            try:
                v = _int_value(ops[0], labels)
            except AsmError:
                v = 0
            if mn == "REP":
                if v & 0x20:
                    state["a16"] = True
                if v & 0x10:
                    state["x16"] = True
            else:
                if v & 0x20:
                    state["a16"] = False
                if v & 0x10:
                    state["x16"] = False
        return state

    def _line_size(self, mn: str, ops: list[str], state: Any) -> int:
        return self._size16(mn, ops, state["a16"], state["x16"])

    def _line_encode(self, mn: str, ops: list[str], pc: int,
                     labels: dict[str, int], state: Any) -> bytes:
        return self._encode16(mn, ops, pc, labels, state["a16"], state["x16"])


class Emu65816:
    def __init__(self, mem: bytearray) -> None:
        self.mem = mem
        self.banked = len(mem) >= 0x1000000

    def run(self, start: int, max_steps: int = 200000) -> int:
        a = x = y = 0
        sp = 0x01FD
        banked = self.banked
        mask = 0xFFFFFF if banked else 0xFFFF
        pbr = (start >> 16) & 0xFF if banked else 0
        pc = start & 0xFFFF
        a16 = x16 = False
        n = z = c = ov = d = i = 0
        e = 0
        dp = dbr = 0
        jsl_returns: list[int] = []
        self.mem[0x1FE] = 0xFF
        self.mem[0x1FF] = 0xFF

        def read(addr: int, nbytes: int) -> int:
            addr &= mask
            if banked:
                return int.from_bytes(
                    bytes(self.mem[(addr + k) & 0xFFFFFF]
                          for k in range(nbytes)), "little")
            return _read_mem(self.mem, addr, nbytes, "little")

        def write(addr: int, data: bytes) -> None:
            addr &= mask
            if banked:
                for k, byte in enumerate(data):
                    self.mem[(addr + k) & 0xFFFFFF] = byte
            else:
                _write_mem(self.mem, addr, data)

        def fetch(nbytes: int) -> int:
            nonlocal pc
            value = read((pbr << 16) | pc, nbytes)
            pc = (pc + nbytes) & 0xFFFF
            return value

        def push(value: int, nbytes: int) -> None:
            nonlocal sp
            for k in range(nbytes - 1, -1, -1):
                self.mem[sp & 0xFFFF] = (value >> (8 * k)) & 0xFF
                sp = (sp - 1) & 0xFFFF

        def pull(nbytes: int) -> int:
            nonlocal sp
            value = 0
            for k in range(nbytes):
                sp = (sp + 1) & 0xFFFF
                value |= self.mem[sp & 0xFFFF] << (8 * k)
            return value

        def awidth() -> int:
            return 2 if a16 else 1

        def xwidth() -> int:
            return 2 if x16 else 1

        def amask() -> int:
            return (1 << (8 * awidth())) - 1

        def xmask() -> int:
            return (1 << (8 * xwidth())) - 1

        def set_nz(value: int, width: int) -> None:
            nonlocal n, z
            n = (value >> (8 * width - 1)) & 1
            z = int((value & ((1 << (8 * width)) - 1)) == 0)

        def data_bank() -> int:
            return (dbr << 16) if banked else 0

        def sr_value() -> int:
            return ((n << 7) | (ov << 6) | ((0 if a16 else 1) << 5) |
                    ((0 if x16 else 1) << 4) | (d << 3) | (i << 2) |
                    (z << 1) | c)

        def set_sr(value: int) -> None:
            nonlocal n, ov, a16, x16, d, i, z, c
            n = (value >> 7) & 1
            ov = (value >> 6) & 1
            a16 = not (value & 0x20)
            x16 = not (value & 0x10)
            d = (value >> 3) & 1
            i = (value >> 2) & 1
            z = (value >> 1) & 1
            c = value & 1
            if e:
                a16 = x16 = False

        def addr(mode: str) -> int:
            if mode in ("zp", "zpx", "zpy", "indx", "indy", "ind",
                        "indlong", "indlongy", "sr", "sry"):
                base = fetch(1)
            elif mode in ("long", "longx"):
                base = fetch(3)
            else:
                base = fetch(2)
            if mode == "zp":
                return (dp + base) & 0xFFFF
            if mode == "zpx":
                return (dp + base + x) & 0xFFFF
            if mode == "zpy":
                return (dp + base + y) & 0xFFFF
            if mode == "abs":
                return (data_bank() | base) & mask
            if mode == "absx":
                return (data_bank() | ((base + x) & 0xFFFF)) & mask
            if mode == "absy":
                return (data_bank() | ((base + y) & 0xFFFF)) & mask
            if mode == "long":
                return base & mask
            if mode == "longx":
                return (base + x) & mask
            if mode == "indx":
                ptr = (dp + base + x) & 0xFFFF
                return (data_bank() | read(ptr, 2)) & mask
            if mode == "indy":
                ptr = (dp + base) & 0xFFFF
                return (data_bank() | ((read(ptr, 2) + y) & 0xFFFF)) & mask
            if mode == "ind":
                ptr = (dp + base) & 0xFFFF
                return (data_bank() | read(ptr, 2)) & mask
            if mode == "indlong":
                ptr = (dp + base) & 0xFFFF
                return read(ptr, 3) & mask
            if mode == "indlongy":
                ptr = (dp + base) & 0xFFFF
                return (read(ptr, 3) + y) & mask
            if mode == "sr":
                return (sp + base) & 0xFFFF
            ptr = (sp + base) & 0xFFFF
            return (read(ptr, 2) + y) & 0xFFFF

        def do_adc(value: int) -> None:
            nonlocal a, c, n, z, ov
            width = awidth()
            maskw = amask()
            if d:
                binary = a + value + c
                n2 = (binary >> (8 * width - 1)) & 1
                z2 = int((binary & maskw) == 0)
                ov2 = int((~(a ^ value) & (a ^ binary) &
                           (1 << (8 * width - 1))) != 0)
                result = 0
                carry = c
                for shift in range(0, 8 * width, 4):
                    digit = ((a >> shift) & 0xF) + \
                        ((value >> shift) & 0xF) + carry
                    if digit > 9:
                        digit += 6
                        carry = 1
                    else:
                        carry = 0
                    result |= (digit & 0xF) << shift
                a = result & maskw
                c = carry
                n, z, ov = n2, z2, ov2
            else:
                total = a + value + c
                c = int(total > maskw)
                ov = int((~(a ^ value) & (a ^ total) &
                          (1 << (8 * width - 1))) != 0)
                a = total & maskw
                set_nz(a, width)

        def do_sbc(value: int) -> None:
            nonlocal a, c, n, z, ov
            width = awidth()
            maskw = amask()
            borrow = 1 - c
            binary = a - value - borrow
            ov2 = int(((a ^ value) & (a ^ binary) &
                       (1 << (8 * width - 1))) != 0)
            if d:
                result = 0
                br = borrow
                for shift in range(0, 8 * width, 4):
                    digit = ((a >> shift) & 0xF) - \
                        ((value >> shift) & 0xF) - br
                    if digit < 0:
                        digit -= 6
                        br = 1
                    else:
                        br = 0
                    result |= (digit & 0xF) << shift
                a = result & maskw
                c = 0 if br else 1
                n = (binary >> (8 * width - 1)) & 1
                z = int((binary & maskw) == 0)
                ov = ov2
            else:
                c = int(binary >= 0)
                a = binary & maskw
                ov = ov2
                set_nz(a, width)

        def compare(reg: int, value: int, width: int) -> None:
            nonlocal c
            c = int(reg >= value)
            set_nz((reg - value) & ((1 << (8 * width)) - 1), width)

        def shift(mn: str, value: int, width: int) -> int:
            nonlocal c
            maskw = (1 << (8 * width)) - 1
            top = 1 << (8 * width - 1)
            if mn == "ASL":
                c = (value >> (8 * width - 1)) & 1
                value = (value << 1) & maskw
            elif mn == "LSR":
                c = value & 1
                value >>= 1
            elif mn == "ROL":
                old = c
                c = (value >> (8 * width - 1)) & 1
                value = ((value << 1) | old) & maskw
            else:
                old = c
                c = value & 1
                value = ((value >> 1) | (old * top)) & maskw
            set_nz(value, width)
            return value

        for _ in range(max_steps):
            if pc == 0xFFFF:
                return a
            if read(0xFF01, 1):
                write(0xFF01, b"\x00")
                if not e:
                    push(pbr if banked else 0, 1)
                push(pc, 2)
                push(sr_value(), 1)
                i = 1
                d = 0
                target = read(0xFFFA if e else 0xFFEA, 2)
                if target == 0:
                    return a
                if banked:
                    pbr = 0
                pc = target
                continue
            if read(0xFF00, 1) and not i:
                write(0xFF00, b"\x00")
                if not e:
                    push(pbr if banked else 0, 1)
                push(pc, 2)
                push(sr_value(), 1)
                i = 1
                d = 0
                target = read(0xFFFE if e else 0xFFEE, 2)
                if target == 0:
                    return a
                if banked:
                    pbr = 0
                pc = target
                continue
            opcode = read((pbr << 16) | pc, 1)
            pc = (pc + 1) & 0xFFFF
            if opcode in (0x00, 0x02):                      # BRK / COP
                fetch(1)                                    # signature byte
                if not e:
                    push(pbr if banked else 0, 1)
                push(pc, 2)
                push(sr_value(), 1)
                i = 1
                d = 0
                vector = 0xFFFE if e else (0xFFE6 if opcode == 0 else 0xFFE4)
                target = read(vector, 2)
                if target == 0:
                    return a
                if banked:
                    pbr = 0
                pc = target
                continue
            if opcode == 0x42:                              # WDM
                fetch(1)
                continue
            if opcode == 0x60:                              # RTS
                pc = pull(2)
                continue
            if opcode == 0x6B:                              # RTL
                if jsl_returns and jsl_returns[-1] == sp:
                    jsl_returns.pop()
                    pc = pull(2)
                    new_bank = pull(1)
                    if banked:
                        pbr = new_bank
                    continue
                return a
            if opcode == 0x40:                              # RTI
                set_sr(pull(1))
                pc = pull(2)
                if not e:
                    new_bank = pull(1)
                    if banked:
                        pbr = new_bank
                continue
            if opcode == 0xDB:                              # STP
                return a
            if opcode == 0xCB:                              # WAI
                if read(0xFF01, 1) or read(0xFF00, 1):
                    continue
                return a
            if opcode in (0xC2, 0xE2):
                bits = fetch(1)
                if opcode == 0xC2:
                    if not e:
                        a16 = a16 or bool(bits & 0x20)
                        x16 = x16 or bool(bits & 0x10)
                else:
                    if not e:
                        a16 = a16 and not (bits & 0x20)
                        x16 = x16 and not (bits & 0x10)
                continue
            if opcode in _65816_REL.values():
                off = fetch(1)
                off = off - 256 if off & 0x80 else off
                taken = {
                    0x90: not c, 0xB0: c, 0xF0: z, 0xD0: not z,
                    0x30: n, 0x10: not n, 0x50: not ov, 0x70: ov,
                    0x80: True,
                }[opcode]
                if taken:
                    pc = (pc + off) & 0xFFFF
                continue
            if opcode == 0x82:                              # BRL
                off = fetch(2)
                off = off - 0x10000 if off & 0x8000 else off
                pc = (pc + off) & 0xFFFF
                continue
            if opcode == 0x4C:                              # JMP abs
                pc = fetch(2)
                continue
            if opcode == 0x6C:                              # JMP (abs)
                ptr = (data_bank() | fetch(2)) & mask
                pc = read(ptr, 2)
                continue
            if opcode == 0x7C:                              # JMP (abs,X)
                ptr = ((pbr << 16) | ((fetch(2) + x) & 0xFFFF)) & mask
                pc = read(ptr, 2)
                continue
            if opcode == 0xDC:                              # JMP [abs]
                ptr = fetch(2)
                target = read(ptr, 3) & mask
                if banked:
                    pbr = (target >> 16) & 0xFF
                pc = target & 0xFFFF
                continue
            if opcode == 0x5C:                              # JML
                target = fetch(3) & mask
                if banked:
                    pbr = (target >> 16) & 0xFF
                pc = target & 0xFFFF
                continue
            if opcode == 0x22:                              # JSL
                target = fetch(3) & mask
                push(pbr if banked else 0, 1)
                push(pc, 2)
                jsl_returns.append(sp)
                if banked:
                    pbr = (target >> 16) & 0xFF
                pc = target & 0xFFFF
                continue
            if opcode == 0x20:                              # JSR abs
                target = fetch(2)
                push(pc, 2)
                pc = target
                continue
            if opcode == 0xFC:                              # JSR (abs,X)
                ptr = ((pbr << 16) | ((fetch(2) + x) & 0xFFFF)) & mask
                target = read(ptr, 2)
                push(pc, 2)
                pc = target
                continue
            if opcode == 0xF4:                              # PEA
                push(fetch(2), 2)
                continue
            if opcode == 0xD4:                              # PEI
                ptr = (dp + fetch(1)) & 0xFFFF
                push(read(ptr, 2), 2)
                continue
            if opcode == 0x62:                              # PER
                off = fetch(2)
                off = off - 0x10000 if off & 0x8000 else off
                push((pc + off) & 0xFFFF, 2)
                continue
            if opcode in (0x54, 0x44):                      # MVN / MVP
                dest_bank = fetch(1)
                src_bank = fetch(1)
                src = ((src_bank << 16) | x) & mask
                dst = ((dest_bank << 16) | y) & mask
                count = a & 0xFFFF
                while count != 0xFFFF:
                    write(dst, bytes([read(src, 1)]))
                    if opcode == 0x54:
                        src = (src + 1) & mask
                        dst = (dst + 1) & mask
                    else:
                        src = (src - 1) & mask
                        dst = (dst - 1) & mask
                    count = (count - 1) & 0xFFFF
                a = count
                x = src & xmask()
                y = dst & xmask()
                dbr = dest_bank
                continue
            if opcode in _65816_IMPLIED_BY_OP:
                mn = _65816_IMPLIED_BY_OP[opcode]
                if mn == "CLC":
                    c = 0
                elif mn == "SEC":
                    c = 1
                elif mn == "CLD":
                    d = 0
                elif mn == "SED":
                    d = 1
                elif mn == "CLI":
                    i = 0
                elif mn == "SEI":
                    i = 1
                elif mn == "CLV":
                    ov = 0
                elif mn == "TAX":
                    x = a & xmask()
                    set_nz(x, xwidth())
                elif mn == "TAY":
                    y = a & xmask()
                    set_nz(y, xwidth())
                elif mn == "TXA":
                    a = x & amask()
                    set_nz(a, awidth())
                elif mn == "TYA":
                    a = y & amask()
                    set_nz(a, awidth())
                elif mn == "TSX":
                    x = sp & xmask()
                    set_nz(x, xwidth())
                elif mn == "TXS":
                    sp = x & xmask()
                elif mn in ("INX", "INY", "DEX", "DEY"):
                    if mn == "INX":
                        x = (x + 1) & xmask()
                        set_nz(x, xwidth())
                    elif mn == "INY":
                        y = (y + 1) & xmask()
                        set_nz(y, xwidth())
                    elif mn == "DEX":
                        x = (x - 1) & xmask()
                        set_nz(x, xwidth())
                    else:
                        y = (y - 1) & xmask()
                        set_nz(y, xwidth())
                elif mn == "PHA":
                    push(a, awidth())
                elif mn == "PLA":
                    a = pull(awidth())
                    set_nz(a, awidth())
                elif mn == "PHX":
                    push(x, xwidth())
                elif mn == "PLX":
                    x = pull(xwidth())
                    set_nz(x, xwidth())
                elif mn == "PHY":
                    push(y, xwidth())
                elif mn == "PLY":
                    y = pull(xwidth())
                    set_nz(y, xwidth())
                elif mn == "PHP":
                    push(sr_value(), 1)
                elif mn == "PLP":
                    set_sr(pull(1))
                elif mn == "PHB":
                    push(dbr, 1)
                elif mn == "PLB":
                    dbr = pull(1)
                elif mn == "PHD":
                    push(dp, 2)
                elif mn == "PLD":
                    dp = pull(2)
                elif mn == "PHK":
                    push(pbr if banked else 0, 1)
                elif mn == "TCD":
                    dp = a & 0xFFFF
                elif mn == "TDC":
                    a = dp & amask()
                    set_nz(a, awidth())
                elif mn == "TCS":
                    sp = a & 0xFFFF
                elif mn == "TSC":
                    a = sp & amask()
                    set_nz(a, awidth())
                elif mn == "TXY":
                    x = y & xmask()
                    set_nz(x, xwidth())
                elif mn == "TYX":
                    y = x & xmask()
                    set_nz(y, xwidth())
                elif mn == "XBA":
                    a = ((a & 0xFF) << 8) | ((a >> 8) & 0xFF)
                    set_nz(a & 0xFF, 1)
                elif mn == "XCE":
                    old = c
                    c = e
                    e = old
                    if e:
                        a16 = x16 = False
                        x &= 0xFF
                        y &= 0xFF
                        sp = 0x0100 | (sp & 0xFF)
                        pbr = 0
                        dbr = 0
                continue
            if opcode in _65816_DECODE:
                mn, mode = _65816_DECODE[opcode]
                if mode == "acc":
                    value = a & amask()
                elif mode == "imm":
                    width = xwidth() if mn in _65816_XREGS else awidth()
                    value = fetch(width)
                else:
                    ad = addr(mode)
                    if mn in ("STA", "STX", "STY", "STZ"):
                        value = 0
                    else:
                        width = xwidth() if mn in _65816_XREGS else awidth()
                        value = read(ad, width)
                    if mn in ("STA", "STX", "STY", "STZ"):
                        width = xwidth() if mn in ("STX", "STY") else awidth()
                        src = 0 if mn == "STZ" else (
                            a if mn == "STA" else x if mn == "STX" else y)
                        write(ad, (src & ((1 << (8 * width)) - 1))
                              .to_bytes(width, "little"))
                        set_nz(src & ((1 << (8 * width)) - 1), width)
                        continue
                if mn == "LDA":
                    a = value
                    set_nz(a, awidth())
                elif mn == "LDX":
                    x = value
                    set_nz(x, xwidth())
                elif mn == "LDY":
                    y = value
                    set_nz(y, xwidth())
                elif mn in ("INC", "DEC"):
                    width = awidth()
                    if mode == "acc":
                        value = a
                    result = (value + (1 if mn == "INC" else -1)) & amask()
                    if mode == "acc":
                        a = result
                    else:
                        write(ad, result.to_bytes(width, "little"))
                    set_nz(result, width)
                elif mn in ("ASL", "LSR", "ROL", "ROR"):
                    result = shift(mn, value, awidth())
                    if mode == "acc":
                        a = result
                    else:
                        write(ad, result.to_bytes(awidth(), "little"))
                elif mn in ("CPX", "CPY"):
                    reg = x if mn == "CPX" else y
                    compare(reg, value, xwidth())
                elif mn == "CMP":
                    compare(a, value, awidth())
                elif mn == "BIT":
                    if mode == "imm":
                        z = int((a & value) == 0)
                    else:
                        z = int((a & value) == 0)
                        n = (value >> (8 * awidth() - 1)) & 1
                        ov = (value >> (8 * awidth() - 2)) & 1
                elif mn in ("TSB", "TRB"):
                    maskw = amask()
                    z = int((a & value) == 0)
                    updated = (value | a) if mn == "TSB" else \
                        (value & (~a & maskw))
                    write(ad, updated.to_bytes(awidth(), "little"))
                elif mn in ("AND", "ORA", "EOR", "ADC", "SBC"):
                    if mn == "AND":
                        a &= value
                        set_nz(a, awidth())
                    elif mn == "ORA":
                        a = (a | value) & amask()
                        set_nz(a, awidth())
                    elif mn == "EOR":
                        a = (a ^ value) & amask()
                        set_nz(a, awidth())
                    elif mn == "ADC":
                        do_adc(value)
                    else:
                        do_sbc(value)
                continue
            raise AsmError("unsupported 65816 opcode %02X" % opcode)
        raise AsmError("65816 emulator step limit")
