# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""PDP-11 assembler and emulator.

The emulator covers the base PDP-11/20 instruction set plus the EIS
integer extensions (MUL/DIV/ASH/ASHC/XOR/SOB), byte and word addressing,
all eight operand modes, traps, and the condition-code/control group.
"""
from __future__ import annotations

import re

from .common import AsmError, Assembler, _int_value, _read_mem, _write_mem

_REGS = {"R%d" % i: i for i in range(8)}
_REGS.update({"SP": 6, "PC": 7})
_DOUBLE = {
    "MOV": 0x1000, "CMP": 0x2000, "BIT": 0x3000, "BIC": 0x4000,
    "BIS": 0x5000, "ADD": 0x6000, "SUB": 0xE000,
}
_DOUBLE_B = {
    "MOVB": 0x9000, "CMPB": 0xA000, "BITB": 0xB000,
    "BICB": 0xC000, "BISB": 0xD000,
}
_SINGLE = {
    "CLR": 0x0A00, "COM": 0x0A40, "INC": 0x0A80, "DEC": 0x0AC0,
    "NEG": 0x0B00, "ADC": 0x0B40, "SBC": 0x0B80, "TST": 0x0BC0,
    "ROR": 0x0C00, "ROL": 0x0C40, "ASR": 0x0C80, "ASL": 0x0CC0,
}
_SINGLE_B = {mn + "B": op | 0x8000 for mn, op in _SINGLE.items()}
_EIS = {"MUL": 0x7000, "DIV": 0x7200, "ASH": 0x7400,
        "ASHC": 0x7600}
_BRANCH = {
    "BR": 0x0100, "BNE": 0x0200, "BEQ": 0x0300, "BGE": 0x0400,
    "BLT": 0x0500, "BGT": 0x0600, "BLE": 0x0700,
    "BPL": 0x8000, "BMI": 0x8100, "BHI": 0x8200, "BLOS": 0x8300,
    "BVC": 0x8400, "BVS": 0x8500, "BCC": 0x8600, "BCS": 0x8700,
}
_CONTROL = {
    "HALT": 0x0000, "WAIT": 0x0001, "RTI": 0x0002, "BPT": 0x0003,
    "IOT": 0x0004, "RESET": 0x0005, "RTT": 0x0006, "NOP": 0x00A0,
    "CLC": 0x00A1, "CLV": 0x00A2, "CLZ": 0x00A3, "CLN": 0x00A4,
    "CCC": 0x00A7, "SEC": 0x00B1, "SEV": 0x00B2, "SEZ": 0x00B3,
    "SEN": 0x00B4, "SCC": 0x00B7,
}
_PDP_BRANCH = _BRANCH


def _reg(name: str) -> int:
    r = _REGS.get(name.strip().upper())
    if r is None:
        raise AsmError("bad PDP-11 register %r" % name)
    return r


class AsmPDP11(Assembler):
    endian = "little"

    def _size(self, mn: str, ops: list[str]) -> int:
        if mn in _CONTROL or mn in _BRANCH:
            return 2
        if mn in ("EMT", "TRAP"):
            return 2
        if mn in ("RTS", "MARK"):
            return 2
        if mn == "SOB":
            return 2
        if mn in ("SXT", "SWAB"):
            return 2 + self._ea_size(ops[0])
        if mn in _DOUBLE or mn in _DOUBLE_B:
            return 2 + self._ea_size(ops[0]) + self._ea_size(ops[1])
        if mn in _SINGLE or mn in _SINGLE_B:
            return 2 + self._ea_size(ops[0])
        if mn in _EIS:
            return 2 + self._ea_size(ops[0])
        if mn == "XOR":
            return 2 + self._ea_size(ops[1])
        if mn == "JMP":
            return 2 + self._ea_size(ops[0])
        if mn == "JSR":
            return 2 + self._ea_size(ops[1])
        raise AsmError("unknown PDP-11 instruction %s" % mn)

    @staticmethod
    def _ea_size(op: str) -> int:
        s = op.strip()
        if s.startswith("#") or s.startswith("@#"):
            return 2
        if re.fullmatch(r"[+-]?\d+\(R[0-7]\)", s, re.I):
            return 2
        if re.fullmatch(r"@[+-]?\d+\(R[0-7]\)", s, re.I):
            return 2
        if s.upper() in _REGS or re.fullmatch(r"\(R[0-7]\)[+]?", s, re.I) \
                or re.fullmatch(r"-\(R[0-7]\)", s, re.I) \
                or re.fullmatch(r"@\(R[0-7]\)[+]?", s, re.I) \
                or re.fullmatch(r"@-\(R[0-7]\)", s, re.I):
            return 0
        # bare label/absolute or @label: one extension word
        return 2

    def _ea(self, op: str, pc: int, labels: dict[str, int]) -> tuple[int, list[int]]:
        s = op.strip()
        if s.startswith("#"):
            return 0x17, [_int_value(s[1:], labels) & 0xFFFF]
        if s.startswith("@#"):
            return 0x1F, [_int_value(s[2:], labels) & 0xFFFF]
        m = re.fullmatch(r"@\(R([0-7])\)\+?", s, re.I)
        if m:
            return 0x18 | int(m.group(1)), []
        m = re.fullmatch(r"@-\(R([0-7])\)", s, re.I)
        if m:
            return 0x28 | int(m.group(1)), []
        m = re.fullmatch(r"-\(R([0-7])\)", s, re.I)
        if m:
            return 0x20 | int(m.group(1)), []
        m = re.fullmatch(r"\(R([0-7])\)\+?", s, re.I)
        if m:
            return (0x10 if s.endswith("+") else 0x08) | int(m.group(1)), []
        m = re.fullmatch(r"@R([0-7])", s, re.I)
        if m:
            return 0x08 | int(m.group(1)), []
        m = re.fullmatch(r"@([+-]?\d+)\(R([0-7])\)", s, re.I)
        if m:
            return 0x38 | int(m.group(2)), [int(m.group(1)) & 0xFFFF]
        m = re.fullmatch(r"([+-]?\d+)\(R([0-7])\)", s, re.I)
        if m:
            return 0x30 | int(m.group(2)), [int(m.group(1)) & 0xFFFF]
        if s.upper() in _REGS:
            return _reg(s), []
        if s.startswith("@"):
            return 0x3F, [(_int_value(s[1:], labels) - (pc + 2)) & 0xFFFF]
        return 0x37, [(_int_value(s, labels) - (pc + 2)) & 0xFFFF]

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        def val(x: str) -> int:
            return _int_value(x, labels)

        if mn in _CONTROL:
            return _CONTROL[mn].to_bytes(2, "little")
        if mn in _BRANCH:
            off = (val(ops[0]) - (pc + 2)) // 2
            if not -128 <= off <= 127:
                raise AsmError("PDP-11 branch out of range")
            return (_BRANCH[mn] | (off & 0xFF)).to_bytes(2, "little")
        if mn in ("EMT", "TRAP"):
            base = 0x8800 if mn == "EMT" else 0x8900
            value = val(ops[0].lstrip("#")) if ops else 0
            return (base | (value & 0xFF)).to_bytes(2, "little")
        if mn in _DOUBLE or mn in _DOUBLE_B:
            base = (_DOUBLE | _DOUBLE_B)[mn]
            src, se = self._ea(ops[0], pc + 2, labels)
            dst, de = self._ea(ops[1], pc + 2 + 2 * len(se), labels)
            word = base | (src << 6) | dst
            out = word.to_bytes(2, "little")
            for v in se + de:
                out += v.to_bytes(2, "little")
            return out
        if mn in _SINGLE or mn in _SINGLE_B:
            base = (_SINGLE | _SINGLE_B)[mn]
            dst, de = self._ea(ops[0], pc + 2, labels)
            out = (base | dst).to_bytes(2, "little")
            for v in de:
                out += v.to_bytes(2, "little")
            return out
        if mn in _EIS:
            reg = _reg(ops[1])
            src, se = self._ea(ops[0], pc + 2, labels)
            out = (_EIS[mn] | (reg << 6) | src).to_bytes(2, "little")
            for v in se:
                out += v.to_bytes(2, "little")
            return out
        if mn == "XOR":
            reg = _reg(ops[0])
            dst, de = self._ea(ops[1], pc + 2, labels)
            out = (0x7800 | (reg << 6) | dst).to_bytes(2, "little")
            for v in de:
                out += v.to_bytes(2, "little")
            return out
        if mn == "JMP":
            dst, de = self._ea(ops[0], pc + 2, labels)
            return (0x0040 | dst).to_bytes(2, "little") + \
                b"".join(v.to_bytes(2, "little") for v in de)
        if mn == "JSR":
            reg = _reg(ops[0])
            dst, de = self._ea(ops[1], pc + 2, labels)
            return (0x0800 | (reg << 6) | dst).to_bytes(2, "little") + \
                b"".join(v.to_bytes(2, "little") for v in de)
        if mn == "RTS":
            return (0x0080 | _reg(ops[0])).to_bytes(2, "little")
        if mn == "SOB":
            reg = _reg(ops[0])
            off = (val(ops[1]) - (pc + 2)) // 2
            return (0x7E00 | (reg << 6) | (off & 0x3F)).to_bytes(2, "little")
        if mn == "MARK":
            return (0x0D00 | (val(ops[0].lstrip("#")) & 0x3F)).to_bytes(2, "little")
        if mn == "SXT":
            dst, de = self._ea(ops[0], pc + 2, labels)
            return (0x0DC0 | dst).to_bytes(2, "little") + \
                b"".join(v.to_bytes(2, "little") for v in de)
        if mn == "SWAB":
            dst, de = self._ea(ops[0], pc + 2, labels)
            return (0x00C0 | dst).to_bytes(2, "little") + \
                b"".join(v.to_bytes(2, "little") for v in de)
        raise AsmError("unknown PDP-11 instruction %s" % mn)


class EmuPDP11:
    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def run(self, start: int, max_steps: int = 200000) -> int:
        r = [0] * 8
        r[6] = 0xFFFE
        r[7] = start & 0xFFFF
        n = z = v = c = 0

        def readw(addr: int) -> int:
            return _read_mem(self.mem, addr & 0xFFFF, 2, "little")

        def writew(addr: int, value: int) -> None:
            _write_mem(self.mem, addr & 0xFFFF,
                       (value & 0xFFFF).to_bytes(2, "little"))

        def readb(addr: int) -> int:
            return self.mem[addr & 0xFFFF]

        def writeb(addr: int, value: int) -> None:
            self.mem[addr & 0xFFFF] = value & 0xFF

        def push(value: int) -> None:
            r[6] = (r[6] - 2) & 0xFFFF
            writew(r[6], value)

        def pop() -> int:
            value = readw(r[6])
            r[6] = (r[6] + 2) & 0xFFFF
            return value

        def psw_value() -> int:
            return (n << 3) | (z << 2) | (v << 1) | c

        def set_psw(value: int) -> None:
            nonlocal n, z, v, c
            n = (value >> 3) & 1
            z = (value >> 2) & 1
            v = (value >> 1) & 1
            c = value & 1

        def setnz(value: int, byte: bool = False) -> None:
            nonlocal n, z
            mask = 0xFF if byte else 0xFFFF
            sign = 0x80 if byte else 0x8000
            value &= mask
            n = int(bool(value & sign))
            z = int(value == 0)

        def resolve(spec: int, byte: bool) -> tuple[bool, int]:
            nonlocal r
            mode = (spec >> 3) & 7
            reg = spec & 7
            if mode == 0:
                return True, reg
            if mode == 1:
                return False, r[reg]
            step = 1 if byte and reg != 7 else 2
            if mode == 2:
                addr = r[reg]
                r[reg] = (r[reg] + step) & 0xFFFF
                return False, addr
            if mode == 3:
                addr = readw(r[reg])
                r[reg] = (r[reg] + 2) & 0xFFFF
                return False, addr
            if mode == 4:
                r[reg] = (r[reg] - step) & 0xFFFF
                return False, r[reg]
            if mode == 5:
                r[reg] = (r[reg] - 2) & 0xFFFF
                return False, readw(r[reg])
            if mode == 6:
                disp = readw(r[7])
                r[7] = (r[7] + 2) & 0xFFFF
                return False, (r[reg] + disp) & 0xFFFF
            disp = readw(r[7])
            r[7] = (r[7] + 2) & 0xFFFF
            return False, readw((r[reg] + disp) & 0xFFFF)

        def get_loc(loc: tuple[bool, int], byte: bool) -> int:
            is_reg, addr = loc
            if is_reg:
                return r[addr] & (0xFF if byte else 0xFFFF)
            return readb(addr) if byte else readw(addr)

        def put_loc(loc: tuple[bool, int], byte: bool, value: int) -> None:
            is_reg, addr = loc
            if is_reg:
                if byte:
                    r[addr] = (r[addr] & 0xFF00) | (value & 0xFF)
                else:
                    r[addr] = value & 0xFFFF
            elif byte:
                writeb(addr, value)
            else:
                writew(addr, value)

        def read_op(spec: int, byte: bool) -> int:
            return get_loc(resolve(spec, byte), byte)

        def write_op(spec: int, byte: bool, value: int) -> None:
            put_loc(resolve(spec, byte), byte, value)

        def cond(code: int) -> bool:
            if code == 0x0100:
                return True
            if code == 0x0200:
                return not z
            if code == 0x0300:
                return bool(z)
            if code == 0x0400:
                return n == v
            if code == 0x0500:
                return n != v
            if code == 0x0600:
                return not z and n == v
            if code == 0x0700:
                return bool(z or n != v)
            if code == 0x8000:
                return not n
            if code == 0x8100:
                return bool(n)
            if code == 0x8200:
                return not c and not z
            if code == 0x8300:
                return bool(c or z)
            if code == 0x8400:
                return not v
            if code == 0x8500:
                return bool(v)
            if code == 0x8600:
                return not c
            return bool(c)

        def trap(vector: int) -> None:
            push(psw_value())
            push(r[7])
            r[7] = readw(vector)

        def ash(value: int, bits: int, count: int) -> tuple[int, int, int]:
            mask = (1 << bits) - 1
            sign = 1 << (bits - 1)
            orig = value & mask
            signed = orig - (1 << bits) if orig & sign else orig
            if count == 0:
                return orig, 0, 0
            if count > 0:
                if count < bits:
                    lost = orig >> (bits - count)
                    result = (orig << count) & mask
                    carry = lost & 1
                else:
                    lost = orig
                    result = 0
                    carry = 1 if count == bits and orig & 1 else 0
                sign_r = 1 if result & sign else 0
                overflow = int(any(((lost >> i) & 1) != sign_r
                                   for i in range(bits)))
                return result, carry, overflow
            shift = -count
            if shift < bits:
                result = (signed >> shift) & mask
                carry = (orig >> (shift - 1)) & 1
            else:
                result = mask if orig & sign else 0
                carry = 1 if orig & sign else 0
            return result, carry, 0

        for _ in range(max_steps):
            pc = r[7]
            op = readw(pc)
            r[7] = (pc + 2) & 0xFFFF
            if op == 0x0000:
                return r[0]
            if op == 0x0001:
                return r[0]
            if op in (0x0002, 0x0006):
                set_psw(pop())
                r[7] = pop()
                continue
            if op == 0x0003:
                trap(0x14)
                continue
            if op == 0x0004:
                trap(0x20)
                continue
            if op == 0x0005:
                continue
            if op in _CONTROL.values():
                if op == 0x00A1:
                    c = 0
                elif op == 0x00A2:
                    v = 0
                elif op == 0x00A3:
                    z = 0
                elif op == 0x00A4:
                    n = 0
                elif op == 0x00A7:
                    n = z = v = c = 0
                elif op == 0x00B1:
                    c = 1
                elif op == 0x00B2:
                    v = 1
                elif op == 0x00B3:
                    z = 1
                elif op == 0x00B4:
                    n = 1
                elif op == 0x00B7:
                    n = z = v = c = 1
                continue
            if 0x8800 <= op <= 0x88FF:
                trap(0x30)
                continue
            if 0x8900 <= op <= 0x89FF:
                trap(0x34)
                continue
            if (op & 0xFF00) in _BRANCH.values():
                off = op & 0xFF
                if off & 0x80:
                    off -= 0x100
                if cond(op & 0xFF00):
                    r[7] = (r[7] + off * 2) & 0xFFFF
                continue
            if (op & 0xF000) in (_DOUBLE | _DOUBLE_B).values():
                base = op & 0xF000
                if base == 0x8000:
                    byte = True
                    base = (op & 0x7000) | 0x1000
                elif base == 0x9000:
                    byte = True
                    base = 0x1000
                elif base == 0xA000:
                    byte = True
                    base = 0x2000
                elif base == 0xB000:
                    byte = True
                    base = 0x3000
                elif base == 0xC000:
                    byte = True
                    base = 0x4000
                elif base == 0xD000:
                    byte = True
                    base = 0x5000
                else:
                    byte = False
                src = (op >> 6) & 0x3F
                dst = op & 0x3F
                s_loc = resolve(src, byte)
                d_loc = resolve(dst, byte)
                a = get_loc(s_loc, byte)
                b = get_loc(d_loc, byte)
                if base == 0x1000:
                    put_loc(d_loc, byte, a)
                    setnz(a, byte)
                    v = 0
                elif base == 0x2000:
                    res = (b - a) & (0xFF if byte else 0xFFFF)
                    setnz(res, byte)
                    c = int(b < a)
                    v = int(((b ^ a) & (b ^ res) &
                             (0x80 if byte else 0x8000)) != 0)
                elif base == 0x3000:
                    setnz(b & a, byte)
                    v = 0
                elif base == 0x4000:
                    res = b & ~a & (0xFF if byte else 0xFFFF)
                    put_loc(d_loc, byte, res)
                    setnz(res, byte)
                    v = 0
                elif base == 0x5000:
                    res = (b | a) & (0xFF if byte else 0xFFFF)
                    put_loc(d_loc, byte, res)
                    setnz(res, byte)
                    v = 0
                elif base == 0x6000:
                    res = b + a
                    c = int(res > (0xFF if byte else 0xFFFF))
                    res &= (0xFF if byte else 0xFFFF)
                    put_loc(d_loc, byte, res)
                    setnz(res, byte)
                    v = int((~(b ^ a) & (b ^ res) &
                             (0x80 if byte else 0x8000)) != 0)
                else:  # SUB
                    res = b - a
                    c = int(b < a)
                    res &= (0xFF if byte else 0xFFFF)
                    put_loc(d_loc, byte, res)
                    setnz(res, byte)
                    v = int(((b ^ a) & (b ^ res) &
                             (0x80 if byte else 0x8000)) != 0)
                continue
            if (op & 0xFFC0) in (_SINGLE | _SINGLE_B).values():
                base = op & 0xFFC0
                byte = bool(op & 0x8000)
                dst = op & 0x3F
                plain = base & 0x7FFF
                d_loc = resolve(dst, byte)
                value = get_loc(d_loc, byte)
                mask = 0xFF if byte else 0xFFFF
                sign = 0x80 if byte else 0x8000
                if plain == 0x0A00:
                    value = 0
                    setnz(value, byte)
                    n = v = c = 0
                    z = 1
                elif plain == 0x0A40:
                    value = (~value) & mask
                    setnz(value, byte)
                    v = 0
                    c = 1
                elif plain == 0x0A80:
                    old = value
                    value = (value + 1) & mask
                    setnz(value, byte)
                    v = int(old == (sign - 1))
                elif plain == 0x0AC0:
                    old = value
                    value = (value - 1) & mask
                    setnz(value, byte)
                    v = int(old == sign)
                elif plain == 0x0B00:
                    old = value
                    value = (-value) & mask
                    setnz(value, byte)
                    v = int(old == sign)
                    c = int(old != 0)
                elif plain == 0x0B40:
                    old = value
                    value = (value + c) & mask
                    c = int(old + c > mask)
                    setnz(value, byte)
                    v = int((~(old) & value & sign) != 0)
                elif plain == 0x0B80:
                    old = value
                    value = (value - c) & mask
                    c = int(old < c)
                    setnz(value, byte)
                    v = int((old & (~value) & sign) != 0)
                elif plain == 0x0BC0:
                    setnz(value, byte)
                    v = c = 0
                elif plain == 0x0C00:
                    old = value
                    value = ((value >> 1) | (c << (7 if byte else 15))) & mask
                    c = old & 1
                    setnz(value, byte)
                    v = 0
                elif plain == 0x0C40:
                    old = value
                    carry = (old >> (7 if byte else 15)) & 1
                    value = ((value << 1) | c) & mask
                    c = carry
                    setnz(value, byte)
                    v = 0
                elif plain == 0x0C80:
                    old = value
                    signed = old - (1 << (8 if byte else 16)) if old & sign else old
                    c = old & 1
                    value = (signed >> 1) & mask
                    setnz(value, byte)
                    v = 0
                elif plain == 0x0CC0:
                    old = value
                    c = (old >> (7 if byte else 15)) & 1
                    value = (value << 1) & mask
                    setnz(value, byte)
                    v = int(n ^ c)
                put_loc(d_loc, byte, value)
                continue
            if (op & 0xFFC0) == 0x00C0:
                # SWAB dst
                dst = op & 0x3F
                d_loc = resolve(dst, False)
                value = get_loc(d_loc, False)
                value = ((value & 0xFF) << 8) | ((value >> 8) & 0xFF)
                put_loc(d_loc, False, value)
                n = (value >> 7) & 1
                z = int((value & 0xFF) == 0)
                v = c = 0
                continue
            if (op & 0xFE00) in (0x7000, 0x7200, 0x7400, 0x7600):
                group = op & 0xFE00
                reg = (op >> 6) & 7
                src = op & 0x3F
                a = get_loc(resolve(src, False), False)
                if group == 0x7000:  # MUL
                    aa = a - 0x10000 if a & 0x8000 else a
                    bb = r[reg] - 0x10000 if r[reg] & 0x8000 else r[reg]
                    product = aa * bb
                    if reg & 1:
                        r[reg] = product & 0xFFFF
                    else:
                        r[reg] = (product >> 16) & 0xFFFF
                        r[reg + 1] = product & 0xFFFF
                    n = (product >> 31) & 1
                    z = int(product == 0)
                    v = 0
                    c = int(not (-0x8000 <= product <= 0x7FFF))
                elif group == 0x7200:  # DIV
                    divisor = a - 0x10000 if a & 0x8000 else a
                    if divisor == 0:
                        n = z = 0
                        v = c = 1
                        continue
                    if reg & 1:
                        dividend = r[reg] - 0x10000 if r[reg] & 0x8000 else r[reg]
                    else:
                        dividend = (r[reg] << 16) | r[reg + 1]
                        if dividend & 0x80000000:
                            dividend -= 0x100000000
                    quotient = int(dividend / divisor)
                    remainder = dividend - quotient * divisor
                    if not -0x8000 <= quotient <= 0x7FFF:
                        n = z = 0
                        v = 1
                        c = 0
                        continue
                    r[reg] = quotient & 0xFFFF
                    if not reg & 1:
                        r[reg + 1] = remainder & 0xFFFF
                    n = (quotient >> 15) & 1
                    z = int(quotient == 0)
                    v = c = 0
                else:  # ASH / ASHC
                    count = a & 0x3F
                    if count & 0x20:
                        count -= 0x40
                    if group == 0x7400:
                        result, carry, over = ash(r[reg], 16, count)
                        r[reg] = result
                        n = (result >> 15) & 1
                        z = int(result == 0)
                        v = over
                        c = carry
                    else:
                        if reg & 1:
                            result, carry, over = ash(r[reg], 16, count)
                            r[reg] = result
                            n = (result >> 15) & 1
                            z = int(result == 0)
                            v = over
                            c = carry
                        else:
                            pair = (r[reg] << 16) | r[reg + 1]
                            result, carry, over = ash(pair, 32, count)
                            r[reg] = (result >> 16) & 0xFFFF
                            r[reg + 1] = result & 0xFFFF
                            n = (result >> 31) & 1
                            z = int(result == 0)
                            v = over
                            c = carry
                continue
            if (op & 0xFC00) == 0x7800:  # XOR Rn,dst
                reg = (op >> 6) & 7
                dst = op & 0x3F
                d_loc = resolve(dst, False)
                value = get_loc(d_loc, False) ^ r[reg]
                put_loc(d_loc, False, value)
                setnz(value)
                v = 0
                continue
            if (op & 0xFFC0) == 0x0040:  # JMP
                dst = op & 0x3F
                is_reg, addr = resolve(dst, False)
                r[7] = addr if not is_reg else r[addr]
                continue
            if (op & 0xFE00) == 0x0800:  # JSR
                reg = (op >> 6) & 7
                dst = op & 0x3F
                is_reg, addr = resolve(dst, False)
                target = addr if not is_reg else r[addr]
                push(r[reg])
                r[reg] = r[7]
                r[7] = target
                continue
            if (op & 0xFFF8) == 0x0080:  # RTS
                reg = op & 7
                if r[6] == 0xFFFE:
                    return r[0]
                target = r[reg]
                r[reg] = pop()
                r[7] = target
                continue
            if (op & 0xFF00) == 0x7E00:  # SOB
                reg = (op >> 6) & 7
                off = op & 0x3F
                if off & 0x20:
                    off -= 0x40
                r[reg] = (r[reg] - 1) & 0xFFFF
                if r[reg] != 0:
                    r[7] = (r[7] + off * 2) & 0xFFFF
                continue
            if op == 0x0D00 or (op & 0xFFC0) == 0x0D00:  # MARK
                nn = op & 0x3F
                r[6] = (r[7] + 2 * nn) & 0xFFFF
                r[7] = r[5]
                r[5] = pop()
                continue
            if (op & 0xFFC0) == 0x0DC0:  # SXT
                dst = op & 0x3F
                value = 0xFFFF if n else 0
                write_op(dst, False, value)
                setnz(value)
                v = c = 0
                continue
            raise AsmError("unsupported PDP-11 instruction %04X" % op)
        raise AsmError("PDP-11 emulator step limit")
