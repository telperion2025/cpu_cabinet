# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Intel 8051 assembler and emulator.

The core models the 8051 register banks, the PSW flags (CY, AC, F0,
RS1/RS0, OV, P), the SFR block, bit addressing over both RAM and
bit-addressable SFRs, Timer 0/1, the interrupt controller and a simple
serial-port hook.  External peripherals are not modelled.
"""
from __future__ import annotations

import re

from .common import AsmError, Assembler, _int_value, _read_mem, _write_mem

_RN = {"R%d" % i: i for i in range(8)}
_M8051_RN = _RN
_SFR = {
    "P0": 0x80, "SP": 0x81, "DPL": 0x82, "DPH": 0x83, "PCON": 0x87,
    "TCON": 0x88, "TMOD": 0x89, "TL0": 0x8A, "TL1": 0x8B,
    "TH0": 0x8C, "TH1": 0x8D,
    "P1": 0x90, "SCON": 0x98, "SBUF": 0x99,
    "P2": 0xA0, "IE": 0xA8, "P3": 0xB0, "IP": 0xB8,
    "PSW": 0xD0, "ACC": 0xE0, "B": 0xF0,
}
_SFR_INV = {v: k for k, v in _SFR.items()}
_BIT = {
    "IT0": 0x88, "IE0": 0x89, "IT1": 0x8A, "IE1": 0x8B,
    "TR0": 0x8C, "TF0": 0x8D, "TR1": 0x8E, "TF1": 0x8F,
    "RI": 0x98, "TI": 0x99, "RB8": 0x9A, "TB8": 0x9B,
    "REN": 0x9C, "SM2": 0x9D, "SM1": 0x9E, "SM0": 0x9F,
    "EX0": 0xA8, "ET0": 0xA9, "EX1": 0xAA, "ET1": 0xAB,
    "ES": 0xAC, "EA": 0xAF,
    "PX0": 0xB8, "PT0": 0xB9, "PX1": 0xBA, "PT1": 0xBB,
    "PS": 0xBC,
    "P": 0xD0, "OV": 0xD2, "RS0": 0xD3, "RS1": 0xD4,
    "F0": 0xD5, "AC": 0xD6, "CY": 0xD7,
}

_CY = 0x80
_AC = 0x40
_OV = 0x04
_P = 0x01
_RS = 0x18


def _rn(name: str) -> int:
    r = _RN.get(name.strip().upper())
    if r is None:
        raise AsmError("bad 8051 register %r" % name)
    return r


def _direct(name: str, labels: dict[str, int]) -> int:
    key = name.strip().upper()
    if key in _SFR:
        return _SFR[key]
    return _int_value(name, labels) & 0xFF


def _bit(name: str, labels: dict[str, int]) -> int:
    key = name.strip().upper()
    if key in _BIT:
        return _BIT[key]
    m = re.fullmatch(r"([A-Z][A-Z0-9]*)\.(\d)", key)
    if m and m.group(1) in _SFR:
        return _SFR[m.group(1)] + int(m.group(2))
    v = _int_value(name, labels)
    if not 0 <= v <= 0xFF:
        raise AsmError("8051 bit address out of range")
    return v


class Asm8051(Assembler):
    def _size(self, mn: str, ops: list[str]) -> int:
        if mn in ("NOP", "RET", "RETI", "RL", "RR", "RLC", "RRC",
                  "SWAP", "MUL", "DIV", "DA", "MOVC", "XCHD", "JMP"):
            return 1
        if mn in ("CLR", "CPL", "SETB"):
            return 1 if ops[0].upper() in ("A", "C") else 2
        if mn in ("ADD", "ADDC", "SUBB", "ANL", "ORL", "XRL"):
            if ops[0].upper() == "C":
                return 2
            if ops[0].upper() != "A":
                return 2 if ops[1].upper() == "A" else 3
            src = ops[1].upper()
            return 1 if src in _RN or src in ("@R0", "@R1") else 2
        if mn in ("INC", "DEC"):
            target = ops[0].upper()
            if target in _RN or target == "A" or target in ("@R0", "@R1"):
                return 1
            if mn == "INC" and target == "DPTR":
                return 1
            return 2
        if mn == "XCH":
            target = ops[1].upper()
            return 1 if target in _RN or target in ("@R0", "@R1") else 2
        if mn == "MOV":
            du, su = ops[0].upper(), ops[1].upper()
            if du == "C" or su == "C":
                return 2
            if du == "A":
                if ops[1].startswith("#"):
                    return 2
                if su in _RN or su in ("@R0", "@R1") or su == "DPTR":
                    return 1
                return 2
            if du == "DPTR":
                return 3
            if du in _RN:
                if ops[1].startswith("#"):
                    return 2
                return 1 if su == "A" else 2
            if du in ("@R0", "@R1"):
                if ops[1].startswith("#"):
                    return 2
                return 1 if su == "A" else 2
            if du == "B":
                return 2 if su == "A" else 3
            if ops[1].startswith("#"):
                return 3
            if su == "A":
                return 2
            if su in _RN or su in ("@R0", "@R1"):
                return 2
            return 3
        if mn in ("JB", "JNB", "JBC"):
            return 3
        if mn in ("SJMP", "JZ", "JNZ", "JC", "JNC", "AJMP", "ACALL"):
            return 2
        if mn in ("LJMP", "LCALL"):
            return 3
        if mn == "CJNE":
            return 3
        if mn == "DJNZ":
            return 2 if ops[0].upper() in _RN else 3
        if mn in ("PUSH", "POP"):
            return 2
        if mn == "MOVX":
            return 1
        raise AsmError("unknown 8051 instruction %s" % mn)

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        def val(x: str) -> int:
            return _int_value(x, labels)

        def direct(x: str) -> int:
            return _direct(x, labels)

        def rel(target: str) -> int:
            off = val(target) - (pc + 2)
            if not -128 <= off <= 127:
                raise AsmError("8051 branch out of range")
            return off & 0xFF

        def bit(x: str) -> int:
            return _bit(x, labels)

        if mn == "NOP":
            return b"\x00"
        if mn == "RET":
            return b"\x22"
        if mn == "RETI":
            return b"\x32"
        if mn == "CLR":
            target = ops[0].upper()
            if target == "A":
                return b"\xE4"
            if target == "C":
                return b"\xC3"
            return bytes([0xC2, bit(ops[0])])
        if mn == "CPL":
            target = ops[0].upper()
            if target == "A":
                return b"\xF4"
            if target == "C":
                return b"\xB3"
            return bytes([0xB2, bit(ops[0])])
        if mn == "SETB":
            if ops[0].upper() == "C":
                return b"\xD3"
            return bytes([0xD2, bit(ops[0])])
        if mn == "RL":
            return b"\x23"
        if mn == "RR":
            return b"\x03"
        if mn == "RLC":
            return b"\x33"
        if mn == "RRC":
            return b"\x13"
        if mn == "SWAP":
            return b"\xC4"
        if mn == "MUL":
            return b"\xA4"
        if mn == "DIV":
            return b"\x84"
        if mn == "DA":
            return b"\xD4"
        if mn == "JMP":
            if ops[0].upper() != "@A+DPTR":
                raise AsmError("8051 JMP needs @A+DPTR")
            return b"\x73"
        if mn in ("ANL", "ORL") and ops[0].upper() == "C":
            src = ops[1].strip()
            complement = src.startswith("/")
            if complement:
                src = src[1:]
            opcode = {"ANL": (0xB0 if complement else 0x82),
                      "ORL": (0xA0 if complement else 0x72)}[mn]
            return bytes([opcode, bit(src)])
        if mn in ("ANL", "ORL", "XRL") and ops[0].upper() != "A":
            direct_addr = direct(ops[0])
            src = ops[1].strip()
            if src.upper() == "A":
                opcode = {"ANL": 0x52, "ORL": 0x42, "XRL": 0x62}[mn]
                return bytes([opcode, direct_addr])
            if src.startswith("#"):
                opcode = {"ANL": 0x53, "ORL": 0x43, "XRL": 0x63}[mn]
                return bytes([opcode, direct_addr, val(src) & 0xFF])
            raise AsmError("bad 8051 %s direct operands" % mn)
        if mn in ("ADD", "ADDC", "SUBB", "ANL", "ORL", "XRL"):
            if ops[0].upper() != "A":
                raise AsmError("8051 ALU destination must be A")
            src = ops[1].strip()
            su = src.upper()
            opcode = {"ADD": 0x24, "ADDC": 0x34, "SUBB": 0x94,
                      "ANL": 0x54, "ORL": 0x44, "XRL": 0x64}[mn]
            if su.startswith("#"):
                return bytes([opcode, val(src) & 0xFF])
            if su in _RN:
                return bytes([opcode + 4 + _rn(su)])
            if su in ("@R0", "@R1"):
                return bytes([opcode + 2 + (1 if su == "@R1" else 0)])
            return bytes([opcode + 1, direct(src)])
        if mn in ("INC", "DEC"):
            target = ops[0].upper()
            if target == "A":
                return bytes([0x04 if mn == "INC" else 0x14])
            if target in _RN:
                return bytes([(0x08 if mn == "INC" else 0x18) + _rn(target)])
            if target in ("@R0", "@R1"):
                return bytes([(0x06 if mn == "INC" else 0x16) +
                              (1 if target == "@R1" else 0)])
            if mn == "INC" and target == "DPTR":
                return b"\xA3"
            return bytes([(0x05 if mn == "INC" else 0x15),
                          direct(ops[0])])
        if mn == "MOV":
            dst, src = ops
            du, su = dst.upper(), src.upper()
            if du == "C":
                return bytes([0xA2, bit(src)])
            if su == "C":
                return bytes([0x92, bit(dst)])
            if du == "B":
                if su == "A":
                    return b"\xF5\xF0"
                if src.startswith("#"):
                    return b"\x75\xF0" + bytes([val(src) & 0xFF])
                return bytes([0x85, direct(src), 0xF0])
            if du == "A" and su == "B":
                return b"\xE5\xF0"
            if du == "A" and su in _RN:
                return bytes([0xE8 + _rn(su)])
            if du == "A" and su.startswith("@"):
                return bytes([0xE6 + (1 if su == "@R1" else 0)])
            if du == "A" and su == "DPTR":
                return b"\xE0"
            if du == "A":
                return bytes([0x74, val(src) & 0xFF]) if src.startswith("#") \
                    else bytes([0xE5, direct(src)])
            if du == "DPTR":
                v = val(src) & 0xFFFF
                return bytes([0x90, v >> 8, v & 0xFF])
            if du in _RN and src.startswith("#"):
                return bytes([0x78 + _rn(du), val(src) & 0xFF])
            if du in _RN and su == "A":
                return bytes([0xF8 + _rn(du)])
            if du in _RN:
                return bytes([0xA8 + _rn(du), direct(src)])
            if du.startswith("@") and src.startswith("#"):
                return bytes([0x76 + (1 if du == "@R1" else 0),
                              val(src) & 0xFF])
            if du.startswith("@") and su == "A":
                return bytes([0xF6 + (1 if du == "@R1" else 0)])
            if du.startswith("@"):
                return bytes([0xA6 + (1 if du == "@R1" else 0),
                              direct(src)])
            if su in _RN:
                return bytes([0x88 + _rn(su), direct(dst)])
            if su in ("@R0", "@R1"):
                return bytes([0x86 + (1 if su == "@R1" else 0),
                              direct(dst)])
            if su == "A":
                return bytes([0xF5, direct(dst)])
            if src.startswith("#"):
                return bytes([0x75, direct(dst), val(src) & 0xFF])
            return bytes([0x85, direct(src), direct(dst)])
        if mn == "MOVC":
            if ops[0].upper() != "A":
                raise AsmError("8051 MOVC destination must be A")
            src = ops[1].upper()
            if src == "@A+DPTR":
                return b"\x93"
            if src == "@A+PC":
                return b"\x83"
            raise AsmError("bad 8051 MOVC source")
        if mn == "MOVX":
            du, su = ops[0].upper(), ops[1].upper()
            if du == "A" and su == "@DPTR":
                return b"\xE0"
            if du == "@DPTR" and su == "A":
                return b"\xF0"
            if du == "A" and su in ("@R0", "@R1"):
                return bytes([0xE2 + (1 if su == "@R1" else 0)])
            if du in ("@R0", "@R1") and su == "A":
                return bytes([0xF2 + (1 if du == "@R1" else 0)])
            raise AsmError("bad 8051 MOVX operands")
        if mn == "XCH":
            if ops[0].upper() != "A":
                raise AsmError("8051 XCH destination must be A")
            src = ops[1].strip()
            su = src.upper()
            if su in _RN:
                return bytes([0xC8 + _rn(su)])
            if su in ("@R0", "@R1"):
                return bytes([0xC6 + (1 if su == "@R1" else 0)])
            return bytes([0xC5, direct(src)])
        if mn == "XCHD":
            if ops[0].upper() != "A" or ops[1].upper() not in ("@R0", "@R1"):
                raise AsmError("8051 XCHD needs A,@Ri")
            return bytes([0xD6 + (1 if ops[1].upper() == "@R1" else 0)])
        if mn in ("JB", "JNB", "JBC"):
            off = val(ops[1]) - (pc + 3)
            if not -128 <= off <= 127:
                raise AsmError("8051 branch out of range")
            return bytes([{"JBC": 0x10, "JB": 0x20, "JNB": 0x30}[mn],
                          bit(ops[0]), off & 0xFF])
        if mn in ("SJMP", "JZ", "JNZ", "JC", "JNC"):
            return bytes([{"SJMP": 0x80, "JZ": 0x60, "JNZ": 0x70,
                           "JC": 0x40, "JNC": 0x50}[mn], rel(ops[0])])
        if mn in ("LJMP", "LCALL"):
            v = val(ops[0]) & 0xFFFF
            return bytes([0x02 if mn == "LJMP" else 0x12, v >> 8, v & 0xFF])
        if mn in ("AJMP", "ACALL"):
            v = val(ops[0]) & 0xFFFF
            opcode = 0x01 if mn == "AJMP" else 0x11
            return bytes([opcode | (((v >> 8) & 0x07) << 5), v & 0xFF])
        if mn == "CJNE":
            off = val(ops[2]) - (pc + 3)
            if not -128 <= off <= 127:
                raise AsmError("8051 branch out of range")
            target = ops[0].upper()
            if target == "A":
                if ops[1].startswith("#"):
                    return bytes([0xB4, val(ops[1]) & 0xFF, off & 0xFF])
                return bytes([0xB5, direct(ops[1]), off & 0xFF])
            if target in ("@R0", "@R1"):
                if not ops[1].startswith("#"):
                    raise AsmError("CJNE @Ri needs #imm")
                return bytes([0xB6 + (1 if target == "@R1" else 0),
                              val(ops[1]) & 0xFF, off & 0xFF])
            if target in _RN:
                if not ops[1].startswith("#"):
                    raise AsmError("CJNE Rn needs #imm")
                return bytes([0xB8 + _rn(target),
                              val(ops[1]) & 0xFF, off & 0xFF])
            raise AsmError("bad 8051 CJNE operands")
        if mn == "DJNZ":
            if ops[0].upper() in _RN:
                return bytes([0xD8 + _rn(ops[0]), rel(ops[1])])
            off = val(ops[1]) - (pc + 3)
            if not -128 <= off <= 127:
                raise AsmError("8051 branch out of range")
            return bytes([0xD5, direct(ops[0]), off & 0xFF])
        if mn in ("PUSH", "POP"):
            return bytes([0xC0 if mn == "PUSH" else 0xD0,
                          direct(ops[0])])
        raise AsmError("unknown 8051 instruction %s" % mn)


class Emu8051:
    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def run(self, start: int, max_steps: int = 200000) -> int:
        iram = bytearray(256)
        sfr = bytearray(128)
        sp = 0x07
        psw = 0
        a = 0
        b = 0
        dpl = 0
        dph = 0
        pc = start & 0xFFFF
        in_isr = 0
        depth = 0

        def parity(v: int) -> int:
            return bin(v & 0xFF).count("1") & 1

        def get_psw() -> int:
            return (psw & ~_P) | parity(a)

        def set_psw(v: int) -> None:
            nonlocal psw
            psw = v & 0xFF

        def set_a(v: int) -> None:
            nonlocal a
            a = v & 0xFF

        def set_flags(cy: int | None = None, ac: int | None = None,
                      ov: int | None = None) -> None:
            nonlocal psw
            if cy is not None:
                psw = (psw | _CY) if cy else (psw & ~_CY)
            if ac is not None:
                psw = (psw | _AC) if ac else (psw & ~_AC)
            if ov is not None:
                psw = (psw | _OV) if ov else (psw & ~_OV)

        def bank() -> int:
            return psw & _RS

        def get_r(n: int) -> int:
            return iram[bank() + n]

        def set_r(n: int, v: int) -> None:
            iram[bank() + n] = v & 0xFF

        def rd_sfr(addr: int) -> int:
            if addr == 0x81:
                return sp
            if addr == 0x82:
                return dpl
            if addr == 0x83:
                return dph
            if addr == 0xD0:
                return get_psw()
            if addr == 0xE0:
                return a
            if addr == 0xF0:
                return b
            return sfr[addr - 0x80]

        def wr_sfr(addr: int, v: int) -> None:
            nonlocal sp, dpl, dph, a, b, psw
            v &= 0xFF
            if addr == 0x81:
                sp = v
            elif addr == 0x82:
                dpl = v
            elif addr == 0x83:
                dph = v
            elif addr == 0xD0:
                psw = v
            elif addr == 0xE0:
                a = v
            elif addr == 0xF0:
                b = v
            else:
                sfr[addr - 0x80] = v
                if addr == 0x99:
                    sfr[0x18] |= 0x02

        def rd_direct(addr: int) -> int:
            return iram[addr] if addr < 0x80 else rd_sfr(addr)

        def wr_direct(addr: int, v: int) -> None:
            if addr < 0x80:
                iram[addr] = v & 0xFF
            else:
                wr_sfr(addr, v)

        def rd_bit(addr: int) -> int:
            if addr < 0x80:
                cell = 0x20 + (addr >> 3)
                return (iram[cell] >> (addr & 7)) & 1
            base = addr & 0xF8
            return (rd_direct(base) >> (addr & 7)) & 1

        def wr_bit(addr: int, on: int) -> None:
            if addr < 0x80:
                cell = 0x20 + (addr >> 3)
                mask = 1 << (addr & 7)
                iram[cell] = (iram[cell] | mask) if on else \
                    (iram[cell] & ~mask & 0xFF)
                return
            base = addr & 0xF8
            mask = 1 << (addr & 7)
            v = rd_direct(base)
            wr_direct(base, (v | mask) if on else (v & ~mask & 0xFF))

        def push(v: int) -> None:
            nonlocal sp
            sp = (sp + 1) & 0xFF
            iram[sp] = v & 0xFF

        def pop() -> int:
            nonlocal sp
            v = iram[sp]
            sp = (sp - 1) & 0xFF
            return v

        def fetch() -> int:
            nonlocal pc
            v = _read_mem(self.mem, pc, 1, "little")
            pc = (pc + 1) & 0xFFFF
            return v

        def fetch16() -> int:
            hi = fetch()
            return (hi << 8) | fetch()

        def alu(name: str, value: int) -> None:
            if name == "ADD":
                total = a + value
                ac = ((a & 0xF) + (value & 0xF)) > 0xF
                ov = ((a ^ total) & (value ^ total) & 0x80) != 0
                set_flags(cy=int(total > 0xFF), ac=ac, ov=ov)
                set_a(total)
            elif name == "ADDC":
                total = a + value + (1 if get_psw() & _CY else 0)
                ac = ((a & 0xF) + (value & 0xF) +
                      (1 if get_psw() & _CY else 0)) > 0xF
                ov = ((a ^ total) & (value ^ total) & 0x80) != 0
                set_flags(cy=int(total > 0xFF), ac=ac, ov=ov)
                set_a(total)
            elif name == "SUBB":
                cin = 1 if get_psw() & _CY else 0
                total = a - value - cin
                ac = (a & 0xF) < ((value & 0xF) + cin)
                ov = ((a ^ value) & (a ^ total) & 0x80) != 0
                set_flags(cy=int(a < value + cin), ac=ac, ov=ov)
                set_a(total)
            elif name == "ANL":
                set_a(a & value)
            elif name == "ORL":
                set_a(a | value)
            else:
                set_a(a ^ value)

        def tick() -> None:
            nonlocal sp
            for which in (0, 1):
                base = 0x10 if which == 0 else 0x40
                if not sfr[0x08] & base:
                    continue
                mode = (sfr[0x09] >> (0 if which == 0 else 4)) & 3
                tl_addr = 0x8A + which
                th_addr = 0x8C + which
                tl = sfr[tl_addr - 0x80]
                th = sfr[th_addr - 0x80]
                if mode == 0:
                    value = ((th & 0x1F) << 8) | tl
                    value = (value + 1) & 0x1FFF
                    sfr[tl_addr - 0x80] = value & 0xFF
                    sfr[th_addr - 0x80] = (th & 0xE0) | ((value >> 8) & 0x1F)
                    if value == 0:
                        sfr[0x08] |= (0x20 if which == 0 else 0x80)
                elif mode == 1:
                    value = (th << 8) | tl
                    value = (value + 1) & 0xFFFF
                    sfr[tl_addr - 0x80] = value & 0xFF
                    sfr[th_addr - 0x80] = (value >> 8) & 0xFF
                    if value == 0:
                        sfr[0x08] |= (0x20 if which == 0 else 0x80)
                elif mode == 2:
                    value = (tl + 1) & 0xFF
                    sfr[tl_addr - 0x80] = value
                    if value == 0:
                        sfr[tl_addr - 0x80] = th
                        sfr[0x08] |= (0x20 if which == 0 else 0x80)
                else:
                    value = (tl + 1) & 0xFF
                    sfr[tl_addr - 0x80] = value
                    if value == 0:
                        sfr[0x08] |= (0x20 if which == 0 else 0x80)

        def interrupt() -> bool:
            nonlocal pc, in_isr
            if in_isr or not (sfr[0x28] & 0x80):
                return False
            ie = sfr[0x28]
            ip = sfr[0x38]
            tcon = sfr[0x08]
            scon = sfr[0x18]
            pending: list[tuple[int, int, int]] = []
            if ie & 0x01 and tcon & 0x02:
                pending.append((ip & 0x01, 0, 0x03))
            if ie & 0x02 and tcon & 0x20:
                pending.append((ip & 0x02, 1, 0x0B))
            if ie & 0x04 and tcon & 0x08:
                pending.append((ip & 0x04, 2, 0x13))
            if ie & 0x08 and tcon & 0x80:
                pending.append((ip & 0x08, 3, 0x1B))
            if ie & 0x10 and scon & 0x03:
                pending.append((ip & 0x10, 4, 0x23))
            if not pending:
                return False
            pending.sort(key=lambda item: (0 if item[0] else 1, item[1]))
            _pri, which, vector = pending[0]
            push(pc & 0xFF)
            push((pc >> 8) & 0xFF)
            if which == 0:
                sfr[0x08] &= ~0x02
            elif which == 1:
                sfr[0x08] &= ~0x20
            elif which == 2:
                sfr[0x08] &= ~0x08
            elif which == 3:
                sfr[0x08] &= ~0x80
            else:
                sfr[0x18] &= ~0x03
            pc = vector
            in_isr = 1
            return True

        alu_table = {0x24: "ADD", 0x34: "ADDC", 0x94: "SUBB",
                     0x54: "ANL", 0x44: "ORL", 0x64: "XRL"}

        for _ in range(max_steps):
            if interrupt():
                continue
            op = fetch()
            handled = True
            if op in alu_table or 0x24 <= op <= 0x2F or \
                    0x34 <= op <= 0x3F or 0x44 <= op <= 0x4F or \
                    0x54 <= op <= 0x5F or 0x64 <= op <= 0x6F or \
                    0x94 <= op <= 0x9F:
                name = None
                for base, candidate in alu_table.items():
                    if base <= op <= base + 0x0B:
                        name = candidate
                        offset = op - base
                        break
                assert name is not None
                if offset == 0:
                    value = fetch()
                elif offset == 1:
                    value = rd_direct(fetch())
                elif offset in (2, 3):
                    value = rd_direct(get_r(offset & 1))
                else:
                    value = get_r(offset - 4)
                alu(name, value)
            elif op == 0x05:
                addr = fetch()
                wr_direct(addr, (rd_direct(addr) + 1) & 0xFF)
            elif op == 0x15:
                addr = fetch()
                wr_direct(addr, (rd_direct(addr) - 1) & 0xFF)
            elif op in (0x42, 0x43, 0x52, 0x53, 0x62, 0x63):
                addr = fetch()
                if op in (0x42, 0x52, 0x62):
                    value = a
                else:
                    value = fetch()
                if op in (0x42, 0x43):
                    wr_direct(addr, rd_direct(addr) | value)
                elif op in (0x52, 0x53):
                    wr_direct(addr, rd_direct(addr) & value)
                else:
                    wr_direct(addr, rd_direct(addr) ^ value)
            elif op in (0x10, 0x20, 0x30):
                bit_addr = fetch()
                off = fetch()
                off = off - 256 if off & 0x80 else off
                value = rd_bit(bit_addr)
                take = value if op in (0x10, 0x20) else (1 - value)
                if op == 0x10 and value:
                    wr_bit(bit_addr, 0)
                if take:
                    pc = (pc + off) & 0xFFFF
            elif op in (0x82, 0xB0, 0x72, 0xA0):
                value = rd_bit(fetch())
                if op in (0xB0, 0xA0):
                    value = 1 - value
                if op in (0x82, 0xB0):
                    set_flags(cy=int(bool(get_psw() & _CY) and value))
                else:
                    set_flags(cy=int(bool(get_psw() & _CY) or value))
            elif op == 0xA2:
                set_flags(cy=rd_bit(fetch()))
            elif op == 0x92:
                wr_bit(fetch(), 1 if get_psw() & _CY else 0)
            elif op == 0xB2:
                addr = fetch()
                wr_bit(addr, 1 - rd_bit(addr))
            elif op == 0xC2:
                wr_bit(fetch(), 0)
            elif op == 0xD2:
                wr_bit(fetch(), 1)
            elif op == 0x00:
                pass
            elif op == 0x22:
                if depth == 0:
                    return a
                hi = pop()
                lo = pop()
                pc = ((hi << 8) | lo) & 0xFFFF
                depth -= 1
            elif op == 0x32:
                hi = pop()
                lo = pop()
                pc = ((hi << 8) | lo) & 0xFFFF
                if in_isr:
                    in_isr = 0
                elif depth:
                    depth -= 1
            elif (op & 0x1F) == 0x01:
                lo = fetch()
                pc = (pc & 0xF800) | ((op & 0xE0) << 3) | lo
            elif (op & 0x1F) == 0x11:
                lo = fetch()
                ret = pc
                push(ret & 0xFF)
                push((ret >> 8) & 0xFF)
                depth += 1
                pc = (pc & 0xF800) | ((op & 0xE0) << 3) | lo
            elif op == 0x02:
                pc = fetch16()
            elif op == 0x12:
                target = fetch16()
                ret = pc
                push(ret & 0xFF)
                push((ret >> 8) & 0xFF)
                depth += 1
                pc = target
            elif op == 0x73:
                pc = (((dph << 8) | dpl) + a) & 0xFFFF
            elif op == 0x90:
                dpt = fetch16()
                dph = (dpt >> 8) & 0xFF
                dpl = dpt & 0xFF
            elif 0x78 <= op <= 0x7F:
                set_r(op & 7, fetch())
            elif 0xE8 <= op <= 0xEF:
                set_a(get_r(op & 7))
            elif 0xF8 <= op <= 0xFF:
                set_r(op & 7, a)
            elif op == 0x74:
                set_a(fetch())
            elif op == 0xE5:
                set_a(rd_direct(fetch()))
            elif op == 0xF5:
                wr_direct(fetch(), a)
            elif op == 0x75:
                addr = fetch()
                wr_direct(addr, fetch())
            elif op == 0x85:
                src = fetch()
                dst = fetch()
                wr_direct(dst, rd_direct(src))
            elif 0x88 <= op <= 0x8F:
                wr_direct(fetch(), get_r(op & 7))
            elif op in (0x86, 0x87):
                wr_direct(fetch(), rd_direct(get_r(op & 1)))
            elif 0xA8 <= op <= 0xAF:
                set_r(op & 7, rd_direct(fetch()))
            elif op in (0xA6, 0xA7):
                wr_direct(get_r(op & 1), rd_direct(fetch()))
            elif op in (0xE6, 0xE7):
                set_a(rd_direct(get_r(op & 1)))
            elif op in (0xF6, 0xF7):
                wr_direct(get_r(op & 1), a)
            elif op in (0x76, 0x77):
                wr_direct(get_r(op & 1), fetch())
            elif op == 0xE0:
                set_a(_read_mem(self.mem, (dph << 8) | dpl, 1, "little"))
            elif op == 0xF0:
                _write_mem(self.mem, (dph << 8) | dpl, bytes([a]))
            elif op in (0x06, 0x07):
                addr = get_r(op & 1)
                wr_direct(addr, (rd_direct(addr) + 1) & 0xFF)
            elif op in (0x16, 0x17):
                addr = get_r(op & 1)
                wr_direct(addr, (rd_direct(addr) - 1) & 0xFF)
            elif op == 0xA3:
                value = (((dph << 8) | dpl) + 1) & 0xFFFF
                dph = (value >> 8) & 0xFF
                dpl = value & 0xFF
            elif op == 0xA4:
                product = a * b
                set_a(product & 0xFF)
                b = (product >> 8) & 0xFF
                set_flags(cy=0, ov=int(b != 0))
            elif op == 0x84:
                if b:
                    quotient, remainder = divmod(a, b)
                    set_a(quotient)
                    b = remainder
                    set_flags(cy=0, ov=0)
                else:
                    set_a(0)
                    b = 0
                    set_flags(cy=0, ov=1)
            elif op == 0xD4:
                cy = int(bool(get_psw() & _CY))
                if (a & 0x0F) > 9 or (get_psw() & _AC):
                    a = (a + 6) & 0xFF
                    if a < 6:
                        cy = 1
                if ((a >> 4) & 0x0F) > 9 or cy:
                    a = (a + 0x60) & 0xFF
                    cy = 1
                set_a(a)
                set_flags(cy=cy)
            elif op == 0x33:
                new_cy = (a >> 7) & 1
                set_a((a << 1) | (1 if get_psw() & _CY else 0))
                set_flags(cy=new_cy)
            elif op == 0x13:
                new_cy = a & 1
                set_a((a >> 1) | (0x80 if get_psw() & _CY else 0))
                set_flags(cy=new_cy)
            elif op == 0xC3:
                set_flags(cy=0)
            elif op == 0xB3:
                set_flags(cy=0 if get_psw() & _CY else 1)
            elif op == 0xD3:
                set_flags(cy=1)
            elif 0xC8 <= op <= 0xCF:
                idx = op & 7
                old = get_r(idx)
                set_r(idx, a)
                set_a(old)
            elif op in (0xC6, 0xC7):
                addr = get_r(op & 1)
                old = rd_direct(addr)
                wr_direct(addr, a)
                set_a(old)
            elif op == 0xC5:
                addr = fetch()
                old = rd_direct(addr)
                wr_direct(addr, a)
                set_a(old)
            elif op in (0xD6, 0xD7):
                addr = get_r(op & 1)
                old = rd_direct(addr)
                wr_direct(addr, (old & 0xF0) | (a & 0x0F))
                set_a((a & 0xF0) | (old & 0x0F))
            elif op == 0x93:
                addr = (((dph << 8) | dpl) + a) & 0xFFFF
                set_a(_read_mem(self.mem, addr, 1, "little"))
            elif op == 0x83:
                set_a(_read_mem(self.mem, (pc + a) & 0xFFFF, 1, "little"))
            elif op in (0xE2, 0xE3):
                addr = ((sfr[0x20] << 8) | get_r(op & 1)) & 0xFFFF
                set_a(_read_mem(self.mem, addr, 1, "little"))
            elif op in (0xF2, 0xF3):
                addr = ((sfr[0x20] << 8) | get_r(op & 1)) & 0xFFFF
                _write_mem(self.mem, addr, bytes([a]))
            elif op == 0x04:
                set_a(a + 1)
            elif op == 0x14:
                set_a(a - 1)
            elif 0x08 <= op <= 0x0F:
                idx = op & 7
                set_r(idx, get_r(idx) + 1)
            elif 0x18 <= op <= 0x1F:
                idx = op & 7
                set_r(idx, get_r(idx) - 1)
            elif op in (0xE4, 0xF4, 0x23, 0x03, 0xC4):
                if op == 0xE4:
                    set_a(0)
                elif op == 0xF4:
                    set_a(a ^ 0xFF)
                elif op == 0x23:
                    set_a((a << 1) | (a >> 7))
                elif op == 0x03:
                    set_a((a >> 1) | ((a & 1) << 7))
                else:
                    set_a((a << 4) | (a >> 4))
            elif op in (0x80, 0x60, 0x70, 0x40, 0x50):
                off = fetch()
                off = off - 256 if off & 0x80 else off
                take = {0x80: True, 0x60: a == 0, 0x70: a != 0,
                        0x40: bool(get_psw() & _CY),
                        0x50: not (get_psw() & _CY)}[op]
                if take:
                    pc = (pc + off) & 0xFFFF
            elif op in (0xB4, 0xB5) or 0xB6 <= op <= 0xBF:
                if op == 0xB4:
                    left = a
                    right = fetch()
                elif op == 0xB5:
                    left = a
                    right = rd_direct(fetch())
                elif op in (0xB6, 0xB7):
                    right = fetch()
                    left = rd_direct(get_r(op & 1))
                else:
                    right = fetch()
                    left = get_r(op & 7)
                off = fetch()
                off = off - 256 if off & 0x80 else off
                set_flags(cy=int(left < right))
                if left != right:
                    pc = (pc + off) & 0xFFFF
            elif 0xD8 <= op <= 0xDF:
                off = fetch()
                off = off - 256 if off & 0x80 else off
                idx = op & 7
                value = (get_r(idx) - 1) & 0xFF
                set_r(idx, value)
                if value != 0:
                    pc = (pc + off) & 0xFFFF
            elif op == 0xD5:
                addr = fetch()
                off = fetch()
                off = off - 256 if off & 0x80 else off
                value = (rd_direct(addr) - 1) & 0xFF
                wr_direct(addr, value)
                if value != 0:
                    pc = (pc + off) & 0xFFFF
            elif op in (0xC0, 0xD0):
                addr = fetch()
                if op == 0xC0:
                    push(rd_direct(addr))
                else:
                    wr_direct(addr, pop())
            else:
                handled = False
            if not handled:
                raise AsmError("unsupported 8051 instruction %02X" % op)

            # Timer 0/1 advance once per instruction; external pins are
            # not modelled, so counter mode also counts instructions.
            tick()
            if sfr[0x07] & 0x03:
                return a
        raise AsmError("8051 emulator step limit")
