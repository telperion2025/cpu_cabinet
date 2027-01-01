# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""AVR8 assembler and emulator subset."""
from __future__ import annotations

import re

from .common import AsmError, Assembler, _int_value, _read_mem, _write_mem

_ALU = {"ADD": 0x0C00, "ADC": 0x1C00, "SUB": 0x1800, "SBC": 0x0800,
        "AND": 0x2000, "OR": 0x2800, "EOR": 0x2400,
        "CP": 0x1400, "CPC": 0x0400}
_BR = {"BRNE": (1, False), "BREQ": (1, True), "BRCS": (0, True),
       "BRCC": (0, False), "BRMI": (2, True), "BRPL": (2, False),
       "BRVS": (3, True), "BRVC": (3, False), "BRLT": (4, True),
       "BRGE": (4, False), "BRHS": (5, True), "BRHC": (5, False),
       "BRTS": (6, True), "BRTC": (6, False), "BRIE": (7, True),
       "BRID": (7, False), "BRLO": (0, True), "BRSH": (0, False)}
_AVR_ALU = _ALU
_AVR_BR = _BR
_SREG_SET = {"SEC": 0, "SEZ": 1, "SEN": 2, "SEV": 3, "SES": 4,
             "SEH": 5, "SET": 6, "SEI": 7, "CLC": 0, "CLZ": 1,
             "CLN": 2, "CLV": 3, "CLS": 4, "CLH": 5, "CLT": 6,
             "CLI": 7}
_AVR_LD_PTR = {
    "X": 0x900C, "X+": 0x900D, "-X": 0x900E,
    "Y": 0x8008, "Y+": 0x9009, "-Y": 0x900A,
    "Z": 0x8000, "Z+": 0x9001, "-Z": 0x9002,
}
_AVR_ST_PTR = {
    "X": 0x920C, "X+": 0x920D, "-X": 0x920E,
    "Y": 0x8208, "Y+": 0x9209, "-Y": 0x920A,
    "Z": 0x8200, "Z+": 0x9201, "-Z": 0x9202,
}
_AVR_LD_DECODE = {
    0x900C: (26, 0), 0x900D: (26, 1), 0x900E: (26, -1),
    0x8008: (28, 0), 0x9009: (28, 1), 0x900A: (28, -1),
    0x8000: (30, 0), 0x9001: (30, 1), 0x9002: (30, -1),
}
_AVR_ST_DECODE = {
    0x920C: (26, 0), 0x920D: (26, 1), 0x920E: (26, -1),
    0x8208: (28, 0), 0x9209: (28, 1), 0x920A: (28, -1),
    0x8200: (30, 0), 0x9201: (30, 1), 0x9202: (30, -1),
}


def _avr_reg(name: str) -> int:
    s = name.strip().upper()
    if s.startswith("R") and s[1:].isdigit() and 0 <= int(s[1:]) <= 31:
        return int(s[1:])
    raise AsmError("bad AVR register %r" % name)


class AsmAVR(Assembler):
    def _size(self, mn: str, ops: list[str]) -> int:
        if mn in ("LDS", "STS", "JMP", "CALL"):
            return 4
        if mn in ("LDI", "MOV", "INC", "DEC", "RJMP", "RCALL", "RET",
                  "NOP", "SER", "CLR", "PUSH", "POP", "LD", "ST",
                  "SUBI", "SBCI", "ANDI", "ORI", "CPI",
                  "COM", "NEG", "SWAP", "ASR", "LSR", "ROR",
                  "TST", "LSL", "ROL", "MUL", "ADIW", "SBIW",
                  "IN", "OUT", "LPM", "IJMP", "ICALL", "MOVW",
                  "CPSE", "SBRC", "SBRS", "SBIC", "SBIS", "SBI", "CBI",
                  "BLD", "BST", "LDD", "STD", "MULS", "MULSU",
                  "FMUL", "FMULS", "FMULSU", "SEI", "CLI", "RETI",
                  "SLEEP", "WDR", "BREAK", "SPM", "EIJMP", "EICALL",
                  "ELPM", "XCH", "LAS", "LAC", "LAT",
                  "BRBS", "BRBC", "LDS", "STS", "BSET", "BCLR",
                  *_SREG_SET, *_ALU, *_BR):
            return 2
        raise AsmError("unknown AVR instruction %s" % mn)

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        def val(x: str) -> int:
            return _int_value(x, labels)

        def rr(base: int, rd: int, rs: int) -> int:
            return base | ((rd & 0x1F) << 4) | (rs & 0x0F) | ((rs & 0x10) << 5)

        words: list[int] = []
        if mn == "NOP":
            words = [0]
        elif mn == "RET":
            words = [0x9508]
        elif mn == "LDI":
            rd = _avr_reg(ops[0]); k = val(ops[1]) & 0xFF
            if rd < 16:
                raise AsmError("AVR LDI needs R16-R31")
            words = [0xE000 | ((k & 0xF0) << 4) | ((rd - 16) << 4) | (k & 0x0F)]
        elif mn == "MOV":
            words = [rr(0x2C00, _avr_reg(ops[0]), _avr_reg(ops[1]))]
        elif mn == "MOVW":
            rd = _avr_reg(ops[0]); rs = _avr_reg(ops[1])
            if rd % 2 or rs % 2:
                raise AsmError("AVR MOVW needs even registers")
            words = [0x0100 | (((rd // 2) & 0x0F) << 4) |
                     ((rs // 2) & 0x0F)]
        elif mn in _ALU:
            words = [rr(_ALU[mn], _avr_reg(ops[0]), _avr_reg(ops[1]))]
        elif mn in ("INC", "DEC"):
            words = [(0x9403 if mn == "INC" else 0x940A)
                     | (_avr_reg(ops[0]) << 4)]
        elif mn in ("SUBI", "SBCI", "ANDI", "ORI", "CPI"):
            rd = _avr_reg(ops[0]); k = val(ops[1]) & 0xFF
            if rd < 16:
                raise AsmError("AVR immediate ALU needs R16-R31")
            base = {"SBCI": 0x4000, "SUBI": 0x5000, "ORI": 0x6000,
                    "ANDI": 0x7000, "CPI": 0x3000}[mn]
            words = [base | ((k & 0xF0) << 4) | ((rd - 16) << 4) |
                     (k & 0x0F)]
        elif mn == "MUL":
            words = [rr(0x9C00, _avr_reg(ops[0]), _avr_reg(ops[1]))]
        elif mn in ("COM", "NEG", "SWAP", "ASR", "LSR", "ROR"):
            base = {"COM": 0x9400, "NEG": 0x9401, "SWAP": 0x9402,
                    "ASR": 0x9405, "LSR": 0x9406, "ROR": 0x9407}[mn]
            words = [base | (_avr_reg(ops[0]) << 4)]
        elif mn in ("ADIW", "SBIW"):
            rd = _avr_reg(ops[0]); k = val(ops[1])
            if rd not in (24, 26, 28, 30) or not 0 <= k <= 63:
                raise AsmError("AVR ADIW/SBIW needs R24/26/28/30 and 0-63")
            words = [(0x9600 if mn == "ADIW" else 0x9700) |
                     ((k & 0x30) << 2) | (((rd - 24) // 2) << 4) |
                     (k & 0x0F)]
        elif mn in ("IN", "OUT"):
            rd = _avr_reg(ops[0] if mn == "IN" else ops[1])
            a = val(ops[1] if mn == "IN" else ops[0]) & 0x3F
            words = [(0xB000 if mn == "IN" else 0xB800) |
                     ((a & 0x30) << 5) | (rd << 4) | (a & 0x0F)]
        elif mn == "LPM":
            if not ops:
                words = [0x95C8]
            else:
                rd = _avr_reg(ops[0])
                ptr = ops[1].upper() if len(ops) > 1 else "Z"
                if ptr not in ("Z", "Z+"):
                    raise AsmError("AVR LPM needs Z or Z+")
                words = [(0x9004 if ptr == "Z" else 0x9005) | (rd << 4)]
        elif mn in ("CPSE",):
            words = [rr(0x1000, _avr_reg(ops[0]), _avr_reg(ops[1]))]
        elif mn in ("SBRC", "SBRS"):
            words = [(0xFC00 if mn == "SBRC" else 0xFE00) |
                     (_avr_reg(ops[0]) << 4) | (val(ops[1]) & 7)]
        elif mn in ("SBIC", "SBIS"):
            words = [(0x9900 if mn == "SBIC" else 0x9B00) |
                     ((val(ops[0]) & 0x1F) << 3) | (val(ops[1]) & 7)]
        elif mn in ("SBI", "CBI"):
            words = [(0x9A00 if mn == "SBI" else 0x9800) |
                     ((val(ops[0]) & 0x1F) << 3) | (val(ops[1]) & 7)]
        elif mn in ("BLD", "BST"):
            words = [(0xF800 if mn == "BLD" else 0xFA00) |
                     (_avr_reg(ops[0]) << 4) | (val(ops[1]) & 7)]
        elif mn in ("LDD", "STD"):
            m = re.fullmatch(r"([YZ])\+?(\d+)", ops[1].upper() if mn == "LDD"
                             else ops[0].upper())
            if not m:
                raise AsmError("bad AVR LDD/STD displacement")
            base_ptr = m.group(1)
            q = int(m.group(2))
            if not 0 <= q <= 63:
                raise AsmError("AVR LDD/STD displacement out of range")
            r = _avr_reg(ops[0] if mn == "LDD" else ops[1])
            base = {"LDD": 0x8000 if base_ptr == "Z" else 0x8008,
                    "STD": 0x8200 if base_ptr == "Z" else 0x8208}[mn]
            words = [base | ((q & 0x18) << 7) | (r << 4) | (q & 7)]
        elif mn in ("MULS", "MULSU", "FMUL", "FMULS", "FMULSU"):
            rd = _avr_reg(ops[0]); rs = _avr_reg(ops[1])
            if not (16 <= rd <= 23 and 16 <= rs <= 23):
                raise AsmError("AVR multiply high needs R16-R23")
            base = {"MULS": 0x0200, "MULSU": 0x0300, "FMUL": 0x0308,
                    "FMULS": 0x0380, "FMULSU": 0x0388}[mn]
            words = [base | ((rd - 16) << 4) | (rs - 16)]
        elif mn in ("SEI", "CLI", "RETI", "SLEEP", "WDR", "BREAK", "SPM"):
            words = [{"SEI": 0x9478, "CLI": 0x94F8, "RETI": 0x9518,
                      "SLEEP": 0x9588, "WDR": 0x95A8, "BREAK": 0x9598,
                      "SPM": 0x95E8}[mn]]
        elif mn in ("BSET", "BCLR"):
            bit = val(ops[0]) & 7
            words = [(0x9408 if mn == "BSET" else 0x9488) | (bit << 4)]
        elif mn in _SREG_SET:
            bit = _SREG_SET[mn]
            words = [(0x9408 if mn.startswith("SE") else 0x9488) |
                     (bit << 4)]
        elif mn in ("EIJMP", "EICALL"):
            words = [0x9419 if mn == "EIJMP" else 0x9519]
        elif mn == "ELPM":
            if not ops:
                words = [0x95D8]
            else:
                rd = _avr_reg(ops[0]); ptr = ops[1].upper()
                if ptr not in ("Z", "Z+"):
                    raise AsmError("AVR ELPM needs Z or Z+")
                words = [(0x9006 if ptr == "Z" else 0x9007) | (rd << 4)]
        elif mn in ("XCH", "LAS", "LAC", "LAT"):
            rd = _avr_reg(ops[1]) if ops[0].upper() == "Z" else _avr_reg(ops[0])
            words = [{"XCH": 0x9204, "LAS": 0x9205,
                      "LAC": 0x9206, "LAT": 0x9207}[mn] | (rd << 4)]
        elif mn in ("BRBS", "BRBC"):
            bit = val(ops[0]) & 7
            off = (val(ops[1]) - (pc + 2)) // 2
            if not -64 <= off <= 63:
                raise AsmError("AVR branch out of range")
            base = 0xF000 if mn == "BRBS" else 0xF400
            words = [base | ((off & 0x7F) << 3) | bit]
        elif mn in ("JMP", "CALL"):
            word_target = (val(ops[0]) >> 1) & 0x3FFFFF
            words = [(0x940C if mn == "JMP" else 0x940E) |
                     (((word_target >> 17) & 0x1F) << 4) |
                     ((word_target >> 16) & 1),
                     word_target & 0xFFFF]
        elif mn == "IJMP":
            words = [0x9409]
        elif mn == "ICALL":
            words = [0x9509]
        elif mn == "TST":
            rd = _avr_reg(ops[0])
            words = [rr(0x2000, rd, rd)]
        elif mn == "LSL":
            rd = _avr_reg(ops[0])
            words = [rr(0x0C00, rd, rd)]
        elif mn == "ROL":
            rd = _avr_reg(ops[0])
            words = [rr(0x1C00, rd, rd)]
        elif mn == "SER":
            rd = _avr_reg(ops[0])
            words = [0xEF0F | ((rd - 16) << 4)]
        elif mn == "CLR":
            rd = _avr_reg(ops[0])
            words = [rr(0x2400, rd, rd)]
        elif mn in ("RJMP", "RCALL"):
            off = (val(ops[0]) - (pc + 2)) // 2
            words = [({"RJMP": 0xC000, "RCALL": 0xD000}[mn]) | (off & 0xFFF)]
        elif mn in _BR:
            bit, is_set = _BR[mn]
            off = (val(ops[0]) - (pc + 2)) // 2
            if not -64 <= off <= 63:
                raise AsmError("AVR branch out of range")
            base = 0xF000 if is_set else 0xF400
            words = [base | ((off & 0x7F) << 3) | bit]
        elif mn == "PUSH":
            words = [0x920F | (_avr_reg(ops[0]) << 4)]
        elif mn == "POP":
            words = [0x900F | (_avr_reg(ops[0]) << 4)]
        elif mn == "LD":
            rd = _avr_reg(ops[0]); ptr = ops[1].upper()
            if ptr not in _AVR_LD_PTR:
                raise AsmError("bad AVR LD pointer %r" % ptr)
            words = [_AVR_LD_PTR[ptr] | (rd << 4)]
        elif mn == "ST":
            ptr = ops[0].upper(); rr_ = _avr_reg(ops[1])
            if ptr not in _AVR_ST_PTR:
                raise AsmError("bad AVR ST pointer %r" % ptr)
            words = [_AVR_ST_PTR[ptr] | (rr_ << 4)]
        elif mn in ("LDS", "STS"):
            rd = _avr_reg(ops[0] if mn == "LDS" else ops[1])
            addr = val(ops[1] if mn == "LDS" else ops[0])
            words = [(0x9000 if mn == "LDS" else 0x9200) | (rd << 4),
                     addr & 0xFFFF]
        else:
            raise AsmError("unknown AVR instruction %s" % mn)
        return b"".join(w.to_bytes(2, "little") for w in words)


class EmuAVR:
    SENTINEL = 0xFFFFFFF0

    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def run(self, start: int, max_steps: int = 200000) -> int:
        r = [0] * 32
        sp = 0xFFFF
        pc = start & 0xFFFFFFFF
        z = c = n = v = h = t = i = 0
        io = bytearray(64)

        def setnz(value: int) -> None:
            nonlocal z, n
            value &= 0xFF
            z = int(value == 0)
            n = (value >> 7) & 1

        def push16(v: int) -> None:
            nonlocal sp
            _write_mem(self.mem, sp, (v & 0xFF).to_bytes(1, "little"))
            sp = (sp - 1) & 0xFFFF
            _write_mem(self.mem, sp, ((v >> 8) & 0xFF).to_bytes(1, "little"))
            sp = (sp - 1) & 0xFFFF

        def pop16() -> int:
            nonlocal sp
            sp = (sp + 1) & 0xFFFF
            hi = _read_mem(self.mem, sp, 1, "little")
            sp = (sp + 1) & 0xFFFF
            lo = _read_mem(self.mem, sp, 1, "little")
            return (hi << 8) | lo

        def skip_next() -> None:
            nonlocal pc
            nxt = _read_mem(self.mem, pc, 2, "little")
            step = 4 if (nxt & 0xFE0C) == 0x940C else 2
            pc = (pc + step) & 0xFFFFFFFF

        for _ in range(max_steps):
            if pc == self.SENTINEL:
                return r[24]
            instr = _read_mem(self.mem, pc, 2, "little")
            pc = (pc + 2) & 0xFFFFFFFF
            if instr == 0:
                continue
            if instr == 0x9508:
                if sp == 0xFFFF:
                    return r[24]
                pc = pop16()
                continue
            if (instr & 0xFF00) in (0x9600, 0x9700):   # ADIW/SBIW
                pair = 24 + 2 * ((instr >> 4) & 3)
                k = ((instr >> 2) & 0x30) | (instr & 0x0F)
                old = r[pair] | (r[pair + 1] << 8)
                if (instr & 0xFF00) == 0x9600:
                    value = old + k
                    c = int(value > 0xFFFF)
                    v = int((~(old >> 15) & 1) & ((value >> 15) & 1))
                else:
                    value = old - k
                    c = int(old < k)
                    v = int(((old >> 15) & 1) & (~(value >> 15) & 1))
                value &= 0xFFFF
                r[pair] = value & 0xFF
                r[pair + 1] = (value >> 8) & 0xFF
                z = int(value == 0)
                n = (value >> 15) & 1
                continue
            if (instr & 0xF800) in (0xB000, 0xB800):   # IN/OUT
                a = ((instr >> 5) & 0x30) | (instr & 0x0F)
                rd = (instr >> 4) & 0x1F
                if (instr & 0xF800) == 0xB000:
                    r[rd] = io[a]
                else:
                    io[a] = r[rd] & 0xFF
                continue
            if instr == 0x95C8:                      # LPM
                addr = (r[30] | (r[31] << 8)) & 0xFFFF
                r[0] = _read_mem(self.mem, addr, 1, "little")
                continue
            if (instr & 0xFE0F) in (0x9004, 0x9005):  # LPM Rd,Z / Z+
                rd = (instr >> 4) & 0x1F
                addr = (r[30] | (r[31] << 8)) & 0xFFFF
                r[rd] = _read_mem(self.mem, addr, 1, "little")
                if (instr & 0xFE0F) == 0x9005:
                    addr = (addr + 1) & 0xFFFF
                    r[30] = addr & 0xFF
                    r[31] = (addr >> 8) & 0xFF
                continue
            if (instr & 0xFE0C) == 0x940C:            # JMP/CALL
                low = _read_mem(self.mem, pc, 2, "little")
                pc = (pc + 2) & 0xFFFFFFFF
                word_target = ((((instr >> 4) & 0x1F) << 17) |
                               ((instr & 1) << 16) | low)
                target = (word_target << 1) & 0xFFFFFFFF
                if instr & 0x0002:
                    push16(pc)
                pc = target
                continue
            if instr in (0x9409, 0x9509):             # IJMP/ICALL
                low = r[30] | (r[31] << 8)
                if instr == 0x9509:
                    push16(pc)
                pc = (low << 1) & 0xFFFFFFFF
                continue
            if (instr & 0xF000) == 0xE000:
                rd = ((instr >> 4) & 0x0F) + 16
                k = ((instr >> 4) & 0xF0) | (instr & 0x0F)
                r[rd] = k
            elif (instr & 0xFC00) == 0x2C00:
                rd = (instr >> 4) & 0x1F
                rs = (instr & 0x0F) | ((instr >> 5) & 0x10)
                r[rd] = r[rs]
            elif (instr & 0xFC00) in _ALU.values():
                base = instr & 0xFC00
                rd = (instr >> 4) & 0x1F
                rs = (instr & 0x0F) | ((instr >> 5) & 0x10)
                a, b = r[rd], r[rs]
                if base in (0x0C00, 0x1C00):
                    cin = c if base == 0x1C00 else 0
                    total = a + b + cin
                    h = int(((a & 0xF) + (b & 0xF) + cin) > 0xF)
                    c = int(total > 0xFF); setnz(total)
                    v = int((~(a ^ b) & (a ^ total) & 0x80) != 0)
                    r[rd] = total & 0xFF
                elif base in (0x1800, 0x0800):
                    cin = (1 - c) if base == 0x0800 else 0
                    borrow = b + cin
                    res = (a - borrow) & 0xFF
                    h = int((a & 0xF) < ((b & 0xF) + cin))
                    c = int(a < borrow)
                    v = int(((a ^ b) & (a ^ res) & 0x80) != 0)
                    setnz(res); r[rd] = res
                elif base == 0x2000:
                    r[rd] = a & b; setnz(r[rd]); v = 0
                elif base == 0x2800:
                    r[rd] = a | b; setnz(r[rd]); v = 0
                elif base == 0x2400:
                    r[rd] = a ^ b; setnz(r[rd]); v = 0
                else:
                    res = (a - b) & 0xFF
                    c = int(a < b); v = int(((a ^ b) & (a ^ res) & 0x80) != 0)
                    setnz(res)
            elif (instr & 0xF000) in (0x3000, 0x4000, 0x5000,
                                      0x6000, 0x7000):
                base = instr & 0xF000
                rd = ((instr >> 4) & 0x0F) + 16
                k = ((instr >> 4) & 0xF0) | (instr & 0x0F)
                a = r[rd]
                if base == 0x5000:              # SUBI
                    res = (a - k) & 0xFF
                    h = int((a & 0xF) < (k & 0xF))
                    c = int(a < k)
                    v = int(((a ^ k) & (a ^ res) & 0x80) != 0)
                    setnz(res); r[rd] = res
                elif base == 0x4000:            # SBCI
                    cin = 1 - c
                    borrow = k + cin
                    res = (a - borrow) & 0xFF
                    h = int((a & 0xF) < ((k & 0xF) + cin))
                    c = int(a < borrow)
                    v = int(((a ^ k) & (a ^ res) & 0x80) != 0)
                    setnz(res); r[rd] = res
                elif base == 0x3000:            # CPI
                    res = (a - k) & 0xFF
                    h = int((a & 0xF) < (k & 0xF))
                    c = int(a < k)
                    v = int(((a ^ k) & (a ^ res) & 0x80) != 0)
                    setnz(res)
                elif base == 0x6000:            # ORI
                    r[rd] = a | k; v = 0; setnz(r[rd])
                else:                           # ANDI
                    r[rd] = a & k; v = 0; setnz(r[rd])
            elif (instr & 0xFC00) == 0x9C00:    # MUL
                rd = (instr >> 4) & 0x1F
                rs = (instr & 0x0F) | ((instr >> 5) & 0x10)
                product = r[rd] * r[rs]
                r[1] = (product >> 8) & 0xFF
                r[0] = product & 0xFF
                z = int(product == 0)
                c = (product >> 15) & 1
            elif instr == 0x9478:
                i = 1
            elif instr == 0x94F8:
                i = 0
            elif instr == 0x9518:
                i = 1
                if sp == 0xFFFF:
                    return r[24]
                pc = pop16()
            elif instr in (0x9588, 0x95A8, 0x95E8):
                pass
            elif instr == 0x9598:
                return r[24]
            elif instr in (0x9419, 0x9519):
                low = r[30] | (r[31] << 8)
                if instr == 0x9519:
                    push16(pc)
                pc = (low << 1) & 0xFFFFFFFF
            elif instr == 0x95D8 or (instr & 0xFE0F) in (0x9006, 0x9007):
                rd = 0 if instr == 0x95D8 else (instr >> 4) & 0x1F
                addr = (r[30] | (r[31] << 8)) & 0xFFFF
                r[rd] = _read_mem(self.mem, addr, 1, "little")
                if instr != 0x95D8 and (instr & 0xFE0F) == 0x9007:
                    addr = (addr + 1) & 0xFFFF
                    r[30] = addr & 0xFF
                    r[31] = (addr >> 8) & 0xFF
            elif (instr & 0xFF88) in (0x9408, 0x9488):
                bit = (instr >> 4) & 7
                on = 1 if (instr & 0x0080) == 0 else 0
                if bit == 0:
                    c = on
                elif bit == 1:
                    z = on
                elif bit == 2:
                    n = on
                elif bit == 3:
                    v = on
                elif bit == 5:
                    h = on
                elif bit == 6:
                    t = on
                elif bit == 7:
                    i = on
            elif (instr & 0xFE00) == 0x9400:
                rd = (instr >> 4) & 0x1F
                low = instr & 0x000F
                if low == 3:
                    r[rd] = (r[rd] + 1) & 0xFF; setnz(r[rd])
                    v = int(r[rd] == 0x80)
                elif low == 0x0A:
                    r[rd] = (r[rd] - 1) & 0xFF; setnz(r[rd])
                    v = int(r[rd] == 0x7F)
                elif low == 0:                  # COM
                    r[rd] = (~r[rd]) & 0xFF
                    setnz(r[rd]); c = 1; v = 0
                elif low == 1:                  # NEG
                    value = (-r[rd]) & 0xFF
                    r[rd] = value
                    setnz(value)
                    h = int((value & 0x0F) != 0)
                    c = int(value != 0)
                    v = int(value == 0x80)
                elif low == 2:                  # SWAP
                    r[rd] = ((r[rd] << 4) | (r[rd] >> 4)) & 0xFF
                elif low in (5, 6, 7):          # ASR/LSR/ROR
                    value = r[rd]
                    carry_in = c
                    if low == 5:
                        c = value & 1
                        value = ((value >> 1) | (value & 0x80)) & 0xFF
                    elif low == 6:
                        c = value & 1
                        value = (value >> 1) & 0xFF
                    else:
                        c = value & 1
                        value = ((value >> 1) | (carry_in << 7)) & 0xFF
                    r[rd] = value
                    setnz(value)
                    v = int(n ^ c)
            elif (instr & 0xF000) == 0xC000:
                off = instr & 0xFFF
                if off & 0x800:
                    off -= 0x1000
                pc = (pc + (off << 1)) & 0xFFFFFFFF
            elif (instr & 0xF000) == 0xD000:
                off = instr & 0xFFF
                if off & 0x800:
                    off -= 0x1000
                push16(pc)
                pc = (pc + (off << 1)) & 0xFFFFFFFF
            elif (instr & 0xFC00) in (0xF000, 0xF400):
                bit = instr & 7
                flags = (c, z, n, v, n ^ v, h, t, i)
                cond = bool(flags[bit])
                if (instr & 0x0400) == 0x0400:
                    cond = not cond
                if cond:
                    off = (instr >> 3) & 0x7F
                    if off & 0x40:
                        off -= 0x80
                    pc = (pc + (off << 1)) & 0xFFFFFFFF
            elif (instr & 0xFE0F) == 0x920F:
                push16(r[(instr >> 4) & 0x1F])
            elif (instr & 0xFE0F) == 0x900F:
                r[(instr >> 4) & 0x1F] = pop16() & 0xFF
            elif (instr & 0xFF00) == 0x0100:       # MOVW
                rd = ((instr >> 4) & 0x0F) * 2
                rs = (instr & 0x0F) * 2
                r[rd] = r[rs]
                r[rd + 1] = r[rs + 1]
            elif (instr & 0xFE0F) in _AVR_LD_DECODE:
                rd = (instr >> 4) & 0x1F
                ptr, delta = _AVR_LD_DECODE[instr & 0xFE0F]
                addr = (r[ptr] | (r[ptr + 1] << 8)) & 0xFFFF
                if delta < 0:
                    addr = (addr - 1) & 0xFFFF
                    r[ptr] = addr & 0xFF
                    r[ptr + 1] = (addr >> 8) & 0xFF
                r[rd] = _read_mem(self.mem, addr, 1, "little")
                if delta > 0:
                    addr = (addr + 1) & 0xFFFF
                    r[ptr] = addr & 0xFF
                    r[ptr + 1] = (addr >> 8) & 0xFF
            elif (instr & 0xFE0F) in _AVR_ST_DECODE:
                rd = (instr >> 4) & 0x1F
                ptr, delta = _AVR_ST_DECODE[instr & 0xFE0F]
                addr = (r[ptr] | (r[ptr + 1] << 8)) & 0xFFFF
                if delta < 0:
                    addr = (addr - 1) & 0xFFFF
                    r[ptr] = addr & 0xFF
                    r[ptr + 1] = (addr >> 8) & 0xFF
                _write_mem(self.mem, addr, bytes([r[rd] & 0xFF]))
                if delta > 0:
                    addr = (addr + 1) & 0xFFFF
                    r[ptr] = addr & 0xFF
                    r[ptr + 1] = (addr >> 8) & 0xFF
            elif (instr & 0xFE0F) in (0x9000, 0x9200):
                addr = _read_mem(self.mem, pc, 2, "little")
                pc = (pc + 2) & 0xFFFFFFFF
                rd = (instr >> 4) & 0x1F
                if (instr & 0xFE0F) == 0x9000:
                    r[rd] = _read_mem(self.mem, addr, 1, "little")
                else:
                    _write_mem(self.mem, addr, bytes([r[rd] & 0xFF]))
            elif (instr & 0xFC00) == 0x1000:        # CPSE
                rd = (instr >> 4) & 0x1F
                rs = (instr & 0x0F) | ((instr >> 5) & 0x10)
                if r[rd] == r[rs]:
                    skip_next()
            elif (instr & 0xFE00) in (0xFC00, 0xFE00):
                rd = (instr >> 4) & 0x1F
                bit = instr & 7
                value = (r[rd] >> bit) & 1
                if (instr & 0x0200) == 0:
                    take = not value
                else:
                    take = bool(value)
                if take:
                    skip_next()
            elif (instr & 0xFF00) in (0x9900, 0x9B00):
                a = (instr >> 3) & 0x1F
                bit = instr & 7
                value = (io[a] >> bit) & 1
                if (instr & 0x0200) == 0:
                    take = not value
                else:
                    take = bool(value)
                if take:
                    skip_next()
            elif (instr & 0xFF00) in (0x9800, 0x9A00):
                a = (instr >> 3) & 0x1F
                bit = instr & 7
                if (instr & 0x0200):
                    io[a] |= 1 << bit
                else:
                    io[a] &= ~(1 << bit) & 0xFF
            elif (instr & 0xFE00) in (0xF800, 0xFA00):
                rd = (instr >> 4) & 0x1F
                bit = instr & 7
                if (instr & 0x0200) == 0:            # BLD
                    if t:
                        r[rd] |= 1 << bit
                    else:
                        r[rd] &= ~(1 << bit) & 0xFF
                else:                                 # BST
                    t = (r[rd] >> bit) & 1
            elif (instr & 0xD000) == 0x8000:          # LDD/STD
                rd = (instr >> 4) & 0x1F
                q = ((instr >> 7) & 0x38) | (instr & 7)
                base_reg = 28 if (instr & 8) else 30
                addr = (r[base_reg] | (r[base_reg + 1] << 8)) + q
                if (instr & 0x0200) == 0:
                    r[rd] = _read_mem(self.mem, addr & 0xFFFF, 1, "little")
                else:
                    _write_mem(self.mem, addr & 0xFFFF, bytes([r[rd] & 0xFF]))
            elif (instr & 0xFF00) in (0x0200, 0x0300):  # MULS/FMUL family
                rd = ((instr >> 4) & 0xF) + 16
                rs = (instr & 0xF) + 16
                a = r[rd] - 256 if r[rd] & 0x80 else r[rd]
                b = r[rs] - 256 if r[rs] & 0x80 else r[rs]
                kind = instr & 0x0388
                if kind == 0x0200:
                    product = (a * b) & 0xFFFF
                elif kind == 0x0300:
                    product = ((a * b) & 0xFFFF)
                else:
                    product = ((a * b) << 1) & 0xFFFF
                r[1] = (product >> 8) & 0xFF
                r[0] = product & 0xFF
                z = int(product == 0)
                c = (product >> 15) & 1
            elif (instr & 0xFE0F) in (0x9204, 0x9205, 0x9206, 0x9207):
                rd = (instr >> 4) & 0x1F
                addr = (r[30] | (r[31] << 8)) & 0xFFFF
                value = _read_mem(self.mem, addr, 1, "little")
                if (instr & 0xFE0F) == 0x9204:        # XCH
                    _write_mem(self.mem, addr, bytes([r[rd] & 0xFF]))
                    r[rd] = value
                elif (instr & 0xFE0F) == 0x9205:      # LAS
                    _write_mem(self.mem, addr, bytes([(value | r[rd]) & 0xFF]))
                    r[rd] = value
                elif (instr & 0xFE0F) == 0x9206:      # LAC
                    _write_mem(self.mem, addr,
                               bytes([(value & ~r[rd]) & 0xFF]))
                    r[rd] = value
                else:                                 # LAT
                    _write_mem(self.mem, addr, bytes([(value ^ r[rd]) & 0xFF]))
                    r[rd] = value
            else:
                raise AsmError("unsupported AVR instruction %04X" % instr)
        raise AsmError("AVR emulator step limit")
