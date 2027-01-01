# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""ppc backend for the SOPHIE inline assembler."""
from __future__ import annotations

import re

from .common import AsmError, Assembler, _int_value, _read_mem, _write_mem

# ---------------------------------------------------------------------------
# PowerPC
# ---------------------------------------------------------------------------

_PPC_REGS = {"R%d" % i: i for i in range(32)}
_PPC_SENTINEL = 0xFFFFFFF0
_PPC_BCC = {"BEQ": (12, 2), "BNE": (4, 2), "BLT": (12, 0),
            "BGT": (12, 1), "BLE": (4, 1), "BGE": (4, 0)}


def _ppc_reg(name: str) -> int:
    r = _PPC_REGS.get(name.strip().upper().lstrip("%"))
    if r is None:
        raise AsmError("bad PowerPC register %r" % name)
    return r


class AsmPPC(Assembler):
    endian = "big"

    def _size(self, mn: str, ops: list[str]) -> int:
        if mn in ("NOP", "BLR"):
            return 4
        if mn in ("LI", "LIS", "MR", "ADD", "ADDC", "ADDE", "SUB",
                  "SUBF", "SUBFC", "SUBFE", "NEG", "NOT", "MULLW",
                  "MULHW", "DIVW", "DIVWU", "AND", "OR", "XOR", "NAND",
                  "NOR", "ANDC", "ORC", "EQV", "SLW", "SRW", "SRAW",
                  "ADDI", "ADDIS", "ADDIC", "ADDIC.", "ORI", "ORIS",
                  "XORI", "XORIS", "ANDI.", "ANDIS.", "LWZ", "STW",
                  "LBZ", "LHZ", "LHA", "STB", "STH", "B", "BL", "BLR",
                  "BCTR", "BCTRL", "CMPWI", "CMPW", "CMPLI", "CMPL",
                  "MTLR", "MFLR", "MTCTR", "MFCTR", "SLWI", "SRWI",
                  "SRAWI"):
            return 4
        if mn in _PPC_BCC:
            return 4
        raise AsmError("unknown PowerPC instruction %s" % mn)

    def _mem(self, spec: str, labels: dict) -> tuple[int, int]:
        m = re.fullmatch(r"(.+)\(\s*(%?R\d+)\s*\)", spec.strip(), re.I)
        if not m:
            raise AsmError("bad PowerPC memory operand %r" % spec)
        return _ppc_reg(m.group(2)), _int_value(m.group(1), labels) & 0xFFFF

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict) -> bytes:
        def val(x: str) -> int:
            return _int_value(x, labels)

        if mn == "NOP":
            word = 0x60000000
        elif mn == "BLR":
            word = 0x4E800020
        elif mn in ("LI", "LIS"):
            word = (0x3C000000 if mn == "LIS" else 0x38000000) | \
                (_ppc_reg(ops[0]) << 21) | (val(ops[1]) & 0xFFFF)
        elif mn == "MR":
            rs = _ppc_reg(ops[1])
            word = 0x7C000378 | (rs << 21) | \
                (_ppc_reg(ops[0]) << 16) | (rs << 11)
        elif mn == "ADD":
            word = 0x7C000214 | (_ppc_reg(ops[0]) << 21) | \
                (_ppc_reg(ops[1]) << 16) | (_ppc_reg(ops[2]) << 11)
        elif mn in ("SUB", "SUBF"):
            if mn == "SUB":
                rd, ra, rb = _ppc_reg(ops[0]), _ppc_reg(ops[2]), \
                    _ppc_reg(ops[1])
            else:
                rd, ra, rb = _ppc_reg(ops[0]), _ppc_reg(ops[1]), \
                    _ppc_reg(ops[2])
            word = 0x7C000050 | (rd << 21) | (ra << 16) | (rb << 11)
        elif mn in ("ADDI", "ADDIS"):
            word = (0x3C000000 if mn == "ADDIS" else 0x38000000) | \
                (_ppc_reg(ops[0]) << 21) | (_ppc_reg(ops[1]) << 16) | \
                (val(ops[2]) & 0xFFFF)
        elif mn == "ORI":
            word = 0x60000000 | (_ppc_reg(ops[1]) << 21) | \
                (_ppc_reg(ops[0]) << 16) | (val(ops[2]) & 0xFFFF)
        elif mn in ("LWZ", "STW"):
            rd = _ppc_reg(ops[0])
            ra, off = self._mem(ops[1], labels)
            word = (0x80000000 if mn == "LWZ" else 0x90000000) | \
                (rd << 21) | (ra << 16) | off
        elif mn in ("B", "BL"):
            off = (val(ops[0]) - pc) & 0x3FFFFFC
            word = 0x48000000 | off | (1 if mn == "BL" else 0)
        elif mn in _PPC_BCC:
            bo, bi = _PPC_BCC[mn]
            off = (val(ops[0]) - pc) & 0xFFFC
            word = 0x40000000 | (bo << 21) | (bi << 16) | off
        elif mn == "CMPWI":
            word = 0x2C000000 | (_ppc_reg(ops[0]) << 16) | (val(ops[1]) & 0xFFFF)
        elif mn == "CMPW":
            word = 0x7C000000 | (_ppc_reg(ops[0]) << 16) | \
                (_ppc_reg(ops[1]) << 11)
        elif mn == "MTLR":
            word = 0x7C0803A6 | (_ppc_reg(ops[0]) << 21)
        elif mn == "MFLR":
            word = 0x7C0802A6 | (_ppc_reg(ops[0]) << 21)
        elif mn == "MTCTR":
            word = 0x7C0903A6 | (_ppc_reg(ops[0]) << 21)
        elif mn == "MFCTR":
            word = 0x7C0902A6 | (_ppc_reg(ops[0]) << 21)
        elif mn in ("ADDIC", "ADDIC."):
            word = (0x34000000 if mn == "ADDIC." else 0x30000000) | \
                (_ppc_reg(ops[0]) << 21) | (_ppc_reg(ops[1]) << 16) | \
                (val(ops[2]) & 0xFFFF)
        elif mn in ("ORIS", "XORI", "XORIS", "ANDI.", "ANDIS."):
            base = {"ORIS": 0x64000000, "XORI": 0x68000000,
                    "XORIS": 0x6C000000, "ANDI.": 0x70000000,
                    "ANDIS.": 0x74000000}[mn]
            word = base | (_ppc_reg(ops[1]) << 21) | \
                (_ppc_reg(ops[0]) << 16) | (val(ops[2]) & 0xFFFF)
        elif mn in ("ADD", "ADDC", "ADDE", "SUB", "SUBF", "SUBFC",
                    "SUBFE"):
            if mn in ("SUB", "SUBF", "SUBFC", "SUBFE"):
                rd, ra, rb = _ppc_reg(ops[0]), _ppc_reg(ops[2]), \
                    _ppc_reg(ops[1])
                xo = {"SUB": 40, "SUBF": 40, "SUBFC": 8,
                      "SUBFE": 136}[mn]
            else:
                rd, ra, rb = _ppc_reg(ops[0]), _ppc_reg(ops[1]), \
                    _ppc_reg(ops[2])
                xo = {"ADD": 266, "ADDC": 10, "ADDE": 138}[mn]
            word = 0x7C000000 | (rd << 21) | (ra << 16) | (rb << 11) | \
                (xo << 1)
        elif mn == "NEG":
            word = 0x7C0000D0 | (_ppc_reg(ops[0]) << 21) | \
                (_ppc_reg(ops[1]) << 16)
        elif mn == "NOT":
            rs = _ppc_reg(ops[1])
            word = 0x7C0000F8 | (rs << 21) | (_ppc_reg(ops[0]) << 16) | \
                (rs << 11)
        elif mn in ("MULLW", "MULHW", "DIVW", "DIVWU"):
            xo = {"MULLW": 235, "MULHW": 75, "DIVW": 491,
                  "DIVWU": 459}[mn]
            word = 0x7C000000 | (_ppc_reg(ops[0]) << 21) | \
                (_ppc_reg(ops[1]) << 16) | (_ppc_reg(ops[2]) << 11) | \
                (xo << 1)
        elif mn in ("AND", "OR", "XOR", "NAND", "NOR", "ANDC", "ORC",
                    "EQV"):
            rs = _ppc_reg(ops[1])
            ra = _ppc_reg(ops[0])
            rb = _ppc_reg(ops[2])
            xo = {"AND": 28, "OR": 444, "XOR": 316, "NAND": 476,
                  "NOR": 124, "ANDC": 60, "ORC": 412, "EQV": 284}[mn]
            word = 0x7C000000 | (rs << 21) | (ra << 16) | (rb << 11) | \
                (xo << 1)
        elif mn in ("SLW", "SRW", "SRAW"):
            xo = {"SLW": 24, "SRW": 536, "SRAW": 792}[mn]
            word = 0x7C000000 | (_ppc_reg(ops[1]) << 21) | \
                (_ppc_reg(ops[0]) << 16) | (_ppc_reg(ops[2]) << 11) | \
                (xo << 1)
        elif mn in ("SLWI", "SRWI", "SRAWI"):
            rd = _ppc_reg(ops[0])
            ra = _ppc_reg(ops[1])
            sh = val(ops[2]) & 31
            if mn == "SRAWI":
                word = 0x7C000670 | (ra << 21) | (rd << 16) | (sh << 11)
            elif mn == "SLWI":
                word = 0x54000000 | (ra << 21) | (rd << 16) | (sh << 11) | \
                    ((31 - sh) << 1)
            else:
                word = 0x54000000 | (ra << 21) | (rd << 16) | \
                    ((32 - sh) << 11) | ((sh << 6)) | (31 << 1)
        elif mn == "CMPLI":
            word = 0x28000000 | (_ppc_reg(ops[0]) << 16) | \
                (val(ops[1]) & 0xFFFF)
        elif mn == "CMPL":
            word = 0x7C000040 | (_ppc_reg(ops[0]) << 16) | \
                (_ppc_reg(ops[1]) << 11)
        elif mn in ("LBZ", "LHZ", "LHA", "STB", "STH"):
            rd = _ppc_reg(ops[0])
            ra, off = self._mem(ops[1], labels)
            base = {"LBZ": 0x88000000, "LHZ": 0xA0000000,
                    "LHA": 0xA8000000, "STB": 0x98000000,
                    "STH": 0xB0000000}[mn]
            word = base | (rd << 21) | (ra << 16) | off
        elif mn in ("BLR", "BCTR", "BCTRL"):
            word = {"BLR": 0x4E800020, "BCTR": 0x4E800420,
                    "BCTRL": 0x4E800421}[mn]
        else:
            raise AsmError("unknown PowerPC instruction %s" % mn)
        return word.to_bytes(4, "big")



class EmuPPC:
    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def _read(self, addr: int, n: int) -> int:
        return _read_mem(self.mem, addr, n, "big")

    def _write(self, addr: int, n: int, v: int) -> None:
        _write_mem(self.mem, addr, (v & ((1 << (8 * n)) - 1)).to_bytes(n, "big"))

    def run(self, start: int, max_steps: int = 200000) -> int:
        regs = [0] * 32
        pc = start & 0xFFFFFFFF
        lr = _PPC_SENTINEL
        ctr = 0
        lr_stack: list[tuple[int, int]] = []
        cr = [0, 0, 0]          # LT GT EQ
        for _ in range(max_steps):
            if pc == _PPC_SENTINEL:
                return regs[3]
            instr_pc = pc
            instr = self._read(pc, 4)
            pc = (pc + 4) & 0xFFFFFFFF
            if instr == 0x60000000:
                continue
            if instr in (0x4E800020, 0x4E800420, 0x4E800421):
                if lr_stack:
                    ret, old = lr_stack.pop()
                    lr = old
                    pc = ret
                else:
                    pc = lr if instr == 0x4E800020 else ctr
                continue
            top = instr & 0xFC000000
            if top == 0x48000000:
                off = instr & 0x3FFFFFC
                if off & 0x2000000:
                    off -= 0x4000000
                if instr & 1:
                    lr_stack.append((pc, lr))
                    lr = pc
                pc = (instr_pc + off) & 0xFFFFFFFF
                continue
            if top == 0x54000000:
                rs = (instr >> 21) & 31
                ra = (instr >> 16) & 31
                sh = (instr >> 11) & 31
                mb = (instr >> 6) & 31
                me = (instr >> 1) & 31
                v = ((regs[rs] << sh) | (regs[rs] >> (32 - sh))) & \
                    0xFFFFFFFF if sh else regs[rs]
                mask = 0
                for bit in range(32):
                    if (mb <= me and mb <= bit <= me) or \
                            (mb > me and (bit >= mb or bit <= me)):
                        mask |= 1 << (31 - bit)
                regs[ra] = v & mask & 0xFFFFFFFF
                continue
            if top == 0x40000000:
                bo = (instr >> 21) & 0x1F
                bi = (instr >> 16) & 0x1F
                off = instr & 0xFFFC
                if off & 0x8000:
                    off -= 0x10000
                cond = cr[bi] if bi < 3 else 0
                if (bo == 12 and cond) or (bo == 4 and not cond):
                    pc = (instr_pc + off) & 0xFFFFFFFF
                continue
            if top in (0x38000000, 0x3C000000, 0x30000000, 0x34000000):
                rd = (instr >> 21) & 31
                ra = (instr >> 16) & 31
                imm = instr & 0xFFFF
                if imm & 0x8000:
                    imm -= 0x10000
                if top == 0x3C000000:
                    imm <<= 16
                regs[rd] = (regs[ra] + imm) & 0xFFFFFFFF
                continue
            if top in (0x60000000, 0x64000000, 0x68000000, 0x6C000000,
                       0x70000000, 0x74000000):
                rs = (instr >> 21) & 31
                ra = (instr >> 16) & 31
                imm = instr & 0xFFFF
                if top == 0x64000000:
                    imm <<= 16
                    regs[ra] = regs[rs] | imm
                elif top == 0x6C000000:
                    imm <<= 16
                    regs[ra] = regs[rs] ^ imm
                elif top == 0x68000000:
                    regs[ra] = regs[rs] ^ imm
                elif top == 0x74000000:
                    imm <<= 16
                    regs[ra] = regs[rs] & imm
                elif top == 0x70000000:
                    regs[ra] = regs[rs] & imm
                else:
                    regs[ra] = regs[rs] | imm
                continue
            if top in (0x80000000, 0x90000000, 0x88000000, 0xA0000000,
                       0xA8000000, 0x98000000, 0xB0000000):
                rd = (instr >> 21) & 31
                ra = (instr >> 16) & 31
                off = instr & 0xFFFF
                if off & 0x8000:
                    off -= 0x10000
                addr = (regs[ra] + off) & 0xFFFF
                size = {0x80000000: 4, 0x90000000: 4, 0x88000000: 1,
                        0xA0000000: 2, 0xA8000000: 2, 0x98000000: 1,
                        0xB0000000: 2}[top]
                if top in (0x80000000, 0x88000000, 0xA0000000,
                           0xA8000000):
                    value = self._read(addr, size)
                    if top == 0xA8000000 and value & (1 << (size * 8 - 1)):
                        value -= 1 << (size * 8)
                    regs[rd] = value & 0xFFFFFFFF
                else:
                    self._write(addr, size, regs[rd])
                continue
            if top in (0x2C000000, 0x28000000):
                ra = (instr >> 16) & 31
                imm = instr & 0xFFFF
                if top == 0x2C000000 and imm & 0x8000:
                    imm -= 0x10000
                diff = (regs[ra] - imm) if top == 0x2C000000 else \
                    (regs[ra] - imm)
                cr[0] = int(diff < 0)
                cr[1] = int(diff > 0)
                cr[2] = int(diff == 0)
                continue
            if top == 0x7C000000:
                xo = (instr >> 1) & 0x3FF
                if xo == 266:
                    rd = (instr >> 21) & 31
                    ra = (instr >> 16) & 31
                    rb = (instr >> 11) & 31
                    regs[rd] = (regs[ra] + regs[rb]) & 0xFFFFFFFF
                elif xo == 40:
                    rd = (instr >> 21) & 31
                    ra = (instr >> 16) & 31
                    rb = (instr >> 11) & 31
                    regs[rd] = (regs[rb] - regs[ra]) & 0xFFFFFFFF
                elif xo == 444:
                    rs = (instr >> 21) & 31
                    ra = (instr >> 16) & 31
                    rb = (instr >> 11) & 31
                    regs[ra] = regs[rs] | regs[rb]
                elif xo == 467:
                    rs = (instr >> 21) & 31
                    spr = ((instr >> 16) & 0x1F) | \
                        (((instr >> 11) & 0x1F) << 5)
                    if spr == 8:
                        lr = regs[rs]
                elif xo == 0:
                    ra = (instr >> 16) & 31
                    rb = (instr >> 11) & 31
                    diff = regs[ra] - regs[rb]
                    cr[0] = int(diff < 0)
                    cr[1] = int(diff > 0)
                    cr[2] = int(diff == 0)
                elif xo == 32:
                    ra = (instr >> 16) & 31
                    rb = (instr >> 11) & 31
                    diff = regs[ra] - regs[rb]
                    cr[0] = int(diff < 0)
                    cr[1] = int(diff > 0)
                    cr[2] = int(diff == 0)
                elif xo in (10, 138):
                    rd = (instr >> 21) & 31
                    ra = (instr >> 16) & 31
                    rb = (instr >> 11) & 31
                    regs[rd] = (regs[ra] + regs[rb]) & 0xFFFFFFFF
                elif xo in (8, 136):
                    rd = (instr >> 21) & 31
                    ra = (instr >> 16) & 31
                    rb = (instr >> 11) & 31
                    regs[rd] = (regs[rb] - regs[ra]) & 0xFFFFFFFF
                elif xo == 104:
                    rd = (instr >> 21) & 31
                    ra = (instr >> 16) & 31
                    regs[rd] = (-regs[ra]) & 0xFFFFFFFF
                elif xo in (235, 75):
                    rd = (instr >> 21) & 31
                    ra = (instr >> 16) & 31
                    rb = (instr >> 11) & 31
                    if xo == 235:
                        regs[rd] = (regs[ra] * regs[rb]) & 0xFFFFFFFF
                    else:
                        a = regs[ra] - (1 << 32) if regs[ra] & 0x80000000 \
                            else regs[ra]
                        b = regs[rb] - (1 << 32) if regs[rb] & 0x80000000 \
                            else regs[rb]
                        regs[rd] = ((a * b) >> 32) & 0xFFFFFFFF
                elif xo in (491, 459):
                    rd = (instr >> 21) & 31
                    ra = (instr >> 16) & 31
                    rb = (instr >> 11) & 31
                    if regs[rb] == 0:
                        regs[rd] = 0
                    elif xo == 491:
                        a = regs[ra] - (1 << 32) if regs[ra] & 0x80000000 \
                            else regs[ra]
                        b = regs[rb] - (1 << 32) if regs[rb] & 0x80000000 \
                            else regs[rb]
                        q = abs(a) // abs(b)
                        if (a < 0) != (b < 0):
                            q = -q
                        regs[rd] = q & 0xFFFFFFFF
                    else:
                        regs[rd] = regs[ra] // regs[rb]
                elif xo in (28, 444, 316, 476, 124, 60, 412, 284):
                    rs = (instr >> 21) & 31
                    ra = (instr >> 16) & 31
                    rb = (instr >> 11) & 31
                    if xo == 28:
                        regs[ra] = regs[rs] & regs[rb]
                    elif xo == 444:
                        regs[ra] = regs[rs] | regs[rb]
                    elif xo == 316:
                        regs[ra] = regs[rs] ^ regs[rb]
                    elif xo == 476:
                        regs[ra] = ~(regs[rs] & regs[rb]) & 0xFFFFFFFF
                    elif xo == 124:
                        regs[ra] = ~(regs[rs] | regs[rb]) & 0xFFFFFFFF
                    elif xo == 60:
                        regs[ra] = regs[rs] & ~regs[rb] & 0xFFFFFFFF
                    elif xo == 412:
                        regs[ra] = regs[rs] | ~regs[rb] & 0xFFFFFFFF
                    else:
                        regs[ra] = ~(regs[rs] ^ regs[rb]) & 0xFFFFFFFF
                elif xo == 824:
                    rs = (instr >> 21) & 31
                    ra = (instr >> 16) & 31
                    sh = (instr >> 11) & 31
                    a = regs[rs] - (1 << 32) if regs[rs] & 0x80000000 \
                        else regs[rs]
                    regs[ra] = (a >> sh) & 0xFFFFFFFF
                elif xo in (24, 536, 792):
                    source = (instr >> 21) & 31
                    rd = (instr >> 16) & 31
                    rb = (instr >> 11) & 31
                    sh = regs[rb] & 31
                    if xo == 24:
                        regs[rd] = (regs[source] << sh) & 0xFFFFFFFF
                    elif xo == 536:
                        regs[rd] = regs[source] >> sh
                    else:
                        a = regs[source] - (1 << 32) \
                            if regs[source] & 0x80000000 else regs[source]
                        regs[rd] = (a >> sh) & 0xFFFFFFFF
                elif xo == 339:
                    rd = (instr >> 21) & 31
                    spr = ((instr >> 16) & 0x1F) | \
                        (((instr >> 11) & 0x1F) << 5)
                    regs[rd] = lr if spr == 8 else ctr
                elif xo == 467:
                    rs = (instr >> 21) & 31
                    spr = ((instr >> 16) & 0x1F) | \
                        (((instr >> 11) & 0x1F) << 5)
                    if spr == 8:
                        lr = regs[rs]
                    elif spr == 9:
                        ctr = regs[rs]
                else:
                    raise AsmError("unsupported PowerPC instruction %08X" % instr)
                continue
            raise AsmError("unsupported PowerPC instruction %08X" % instr)
        raise AsmError("PowerPC emulator step limit")
