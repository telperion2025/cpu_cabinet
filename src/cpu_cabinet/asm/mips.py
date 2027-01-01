# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""MIPS32 assembler and emulator subset."""
from __future__ import annotations

from .common import AsmError, Assembler, _read_mem, _write_mem

_MIPS = {("R%d" % i): i for i in range(32)}
_MIPS.update({
    "$0": 0, "$ZERO": 0, "$AT": 1, "$V0": 2, "$V1": 3,
    "$A0": 4, "$A1": 5, "$A2": 6, "$A3": 7,
    "$T0": 8, "$T1": 9, "$T2": 10, "$T3": 11, "$T4": 12,
    "$T5": 13, "$T6": 14, "$T7": 15, "$S0": 16, "$S1": 17,
    "$S2": 18, "$S3": 19, "$S4": 20, "$S5": 21, "$S6": 22,
    "$S7": 23, "$T8": 24, "$T9": 25, "$K0": 26, "$K1": 27,
    "$GP": 28, "$SP": 29, "$FP": 30, "$S8": 30, "$RA": 31,
})
_R_OPS = {"ADD": 0x20, "ADDU": 0x21, "SUB": 0x22, "SUBU": 0x23,
          "AND": 0x24, "OR": 0x25, "XOR": 0x26, "NOR": 0x27,
          "SLT": 0x2A, "SLTU": 0x2B, "MOVZ": 0x0A, "MOVN": 0x0B}
_I_OPS = {"ADDI": 0x08, "ADDIU": 0x09, "SLTI": 0x0A, "SLTIU": 0x0B,
          "ANDI": 0x0C, "ORI": 0x0D, "XORI": 0x0E}
_MEM_OPS = {"LB": (0x20, 1, True), "LBU": (0x24, 1, False),
            "LH": (0x21, 2, True), "LHU": (0x25, 2, False),
            "LW": (0x23, 4, False), "SB": (0x28, 1, False),
            "SH": (0x29, 2, False), "SW": (0x2B, 4, False)}


def _mips(name: str) -> int:
    r = _MIPS.get(name.strip().upper())
    if r is None:
        raise AsmError("bad MIPS register %r" % name)
    return r


def _r(funct: int, rs: int, rt: int, rd: int, sh: int = 0) -> int:
    return (rs << 21) | (rt << 16) | (rd << 11) | (sh << 6) | funct


def _i(op: int, rs: int, rt: int, imm: int) -> int:
    return (op << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF)


def _j(op: int, target: int) -> int:
    return (op << 26) | ((target >> 2) & 0x3FFFFFF)


class AsmMIPS(Assembler):
    def _size(self, mn: str, ops: list[str]) -> int:
        if mn == "LI":
            return 4 if -32768 <= int(ops[1], 0) <= 32767 else 8
        if mn in ("MOVE", "NOP", "RET", "SYSCALL", "BREAK", "SYNC"):
            return 4
        if mn in _R_OPS or mn in _I_OPS or mn in _MEM_OPS or mn in (
                "SLL", "SRL", "SRA", "SLLV", "SRLV", "SRAV",
                "JR", "JALR", "LUI", "BEQ", "BNE", "BLEZ", "BGTZ",
                "B", "J", "JAL", "MULT", "MULTU", "DIV", "DIVU",
                "MFHI", "MFLO", "MTHI", "MTLO"):
            return 4
        raise AsmError("unknown MIPS instruction %s" % mn)

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        def val(x: str) -> int:
            s = x.strip()
            if s.upper() in labels:
                return labels[s.upper()]
            if s.startswith("$"):
                return int(s[1:], 16)
            return int(s, 0)

        def mem(spec: str) -> tuple[int, int]:
            left, reg = spec.strip().split("(", 1)
            return int(left or "0", 0), _mips(reg[:-1])

        words: list[int] = []
        if mn == "LI":
            v = val(ops[1]); rt = _mips(ops[0])
            if -32768 <= v <= 32767:
                words = [_i(0x09, 0, rt, v)]
            else:
                hi = (v >> 16) & 0xFFFF
                words = [_i(0x0F, 0, rt, hi), _i(0x0D, rt, rt, v & 0xFFFF)]
        elif mn == "MOVE":
            words = [_r(0x21, _mips(ops[1]), 0, _mips(ops[0]))]
        elif mn == "NOP":
            words = [0]
        elif mn == "RET":
            words = [_r(0x08, 31, 0, 0)]
        elif mn == "SYSCALL":
            words = [0x0000000C]
        elif mn in _R_OPS:
            funct = _R_OPS[mn]
            if mn in ("MOVZ", "MOVN"):
                words = [_r(funct, _mips(ops[1]), _mips(ops[2]),
                            _mips(ops[0]))]
            else:
                words = [_r(funct, _mips(ops[1]), _mips(ops[2]),
                            _mips(ops[0]))]
        elif mn in ("MULT", "MULTU", "DIV", "DIVU"):
            words = [_r({"MULT": 0x18, "MULTU": 0x19,
                         "DIV": 0x1A, "DIVU": 0x1B}[mn],
                        _mips(ops[0]), _mips(ops[1]), 0)]
        elif mn in ("MFHI", "MFLO"):
            words = [_r(0x10 if mn == "MFHI" else 0x12, 0, 0,
                        _mips(ops[0]))]
        elif mn in ("MTHI", "MTLO"):
            words = [_r(0x11 if mn == "MTHI" else 0x13, _mips(ops[0]),
                        0, 0)]
        elif mn in ("SLL", "SRL", "SRA"):
            words = [_r({"SLL": 0, "SRL": 2, "SRA": 3}[mn], 0,
                        _mips(ops[1]), _mips(ops[0]), val(ops[2]))]
        elif mn in ("SLLV", "SRLV", "SRAV"):
            words = [_r({"SLLV": 0x04, "SRLV": 0x06,
                         "SRAV": 0x07}[mn], _mips(ops[2]),
                        _mips(ops[1]), _mips(ops[0]))]
        elif mn == "JR":
            words = [_r(0x08, _mips(ops[0]), 0, 0)]
        elif mn == "JALR":
            words = [_r(0x09, _mips(ops[1]), 0, _mips(ops[0]))]
        elif mn in _I_OPS:
            words = [_i(_I_OPS[mn], _mips(ops[1]), _mips(ops[0]),
                        val(ops[2]))]
        elif mn in _MEM_OPS:
            off, rs = mem(ops[1])
            op = _MEM_OPS[mn][0]
            words = [_i(op, rs, _mips(ops[0]), off)]
        elif mn == "LUI":
            words = [_i(0x0F, 0, _mips(ops[0]), val(ops[1]))]
        elif mn in ("BEQ", "BNE"):
            off = (val(ops[2]) - (pc + 4)) >> 2
            words = [_i(4 if mn == "BEQ" else 5, _mips(ops[0]),
                        _mips(ops[1]), off)]
        elif mn in ("BLEZ", "BGTZ"):
            off = (val(ops[1]) - (pc + 4)) >> 2
            words = [_i(6 if mn == "BLEZ" else 7, _mips(ops[0]), 0, off)]
        elif mn == "B":
            off = (val(ops[0]) - (pc + 4)) >> 2
            words = [_i(4, 0, 0, off)]
        elif mn == "BREAK":
            words = [0x0000000D]
        elif mn == "SYNC":
            words = [0x0000000F]
        elif mn in ("J", "JAL"):
            words = [_j(2 if mn == "J" else 3, val(ops[0]))]
        else:
            raise AsmError("unknown MIPS instruction %s" % mn)
        return b"".join(w.to_bytes(4, "little") for w in words)


class EmuMIPS:
    SENTINEL = 0xFFFFFFF0

    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def run(self, start: int, max_steps: int = 200000) -> int:
        r = [0] * 32
        pc = start & 0xFFFFFFFF
        r[31] = self.SENTINEL
        hi = lo = 0

        def simm(v: int) -> int:
            return v - 0x10000 if v & 0x8000 else v

        for _ in range(max_steps):
            if pc == self.SENTINEL:
                return r[2]
            instr = _read_mem(self.mem, pc, 4, "little")
            pc = (pc + 4) & 0xFFFFFFFF
            op = instr >> 26
            rs = (instr >> 21) & 0x1F
            rt = (instr >> 16) & 0x1F
            rd = (instr >> 11) & 0x1F
            sh = (instr >> 6) & 0x1F
            imm = simm(instr & 0xFFFF)
            if op == 0:
                funct = instr & 0x3F
                if funct == 0x20:
                    r[rd] = (r[rs] + r[rt]) & 0xFFFFFFFF
                elif funct == 0x21:
                    r[rd] = (r[rs] + r[rt]) & 0xFFFFFFFF
                elif funct == 0x22:
                    r[rd] = (r[rs] - r[rt]) & 0xFFFFFFFF
                elif funct == 0x23:
                    r[rd] = (r[rs] - r[rt]) & 0xFFFFFFFF
                elif funct == 0x24:
                    r[rd] = r[rs] & r[rt]
                elif funct == 0x25:
                    r[rd] = r[rs] | r[rt]
                elif funct == 0x26:
                    r[rd] = r[rs] ^ r[rt]
                elif funct == 0x27:
                    r[rd] = ~(r[rs] | r[rt]) & 0xFFFFFFFF
                elif funct == 0x2A:
                    a = r[rs] - (1 << 32) if r[rs] & 0x80000000 else r[rs]
                    b = r[rt] - (1 << 32) if r[rt] & 0x80000000 else r[rt]
                    r[rd] = int(a < b)
                elif funct == 0x2B:
                    r[rd] = int(r[rs] < r[rt])
                elif funct == 0:
                    r[rd] = r[rt] << sh
                elif funct == 2:
                    r[rd] = r[rt] >> sh
                elif funct == 3:
                    a = r[rt] - (1 << 32) if r[rt] & 0x80000000 else r[rt]
                    r[rd] = (a >> sh) & 0xFFFFFFFF
                elif funct == 4:
                    r[rd] = (r[rt] << (r[rs] & 31)) & 0xFFFFFFFF
                elif funct == 6:
                    r[rd] = (r[rt] >> (r[rs] & 31)) & 0xFFFFFFFF
                elif funct == 7:
                    a = r[rt] - (1 << 32) if r[rt] & 0x80000000 else r[rt]
                    r[rd] = (a >> (r[rs] & 31)) & 0xFFFFFFFF
                elif funct == 0x18:
                    a = r[rs] - (1 << 32) if r[rs] & 0x80000000 else r[rs]
                    b = r[rt] - (1 << 32) if r[rt] & 0x80000000 else r[rt]
                    product = a * b
                    lo = product & 0xFFFFFFFF
                    hi = (product >> 32) & 0xFFFFFFFF
                elif funct == 0x19:
                    product = r[rs] * r[rt]
                    lo = product & 0xFFFFFFFF
                    hi = (product >> 32) & 0xFFFFFFFF
                elif funct in (0x1A, 0x1B):
                    if r[rt] == 0:
                        hi = lo = 0
                    elif funct == 0x1A:
                        a = r[rs] - (1 << 32) if r[rs] & 0x80000000 else r[rs]
                        b = r[rt] - (1 << 32) if r[rt] & 0x80000000 else r[rt]
                        q = abs(a) // abs(b)
                        if (a < 0) != (b < 0):
                            q = -q
                        lo = q & 0xFFFFFFFF
                        hi = (a - q * b) & 0xFFFFFFFF
                    else:
                        lo = r[rs] // r[rt]
                        hi = r[rs] % r[rt]
                elif funct == 0x10:
                    r[rd] = hi
                elif funct == 0x12:
                    r[rd] = lo
                elif funct == 0x11:
                    hi = r[rs]
                elif funct == 0x13:
                    lo = r[rs]
                elif funct == 0x0A:
                    if r[rt] == 0:
                        r[rd] = r[rs]
                elif funct == 0x0B:
                    if r[rt] != 0:
                        r[rd] = r[rs]
                elif funct == 0x0D:
                    return r[2]
                elif funct == 0x0F:
                    pass
                elif funct == 8:
                    if rs == 31 and r[31] == self.SENTINEL:
                        return r[2]
                    pc = r[rs]
                elif funct == 9:
                    target = r[rs]
                    r[rd] = pc
                    if target == self.SENTINEL:
                        return r[2]
                    pc = target
                elif funct == 0x0C:
                    return r[2]
                else:
                    raise AsmError("unsupported MIPS R instruction %08X" % instr)
            elif op in (2, 3):
                if op == 3:
                    r[31] = pc
                pc = ((instr & 0x3FFFFFF) << 2) & 0xFFFFFFFF
            elif op in (4, 5):
                target = (pc + (imm << 2)) & 0xFFFFFFFF
                if (r[rs] == r[rt]) if op == 4 else (r[rs] != r[rt]):
                    pc = target
            elif op in (6, 7):
                target = (pc + (imm << 2)) & 0xFFFFFFFF
                a = r[rs] - (1 << 32) if r[rs] & 0x80000000 else r[rs]
                if (a <= 0) if op == 6 else (a > 0):
                    pc = target
            elif op in (8, 9):
                r[rt] = (r[rs] + imm) & 0xFFFFFFFF
            elif op in (0x0A, 0x0B):
                a = r[rs] - (1 << 32) if r[rs] & 0x80000000 else r[rs]
                b = imm
                r[rt] = int(a < b) if op == 0x0A else int(
                    r[rs] < (imm & 0xFFFFFFFF))
            elif op in (0x0C, 0x0D, 0x0E):
                v = instr & 0xFFFF
                if op == 0x0C:
                    r[rt] = r[rs] & v
                elif op == 0x0D:
                    r[rt] = r[rs] | v
                else:
                    r[rt] = r[rs] ^ v
            elif op in (0x20, 0x21, 0x23, 0x24, 0x25, 0x28, 0x29, 0x2B):
                addr = (r[rs] + imm) & 0xFFFF
                size, signed = {
                    0x20: (1, True), 0x21: (2, True), 0x23: (4, False),
                    0x24: (1, False), 0x25: (2, False),
                    0x28: (1, False), 0x29: (2, False),
                    0x2B: (4, False)}[op]
                if op in (0x20, 0x21, 0x23, 0x24, 0x25):
                    v = _read_mem(self.mem, addr, size, "little")
                    if signed and v & (1 << (size * 8 - 1)):
                        v -= 1 << (size * 8)
                    r[rt] = v & 0xFFFFFFFF
                else:
                    _write_mem(self.mem, addr,
                               (r[rt] & ((1 << (8 * size)) - 1)).to_bytes(
                                   size, "little"))
            elif op == 0x0F:
                r[rt] = (instr & 0xFFFF) << 16
            else:
                raise AsmError("unsupported MIPS instruction %08X" % instr)
            r[0] = 0
        raise AsmError("MIPS emulator step limit")
