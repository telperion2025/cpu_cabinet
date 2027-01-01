# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""SPARC V8 assembler and emulator subset."""
from __future__ import annotations

from .common import AsmError, Assembler, _int_value, _read_mem, _write_mem

_SPARC = {("R%d" % i): i for i in range(32)}
_SPARC.update({
    "G0": 0, "G1": 1, "G2": 2, "G3": 3, "G4": 4, "G5": 5, "G6": 6, "G7": 7,
    "O0": 8, "O1": 9, "O2": 10, "O3": 11, "O4": 12, "O5": 13,
    "SP": 14, "O7": 15,
    "L0": 16, "L1": 17, "L2": 18, "L3": 19, "L4": 20, "L5": 21,
    "L6": 22, "L7": 23,
    "I0": 24, "I1": 25, "I2": 26, "I3": 27, "I4": 28, "I5": 29,
    "FP": 30, "I7": 31,
})
_ALU = {"ADD": 0x00, "AND": 0x01, "OR": 0x02, "XOR": 0x03,
        "SUB": 0x04, "ADDCC": 0x10, "ANDCC": 0x11, "ORCC": 0x12,
        "XORCC": 0x13, "SUBCC": 0x14, "SLL": 0x25, "SRL": 0x26,
        "SRA": 0x27}
_BRANCH = {"BN": 0, "BE": 1, "BEQ": 1, "BLE": 2, "BL": 3, "BLT": 3,
           "BLEU": 4, "BCS": 5, "BNEG": 6, "BVS": 7, "BA": 8, "BNE": 9,
           "BG": 10, "BGT": 10, "BGE": 11, "BGU": 12, "BCC": 13,
           "BPOS": 14, "BVC": 15}
_SPARC_BRANCH = _BRANCH
_SENTINEL = 0xFFFFFFF0


def _sparc(name: str) -> int:
    r = _SPARC.get(name.strip().upper().lstrip("%"))
    if r is None:
        raise AsmError("bad SPARC register %r" % name)
    return r


def _f3(op: int, rd: int, op3: int, rs1: int, i: int, second: int) -> int:
    return (op << 30) | (rd << 25) | (op3 << 19) | (rs1 << 14) | \
        (i << 13) | (second & 0x1FFF)


class AsmSPARC(Assembler):
    def _size(self, mn: str, ops: list[str]) -> int:
        if mn == "LI":
            v = int(ops[1].lstrip("#"), 0)
            return 4 if -4096 <= v <= 4095 else 8
        if mn in ("NOP", "RET"):
            return 4
        if mn in _ALU or mn in ("LD", "ST", "JMPL", "CALL", "SETHI",
                                "CMP", "MOV", "RETL") or mn in _BRANCH:
            return 4
        raise AsmError("unknown SPARC instruction %s" % mn)

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        def val(x: str) -> int:
            return _int_value(x, labels)

        def mem(spec: str) -> tuple[int, int]:
            s = spec.strip()
            if not (s.startswith("[") and s.endswith("]")):
                raise AsmError("bad SPARC memory operand")
            inner = s[1:-1]
            if "+" in inner:
                r, off = inner.split("+", 1)
                return _sparc(r), int(off.strip(), 0)
            return _sparc(inner), 0

        words: list[int] = []
        if mn == "NOP":
            words = [4 << 22]
        elif mn == "RET":
            words = [_f3(2, 0, 0x38, 15, 1, 8)]
        elif mn == "LI":
            v = val(ops[1]); rd = _sparc(ops[0])
            if -4096 <= v <= 4095:
                words = [_f3(2, rd, 0x02, 0, 1, v)]
            else:
                words = [(rd << 25) | (4 << 22) |
                         ((v >> 10) & 0x3FFFFF),
                         _f3(2, rd, 0x02, rd, 1, v & 0x3FF)]
        elif mn == "MOV":
            rd = _sparc(ops[1])
            try:
                imm = int(ops[0].lstrip("#"), 0)
            except ValueError:
                imm = None
            if imm is not None:
                words = [_f3(2, rd, 0x02, 0, 1, imm)]
            else:
                words = [_f3(2, rd, 0x02, 0, 0, _sparc(ops[0]))]
        elif mn == "CMP":
            words = [_f3(2, 0, 0x14, _sparc(ops[0]), 0, _sparc(ops[1]))]
        elif mn in _ALU:
            rd = _sparc(ops[2]); rs1 = _sparc(ops[0])
            if ops[1].lstrip("#").isdigit():
                words = [_f3(2, rd, _ALU[mn], rs1, 1, val(ops[1]))]
            else:
                words = [_f3(2, rd, _ALU[mn], rs1, 0, _sparc(ops[1]))]
        elif mn == "SETHI":
            words = [(_sparc(ops[1]) << 25) | (4 << 22) |
                     (val(ops[0]) & 0x3FFFFF)]
        elif mn in ("LD", "ST"):
            if mn == "LD":
                rd = _sparc(ops[1]); rs1, off = mem(ops[0])
            else:
                rd = _sparc(ops[0]); rs1, off = mem(ops[1])
            words = [(3 << 30) | (rd << 25) | ((0 if mn == "LD" else 4) << 19)
                     | (rs1 << 14) | (off & 0x1FFF)]
        elif mn == "JMPL":
            rs1, off = mem(ops[0])
            words = [_f3(2, _sparc(ops[1]), 0x38, rs1, 1, off)]
        elif mn == "CALL":
            off = (val(ops[0]) - pc) >> 2
            words = [(1 << 30) | (off & 0x3FFFFFFF)]
        elif mn in _BRANCH:
            off = (val(ops[0]) - pc) >> 2
            if not -(1 << 21) <= off < (1 << 21):
                raise AsmError("SPARC branch out of range")
            words = [(_BRANCH[mn] << 25) | (off & 0x3FFFFF)]
        else:
            raise AsmError("unknown SPARC instruction %s" % mn)
        return b"".join(w.to_bytes(4, "big") for w in words)


class EmuSPARC:
    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def run(self, start: int, max_steps: int = 200000) -> int:
        r = [0] * 32
        pc = start & 0xFFFFFFFF
        r[15] = _SENTINEL - 8
        n = z = v = c = 0
        links: list[tuple[int, int]] = []

        def simm(v: int, bits: int = 13) -> int:
            return v - (1 << bits) if v & (1 << (bits - 1)) else v

        def setnz(value: int, carry: int = 0) -> None:
            nonlocal n, z, c, v
            n = (value >> 31) & 1
            z = int(value == 0)
            c = carry

        for _ in range(max_steps):
            if pc == _SENTINEL:
                return r[8]
            instr_pc = pc
            instr = _read_mem(self.mem, pc, 4, "big")
            pc = (pc + 4) & 0xFFFFFFFF
            op = instr >> 30
            if op == 1:
                links.append((pc, r[15]))
                r[15] = (pc - 8) & 0xFFFFFFFF
                pc = (instr_pc + ((instr & 0x3FFFFFFF) << 2)) & 0xFFFFFFFF
                continue
            if op == 0 and (instr & 0x01C00000) == 0x01000000:
                rd = (instr >> 25) & 0x1F
                r[rd] = (instr & 0x3FFFFF) << 10
                continue
            if op == 0 and (instr & 0x30000000) == 0:
                cond = (instr >> 25) & 0xF
                off = instr & 0x3FFFFF
                if off & 0x200000:
                    off -= 0x400000
                take = {0: False, 1: z == 1, 2: z == 1 or n != v,
                        3: n != v, 4: c == 1 or z == 1, 5: c == 1,
                        6: n == 1, 7: v == 1, 8: True, 9: z == 0,
                        10: z == 0 and n == v, 11: n == v,
                        12: c == 0 and z == 0, 13: c == 0,
                        14: n == 0, 15: v == 0}.get(cond, False)
                if take:
                    pc = (instr_pc + (off << 2)) & 0xFFFFFFFF
                continue
            if op == 2:
                rd = (instr >> 25) & 0x1F
                op3 = (instr >> 19) & 0x3F
                rs1 = (instr >> 14) & 0x1F
                if instr & (1 << 13):
                    second = simm(instr & 0x1FFF)
                else:
                    second = r[instr & 0x1F]
                a, b = r[rs1], second
                if op3 == 0x38:
                    target = (a + b) & 0xFFFFFFFF
                    r[rd] = pc
                    if links and target == links[-1][0]:
                        ret, old_o7 = links.pop()
                        r[15] = old_o7
                        target = ret
                    if target == _SENTINEL:
                        return r[8]
                    pc = target
                elif op3 in (0x00, 0x10):
                    res = (a + b) & 0xFFFFFFFF
                    if op3 == 0x10:
                        setnz(res, int(a + b > 0xFFFFFFFF))
                    if rd:
                        r[rd] = res
                elif op3 in (0x04, 0x14):
                    res = (a - b) & 0xFFFFFFFF
                    if op3 == 0x14:
                        setnz(res, int(a < b))
                        v = int(((a ^ b) & (a ^ res) & 0x80000000) != 0)
                    if rd:
                        r[rd] = res
                elif op3 == 0x01:
                    r[rd] = a & b
                elif op3 == 0x02:
                    r[rd] = a | b
                elif op3 == 0x03:
                    r[rd] = a ^ b
                elif op3 == 0x25:
                    r[rd] = (a << (b & 0x1F)) & 0xFFFFFFFF
                elif op3 == 0x26:
                    r[rd] = a >> (b & 0x1F)
                elif op3 == 0x27:
                    sa = a - (1 << 32) if a & 0x80000000 else a
                    r[rd] = (sa >> (b & 0x1F)) & 0xFFFFFFFF
                else:
                    raise AsmError("unsupported SPARC instruction %08X" % instr)
                r[0] = 0
                continue
            if op == 3:
                rd = (instr >> 25) & 0x1F
                op3 = (instr >> 19) & 0x3F
                rs1 = (instr >> 14) & 0x1F
                off = simm(instr & 0x1FFF)
                addr = (r[rs1] + off) & 0xFFFF
                if op3 == 0:
                    r[rd] = _read_mem(self.mem, addr, 4, "big")
                elif op3 == 4:
                    _write_mem(self.mem, addr, r[rd].to_bytes(4, "big"))
                else:
                    raise AsmError("unsupported SPARC load/store")
                r[0] = 0
                continue
            raise AsmError("unsupported SPARC instruction %08X" % instr)
        raise AsmError("SPARC emulator step limit")
