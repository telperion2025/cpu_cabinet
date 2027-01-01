# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""RISC-V RV32I assembler and emulator subset."""
from __future__ import annotations

from .common import AsmError, Assembler, _read_mem, _write_mem

_RV = {("X%d" % i): i for i in range(32)}
_RV.update({
    "ZERO": 0, "RA": 1, "SP": 2, "GP": 3, "TP": 4,
    "T0": 5, "T1": 6, "T2": 7, "S0": 8, "FP": 8, "S1": 9,
    "A0": 10, "A1": 11, "A2": 12, "A3": 13, "A4": 14,
    "A5": 15, "A6": 16, "A7": 17,
    "S2": 18, "S3": 19, "S4": 20, "S5": 21, "S6": 22,
    "S7": 23, "S8": 24, "S9": 25, "S10": 26, "S11": 27,
    "T3": 28, "T4": 29, "T5": 30, "T6": 31,
})
_R_OPS = {"ADD": (0x00, 0x0), "SUB": (0x20, 0x0), "SLL": (0x00, 0x1),
          "SLT": (0x00, 0x2), "SLTU": (0x00, 0x3), "XOR": (0x00, 0x4),
          "SRL": (0x00, 0x5), "SRA": (0x20, 0x5), "OR": (0x00, 0x6),
          "AND": (0x00, 0x7),
          "MUL": (0x01, 0x0), "MULH": (0x01, 0x1),
          "MULHSU": (0x01, 0x2), "MULHU": (0x01, 0x3),
          "DIV": (0x01, 0x4), "DIVU": (0x01, 0x5),
          "REM": (0x01, 0x6), "REMU": (0x01, 0x7)}
_I_OPS = {"ADDI": 0x0, "SLTI": 0x2, "SLTIU": 0x3, "XORI": 0x4,
          "ORI": 0x6, "ANDI": 0x7, "SLLI": 0x1, "SRLI": 0x5, "SRAI": 0x5}
_LOADS = {"LB": 0, "LH": 1, "LW": 2, "LBU": 4, "LHU": 5}
_STORES = {"SB": 0, "SH": 1, "SW": 2}
_BRANCH = {"BEQ": 0, "BNE": 1, "BLT": 4, "BGE": 5, "BLTU": 6, "BGEU": 7}
_CSR = {"CYCLE": 0xC00, "TIME": 0xC01, "INSTRET": 0xC02,
        "MSTATUS": 0x300, "MISA": 0x301, "MIE": 0x304, "MTVEC": 0x305,
        "MSCRATCH": 0x340, "MEPC": 0x341, "MCAUSE": 0x342,
        "MTVAL": 0x343, "MIP": 0x344, "SATP": 0x180,
        "SSTATUS": 0x100, "SEPC": 0x141, "SCAUSE": 0x142}
_CSR_OPS = {"CSRRW": 1, "CSRRS": 2, "CSRRC": 3,
            "CSRRWI": 5, "CSRRSI": 6, "CSRRCI": 7}


def _csr(name: str) -> int:
    key = name.strip().upper()
    if key in _CSR:
        return _CSR[key]
    return int(key, 0) & 0xFFF


def _rv(name: str) -> int:
    r = _RV.get(name.strip().upper())
    if r is None:
        raise AsmError("bad RISC-V register %r" % name)
    return r


def _r(funct7: int, rs2: int, rs1: int, funct3: int, rd: int,
       opcode: int) -> int:
    return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | \
        (funct3 << 12) | (rd << 7) | opcode


def _i(imm: int, rs1: int, funct3: int, rd: int, opcode: int) -> int:
    return ((imm & 0xFFF) << 20) | (rs1 << 15) | (funct3 << 12) | \
        (rd << 7) | opcode


def _s(imm: int, rs2: int, rs1: int, funct3: int, opcode: int) -> int:
    return (((imm >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | \
        (funct3 << 12) | ((imm & 0x1F) << 7) | opcode


def _b(off: int, rs2: int, rs1: int, funct3: int) -> int:
    return (((off >> 12) & 1) << 31) | (((off >> 5) & 0x3F) << 25) | \
        (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | \
        (((off >> 1) & 0xF) << 8) | (((off >> 11) & 1) << 7) | 0x63


def _u(imm20: int, rd: int, opcode: int) -> int:
    return (imm20 & 0xFFFFF) << 12 | (rd << 7) | opcode


def _j(off: int, rd: int) -> int:
    return (((off >> 20) & 1) << 31) | (((off >> 1) & 0x3FF) << 21) | \
        (((off >> 11) & 1) << 20) | (((off >> 12) & 0xFF) << 12) | \
        (rd << 7) | 0x6F


class AsmRISCV(Assembler):
    def _size(self, mn: str, ops: list[str]) -> int:
        if mn == "LI":
            v = int(ops[1], 0)
            return 4 if -2048 <= v <= 2047 else 8
        if mn in ("MOV", "RET", "NOP"):
            return 4
        if mn in _R_OPS or mn in _I_OPS or mn in _LOADS or mn in _STORES \
                or mn in _BRANCH or mn in _CSR_OPS or mn in (
                    "JAL", "J", "JALR", "LUI", "AUIPC", "ECALL",
                    "EBREAK", "FENCE"):
            return 4
        raise AsmError("unknown RISC-V instruction %s" % mn)

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        def val(x: str) -> int:
            return int(x.strip(), 0) if not x.strip().upper() in labels else \
                labels[x.strip().upper()]

        def mem(spec: str) -> tuple[int, int]:
            left, reg = spec.strip().split("(", 1)
            return int(left or "0", 0), _rv(reg[:-1])

        words: list[int] = []
        if mn == "LI":
            v = val(ops[1])
            if -2048 <= v <= 2047:
                words = [_i(v, 0, 0, _rv(ops[0]), 0x13)]
            else:
                lo = v & 0xFFF
                if lo & 0x800:
                    lo -= 0x1000
                hi = ((v - lo) >> 12) & 0xFFFFF
                words = [_u(hi, _rv(ops[0]), 0x37),
                         _i(lo, _rv(ops[0]), 0, _rv(ops[0]), 0x13)]
        elif mn == "MOV":
            words = [_i(0, _rv(ops[1]), 0, _rv(ops[0]), 0x13)]
        elif mn == "RET":
            words = [_i(0, 1, 0, 0, 0x67)]
        elif mn == "NOP":
            words = [_i(0, 0, 0, 0, 0x13)]
        elif mn == "FENCE":
            words = [0x0000000F]
        elif mn in _CSR_OPS:
            csr = _csr(ops[1])
            rd = _rv(ops[0])
            if mn.startswith("CSRRW") or mn == "CSRRW":
                f3 = _CSR_OPS[mn]
                if mn in ("CSRRWI", "CSRRSI", "CSRRCI"):
                    uimm = int(ops[2], 0) & 0x1F
                    second = uimm
                else:
                    second = _rv(ops[2])
                opcode = 0x73
                word = (csr << 20) | (second << 15) | (f3 << 12) | \
                    (rd << 7) | opcode
                words = [word]
            else:
                f3 = _CSR_OPS[mn]
                if mn in ("CSRRWI", "CSRRSI", "CSRRCI"):
                    second = int(ops[2], 0) & 0x1F
                else:
                    second = _rv(ops[2])
                words = [(csr << 20) | (second << 15) | (f3 << 12) | \
                         (rd << 7) | 0x73]
        elif mn == "ECALL":
            words = [0x00000073]
        elif mn == "EBREAK":
            words = [0x00100073]
        elif mn in _R_OPS:
            f7, f3 = _R_OPS[mn]
            words = [_r(f7, _rv(ops[2]), _rv(ops[1]), f3, _rv(ops[0]), 0x33)]
        elif mn in _I_OPS:
            imm = val(ops[2])
            if mn in ("SLLI", "SRLI", "SRAI"):
                f7 = 0x20 if mn == "SRAI" else 0
                words = [((f7 << 5 | (imm & 0x1F)) << 20) |
                         (_rv(ops[1]) << 15) | (_I_OPS[mn] << 12) |
                         (_rv(ops[0]) << 7) | 0x13]
            else:
                words = [_i(imm, _rv(ops[1]), _I_OPS[mn], _rv(ops[0]), 0x13)]
        elif mn in _LOADS:
            off, rs1 = mem(ops[1])
            words = [_i(off, rs1, _LOADS[mn], _rv(ops[0]), 0x03)]
        elif mn in _STORES:
            off, rs1 = mem(ops[1])
            words = [_s(off, _rv(ops[0]), rs1, _STORES[mn], 0x23)]
        elif mn in _BRANCH:
            off = val(ops[2]) - pc
            if not -4096 <= off <= 4095 or off & 1:
                raise AsmError("RISC-V branch out of range")
            words = [_b(off, _rv(ops[1]), _rv(ops[0]), _BRANCH[mn])]
        elif mn in ("JAL", "J"):
            target = ops[1] if mn == "JAL" else ops[0]
            rd = _rv(ops[0]) if mn == "JAL" else 0
            off = val(target) - pc
            if not -(1 << 20) <= off < (1 << 20) or off & 1:
                raise AsmError("RISC-V JAL out of range")
            words = [_j(off, rd)]
        elif mn == "JALR":
            words = [_i(val(ops[2]), _rv(ops[1]), 0, _rv(ops[0]), 0x67)]
        elif mn == "LUI":
            words = [_u(val(ops[1]) & 0xFFFFF, _rv(ops[0]), 0x37)]
        elif mn == "AUIPC":
            words = [_u(val(ops[1]) & 0xFFFFF, _rv(ops[0]), 0x17)]
        else:
            raise AsmError("unknown RISC-V instruction %s" % mn)
        return b"".join(w.to_bytes(4, "little") for w in words)


class EmuRISCV:
    SENTINEL = 0xFFFFFFF0

    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def run(self, start: int, max_steps: int = 200000) -> int:
        x = [0] * 32
        pc = start & 0xFFFFFFFF
        x[1] = self.SENTINEL
        csrs = {addr: 0 for addr in _CSR.values()}

        def simm(v: int, bits: int) -> int:
            return v - (1 << bits) if v & (1 << (bits - 1)) else v

        for _ in range(max_steps):
            if pc == self.SENTINEL:
                return x[10]
            instr = _read_mem(self.mem, pc, 4, "little")
            pc = (pc + 4) & 0xFFFFFFFF
            opcode = instr & 0x7F
            rd = (instr >> 7) & 0x1F
            f3 = (instr >> 12) & 7
            rs1 = (instr >> 15) & 0x1F
            rs2 = (instr >> 20) & 0x1F
            if opcode == 0x0F:
                pass
            elif opcode == 0x37:
                x[rd] = instr & 0xFFFFF000
            elif opcode == 0x17:
                x[rd] = (pc - 4 + (instr & 0xFFFFF000)) & 0xFFFFFFFF
            elif opcode == 0x6F:
                imm = simm((((instr >> 31) & 1) << 20) |
                           (((instr >> 12) & 0xFF) << 12) |
                           (((instr >> 20) & 1) << 11) |
                           (((instr >> 21) & 0x3FF) << 1), 21)
                x[rd] = pc
                pc = (pc - 4 + imm) & 0xFFFFFFFF
            elif opcode == 0x67:
                target = (x[rs1] + simm(instr >> 20, 12)) & ~1
                x[rd] = pc
                pc = target
            elif opcode == 0x63:
                imm = simm((((instr >> 31) & 1) << 12) |
                           (((instr >> 7) & 1) << 11) |
                           (((instr >> 25) & 0x3F) << 5) |
                           (((instr >> 8) & 0xF) << 1), 13)
                a, b = x[rs1], x[rs2]
                take = {0: a == b, 1: a != b, 4: a < b,
                        5: a >= b, 6: a < b, 7: a >= b}[f3]
                if f3 in (4, 5):
                    sa = a - (1 << 32) if a & 0x80000000 else a
                    sb = b - (1 << 32) if b & 0x80000000 else b
                    take = {4: sa < sb, 5: sa >= sb}[f3]
                if take:
                    pc = (pc - 4 + imm) & 0xFFFFFFFF
            elif opcode == 0x03:
                addr = (x[rs1] + simm(instr >> 20, 12)) & 0xFFFF
                v = _read_mem(self.mem, addr, {0: 1, 1: 2, 2: 4, 4: 1, 5: 2}[f3],
                              "little")
                if f3 == 0:
                    v = simm(v, 8)
                elif f3 == 1:
                    v = simm(v, 16)
                x[rd] = v & 0xFFFFFFFF
            elif opcode == 0x23:
                imm = simm(((instr >> 25) << 5) | ((instr >> 7) & 0x1F), 12)
                addr = (x[rs1] + imm) & 0xFFFF
                _write_mem(self.mem, addr,
                           (x[rs2] & ((1 << (8 * (1 << f3))) - 1))
                           .to_bytes(1 << f3, "little"))
            elif opcode == 0x13:
                imm = simm(instr >> 20, 12)
                if f3 == 0:
                    v = x[rs1] + imm
                elif f3 == 2:
                    v = int(x[rs1] < imm)
                elif f3 == 3:
                    v = int(x[rs1] < imm)
                elif f3 == 4:
                    v = x[rs1] ^ imm
                elif f3 == 6:
                    v = x[rs1] | imm
                elif f3 == 7:
                    v = x[rs1] & imm
                elif f3 == 1:
                    v = x[rs1] << ((instr >> 20) & 0x1F)
                else:
                    sh = (instr >> 20) & 0x1F
                    if instr & 0x400:
                        v = (x[rs1] - (1 << 32) if x[rs1] & 0x80000000
                             else x[rs1]) >> sh
                    else:
                        v = x[rs1] >> sh
                x[rd] = v & 0xFFFFFFFF
            elif opcode == 0x33:
                a, b = x[rs1], x[rs2]
                f7 = instr >> 25
                if f7 == 1:
                    sa = a - (1 << 32) if a & 0x80000000 else a
                    sb = b - (1 << 32) if b & 0x80000000 else b
                    if f3 == 0:
                        v = a * b
                    elif f3 == 1:
                        v = (sa * sb) >> 32
                    elif f3 == 2:
                        v = (sa * b) >> 32
                    elif f3 == 3:
                        v = (a * b) >> 32
                    elif f3 in (4, 5, 6, 7):
                        if b == 0:
                            if f3 in (4, 5):
                                v = 0xFFFFFFFF
                            else:
                                v = a
                        elif f3 == 4:
                            q = abs(sa) // abs(sb)
                            if (sa < 0) != (sb < 0):
                                q = -q
                            v = q & 0xFFFFFFFF
                        elif f3 == 5:
                            v = a // b
                        elif f3 == 6:
                            q = abs(sa) // abs(sb)
                            if (sa < 0) != (sb < 0):
                                q = -q
                            v = (sa - q * sb) & 0xFFFFFFFF
                        else:
                            v = a % b
                    else:
                        v = a + b
                elif f3 == 0:
                    v = a - b if f7 else a + b
                elif f3 == 1:
                    v = a << (b & 0x1F)
                elif f3 == 2:
                    v = int((a - (1 << 32) if a & 0x80000000 else a) <
                            (b - (1 << 32) if b & 0x80000000 else b))
                elif f3 == 3:
                    v = int(a < b)
                elif f3 == 4:
                    v = a ^ b
                elif f3 == 5:
                    if f7 == 0x20:
                        sa = a - (1 << 32) if a & 0x80000000 else a
                        v = sa >> (b & 0x1F)
                    else:
                        v = a >> (b & 0x1F)
                elif f3 == 6:
                    v = a | b
                else:
                    v = a & b
                x[rd] = v & 0xFFFFFFFF
            elif opcode == 0x73 and instr == 0x00000073:
                return x[10]
            elif opcode == 0x73 and instr == 0x00100073:
                return x[10]

            elif opcode == 0x73 and f3 in (1, 2, 3, 5, 6, 7):
                csr = (instr >> 20) & 0xFFF
                old = csrs.get(csr, 0)
                src = (instr >> 15) & 0x1F
                value = src if f3 >= 5 else x[src]
                x[rd] = old
                if f3 in (1, 5):
                    csrs[csr] = value
                elif f3 in (2, 6):
                    if value:
                        csrs[csr] = old | value
                else:
                    if value:
                        csrs[csr] = old & ~value & 0xFFFFFFFF
            elif opcode == 0x73:
                return x[10]
            else:
                raise AsmError("unsupported RISC-V instruction %08X" % instr)
            x[0] = 0
        raise AsmError("RISC-V emulator step limit")
