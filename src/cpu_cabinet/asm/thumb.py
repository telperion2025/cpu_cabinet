# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""ARM Thumb-1 assembler and emulator."""
from __future__ import annotations

from .common import (
    AsmError,
    Assembler,
    _AnyLabels,
    _int_value,
    _read_mem,
    _write_mem,
)

_REGS = {"R%d" % i: i for i in range(16)}
_REGS.update({"SP": 13, "LR": 14, "PC": 15})
_CONDS = {
    "BEQ": 0, "BNE": 1, "BCS": 2, "BCC": 3, "BMI": 4, "BPL": 5,
    "BVS": 6, "BVC": 7, "BHI": 8, "BLS": 9, "BGE": 10, "BLT": 11,
    "BGT": 12, "BLE": 13,
}


def _reg(name: str) -> int:
    r = _REGS.get(name.strip().upper())
    if r is None:
        raise AsmError("bad Thumb register %r" % name)
    return r


def _reglist(spec: str) -> int:
    text = spec.strip()
    if not text.startswith("{") or not text.endswith("}"):
        raise AsmError("bad Thumb register list")
    mask = 0
    for part in text[1:-1].split(","):
        part = part.strip().upper()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            ra, rb = _reg(a), _reg(b)
            for rr in range(ra, rb + 1):
                mask |= 1 << rr
        else:
            mask |= 1 << _reg(part)
    return mask


class AsmThumb(Assembler):
    def _size(self, mn: str, ops: list[str]) -> int:
        return len(self._encode(mn, ops, 0, _AnyLabels()))

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        sizing = isinstance(labels, _AnyLabels)

        def val(x: str) -> int:
            return _int_value(x, labels)

        def mem(spec: str) -> tuple[int, int, int | None]:
            text = spec.strip()
            if not (text.startswith("[") and text.endswith("]")):
                raise AsmError("bad Thumb memory operand")
            inner = [x.strip() for x in text[1:-1].split(",")]
            rn = _reg(inner[0])
            if len(inner) == 1:
                return rn, 0, None
            if inner[1].startswith("#"):
                return rn, val(inner[1]), None
            return rn, 0, _reg(inner[1])

        def branch(off: int, bits: int, base: int) -> int:
            if not sizing and (off & 1 or
                               not -(1 << bits) <= off < (1 << bits)):
                raise AsmError("Thumb branch out of range")
            return base | ((off >> 1) & ((1 << (bits - 1)) - 1))

        w = 0
        if mn == "NOP":
            w = 0xBF00
        elif mn in ("MOVS", "MOV") and len(ops) == 2 and \
                ops[1].startswith("#"):
            w = 0x2000 | (_reg(ops[0]) << 8) | (val(ops[1]) & 0xFF)
        elif mn == "MOV" and len(ops) == 2:
            rd, rm = _reg(ops[0]), _reg(ops[1])
            w = 0x4600 | ((rd & 8) << 4) | ((rm & 8) << 3) | \
                ((rm & 7) << 3) | (rd & 7)
        elif mn == "MOVS" and len(ops) == 2:
            rd, rm = _reg(ops[0]), _reg(ops[1])
            w = 0x0000 | (rm << 3) | rd
        elif mn in ("ADDS", "ADD") and len(ops) == 2:
            rd = _reg(ops[0])
            if ops[1].startswith("#"):
                w = 0x3000 | (rd << 8) | (val(ops[1]) & 0xFF)
            else:
                rm = _reg(ops[1])
                w = 0x1800 | (rm << 6) | (rd << 3) | rd
        elif mn in ("ADDS", "ADD") and len(ops) == 3:
            rd, rn = _reg(ops[0]), _reg(ops[1])
            if ops[2].startswith("#"):
                imm = val(ops[2])
                if not 0 <= imm <= 7:
                    raise AsmError("Thumb immediate out of range")
                w = 0x1C00 | (imm << 6) | (rn << 3) | rd
            else:
                w = 0x1800 | (_reg(ops[2]) << 6) | (rn << 3) | rd
        elif mn in ("SUBS", "SUB") and len(ops) == 2:
            rd = _reg(ops[0])
            if ops[1].startswith("#"):
                w = 0x3800 | (rd << 8) | (val(ops[1]) & 0xFF)
            else:
                rm = _reg(ops[1])
                w = 0x1A00 | (rm << 6) | (rd << 3) | rd
        elif mn in ("SUBS", "SUB") and len(ops) == 3:
            rd, rn = _reg(ops[0]), _reg(ops[1])
            if ops[2].startswith("#"):
                imm = val(ops[2])
                if not 0 <= imm <= 7:
                    raise AsmError("Thumb immediate out of range")
                w = 0x1E00 | (imm << 6) | (rn << 3) | rd
            else:
                w = 0x1A00 | (_reg(ops[2]) << 6) | (rn << 3) | rd
        elif mn == "CMP" and len(ops) == 2:
            rd = _reg(ops[0])
            if ops[1].startswith("#"):
                w = 0x2800 | (rd << 8) | (val(ops[1]) & 0xFF)
            else:
                rm = _reg(ops[1])
                if rd > 7 or rm > 7:
                    w = 0x4500 | ((rd & 8) << 4) | ((rm & 8) << 3) | \
                        ((rm & 7) << 3) | (rd & 7)
                else:
                    w = 0x4280 | (rm << 3) | rd
        elif mn in ("LSL", "LSR", "ASR") and len(ops) == 3:
            rd, rm = _reg(ops[0]), _reg(ops[1])
            imm = val(ops[2]) & 0x1F
            base = {"LSL": 0x0000, "LSR": 0x0800, "ASR": 0x1000}[mn]
            w = base | (imm << 6) | (rm << 3) | rd
        elif mn in ("LSL", "LSR", "ASR", "ROR") and len(ops) == 2:
            rd, rs = _reg(ops[0]), _reg(ops[1])
            op = {"AND": 0, "EOR": 1, "LSL": 2, "LSR": 3, "ASR": 4,
                  "ADC": 5, "SBC": 6, "ROR": 7, "TST": 8, "NEG": 9,
                  "CMP": 10, "CMN": 11, "ORR": 12, "MUL": 13,
                  "BIC": 14, "MVN": 15}[mn]
            w = 0x4000 | (op << 6) | (rs << 3) | rd
        elif mn in ("AND", "EOR", "ADC", "SBC", "TST", "NEG", "CMN",
                    "ORR", "MUL", "BIC", "MVN") and len(ops) == 2:
            rd, rs = _reg(ops[0]), _reg(ops[1])
            op = {"AND": 0, "EOR": 1, "LSL": 2, "LSR": 3, "ASR": 4,
                  "ADC": 5, "SBC": 6, "ROR": 7, "TST": 8, "NEG": 9,
                  "CMP": 10, "CMN": 11, "ORR": 12, "MUL": 13,
                  "BIC": 14, "MVN": 15}[mn]
            w = 0x4000 | (op << 6) | (rs << 3) | rd
        elif mn in ("ADD", "ADDS", "CMP", "MOV") and len(ops) == 2 and \
                not ops[1].startswith("#"):
            rd, rm = _reg(ops[0]), _reg(ops[1])
            op = {"ADD": 0, "ADDS": 0, "CMP": 1, "MOV": 2}[mn]
            w = 0x4400 | (op << 8) | ((rd & 8) << 4) | \
                ((rm & 8) << 3) | ((rm & 7) << 3) | (rd & 7)
        elif mn == "BX":
            rm = _reg(ops[0])
            w = 0x4700 | (rm << 3)
        elif mn in ("LDR", "STR", "LDRB", "STRB", "LDRH", "STRH",
                    "LDRSB", "LDRSH"):
            rd = _reg(ops[0])
            rn, off, mem_rm = mem(ops[1])
            if rn == 15:
                if mn != "LDR" or mem_rm is not None or off % 4 or \
                        not 0 <= off // 4 <= 255:
                    raise AsmError("bad Thumb PC-relative load")
                w = 0x4800 | (rd << 8) | (off // 4)
            elif mem_rm is not None:
                op = {"STR": 0, "STRH": 1, "STRB": 2, "LDRSB": 3,
                      "LDR": 4, "LDRH": 5, "LDRB": 6, "LDRSH": 7}[mn]
                w = 0x5000 | (op << 9) | (mem_rm << 6) | (rn << 3) | rd
            elif rn == 13 and mn in ("LDR", "STR"):
                if off % 4 or not 0 <= off // 4 <= 255:
                    raise AsmError("bad Thumb SP-relative offset")
                w = (0x9800 if mn == "LDR" else 0x9000) | \
                    (rd << 8) | (off // 4)
            elif mn in ("LDR", "STR"):
                if off % 4 or not 0 <= off // 4 <= 31:
                    raise AsmError("bad Thumb load/store offset")
                w = (0x6800 if mn == "LDR" else 0x6000) | \
                    ((off // 4) << 6) | (rn << 3) | rd
            elif mn in ("LDRB", "STRB"):
                if not 0 <= off <= 31:
                    raise AsmError("bad Thumb byte offset")
                w = (0x7800 if mn == "LDRB" else 0x7000) | \
                    (off << 6) | (rn << 3) | rd
            elif mn in ("LDRH", "STRH"):
                if off % 2 or not 0 <= off // 2 <= 31:
                    raise AsmError("bad Thumb halfword offset")
                w = (0x8800 if mn == "LDRH" else 0x8000) | \
                    ((off // 2) << 6) | (rn << 3) | rd
            else:
                raise AsmError("bad Thumb load/store form")
        elif mn in ("ADD", "ADDS") and len(ops) == 3 and \
                ops[1].strip().upper() in ("PC", "SP"):
            rd = _reg(ops[0])
            base = 0xA000 if ops[1].strip().upper() == "PC" else 0xA800
            off = val(ops[2])
            if off % 4 or not 0 <= off // 4 <= 255:
                raise AsmError("bad Thumb address offset")
            w = base | (rd << 8) | (off // 4)
        elif mn in ("ADD", "ADDS") and len(ops) == 2 and \
                ops[0].strip().upper() == "SP":
            off = val(ops[1])
            if off % 4 or not 0 <= off // 4 <= 127:
                raise AsmError("bad Thumb SP offset")
            w = 0xB000 | (off // 4)
        elif mn in ("SUB", "SUBS") and len(ops) == 2 and \
                ops[0].strip().upper() == "SP":
            off = val(ops[1])
            if off % 4 or not 0 <= off // 4 <= 127:
                raise AsmError("bad Thumb SP offset")
            w = 0xB080 | (off // 4)
        elif mn in ("PUSH", "POP"):
            mask = _reglist(ops[0])
            low = mask & 0xFF
            extra = bool(mask & (0x8000 if mn == "PUSH" else 0x4000))
            if mask & ~0x40FF and mn == "PUSH":
                raise AsmError("bad Thumb PUSH list")
            if mask & ~0x80FF and mn == "POP":
                raise AsmError("bad Thumb POP list")
            w = (0xB400 if mn == "PUSH" else 0xBC00) | low | \
                (0x100 if extra else 0)
        elif mn in ("LDMIA", "STMIA") and len(ops) == 2:
            base_reg = ops[0].strip()
            if base_reg.endswith("!"):
                base_reg = base_reg[:-1]
            rn = _reg(base_reg)
            mask = _reglist(ops[1])
            w = (0xC800 if mn == "LDMIA" else 0xC000) | \
                (rn << 8) | (mask & 0xFF)
        elif mn == "B":
            off = val(ops[0]) - (pc + 4)
            w = branch(off, 12, 0xE000)
        elif mn in _CONDS:
            off = val(ops[0]) - (pc + 4)
            w = branch(off, 9, 0xD000 | (_CONDS[mn] << 8))
        elif mn == "BL":
            off = val(ops[0]) - (pc + 4)
            if not sizing and (off & 1 or
                               not -(1 << 22) <= off < (1 << 22)):
                raise AsmError("Thumb BL out of range")
            hi = 0xF000 | ((off >> 12) & 0x7FF)
            lo = 0xF800 | ((off >> 1) & 0x7FF)
            return hi.to_bytes(2, "little") + lo.to_bytes(2, "little")
        elif mn == "SWI":
            w = 0xDF00 | (val(ops[0]) & 0xFF)
        elif mn == "BKPT":
            w = 0xBE00 | (val(ops[0]) & 0xFF)
        else:
            raise AsmError("unknown Thumb instruction %s" % mn)
        return (w & 0xFFFF).to_bytes(2, "little")


class EmuThumb:
    SENTINEL = 0xFFFFFFF0

    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def run(self, start: int, max_steps: int = 200000) -> int:
        r = [0] * 16
        r[13] = 0x10000
        r[14] = self.SENTINEL
        pc = start & 0xFFFFFFFF
        n = z = c = v = 0
        links: list[tuple[int, int]] = []

        def setnz(value: int) -> None:
            nonlocal n, z
            n = (value >> 31) & 1
            z = int(value == 0)

        def set_add(a: int, b: int, carry_in: int = 0) -> int:
            nonlocal c, v
            total = a + b + carry_in
            result = total & 0xFFFFFFFF
            c = int(total > 0xFFFFFFFF)
            v = int((~(a ^ b) & (a ^ result) & 0x80000000) != 0)
            setnz(result)
            return result

        def set_sub(a: int, b: int, carry_in: int = 1) -> int:
            nonlocal c, v
            sub = b + (1 - carry_in)
            total = a - sub
            result = total & 0xFFFFFFFF
            c = int(total >= 0)
            v = int(((a ^ b) & (a ^ result) & 0x80000000) != 0)
            setnz(result)
            return result

        def read_pc_word() -> int:
            return (pc + 2) & 0xFFFFFFFF

        def ldm_store(base: int, mask: int) -> None:
            addr = base
            for rr in range(8):
                if mask & (1 << rr):
                    _write_mem(self.mem, addr & 0xFFFF, r[rr].to_bytes(4, "little"))
                    addr += 4

        for _ in range(max_steps):
            if pc == self.SENTINEL:
                return r[0]
            instr = _read_mem(self.mem, pc, 2, "little")
            pc = (pc + 2) & 0xFFFFFFFF
            if (instr & 0xF800) == 0x0000 or (instr & 0xF800) == 0x0800 or \
                    (instr & 0xF800) == 0x1000:
                rd = instr & 7
                rm = (instr >> 3) & 7
                amount = (instr >> 6) & 0x1F
                kind = (instr >> 11) & 3
                value = r[rm]
                if kind == 0:
                    shift = amount
                    result = (value << shift) & 0xFFFFFFFF
                    c = (value >> (32 - shift)) & 1 if shift else c
                elif kind == 1:
                    shift = amount if amount else 32
                    result = (value >> shift) & 0xFFFFFFFF
                    c = (value >> (shift - 1)) & 1
                else:
                    shift = amount if amount else 32
                    signed = value - 0x100000000 if value & 0x80000000 else value
                    result = (signed >> shift) & 0xFFFFFFFF
                    c = (signed >> (shift - 1)) & 1
                r[rd] = result
                setnz(result)
            elif (instr & 0xF800) == 0x1800:
                rd = instr & 7
                rn = (instr >> 3) & 7
                sub = bool(instr & 0x200)
                imm = bool(instr & 0x400)
                operand = (instr >> 6) & 7 if imm else r[(instr >> 6) & 7]
                if sub:
                    r[rd] = set_sub(r[rn], operand)
                else:
                    r[rd] = set_add(r[rn], operand)
            elif (instr & 0xE000) == 0x2000:
                rd = (instr >> 8) & 7
                imm8 = instr & 0xFF
                op = (instr >> 11) & 3
                if op == 0:
                    r[rd] = imm8
                    setnz(imm8)
                elif op == 1:
                    set_sub(r[rd], imm8)
                elif op == 2:
                    r[rd] = set_add(r[rd], imm8)
                else:
                    r[rd] = set_sub(r[rd], imm8)
            elif (instr & 0xFC00) == 0x4000:
                rd = instr & 7
                rs = (instr >> 3) & 7
                op = (instr >> 6) & 0xF
                if op == 0:
                    r[rd] = r[rd] & r[rs]
                    setnz(r[rd])
                elif op == 1:
                    r[rd] = r[rd] ^ r[rs]
                    setnz(r[rd])
                elif op in (2, 3, 4, 7):
                    value = r[rd]
                    amount = r[rs] & 0xFF
                    if op == 2:
                        result = (value << (amount & 31)) & 0xFFFFFFFF if amount else value
                        c = (value >> (32 - (amount & 31))) & 1 if amount & 31 else c
                    elif op == 3:
                        shift = amount if amount else 32
                        result = (value >> shift) & 0xFFFFFFFF
                        c = (value >> (shift - 1)) & 1
                    elif op == 4:
                        shift = amount if amount else 32
                        signed = value - 0x100000000 if value & 0x80000000 else value
                        result = (signed >> shift) & 0xFFFFFFFF
                        c = (signed >> (shift - 1)) & 1
                    else:
                        shift = amount & 31
                        result = ((value >> shift) | (value << (32 - shift))) & 0xFFFFFFFF if shift else value
                        c = (value >> (shift - 1)) & 1 if shift else c
                    r[rd] = result
                    setnz(result)
                elif op == 5:
                    r[rd] = set_add(r[rd], r[rs], c)
                elif op == 6:
                    r[rd] = set_sub(r[rd], r[rs], c)
                elif op == 8:
                    setnz(r[rd] & r[rs])
                elif op == 9:
                    result = (-r[rs]) & 0xFFFFFFFF
                    r[rd] = result
                    setnz(result)
                    c = int(r[rs] != 0)
                    v = int(result == 0x80000000)
                elif op == 10:
                    set_sub(r[rd], r[rs])
                elif op == 11:
                    set_add(r[rd], r[rs])
                elif op == 12:
                    r[rd] = r[rd] | r[rs]
                    setnz(r[rd])
                elif op == 13:
                    r[rd] = (r[rd] * r[rs]) & 0xFFFFFFFF
                    setnz(r[rd])
                elif op == 14:
                    r[rd] = r[rd] & (~r[rs] & 0xFFFFFFFF)
                    setnz(r[rd])
                else:
                    r[rd] = (~r[rs]) & 0xFFFFFFFF
                    setnz(r[rd])
            elif (instr & 0xFC00) == 0x4400:
                op = (instr >> 8) & 3
                rd = (instr & 7) | ((instr >> 4) & 8)
                rm = ((instr >> 3) & 7) | ((instr >> 3) & 8)
                if op == 0:
                    r[rd] = (r[rd] + r[rm]) & 0xFFFFFFFF
                elif op == 1:
                    set_sub(r[rd], r[rm])
                elif op == 2:
                    r[rd] = r[rm]
                else:
                    if rm == 14 and links:
                        ret, old = links.pop()
                        r[14] = old
                        pc = ret
                    else:
                        pc = r[rm] & ~1
            elif (instr & 0xF800) == 0x4800:
                rd = (instr >> 8) & 7
                addr = ((read_pc_word() & ~3) + ((instr & 0xFF) << 2)) & 0xFFFF
                r[rd] = _read_mem(self.mem, addr, 4, "little")
            elif (instr & 0xF000) == 0x5000:
                op = (instr >> 9) & 7
                rd = instr & 7
                rn = (instr >> 3) & 7
                rm = (instr >> 6) & 7
                addr = (r[rn] + r[rm]) & 0xFFFF
                if op == 0:
                    _write_mem(self.mem, addr, (r[rd] & 0xFFFFFFFF).to_bytes(4, "little"))
                elif op == 1:
                    _write_mem(self.mem, addr, (r[rd] & 0xFFFF).to_bytes(2, "little"))
                elif op == 2:
                    _write_mem(self.mem, addr, bytes([r[rd] & 0xFF]))
                elif op == 3:
                    value = _read_mem(self.mem, addr, 1, "little")
                    r[rd] = value - 0x100 if value & 0x80 else value
                elif op == 4:
                    r[rd] = _read_mem(self.mem, addr, 4, "little")
                elif op == 5:
                    r[rd] = _read_mem(self.mem, addr, 2, "little")
                elif op == 6:
                    r[rd] = _read_mem(self.mem, addr, 1, "little")
                else:
                    value = _read_mem(self.mem, addr, 2, "little")
                    r[rd] = value - 0x10000 if value & 0x8000 else value
            elif (instr & 0xE000) in (0x6000, 0x7000, 0x8000):
                rd = instr & 7
                rn = (instr >> 3) & 7
                imm5 = (instr >> 6) & 0x1F
                if (instr & 0xE000) == 0x6000:
                    addr = (r[rn] + imm5 * 4) & 0xFFFF
                    if instr & 0x800:
                        r[rd] = _read_mem(self.mem, addr, 4, "little")
                    else:
                        _write_mem(self.mem, addr, (r[rd] & 0xFFFFFFFF).to_bytes(4, "little"))
                elif (instr & 0xE000) == 0x7000:
                    addr = (r[rn] + imm5) & 0xFFFF
                    if instr & 0x800:
                        r[rd] = _read_mem(self.mem, addr, 1, "little")
                    else:
                        _write_mem(self.mem, addr, bytes([r[rd] & 0xFF]))
                else:
                    addr = (r[rn] + imm5 * 2) & 0xFFFF
                    if instr & 0x800:
                        r[rd] = _read_mem(self.mem, addr, 2, "little")
                    else:
                        _write_mem(self.mem, addr, (r[rd] & 0xFFFF).to_bytes(2, "little"))
            elif (instr & 0xF000) == 0x9000:
                rd = (instr >> 8) & 7
                addr = (r[13] + ((instr & 0xFF) << 2)) & 0xFFFF
                if instr & 0x800:
                    r[rd] = _read_mem(self.mem, addr, 4, "little")
                else:
                    _write_mem(self.mem, addr, (r[rd] & 0xFFFFFFFF).to_bytes(4, "little"))
            elif (instr & 0xF000) == 0xA000:
                rd = (instr >> 8) & 7
                base = r[13] if instr & 0x800 else (read_pc_word() & ~3)
                r[rd] = (base + ((instr & 0xFF) << 2)) & 0xFFFFFFFF
            elif (instr & 0xFF00) == 0xB000:
                if instr & 0x80:
                    r[13] = (r[13] - ((instr & 0x7F) << 2)) & 0xFFFFFFFF
                else:
                    r[13] = (r[13] + ((instr & 0x7F) << 2)) & 0xFFFFFFFF
            elif (instr & 0xFE00) in (0xB400, 0xBC00):
                mask = instr & 0xFF
                if instr & 0x100:
                    mask |= 0x4000 if (instr & 0xFE00) == 0xBC00 else 0x8000
                if (instr & 0xFE00) == 0xB400:
                    for rr in range(8):
                        if mask & (1 << rr):
                            r[13] = (r[13] - 4) & 0xFFFFFFFF
                            _write_mem(self.mem, r[13] & 0xFFFF, r[rr].to_bytes(4, "little"))
                    if mask & 0x8000:
                        r[13] = (r[13] - 4) & 0xFFFFFFFF
                        _write_mem(self.mem, r[13] & 0xFFFF,
                                   r[14].to_bytes(4, "little"))
                else:
                    for rr in range(8):
                        if mask & (1 << rr):
                            r[rr] = _read_mem(self.mem, r[13] & 0xFFFF, 4, "little")
                            r[13] = (r[13] + 4) & 0xFFFFFFFF
                    if mask & 0x4000:
                        pc = _read_mem(self.mem, r[13] & 0xFFFF, 4, "little") & ~1
                        r[13] = (r[13] + 4) & 0xFFFFFFFF
            elif (instr & 0xF000) == 0xC000:
                rn = (instr >> 8) & 7
                mask = instr & 0xFF
                addr = r[rn] & 0xFFFF
                if not (instr & 0x0800):
                    for rr in range(8):
                        if mask & (1 << rr):
                            _write_mem(self.mem, addr, r[rr].to_bytes(4, "little"))
                            addr = (addr + 4) & 0xFFFF
                else:
                    for rr in range(8):
                        if mask & (1 << rr):
                            r[rr] = _read_mem(self.mem, addr, 4, "little")
                            addr = (addr + 4) & 0xFFFF
                r[rn] = addr
            elif (instr & 0xF000) == 0xD000:
                cond = (instr >> 8) & 0xF
                if cond == 0xF:
                    continue
                if cond == 0xE:
                    continue
                off = instr & 0xFF
                if off & 0x80:
                    off -= 0x100
                take = {
                    0: z, 1: not z, 2: c, 3: not c, 4: n, 5: not n,
                    6: v, 7: not v, 8: c and not z, 9: (not c) or z,
                    10: n == v, 11: n != v, 12: (not z) and (n == v),
                    13: z or (n != v), 14: True,
                }.get(cond, False)
                if take:
                    pc = (pc + 2 + (off << 1)) & 0xFFFFFFFF
            elif (instr & 0xF800) == 0xE000:
                off = instr & 0x7FF
                if off & 0x400:
                    off -= 0x800
                pc = (pc + 2 + (off << 1)) & 0xFFFFFFFF
            elif (instr & 0xF800) == 0xF000:
                hi = instr
                lo = _read_mem(self.mem, pc, 2, "little")
                pc = (pc + 2) & 0xFFFFFFFF
                off = ((hi & 0x7FF) << 12) | ((lo & 0x7FF) << 1)
                if off & 0x400000:
                    off -= 0x800000
                links.append((pc, r[14]))
                r[14] = pc & 0xFFFFFFFF
                pc = (pc + off) & 0xFFFFFFFF
            elif (instr & 0xFF00) == 0xBE00:
                return r[0]
            elif (instr & 0xFF00) == 0xDF00:
                continue
            else:
                raise AsmError("unsupported Thumb instruction %04X" % instr)
        raise AsmError("Thumb emulator step limit")
