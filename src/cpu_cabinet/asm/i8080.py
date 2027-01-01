# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Intel 8080 assembler and emulator subset."""
from __future__ import annotations

from .common import AsmError, Assembler, _int_value, _read_mem, _word, _write_mem

_R8 = {"B": 0, "C": 1, "D": 2, "E": 3, "H": 4, "L": 5, "M": 6, "A": 7}
_RP = {"BC": 0, "B": 0, "DE": 1, "D": 1, "HL": 2, "H": 2, "SP": 3}
_CC = {"NZ": 0, "Z": 1, "NC": 2, "C": 3, "PO": 4, "PE": 5, "P": 6, "M": 7}
_ALU = {"ADD": 0x80, "ADC": 0x88, "SUB": 0x90, "SBB": 0x98,
        "ANA": 0xA0, "XRA": 0xA8, "ORA": 0xB0, "CMP": 0xB8}
_ALU_IMM = {"ADD": 0xC6, "ADC": 0xCE, "SUB": 0xD6, "SBB": 0xDE,
            "ANA": 0xE6, "XRA": 0xEE, "ORA": 0xF6, "CMP": 0xFE}
_JCC = {"JNZ": 0, "JZ": 1, "JNC": 2, "JC": 3, "JPO": 4, "JPE": 5,
        "JP": 6, "JM": 7}
_CCC = {"CNZ": 0, "CZ": 1, "CNC": 2, "CC": 3, "CPO": 4, "CPE": 5,
        "CP": 6, "CM": 7}
_RCC = {"RNZ": 0, "RZ": 1, "RNC": 2, "RC": 3, "RPO": 4, "RPE": 5,
        "RP": 6, "RM": 7}
_IMPLIED = {"NOP": 0x00, "HLT": 0x76, "EI": 0xFB, "DI": 0xF3,
            "XCHG": 0xEB, "XTHL": 0xE3, "SPHL": 0xF9, "PCHL": 0xE9}
_I8080_R8 = _R8
_I8080_RP = _RP
_I8080_ALU = _ALU
_I8080_ALU_IMM = _ALU_IMM
_I8080_JCC = _JCC
_I8080_CCC = _CCC
_I8080_RCC = _RCC
_I8080_IMPLIED = _IMPLIED


class Asm8080(Assembler):
    def _size(self, mn: str, ops: list[str]) -> int:
        if mn in _IMPLIED:
            return 1
        if mn in ("MOV", "LDAX", "STAX", "INR", "DCR", "INX", "DCX",
                  "DAD", "PUSH", "POP", "RST", "RET"):
            return 1
        if mn in ("MVI",):
            return 2
        if mn in ("LXI", "LDA", "STA", "LHLD", "SHLD", "JMP", "CALL",
                  "JNZ", "JZ", "JNC", "JC", "JPO", "JPE", "JP", "JM",
                  "CNZ", "CZ", "CNC", "CC", "CPO", "CPE", "CP", "CM"):
            return 3
        if mn in _ALU:
            return 2 if len(ops) == 1 and ops[0].upper() not in _R8 else 1
        if mn in ("ADI", "ACI", "SUI", "SBI", "ANI", "XRI", "ORI", "CPI"):
            return 2
        if mn in _RCC:
            return 1
        raise AsmError("unknown 8080 instruction %s" % mn)

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        def val(x: str) -> int:
            return _int_value(x, labels)

        if mn in _IMPLIED:
            return bytes([_IMPLIED[mn]])
        if mn == "MOV":
            return bytes([0x40 | (_R8[ops[0].upper()] << 3)
                          | _R8[ops[1].upper()]])
        if mn == "MVI":
            return bytes([0x06 | (_R8[ops[0].upper()] << 3), val(ops[1]) & 0xFF])
        if mn == "LXI":
            return bytes([0x01 | (_RP[ops[0].upper()] << 4)]) + _word(val(ops[1]))
        if mn in ("LDA", "STA", "LHLD", "SHLD"):
            return bytes([{"LDA": 0x3A, "STA": 0x32,
                           "LHLD": 0x2A, "SHLD": 0x22}[mn]]) + _word(val(ops[0]))
        if mn in ("LDAX", "STAX"):
            rp = _RP[ops[0].upper()]
            if rp not in (0, 1):
                raise AsmError("bad 8080 register pair")
            return bytes([(0x0A if mn == "LDAX" else 0x02) | (rp << 4)])
        if mn in _ALU:
            op = ops[-1].upper()
            if op in _R8:
                return bytes([_ALU[mn] | _R8[op]])
            return bytes([_ALU_IMM[mn], val(op) & 0xFF])
        if mn in ("ADI", "ACI", "SUI", "SBI", "ANI", "XRI", "ORI", "CPI"):
            return bytes([_ALU_IMM[{"ADI": "ADD", "ACI": "ADC", "SUI": "SUB",
                                    "SBI": "SBB", "ANI": "ANA", "XRI": "XRA",
                                    "ORI": "ORA", "CPI": "CMP"}[mn]],
                          val(ops[0]) & 0xFF])
        if mn in ("INR", "DCR"):
            return bytes([(0x04 if mn == "INR" else 0x05)
                          | (_R8[ops[0].upper()] << 3)])
        if mn in ("INX", "DCX"):
            return bytes([(0x03 if mn == "INX" else 0x0B)
                          | (_RP[ops[0].upper()] << 4)])
        if mn == "DAD":
            return bytes([0x09 | (_RP[ops[0].upper()] << 4)])
        if mn in _JCC:
            return bytes([0xC2 | (_JCC[mn] << 3)]) + _word(val(ops[0]))
        if mn == "JMP":
            return b"\xC3" + _word(val(ops[0]))
        if mn in _CCC:
            return bytes([0xC4 | (_CCC[mn] << 3)]) + _word(val(ops[0]))
        if mn == "CALL":
            return b"\xCD" + _word(val(ops[0]))
        if mn in _RCC:
            return bytes([0xC0 | (_RCC[mn] << 3)])
        if mn == "RET":
            return b"\xC9"
        if mn in ("PUSH", "POP"):
            rp = {"BC": 0, "B": 0, "DE": 1, "D": 1, "HL": 2, "H": 2,
                  "AF": 3, "PSW": 3}[ops[0].upper()]
            return bytes([(0xC5 if mn == "PUSH" else 0xC1) | (rp << 4)])
        if mn == "RST":
            return bytes([0xC7 | ((val(ops[0]) & 7) << 3)])
        raise AsmError("unknown 8080 instruction %s" % mn)


class Emu8080:
    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def _read(self, addr: int, n: int = 1) -> int:
        return _read_mem(self.mem, addr, n, "little")

    def _write(self, addr: int, v: int) -> None:
        _write_mem(self.mem, addr, bytes([v & 0xFF]))

    def run(self, start: int, max_steps: int = 200000) -> int:
        a = b = c = d = e = h = l = 0
        sp = 0xFFFF
        pc = start & 0xFFFF
        s = z = ac = p = cy = 0

        def imm() -> int:
            nonlocal pc
            v = self._read(pc)
            pc = (pc + 1) & 0xFFFF
            return v

        def word() -> int:
            nonlocal pc
            v = self._read(pc, 2)
            pc = (pc + 2) & 0xFFFF
            return v

        def flags(value: int, carry: int = 0) -> None:
            nonlocal s, z, p, cy
            s = (value >> 7) & 1
            z = int(value == 0)
            p = int((bin(value & 0xFF).count("1") & 1) == 0)
            cy = carry

        def alu(group: int, value: int) -> None:
            nonlocal a, ac
            if group == 0:
                total = a + value
                flags(total & 0xFF, int(total > 0xFF)); a = total & 0xFF
            elif group == 1:
                total = a + value + cy
                flags(total & 0xFF, int(total > 0xFF)); a = total & 0xFF
            elif group == 2:
                result = (a - value) & 0xFF
                flags(result, int(a < value)); a = result
            elif group == 3:
                borrow = value + (1 - cy)
                result = (a - borrow) & 0xFF
                flags(result, int(a < borrow)); a = result
            elif group == 4:
                a &= value; flags(a, 0)
            elif group == 5:
                a ^= value; flags(a, 0)
            elif group == 6:
                a |= value; flags(a, 0)
            else:
                flags((a - value) & 0xFF, int(a < value))

        for _ in range(max_steps):
            op = imm()
            if op == 0x00:
                continue
            if op == 0x76:
                return a
            if op == 0xC9:
                if sp == 0xFFFF:
                    return a
                pc = self._read(sp, 2); sp = (sp + 2) & 0xFFFF
                continue
            if op == 0xCD:
                target = word(); ret = pc
                sp = (sp - 2) & 0xFFFF
                _write_mem(self.mem, sp, ret.to_bytes(2, "little"))
                pc = target
                continue
            if op == 0xC3:
                pc = word(); continue
            if 0x40 <= op <= 0x7F:
                src = op & 7; dst = (op >> 3) & 7
                regs = [b, c, d, e, h, l, 0, a]
                value = self._read((h << 8) | l) if src == 6 else regs[src]
                if dst == 6:
                    self._write((h << 8) | l, value)
                else:
                    regs[dst] = value
                b, c, d, e, h, l, _m, a = regs
                continue
            if 0x80 <= op <= 0xBF:
                src = op & 7
                value = self._read((h << 8) | l) if src == 6 else \
                    [b, c, d, e, h, l, 0, a][src]
                alu((op >> 3) & 7, value)
                continue
            if op in (0xC6, 0xCE, 0xD6, 0xDE, 0xE6, 0xEE, 0xF6, 0xFE):
                alu((op >> 3) & 7, imm())
                continue
            if 0x06 <= op <= 0x3E and (op & 7) == 6:
                value = imm()
                dst = (op >> 3) & 7
                regs = [b, c, d, e, h, l, 0, a]
                if dst == 6:
                    self._write((h << 8) | l, value)
                else:
                    regs[dst] = value
                b, c, d, e, h, l, _m, a = regs
                continue
            if 0x01 <= op <= 0x31 and (op & 0x0F) == 1:
                value = word(); rp = (op >> 4) & 3
                if rp == 0:
                    b, c = value >> 8, value & 0xFF
                elif rp == 1:
                    d, e = value >> 8, value & 0xFF
                elif rp == 2:
                    h, l = value >> 8, value & 0xFF
                else:
                    sp = value
                continue
            if op in (0x3A, 0x32, 0x2A, 0x22):
                addr = word()
                if op == 0x3A:
                    a = self._read(addr)
                elif op == 0x32:
                    self._write(addr, a)
                elif op == 0x2A:
                    l = self._read(addr); h = self._read((addr + 1) & 0xFFFF)
                else:
                    self._write(addr, l); self._write((addr + 1) & 0xFFFF, h)
                continue
            if op in (0x0A, 0x1A, 0x02, 0x12):
                rp = (op >> 4) & 1
                addr = (b << 8) | c if rp == 0 else (d << 8) | e
                if op in (0x0A, 0x1A):
                    a = self._read(addr)
                else:
                    self._write(addr, a)
                continue
            if op in (0x04, 0x0C, 0x14, 0x1C, 0x24, 0x2C, 0x34, 0x3C,
                      0x05, 0x0D, 0x15, 0x1D, 0x25, 0x2D, 0x35, 0x3D):
                dst = (op >> 3) & 7
                regs = [b, c, d, e, h, l, 0, a]
                value = self._read((h << 8) | l) if dst == 6 else regs[dst]
                # INR encodings have bit0..2 == 4, DCR == 5
                value = (value + (1 if (op & 7) == 4 else -1)) & 0xFF
                s = (value >> 7) & 1          # INR/DCR set Z/S/P, never CY
                z = int(value == 0)
                p = int(bin(value).count("1") % 2 == 0)
                if dst == 6:
                    self._write((h << 8) | l, value)
                else:
                    regs[dst] = value
                b, c, d, e, h, l, _m, a = regs
                continue
            if op in (0x03, 0x13, 0x23, 0x33, 0x0B, 0x1B, 0x2B, 0x3B):
                rp = (op >> 4) & 3
                # INX encodings are 03/13/23/33 (bit3 clear); DCX 0B/1B/2B/3B
                delta = 1 if (op & 0x08) == 0 else -1
                if rp == 0:
                    v = ((b << 8) | c) + delta; b, c = (v & 0xFFFF) >> 8, v & 0xFF
                elif rp == 1:
                    v = ((d << 8) | e) + delta; d, e = (v & 0xFFFF) >> 8, v & 0xFF
                elif rp == 2:
                    v = ((h << 8) | l) + delta; h, l = (v & 0xFFFF) >> 8, v & 0xFF
                else:
                    sp = (sp + delta) & 0xFFFF
                continue
            if 0xC2 <= op <= 0xFA and (op & 0xC7) == 0xC2:
                target = word()
                cc = (op >> 3) & 7
                if self._cc(cc, z, cy, s, p):
                    pc = target
                continue
            if 0xC4 <= op <= 0xFC and (op & 0xC7) == 0xC4:
                target = word()
                if self._cc((op >> 3) & 7, z, cy, s, p):
                    ret = pc
                    sp = (sp - 2) & 0xFFFF
                    _write_mem(self.mem, sp, ret.to_bytes(2, "little"))
                    pc = target
                continue
            if 0xC0 <= op <= 0xF8 and (op & 0xC7) == 0xC0:
                if self._cc((op >> 3) & 7, z, cy, s, p):
                    if sp == 0xFFFF:
                        return a
                    pc = self._read(sp, 2); sp = (sp + 2) & 0xFFFF
                continue
            if op in (0xC5, 0xD5, 0xE5, 0xF5, 0xC1, 0xD1, 0xE1, 0xF1):
                rp = (op >> 4) & 3
                pair = [(b << 8) | c, (d << 8) | e, (h << 8) | l,
                        (a << 8) | (s << 7 | z << 6 | p << 2 | cy)][rp]
                if op & 1:
                    pair = self._read(sp, 2); sp = (sp + 2) & 0xFFFF
                    if rp == 0:
                        b, c = pair >> 8, pair & 0xFF
                    elif rp == 1:
                        d, e = pair >> 8, pair & 0xFF
                    elif rp == 2:
                        h, l = pair >> 8, pair & 0xFF
                    else:
                        a, flags_byte = pair >> 8, pair & 0xFF
                        s, z, p, cy = (flags_byte >> 7) & 1, (flags_byte >> 6) & 1, \
                            (flags_byte >> 2) & 1, flags_byte & 1
                else:
                    sp = (sp - 2) & 0xFFFF
                    _write_mem(self.mem, sp, pair.to_bytes(2, "little"))
                continue
            if (op & 0xC7) == 0xC7:
                return a
            if op == 0xEB:
                d, h = h, d; e, l = l, e; continue
            if op == 0xE3:
                v = self._read(sp, 2)
                _write_mem(self.mem, sp, ((h << 8) | l).to_bytes(2, "little"))
                h, l = v >> 8, v & 0xFF
                continue
            if op == 0xF9:
                sp = (h << 8) | l; continue
            if op == 0xE9:
                pc = (h << 8) | l; continue
            if op in (0xFB, 0xF3):
                continue
            raise AsmError("unsupported 8080 opcode %02X" % op)
        raise AsmError("8080 emulator step limit")

    @staticmethod
    def _cc(cc: int, z: int, cy: int, s: int, p: int) -> bool:
        if cc == 0:
            return not z
        if cc == 1:
            return bool(z)
        if cc == 2:
            return not cy
        if cc == 3:
            return bool(cy)
        if cc == 4:
            return not p
        if cc == 5:
            return bool(p)
        if cc == 6:
            return not s
        return bool(s)