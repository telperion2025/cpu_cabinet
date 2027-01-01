# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""z80 backend for the SOPHIE inline assembler."""
from __future__ import annotations

import re
from typing import Any

from .common import AsmError, Assembler, _int_value, _word

# ---------------------------------------------------------------------------
# Z80
# ---------------------------------------------------------------------------

_Z80_R8 = {"B": 0, "C": 1, "D": 2, "E": 3, "H": 4, "L": 5, "(HL)": 6, "A": 7}
_Z80_R16 = {"BC": 0, "DE": 1, "HL": 2, "SP": 3}
_Z80_CC = {"NZ": 0, "Z": 1, "NC": 2, "C": 3, "PO": 4, "PE": 5, "P": 6, "M": 7}
_Z80_INDEX = {"IX": 0xDD, "IY": 0xFD}
_Z80_INDEX_RE = re.compile(r"\(\s*(IX|IY)\s*([+-]\s*\d+)?\s*\)",
                           re.IGNORECASE)


def _index_disp(spec: str) -> tuple[int, int] | None:
    m = _Z80_INDEX_RE.fullmatch(spec.strip())
    if not m:
        return None
    prefix = _Z80_INDEX[m.group(1).upper()]
    disp = int((m.group(2) or "0").replace(" ", ""))
    if not -128 <= disp <= 127:
        raise AsmError("index displacement out of range")
    return prefix, disp
_Z80_ALU = {"ADD": 0x80, "ADC": 0x88, "SUB": 0x90, "SBC": 0x98,
            "AND": 0xA0, "XOR": 0xA8, "OR": 0xB0, "CP": 0xB8}
_Z80_ALU_IMM = {"ADD": 0xC6, "ADC": 0xCE, "SUB": 0xD6, "SBC": 0xDE,
                "AND": 0xE6, "XOR": 0xEE, "OR": 0xF6, "CP": 0xFE}
_Z80_IO_R8 = {"B": 0, "C": 1, "D": 2, "E": 3, "H": 4, "L": 5, "A": 7}


class AsmZ80(Assembler):
    def _size(self, mn: str, ops: list[str]) -> int:
        if mn in ("NOP", "HALT", "DI", "EI", "RET", "EXX", "CPL",
                  "CCF", "SCF", "RLCA", "RRCA", "RLA", "RRA", "DAA") \
                and not ops:
            return 1
        if mn == "EX" and len(ops) == 2:
            if ops[0].upper() == "(SP)" and ops[1].upper() in _Z80_INDEX:
                return 2
            return 1
        if mn in ("BIT", "SET", "RES", "RLC", "RRC", "RL", "RR",
                  "SLA", "SRA", "SLL", "SRL"):
            return 2
        if mn in ("NEG", "RETI", "RETN", "LDI", "LDIR", "LDD", "LDDR",
                  "CPI", "CPIR", "CPD", "CPDR", "INI", "INIR", "IND",
                  "INDR", "OUTI", "OTIR", "OUTD", "OTDR"):
            return 2
        if mn == "IM":
            return 2
        if mn in ("RRD", "RLD"):
            return 2
        if mn in ("IN", "OUT"):
            return 2
        if mn == "LD" and len(ops) == 2 and (
                (ops[0].upper() in ("I", "R") and ops[1].upper() == "A") or
                (ops[0].upper() == "A" and ops[1].upper() in ("I", "R"))):
            return 2
        if mn in ("ADC", "SBC") and len(ops) == 2 and \
                ops[0].upper() == "HL" and ops[1].upper() in _Z80_R16:
            return 2
        if mn == "RST":
            return 1
        if mn in ("PUSH", "POP") and ops and ops[0].upper() in _Z80_INDEX:
            return 2
        if mn in ("INC", "DEC") and ops and ops[0].upper() in _Z80_INDEX:
            return 2
        if mn == "JP" and len(ops) == 1 and ops[0].upper() in ("(IX)", "(IY)"):
            return 2
        if mn == "JP" and len(ops) == 1 and ops[0].upper() == "(HL)":
            return 1
        if mn == "ADD" and len(ops) == 2 and ops[0].upper() in _Z80_INDEX:
            return 2
        if mn == "LD" and (ops[0].upper() in _Z80_INDEX or
                           (len(ops) > 1 and ops[1].upper() in _Z80_INDEX)):
            if len(ops) == 2 and ops[0].upper() == "SP" and \
                    ops[1].upper() in _Z80_INDEX:
                return 2
            return 4
        if mn == "LD" and any(_index_disp(o) for o in ops):
            left = _index_disp(ops[0])
            right = _index_disp(ops[1])
            if left is None and ops[1].upper() in _Z80_R8:
                return 3
            if left is not None and right is None:
                return 3 if ops[1].upper() in _Z80_R8 or                     ops[1].startswith("(") is False else 4
            return 4
        if mn in ("INC", "DEC") and len(ops) == 1 and _index_disp(ops[0]):
            return 3
        if mn in _Z80_ALU and any(_index_disp(o) for o in ops):
            return 3
        if mn in ("BIT", "SET", "RES") and len(ops) == 2 and \
                _index_disp(ops[1]):
            return 4
        if mn == "RET" and len(ops) == 1:
            return 1
        if mn == "LD":
            a, b = ops
            au0, bu0 = a.upper(), b.upper()
            if au0 == "A" and bu0 in ("(BC)", "(DE)"):
                return 1
            if au0 in ("(BC)", "(DE)") and bu0 == "A":
                return 1
            if a.upper() in _Z80_R16 and b.upper() not in _Z80_R16:
                return 3
            if a.upper() == "A" and b.startswith("("):
                return 3
            if a.startswith("(") and b.upper() == "A":
                return 3
            if a.upper() == "(HL)" and b.upper() not in _Z80_R8:
                return 2
            if b.upper() in _Z80_R8:
                return 1
            if b.upper() == "(HL)":
                return 1
            return 2
        if mn in ("INC", "DEC"):
            return 1 if ops[0].upper() in _Z80_R8 else 1 if ops[0].upper() == "(HL)" else 1
        if mn in ("JP", "CALL"):
            return 3 if len(ops) == 1 else 3
        if mn in ("JR", "DJNZ"):
            return 2
        if mn in ("PUSH", "POP"):
            return 1
        if mn in _Z80_ALU and ops:
            idx = _index_disp(ops[-1])
            if idx is not None:
                return 3
        if mn in _Z80_ALU:
            op = ops[-1].upper()
            return 2 if op not in _Z80_R8 else 1
        raise AsmError("unknown Z80 instruction %s" % mn)


    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        def val(x: str) -> int: return _int_value(x, labels)
        if mn == "NOP": return b"\x00"
        if mn == "HALT": return b"\x76"
        if mn in ("RLCA", "RRCA", "RLA", "RRA", "DAA"):
            return bytes([{"RLCA": 0x07, "RRCA": 0x0F, "RLA": 0x17,
                           "RRA": 0x1F, "DAA": 0x27}[mn]])
        if mn == "RRD": return b"\xED\x67"
        if mn == "RLD": return b"\xED\x6F"
        if mn == "LD" and len(ops) == 2:
            au0, bu0 = ops[0].upper(), ops[1].upper()
            if au0 in ("I", "R") and bu0 == "A":
                return bytes([0xED, 0x47 if au0 == "I" else 0x4F])
            if au0 == "A" and bu0 in ("I", "R"):
                return bytes([0xED, 0x57 if bu0 == "I" else 0x5F])
        if mn == "EX" and len(ops) == 2 and \
                ops[0].upper() == "(SP)" and ops[1].upper() in _Z80_INDEX:
            return bytes([_Z80_INDEX[ops[1].upper()], 0xE3])
        if mn in ("ADC", "SBC") and len(ops) == 2 and \
                ops[0].upper() == "HL" and ops[1].upper() in _Z80_R16:
            base = 0x4A if mn == "ADC" else 0x42
            return bytes([0xED, base + (_Z80_R16[ops[1].upper()] << 4)])
        if mn == "IN" and len(ops) == 2 and ops[0].upper() == "F" and \
                ops[1].upper() == "(C)":
            return b"\xED\x70"
        if mn == "OUT" and len(ops) == 2 and ops[0].upper() == "(C)" and \
                ops[1].upper() == "0":
            return b"\xED\x71"
        if mn == "DI": return b"\xF3"
        if mn == "EI": return b"\xFB"
        if mn == "RET":
            return b"\xC9" if not ops else bytes([0xC0 | (_Z80_CC[ops[0].upper()] << 3)])
        if mn == "LD":
            a, b = ops
            au, bu = a.upper(), b.upper()
            if au == "A" and bu in ("(BC)", "(DE)"):
                return bytes([0x0A if bu == "(BC)" else 0x1A])
            if au in ("(BC)", "(DE)") and bu == "A":
                return bytes([0x02 if au == "(BC)" else 0x12])
            left_idx = _index_disp(a)
            right_idx = _index_disp(b)
            if right_idx is not None:
                pfx, disp = right_idx
                if au in _Z80_R8 and au != "(HL)":
                    return bytes([pfx, 0x46 | (_Z80_R8[au] << 3), disp & 0xFF])
                if left_idx is not None:
                    if bu in _Z80_R8 and bu != "(HL)":
                        return bytes([pfx, 0x70 | _Z80_R8[bu], disp & 0xFF])
                    return bytes([pfx, 0x36, disp & 0xFF, val(b) & 0xFF])
                raise AsmError("bad indexed LD operands")
            if left_idx is not None:
                pfx, disp = left_idx
                if bu in _Z80_R8 and bu != "(HL)":
                    return bytes([pfx, 0x70 | _Z80_R8[bu], disp & 0xFF])
                return bytes([pfx, 0x36, disp & 0xFF, val(b) & 0xFF])
            if au in _Z80_INDEX:
                pfx = _Z80_INDEX[au]
                if bu.startswith("(") and bu.endswith(")"):
                    return bytes([pfx, 0x2A]) + _word(val(bu[1:-1]))
                return bytes([pfx, 0x21]) + _word(val(b))
            if bu in _Z80_INDEX:
                pfx = _Z80_INDEX[bu]
                if au.startswith("(") and au.endswith(")"):
                    return bytes([pfx, 0x22]) + _word(val(au[1:-1]))
                if au == "SP":
                    return bytes([pfx, 0xF9])
                raise AsmError("bad LD index operands")
            if au.startswith("(") and au.endswith(")") and au != "(HL)" \
                    and bu in _Z80_R16:
                target = val(au[1:-1])
                if bu == "HL":
                    return b"\x22" + _word(target)
                base = {"BC": 0x43, "DE": 0x53, "SP": 0x73}[bu]
                return b"\xED" + bytes([base]) + _word(target)
            if bu.startswith("(") and bu.endswith(")") and bu != "(HL)" \
                    and au in _Z80_R16:
                target = val(bu[1:-1])
                if au == "HL":
                    return b"\x2A" + _word(target)
                base = {"BC": 0x4B, "DE": 0x5B, "SP": 0x7B}[au]
                return b"\xED" + bytes([base]) + _word(target)
            if au in _Z80_R16 and bu not in _Z80_R16:
                return bytes([0x01 | (_Z80_R16[au] << 4)]) + _word(val(b))
            if au == "(HL)" and bu not in _Z80_R8:
                return bytes([0x36, val(b) & 0xFF])
            if au == "A" and bu.startswith("(") and bu != "(HL)":
                return b"\x3A" + _word(val(bu[1:-1]))
            if au.startswith("(") and au != "(HL)" and bu == "A":
                return b"\x32" + _word(val(au[1:-1]))
            if au in _Z80_R8 and bu in _Z80_R8:
                return bytes([0x40 | (_Z80_R8[au] << 3) | _Z80_R8[bu]])
            if au in _Z80_R8:
                return bytes([0x06 | (_Z80_R8[au] << 3), val(b) & 0xFF])
            raise AsmError("bad LD operands")
        if mn in ("INC", "DEC"):
            r = ops[0].upper()
            if r in _Z80_INDEX:
                return bytes([_Z80_INDEX[r], 0x23 if mn == "INC" else 0x2B])
            idx = _index_disp(r)
            if idx is not None:
                return bytes([idx[0], 0x34 if mn == "INC" else 0x35,
                              idx[1] & 0xFF])
            if r in _Z80_R16:
                base = 0x03 if mn == "INC" else 0x0B
                return bytes([base + (_Z80_R16[r] << 4)])
            if r == "(HL)":
                return bytes([0x34 if mn == "INC" else 0x35])
            base = 0x04 if mn == "INC" else 0x05
            return bytes([base + (_Z80_R8[r] << 3)])
        if mn in ("JP", "CALL"):
            if len(ops) == 1 and ops[0].upper() in ("(IX)", "(IY)"):
                return bytes([_Z80_INDEX[ops[0].upper()[1:-1]], 0xE9])
            if len(ops) == 1 and ops[0].upper() == "(HL)":
                return b"\xE9"
            if len(ops) == 2:
                cc_name, target_name = ops
                base = 0xC2 if mn == "JP" else 0xC4
                return bytes([base | (_Z80_CC[cc_name.upper()] << 3)]) + _word(val(target_name))
            return bytes([0xC3 if mn == "JP" else 0xCD]) + _word(val(ops[0]))
        if mn == "JR":
            jcc: str | None = None
            target_name = ops[0]
            if len(ops) == 2:
                jcc, target_name = ops
            off = val(target_name) - (pc + 2)
            if not -128 <= off <= 127:
                raise AsmError("JR out of range")
            base = 0x18 if jcc is None else 0x20 | (_Z80_CC[jcc.upper()] << 3)
            return bytes([base, off & 0xFF])
        if mn == "DJNZ":
            off = val(ops[0]) - (pc + 2)
            if not -128 <= off <= 127:
                raise AsmError("DJNZ out of range")
            return bytes([0x10, off & 0xFF])
        if mn in ("PUSH", "POP"):
            r = ops[0].upper()
            if r in _Z80_INDEX:
                return bytes([_Z80_INDEX[r], 0xE5 if mn == "PUSH" else 0xE1])
            reg = 3 if r == "AF" else _Z80_R16.get(r)
            if reg is None: raise AsmError("bad PUSH/POP")
            return bytes([(0xC5 if mn == "PUSH" else 0xC1) | (reg << 4)])
        if mn == "ADD" and len(ops) == 2 and \
                ops[0].upper() in _Z80_INDEX and ops[1].upper() in _Z80_R16:
            return bytes([_Z80_INDEX[ops[0].upper()],
                          0x09 + (_Z80_R16[ops[1].upper()] << 4)])
        if mn == "ADD" and len(ops) == 2 and \
                ops[0].upper() == "HL" and ops[1].upper() in _Z80_R16:
            return bytes([0x09 + (_Z80_R16[ops[1].upper()] << 4)])
        if mn in ("BIT", "SET", "RES") and len(ops) == 2:
            idx = _index_disp(ops[1])
            if idx is not None:
                bit = int(val(ops[0])) & 7
                base = {"BIT": 0x40, "SET": 0xC0, "RES": 0x80}[mn]
                return bytes([idx[0], 0xCB, idx[1] & 0xFF,
                              base | (bit << 3) | 0x06])
        if mn in ("BIT", "SET", "RES"):
            bit = int(val(ops[0])) & 7
            reg_name = ops[1].upper()
            base = {"BIT": 0x40, "SET": 0xC0, "RES": 0x80}[mn]
            return bytes([0xCB, base | (bit << 3) | _Z80_R8[reg_name]])
        if mn in ("RLC", "RRC", "RL", "RR", "SLA", "SRA", "SLL", "SRL"):
            reg_name = ops[0].upper()
            base = {"RLC": 0x00, "RRC": 0x08, "RL": 0x10, "RR": 0x18,
                    "SLA": 0x20, "SRA": 0x28, "SLL": 0x30,
                    "SRL": 0x38}[mn]
            return bytes([0xCB, base | _Z80_R8[reg_name]])
        if mn == "EX" and [o.upper() for o in ops] == ["DE", "HL"]:
            return b"\xEB"
        if mn == "EXX":
            return b"\xD9"
        if mn == "CPL":
            return b"\x2F"
        if mn == "CCF":
            return b"\x3F"
        if mn == "SCF":
            return b"\x37"
        if mn in ("LDI", "LDIR", "LDD", "LDDR", "CPI", "CPIR", "CPD",
                  "CPDR", "INI", "INIR", "IND", "INDR", "OUTI", "OTIR",
                  "OUTD", "OTDR"):
            opcode = {"LDI": 0xA0, "LDIR": 0xB0, "LDD": 0xA8, "LDDR": 0xB8,
                      "CPI": 0xA1, "CPIR": 0xB1, "CPD": 0xA9, "CPDR": 0xB9,
                      "INI": 0xA2, "INIR": 0xB2, "IND": 0xAA, "INDR": 0xBA,
                      "OUTI": 0xA3, "OTIR": 0xB3, "OUTD": 0xAB,
                      "OTDR": 0xBB}[mn]
            return bytes([0xED, opcode])
        if mn == "EX" and [o.upper() for o in ops] == ["AF", "AF'"]:
            return b"\x08"
        if mn == "EX" and [o.upper() for o in ops] == ["(SP)", "HL"]:
            return b"\xE3"
        if mn == "NEG":
            return b"\xED\x44"
        if mn == "RETI":
            return b"\xED\x4D"
        if mn == "RETN":
            return b"\xED\x45"
        if mn == "IM":
            return {0: b"\xED\x46", 1: b"\xED\x56",
                    2: b"\xED\x5E"}[int(val(ops[0])) & 3]
        if mn == "IN":
            if len(ops) == 2 and ops[0].upper() == "A" and \
                    ops[1].startswith("(") and ops[1].upper() != "(C)":
                return bytes([0xDB, val(ops[1][1:-1]) & 0xFF])
            if len(ops) == 2 and ops[1].upper() == "(C)":
                r = ops[0].upper()
                if r in _Z80_IO_R8:
                    return bytes([0xED, 0x40 | (_Z80_IO_R8[r] << 3)])
            raise AsmError("bad IN operands")
        if mn == "OUT":
            if len(ops) == 2 and ops[0].upper() != "(C)" and \
                    ops[1].upper() == "A" and ops[0].startswith("("):
                return bytes([0xD3, val(ops[0][1:-1]) & 0xFF])
            if len(ops) == 2 and ops[0].upper() == "(C)":
                r = ops[1].upper()
                if r in _Z80_IO_R8:
                    return bytes([0xED, 0x41 | (_Z80_IO_R8[r] << 3)])
            raise AsmError("bad OUT operands")
        if mn == "RST":
            n = int(val(ops[0]))
            if n % 8 or not 0 <= n <= 0x38:
                raise AsmError("bad RST target")
            return bytes([0xC7 | n])
        if mn in _Z80_ALU and ops:
            idx = _index_disp(ops[-1])
            if idx is not None:
                return bytes([idx[0], _Z80_ALU[mn] | 0x06, idx[1] & 0xFF])
        if mn in _Z80_ALU:
            op = ops[-1].upper()
            if mn == "ADD" and len(ops) == 2:
                op = ops[1].upper()
            if op in _Z80_R8:
                return bytes([_Z80_ALU[mn] | _Z80_R8[op]])
            return bytes([_Z80_ALU_IMM[mn], val(op) & 0xFF])
        raise AsmError("unknown Z80 instruction %s" % mn)


def _z80_cc(cc: int, f: int) -> bool:
    z = bool(f & 0x40)
    c = bool(f & 0x01)
    s = bool(f & 0x80)
    p = bool(f & 0x04)
    if cc == 0:
        return not z
    if cc == 1:
        return z
    if cc == 2:
        return not c
    if cc == 3:
        return c
    if cc == 4:
        return not p
    if cc == 5:
        return p
    if cc == 6:
        return not s
    return s


def _z80_alu(a: int, v: int, group: int, f: int) -> tuple[int, int]:
    carry = f & 0x01
    orig = a
    half = 0
    nflag = 0
    overflow = 0
    parity = 0
    if group == 0:                                    # ADD
        total = a + v
        half = int((a & 0x0F) + (v & 0x0F) > 0x0F)
        carry = int(total > 0xFF)
        result = total & 0xFF
        overflow = int((~(a ^ v) & (a ^ result) & 0x80) != 0)
    elif group == 1:                                  # ADC
        total = a + v + carry
        half = int((a & 0x0F) + (v & 0x0F) + (f & 1) > 0x0F)
        carry = int(total > 0xFF)
        result = total & 0xFF
        overflow = int((~(a ^ v) & (a ^ result) & 0x80) != 0)
    elif group == 2:                                  # SUB
        result = (a - v) & 0xFF
        half = int((a & 0x0F) < (v & 0x0F))
        carry = int(a < v)
        nflag = 1
        overflow = int(((a ^ v) & (a ^ result) & 0x80) != 0)
    elif group == 3:                                  # SBC
        borrow = 1 - carry
        result = (a - v - borrow) & 0xFF
        half = int((a & 0x0F) < ((v & 0x0F) + borrow))
        carry = int(a < v + borrow)
        nflag = 1
        overflow = int(((a ^ v) & (a ^ result) & 0x80) != 0)
    elif group == 4:                                  # AND
        result = a & v
        half = 1
        carry = 0
        parity = int((bin(result).count("1") & 1) == 0)
    elif group == 5:                                  # XOR
        result = a ^ v
        carry = 0
        parity = int((bin(result).count("1") & 1) == 0)
    elif group == 6:                                  # OR
        result = a | v
        carry = 0
        parity = int((bin(result).count("1") & 1) == 0)
    else:                                             # CP
        result = (a - v) & 0xFF
        half = int((a & 0x0F) < (v & 0x0F))
        carry = int(a < v)
        nflag = 1
        overflow = int(((a ^ v) & (a ^ result) & 0x80) != 0)
        return orig, ((result & 0x80) | (0x40 if result == 0 else 0) |
                      (half << 4) | (overflow << 2) | (nflag << 1) | carry)
    flag_pv = parity if group >= 4 else overflow
    flags = ((result & 0x80) | (0x40 if result == 0 else 0) |
             (half << 4) | (flag_pv << 2) | (nflag << 1) | carry)
    return (orig if group == 7 else result), flags


class EmuZ80:
    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def run(self, start: int, max_steps: int = 500000) -> int:
        a = b = c = d = e = h = l = 0
        ix = iy = 0
        a2 = f2 = 0
        b2 = c2 = d2 = e2 = h2 = l2 = 0
        i_reg = r_reg = 0
        iff2 = 0
        f = 0
        sp = 0xFFFC
        pc = start & 0xFFFF
        self.mem[0xFFFC] = 0xFF
        self.mem[0xFFFD] = 0xFF
        for _ in range(max_steps):
            if pc == 0xFFFF:
                return a
            op = self.mem[pc]; pc = (pc + 1) & 0xFFFF
            def imm() -> int:
                nonlocal pc
                v = self.mem[pc]; pc = (pc + 1) & 0xFFFF; return v
            def word() -> int:
                lo = imm(); hi = imm(); return lo | (hi << 8)
            if op in (0xDD, 0xFD):                # IX/IY prefix
                which = op
                op2 = imm()
                idx = ix if which == 0xDD else iy
                if op2 == 0x21:
                    idx = word()
                elif op2 == 0x22:
                    addr = word(); self.mem[addr] = idx & 0xFF
                    self.mem[(addr + 1) & 0xFFFF] = idx >> 8
                elif op2 == 0x2A:
                    addr = word(); idx = self.mem[addr] | (self.mem[(addr + 1) & 0xFFFF] << 8)
                elif op2 == 0xF9:
                    sp = idx
                elif op2 in (0xE5, 0xE1):
                    if op2 == 0xE5:
                        sp = (sp - 1) & 0xFFFF; self.mem[sp] = idx >> 8
                        sp = (sp - 1) & 0xFFFF; self.mem[sp] = idx & 0xFF
                    else:
                        lo = self.mem[sp]; sp = (sp + 1) & 0xFFFF
                        hi = self.mem[sp]; sp = (sp + 1) & 0xFFFF
                        idx = lo | (hi << 8)
                elif op2 in (0x09, 0x19, 0x29, 0x39):
                    rr = {0x09: (b << 8) | c, 0x19: (d << 8) | e,
                          0x29: idx, 0x39: sp}[op2]
                    idx = (idx + rr) & 0xFFFF
                elif op2 in (0x23, 0x2B):
                    idx = (idx + (1 if op2 == 0x23 else -1)) & 0xFFFF
                elif op2 == 0xE3:
                    lo = self.mem[sp]
                    hi = self.mem[(sp + 1) & 0xFFFF]
                    self.mem[sp] = idx & 0xFF
                    self.mem[(sp + 1) & 0xFFFF] = idx >> 8
                    idx = lo | (hi << 8)
                elif op2 in (0x34, 0x35):
                    d = imm(); d = d - 256 if d & 0x80 else d
                    addr = (idx + d) & 0xFFFF
                    val = (self.mem[addr] + (1 if op2 == 0x34 else -1)) & 0xFF
                    self.mem[addr] = val
                    f = (f & 0xFE) | 0
                elif op2 == 0x36:
                    d = imm(); d = d - 256 if d & 0x80 else d
                    self.mem[(idx + d) & 0xFFFF] = imm()
                elif 0x70 <= op2 <= 0x77:
                    d = imm(); d = d - 256 if d & 0x80 else d
                    addr = (idx + d) & 0xFFFF
                    r = op2 & 7
                    if r != 6:
                        idxregs = [b, c, d, e, h, l, 0, a]
                        self.mem[addr] = idxregs[r]
                elif 0x46 <= op2 <= 0x7E and (op2 & 7) == 6:
                    d = imm(); d = d - 256 if d & 0x80 else d
                    addr = (idx + d) & 0xFFFF
                    r = (op2 >> 3) & 7
                    if r != 6:
                        idxregs = [b, c, d, e, h, l, 0, a]
                        idxregs[r] = self.mem[addr]
                        b, c, d, e, h, l, _hl, a = idxregs
                elif 0x86 <= op2 <= 0xBE and (op2 & 7) == 6:
                    d = imm(); d = d - 256 if d & 0x80 else d
                    a, f = _z80_alu(a, self.mem[(idx + d) & 0xFFFF],
                                    (op2 >> 3) & 7, f)
                elif op2 == 0xCB:
                    d = imm(); d = d - 256 if d & 0x80 else d
                    cb = imm(); addr = (idx + d) & 0xFFFF
                    bit = (cb >> 3) & 7
                    group = cb >> 6
                    val = self.mem[addr]
                    if group == 1:
                        f = (f & 0xFE) | (0x40 if not val & (1 << bit) else 0)
                        f |= 0x10
                    else:
                        if group == 2:
                            val &= ~(1 << bit)
                        elif group == 3:
                            val |= (1 << bit)
                        else:
                            base = cb & 0x38
                            if base == 0x00:
                                cflag = val >> 7; val = ((val << 1) | cflag) & 0xFF
                            elif base == 0x08:
                                cflag = val & 1; val = (val >> 1) | (cflag << 7)
                            elif base == 0x10:
                                old = f & 1; cflag = val >> 7
                                val = ((val << 1) | old) & 0xFF
                            elif base == 0x18:
                                old = f & 1; cflag = val & 1
                                val = (val >> 1) | (old << 7)
                            elif base == 0x20:
                                cflag = val >> 7; val = (val << 1) & 0xFF
                            elif base == 0x28:
                                cflag = val & 1; val = (val >> 1) | (val & 0x80)
                            elif base == 0x30:
                                cflag = val >> 7; val = ((val << 1) | 1) & 0xFF
                            else:
                                cflag = val & 1; val >>= 1
                            f = (f & 0xFE) | cflag
                        self.mem[addr] = val
                elif op2 == 0xE9:
                    pc = idx
                else:
                    raise AsmError("unsupported Z80 index opcode %02X" % op2)
                if which == 0xDD:
                    ix = idx
                else:
                    iy = idx
                continue
            if op == 0xDB:                       # IN A,(n)
                a = 0xFF; imm()
            elif op == 0xD3:                     # OUT (n),A
                imm()
            elif op == 0x00: pass
            elif op == 0x76: return a
            elif op == 0x08:                     # EX AF,AF'
                a, a2 = a2, a; f, f2 = f2, f
            elif op == 0xE3:                     # EX (SP),HL
                lo = self.mem[sp]; hi = self.mem[(sp + 1) & 0xFFFF]
                self.mem[sp] = l; self.mem[(sp + 1) & 0xFFFF] = h
                h, l = hi, lo
            elif op == 0xEB:                     # EX DE,HL
                d, h = h, d; e, l = l, e
            elif op == 0xD9:                     # EXX
                b, b2 = b2, b; c, c2 = c2, c
                d, d2 = d2, d; e, e2 = e2, e
                h, h2 = h2, h; l, l2 = l2, l
            elif op == 0x22:                     # LD (nn),HL
                addr = word(); self.mem[addr] = l
                self.mem[(addr + 1) & 0xFFFF] = h
            elif op == 0x2A:                     # LD HL,(nn)
                addr = word(); l = self.mem[addr]
                h = self.mem[(addr + 1) & 0xFFFF]
            elif op == 0xF9:                     # LD SP,HL
                sp = (h << 8) | l
            elif op in (0x02, 0x12):             # LD (BC/DE),A
                addr = ((b << 8) | c) if op == 0x02 else ((d << 8) | e)
                self.mem[addr] = a
            elif op in (0x0A, 0x1A):             # LD A,(BC/DE)
                addr = ((b << 8) | c) if op == 0x0A else ((d << 8) | e)
                a = self.mem[addr]
            elif op in (0x09, 0x19, 0x29, 0x39): # ADD HL,rr
                rr = {0x09: (b << 8) | c, 0x19: (d << 8) | e,
                      0x29: (h << 8) | l, 0x39: sp}[op]
                total = ((h << 8) | l) + rr
                f = (f & 0x40) | (0x01 if total > 0xFFFF else 0) | \
                    (0x10 if ((h << 8) | l) & 0xFFF and total & 0x1000 else 0)
                h, l = (total >> 8) & 0xFF, total & 0xFF
            elif op == 0x07:                     # RLCA
                cflag = a >> 7
                a = ((a << 1) | cflag) & 0xFF
                f = (f & 0xC4) | (a & 0x28) | cflag
            elif op == 0x0F:                     # RRCA
                cflag = a & 1
                a = (a >> 1) | (cflag << 7)
                f = (f & 0xC4) | (a & 0x28) | cflag
            elif op == 0x17:                     # RLA
                old = f & 1
                cflag = a >> 7
                a = ((a << 1) | old) & 0xFF
                f = (f & 0xC4) | (a & 0x28) | cflag
            elif op == 0x1F:                     # RRA
                old = f & 1
                cflag = a & 1
                a = (a >> 1) | (old << 7)
                f = (f & 0xC4) | (a & 0x28) | cflag
            elif op == 0x27:                     # DAA
                old_a = a
                correction = 0
                new_c = f & 1
                if (a & 0x0F) > 9 or f & 0x10:
                    correction |= 6
                if a > 0x99 or f & 1:
                    correction |= 0x60
                    new_c = 1
                if f & 0x02:
                    a = (a - correction) & 0xFF
                else:
                    a = (a + correction) & 0xFF
                half = 0x10 if (old_a ^ a) & 0x10 else 0
                parity = int((bin(a).count("1") & 1) == 0)
                f = ((a & 0x80) | (0x40 if a == 0 else 0) | half |
                     (parity << 2) | (f & 0x02) | new_c)
            elif op == 0x2F:                     # CPL
                a = (~a) & 0xFF
                f = (f & 0xC5) | 0x02 | 0x10
            elif op == 0x3F:                     # CCF
                f = (f & 0xFE) | (0 if f & 1 else 1)
                f = (f & 0xED) | 0x10
            elif op == 0x37:                     # SCF
                f = (f & 0xEC) | 0x01 | 0x10
            elif op == 0xE9:                     # JP (HL)
                pc = (h << 8) | l
            elif op == 0xCB:
                cb = imm(); r = cb & 7; bit = (cb >> 3) & 7
                cbregs = [b, c, d, e, h, l, 0, a]
                val = self.mem[(h << 8) | l] if r == 6 else cbregs[r]
                if cb < 0x40:                     # rotates/shifts
                    if cb < 0x08:                 # RLC
                        cflag = val >> 7; val = ((val << 1) | cflag) & 0xFF
                    elif cb < 0x10:               # RRC
                        cflag = val & 1; val = (val >> 1) | (cflag << 7)
                    elif cb < 0x18:               # RL
                        old = f & 1; cflag = val >> 7
                        val = ((val << 1) | old) & 0xFF
                    elif cb < 0x20:               # RR
                        old = f & 1; cflag = val & 1
                        val = (val >> 1) | (old << 7)
                    elif cb < 0x28:               # SLA
                        cflag = val >> 7; val = (val << 1) & 0xFF
                    elif cb < 0x30:               # SRA
                        cflag = val & 1
                        val = (val >> 1) | (val & 0x80)
                    elif cb < 0x38:               # SLL
                        cflag = val >> 7; val = ((val << 1) | 1) & 0xFF
                    else:                         # SRL
                        cflag = val & 1; val >>= 1
                    f = (f & 0xFE) | cflag
                    f = (f & 0x7F) | (0x80 if val & 0x80 else 0)
                    f = (f & 0xBF) | (0x40 if val == 0 else 0)
                else:
                    group = cb >> 6
                    if group == 1:                # BIT
                        f = (f & 0xFE) | (0x40 if not val & (1 << bit) else 0)
                        f |= 0x10
                        continue
                    if group == 2:                # RES
                        val &= ~(1 << bit)
                    else:                         # SET
                        val |= (1 << bit)
                if r == 6:
                    self.mem[(h << 8) | l] = val
                else:
                    cbregs[r] = val
                    b, c, d, e, h, l, _hl, a = cbregs
            elif op == 0xED:
                ed = imm()
                if ed in (0xA0, 0xA8, 0xB0, 0xB8):
                    val = self.mem[(h << 8) | l]
                    self.mem[(d << 8) | e] = val
                    if ed in (0xA0, 0xB0):
                        hl = ((h << 8) | l) + 1
                        de = ((d << 8) | e) + 1
                    else:
                        hl = ((h << 8) | l) - 1
                        de = ((d << 8) | e) - 1
                    h, l = (hl >> 8) & 0xFF, hl & 0xFF
                    d, e = (de >> 8) & 0xFF, de & 0xFF
                    bc = (((b << 8) | c) - 1) & 0xFFFF
                    b, c = bc >> 8, bc & 0xFF
                    f = (f & 0xFA) | (0x20 if bc else 0)
                    if ed in (0xB0, 0xB8) and bc:
                        pc = (pc - 2) & 0xFFFF
                elif ed in (0xA1, 0xA9, 0xB1, 0xB9):
                    val = self.mem[(h << 8) | l]
                    if ed in (0xA1, 0xB1):
                        hl = ((h << 8) | l) + 1
                    else:
                        hl = ((h << 8) | l) - 1
                    h, l = (hl >> 8) & 0xFF, hl & 0xFF
                    bc = (((b << 8) | c) - 1) & 0xFFFF
                    b, c = bc >> 8, bc & 0xFF
                    r = (a - val) & 0x1FF
                    f = (f & 0xFE) | int(a < val)
                    f = (f & 0xBF) | (0x40 if (r & 0xFF) == 0 else 0)
                    f = (f & 0x7F) | (0x80 if r & 0x80 else 0)
                    if ed in (0xB1, 0xB9) and bc and (r & 0xFF):
                        pc = (pc - 2) & 0xFFFF
                elif ed in (0xA2, 0xB2, 0xAA, 0xBA, 0xA3, 0xB3,
                            0xAB, 0xBB):
                    addr = (h << 8) | l
                    if ed in (0xA2, 0xB2, 0xAA, 0xBA):   # INI/INIR/IND/INDR
                        value = 0xFF
                        self.mem[addr] = value
                    else:                                 # OUTI/OTIR/OUTD/OTDR
                        value = self.mem[addr]
                    if ed in (0xA2, 0xB2, 0xA3, 0xB3):
                        addr = (addr + 1) & 0xFFFF
                    else:
                        addr = (addr - 1) & 0xFFFF
                    h, l = addr >> 8, addr & 0xFF
                    b = (b - 1) & 0xFF
                    f = (f & 0xFE) | (0x01 if value & 0x80 else 0)
                    f = (f & 0xBF) | (0x40 if b == 0 else 0)
                    f = (f & 0x7F) | (0x80 if value & 0x80 else 0)
                    if ed in (0xB2, 0xBA, 0xB3, 0xBB) and b:
                        pc = (pc - 2) & 0xFFFF
                elif ed == 0x44:                   # NEG
                    a = (-a) & 0xFF
                    f = (f & 0xFE) | (0x01 if a else 0)
                    f = (f & 0xBF) | (0x40 if a == 0 else 0)
                    f = (f & 0x7F) | (0x80 if a & 0x80 else 0)
                elif ed in (0x45, 0x4D):         # RETN/RETI
                    lo = self.mem[sp]; sp = (sp + 1) & 0xFFFF
                    hi = self.mem[sp]; sp = (sp + 1) & 0xFFFF
                    pc = lo | (hi << 8)
                elif ed in (0x46, 0x56, 0x5E):
                    pass
                elif ed in (0x43, 0x53, 0x73, 0x4B, 0x5B, 0x7B):
                    addr = word()
                    if ed in (0x43, 0x53, 0x73):
                        val = {0x43: (b << 8) | c, 0x53: (d << 8) | e,
                               0x73: sp}[ed]
                        self.mem[addr] = val & 0xFF
                        self.mem[(addr + 1) & 0xFFFF] = val >> 8
                    else:
                        val = self.mem[addr] | (self.mem[(addr + 1) & 0xFFFF] << 8)
                        if ed == 0x4B: b, c = val >> 8, val & 0xFF
                        elif ed == 0x5B: d, e = val >> 8, val & 0xFF
                        else: sp = val
                elif ed in (0x47, 0x4F):
                    if ed == 0x47:
                        i_reg = a
                    else:
                        r_reg = a
                elif ed in (0x57, 0x5F):
                    value = i_reg if ed == 0x57 else r_reg
                    a = value
                    f = ((value & 0x80) | (0x40 if value == 0 else 0) |
                         (0x04 if iff2 else 0) | (f & 1))
                elif ed in (0x42, 0x4A, 0x52, 0x5A, 0x62, 0x6A, 0x72, 0x7A):
                    hl = (h << 8) | l
                    rr = {0x42: (b << 8) | c, 0x4A: (b << 8) | c,
                          0x52: (d << 8) | e, 0x5A: (d << 8) | e,
                          0x62: hl, 0x6A: hl, 0x72: sp, 0x7A: sp}[ed]
                    if ed in (0x4A, 0x5A, 0x6A, 0x7A):
                        total = hl + rr + (f & 1)
                        cflag = 1 if total > 0xFFFF else 0
                        half = 1 if ((hl & 0xFFF) + (rr & 0xFFF) +
                                     (f & 1)) > 0xFFF else 0
                        overflow = 1 if (~(hl ^ rr) & (hl ^ total) &
                                         0x8000) else 0
                        nflag = 0
                    else:
                        total = hl - rr - (f & 1)
                        cflag = 1 if hl < (rr + (f & 1)) else 0
                        half = 1 if (hl & 0xFFF) < ((rr & 0xFFF) +
                                                    (f & 1)) else 0
                        overflow = 1 if ((hl ^ rr) & (hl ^ total) &
                                         0x8000) else 0
                        nflag = 1
                    result = total & 0xFFFF
                    h, l = result >> 8, result & 0xFF
                    f = ((1 if result & 0x8000 else 0) << 7 |
                         (0x40 if result == 0 else 0) | (half << 4) |
                         (overflow << 2) | (nflag << 1) | cflag)
                elif ed in (0x67, 0x6F):
                    addr = (h << 8) | l
                    value = self.mem[addr]
                    if ed == 0x67:                   # RRD
                        self.mem[addr] = ((a & 0x0F) << 4) | (value >> 4)
                        a = (a & 0xF0) | (value & 0x0F)
                    else:                            # RLD
                        self.mem[addr] = ((value << 4) & 0xF0) | (a & 0x0F)
                        a = (a & 0xF0) | (value >> 4)
                    parity = int((bin(a).count("1") & 1) == 0)
                    f = ((a & 0x80) | (0x40 if a == 0 else 0) |
                         (parity << 2) | (f & 1))
                elif ed == 0x70:                     # IN F,(C)
                    value = 0xFF
                    parity = int((bin(value).count("1") & 1) == 0)
                    f = ((value & 0x80) | (0x40 if value == 0 else 0) |
                         (parity << 2) | (f & 1))
                elif ed == 0x71:                     # OUT (C),0
                    pass
                elif (ed & 0xC7) == 0x40:            # IN r,(C)
                    value = 0xFF
                    r = (ed >> 3) & 7
                    if r != 6:
                        if r == 0: b = value
                        elif r == 1: c = value
                        elif r == 2: d = value
                        elif r == 3: e = value
                        elif r == 4: h = value
                        elif r == 5: l = value
                        else: a = value
                    parity = int((bin(value).count("1") & 1) == 0)
                    f = ((value & 0x80) | (0x40 if value == 0 else 0) |
                         (parity << 2) | (f & 1))
                elif (ed & 0xC7) == 0x41:            # OUT (C),r
                    pass
                else:
                    raise AsmError("unsupported Z80 ED opcode %02X" % ed)
            elif op & 0xC7 == 0xC7:              # RST
                ret = pc
                sp = (sp - 1) & 0xFFFF; self.mem[sp] = ret >> 8
                sp = (sp - 1) & 0xFFFF; self.mem[sp] = ret & 0xFF
                pc = op & 0x38
            elif op == 0xC9:                        # RET
                lo = self.mem[sp]; sp = (sp + 1) & 0xFFFF
                hi = self.mem[sp]; sp = (sp + 1) & 0xFFFF
                pc = lo | (hi << 8)
            elif op == 0xCD:                        # CALL
                target = word(); ret = pc
                sp = (sp - 1) & 0xFFFF; self.mem[sp] = ret >> 8
                sp = (sp - 1) & 0xFFFF; self.mem[sp] = ret & 0xFF
                pc = target
            elif op == 0xC3: pc = word()
            elif op in (0x20, 0x28, 0x30, 0x38):   # JR cc,e
                off = imm(); off = off - 256 if off & 0x80 else off
                if _z80_cc((op >> 3) & 3, f):
                    pc = (pc + off) & 0xFFFF
            elif 0xC2 <= op <= 0xFA and (op & 0xC7) == 0xC2:  # JP cc,nn
                target = word()
                if _z80_cc((op >> 3) & 7, f):
                    pc = target
            elif 0xC4 <= op <= 0xFC and (op & 0xC7) == 0xC4:  # CALL cc,nn
                target = word()
                if _z80_cc((op >> 3) & 7, f):
                    ret = pc
                    sp = (sp - 1) & 0xFFFF; self.mem[sp] = ret >> 8
                    sp = (sp - 1) & 0xFFFF; self.mem[sp] = ret & 0xFF
                    pc = target
            elif 0xC0 <= op <= 0xF8 and (op & 0xC7) == 0xC0:  # RET cc
                if _z80_cc((op >> 3) & 7, f):
                    lo = self.mem[sp]; sp = (sp + 1) & 0xFFFF
                    hi = self.mem[sp]; sp = (sp + 1) & 0xFFFF
                    pc = lo | (hi << 8)
            elif op in (0xC5, 0xD5, 0xE5, 0xF5):   # PUSH rr
                val = {0xC5: (b << 8) | c, 0xD5: (d << 8) | e,
                       0xE5: (h << 8) | l, 0xF5: (a << 8) | f}[op]
                sp = (sp - 1) & 0xFFFF; self.mem[sp] = val >> 8
                sp = (sp - 1) & 0xFFFF; self.mem[sp] = val & 0xFF
            elif op in (0xC1, 0xD1, 0xE1, 0xF1):   # POP rr
                lo = self.mem[sp]; sp = (sp + 1) & 0xFFFF
                hi = self.mem[sp]; sp = (sp + 1) & 0xFFFF
                val = lo | (hi << 8)
                if op == 0xC1:
                    b, c = val >> 8, val & 0xFF
                elif op == 0xD1:
                    d, e = val >> 8, val & 0xFF
                elif op == 0xE1:
                    h, l = val >> 8, val & 0xFF
                else:
                    a, f = val >> 8, val & 0xFF
            elif op == 0x18:                        # JR
                off = imm(); off = off - 256 if off & 0x80 else off
                pc = (pc + off) & 0xFFFF
            elif op == 0x10:                        # DJNZ
                off = imm(); off = off - 256 if off & 0x80 else off
                b = (b - 1) & 0xFF
                if b: pc = (pc + off) & 0xFFFF
            elif op == 0x3E: a = imm()
            elif op == 0x06: b = imm()
            elif op == 0x0E: c = imm()
            elif op == 0x16: d = imm()
            elif op == 0x1E: e = imm()
            elif op == 0x26: h = imm()
            elif op == 0x2E: l = imm()
            elif op == 0x32:                        # LD (nn),A
                self.mem[word()] = a
            elif op == 0x3A: a = self.mem[word()]
            elif op in (0x01, 0x11, 0x21, 0x31):
                v = word()
                if op == 0x01: b, c = v >> 8, v & 0xFF
                elif op == 0x11: d, e = v >> 8, v & 0xFF
                elif op == 0x21: h, l = v >> 8, v & 0xFF
                else: sp = v
            elif op == 0x36: self.mem[(h << 8) | l] = imm()
            elif op == 0x7E: a = self.mem[(h << 8) | l]
            elif op == 0x77: self.mem[(h << 8) | l] = a
            elif 0x40 <= op <= 0x7F and op != 0x76:
                dst = (op >> 3) & 7; src = op & 7
                regs: list[Any] = [b, c, d, e, h, l, 0, a]
                v = self.mem[(h << 8) | l] if src == 6 else regs[src]
                if dst == 6: self.mem[(h << 8) | l] = v
                else: regs[dst] = v
                b, c, d, e, h, l, _hl, a = regs
            elif 0x80 <= op <= 0xBF:
                r = op & 7
                v = self.mem[(h << 8) | l] if r == 6 else [b,c,d,e,h,l,0,a][r]
                a, f = _z80_alu(a, v, (op >> 3) & 7, f)
            elif op in (0xC6, 0xCE, 0xD6, 0xDE, 0xE6, 0xEE, 0xF6, 0xFE):
                a, f = _z80_alu(a, imm(), (op >> 3) & 7, f)
            else:
                raise AsmError("unsupported Z80 opcode %02X" % op)
        raise AsmError("Z80 emulator step limit")


def _z80_flags(a: int, b: int, compare: bool = False) -> int:
    r = (a - b) & 0xFF
    z = 0x40 if r == 0 else 0
    s = 0x80 if r & 0x80 else 0
    c = 0x01 if a < b else 0
    return z | s | c
