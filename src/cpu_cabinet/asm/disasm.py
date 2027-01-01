# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Small disassemblers and the public ``disassemble`` entry point.

The coverage is intentionally practical rather than exhaustive: the
families used most often in documentation and examples get a real
decoder; other families fall back to ``.byte`` rows so ``ASM LIST``
never becomes a second, stale disassembler project.
"""
from __future__ import annotations

from typing import Literal

from .arm import (
    _A64_FP_BIN,
    _A64_FP_UN,
    _A64_MRS,
    _A64_MSR,
    _ARM_COND,
    _ARM_EXTEND,
    _ARM_MEDIA,
    _a64_decode_logical_imm,
)
from .avr import _ALU as _AVR_ALU
from .avr import _AVR_LD_DECODE, _AVR_ST_DECODE
from .avr import _BR as _AVR_BR
from .i8080 import (
    _I8080_ALU,
    _I8080_ALU_IMM,
    _I8080_CCC,
    _I8080_IMPLIED,
    _I8080_JCC,
    _I8080_R8,
    _I8080_RCC,
)
from .m68k import (
    _B68,
    _BF68,
    _DB68,
    _M68K_CR,
    _M68K_FBCC,
    _M68K_FDBCC,
    _M68K_FP_FMT,
    _M68K_FP_IMM,
    _M68K_FP_NAME,
    _M68K_FP_OP,
    _M68K_FP_UNARY,
    _M68K_FSCC,
    _M68K_PMMU_CC,
    _TRAPCC,
)
from .m88k import _IDX_BY_WORD, _M88K_BCC, _M88K_FPT_NAME
from .m6800 import _M6800_BRANCH, _M6800_FORMS, _M6800_IMPLIED
from .m6809 import _M6809_BR8, _M6809_BR16, _M6809_FORMS, _M6809_INH
from .mips import _MIPS
from .mos6502 import (
    _6502_ABS,
    _6502_ABSX,
    _6502_ABSY,
    _6502_IMM,
    _6502_IMP,
    _6502_INDX,
    _6502_INDY,
    _6502_REL,
    _6502_ZP,
    _6502_ZPX,
    _6502_ZPY,
)
from .pdp11 import _PDP_BRANCH
from .ppc import _PPC_BCC
from .riscv import _RV
from .sh2 import _SH2_R
from .sparc import _BRANCH as _SPARC_BRANCH
from .sparc import _SPARC
from .thumb import _CONDS
from .w65816 import _65816_FORMS, _65816_IMPLIED, _65816_REL, _65816_XREGS
from .z8000 import _CC as _Z8000_CC

_R6502 = {}
for _mn, _op in _6502_IMP.items():
    _R6502[_op] = (_mn, "imp")
for _mn, _op in _6502_IMM.items():
    _R6502[_op] = (_mn, "imm")
for _mn, _op in _6502_ABS.items():
    _R6502[_op] = (_mn, "abs")
for _mn, _op in _6502_ABSX.items():
    _R6502[_op] = (_mn, "absx")
for _mn, _op in _6502_ABSY.items():
    _R6502[_op] = (_mn, "absy")
for _mn, _op in _6502_INDX.items():
    _R6502[_op] = (_mn, "indx")
for _mn, _op in _6502_INDY.items():
    _R6502[_op] = (_mn, "indy")
for _mn, _op in _6502_ZP.items():
    _R6502[_op] = (_mn, "zp")
for _mn, _op in _6502_ZPX.items():
    _R6502[_op] = (_mn, "zpx")
for _mn, _op in _6502_ZPY.items():
    _R6502[_op] = (_mn, "zpy")
for _mn, _op in _6502_REL.items():
    _R6502[_op] = (_mn, "rel")

_R65C02 = dict(_R6502)
_R65C02.update({
    0x80: ("BRA", "rel"), 0x9C: ("STZ", "abs"), 0x9E: ("STZ", "absx"),
    0xDA: ("PHX", "imp"), 0xFA: ("PLX", "imp"),
    0x5A: ("PHY", "imp"), 0x7A: ("PLY", "imp"),
    0x1A: ("INC", "acc"), 0x3A: ("DEC", "acc"),
    0x0C: ("TSB", "abs"), 0x1C: ("TRB", "abs"),
    0x04: ("TSB", "zp"), 0x14: ("TRB", "zp"),
    0x64: ("STZ", "zp"), 0x74: ("STZ", "zpx"),
    0x89: ("BIT", "imm"), 0x3C: ("BIT", "absx"),
    0x34: ("BIT", "zpx"), 0x7C: ("JMP", "indx"),
    0x12: ("ORA", "ind"), 0x32: ("AND", "ind"),
    0x52: ("EOR", "ind"), 0x72: ("ADC", "ind"),
    0x92: ("STA", "ind"), 0xB2: ("LDA", "ind"),
    0xD2: ("CMP", "ind"), 0xF2: ("SBC", "ind"),
    0xCB: ("WAI", "imp"), 0xDB: ("STP", "imp"),
})
for _n in range(8):
    _R65C02[0x07 + (_n << 4)] = ("RMB%d" % _n, "zp")
    _R65C02[0x87 + (_n << 4)] = ("SMB%d" % _n, "zp")
    _R65C02[0x0F + (_n << 4)] = ("BBR%d" % _n, "zprel")
    _R65C02[0x8F + (_n << 4)] = ("BBS%d" % _n, "zprel")

_Z80_R8 = ["B", "C", "D", "E", "H", "L", "(HL)", "A"]
_RV_INV = {v: k for k, v in _RV.items()}
_MIPS_INV = {v: k for k, v in _MIPS.items()}
_Z8000_CC_INV = {v: k for k, v in _Z8000_CC.items()}
_THUMB_CC_INV = {v: k for k, v in _CONDS.items()}
_X86_CC = ["JO", "JNO", "JB", "JAE", "JE", "JNE", "JBE", "JA",
           "JS", "JNS", "JP", "JNP", "JL", "JGE", "JLE", "JG"]
_M88K_BCC_INV = {v: k for k, v in _M88K_BCC.items()}
_PPC_BCC_INV = {v: k for k, v in _PPC_BCC.items()}
_PDP_BRANCH_INV = {v: k for k, v in _PDP_BRANCH.items()}
_SPARC_BRANCH_INV = {v: k for k, v in _SPARC_BRANCH.items()}
_SPARC_INV = {v: k for k, v in _SPARC.items()}
_SH2_INV = {v: k for k, v in _SH2_R.items()}

_R6800 = {op: (mn, mode) for mn, forms in _M6800_FORMS.items()
          for mode, op in forms.items()}
_R6800.update({op: (mn, "imp") for mn, op in _M6800_IMPLIED.items()})
_R6800.update({op: (mn, "rel") for mn, op in _M6800_BRANCH.items()})

_R6809 = {}
for _mn, _forms in _M6809_FORMS.items():
    if _mn in ("LDAA", "LDAB", "ORAA", "ORAB"):
        continue
    for _mode, (_pre, _op, _size) in _forms.items():
        _R6809[(_pre, _op)] = (_mn, _mode, _size, 0)
for _mn, (_pre, _op, _extra) in _M6809_INH.items():
    _R6809[(_pre, _op)] = (_mn, "inh", 1, _extra)
for _mn, _opc in _M6809_BR8.items():
    _R6809[(0, _opc)] = (_mn, "rel8", 1, 0)
for _mn, (_pre, _opc) in _M6809_BR16.items():
    _R6809[(_pre, _opc)] = (_mn, "rel16", 1, 0)
_R6809_BRANCH = _M6809_BR8
_R6809_IMPLIED = _M6809_INH

_R65816 = {op: (mn, mode) for mn, forms in _65816_FORMS.items()
           for mode, op in forms.items()}
_R65816.update({op: (mn, "imp") for mn, op in _65816_IMPLIED.items()})
_R65816.update({op: (mn, "rel") for mn, op in _65816_REL.items()})


def _read(mem: bytearray, addr: int, n: int,
          order: Literal["little", "big"] = "little") -> int:
    return int.from_bytes(
        bytes(mem[(addr + i) & 0xFFFF] for i in range(n)), order)


def _d6502(mem: bytearray, start: int, count: int,
           table: dict[int, tuple[str, str]]) -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF
    for _ in range(count):
        op = mem[pc]
        raw = [op]
        info = table.get(op)
        if info is None:
            out.append((pc, bytes(raw), ".byte $%02X" % op))
            pc = (pc + 1) & 0xFFFF
            continue
        mn, mode = info
        if mode in ("imp", "acc"):
            text = mn if mode == "imp" else mn + " A"
        elif mode == "imm":
            v = mem[(pc + 1) & 0xFFFF]; raw.append(v)
            text = "%s #$%02X" % (mn, v)
        elif mode == "rel":
            d = mem[(pc + 1) & 0xFFFF]; raw.append(d)
            off = d - 256 if d & 0x80 else d
            text = "%s $%04X" % (mn, (pc + 2 + off) & 0xFFFF)
        elif mode == "ind":
            v = mem[(pc + 1) & 0xFFFF]; raw.append(v)
            text = "%s ($%02X)" % (mn, v)
        elif mode == "zprel":
            v = mem[(pc + 1) & 0xFFFF]; raw.append(v)
            d = mem[(pc + 2) & 0xFFFF]; raw.append(d)
            off = d - 256 if d & 0x80 else d
            text = "%s $%02X,$%04X" % (mn, v, (pc + 3 + off) & 0xFFFF)
        elif mode == "indx":
            v = mem[(pc + 1) & 0xFFFF]; raw.append(v)
            text = "%s ($%02X,X)" % (mn, v)
        elif mode == "indy":
            v = mem[(pc + 1) & 0xFFFF]; raw.append(v)
            text = "%s ($%02X),Y" % (mn, v)
        elif mode == "zp":
            v = mem[(pc + 1) & 0xFFFF]; raw.append(v)
            text = "%s $%02X" % (mn, v)
        elif mode == "zpx":
            v = mem[(pc + 1) & 0xFFFF]; raw.append(v)
            text = "%s $%02X,X" % (mn, v)
        elif mode == "zpy":
            v = mem[(pc + 1) & 0xFFFF]; raw.append(v)
            text = "%s $%02X,Y" % (mn, v)
        elif mode == "abs":
            v = mem[(pc + 1) & 0xFFFF] | (mem[(pc + 2) & 0xFFFF] << 8)
            raw += [mem[(pc + 1) & 0xFFFF], mem[(pc + 2) & 0xFFFF]]
            text = "%s $%04X" % (mn, v)
        elif mode == "absx":
            v = mem[(pc + 1) & 0xFFFF] | (mem[(pc + 2) & 0xFFFF] << 8)
            raw += [mem[(pc + 1) & 0xFFFF], mem[(pc + 2) & 0xFFFF]]
            text = "%s $%04X,X" % (mn, v)
        elif mode == "absy":
            v = mem[(pc + 1) & 0xFFFF] | (mem[(pc + 2) & 0xFFFF] << 8)
            raw += [mem[(pc + 1) & 0xFFFF], mem[(pc + 2) & 0xFFFF]]
            text = "%s $%04X,Y" % (mn, v)
        else:
            text = ".byte $%02X" % op
        out.append((pc, bytes(raw), text))
        pc = (pc + len(raw)) & 0xFFFF
    return out


def _dz80(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF
    r8 = ["B", "C", "D", "E", "H", "L", "(HL)", "A"]
    cond = ["NZ", "Z", "NC", "C", "PO", "PE", "P", "M"]
    alu = ["ADD", "ADC", "SUB", "SBC", "AND", "XOR", "OR", "CP"]
    r16 = ["BC", "DE", "HL", "SP"]

    def get(offset: int) -> int:
        return mem[(pc + offset) & 0xFFFF]

    def word(offset: int) -> int:
        return get(offset) | (get(offset + 1) << 8)

    def disp(offset: int) -> int:
        d = get(offset)
        return d - 256 if d & 0x80 else d

    def idx_text(name: str, d: int) -> str:
        if d == 0:
            return "(%s)" % name
        return "(%s%+d)" % (name, d)

    def base_text(op: int) -> tuple[str, int] | None:
        if op == 0x00:
            return "NOP", 1
        if op == 0x76:
            return "HALT", 1
        if op == 0x08:
            return "EX AF,AF'", 1
        if op == 0xD9:
            return "EXX", 1
        if op == 0x07:
            return "RLCA", 1
        if op == 0x0F:
            return "RRCA", 1
        if op == 0x17:
            return "RLA", 1
        if op == 0x1F:
            return "RRA", 1
        if op == 0x27:
            return "DAA", 1
        if op == 0x2F:
            return "CPL", 1
        if op == 0x37:
            return "SCF", 1
        if op == 0x3F:
            return "CCF", 1
        if op == 0xF3:
            return "DI", 1
        if op == 0xFB:
            return "EI", 1
        if op in (0x01, 0x11, 0x21, 0x31):
            return "LD %s,$%04X" % (r16[(op >> 4) & 3], word(1)), 3
        if op in (0x02, 0x12):
            return "LD (%s),A" % ("BC" if op == 0x02 else "DE"), 1
        if op in (0x0A, 0x1A):
            return "LD A,(%s)" % ("BC" if op == 0x0A else "DE"), 1
        if op == 0x22:
            return "LD ($%04X),HL" % word(1), 3
        if op == 0x2A:
            return "LD HL,($%04X)" % word(1), 3
        if op == 0x32:
            return "LD ($%04X),A" % word(1), 3
        if op == 0x3A:
            return "LD A,($%04X)" % word(1), 3
        if op == 0x36:
            return "LD (HL),$%02X" % get(1), 2
        if op in (0x06, 0x0E, 0x16, 0x1E, 0x26, 0x2E, 0x3E):
            return "LD %s,$%02X" % (r8[(op >> 3) & 7], get(1)), 2
        if op in (0x09, 0x19, 0x29, 0x39):
            return "ADD HL,%s" % r16[(op >> 4) & 3], 1
        if op in (0x03, 0x13, 0x23, 0x33):
            return "INC %s" % r16[(op >> 4) & 3], 1
        if op in (0x0B, 0x1B, 0x2B, 0x3B):
            return "DEC %s" % r16[(op >> 4) & 3], 1
        if op in (0x04, 0x0C, 0x14, 0x1C, 0x24, 0x2C, 0x34, 0x3C):
            return "INC %s" % r8[(op >> 3) & 7], 1
        if op in (0x05, 0x0D, 0x15, 0x1D, 0x25, 0x2D, 0x35, 0x3D):
            return "DEC %s" % r8[(op >> 3) & 7], 1
        if 0x40 <= op <= 0x7F:
            return "LD %s,%s" % (r8[(op >> 3) & 7], r8[op & 7]), 1
        if 0x80 <= op <= 0xBF:
            return "%s A,%s" % (alu[(op >> 3) & 7], r8[op & 7]), 1
        if op in (0xC6, 0xCE, 0xD6, 0xDE, 0xE6, 0xEE, 0xF6, 0xFE):
            return "%s A,$%02X" % (alu[(op >> 3) & 7], get(1)), 2
        if op in (0xC0, 0xC8, 0xD0, 0xD8, 0xE0, 0xE8, 0xF0, 0xF8):
            return "RET %s" % cond[(op >> 3) & 7], 1
        if op in (0xC1, 0xD1, 0xE1, 0xF1):
            return "POP %s" % ("AF" if op == 0xF1 else
                               r16[(op >> 4) & 3]), 1
        if op in (0xC5, 0xD5, 0xE5, 0xF5):
            return "PUSH %s" % ("AF" if op == 0xF5 else
                                r16[(op >> 4) & 3]), 1
        if op in (0xC2, 0xCA, 0xD2, 0xDA, 0xE2, 0xEA, 0xF2, 0xFA):
            return "JP %s,$%04X" % (cond[(op >> 3) & 7], word(1)), 3
        if op == 0xC3:
            return "JP $%04X" % word(1), 3
        if op == 0xC9:
            return "RET", 1
        if op == 0xCD:
            return "CALL $%04X" % word(1), 3
        if op in (0xC4, 0xCC, 0xD4, 0xDC, 0xE4, 0xEC, 0xF4, 0xFC):
            return "CALL %s,$%04X" % (cond[(op >> 3) & 7], word(1)), 3
        if op == 0x10:
            return "DJNZ $%04X" % ((pc + 2 + disp(1)) & 0xFFFF), 2
        if op == 0x18:
            return "JR $%04X" % ((pc + 2 + disp(1)) & 0xFFFF), 2
        if op in (0x20, 0x28, 0x30, 0x38):
            return "JR %s,$%04X" % (cond[(op >> 3) & 3],
                                    (pc + 2 + disp(1)) & 0xFFFF), 2
        if op in (0xC7, 0xCF, 0xD7, 0xDF, 0xE7, 0xEF, 0xF7, 0xFF):
            return "RST $%02X" % (op & 0x38), 1
        if op == 0xD3:
            return "OUT ($%02X),A" % get(1), 2
        if op == 0xDB:
            return "IN A,($%02X)" % get(1), 2
        if op == 0xE3:
            return "EX (SP),HL", 1
        if op == 0xEB:
            return "EX DE,HL", 1
        if op == 0xE9:
            return "JP (HL)", 1
        if op == 0xF9:
            return "LD SP,HL", 1
        return None

    for _ in range(count):
        op = get(0)
        raw = [op]
        text = None
        size = 1
        if op == 0xCB:
            cb = get(1)
            raw.append(cb)
            reg = r8[cb & 7]
            bit = (cb >> 3) & 7
            if cb < 0x40:
                name = ["RLC", "RRC", "RL", "RR", "SLA", "SRA",
                        "SLL", "SRL"][(cb >> 3) & 7]
                text = "%s %s" % (name, reg)
            elif cb < 0x80:
                text = "BIT %d,%s" % (bit, reg)
            elif cb < 0xC0:
                text = "RES %d,%s" % (bit, reg)
            else:
                text = "SET %d,%s" % (bit, reg)
            size = 2
        elif op == 0xED:
            ed = get(1)
            raw.append(ed)
            size = 2
            if ed == 0x70:
                text = "IN F,(C)"
            elif ed == 0x71:
                text = "OUT (C),0"
            elif ed in (0x42, 0x4A, 0x52, 0x5A, 0x62, 0x6A, 0x72, 0x7A):
                rr = r16[(ed >> 4) & 3]
                text = ("ADC" if ed in (0x4A, 0x5A, 0x6A, 0x7A)
                        else "SBC") + " HL,%s" % rr
            elif ed in (0x43, 0x4B, 0x53, 0x5B, 0x73, 0x7B):
                rr = {0x43: "BC", 0x4B: "BC", 0x53: "DE", 0x5B: "DE",
                      0x73: "SP", 0x7B: "SP"}[ed]
                if ed in (0x43, 0x53, 0x73):
                    text = "LD ($%04X),%s" % (word(2), rr)
                else:
                    text = "LD %s,($%04X)" % (rr, word(2))
                raw += [get(2), get(3)]
                size = 4
            elif ed == 0x44:
                text = "NEG"
            elif ed == 0x45:
                text = "RETN"
            elif ed == 0x4D:
                text = "RETI"
            elif ed in (0x46, 0x56, 0x5E):
                text = "IM %d" % {0x46: 0, 0x56: 1, 0x5E: 2}[ed]
            elif ed == 0x47:
                text = "LD I,A"
            elif ed == 0x4F:
                text = "LD R,A"
            elif ed == 0x57:
                text = "LD A,I"
            elif ed == 0x5F:
                text = "LD A,R"
            elif ed == 0x67:
                text = "RRD"
            elif ed == 0x6F:
                text = "RLD"
            elif ed in (0xA0, 0xA1, 0xA2, 0xA3, 0xA8, 0xA9, 0xAA, 0xAB,
                        0xB0, 0xB1, 0xB2, 0xB3, 0xB8, 0xB9, 0xBA, 0xBB):
                text = {0xA0: "LDI", 0xA1: "CPI", 0xA2: "INI", 0xA3: "OUTI",
                        0xA8: "LDD", 0xA9: "CPD", 0xAA: "IND", 0xAB: "OUTD",
                        0xB0: "LDIR", 0xB1: "CPIR", 0xB2: "INIR",
                        0xB3: "OTIR", 0xB8: "LDDR", 0xB9: "CPDR",
                        0xBA: "INDR", 0xBB: "OTDR"}[ed]
            elif 0x40 <= ed <= 0x7F:
                reg = r8[(ed >> 3) & 7]
                if ed & 1:
                    text = "OUT (C),%s" % reg
                else:
                    text = "IN %s,(C)" % reg
            else:
                text = ".byte $ED,$%02X" % ed
        elif op in (0xDD, 0xFD):
            name = "IX" if op == 0xDD else "IY"
            op2 = get(1)
            raw.append(op2)
            size = 2
            if op2 == 0xCB:
                d = disp(2)
                cb = get(3)
                raw += [get(2), cb]
                size = 4
                bit = (cb >> 3) & 7
                if cb < 0x40:
                    nm = ["RLC", "RRC", "RL", "RR", "SLA", "SRA",
                          "SLL", "SRL"][(cb >> 3) & 7]
                    text = "%s %s" % (nm, idx_text(name, d))
                elif cb < 0x80:
                    text = "BIT %d,%s" % (bit, idx_text(name, d))
                elif cb < 0xC0:
                    text = "RES %d,%s" % (bit, idx_text(name, d))
                else:
                    text = "SET %d,%s" % (bit, idx_text(name, d))
            elif op2 == 0x21:
                text = "LD %s,$%04X" % (name, word(2))
                raw += [get(2), get(3)]
                size = 4
            elif op2 == 0x22:
                text = "LD ($%04X),%s" % (word(2), name)
                raw += [get(2), get(3)]
                size = 4
            elif op2 == 0x2A:
                text = "LD %s,($%04X)" % (name, word(2))
                raw += [get(2), get(3)]
                size = 4
            elif op2 in (0x23, 0x2B):
                text = ("INC " if op2 == 0x23 else "DEC ") + name
            elif op2 == 0xF9:
                text = "LD SP,%s" % name
            elif op2 in (0xE5, 0xE1):
                text = ("PUSH " if op2 == 0xE5 else "POP ") + name
            elif op2 == 0xE3:
                text = "EX (SP),%s" % name
            elif op2 == 0xE9:
                text = "JP (%s)" % name
            elif op2 in (0x09, 0x19, 0x29, 0x39):
                text = "ADD %s,%s" % (name, r16[(op2 >> 4) & 3])
            elif op2 in (0x34, 0x35):
                d = disp(2)
                raw.append(get(2))
                size = 3
                text = ("INC " if op2 == 0x34 else "DEC ") + \
                    idx_text(name, d)
            elif op2 == 0x36:
                d = disp(2)
                n = get(3)
                raw += [get(2), n]
                size = 4
                text = "LD %s,$%02X" % (idx_text(name, d), n)
            elif 0x46 <= op2 <= 0x7E and (op2 & 7) == 6:
                d = disp(2)
                raw.append(get(2))
                size = 3
                text = "LD %s,%s" % (r8[(op2 >> 3) & 7],
                                     idx_text(name, d))
            elif 0x70 <= op2 <= 0x77:
                d = disp(2)
                raw.append(get(2))
                size = 3
                text = "LD %s,%s" % (idx_text(name, d), r8[op2 & 7])
            elif 0x86 <= op2 <= 0xBE and (op2 & 7) == 6:
                d = disp(2)
                raw.append(get(2))
                size = 3
                text = "%s A,%s" % (alu[(op2 >> 3) & 7],
                                    idx_text(name, d))
            else:
                text = ".byte $%02X,$%02X" % (op, op2)
        else:
            decoded = base_text(op)
            if decoded is None:
                text = ".byte $%02X" % op
            else:
                text, size = decoded
                raw = [get(k) for k in range(size)]
        out.append((pc, bytes(raw), text))
        pc = (pc + size) & 0xFFFF
    return out


def _ror(x: int, n: int) -> int:
    n &= 31
    return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF


def _disarm(mem: bytearray, start: int, count: int,
            arch: str = "ARMv7") -> list[tuple[int, bytes, str]]:
    rank = {"ARMv%d" % i: i for i in range(1, 8)}.get(arch, 7)
    out = []
    pc = start & 0xFFFF
    cc_inv = {v: k for k, v in _ARM_COND.items()
              if k not in ("HS", "LO")}
    dp_names = {0: "AND", 1: "EOR", 2: "SUB", 3: "RSB", 4: "ADD",
                5: "ADC", 6: "SBC", 7: "RSC", 8: "TST", 9: "TEQ",
                10: "CMP", 11: "CMN", 12: "ORR", 13: "MOV", 14: "BIC",
                15: "MVN"}
    dp_tests = {8, 9, 10, 11}
    media_names = {(v[0], v[1]): k for k, v in _ARM_MEDIA.items()}
    extend_names: dict[int, dict[bool, str]] = {}
    for _name, (_base, _add) in _ARM_EXTEND.items():
        extend_names.setdefault(_base & 0x0FF003F0, {})[_add] = _name
    barrier_names = {0xF: "SY", 0xE: "ST", 0xB: "ISH", 0xA: "ISHST",
                     0x7: "NSH", 0x6: "NSHST", 0x3: "OSH", 0x2: "OSHST"}

    def cs(cond: int) -> str:
        return "" if cond == 0xE else cc_inv.get(cond, "?")

    def shift_text(typ: int, amount: int, reg: bool = False) -> str:
        names = ("LSL", "LSR", "ASR", "ROR")
        if reg:
            return "%s R%d" % (names[typ], amount)
        if typ == 3 and amount == 0:
            return "RRX"
        if typ in (1, 2) and amount == 0:
            amount = 32
        return "%s #%d" % (names[typ], amount)

    def op2_text(w: int) -> str:
        if w & (1 << 25):
            return "#$%X" % _ror(w & 0xFF, ((w >> 8) & 0xF) * 2)
        rm = w & 0xF
        typ = (w >> 5) & 3
        if w & (1 << 4):
            return "R%d,%s" % (rm, shift_text(typ, (w >> 8) & 0xF, True))
        amount = (w >> 7) & 0x1F
        if amount == 0 and typ == 0:
            return "R%d" % rm
        return "R%d,%s" % (rm, shift_text(typ, amount))

    def reglist(mask: int) -> str:
        return "{" + ",".join("R%d" % i for i in range(16)
                              if mask & (1 << i)) + "}"

    def mem_text(rn: int, off: str, pre: bool, wb: bool) -> str:
        if not pre:
            return "[R%d],%s" % (rn, off)
        inner = "R%d" % rn
        if off:
            inner += "," + off
        text = "[" + inner + "]"
        if wb:
            text += "!"
        return text

    for _ in range(count):
        w = _read(mem, pc, 4)
        raw = w.to_bytes(4, "little")
        cond = w >> 28
        text = None
        if w == 0xE1A00000:
            text = "NOP"
        elif (w & 0xFE000000) == 0xFA000000:             # BLX immediate
            off = w & 0xFFFFFF
            if off & 0x800000:
                off -= 0x1000000
            h = (w >> 24) & 1
            text = "BLX $%X" % ((pc + 8 + (off << 2) + (h << 1)) & 0xFFFF)
        elif (w & 0x0E000000) == 0x0A000000:             # B / BL
            off = w & 0xFFFFFF
            if off & 0x800000:
                off -= 0x1000000
            mn = "BL" if w & (1 << 24) else "B"
            target = pc + 8 + (off << 2)
            if rank <= 2:
                target &= 0x03FFFFFF
            text = "%s%s $%X" % (mn, cs(cond), target & 0xFFFF)
        elif (w & 0x0FFFFFF0) == 0x012FFF10:             # BX
            rm = w & 0xF
            text = "BX%s %s" % (cs(cond), {13: "SP", 14: "LR",
                                           15: "PC"}.get(rm, "R%d" % rm))
        elif (w & 0x0FFFFFF0) == 0x012FFF30:             # BLX register
            rm = w & 0xF
            text = "BLX%s %s" % (cs(cond), {13: "SP", 14: "LR",
                                            15: "PC"}.get(rm, "R%d" % rm))
        elif (w & 0x0FF00FFF) in (0x01900F9F, 0x01D00F9F,
                                   0x01F00F9F, 0x01B00F9F):
            kind = w & 0x0FF00FFF
            mn = {0x01900F9F: "LDREX", 0x01D00F9F: "LDREXB",
                  0x01F00F9F: "LDREXH", 0x01B00F9F: "LDREXD"}[kind]
            text = "%s%s R%d,[R%d]" % (
                mn, cs(cond), (w >> 12) & 0xF, (w >> 16) & 0xF)
        elif (w & 0x0FF00FF0) in (0x01800F90, 0x01C00F90,
                                   0x01E00F90, 0x01A00F90):
            kind = w & 0x0FF00FF0
            mn = {0x01800F90: "STREX", 0x01C00F90: "STREXB",
                  0x01E00F90: "STREXH", 0x01A00F90: "STREXD"}[kind]
            text = "%s%s R%d,R%d,[R%d]" % (
                mn, cs(cond), (w >> 12) & 0xF, w & 0xF,
                (w >> 16) & 0xF)
        elif (w & 0x0FB00FF0) == 0x01000090:             # SWP / SWPB
            rd = (w >> 12) & 0xF
            rn = (w >> 16) & 0xF
            rm = w & 0xF
            byte = "B" if w & (1 << 22) else ""
            text = "SWP%s%s R%d,R%d,[R%d]" % (cs(cond), byte, rd, rm, rn)
        elif (w & 0x0F0000F0) == 0x00000090:             # multiply
            opbits = (w >> 20) & 0xFF
            rd = (w >> 16) & 0xF
            rn = (w >> 12) & 0xF
            rs = (w >> 8) & 0xF
            rm = w & 0xF
            sf = "S" if (opbits & 1) and opbits not in (0x04,) else ""
            if opbits in (0x00, 0x01):
                text = "MUL%s%s R%d,R%d,R%d" % (cs(cond), sf, rd, rm, rs)
            elif opbits in (0x02, 0x03):
                text = "MLA%s%s R%d,R%d,R%d,R%d" % (
                    cs(cond), sf, rd, rm, rs, rn)
            elif opbits == 0x06:
                text = "MLS%s R%d,R%d,R%d,R%d" % (
                    cs(cond), rd, rm, rs, rn)
            elif opbits == 0x04:
                text = "UMAAL%s R%d,R%d,R%d,R%d" % (
                    cs(cond), rn, rd, rm, rs)
            elif 0x08 <= opbits <= 0x0F:
                mn = {0x08: "UMULL", 0x09: "UMULL", 0x0A: "UMLAL",
                      0x0B: "UMLAL", 0x0C: "SMULL", 0x0D: "SMULL",
                      0x0E: "SMLAL", 0x0F: "SMLAL"}[opbits]
                text = "%s%s%s R%d,R%d,R%d,R%d" % (
                    mn, cs(cond), sf, rn, rd, rm, rs)
        elif (w & 0x0E000090) == 0x00000090:             # halfword/signed
            op = (w >> 4) & 0xF
            if op in (0xB, 0xD, 0xF):
                P = (w >> 24) & 1
                U = (w >> 23) & 1
                I = (w >> 22) & 1
                Wb = (w >> 21) & 1
                L = (w >> 20) & 1
                rn = (w >> 16) & 0xF
                rd = (w >> 12) & 0xF
                if op in (0xD, 0xF) and L == 0:
                    if I:
                        offv = (((w >> 4) & 0xF0) | (w & 0xF)) << 2
                        h_off = "#%d" % offv if offv else ""
                    else:
                        h_off = "R%d" % (w & 0xF)
                    if not U and h_off:
                        h_off = "#-%d" % int(h_off[1:]) \
                            if h_off.startswith("#") else "-" + h_off
                    mn = "LDRD" if op == 0xD else "STRD"
                    text = "%s%s R%d,R%d,%s" % (
                        mn, cs(cond), rd, (rd + 1) & 0xF,
                        mem_text(rn, h_off, bool(P),
                                 bool(Wb) and bool(P)))
                else:
                    if I:
                        offv = ((w >> 4) & 0xF0) | (w & 0xF)
                        h_off = "#%d" % offv if offv else ""
                    else:
                        h_off = "R%d" % (w & 0xF)
                    if not U and h_off:
                        h_off = "#-%d" % int(h_off[1:]) \
                            if h_off.startswith("#") else "-" + h_off
                    mn = {0xB: "LDRH" if L else "STRH",
                          0xD: "LDRSB", 0xF: "LDRSH"}[op]
                    text = "%s%s R%d,%s" % (
                        mn, cs(cond), rd, mem_text(rn, h_off, bool(P),
                                                   bool(Wb) and bool(P)))
        elif (w & 0x0F800F10) == 0x06000F10:             # parallel add/sub
            op1 = (w >> 20) & 7
            op2 = (w >> 5) & 7
            media_mn = media_names.get((op1, op2))
            if media_mn is None:
                text = ".word $%08X" % w
            else:
                text = "%s%s R%d,R%d,R%d" % (
                    media_mn, cs(cond), (w >> 12) & 0xF,
                    (w >> 16) & 0xF, w & 0xF)
        elif (w & 0x0FF00FF0) == 0x068000B0:             # SEL
            text = "SEL%s R%d,R%d,R%d" % (
                cs(cond), (w >> 12) & 0xF, (w >> 16) & 0xF, w & 0xF)
        elif (w & 0x0FF00070) == 0x06800010:             # PKHBT
            shift = (w >> 7) & 0x1F
            suffix = ",LSL #%d" % shift if shift else ""
            text = "PKHBT%s R%d,R%d,R%d%s" % (
                cs(cond), (w >> 12) & 0xF, (w >> 16) & 0xF, w & 0xF, suffix)
        elif (w & 0x0FF00070) == 0x06800050:             # PKHTB
            shift = (w >> 7) & 0x1F
            suffix = ",ASR #%d" % (shift if shift else 32)
            text = "PKHTB%s R%d,R%d,R%d%s" % (
                cs(cond), (w >> 12) & 0xF, (w >> 16) & 0xF, w & 0xF, suffix)
        elif (w & 0x0FF003F0) in extend_names:           # extend / add
            fixed = w & 0x0FF003F0
            rn = (w >> 16) & 0xF
            rd = (w >> 12) & 0xF
            rot = (w >> 10) & 3
            rm = w & 0xF
            mn = extend_names[fixed][rn != 15]
            suffix = ",ROR #%d" % (rot * 8) if rot else ""
            text = "%s%s R%d,%sR%d%s" % (
                mn, cs(cond), rd, ("R%d," % rn) if rn != 15 else "",
                rm, suffix)
        elif w in (0xE320F001, 0xE320F002, 0xE320F003, 0xE320F004):
            text = {0xE320F001: "YIELD", 0xE320F002: "WFE",
                    0xE320F003: "WFI", 0xE320F004: "SEV"}[w]
        elif w == 0xF57FF01F:
            text = "CLREX"
        elif (w & 0xFFFFFFF0) in (0xF57FF040, 0xF57FF050, 0xF57FF060):
            base = w & 0xFFFFFFF0
            mn = {0xF57FF040: "DSB", 0xF57FF050: "DMB",
                  0xF57FF060: "ISB"}[base]
            text = "%s %s" % (mn, barrier_names.get(w & 0xF, "SY"))
        elif (w & 0x0FE000F0) in (0x07A00050, 0x07E00050):
            widthm1 = (w >> 16) & 0x1F
            rd = (w >> 12) & 0xF
            lsb = (w >> 7) & 0x1F
            rn = w & 0xF
            mn = "SBFX" if (w & 0x0FE00000) == 0x07A00000 else "UBFX"
            text = "%s%s R%d,R%d,#%d,#%d" % (
                mn, cs(cond), rd, rn, lsb, widthm1 + 1)
        elif (w & 0x0FE000F0) == 0x07C00010:
            msb = (w >> 16) & 0x1F
            rd = (w >> 12) & 0xF
            lsb = (w >> 7) & 0x1F
            rn = w & 0xF
            width = msb - lsb + 1
            if rn == 15:
                text = "BFC%s R%d,#%d,#%d" % (
                    cs(cond), rd, lsb, width)
            else:
                text = "BFI%s R%d,R%d,#%d,#%d" % (
                    cs(cond), rd, rn, lsb, width)
        elif (w & 0x0FF00FF0) in (0x06A00F30, 0x06E00F30):
            ssat = (w & 0x0FF00000) == 0x06A00000
            field = (w >> 16) & 0xF
            sat = field + 1 if ssat else field
            mn = "SSAT16" if ssat else "USAT16"
            text = "%s%s R%d,#%d,R%d" % (
                mn, cs(cond), (w >> 12) & 0xF, sat, w & 0xF)
        elif (w & 0x0FE00070) in (0x06A00010, 0x06A00050,
                                   0x06E00010, 0x06E00050):
            ssat = (w & 0x0FE00000) == 0x06A00000
            field = (w >> 16) & 0x1F
            sat = field + 1 if ssat else field
            shift = (w >> 7) & 0x1F
            suffix = ""
            if w & 0x40:
                suffix = ",ASR #%d" % (shift if shift else 32)
            elif shift:
                suffix = ",LSL #%d" % shift
            text = "%s%s R%d,#%d,R%d%s" % (
                "SSAT" if ssat else "USAT", cs(cond),
                (w >> 12) & 0xF, sat, w & 0xF, suffix)
        elif (w & 0x0FF0F0D0) in (0x0700F010, 0x0700F050):
            sub = bool(w & 0x40)
            xch = bool(w & 0x20)
            mn = ("SMUSD" if sub else "SMUAD") + ("X" if xch else "")
            text = "%s%s R%d,R%d,R%d" % (
                mn, cs(cond), (w >> 16) & 0xF, w & 0xF, (w >> 8) & 0xF)
        elif (w & 0x0FF000D0) in (0x07000010, 0x07000050):
            sub = bool(w & 0x40)
            xch = bool(w & 0x20)
            mn = ("SMLSD" if sub else "SMLAD") + ("X" if xch else "")
            text = "%s%s R%d,R%d,R%d,R%d" % (
                mn, cs(cond), (w >> 16) & 0xF, w & 0xF,
                (w >> 8) & 0xF, (w >> 12) & 0xF)
        elif (w & 0x0FF000D0) in (0x07400010, 0x07400050):
            sub = bool(w & 0x40)
            xch = bool(w & 0x20)
            mn = ("SMLSLD" if sub else "SMLALD") + ("X" if xch else "")
            text = "%s%s R%d,R%d,R%d,R%d" % (
                mn, cs(cond), (w >> 12) & 0xF, (w >> 16) & 0xF,
                w & 0xF, (w >> 8) & 0xF)
        elif (w & 0x0FF0F0D0) == 0x0750F010:
            mn = "SMMULR" if w & 0x20 else "SMMUL"
            text = "%s%s R%d,R%d,R%d" % (
                mn, cs(cond), (w >> 16) & 0xF, w & 0xF, (w >> 8) & 0xF)
        elif (w & 0x0FF000D0) in (0x07500010, 0x075000D0):
            mn = "SMMLS" if (w & 0x0FF000D0) == 0x075000D0 else "SMMLA"
            if w & 0x20:
                mn += "R"
            text = "%s%s R%d,R%d,R%d,R%d" % (
                mn, cs(cond), (w >> 16) & 0xF, w & 0xF,
                (w >> 8) & 0xF, (w >> 12) & 0xF)
        elif (w & 0x0FF0F0F0) == 0x0780F010:
            text = "USAD8%s R%d,R%d,R%d" % (
                cs(cond), (w >> 16) & 0xF, w & 0xF, (w >> 8) & 0xF)
        elif (w & 0x0FF000F0) == 0x07800010:
            text = "USADA8%s R%d,R%d,R%d,R%d" % (
                cs(cond), (w >> 16) & 0xF, w & 0xF, (w >> 8) & 0xF,
                (w >> 12) & 0xF)
        elif (w & 0xFC70F000) == 0xF450F000:
            rn = (w >> 16) & 0xF
            U = (w >> 23) & 1
            off = w & 0xFFF
            if off == 0:
                text = "PLD [R%d]" % rn
            elif U:
                text = "PLD [R%d,#%d]" % (rn, off)
            else:
                text = "PLD [R%d,#-%d]" % (rn, off)
        elif (w & 0x0FBF0FFF) in (0x010F0000, 0x014F0000):  # MRS
            rd = (w >> 12) & 0xF
            src = "SPSR" if w & 0x00400000 else "CPSR"
            text = "MRS%s R%d,%s" % (cs(cond), rd, src)
        elif (w & 0x0FB0F000) in (0x0120F000, 0x0160F000,
                                  0x0320F000, 0x0360F000):  # MSR
            R = (w >> 22) & 1
            mask = (w >> 16) & 0xF
            fields = "".join(ch for bit, ch in
                             ((1, "c"), (2, "x"), (4, "s"), (8, "f"))
                             if mask & bit)
            psr = ("SPSR" if R else "CPSR") + ("_" + fields if fields else "")
            if w & (1 << 25):
                src = "#$%X" % _ror(w & 0xFF, ((w >> 8) & 0xF) * 2)
            else:
                src = "R%d" % (w & 0xF)
            text = "MSR%s %s,%s" % (cs(cond), psr, src)
        elif (w & 0x0FFF0FF0) == 0x016F0F10:
            text = "CLZ%s R%d,R%d" % (cs(cond), (w >> 12) & 0xF, w & 0xF)
        elif (w & 0x0FFF0FF0) in (0x06BF0F30, 0x06BF0FB0,
                                  0x06FF0FB0, 0x06FF0F30):
            mn = {0x06BF0F30: "REV", 0x06BF0FB0: "REV16",
                  0x06FF0FB0: "REVSH", 0x06FF0F30: "RBIT"}[
                      w & 0x0FFF0FF0]
            text = "%s%s R%d,R%d" % (mn, cs(cond), (w >> 12) & 0xF, w & 0xF)
        elif (w & 0x0FF0F0F0) in (0x0730F010, 0x0710F010):
            mn = "UDIV" if (w & 0x00200000) else "SDIV"
            text = "%s%s R%d,R%d,R%d" % (
                mn, cs(cond), (w >> 16) & 0xF, w & 0xF, (w >> 8) & 0xF)
        elif (w & 0x0FF00000) in (0x03000000, 0x03400000):
            rd = (w >> 12) & 0xF
            imm = (((w >> 16) & 0xF) << 12) | (w & 0xFFF)
            mn = "MOVW" if (w & 0x0FF00000) == 0x03000000 else "MOVT"
            text = "%s%s R%d,#$%X" % (mn, cs(cond), rd, imm)
        elif (w & 0x0C000000) == 0x04000000:             # LDR / STR
            P = (w >> 24) & 1
            U = (w >> 23) & 1
            B = (w >> 22) & 1
            Wb = (w >> 21) & 1
            L = (w >> 20) & 1
            rn = (w >> 16) & 0xF
            rd = (w >> 12) & 0xF
            if w & (1 << 25):
                rm = w & 0xF
                typ = (w >> 5) & 3
                amount = (w >> 7) & 0x1F
                if amount == 0 and typ == 0:
                    ls_off = "R%d" % rm
                else:
                    ls_off = "R%d,%s" % (rm, shift_text(typ, amount))
            else:
                offv = w & 0xFFF
                ls_off = "#%d" % offv if offv else ""
            if not U and ls_off:
                if ls_off.startswith("#"):
                    ls_off = "#-%d" % int(ls_off[1:])
                else:
                    ls_off = "-" + ls_off
            mn = ("LDR" if L else "STR") + ("B" if B else "")
            text = "%s%s R%d,%s" % (
                mn, cs(cond), rd, mem_text(rn, ls_off, bool(P),
                                           bool(Wb) and bool(P)))
        elif (w & 0x0E000000) == 0x08000000:             # LDM / STM
            P = (w >> 24) & 1
            U = (w >> 23) & 1
            S = (w >> 22) & 1
            Wb = (w >> 21) & 1
            L = (w >> 20) & 1
            rn = (w >> 16) & 0xF
            mask = w & 0xFFFF
            mode = {(0, 1): "IA", (1, 1): "IB",
                    (0, 0): "DA", (1, 0): "DB"}[(P, U)]
            mn = ("LDM" if L else "STM") + mode
            if mask == 0:
                text = ".word $%08X" % w
            else:
                text = "%s%s R%d%s,%s%s" % (
                    mn, cs(cond), rn, "!" if Wb else "",
                    reglist(mask), "^" if S else "")
        elif (w & 0x0FF000F0) == 0x01200070:             # BKPT
            imm = (((w >> 4) & 0xFFF0) | (w & 0xF)) & 0xFFFF
            text = "BKPT #$%X" % imm
        elif (w & 0x0F000000) == 0x0F000000:             # SWI / SVC
            text = "SWI #$%X" % (w & 0xFFFFFF)
        elif (w & 0x0F0000F0) == 0x01000050:             # QADD group
            kind = (w >> 21) & 3
            mn = {0: "QADD", 1: "QSUB", 2: "QDADD", 3: "QDSUB"}[kind]
            rn = (w >> 16) & 0xF
            rd = (w >> 12) & 0xF
            rm = w & 0xF
            text = "%s%s R%d,R%d,R%d" % (mn, cs(cond), rd, rm, rn)
        elif (w & 0x0F000090) == 0x01000080:             # halfword multiply
            group = (w >> 21) & 3
            rd = (w >> 12) & 0xF
            rs = (w >> 8) & 0xF
            rm = w & 0xF
            x = "T" if w & (1 << 5) else "B"
            y = "T" if w & (1 << 6) else "B"
            ra = (w >> 16) & 0xF
            if group == 3:
                text = "SMUL%s%s%s R%d,R%d,R%d" % (
                    x, y, cs(cond), rd, rm, rs)
            elif group == 0:
                text = "SMLA%s%s%s R%d,R%d,R%d,R%d" % (
                    x, y, cs(cond), rd, rm, rs, ra)
            elif group == 2:
                text = "SMLAL%s%s%s R%d,R%d,R%d,R%d" % (
                    x, y, cs(cond), rd, ra, rm, rs)
            else:
                if w & (1 << 5):
                    text = "SMULW%s%s R%d,R%d,R%d" % (
                        y, cs(cond), rd, rm, rs)
                else:
                    text = "SMLAW%s%s R%d,R%d,R%d,R%d" % (
                        y, cs(cond), rd, rm, rs, ra)
        elif (w & 0x0C000000) == 0:                      # data processing
            op = (w >> 21) & 0xF
            s = (w >> 20) & 1
            rn = (w >> 16) & 0xF
            rd = (w >> 12) & 0xF
            mn = dp_names[op]
            sf = "S" if s and op not in dp_tests else ""
            dp_op2 = op2_text(w)
            if op in (13, 15):
                text = "%s%s%s R%d,%s" % (mn, cs(cond), sf, rd, dp_op2)
            elif op in dp_tests:
                text = "%s%s R%d,%s" % (mn, cs(cond), rn, dp_op2)
            else:
                text = "%s%s%s R%d,R%d,%s" % (
                    mn, cs(cond), sf, rd, rn, dp_op2)
        if text is None:
            text = ".word $%08X" % w
        out.append((pc, raw, text))
        pc = (pc + 4) & 0xFFFF
    return out

def _disarm64(mem: bytearray, start: int, count: int
              ) -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF
    conds = ["EQ", "NE", "CS", "CC", "MI", "PL", "VS", "VC",
             "HI", "LS", "GE", "LT", "GT", "LE", "AL", "NV"]
    barriers = {0xF: "SY", 0xE: "ST", 0xD: "LD", 0xB: "ISH",
                0xA: "ISHST", 0x9: "ISHLD", 0x7: "NSH", 0x6: "NSHST",
                0x5: "NSHLD", 0x3: "OSH", 0x2: "OSHST", 0x1: "OSHLD"}

    def rz(i: int, sf: bool) -> str:
        if i == 31:
            return "XZR" if sf else "WZR"
        return ("X%d" if sf else "W%d") % i

    def rsp(i: int, sf: bool) -> str:
        if i == 31:
            return "SP" if sf else "WSP"
        return ("X%d" if sf else "W%d") % i

    def fpreg(i: int, double: bool) -> str:
        return ("D%d" if double else "S%d") % i

    def simm_text(value: int) -> str:
        if value < 0:
            return "#-%d" % (-value)
        return "#%d" % value

    def offset_text(value: int, scale: int) -> str:
        value *= scale
        return "" if value == 0 else "," + simm_text(value)

    def ls_name(size: int, opc: int, unscaled: bool = False
                ) -> tuple[str, bool] | None:
        names: dict[int, str]
        if opc == 0:
            names = {0: "STRB", 1: "STRH", 2: "STR", 3: "STR"}
            if unscaled:
                names = {0: "STURB", 1: "STURH", 2: "STUR", 3: "STUR"}
            dest64 = size == 3
        elif opc == 1:
            names = {0: "LDRB", 1: "LDRH", 2: "LDR", 3: "LDR"}
            if unscaled:
                names = {0: "LDURB", 1: "LDURH", 2: "LDUR", 3: "LDUR"}
            dest64 = size == 3
        elif opc == 2:
            names = {0: "LDRSB", 1: "LDRSH", 2: "LDRSW"}
            if unscaled:
                names = {0: "LDURSB", 1: "LDURSH", 2: "LDURSW"}
            dest64 = True
        elif opc == 3:
            names = {0: "LDRSB", 1: "LDRSH"}
            if unscaled:
                names = {0: "LDURSB", 1: "LDURSH"}
            dest64 = False
        else:
            return None
        if size not in names:
            return None
        return names[size], dest64

    for _ in range(count):
        w = _read(mem, pc, 4)
        raw = w.to_bytes(4, "little")
        text = None
        if w == 0xD503201F:
            text = "NOP"
        elif (w & 0xFFFFFFE0) in _A64_MRS:
            text = "MRS X%d,%s" % (
                w & 0x1F, _A64_MRS[w & 0xFFFFFFE0])
        elif (w & 0xFFFFFFE0) in _A64_MSR:
            text = "MSR %s,X%d" % (
                _A64_MSR[w & 0xFFFFFFE0], w & 0x1F)
        elif (w & 0xFFE0FC00) in _A64_FP_BIN:
            mn, double = _A64_FP_BIN[w & 0xFFE0FC00]
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            text = "%s %s,%s,%s" % (
                mn, fpreg(rd, double), fpreg(rn_, double),
                fpreg(rm, double))
        elif (w & 0xFFFFFC00) in (
                0x1E380000, 0x1E780000, 0x9E380000, 0x9E780000,
                0x1E390000, 0x1E790000, 0x9E390000, 0x9E790000):
            conv_key = w & 0xFFFFFC00
            mn = "FCVTZS" if conv_key in (
                0x1E380000, 0x1E780000, 0x9E380000, 0x9E780000
            ) else "FCVTZU"
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            is64 = bool(w & 0x80000000)
            src_double = bool(w & 0x00400000)
            text = "%s %s%d,%s" % (
                mn, "X" if is64 else "W", rd, fpreg(rn_, src_double))
        elif (w & 0xFFFFFC00) in (
                0x1E220000, 0x1E620000, 0x9E220000, 0x9E620000,
                0x1E230000, 0x1E630000, 0x9E230000, 0x9E630000):
            conv_key = w & 0xFFFFFC00
            mn = "SCVTF" if conv_key in (
                0x1E220000, 0x1E620000, 0x9E220000, 0x9E620000
            ) else "UCVTF"
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            dst_double = bool(w & 0x00400000)
            is64 = bool(w & 0x80000000)
            text = "%s %s,%s%d" % (
                mn, fpreg(rd, dst_double), "X" if is64 else "W", rn_)
        elif (w & 0xFFFFFC00) == 0x1E22C000:
            text = "FCVT D%d,S%d" % (w & 0x1F, (w >> 5) & 0x1F)
        elif (w & 0xFFFFFC00) == 0x1E624000:
            text = "FCVT S%d,D%d" % (w & 0x1F, (w >> 5) & 0x1F)
        elif (w & 0xFFFFFC00) in _A64_FP_UN:
            mn, double = _A64_FP_UN[w & 0xFFFFFC00]
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            text = "%s %s,%s" % (
                mn, fpreg(rd, double), fpreg(rn_, double))
        elif (w & 0xFFFFFC00) in (0x1E204000, 0x1E604000):
            double = (w & 0xFFFFFC00) == 0x1E604000
            text = "FMOV %s,%s" % (
                fpreg(w & 0x1F, double),
                fpreg((w >> 5) & 0x1F, double))
        elif (w & 0xFFFFFC00) == 0x1E270000:
            text = "FMOV S%d,W%d" % (w & 0x1F, (w >> 5) & 0x1F)
        elif (w & 0xFFFFFC00) == 0x1E260000:
            text = "FMOV W%d,S%d" % (w & 0x1F, (w >> 5) & 0x1F)
        elif (w & 0xFFFFFC00) == 0x9E670000:
            text = "FMOV D%d,X%d" % (w & 0x1F, (w >> 5) & 0x1F)
        elif (w & 0xFFFFFC00) == 0x9E660000:
            text = "FMOV X%d,D%d" % (w & 0x1F, (w >> 5) & 0x1F)
        elif (w & 0xFFE0FC00) in (0x1E202000, 0x1E602000) and \
                not (w & 0x8):
            double = (w & 0xFFE0FC00) == 0x1E602000
            text = "FCMP %s,%s" % (
                fpreg((w >> 5) & 0x1F, double),
                fpreg((w >> 16) & 0x1F, double))
        elif (w & 0xFFE0FC1F) in (0x1E202008, 0x1E602008):
            double = (w & 0xFFE0FC1F) == 0x1E602008
            text = "FCMP %s,#0.0" % fpreg((w >> 5) & 0x1F, double)
        elif (w & 0xFFFFFC1F) == 0xD65F0000:
            rm = (w >> 5) & 0x1F
            text = "RET" if rm == 30 else "RET X%d" % rm
        elif (w & 0xFFFFFC1F) == 0xD61F0000:
            text = "BR X%d" % ((w >> 5) & 0x1F)
        elif (w & 0xFFFFFC1F) == 0xD63F0000:
            text = "BLR X%d" % ((w >> 5) & 0x1F)
        elif (w & 0x7C000000) in (0x14000000, 0x94000000):
            off = w & 0x3FFFFFF
            if off & 0x2000000:
                off -= 0x4000000
            text = ("BL" if w & 0x80000000 else "B") + \
                " $%04X" % ((pc + (off << 2)) & 0xFFFF)
        elif (w & 0xFF000010) == 0x54000000:
            off = (w >> 5) & 0x7FFFF
            if off & 0x40000:
                off -= 0x80000
            text = "B%s $%04X" % (conds[w & 0xF],
                                  (pc + (off << 2)) & 0xFFFF)
        elif (w & 0x7F000000) in (0x34000000, 0x35000000):
            sf = bool(w & 0x80000000)
            rt = w & 0x1F
            off = (w >> 5) & 0x7FFFF
            if off & 0x40000:
                off -= 0x80000
            mn = "CBZ" if (w & 0x7F000000) == 0x34000000 else "CBNZ"
            text = "%s %s,$%04X" % (mn, rz(rt, sf),
                                    (pc + (off << 2)) & 0xFFFF)
        elif (w & 0x7F000000) in (0x36000000, 0x37000000):
            rt = w & 0x1F
            bit = ((w >> 26) & 0x20) | ((w >> 19) & 0x1F)
            off = (w >> 5) & 0x3FFF
            if off & 0x2000:
                off -= 0x4000
            mn = "TBZ" if (w & 0x7F000000) == 0x36000000 else "TBNZ"
            text = "%s X%d,#%d,$%04X" % (
                mn, rt, bit, (pc + (off << 2)) & 0xFFFF)
        elif (w & 0x9F000000) == 0x90000000:
            rd = w & 0x1F
            imm = (((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3)
            if imm & 0x100000:
                imm -= 0x200000
            target = ((pc & ~0xFFF) + (imm << 12)) & 0xFFFF
            text = "ADRP X%d,$%04X" % (rd, target)
        elif (w & 0x9F000000) == 0x10000000:
            rd = w & 0x1F
            imm = (((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3)
            if imm & 0x100000:
                imm -= 0x200000
            text = "ADR X%d,$%04X" % (rd, (pc + imm) & 0xFFFF)
        elif (w & 0x7F800000) in (0x52800000, 0x12800000, 0x72800000):
            sf = bool(w & 0x80000000)
            hw = (w >> 21) & 3
            imm = (w >> 5) & 0xFFFF
            op = w & 0x7F800000
            mn = {0x52800000: "MOVZ", 0x12800000: "MOVN",
                  0x72800000: "MOVK"}[op]
            suffix = ",LSL #%d" % (hw * 16) if hw else ""
            text = "%s %s,#$%X%s" % (mn, rz(w & 0x1F, sf), imm, suffix)
        elif (w & 0x3A000000) == 0x28000000:
            sf = bool(w & 0x80000000)
            load = bool(w & 0x00400000)
            index = (w >> 23) & 3
            scale = 8 if sf else 4
            off = (w >> 15) & 0x7F
            if off & 0x40:
                off -= 0x80
            off *= scale
            rn_ = (w >> 5) & 0x1F
            rt = w & 0x1F
            rt2 = (w >> 10) & 0x1F
            if index == 0:
                mn = "LDNP" if load else "STNP"
                addr = "[%s%s]" % (rsp(rn_, True),
                                  offset_text(off // scale, scale))
                text = "%s %s,%s,%s" % (
                    mn, rz(rt, sf), rz(rt2, sf), addr)
            else:
                mn = "LDP" if load else "STP"
                if index == 3:
                    addr = "[%s,%s]!" % (rsp(rn_, True),
                                        simm_text(off).lstrip("#"))
                elif index == 1:
                    addr = "[%s],%s" % (rsp(rn_, True),
                                       simm_text(off).lstrip("#"))
                else:
                    addr = "[%s%s]" % (rsp(rn_, True),
                                      offset_text(off // scale, scale))
                text = "%s %s,%s,%s" % (
                    mn, rz(rt, sf), rz(rt2, sf), addr)
        elif (w & 0x3FE0FC00) in (0x08007C00, 0x0800FC00):
            sf = ((w >> 30) & 3) == 3
            rs = (w >> 16) & 0x1F
            rt = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            mn = "STXR" if (w & 0x3FE0FC00) == 0x08007C00 else "STLXR"
            text = "%s %s,%s,[%s]" % (
                mn, rz(rs, False), rz(rt, sf), rsp(rn_, True))
        elif (w & 0x3FE08000) in (0x08200000, 0x08208000):
            sf = ((w >> 30) & 3) == 3
            rs = (w >> 16) & 0x1F
            rt = w & 0x1F
            rt2 = (w >> 10) & 0x1F
            rn_ = (w >> 5) & 0x1F
            mn = "STXP" if (w & 0x3FE08000) == 0x08200000 else "STLXP"
            text = "%s %s,%s,%s,[%s]" % (
                mn, rz(rs, False), rz(rt, sf), rz(rt2, sf),
                rsp(rn_, True))
        elif (w & 0x3FFFFC00) in (0x085F7C00, 0x085FFC00):
            sf = ((w >> 30) & 3) == 3
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            mn = "LDXR" if (w & 0x3FFFFC00) == 0x085F7C00 else "LDAXR"
            text = "%s %s,[%s]" % (
                mn, rz(rd, sf), rsp(rn_, True))
        elif (w & 0x3FFF8000) in (0x087F0000, 0x087F8000):
            sf = ((w >> 30) & 3) == 3
            rt = w & 0x1F
            rt2 = (w >> 10) & 0x1F
            rn_ = (w >> 5) & 0x1F
            mn = "LDXP" if (w & 0x3FFF8000) == 0x087F0000 else "LDAXP"
            text = "%s %s,%s,[%s]" % (
                mn, rz(rt, sf), rz(rt2, sf), rsp(rn_, True))
        elif (w & 0xFFFFFC00) in (
                0x88DFFC00, 0xC8DFFC00, 0x08DFFC00, 0x48DFFC00,
                0x889FFC00, 0xC89FFC00, 0x089FFC00, 0x489FFC00):
            op = w & 0xFFFFFC00
            rt = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            if op == 0x88DFFC00:
                text = "LDAR %s,[%s]" % (rz(rt, False), rsp(rn_, True))
            elif op == 0xC8DFFC00:
                text = "LDAR %s,[%s]" % (rz(rt, True), rsp(rn_, True))
            elif op == 0x08DFFC00:
                text = "LDARB %s,[%s]" % (rz(rt, False), rsp(rn_, True))
            elif op == 0x48DFFC00:
                text = "LDARH %s,[%s]" % (rz(rt, False), rsp(rn_, True))
            elif op == 0x889FFC00:
                text = "STLR %s,[%s]" % (rz(rt, False), rsp(rn_, True))
            elif op == 0xC89FFC00:
                text = "STLR %s,[%s]" % (rz(rt, True), rsp(rn_, True))
            elif op == 0x089FFC00:
                text = "STLRB %s,[%s]" % (rz(rt, False), rsp(rn_, True))
            else:
                text = "STLRH %s,[%s]" % (rz(rt, False), rsp(rn_, True))
        elif (w & 0x3B000000) == 0x18000000:
            opc = (w >> 30) & 3
            rt = w & 0x1F
            off = (w >> 5) & 0x7FFFF
            if off & 0x40000:
                off -= 0x80000
            target = (pc + (off << 2)) & 0xFFFF
            if opc == 2:
                text = "LDRSW X%d,$%04X" % (rt, target)
            elif opc in (0, 1):
                sf = opc == 1
                text = "LDR %s,$%04X" % (rz(rt, sf), target)
        elif (w & 0x3B200C00) == 0x38200800:
            size = (w >> 30) & 3
            opc = (w >> 22) & 3
            info = ls_name(size, opc)
            if info is not None:
                mn, dest64 = info
                rn_ = (w >> 5) & 0x1F
                rt = w & 0x1F
                rm = (w >> 16) & 0x1F
                option = (w >> 13) & 7
                scaled = bool(w & 0x1000)
                suffix = " #%d" % size if scaled and size else ""
                if option == 3:
                    ext = ",%s" % rz(rm, True)
                    if scaled and size:
                        ext += ",LSL #%d" % size
                elif option == 2:
                    ext = ",%s,UXTW" % rz(rm, False) + suffix
                elif option == 6:
                    ext = ",%s,SXTW" % rz(rm, False) + suffix
                elif option == 7:
                    ext = ",%s,SXTX" % rz(rm, True) + suffix
                else:
                    ext = None
                if ext is not None:
                    text = "%s %s,[%s%s]" % (
                        mn, rz(rt, dest64), rsp(rn_, True), ext)
        elif (w & 0x3B000000) == 0x38000000 and not (w & 0x400):
            size = (w >> 30) & 3
            opc = (w >> 22) & 3
            info = ls_name(size, opc, True)
            if info is not None:
                mn, dest64 = info
                rn_ = (w >> 5) & 0x1F
                rt = w & 0x1F
                imm = (w >> 12) & 0x1FF
                if imm & 0x100:
                    imm -= 0x200
                addr = "[%s]" % rsp(rn_, True)
                if imm:
                    addr = "[%s,%s]" % (rsp(rn_, True),
                                       simm_text(imm).lstrip("#"))
                text = "%s %s,%s" % (mn, rz(rt, dest64), addr)
        elif (w & 0x3B000000) == 0x39000000 or \
                ((w & 0x3B000000) == 0x38000000 and (w & 0x400)):
            size = (w >> 30) & 3
            opc = (w >> 22) & 3
            info = ls_name(size, opc)
            if info is not None:
                mn, dest64 = info
                rn_ = (w >> 5) & 0x1F
                rt = w & 0x1F
                if (w & 0x3B000000) == 0x39000000:
                    imm = (w >> 10) & 0xFFF
                    addr = "[%s%s]" % (rsp(rn_, True),
                                      offset_text(imm, 1 << size))
                else:
                    imm = (w >> 12) & 0x1FF
                    if imm & 0x100:
                        imm -= 0x200
                    if w & 0x800:
                        addr = "[%s,%s]!" % (
                            rsp(rn_, True), simm_text(imm).lstrip("#"))
                    else:
                        addr = "[%s],%s" % (
                            rsp(rn_, True), simm_text(imm).lstrip("#"))
                text = "%s %s,%s" % (mn, rz(rt, dest64), addr)
        elif (w & 0x7F800000) in (0x13000000, 0x33000000,
                                  0x53000000):
            sf = bool(w & 0x80000000)
            bits = 64 if sf else 32
            opc = (w >> 29) & 3
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            immr = (w >> 16) & 0x3F
            imms = (w >> 10) & 0x3F
            if opc == 0:
                if imms == bits - 1 and immr:
                    text = "ASR %s,%s,#%d" % (
                        rz(rd, sf), rz(rn_, sf), immr)
                elif immr == 0 and imms == 7:
                    text = "SXTB %s,%s" % (rz(rd, sf), rz(rn_, False))
                elif immr == 0 and imms == 15:
                    text = "SXTH %s,%s" % (rz(rd, sf), rz(rn_, False))
                elif sf and immr == 0 and imms == 31:
                    text = "SXTW %s,%s" % (rz(rd, True), rz(rn_, False))
                elif imms >= immr:
                    text = "SBFX %s,%s,#%d,#%d" % (
                        rz(rd, sf), rz(rn_, sf), immr, imms - immr + 1)
            elif opc == 2:
                if immr == 0 and imms == 7:
                    text = "UXTB %s,%s" % (rz(rd, False), rz(rn_, False))
                elif immr == 0 and imms == 15:
                    text = "UXTH %s,%s" % (rz(rd, False), rz(rn_, False))
                elif imms == bits - 1:
                    text = "LSR %s,%s,#%d" % (
                        rz(rd, sf), rz(rn_, sf), immr)
                elif imms < immr:
                    text = "LSL %s,%s,#%d" % (
                        rz(rd, sf), rz(rn_, sf), bits - immr)
                else:
                    text = "UBFX %s,%s,#%d,#%d" % (
                        rz(rd, sf), rz(rn_, sf), immr, imms - immr + 1)
            else:
                lsb = (-immr) % bits
                width = imms + 1
                if rn_ == 31:
                    text = "BFC %s,#%d,#%d" % (rz(rd, sf), lsb, width)
                else:
                    text = "BFI %s,%s,#%d,#%d" % (
                        rz(rd, sf), rz(rn_, sf), lsb, width)
        elif (w & 0x1F000000) == 0x11000000:
            sf = bool(w & 0x80000000)
            op = (w >> 29) & 3
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            imm = (w >> 10) & 0xFFF
            suffix = ""
            if w & 0x400000:
                suffix = ",LSL #12"
            mn = {0: "ADD", 1: "ADDS", 2: "SUB", 3: "SUBS"}[op]
            if rd == 31 and op in (1, 3):
                mn = "CMN" if op == 1 else "CMP"
                text = "%s %s,#$%X%s" % (mn, rz(rn_, sf), imm, suffix)
            else:
                text = "%s %s,%s,#$%X%s" % (
                    mn, rz(rd, sf), rz(rn_, sf), imm, suffix)
        elif (w & 0x7F400800) in (0x3A400000, 0x3A400800,
                                  0x7A400000, 0x7A400800):
            sf = bool(w & 0x80000000)
            mn = "CCMP" if (w & 0x40000000) else "CCMN"
            rn_ = (w >> 5) & 0x1F
            if w & 0x800:
                operand = "#$%X" % ((w >> 16) & 0x1F)
            else:
                operand = rz((w >> 16) & 0x1F, sf)
            nzcv = w & 0xF
            cnd = conds[(w >> 12) & 0xF]
            text = "%s %s,%s,#$%X,%s" % (
                mn, rz(rn_, sf), operand, nzcv, cnd)
        elif (w & 0x7FE0FC00) in (0x1A000000, 0x3A000000,
                                  0x5A000000, 0x7A000000):
            sf = bool(w & 0x80000000)
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            mn = {0x1A000000: "ADC", 0x3A000000: "ADCS",
                  0x5A000000: "SBC", 0x7A000000: "SBCS"}[
                      w & 0x7FE0FC00]
            text = "%s %s,%s,%s" % (
                mn, rz(rd, sf), rz(rn_, sf), rz(rm, sf))
        elif (w & 0x1F200000) == 0x0B000000:
            sf = bool(w & 0x80000000)
            op = (w >> 29) & 3
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            typ = (w >> 22) & 3
            amount = (w >> 10) & 0x3F
            if typ == 3:
                text = None
            else:
                if rd == 31 and op in (1, 3):
                    mn = "CMN" if op == 1 else "CMP"
                    text = "%s %s,%s" % (mn, rz(rn_, sf), rz(rm, sf))
                elif op == 2 and rn_ == 31 and typ == 0 and amount == 0:
                    text = "NEG %s,%s" % (rz(rd, sf), rz(rm, sf))
                else:
                    mn = {0: "ADD", 1: "ADDS",
                          2: "SUB", 3: "SUBS"}[op]
                    text = "%s %s,%s,%s" % (
                        mn, rz(rd, sf), rz(rn_, sf), rz(rm, sf))
                if typ != 0 or amount:
                    text += ",%s #%d" % (
                        ("LSL", "LSR", "ASR")[typ], amount)
        elif (w & 0x1F800000) == 0x12000000:
            sf = bool(w & 0x80000000)
            opc = (w >> 29) & 3
            n = (w >> 22) & 1
            immr = (w >> 16) & 0x3F
            imms = (w >> 10) & 0x3F
            value = _a64_decode_logical_imm(n, immr, imms, sf)
            if value is not None:
                rd = w & 0x1F
                rn_ = (w >> 5) & 0x1F
                if rd == 31 and opc == 3:
                    text = "TST %s,#$%X" % (rz(rn_, sf), value)
                else:
                    mn = {0: "AND", 1: "ORR", 2: "EOR", 3: "ANDS"}[opc]
                    text = "%s %s,%s,#$%X" % (
                        mn, rz(rd, sf), rz(rn_, sf), value)
        elif (w & 0x1F000000) == 0x0A000000:
            sf = bool(w & 0x80000000)
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            typ = (w >> 22) & 3
            amount = (w >> 10) & 0x3F
            op = (w >> 29) & 3
            neg = bool(w & 0x00200000)
            mn = {0: "AND", 1: "ORR", 2: "EOR", 3: "ANDS"}[op]
            if neg:
                mn = {"AND": "BIC", "ORR": "ORN", "EOR": "EON",
                      "ANDS": "BICS"}[mn]
            if rd == 31 and mn == "ANDS":
                text = "TST %s,%s" % (rz(rn_, sf), rz(rm, sf))
            elif mn == "ORR" and rn_ == 31 and not neg:
                text = "MOV %s,%s" % (rz(rd, sf), rz(rm, sf))
            elif mn == "ORN" and rn_ == 31:
                text = "MVN %s,%s" % (rz(rd, sf), rz(rm, sf))
            else:
                text = "%s %s,%s,%s" % (
                    mn, rz(rd, sf), rz(rn_, sf), rz(rm, sf))
            if typ != 0 or amount:
                text += ",%s #%d" % (
                    ("LSL", "LSR", "ASR", "ROR")[typ], amount)
        elif (w & 0x1FE00000) == 0x1B000000:
            sf = bool(w & 0x80000000)
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            ra = (w >> 10) & 0x1F
            if w & 0x8000:
                text = "MSUB %s,%s,%s,%s" % (
                    rz(rd, sf), rz(rn_, sf), rz(rm, sf), rz(ra, sf))
            elif ra == 31:
                text = "MUL %s,%s,%s" % (
                    rz(rd, sf), rz(rn_, sf), rz(rm, sf))
            else:
                text = "MADD %s,%s,%s,%s" % (
                    rz(rd, sf), rz(rn_, sf), rz(rm, sf), rz(ra, sf))
        elif (w & 0xFFE0FC00) in (0x9B407C00, 0x9BC07C00):
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            mn = "SMULH" if (w & 0xFFE0FC00) == 0x9B407C00 else "UMULH"
            text = "%s X%d,X%d,X%d" % (mn, rd, rn_, rm)
        elif (w & 0xFFE08000) in (0x9B200000, 0x9B208000,
                                  0x9BA00000, 0x9BA08000):
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            ra = (w >> 10) & 0x1F
            mn = {0x9B200000: "SMADDL", 0x9B208000: "SMSUBL",
                  0x9BA00000: "UMADDL", 0x9BA08000: "UMSUBL"}[
                      w & 0xFFE08000]
            text = "%s X%d,W%d,W%d,X%d" % (mn, rd, rn_, rm, ra)
        elif (w & 0x7FE0FC00) in (0x1AC00800, 0x1AC00C00,
                                  0x1AC02000, 0x1AC02400,
                                  0x1AC02800, 0x1AC02C00):
            sf = bool(w & 0x80000000)
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            mn = {0x1AC00800: "UDIV", 0x1AC00C00: "SDIV",
                  0x1AC02000: "LSLV", 0x1AC02400: "LSRV",
                  0x1AC02800: "ASRV", 0x1AC02C00: "RORV"}[
                      w & 0x7FE0FC00]
            text = "%s %s,%s,%s" % (
                mn, rz(rd, sf), rz(rn_, sf), rz(rm, sf))
        elif (w & 0x7FE00C00) in (0x1A800000, 0x1A800400,
                                  0x5A800000, 0x5A800400):
            sf = bool(w & 0x80000000)
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            cnd = conds[(w >> 12) & 0xF]
            mn = {0x1A800000: "CSEL", 0x1A800400: "CSINC",
                  0x5A800000: "CSINV", 0x5A800400: "CSNEG"}[
                      w & 0x7FE00C00]
            inv_cnd = conds[((w >> 12) & 0xF) ^ 1]
            if mn == "CSINC" and rn_ == 31 and rm == 31:
                text = "CSET %s,%s" % (rz(rd, sf), inv_cnd)
            elif mn == "CSINV" and rn_ == 31 and rm == 31:
                text = "CSETM %s,%s" % (rz(rd, sf), inv_cnd)
            elif mn == "CSINC" and rn_ == rm:
                text = "CINC %s,%s,%s" % (rz(rd, sf), rz(rn_, sf), inv_cnd)
            elif mn == "CSINV" and rn_ == rm:
                text = "CINV %s,%s,%s" % (rz(rd, sf), rz(rn_, sf), inv_cnd)
            elif mn == "CSNEG" and rn_ == rm:
                text = "CNEG %s,%s,%s" % (rz(rd, sf), rz(rn_, sf), inv_cnd)
            else:
                text = "%s %s,%s,%s,%s" % (
                    mn, rz(rd, sf), rz(rn_, sf), rz(rm, sf), cnd)
        elif (w & 0x7F800000) == 0x13800000:
            sf = bool(w & 0x80000000)
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            rm = (w >> 16) & 0x1F
            amount = (w >> 10) & 0x3F
            if rm == rn_:
                text = "ROR %s,%s,#%d" % (
                    rz(rd, sf), rz(rn_, sf), amount)
            else:
                text = "EXTR %s,%s,%s,#%d" % (
                    rz(rd, sf), rz(rn_, sf), rz(rm, sf), amount)
        elif (w & 0xFFFFFC00) in (0x5AC00800, 0xDAC00C00,
                                  0x5AC00400, 0xDAC00400,
                                  0xDAC00800, 0x5AC00000,
                                  0xDAC00000, 0x5AC01000,
                                  0xDAC01000):
            sf = bool(w & 0x80000000)
            rd = w & 0x1F
            rn_ = (w >> 5) & 0x1F
            op = w & 0xFFFFFC00
            mn = {0x5AC00800: "REV", 0xDAC00C00: "REV",
                  0x5AC00400: "REV16", 0xDAC00400: "REV16",
                  0xDAC00800: "REV32", 0x5AC00000: "RBIT",
                  0xDAC00000: "RBIT", 0x5AC01000: "CLZ",
                  0xDAC01000: "CLZ"}[op]
            text = "%s %s,%s" % (mn, rz(rd, sf), rz(rn_, sf))
        elif (w & 0xFFFFF0FF) in (0xD50330BF, 0xD503309F, 0xD50330DF):
            op = w & 0xFFFFF0FF
            mn = {0xD50330BF: "DMB", 0xD503309F: "DSB",
                  0xD50330DF: "ISB"}[op]
            text = "%s %s" % (mn, barriers.get((w >> 8) & 0xF, "SY"))
        elif w in (0xD503207F, 0xD503205F, 0xD503209F, 0xD503203F):
            text = {0xD503207F: "WFI", 0xD503205F: "WFE",
                    0xD503209F: "SEV", 0xD503203F: "YIELD"}[w]
        elif (w & 0xFFE0001F) in (0xD4000001, 0xD4200000):
            op = w & 0xFFE0001F
            mn = "SVC" if op == 0xD4000001 else "BRK"
            text = "%s #$%X" % (mn, (w >> 5) & 0xFFFF)
        if text is None:
            text = ".word $%08X" % w
        out.append((pc, raw, text))
        pc = (pc + 4) & 0xFFFF
    return out

def _dm6800(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF
    for _ in range(count):
        op = mem[pc]
        info = _R6800.get(op)
        raw = [op]
        if info is None:
            out.append((pc, bytes(raw), ".byte $%02X" % op))
            pc = (pc + 1) & 0xFFFF
            continue
        mn, mode = info
        if mode == "imp":
            text = mn
        elif mode == "rel":
            d = mem[(pc + 1) & 0xFFFF]; raw.append(d)
            off = d - 256 if d & 0x80 else d
            text = "%s $%04X" % (mn, (pc + 2 + off) & 0xFFFF)
        elif mode == "imm":
            v = mem[(pc + 1) & 0xFFFF]; raw.append(v)
            text = "%s #$%02X" % (mn, v)
        elif mode == "dir":
            v = mem[(pc + 1) & 0xFFFF]; raw.append(v)
            text = "%s $%02X" % (mn, v)
        elif mode == "ext":
            v = (mem[(pc + 1) & 0xFFFF] << 8) | mem[(pc + 2) & 0xFFFF]
            raw += [mem[(pc + 1) & 0xFFFF], mem[(pc + 2) & 0xFFFF]]
            text = "%s $%04X" % (mn, v)
        else:
            v = mem[(pc + 1) & 0xFFFF]; raw.append(v)
            text = "%s %d,X" % (mn, v)
        out.append((pc, bytes(raw), text))
        pc = (pc + len(raw)) & 0xFFFF
    return out


def _dm6809(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF

    def reg_name(code: int) -> str:
        return {0: "D", 1: "X", 2: "Y", 3: "U", 4: "S", 5: "PC",
                8: "A", 9: "B", 10: "CC", 11: "DP"}.get(code, "$%X" % code)

    def idx_text(p: int) -> tuple[str, int]:
        pb = mem[p]
        p = (p + 1) & 0xFFFF
        if not pb & 0x80:
            reg = ("X", "Y", "U", "S")[(pb >> 5) & 3]
            off = pb & 0x1F
            off = off - 0x20 if off & 0x10 else off
            return "%d,%s" % (off, reg), p
        rr = (pb >> 5) & 3
        reg = ("X", "Y", "U", "S")[rr]
        ind = bool(pb & 0x10)
        mode = pb & 0x0F
        if mode == 0:
            text, p = ",%s+" % reg, p
        elif mode == 1:
            text, p = ",%s++" % reg, p
        elif mode == 2:
            text, p = ",-%s" % reg, p
        elif mode == 3:
            text, p = ",--%s" % reg, p
        elif mode == 4:
            text, p = ",%s" % reg, p
        elif mode == 5:
            text, p = "B,%s" % reg, p
        elif mode == 6:
            text, p = "A,%s" % reg, p
        elif mode == 7:
            text, p = "0,%s" % reg, p
        elif mode == 8:
            off = mem[p]
            p = (p + 1) & 0xFFFF
            off = off - 0x100 if off & 0x80 else off
            text = "%d,%s" % (off, reg)
        elif mode == 9:
            off = (mem[p] << 8) | mem[p + 1]
            p = (p + 2) & 0xFFFF
            off = off - 0x10000 if off & 0x8000 else off
            text = "%d,%s" % (off, reg)
        elif mode == 0xA:
            text, p = "0,%s" % reg, p
        elif mode == 0xB:
            text, p = "D,%s" % reg, p
        elif mode == 0xC:
            off = mem[p]
            p = (p + 1) & 0xFFFF
            off = off - 0x100 if off & 0x80 else off
            text = "%d,PCR" % off
        elif mode == 0xD:
            off = (mem[p] << 8) | mem[p + 1]
            p = (p + 2) & 0xFFFF
            off = off - 0x10000 if off & 0x8000 else off
            text = "%d,PCR" % off
        elif mode == 0xE:
            text, p = "0,%s" % reg, p
        else:
            addr = (mem[p] << 8) | mem[p + 1]
            p = (p + 2) & 0xFFFF
            return "[$%04X]" % addr, p
        if ind:
            text = "[" + text + "]"
        return text, p

    for _ in range(count):
        pre = 0
        op = mem[pc]
        raw = [op]
        p = (pc + 1) & 0xFFFF
        if op in (0x10, 0x11):
            pre = op
            op = mem[p]
            raw.append(op)
            p = (p + 1) & 0xFFFF
        info = _R6809.get((pre, op))
        if info is None:
            out.append((pc, bytes([mem[pc]]), ".byte $%02X" % mem[pc]))
            pc = (pc + 1) & 0xFFFF
            continue
        mn, mode, size, extra = info
        if mode == "rel8":
            off = mem[p]
            raw.append(off)
            p = (p + 1) & 0xFFFF
            off = off - 0x100 if off & 0x80 else off
            text = "%s $%04X" % (mn, (p + off) & 0xFFFF)
        elif mode == "rel16":
            off = (mem[p] << 8) | mem[p + 1]
            raw += [mem[p], mem[p + 1]]
            p = (p + 2) & 0xFFFF
            off = off - 0x10000 if off & 0x8000 else off
            text = "%s $%04X" % (mn, (p + off) & 0xFFFF)
        elif mode == "inh":
            if not extra:
                text = mn
            else:
                pb = mem[p]
                raw.append(pb)
                p = (p + 1) & 0xFFFF
                if mn in ("ORCC", "ANDCC", "CWAI"):
                    text = "%s #$%02X" % (mn, pb)
                elif mn in ("EXG", "TFR"):
                    text = "%s %s,%s" % (
                        mn, reg_name((pb >> 4) & 0xF), reg_name(pb & 0xF))
                else:
                    names = []
                    stack_reg = "U" if mn in ("PSHS", "PULS") else "S"
                    for bit, name in ((0, "CC"), (1, "A"), (2, "B"),
                                      (3, "DP"), (4, "X"), (5, "Y"),
                                      (6, stack_reg), (7, "PC")):
                        if pb & (1 << bit):
                            names.append(name)
                    text = "%s %s" % (mn, ",".join(names))
        elif mode == "imm":
            if size == 2:
                v = (mem[p] << 8) | mem[p + 1]
                raw += [mem[p], mem[p + 1]]
                p = (p + 2) & 0xFFFF
                text = "%s #$%04X" % (mn, v)
            else:
                v = mem[p]
                raw.append(v)
                p = (p + 1) & 0xFFFF
                text = "%s #$%02X" % (mn, v)
        elif mode == "dir":
            v = mem[p]
            raw.append(v)
            p = (p + 1) & 0xFFFF
            text = "%s $%02X" % (mn, v)
        elif mode == "ext":
            v = (mem[p] << 8) | mem[p + 1]
            raw += [mem[p], mem[p + 1]]
            p = (p + 2) & 0xFFFF
            text = "%s $%04X" % (mn, v)
        else:
            operand, p = idx_text(p)
            raw = list(mem[pc:p])
            text = "%s %s" % (mn, operand)
        out.append((pc, bytes(raw), text))
        pc = p
    return out


def _d65816(mem: bytearray, start: int, count: int
           ) -> list[tuple[int, bytes, str]]:
    out = []
    banked = len(mem) >= 0x1000000
    pbr = (start >> 16) & 0xFF if banked else 0
    pc = start & 0xFFFF
    a16 = x16 = False

    def read(addr: int, nbytes: int) -> int:
        if banked:
            addr = ((pbr << 16) | (addr & 0xFFFF)) & 0xFFFFFF
            return int.from_bytes(
                bytes(mem[(addr + k) & 0xFFFFFF] for k in range(nbytes)),
                "little")
        return _read(mem, addr & 0xFFFF, nbytes, "little")

    def raw_bytes(offset: int, nbytes: int) -> list[int]:
        return [read(pc + offset + k, 1) for k in range(nbytes)]

    def fmt(value: int) -> str:
        return ("$%06X" if banked else "$%04X") % value

    def full(low: int) -> int:
        return ((pbr << 16) | (low & 0xFFFF)) if banked else (low & 0xFFFF)

    for _ in range(count):
        op = read(pc, 1)
        raw = [op]
        size = 1
        if op in (0xC2, 0xE2):
            v = read(pc + 1, 1); raw.append(v); size = 2
            text = ("REP" if op == 0xC2 else "SEP") + " #$%02X" % v
            if op == 0xC2:
                a16 = a16 or bool(v & 0x20)
                x16 = x16 or bool(v & 0x10)
            else:
                a16 = a16 and not (v & 0x20)
                x16 = x16 and not (v & 0x10)
        elif op in (0x5C, 0x22):
            v = read(pc + 1, 3); raw += raw_bytes(1, 3); size = 4
            text = ("JML" if op == 0x5C else "JSL") + " $%06X" % v
        elif op == 0x00:
            v = read(pc + 1, 1); raw.append(v); size = 2
            text = "BRK #$%02X" % v
        elif op == 0x02:
            v = read(pc + 1, 1); raw.append(v); size = 2
            text = "COP #$%02X" % v
        elif op == 0x42:
            v = read(pc + 1, 1); raw.append(v); size = 2
            text = "WDM #$%02X" % v
        elif op in (0x4C, 0x20, 0x6C, 0x7C, 0xDC, 0xFC):
            v = read(pc + 1, 2); raw += raw_bytes(1, 2); size = 3
            if op == 0x6C:
                text = "JMP (%s)" % fmt(full(v))
            elif op == 0x7C:
                text = "JMP (%s,X)" % fmt(full(v))
            elif op == 0xDC:
                text = "JMP [%s]" % fmt(full(v))
            elif op == 0xFC:
                text = "JSR (%s,X)" % fmt(full(v))
            else:
                text = ("JMP" if op == 0x4C else "JSR") + " " + fmt(full(v))
        elif op == 0x82:
            v = read(pc + 1, 2); raw += raw_bytes(1, 2); size = 3
            off = v - 0x10000 if v & 0x8000 else v
            text = "BRL " + fmt(full(pc + 3 + off))
        elif op == 0xF4:
            v = read(pc + 1, 2); raw += raw_bytes(1, 2); size = 3
            text = "PEA #$%04X" % v
        elif op == 0xD4:
            v = read(pc + 1, 1); raw.append(v); size = 2
            text = "PEI ($%02X)" % v
        elif op == 0x62:
            v = read(pc + 1, 2); raw += raw_bytes(1, 2); size = 3
            off = v - 0x10000 if v & 0x8000 else v
            text = "PER " + fmt(full(pc + 3 + off))
        elif op in (0x54, 0x44):
            dest = read(pc + 1, 1)
            src = read(pc + 2, 1)
            raw += [dest, src]; size = 3
            text = ("MVN" if op == 0x54 else "MVP") + \
                " $%02X,$%02X" % (src, dest)
        else:
            info = _R65816.get(op)
            if info is None:
                out.append((full(pc), bytes(raw), ".byte $%02X" % op))
                pc = (pc + 1) & 0xFFFF
                continue
            mn, mode = info
            if mode in ("imp", "acc"):
                text = mn if mode == "imp" else mn + " A"
            elif mode == "rel":
                d = read(pc + 1, 1); raw.append(d); size = 2
                off = d - 256 if d & 0x80 else d
                text = "%s %s" % (mn, fmt(full(pc + 2 + off)))
            elif mode == "imm":
                wide = x16 if mn in _65816_XREGS else a16
                if wide:
                    v = read(pc + 1, 2); raw += raw_bytes(1, 2); size = 3
                    text = "%s #$%04X" % (mn, v)
                else:
                    v = read(pc + 1, 1); raw.append(v); size = 2
                    text = "%s #$%02X" % (mn, v)
            elif mode in ("zp", "zpx", "zpy"):
                v = read(pc + 1, 1); raw.append(v); size = 2
                suffix = {"zp": "", "zpx": ",X", "zpy": ",Y"}[mode]
                text = "%s $%02X%s" % (mn, v, suffix)
            elif mode == "ind":
                v = read(pc + 1, 1); raw.append(v); size = 2
                text = "%s ($%02X)" % (mn, v)
            elif mode == "sr":
                v = read(pc + 1, 1); raw.append(v); size = 2
                text = "%s $%02X,S" % (mn, v)
            elif mode == "sry":
                v = read(pc + 1, 1); raw.append(v); size = 2
                text = "%s ($%02X,S),Y" % (mn, v)
            elif mode == "indx":
                v = read(pc + 1, 1); raw.append(v); size = 2
                text = "%s ($%02X,X)" % (mn, v)
            elif mode == "indy":
                v = read(pc + 1, 1); raw.append(v); size = 2
                text = "%s ($%02X),Y" % (mn, v)
            elif mode == "indlong":
                v = read(pc + 1, 1); raw.append(v); size = 2
                text = "%s [$%02X]" % (mn, v)
            elif mode == "indlongy":
                v = read(pc + 1, 1); raw.append(v); size = 2
                text = "%s [$%02X],Y" % (mn, v)
            elif mode == "abs":
                v = read(pc + 1, 2); raw += raw_bytes(1, 2); size = 3
                text = "%s %s" % (mn, fmt(full(v)))
            elif mode == "absx":
                v = read(pc + 1, 2); raw += raw_bytes(1, 2); size = 3
                text = "%s %s,X" % (mn, fmt(full(v)))
            elif mode == "absy":
                v = read(pc + 1, 2); raw += raw_bytes(1, 2); size = 3
                text = "%s %s,Y" % (mn, fmt(full(v)))
            elif mode == "long":
                v = read(pc + 1, 3); raw += raw_bytes(1, 3); size = 4
                text = "%s $%06X" % (mn, v)
            else:
                v = read(pc + 1, 3); raw += raw_bytes(1, 3); size = 4
                text = "%s $%06X,X" % (mn, v)
        out.append((full(pc), bytes(raw), text))
        pc = (pc + size) & 0xFFFF
    return out


def _dis68k(mem: bytearray, start: int, count: int,
            copro: str = "fpu") -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF
    bnames = {v: k for k, v in _B68.items()}
    ccnames = ["T", "F", "HI", "LS", "CC", "CS", "NE", "EQ",
               "VC", "VS", "PL", "MI", "GE", "LT", "GT", "LE"]
    sizename = {0: "B", 1: "W", 2: "L"}
    pmmu_cc = {v: k for k, v in _M68K_PMMU_CC.items()}

    def get(addr: int) -> int:
        return mem[addr & 0xFFFF]

    def word(addr: int) -> int:
        return (get(addr) << 8) | get(addr + 1)

    def long(addr: int) -> int:
        return (word(addr) << 16) | word(addr + 2)

    def full_ea(base_name: str, at: int) -> tuple[str, int]:
        ext = word(at)
        p = at + 2
        bs = bool(ext & 0x0080)
        is_sup = bool(ext & 0x0040)
        bd_code = (ext >> 4) & 3
        bd = 0
        if bd_code == 2:
            bd = word(p)
            bd = bd - 0x10000 if bd & 0x8000 else bd
            p += 2
        elif bd_code == 3:
            bd = long(p)
            bd = bd - 0x100000000 if bd & 0x80000000 else bd
            p += 4
        od_code = ext & 3
        od = 0
        od_suffix = ""
        if od_code == 2:
            od = word(p)
            od = od - 0x10000 if od & 0x8000 else od
            od_suffix = ".W"
            p += 2
        elif od_code == 3:
            od = long(p)
            od = od - 0x100000000 if od & 0x80000000 else od
            od_suffix = ".L"
            p += 4
        index = ""
        if not is_sup:
            ireg = (ext >> 12) & 7
            index = ("A" if ext & 0x8000 else "D") + str(ireg)
            index += ".L" if ext & 0x0800 else ".W"
            scale = (1, 2, 4, 8)[(ext >> 9) & 3]
            if scale != 1:
                index += "*%d" % scale
        base = "" if bs else base_name
        bdtext = "" if bd_code == 1 else str(bd)
        i_is = ext & 7
        if i_is == 0:
            parts = [x for x in (bdtext, base, index) if x]
            return "(" + ",".join(parts) + ")", p
        if i_is & 4:
            inner = [x for x in (bdtext, base) if x]
            tail = [x for x in (index,
                                (str(od) + od_suffix) if od_code != 1 else "")
                    if x]
            text = "([" + ",".join(inner) + "]"
            if tail:
                text += "," + ",".join(tail)
            return text + ")", p
        inner = [x for x in (bdtext, base, index) if x]
        text = "([" + ",".join(inner) + "]"
        if od_code != 1:
            text += "," + str(od) + od_suffix
        return text + ")", p

    def ea(mode: int, reg: int, at: int, size: int) -> tuple[str, int]:
        if mode == 0:
            return "D%d" % reg, at
        if mode == 1:
            return "A%d" % reg, at
        if mode == 2:
            return "(A%d)" % reg, at
        if mode == 3:
            return "(A%d)+" % reg, at
        if mode == 4:
            return "-(A%d)" % reg, at
        if mode == 5:
            d = word(at)
            d = d - 0x10000 if d & 0x8000 else d
            return "%d(A%d)" % (d, reg), at + 2
        if mode == 6:
            ext = word(at)
            if ext & 0x0100:
                return full_ea("A%d" % reg, at)
            d = ext & 0xFF
            d = d - 0x100 if d & 0x80 else d
            idx = (ext >> 12) & 7
            name = ("A" if ext & 0x8000 else "D") + str(idx)
            sz = "L" if ext & 0x0800 else "W"
            return "(%d,A%d,%s.%s)" % (d, reg, name, sz), at + 2
        if mode == 7:
            if reg == 0:
                v = word(at)
                return "($%04X).W" % v, at + 2
            if reg == 1:
                return "($%08X).L" % long(at), at + 4
            if reg == 2:
                d = word(at)
                d = d - 0x10000 if d & 0x8000 else d
                return "(%d,PC)" % d, at + 2
            if reg == 3:
                ext = word(at)
                if ext & 0x0100:
                    return full_ea("PC", at)
                d = ext & 0xFF
                d = d - 0x100 if d & 0x80 else d
                idx = (ext >> 12) & 7
                name = ("A" if ext & 0x8000 else "D") + str(idx)
                sz = "L" if ext & 0x0800 else "W"
                return "(%d,PC,%s.%s)" % (d, name, sz), at + 2
            if reg == 4:
                if size == 0:
                    return "#$%02X" % (word(at) & 0xFF), at + 2
                if size == 1:
                    return "#$%04X" % word(at), at + 2
                return "#$%08X" % long(at), at + 4
        return "?", at

    def masktext(mask: int, reverse: bool = False) -> str:
        parts = []
        for reg in range(16):
            bit = 15 - reg if reverse else reg
            if mask & (1 << bit):
                parts.append("D%d" % reg if reg < 8 else "A%d" % (reg - 8))
        return "/".join(parts)

    for _ in range(count):
        op = word(pc)
        p = (pc + 2) & 0xFFFF
        text = None
        if op in (0x4AC8, 0x4ACC):
            text = "HALT" if op == 0x4AC8 else "PULSE"
        elif (op & 0xFFC0) in (0xF100, 0xF140):
            ea_text, p = ea((op >> 3) & 7, op & 7, p, 2)
            text = "%s %s" % (
                "PSAVE" if (op & 0xFFC0) == 0xF100 else "PRESTORE",
                ea_text)
        elif op == 0xF800:
            p += 2
            value = word(p)
            p += 2
            text = "LPSTOP #$%04X" % value
        elif (op & 0xFFF8) in (0xF5C8, 0xF588):
            text = "%s (A%d)" % (
                "PLPAR" if (op & 0xFFF8) == 0xF5C8 else "PLPAW", op & 7)
        elif (op & 0xFF00) == 0xF400:
            cache = (op >> 6) & 3
            scope = (op >> 3) & 3
            reg = op & 7
            mn = "CPUSH" if op & 0x20 else "CINV"
            suffix = {1: "L", 2: "P", 3: "A"}.get(scope, "?")
            if scope == 3:
                text = "%s%s #%d" % (mn, suffix, cache)
            else:
                text = "%s%s #%d,(A%d)" % (mn, suffix, cache, reg)
        elif (op & 0xFFF8) in (0xF500, 0xF508, 0xF510, 0xF518):
            kind = op & 0xFFF8
            if kind == 0xF500:
                text = "PFLUSHN (A%d)" % (op & 7)
            elif kind == 0xF508:
                text = "PFLUSH (A%d)" % (op & 7)
            elif kind == 0xF510:
                text = "PFLUSHAN"
            else:
                text = "PFLUSHA"
        elif (op & 0xFFF8) in (0xF548, 0xF568):
            text = "%s (A%d)" % (
                "PTESTW" if (op & 0xFFF8) == 0xF548 else "PTESTR",
                op & 7)
        elif (op & 0xFF00) == 0xF000 and \
                    (op & 0xFFC0) not in (0xF040, 0xF080, 0xF0C0) and (
                        op == 0xF000 or ((op >> 3) & 7) in (2, 5, 6) or
                        (((op >> 3) & 7) == 7 and (op & 7) < 2)):
            cmd = word(p)
            p += 2
            if cmd == 0xA000:
                ea_text, p = ea((op >> 3) & 7, op & 7, p, 2)
                text = "PFLUSHR %s" % ea_text
            elif (cmd & 0xFFC0) == 0x2800 or \
                    (cmd & 0xFFF8) == 0x2C00:
                if (cmd & 0xFFC0) == 0x2800:
                    source = "VAL"
                else:
                    source = "A%d" % (cmd & 7)
                ea_text, p = ea((op >> 3) & 7, op & 7, p, 2)
                text = "PVALID %s,%s" % (source, ea_text)
            elif (cmd & 0xFC00) in (0x3400, 0x3C00):
                fc = cmd & 0x1F
                mask = (cmd >> 5) & 7
                if fc & 0x10:
                    fc_text = "#%d" % (fc & 7)
                elif (fc & 0x18) == 0x08:
                    fc_text = "D%d" % (fc & 7)
                elif fc == 0:
                    fc_text = "SFC"
                elif fc == 1:
                    fc_text = "DFC"
                else:
                    fc_text = "#$%X" % fc
                if cmd & 0x0800:
                    ea_text, p = ea((op >> 3) & 7, op & 7, p, 2)
                    text = "PFLUSHS %s,#%d,%s" % (fc_text, mask, ea_text)
                else:
                    text = "PFLUSHS %s,#%d" % (fc_text, mask)
            elif (cmd & 0xE000) == 0x2000:
                def fc_text_of(value: int) -> str:
                    if value & 0x10:
                        return "#%d" % (value & 7)
                    if (value & 0x18) == 0x08:
                        return "D%d" % (value & 7)
                    if value == 0:
                        return "SFC"
                    if value == 1:
                        return "DFC"
                    return "#$%X" % value

                mode = (cmd >> 10) & 7
                fc = cmd & 0x1F
                if mode == 0:
                    rw = (cmd >> 9) & 1
                    ea_text, p = ea((op >> 3) & 7, op & 7, p, 2)
                    text = "%s %s,%s" % (
                        "PLOADR" if rw else "PLOADW",
                        fc_text_of(fc), ea_text)
                elif mode in (4, 6):
                    mask = (cmd >> 5) & 7
                    if mode == 4:
                        text = "PFLUSH %s,#%d" % (
                            fc_text_of(fc), mask)
                    else:
                        ea_text, p = ea((op >> 3) & 7, op & 7, p, 2)
                        text = "PFLUSH %s,#%d,%s" % (
                            fc_text_of(fc), mask, ea_text)
                elif mode == 1:
                    text = "PFLUSHA"
            elif (cmd & 0xC000) == 0x8000:
                level = (cmd >> 10) & 7
                rw = (cmd >> 9) & 1
                have_areg = bool(cmd & 0x100)
                areg = (cmd >> 5) & 7
                fc = cmd & 0x1F
                if fc & 0x10:
                    fc_text = "#%d" % (fc & 7)
                elif (fc & 0x18) == 0x08:
                    fc_text = "D%d" % (fc & 7)
                elif fc == 0:
                    fc_text = "SFC"
                elif fc == 1:
                    fc_text = "DFC"
                else:
                    fc_text = "#$%X" % fc
                ea_text, p = ea((op >> 3) & 7, op & 7, p, 2)
                text = "%s %s,%s,#%d%s" % (
                    "PTESTR" if rw else "PTESTW", fc_text,
                    ea_text, level,
                    ",A%d" % areg if have_areg else "")
            else:
                preg = (cmd >> 10) & 0x1F
                rw = (cmd >> 9) & 1
                fd = (cmd >> 8) & 1
                mmu_names = {0x10: "TC", 0x12: "SRP", 0x13: "CRP",
                             0x02: "TT0", 0x03: "TT1", 0x18: "MMUSR"}
                name = mmu_names.get(preg)
                if name is not None:
                    size = {"TC": 2, "SRP": 2, "CRP": 2, "TT0": 2,
                            "TT1": 2, "MMUSR": 1}.get(name, 2)
                    ea_text, p = ea((op >> 3) & 7, op & 7, p, size)
                    mn = "PMOVEFD" if fd else "PMOVE"
                    if rw:
                        text = "%s %s,%s" % (mn, name, ea_text)
                    else:
                        text = "%s %s,%s" % (mn, ea_text, name)
        if (op & 0xFFF8) == 0xF620:
            ay = (word(p) >> 12) & 7
            p += 2
            text = "MOVE16 (A%d)+,(A%d)+" % (op & 7, ay)
        elif (op & 0xFFF8) in (0xF600, 0xF608, 0xF610, 0xF618):
            kind = op & 0xFFF8
            ax = op & 7
            addr = long(p)
            p += 4
            if kind == 0xF600:
                text = "MOVE16 (A%d)+,($%08X).L" % (ax, addr)
            elif kind == 0xF608:
                text = "MOVE16 ($%08X).L,(A%d)+" % (addr, ax)
            elif kind == 0xF610:
                text = "MOVE16 (A%d),($%08X).L" % (ax, addr)
            else:
                text = "MOVE16 ($%08X).L,(A%d)" % (addr, ax)
        if copro == "68851" and (op & 0xFFC0) in (0xF080, 0xF0C0):
            cond = op & 0xF
            d = long(p) if op & 0x40 else word(p)
            p += 4 if op & 0x40 else 2
            if d & (0x80000000 if op & 0x40 else 0x8000):
                d -= (0x100000000 if op & 0x40 else 0x10000)
            suffix = ".L" if op & 0x40 else ""
            text = "PB%s%s $%04X" % (
                pmmu_cc.get(cond, "??"), suffix,
                (pc + 2 + d) & 0xFFFF)
        elif copro == "68851" and (op & 0xFFF8) == 0xF048:
            dn = op & 7
            cond = word(p) & 0xF
            p += 2
            d = word(p)
            p += 2
            text = "PDB%s D%d,$%04X" % (
                pmmu_cc.get(cond, "??"), dn, (pc + 2 + d) & 0xFFFF)
        elif copro == "68851" and op in (0xF07A, 0xF07B, 0xF07C):
            cond = word(p) & 0xF
            p += 2
            suffix = ""
            if op == 0xF07A:
                value = word(p)
                p += 2
                suffix = ".W #$%04X" % value
            elif op == 0xF07B:
                value = long(p)
                p += 4
                suffix = ".L #$%08X" % value
            text = "PTRAP%s%s" % (pmmu_cc.get(cond, "??"), suffix)
        elif copro == "68851" and (op & 0xFFC0) == 0xF040:
            cond = word(p) & 0xF
            p += 2
            dst, p = ea((op >> 3) & 7, op & 7, p, 0)
            text = "PS%s %s" % (pmmu_cc.get(cond, "??"), dst)
        elif (op & 0xFFF8) == 0xF048:
            cc = word(p) & 0x1F
            p += 2
            d = word(p)
            d = d - 0x10000 if d & 0x8000 else d
            p += 2
            mn = {v: k for k, v in _M68K_FDBCC.items()}.get(cc, "FDB??")
            text = "%s D%d,$%04X" % (mn, op & 7, (pc + 4 + d) & 0xFFFF)
        elif (op & 0xFFC0) == 0xF040:
            cc = word(p) & 0x1F
            p += 2
            dst, p = ea((op >> 3) & 7, op & 7, p, 0)
            mn = {v: k for k, v in _M68K_FSCC.items()}.get(cc, "FS??")
            text = "%s %s" % (mn, dst)
        elif (op & 0xFFC0) in (0xF080, 0xF0C0):
            cc = op & 0x1F
            mn = {v: k for k, v in _M68K_FBCC.items()}.get(cc, "FB??")
            if op & 0x40:
                d = long(p)
                d = d - 0x100000000 if d & 0x80000000 else d
                p += 4
                text = "%s.L $%08X" % (mn, (pc + 2 + d) & 0xFFFFFFFF)
            else:
                d = word(p)
                d = d - 0x10000 if d & 0x8000 else d
                p += 2
                text = "%s $%04X" % (mn, (pc + 2 + d) & 0xFFFF)
        elif (op & 0xFFC0) == 0xF200:
            cmd = word(p)
            p = (p + 2) & 0xFFFF
            opclass = (cmd >> 13) & 7
            rx = (cmd >> 10) & 7
            ry = (cmd >> 7) & 7
            ext = cmd & 0x7F
            invfmt = {v: k for k, v in _M68K_FP_FMT.items()}
            suffix = invfmt.get(rx, "X")
            if opclass in (6, 7):
                store = opclass == 7
                mode_bits = (cmd >> 11) & 3
                dynamic = bool(mode_bits & 1)
                pre = not (mode_bits & 2)
                if dynamic:
                    listtext = "D%d" % ((cmd >> 4) & 7)
                else:
                    mask = cmd & 0xFF
                    parts = []
                    for n in range(8):
                        bit = (1 << n) if pre else (1 << (7 - n))
                        if mask & bit:
                            parts.append("FP%d" % n)
                    listtext = "/".join(parts) if parts else "#0"
                target, p = ea((op >> 3) & 7, op & 7, p, 2)
                if store:
                    text = "FMOVEM.X %s,%s" % (listtext, target)
                else:
                    text = "FMOVEM.X %s,%s" % (target, listtext)
            elif opclass in (4, 5):
                store = opclass == 5
                list_bits = (cmd >> 10) & 7
                names = [(4, "FPCR"), (2, "FPSR"), (1, "FPIAR")]
                parts = [nm for bit, nm in reversed(names)
                         if list_bits & bit]
                listtext = "/".join(parts) if parts else "#0"
                target, p = ea((op >> 3) & 7, op & 7, p, 2)
                opname = "FMOVE" if len(parts) == 1 else "FMOVEM"
                if store:
                    text = "%s.L %s,%s" % (opname, listtext, target)
                else:
                    text = "%s.L %s,%s" % (opname, target, listtext)
            elif (cmd & 0xFC00) == 0x5C00:
                text = "FMOVECR #$%02X,FP%d" % (ext, ry)
            elif opclass in (0, 2) and (cmd & 0x78) == 0x30:
                cosine = ry
                sine = ext & 7
                if opclass == 0:
                    src = "FP%d" % (op & 7)
                    suffix_txt = ""
                else:
                    fmt_name = suffix
                    if (op & 0x3F) == 0x3C:
                        isize = _M68K_FP_IMM.get(fmt_name, 4)
                        raw = 0
                        for i in range(isize):
                            raw = (raw << 8) | get(p + i)
                        p = (p + isize) & 0xFFFF
                        src = "#$%0*X" % (isize * 2, raw)
                    else:
                        size = 0 if fmt_name == "B" else (
                            1 if fmt_name == "W" else 2)
                        src, p = ea((op >> 3) & 7, op & 7, p, size)
                    suffix_txt = "." + fmt_name
                text = "FSINCOS%s %s,FP%d:FP%d" % (
                    suffix_txt, src, cosine, sine)
            else:
                fmn = "FMOVE" if opclass == 3 else _M68K_FP_NAME.get(ext)
                if fmn is None:
                    text = ".word $%04X" % op
                elif opclass == 0:
                    if ext in {_M68K_FP_OP[x] for x in _M68K_FP_UNARY}:
                        text = "%s FP%d" % (fmn, ry)
                    else:
                        text = "%s FP%d,FP%d" % (fmn, rx, ry)
                elif opclass == 2:
                    fmt_name = suffix
                    if (op & 0x3F) == 0x3C:
                        isize = _M68K_FP_IMM.get(fmt_name, 4)
                        raw = 0
                        for i in range(isize):
                            raw = (raw << 8) | get(p + i)
                        p = (p + isize) & 0xFFFF
                        if fmt_name == "B":
                            immtext = "#$%04X" % (raw & 0xFFFF)
                        elif fmt_name == "W":
                            immtext = "#$%04X" % (raw & 0xFFFF)
                        elif fmt_name == "L":
                            immtext = "#$%08X" % (raw & 0xFFFFFFFF)
                        elif fmt_name == "S":
                            immtext = "#$%08X" % (raw & 0xFFFFFFFF)
                        elif fmt_name in ("X", "P"):
                            immtext = "#$%024X" % raw
                        else:
                            immtext = "#$%016X" % raw
                        text = "%s.%s %s,FP%d" % (fmn, suffix, immtext, ry)
                    else:
                        size = 0 if fmt_name == "B" else (
                            1 if fmt_name == "W" else 2)
                        src, p = ea((op >> 3) & 7, op & 7, p, size)
                        text = "%s.%s %s,FP%d" % (fmn, suffix, src, ry)
                elif opclass == 3:
                    fmt_name = suffix
                    size = 0 if fmt_name == "B" else (
                        1 if fmt_name == "W" else 2)
                    dst, p = ea((op >> 3) & 7, op & 7, p, size)
                    extra = ""
                    if fmt_name == "P" and ext:
                        k = ext - 0x80 if ext & 0x40 else ext
                        extra = "{#%d}" % k
                    text = "FMOVE.%s FP%d,%s%s" % (
                        suffix, ry, dst, extra)
                else:
                    text = ".word $%04X" % op
        elif op == 0x4E71:
            text = "NOP"
        elif op == 0x4E75:
            text = "RTS"
        elif op == 0x4E77:
            text = "RTR"
        elif op == 0x4E73:
            text = "RTE"
        elif op == 0x4E70:
            text = "RESET"
        elif op == 0x4E76:
            text = "TRAPV"
        elif op == 0x4AFC:
            text = "ILLEGAL"
        elif (op & 0xF0FF) in (0x50FA, 0x50FB, 0x50FC):
            kind = op & 0xFF
            cc = (op >> 8) & 0xF
            name = {v: k for k, v in _TRAPCC.items()}[cc]
            if kind == 0xFA:
                text = "%s.W #$%04X" % (name, word(p))
                p += 2
            elif kind == 0xFB:
                text = "%s.L #$%08X" % (name, long(p))
                p += 4
            else:
                text = name
        elif (op & 0xFFC0) in (0x00C0, 0x02C0, 0x04C0):
            size = 2 if op & 0x0400 else (1 if op & 0x0200 else 0)
            src, p = ea((op >> 3) & 7, op & 7, p, size)
            ext_chk = word(p)
            p += 2
            regcode = (ext_chk >> 12) & 0xF
            rname = "D%d" % regcode if regcode < 8 else "A%d" % (regcode - 8)
            name = "CHK2" if ext_chk & 0x0800 else "CMP2"
            text = "%s.%s %s,%s" % (name, sizename[size], src, rname)
        elif (op & 0xFFC0) in (0x4C00, 0x4C40):
            is_div = bool(op & 0x0040)
            src, p = ea((op >> 3) & 7, op & 7, p, 2)
            ext_md = word(p)
            p += 2
            dl = (ext_md >> 12) & 7
            dh = ext_md & 7
            signed = bool(ext_md & 0x0800)
            wide = bool(ext_md & 0x0400)
            name = ("DIV" if is_div else "MUL") + ("S" if signed else "U") + ".L"
            if is_div and not wide and dh != dl:
                name = "DIVSL.L" if signed else "DIVUL.L"
                dest = "D%d:D%d" % (dh, dl)
            elif wide:
                dest = "D%d:D%d" % (dh, dl)
            else:
                dest = "D%d" % dl
            text = "%s %s,%s" % (name, src, dest)
        elif op in (0x4E7A, 0x4E7B):
            ext_mc = word(p)
            p += 2
            regcode = (ext_mc >> 12) & 0xF
            crcode = ext_mc & 0xFFF
            rname = "D%d" % regcode if regcode < 8 else "A%d" % (regcode - 8)
            crname = {v: k for k, v in _M68K_CR.items()}.get(crcode, "$%03X" % crcode)
            if op == 0x4E7A:
                text = "MOVEC %s,%s" % (crname, rname)
            else:
                text = "MOVEC %s,%s" % (rname, crname)
        elif op in (0x0CFC, 0x0EFC):
            size = 1 if op == 0x0CFC else 2
            ext1 = word(p)
            ext2 = word(p + 2)
            p += 4
            rn1, du1, dc1 = (ext1 >> 12) & 0xF, (ext1 >> 6) & 7, ext1 & 7
            rn2, du2, dc2 = (ext2 >> 12) & 0xF, (ext2 >> 6) & 7, ext2 & 7

            def rnname(code: int) -> str:
                return "D%d" % code if code < 8 else "A%d" % (code - 8)

            text = "CAS2.%s D%d:D%d,D%d:D%d,(%s):(%s)" % (
                sizename[size], dc1, dc2, du1, du2,
                rnname(rn1), rnname(rn2))
        elif (op & 0xFFC0) in (0x0AC0, 0x0CC0, 0x0EC0):
            size = 0 if (op & 0x0E00) == 0x0A00 else (
                1 if (op & 0x0E00) == 0x0C00 else 2)
            src, p = ea((op >> 3) & 7, op & 7, p, size)
            ext_cas = word(p)
            p += 2
            du = (ext_cas >> 6) & 7
            dc = ext_cas & 7
            text = "CAS.%s D%d,D%d,%s" % (sizename[size], dc, du, src)
        elif (op & 0xFE00) in (0x0E00, 0x1600):
            size = (op >> 6) & 3
            to_mem = bool(op & 0x1000)
            src, p = ea((op >> 3) & 7, op & 7, p, size)
            ext_ms = word(p)
            p += 2
            regcode = (ext_ms >> 12) & 0xF
            rname = "D%d" % regcode if regcode < 8 else "A%d" % (regcode - 8)
            if to_mem:
                text = "MOVES.%s %s,%s" % (sizename[size], rname, src)
            else:
                text = "MOVES.%s %s,%s" % (sizename[size], src, rname)
        elif (op & 0xFFC0) == 0x06C0:
            low = op & 0x003F
            if low <= 0x0F:
                reg = op & 7
                text = "RTM %s" % (("A%d" % reg) if low & 8 else ("D%d" % reg))
            else:
                src, p = ea((op >> 3) & 7, op & 7, p, 2)
                count = word(p)
                p += 2
                text = "CALLM #%d,%s" % (count & 0xFF, src)
        elif (op & 0xF130) in (0xD100, 0x9100):
            size = (op >> 6) & 3
            addx = (op & 0xF000) == 0xD000
            rx = (op >> 9) & 7
            ry = op & 7
            name = "ADDX" if addx else "SUBX"
            if op & 0x0008:
                text = "%s.%s -(A%d),-(A%d)" % (
                    name, sizename[size], ry, rx)
            else:
                text = "%s.%s D%d,D%d" % (name, sizename[size], ry, rx)
        elif (op & 0xFFF8) == 0x4808:
            disp = long(p)
            disp = disp - 0x100000000 if disp & 0x80000000 else disp
            p += 4
            text = "LINK.L A%d,#%d" % (op & 7, disp)
        elif (op & 0xF1F8) in (0x8140, 0x8148, 0x8180, 0x8188):
            dy = (op >> 9) & 7
            dx = op & 7
            adj = word(p)
            p += 2
            u = "UNPK" if (op & 0x0040) == 0 else "PACK"
            if op & 0x0008:
                text = "%s -(A%d),-(A%d),#$%04X" % (u, dx, dy, adj)
            else:
                text = "%s D%d,D%d,#$%04X" % (u, dx, dy, adj)
        elif (op & 0xFFF8) == 0x49C0:
            text = "EXTB.L D%d" % (op & 7)
        elif op == 0x4E72:
            text = "STOP #$%04X" % word(p)
            p += 2
        elif (op & 0xFFF0) == 0x4E40:
            text = "TRAP #%d" % (op & 0xF)
        elif (op & 0xFFF8) == 0x4E50:
            d = word(p)
            d = d - 0x10000 if d & 0x8000 else d
            text = "LINK A%d,#%d" % (op & 7, d)
            p += 2
        elif (op & 0xFFF8) == 0x4E58:
            text = "UNLK A%d" % (op & 7)
        elif (op & 0xFFF8) in (0x4E60, 0x4E68):
            text = ("MOVE A%d,USP" if (op & 0xFFF8) == 0x4E60
                    else "MOVE USP,A%d") % (op & 7)
        elif (op & 0xFFC0) in (0x40C0, 0x42C0, 0x44C0, 0x46C0):
            kind = op & 0xFFC0
            dst, p = ea((op >> 3) & 7, op & 7, p, 1)
            if kind == 0x40C0:
                text = "MOVE SR,%s" % dst
            elif kind == 0x42C0:
                text = "MOVE CCR,%s" % dst
            elif kind == 0x44C0:
                text = "MOVE %s,CCR" % dst
            else:
                text = "MOVE %s,SR" % dst
        elif op in (0x003C, 0x007C, 0x023C, 0x027C, 0x0A3C, 0x0A7C):
            value = word(p)
            p += 2
            mn = {0x00: "ORI", 0x02: "ANDI", 0x0A: "EORI"}[(op >> 8) & 0xFF]
            target = "SR" if op & 0x0040 else "CCR"
            text = "%s #$%04X,%s" % (mn, value, target)
        elif (op & 0xF138) == 0x0108:
            dn = (op >> 9) & 7
            an = op & 7
            disp = word(p)
            disp = disp - 0x10000 if disp & 0x8000 else disp
            p += 2
            opc = (op >> 6) & 7
            movesz = "L" if opc in (5, 7) else "W"
            if opc in (4, 5):
                text = "MOVEP.%s %d(A%d),D%d" % (movesz, disp, an, dn)
            else:
                text = "MOVEP.%s D%d,%d(A%d)" % (movesz, dn, disp, an)
        elif (op & 0xF1C0) in (0x4100, 0x4180):
            chk_long = (op & 0xF1C0) == 0x4100
            dn = (op >> 9) & 7
            src, p = ea((op >> 3) & 7, op & 7, p, 2 if chk_long else 1)
            text = "%s %s,D%d" % ("CHK.L" if chk_long else "CHK.W", src, dn)
        elif (op & 0xFFF8) == 0x4848:
            text = "BKPT #%d" % (op & 7)
        elif op == 0x4E74:
            disp = word(p)
            disp = disp - 0x10000 if disp & 0x8000 else disp
            p += 2
            text = "RTD #%d" % disp
        elif (op & 0xFFC0) in _BF68.values():
            kind = op & 0xFFC0
            src, p = ea((op >> 3) & 7, op & 7, p, 2)
            ext = word(p)
            p += 2
            off = (ext >> 6) & 0x3F
            wid = ext & 0x3F
            dn = (ext >> 12) & 7

            def bfarg(code: int, is_width: bool) -> str:
                if code & 0x20:
                    return "D%d" % (code & 7)
                value = code & 0x1F
                if is_width and value == 0:
                    return "32"
                return "%d" % value

            pair = "{%s:%s}" % (bfarg(off, False), bfarg(wid, True))
            name = {v: k for k, v in _BF68.items()}[kind]
            if kind in (0xE9C0, 0xEBC0, 0xEDC0):
                text = "%s %s%s,D%d" % (name, src, pair, dn)
            elif kind == 0xEFC0:
                text = "BFINS D%d,%s%s" % (dn, src, pair)
            else:
                text = "%s %s%s" % (name, src, pair)
        elif (op & 0xFFF0) == 0x7000:
            dn = (op >> 9) & 7
            v = op & 0xFF
            if v & 0x80:
                v -= 256
            text = "MOVEQ #%d,D%d" % (v, dn)
        elif (op & 0xF000) in (0x1000, 0x2000, 0x3000):
            size = {1: 0, 2: 2, 3: 1}[(op >> 12) & 3]
            smode, sreg = (op >> 3) & 7, op & 7
            dmode, dreg = (op >> 6) & 7, (op >> 9) & 7
            src, p = ea(smode, sreg, p, size)
            dst, p = ea(dmode, dreg, p, size)
            text = "%s.%s %s,%s" % ("MOVEA" if dmode == 1 else "MOVE",
                                    sizename[size], src, dst)
        elif (op & 0xFF00) in (0x0000, 0x0200, 0x0400, 0x0600,
                               0x0A00, 0x0C00):
            opn = op & 0xFF00
            size = (op >> 6) & 3
            mn = {0x0000: "ORI", 0x0200: "ANDI", 0x0400: "SUBI",
                  0x0600: "ADDI", 0x0A00: "EORI", 0x0C00: "CMPI"}[opn]
            if size == 2:
                imm = "#$%08X" % long(p)
                p += 4
            elif size == 1:
                imm = "#$%04X" % word(p)
                p += 2
            else:
                imm = "#$%02X" % (word(p) & 0xFF)
                p += 2
            dst, p = ea((op >> 3) & 7, op & 7, p, size)
            text = "%s.%s %s,%s" % (mn, sizename[size], imm, dst)
        elif (op & 0xF1C0) in (0xD0C0, 0xD1C0, 0x90C0, 0x91C0,
                               0xB0C0, 0xB1C0):
            opn = op & 0xF1C0
            mn = {0xD0C0: "ADDA", 0xD1C0: "ADDA", 0x90C0: "SUBA",
                  0x91C0: "SUBA", 0xB0C0: "CMPA", 0xB1C0: "CMPA"}[opn]
            sz = 2 if op & 0x100 else 1
            an = (op >> 9) & 7
            src, p = ea((op >> 3) & 7, op & 7, p, sz)
            text = "%s.%s %s,A%d" % (mn, sizename[sz], src, an)
        elif (op & 0xFF00) in (0x4000, 0x4400, 0x4600):
            mn = {0x4000: "NEGX", 0x4400: "NEG", 0x4600: "NOT"}[op & 0xFF00]
            size = (op >> 6) & 3
            dst, p = ea((op >> 3) & 7, op & 7, p, size)
            text = "%s.%s %s" % (mn, sizename[size], dst)
        elif (op & 0xF1F8) in (0xC140, 0xC148, 0xC188):
            opn = op & 0xF1F8
            rx = (op >> 9) & 7
            ry = op & 7
            if opn == 0xC140:
                text = "EXG D%d,D%d" % (rx, ry)
            elif opn == 0xC148:
                text = "EXG A%d,A%d" % (rx, ry)
            else:
                text = "EXG D%d,A%d" % (rx, ry)
        elif (op & 0xF1C0) in (0x80C0, 0x81C0, 0xC0C0, 0xC1C0):
            opn = op & 0xF1C0
            mn = {0x80C0: "DIVU", 0x81C0: "DIVS",
                  0xC0C0: "MULU", 0xC1C0: "MULS"}[opn]
            dn = (op >> 9) & 7
            src, p = ea((op >> 3) & 7, op & 7, p, 1)
            text = "%s %s,D%d" % (mn, src, dn)
        elif (op & 0xF1F0) in (0xC100, 0x8100) and not (op & 0x08):
            mn = "ABCD" if (op & 0xF000) == 0xC000 else "SBCD"
            text = "%s D%d,D%d" % (mn, op & 7, (op >> 9) & 7)
        elif (op & 0xF1F8) in (0xC108, 0x8108):
            mn = "ABCD" if (op & 0xF000) == 0xC000 else "SBCD"
            text = "%s -(A%d),-(A%d)" % (mn, op & 7, (op >> 9) & 7)
        elif (op & 0xFFC0) == 0x4800:
            dst, p = ea((op >> 3) & 7, op & 7, p, 0)
            text = "NBCD %s" % dst
        elif (op & 0xF138) == 0xB108:
            size = (op >> 6) & 3
            ax = (op >> 9) & 7
            ay = op & 7
            text = "CMPM.%s (A%d)+,(A%d)+" % (sizename[size], ay, ax)
        elif (op & 0xF000) in (0x8000, 0x9000, 0xB000, 0xC000, 0xD000):
            size = (op >> 6) & 3
            if size == 3:
                text = ".word $%04X" % op
            else:
                ea_mode, ea_reg = (op >> 3) & 7, op & 7
                dn = (op >> 9) & 7
                if (op & 0xF100) == 0xB100:
                    dst, p = ea(ea_mode, ea_reg, p, size)
                    text = "EOR.%s D%d,%s" % (sizename[size], dn, dst)
                elif (op & 0xF000) == 0xB000:
                    src, p = ea(ea_mode, ea_reg, p, size)
                    text = "CMP.%s %s,D%d" % (sizename[size], src, dn)
                elif op & 0x0100:
                    dst, p = ea(ea_mode, ea_reg, p, size)
                    text = "%s.%s D%d,%s" % (
                        {0x8000: "OR", 0x9000: "SUB", 0xC000: "AND",
                         0xD000: "ADD"}[op & 0xF000], sizename[size], dn, dst)
                else:
                    src, p = ea(ea_mode, ea_reg, p, size)
                    text = "%s.%s %s,D%d" % (
                        {0x8000: "OR", 0x9000: "SUB", 0xC000: "AND",
                         0xD000: "ADD"}[op & 0xF000], sizename[size], src, dn)
        elif op in (0x4AC8, 0x4ACC):
            text = "HALT" if op == 0x4AC8 else "PULSE"
        elif (op & 0xFFC0) == 0x4AC0:
            dst, p = ea((op >> 3) & 7, op & 7, p, 0)
            text = "TAS %s" % dst
        elif (op & 0xFF00) in (0x4200, 0x5200, 0x5300, 0x4A00):
            mn = {0x4200: "CLR", 0x5200: "INC",
                  0x5300: "DEC", 0x4A00: "TST"}[op & 0xFF00]
            size = (op >> 6) & 3
            dst, p = ea((op >> 3) & 7, op & 7, p, size)
            text = "%s.%s %s" % (mn, sizename[size], dst)
        elif (op & 0xFFC0) == 0x4840:
            mode = (op >> 3) & 7
            if mode == 0:
                text = "SWAP D%d" % (op & 7)
            else:
                dst, p = ea(mode, op & 7, p, 2)
                text = "PEA %s" % dst
        elif (op & 0xFFF8) in (0x4880, 0x48C0):
            text = ("EXT.W" if (op & 0xFFF8) == 0x4880 else "EXT.L") + \
                " D%d" % (op & 7)
        elif (op & 0xF1F8) in (0xC140, 0xC148, 0xC188):
            opn = op & 0xF1F8
            rx = (op >> 9) & 7
            ry = op & 7
            if opn == 0xC140:
                text = "EXG D%d,D%d" % (rx, ry)
            elif opn == 0xC148:
                text = "EXG A%d,A%d" % (rx, ry)
            else:
                text = "EXG D%d,A%d" % (rx, ry)
        elif (op & 0xF1C0) in (0x80C0, 0x81C0, 0xC0C0, 0xC1C0):
            opn = op & 0xF1C0
            mn = {0x80C0: "DIVU", 0x81C0: "DIVS",
                  0xC0C0: "MULU", 0xC1C0: "MULS"}[opn]
            dn = (op >> 9) & 7
            src, p = ea((op >> 3) & 7, op & 7, p, 1)
            text = "%s %s,D%d" % (mn, src, dn)
        elif (op & 0xFFF8) in (0x4E50, 0x4E58):
            pass
        elif (op & 0xF000) == 0xE000:
            if (op & 0x00C0) == 0x00C0:
                index = (op >> 8) & 7
                mn = ["ASR", "ASL", "LSR", "LSL", "ROXR", "ROXL",
                      "ROR", "ROL"][index]
                dst, p = ea((op >> 3) & 7, op & 7, p, 1)
                text = "%s.W %s" % (mn, dst)
            else:
                size = (op >> 6) & 3
                if size == 3:
                    text = ".word $%04X" % op
                else:
                    count = (op >> 9) & 7
                    ir = (op >> 5) & 1
                    direction = (op >> 8) & 1
                    typ = (op >> 3) & 3
                    mn = {0: "AS", 1: "LS", 2: "ROX", 3: "RO"}[typ] + \
                        ("L" if direction else "R")
                    if ir:
                        src = "D%d" % count
                    else:
                        src = "#%d" % (count if count else 8)
                    text = "%s.%s %s,D%d" % (mn, sizename[size], src,
                                              op & 7)
        elif (op & 0xF1C0) in (0x0100, 0x0140, 0x0180, 0x01C0):
            mn = {0x0100: "BTST", 0x0140: "BCHG",
                  0x0180: "BCLR", 0x01C0: "BSET"}[op & 0xF1C0]
            dst, p = ea((op >> 3) & 7, op & 7, p, 0)
            text = "%s D%d,%s" % (mn, (op >> 9) & 7, dst)
        elif (op & 0xFFC0) in (0x0800, 0x0840, 0x0880, 0x08C0):
            mn = {0x0800: "BTST", 0x0840: "BCHG",
                  0x0880: "BCLR", 0x08C0: "BSET"}[op & 0xFFC0]
            bit = word(p)
            p += 2
            dst, p = ea((op >> 3) & 7, op & 7, p, 0)
            text = "%s #%d,%s" % (mn, bit, dst)
        elif (op & 0xF0C0) == 0x50C0 and (op & 0xF0F8) != 0x50C8:
            cc = (op >> 8) & 0xF
            dst, p = ea((op >> 3) & 7, op & 7, p, 0)
            text = "S%s %s" % (ccnames[cc], dst)
        elif op in (0x4AC8, 0x4ACC):
            text = "HALT" if op == 0x4AC8 else "PULSE"
        elif (op & 0xFFC0) == 0x4AC0:
            dst, p = ea((op >> 3) & 7, op & 7, p, 0)
            text = "TAS %s" % dst
        elif (op & 0xF1F0) in (0xC100, 0x8100) and not (op & 0x08):
            mn = "ABCD" if (op & 0xF000) == 0xC000 else "SBCD"
            text = "%s D%d,D%d" % (mn, op & 7, (op >> 9) & 7)
        elif (op & 0xF1F8) in (0xC108, 0x8108):
            mn = "ABCD" if (op & 0xF000) == 0xC000 else "SBCD"
            text = "%s -(A%d),-(A%d)" % (mn, op & 7, (op >> 9) & 7)
        elif (op & 0xFFC0) == 0x4800:
            dst, p = ea((op >> 3) & 7, op & 7, p, 0)
            text = "NBCD %s" % dst
        elif (op & 0xF138) == 0xB108:
            size = (op >> 6) & 3
            ax = (op >> 9) & 7
            ay = op & 7
            text = "CMPM.%s (A%d)+,(A%d)+" % (sizename[size], ay, ax)
        elif (op & 0xFB80) == 0x4880:
            direction = bool(op & 0x0400)
            size = 2 if op & 0x40 else 1
            mask = word(p)
            p += 2
            reverse = ((op >> 3) & 7) == 4 and not direction
            regs = masktext(mask, reverse)
            if direction:
                src, p = ea((op >> 3) & 7, op & 7, p, size)
                text = "MOVEM.%s %s,%s" % (sizename[size], src, regs)
            else:
                text = "MOVEM.%s %s,%s" % (sizename[size], regs, "?")
                dst, p = ea((op >> 3) & 7, op & 7, p, size)
                text = "MOVEM.%s %s,%s" % (sizename[size], regs, dst)
        elif (op & 0xFFC0) == 0x41C0:
            an = (op >> 9) & 7
            src, p = ea((op >> 3) & 7, op & 7, p, 2)
            text = "LEA %s,A%d" % (src, an)
        elif (op & 0xFFC0) in (0x4EC0, 0x4E80):
            src, p = ea((op >> 3) & 7, op & 7, p, 2)
            text = ("JMP " if (op & 0xFFC0) == 0x4EC0 else "JSR ") + src
        elif (op & 0xF000) == 0x6000:
            cc = (op >> 8) & 0xF
            mn = bnames.get(cc, "B??")
            disp = op & 0xFF
            if disp == 0:
                d = word(p)
                d = d - 0x10000 if d & 0x8000 else d
                text = "%s.W $%04X" % (mn, (pc + 2 + d) & 0xFFFF)
                p += 2
            elif disp == 0xFF:
                d = long(p)
                if d & 0x80000000:
                    d -= 0x100000000
                text = "%s.L $%08X" % (mn, (pc + 2 + d) & 0xFFFFFFFF)
                p += 4
            else:
                d = disp - 0x100 if disp & 0x80 else disp
                text = "%s $%04X" % (mn, (pc + 2 + d) & 0xFFFF)
        elif (op & 0xF0F8) == 0x50C8:
            cc = (op >> 8) & 0xF
            mn = {v: k for k, v in _DB68.items()}.get(cc, "DB??")
            dn = op & 7
            d = word(p)
            d = d - 0x10000 if d & 0x8000 else d
            p += 2
            text = "%s D%d,$%04X" % (mn, dn, (pc + 2 + d) & 0xFFFF)
        elif (op & 0xF000) == 0x5000:
            size = (op >> 6) & 3
            if size == 3:
                text = ".word $%04X" % op
            else:
                data = (op >> 9) & 7
                if data == 0:
                    data = 8
                direction = (op >> 8) & 1
                dst, p = ea((op >> 3) & 7, op & 7, p, size)
                if direction:
                    text = "SUBQ.%s #%d,%s" % (sizename[size], data, dst)
                else:
                    text = "ADDQ.%s #%d,%s" % (sizename[size], data, dst)
        if text is None:
            text = ".word $%04X" % op
        out.append((pc, bytes(mem[(pc + k) & 0xFFFF] for k in range(p - pc)),
                    text))
        pc = p & 0xFFFF
    return out


def _driscv(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF
    for _ in range(count):
        w = _read(mem, pc, 4)
        raw = w.to_bytes(4, "little")
        op = w & 0x7F
        rd = (w >> 7) & 0x1F
        rs1 = (w >> 15) & 0x1F
        rs2 = (w >> 20) & 0x1F
        f3 = (w >> 12) & 7
        f7 = w >> 25
        if op == 0x0F:
            text = "FENCE"
        elif op == 0x37:
            text = "LUI %s,#$%X" % (_RV_INV[rd], w >> 12)
        elif op == 0x17:
            text = "AUIPC %s,#$%X" % (_RV_INV[rd], w >> 12)
        elif op == 0x6F:
            imm = (((w >> 31) & 1) << 20) | (((w >> 12) & 0xFF) << 12) | \
                (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3FF) << 1)
            if imm & 0x100000:
                imm -= 0x200000
            target = (pc + imm) & 0xFFFF
            text = ("J " if rd == 0 else "JAL %s," % _RV_INV[rd]) + \
                "0x%04X" % target
        elif op == 0x67:
            imm = (w >> 20)
            if imm & 0x800:
                imm -= 0x1000
            if rd == 0 and rs1 == 1 and imm == 0:
                text = "RET"
            else:
                text = "JALR %s,%s,%d" % (_RV_INV[rd], _RV_INV[rs1], imm)
        elif op == 0x63:
            imm = (((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | \
                (((w >> 25) & 0x3F) << 5) | (((w >> 8) & 0xF) << 1)
            if imm & 0x1000:
                imm -= 0x2000
            mn = ["BEQ", "BNE", "?", "?", "BLT", "BGE", "BLTU", "BGEU"][f3]
            text = "%s %s,%s,0x%04X" % (mn, _RV_INV[rs1], _RV_INV[rs2],
                                        (pc + imm) & 0xFFFF)
        elif op == 0x03:
            imm = (w >> 20)
            if imm & 0x800:
                imm -= 0x1000
            mn = ["LB", "LH", "LW", "?", "LBU", "LHU", "?", "?"][f3]
            text = "%s %s,%d(%s)" % (mn, _RV_INV[rd], imm, _RV_INV[rs1])
        elif op == 0x23:
            imm = ((w >> 25) << 5) | ((w >> 7) & 0x1F)
            if imm & 0x800:
                imm -= 0x1000
            mn = ["SB", "SH", "SW", "?", "?", "?", "?", "?"][f3]
            text = "%s %s,%d(%s)" % (mn, _RV_INV[rs2], imm, _RV_INV[rs1])
        elif op == 0x13:
            imm = (w >> 20)
            if imm & 0x800:
                imm -= 0x1000
            mn = ["ADDI", "SLLI", "SLTI", "SLTIU", "XORI", "SRLI",
                  "ORI", "ANDI"][f3]
            if f3 in (1, 5):
                imm = (w >> 20) & 0x1F
                if f3 == 5 and (w >> 25):
                    mn = "SRAI"
            text = "%s %s,%s,%d" % (mn, _RV_INV[rd], _RV_INV[rs1], imm)
        elif op == 0x33:
            mn = ["ADD", "SLL", "SLT", "SLTU", "XOR", "SRL", "OR", "AND"][f3]
            if f3 == 0 and f7 == 0x20:
                mn = "SUB"
            if f3 == 5 and f7 == 0x20:
                mn = "SRA"
            if f7 == 1:
                mn = ["MUL", "MULH", "MULHSU", "MULHU",
                      "DIV", "DIVU", "REM", "REMU"][f3]
            text = "%s %s,%s,%s" % (mn, _RV_INV[rd], _RV_INV[rs1],
                                    _RV_INV[rs2])
        elif op == 0x73 and f3 in (1, 2, 3, 5, 6, 7):
            csr = (w >> 20) & 0xFFF
            mn = {1: "CSRRW", 2: "CSRRS", 3: "CSRRC",
                  5: "CSRRWI", 6: "CSRRSI", 7: "CSRRCI"}[f3]
            if f3 >= 5:
                src = (w >> 15) & 0x1F
                second = "%d" % src
            else:
                second = _RV_INV[(w >> 15) & 0x1F]
            text = "%s %s,0x%X,%s" % (mn, _RV_INV[rd], csr, second)
        elif op == 0x73:
            text = "ECALL" if w == 0x73 else "EBREAK"
        else:
            text = ".word $%08X" % w
        out.append((pc, raw, text))
        pc = (pc + 4) & 0xFFFF
    return out


def _dmips(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF
    for _ in range(count):
        w = _read(mem, pc, 4)
        raw = w.to_bytes(4, "little")
        op = w >> 26
        rs = (w >> 21) & 0x1F
        rt = (w >> 16) & 0x1F
        rd = (w >> 11) & 0x1F
        sh = (w >> 6) & 0x1F
        imm = w & 0xFFFF
        if imm & 0x8000:
            imm_s = imm - 0x10000
        else:
            imm_s = imm
        if op == 0:
            fn = w & 0x3F
            if fn in (0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27,
                      0x2A, 0x2B):
                mn = {0x20: "ADD", 0x21: "ADDU", 0x22: "SUB", 0x23: "SUBU",
                      0x24: "AND", 0x25: "OR", 0x26: "XOR", 0x27: "NOR",
                      0x2A: "SLT", 0x2B: "SLTU"}[fn]
                text = "%s %s,%s,%s" % (mn, _MIPS_INV[rd], _MIPS_INV[rs],
                                        _MIPS_INV[rt])
            elif fn in (0, 2, 3):
                mn = {0: "SLL", 2: "SRL", 3: "SRA"}[fn]
                text = "%s %s,%s,%d" % (mn, _MIPS_INV[rd], _MIPS_INV[rt], sh)
            elif fn in (4, 6, 7):
                mn = {4: "SLLV", 6: "SRLV", 7: "SRAV"}[fn]
                text = "%s %s,%s,%s" % (mn, _MIPS_INV[rd], _MIPS_INV[rt],
                                        _MIPS_INV[rs])
            elif fn in (0x18, 0x19, 0x1A, 0x1B):
                mn = {0x18: "MULT", 0x19: "MULTU", 0x1A: "DIV",
                      0x1B: "DIVU"}[fn]
                text = "%s %s,%s" % (mn, _MIPS_INV[rs], _MIPS_INV[rt])
            elif fn in (0x10, 0x12):
                text = "%s %s" % ("MFHI" if fn == 0x10 else "MFLO",
                                  _MIPS_INV[rd])
            elif fn in (0x11, 0x13):
                text = "%s %s" % ("MTHI" if fn == 0x11 else "MTLO",
                                  _MIPS_INV[rs])
            elif fn in (0x0A, 0x0B):
                text = "%s %s,%s,%s" % (
                    "MOVZ" if fn == 0x0A else "MOVN", _MIPS_INV[rd],
                    _MIPS_INV[rs], _MIPS_INV[rt])
            elif fn == 8:
                text = "RET" if rs == 31 else "JR " + _MIPS_INV[rs]
            elif fn == 9:
                text = "JALR %s,%s" % (_MIPS_INV[rd], _MIPS_INV[rs])
            elif fn == 0x0C:
                text = "SYSCALL"
            elif fn == 0x0D:
                text = "BREAK"
            elif fn == 0x0F:
                text = "SYNC"
            else:
                text = ".word $%08X" % w
        elif op in (2, 3):
            target = ((w & 0x3FFFFFF) << 2) & 0xFFFF
            text = ("J" if op == 2 else "JAL") + " 0x%04X" % target
        elif op in (4, 5):
            target = (pc + 4 + (imm_s << 2)) & 0xFFFF
            text = ("BEQ" if op == 4 else "BNE") + " %s,%s,0x%04X" % (
                _MIPS_INV[rs], _MIPS_INV[rt], target)
        elif op in (6, 7):
            target = (pc + 4 + (imm_s << 2)) & 0xFFFF
            text = "%s %s,0x%04X" % (
                "BLEZ" if op == 6 else "BGTZ", _MIPS_INV[rs], target)
        elif op in (8, 9, 0xA, 0xB, 0xC, 0xD, 0xE):
            mn = {8: "ADDI", 9: "ADDIU", 0xA: "SLTI", 0xB: "SLTIU",
                  0xC: "ANDI", 0xD: "ORI", 0xE: "XORI"}[op]
            text = "%s %s,%s,%d" % (mn, _MIPS_INV[rt], _MIPS_INV[rs], imm_s)
        elif op in (0x20, 0x21, 0x23, 0x24, 0x25, 0x28, 0x29, 0x2B):
            mn = {0x20: "LB", 0x21: "LH", 0x23: "LW", 0x24: "LBU",
                  0x25: "LHU", 0x28: "SB", 0x29: "SH", 0x2B: "SW"}[op]
            text = "%s %s,%d(%s)" % (mn, _MIPS_INV[rt], imm_s,
                                     _MIPS_INV[rs])
        elif op == 0x0F:
            text = "LUI %s,#$%X" % (_MIPS_INV[rt], imm)
        else:
            text = ".word $%08X" % w
        out.append((pc, raw, text))
        pc = (pc + 4) & 0xFFFF
    return out


def _dis8086(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    r16 = ["AX", "CX", "DX", "BX", "SP", "BP", "SI", "DI"]
    r8 = ["AL", "CL", "DL", "BL", "AH", "CH", "DH", "BH"]
    alu_ext = {0: "ADD", 1: "OR", 2: "ADC", 3: "SBB",
               4: "AND", 5: "SUB", 6: "XOR", 7: "CMP"}
    inh = {0xCF: "IRET", 0xCE: "INTO", 0x9C: "PUSHF", 0x9D: "POPF",
           0x9F: "LAHF", 0x9E: "SAHF", 0x98: "CBW", 0x99: "CWD",
           0xD7: "XLAT", 0x9B: "WAIT", 0x27: "DAA", 0x2F: "DAS",
           0x37: "AAA", 0x3F: "AAS"}
    strs = {0xA4: "MOVSB", 0xA5: "MOVSW", 0xA6: "CMPSB", 0xA7: "CMPSW",
            0xAA: "STOSB", 0xAB: "STOSW", 0xAC: "LODSB", 0xAD: "LODSW",
            0xAE: "SCASB", 0xAF: "SCASW"}
    loops = {0xE0: "LOOPNE", 0xE1: "LOOPE", 0xE2: "LOOP", 0xE3: "JCXZ"}
    base_names = [("BX", "SI"), ("BX", "DI"), ("BP", "SI"), ("BP", "DI"),
                  ("SI",), ("DI",), (), ("BX",)]
    seg_names = {0x26: "ES", 0x2E: "CS", 0x36: "SS", 0x3E: "DS"}
    out = []
    pc = start & 0xFFFF
    for _ in range(count):
        begin = pc
        raw: list[int] = []
        seg_prefix = ""
        rep_prefix = ""
        while True:
            b = mem[pc]
            if b in seg_names:
                seg_prefix = seg_names[b]
                raw.append(b)
                pc = (pc + 1) & 0xFFFF
            elif b in (0xF2, 0xF3):
                rep_prefix = "REPNE" if b == 0xF2 else "REP"
                raw.append(b)
                pc = (pc + 1) & 0xFFFF
            elif b == 0xF0:
                raw.append(b)
                pc = (pc + 1) & 0xFFFF
            else:
                break
        op = mem[pc]
        raw.append(op)
        p = (pc + 1) & 0xFFFF

        def ea(mod: int, rm: int, at: int, is8: bool,
               size_prefix: bool = False) -> tuple[str, int]:
            if mod == 3:
                return (r8 if is8 else r16)[rm], at
            if mod == 0 and rm == 6:
                addr = mem[at] | (mem[at + 1] << 8)
                raw.extend((mem[at], mem[at + 1]))
                at = (at + 2) & 0xFFFF
                text = "[$%04X]" % addr
            else:
                names = ("BP",) if rm == 6 else base_names[rm]
                disp = 0
                if mod == 1:
                    disp = mem[at]
                    raw.append(mem[at])
                    at = (at + 1) & 0xFFFF
                    if disp & 0x80:
                        disp -= 0x100
                elif mod == 2:
                    disp = mem[at] | (mem[at + 1] << 8)
                    raw.extend((mem[at], mem[at + 1]))
                    at = (at + 2) & 0xFFFF
                    if disp & 0x8000:
                        disp -= 0x10000
                inner = "+".join(names)
                if disp > 0:
                    inner += "+$%X" % disp
                elif disp < 0:
                    inner += "-$%X" % (-disp)
                text = "[%s]" % inner
            if seg_prefix:
                text = seg_prefix + ":" + text
            if size_prefix and is8 and mod != 3:
                text = "BYTE PTR " + text
            return text, at

        def immv(at: int, width: int) -> tuple[int, int]:
            value = int.from_bytes(
                bytes(mem[(at + i) & 0xFFFF] for i in range(width)),
                "little")
            return value, (at + width) & 0xFFFF

        text = None
        w = op & 1
        if op < 0x40 and op not in (0x26, 0x2E, 0x36, 0x3E):
            form = (op >> 1) & 3
            aluop = (op >> 3) & 7
            regs = r16 if w else r8
            if form == 2:
                value, p = immv(p, 2 if w else 1)
                text = "%s %s,#$%0*X" % (
                    alu_ext[aluop], "AX" if w else "AL",
                    4 if w else 2, value)
            elif form == 3:
                if op < 0x20:
                    sr = seg_names[0x26 + ((op >> 3) & 3) * 8]
                    text = ("PUSH " if op & 1 == 0 else "POP ") + sr
                elif op in inh:
                    text = inh[op]
                else:
                    text = ".byte $%02X" % op
            else:
                modrm = mem[p]
                p = (p + 1) & 0xFFFF
                raw.append(modrm)
                reg = (modrm >> 3) & 7
                mod = (modrm >> 6) & 3
                t, p = ea(mod, modrm & 7, p, not w)
                if form == 0:
                    text = "%s %s,%s" % (alu_ext[aluop], t, regs[reg])
                else:
                    text = "%s %s,%s" % (alu_ext[aluop], regs[reg], t)
        elif 0x40 <= op <= 0x4F:
            text = ("INC " if op < 0x48 else "DEC ") + r16[op & 7]
        elif 0x50 <= op <= 0x5F:
            text = ("PUSH " if op < 0x58 else "POP ") + r16[op & 7]
        elif 0x70 <= op <= 0x7F:
            off = mem[p]
            raw.append(off)
            p = (p + 1) & 0xFFFF
            if off & 0x80:
                off -= 256
            text = "%s $%04X" % (_X86_CC[op & 0xF], (p + off) & 0xFFFF)
        elif 0x80 <= op <= 0x83:
            modrm = mem[p]
            p = (p + 1) & 0xFFFF
            raw.append(modrm)
            reg = (modrm >> 3) & 7
            mod = (modrm >> 6) & 3
            is8 = op in (0x80, 0x82)
            t, p = ea(mod, modrm & 7, p, is8, size_prefix=True)
            width = 1 if is8 or op == 0x83 else 2
            value, p = immv(p, width)
            raw += list(value.to_bytes(width, "little"))
            if op == 0x83 and value & 0x80:
                value -= 0x100
            text = "%s %s,#$%X" % (alu_ext[reg], t, value & 0xFFFF)
        elif op in (0x84, 0x85):
            modrm = mem[p]
            p = (p + 1) & 0xFFFF
            raw.append(modrm)
            reg = (modrm >> 3) & 7
            mod = (modrm >> 6) & 3
            t, p = ea(mod, modrm & 7, p, not w)
            regs = r16 if w else r8
            text = "TEST %s,%s" % (t, regs[reg])
        elif op in (0x86, 0x87):
            modrm = mem[p]
            p = (p + 1) & 0xFFFF
            raw.append(modrm)
            reg = (modrm >> 3) & 7
            mod = (modrm >> 6) & 3
            t, p = ea(mod, modrm & 7, p, not w)
            regs = r16 if w else r8
            text = "XCHG %s,%s" % (t, regs[reg])
        elif op in (0x88, 0x89, 0x8A, 0x8B):
            modrm = mem[p]
            p = (p + 1) & 0xFFFF
            raw.append(modrm)
            reg = (modrm >> 3) & 7
            mod = (modrm >> 6) & 3
            t, p = ea(mod, modrm & 7, p, not w)
            regs = r16 if w else r8
            if op in (0x88, 0x89):
                text = "MOV %s,%s" % (t, regs[reg])
            else:
                text = "MOV %s,%s" % (regs[reg], t)
        elif op in (0x8C, 0x8E):
            modrm = mem[p]
            p = (p + 1) & 0xFFFF
            raw.append(modrm)
            reg = (modrm >> 3) & 7
            mod = (modrm >> 6) & 3
            t, p = ea(mod, modrm & 7, p, False)
            sr = seg_names[0x26 + (reg & 3) * 8]
            text = "MOV %s,%s" % ((t, sr) if op == 0x8C else (sr, t))
        elif op == 0x8D:
            modrm = mem[p]
            p = (p + 1) & 0xFFFF
            raw.append(modrm)
            reg = (modrm >> 3) & 7
            mod = (modrm >> 6) & 3
            t, p = ea(mod, modrm & 7, p, False)
            text = "LEA %s,%s" % (r16[reg], t)
        elif op == 0x8F:
            modrm = mem[p]
            p = (p + 1) & 0xFFFF
            raw.append(modrm)
            mod = (modrm >> 6) & 3
            t, p = ea(mod, modrm & 7, p, False)
            text = "POP %s" % t
        elif 0x90 <= op <= 0x97:
            if op == 0x90:
                text = "NOP"
            else:
                text = "XCHG AX,%s" % r16[op & 7]
        elif 0x98 <= op <= 0x9F and op in inh:
            text = inh[op]
        elif 0xA0 <= op <= 0xA3:
            addr, p = immv(p, 2)
            raw += list(addr.to_bytes(2, "little"))
            if op in (0xA0, 0xA1):
                text = "MOV %s,[$%04X]" % ("AL" if op == 0xA0 else "AX",
                                           addr)
            else:
                text = "MOV [$%04X],%s" % (addr,
                                           "AL" if op == 0xA2 else "AX")
        elif op in (0xA4, 0xA5, 0xA6, 0xA7, 0xAA, 0xAB,
                    0xAC, 0xAD, 0xAE, 0xAF):
            text = strs[op]
        elif op in (0xA8, 0xA9):
            value, p = immv(p, 2 if op == 0xA9 else 1)
            raw += list(value.to_bytes(2 if op == 0xA9 else 1, "little"))
            text = "TEST %s,#$%0*X" % (
                "AX" if op == 0xA9 else "AL", 4 if op == 0xA9 else 2,
                value)
        elif 0xB0 <= op <= 0xBF:
            if op <= 0xB7:
                value, p = immv(p, 1)
                raw.append(value)
                text = "MOV %s,#$%02X" % (r8[op & 7], value)
            else:
                value, p = immv(p, 2)
                raw += list(value.to_bytes(2, "little"))
                text = "MOV %s,#$%04X" % (r16[op & 7], value)
        elif op in (0xC0, 0xC1, 0xD0, 0xD1, 0xD2, 0xD3):
            modrm = mem[p]
            p = (p + 1) & 0xFFFF
            raw.append(modrm)
            ext = (modrm >> 3) & 7
            name = {0: "ROL", 1: "ROR", 2: "RCL", 3: "RCR",
                    4: "SHL", 5: "SHR", 7: "SAR"}.get(ext, "???")
            mod = (modrm >> 6) & 3
            t, p = ea(mod, modrm & 7, p, op in (0xC0, 0xD0, 0xD2),
                      size_prefix=True)
            if op in (0xD0, 0xD1):
                count_text = "1"
            elif op in (0xD2, 0xD3):
                count_text = "CL"
            else:
                value, p = immv(p, 1)
                raw.append(value)
                count_text = "#$%02X" % value
            text = "%s %s,%s" % (name, t, count_text)
        elif op == 0xC2:
            value, p = immv(p, 2)
            raw += list(value.to_bytes(2, "little"))
            text = "RET #$%04X" % value
        elif op == 0xC3:
            text = "RET"
        elif op in (0xC4, 0xC5):
            modrm = mem[p]
            p = (p + 1) & 0xFFFF
            raw.append(modrm)
            reg = (modrm >> 3) & 7
            mod = (modrm >> 6) & 3
            t, p = ea(mod, modrm & 7, p, False)
            text = "%s %s,%s" % ("LES" if op == 0xC4 else "LDS",
                                 r16[reg], t)
        elif op in (0xC6, 0xC7):
            modrm = mem[p]
            p = (p + 1) & 0xFFFF
            raw.append(modrm)
            mod = (modrm >> 6) & 3
            is8 = op == 0xC6
            t, p = ea(mod, modrm & 7, p, is8, size_prefix=True)
            value, p = immv(p, 1 if is8 else 2)
            raw += list(value.to_bytes(1 if is8 else 2, "little"))
            text = "MOV %s,#$%0*X" % (t, 2 if is8 else 4, value)
        elif op == 0xCA:
            value, p = immv(p, 2)
            raw += list(value.to_bytes(2, "little"))
            text = "RETF #$%04X" % value
        elif op == 0xCB:
            text = "RETF"
        elif op == 0xCC:
            text = "INT3"
        elif op == 0xCD:
            value, p = immv(p, 1)
            raw.append(value)
            text = "INT #$%02X" % value
        elif op == 0xCE:
            text = "INTO"
        elif op == 0xCF:
            text = "IRET"
        elif op == 0xD4:
            value, p = immv(p, 1)
            raw.append(value)
            text = "AAM #$%02X" % value
        elif op == 0xD5:
            value, p = immv(p, 1)
            raw.append(value)
            text = "AAD #$%02X" % value
        elif op == 0xD7:
            text = "XLAT"
        elif 0xE0 <= op <= 0xE3:
            off = mem[p]
            raw.append(off)
            p = (p + 1) & 0xFFFF
            if off & 0x80:
                off -= 256
            text = "%s $%04X" % (loops[op], (p + off) & 0xFFFF)
        elif op in (0xE4, 0xE5, 0xE6, 0xE7):
            value, p = immv(p, 1)
            raw.append(value)
            if op == 0xE4:
                text = "IN AL,#$%02X" % value
            elif op == 0xE5:
                text = "IN AX,#$%02X" % value
            elif op == 0xE6:
                text = "OUT #$%02X,AL" % value
            else:
                text = "OUT #$%02X,AX" % value
        elif op in (0xE8, 0xE9):
            off, p = immv(p, 2)
            raw += list(off.to_bytes(2, "little"))
            if off & 0x8000:
                off -= 0x10000
            text = ("CALL" if op == 0xE8 else "JMP") + \
                " $%04X" % ((p + off) & 0xFFFF)
        elif op == 0x9A:
            off, p = immv(p, 2)
            segv, p = immv(p, 2)
            raw += list(off.to_bytes(2, "little"))
            raw += list(segv.to_bytes(2, "little"))
            text = "CALL FAR $%04X:$%04X" % (segv, off)
        elif op == 0xEA:
            off, p = immv(p, 2)
            segv, p = immv(p, 2)
            raw += list(off.to_bytes(2, "little"))
            raw += list(segv.to_bytes(2, "little"))
            text = "JMP FAR $%04X:$%04X" % (segv, off)
        elif op == 0xEB:
            off = mem[p]
            raw.append(off)
            p = (p + 1) & 0xFFFF
            if off & 0x80:
                off -= 256
            text = "JMP SHORT $%04X" % ((p + off) & 0xFFFF)
        elif op in (0xEC, 0xED, 0xEE, 0xEF):
            text = {0xEC: "IN AL,DX", 0xED: "IN AX,DX",
                    0xEE: "OUT DX,AL", 0xEF: "OUT DX,AX"}[op]
        elif op == 0xF4:
            text = "HLT"
        elif op == 0xF5:
            text = "CMC"
        elif op in (0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD):
            text = {0xF8: "CLC", 0xF9: "STC", 0xFA: "CLI",
                    0xFB: "STI", 0xFC: "CLD", 0xFD: "STD"}[op]
        elif op in (0xF6, 0xF7):
            is8 = op == 0xF6
            modrm = mem[p]
            p = (p + 1) & 0xFFFF
            raw.append(modrm)
            ext = (modrm >> 3) & 7
            mod = (modrm >> 6) & 3
            t, p = ea(mod, modrm & 7, p, is8, size_prefix=True)
            if ext == 0:
                value, p = immv(p, 1 if is8 else 2)
                raw += list(value.to_bytes(1 if is8 else 2, "little"))
                text = "TEST %s,#$%0*X" % (t, 2 if is8 else 4, value)
            else:
                uname = {2: "NOT", 3: "NEG", 4: "MUL", 5: "IMUL",
                         6: "DIV", 7: "IDIV"}.get(ext)
                if uname is None:
                    text = ".byte $%02X" % op
                else:
                    text = "%s %s" % (uname, t)
        elif op == 0xFE:
            modrm = mem[p]
            p = (p + 1) & 0xFFFF
            raw.append(modrm)
            ext = (modrm >> 3) & 7
            mod = (modrm >> 6) & 3
            t, p = ea(mod, modrm & 7, p, True, size_prefix=True)
            text = ("INC " if ext == 0 else "DEC ") + t
        elif op == 0xFF:
            modrm = mem[p]
            p = (p + 1) & 0xFFFF
            raw.append(modrm)
            ext = (modrm >> 3) & 7
            mod = (modrm >> 6) & 3
            if ext in (0, 1, 6):
                t, p = ea(mod, modrm & 7, p, False)
                text = {0: "INC ", 1: "DEC ", 6: "PUSH "}[ext] + t
            elif ext in (2, 4):
                t, p = ea(mod, modrm & 7, p, False)
                text = ("CALL " if ext == 2 else "JMP ") + t
            elif ext in (3, 5):
                t, p = ea(mod, modrm & 7, p, False)
                text = ("CALL FAR " if ext == 3 else "JMP FAR ") + t
            else:
                text = ".byte $%02X" % op
        if text is None:
            text = ".byte $%02X" % op
        if rep_prefix:
            text = rep_prefix + " " + text
        out.append((begin, bytes(raw), text))
        pc = p
    return out

def _dthumb(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF
    conds = ["BEQ", "BNE", "BCS", "BCC", "BMI", "BPL",
             "BVS", "BVC", "BHI", "BLS", "BGE", "BLT", "BGT", "BLE"]
    alu = ["AND", "EOR", "LSL", "LSR", "ASR", "ADC", "SBC", "ROR",
           "TST", "NEG", "CMP", "CMN", "ORR", "MUL", "BIC", "MVN"]
    lsops = ["STR", "STRH", "STRB", "LDRSB", "LDR", "LDRH",
             "LDRB", "LDRSH"]

    def reglist(mask: int, extra: str | None = None) -> str:
        parts = ["R%d" % i for i in range(8) if mask & (1 << i)]
        if extra:
            parts.append(extra)
        return "{" + ",".join(parts) + "}"

    for _ in range(count):
        w = _read(mem, pc, 2)
        raw = w.to_bytes(2, "little")
        if w == 0xBF00:
            text = "NOP"
        elif (w & 0xF800) in (0x0000, 0x0800, 0x1000):
            rd = w & 7
            rm = (w >> 3) & 7
            imm = (w >> 6) & 0x1F
            mn = {0: "LSL", 1: "LSR", 2: "ASR"}[(w >> 11) & 3]
            text = "%s R%d,R%d,#%d" % (mn, rd, rm, imm)
        elif (w & 0xF800) == 0x1800:
            rd = w & 7
            rn = (w >> 3) & 7
            sub = bool(w & 0x200)
            imm = bool(w & 0x400)
            mn = "SUB" if sub else "ADD"
            if imm:
                text = "%s R%d,R%d,#%d" % (mn, rd, rn, (w >> 6) & 7)
            else:
                text = "%s R%d,R%d,R%d" % (mn, rd, rn, (w >> 6) & 7)
        elif (w & 0xE000) == 0x2000:
            rd = (w >> 8) & 7
            imm = w & 0xFF
            mn = {0: "MOVS", 1: "CMP", 2: "ADDS", 3: "SUBS"}[(w >> 11) & 3]
            if mn == "MOVS":
                text = "MOVS R%d,#%d" % (rd, imm)
            else:
                text = "%s R%d,#%d" % (mn, rd, imm)
        elif (w & 0xFC00) == 0x4000:
            rd = w & 7
            rs = (w >> 3) & 7
            op = (w >> 6) & 0xF
            mn = alu[op]
            if mn in ("TST", "CMP", "CMN"):
                text = "%s R%d,R%d" % (mn, rd, rs)
            else:
                text = "%s R%d,R%d" % (mn, rd, rs)
        elif (w & 0xFC00) == 0x4400:
            op = (w >> 8) & 3
            rd = (w & 7) | ((w >> 4) & 8)
            rm = ((w >> 3) & 7) | ((w >> 3) & 8)
            if op == 3:
                text = "BX R%d" % rm
            else:
                mn = {0: "ADD", 1: "CMP", 2: "MOV"}[op]
                text = "%s R%d,R%d" % (mn, rd, rm)
        elif (w & 0xF800) == 0x4800:
            rd = (w >> 8) & 7
            off = (w & 0xFF) << 2
            text = "LDR R%d,[PC,#%d]" % (rd, off)
        elif (w & 0xF000) == 0x5000:
            op = (w >> 9) & 7
            rd = w & 7
            rn = (w >> 3) & 7
            rm = (w >> 6) & 7
            text = "%s R%d,[R%d,R%d]" % (lsops[op], rd, rn, rm)
        elif (w & 0xE000) == 0x6000:
            rd = w & 7
            rn = (w >> 3) & 7
            off = ((w >> 6) & 0x1F) * 4
            mn = "LDR" if w & 0x800 else "STR"
            suffix = ",#%d" % off if off else ""
            text = "%s R%d,[R%d%s]" % (mn, rd, rn, suffix)
        elif (w & 0xE000) == 0x7000:
            rd = w & 7
            rn = (w >> 3) & 7
            off = (w >> 6) & 0x1F
            mn = "LDRB" if w & 0x800 else "STRB"
            suffix = ",#%d" % off if off else ""
            text = "%s R%d,[R%d%s]" % (mn, rd, rn, suffix)
        elif (w & 0xE000) == 0x8000:
            rd = w & 7
            rn = (w >> 3) & 7
            off = ((w >> 6) & 0x1F) * 2
            mn = "LDRH" if w & 0x800 else "STRH"
            suffix = ",#%d" % off if off else ""
            text = "%s R%d,[R%d%s]" % (mn, rd, rn, suffix)
        elif (w & 0xF000) == 0x9000:
            rd = (w >> 8) & 7
            off = (w & 0xFF) << 2
            mn = "LDR" if w & 0x800 else "STR"
            suffix = ",#%d" % off if off else ""
            text = "%s R%d,[SP%s]" % (mn, rd, suffix)
        elif (w & 0xF000) == 0xA000:
            rd = (w >> 8) & 7
            off = (w & 0xFF) << 2
            base = "SP" if w & 0x800 else "PC"
            suffix = ",#%d" % off if off else ""
            text = "ADD R%d,%s%s" % (rd, base, suffix)
        elif (w & 0xFF00) == 0xB000:
            off = (w & 0x7F) << 2
            mn = "SUB" if w & 0x80 else "ADD"
            text = "%s SP,#%d" % (mn, off)
        elif (w & 0xFE00) in (0xB400, 0xBC00):
            mask = w & 0xFF
            push = (w & 0xFE00) == 0xB400
            extra = None
            if w & 0x100:
                extra = "LR" if push else "PC"
            text = "%s %s" % ("PUSH" if push else "POP",
                              reglist(mask, extra))
        elif (w & 0xF000) == 0xC000:
            rn = (w >> 8) & 7
            mask = w & 0xFF
            mn = "LDMIA" if w & 0x0800 else "STMIA"
            text = "%s R%d!,%s" % (mn, rn, reglist(mask))
        elif (w & 0xF000) == 0xD000:
            cond = (w >> 8) & 0xF
            off = w & 0xFF
            if off & 0x80:
                off -= 0x100
            if cond == 0xF:
                text = "SWI #$%02X" % (w & 0xFF)
            elif cond == 0xE:
                text = ".word $%04X" % w
            else:
                text = "%s $%04X" % (conds[cond],
                                     (pc + 4 + (off << 1)) & 0xFFFF)
        elif (w & 0xF800) == 0xE000:
            off = w & 0x7FF
            if off & 0x400:
                off -= 0x800
            text = "B $%04X" % ((pc + 4 + (off << 1)) & 0xFFFF)
        elif (w & 0xF800) == 0xF000:
            lo = _read(mem, (pc + 2) & 0xFFFF, 2)
            off = ((w & 0x7FF) << 12) | ((lo & 0x7FF) << 1)
            if off & 0x400000:
                off -= 0x800000
            raw += lo.to_bytes(2, "little")
            text = "BL $%04X" % ((pc + 4 + off) & 0xFFFF)
        elif (w & 0xFF00) == 0xBE00:
            text = "BKPT #$%02X" % (w & 0xFF)
        else:
            out.append((pc, bytes(raw), ".word $%04X" % w))
            pc = (pc + 2) & 0xFFFF
            continue
        out.append((pc, bytes(raw), text))
        pc = (pc + len(raw)) & 0xFFFF
    return out

def _davr(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    bra = {}
    for name, (bit, is_set) in _AVR_BR.items():
        bra[(0xF000 if is_set else 0xF400) | bit] = name
    alu = {v: k for k, v in _AVR_ALU.items()}
    out = []
    pc = start & 0xFFFF
    for _ in range(count):
        w = _read(mem, pc, 2)
        raw = w.to_bytes(2, "little")
        if w == 0x0000:
            text = "NOP"
        elif w == 0x9508:
            text = "RET"
        elif (w & 0xF000) == 0xE000:
            rd = ((w >> 4) & 0x0F) + 16
            k = ((w >> 4) & 0xF0) | (w & 0x0F)
            text = "LDI R%d,#$%02X" % (rd, k)
        elif (w & 0xFF00) in (0x9600, 0x9700):
            pair = 24 + 2 * ((w >> 4) & 3)
            k = ((w >> 2) & 0x30) | (w & 0x0F)
            text = "%s R%d,$%02X" % ("ADIW" if (w & 0xFF00) == 0x9600
                                      else "SBIW", pair, k)
        elif (w & 0xF800) in (0xB000, 0xB800):
            a = ((w >> 5) & 0x30) | (w & 0x0F)
            rd = (w >> 4) & 0x1F
            text = ("IN R%d,$%02X" if (w & 0xF800) == 0xB000
                    else "OUT $%02X,R%d") % ((rd, a) if (w & 0xF800) == 0xB000
                                              else (a, rd))
        elif w == 0x95C8:
            text = "LPM"
        elif (w & 0xFE0F) in (0x9004, 0x9005):
            rd = (w >> 4) & 0x1F
            text = "LPM R%d,Z%s" % (rd, "+" if (w & 0xFE0F) == 0x9005 else "")
        elif (w & 0xFE0C) == 0x940C:
            low = _read(mem, pc + 2, 2)
            word_target = ((((w >> 4) & 0x1F) << 17) |
                           ((w & 1) << 16) | low)
            target = (word_target << 1) & 0xFFFF
            text = ("%s $%04X" % ("CALL" if w & 2 else "JMP", target))
            raw += low.to_bytes(2, "little")
        elif w in (0x9409, 0x9509):
            text = "IJMP" if w == 0x9409 else "ICALL"
        elif (w & 0xFC00) == 0x2C00:
            rd = (w >> 4) & 0x1F
            rs = (w & 0x0F) | ((w >> 5) & 0x10)
            text = "MOV R%d,R%d" % (rd, rs)
        elif (w & 0xFF00) == 0x0100:
            rd = ((w >> 4) & 0x0F) * 2
            rs = (w & 0x0F) * 2
            text = "MOVW R%d,R%d" % (rd, rs)
        elif (w & 0xFC00) in alu:
            base = w & 0xFC00
            rd = (w >> 4) & 0x1F
            rs = (w & 0x0F) | ((w >> 5) & 0x10)
            text = "%s R%d,R%d" % (alu[base], rd, rs)
        elif (w & 0xF000) in (0x3000, 0x4000, 0x5000, 0x6000, 0x7000):
            name = {0x3000: "CPI", 0x4000: "SBCI", 0x5000: "SUBI",
                    0x6000: "ORI", 0x7000: "ANDI"}[w & 0xF000]
            rd = ((w >> 4) & 0x0F) + 16
            k = ((w >> 4) & 0xF0) | (w & 0x0F)
            text = "%s R%d,#$%02X" % (name, rd, k)
        elif (w & 0xFC00) == 0x9C00:
            rd = (w >> 4) & 0x1F
            rs = (w & 0x0F) | ((w >> 5) & 0x10)
            text = "MUL R%d,R%d" % (rd, rs)
        elif (w & 0xFE0F) in (0x9400, 0x9401, 0x9402,
                              0x9405, 0x9406, 0x9407):
            name = {0x9400: "COM", 0x9401: "NEG", 0x9402: "SWAP",
                    0x9405: "ASR", 0x9406: "LSR", 0x9407: "ROR"}[w & 0xFE0F]
            text = "%s R%d" % (name, (w >> 4) & 0x1F)
        elif (w & 0xFE0F) == 0x9403:
            text = "INC R%d" % ((w >> 4) & 0x1F)
        elif (w & 0xFE0F) == 0x940A:
            text = "DEC R%d" % ((w >> 4) & 0x1F)
        elif (w & 0xF000) == 0xC000:
            off = w & 0xFFF
            if off & 0x800:
                off -= 0x1000
            text = "RJMP $%04X" % ((pc + 2 + (off << 1)) & 0xFFFF)
        elif (w & 0xF000) == 0xD000:
            off = w & 0xFFF
            if off & 0x800:
                off -= 0x1000
            text = "RCALL $%04X" % ((pc + 2 + (off << 1)) & 0xFFFF)
        elif (w & 0xFC00) in (0xF000, 0xF400):
            base = w & 0xFC07
            off = (w >> 3) & 0x7F
            if off & 0x40:
                off -= 0x80
            target = (pc + 2 + (off << 1)) & 0xFFFF
            if base in bra:
                text = "%s $%04X" % (bra[base], target)
            else:
                text = "%s %d,$%04X" % (
                    "BRBS" if (w & 0x0400) == 0 else "BRBC",
                    w & 7, target)
        elif (w & 0xFE0F) == 0x920F:
            text = "PUSH R%d" % ((w >> 4) & 0x1F)
        elif (w & 0xFE0F) == 0x900F:
            text = "POP R%d" % ((w >> 4) & 0x1F)
        elif (w & 0xFE0F) in _AVR_LD_DECODE:
            ptr, delta = _AVR_LD_DECODE[w & 0xFE0F]
            names = {26: "X", 28: "Y", 30: "Z"}
            name = names[ptr]
            text = "LD R%d,%s%s" % ((w >> 4) & 0x1F,
                                     "-" if delta < 0 else "",
                                     name + ("+" if delta > 0 else ""))
            if delta < 0:
                text = "LD R%d,-%s" % ((w >> 4) & 0x1F, name)
        elif (w & 0xFE0F) in _AVR_ST_DECODE:
            ptr, delta = _AVR_ST_DECODE[w & 0xFE0F]
            names = {26: "X", 28: "Y", 30: "Z"}
            name = names[ptr]
            marker = name + ("+" if delta > 0 else "")
            if delta < 0:
                marker = "-" + name
            text = "ST %s,R%d" % (marker, (w >> 4) & 0x1F)
        elif (w & 0xFE0F) in (0x9000, 0x9200):
            addr = _read(mem, pc + 2, 2)
            rd = (w >> 4) & 0x1F
            text = ("LDS R%d,$%04X" if (w & 0xFE0F) == 0x9000
                    else "STS $%04X,R%d") % (rd, addr)
            raw += addr.to_bytes(2, "little")
        elif w in (0x9478, 0x94F8, 0x9518, 0x9588, 0x95A8,
                   0x9598, 0x95E8, 0x9419, 0x9519, 0x95D8):
            text = {0x9478: "SEI", 0x94F8: "CLI", 0x9518: "RETI",
                    0x9588: "SLEEP", 0x95A8: "WDR", 0x9598: "BREAK",
                    0x95E8: "SPM", 0x9419: "EIJMP",
                    0x9519: "EICALL", 0x95D8: "ELPM"}[w]
        elif (w & 0xFE0F) in (0x9006, 0x9007):
            text = "ELPM R%d,%s" % ((w >> 4) & 0x1F,
                                    "Z" if (w & 0xFE0F) == 0x9006 else "Z+")
        elif (w & 0xFF88) in (0x9408, 0x9488):
            bit = (w >> 4) & 7
            name = ("SEI" if bit == 7 else "SET") if (w & 0xFE00) == 0x9408 \
                else ("CLI" if bit == 7 else "CLT")
            aliases = {(0, 1): "SEC", (1, 1): "SEZ", (2, 1): "SEN",
                       (3, 1): "SEV", (4, 1): "SES", (5, 1): "SEH",
                       (6, 1): "SET", (7, 1): "SEI",
                       (0, 0): "CLC", (1, 0): "CLZ", (2, 0): "CLN",
                       (3, 0): "CLV", (4, 0): "CLS", (5, 0): "CLH",
                       (6, 0): "CLT", (7, 0): "CLI"}
            text = aliases[((w >> 4) & 7, 1 if (w & 0xFF88) == 0x9408
                            else 0)]
        elif (w & 0xFC00) == 0x1000:
            rd = (w >> 4) & 0x1F
            rs = (w & 0x0F) | ((w >> 5) & 0x10)
            text = "CPSE R%d,R%d" % (rd, rs)
        elif (w & 0xFE00) in (0xFC00, 0xFE00):
            text = "%s R%d,%d" % ("SBRC" if (w & 0xFE00) == 0xFC00
                                  else "SBRS", (w >> 4) & 0x1F, w & 7)
        elif (w & 0xFF00) in (0x9900, 0x9B00):
            text = "%s $%02X,%d" % ("SBIC" if (w & 0xFF00) == 0x9900
                                    else "SBIS", (w >> 3) & 0x1F, w & 7)
        elif (w & 0xFF00) in (0x9800, 0x9A00):
            text = "%s $%02X,%d" % ("CBI" if (w & 0xFF00) == 0x9800
                                    else "SBI", (w >> 3) & 0x1F, w & 7)
        elif (w & 0xFE00) in (0xF800, 0xFA00):
            text = "%s R%d,%d" % ("BLD" if (w & 0xFE00) == 0xF800
                                  else "BST", (w >> 4) & 0x1F, w & 7)
        elif (w & 0xD000) == 0x8000:
            rd = (w >> 4) & 0x1F
            q = ((w >> 7) & 0x38) | (w & 7)
            base_ptr = "Y" if (w & 8) else "Z"
            if (w & 0x0200):
                text = "STD %s+%d,R%d" % (base_ptr, q, rd)
            else:
                text = "LDD R%d,%s+%d" % (rd, base_ptr, q)
        elif (w & 0xFF00) in (0x0200, 0x0300):
            rd = ((w >> 4) & 0xF) + 16
            rs = (w & 0xF) + 16
            kind = w & 0x0388
            name = {0x0200: "MULS", 0x0300: "MULSU",
                    0x0308: "FMUL", 0x0380: "FMULS",
                    0x0388: "FMULSU"}.get(kind, "MULSU")
            if kind == 0x0200:
                rd = ((w >> 4) & 0xF) + 16
                rs = (w & 0xF) + 16
            else:
                rd = ((w >> 4) & 7) + 16
                rs = (w & 7) + 16
            text = "%s R%d,R%d" % (name, rd, rs)
            text = "%s R%d,R%d" % (name, rd, rs)
        elif (w & 0xFE0F) in (0x9204, 0x9205, 0x9206, 0x9207):
            text = "%s Z,R%d" % (
                {0x9204: "XCH", 0x9205: "LAS", 0x9206: "LAC",
                 0x9207: "LAT"}[w & 0xFE0F], (w >> 4) & 0x1F)
        else:
            out.append((pc, bytes(raw), ".byte $%02X" % mem[pc]))
            pc = (pc + 1) & 0xFFFF
            continue
        out.append((pc, bytes(raw), text))
        pc = (pc + len(raw)) & 0xFFFF
    return out


def _dz8000(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    from .z8000 import _ALU_BASE

    alu_dec: dict[int, tuple[str, str, str]] = {}
    for _mn, _rows in _ALU_BASE.items():
        for _sz, _row in zip("BWL", _rows):
            if _row is None:
                continue
            _imm, _regb, _addrb = _row
            alu_dec[_imm] = (_mn, _sz, "imm")
            alu_dec[_regb] = (_mn, _sz, "reg")
            alu_dec[_addrb] = (_mn, _sz, "addr")
    store_dec = {0x2E: ("LD", "B"), 0x2F: ("LD", "W"), 0x1D: ("LD", "L"),
                 0x6E: ("LD", "B"), 0x6F: ("LD", "W"), 0x5D: ("LD", "L")}
    mul_dec = {0x99: "MULT", 0x9B: "DIV", 0x98: "MULTL", 0x9A: "DIVL",
               0x19: "MULT", 0x1B: "DIV", 0x18: "MULTL", 0x1A: "DIVL",
               0x59: "MULT", 0x5B: "DIV", 0x58: "MULTL", 0x5A: "DIVL"}
    bit_dec = {0xA7: ("BIT", True), 0xA5: ("SET", True),
               0xA3: ("RES", True), 0x27: ("BIT", False),
               0x25: ("SET", False), 0x23: ("RES", False)}
    shift_dec = {0xB3: "W", 0xB2: "B"}

    def rd2(p: int) -> int:
        return _read(mem, p & 0xFFFF, 2, "big")

    def ea_op(mm: int, field: int, p: int) -> tuple[str, int]:
        if mm == 2:
            return "R%d" % field, p
        if mm == 0:
            if field == 0:
                return "#$%04X" % rd2(p), p + 2
            return "@R%d" % field, p
        v = rd2(p)
        if field == 0:
            return "$%04X" % v, p + 2
        return "$%04X(R%d)" % (v, field), p + 2

    def suffix_of(sz: str) -> str:
        return "" if sz == "W" else "." + sz

    out = []
    pc = start & 0xFFFF
    for _ in range(count):
        w = rd2(pc)
        raw = w.to_bytes(2, "big")
        high = w >> 8
        low = w & 0xFF
        mm = (high >> 6) & 3
        base = high & 0x3F
        field = (low >> 4) & 0xF
        dst = low & 0xF
        p = pc + 2
        text = None

        if (high & 0x7F) == 0x7F:
            text = "SC #%d" % low
        elif high == 0x9E:
            text = "RET" if (low & 0xF) == 8 else \
                "RET %s" % _Z8000_CC_INV.get(low & 0xF, "?")
        elif high == 0x8D and low == 0x07:
            text = "NOP"
        elif high == 0x7A and low == 0:
            text = "HALT"
        elif high == 0x7B and low == 0:
            text = "IRET"
        elif high == 0x7C:
            text = ("DI" if (low & 4) == 0 else "EI")
            if low & 3:
                text += " #%d" % (low & 3)
        elif (high & 0xF0) == 0xE0:
            cc = high & 0xF
            off = low - 256 if low & 0x80 else low
            text = "JR %s$%04X" % (
                "" if cc == 8 else _Z8000_CC_INV.get(cc, "?") + ",",
                (pc + 2 + off * 2) & 0xFFFF)
        elif (high & 0xF0) == 0xF0 and high != 0xF4:
            d = high & 0x0F
            dsp = low & 0x7F
            target = (pc + 2 - dsp * 2) & 0xFFFF
            if low & 0x80:
                text = "DJNZ R%d,$%04X" % (d, target)
            else:
                text = "DBJNZ R%d,$%04X" % (d, target)
        elif high in alu_dec:
            mn, sz, form = alu_dec[high]
            if form == "reg":
                text = "%s%s R%d,R%d" % (mn, suffix_of(sz), dst, field)
            elif form == "imm":
                if field == 0:
                    if sz == "L":
                        v = (rd2(p) << 16) | rd2(p + 2)
                        raw += v.to_bytes(4, "big")
                        p += 4
                        text = "%s.L R%d,#$%08X" % (mn, dst, v)
                    else:
                        v = rd2(p)
                        raw += v.to_bytes(2, "big")
                        p += 2
                        text = "%s%s R%d,#$%04X" % (
                            mn, suffix_of(sz), dst, v)
                else:
                    text = "%s%s R%d,@R%d" % (
                        mn, suffix_of(sz), dst, field)
            else:
                v = rd2(p)
                raw += v.to_bytes(2, "big")
                p += 2
                opnd = "$%04X" % v if field == 0 else \
                    "$%04X(R%d)" % (v, field)
                text = "%s%s R%d,%s" % (mn, suffix_of(sz), dst, opnd)
        elif high in store_dec:
            mn, sz = store_dec[high]
            if high in (0x2E, 0x2F, 0x1D):
                text = "LD%s @R%d,R%d" % (suffix_of(sz), field, dst)
            else:
                v = rd2(p)
                raw += v.to_bytes(2, "big")
                p += 2
                opnd = "$%04X" % v if field == 0 else \
                    "$%04X(R%d)" % (v, field)
                text = "LD%s %s,R%d" % (suffix_of(sz), opnd, dst)
        elif high in mul_dec:
            mn = mul_dec[high]
            long_form = mn.endswith("L")
            if high in (0x19, 0x1B, 0x18, 0x1A):
                if field == 0:
                    if long_form:
                        v = (rd2(p) << 16) | rd2(p + 2)
                        raw += v.to_bytes(4, "big")
                        p += 4
                        text = "%s R%d,#$%08X" % (mn, dst, v)
                    else:
                        v = rd2(p)
                        raw += v.to_bytes(2, "big")
                        p += 2
                        text = "%s R%d,#$%04X" % (mn, dst, v)
                else:
                    text = "%s R%d,@R%d" % (mn, dst, field)
            elif high in (0x99, 0x9B, 0x98, 0x9A):
                text = "%s R%d,R%d" % (mn, dst, field)
            else:
                v = rd2(p)
                raw += v.to_bytes(2, "big")
                p += 2
                opnd = "$%04X" % v if field == 0 else \
                    "$%04X(R%d)" % (v, field)
                text = "%s R%d,%s" % (mn, dst, opnd)
        elif high in (0x93, 0x91, 0x97, 0x95):
            mn = {0x93: "PUSH", 0x91: "PUSHL",
                  0x97: "POP", 0x95: "POPL"}[high]
            if field == 15:
                text = "%s R%d" % (mn, dst)
            else:
                text = "%s @R%d,R%d" % (mn, field, dst)
        elif high == 0x0D and field == 0xF and dst == 9:
            v = rd2(p)
            raw += v.to_bytes(2, "big")
            p += 2
            text = "PUSH #$%04X" % v
        elif high in bit_dec:
            mn, imm_form = bit_dec[high]
            if imm_form:
                text = "%s R%d,#%d" % (mn, field, dst)
            else:
                w2 = rd2(p)
                raw += w2.to_bytes(2, "big")
                p += 2
                text = "%s R%d,R%d" % (mn, (w2 >> 8) & 0xF, dst)
        elif high in shift_dec:
            sz = shift_dec[high]
            d = field
            code = dst
            if code in (0x0, 0x2, 0x4, 0x6, 0x8, 0xA, 0xC, 0xE):
                mn = {0x0: "RL", 0x2: "RL", 0x4: "RR", 0x6: "RR",
                      0x8: "RLC", 0xA: "RLC", 0xC: "RRC",
                      0xE: "RRC"}[code]
                if sz == "B":
                    mn += "B"
                text = "%s R%d,#%d" % (mn, d, ((code >> 1) & 1) + 1)
            elif code in (0x1, 0x9, 0x5, 0xD) and sz == "B" and \
                    code in (0x1, 0x9):
                v = rd2(p)
                raw += v.to_bytes(2, "big")
                p += 2
                signed = v - 0x10000 if v & 0x8000 else v
                left = signed >= 0
                mn = ("SLLB" if left else "SRLB") if code == 0x1 else \
                    ("SLAB" if left else "SRAB")
                text = "%s R%d,#%d" % (mn, d, abs(signed))
            elif code in (0x1, 0x9, 0x5, 0xD):
                v = rd2(p)
                raw += v.to_bytes(2, "big")
                p += 2
                signed = v - 0x10000 if v & 0x8000 else v
                left = signed >= 0
                if code == 0x1:
                    mn = "SLL" if left else "SRL"
                elif code == 0x9:
                    mn = "SLA" if left else "SRA"
                elif code == 0x5:
                    mn = "SLLL" if left else "SRLL"
                else:
                    mn = "SLAL" if left else "SRAL"
                text = "%s R%d,#%d" % (mn, d, abs(signed))
            elif code in (0xB, 0x3, 0xF, 0x7):
                w2 = rd2(p)
                raw += w2.to_bytes(2, "big")
                p += 2
                s = (w2 >> 8) & 0xF
                mn = {0xB: "SDA", 0x3: "SDL", 0xF: "SDAL",
                      0x7: "SDLL"}[code]
                if sz == "B":
                    mn = "SDAB" if code == 0xB else "SDLB"
                text = "%s R%d,R%d" % (mn, d, s)
        elif high in (0xBE, 0xBC):
            text = "%s R%d,R%d" % (
                "RLDB" if high == 0xBE else "RRDB", field, dst)
        elif high in (0xAD, 0xAC):
            text = "%s R%d,R%d" % (
                "EX" if high == 0xAD else "EXB", dst, field)
        elif high in (0xAF, 0xAE):
            text = "%s %s,R%d" % (
                "TCC" if high == 0xAF else "TCCB",
                _Z8000_CC_INV.get(dst, "?"), field)
        elif high == 0xBD:
            text = "LDK R%d,#%d" % (field, dst)
        elif base in (0x21, 0x01, 0x03, 0x05, 0x07, 0x09, 0x0B):
            mn = {0x21: "LD", 0x01: "ADD", 0x03: "SUB", 0x05: "OR",
                  0x07: "AND", 0x09: "XOR", 0x0B: "CP"}[base]
            if mm == 2:
                src = "R%d" % field
            elif mm == 0:
                if field == 0:
                    v = rd2(p)
                    src = "#$%04X" % v
                    raw += v.to_bytes(2, "big")
                    p += 2
                else:
                    src = "@R%d" % field
            else:
                v = rd2(p)
                raw += v.to_bytes(2, "big")
                p += 2
                src = "$%04X" % v if field == 0 else \
                    "$%04X(R%d)" % (v, field)
            text = "%s R%d,%s" % (mn, dst, src)
        elif high in (0xA9, 0xAB):
            mn = "INC" if high == 0xA9 else "DEC"
            if dst:
                text = "%s R%d,#%d" % (mn, field, dst + 1)
            else:
                text = "%s R%d" % (mn, field)
        elif base in (0x29, 0x2B, 0x0D):
            mn = {0x29: "INC", 0x2B: "DEC", 0x0D: {
                0: "COM", 2: "NEG", 4: "TEST", 8: "CLR"}.get(dst, "?")}[base]
            if mm == 2:
                opnd = "R%d" % field
            elif mm == 0:
                opnd = "@R%d" % field
            else:
                v = rd2(p)
                raw += v.to_bytes(2, "big")
                p += 2
                opnd = "$%04X" % v if field == 0 else \
                    "$%04X(R%d)" % (v, field)
            text = "%s %s" % (mn, opnd)
        elif base in (0x1E, 0x1F):
            mn = "JP" if base == 0x1E else "CALL"
            cc = low & 0xF
            if mm == 2:
                opnd = "R%d" % field
            elif mm == 0:
                opnd = "@R%d" % field
            else:
                v = rd2(p)
                raw += v.to_bytes(2, "big")
                p += 2
                opnd = "$%04X" % v if field == 0 else \
                    "$%04X(R%d)" % (v, field)
            if mn == "JP" and cc != 8:
                text = "JP %s,%s" % (_Z8000_CC_INV.get(cc, "?"), opnd)
            else:
                text = "%s %s" % (mn, opnd)

        if text is None:
            out.append((pc, bytes(raw), ".byte $%02X" % (w >> 8)))
            pc = (pc + 1) & 0xFFFF
            continue
        out.append((pc, bytes(raw), text))
        pc = (pc + len(raw)) & 0xFFFF
    return out


def _dm88k(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF
    arith = {0x18: "ADDU", 0x19: "SUBU", 0x1A: "DIVU", 0x1B: "MUL",
             0x1C: "ADD", 0x1D: "SUB", 0x1E: "DIV", 0x1F: "CMP"}
    logic = {8: "AND", 10: "XOR", 11: "OR"}
    bitf = {0x20: "CLR", 0x22: "SET", 0x24: "EXT", 0x26: "EXTU",
            0x28: "MAK", 0x2A: "ROT"}
    bcond = {0x2: "BEQ", 0xD: "BNE", 0x1: "BGT", 0xC: "BLT",
             0x3: "BGE", 0xE: "BLE"}

    for _ in range(count):
        w = _read(mem, pc, 4, "big")
        raw = w.to_bytes(4, "big")
        text = None
        if w == 0xF4005800:
            text = "NOP"
        elif w == 0xF400C001:
            text = "RET"
        elif w == 0xF400FC00:
            text = "RTE"
        elif w == 0x8400FC00:
            text = "ILLOP"
        elif (w & 0xFC00FF00) in _IDX_BY_WORD:
            info = _IDX_BY_WORD[w & 0xFC00FF00]
            mn, size_name, scaled = info[0], info[1], info[2]
            usr = len(info) > 3 and info[3]
            rd = (w >> 21) & 31
            ra = (w >> 16) & 31
            rb = w & 31
            suffix = "" if size_name == "W" else "." + size_name
            if usr:
                suffix += ".USR"
            if mn == "LDA":
                text = "LDA%s R%d,R%d,%sR%d%s" % (
                    suffix, rd, ra, "[" if scaled else "", rb,
                    "]" if scaled else "")
            else:
                text = "%s%s R%d,R%d,%sR%d%s" % (
                    mn, suffix, rd, ra, "[" if scaled else "", rb,
                    "]" if scaled else "")
        elif (w & 0xFC000000) == 0x84000000:
            sub = (w >> 11) & 0x1F
            rd = (w >> 21) & 31
            ra = (w >> 16) & 31
            rb = w & 31
            t1 = (w >> 9) & 3
            t2 = (w >> 7) & 3
            td = (w >> 5) & 3
            types = _M88K_FPT_NAME
            if sub in (0, 5, 6, 14) and max(t1, t2, td) <= 1:
                mn = {0: "FMUL", 5: "FADD", 6: "FSUB", 14: "FDIV"}[sub]
                text = "%s.%s%s%s R%d,R%d,R%d" % (
                    mn, types[td], types[t1], types[t2], rd, ra, rb)
            elif sub == 4 and td <= 1:
                text = "FLT.%s R%d,R%d" % (types[td], rd, rb)
            elif sub == 7 and max(t1, t2) <= 1:
                text = "FCMP.%s%s R%d,R%d,R%d" % (
                    types[t1], types[t2], rd, ra, rb)
            elif sub in (9, 10, 11) and t2 <= 1:
                mn = {9: "INT", 10: "NINT", 11: "TRNC"}[sub]
                text = "%s.%s R%d,R%d" % (mn, types[t2], rd, rb)
            else:
                text = ".word $%08X" % w
        elif (w & 0xFC000000) == 0x80000000:
            sub = (w >> 14) & 3
            fpu = bool(w & 0x0800)
            cr = ("FCR%d" if fpu else "CR%d") % ((w >> 5) & 63)
            rd = (w >> 21) & 31
            ra = (w >> 16) & 31
            if sub == 1:
                text = "%s R%d,%s" % ("FLDCR" if fpu else "LDCR", rd, cr)
            elif sub == 2:
                text = "%s R%d,%s" % ("FSTCR" if fpu else "STCR", ra, cr)
            else:
                text = "%s R%d,R%d,%s" % ("FXCR" if fpu else "XCR",
                                          rd, ra, cr)
        elif (w & 0xFC000000) == 0xF8000000:
            ra = (w >> 16) & 31
            text = "TBND R%d,#$%04X" % (ra, w & 0xFFFF)
        elif (w & 0xFC000000) == 0xF0000000 and \
                (w & 0x0000FC00) in (0xD000, 0xD800, 0xE800):
            field = (w >> 21) & 31
            reg = (w >> 16) & 31
            vec = w & 0x3FF
            opcode = w & 0x0000FC00
            mn = {0xD000: "TB0", 0xD800: "TB1", 0xE800: "TCND"}[opcode]
            if opcode == 0xE800:
                condname = {0x1: "GT0", 0x2: "EQ0", 0x3: "GE0",
                            0xC: "LT0", 0xD: "NE0", 0xE: "LE0"}.get(
                                field)
                arg = condname if condname else "%d" % field
            else:
                arg = "%d" % field
            text = "%s %s,R%d,%d" % (mn, arg, reg, vec)
        elif (w & 0xFC00FC00) == 0xF400F800:
            ra = (w >> 16) & 31
            rb = w & 31
            text = "TBND R%d,R%d" % (ra, rb)
        elif (w & 0xF8000000) in (0xC0000000, 0xC8000000):
            off = w & 0x3FFFFFF
            if off & 0x2000000:
                off -= 0x4000000
            mn = "BSR" if (w & 0xF8000000) == 0xC8000000 else "BR"
            if w & 0x04000000:
                mn += ".N"
            text = "%s $%04X" % (mn, (pc + (off << 2)) & 0xFFFF)
        elif (w & 0xF8000000) in (0xD0000000, 0xD8000000):
            bit = (w >> 21) & 31
            reg = (w >> 16) & 31
            off = w & 0xFFFF
            if off & 0x8000:
                off -= 0x10000
            mn = "BB1" if (w & 0xF8000000) == 0xD8000000 else "BB0"
            if w & 0x04000000:
                mn += ".N"
            text = "%s %d,R%d,$%04X" % (mn, bit, reg,
                                        (pc + (off << 2)) & 0xFFFF)
        elif (w & 0xF8000000) == 0xE8000000:
            mask = (w >> 21) & 31
            reg = (w >> 16) & 31
            off = w & 0xFFFF
            if off & 0x8000:
                off -= 0x10000
            suffix = ".N" if w & 0x04000000 else ""
            if mask in bcond:
                mn = bcond[mask] + suffix
                if reg:
                    text = "%s R%d,$%04X" % (mn, reg,
                                             (pc + (off << 2)) & 0xFFFF)
                else:
                    text = "%s $%04X" % (mn, (pc + (off << 2)) & 0xFFFF)
            else:
                text = "BCND%s #%d,R%d,$%04X" % (
                    suffix, mask, reg, (pc + (off << 2)) & 0xFFFF)
        elif (w & 0xFC000000) == 0xF4000000:
            sub = (w >> 10) & 0x3F
            rd = (w >> 21) & 31
            ra = (w >> 16) & 31
            rb = w & 31
            if sub in arith:
                mn = arith[sub]
                if mn == "MUL" and w & 0x0200:
                    mn = "MULS"
                elif mn == "MUL":
                    mn = "MULU"
                suffix = ""
                if mn in ("ADD", "ADDU", "SUB", "SUBU"):
                    if w & 0x0200 and w & 0x0100:
                        suffix = ".CIO"
                    elif w & 0x0200:
                        suffix = ".CI"
                    elif w & 0x0100:
                        suffix = ".CO"
                if mn == "CMP":
                    if rd:
                        text = "CMP R%d,R%d,R%d" % (rd, ra, rb)
                    else:
                        text = "CMP R%d,R%d" % (ra, rb)
                else:
                    text = "%s%s R%d,R%d,R%d" % (mn, suffix, rd, ra, rb)
            elif (w >> 11) & 0x1F in logic:
                sub5 = (w >> 11) & 0x1F
                mn = logic[sub5]
                if w & 0x0400:
                    mn += ".C"
                text = "%s R%d,R%d,R%d" % (mn, rd, ra, rb)
            elif sub in bitf:
                text = "%s R%d,R%d,R%d" % (bitf[sub], rd, ra, rb)
            elif sub == 0x3B:
                text = "FF0 R%d,R%d" % (rd, rb)
            elif sub == 0x3A:
                text = "FF1 R%d,R%d" % (rd, rb)
            elif sub in (0x30, 0x31, 0x32, 0x33):
                text = ("JSR" if sub in (0x32, 0x33) else "JMP") + \
                    (".N" if sub in (0x31, 0x33) else "") + " R%d" % rb
            else:
                text = ".word $%08X" % w
        else:
            opi = w & 0xFC000000
            immops = {
                0x1C000000: ("LD", "B"), 0x0C000000: ("LD", "BU"),
                0x18000000: ("LD", "H"), 0x08000000: ("LD", "HU"),
                0x14000000: ("LD", "W"), 0x10000000: ("LD", "D"),
                0x2C000000: ("ST", "B"), 0x28000000: ("ST", "H"),
                0x24000000: ("ST", "W"), 0x20000000: ("ST", "D"),
                0x00000000: ("XMEM", "BU"), 0x04000000: ("XMEM", "W"),
                0x30000000: ("LDA", "D"), 0x34000000: ("LDA", "W"),
                0x38000000: ("LDA", "H"), 0x3C000000: ("LDA", "B"),
            }
            if opi in immops:
                mn, sz = immops[opi]
                rd = (w >> 21) & 31
                ra = (w >> 16) & 31
                off = w & 0xFFFF
                text = "%s.%s R%d,%d(R%d)" % (mn, sz, rd, off, ra)
            elif (w & 0xF8000000) in (0x40000000, 0x48000000,
                                      0x50000000, 0x58000000):
                lb = w & 0xF8000000
                mn = {0x40000000: "AND", 0x48000000: "MASK",
                      0x50000000: "XOR", 0x58000000: "OR"}[lb]
                if w & 0x04000000:
                    mn += ".U"
                rd = (w >> 21) & 31
                ra = (w >> 16) & 31
                text = "%s R%d,R%d,#$%04X" % (mn, rd, ra, w & 0xFFFF)
            elif opi in (0x60000000, 0x64000000, 0x68000000, 0x6C000000,
                         0x70000000, 0x74000000, 0x78000000, 0x7C000000):
                mn = {0x60000000: "ADDU", 0x64000000: "SUBU",
                      0x68000000: "DIVU", 0x6C000000: "MUL",
                      0x70000000: "ADD", 0x74000000: "SUB",
                      0x78000000: "DIV", 0x7C000000: "CMP"}[opi]
                rd = (w >> 21) & 31
                ra = (w >> 16) & 31
                text = "%s R%d,R%d,#$%04X" % (mn, rd, ra, w & 0xFFFF)
            elif (w & 0xFC000000) == 0xF0000000:
                rd = (w >> 21) & 31
                ra = (w >> 16) & 31
                sub = (w >> 10) & 0x3F
                bname = bitf.get(sub)
                width = (w >> 5) & 31
                offset = w & 31
                if bname == "ROT":
                    text = "ROT R%d,R%d,#%d" % (rd, ra, offset)
                elif bname:
                    text = "%s R%d,R%d,#%d<%d>" % (bname, rd, ra, width,
                                                   offset)
                else:
                    text = ".word $%08X" % w
            else:
                text = ".word $%08X" % w
        out.append((pc, raw, text))
        pc = (pc + 4) & 0xFFFF
    return out


def _dppc(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF
    for _ in range(count):
        w = _read(mem, pc, 4, "big")
        raw = w.to_bytes(4, "big")
        op = w >> 26
        rd = (w >> 21) & 31
        ra = (w >> 16) & 31
        rb = (w >> 11) & 31
        if w == 0x4E800020:
            text = "BLR"
        elif w == 0x4E800420:
            text = "BCTR"
        elif w == 0x4E800421:
            text = "BCTRL"
        elif w == 0x60000000:
            text = "NOP"
        elif op in (12, 13):
            imm = w & 0xFFFF
            if imm & 0x8000:
                imm -= 0x10000
            text = "%s R%d,R%d,%d" % (
                "ADDIC." if op == 13 else "ADDIC", rd, ra, imm)
        elif op in (14, 15):
            mn = "ADDI" if op == 14 else "ADDIS"
            imm = w & 0xFFFF
            if imm & 0x8000:
                imm -= 0x10000
            text = "%s R%d,R%d,%d" % (mn, rd, ra, imm)
        elif op in (24, 25, 26, 27, 28, 29):
            mn = {24: "ORI", 25: "ORIS", 26: "XORI", 27: "XORIS",
                  28: "ANDI.", 29: "ANDIS."}[op]
            imm = w & 0xFFFF
            if op in (25, 27, 29):
                imm <<= 16
            text = "%s R%d,R%d,#$%04X" % (mn, ra, (w >> 21) & 31, imm)
        elif op in (32, 34, 36, 38, 40, 42, 44):
            mn = {32: "LWZ", 34: "LBZ", 36: "STW", 38: "STB",
                  40: "LHZ", 42: "LHA", 44: "STH"}[op]
            text = "%s R%d,%d(R%d)" % (mn, rd, w & 0xFFFF, ra)
        elif op == 21:
            rs = (w >> 21) & 31
            sh = (w >> 11) & 31
            mb = (w >> 6) & 31
            me = (w >> 1) & 31
            text = "RLWINM R%d,R%d,%d,%d,%d" % (ra, rs, sh, mb, me)
        elif op == 18:
            off = w & 0x3FFFFFC
            if off & 0x2000000:
                off -= 0x4000000
            text = ("BL" if w & 1 else "B") + " $%04X" % (
                (pc + off) & 0xFFFF)
        elif op == 16:
            bo = (w >> 21) & 31
            bi = (w >> 16) & 31
            off = w & 0xFFFC
            if off & 0x8000:
                off -= 0x10000
            mn = _PPC_BCC_INV.get((bo, bi), "BC")
            text = "%s $%04X" % (mn, (pc + off) & 0xFFFF)
        elif op == 11:
            text = "CMPWI R%d,%d" % ((w >> 16) & 31, w & 0xFFFF)
        elif op == 10:
            text = "CMPLI R%d,%d" % ((w >> 16) & 31, w & 0xFFFF)
        elif op == 31:
            xo = (w >> 1) & 0x3FF
            if xo == 266:
                text = "ADD R%d,R%d,R%d" % (rd, ra, rb)
            elif xo in (10, 138):
                text = "%s R%d,R%d,R%d" % (
                    "ADDC" if xo == 10 else "ADDE", rd, ra, rb)
            elif xo in (40, 8, 136):
                text = "%s R%d,R%d,R%d" % (
                    {40: "SUB", 8: "SUBFC", 136: "SUBFE"}[xo],
                    rd, ra, rb)
            elif xo == 104:
                text = "NEG R%d,R%d" % (rd, ra)
            elif xo in (235, 75, 491, 459):
                text = "%s R%d,R%d,R%d" % (
                    {235: "MULLW", 75: "MULHW", 491: "DIVW",
                     459: "DIVWU"}[xo], rd, ra, rb)
            elif xo in (28, 316, 476, 124, 60, 412, 284):
                rs = (w >> 21) & 31
                text = "%s R%d,R%d,R%d" % (
                    {28: "AND", 316: "XOR", 476: "NAND", 124: "NOR",
                     60: "ANDC", 412: "ORC", 284: "EQV"}[xo],
                    ra, rs, rb)
            elif xo == 444:
                rs = (w >> 21) & 31
                text = "MR R%d,R%d" % (ra, rb) if rs == rb else \
                    "OR R%d,R%d,R%d" % (ra, rs, rb)
            elif xo in (24, 536, 792):
                rs = (w >> 21) & 31
                text = "%s R%d,R%d,R%d" % (
                    {24: "SLW", 536: "SRW", 792: "SRAW"}[xo],
                    ra, rs, rb)
            elif xo == 824:
                text = "SRAWI R%d,R%d,%d" % (
                    ra, (w >> 21) & 31, (w >> 11) & 31)
            elif xo == 339:
                spr = ((w >> 16) & 0x1F) | (((w >> 11) & 0x1F) << 5)
                text = "%s R%d" % (
                    "MFLR" if spr == 8 else "MFCTR", rd)
            elif xo == 467:
                spr = ((w >> 16) & 0x1F) | (((w >> 11) & 0x1F) << 5)
                text = "%s R%d" % (
                    "MTLR" if spr == 8 else "MTCTR", (w >> 21) & 31)
            elif xo == 0:
                text = "CMPW R%d,R%d" % ((w >> 16) & 31, (w >> 11) & 31)
            elif xo == 32:
                text = "CMPL R%d,R%d" % ((w >> 16) & 31, (w >> 11) & 31)
            else:
                text = ".word $%08X" % w
        else:
            text = ".word $%08X" % w
        out.append((pc, raw, text))
        pc = (pc + 4) & 0xFFFF
    return out


def _d8051(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    from .m8051 import _BIT as _BITS
    from .m8051 import _SFR as _SFRS

    sfr_inv = {v: k for k, v in _SFRS.items()}
    bit_inv = {v: k for k, v in _BITS.items()}

    def dname(addr: int) -> str:
        if addr in sfr_inv:
            return sfr_inv[addr]
        return "$%02X" % addr

    def bname(addr: int) -> str:
        if addr in bit_inv:
            return bit_inv[addr]
        if addr >= 0x80 and (addr & 0xF8) in sfr_inv:
            return "%s.%d" % (sfr_inv[addr & 0xF8], addr & 7)
        return "$%02X" % addr

    out = []
    pc = start & 0xFFFF
    alu_table = {0x24: "ADD", 0x34: "ADDC", 0x94: "SUBB",
                 0x54: "ANL", 0x44: "ORL", 0x64: "XRL"}
    for _ in range(count):
        op = mem[pc]
        raw = [op]
        p = (pc + 1) & 0xFFFF
        text = None
        if op == 0x00:
            text = "NOP"
        elif op == 0x22:
            text = "RET"
        elif op == 0x32:
            text = "RETI"
        elif op == 0x73:
            text = "JMP @A+DPTR"
        elif op == 0x74:
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "MOV A,#$%02X" % v
        elif 0x78 <= op <= 0x7F:
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "MOV R%d,#$%02X" % (op & 7, v)
        elif 0xE8 <= op <= 0xEF:
            text = "MOV A,R%d" % (op & 7)
        elif op == 0xE5:
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "MOV A,%s" % dname(v)
        elif op == 0xF5:
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "MOV %s,A" % dname(v)
        elif op == 0x75:
            dst = mem[p]; val = mem[(p + 1) & 0xFFFF]
            raw += [dst, val]; p = (p + 2) & 0xFFFF
            text = "MOV %s,#$%02X" % (dname(dst), val)
        elif op in (0xE6, 0xE7):
            text = "MOV A,@R%d" % (op & 1)
        elif op in (0xF6, 0xF7):
            text = "MOV @R%d,A" % (op & 1)
        elif 0xF8 <= op <= 0xFF:
            text = "MOV R%d,A" % (op & 7)
        elif op == 0x85:
            src = mem[p]; dst = mem[(p + 1) & 0xFFFF]
            raw += [src, dst]; p = (p + 2) & 0xFFFF
            text = "MOV %s,%s" % (dname(dst), dname(src))
        elif 0x88 <= op <= 0x8F:
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "MOV %s,R%d" % (dname(v), op & 7)
        elif op in (0x86, 0x87):
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "MOV %s,@R%d" % (dname(v), op & 1)
        elif 0xA8 <= op <= 0xAF:
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "MOV R%d,%s" % (op & 7, dname(v))
        elif op in (0xA6, 0xA7):
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "MOV @R%d,%s" % (op & 1, dname(v))
        elif 0x76 <= op <= 0x77 and op not in (0x80,):
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "MOV @R%d,#$%02X" % (op & 1, v)
        elif op == 0x90:
            v = (mem[p] << 8) | mem[(p + 1) & 0xFFFF]
            raw += [mem[p], mem[(p + 1) & 0xFFFF]]; p = (p + 2) & 0xFFFF
            text = "MOV DPTR,#$%04X" % v
        elif op in (0xE0, 0xF0):
            text = "MOVX A,@DPTR" if op == 0xE0 else "MOVX @DPTR,A"
        elif op == 0x05:
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "INC %s" % dname(v)
        elif op == 0x15:
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "DEC %s" % dname(v)
        elif op in (0x42, 0x43, 0x52, 0x53, 0x62, 0x63):
            addr = mem[p]; raw.append(addr); p = (p + 1) & 0xFFFF
            mn = {0x42: "ORL", 0x43: "ORL", 0x52: "ANL",
                  0x53: "ANL", 0x62: "XRL", 0x63: "XRL"}[op]
            if op & 1:
                v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
                text = "%s %s,#$%02X" % (mn, dname(addr), v)
            else:
                text = "%s %s,A" % (mn, dname(addr))
        elif op in alu_table or 0x24 <= op <= 0x2F or \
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
                v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
                text = "%s A,#$%02X" % (name, v)
            elif offset == 1:
                v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
                text = "%s A,%s" % (name, dname(v))
            elif offset in (2, 3):
                text = "%s A,@R%d" % (name, offset & 1)
            else:
                text = "%s A,R%d" % (name, offset - 4)
        elif op in (0x06, 0x07, 0x16, 0x17):
            text = "%s @R%d" % ("INC" if op < 0x10 else "DEC", op & 1)
        elif op == 0xA3:
            text = "INC DPTR"
        elif op == 0xA4:
            text = "MUL AB"
        elif op == 0x84:
            text = "DIV AB"
        elif op == 0xD4:
            text = "DA A"
        elif op == 0x33:
            text = "RLC A"
        elif op == 0x13:
            text = "RRC A"
        elif op in (0x10, 0x20, 0x30):
            b = mem[p]; off = mem[(p + 1) & 0xFFFF]
            raw += [b, off]; p = (p + 2) & 0xFFFF
            if off & 0x80:
                off -= 256
            text = "%s %s,$%04X" % (
                {0x10: "JBC", 0x20: "JB", 0x30: "JNB"}[op],
                bname(b), (p + off) & 0xFFFF)
        elif op in (0x82, 0xB0, 0x72, 0xA0):
            b = mem[p]; raw.append(b); p = (p + 1) & 0xFFFF
            name = "ANL" if op in (0x82, 0xB0) else "ORL"
            mark = "/" if op in (0xB0, 0xA0) else ""
            text = "%s C,%s%s" % (name, mark, bname(b))
        elif op == 0xA2:
            b = mem[p]; raw.append(b); p = (p + 1) & 0xFFFF
            text = "MOV C,%s" % bname(b)
        elif op == 0x92:
            b = mem[p]; raw.append(b); p = (p + 1) & 0xFFFF
            text = "MOV %s,C" % bname(b)
        elif op == 0xB2:
            b = mem[p]; raw.append(b); p = (p + 1) & 0xFFFF
            text = "CPL %s" % bname(b)
        elif op == 0xC2:
            b = mem[p]; raw.append(b); p = (p + 1) & 0xFFFF
            text = "CLR %s" % bname(b)
        elif op == 0xD2:
            b = mem[p]; raw.append(b); p = (p + 1) & 0xFFFF
            text = "SETB %s" % bname(b)
        elif op == 0xC3:
            text = "CLR C"
        elif op == 0xB3:
            text = "CPL C"
        elif op == 0xD3:
            text = "SETB C"
        elif 0xC8 <= op <= 0xCF:
            text = "XCH A,R%d" % (op & 7)
        elif op in (0xC6, 0xC7):
            text = "XCH A,@R%d" % (op & 1)
        elif op == 0xC5:
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "XCH A,%s" % dname(v)
        elif op in (0xD6, 0xD7):
            text = "XCHD A,@R%d" % (op & 1)
        elif op == 0x93:
            text = "MOVC A,@A+DPTR"
        elif op == 0x83:
            text = "MOVC A,@A+PC"
        elif op in (0xE2, 0xE3):
            text = "MOVX A,@R%d" % (op & 1)
        elif op in (0xF2, 0xF3):
            text = "MOVX @R%d,A" % (op & 1)
        elif op in (0x04, 0x14):
            text = "INC A" if op == 0x04 else "DEC A"
        elif 0x08 <= op <= 0x0F:
            text = "INC R%d" % (op & 7)
        elif 0x18 <= op <= 0x1F:
            text = "DEC R%d" % (op & 7)
        elif op in (0xE4, 0xF4, 0x23, 0x03, 0xC4):
            text = {0xE4: "CLR A", 0xF4: "CPL A", 0x23: "RL A",
                    0x03: "RR A", 0xC4: "SWAP A"}[op]
        elif (op & 0x1F) == 0x01:
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            target = (pc & 0xF800) | ((op & 0xE0) << 3) | v
            text = "AJMP $%04X" % target
        elif (op & 0x1F) == 0x11:
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            target = (pc & 0xF800) | ((op & 0xE0) << 3) | v
            text = "ACALL $%04X" % target
        elif op in (0x02, 0x12):
            v = (mem[p] << 8) | mem[(p + 1) & 0xFFFF]
            raw += [mem[p], mem[(p + 1) & 0xFFFF]]; p = (p + 2) & 0xFFFF
            text = ("LJMP" if op == 0x02 else "LCALL") + " $%04X" % v
        elif op in (0x80, 0x60, 0x70, 0x40, 0x50):
            off = mem[p]; raw.append(off); p = (p + 1) & 0xFFFF
            if off & 0x80:
                off -= 256
            text = "%s $%04X" % ({0x80: "SJMP", 0x60: "JZ", 0x70: "JNZ",
                                  0x40: "JC", 0x50: "JNC"}[op],
                                 (p + off) & 0xFFFF)
        elif op == 0xB4:
            v = mem[p]; off = mem[(p + 1) & 0xFFFF]
            raw += [v, off]; p = (p + 2) & 0xFFFF
            if off & 0x80:
                off -= 256
            text = "CJNE A,#$%02X,$%04X" % (v, (p + off) & 0xFFFF)
        elif op == 0xB5:
            v = mem[p]; off = mem[(p + 1) & 0xFFFF]
            raw += [v, off]; p = (p + 2) & 0xFFFF
            if off & 0x80:
                off -= 256
            text = "CJNE A,%s,$%04X" % (dname(v), (p + off) & 0xFFFF)
        elif op in (0xB6, 0xB7) or 0xB8 <= op <= 0xBF:
            v = mem[p]; off = mem[(p + 1) & 0xFFFF]
            raw += [v, off]; p = (p + 2) & 0xFFFF
            if off & 0x80:
                off -= 256
            operand = ("@R%d" % (op & 1)) if op < 0xB8 else ("R%d" % (op & 7))
            text = "CJNE %s,#$%02X,$%04X" % (operand, v, (p + off) & 0xFFFF)
        elif 0xD8 <= op <= 0xDF:
            off = mem[p]; raw.append(off); p = (p + 1) & 0xFFFF
            if off & 0x80:
                off -= 256
            text = "DJNZ R%d,$%04X" % (op & 7, (p + off) & 0xFFFF)
        elif op == 0xD5:
            v = mem[p]; off = mem[(p + 1) & 0xFFFF]
            raw += [v, off]; p = (p + 2) & 0xFFFF
            if off & 0x80:
                off -= 256
            text = "DJNZ %s,$%04X" % (dname(v), (p + off) & 0xFFFF)
        elif op in (0xC0, 0xD0):
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = ("PUSH " if op == 0xC0 else "POP ") + dname(v)
        if text is None:
            out.append((pc, bytes([op]), ".byte $%02X" % op))
            pc = (pc + 1) & 0xFFFF
            continue
        out.append((pc, bytes(raw), text))
        pc = p
    return out


def _dpdp11(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF

    def readw(addr: int) -> int:
        return _read(mem, addr, 2, "little")

    def ea(mode: int, reg: int, at: int) -> tuple[str, int]:
        if mode == 0:
            return "R%d" % reg, 0
        if mode == 1:
            return "(R%d)" % reg, 0
        if mode == 2:
            if reg == 7:
                return "#$%04X" % readw(at), 2
            return "(R%d)+" % reg, 0
        if mode == 3:
            if reg == 7:
                return "@#$%04X" % readw(at), 2
            return "@(R%d)+" % reg, 0
        if mode == 4:
            return "-(R%d)" % reg, 0
        if mode == 5:
            return "@-(R%d)" % reg, 0
        if mode == 6:
            v = readw(at)
            if v & 0x8000:
                v -= 0x10000
            if reg == 7:
                return "$%04X" % ((at + 2 + v) & 0xFFFF), 2
            return "%d(R%d)" % (v, reg), 2
        return "@#$%04X" % readw(at), 2

    for _ in range(count):
        w = readw(pc)
        raw = w.to_bytes(2, "little")
        p = (pc + 2) & 0xFFFF
        if w == 0:
            text = "HALT"
        elif w == 0x00A0:
            text = "NOP"
        elif (w & 0xFF00) in _PDP_BRANCH_INV:
            mn = _PDP_BRANCH_INV[w & 0xFF00]
            off = w & 0xFF
            if off & 0x80:
                off -= 256
            text = "%s $%04X" % (mn, (pc + 2 + off * 2) & 0xFFFF)
        elif (w & 0xFFF8) == 0x0080:
            text = "RTS R%d" % (w & 7)
        elif (w & 0xFFC0) == 0x0040:
            dst, _ = ea((w >> 3) & 7, w & 7, p)
            text = "JMP " + dst
        elif (w & 0xFE00) == 0x0800:
            reg = (w >> 6) & 7
            dst, _ = ea((w >> 3) & 7, w & 7, p)
            text = "JSR R%d,%s" % (reg, dst)
        elif (w & 0xFF00) == 0x7E00:
            reg = (w >> 6) & 7; off = w & 0x3F
            if off & 0x20:
                off -= 0x40
            text = "SOB R%d,$%04X" % (reg, (pc + 2 + off * 2) & 0xFFFF)
        elif (w & 0xF000) in (0x1000, 0x2000, 0x3000, 0x4000,
                              0x5000, 0x6000, 0xE000):
            mn = {0x1000: "MOV", 0x2000: "CMP", 0x3000: "BIT",
                  0x4000: "BIC", 0x5000: "BIS", 0x6000: "ADD",
                  0xE000: "SUB"}[w & 0xF000]
            src, slen = ea((w >> 9) & 7, (w >> 6) & 7, p)
            dst, dlen = ea((w >> 3) & 7, w & 7, p + slen)
            text = "%s %s,%s" % (mn, src, dst)
            p = p + slen + dlen
        elif (w & 0xFF00) in (0x0A00, 0x0A40, 0x0A80, 0x0AC0,
                              0x0B00, 0x0BC0):
            mn = {0x0A00: "CLR", 0x0A40: "COM", 0x0A80: "INC",
                  0x0AC0: "DEC", 0x0B00: "NEG", 0x0BC0: "TST"}[w & 0xFF00]
            dst, dlen = ea((w >> 3) & 7, w & 7, p)
            text = "%s %s" % (mn, dst)
            p = p + dlen
        else:
            out.append((pc, bytes(raw), ".word $%04X" % w))
            pc = (pc + 2) & 0xFFFF
            continue
        out.append((pc, bytes(raw) + bytes(mem[(pc + 2 + i) & 0xFFFF]
                                           for i in range(p - (pc + 2))), text))
        pc = p
    return out


def _dsh2(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF
    for _ in range(count):
        w = _read(mem, pc, 2)
        raw = w.to_bytes(2, "little")
        n = (w >> 8) & 0xF; m = (w >> 4) & 0xF
        if w == 0x0009:
            text = "NOP"
        elif w == 0x001B:
            text = "SLEEP"
        elif w == 0x0019:
            text = "DIV0U"
        elif (w & 0xF00F) == 0x2007:
            text = "DIV0S R%d,R%d" % (m, n)
        elif (w & 0xF00F) == 0x3004:
            text = "DIV1 R%d,R%d" % (m, n)
        elif (w & 0xF00F) == 0x300D:
            text = "DMULS.L R%d,R%d" % (m, n)
        elif (w & 0xF00F) == 0x3005:
            text = "DMULU.L R%d,R%d" % (m, n)
        elif (w & 0xF00F) == 0x000F:
            text = "MAC.L @R%d+,@R%d+" % (m, n)
        elif (w & 0xF00F) == 0x400F:
            text = "MAC.W @R%d+,@R%d+" % (m, n)
        elif w == 0x0048:
            text = "CLRS"
        elif w == 0x0058:
            text = "SETS"
        elif (w & 0xF0FF) in (0x0002, 0x0012, 0x0022, 0x0032, 0x0042):
            text = "STC %s,R%d" % ({0x0002: "SR", 0x0012: "GBR",
                                     0x0022: "VBR", 0x0032: "SSR",
                                     0x0042: "SPC"}[w & 0xF0FF], n)
        elif (w & 0xF0FF) in (0x4003, 0x4013, 0x4023, 0x4033, 0x4043):
            text = "STC.L %s,@-R%d" % ({0x4003: "SR", 0x4013: "GBR",
                                          0x4023: "VBR", 0x4033: "SSR",
                                          0x4043: "SPC"}[w & 0xF0FF], n)
        elif (w & 0xF0FF) in (0x400E, 0x401E, 0x402E, 0x403E, 0x404E):
            text = "LDC R%d,%s" % (n, {0x400E: "SR", 0x401E: "GBR",
                                        0x402E: "VBR", 0x403E: "SSR",
                                        0x404E: "SPC"}[w & 0xF0FF])
        elif (w & 0xF0FF) in (0x4007, 0x4017, 0x4027, 0x4037, 0x4047):
            text = "LDC.L @R%d+,%s" % (n, {0x4007: "SR", 0x4017: "GBR",
                                            0x4027: "VBR", 0x4037: "SSR",
                                            0x4047: "SPC"}[w & 0xF0FF])
        elif (w & 0xF0FF) == 0x401B:
            text = "TAS.B @R%d" % n
        elif w == 0x0028:
            text = "CLRMAC"
        elif (w & 0xF00F) == 0x0007:
            text = "MUL.L R%d,R%d" % (m, n)
        elif (w & 0xF00F) == 0x200F:
            text = "MULS.W R%d,R%d" % (m, n)
        elif (w & 0xF00F) == 0x200E:
            text = "MULU.W R%d,R%d" % (m, n)
        elif (w & 0xF0FF) in (0x000A, 0x001A, 0x002A):
            text = "STS %s,R%d" % ({0x000A: "MACH", 0x001A: "MACL",
                                     0x002A: "PR"}[w & 0xF0FF], n)
        elif (w & 0xF0FF) in (0x400A, 0x401A, 0x402A):
            text = "LDS R%d,%s" % (n, {0x400A: "MACH", 0x401A: "MACL",
                                        0x402A: "PR"}[w & 0xF0FF])
        elif (w & 0xF0FF) in (0x4002, 0x4012, 0x4022):
            text = "STS.L %s,@-R%d" % ({0x4002: "MACH", 0x4012: "MACL",
                                         0x4022: "PR"}[w & 0xF0FF], n)
        elif (w & 0xF0FF) in (0x4006, 0x4016, 0x4026):
            text = "LDS.L @R%d+,%s" % (n, {0x4006: "MACH", 0x4016: "MACL",
                                           0x4026: "PR"}[w & 0xF0FF])
        elif w == 0x000B:
            text = "RTS"
        elif (w & 0xF00F) == 0x6003:
            text = "MOV R%d,R%d" % (m, n)
        elif (w & 0xF000) == 0xE000:
            text = "MOV #$%02X,R%d" % (w & 0xFF, n)
        elif (w & 0xF00F) == 0x300C:
            text = "ADD R%d,R%d" % (m, n)
        elif (w & 0xF000) == 0x7000:
            text = "ADD R%d,#$%02X" % (n, w & 0xFF)
        elif (w & 0xF00F) == 0x3008:
            text = "SUB R%d,R%d" % (m, n)
        elif (w & 0xF00F) in (0x3000, 0x3003, 0x3007):
            mn = {0x3000: "CMP/EQ", 0x3003: "CMP/GE",
                  0x3007: "CMP/GT"}[w & 0xF00F]
            text = "%s R%d,R%d" % (mn, m, n)
        elif (w & 0xFF00) in (0x8900, 0x8B00):
            off = w & 0xFF
            if off & 0x80:
                off -= 0x100
            text = ("BT" if (w & 0xFF00) == 0x8900 else "BF") +                 " $%04X" % ((pc + 4 + off * 2) & 0xFFFF)
        elif (w & 0xF000) in (0xA000, 0xB000):
            off = w & 0xFFF
            if off & 0x800:
                off -= 0x1000
            text = ("BSR" if (w & 0xF000) == 0xB000 else "BRA") +                 " $%04X" % ((pc + 4 + off * 2) & 0xFFFF)
        elif (w & 0xF0FF) == 0x402B:
            text = "JMP @R%d" % n
        elif (w & 0xF0FF) == 0x400B:
            text = "JSR @R%d" % n
        elif (w & 0xF00F) in (0x0004, 0x0005, 0x0006):
            size = {0x0004: "B", 0x0005: "W", 0x0006: "L"}[w & 0xF00F]
            text = "MOV.%s R%d,@(R0,R%d)" % (size, m, n)
        elif (w & 0xF00F) in (0x000C, 0x000D, 0x000E):
            size = {0x000C: "B", 0x000D: "W", 0x000E: "L"}[w & 0xF00F]
            text = "MOV.%s @(R0,R%d),R%d" % (size, m, n)
        elif (w & 0xF00F) in (0x6004, 0x6005, 0x6006):
            size = {0x6004: "B", 0x6005: "W", 0x6006: "L"}[w & 0xF00F]
            text = "MOV.%s @R%d+,R%d" % (size, m, n)
        elif (w & 0xF00F) in (0x2004, 0x2005, 0x2006):
            size = {0x2004: "B", 0x2005: "W", 0x2006: "L"}[w & 0xF00F]
            text = "MOV.%s R%d,@-R%d" % (size, m, n)
        elif (w & 0xFF00) in (0x8000, 0x8100):
            size = "W" if (w & 0x0100) else "B"
            disp = (w & 0xF) * (2 if size == "W" else 1)
            text = "MOV.%s R0,@(%d,R%d)" % (size, disp, (w >> 4) & 0xF)
        elif (w & 0xFF00) in (0x8400, 0x8500):
            size = "W" if (w & 0x0100) else "B"
            disp = (w & 0xF) * (2 if size == "W" else 1)
            text = "MOV.%s @(%d,R%d),R0" % (size, disp, (w >> 4) & 0xF)
        elif (w & 0xF000) == 0x9000:
            target = (pc + 4 + (w & 0xFF) * 2) & 0xFFFF
            text = "MOV.W @($%04X,PC),R%d" % (target, (w >> 8) & 0xF)
        elif (w & 0xFF00) in (0xC000, 0xC100, 0xC200):
            size = {0xC000: "B", 0xC100: "W", 0xC200: "L"}[w & 0xFF00]
            scale = {"B": 1, "W": 2, "L": 4}[size]
            text = "MOV.%s R0,@(%d,GBR)" % (size, (w & 0xFF) * scale)
        elif (w & 0xFF00) in (0xC400, 0xC500, 0xC600):
            size = {0xC400: "B", 0xC500: "W", 0xC600: "L"}[w & 0xFF00]
            scale = {"B": 1, "W": 2, "L": 4}[size]
            text = "MOV.%s @(%d,GBR),R0" % (size, (w & 0xFF) * scale)
        elif (w & 0xFF00) == 0xC700:
            target = (((pc + 4) & 0xFFFFFFFC) + (w & 0xFF) * 4) & 0xFFFF
            text = "MOVA @($%04X,PC),R0" % target
        elif (w & 0xF000) == 0x5000:
            text = "MOV.L @(%d,R%d),R%d" % ((w & 0xF) * 4, m, n)
        elif (w & 0xF000) == 0x1000:
            text = "MOV.L R%d,@(%d,R%d)" % (m, (w & 0xF) * 4, n)
        elif (w & 0xF000) == 0xD000:
            target = (((pc + 4) & 0xFFFFFFFC) + (w & 0xFF) * 4) & 0xFFFF
            text = "MOV.L @($%04X,PC),R%d" % (target, n)
        elif (w & 0xF00F) in (0x6000, 0x6001, 0x6002):
            mn = {0x6000: "MOV.B", 0x6001: "MOV.W", 0x6002: "MOV.L"}[w & 0xF00F]
            text = "%s @R%d,R%d" % (mn, m, n)
        elif (w & 0xF00F) in (0x2000, 0x2001, 0x2002):
            mn = {0x2000: "MOV.B", 0x2001: "MOV.W", 0x2002: "MOV.L"}[w & 0xF00F]
            text = "%s R%d,@R%d" % (mn, m, n)
        elif (w & 0xF0FF) in (0x4000, 0x4001, 0x4021, 0x4024, 0x4025,
                               0x4004, 0x4005, 0x4008, 0x4009, 0x4018,
                               0x4019, 0x4028, 0x4029):
            text = {0x4000: "SHLL", 0x4001: "SHLR", 0x4021: "SHAR",
                    0x4024: "ROTCL", 0x4025: "ROTCR", 0x4004: "ROTL",
                    0x4005: "ROTR", 0x4008: "SHLL2", 0x4009: "SHLR2",
                    0x4018: "SHLL8", 0x4019: "SHLR8", 0x4028: "SHLL16",
                    0x4029: "SHLR16"}[w & 0xF0FF] + " R%d" % n
        elif (w & 0xF0FF) in (0x4011, 0x4015):
            text = "%s R%d" % ("CMP/PZ" if (w & 0xF0FF) == 0x4011
                               else "CMP/PL", n)
        elif (w & 0xF00F) in (0x3002, 0x3006):
            text = "%s R%d,R%d" % ("CMP/HS" if (w & 0xF00F) == 0x3002
                                   else "CMP/HI", m, n)
        elif w == 0x002B:
            text = "RTE"
        elif (w & 0xFF00) == 0xC300:
            text = "TRAPA #%d" % (w & 0xFF)
        elif (w & 0xF0FF) in (0x0023, 0x0003):
            text = "%s R%d" % ("BRAF" if (w & 0xF0FF) == 0x0023
                               else "BSRF", n)
        elif (w & 0xFF00) in (0xCC00, 0xCD00, 0xCE00, 0xCF00):
            text = "%s #$%02X,@(R0,GBR)" % (
                {0xCC00: "TST.B", 0xCD00: "AND.B", 0xCE00: "OR.B",
                 0xCF00: "XOR.B"}[w & 0xFF00], w & 0xFF)
        elif (w & 0xF00F) == 0x2008:
            text = "TST R%d,R%d" % (m, n)
        else:
            out.append((pc, bytes(raw), ".word $%04X" % w))
            pc = (pc + 2) & 0xFFFF
            continue
        out.append((pc, bytes(raw), text))
        pc = (pc + 2) & 0xFFFF
    return out


def _dsparc(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    out = []
    pc = start & 0xFFFF
    for _ in range(count):
        w = _read(mem, pc, 4, "big")
        raw = w.to_bytes(4, "big")
        op = w >> 30
        if w == 0x01000000:
            text = "NOP"
        elif op == 1:
            off = w & 0x3FFFFFFF
            if off & 0x20000000:
                off -= 0x40000000
            text = "CALL $%04X" % ((pc + (off << 2)) & 0xFFFF)
        elif op == 0 and (w & 0x01C00000) == 0x01000000:
            rd = (w >> 25) & 0x1F
            text = "SETHI $%X,R%d" % (w & 0x3FFFFF, rd)
        elif op == 0:
            cond = (w >> 25) & 0xF
            off = w & 0x3FFFFF
            if off & 0x200000:
                off -= 0x400000
            mn = _SPARC_BRANCH_INV.get(cond, "Bcc")
            text = "%s $%04X" % (mn, (pc + (off << 2)) & 0xFFFF)
        elif op == 2:
            rd = (w >> 25) & 0x1F; op3 = (w >> 19) & 0x3F
            rs1 = (w >> 14) & 0x1F
            second = (w & 0x1FFF) if w & (1 << 13) else _SPARC_INV[w & 0x1F]
            if op3 == 0x38:
                if rd == 0 and rs1 == 15 and (w & 0x1FFF) == 8:
                    text = "RET"
                else:
                    text = "JMPL [R%d+%s],R%d" % (rs1, second, rd)
            elif op3 in (0x00, 0x04):
                mn = "ADD" if op3 == 0 else "SUB"
                text = "%s R%d,%s,R%d" % (mn, rs1, second, rd)
            elif op3 == 0x01:
                text = "AND R%d,%s,R%d" % (rs1, second, rd)
            elif op3 == 0x02:
                text = "OR R%d,%s,R%d" % (rs1, second, rd)
            elif op3 == 0x03:
                text = "XOR R%d,%s,R%d" % (rs1, second, rd)
            elif op3 in (0x25, 0x26, 0x27):
                mn = {0x25: "SLL", 0x26: "SRL", 0x27: "SRA"}[op3]
                text = "%s R%d,%s,R%d" % (mn, rs1, second, rd)
            elif op3 == 0x14:
                text = "CMP R%d,%s" % (rs1, second)
            else:
                text = ".word $%08X" % w
        elif op == 3:
            rd = (w >> 25) & 0x1F; op3 = (w >> 19) & 0x3F
            rs1 = (w >> 14) & 0x1F
            off = w & 0x1FFF
            if off & 0x1000:
                off -= 0x2000
            text = ("LD [R%d+%d],R%d" if op3 == 0 else
                    "ST R%d,[R%d+%d]") % ((rs1, off, rd) if op3 == 0
                                          else (rd, rs1, off))
        else:
            text = ".word $%08X" % w
        out.append((pc, raw, text))
        pc = (pc + 4) & 0xFFFF
    return out


def _d8080(mem: bytearray, start: int, count: int
          ) -> list[tuple[int, bytes, str]]:
    r8: list[str | None] = [None] * 8
    for name, idx in _I8080_R8.items():
        r8[idx] = name
    rp = ["B", "D", "H", "SP"]
    implied = {v: k for k, v in _I8080_IMPLIED.items()}
    alu = {}
    for name, base in _I8080_ALU.items():
        alu[base] = name
    alu_imm = {v: k for k, v in _I8080_ALU_IMM.items()}
    jcc = {v: k for k, v in _I8080_JCC.items()}
    ccc = {v: k for k, v in _I8080_CCC.items()}
    rcc = {v: k for k, v in _I8080_RCC.items()}
    out = []
    pc = start & 0xFFFF
    for _ in range(count):
        op = mem[pc]
        raw = [op]
        p = (pc + 1) & 0xFFFF
        if op in implied:
            text = implied[op]
        elif 0x40 <= op <= 0x7F:
            text = "MOV %s,%s" % (r8[(op >> 3) & 7], r8[op & 7])
        elif (op & 0xC7) == 0x06:
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "MVI %s,#$%02X" % (r8[(op >> 3) & 7], v)
        elif (op & 0xCF) == 0x01:
            v = mem[p] | (mem[(p + 1) & 0xFFFF] << 8)
            raw += [mem[p], mem[(p + 1) & 0xFFFF]]; p = (p + 2) & 0xFFFF
            text = "LXI %s,#$%04X" % (rp[(op >> 4) & 3], v)
        elif op in (0x3A, 0x32, 0x2A, 0x22):
            v = mem[p] | (mem[(p + 1) & 0xFFFF] << 8)
            raw += [mem[p], mem[(p + 1) & 0xFFFF]]; p = (p + 2) & 0xFFFF
            text = "%s $%04X" % ({0x3A: "LDA", 0x32: "STA",
                                  0x2A: "LHLD", 0x22: "SHLD"}[op], v)
        elif op in (0x0A, 0x1A, 0x02, 0x12):
            text = "%s %s" % (("LDAX" if op in (0x0A, 0x1A) else "STAX"),
                              rp[(op >> 4) & 1])
        elif 0x80 <= op <= 0xBF and (op & 7) != 6:
            text = "%s %s" % (alu[op & 0xF8], r8[op & 7])
        elif op in alu_imm:
            v = mem[p]; raw.append(v); p = (p + 1) & 0xFFFF
            text = "%s #$%02X" % (alu_imm[op], v)
        elif (op & 0xC7) in (0x04, 0x05):
            mn = "INR" if (op & 0xC7) == 0x04 else "DCR"
            text = "%s %s" % (mn, r8[(op >> 3) & 7])
        elif (op & 0xCF) in (0x03, 0x0B, 0x09):
            mn = {0x03: "INX", 0x0B: "DCX", 0x09: "DAD"}[(op & 0xCF)]
            text = "%s %s" % (mn, rp[(op >> 4) & 3])
        elif (op & 0xC7) == 0xC2 or (op & 0xC7) == 0xC4 or \
                (op & 0xC7) == 0xC0:
            cc = (op >> 3) & 7
            if (op & 0xC7) == 0xC0:
                text = rcc[cc]
            else:
                v = mem[p] | (mem[(p + 1) & 0xFFFF] << 8)
                raw += [mem[p], mem[(p + 1) & 0xFFFF]]
                p = (p + 2) & 0xFFFF
                text = "%s $%04X" % (
                    jcc[cc] if (op & 0xC7) == 0xC2 else ccc[cc], v)
        elif op in (0xC3, 0xCD):
            v = mem[p] | (mem[(p + 1) & 0xFFFF] << 8)
            raw += [mem[p], mem[(p + 1) & 0xFFFF]]; p = (p + 2) & 0xFFFF
            text = ("JMP" if op == 0xC3 else "CALL") + " $%04X" % v
        elif op == 0xC9:
            text = "RET"
        elif (op & 0xCF) in (0xC5, 0xC1):
            mn = "PUSH" if (op & 0xCF) == 0xC5 else "POP"
            text = "%s %s" % (mn, ["B", "D", "H", "PSW"][(op >> 4) & 3])
        elif (op & 0xC7) == 0xC7:
            text = "RST %d" % ((op >> 3) & 7)
        else:
            out.append((pc, bytes([op]), ".byte $%02X" % op))
            pc = (pc + 1) & 0xFFFF
            continue
        out.append((pc, bytes(raw), text))
        pc = p
    return out


def disassemble(cpu: str, mem: bytearray, start: int,
                count: int = 16) -> list[tuple[int, bytes, str]]:
    """Disassemble ``count`` instructions from ``start``.

    Returns ``(address, raw_bytes, text)`` tuples.  Families without a
    decoder fall back to one ``.byte`` row per byte.
    """
    from . import normalize_cpu
    from .m68k import m68k_variant

    raw = cpu
    cpu = normalize_cpu(cpu)
    if cpu == "6502":
        return _d6502(mem, start, count, _R6502)
    if cpu == "65C02":
        return _d6502(mem, start, count, _R65C02)
    if cpu == "65816":
        return _d65816(mem, start, count)
    if cpu == "6800":
        return _dm6800(mem, start, count)
    if cpu == "6809":
        return _dm6809(mem, start, count)
    if cpu == "68000":
        _model, copro = m68k_variant(raw)
        return _dis68k(mem, start, count, copro)
    if cpu == "Z80":
        return _dz80(mem, start, count)
    if cpu == "RISCV":
        return _driscv(mem, start, count)
    if cpu == "MIPS":
        return _dmips(mem, start, count)
    if cpu == "8086":
        return _dis8086(mem, start, count)
    if cpu == "8080":
        return _d8080(mem, start, count)
    if cpu == "THUMB":
        return _dthumb(mem, start, count)
    if cpu == "AVR":
        return _davr(mem, start, count)
    if cpu == "Z8000":
        return _dz8000(mem, start, count)
    if cpu == "88000":
        return _dm88k(mem, start, count)
    if cpu == "PowerPC":
        return _dppc(mem, start, count)
    if cpu == "8051":
        return _d8051(mem, start, count)
    if cpu == "PDP11":
        return _dpdp11(mem, start, count)
    if cpu == "SH2":
        return _dsh2(mem, start, count)
    if cpu == "SPARC":
        return _dsparc(mem, start, count)
    if cpu in ("ARMv1", "ARMv2", "ARMv3", "ARMv4", "ARMv5",
               "ARMv6", "ARMv7"):
        return _disarm(mem, start, count, cpu)
    if cpu == "ARMv8":
        return _disarm64(mem, start, count)
    out = []
    pc = start & 0xFFFF
    for _ in range(count):
        out.append((pc, bytes([mem[pc]]), ".byte $%02X" % mem[pc]))
        pc = (pc + 1) & 0xFFFF
    return out
