# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""16-bit x86 (8086/8088) assembler and emulator.

The emulator is the full base 8086/8088 core, adapted from the user's
Olivetti M19 implementation: real-mode segmentation, all base string,
arithmetic, stack, interrupt and control-flow instructions.  The inline
assembler remains a compact flat-memory subset with absolute ``[addr]``
operands, plus segment-register moves, strings, REP, LOOP and INT/IRET.
"""
from __future__ import annotations

import re

from .common import AsmError, Assembler, _AnyLabels, _int_value
from .x86_16_core import CPU, UnimplementedOpcode

_R16 = {"AX": 0, "CX": 1, "DX": 2, "BX": 3, "SP": 4, "BP": 5, "SI": 6, "DI": 7}
_R8 = {"AL": 0, "CL": 1, "DL": 2, "BL": 3, "AH": 4, "CH": 5, "DH": 6, "BH": 7}
_ALU_EXT = {"ADD": 0, "OR": 1, "ADC": 2, "SBB": 3,
            "AND": 4, "SUB": 5, "XOR": 6, "CMP": 7}
_ALU_RM_R = {"ADD": 0x01, "OR": 0x09, "AND": 0x21,
             "SUB": 0x29, "XOR": 0x31, "CMP": 0x39}
_CC = {"O": 0, "NO": 1, "B": 2, "C": 2, "AE": 3, "NC": 3, "E": 4, "Z": 4,
       "NE": 5, "NZ": 5, "BE": 6, "A": 7, "S": 8, "NS": 9, "P": 10,
       "NP": 11, "L": 12, "GE": 13, "LE": 14, "G": 15}
_SHIFT_EXT = {"ROL": 0, "ROR": 1, "RCL": 2, "RCR": 3,
              "SHL": 4, "SAL": 4, "SHR": 5, "SAR": 7}
_SEG_REGS = {"ES": 0, "CS": 1, "SS": 2, "DS": 3}
_X86_INHERENT = {
    "IRET": 0xCF, "INTO": 0xCE, "PUSHF": 0x9C, "POPF": 0x9D,
    "LAHF": 0x9F, "SAHF": 0x9E, "CBW": 0x98, "CWD": 0x99,
    "XLAT": 0xD7, "WAIT": 0x9B, "DAA": 0x27, "DAS": 0x2F,
    "AAA": 0x37, "AAS": 0x3F,
}
_X86_STRINGS = {
    "MOVSB": 0xA4, "MOVSW": 0xA5, "CMPSB": 0xA6, "CMPSW": 0xA7,
    "STOSB": 0xAA, "STOSW": 0xAB, "LODSB": 0xAC, "LODSW": 0xAD,
    "SCASB": 0xAE, "SCASW": 0xAF,
}
_X86_LOOPS = {"LOOPNE": 0xE0, "LOOPNZ": 0xE0, "LOOPE": 0xE1,
              "LOOPZ": 0xE1, "LOOP": 0xE2, "JCXZ": 0xE3}


def _x16(name: str) -> int:
    r = _R16.get(name.strip().upper())
    if r is None:
        raise AsmError("bad 8086 register %r" % name)
    return r


def _x8(name: str) -> int:
    r = _R8.get(name.strip().upper())
    if r is None:
        raise AsmError("bad 8086 register %r" % name)
    return r


_ALU8 = {"ADD": 0x00, "OR": 0x08, "ADC": 0x10, "SBB": 0x18,
         "AND": 0x20, "SUB": 0x28, "XOR": 0x30, "CMP": 0x38}
_EA_MODES = {
    frozenset(): (6, "DS"),
    frozenset(("BX", "SI")): (0, "DS"),
    frozenset(("BX", "DI")): (1, "DS"),
    frozenset(("BP", "SI")): (2, "SS"),
    frozenset(("BP", "DI")): (3, "SS"),
    frozenset(("SI",)): (4, "DS"),
    frozenset(("DI",)): (5, "DS"),
    frozenset(("BP",)): (6, "SS"),
    frozenset(("BX",)): (7, "DS"),
}


def _mem_operand(spec: str, labels: dict) -> tuple[
        int | None, bytes, int, int, bytes] | None:
    """Parse an 8086 memory operand into (size, prefix, mod, rm, disp)."""
    s = spec.strip()
    if "[" not in s:
        return None
    size: int | None = None
    seg: str | None = None
    while True:
        changed = False
        m = re.fullmatch(r"(BYTE|WORD)\s+PTR\s+(.*)", s, re.I)
        if m:
            size = 1 if m.group(1).upper() == "BYTE" else 2
            s = m.group(2).strip()
            changed = True
            continue
        m = re.fullmatch(r"(ES|CS|SS|DS)\s*:\s*(.*)", s, re.I)
        if m:
            seg = m.group(1).upper()
            s = m.group(2).strip()
            changed = True
            continue
        if not changed:
            break
    m = re.fullmatch(r"\[(.*)\]", s)
    if not m:
        raise AsmError("bad 8086 memory operand %r" % spec)
    inner = m.group(1).strip()
    terms = re.findall(r"[+-]?[^+-]+", inner.replace(" ", "")) or ["0"]
    regs: set[str] = set()
    disp = 0
    explicit = False
    has_label = False
    for term in terms:
        if not term:
            continue
        sign = -1 if term[0] == "-" else 1
        text = term[1:] if term[0] in "+-" else term
        text = text.strip()
        if not text:
            continue
        upper = text.upper()
        if upper in ("BX", "BP", "SI", "DI"):
            if sign < 0:
                raise AsmError("bad 8086 addressing mode")
            if upper in regs:
                raise AsmError("duplicate 8086 address register")
            regs.add(upper)
            continue
        explicit = True
        if not re.fullmatch(r"(\$[0-9A-Fa-f]+|0x[0-9A-Fa-f]+|\d+)", text):
            has_label = True
        try:
            value = _int_value(text, labels)
        except AsmError:
            value = 0
            has_label = True
        disp += sign * value
    key = frozenset(regs)
    if key not in _EA_MODES:
        raise AsmError("bad 8086 addressing mode")
    rm, _default = _EA_MODES[key]
    if not regs:
        mod, disp_bytes = 0, (disp & 0xFFFF).to_bytes(2, "little")
    elif not explicit:
        if rm == 6:
            mod, disp_bytes = 1, b"\x00"
        else:
            mod, disp_bytes = 0, b""
    elif has_label:
        mod, disp_bytes = 2, (disp & 0xFFFF).to_bytes(2, "little")
    elif -128 <= disp <= 127:
        mod, disp_bytes = 1, (disp & 0xFF).to_bytes(1, "little")
    else:
        mod, disp_bytes = 2, (disp & 0xFFFF).to_bytes(2, "little")
    prefix = b""
    if seg is not None:
        prefix = bytes([{"ES": 0x26, "CS": 0x2E,
                         "SS": 0x36, "DS": 0x3E}[seg]])
    return size, prefix, mod, rm, disp_bytes


class Asm8086(Assembler):
    def _size(self, mn: str, ops: list[str]) -> int:
        return len(self._encode(mn, ops, 0, _AnyLabels()))

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        sizing = isinstance(labels, _AnyLabels)

        def val(x: str) -> int:
            return _int_value(x, labels)

        def mem(x: str) -> tuple[int | None, bytes, int, int, bytes] | None:
            return _mem_operand(x, labels)

        def rsize(x: str) -> int | None:
            u = x.strip().upper()
            if u in _R8:
                return 1
            if u in _R16:
                return 2
            return None

        def modrm(reg: int, mo: tuple[int | None, bytes, int, int, bytes],
                  imm: bytes = b"") -> bytes:
            return mo[1] + bytes([(mo[2] << 6) | ((reg & 7) << 3) | mo[3]]) + \
                mo[4] + imm

        if mn in ("REP", "REPNE"):
            prefix = 0xF3 if mn == "REP" else 0xF2
            return bytes([prefix]) + self._encode(ops[0], [], pc + 1, labels)
        if mn in _X86_INHERENT:
            return bytes([_X86_INHERENT[mn]])
        if mn in _X86_STRINGS:
            return bytes([_X86_STRINGS[mn]])
        if mn in _X86_LOOPS:
            off = val(ops[0]) - (pc + 2)
            if not sizing and not -128 <= off <= 127:
                raise AsmError("8086 loop branch out of range")
            return bytes([_X86_LOOPS[mn], off & 0xFF])
        if mn == "INT":
            return bytes([0xCD, val(ops[0]) & 0xFF])
        if mn == "INT3":
            return b"\xCC"
        if mn in ("AAM", "AAD"):
            base = 10 if not ops else val(ops[0]) & 0xFF
            return bytes([0xD4 if mn == "AAM" else 0xD5, base])
        if mn in ("MUL", "IMUL", "DIV", "IDIV"):
            op = ops[0]
            ext = {"MUL": 4, "IMUL": 5, "DIV": 6, "IDIV": 7}[mn]
            rs = rsize(op)
            if rs == 1:
                return bytes([0xF6, 0xC0 | (ext << 3) | _x8(op)])
            if rs == 2:
                return bytes([0xF7, 0xC0 | (ext << 3) | _x16(op)])
            mo = mem(op)
            if mo:
                size = mo[0] or 2
                return mo[1] + bytes([0xF6 if size == 1 else 0xF7,
                                      (mo[2] << 6) | (ext << 3) |
                                      mo[3]]) + mo[4]
            raise AsmError("8086 MUL/DIV needs a register or memory operand")
        if mn in ("PUSH", "POP") and ops[0].upper() in _SEG_REGS:
            sr = _SEG_REGS[ops[0].upper()]
            return bytes([(0x06 if mn == "PUSH" else 0x07) | (sr << 3)])
        if mn == "MOV" and (ops[0].upper() in _SEG_REGS or
                            ops[1].upper() in _SEG_REGS):
            a, b = ops[0].upper(), ops[1].upper()
            if a in _SEG_REGS:
                sr = _SEG_REGS[a]
                if b in _R16:
                    return bytes([0x8E, 0xC0 | (sr << 3) | _x16(b)])
                mo = mem(ops[1])
                if mo:
                    return mo[1] + bytes([0x8E, (mo[2] << 6) |
                                          (sr << 3) | mo[3]]) + mo[4]
            if b in _SEG_REGS:
                sr = _SEG_REGS[b]
                if a in _R16:
                    return bytes([0x8C, 0xC0 | (sr << 3) | _x16(a)])
                mo = mem(ops[0])
                if mo:
                    return mo[1] + bytes([0x8C, (mo[2] << 6) |
                                          (sr << 3) | mo[3]]) + mo[4]
            raise AsmError("bad 8086 segment MOV")
        if mn == "NOP":
            return b"\x90"
        if mn == "HLT":
            return b"\xF4"
        if mn == "RET":
            if not ops:
                return b"\xC3"
            return b"\xC2" + (val(ops[0]) & 0xFFFF).to_bytes(2, "little")
        if mn == "RETF":
            if not ops:
                return b"\xCB"
            return b"\xCA" + (val(ops[0]) & 0xFFFF).to_bytes(2, "little")
        if mn == "CLC":
            return b"\xF8"
        if mn == "STC":
            return b"\xF9"
        if mn == "CMC":
            return b"\xF5"
        if mn == "CLI":
            return b"\xFA"
        if mn == "STI":
            return b"\xFB"
        if mn == "CLD":
            return b"\xFC"
        if mn == "STD":
            return b"\xFD"
        if mn == "XCHG":
            a, b = ops[0].upper(), ops[1].upper()
            if a == "AX" and b in _R16:
                return bytes([0x90 + _x16(ops[1])])
            if b == "AX" and a in _R16:
                return bytes([0x90 + _x16(ops[0])])
            ma, mb = mem(ops[0]), mem(ops[1])
            if ma and b in _R16:
                return ma[1] + bytes([0x87, (ma[2] << 6) |
                                      (_x16(ops[1]) << 3) | ma[3]]) + ma[4]
            if mb and a in _R16:
                return mb[1] + bytes([0x87, (mb[2] << 6) |
                                      (_x16(ops[0]) << 3) | mb[3]]) + mb[4]
            if ma and b in _R8:
                return ma[1] + bytes([0x86, (ma[2] << 6) |
                                      (_x8(ops[1]) << 3) | ma[3]]) + ma[4]
            if mb and a in _R8:
                return mb[1] + bytes([0x86, (mb[2] << 6) |
                                      (_x8(ops[0]) << 3) | mb[3]]) + mb[4]
            if a in _R16 and b in _R16:
                return bytes([0x87, 0xC0 | (_x16(ops[1]) << 3) |
                              _x16(ops[0])])
            if a in _R8 and b in _R8:
                return bytes([0x86, 0xC0 | (_x8(ops[1]) << 3) |
                              _x8(ops[0])])
            raise AsmError("bad 8086 XCHG operands")
        if mn == "LEA":
            mo = mem(ops[1])
            if not mo:
                raise AsmError("8086 LEA needs a memory operand")
            reg = _x16(ops[0])
            return mo[1] + bytes([0x8D, (mo[2] << 6) | (reg << 3) |
                                  mo[3]]) + mo[4]
        if mn == "TEST":
            dst, src = ops
            md, ms = mem(dst), mem(src)
            if src.startswith("#"):
                rs = rsize(dst)
                if dst.upper() == "AL":
                    return bytes([0xA8, val(src) & 0xFF])
                if dst.upper() == "AX":
                    return bytes([0xA9]) + (val(src) & 0xFFFF).to_bytes(
                        2, "little")
                if md:
                    size = md[0] or 2
                    imm = (val(src) & 0xFF).to_bytes(1, "little") if \
                        size == 1 else (val(src) & 0xFFFF).to_bytes(
                            2, "little")
                    return md[1] + bytes([0xF6 if size == 1 else 0xF7,
                                          (md[2] << 6) | md[3]]) + md[4] + imm
                if rs:
                    reg = _x8(dst) if rs == 1 else _x16(dst)
                    imm = (val(src) & 0xFF).to_bytes(1, "little") if                         rs == 1 else (val(src) & 0xFFFF).to_bytes(
                            2, "little")
                    return bytes([0xF6 if rs == 1 else 0xF7,
                                  0xC0 | reg]) + imm
                raise AsmError("bad 8086 TEST immediate")
            if md:
                reg = _x16(src) if src.upper() in _R16 else _x8(src)
                opcode = 0x85 if src.upper() in _R16 else 0x84
                return md[1] + bytes([opcode, (md[2] << 6) |
                                      (reg << 3) | md[3]]) + md[4]
            if ms:
                reg = _x16(dst) if dst.upper() in _R16 else _x8(dst)
                opcode = 0x85 if dst.upper() in _R16 else 0x84
                return ms[1] + bytes([opcode, (ms[2] << 6) |
                                      (reg << 3) | ms[3]]) + ms[4]
            if dst.upper() in _R16 and src.upper() in _R16:
                return bytes([0x85, 0xC0 | (_x16(src) << 3) |
                              _x16(dst)])
            if dst.upper() in _R8 and src.upper() in _R8:
                return bytes([0x84, 0xC0 | (_x8(src) << 3) | _x8(dst)])
            raise AsmError("bad 8086 TEST operands")
        if mn in _SHIFT_EXT:
            dst = ops[0]
            src = ops[1].strip() if len(ops) > 1 else "1"
            md = mem(dst)
            size = rsize(dst) or (md[0] if md else None) or 2
            ext = _SHIFT_EXT[mn]
            if src.upper() == "CL":
                opcode = 0xD2 if size == 1 else 0xD3
                extra = b""
            elif src == "1":
                opcode = 0xD0 if size == 1 else 0xD1
                extra = b""
            else:
                opcode = 0xC0 if size == 1 else 0xC1
                extra = bytes([val(src) & 0xFF])
            if md:
                return md[1] + bytes([opcode, (md[2] << 6) | (ext << 3) |
                                      md[3]]) + md[4] + extra
            reg = _x16(dst) if size == 2 else _x8(dst)
            return bytes([opcode, 0xC0 | (ext << 3) | reg]) + extra
        if mn in ("NEG", "NOT"):
            ext = 3 if mn == "NEG" else 2
            op = ops[0]
            md = mem(op)
            size = rsize(op) or (md[0] if md else None) or 2
            if md:
                return md[1] + bytes([0xF6 if size == 1 else 0xF7,
                                      (md[2] << 6) | (ext << 3) |
                                      md[3]]) + md[4]
            reg = _x16(op) if size == 2 else _x8(op)
            return bytes([0xF6 if size == 1 else 0xF7,
                          0xC0 | (ext << 3) | reg])
        if mn == "MOV":
            dst, src = ops
            md, ms = mem(dst), mem(src)
            if md and ms:
                raise AsmError("bad 8086 MOV operands")
            if md:
                size = rsize(src) or md[0] or 2
                if md[2] == 0 and md[3] == 6 and src.upper() in ("AL", "AX"):
                    addr = int.from_bytes(md[4], "little")
                    return md[1] + bytes([0xA2 if src.upper() == "AL"
                                          else 0xA3]) + \
                        addr.to_bytes(2, "little")
                if src.upper() in _R8:
                    return md[1] + bytes([0x88, (md[2] << 6) |
                                          (_x8(src) << 3) | md[3]]) + md[4]
                if src.upper() in _R16:
                    return md[1] + bytes([0x89, (md[2] << 6) |
                                          (_x16(src) << 3) | md[3]]) + md[4]
                if md[2] == 0 and md[3] == 6:
                    addr = int.from_bytes(md[4], "little")
                    if size == 1:
                        return md[1] + bytes([0xC6, 0x06]) + \
                            addr.to_bytes(2, "little") + \
                            bytes([val(src) & 0xFF])
                    return md[1] + bytes([0xC7, 0x06]) + \
                        addr.to_bytes(2, "little") + \
                        (val(src) & 0xFFFF).to_bytes(2, "little")
                if size == 1:
                    return md[1] + bytes([0xC6, (md[2] << 6) | md[3]]) + \
                        md[4] + bytes([val(src) & 0xFF])
                return md[1] + bytes([0xC7, (md[2] << 6) | md[3]]) + \
                    md[4] + (val(src) & 0xFFFF).to_bytes(2, "little")
            if ms:
                size = rsize(dst) or ms[0] or 2
                if dst.upper() in _R8:
                    return ms[1] + bytes([0x8A, (ms[2] << 6) |
                                          (_x8(dst) << 3) | ms[3]]) + ms[4]
                if dst.upper() in _R16:
                    if ms[2] == 0 and ms[3] == 6:
                        addr = int.from_bytes(ms[4], "little")
                        if dst.upper() == "AL":
                            return ms[1] + b"\xA0" + \
                                addr.to_bytes(2, "little")
                        if dst.upper() == "AX":
                            return ms[1] + b"\xA1" + \
                                addr.to_bytes(2, "little")
                    return ms[1] + bytes([0x8B, (ms[2] << 6) |
                                          (_x16(dst) << 3) | ms[3]]) + ms[4]
                raise AsmError("8086 load needs a register")
            if dst.upper() in _R16:
                rd = _x16(dst)
                if src.upper() in _R16:
                    return bytes([0x89, 0xC0 | (_x16(src) << 3) | rd])
                return bytes([0xB8 + rd]) + \
                    (val(src) & 0xFFFF).to_bytes(2, "little")
            if dst.upper() in _R8:
                rd = _x8(dst)
                if src.upper() in _R8:
                    return bytes([0x88, 0xC0 | (_x8(src) << 3) | rd])
                return bytes([0xB0 + rd, val(src) & 0xFF])
            raise AsmError("bad 8086 MOV destination")
        if mn in _ALU8:
            dst, src = ops
            md, ms = mem(dst), mem(src)
            base = _ALU8[mn]
            if md:
                if src.upper() in _R16:
                    return md[1] + bytes([base + 1, (md[2] << 6) |
                                          (_x16(src) << 3) | md[3]]) + md[4]
                if src.upper() in _R8:
                    return md[1] + bytes([base, (md[2] << 6) |
                                          (_x8(src) << 3) | md[3]]) + md[4]
                size = md[0] or 2
                imm = (val(src) & 0xFF).to_bytes(1, "little") if size == 1 \
                    else (val(src) & 0xFFFF).to_bytes(2, "little")
                return md[1] + bytes([0x80 if size == 1 else 0x81,
                                      (md[2] << 6) |
                                      (_ALU_EXT[mn] << 3) | md[3]]) + \
                    md[4] + imm
            if ms:
                if dst.upper() in _R16:
                    return ms[1] + bytes([base + 3, (ms[2] << 6) |
                                          (_x16(dst) << 3) | ms[3]]) + ms[4]
                if dst.upper() in _R8:
                    return ms[1] + bytes([base + 2, (ms[2] << 6) |
                                          (_x8(dst) << 3) | ms[3]]) + ms[4]
                raise AsmError("8086 ALU load needs a register")
            if dst.upper() in _R16 and src.upper() in _R16:
                return bytes([base + 1, 0xC0 | (_x16(src) << 3) |
                              _x16(dst)])
            if dst.upper() in _R8 and src.upper() in _R8:
                return bytes([base, 0xC0 | (_x8(src) << 3) | _x8(dst)])
            if dst.upper() in _R16:
                return bytes([0x81, 0xC0 | (_ALU_EXT[mn] << 3) |
                              _x16(dst)]) + \
                    (val(src) & 0xFFFF).to_bytes(2, "little")
            if dst.upper() in _R8:
                return bytes([0x80, 0xC0 | (_ALU_EXT[mn] << 3) |
                              _x8(dst), val(src) & 0xFF])
            raise AsmError("bad 8086 ALU operands")
        if mn in ("INC", "DEC"):
            op = ops[0]
            if op.upper() in _R16:
                return bytes([(0x40 if mn == "INC" else 0x48) +
                              _x16(op)])
            md = mem(op)
            size = rsize(op) or (md[0] if md else None) or 2
            if md:
                return md[1] + bytes([0xFE if size == 1 else 0xFF,
                                      (md[2] << 6) | md[3]]) + md[4]
            reg = _x8(op)
            return bytes([0xFE, 0xC0 | reg])
        if mn in ("PUSH", "POP"):
            op = ops[0]
            if op.upper() in _R16:
                return bytes([(0x50 if mn == "PUSH" else 0x58) + _x16(op)])
            md = mem(op)
            if md:
                ext = 6 if mn == "PUSH" else 0
                return md[1] + bytes([0xFF if mn == "PUSH" else 0x8F,
                                      (md[2] << 6) | (ext << 3) |
                                      md[3]]) + md[4]
            raise AsmError("bad 8086 PUSH/POP operand")
        if mn in ("CALL", "JMP"):
            text = ops[0].strip()
            far = text.upper().startswith("FAR ")
            if far:
                text = text[4:].strip()
            md = mem(text)
            if md:
                ext = (3 if mn == "CALL" else 5) if far else \
                    (2 if mn == "CALL" else 4)
                return md[1] + bytes([0xFF, (md[2] << 6) | (ext << 3) |
                                      md[3]]) + md[4]
            if text.upper() in _R16:
                reg = _x16(text)
                ext = 2 if mn == "CALL" else 4
                return bytes([0xFF, 0xC0 | (ext << 3) | reg])
            if far and ":" in text:
                seg_s, off_s = text.split(":", 1)
                off = val(off_s)
                segv = val(seg_s)
                return bytes([0x9A if mn == "CALL" else 0xEA]) + \
                    (off & 0xFFFF).to_bytes(2, "little") + \
                    (segv & 0xFFFF).to_bytes(2, "little")
            if text.upper().startswith("SHORT "):
                text = text[6:].strip()
                off = val(text) - (pc + 2)
                if not sizing and not -128 <= off <= 127:
                    raise AsmError("8086 short jump out of range")
                return bytes([0xEB, off & 0xFF])
            off = (val(text) - (pc + 3)) & 0xFFFF
            return bytes([0xE8 if mn == "CALL" else 0xE9]) + \
                off.to_bytes(2, "little")
        if mn in ("LES", "LDS"):
            mo = mem(ops[1])
            if not mo:
                raise AsmError("8086 LES/LDS needs a memory operand")
            reg = _x16(ops[0])
            return mo[1] + bytes([0xC4 if mn == "LES" else 0xC5,
                                  (mo[2] << 6) | (reg << 3) |
                                  mo[3]]) + mo[4]
        if mn in ("IN", "OUT"):
            if mn == "IN":
                dst, port = ops[0].upper(), ops[1].strip()
                if dst not in ("AL", "AX"):
                    raise AsmError("8086 IN needs AL or AX")
                if port.upper() == "DX":
                    return bytes([0xEC if dst == "AL" else 0xED])
                return bytes([0xE4 if dst == "AL" else 0xE5,
                              val(port) & 0xFF])
            port, src = ops[0].strip(), ops[1].upper()
            if src not in ("AL", "AX"):
                raise AsmError("8086 OUT needs AL or AX")
            if port.upper() == "DX":
                return bytes([0xEE if src == "AL" else 0xEF])
            return bytes([0xE6 if src == "AL" else 0xE7,
                          val(port) & 0xFF])
        if mn.startswith("J") and mn[1:] in _CC:
            off = val(ops[0]) - (pc + 2)
            if not sizing and not -128 <= off <= 127:
                raise AsmError("8086 branch out of range")
            return bytes([0x70 + _CC[mn[1:]], off & 0xFF])
        raise AsmError("unknown 8086 instruction %s" % mn)

def _isnum(s: str) -> bool:
    try:
        int(s, 0)
        return True
    except ValueError:
        return False


class _FlatMem:
    """One-megabyte real-mode memory adapter for the 8088 core."""

    def __init__(self, data: bytearray) -> None:
        self.m = data

    def read8(self, seg: int, off: int) -> int:
        return self.m[((seg << 4) + off) & 0xFFFFF]

    def write8(self, seg: int, off: int, v: int) -> None:
        self.m[((seg << 4) + off) & 0xFFFFF] = v & 0xFF

    def read16(self, seg: int, off: int) -> int:
        return self.read8(seg, off) | (self.read8(seg, (off + 1) & 0xFFFF) << 8)

    def write16(self, seg: int, off: int, v: int) -> None:
        self.write8(seg, off, v & 0xFF)
        self.write8(seg, (off + 1) & 0xFFFF, (v >> 8) & 0xFF)

    def in_port(self, port: int, width: int = 0) -> int:
        return 0xFF

    def out_port(self, port: int, value: int) -> None:
        pass


class Emu8086:
    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def run(self, start: int, max_steps: int = 200000,
            initial: dict[str, int] | None = None) -> int:
        flat = bytearray(0x100000)
        flat[:len(self.mem)] = self.mem
        mem = _FlatMem(flat)
        cpu = CPU(mem)
        cpu.sentinel_ret = True
        cpu.f = 0x0002 | 0x0004   # reserved bit 1 + parity for zero
        cpu.sreg["CS"] = cpu.sreg["DS"] = 0
        cpu.sreg["SS"] = cpu.sreg["ES"] = 0
        cpu.ip = start & 0xFFFF
        cpu.r["SP"] = 0xFFFE
        if initial:
            for name, value in initial.items():
                key = name.upper()
                if key in cpu.r:
                    cpu.r[key] = value & 0xFFFF
                elif key in cpu.sreg:
                    cpu.sreg[key] = value & 0xFFFF
                elif key == "IP":
                    cpu.ip = value & 0xFFFF
                elif key == "FLAGS":
                    cpu.f = value & 0xFFFF
        try:
            for _ in range(max_steps):
                if cpu.halted:
                    break
                cpu.step()
        except UnimplementedOpcode as exc:
            raise AsmError("unsupported 8086 instruction: %s" % exc) from None
        self.cpu = cpu
        self.mem[:] = flat[:len(self.mem)]
        return cpu.r["AX"]
