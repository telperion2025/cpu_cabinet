# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""SuperH SH-2 assembler and emulator subset."""
from __future__ import annotations

from .common import AsmError, Assembler, _int_value, _read_mem, _write_mem

_R = {"R%d" % i: i for i in range(16)}
_SH2_R = _R
_SENTINEL = 0xFFFFFFF0


def _sh_reg(name: str) -> int:
    r = _R.get(name.strip().upper())
    if r is None:
        raise AsmError("bad SH-2 register %r" % name)
    return r


class AsmSH2(Assembler):
    def _size(self, mn: str, ops: list[str]) -> int:
        if mn in ("MOV", "ADD", "SUB", "CMP/EQ", "CMP/GE", "CMP/GT",
                  "BT", "BF", "BRA", "BSR", "JMP", "JSR", "RTS", "NOP",
                  "MOV.L", "MOV.B", "MOV.W", "SHLL", "SHLR", "SHAR",
                  "SHAL", "TST", "AND", "OR", "XOR", "NOT", "NEG",
                  "NEGC", "SWAP.B", "SWAP.W", "EXTU.B", "EXTU.W",
                  "EXTS.B", "EXTS.W", "SETT", "CLRT", "MOVT", "DT",
                  "MOVA", "CLRMAC", "MUL.L", "MULS.W", "MULU.W",
                  "STS", "STS.L", "LDS", "LDS.L", "DIV0U", "DIV0S",
                  "DIV1", "DMULS.L", "DMULU.L", "SLEEP", "ROTCL", "ROTCR",
                  "LDC", "LDC.L", "STC", "STC.L", "SETS", "CLRS", "TAS.B",
                  "MAC.L", "MAC.W", "RTE", "TRAPA", "BRAF", "BSRF",
                  "CMP/HS", "CMP/HI", "CMP/PZ", "CMP/PL", "ROTL", "ROTR",
                  "SHLL2", "SHLR2", "SHLL8", "SHLR8", "SHLL16", "SHLR16",
                  "TST.B", "AND.B", "OR.B", "XOR.B"):
            return 2
        raise AsmError("unknown SH-2 instruction %s" % mn)

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        def val(x: str) -> int:
            return _int_value(x, labels)

        def mem(spec: str) -> tuple[int, str]:
            if not spec.startswith("@"):
                raise AsmError("bad SH-2 memory operand")
            return _sh_reg(spec[1:]), "@"

        def disp_mem(spec: str) -> tuple[int, int]:
            if not spec.startswith("@(") or not spec.endswith(")"):
                raise AsmError("bad SH-2 displacement operand")
            parts = spec[2:-1].split(",")
            if len(parts) != 2:
                raise AsmError("bad SH-2 displacement operand")
            return val(parts[0]), _sh_reg(parts[1])

        if mn == "NOP":
            w = 0x0009
        elif mn == "SETS":
            w = 0x0058
        elif mn == "CLRS":
            w = 0x0048
        elif mn == "TAS.B":
            w = 0x401B | (_sh_reg(ops[0].lstrip("@")) << 8)
        elif mn == "STC":
            ctrl = ops[0].upper()
            if ctrl not in ("SR", "GBR", "VBR", "SSR", "SPC"):
                raise AsmError("bad SH-2 STC register")
            base = {"SR": 0x0002, "GBR": 0x0012, "VBR": 0x0022,
                    "SSR": 0x0032, "SPC": 0x0042}[ctrl]
            w = base | (_sh_reg(ops[1]) << 8)
        elif mn == "STC.L":
            ctrl = ops[0].upper()
            if ctrl not in ("SR", "GBR", "VBR", "SSR", "SPC"):
                raise AsmError("bad SH-2 STC.L register")
            ptr = ops[1].strip().upper()
            if not ptr.startswith("@-"):
                raise AsmError("SH-2 STC.L needs @-Rn")
            base = {"SR": 0x4003, "GBR": 0x4013, "VBR": 0x4023,
                    "SSR": 0x4033, "SPC": 0x4043}[ctrl]
            w = base | (_sh_reg(ptr[2:]) << 8)
        elif mn == "LDC":
            ctrl = ops[1].upper()
            if ctrl not in ("SR", "GBR", "VBR", "SSR", "SPC"):
                raise AsmError("bad SH-2 LDC register")
            base = {"SR": 0x400E, "GBR": 0x401E, "VBR": 0x402E,
                    "SSR": 0x403E, "SPC": 0x404E}[ctrl]
            w = base | (_sh_reg(ops[0]) << 8)
        elif mn == "LDC.L":
            ptr = ops[0].strip().upper()
            if not ptr.startswith("@") or not ptr.endswith("+"):
                raise AsmError("SH-2 LDC.L needs @Rm+")
            ctrl = ops[1].upper()
            if ctrl not in ("SR", "GBR", "VBR", "SSR", "SPC"):
                raise AsmError("bad SH-2 LDC.L register")
            base = {"SR": 0x4007, "GBR": 0x4017, "VBR": 0x4027,
                    "SSR": 0x4037, "SPC": 0x4047}[ctrl]
            w = base | (_sh_reg(ptr[1:-1]) << 8)
        elif mn == "SLEEP":
            w = 0x001B
        elif mn == "DIV0U":
            w = 0x0019
        elif mn == "DIV0S":
            w = 0x2007 | (_sh_reg(ops[1]) << 8) | (_sh_reg(ops[0]) << 4)
        elif mn == "DIV1":
            w = 0x3004 | (_sh_reg(ops[1]) << 8) | (_sh_reg(ops[0]) << 4)
        elif mn in ("DMULS.L", "DMULU.L"):
            base = 0x300D if mn == "DMULS.L" else 0x3005
            w = base | (_sh_reg(ops[1]) << 8) | (_sh_reg(ops[0]) << 4)
        elif mn == "CLRMAC":
            w = 0x0028
        elif mn in ("MAC.L", "MAC.W"):
            ptr_m = ops[0].strip().upper()
            ptr_n = ops[1].strip().upper()
            if not (ptr_m.startswith("@") and ptr_m.endswith("+") and
                    ptr_n.startswith("@") and ptr_n.endswith("+")):
                raise AsmError("SH-2 MAC needs @Rm+,@Rn+")
            m = _sh_reg(ptr_m[1:-1])
            n = _sh_reg(ptr_n[1:-1])
            base = 0x000F if mn == "MAC.L" else 0x400F
            w = base | (n << 8) | (m << 4)
        elif mn in ("MUL.L", "MULS.W", "MULU.W"):
            base = {"MUL.L": 0x0007, "MULS.W": 0x200F,
                    "MULU.W": 0x200E}[mn]
            w = base | (_sh_reg(ops[1]) << 8) | (_sh_reg(ops[0]) << 4)
        elif mn == "STS":
            sys = ops[0].upper()
            if sys not in ("MACH", "MACL", "PR"):
                raise AsmError("bad SH-2 STS register")
            base = {"MACH": 0x000A, "MACL": 0x001A,
                    "PR": 0x002A}[sys]
            w = base | (_sh_reg(ops[1]) << 8)
        elif mn == "LDS":
            sys = ops[1].upper()
            if sys not in ("MACH", "MACL", "PR"):
                raise AsmError("bad SH-2 LDS register")
            base = {"MACH": 0x400A, "MACL": 0x401A,
                    "PR": 0x402A}[sys]
            w = base | (_sh_reg(ops[0]) << 8)
        elif mn == "STS.L":
            sys = ops[0].upper()
            if sys not in ("MACH", "MACL", "PR"):
                raise AsmError("bad SH-2 STS.L register")
            ptr = ops[1].strip().upper()
            if not ptr.startswith("@-"):
                raise AsmError("SH-2 STS.L needs @-Rn")
            base = {"MACH": 0x4002, "MACL": 0x4012,
                    "PR": 0x4022}[sys]
            w = base | (_sh_reg(ptr[2:]) << 8)
        elif mn == "LDS.L":
            ptr = ops[0].strip().upper()
            if not ptr.startswith("@") or not ptr.endswith("+"):
                raise AsmError("SH-2 LDS.L needs @Rm+")
            sys = ops[1].upper()
            if sys not in ("MACH", "MACL", "PR"):
                raise AsmError("bad SH-2 LDS.L register")
            base = {"MACH": 0x4006, "MACL": 0x4016,
                    "PR": 0x4026}[sys]
            w = base | (_sh_reg(ptr[1:-1]) << 8)
        elif mn == "RTS":
            w = 0x000B
        elif mn == "MOV":
            if ops[0].startswith("#"):
                w = 0xE000 | (_sh_reg(ops[1]) << 8) | (val(ops[0]) & 0xFF)
            elif ops[1].startswith("#"):
                w = 0xE000 | (_sh_reg(ops[0]) << 8) | (val(ops[1]) & 0xFF)
            else:
                w = 0x6003 | (_sh_reg(ops[1]) << 8) | (_sh_reg(ops[0]) << 4)
        elif mn == "ADD":
            if ops[1].startswith("#"):
                w = 0x7000 | (_sh_reg(ops[0]) << 8) | (val(ops[1]) & 0xFF)
            else:
                w = 0x300C | (_sh_reg(ops[1]) << 8) | (_sh_reg(ops[0]) << 4)
        elif mn == "SUB":
            w = 0x3008 | (_sh_reg(ops[1]) << 8) | (_sh_reg(ops[0]) << 4)
        elif mn in ("CMP/EQ", "CMP/GE", "CMP/GT"):
            if ops[0].startswith("#"):
                if mn != "CMP/EQ" or ops[1].upper() != "R0":
                    raise AsmError("bad SH-2 immediate compare")
                w = 0x8800 | (val(ops[0]) & 0xFF)
            else:
                base = {"CMP/EQ": 0x3000, "CMP/GE": 0x3003,
                        "CMP/GT": 0x3007}[mn]
                w = base | (_sh_reg(ops[1]) << 8) | (_sh_reg(ops[0]) << 4)
        elif mn in ("BT", "BF"):
            off = (val(ops[0]) - (pc + 4)) // 2
            if not -128 <= off <= 127:
                raise AsmError("SH-2 branch out of range")
            w = (0x8900 if mn == "BT" else 0x8B00) | (off & 0xFF)
        elif mn in ("BRA", "BSR"):
            off = (val(ops[0]) - (pc + 4)) // 2
            if not -2048 <= off <= 2047:
                raise AsmError("SH-2 branch out of range")
            w = (0xA000 if mn == "BRA" else 0xB000) | (off & 0xFFF)
        elif mn in ("JMP", "JSR"):
            w = (0x402B if mn == "JMP" else 0x400B) | \
                (_sh_reg(ops[0].lstrip("@")) << 8)
        elif mn == "MOV.L":
            if ops[1].upper().startswith("@(") and "GBR" in ops[1].upper():
                d = val(ops[1][2:-1].split(",")[0])
                if ops[0].upper() != "R0":
                    raise AsmError("SH-2 GBR store needs R0")
                if d % 4 or not 0 <= d // 4 <= 255:
                    raise AsmError("SH-2 MOV.L GBR displacement must be 0..1020 by 4")
                w = 0xC200 | (d // 4)
            elif ops[0].upper().startswith("@(") and "GBR" in ops[0].upper():
                d = val(ops[0][2:-1].split(",")[0])
                if ops[1].upper() != "R0":
                    raise AsmError("SH-2 GBR load needs R0")
                if d % 4 or not 0 <= d // 4 <= 255:
                    raise AsmError("SH-2 MOV.L GBR displacement must be 0..1020 by 4")
                w = 0xC600 | (d // 4)
            elif ops[0].upper().startswith("@(R0,"):
                m = _sh_reg(ops[0][2:-1].split(",")[1])
                n = _sh_reg(ops[1])
                w = 0x000E | (n << 8) | (m << 4)
            elif ops[1].upper().startswith("@(R0,"):
                n = _sh_reg(ops[1][2:-1].split(",")[1])
                m = _sh_reg(ops[0])
                w = 0x0006 | (n << 8) | (m << 4)
            elif ops[0].endswith("+"):
                m = _sh_reg(ops[0][1:-1]); n = _sh_reg(ops[1])
                w = 0x6006 | (n << 8) | (m << 4)
            elif ops[1].startswith("@-"):
                n = _sh_reg(ops[1][2:]); m = _sh_reg(ops[0])
                w = 0x2006 | (n << 8) | (m << 4)
            elif ops[0].startswith("@(") and "PC" in ops[0].upper():
                if not ops[1].upper().startswith("R"):
                    raise AsmError("bad SH-2 PC-relative load")
                d = val(ops[0][2:-1].split(",")[0])
                if d % 4 or not 0 <= d // 4 <= 255:
                    raise AsmError("SH-2 PC displacement must be 0..1020 by 4")
                w = 0xD000 | (_sh_reg(ops[1]) << 8) | (d // 4)
            elif ops[0].startswith("@("):
                d, rm = disp_mem(ops[0])
                if d % 4 or not 0 <= d // 4 <= 15:
                    raise AsmError("SH-2 MOV.L displacement must be 0..60 by 4")
                w = 0x5000 | (_sh_reg(ops[1]) << 8) | (rm << 4) | (d // 4)
            elif ops[1].startswith("@("):
                d, rn = disp_mem(ops[1])
                if d % 4 or not 0 <= d // 4 <= 15:
                    raise AsmError("SH-2 MOV.L displacement must be 0..60 by 4")
                w = 0x1000 | (rn << 8) | (_sh_reg(ops[0]) << 4) | (d // 4)
            elif ops[0].startswith("@"):
                rm = _sh_reg(ops[0][1:]); rn = _sh_reg(ops[1])
                w = 0x6002 | (rn << 8) | (rm << 4)
            else:
                rm = _sh_reg(ops[0]); rn = _sh_reg(ops[1][1:])
                w = 0x2002 | (rn << 8) | (rm << 4)
        elif mn in ("MOV.B", "MOV.W"):
            base_load = {"MOV.B": 0x6000, "MOV.W": 0x6001}[mn]
            base_store = {"MOV.B": 0x2000, "MOV.W": 0x2001}[mn]
            idx_load = {"MOV.B": 0x000C, "MOV.W": 0x000D}[mn]
            idx_store = {"MOV.B": 0x0004, "MOV.W": 0x0005}[mn]
            post_inc = {"MOV.B": 0x6004, "MOV.W": 0x6005}[mn]
            pre_dec = {"MOV.B": 0x2004, "MOV.W": 0x2005}[mn]
            if ops[1].upper().startswith("@(") and "GBR" in ops[1].upper():
                d = val(ops[1][2:-1].split(",")[0])
                if ops[0].upper() != "R0":
                    raise AsmError("SH-2 GBR store needs R0")
                if mn == "MOV.B":
                    if not 0 <= d <= 255:
                        raise AsmError("SH-2 MOV.B GBR displacement must be 0..255")
                    w = 0xC000 | d
                else:
                    if d % 2 or not 0 <= d // 2 <= 255:
                        raise AsmError("SH-2 MOV.W GBR displacement must be 0..510 by 2")
                    w = 0xC100 | (d // 2)
            elif ops[0].upper().startswith("@(") and "GBR" in ops[0].upper():
                d = val(ops[0][2:-1].split(",")[0])
                if ops[1].upper() != "R0":
                    raise AsmError("SH-2 GBR load needs R0")
                if mn == "MOV.B":
                    if not 0 <= d <= 255:
                        raise AsmError("SH-2 MOV.B GBR displacement must be 0..255")
                    w = 0xC400 | d
                else:
                    if d % 2 or not 0 <= d // 2 <= 255:
                        raise AsmError("SH-2 MOV.W GBR displacement must be 0..510 by 2")
                    w = 0xC500 | (d // 2)
            elif ops[0].upper().startswith("@(R0,"):
                m = _sh_reg(ops[0][2:-1].split(",")[1])
                n = _sh_reg(ops[1])
                w = idx_load | (n << 8) | (m << 4)
            elif ops[1].upper().startswith("@(R0,"):
                n = _sh_reg(ops[1][2:-1].split(",")[1])
                m = _sh_reg(ops[0])
                w = idx_store | (n << 8) | (m << 4)
            elif ops[0].endswith("+"):
                m = _sh_reg(ops[0][1:-1]); n = _sh_reg(ops[1])
                w = post_inc | (n << 8) | (m << 4)
            elif ops[1].startswith("@-"):
                n = _sh_reg(ops[1][2:]); m = _sh_reg(ops[0])
                w = pre_dec | (n << 8) | (m << 4)
            elif ops[0].startswith("@("):
                if "PC" in ops[0].upper():
                    if mn != "MOV.W":
                        raise AsmError("SH-2 PC-relative byte load is not available")
                    d = val(ops[0][2:-1].split(",")[0])
                    if d % 2 or not 0 <= d // 2 <= 255:
                        raise AsmError("SH-2 PC displacement must be 0..510 by 2")
                    w = 0x9000 | (_sh_reg(ops[1]) << 8) | (d // 2)
                else:
                    d, rm = disp_mem(ops[0])
                    if ops[1].upper() != "R0":
                        raise AsmError("SH-2 byte/word displacement load needs R0")
                    if mn == "MOV.B":
                        if not 0 <= d <= 15:
                            raise AsmError("SH-2 MOV.B displacement must be 0..15")
                        w = 0x8400 | (rm << 4) | d
                    else:
                        if d % 2 or not 0 <= d // 2 <= 15:
                            raise AsmError("SH-2 MOV.W displacement must be 0..30 by 2")
                        w = 0x8500 | (rm << 4) | (d // 2)
            elif ops[1].startswith("@("):
                d, rn = disp_mem(ops[1])
                if ops[0].upper() != "R0":
                    raise AsmError("SH-2 byte/word displacement store needs R0")
                if mn == "MOV.B":
                    if not 0 <= d <= 15:
                        raise AsmError("SH-2 MOV.B displacement must be 0..15")
                    w = 0x8000 | (rn << 4) | d
                else:
                    if d % 2 or not 0 <= d // 2 <= 15:
                        raise AsmError("SH-2 MOV.W displacement must be 0..30 by 2")
                    w = 0x8100 | (rn << 4) | (d // 2)
            elif ops[0].startswith("@"):
                rm = _sh_reg(ops[0][1:]); rn = _sh_reg(ops[1])
                w = base_load | (rn << 8) | (rm << 4)
            else:
                rm = _sh_reg(ops[0]); rn = _sh_reg(ops[1][1:])
                w = base_store | (rn << 8) | (rm << 4)
        elif mn in ("SHLL", "SHLR", "SHAR"):
            w = {"SHLL": 0x4000, "SHLR": 0x4001,
                 "SHAR": 0x4021}[mn] | (_sh_reg(ops[0]) << 8)
        elif mn == "TST":
            if ops[0].startswith("#"):
                if ops[1].upper() != "R0":
                    raise AsmError("bad SH-2 immediate TST")
                w = 0xC800 | (val(ops[0]) & 0xFF)
            else:
                w = 0x2008 | (_sh_reg(ops[1]) << 8) | \
                    (_sh_reg(ops[0]) << 4)
        elif mn in ("AND", "OR", "XOR"):
            if ops[0].startswith("#"):
                if ops[1].upper() != "R0":
                    raise AsmError("bad SH-2 immediate ALU")
                base = {"AND": 0xC900, "XOR": 0xCA00, "OR": 0xCB00}[mn]
                w = base | (val(ops[0]) & 0xFF)
            else:
                base = {"AND": 0x2009, "XOR": 0x200A, "OR": 0x200B}[mn]
                w = base | (_sh_reg(ops[1]) << 8) | \
                    (_sh_reg(ops[0]) << 4)
        elif mn in ("NOT", "NEG", "NEGC"):
            base = {"NOT": 0x6007, "NEG": 0x600B, "NEGC": 0x600A}[mn]
            w = base | (_sh_reg(ops[0]) << 8)
        elif mn in ("SWAP.B", "SWAP.W", "EXTU.B", "EXTU.W",
                    "EXTS.B", "EXTS.W"):
            base = {"SWAP.B": 0x6008, "SWAP.W": 0x6009,
                    "EXTU.B": 0x600C, "EXTU.W": 0x600D,
                    "EXTS.B": 0x600E, "EXTS.W": 0x600F}[mn]
            w = base | (_sh_reg(ops[0]) << 8)
        elif mn == "SETT":
            w = 0x0018
        elif mn == "CLRT":
            w = 0x0008
        elif mn == "MOVT":
            w = 0x0029 | (_sh_reg(ops[0]) << 8)
        elif mn == "DT":
            w = 0x4010 | (_sh_reg(ops[0]) << 8)
        elif mn == "SHAL":
            w = 0x4020 | (_sh_reg(ops[0]) << 8)
        elif mn in ("ROTCL", "ROTCR"):
            w = (0x4024 if mn == "ROTCL" else 0x4025) | (_sh_reg(ops[0]) << 8)
        elif mn == "MOVA":
            d = val(ops[0][2:-1].split(",")[0])
            if d % 4 or not 0 <= d // 4 <= 255:
                raise AsmError("SH-2 MOVA displacement must be 0..1020 by 4")
            w = 0xC700 | (d // 4)
        elif mn == "RTE":
            w = 0x002B
        elif mn == "TRAPA":
            w = 0xC300 | (val(ops[0]) & 0xFF)
        elif mn in ("BRAF", "BSRF"):
            w = (0x0023 if mn == "BRAF" else 0x0003) | \
                (_sh_reg(ops[0]) << 8)
        elif mn in ("CMP/HS", "CMP/HI"):
            w = (0x3002 if mn == "CMP/HS" else 0x3006) | \
                (_sh_reg(ops[1]) << 8) | (_sh_reg(ops[0]) << 4)
        elif mn in ("CMP/PZ", "CMP/PL"):
            w = (0x4011 if mn == "CMP/PZ" else 0x4015) | \
                (_sh_reg(ops[0]) << 8)
        elif mn in ("ROTL", "ROTR"):
            w = (0x4004 if mn == "ROTL" else 0x4005) | \
                (_sh_reg(ops[0]) << 8)
        elif mn in ("SHLL2", "SHLR2", "SHLL8", "SHLR8", "SHLL16",
                    "SHLR16"):
            w = {"SHLL2": 0x4008, "SHLR2": 0x4009, "SHLL8": 0x4018,
                 "SHLR8": 0x4019, "SHLL16": 0x4028,
                 "SHLR16": 0x4029}[mn] | (_sh_reg(ops[0]) << 8)
        elif mn in ("TST.B", "AND.B", "OR.B", "XOR.B"):
            if ops[1].upper().replace(" ", "") != "@(R0,GBR)":
                raise AsmError("SH-2 %s needs @(R0,GBR)" % mn)
            base = {"TST.B": 0xCC00, "AND.B": 0xCD00,
                    "OR.B": 0xCE00, "XOR.B": 0xCF00}[mn]
            w = base | (val(ops[0]) & 0xFF)
        else:
            raise AsmError("unknown SH-2 instruction %s" % mn)
        return w.to_bytes(2, "little")


class EmuSH2:
    def __init__(self, mem: bytearray) -> None:
        self.mem = mem

    def run(self, start: int, max_steps: int = 200000) -> int:
        r = [0] * 16
        pc = start & 0xFFFFFFFF
        pr = _SENTINEL
        mach = macl = 0
        links: list[tuple[int, int]] = []
        t = 0
        qbit = mbit = 0
        sbit = 0
        imask = 0xF
        gbr = vbr = ssr = spc = 0

        def sr_value() -> int:
            return (t | (sbit << 1) | (imask << 4) |
                    (qbit << 8) | (mbit << 9) | (1 << 30))

        for _ in range(max_steps):
            if pc == _SENTINEL:
                return r[0]
            instr = _read_mem(self.mem, pc, 2, "little")
            pc = (pc + 2) & 0xFFFFFFFF
            n = (instr >> 8) & 0xF
            m = (instr >> 4) & 0xF
            if instr in (0x0009, 0x001B):          # NOP / SLEEP
                continue
            if instr == 0x0019:                   # DIV0U
                qbit = mbit = t = 0
                continue
            if instr == 0x0048:                   # CLRS
                sbit = 0
                continue
            if instr == 0x0058:                   # SETS
                sbit = 1
                continue
            if (instr & 0xF0FF) in (0x0002, 0x0012, 0x0022, 0x0032, 0x0042):
                ctrl = instr & 0xF0FF
                r[n] = sr_value() if ctrl == 0x0002 else {
                    0x0012: gbr, 0x0022: vbr, 0x0032: ssr, 0x0042: spc}[ctrl]
                continue
            if (instr & 0xF0FF) in (0x4003, 0x4013, 0x4023, 0x4033, 0x4043):
                ctrl = instr & 0xF0FF
                value = sr_value() if ctrl == 0x4003 else {
                    0x4013: gbr, 0x4023: vbr, 0x4033: ssr,
                    0x4043: spc}[ctrl]
                r[n] = (r[n] - 4) & 0xFFFFFFFF
                _write_mem(self.mem, r[n], (value & 0xFFFFFFFF).to_bytes(4, "little"))
                continue
            if (instr & 0xF0FF) in (0x400E, 0x401E, 0x402E, 0x403E, 0x404E):
                ctrl = instr & 0xF0FF
                value = r[n] & 0xFFFFFFFF
                if ctrl == 0x400E:                # LDC Rm,SR
                    value &= 0x0FFF0FFF
                    t = value & 1
                    sbit = (value >> 1) & 1
                    imask = (value >> 4) & 0xF
                    qbit = (value >> 8) & 1
                    mbit = (value >> 9) & 1
                elif ctrl == 0x401E:
                    gbr = value
                elif ctrl == 0x402E:
                    vbr = value
                elif ctrl == 0x403E:
                    ssr = value
                else:
                    spc = value
                continue
            if (instr & 0xF0FF) in (0x4007, 0x4017, 0x4027, 0x4037, 0x4047):
                ctrl = instr & 0xF0FF
                value = _read_mem(self.mem, r[n], 4, "little")
                r[n] = (r[n] + 4) & 0xFFFFFFFF
                if ctrl == 0x4007:                # LDC.L @Rm+,SR
                    value &= 0x0FFF0FFF
                    t = value & 1
                    sbit = (value >> 1) & 1
                    imask = (value >> 4) & 0xF
                    qbit = (value >> 8) & 1
                    mbit = (value >> 9) & 1
                elif ctrl == 0x4017:
                    gbr = value
                elif ctrl == 0x4027:
                    vbr = value
                elif ctrl == 0x4037:
                    ssr = value
                else:
                    spc = value
                continue
            if (instr & 0xF0FF) == 0x401B:        # TAS.B @Rn
                value = _read_mem(self.mem, r[n], 1, "little")
                t = int(value == 0)
                _write_mem(self.mem, r[n], bytes([value | 0x80]))
                continue
            if (instr & 0xF00F) == 0x2007:        # DIV0S
                qbit = (r[n] >> 31) & 1
                mbit = (r[m] >> 31) & 1
                t = int(mbit != qbit)
                continue
            if (instr & 0xF00F) == 0x3004:        # DIV1
                old_q = qbit
                qbit = (r[n] >> 31) & 1
                divisor = r[m]
                r[n] = ((r[n] << 1) | t) & 0xFFFFFFFF
                if old_q == 0 and mbit == 0:
                    tmp0 = r[n]
                    r[n] = (r[n] - divisor) & 0xFFFFFFFF
                    tmp1 = int(r[n] > tmp0)
                    qbit = tmp1 if qbit == 0 else int(tmp1 == 0)
                elif old_q == 0 and mbit == 1:
                    tmp0 = r[n]
                    r[n] = (r[n] + divisor) & 0xFFFFFFFF
                    tmp1 = int(r[n] < tmp0)
                    qbit = int(tmp1 == 0) if qbit == 0 else tmp1
                elif old_q == 1 and mbit == 0:
                    tmp0 = r[n]
                    r[n] = (r[n] + divisor) & 0xFFFFFFFF
                    tmp1 = int(r[n] < tmp0)
                    qbit = tmp1 if qbit == 0 else int(tmp1 == 0)
                else:
                    tmp0 = r[n]
                    r[n] = (r[n] - divisor) & 0xFFFFFFFF
                    tmp1 = int(r[n] > tmp0)
                    qbit = int(tmp1 == 0) if qbit == 0 else tmp1
                t = int(qbit == mbit)
                continue
            if (instr & 0xF00F) in (0x000F, 0x400F):   # MAC.L / MAC.W
                if (instr & 0xF00F) == 0x000F:
                    a = _read_mem(self.mem, r[n], 4, "little")
                    r[n] = (r[n] + 4) & 0xFFFFFFFF
                    b = _read_mem(self.mem, r[m], 4, "little")
                    r[m] = (r[m] + 4) & 0xFFFFFFFF
                    a = a - (1 << 32) if a & 0x80000000 else a
                    b = b - (1 << 32) if b & 0x80000000 else b
                    product = a * b
                    if sbit:
                        total = (((mach & 0xFFFF) << 32) | macl) + product
                        if total < -0x800000000000:
                            total = -0x800000000000
                        elif total > 0x7FFFFFFFFFFF:
                            total = 0x7FFFFFFFFFFF
                        mach = ((mach & 0xFFFF0000) |
                                ((total >> 32) & 0xFFFF)) & 0xFFFFFFFF
                        macl = total & 0xFFFFFFFF
                    else:
                        total = (((mach << 32) | macl) + product) &                             0xFFFFFFFFFFFFFFFF
                        mach = (total >> 32) & 0xFFFFFFFF
                        macl = total & 0xFFFFFFFF
                else:
                    a = _read_mem(self.mem, r[n], 2, "little")
                    r[n] = (r[n] + 2) & 0xFFFFFFFF
                    b = _read_mem(self.mem, r[m], 2, "little")
                    r[m] = (r[m] + 2) & 0xFFFFFFFF
                    if a & 0x8000:
                        a -= 0x10000
                    if b & 0x8000:
                        b -= 0x10000
                    product = a * b
                    old_macl = macl
                    dest = 1 if macl & 0x80000000 else 0
                    src = 1 if product < 0 else 0
                    src += dest
                    macl = (macl + product) & 0xFFFFFFFF
                    ans = (1 if macl & 0x80000000 else 0) + dest
                    if sbit:
                        if ans == 1:
                            if src == 0:
                                macl = 0x7FFFFFFF
                            elif src == 2:
                                macl = 0x80000000
                    else:
                        mach = (mach + (0xFFFFFFFF if product < 0 else 0) +
                                (1 if old_macl > macl else 0)) & 0xFFFFFFFF
                continue
            if (instr & 0xF00F) in (0x300D, 0x3005):   # DMULS.L / DMULU.L
                if (instr & 0xF00F) == 0x300D:
                    a = r[n] - (1 << 32) if r[n] & 0x80000000 else r[n]
                    b = r[m] - (1 << 32) if r[m] & 0x80000000 else r[m]
                    product = a * b
                else:
                    product = r[n] * r[m]
                product &= 0xFFFFFFFFFFFFFFFF
                mach = (product >> 32) & 0xFFFFFFFF
                macl = product & 0xFFFFFFFF
                continue
            if instr == 0x000B:
                if links:
                    ret, old = links.pop()
                    pr = old
                    pc = ret
                else:
                    pc = pr
                continue
            if instr == 0x0028:                   # CLRMAC
                mach = macl = 0
                continue
            if (instr & 0xFF00) in (0xC000, 0xC100, 0xC200):
                size = {0xC000: 1, 0xC100: 2, 0xC200: 4}[instr & 0xFF00]
                off = (instr & 0xFF) * size
                _write_mem(self.mem, (gbr + off) & 0xFFFFFFFF,
                           (r[0] & ((1 << (8 * size)) - 1)).to_bytes(size, "little"))
                continue
            if (instr & 0xFF00) in (0xC400, 0xC500, 0xC600):
                size = {0xC400: 1, 0xC500: 2, 0xC600: 4}[instr & 0xFF00]
                off = (instr & 0xFF) * size
                value = _read_mem(self.mem, (gbr + off) & 0xFFFFFFFF, size, "little")
                if size == 1 and value & 0x80:
                    value -= 0x100
                elif size == 2 and value & 0x8000:
                    value -= 0x10000
                r[0] = value & 0xFFFFFFFF
                continue
            if (instr & 0xF00F) == 0x0007:        # MUL.L
                macl = (r[n] * r[m]) & 0xFFFFFFFF
                continue
            if (instr & 0xF00F) == 0x200F:        # MULS.W
                a = r[n] & 0xFFFF
                b = r[m] & 0xFFFF
                if a & 0x8000:
                    a -= 0x10000
                if b & 0x8000:
                    b -= 0x10000
                macl = (a * b) & 0xFFFFFFFF
                continue
            if (instr & 0xF00F) == 0x200E:        # MULU.W
                macl = ((r[n] & 0xFFFF) * (r[m] & 0xFFFF)) & 0xFFFFFFFF
                continue
            if (instr & 0xF0FF) == 0x000A:        # STS MACH,Rn
                r[n] = mach
                continue
            if (instr & 0xF0FF) == 0x001A:        # STS MACL,Rn
                r[n] = macl
                continue
            if (instr & 0xF0FF) == 0x002A:        # STS PR,Rn
                r[n] = pr
                continue
            if (instr & 0xF0FF) == 0x400A:        # LDS Rm,MACH
                mach = r[n]
                continue
            if (instr & 0xF0FF) == 0x401A:        # LDS Rm,MACL
                macl = r[n]
                continue
            if (instr & 0xF0FF) == 0x402A:        # LDS Rm,PR
                pr = r[n]
                continue
            if (instr & 0xF0FF) == 0x4002:        # STS.L MACH,@-Rn
                r[n] = (r[n] - 4) & 0xFFFFFFFF
                _write_mem(self.mem, r[n], (mach & 0xFFFFFFFF).to_bytes(4, "little"))
                continue
            if (instr & 0xF0FF) == 0x4012:        # STS.L MACL,@-Rn
                r[n] = (r[n] - 4) & 0xFFFFFFFF
                _write_mem(self.mem, r[n], (macl & 0xFFFFFFFF).to_bytes(4, "little"))
                continue
            if (instr & 0xF0FF) == 0x4022:        # STS.L PR,@-Rn
                r[n] = (r[n] - 4) & 0xFFFFFFFF
                _write_mem(self.mem, r[n], (pr & 0xFFFFFFFF).to_bytes(4, "little"))
                continue
            if (instr & 0xF0FF) == 0x4006:        # LDS.L @Rm+,MACH
                mach = _read_mem(self.mem, r[n], 4, "little")
                r[n] = (r[n] + 4) & 0xFFFFFFFF
                continue
            if (instr & 0xF0FF) == 0x4016:        # LDS.L @Rm+,MACL
                macl = _read_mem(self.mem, r[n], 4, "little")
                r[n] = (r[n] + 4) & 0xFFFFFFFF
                continue
            if (instr & 0xF0FF) == 0x4026:        # LDS.L @Rm+,PR
                pr = _read_mem(self.mem, r[n], 4, "little")
                r[n] = (r[n] + 4) & 0xFFFFFFFF
                continue
            if instr == 0x0008:                   # CLRT
                t = 0
                continue
            if instr == 0x0018:                   # SETT
                t = 1
                continue
            if (instr & 0xF0FF) == 0x0029:        # MOVT Rn
                r[n] = t
                continue
            if (instr & 0xF0FF) == 0x4010:        # DT Rn
                r[n] = (r[n] - 1) & 0xFFFFFFFF
                t = int(r[n] == 0)
                continue
            if (instr & 0xF0FF) == 0x4020:        # SHAL Rn
                t = (r[n] >> 31) & 1
                r[n] = (r[n] << 1) & 0xFFFFFFFF
                continue
            if (instr & 0xF0FF) == 0x4024:        # ROTCL Rn
                old_t = t
                t = (r[n] >> 31) & 1
                r[n] = ((r[n] << 1) | old_t) & 0xFFFFFFFF
                continue
            if (instr & 0xF0FF) == 0x4025:        # ROTCR Rn
                old_t = t
                t = r[n] & 1
                r[n] = (r[n] >> 1) | (old_t << 31)
                continue
            if (instr & 0xF0FF) == 0x6007:        # NOT
                r[n] = (~r[n]) & 0xFFFFFFFF
                t = int(r[n] == 0)
                continue
            if (instr & 0xF0FF) == 0x600B:        # NEG
                r[n] = (-r[n]) & 0xFFFFFFFF
                t = int(r[n] == 0)
                continue
            if (instr & 0xF0FF) == 0x600A:        # NEGC
                old_t = t
                r[n] = (-r[n] - old_t) & 0xFFFFFFFF
                t = int((r[n] != 0) or old_t)
                continue
            if (instr & 0xF0FF) in (0x6008, 0x6009):
                if (instr & 0xF0FF) == 0x6008:    # SWAP.B
                    r[n] = ((r[n] & 0xFFFF0000) |
                            ((r[n] & 0xFF) << 8) |
                            ((r[n] >> 8) & 0xFF))
                else:                             # SWAP.W
                    r[n] = ((r[n] << 16) | (r[n] >> 16)) & 0xFFFFFFFF
                continue
            if (instr & 0xF0FF) in (0x600C, 0x600D, 0x600E, 0x600F):
                op = instr & 0xF0FF
                if op in (0x600C, 0x600E):
                    value = r[n] & 0xFF
                    if op == 0x600E and value & 0x80:
                        value -= 0x100
                else:
                    value = r[n] & 0xFFFF
                    if op == 0x600F and value & 0x8000:
                        value -= 0x10000
                r[n] = value & 0xFFFFFFFF
                t = int(r[n] == 0)
                continue
            if (instr & 0xFF00) in (0x8800, 0xC800, 0xC900, 0xCA00, 0xCB00):
                op = instr & 0xFF00
                imm = instr & 0xFF
                if op == 0x8800:                  # CMP/EQ #imm,R0
                    if imm & 0x80:
                        imm -= 0x100
                    t = int(r[0] == (imm & 0xFFFFFFFF))
                elif op == 0xC800:                # TST #imm,R0
                    t = int((r[0] & imm) == 0)
                elif op == 0xC900:                # AND #imm,R0
                    r[0] &= imm
                    t = int(r[0] == 0)
                elif op == 0xCA00:                # XOR #imm,R0
                    r[0] ^= imm
                    t = int(r[0] == 0)
                else:                             # OR #imm,R0
                    r[0] |= imm
                    t = int(r[0] == 0)
                continue
            if (instr & 0xF000) == 0x5000:        # MOV.L @(disp,Rm),Rn
                r[n] = _read_mem(self.mem, (r[m] + (instr & 0xF) * 4) & 0xFFFFFFFF,
                                 4, "little")
                continue
            if (instr & 0xF000) == 0x1000:        # MOV.L Rm,@(disp,Rn)
                _write_mem(self.mem, (r[n] + (instr & 0xF) * 4) & 0xFFFFFFFF,
                           (r[m] & 0xFFFFFFFF).to_bytes(4, "little"))
                continue
            if (instr & 0xF000) == 0xD000:        # MOV.L @(disp,PC),Rn
                target = (((pc + 2) & 0xFFFFFFFC) + (instr & 0xFF) * 4) & 0xFFFFFFFF
                r[n] = _read_mem(self.mem, target, 4, "little")
                continue
            if (instr & 0xFF00) in (0x8000, 0x8100):   # MOV.B/W R0,@(disp,Rn)
                n = (instr >> 4) & 0xF
                if (instr & 0x0100):
                    size, off = 2, (instr & 0xF) * 2
                else:
                    size, off = 1, instr & 0xF
                _write_mem(self.mem, (r[n] + off) & 0xFFFFFFFF,
                           (r[0] & ((1 << (8 * size)) - 1)).to_bytes(size, "little"))
                continue
            if (instr & 0xFF00) in (0x8400, 0x8500):   # MOV.B/W @(disp,Rm),R0
                m = (instr >> 4) & 0xF
                if (instr & 0x0100):
                    size, off = 2, (instr & 0xF) * 2
                else:
                    size, off = 1, instr & 0xF
                value = _read_mem(self.mem, (r[m] + off) & 0xFFFFFFFF,
                                  size, "little")
                if size == 1 and value & 0x80:
                    value -= 0x100
                elif size == 2 and value & 0x8000:
                    value -= 0x10000
                r[0] = value & 0xFFFFFFFF
                continue
            if (instr & 0xFF00) == 0x9000:             # MOV.W @(disp,PC),Rn
                n = (instr >> 8) & 0xF
                target = (pc + 2 + (instr & 0xFF) * 2) & 0xFFFFFFFF
                value = _read_mem(self.mem, target, 2, "little")
                if value & 0x8000:
                    value -= 0x10000
                r[n] = value & 0xFFFFFFFF
                continue
            if (instr & 0xFF00) == 0xC700:             # MOVA @(disp,PC),R0
                r[0] = (((pc + 2) & 0xFFFFFFFC) + (instr & 0xFF) * 4) & 0xFFFFFFFF
                continue
            if (instr & 0xF00F) in (0x0004, 0x0005, 0x0006):
                size = {0x0004: 1, 0x0005: 2, 0x0006: 4}[instr & 0xF00F]
                _write_mem(self.mem, (r[0] + r[n]) & 0xFFFFFFFF,
                           (r[m] & ((1 << (8 * size)) - 1)).to_bytes(size, "little"))
                continue
            if (instr & 0xF00F) in (0x000C, 0x000D, 0x000E):
                size = {0x000C: 1, 0x000D: 2, 0x000E: 4}[instr & 0xF00F]
                value = _read_mem(self.mem, (r[0] + r[m]) & 0xFFFFFFFF,
                                  size, "little")
                if size == 1 and value & 0x80:
                    value -= 0x100
                elif size == 2 and value & 0x8000:
                    value -= 0x10000
                r[n] = value & 0xFFFFFFFF
                continue
            if (instr & 0xF00F) in (0x6004, 0x6005, 0x6006):
                size = {0x6004: 1, 0x6005: 2, 0x6006: 4}[instr & 0xF00F]
                value = _read_mem(self.mem, r[m], size, "little")
                if size == 1 and value & 0x80:
                    value -= 0x100
                elif size == 2 and value & 0x8000:
                    value -= 0x10000
                r[n] = value & 0xFFFFFFFF
                if n != m:
                    r[m] = (r[m] + size) & 0xFFFFFFFF
                continue
            if (instr & 0xF00F) in (0x2004, 0x2005, 0x2006):
                size = {0x2004: 1, 0x2005: 2, 0x2006: 4}[instr & 0xF00F]
                r[n] = (r[n] - size) & 0xFFFFFFFF
                _write_mem(self.mem, r[n],
                           (r[m] & ((1 << (8 * size)) - 1)).to_bytes(size, "little"))
                continue
            if (instr & 0xF00F) == 0x6003:
                r[n] = r[m]
            elif (instr & 0xF000) == 0xE000:
                r[n] = instr & 0xFF
                if r[n] & 0x80:
                    r[n] |= 0xFFFFFF00
            elif (instr & 0xF00F) == 0x300C:
                r[n] = (r[n] + r[m]) & 0xFFFFFFFF
            elif (instr & 0xF000) == 0x7000:
                imm = instr & 0xFF
                if imm & 0x80:
                    imm -= 0x100
                r[n] = (r[n] + imm) & 0xFFFFFFFF
            elif (instr & 0xF00F) == 0x3008:
                r[n] = (r[n] - r[m]) & 0xFFFFFFFF
            elif (instr & 0xF00F) in (0x3000, 0x3003, 0x3007):
                a = r[n] - (1 << 32) if r[n] & 0x80000000 else r[n]
                b = r[m] - (1 << 32) if r[m] & 0x80000000 else r[m]
                if (instr & 0xF00F) == 0x3000:
                    t = int(a == b)
                elif (instr & 0xF00F) == 0x3003:
                    t = int(a >= b)
                else:
                    t = int(a > b)
            elif (instr & 0xFF00) in (0x8900, 0x8B00):
                off = instr & 0xFF
                if off & 0x80:
                    off -= 0x100
                if t == (1 if (instr & 0xFF00) == 0x8900 else 0):
                    pc = (pc + 2 + off * 2) & 0xFFFFFFFF
            elif (instr & 0xF000) in (0xA000, 0xB000):
                off = instr & 0xFFF
                if off & 0x800:
                    off -= 0x1000
                if (instr & 0xF000) == 0xB000:
                    links.append((pc, pr))
                    pr = pc
                pc = (pc + 2 + off * 2) & 0xFFFFFFFF
            elif (instr & 0xF0FF) == 0x402B:
                pc = r[n]
            elif (instr & 0xF0FF) == 0x400B:
                links.append((pc, pr))
                pr = pc
                pc = r[n]
            elif (instr & 0xF00F) in (0x6000, 0x6001, 0x6002):
                size = {0x6000: 1, 0x6001: 2, 0x6002: 4}[instr & 0xF00F]
                value = _read_mem(self.mem, r[m], size, "little")
                if size == 1 and value & 0x80:
                    value -= 0x100
                elif size == 2 and value & 0x8000:
                    value -= 0x10000
                r[n] = value & 0xFFFFFFFF
            elif (instr & 0xF00F) in (0x2000, 0x2001, 0x2002):
                size = {0x2000: 1, 0x2001: 2, 0x2002: 4}[instr & 0xF00F]
                _write_mem(self.mem, r[n],
                           (r[m] & ((1 << (8 * size)) - 1)).to_bytes(size, "little"))
            elif (instr & 0xF0FF) in (0x4000, 0x4001, 0x4021):
                if (instr & 0xF0FF) == 0x4000:
                    t = (r[n] >> 31) & 1
                    r[n] = (r[n] << 1) & 0xFFFFFFFF
                elif (instr & 0xF0FF) == 0x4001:
                    t = r[n] & 1
                    r[n] >>= 1
                else:
                    t = r[n] & 1
                    r[n] = (r[n] >> 1) | (r[n] & 0x80000000)
            elif (instr & 0xF00F) == 0x2008:
                t = int((r[n] & r[m]) == 0)
            elif (instr & 0xF00F) == 0x2009:
                r[n] &= r[m]
                t = int(r[n] == 0)
            elif (instr & 0xF00F) == 0x200A:
                r[n] ^= r[m]
                t = int(r[n] == 0)
            elif (instr & 0xF00F) == 0x200B:
                r[n] |= r[m]
                t = int(r[n] == 0)
            elif instr == 0x002B:                   # RTE
                sr = _read_mem(self.mem, r[15], 4, "little")
                pc = _read_mem(self.mem, (r[15] + 4) & 0xFFFFFFFF, 4,
                               "little")
                r[15] = (r[15] + 8) & 0xFFFFFFFF
                t = sr & 1
                sbit = (sr >> 1) & 1
                imask = (sr >> 4) & 0xF
                qbit = (sr >> 8) & 1
                mbit = (sr >> 9) & 1
                continue
            elif (instr & 0xFF00) == 0xC300:        # TRAPA
                sr = sr_value()
                r[15] = (r[15] - 4) & 0xFFFFFFFF
                _write_mem(self.mem, r[15],
                           (sr & 0xFFFFFFFF).to_bytes(4, "little"))
                r[15] = (r[15] - 4) & 0xFFFFFFFF
                _write_mem(self.mem, r[15],
                           (pc & 0xFFFFFFFF).to_bytes(4, "little"))
                pc = (vbr + (instr & 0xFF) * 4) & 0xFFFFFFFF
                continue
            elif (instr & 0xF0FF) in (0x0023, 0x0003):
                if (instr & 0xF0FF) == 0x0003:       # BSRF
                    links.append((pc, pr))
                    pr = (pc + 2) & 0xFFFFFFFF
                pc = (pc + 2 + r[n]) & 0xFFFFFFFF
                continue
            elif (instr & 0xF00F) in (0x3002, 0x3006):
                if (instr & 0xF00F) == 0x3002:
                    t = int(r[n] >= r[m])
                else:
                    t = int(r[n] > r[m])
                continue
            elif (instr & 0xF0FF) in (0x4011, 0x4015):
                if (instr & 0xF0FF) == 0x4011:
                    t = int(r[n] >= 0)
                else:
                    t = int(r[n] > 0)
                continue
            elif (instr & 0xF0FF) in (0x4004, 0x4005):
                value = r[n]
                if (instr & 0xF0FF) == 0x4004:
                    t = (value >> 31) & 1
                    r[n] = ((value << 1) | t) & 0xFFFFFFFF
                else:
                    t = value & 1
                    r[n] = ((value >> 1) | (t << 31)) & 0xFFFFFFFF
                continue
            elif (instr & 0xF0FF) in (0x4008, 0x4009, 0x4018, 0x4019,
                                       0x4028, 0x4029):
                op = instr & 0xF0FF
                shifts = {0x4008: (2, 0), 0x4009: (0, 2),
                          0x4018: (8, 0), 0x4019: (0, 8),
                          0x4028: (16, 0), 0x4029: (0, 16)}[op]
                if shifts[0]:
                    r[n] = (r[n] << shifts[0]) & 0xFFFFFFFF
                else:
                    r[n] = r[n] >> shifts[1]
                continue
            elif (instr & 0xFF00) in (0xCC00, 0xCD00, 0xCE00, 0xCF00):
                addr = (gbr + r[0]) & 0xFFFFFFFF
                value = _read_mem(self.mem, addr, 1, "little")
                imm = instr & 0xFF
                if (instr & 0xFF00) == 0xCC00:
                    t = int((value & imm) == 0)
                elif (instr & 0xFF00) == 0xCD00:
                    _write_mem(self.mem, addr, bytes([value & imm]))
                elif (instr & 0xFF00) == 0xCE00:
                    _write_mem(self.mem, addr, bytes([(value | imm) & 0xFF]))
                else:
                    _write_mem(self.mem, addr, bytes([(value ^ imm) & 0xFF]))
                continue
            else:
                raise AsmError("unsupported SH-2 instruction %04X" % instr)
        raise AsmError("SH-2 emulator step limit")
