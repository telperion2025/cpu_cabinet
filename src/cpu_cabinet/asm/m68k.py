# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""m68k backend for the SOPHIE inline assembler."""
from __future__ import annotations

import math
import re
import struct
from collections.abc import Callable

from .common import AsmError, Assembler, _AnyLabels, _int_value, _read_mem, _write_mem

# ---------------------------------------------------------------------------
# 68000 family
# ---------------------------------------------------------------------------

_D68 = {"D%d" % i: i for i in range(8)}
_A68 = {"A%d" % i: i for i in range(8)}
_A68["SP"] = 7
_S68 = {"B": 0, "W": 1, "L": 2}
_B68 = {
    "BRA": 0, "BSR": 1, "BHI": 2, "BLS": 3, "BCC": 4, "BHS": 4,
    "BCS": 5, "BLO": 5, "BNE": 6, "BEQ": 7, "BVC": 8, "BVS": 9,
    "BPL": 10, "BMI": 11, "BGE": 12, "BLT": 13, "BGT": 14, "BLE": 15,
}
_DB68 = {
    "DBT": 0, "DBF": 1, "DBRA": 1, "DBHI": 2, "DBLS": 3,
    "DBCC": 4, "DBHS": 4, "DBCS": 5, "DBLO": 5, "DBNE": 6,
    "DBEQ": 7, "DBVC": 8, "DBVS": 9, "DBPL": 10, "DBMI": 11,
    "DBGE": 12, "DBLT": 13, "DBGT": 14, "DBLE": 15,
}
_68_MAX = 0xFFFFFFFF
_TRAPCC = {
    "TRAPT": 0, "TRAPF": 1, "TRAPHI": 2, "TRAPLS": 3,
    "TRAPCC": 4, "TRAPCS": 5, "TRAPNE": 6, "TRAPEQ": 7,
    "TRAPVC": 8, "TRAPVS": 9, "TRAPPL": 10, "TRAPMI": 11,
    "TRAPGE": 12, "TRAPLT": 13, "TRAPGT": 14, "TRAPLE": 15,
}
_M68K_CR = {
    "SFC": 0x000, "DFC": 0x001, "CACR": 0x002,
    "TC": 0x003, "ITT0": 0x004, "ITT1": 0x005,
    "DTT0": 0x006, "DTT1": 0x007, "BUSCR": 0x008,
    "CAAR": 0x802, "USP": 0x800, "VBR": 0x801,
    "MSP": 0x803, "ISP": 0x804, "URP": 0x805,
    "SRP": 0x806, "MMUSR": 0x807, "PCR": 0x808,
}
_M68K_FP_FMT = {"L": 0, "S": 1, "X": 2, "P": 3, "W": 4, "D": 5, "B": 6}
_M68K_FP_SIZE = {"B": 1, "W": 2, "L": 4, "S": 4, "D": 8, "X": 12, "P": 12}
_M68K_FP_IMM = {"B": 2, "W": 2, "L": 4, "S": 4, "D": 8, "X": 12, "P": 12}
_M68K_FP_CTRL = {"FPIAR": 1, "FPSR": 2, "FPCR": 4}
_M68K_MMU_REGS = {
    "TC": (0x10, 4), "SRP": (0x12, 8), "CRP": (0x13, 8),
    "TT0": (0x02, 4), "TT1": (0x03, 4), "MMUSR": (0x18, 2),
}
_M68K_CACHE = {"DC": 1, "IC": 2, "BC": 3}
_M68K_PMMU_CC = {
    "BS": 0, "BC": 1, "LS": 2, "LC": 3, "SS": 4, "SC": 5,
    "AS": 6, "AC": 7, "WS": 8, "WC": 9, "IS": 10, "IC": 11,
    "GS": 12, "GC": 13, "CS": 14, "CC": 15,
}
_M68K_PBCC = {"PB" + k: v for k, v in _M68K_PMMU_CC.items()}
_M68K_PDBCC = {"PDB" + k: v for k, v in _M68K_PMMU_CC.items()}
_M68K_PSCC = {"PS" + k: v for k, v in _M68K_PMMU_CC.items()}
_M68K_PTRAPCC = {"PTRAP" + k: v for k, v in _M68K_PMMU_CC.items()}
_M68K_MODELS = {"68000", "68008", "68010", "68020", "68030",
                "68040", "68060"}
_M68K_LEVEL = {"68000": 0, "68008": 0, "68010": 1, "68020": 2,
               "68030": 3, "68040": 4, "68060": 5}
# Mnemonics that need a minimum CPU model.  The generic ``68000`` selector
# stays permissive (it is the whole family), while the explicit model
# selectors enforce these gates.
_M68K_MIN_LEVEL = {
    "MOVEC": 1, "MOVES": 1, "BKPT": 1, "RTD": 1,
    "CHK2": 2, "CMP2": 2, "CAS": 2, "CAS2": 2, "PACK": 2, "UNPK": 2,
    "EXTB": 2, "CALLM": 2, "RTM": 2, "MOVE16": 4,
    "CINVA": 4, "CINVL": 4, "CINVP": 4,
    "CPUSHA": 4, "CPUSHL": 4, "CPUSHP": 4,
    "PMOVE": 3, "PMOVEFD": 3, "PLOADR": 3, "PLOADW": 3,
    "PFLUSH": 3, "PFLUSHA": 3, "PFLUSHN": 3, "PFLUSHAN": 3,
    "PFLUSHR": 3, "PFLUSHS": 3, "PTESTR": 3, "PTESTW": 3,
    "PSAVE": 3, "PRESTORE": 3, "PVALID": 3,
    "LPSTOP": 5, "PLPAR": 5, "PLPAW": 5, "HALT": 5, "PULSE": 5,
}
_M68K_68851_ONLY = ({"PB" + k for k in _M68K_PMMU_CC} |
                    {"PDB" + k for k in _M68K_PMMU_CC} |
                    {"PS" + k for k in _M68K_PMMU_CC} |
                    {"PTRAP" + k for k in _M68K_PMMU_CC})

# 68030/68851 MMU status bits.
_MMU030_B = 0x8000
_MMU030_L = 0x4000
_MMU030_S = 0x2000
_MMU030_W = 0x0800
_MMU030_I = 0x0400
_MMU030_M = 0x0200
_MMU030_T = 0x0040
# 68040/68060 MMU status bits.
_MMU040_B = 0x0800
_MMU040_G = 0x0400
_MMU040_U1 = 0x0200
_MMU040_U0 = 0x0100
_MMU040_S = 0x0080
_MMU040_CM = 0x0060
_MMU040_M = 0x0010
_MMU040_WP = 0x0004
_MMU040_T = 0x0002
_MMU040_R = 0x0001


def _mmu_mask(bits: int) -> int:
    return 0xFFFFFFFF if bits >= 32 else (1 << bits) - 1


def m68k_variant(name: str) -> tuple[str, str]:
    key = name.strip().upper()
    copro = "fpu"
    model = key
    if "+68851" in key:
        model = key.split("+", 1)[0]
        copro = "68851"
    elif len(key) > 1 and key.endswith("P") and key[:-1] in _M68K_MODELS:
        model = key[:-1]
        copro = "68851"
    if model not in _M68K_MODELS:
        model = "68000"
    return model, copro

_M68K_FP_OP = {
    "FMOVE": 0x00, "FINT": 0x01, "FINTRZ": 0x03, "FSQRT": 0x04,
    "FLOGNP1": 0x06, "FETOXM1": 0x08, "FTANH": 0x09, "FATAN": 0x0A,
    "FSINH": 0x02, "FASIN": 0x0C, "FATANH": 0x0D, "FSIN": 0x0E,
    "FTAN": 0x0F, "FETOX": 0x10, "FTWOTOX": 0x11, "FTENTOX": 0x12,
    "FLOGN": 0x14, "FLOG10": 0x15, "FLOG2": 0x16, "FABS": 0x18,
    "FCOSH": 0x19, "FNEG": 0x1A, "FACOS": 0x1C, "FCOS": 0x1D,
    "FGETEXP": 0x1E, "FGETMAN": 0x1F, "FDIV": 0x20, "FMOD": 0x21,
    "FADD": 0x22, "FMUL": 0x23, "FSGLDIV": 0x24, "FREM": 0x25,
    "FSCALE": 0x26, "FSGLMUL": 0x27, "FSUB": 0x28, "FCMP": 0x38,
    "FTST": 0x3A,
}
_M68K_FP_UNARY = {
    "FINT", "FINTRZ", "FSQRT", "FLOGNP1", "FETOXM1", "FTANH",
    "FATAN", "FSINH", "FASIN", "FATANH", "FSIN", "FTAN", "FETOX",
    "FTWOTOX", "FTENTOX", "FLOGN", "FLOG10", "FLOG2", "FABS",
    "FCOSH", "FNEG", "FACOS", "FCOS", "FGETEXP", "FGETMAN", "FTST",
}
_M68K_FP_NAME = {v: k for k, v in _M68K_FP_OP.items()}
_M68K_FP_CC = {
    "F": 0x00, "EQ": 0x01, "OGT": 0x02, "OGE": 0x03, "OLT": 0x04,
    "OLE": 0x05, "OGL": 0x06, "OR": 0x07, "UN": 0x08, "UEQ": 0x09,
    "UGT": 0x0A, "UGE": 0x0B, "ULT": 0x0C, "ULE": 0x0D, "NE": 0x0E,
    "T": 0x0F, "SF": 0x10, "SEQ": 0x11, "GT": 0x12, "GE": 0x13,
    "LT": 0x14, "LE": 0x15, "GL": 0x16, "GLE": 0x17, "NGLE": 0x18,
    "NGL": 0x19, "NLE": 0x1A, "NLT": 0x1B, "NGE": 0x1C, "NGT": 0x1D,
    "SNE": 0x1E, "ST": 0x1F,
}
_M68K_FBCC = {"FB" + k: v for k, v in _M68K_FP_CC.items()}
_M68K_FSCC = {"FS" + k: v for k, v in _M68K_FP_CC.items()}
_M68K_FDBCC = {"FDB" + k: v for k, v in _M68K_FP_CC.items()}
_M68K_FP_EXTRA = ({"FMOVEM", "FMOVECR", "FSINCOS"} |
                  set(_M68K_FBCC) | set(_M68K_FSCC) | set(_M68K_FDBCC))
_M68K_FP_ROM = {
    0x00: math.pi, 0x0B: math.log10(2.0), 0x0C: math.e,
    0x0D: 1.0 / math.log(2.0), 0x0E: math.log10(math.e),
    0x0F: 0.0, 0x30: math.log(2.0), 0x31: math.log(10.0),
    0x32: 1.0, 0x33: 1e1, 0x34: 1e2, 0x35: 1e4, 0x36: 1e8,
    0x37: 1e16, 0x38: 1e32, 0x39: 1e64, 0x3A: 1e128, 0x3B: 1e256,
    0x3C: 1e512, 0x3D: 1e1024, 0x3E: 1e2048, 0x3F: 1e4096,
}
_BF68 = {
    "BFTST": 0xE8C0, "BFCHG": 0xEAC0, "BFCLR": 0xECC0,
    "BFSET": 0xEEC0, "BFEXTU": 0xE9C0, "BFEXTS": 0xEBC0,
    "BFFFO": 0xEDC0, "BFINS": 0xEFC0,
}


class Asm68k(Assembler):
    endian = "big"

    def __init__(self, model: str = "68000", copro: str = "fpu") -> None:
        self.model = model
        self.copro = copro

    def _split(self, mn: str) -> tuple[str, int]:
        if "." in mn:
            base, suf = mn.split(".", 1)
            if suf not in _S68:
                raise AsmError("bad 68000 size %r" % suf)
            return base, _S68[suf]
        return mn, _S68["W"]

    def _gate(self, base: str, size: int) -> None:
        """Reject instructions newer than the selected CPU model.

        ``68000``/``68008`` keep the historical permissive whole-family
        behaviour; every explicit model selector is strict.
        """
        level = _M68K_LEVEL.get(self.model, 0)
        if level == 0:
            return
        need = _M68K_MIN_LEVEL.get(base)
        if base in _TRAPCC or base in _BF68:
            need = 2
        if base in ("MULU", "MULS", "DIVU", "DIVS") and size == 2:
            need = 2
        if base in ("DIVUL", "DIVSL"):
            need = 2
        if base in _M68K_68851_ONLY or base in (
                "PSAVE", "PRESTORE", "PFLUSHR", "PFLUSHS", "PVALID"):
            if self.copro != "68851":
                raise AsmError("%s needs a 68851 PMMU" % base)
            need = 2
        if base in ("PMOVE", "PMOVEFD", "PLOADR", "PLOADW",
                    "PFLUSH", "PFLUSHA", "PFLUSHN", "PFLUSHAN",
                    "PTESTR", "PTESTW"):
            need = 2 if self.copro == "68851" else 3
        if need is not None and level < need:
            names = {1: "68010", 2: "68020", 3: "68030",
                     4: "68040", 5: "68060"}
            raise AsmError("%s needs a %s or later" %
                           (base, names[need]))

    def _is_dn(self, op: str) -> bool:
        return op.strip().upper() in _D68

    def _is_reg(self, op: str) -> bool:
        u = op.strip().upper()
        return u in _D68 or u in _A68

    def _bfield(self, spec: str, labels: dict) -> tuple[str, int, int]:
        m = re.fullmatch(
            r"(.+)\{\s*([^:}]+?)\s*:\s*([^}]+?)\s*\}", spec.strip())
        if not m:
            raise AsmError("68000 bit field needs {offset:width}")
        target = m.group(1).strip()
        codes = []
        for pos, text in enumerate((m.group(2), m.group(3))):
            item = text.strip().lstrip("#")
            if item.upper() in _D68:
                codes.append(0x20 | _D68[item.upper()])
                continue
            value = _int_value(item, labels)
            if pos == 1 and value == 32:
                codes.append(0)
            elif 0 <= value <= 31:
                codes.append(value)
            else:
                raise AsmError("68000 bit field offset/width out of range")
        return target, codes[0], codes[1]

    def _regmask(self, spec: str, reverse: bool = False) -> int:
        mask = 0
        for item in spec.split("/"):
            part = item.strip().upper()
            m = re.fullmatch(r"([DA])([0-7])-([DA])([0-7])", part)
            if m:
                if m.group(1) != m.group(3):
                    raise AsmError("bad 68000 register range")
                start, end = int(m.group(2)), int(m.group(4))
                if start > end:
                    start, end = end, start
                for n in range(start, end + 1):
                    bit = n if m.group(1) == "D" else 8 + n
                    if reverse:
                        bit = 15 - bit
                    mask |= 1 << bit
            elif re.fullmatch(r"[DA][0-7]", part):
                n = int(part[1])
                bit = n if part[0] == "D" else 8 + n
                if reverse:
                    bit = 15 - bit
                mask |= 1 << bit
            else:
                raise AsmError("bad 68000 register list")
        return mask

    def _disp_parts(self, text: str, labels: dict,
                    default_long: bool = False) -> tuple[int, bytes]:
        t = text.strip()
        if not t:
            return 1, b""
        suffix = None
        m = re.fullmatch(r"(.+)\.([WL])", t, re.I)
        if m:
            t = m.group(1).strip()
            suffix = m.group(2).upper()
        v = _int_value(t, labels)
        if suffix == "W":
            return 2, (v & 0xFFFF).to_bytes(2, "big")
        if suffix == "L":
            return 3, (v & 0xFFFFFFFF).to_bytes(4, "big")
        if default_long or not -32768 <= v <= 32767:
            return 3, (v & 0xFFFFFFFF).to_bytes(4, "big")
        return 2, (v & 0xFFFF).to_bytes(2, "big")

    def _index_bits(self, text: str) -> int:
        t = text.strip().upper()
        scale = 1
        if "*" in t:
            t, scale_s = t.split("*", 1)
            scale = int(scale_s)
        long_index = 0
        if t.endswith(".W"):
            t = t[:-2]
        elif t.endswith(".L"):
            t = t[:-2]
            long_index = 1
        if t in _D68:
            addr = 0
            reg = _D68[t]
        elif t in _A68:
            addr = 1
            reg = _A68[t]
        else:
            raise AsmError("bad 68000 index register")
        if scale not in (1, 2, 4, 8):
            raise AsmError("bad 68000 index scale")
        scale_bits = {1: 0, 2: 1, 4: 2, 8: 3}[scale]
        return (addr << 15) | (reg << 12) | (long_index << 11) | \
            (scale_bits << 9)

    def _full_ea(self, spec: str,
                 labels: dict) -> tuple[int, bytes] | None:
        s = spec.strip()
        if "[" not in s:
            return None
        m = re.fullmatch(r"\((.*)\)", s)
        if not m:
            return None
        content = m.group(1).strip()
        if "[" not in content:
            return None
        close = content.index("]")
        left = content[1:close].strip()
        right = content[close + 1:].strip()
        parts = [p.strip() for p in left.split(",")] if left else []
        if len(parts) < 2:
            return None
        bd_s = parts[0]
        base_s = parts[1].upper()
        idx_s = parts[2] if len(parts) > 2 else ""
        if base_s not in _A68 and base_s != "PC":
            return None
        right_parts = [p.strip() for p in right.lstrip(",").split(",")] \
            if right else []
        post = False
        if idx_s:
            index = idx_s
            od_s = right_parts[1] if len(right_parts) > 1 else (
                right_parts[0] if right_parts else "")
            if right_parts and re.fullmatch(
                    r"[DA][0-7](?:\.[WL])?(?:\*[1248])?",
                    right_parts[0], re.I):
                od_s = right_parts[1] if len(right_parts) > 1 else ""
        elif right_parts and re.fullmatch(
                r"[DA][0-7](?:\.[WL])?(?:\*[1248])?",
                right_parts[0], re.I):
            index = right_parts[0]
            post = True
            od_s = right_parts[1] if len(right_parts) > 1 else ""
        else:
            index = ""
            od_s = right_parts[0] if right_parts else ""
        bd_code, bd_bytes = self._disp_parts(bd_s, labels)
        od_code, od_bytes = self._disp_parts(od_s, labels, True)
        idxbits = self._index_bits(index) if index else 0
        if index:
            is_sup = 0
            i_is = (4 + od_code) if post else od_code
        else:
            is_sup = 1
            i_is = od_code
        ext = idxbits | 0x0100 | (is_sup << 6) | (bd_code << 4) | i_is
        mode = 0x3B if base_s == "PC" else (0x30 | _A68[base_s])
        return mode, ext.to_bytes(2, "big") + bd_bytes + od_bytes

    def _ea(self, spec: str, size: int,
            labels: dict) -> tuple[int, bytes]:
        full = self._full_ea(spec, labels)
        if full is not None:
            return full
        s = spec.strip()
        if s.startswith("#"):
            v = _int_value(s[1:], labels)
            if size == 2:
                return 0x3C, (v & 0xFFFFFFFF).to_bytes(4, "big")
            return 0x3C, (v & 0xFFFF).to_bytes(2, "big")
        u = s.upper()
        if u in _D68:
            return _D68[u], b""
        if u in _A68:
            return 0x08 | _A68[u], b""
        m = re.fullmatch(r"\(\s*(\$[0-9A-Fa-f]+|0x[0-9A-Fa-f]+)\s*\)"
                         r"\.([WL])", s, re.I)
        if m:
            value = _int_value(m.group(1), labels)
            if m.group(2).upper() == "W":
                return 0x38, (value & 0xFFFF).to_bytes(2, "big")
            return 0x39, (value & 0xFFFFFFFF).to_bytes(4, "big")
        m = re.fullmatch(r"-\(\s*(A[0-7]|SP)\s*\)", s, re.I)
        if m:
            return 0x20 | _A68[m.group(1).upper()], b""
        m = re.fullmatch(r"\(\s*(A[0-7]|SP)\s*\)\+", s, re.I)
        if m:
            return 0x18 | _A68[m.group(1).upper()], b""
        m = re.fullmatch(r"\(\s*(A[0-7]|SP)\s*\)", s, re.I)
        if m:
            return 0x10 | _A68[m.group(1).upper()], b""
        m = re.fullmatch(r"([^,()]+)\(\s*(A[0-7]|SP)\s*\)", s, re.I)
        if m:
            d = _int_value(m.group(1), labels) & 0xFFFF
            return 0x28 | _A68[m.group(2).upper()], d.to_bytes(2, "big")
        m = re.fullmatch(r"\(\s*([^,]+)\s*,\s*(A[0-7]|SP)\s*\)", s, re.I)
        if m:
            d = _int_value(m.group(1), labels) & 0xFFFF
            return 0x28 | _A68[m.group(2).upper()], d.to_bytes(2, "big")
        m = re.fullmatch(
            r"(?:\(\s*([^,]+)\s*,\s*(A[0-7]|SP|PC)\s*,\s*"
            r"(D[0-7]|A[0-7])(?:\.([WL]))?\s*\)|"
            r"([^,()]+)\(\s*(A[0-7]|SP|PC)\s*,\s*"
            r"(D[0-7]|A[0-7])(?:\.([WL]))?\s*\))",
            s, re.I)
        if m:
            disp_s = m.group(1) if m.group(1) is not None else m.group(5)
            base_s = m.group(2) if m.group(2) is not None else m.group(6)
            idx_s = m.group(3) if m.group(3) is not None else m.group(7)
            sz_s = m.group(4) if m.group(4) is not None else m.group(8)
            d = _int_value(disp_s, labels)
            if not -128 <= d <= 127:
                raise AsmError("68000 index displacement out of range")
            idx = idx_s.upper()
            ext = ((1 if idx.startswith("A") else 0) << 15) | \
                ((int(idx[1]) & 7) << 12)
            if sz_s and sz_s.upper() == "L":
                ext |= 1 << 11
            ext |= d & 0xFF
            base = base_s.upper()
            if base == "PC":
                return 0x3B, ext.to_bytes(2, "big")
            return 0x30 | _A68[base], ext.to_bytes(2, "big")
        v = _int_value(s, labels)
        return 0x39, (v & 0xFFFFFFFF).to_bytes(4, "big")

    def _mmu_fc(self, text: str, labels: dict) -> int:
        u = text.strip().upper()
        if u in ("SFC", "DFC"):
            return 0 if u == "SFC" else 1
        if u.startswith("#"):
            return 0x10 | (_int_value(u[1:], labels) & 7)
        if u in _D68:
            return 0x08 | _D68[u]
        raise AsmError("bad 68000 function code")

    def _mmu_ea(self, spec: str, size: int,
                labels: dict) -> tuple[int, bytes]:
        ea, ext = self._ea(spec, 2 if size >= 4 else 1, labels)
        mode = (ea >> 3) & 7
        reg = ea & 7
        if mode in (0, 1, 3, 4) or (mode == 7 and reg >= 2):
            raise AsmError("bad 68000 MMU effective address")
        return ea, ext

    @staticmethod
    def _fp_reg(name: str) -> int:
        m = re.fullmatch(r"FP([0-7])", name.strip(), re.I)
        if not m:
            raise AsmError("68000 FPU register expected")
        return int(m.group(1))

    def _fp_split(self, mn: str) -> tuple[str, str | None]:
        parts = mn.upper().split(".", 1)
        base = parts[0]
        suffix = parts[1] if len(parts) > 1 else None
        if suffix is not None and suffix not in _M68K_FP_SIZE:
            raise AsmError("bad 68000 FPU format %r" % suffix)
        return base, suffix

    def _fp_regmask(self, spec: str, pre: bool = False) -> int:
        mask = 0
        for item in spec.split("/"):
            part = item.strip().upper()
            m = re.fullmatch(r"FP([0-7])\s*-\s*FP([0-7])", part)
            regs: tuple[int, ...] | range
            if m:
                start, end = int(m.group(1)), int(m.group(2))
                if start > end:
                    start, end = end, start
                regs = range(start, end + 1)
            else:
                regs = (self._fp_reg(part),)
            for n in regs:
                mask |= 1 << (n if pre else 7 - n)
        return mask & 0xFF

    @staticmethod
    def _fp_ctrl_list(spec: str) -> int:
        mask = 0
        for item in spec.split("/"):
            part = item.strip().upper()
            if part not in _M68K_FP_CTRL:
                raise AsmError("68000 FPU control register expected")
            mask |= _M68K_FP_CTRL[part]
        return mask

    @staticmethod
    def _fp_is_ctrl(spec: str) -> bool:
        return any(x.strip().upper() in _M68K_FP_CTRL
                   for x in spec.split("/"))

    @staticmethod
    def _fp_is_list(spec: str) -> bool:
        u = spec.strip().upper()
        return u.startswith("FP") or re.fullmatch(r"D[0-7]", u) is not None

    def _fp_encode_movem(self, mn: str, ops: list[str], pc: int,
                         labels: dict) -> bytes:
        base, suffix = self._fp_split(mn)
        if len(ops) != 2:
            raise AsmError("68000 FMOVEM needs two operands")
        src, dst = ops
        control = (self._fp_is_ctrl(src) or self._fp_is_ctrl(dst))
        if suffix is None:
            suffix = "L" if control else "X"
        if control:
            if suffix != "L":
                raise AsmError("68000 FMOVEM control registers need .L")
            if self._fp_is_ctrl(src):
                list_bits = self._fp_ctrl_list(src)
                ea_text, store = dst, True
            else:
                list_bits = self._fp_ctrl_list(dst)
                ea_text, store = src, False
            ea, ext = self._ea(ea_text, 2, labels)
            cmd = (0xA000 if store else 0x8000) | (list_bits << 10)
            return (0xF200 | ea).to_bytes(2, "big") + \
                cmd.to_bytes(2, "big") + ext
        if suffix != "X":
            raise AsmError("68000 FMOVEM data registers need .X")
        if self._fp_is_list(src):
            list_spec, ea_text, store = src, dst, True
        elif self._fp_is_list(dst):
            list_spec, ea_text, store = dst, src, False
        else:
            raise AsmError("68000 FMOVEM needs a register list or Dn")
        pre = bool(re.fullmatch(r"-\(\s*(A[0-7]|SP)\s*\)",
                                ea_text.strip(), re.I))
        post = bool(re.fullmatch(r"\(\s*(A[0-7]|SP)\s*\)\+",
                                 ea_text.strip(), re.I))
        if pre and not store:
            raise AsmError("68000 FMOVEM predecrement must store")
        if post and store:
            raise AsmError("68000 FMOVEM postincrement must load")
        mode = 0 if pre else 2
        dynamic = False
        dreg = _D68.get(list_spec.strip().upper())
        if dreg is not None:
            dynamic = True
            list_field = (dreg << 4) & 0x70
        else:
            list_field = self._fp_regmask(list_spec, pre)
        if dynamic:
            mode |= 1
        cmd = 0xC000 | (0x2000 if store else 0) | (mode << 11) | list_field
        ea, ext = self._ea(ea_text, 2, labels)
        return (0xF200 | ea).to_bytes(2, "big") + \
            cmd.to_bytes(2, "big") + ext

    def _fp_encode_movecr(self, mn: str, ops: list[str], pc: int,
                          labels: dict) -> bytes:
        if len(ops) != 2:
            raise AsmError("68000 FMOVECR needs two operands")
        offset = _int_value(ops[0].lstrip("#"), labels)
        if not 0 <= offset <= 0x7F:
            raise AsmError("68000 FMOVECR offset out of range")
        n = self._fp_reg(ops[1])
        cmd = 0x5C00 | (n << 7) | offset
        return b"\xF2\x00" + cmd.to_bytes(2, "big")

    def _fp_encode_bcc(self, mn: str, ops: list[str], pc: int,
                       labels: dict) -> bytes:
        base, suffix = self._fp_split(mn)
        cc = _M68K_FBCC[base]
        if len(ops) != 1:
            raise AsmError("68000 FBcc needs one target")
        off = _int_value(ops[0], labels) - (pc + 2)
        if suffix == "L":
            return (0xF0C0 | cc).to_bytes(2, "big") + \
                (off & 0xFFFFFFFF).to_bytes(4, "big")
        if not -32768 <= off <= 32767:
            raise AsmError("68000 FBcc branch out of range")
        return (0xF080 | cc).to_bytes(2, "big") + \
            (off & 0xFFFF).to_bytes(2, "big")

    def _fp_encode_scc(self, mn: str, ops: list[str], pc: int,
                       labels: dict) -> bytes:
        base, _ = self._fp_split(mn)
        cc = _M68K_FSCC[base]
        if len(ops) != 1:
            raise AsmError("68000 FScc needs one operand")
        ea, ext = self._ea(ops[0], 0, labels)
        if (ea >> 3) & 7 == 1:
            raise AsmError("68000 FScc cannot write an address register")
        return (0xF040 | ea).to_bytes(2, "big") + \
            cc.to_bytes(2, "big") + ext

    def _fp_encode_dbcc(self, mn: str, ops: list[str], pc: int,
                        labels: dict) -> bytes:
        base, _ = self._fp_split(mn)
        cc = _M68K_FDBCC[base]
        if len(ops) != 2:
            raise AsmError("68000 FDBcc needs Dn and a target")
        dn = _D68.get(ops[0].strip().upper())
        if dn is None:
            raise AsmError("68000 FDBcc needs a data register")
        off = _int_value(ops[1], labels) - (pc + 4)
        if not -32768 <= off <= 32767:
            raise AsmError("68000 FDBcc branch out of range")
        return (0xF048 | dn).to_bytes(2, "big") + \
            cc.to_bytes(2, "big") + (off & 0xFFFF).to_bytes(2, "big")

    def _fp_encode_sincos(self, mn: str, ops: list[str], pc: int,
                          labels: dict) -> bytes:
        base, suffix = self._fp_split(mn)
        if len(ops) != 2:
            raise AsmError("68000 FSINCOS needs source and FPc:FPs")
        m = re.fullmatch(r"\s*FP([0-7])\s*:\s*FP([0-7])\s*",
                         ops[1], re.I)
        if not m:
            raise AsmError("68000 FSINCOS destination must be FPc:FPs")
        cosine, sine = int(m.group(1)), int(m.group(2))
        src = ops[0]
        field = (cosine << 7) | 0x30 | sine
        if src.strip().upper().startswith("FP") and not src.startswith("#"):
            source = _D68.get("D" + src.strip().upper()[2:])
            if source is None:
                raise AsmError("bad 68000 FSINCOS register")
            return (0xF200 | source).to_bytes(2, "big") + \
                field.to_bytes(2, "big")
        if suffix is None:
            raise AsmError("68000 FSINCOS memory operand needs a format")
        fmt = _M68K_FP_FMT[suffix]
        if src.startswith("#"):
            return b"\xF2\x3C" + \
                (0x4000 | (fmt << 10) | field).to_bytes(2, "big") + \
                self._fp_imm(src, suffix, labels)
        ea, ext = self._ea(src, 2, labels)
        cmd = 0x4000 | (fmt << 10) | field
        return (0xF200 | ea).to_bytes(2, "big") + \
            cmd.to_bytes(2, "big") + ext

    @staticmethod
    def _fp_cond(cc: int, fpcc: int) -> bool:
        n = (fpcc >> 3) & 1
        z = (fpcc >> 2) & 1
        nan = fpcc & 1
        if cc == 0x00:
            return False
        if cc == 0x01:
            return bool(z)
        if cc == 0x02:
            return not nan and not z and not n
        if cc == 0x03:
            return not nan and not n
        if cc == 0x04:
            return not nan and bool(n)
        if cc == 0x05:
            return not nan and bool(n or z)
        if cc == 0x06:
            return not nan and not z
        if cc == 0x07:
            return not nan
        if cc == 0x08:
            return bool(nan)
        if cc == 0x09:
            return bool(nan or z)
        if cc == 0x0A:
            return bool(nan or (not z and not n))
        if cc == 0x0B:
            return bool(nan or not n)
        if cc == 0x0C:
            return bool(nan or n)
        if cc == 0x0D:
            return bool(nan or n or z)
        if cc == 0x0E:
            return bool(nan or not z)
        if cc == 0x0F:
            return True
        if cc == 0x10:
            return False
        if cc == 0x11:
            return bool(z)
        if cc == 0x12:
            return not nan and not z and not n
        if cc == 0x13:
            return not nan and not n
        if cc == 0x14:
            return not nan and bool(n)
        if cc == 0x15:
            return not nan and bool(n or z)
        if cc == 0x16:
            return not nan and not z
        if cc == 0x17:
            return not nan
        if cc == 0x18:
            return bool(nan or n or z)
        if cc == 0x19:
            return bool(nan or z)
        if cc == 0x1A:
            return bool(nan or (not n and not z))
        if cc == 0x1B:
            return bool(nan or not n)
        if cc == 0x1C:
            return bool(nan or n)
        if cc == 0x1D:
            return bool(nan or n or z)
        if cc == 0x1E:
            return bool(nan or not z)
        return True

    @staticmethod
    def _ext_to_float(raw: int) -> float:
        sign = (raw >> 79) & 1
        exp = (raw >> 64) & 0x7FFF
        mant = raw & ((1 << 64) - 1)
        if exp == 0x7FFF:
            value = math.inf if mant in (0, 1 << 63) else math.nan
        elif exp == 0:
            value = math.ldexp(mant / (1 << 63), -16382) if mant else 0.0
        else:
            value = math.ldexp(mant / (1 << 63), exp - 16383)
        return -value if sign else value

    @staticmethod
    def _float_to_ext(value: float) -> bytes:
        if math.isnan(value):
            raw = (0x7FFF << 64) | (1 << 63) | (1 << 62)
        elif math.isinf(value):
            raw = (0x7FFF << 64) | (1 << 63)
        elif value == 0.0:
            raw = 0
        else:
            sign = 1 if value < 0 else 0
            m, e = math.frexp(abs(value))
            exp = e - 1 + 16383
            if exp >= 0x7FFF:
                raw = (sign << 79) | (0x7FFF << 64) | (1 << 63)
            elif exp <= 0:
                raw = sign << 79
            else:
                mant = int(m * (1 << 64) + 0.5)
                if mant >= (1 << 64):
                    mant >>= 1
                    exp += 1
                raw = (sign << 79) | (exp << 64) | \
                    (mant & ((1 << 64) - 1))
        return raw.to_bytes(12, "big")

    @staticmethod
    def _packed_to_float(raw: int) -> float:
        word5 = (raw >> 80) & 0xFFFF
        word4 = (raw >> 64) & 0xFFFF
        frac = raw & ((1 << 64) - 1)
        sign = (word5 >> 15) & 1
        esign = (word5 >> 14) & 1
        ybits = (word5 >> 12) & 3
        exp = ((word5 >> 8) & 0xF) * 100 + \
            ((word5 >> 4) & 0xF) * 10 + (word5 & 0xF)
        intdigit = (word4 >> 12) & 0xF
        if esign and ybits == 3 and exp == 0xFFF:
            if frac == 0 and intdigit == 0:
                value = math.inf
            else:
                return math.nan
        else:
            digits = str(intdigit)
            for i in range(16):
                digits += str((frac >> (4 * (15 - i))) & 0xF)
            value = int(digits) / (10.0 ** 16)
            if esign:
                exp = -exp
            try:
                value *= 10.0 ** exp
            except OverflowError:
                value = math.inf
        return -value if sign else value

    @staticmethod
    def _float_to_packed(value: float, k: int = 0) -> bytes:
        if math.isnan(value):
            word5 = 0x7FFF
            return ((word5 << 80) | (1 << 64) | 1).to_bytes(12, "big")
        sign = 1 if math.copysign(1.0, value) < 0 else 0
        a = abs(value)
        if math.isinf(a):
            word5 = (sign << 15) | (1 << 14) | 0x0FFF
            return (word5 << 80).to_bytes(12, "big")
        if k < 0:
            a = round(a, -k)
        elif k > 0:
            a = float("%.*e" % (k - 1, a))
        else:
            a = float(round(a))
        if a == 0.0:
            word5 = sign << 15
            return (word5 << 80).to_bytes(12, "big")
        exp = int(math.floor(math.log10(a)))
        scaled = a / (10.0 ** exp)
        if scaled >= 10.0:
            exp += 1
            scaled /= 10.0
        digits = "%0.16f" % scaled
        digits = digits.replace(".", "")
        if len(digits) < 17:
            digits += "0" * (17 - len(digits))
        digits = digits[:17]
        se = 1 if exp < 0 else 0
        e = abs(exp)
        if e > 999:
            e = 999
        word5 = (sign << 15) | (se << 14) | \
            (((e // 100) & 0xF) << 8) | (((e // 10) % 10) << 4) | (e % 10)
        word4 = (int(digits[0]) & 0xF) << 12
        frac = int(digits[1:17], 16) & ((1 << 64) - 1)
        raw = (word5 << 80) | (word4 << 64) | frac
        return raw.to_bytes(12, "big")

    def _fp_imm(self, raw: str, fmt: str, labels: dict) -> bytes:
        text = raw.lstrip("#").strip()
        if fmt in ("B", "W", "L"):
            value = _int_value(text, labels)
            size = _M68K_FP_IMM[fmt]
            return (value & ((1 << (8 * size)) - 1)).to_bytes(size, "big")
        if text.startswith("$") or text.lower().startswith("0x"):
            value = _int_value(text, labels)
            size = _M68K_FP_IMM[fmt]
            return (value & ((1 << (8 * size)) - 1)).to_bytes(size, "big")
        if fmt == "S":
            return struct.pack(">f", float(text))
        if fmt == "D":
            return struct.pack(">d", float(text))
        if fmt == "P":
            return self._float_to_packed(float(text))
        raise AsmError("68000 FPU extended immediates are not modelled")

    def _fp_size(self, mn: str, ops: list[str]) -> int:
        base, suffix = self._fp_split(mn)
        if base == "FMOVEM":
            if self._fp_is_ctrl(ops[0]) or self._fp_is_ctrl(ops[1]):
                ea_text = ops[1] if self._fp_is_ctrl(ops[0]) else ops[0]
            else:
                listish = (ops[0].strip().upper().startswith("FP") or
                           re.fullmatch(r"D[0-7]", ops[0].strip(), re.I))
                ea_text = ops[1] if listish else ops[0]
            _, ext = self._ea(ea_text, 2, _AnyLabels())
            return 4 + len(ext)
        if base == "FMOVECR":
            return 4
        if base in _M68K_FBCC:
            return 6 if suffix == "L" else 4
        if base in _M68K_FSCC:
            _, ext = self._ea(ops[0], 0, _AnyLabels())
            return 2 + len(ext)
        if base in _M68K_FDBCC:
            return 6
        if base == "FSINCOS":
            src = ops[0]
            if src.strip().upper().startswith("FP") and not src.startswith("#"):
                return 4
            if src.startswith("#"):
                return 4 + _M68K_FP_IMM.get(suffix or "", 4)
            _, ext = self._ea(src, 2, _AnyLabels())
            return 4 + len(ext)
        if base == "FMOVE" and (self._fp_is_ctrl(ops[0]) or
                                self._fp_is_ctrl(ops[1])):
            ea_text = ops[1] if self._fp_is_ctrl(ops[0]) else ops[0]
            _, ext = self._ea(ea_text, 2, _AnyLabels())
            return 4 + len(ext)
        if base not in _M68K_FP_OP:
            raise AsmError("unknown 68000 FPU instruction %s" % mn)
        if base in _M68K_FP_UNARY:
            if len(ops) == 1:
                return 4
        if len(ops) != 2:
            raise AsmError("68000 FPU instruction needs two operands")
        src, dst = ops
        if src.upper().startswith("FP") and dst.upper().startswith("FP"):
            return 4
        if suffix is None:
            raise AsmError("68000 FPU memory operand needs a format suffix")
        if dst.upper().startswith("FP"):
            if src.startswith("#"):
                return 4 + _M68K_FP_IMM.get(suffix or "", 4)
            _, ext = self._ea(src, 2, _AnyLabels())
            return 4 + len(ext)
        if src.upper().startswith("FP"):
            dst_text = re.sub(r"\s*\{\s*#?\s*-?\d+\s*\}\s*$", "", dst)
            _, ext = self._ea(dst_text, 2, _AnyLabels())
            return 4 + len(ext)
        raise AsmError("bad 68000 FPU operands")

    def _fp_encode_ctrl(self, ops: list[str], labels: dict) -> bytes:
        if self._fp_is_ctrl(ops[0]):
            list_bits = self._fp_ctrl_list(ops[0])
            ea_text, store = ops[1], True
        else:
            list_bits = self._fp_ctrl_list(ops[1])
            ea_text, store = ops[0], False
        ea, ext = self._ea(ea_text, 2, labels)
        cmd = (0xA000 if store else 0x8000) | (list_bits << 10)
        return (0xF200 | ea).to_bytes(2, "big") + \
            cmd.to_bytes(2, "big") + ext

    def _fp_encode(self, mn: str, ops: list[str], pc: int,
                   labels: dict) -> bytes:
        base, suffix = self._fp_split(mn)
        if base == "FMOVEM":
            return self._fp_encode_movem(mn, ops, pc, labels)
        if base == "FMOVECR":
            return self._fp_encode_movecr(mn, ops, pc, labels)
        if base in _M68K_FBCC:
            return self._fp_encode_bcc(mn, ops, pc, labels)
        if base in _M68K_FSCC:
            return self._fp_encode_scc(mn, ops, pc, labels)
        if base in _M68K_FDBCC:
            return self._fp_encode_dbcc(mn, ops, pc, labels)
        if base == "FSINCOS":
            return self._fp_encode_sincos(mn, ops, pc, labels)
        if base == "FMOVE" and (self._fp_is_ctrl(ops[0]) or
                                self._fp_is_ctrl(ops[1])):
            return self._fp_encode_ctrl(ops, labels)
        extcode = _M68K_FP_OP[base]
        if base in _M68K_FP_UNARY:
            if len(ops) == 1:
                n = self._fp_reg(ops[0])
                cmd = (n << 10) | (n << 7) | extcode
                return b"\xF2\x00" + cmd.to_bytes(2, "big")
        if len(ops) != 2:
            raise AsmError("68000 FPU instruction needs two operands")
        src, dst = ops
        if src.upper().startswith("FP") and dst.upper().startswith("FP"):
            m = self._fp_reg(src)
            n = self._fp_reg(dst)
            cmd = (m << 10) | (n << 7) | extcode
            return b"\xF2\x00" + cmd.to_bytes(2, "big")
        if suffix is None:
            raise AsmError("68000 FPU memory operand needs a format suffix")
        fmt = _M68K_FP_FMT[suffix]
        if dst.upper().startswith("FP"):
            n = self._fp_reg(dst)
            if src.startswith("#"):
                cmd = 0x4000 | (fmt << 10) | (n << 7) | extcode
                return b"\xF2\x3C" + cmd.to_bytes(2, "big") + \
                    self._fp_imm(src, suffix, labels)
            ea, ext = self._ea(src, 2, labels)
            cmd = 0x4000 | (fmt << 10) | (n << 7) | extcode
            return (0xF200 | ea).to_bytes(2, "big") + \
                cmd.to_bytes(2, "big") + ext
        if src.upper().startswith("FP"):
            if base != "FMOVE":
                raise AsmError("only FMOVE writes an FP register to memory")
            m = self._fp_reg(src)
            k = 0
            dst_text = dst
            km = re.fullmatch(r"(.+?)\s*\{\s*#?\s*(-?\d+)\s*\}\s*",
                              dst_text)
            if km:
                dst_text = km.group(1)
                k = int(km.group(2))
            ea, ext = self._ea(dst_text, 2, labels)
            cmd = 0x6000 | (fmt << 10) | (m << 7)
            if suffix == "P":
                cmd |= (k & 0x7F)
            return (0xF200 | ea).to_bytes(2, "big") + \
                cmd.to_bytes(2, "big") + ext
        raise AsmError("bad 68000 FPU operands")

    def _size(self, mn: str, ops: list[str]) -> int:
        rawbase = mn.upper().split(".", 1)[0]
        if rawbase in _M68K_FP_OP or rawbase in _M68K_FP_EXTRA:
            return self._fp_size(mn, ops)
        base, size = self._split(mn)
        self._gate(base, size)
        if base in ("NOP", "RTS", "RTR", "TRAP", "MOVEQ",
                    "HALT", "PULSE", "PLPAR", "PLPAW"):
            return 2
        if base == "LPSTOP":
            return 6
        if base == "MOVEP":
            return 4
        if base == "BKPT":
            return 2
        if base == "RTD":
            return 4
        if base == "EXTB":
            return 2
        if base == "MOVEC":
            return 4
        if base in _TRAPCC:
            return 2 if not ops else (4 if size == 1 else 6)
        if base in ("CHK2", "CMP2"):
            _, es = self._ea(ops[0], size, _AnyLabels())
            return 4 + len(es)
        if base == "CAS":
            _, es = self._ea(ops[2], size, _AnyLabels())
            return 4 + len(es)
        if base == "CAS2":
            return 6
        if base == "MOVES":
            if self._is_reg(ops[0]):
                _, es = self._ea(ops[1], size, _AnyLabels())
            else:
                _, es = self._ea(ops[0], size, _AnyLabels())
            return 4 + len(es)
        if base in ("PACK", "UNPK"):
            return 4
        if base in _BF68:
            spec = ops[1] if base == "BFINS" else ops[0]
            target, _, _ = self._bfield(spec, _AnyLabels())
            _, es = self._ea(target, 2, _AnyLabels())
            return 4 + len(es)
        if base == "CHK":
            _, es = self._ea(ops[0], 1, _AnyLabels())
            return 2 + len(es)
        if base == "MOVE" and any(
                o.strip().upper() in ("SR", "CCR", "USP") for o in ops):
            if "USP" in (o.strip().upper() for o in ops):
                return 2
            if ops[1].strip().upper() in ("SR", "CCR"):
                _, es = self._ea(ops[0], 1, _AnyLabels())
            else:
                _, es = self._ea(ops[1], 1, _AnyLabels())
            return 2 + len(es)
        if base in ("ANDI", "ORI", "EORI") and \
                ops[1].strip().upper() in ("CCR", "SR"):
            return 4
        if base in ("MOVE", "MOVEA"):
            _, es = self._ea(ops[0], size, _AnyLabels())
            _, ed = self._ea(ops[1], size, _AnyLabels())
            return 2 + len(es) + len(ed)
        if base in ("ADDQ", "SUBQ"):
            _, es = self._ea(ops[1], size, _AnyLabels())
            return 2 + len(es)
        if base in ("ADDX", "SUBX", "RTM"):
            return 2
        if base == "CALLM":
            _, es = self._ea(ops[1], 2, _AnyLabels())
            return 4 + len(es)
        if base in ("ADD", "SUB", "CMP", "AND", "OR", "EOR"):
            if self._is_dn(ops[1]) or base == "CMP":
                _, es = self._ea(ops[0], size, _AnyLabels())
                return 2 + len(es)
            _, ed = self._ea(ops[1], size, _AnyLabels())
            return 2 + len(ed)
        if base in ("CLR", "INC", "DEC", "TST"):
            _, es = self._ea(ops[0], size, _AnyLabels())
            return 2 + len(es)
        if base in ("LEA", "JMP", "JSR"):
            _, es = self._ea(ops[0], size, _AnyLabels())
            return 2 + len(es)
        if base in _B68:
            if mn.upper().endswith(".W"):
                return 4
            if mn.upper().endswith(".L"):
                return 6
            return 2
        if base in _DB68:
            return 4
        if base in ("ADDI", "SUBI", "CMPI", "ANDI", "ORI", "EORI"):
            _, es = self._ea(ops[1], size, _AnyLabels())
            return 2 + (4 if size == 2 else 2) + len(es)
        if base in ("ADDA", "SUBA", "CMPA"):
            _, es = self._ea(ops[0], size, _AnyLabels())
            return 2 + len(es)
        if base in ("NEG", "NEGX", "NOT"):
            _, es = self._ea(ops[0], size, _AnyLabels())
            return 2 + len(es)
        if base in ("SWAP", "EXT", "EXG", "UNLK", "TRAPV", "RESET",
                    "RTE", "ILLEGAL", "ABCD", "SBCD", "NBCD", "CMPM"):
            return 2
        if base in ("MULU", "MULS", "DIVU", "DIVS", "DIVUL", "DIVSL"):
            if size == 2:
                _, es = self._ea(ops[0], 2, _AnyLabels())
                return 4 + len(es)
            _, es = self._ea(ops[0], 1, _AnyLabels())
            return 2 + len(es)
        if base == "LINK":
            return 6 if size == 2 else 4
        if base == "STOP":
            return 4
        if base == "PEA":
            _, es = self._ea(ops[0], 2, _AnyLabels())
            return 2 + len(es)
        if base in ("ASL", "ASR", "LSL", "LSR", "ROL", "ROR",
                    "ROXL", "ROXR"):
            if len(ops) == 1:
                _, es = self._ea(ops[0], 1, _AnyLabels())
                return 2 + len(es)
            return 2
        if base in ("BTST", "BCHG", "BCLR", "BSET"):
            _, es = self._ea(ops[1], 0, _AnyLabels())
            return (4 if ops[0].startswith("#") else 2) + len(es)
        if base in ("ST", "SF", "SHI", "SLS", "SCC", "SCS", "SNE",
                    "SEQ", "SVC", "SVS", "SPL", "SMI", "SGE", "SLT",
                    "SGT", "SLE", "TAS"):
            _, es = self._ea(ops[0], 0, _AnyLabels())
            return 2 + len(es)
        if base == "MOVEM":
            ea = ops[1] if ops[0].upper().startswith(("D", "A")) else ops[0]
            _, es = self._ea(ea, size, _AnyLabels())
            return 4 + len(es)
        if base == "MOVE16":
            if ops[0].strip().startswith("(") and \
                    ops[1].strip().startswith("(") and \
                    ops[0].strip().endswith("+") and \
                    ops[1].strip().endswith("+"):
                return 4
            return 6
        if self.copro == "68851":
            if base in _M68K_PBCC:
                return 6 if size == 2 else 4
            if base in _M68K_PDBCC:
                return 6
            if base in _M68K_PSCC:
                _, es = self._ea(ops[0], 0, _AnyLabels())
                return 4 + len(es)
            if base in _M68K_PTRAPCC:
                return 4 if not ops else (6 if size == 1 else 8)
        if base in ("PSAVE", "PRESTORE"):
            _, es = self._mmu_ea(ops[0], 4, _AnyLabels())
            return 2 + len(es)
        if base in ("PFLUSHR", "PVALID"):
            _, es = self._mmu_ea(ops[1] if base == "PVALID" else ops[0],
                                 4, _AnyLabels())
            return 4 + len(es)
        if base == "PFLUSHS" and len(ops) in (2, 3):
            if len(ops) == 3:
                _, es = self._mmu_ea(ops[2], 4, _AnyLabels())
                return 4 + len(es)
            return 4
        if base == "PFLUSH" and len(ops) in (2, 3):
            if len(ops) == 3:
                _, es = self._mmu_ea(ops[2], 4, _AnyLabels())
                return 4 + len(es)
            return 4
        if base in ("PTESTR", "PTESTW") and len(ops) >= 3:
            _, es = self._mmu_ea(ops[1], 4, _AnyLabels())
            return 4 + len(es)
        if base in ("CINVA", "CINVL", "CINVP", "CPUSHA", "CPUSHL",
                    "CPUSHP", "PFLUSHA", "PFLUSHAN", "PFLUSH",
                    "PFLUSHN", "PTESTR", "PTESTW"):
            return 2
        if base in ("PMOVE", "PMOVEFD"):
            op0 = ops[0].strip().upper()
            op1 = ops[1].strip().upper()
            name = op1 if op1 in _M68K_MMU_REGS else op0
            if name not in _M68K_MMU_REGS:
                raise AsmError("68000 PMOVE needs an MMU register")
            size = _M68K_MMU_REGS[name][1]
            ea_text = ops[0] if op1 in _M68K_MMU_REGS else ops[1]
            _, es = self._mmu_ea(ea_text, size, _AnyLabels())
            return 4 + len(es)
        if base in ("PLOADR", "PLOADW"):
            _, es = self._mmu_ea(ops[1], 4, _AnyLabels())
            return 4 + len(es)
        raise AsmError("unknown 68000 instruction %s" % mn)

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict) -> bytes:
        rawbase = mn.upper().split(".", 1)[0]
        if rawbase in _M68K_FP_OP or rawbase in _M68K_FP_EXTRA:
            return self._fp_encode(mn, ops, pc, labels)
        base, size = self._split(mn)
        self._gate(base, size)
        if base == "NOP":
            return b"\x4E\x71"
        if base == "HALT":
            return b"\x4A\xC8"
        if base == "PULSE":
            return b"\x4A\xCC"
        if base == "LPSTOP":
            value = _int_value(ops[0].lstrip("#"), labels) & 0xFFFF
            return b"\xF8\x00\x01\xC0" + value.to_bytes(2, "big")
        if base in ("PLPAR", "PLPAW"):
            m = re.fullmatch(r"\(\s*(A[0-7]|SP)\s*\)",
                             ops[0].strip(), re.I)
            if not m:
                raise AsmError("68000 PLPA needs (An)")
            areg = _A68[m.group(1).upper()]
            word = (0xF5C8 if base == "PLPAR" else 0xF588) | areg
            return word.to_bytes(2, "big")
        if base == "RTS":
            return b"\x4E\x75"
        if base == "RTR":
            return b"\x4E\x77"
        if base == "TRAP":
            v = _int_value(ops[0], labels)
            if not 0 <= v <= 15:
                raise AsmError("68000 TRAP vector out of range")
            return (0x4E40 | v).to_bytes(2, "big")
        if base == "MOVEQ":
            dn = _D68.get(ops[1].strip().upper())
            if dn is None:
                raise AsmError("68000 MOVEQ needs a data register")
            v = _int_value(ops[0], labels)
            if not -128 <= v <= 127:
                raise AsmError("68000 MOVEQ immediate out of range")
            return (0x7000 | (dn << 9) | (v & 0xFF)).to_bytes(2, "big")
        if base == "MOVEP":
            if size not in (1, 2):
                raise AsmError("68000 MOVEP needs .W or .L")
            mem_re = re.compile(r"(.+)\(\s*(A[0-7]|SP)\s*\)", re.I)
            m0 = mem_re.fullmatch(ops[0].strip())
            m1 = mem_re.fullmatch(ops[1].strip())
            if m0 and ops[1].strip().upper() in _D68:
                disp = _int_value(m0.group(1), labels) & 0xFFFF
                an_reg = _A68[m0.group(2).upper()]
                dn_reg = _D68[ops[1].strip().upper()]
                to_reg = True
            elif m1 and ops[0].strip().upper() in _D68:
                disp = _int_value(m1.group(1), labels) & 0xFFFF
                an_reg = _A68[m1.group(2).upper()]
                dn_reg = _D68[ops[0].strip().upper()]
                to_reg = False
            else:
                raise AsmError("68000 MOVEP needs d16(An),Dn or Dn,d16(An)")
            opbits = {(1, True): 0x0108, (2, True): 0x0148,
                      (1, False): 0x0188, (2, False): 0x01C8}[(size, to_reg)]
            word = opbits | (dn_reg << 9) | an_reg
            return word.to_bytes(2, "big") + disp.to_bytes(2, "big")
        if base == "EXTB":
            if size != 2:
                raise AsmError("68000 EXTB needs .L")
            dn_extb = _D68.get(ops[0].strip().upper())
            if dn_extb is None:
                raise AsmError("68000 EXTB needs a data register")
            return (0x49C0 | dn_extb).to_bytes(2, "big")
        if base in ("PACK", "UNPK"):
            m0 = re.fullmatch(r"-\(\s*(A[0-7]|SP)\s*\)", ops[0].strip(), re.I)
            m1 = re.fullmatch(r"-\(\s*(A[0-7]|SP)\s*\)", ops[1].strip(), re.I)
            adj = _int_value(ops[2].lstrip("#"), labels) & 0xFFFF
            if m0 and m1:
                ax = _A68[m0.group(1).upper()]
                ay = _A68[m1.group(1).upper()]
                baseop = 0x8148 if base == "PACK" else 0x8188
                word = baseop | (ay << 9) | ax
            else:
                dx = _D68.get(ops[0].strip().upper())
                dy = _D68.get(ops[1].strip().upper())
                if dx is None or dy is None:
                    raise AsmError("68000 PACK/UNPK needs Dx,Dy or -(Ax),-(Ay)")
                baseop = 0x8140 if base == "PACK" else 0x8180
                word = baseop | (dy << 9) | dx
            return word.to_bytes(2, "big") + adj.to_bytes(2, "big")
        if base in _TRAPCC:
            cc = _TRAPCC[base]
            if not ops:
                return (0x50FC | (cc << 8)).to_bytes(2, "big")
            if size == 1:
                value = _int_value(ops[0].lstrip("#"), labels) & 0xFFFF
                return (0x50FA | (cc << 8)).to_bytes(2, "big") + \
                    value.to_bytes(2, "big")
            if size == 2:
                value = _int_value(ops[0].lstrip("#"), labels) & 0xFFFFFFFF
                return (0x50FB | (cc << 8)).to_bytes(2, "big") + \
                    value.to_bytes(4, "big")
            raise AsmError("68000 TRAPcc needs .W or .L")
        if base in ("CHK2", "CMP2"):
            rname = ops[1].strip().upper()
            if rname in _D68:
                regcode = _D68[rname]
            elif rname in _A68:
                regcode = 8 + _A68[rname]
            else:
                raise AsmError("68000 CHK2/CMP2 needs a register")
            ea, ext = self._ea(ops[0], size, labels)
            sizebits = {0: 0x0000, 1: 0x0200, 2: 0x0400}[size]
            word = 0x00C0 | sizebits | ea
            extword = (regcode << 12) | (0x0800 if base == "CHK2" else 0)
            return word.to_bytes(2, "big") + ext + \
                extword.to_bytes(2, "big")
        if base == "CAS":
            dc = _D68.get(ops[0].strip().upper())
            du = _D68.get(ops[1].strip().upper())
            if dc is None or du is None:
                raise AsmError("68000 CAS needs two data registers")
            ea, ext = self._ea(ops[2], size, labels)
            baseop = {0: 0x0AC0, 1: 0x0CC0, 2: 0x0EC0}[size]
            extword = (du << 6) | dc
            return (baseop | ea).to_bytes(2, "big") + ext + \
                extword.to_bytes(2, "big")
        if base == "CAS2":
            if size not in (1, 2):
                raise AsmError("68000 CAS2 needs .W or .L")
            m = re.fullmatch(
                r"([DA][0-7]):([DA][0-7]),"
                r"([DA][0-7]):([DA][0-7]),"
                r"\(([DA][0-7])\):\(([DA][0-7])\)",
                ",".join(ops).replace(" ", "").upper())
            if not m:
                raise AsmError(
                    "68000 CAS2 needs Dc1:Dc2,Du1:Du2,(Rn1):(Rn2)")
            def rc(name: str) -> int:
                return _D68[name] if name.startswith("D") else 8 + _A68[name]
            dc1, dc2, du1, du2, rn1, rn2 = (rc(m.group(i))
                                              for i in range(1, 7))
            ext1 = (rn1 << 12) | (du1 << 6) | dc1
            ext2 = (rn2 << 12) | (du2 << 6) | dc2
            opcode = 0x0CFC if size == 1 else 0x0EFC
            return opcode.to_bytes(2, "big") + ext1.to_bytes(2, "big") + \
                ext2.to_bytes(2, "big")
        if base == "MOVEC":
            a = ops[0].strip().upper()
            b = ops[1].strip().upper()
            if a in _M68K_CR:
                rname, to_reg = b, True
            elif b in _M68K_CR:
                rname, to_reg = a, False
            else:
                raise AsmError("68000 MOVEC needs a control register")
            if rname in _D68:
                regcode = _D68[rname]
            elif rname in _A68:
                regcode = 8 + _A68[rname]
            else:
                raise AsmError("68000 MOVEC needs a data/address register")
            ext_mc = (regcode << 12) | _M68K_CR[a if a in _M68K_CR else b]
            opcode = 0x4E7A if to_reg else 0x4E7B
            return opcode.to_bytes(2, "big") + ext_mc.to_bytes(2, "big")
        if base == "MOVES":
            if self._is_reg(ops[0]):
                rname = ops[0].strip().upper()
                ea_spec = ops[1]
                to_reg = False
            elif self._is_reg(ops[1]):
                rname = ops[1].strip().upper()
                ea_spec = ops[0]
                to_reg = True
            else:
                raise AsmError("68000 MOVES needs a register and an EA")
            if rname in _D68:
                regcode = _D68[rname]
            else:
                regcode = 8 + _A68[rname]
            ea_ms, ext_ms = self._ea(ea_spec, size, labels)
            sizebits = {0: 0x0000, 1: 0x0040, 2: 0x0080}[size]
            opcode = 0x0E00 + sizebits + (0 if to_reg else 0x0800) + ea_ms
            return opcode.to_bytes(2, "big") + ext_ms + \
                (regcode << 12).to_bytes(2, "big")
        if base == "BKPT":
            vec = _int_value(ops[0].lstrip("#"), labels)
            if not 0 <= vec <= 7:
                raise AsmError("68000 BKPT vector out of range")
            return (0x4848 | vec).to_bytes(2, "big")
        if base == "RTD":
            disp = _int_value(ops[0].lstrip("#"), labels) & 0xFFFF
            return b"\x4E\x74" + disp.to_bytes(2, "big")
        if base in _BF68:
            if base == "BFINS":
                dn_bf = _D68.get(ops[0].strip().upper())
                if dn_bf is None:
                    raise AsmError("68000 BFINS needs a data register")
                target, off, wid = self._bfield(ops[1], labels)
            else:
                target, off, wid = self._bfield(ops[0], labels)
                dn_bf = 0
                if base in ("BFEXTU", "BFEXTS", "BFFFO"):
                    dn_bf = _D68.get(ops[1].strip().upper())
                    if dn_bf is None:
                        raise AsmError("68000 bit field needs a data register")
            ea, ext = self._ea(target, 2, labels)
            extword = (dn_bf << 12) | (off << 6) | wid
            return (_BF68[base] | ea).to_bytes(2, "big") + ext + \
                extword.to_bytes(2, "big")
        if base == "CHK":
            if size not in (1, 2):
                raise AsmError("68000 CHK needs .W or .L")
            dn_chk = _D68.get(ops[1].strip().upper())
            if dn_chk is None:
                raise AsmError("68000 CHK needs a data register")
            ea, ext = self._ea(ops[0], size, labels)
            baseop = 0x4180 if size == 1 else 0x4100
            return (baseop | (dn_chk << 9) | ea).to_bytes(2, "big") + ext
        if base == "MOVE" and any(
                o.strip().upper() in ("SR", "CCR", "USP") for o in ops):
            src = ops[0].strip().upper()
            dst = ops[1].strip().upper()
            if src in _A68 or src == "SP":
                if dst != "USP":
                    raise AsmError("68000 MOVE to USP needs an address register")
                return (0x4E60 | _A68[src]).to_bytes(2, "big")
            if dst in _A68 or dst == "SP":
                if src != "USP":
                    raise AsmError("68000 MOVE from USP needs an address register")
                return (0x4E68 | _A68[dst]).to_bytes(2, "big")
            if src in ("SR", "CCR"):
                ea, ext = self._ea(ops[1], 1, labels)
                word = 0x40C0 if src == "SR" else 0x42C0
            elif dst in ("SR", "CCR"):
                ea, ext = self._ea(ops[0], 1, labels)
                word = 0x46C0 if dst == "SR" else 0x44C0
            else:
                raise AsmError("68000 MOVE SR/CCR/USP operand error")
            return (word | ea).to_bytes(2, "big") + ext
        if base in ("ANDI", "ORI", "EORI") and \
                ops[1].strip().upper() in ("CCR", "SR"):
            status_ops = {
                "ORI": (0x003C, 0x007C), "ANDI": (0x023C, 0x027C),
                "EORI": (0x0A3C, 0x0A7C),
            }
            word = status_ops[base][0 if ops[1].strip().upper() == "CCR" else 1]
            value = _int_value(ops[0], labels)
            return word.to_bytes(2, "big") + (value & 0xFFFF).to_bytes(2, "big")
        if base in ("MOVE", "MOVEA"):
            src_ea, src_ext = self._ea(ops[0], size, labels)
            dst_ea, dst_ext = self._ea(ops[1], size, labels)
            if base == "MOVEA" and (dst_ea >> 3) != 1:
                raise AsmError("68000 MOVEA needs an address register")
            size_bits = {0: 1, 1: 3, 2: 2}[size]
            word = (size_bits << 12) | ((dst_ea & 7) << 9) | \
                (((dst_ea >> 3) & 7) << 6) | (((src_ea >> 3) & 7) << 3) | \
                (src_ea & 7)
            return word.to_bytes(2, "big") + src_ext + dst_ext
        if base in ("ADDQ", "SUBQ"):
            v = _int_value(ops[0], labels)
            if not 1 <= v <= 8:
                raise AsmError("68000 ADDQ/SUBQ immediate out of range")
            ea, ext = self._ea(ops[1], size, labels)
            word = (0x5000 if base == "ADDQ" else 0x5100) | \
                ((v & 7) << 9) | (size << 6) | ea
            return word.to_bytes(2, "big") + ext
        if base == "RTM":
            reg = ops[0].strip().upper()
            if reg in _D68:
                return (0x06C0 | _D68[reg]).to_bytes(2, "big")
            if reg in _A68:
                return (0x06C0 | 8 | _A68[reg]).to_bytes(2, "big")
            raise AsmError("68000 RTM needs Dn or An")
        if base == "CALLM":
            count = _int_value(ops[0].lstrip("#"), labels) & 0xFF
            ea, ext = self._ea(ops[1], 2, labels)
            return (0x06C0 | ea).to_bytes(2, "big") + ext + \
                count.to_bytes(2, "big")
        if base in ("ADDX", "SUBX"):
            baseop = 0xD100 if base == "ADDX" else 0x9100
            if size == 3:
                raise AsmError("bad 68000 ADDX/SUBX size")
            m0 = re.fullmatch(r"-\(\s*(A[0-7]|SP)\s*\)", ops[0].strip(), re.I)
            m1 = re.fullmatch(r"-\(\s*(A[0-7]|SP)\s*\)", ops[1].strip(), re.I)
            if m0 and m1:
                ay = _A68[m0.group(1).upper()]
                ax = _A68[m1.group(1).upper()]
                return (baseop | 0x0008 | (size << 6) | (ax << 9) | ay
                        ).to_bytes(2, "big")
            dy = _D68.get(ops[0].strip().upper())
            dx = _D68.get(ops[1].strip().upper())
            if dy is None or dx is None:
                raise AsmError("68000 ADDX/SUBX needs Dn,Dn or -(Ay),-(Ax)")
            return (baseop | (size << 6) | (dx << 9) | dy).to_bytes(2, "big")
        if base in ("ADD", "SUB", "CMP", "AND", "OR", "EOR"):
            baseop = {"OR": 0x8000, "SUB": 0x9000, "CMP": 0xB000,
                      "EOR": 0xB100, "AND": 0xC000, "ADD": 0xD000}[base]
            if base == "EOR":
                dn = _D68[ops[0].strip().upper()]
                ea, ext = self._ea(ops[1], size, labels)
                word = baseop | (dn << 9) | (size << 6) | ea
                return word.to_bytes(2, "big") + ext
            if base == "CMP" or self._is_dn(ops[1]):
                ea, ext = self._ea(ops[0], size, labels)
                dn = _D68[ops[1].strip().upper()]
                word = baseop | (dn << 9) | (size << 6) | ea
            else:
                dn = _D68[ops[0].strip().upper()]
                ea, ext = self._ea(ops[1], size, labels)
                word = baseop | 0x0100 | (dn << 9) | (size << 6) | ea
            return word.to_bytes(2, "big") + ext
        if base in ("CLR", "INC", "DEC", "TST"):
            baseop = {"CLR": 0x4200, "INC": 0x5200,
                      "DEC": 0x5300, "TST": 0x4A00}[base]
            ea, ext = self._ea(ops[0], size, labels)
            return (baseop | (size << 6) | ea).to_bytes(2, "big") + ext
        if base == "LEA":
            an = _A68.get(ops[1].strip().upper())
            if an is None:
                raise AsmError("68000 LEA needs an address register")
            ea, ext = self._ea(ops[0], size, labels)
            return (0x41C0 | (an << 9) | ea).to_bytes(2, "big") + ext
        if base in ("JMP", "JSR"):
            ea, ext = self._ea(ops[0], size, labels)
            word = (0x4EC0 if base == "JMP" else 0x4E80) | ea
            return word.to_bytes(2, "big") + ext
        if base in ("ADDI", "SUBI", "CMPI", "ANDI", "ORI", "EORI"):
            opmap = {"ORI": 0x0000, "ANDI": 0x0200, "SUBI": 0x0400,
                     "ADDI": 0x0600, "EORI": 0x0A00, "CMPI": 0x0C00}
            ea, ext = self._ea(ops[1], size, labels)
            value = _int_value(ops[0].lstrip("#"), labels)
            imm = (value & 0xFFFFFFFF).to_bytes(4, "big") if size == 2 \
                else (value & 0xFFFF).to_bytes(2, "big")
            return (opmap[base] | (size << 6) | ea).to_bytes(2, "big") + \
                imm + ext
        if base in ("ADDA", "SUBA", "CMPA"):
            if size == 0:
                raise AsmError("68000 ADDA/SUBA/CMPA need .W or .L")
            an = _A68.get(ops[1].strip().upper())
            if an is None:
                raise AsmError("68000 address-register destination expected")
            opmap = {"ADDA": 0xD000, "SUBA": 0x9000, "CMPA": 0xB000}
            ea, ext = self._ea(ops[0], size, labels)
            word = opmap[base] | (an << 9) | ((size - 1) << 8) | 0xC0 | ea
            return word.to_bytes(2, "big") + ext
        if base in ("NEG", "NEGX", "NOT"):
            opmap = {"NEGX": 0x4000, "NEG": 0x4400, "NOT": 0x4600}
            ea, ext = self._ea(ops[0], size, labels)
            return (opmap[base] | (size << 6) | ea).to_bytes(2, "big") + ext
        if base == "SWAP":
            return (0x4840 | _D68[ops[0].strip().upper()]).to_bytes(2, "big")
        if base == "EXT":
            dn = _D68.get(ops[0].strip().upper())
            if dn is None:
                raise AsmError("68000 EXT needs a data register")
            return ((0x4880 if size == 1 else 0x48C0) | dn).to_bytes(2, "big")
        if base == "EXG":
            x = ops[0].strip().upper()
            y = ops[1].strip().upper()
            if x in _D68 and y in _D68:
                word = 0xC140 | (_D68[x] << 9) | _D68[y]
            elif x in _A68 and y in _A68:
                word = 0xC148 | (_A68[x] << 9) | _A68[y]
            elif x in _D68 and y in _A68:
                word = 0xC188 | (_D68[x] << 9) | _A68[y]
            elif x in _A68 and y in _D68:
                word = 0xC188 | (_D68[y] << 9) | _A68[x]
            else:
                raise AsmError("bad 68000 EXG operands")
            return word.to_bytes(2, "big")
        if base in ("DIVUL", "DIVSL"):
            if size != 2:
                raise AsmError("68000 DIVUL/DIVSL need .L")
            spec = ops[1].strip().upper()
            if ":" not in spec:
                raise AsmError("68000 DIVUL/DIVSL need Dr:Dq")
            dr_s, dq_s = spec.split(":", 1)
            dr = _D68.get(dr_s)
            dq = _D68.get(dq_s)
            if dr is None or dq is None:
                raise AsmError("68000 DIVUL/DIVSL need data registers")
            signed = 0x0800 if base == "DIVSL" else 0
            ea, ext = self._ea(ops[0], 2, labels)
            extword = (dq << 12) | signed | dr
            return (0x4C40 | ea).to_bytes(2, "big") + ext + \
                extword.to_bytes(2, "big")
        if base in ("MULU", "MULS", "DIVU", "DIVS") and size == 2:
            signed = 0x0800 if base in ("MULS", "DIVS") else 0
            ea, ext = self._ea(ops[0], 2, labels)
            if base in ("MULU", "MULS"):
                spec = ops[1].strip().upper()
                if ":" in spec:
                    hi_s, lo_s = spec.split(":", 1)
                    hi = _D68.get(hi_s)
                    lo = _D68.get(lo_s)
                    if hi is None or lo is None:
                        raise AsmError("68000 MUL.L needs Dh:Dl")
                    extword = (lo << 12) | signed | 0x0400 | hi
                else:
                    lo = _D68.get(spec)
                    if lo is None:
                        raise AsmError("68000 MUL.L needs a data register")
                    extword = (lo << 12) | signed
                return (0x4C00 | ea).to_bytes(2, "big") + ext + \
                    extword.to_bytes(2, "big")
            spec = ops[1].strip().upper()
            if ":" in spec:
                dr_s, dq_s = spec.split(":", 1)
                dr = _D68.get(dr_s)
                dq = _D68.get(dq_s)
                if dr is None or dq is None:
                    raise AsmError("68000 DIV.L needs Dr:Dq")
                extword = (dq << 12) | signed | 0x0400 | dr
            else:
                dq = _D68.get(spec)
                if dq is None:
                    raise AsmError("68000 DIV.L needs a data register")
                extword = (dq << 12) | signed
            return (0x4C40 | ea).to_bytes(2, "big") + ext + \
                extword.to_bytes(2, "big")
        if base in ("MULU", "MULS", "DIVU", "DIVS"):
            dn = _D68.get(ops[1].strip().upper())
            if dn is None:
                raise AsmError("68000 MUL/DIV needs a data register")
            opmap = {"DIVU": 0x80C0, "DIVS": 0x81C0,
                     "MULU": 0xC0C0, "MULS": 0xC1C0}
            ea, ext = self._ea(ops[0], 1, labels)
            return (opmap[base] | (dn << 9) | ea).to_bytes(2, "big") + ext
        if base == "LINK":
            an_link = _A68.get(ops[0].strip().upper())
            if an_link is None:
                raise AsmError("68000 LINK needs an address register")
            disp_link = _int_value(ops[1].lstrip("#"), labels)
            if size == 2:
                return (0x4808 | an_link).to_bytes(2, "big") + \
                    (disp_link & 0xFFFFFFFF).to_bytes(4, "big")
            return (0x4E50 | an_link).to_bytes(2, "big") + \
                (disp_link & 0xFFFF).to_bytes(2, "big")
        if base == "UNLK":
            an = _A68.get(ops[0].strip().upper())
            if an is None:
                raise AsmError("68000 UNLK needs an address register")
            return (0x4E58 | an).to_bytes(2, "big")
        if base == "PEA":
            ea, ext = self._ea(ops[0], 2, labels)
            return (0x4840 | ea).to_bytes(2, "big") + ext
        if base in ("ASL", "ASR", "LSL", "LSR", "ROL", "ROR",
                    "ROXL", "ROXR"):
            if len(ops) == 1:
                ea, ext = self._ea(ops[0], 1, labels)
                index = {"ASR": 0, "ASL": 1, "LSR": 2, "LSL": 3,
                         "ROXR": 4, "ROXL": 5, "ROR": 6, "ROL": 7}[base]
                return (0xE0C0 | (index << 8) | ea).to_bytes(2, "big") + ext
            src = ops[0].strip()
            dn = _D68.get(ops[1].strip().upper())
            if dn is None:
                raise AsmError("68000 shift needs a data register")
            if src.startswith("#"):
                count = _int_value(src[1:], labels)
                if not 1 <= count <= 8:
                    raise AsmError("68000 shift count out of range")
                field = count & 7
                ir = 0
            else:
                reg_shift = _D68.get(src.upper())
                if reg_shift is None:
                    raise AsmError("bad 68000 shift count")
                field = reg_shift
                ir = 1
            if base.startswith("ROX"):
                typ = 2
            elif base.startswith("RO"):
                typ = 3
            elif base.startswith("LS"):
                typ = 1
            else:
                typ = 0
            direction = 1 if base.endswith("L") else 0
            word = (0xE000 | (field << 9) | (direction << 8) |
                    (size << 6) | (ir << 5) | (typ << 3) | dn)
            return word.to_bytes(2, "big")
        if base in ("BTST", "BCHG", "BCLR", "BSET"):
            opmap = {"BTST": 0x0100, "BCHG": 0x0140,
                     "BCLR": 0x0180, "BSET": 0x01C0}
            if ops[0].startswith("#"):
                bit = _int_value(ops[0][1:], labels) & 0xFF
                ea, ext = self._ea(ops[1], 0, labels)
                static = {"BTST": 0x0800, "BCHG": 0x0840,
                          "BCLR": 0x0880, "BSET": 0x08C0}[base]
                return (static | ea).to_bytes(2, "big") + \
                    (bit & 0xFFFF).to_bytes(2, "big") + ext
            dn = _D68.get(ops[0].strip().upper())
            if dn is None:
                raise AsmError("68000 bit op needs Dn or #n")
            ea, ext = self._ea(ops[1], 0, labels)
            return (opmap[base] | (dn << 9) | ea).to_bytes(2, "big") + ext
        if base in ("ST", "SF", "SHI", "SLS", "SCC", "SCS", "SNE",
                    "SEQ", "SVC", "SVS", "SPL", "SMI", "SGE", "SLT",
                    "SGT", "SLE"):
            cond = {"ST": 0, "SF": 1, "SHI": 2, "SLS": 3, "SCC": 4,
                    "SCS": 5, "SNE": 6, "SEQ": 7, "SVC": 8, "SVS": 9,
                    "SPL": 10, "SMI": 11, "SGE": 12, "SLT": 13,
                    "SGT": 14, "SLE": 15}[base]
            ea, ext = self._ea(ops[0], 0, labels)
            return (0x50C0 | (cond << 8) | ea).to_bytes(2, "big") + ext
        if base == "TAS":
            ea, ext = self._ea(ops[0], 0, labels)
            return (0x4AC0 | ea).to_bytes(2, "big") + ext
        if base == "TRAPV":
            return b"\x4E\x76"
        if base == "RESET":
            return b"\x4E\x70"
        if base == "RTE":
            return b"\x4E\x73"
        if base == "ILLEGAL":
            return b"\x4A\xFC"
        if base == "STOP":
            return b"\x4E\x72" + \
                (_int_value(ops[0].lstrip("#"), labels) & 0xFFFF).to_bytes(2, "big")
        if base in ("ABCD", "SBCD"):
            bcdop = 0xC100 if base == "ABCD" else 0x8100
            if ops[0].upper().startswith("-("):
                ay = _A68[ops[0].strip().upper()[2:-1]]
                ax = _A68[ops[1].strip().upper()[2:-1]]
                return (bcdop | 0x08 | (ax << 9) | ay).to_bytes(2, "big")
            dy = _D68[ops[0].strip().upper()]
            dx = _D68[ops[1].strip().upper()]
            return (bcdop | (dx << 9) | dy).to_bytes(2, "big")
        if base == "NBCD":
            ea, ext = self._ea(ops[0], 0, labels)
            return (0x4800 | ea).to_bytes(2, "big") + ext
        if base == "CMPM":
            ay = _A68[ops[0].strip().upper()[1:-2]]
            ax = _A68[ops[1].strip().upper()[1:-2]]
            return (0xB108 | (size << 6) | (ax << 9) | ay).to_bytes(2, "big")
        if base == "MOVEM":
            if ops[0].upper().startswith(("D", "A")) and \
                    not ops[0].startswith("(") and not ops[0].startswith("-"):
                regs = ops[0]
                ea_text = ops[1]
                direction = 0
            else:
                regs = ops[1]
                ea_text = ops[0]
                direction = 1
            reverse = ea_text.strip().startswith("-(")
            mask = self._regmask(regs, reverse)
            ea, ext = self._ea(ea_text, size, labels)
            word = ((0x4C80 if direction else 0x4880) |
                    (1 if size == 2 else 0) << 6 | ea)
            return word.to_bytes(2, "big") + mask.to_bytes(2, "big") + ext
        if base == "MOVE16":
            src, dst = ops[0].strip(), ops[1].strip()

            def move16_abs(text: str) -> int:
                m = re.fullmatch(
                    r"\(\s*(\$[0-9A-Fa-f]+|0x[0-9A-Fa-f]+)\s*\)\.L",
                    text.strip(), re.I)
                return _int_value(m.group(1) if m else text, labels)

            post_s = re.fullmatch(r"\(\s*(A[0-7])\s*\)\+", src, re.I)
            post_d = re.fullmatch(r"\(\s*(A[0-7])\s*\)\+", dst, re.I)
            ind_s = re.fullmatch(r"\(\s*(A[0-7])\s*\)", src, re.I)
            ind_d = re.fullmatch(r"\(\s*(A[0-7])\s*\)", dst, re.I)
            if post_s and post_d:
                ax = _A68[post_s.group(1).upper()]
                ay = _A68[post_d.group(1).upper()]
                return (0xF620 | ax).to_bytes(2, "big") + \
                    (0x8000 | (ay << 12)).to_bytes(2, "big")
            if post_s:
                ax = _A68[post_s.group(1).upper()]
                addr = move16_abs(dst)
                return (0xF600 | ax).to_bytes(2, "big") + \
                    (addr & 0xFFFFFFFF).to_bytes(4, "big")
            if post_d:
                ay = _A68[post_d.group(1).upper()]
                addr = move16_abs(src)
                return (0xF608 | ay).to_bytes(2, "big") + \
                    (addr & 0xFFFFFFFF).to_bytes(4, "big")
            if ind_s:
                ax = _A68[ind_s.group(1).upper()]
                addr = move16_abs(dst)
                return (0xF610 | ax).to_bytes(2, "big") + \
                    (addr & 0xFFFFFFFF).to_bytes(4, "big")
            if ind_d:
                ay = _A68[ind_d.group(1).upper()]
                addr = move16_abs(src)
                return (0xF618 | ay).to_bytes(2, "big") + \
                    (addr & 0xFFFFFFFF).to_bytes(4, "big")
            raise AsmError("bad 68000 MOVE16 operands")
        if base in ("CINVA", "CINVL", "CINVP",
                    "CPUSHA", "CPUSHL", "CPUSHP"):
            if base.endswith("A"):
                if len(ops) != 1:
                    raise AsmError("68000 cache-all needs one selector")
                cache_reg = 0
            else:
                if len(ops) != 2:
                    raise AsmError("68000 cache line/page needs cache,(An)")
                m = re.fullmatch(r"\(\s*(A[0-7]|SP)\s*\)",
                                 ops[1].strip(), re.I)
                if not m:
                    raise AsmError("68000 cache line/page needs (An)")
                cache_reg = _A68[m.group(1).upper()]
            ctext = ops[0].strip()
            if ctext.startswith("#"):
                cache_sel = _int_value(ctext[1:], labels)
            else:
                cache_sel = _M68K_CACHE.get(ctext.upper(), -1)
            if not 0 <= cache_sel <= 3:
                raise AsmError("bad 68000 cache selector")
            scope_bits = {"A": 3, "L": 1, "P": 2}[base[-1]]
            cache_opb = 0xF400 if base.startswith("CINV") else 0xF420
            return (cache_opb | (cache_sel << 6) |
                    (scope_bits << 3) | cache_reg).to_bytes(2, "big")
        if self.copro == "68851":
            if base in _M68K_PBCC:
                if len(ops) != 1:
                    raise AsmError("68000 PBcc needs one target")
                cond = _M68K_PBCC[base]
                off = _int_value(ops[0], labels) - (pc + 2)
                if size == 2:
                    return (0xF0C0 | cond).to_bytes(2, "big") + \
                        (off & 0xFFFFFFFF).to_bytes(4, "big")
                if not -32768 <= off <= 32767:
                    raise AsmError("68000 PBcc out of range")
                return (0xF080 | cond).to_bytes(2, "big") + \
                    (off & 0xFFFF).to_bytes(2, "big")
            if base in _M68K_PDBCC:
                if len(ops) != 2:
                    raise AsmError("68000 PDBcc needs Dn,label")
                dn = _D68.get(ops[0].strip().upper())
                if dn is None:
                    raise AsmError("68000 PDBcc needs a data register")
                off = _int_value(ops[1], labels) - (pc + 2)
                if not -32768 <= off <= 32767:
                    raise AsmError("68000 PDBcc out of range")
                return (0xF048 | dn).to_bytes(2, "big") + \
                    _M68K_PDBCC[base].to_bytes(2, "big") + \
                    (off & 0xFFFF).to_bytes(2, "big")
            if base in _M68K_PSCC:
                if len(ops) != 1:
                    raise AsmError("68000 PScc needs one EA")
                ea, ext = self._ea(ops[0], 0, labels)
                if (ea >> 3) & 7 == 1:
                    raise AsmError("68000 PScc cannot write an Aregister")
                return (0xF040 | ea).to_bytes(2, "big") + \
                    _M68K_PSCC[base].to_bytes(2, "big") + ext
            if base in _M68K_PTRAPCC:
                cond = _M68K_PTRAPCC[base]
                if not ops:
                    return (0xF07C).to_bytes(2, "big") + \
                        cond.to_bytes(2, "big")
                if size == 1:
                    value = _int_value(ops[0].lstrip("#"), labels) & 0xFFFF
                    return b"\xF0\x7A" + cond.to_bytes(2, "big") + \
                        value.to_bytes(2, "big")
                if size == 2:
                    value = _int_value(ops[0].lstrip("#"), labels) & 0xFFFFFFFF
                    return b"\xF0\x7B" + cond.to_bytes(2, "big") + \
                        value.to_bytes(4, "big")
                raise AsmError("68000 PTRAPcc needs .W or .L")
        if base in ("PSAVE", "PRESTORE"):
            if len(ops) != 1:
                raise AsmError("68000 PSAVE/PRESTORE needs one EA")
            ea, ext = self._mmu_ea(ops[0], 4, labels)
            opb = 0xF100 if base == "PSAVE" else 0xF140
            return (opb | ea).to_bytes(2, "big") + ext
        if base == "PFLUSHR":
            if len(ops) != 1:
                raise AsmError("68000 PFLUSHR needs one EA")
            ea, ext = self._mmu_ea(ops[0], 4, labels)
            return (0xF000 | ea).to_bytes(2, "big") + \
                b"\xA0\x00" + ext
        if base == "PFLUSHS" and len(ops) in (2, 3):
            fc = self._mmu_fc(ops[0], labels)
            mask = _int_value(ops[1].lstrip("#"), labels)
            if not 0 <= mask <= 7:
                raise AsmError("bad 68000 PFLUSHS mask")
            if len(ops) == 3:
                ea, ext = self._mmu_ea(ops[2], 4, labels)
                cmd = 0x3C00 | (mask << 5) | fc
                return (0xF000 | ea).to_bytes(2, "big") + \
                    cmd.to_bytes(2, "big") + ext
            return b"\xF0\x00" + (0x3400 | (mask << 5) | fc).to_bytes(
                2, "big")
        if base == "PVALID":
            if len(ops) != 2:
                raise AsmError("68000 PVALID needs VAL/An,<ea>")
            source = ops[0].strip().upper()
            if source in _A68:
                cmd = 0x2C00 | _A68[source]
            elif source == "VAL":
                cmd = 0x2800
            else:
                raise AsmError("bad 68000 PVALID source")
            ea, ext = self._mmu_ea(ops[1], 4, labels)
            return (0xF000 | ea).to_bytes(2, "big") + \
                cmd.to_bytes(2, "big") + ext
        if base == "PFLUSH" and len(ops) in (2, 3):
            fc = self._mmu_fc(ops[0], labels)
            mask = _int_value(ops[1].lstrip("#"), labels)
            if not 0 <= mask <= 7:
                raise AsmError("bad 68000 PFLUSH mask")
            if len(ops) == 3:
                ea, ext = self._mmu_ea(ops[2], 4, labels)
                cmd = 0x3800 | (mask << 5) | fc
                return (0xF000 | ea).to_bytes(2, "big") + \
                    cmd.to_bytes(2, "big") + ext
            cmd = 0x3000 | (mask << 5) | fc
            return b"\xF0\x00" + cmd.to_bytes(2, "big")
        if base in ("PFLUSHA", "PFLUSHAN", "PFLUSH", "PFLUSHN"):
            if base in ("PFLUSHA", "PFLUSHAN"):
                if ops:
                    raise AsmError("68000 PFLUSH-all takes no operands")
                flush_word = 0xF518 if base == "PFLUSHA" else 0xF510
                return flush_word.to_bytes(2, "big")
            if len(ops) != 1:
                raise AsmError("68000 PFLUSH needs (An)")
            m = re.fullmatch(r"\(\s*(A[0-7]|SP)\s*\)",
                             ops[0].strip(), re.I)
            if not m:
                raise AsmError("68000 PFLUSH needs (An)")
            cache_reg = _A68[m.group(1).upper()]
            flush_word = (0xF508 if base == "PFLUSH" else 0xF500) | \
                cache_reg
            return flush_word.to_bytes(2, "big")
        if base in ("PTESTR", "PTESTW"):
            if len(ops) >= 3:
                fc = self._mmu_fc(ops[0], labels)
                level = _int_value(ops[2].lstrip("#"), labels)
                if not 0 <= level <= 7:
                    raise AsmError("bad 68000 PTEST level")
                ea, ext = self._mmu_ea(ops[1], 4, labels)
                areg = -1
                if len(ops) == 4:
                    areg_name = ops[3].strip().upper()
                    if areg_name not in _A68:
                        raise AsmError("bad 68000 PTEST address register")
                    areg = _A68[areg_name]
                cmd = 0x8000 | (level << 10) | \
                    ((1 if base == "PTESTR" else 0) << 9)
                if areg >= 0:
                    cmd |= 0x100 | (areg << 5)
                cmd |= fc
                return (0xF000 | ea).to_bytes(2, "big") + \
                    cmd.to_bytes(2, "big") + ext
            if len(ops) != 1:
                raise AsmError("68000 PTEST needs (An) or fc,<ea>,#level[,An]")
            m = re.fullmatch(r"\(\s*(A[0-7]|SP)\s*\)",
                             ops[0].strip(), re.I)
            if not m:
                raise AsmError("68000 PTEST needs (An)")
            cache_reg = _A68[m.group(1).upper()]
            ptest_word = (0xF568 if base == "PTESTR" else 0xF548) | \
                cache_reg
            return ptest_word.to_bytes(2, "big")
        if base in ("PMOVE", "PMOVEFD"):
            if len(ops) != 2:
                raise AsmError("68000 PMOVE needs two operands")
            op0 = ops[0].strip().upper()
            op1 = ops[1].strip().upper()
            if op1 in _M68K_MMU_REGS:
                mmu, size = _M68K_MMU_REGS[op1]
                read = False
                ea_text = ops[0]
            elif op0 in _M68K_MMU_REGS:
                mmu, size = _M68K_MMU_REGS[op0]
                read = True
                ea_text = ops[1]
            else:
                raise AsmError("68000 PMOVE needs an MMU register")
            ea, ext = self._mmu_ea(ea_text, size, labels)
            fd = 1 if base == "PMOVEFD" else 0
            if read and fd:
                raise AsmError("PMOVEFD is only valid for writes")
            if fd and mmu == 0x18:
                raise AsmError("PMOVEFD cannot target MMUSR")
            cmd = (mmu << 10) | ((1 if read else 0) << 9) | (fd << 8)
            return (0xF000 | ea).to_bytes(2, "big") + \
                cmd.to_bytes(2, "big") + ext
        if base in ("PLOADR", "PLOADW"):
            if len(ops) != 2:
                raise AsmError("68000 PLOAD needs fc,<ea>")
            fc_text = ops[0].strip().upper()
            if fc_text in ("SFC", "DFC"):
                fc = 0 if fc_text == "SFC" else 1
            elif fc_text.startswith("#"):
                fc = 0x10 | (_int_value(fc_text[1:], labels) & 7)
            elif fc_text in _D68:
                fc = 0x08 | _D68[fc_text]
            else:
                raise AsmError("bad 68000 PLOAD function code")
            ea, ext = self._mmu_ea(ops[1], 4, labels)
            cmd = 0x2000 | ((1 if base == "PLOADR" else 0) << 9) | fc
            return (0xF000 | ea).to_bytes(2, "big") + \
                cmd.to_bytes(2, "big") + ext
        if base in _B68:
            cc = _B68[base]
            off = _int_value(ops[0], labels) - (pc + 2)
            upper = mn.upper()
            if upper.endswith(".W"):
                if not -32768 <= off <= 32767:
                    raise AsmError("68000 branch out of range")
                return (0x6000 | (cc << 8)).to_bytes(2, "big") + \
                    (off & 0xFFFF).to_bytes(2, "big")
            if upper.endswith(".L"):
                return (0x6000 | (cc << 8) | 0xFF).to_bytes(2, "big") + \
                    (off & 0xFFFFFFFF).to_bytes(4, "big")
            if not -128 <= off <= 127:
                raise AsmError("68000 branch out of range")
            return ((0x6000 | (cc << 8) | (off & 0xFF))).to_bytes(2, "big")
        if base in _DB68:
            dn = _D68.get(ops[0].strip().upper())
            if dn is None:
                raise AsmError("68000 DBcc needs a data register")
            off = _int_value(ops[1], labels) - (pc + 4)
            if not -32768 <= off <= 32767:
                raise AsmError("68000 DBcc out of range")
            word = 0x50C8 | (_DB68[base] << 8) | dn
            return word.to_bytes(2, "big") + (off & 0xFFFF).to_bytes(2, "big")
        raise AsmError("unknown 68000 instruction %s" % mn)



class Emu68k:
    def __init__(self, mem: bytearray, model: str = "68000",
                 copro: str = "fpu") -> None:
        self.mem = mem
        self.model = model
        self.copro = copro
        self._mmu: dict[str, int] = {name: 0 for name in _M68K_MMU_REGS}
        self._ctrl: dict[int, int] = {}
        self._atc: dict[tuple[str, int, int, int],
                        tuple[int, bool, bool, bool, bool]] = {}
        self._sr = 0x2700

    def _pread(self, a: int, n: int) -> int:
        """Physical read used for page-table walks."""
        return _read_mem(self.mem, a, n, "big")

    def _pwrite(self, a: int, n: int, v: int) -> None:
        _write_mem(self.mem, a,
                   (v & ((1 << (8 * n)) - 1)).to_bytes(n, "big"))

    def _read(self, a: int, n: int, fetch: bool = False) -> int:
        return _read_mem(self.mem, self._translate(a, False, fetch), n, "big")

    def _write(self, a: int, n: int, v: int) -> None:
        p = self._translate(a, True)
        _write_mem(self.mem, p,
                   (v & ((1 << (8 * n)) - 1)).to_bytes(n, "big"))

    def _mmu_enabled(self) -> bool:
        if self.model in ("68040", "68060"):
            return bool(self._ctrl.get(0x003, 0) & 0x8000)
        return bool(self._mmu.get("TC", 0) & 0x80000000)

    def _fc(self, fetch: bool) -> int:
        supervisor = bool(self._sr & 0x2000)
        if fetch:
            return 6 if supervisor else 2
        return 5 if supervisor else 1

    def _mmusr(self) -> int:
        if self.model in ("68040", "68060"):
            return self._ctrl.get(0x807, 0) & 0xFFFF
        return self._mmu.get("MMUSR", 0) & 0xFFFF

    def _set_mmusr(self, value: int) -> None:
        if self.model in ("68040", "68060"):
            self._ctrl[0x807] = value & 0xFFFF
        else:
            self._mmu["MMUSR"] = value & 0xFFFF

    def _flush_atc(self, fc: int | None = None, mask: int = 7,
                   addr: int | None = None, include_global: bool = True
                   ) -> None:
        if fc is None and addr is None and include_global:
            self._atc.clear()
            return
        for key, entry in list(self._atc.items()):
            if not include_global and entry[4]:
                continue
            if fc is not None and (key[1] ^ fc) & mask:
                continue
            if addr is not None and key[2] != (addr & ~_mmu_mask(key[3])):
                continue
            del self._atc[key]

    # -- 68030 / 68851 translation -------------------------------------
    def _transparent030(self, addr: int, fc: int, write: bool) -> bool:
        for tt in (self._mmu.get("TT0", 0), self._mmu.get("TT1", 0)):
            if not tt & 0x8000:
                continue
            base = (tt >> 24) & 0xFF
            tmask = (tt >> 16) & 0xFF
            if ((addr >> 24) ^ base) & ~tmask & 0xFF:
                continue
            fcb = (tt >> 4) & 7
            fcm = tt & 7
            if (fc ^ fcb) & ~fcm & 7:
                continue
            if tt & 0x100 or ((tt & 0x200) != 0) == (not write):
                return True
        return False

    def _walk030(self, addr: int, fc: int, write: bool, max_level: int = 8,
                 update: bool = True, ptest: bool = False
                 ) -> tuple[int | None, int, int | None]:
        """Return (physical, mmusr, last_descriptor)."""
        tc = self._mmu.get("TC", 0)
        ps = (tc >> 20) & 0xF
        initial = (tc >> 16) & 0xF
        ti = [(tc >> 12) & 0xF, (tc >> 8) & 0xF,
              (tc >> 4) & 0xF, tc & 0xF]
        if ps < 8 or initial + sum(ti) + ps != 32:
            return None, _MMU030_B, None
        supervisor = bool(self._sr & 0x2000)
        if tc & (1 << 25) and supervisor:
            root = self._mmu.get("SRP", 0)
        else:
            root = self._mmu.get("CRP", 0)
        dt = (root >> 32) & 3
        table = root & 0xFFFFFFF0
        limit: tuple[bool, int] | None = (
            bool(root & (1 << 63)), (root >> 48) & 0x7FFF)
        if dt == 0:
            return None, _MMU030_I, None
        if dt == 1:
            bits = 32 - initial
            phys = (table & ~_mmu_mask(bits)) | (addr & _mmu_mask(bits))
            return phys, _MMU030_T, None

        steps: list[int] = []
        if tc & (1 << 24):
            steps.append(0)
        steps.extend(n for n in ti if n > 0)
        la = (addr << initial) & _68_MAX if initial < 32 else 0
        consumed = 0
        levels = 0
        status = 0
        wp = sup_only = ci = False
        for si, nbits in enumerate(steps):
            if tc & (1 << 24) and si == 0:
                index = fc & 7
            else:
                index = la >> (32 - nbits)
                la = (la << nbits) & _68_MAX
                consumed += nbits
            if limit is not None:
                lower, lim = limit
                if (not lower and index > lim) or (lower and index < lim):
                    return None, status | _MMU030_L | levels, None
            size = 8 if dt == 3 else 4
            entry = (table + index * size) & _68_MAX
            d0 = self._pread(entry, 4)
            d1 = self._pread((entry + 4) & _68_MAX, 4) if dt == 3 else d0
            ndt = d0 & 3
            wp = wp or bool(d0 & 4)
            ci = ci or bool(d0 & 0x40)
            sup_only = sup_only or (dt == 3 and bool(d0 & 0x8000))
            levels += 1
            if update and ndt != 0:
                nd = d0
                if not d0 & 8:
                    nd |= 8
                if ndt == 1 and write and not d0 & 0x10 and not wp:
                    nd |= 0x10
                if nd != d0:
                    self._pwrite(entry, 4, nd)
            if levels >= max_level and ndt != 1:
                return None, status | levels, entry
            if ndt == 0:
                return None, status | _MMU030_I | levels, entry
            if ndt == 1:
                bits = 32 - initial - consumed
                base = (d1 if dt == 3 else d0) & 0xFFFFFF00
                phys = (base & ~_mmu_mask(bits)) | (addr & _mmu_mask(bits))
                modified = bool(d0 & 0x10) or (update and write and not wp)
                if wp:
                    status |= _MMU030_W
                if modified:
                    status |= _MMU030_M
                if sup_only:
                    status |= _MMU030_S
                if ptest:
                    status |= _MMU030_T
                ok = not (sup_only and not supervisor) and not (write and wp)
                if not ptest:
                    self._atc[("030", fc, addr & ~_mmu_mask(ps), ps)] = (
                        phys & ~_mmu_mask(ps), wp, modified, ci, False)
                return (phys if ok else None), status | levels, entry
            if si + 1 == len(steps):
                return None, status | _MMU030_I | levels, entry
            table = (d1 if dt == 3 else d0) & 0xFFFFFFF0
            if ndt == 3:
                limit = (bool(d0 & 0x80000000), (d0 >> 16) & 0x7FFF)
            else:
                limit = None
            dt = ndt
        return None, status | _MMU030_I | levels, None

    def _translate030(self, addr: int, write: bool, fetch: bool,
                      ptest: bool = False, max_level: int = 8
                      ) -> tuple[int | None, int, int | None]:
        fc = self._fc(fetch)
        if fc == 7 or self._transparent030(addr, fc, write):
            return addr, _MMU030_T, None
        if not self._mmu_enabled():
            return addr, 0, None
        if not ptest:
            ps = (self._mmu.get("TC", 0) >> 20) & 0xF
            key = ("030", fc, addr & ~_mmu_mask(ps), ps)
            hit = self._atc.get(key)
            if hit is not None:
                phys, wp, modified, _ci, _global = hit
                if not write or (modified and not wp):
                    return phys | (addr & _mmu_mask(ps)), _MMU030_T, None
        walk_phys, status, last = self._walk030(
            addr, fc, write, max_level=max_level, ptest=ptest)
        if ptest:
            self._set_mmusr(status)
        return walk_phys, status, last

    # -- 68040 / 68060 translation -------------------------------------
    def _transparent040(self, addr: int, fetch: bool) -> bool:
        supervisor = bool(self._sr & 0x2000)
        regs = (0x004, 0x005) if fetch else (0x006, 0x007)
        for reg in regs:
            ttr = self._ctrl.get(reg, 0)
            if not ttr & 0x8000:
                continue
            sfield = ttr & 0x6000
            if sfield == 0x0000 and supervisor:
                continue
            if sfield == 0x2000 and not supervisor:
                continue
            base = ttr & 0xFF000000
            mask = ((ttr & 0x00FF0000) ^ 0x00FF0000) << 8
            if (addr & mask) == (base & mask):
                return True
        return False

    def _walk040(self, addr: int, write: bool, fetch: bool, max_level: int = 3,
                 ptest: bool = False
                 ) -> tuple[int | None, int, int | None]:
        tc = self._ctrl.get(0x003, 0)
        supervisor = bool(self._sr & 0x2000)
        nextp = self._ctrl.get(0x806 if supervisor else 0x805, 0)
        page8k = bool(tc & 0x4000)
        status = 0
        wp = False
        last = None
        for level in range(3):
            if level == 0:
                entry = (nextp & ~0x1FF) | ((addr >> 23) & 0x1FC)
            elif level == 1:
                entry = (nextp & ~0x1FF) | ((addr >> 16) & 0x1FC)
            else:
                if page8k:
                    entry = (nextp & ~0x1FF) | ((addr >> 11) & 0x7C)
                else:
                    entry = (nextp & ~0x1FF) | ((addr >> 10) & 0xFC)
            last = entry
            nextp = self._pread(entry, 4)
            if level < 2:
                if not nextp & 2:
                    return None, status | _MMU040_B | _MMU040_R, entry
                if not nextp & 8:
                    self._pwrite(entry, 4, nextp | 8)
                if nextp & 4:
                    wp = True
                    status |= _MMU040_WP
            if level >= max_level - 1:
                break
        if not nextp & 3:
            return None, status | _MMU040_B | _MMU040_R, last
        if (nextp & 3) == 2:
            nextp = self._pread(nextp & ~3, 4)
        if write:
            if nextp & 4:
                if not nextp & 8:
                    self._pwrite(last, 4, nextp | 8)  # type: ignore[arg-type]
            elif (nextp & 0x18) != 0x18:
                self._pwrite(last, 4, nextp | 0x18)  # type: ignore[arg-type]
        elif not nextp & 8:
            self._pwrite(last, 4, nextp | 8)  # type: ignore[arg-type]
        page_bits = 13 if page8k else 12
        page_mask = ~_mmu_mask(page_bits) & _68_MAX
        phys = (nextp & page_mask) | (addr & _mmu_mask(page_bits))
        status |= nextp & (_MMU040_G | _MMU040_U1 | _MMU040_U0 |
                           _MMU040_S | _MMU040_CM | _MMU040_M |
                           _MMU040_WP)
        if nextp & 4:
            wp = True
        if nextp & 0x80 and not supervisor:
            status |= _MMU040_S
        if ptest:
            status |= _MMU040_T | _MMU040_R
            status |= phys & 0xFFFFF000
        if not ptest:
            key = ("040", self._fc(fetch), addr & page_mask, page_bits)
            self._atc[key] = (
                phys & page_mask, bool(nextp & 4),
                bool(nextp & 0x10), False, bool(nextp & _MMU040_G))
        ok = (not (nextp & 0x80 and not supervisor) and
              not (write and (wp or nextp & 4)))
        return (phys if ok else None), status, last

    def _translate040(self, addr: int, write: bool, fetch: bool,
                      ptest: bool = False, max_level: int = 3
                      ) -> tuple[int | None, int, int | None]:
        if self._transparent040(addr, fetch):
            return addr, _MMU040_T | _MMU040_R, None
        if not self._mmu_enabled():
            return addr, 0, None
        tc = self._ctrl.get(0x003, 0)
        page_bits = 13 if tc & 0x4000 else 12
        if not ptest:
            key = ("040", self._fc(fetch), addr & ~_mmu_mask(page_bits),
                   page_bits)
            hit = self._atc.get(key)
            if hit is not None:
                phys, wp, modified, _ci, _global = hit
                if not write or (modified and not wp):
                    return (phys | (addr & _mmu_mask(page_bits)),
                            _MMU040_T, None)
        walk_phys, status, last = self._walk040(
            addr, write, fetch, max_level=max_level, ptest=ptest)
        if ptest:
            self._set_mmusr(status)
        return walk_phys, status, last

    def _translate(self, addr: int, write: bool, fetch: bool = False
                   ) -> int:
        addr &= _68_MAX
        if self.model in ("68040", "68060"):
            phys, status, _last = self._translate040(addr, write, fetch)
        else:
            phys, status, _last = self._translate030(addr, write, fetch)
        if phys is None:
            self._set_mmusr(status)
            raise AsmError("68000 MMU fault at $%08X" % addr)
        return phys

    def _ptest(self, addr: int, write: bool, level: int = 7
               ) -> tuple[int | None, int, int | None]:
        if self.model in ("68040", "68060"):
            return self._translate040(addr, write, False,
                                      ptest=True, max_level=level)
        return self._translate030(addr, write, False,
                                  ptest=True, max_level=level)

    @staticmethod
    def _signed8(v: int) -> int:
        return v - 0x100 if v & 0x80 else v

    @staticmethod
    def _signed16(v: int) -> int:
        return v - 0x10000 if v & 0x8000 else v

    @staticmethod
    def _signed32(v: int) -> int:
        return v - 0x100000000 if v & 0x80000000 else v

    @staticmethod
    def _fp_cond(cc: int, fpcc: int) -> bool:
        return Asm68k._fp_cond(cc, fpcc)

    @staticmethod
    def _ext_to_float(raw: int) -> float:
        return Asm68k._ext_to_float(raw)

    @staticmethod
    def _float_to_ext(value: float) -> bytes:
        return Asm68k._float_to_ext(value)

    @staticmethod
    def _packed_to_float(raw: int) -> float:
        return Asm68k._packed_to_float(raw)

    @staticmethod
    def _float_to_packed(value: float, k: int = 0) -> bytes:
        return Asm68k._float_to_packed(value, k)

    def _full_ea_addr(self, d: list[int], a: list[int], base: int,
                      ext: int, pc: int) -> tuple[int, int]:
        p = pc + 2
        bs = bool(ext & 0x0080)
        is_sup = bool(ext & 0x0040)
        bd_code = (ext >> 4) & 3
        bd = 0
        if bd_code == 2:
            bd = self._signed16(self._read(p, 2))
            p += 2
        elif bd_code == 3:
            bd = self._signed32(self._read(p, 4))
            p += 4
        od_code = ext & 3
        od = 0
        if od_code == 2:
            od = self._signed16(self._read(p, 2))
            p += 2
        elif od_code == 3:
            od = self._signed32(self._read(p, 4))
            p += 4
        idx = 0
        if not is_sup:
            reg = (ext >> 12) & 7
            idx = a[reg] if ext & 0x8000 else d[reg]
            if not ext & 0x0800:
                idx = self._signed16(idx & 0xFFFF)
            idx <<= (ext >> 9) & 3
        addr = (0 if bs else base) + bd
        i_is = ext & 7
        if i_is == 0:
            addr += idx
        elif i_is & 4:
            ptr = self._signed32(self._read(addr & _68_MAX, 4))
            addr = ptr + idx + od
        else:
            ptr = self._signed32(self._read((addr + idx) & _68_MAX, 4))
            addr = ptr + od
        return addr & _68_MAX, p

    def _ea(self, d: list[int], a: list[int], mode: int, reg: int,
            size: int, pc: int) -> tuple[tuple[str, int], int]:
        n = {0: 1, 1: 2, 2: 4}[size]
        if mode == 0:
            return ("d", reg), pc
        if mode == 1:
            return ("a", reg), pc
        if mode == 2:
            return ("m", a[reg]), pc
        if mode == 3:
            addr = a[reg]
            a[reg] = (a[reg] + n) & _68_MAX
            return ("m", addr), pc
        if mode == 4:
            a[reg] = (a[reg] - n) & _68_MAX
            return ("m", a[reg]), pc
        if mode == 5:
            disp = self._signed16(self._read(pc, 2))
            return ("m", (a[reg] + disp) & _68_MAX), pc + 2
        if mode == 6:
            ext = self._read(pc, 2)
            if ext & 0x0100:
                addr, newpc = self._full_ea_addr(d, a, a[reg], ext, pc)
                return ("m", addr), newpc
            disp = ext & 0xFF
            if disp & 0x80:
                disp -= 0x100
            idx = (ext >> 12) & 7
            index = a[idx] if ext & 0x8000 else d[idx]
            if not ext & 0x0800:
                index = self._signed16(index & 0xFFFF)
            index <<= (ext >> 9) & 3
            return ("m", (a[reg] + disp + index) & _68_MAX), pc + 2
        if mode == 7:
            if reg == 0:
                addr = self._signed16(self._read(pc, 2))
                return ("m", addr & _68_MAX), pc + 2
            if reg == 1:
                return ("m", self._read(pc, 4)), pc + 4
            if reg == 2:
                disp = self._signed16(self._read(pc, 2))
                return ("m", (pc + disp) & _68_MAX), pc + 2
            if reg == 3:
                ext = self._read(pc, 2)
                if ext & 0x0100:
                    addr, newpc = self._full_ea_addr(d, a, pc, ext, pc)
                    return ("m", addr), newpc
                disp = ext & 0xFF
                if disp & 0x80:
                    disp -= 0x100
                idx = (ext >> 12) & 7
                index = a[idx] if ext & 0x8000 else d[idx]
                if not ext & 0x0800:
                    index = self._signed16(index & 0xFFFF)
                index <<= (ext >> 9) & 3
                return ("m", (pc + disp + index) & _68_MAX), pc + 2
            if reg == 4:
                v = self._read(pc, 4 if size == 2 else 2)
                if size == 0:
                    v &= 0xFF
                elif size == 1:
                    v &= 0xFFFF
                return ("imm", v), pc + (4 if size == 2 else 2)
        raise AsmError("unsupported 68000 addressing mode")

    @staticmethod
    def _bits(size: int) -> int:
        return {0: 8, 1: 16, 2: 32}[size]

    def _get(self, c: tuple[str, int], size: int,
             d: list[int], a: list[int]) -> int:
        kind, v = c
        mask = (1 << self._bits(size)) - 1
        if kind == "d":
            return d[v] & mask
        if kind == "a":
            return a[v] & mask
        if kind == "imm":
            return v & mask
        return self._read(v, {0: 1, 1: 2, 2: 4}[size]) & mask

    def _set(self, c: tuple[str, int], size: int, v: int,
             d: list[int], a: list[int]) -> None:
        kind, reg = c
        if kind == "d":
            if size == 0:
                d[reg] = (d[reg] & ~0xFF) | (v & 0xFF)
            elif size == 1:
                d[reg] = (d[reg] & ~0xFFFF) | (v & 0xFFFF)
            else:
                d[reg] = v & _68_MAX
        elif kind == "a":
            a[reg] = v & _68_MAX
        else:
            self._write(reg, {0: 1, 1: 2, 2: 4}[size], v)

    @staticmethod
    def _cond(cc: int, n: int, z: int, v: int, c: int) -> bool:
        if cc == 0:
            return True
        if cc == 1:
            return False
        if cc == 2:
            return not c and not z
        if cc == 3:
            return bool(c or z)
        if cc == 4:
            return not c
        if cc == 5:
            return bool(c)
        if cc == 6:
            return not z
        if cc == 7:
            return bool(z)
        if cc == 8:
            return not v
        if cc == 9:
            return bool(v)
        if cc == 10:
            return not n
        if cc == 11:
            return bool(n)
        if cc == 12:
            return n == v
        if cc == 13:
            return n != v
        if cc == 14:
            return not z and n == v
        return bool(z or n != v)

    def _flags(self, f: list[int], result: int, size: int,
               carry: int, overflow: int) -> None:
        bits = self._bits(size)
        result &= (1 << bits) - 1
        f[0] = (result >> (bits - 1)) & 1
        f[1] = int(result == 0)
        f[2] = overflow
        f[3] = carry

    def _ea_fp(self, d: list[int], a: list[int], mode: int, reg: int,
               nbytes: int, pc: int) -> tuple[tuple[str, int], int]:
        if mode == 0:
            return ("d", reg), pc
        if mode == 1:
            return ("a", reg), pc
        if mode == 2:
            return ("m", a[reg]), pc
        if mode == 3:
            addr = a[reg]
            a[reg] = (a[reg] + nbytes) & 0xFFFFFFFF
            return ("m", addr), pc
        if mode == 4:
            a[reg] = (a[reg] - nbytes) & 0xFFFFFFFF
            return ("m", a[reg]), pc
        if mode == 5:
            disp = self._signed16(self._read(pc, 2))
            return ("m", (a[reg] + disp) & 0xFFFFFFFF), pc + 2
        if mode == 6:
            ext = self._read(pc, 2)
            disp = ext & 0xFF
            if disp & 0x80:
                disp -= 0x100
            idx = (ext >> 12) & 7
            index = a[idx] if ext & 0x8000 else d[idx]
            if not ext & 0x0800:
                index = self._signed16(index & 0xFFFF)
            index <<= (ext >> 9) & 3
            return ("m", (a[reg] + disp + index) & 0xFFFFFFFF), pc + 2
        if reg == 0:
            addr = self._signed16(self._read(pc, 2)) & 0xFFFFFFFF
            return ("m", addr), pc + 2
        if reg == 1:
            return ("m", self._read(pc, 4)), pc + 4
        if reg == 2:
            disp = self._signed16(self._read(pc, 2))
            return ("m", (pc + disp) & 0xFFFFFFFF), pc + 2
        if reg == 3:
            ext = self._read(pc, 2)
            disp = ext & 0xFF
            if disp & 0x80:
                disp -= 0x100
            idx = (ext >> 12) & 7
            index = a[idx] if ext & 0x8000 else d[idx]
            if not ext & 0x0800:
                index = self._signed16(index & 0xFFFF)
            index <<= (ext >> 9) & 3
            return ("m", (pc + disp + index) & 0xFFFFFFFF), pc + 2
        if reg == 4:
            data = bytes(self._read(pc + i, 1) for i in range(nbytes))
            return ("imm", int.from_bytes(data, "big")), pc + nbytes
        raise AsmError("unsupported 68000 FPU addressing mode")

    def _fp_read(self, c: tuple[str, int], fmt: str,
                 d: list[int]) -> float:
        kind, loc = c
        if kind == "d":
            if fmt == "B":
                return float(self._signed8(d[loc] & 0xFF))
            if fmt == "W":
                return float(self._signed16(d[loc] & 0xFFFF))
            if fmt == "L":
                return float(self._signed32(d[loc]))
            if fmt == "S":
                return struct.unpack(">f", (d[loc] & 0xFFFFFFFF).to_bytes(
                    4, "big"))[0]
            if fmt == "D":
                bits = ((d[loc] & 0xFFFFFFFF) << 32) | \
                    (d[(loc + 1) & 7] & 0xFFFFFFFF)
                return struct.unpack(">d", bits.to_bytes(8, "big"))[0]
        if kind == "a" and fmt == "L":
            return float(self._signed32(d[loc]))
        if kind == "m":
            size = _M68K_FP_SIZE.get(fmt)
            if size is None:
                raise AsmError("unknown 68000 FPU source format")
            data = bytes(self._read(loc + i, 1) for i in range(size))
            if fmt == "B":
                return float(self._signed8(data[0]))
            if fmt == "W":
                return float(self._signed16(int.from_bytes(data, "big")))
            if fmt == "L":
                return float(self._signed32(int.from_bytes(data, "big")))
            if fmt == "S":
                return struct.unpack(">f", data)[0]
            if fmt == "D":
                return struct.unpack(">d", data)[0]
            raw = int.from_bytes(data, "big")
            return (self._ext_to_float(raw) if fmt == "X"
                    else self._packed_to_float(raw))
        if kind == "imm":
            size = _M68K_FP_SIZE.get(fmt)
            if size is None:
                raise AsmError("unknown 68000 FPU source format")
            data = int(loc & ((1 << (8 * size)) - 1)).to_bytes(size, "big")
            if fmt == "B":
                return float(self._signed8(data[0]))
            if fmt == "W":
                return float(self._signed16(int.from_bytes(data, "big")))
            if fmt == "L":
                return float(self._signed32(int.from_bytes(data, "big")))
            if fmt == "S":
                return struct.unpack(">f", data)[0]
            if fmt == "D":
                return struct.unpack(">d", data)[0]
            raw = int.from_bytes(data, "big")
            return (self._ext_to_float(raw) if fmt == "X"
                    else self._packed_to_float(raw))
        raise AsmError("unsupported 68000 FPU source")

    def _fp_write(self, c: tuple[str, int], fmt: str, value: float,
                  d: list[int], k: int = 0) -> None:
        kind, loc = c
        if fmt == "B":
            raw = int(value) & 0xFF
            size = 1
        elif fmt == "W":
            raw = int(value) & 0xFFFF
            size = 2
        elif fmt == "L":
            raw = int(value) & 0xFFFFFFFF
            size = 4
        elif fmt == "S":
            raw = int.from_bytes(struct.pack(">f", value), "big")
            size = 4
        elif fmt == "D":
            raw = int.from_bytes(struct.pack(">d", value), "big")
            size = 8
        elif fmt == "X":
            raw = int.from_bytes(self._float_to_ext(value), "big")
            size = 12
        elif fmt == "P":
            raw = int.from_bytes(self._float_to_packed(value, k), "big")
            size = 12
        else:
            raise AsmError("unknown 68000 FPU destination format")
        if kind == "d":
            if fmt == "D":
                d[loc] = (raw >> 32) & 0xFFFFFFFF
                d[(loc + 1) & 7] = raw & 0xFFFFFFFF
            elif fmt in ("B", "W", "L", "S"):
                d[loc] = raw & 0xFFFFFFFF
            else:
                raise AsmError(
                    "68000 FPU extended/packed destination needs memory")
            return
        if kind == "m":
            for i in range(size):
                self._write(loc + i, 1, (raw >> (8 * (size - 1 - i))) & 0xFF)
            return
        raise AsmError("unsupported 68000 FPU destination")

    def run(self, start: int, max_steps: int = 200000) -> int:
        d = [0] * 8
        a = [0] * 8
        a[7] = 0x10000
        pc = start & _68_MAX
        f = [0, 0, 0, 0]       # N Z V C
        xf = 0
        usp = 0
        ctrl: dict[int, int] = {}
        self._ctrl = ctrl
        fpr = [0.0] * 8
        fpcc = 0
        fpcr = 0
        fpsr = 0
        fpiar = 0
        mmu = self._mmu = {name: 0 for name in _M68K_MMU_REGS}
        self._atc = {}
        self._sr = 0x2700

        def pmmu_cond(code: int) -> bool:
            bit = 15 - (code // 2)
            value = (mmu["MMUSR"] >> bit) & 1
            return bool(value) if code % 2 == 0 else not value

        def get_ccr() -> int:
            return (xf << 4) | (f[0] << 3) | (f[1] << 2) | (f[2] << 1) | f[3]

        def get_sr() -> int:
            return (self._sr & 0xFFE0) | get_ccr()

        def set_ccr(v: int) -> None:
            nonlocal xf
            xf = (v >> 4) & 1
            f[0] = (v >> 3) & 1
            f[1] = (v >> 2) & 1
            f[2] = (v >> 1) & 1
            f[3] = v & 1

        def set_sr(v: int) -> None:
            self._sr = v & 0xFFFF
            set_ccr(v & 0x1F)

        def imm(n: int) -> int:
            nonlocal pc
            v = self._read(pc, n)
            pc = (pc + n) & _68_MAX
            return v

        for _ in range(max_steps):
            if pc == 0xFFFFFFF0:
                return d[0]
            op = self._read(pc, 2, fetch=True)
            pc = (pc + 2) & _68_MAX
            if op in (0x4AC8, 0x4ACC):
                continue
            if op == 0xF800:
                imm(2)
                value = imm(2)
                set_ccr(value & 0x1F)
                return d[0]
            if (op & 0xFFF8) in (0xF5C8, 0xF588):
                # PLPAR/PLPAW: probe (An) in the data space and load the
                # translated address back into An.
                reg = op & 7
                try:
                    a[reg] = self._translate(a[reg], op == 0xF588)
                except AsmError:
                    a[reg] = 0
                continue
            if (op & 0xFF00) == 0xF400:
                continue
            if (op & 0xFFF0) == 0xF510:               # PFLUSHAN/PFLUSHA
                self._flush_atc(include_global=bool(op & 8))
                continue
            if (op & 0xFFF8) in (0xF500, 0xF508):     # PFLUSHN/PFLUSH
                self._flush_atc(addr=a[op & 7],
                                include_global=bool(op & 8))
                continue
            if (op & 0xFFF8) in (0xF548, 0xF568):      # PTESTW/PTESTR (An)
                addr = a[op & 7]
                write = not bool(op & 0x20)
                self._ptest(addr, write, 7)
                continue
            if (op & 0xFFC0) in (0xF100, 0xF140):
                self._ea(d, a, (op >> 3) & 7, op & 7, 2, pc)
                continue
            if (op & 0xFF00) == 0xF000 and \
                    (op & 0xFFC0) not in (0xF040, 0xF080, 0xF0C0) and (
                        op == 0xF000 or ((op >> 3) & 7) in (2, 5, 6) or
                        (((op >> 3) & 7) == 7 and (op & 7) < 2)):
                cmd = imm(2)
                mode = (cmd >> 10) & 7
                if cmd == 0xA000:                  # PFLUSHR
                    loc, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 2, pc)
                    if loc[0] == "m":
                        self._flush_atc(addr=loc[1])
                    continue
                if (cmd & 0xFFC0) == 0x2800 or \
                        (cmd & 0xFFF8) == 0x2C00:  # PVALID
                    self._ea(d, a, (op >> 3) & 7, op & 7, 2, pc)
                    continue
                if (cmd & 0xFC00) in (0x3400, 0x3C00):  # PFLUSHS
                    fc = cmd & 7
                    mask = (cmd >> 5) & 7
                    if op != 0xF000:
                        loc, pc = self._ea(d, a, (op >> 3) & 7, op & 7,
                                           2, pc)
                        self._flush_atc(fc, mask,
                                        loc[1] if loc[0] == "m" else None)
                    else:
                        self._flush_atc(fc, mask)
                    continue
                if (cmd & 0xE000) == 0x2000:
                    if mode == 0:                  # PLOADR/PLOADW
                        loc, pc = self._ea(d, a, (op >> 3) & 7, op & 7,
                                           2, pc)
                        if loc[0] == "m":
                            try:
                                self._translate(
                                    loc[1], not bool(cmd & 0x200))
                            except AsmError:
                                pass
                        continue
                    if mode in (4, 6):             # PFLUSH fc,mask[,ea]
                        fc = cmd & 7
                        mask = (cmd >> 5) & 7
                        if mode == 6:
                            loc, pc = self._ea(d, a, (op >> 3) & 7, op & 7,
                                               2, pc)
                            self._flush_atc(
                                fc, mask,
                                loc[1] if loc[0] == "m" else None)
                        else:
                            self._flush_atc(fc, mask)
                        continue
                if (cmd & 0xC000) == 0x8000:       # PTEST
                    loc, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 2, pc)
                    if loc[0] != "m":
                        raise AsmError("bad 68000 PTEST address")
                    level = (cmd >> 10) & 7 or 7
                    write = not bool(cmd & 0x200)
                    _phys, _status, last = self._ptest(
                        loc[1], write, level)
                    if cmd & 0x100 and last is not None:
                        a[(cmd >> 5) & 7] = last
                    continue
                preg = (cmd >> 10) & 0x1F
                rw = (cmd >> 9) & 1
                fd = (cmd >> 8) & 1
                names = {0x10: "TC", 0x12: "SRP", 0x13: "CRP",
                         0x02: "TT0", 0x03: "TT1", 0x18: "MMUSR"}
                name = names.get(preg)
                if name is None or (cmd & 0xFF) or (rw and fd):
                    raise AsmError("bad 68000 PMOVE")
                size = _M68K_MMU_REGS[name][1]
                loc, pc = self._ea(d, a, (op >> 3) & 7, op & 7,
                                   1 if size == 2 else 2, pc)
                if loc[0] != "m":
                    raise AsmError("bad 68000 PMOVE address")
                addr = loc[1] & _68_MAX
                if rw:
                    value = mmu[name] & ((1 << (size * 8)) - 1)
                    if size == 8:
                        self._write(addr, 4, value >> 32)
                        self._write((addr + 4) & _68_MAX, 4, value)
                    else:
                        self._write(addr, size, value)
                else:
                    if size == 8:
                        hi = self._read(addr, 4)
                        lo = self._read((addr + 4) & _68_MAX, 4)
                        mmu[name] = (hi << 32) | lo
                    else:
                        mmu[name] = self._read(addr, size)
                    if name in ("TC", "SRP", "CRP") and not fd:
                        self._flush_atc()
                continue
            if self.copro == "68851" and \
                    (op & 0xFFC0) in (0xF080, 0xF0C0):
                cond = op & 0xF
                base_pc = pc
                if op & 0x40:
                    off = self._signed32(imm(4))
                else:
                    off = self._signed16(imm(2))
                if pmmu_cond(cond):
                    pc = (base_pc + off) & _68_MAX
                continue
            if self.copro == "68851" and \
                    (op & 0xFFF8) == 0xF048:
                dn = op & 7
                base_pc = pc
                cond = imm(2)
                off = self._signed16(imm(2))
                if not pmmu_cond(cond):
                    d[dn] = (d[dn] & 0xFFFF0000) | ((d[dn] - 1) & 0xFFFF)
                    if (d[dn] & 0xFFFF) != 0xFFFF:
                        pc = (base_pc + off) & _68_MAX
                continue
            if self.copro == "68851" and op in (0xF07A, 0xF07B, 0xF07C):
                cond = imm(2)
                if pmmu_cond(cond):
                    return d[0]
                if op == 0xF07A:
                    imm(2)
                elif op == 0xF07B:
                    imm(4)
                continue
            if self.copro == "68851" and \
                    (op & 0xFFC0) == 0xF040:
                cond = imm(2)
                loc, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 0, pc)
                value = 0xFF if pmmu_cond(cond) else 0
                self._set(loc, 0, value, d, a)
                continue
            if (op & 0xFFF8) == 0xF048:
                dn = op & 7
                cc = imm(2) & 0x1F
                base_pc = pc
                off = self._signed16(imm(2))
                if self._fp_cond(cc, fpcc):
                    continue
                d[dn] = (d[dn] & 0xFFFF0000) | ((d[dn] - 1) & 0xFFFF)
                if (d[dn] & 0xFFFF) != 0xFFFF:
                    pc = (base_pc + off) & _68_MAX
                continue
            if (op & 0xFFC0) == 0xF040:
                cc = imm(2) & 0x1F
                loc, pc = self._ea_fp(d, a, (op >> 3) & 7, op & 7, 1, pc)
                value = 0xFF if self._fp_cond(cc, fpcc) else 0
                if loc[0] == "m":
                    self._write(loc[1], 1, value)
                elif loc[0] == "d":
                    d[loc[1]] = (d[loc[1]] & 0xFFFFFF00) | value
                else:
                    raise AsmError("bad 68000 FScc destination")
                continue
            if (op & 0xFFC0) in (0xF080, 0xF0C0):
                cc = op & 0x1F
                base_pc = pc
                if op & 0x40:
                    off = self._signed32(imm(4))
                else:
                    off = self._signed16(imm(2))
                if self._fp_cond(cc, fpcc):
                    pc = (base_pc + off) & _68_MAX
                continue
            if (op & 0xFFC0) == 0xF200:
                cmd = imm(2)
                opclass = (cmd >> 13) & 7
                rx = (cmd >> 10) & 7
                ry = (cmd >> 7) & 7
                ext = cmd & 0x7F
                ea_code = op & 0x3F
                mode = (ea_code >> 3) & 7
                reg = ea_code & 7
                invfmt = {v: k for k, v in _M68K_FP_FMT.items()}

                def safe(fn: Callable[..., float], *args: float) -> float:
                    try:
                        return fn(*args)
                    except (ValueError, OverflowError, ZeroDivisionError):
                        return math.nan

                if opclass in (6, 7):
                    store = opclass == 7
                    mode_bits = (cmd >> 11) & 3
                    dynamic = bool(mode_bits & 1)
                    pre = not (mode_bits & 2)
                    if dynamic:
                        mask = d[(cmd >> 4) & 7] & 0xFF
                    else:
                        mask = cmd & 0xFF
                    count = mask.bit_count()
                    nbytes = 12 * count
                    if pre:
                        if not store:
                            raise AsmError("bad 68000 FMOVEM direction")
                        loc, pc = self._ea_fp(d, a, 4, reg, nbytes, pc)
                        addr = loc[1]
                    else:
                        loc, pc = self._ea_fp(d, a, mode, reg, nbytes, pc)
                        if loc[0] != "m":
                            raise AsmError("bad 68000 FMOVEM address")
                        addr = loc[1]
                    k = 0
                    for n in range(8):
                        bit = (1 << n) if pre else (1 << (7 - n))
                        if not mask & bit:
                            continue
                        spot = (addr + 12 * k) & _68_MAX
                        if store:
                            fpdata = self._float_to_ext(fpr[n])
                            for i, b in enumerate(fpdata):
                                self._write(spot + i, 1, b)
                        else:
                            raw = int.from_bytes(bytes(
                                self._read(spot + i, 1) for i in range(12)),
                                "big")
                            fpr[n] = self._ext_to_float(raw)
                        k += 1
                    continue
                if opclass in (4, 5):
                    store = opclass == 5
                    list_bits = (cmd >> 10) & 7
                    count = list_bits.bit_count()
                    if count == 0:
                        continue
                    if count == 1:
                        which = (4 if list_bits & 4 else
                                 2 if list_bits & 2 else 1)
                        loc, pc = self._ea_fp(d, a, mode, reg, 4, pc)
                        if store:
                            value = fpcr if which == 4 else (
                                fpsr if which == 2 else fpiar)
                            if loc[0] == "d":
                                d[loc[1]] = value & _68_MAX
                            elif loc[0] == "a":
                                a[loc[1]] = value & _68_MAX
                            elif loc[0] == "m":
                                self._write(loc[1], 4, value)
                            else:
                                raise AsmError("bad 68000 FMOVE control dest")
                        else:
                            if loc[0] == "d":
                                value = d[loc[1]]
                            elif loc[0] == "a":
                                value = a[loc[1]]
                            elif loc[0] == "m":
                                value = self._read(loc[1], 4)
                            elif loc[0] == "imm":
                                value = loc[1] & _68_MAX
                            else:
                                raise AsmError("bad 68000 FMOVE control source")
                            if which == 4:
                                fpcr = value & _68_MAX
                            elif which == 2:
                                fpsr = value & _68_MAX
                                fpcc = (value >> 24) & 0xF
                            else:
                                fpiar = value & _68_MAX
                        continue
                    loc, pc = self._ea_fp(d, a, mode, reg, 4 * count, pc)
                    if loc[0] != "m":
                        raise AsmError("bad 68000 FMOVEM control address")
                    addr = loc[1]
                    k = 0
                    for bit, slot in ((4, "fpcr"), (2, "fpsr"), (1, "fpiar")):
                        if not list_bits & bit:
                            continue
                        spot = (addr + 4 * k) & _68_MAX
                        if store:
                            value = fpcr if slot == "fpcr" else (
                                fpsr if slot == "fpsr" else fpiar)
                            self._write(spot, 4, value)
                        else:
                            value = self._read(spot, 4)
                            if slot == "fpcr":
                                fpcr = value
                            elif slot == "fpsr":
                                fpsr = value
                                fpcc = (value >> 24) & 0xF
                            else:
                                fpiar = value
                        k += 1
                    continue
                if opclass == 2 and (cmd & 0xFC00) == 0x5C00:
                    fpr[ry] = _M68K_FP_ROM.get(ext, math.nan)
                    continue
                if opclass in (0, 2) and (cmd & 0x78) == 0x30:
                    if opclass == 0:
                        src_value = fpr[reg]
                    else:
                        fmt = invfmt.get(rx)
                        if fmt is None:
                            raise AsmError("unsupported 68000 FPU format")
                        nbytes = _M68K_FP_SIZE[fmt]
                        loc, pc = self._ea_fp(d, a, mode, reg, nbytes, pc)
                        src_value = self._fp_read(loc, fmt, d)
                    fpr[ry] = safe(math.cos, src_value)
                    fpr[ext & 7] = safe(math.sin, src_value)
                    continue
                if opclass == 0:
                    src_value = fpr[rx]
                    dest = ry
                elif opclass == 2:
                    fmt = invfmt.get(rx)
                    if fmt is None:
                        raise AsmError("unsupported 68000 FPU format")
                    if mode == 7 and reg == 4:
                        isize = _M68K_FP_IMM[fmt]
                        raw = int.from_bytes(bytes(
                            self._read(pc + i, 1) for i in range(isize)),
                            "big")
                        pc = (pc + isize) & _68_MAX
                        src_value = self._fp_read(("imm", raw), fmt, d)
                    else:
                        nbytes = _M68K_FP_SIZE[fmt]
                        loc, pc = self._ea_fp(d, a, mode, reg, nbytes, pc)
                        src_value = self._fp_read(loc, fmt, d)
                    dest = ry
                elif opclass == 3:
                    fmt = invfmt.get(rx)
                    if fmt is None:
                        raise AsmError("unsupported 68000 FPU format")
                    k = 0
                    if fmt == "P":
                        k = ext - 0x80 if ext & 0x40 else ext
                    elif ext != 0:
                        raise AsmError("unsupported 68000 FPU move form")
                    nbytes = _M68K_FP_SIZE[fmt]
                    loc, pc = self._ea_fp(d, a, mode, reg, nbytes, pc)
                    self._fp_write(loc, fmt, fpr[ry], d, k)
                    continue
                else:
                    raise AsmError("unsupported 68000 FPU command")

                if ext == 0x00:
                    fpr[dest] = src_value
                elif ext == 0x01:
                    fpr[dest] = float(round(src_value))
                elif ext == 0x03:
                    fpr[dest] = float(int(src_value))
                elif ext == 0x04:
                    fpr[dest] = safe(math.sqrt, src_value) \
                        if src_value >= 0 else math.nan
                elif ext == 0x18:
                    fpr[dest] = abs(src_value)
                elif ext == 0x1A:
                    fpr[dest] = -src_value
                elif ext == 0x22:
                    fpr[dest] = fpr[dest] + src_value
                elif ext == 0x23:
                    fpr[dest] = fpr[dest] * src_value
                elif ext == 0x20:
                    if src_value == 0.0:
                        fpr[dest] = math.copysign(
                            math.inf, fpr[dest]) if fpr[dest] else math.nan
                    else:
                        fpr[dest] = fpr[dest] / src_value
                elif ext == 0x28:
                    fpr[dest] = fpr[dest] - src_value
                elif ext == 0x38:
                    left, right = fpr[dest], src_value
                    if math.isnan(left) or math.isnan(right):
                        fpcc = 1
                    else:
                        fpcc = (int(left < right) << 3) | \
                            (int(left == right) << 2)
                        if math.isinf(left) and math.isinf(right):
                            fpcc |= 2
                    fpsr = (fpsr & 0x00FFFFFF) | (fpcc << 24)
                    f[0] = int(left < right)
                    f[1] = int(left == right)
                    f[2] = 0
                    f[3] = int(left < right)
                elif ext == 0x3A:
                    if math.isnan(src_value):
                        fpcc = 1
                    else:
                        fpcc = (int(src_value < 0) << 3) | \
                            (int(src_value == 0) << 2)
                        if math.isinf(src_value):
                            fpcc |= 2
                    fpsr = (fpsr & 0x00FFFFFF) | (fpcc << 24)
                    f[0] = int(src_value < 0)
                    f[1] = int(src_value == 0)
                    f[2] = f[3] = 0
                elif ext == 0x0E:
                    fpr[dest] = safe(math.sin, src_value)
                elif ext == 0x1D:
                    fpr[dest] = safe(math.cos, src_value)
                elif ext == 0x0F:
                    fpr[dest] = safe(math.tan, src_value)
                elif ext == 0x0C:
                    fpr[dest] = safe(math.asin, src_value)
                elif ext == 0x1C:
                    fpr[dest] = safe(math.acos, src_value)
                elif ext == 0x0A:
                    fpr[dest] = safe(math.atan, src_value)
                elif ext == 0x02:
                    fpr[dest] = safe(math.sinh, src_value)
                elif ext == 0x19:
                    fpr[dest] = safe(math.cosh, src_value)
                elif ext == 0x09:
                    fpr[dest] = safe(math.tanh, src_value)
                elif ext == 0x0D:
                    fpr[dest] = safe(math.atanh, src_value)
                elif ext == 0x14:
                    fpr[dest] = safe(math.log, src_value)
                elif ext == 0x16:
                    fpr[dest] = safe(math.log2, src_value)
                elif ext == 0x15:
                    fpr[dest] = safe(math.log10, src_value)
                elif ext == 0x06:
                    fpr[dest] = safe(math.log1p, src_value)
                elif ext == 0x10:
                    fpr[dest] = safe(math.exp, src_value)
                elif ext == 0x08:
                    fpr[dest] = safe(math.expm1, src_value)
                elif ext == 0x11:
                    fpr[dest] = safe(lambda x: 2.0 ** x, src_value)
                elif ext == 0x12:
                    fpr[dest] = safe(lambda x: 10.0 ** x, src_value)
                elif ext == 0x1E:
                    fpr[dest] = float(math.frexp(src_value)[1] - 1)
                elif ext == 0x1F:
                    fpr[dest] = math.frexp(src_value)[0] * 2.0
                elif ext == 0x21:
                    fpr[dest] = safe(math.fmod, fpr[dest], src_value)
                elif ext == 0x25:
                    fpr[dest] = safe(math.remainder, fpr[dest], src_value)
                elif ext == 0x26:
                    fpr[dest] = fpr[dest] * (2.0 ** int(src_value))
                elif ext == 0x24:
                    fpr[dest] = (fpr[dest] / src_value) if src_value else math.nan
                elif ext == 0x27:
                    fpr[dest] = fpr[dest] * src_value
                else:
                    raise AsmError(
                        "unsupported 68000 FPU operation %02X" % ext)
                continue
            if op == 0x4E71:
                continue
            if op == 0x4E75:
                if a[7] == 0x10000:
                    return d[0]
                pc = self._read(a[7], 4)
                a[7] = (a[7] + 4) & _68_MAX
                continue
            if op == 0x4E77:
                if a[7] == 0x10000:
                    return d[0]
                cc = self._read(a[7], 2)
                a[7] = (a[7] + 2) & _68_MAX
                pc = self._read(a[7], 4)
                a[7] = (a[7] + 4) & _68_MAX
                f[0] = (cc >> 3) & 1
                f[1] = (cc >> 2) & 1
                f[2] = (cc >> 1) & 1
                f[3] = cc & 1
                xf = (cc >> 4) & 1
                continue
            if op == 0x4AFC:                          # ILLEGAL
                set_sr(get_sr() | 0x2000)
                a[7] = (a[7] - 4) & _68_MAX
                self._write(a[7], 4, pc)
                a[7] = (a[7] - 2) & _68_MAX
                self._write(a[7], 2, get_sr())
                pc = self._read(4 * 4, 4) & _68_MAX
                continue
            if op in (0x4E7A, 0x4E7B):                # MOVEC
                ext_mc = imm(2)
                regcode = (ext_mc >> 12) & 0xF
                crcode = ext_mc & 0xFFF
                to_reg = op == 0x4E7A
                if regcode < 8:
                    old = d[regcode]
                else:
                    old = a[regcode - 8]
                if to_reg:
                    value = usp if crcode == 0x800 else ctrl.get(crcode, 0)
                    if regcode < 8:
                        d[regcode] = value & _68_MAX
                    else:
                        a[regcode - 8] = value & _68_MAX
                elif crcode == 0x800:
                    usp = old & _68_MAX
                else:
                    ctrl[crcode] = old & _68_MAX
                    if crcode in (0x003, 0x805, 0x806):
                        self._flush_atc()
                continue
            if op in (0x0CFC, 0x0EFC):                # CAS2
                size = 1 if op == 0x0CFC else 2
                bits = {1: 16, 2: 32}[size]
                mask = (1 << bits) - 1
                ext1 = imm(2)
                ext2 = imm(2)
                rn1, du1, dc1 = (ext1 >> 12) & 0xF, (ext1 >> 6) & 7, ext1 & 7
                rn2, du2, dc2 = (ext2 >> 12) & 0xF, (ext2 >> 6) & 7, ext2 & 7
                addr1 = a[rn1 - 8] if rn1 >= 8 else d[rn1]
                addr2 = a[rn2 - 8] if rn2 >= 8 else d[rn2]
                nb = 2 if size == 1 else 4
                mem1 = self._read(addr1, nb) & mask
                mem2 = self._read(addr2, nb) & mask
                res1 = (mem1 - (d[dc1] & mask)) & mask
                ok1 = res1 == 0
                res2 = (mem2 - (d[dc2] & mask)) & mask
                ok2 = res2 == 0
                result = res1 if not ok1 else res2
                f[0] = (result >> (bits - 1)) & 1
                f[1] = int(result == 0)
                f[2] = 0
                f[3] = int(mem1 < (d[dc1] & mask)) if not ok1 else \
                    int(mem2 < (d[dc2] & mask))
                if ok1 and ok2:
                    self._write(addr1, nb, d[du1] & mask)
                    self._write(addr2, nb, d[du2] & mask)
                else:
                    if not ok1:
                        d[dc1] = (d[dc1] & ~mask) | mem1
                    if not ok2:
                        d[dc2] = (d[dc2] & ~mask) | mem2
                continue
            if (op & 0xFFC0) in (0x0AC0, 0x0CC0, 0x0EC0):  # CAS
                size = 0 if (op & 0x0E00) == 0x0A00 else (
                    1 if (op & 0x0E00) == 0x0C00 else 2)
                ea_cas, pc = self._ea(d, a, (op >> 3) & 7, op & 7, size, pc)
                ext_cas = imm(2)
                du = (ext_cas >> 6) & 7
                dc = ext_cas & 7
                bits = {0: 8, 1: 16, 2: 32}[size]
                mask = (1 << bits) - 1
                mem = self._get(ea_cas, size, d, a) & mask
                dcval = d[dc] & mask
                result = (mem - dcval) & mask
                f[0] = (result >> (bits - 1)) & 1
                f[1] = int(result == 0)
                f[2] = 0
                f[3] = int(mem < dcval)
                if mem == dcval:
                    self._set(ea_cas, size, d[du] & mask, d, a)
                else:
                    d[dc] = (d[dc] & ~mask) | mem
                continue
            if (op & 0xFE00) in (0x0E00, 0x1600):
                size = (op >> 6) & 3
                to_mem = bool(op & 0x1000)
                ea_ms, pc = self._ea(d, a, (op >> 3) & 7, op & 7, size, pc)
                ext_ms = imm(2)
                regcode = (ext_ms >> 12) & 0xF
                if to_mem:
                    value = d[regcode] if regcode < 8 else a[regcode - 8]
                    self._set(ea_ms, size, value, d, a)
                else:
                    value = self._get(ea_ms, size, d, a)
                    if size == 1 and value & 0x8000:
                        value |= 0xFFFF0000
                    elif size == 0 and value & 0x80:
                        value |= 0xFFFFFF00
                    if regcode < 8:
                        d[regcode] = value & _68_MAX
                    else:
                        a[regcode - 8] = value & _68_MAX
                continue
            if (op & 0xFFC0) == 0x06C0:
                if (op & 0x003F) <= 0x0F:             # RTM
                    if a[7] == 0x10000:
                        return d[0]
                    pc = self._read(a[7], 4)
                    a[7] = (a[7] + 4) & _68_MAX
                else:                                 # CALLM
                    ea_cm, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 2, pc)
                    imm(2)
                    if ea_cm[0] != "m":
                        raise AsmError("68000 CALLM needs a memory descriptor")
                    entry = self._read((ea_cm[1] + 4) & _68_MAX, 4)
                    a[7] = (a[7] - 4) & _68_MAX
                    self._write(a[7], 4, pc)
                    pc = entry
                continue
            if (op & 0xFFF8) == 0x4808:               # LINK.L
                an_link = op & 7
                disp_link = self._signed32(imm(4))
                a[7] = (a[7] - 4) & _68_MAX
                self._write(a[7], 4, a[an_link])
                a[an_link] = a[7]
                a[7] = (a[7] + disp_link) & _68_MAX
                continue
            if (op & 0xF1F8) in (0x8140, 0x8148, 0x8180, 0x8188):
                dy = (op >> 9) & 7
                dx = op & 7
                adj = imm(2)
                is_pack = bool(op & 0x0040)
                to_memory = bool(op & 0x0008)
                if not to_memory:
                    if is_pack:
                        temp = ((d[dx] & 0xFFFF) + adj) & 0xFFFF
                        packed = (((temp >> 8) & 0xF) << 4) | (temp & 0xF)
                        d[dy] = (d[dy] & 0xFFFFFF00) | packed
                    else:
                        packed_src = d[dx] & 0xFF
                        temp = ((((packed_src >> 4) & 0xF) << 8) |
                                (packed_src & 0xF)) + adj
                        d[dy] = (d[dy] & 0xFFFF0000) | (temp & 0xFFFF)
                elif is_pack:
                    a[dx] = (a[dx] - 2) & _68_MAX
                    temp = (self._read(a[dx], 2) + adj) & 0xFFFF
                    packed = (((temp >> 8) & 0xF) << 4) | (temp & 0xF)
                    dec = 2 if dy == 7 else 1
                    a[dy] = (a[dy] - dec) & _68_MAX
                    self._write(a[dy], 1, packed)
                else:
                    a[dx] = (a[dx] - 1) & _68_MAX
                    packed_src = self._read(a[dx], 1)
                    temp = ((((packed_src >> 4) & 0xF) << 8) |
                            (packed_src & 0xF)) + adj
                    a[dy] = (a[dy] - 2) & _68_MAX
                    self._write(a[dy], 2, temp & 0xFFFF)
                continue
            if (op & 0xFFF8) == 0x49C0:               # EXTB.L
                dn_extb = op & 7
                v = d[dn_extb] & 0xFF
                d[dn_extb] = (v | 0xFFFFFF00) if v & 0x80 else v
                d[dn_extb] &= _68_MAX
                f[0] = (d[dn_extb] >> 31) & 1
                f[1] = int(d[dn_extb] == 0)
                f[2] = f[3] = 0
                continue
            if (op & 0xFFC0) in (0x4C00, 0x4C40):     # MUL.L / DIV.L
                is_div = bool(op & 0x0040)
                ea_md, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 2, pc)
                ext_md = imm(2)
                dl = (ext_md >> 12) & 7
                dh = ext_md & 7
                md_signed = bool(ext_md & 0x0800)
                md_wide = bool(ext_md & 0x0400)
                md_src = self._get(ea_md, 2, d, a)
                if not is_div:
                    if md_signed:
                        prod = self._signed32(d[dl]) * self._signed32(md_src)
                    else:
                        prod = d[dl] * md_src
                    lo = prod & 0xFFFFFFFF
                    hi = (prod >> 32) & 0xFFFFFFFF
                    if md_wide:
                        d[dh] = hi
                        d[dl] = lo
                        f[0] = (hi >> 31) & 1
                        f[1] = int((hi | lo) == 0)
                        f[2] = f[3] = 0
                    else:
                        d[dl] = lo
                        f[0] = (lo >> 31) & 1
                        f[1] = int(lo == 0)
                        if md_signed:
                            sign_ext = 0xFFFFFFFF if lo & 0x80000000 else 0
                            f[2] = int(hi != sign_ext)
                        else:
                            f[2] = int(hi != 0)
                        f[3] = 0
                    continue
                if md_src == 0:
                    raise AsmError("68000 divide by zero")
                if md_wide:
                    dividend = (d[dh] << 32) | d[dl]
                    if md_signed:
                        dividend = self._signed32(d[dh]) * (1 << 32) + d[dl]
                else:
                    dividend = self._signed32(d[dl]) if md_signed else d[dl]
                divisor = self._signed32(md_src) if md_signed else md_src
                if md_signed:
                    quot = abs(dividend) // abs(divisor)
                    if (dividend < 0) != (divisor < 0):
                        quot = -quot
                else:
                    quot = dividend // divisor
                rem = dividend - quot * divisor
                if quot < -0x80000000 or quot > 0x7FFFFFFF:
                    f[2] = 1
                    f[3] = 0
                    continue
                if md_wide or dh != dl:
                    d[dh] = rem & 0xFFFFFFFF
                d[dl] = quot & 0xFFFFFFFF
                f[0] = (d[dl] >> 31) & 1
                f[1] = int(d[dl] == 0)
                f[2] = f[3] = 0
                continue
            if (op & 0xF0FF) in (0x50FA, 0x50FB, 0x50FC):  # TRAPcc
                kind = op & 0xFF
                if kind == 0xFA:
                    imm(2)
                elif kind == 0xFB:
                    imm(4)
                cc = (op >> 8) & 0xF
                if self._cond(cc, f[0], f[1], f[2], f[3]):
                    return d[0]
                continue
            if (op & 0xFFC0) in (0x00C0, 0x02C0, 0x04C0):   # CHK2/CMP2
                size = 2 if op & 0x0400 else (1 if op & 0x0200 else 0)
                ea_chk, pc = self._ea(d, a, (op >> 3) & 7, op & 7, size, pc)
                ext_chk = imm(2)
                regcode = (ext_chk >> 12) & 0xF
                is_chk = bool(ext_chk & 0x0800)
                if ea_chk[0] != "m":
                    raise AsmError("68000 CHK2/CMP2 needs a memory EA")
                n = {0: 1, 1: 2, 2: 4}[size]
                lower = self._read(ea_chk[1], n)
                upper = self._read((ea_chk[1] + n) & _68_MAX, n)
                bits = {0: 8, 1: 16, 2: 32}[size]
                mask = (1 << bits) - 1
                def sx_bounds(v: int) -> int:
                    v &= mask
                    return v - (1 << bits) if v & (1 << (bits - 1)) else v
                lower = sx_bounds(lower)
                upper = sx_bounds(upper)
                if regcode < 8:
                    value = sx_bounds(d[regcode])
                else:
                    value = self._signed32(a[regcode - 8])
                on_bound = value == lower or value == upper
                if lower <= upper:
                    outside = not on_bound and (value < lower or value > upper)
                else:
                    outside = not on_bound and (value > upper and value < lower)
                f[0] = 0
                f[1] = int(on_bound)
                f[2] = 0
                f[3] = int(outside)
                if is_chk and outside:
                    return d[0]
                continue
            if (op & 0xFFF0) == 0x4E40:               # TRAP
                vec = 32 + (op & 0xF)
                set_sr(get_sr() | 0x2000)
                a[7] = (a[7] - 4) & _68_MAX
                self._write(a[7], 4, pc)
                a[7] = (a[7] - 2) & _68_MAX
                self._write(a[7], 2, get_sr())
                pc = self._read(vec * 4, 4) & _68_MAX
                continue
            if (op & 0xFFC0) == 0x4EC0:
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 2, pc)
                if c[0] != "m":
                    raise AsmError("68000 JMP needs a memory address")
                pc = c[1] & _68_MAX
                continue
            if (op & 0xFFC0) == 0x4E80:
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 2, pc)
                if c[0] != "m":
                    raise AsmError("68000 JSR needs a memory address")
                a[7] = (a[7] - 4) & _68_MAX
                self._write(a[7], 4, pc)
                pc = c[1] & _68_MAX
                continue
            if (op & 0xF100) == 0x7000:
                dn = (op >> 9) & 7
                v = op & 0xFF
                if v & 0x80:
                    v -= 256
                d[dn] = v & _68_MAX
                f[0] = (d[dn] >> 31) & 1
                f[1] = int(d[dn] == 0)
                f[2] = f[3] = 0
                continue
            if (op & 0xFFF8) in (0x4E60, 0x4E68):     # MOVE An,USP / USP,An
                an = op & 7
                if (op & 0xFFF8) == 0x4E60:
                    usp = a[an]
                else:
                    a[an] = usp
                continue
            if (op & 0xFFC0) in (0x40C0, 0x42C0, 0x44C0, 0x46C0):
                kind = op & 0xFFC0
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 1, pc)
                if kind == 0x40C0:
                    self._set(c, 1, get_sr(), d, a)
                elif kind == 0x42C0:
                    self._set(c, 1, get_ccr(), d, a)
                elif kind == 0x44C0:
                    set_ccr(self._get(c, 1, d, a))
                else:
                    set_sr(self._get(c, 1, d, a))
                continue
            if op in (0x003C, 0x007C, 0x023C, 0x027C, 0x0A3C, 0x0A7C):
                value = imm(2)
                sr_field = "SR" if op & 0x0040 else "CCR"
                current = get_sr() if sr_field == "SR" else get_ccr()
                if (op & 0xFF00) == 0x0000:
                    current |= value
                elif (op & 0xFF00) == 0x0200:
                    current &= value
                else:
                    current ^= value
                if sr_field == "SR":
                    set_sr(current)
                else:
                    set_ccr(current)
                continue
            if (op & 0xF138) == 0x0108:               # MOVEP
                dn = (op >> 9) & 7
                an = op & 7
                disp = self._signed16(imm(2))
                addr = (a[an] + disp) & _68_MAX
                opc = (op >> 6) & 7
                nbytes = 4 if opc in (5, 7) else 2
                if opc in (4, 5):                     # memory to register
                    value = 0
                    for i in range(nbytes):
                        value = (value << 8) | self._read(addr + i * 2, 1)
                    if nbytes == 2:
                        d[dn] = (d[dn] & 0xFFFF0000) | value
                    else:
                        d[dn] = value
                else:                                 # register to memory
                    for i in range(nbytes):
                        shift = 8 * (nbytes - 1 - i)
                        self._write(addr + i * 2, 1, (d[dn] >> shift) & 0xFF)
                continue
            if (op & 0xF1C0) in (0x4100, 0x4180):     # CHK.L / CHK.W
                chk_long = (op & 0xF1C0) == 0x4100
                dn = (op >> 9) & 7
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7,
                                 2 if chk_long else 1, pc)
                if chk_long:
                    bound = self._signed32(self._get(c, 2, d, a))
                    value = self._signed32(d[dn])
                else:
                    bound = self._signed16(self._get(c, 1, d, a))
                    value = self._signed16(d[dn] & 0xFFFF)
                f[0] = int(value < 0)
                f[1] = int(value == 0)
                f[2] = f[3] = 0
                if value < 0 or value > bound:
                    return d[0]
                continue
            if (op & 0xFFF8) == 0x4848:               # BKPT
                return d[0]
            if op == 0x4E74:                          # RTD
                disp = self._signed16(imm(2))
                if a[7] == 0x10000:
                    return d[0]
                pc = self._read(a[7], 4)
                a[7] = (a[7] + 4 + disp) & _68_MAX
                continue
            if (op & 0xFFC0) in _BF68.values():
                kind = op & 0xFFC0
                bf_ea, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 2, pc)
                ext = imm(2)
                dn_bf = (ext >> 12) & 7
                offcode = (ext >> 6) & 0x3F
                widcode = ext & 0x3F
                off = (d[offcode & 7] & 0x1F) if offcode & 0x20 else offcode
                width = (d[widcode & 7] & 0x1F) if widcode & 0x20 else widcode
                if width == 0:
                    width = 32
                if off + width > 32:
                    width = 32 - off
                shift = 32 - off - width
                mask = ((1 << width) - 1) << shift
                value = self._get(bf_ea, 2, d, a)
                field = (value & mask) >> shift
                bf_sign = bool(field & (1 << (width - 1)))
                f[0] = int(bf_sign)
                f[1] = int(field == 0)
                f[2] = f[3] = 0
                if kind == 0xE9C0:                    # BFEXTU
                    if dn_bf:
                        d[dn_bf] = field
                elif kind == 0xEBC0:                  # BFEXTS
                    if dn_bf:
                        bf_signed = field - (1 << width) if bf_sign else field
                        d[dn_bf] = bf_signed & _68_MAX
                elif kind == 0xEDC0:                  # BFFFO
                    if dn_bf:
                        d[dn_bf] = width if field == 0 else \
                            width - field.bit_length()
                elif kind == 0xEFC0:                  # BFINS
                    ins = d[dn_bf] & ((1 << width) - 1)
                    new = (value & ~mask) | (ins << shift)
                    self._set(bf_ea, 2, new, d, a)
                    f[0] = int(bool(ins & (1 << (width - 1))))
                    f[1] = int(ins == 0)
                elif kind == 0xEAC0:                  # BFCHG
                    self._set(bf_ea, 2, value ^ mask, d, a)
                elif kind == 0xECC0:                  # BFCLR
                    self._set(bf_ea, 2, value & ~mask, d, a)
                elif kind == 0xEEC0:                  # BFSET
                    self._set(bf_ea, 2, value | mask, d, a)
                continue
            if (op & 0xFF00) in (0x0000, 0x0200, 0x0400, 0x0600,
                                 0x0A00, 0x0C00):
                opn = op & 0xFF00
                size = (op >> 6) & 3
                if size == 3:
                    raise AsmError("bad 68000 immediate size")
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, size, pc)
                width = 4 if size == 2 else 2
                ival = self._read(pc, width)
                pc = (pc + width) & _68_MAX
                mask = (1 << self._bits(size)) - 1
                bv = self._get(c, size, d, a)
                if opn == 0x0C00:
                    r = (bv - ival) & mask
                    carry = int(bv < ival)
                    over = int(((bv ^ ival) & (bv ^ r) &
                                (1 << (self._bits(size) - 1))) != 0)
                    self._flags(f, r, size, carry, over)
                    continue
                if opn == 0x0000:
                    r = (bv | ival) & mask
                elif opn == 0x0200:
                    r = (bv & ival) & mask
                elif opn == 0x0A00:
                    r = (bv ^ ival) & mask
                elif opn == 0x0400:
                    r = (bv - ival) & mask
                    carry = int(bv < ival)
                    over = int(((bv ^ ival) & (bv ^ r) &
                                (1 << (self._bits(size) - 1))) != 0)
                    self._set(c, size, r, d, a)
                    self._flags(f, r, size, carry, over)
                    xf = carry
                    continue
                else:
                    r = (bv + ival) & mask
                    carry = int(bv + ival > mask)
                    over = int((~(bv ^ ival) & (bv ^ r) &
                                (1 << (self._bits(size) - 1))) != 0)
                    self._set(c, size, r, d, a)
                    self._flags(f, r, size, carry, over)
                    xf = carry
                    continue
                self._set(c, size, r, d, a)
                self._flags(f, r, size, 0, 0)
                continue
            if (op & 0xF1C0) in (0xD0C0, 0xD1C0, 0x90C0, 0x91C0,
                                 0xB0C0, 0xB1C0):
                opn = op & 0xF1C0
                an = (op >> 9) & 7
                size = 2 if op & 0x100 else 1
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, size, pc)
                v = self._get(c, size, d, a)
                if size == 1:
                    v = self._signed16(v)
                if opn in (0xB0C0, 0xB1C0):
                    r = (a[an] - v) & _68_MAX
                    carry = int(a[an] < (v & _68_MAX))
                    over = int(((a[an] ^ v) & (a[an] ^ r) & 0x80000000) != 0)
                    self._flags(f, r, 2, carry, over)
                else:
                    r = (a[an] + v) & _68_MAX if opn in (0xD0C0, 0xD1C0) \
                        else (a[an] - v) & _68_MAX
                    if opn in (0xD0C0, 0xD1C0):
                        carry = int(a[an] + v > _68_MAX)
                        over = int((~(a[an] ^ v) & (a[an] ^ r) &
                                    0x80000000) != 0)
                    else:
                        carry = int(a[an] < (v & _68_MAX))
                        over = int(((a[an] ^ v) & (a[an] ^ r) &
                                    0x80000000) != 0)
                    a[an] = r
                    self._flags(f, r, 2, carry, over)
                continue
            if (op & 0xFF00) in (0x4000, 0x4400, 0x4600):
                opn = op & 0xFF00
                size = (op >> 6) & 3
                if size == 3:
                    raise AsmError("bad 68000 unary size")
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, size, pc)
                bits = self._bits(size)
                mask = (1 << bits) - 1
                v = self._get(c, size, d, a)
                if opn == 0x4600:
                    r = (~v) & mask
                    self._set(c, size, r, d, a)
                    self._flags(f, r, size, 0, 0)
                    continue
                if opn == 0x4400:
                    r = (-v) & mask
                    carry = int(v != 0)
                else:
                    r = (-v - xf) & mask
                    carry = int(v != 0 or xf)
                over = int(r == (1 << (bits - 1)))
                self._set(c, size, r, d, a)
                self._flags(f, r, size, carry, over)
                xf = carry
                continue
            if (op & 0xFFC0) == 0x4840:
                ea_mode = (op >> 3) & 7
                ea_reg = op & 7
                if ea_mode == 0:
                    v = d[ea_reg]
                    d[ea_reg] = ((v & 0xFFFF) << 16) | ((v >> 16) & 0xFFFF)
                    self._flags(f, d[ea_reg], 2, 0, 0)
                else:
                    c, pc = self._ea(d, a, ea_mode, ea_reg, 2, pc)
                    a[7] = (a[7] - 4) & _68_MAX
                    self._write(a[7], 4, c[1])
                continue
            if (op & 0xFFF8) in (0x4880, 0x48C0):
                dn = op & 7
                if (op & 0xFFF8) == 0x4880:
                    v = d[dn] & 0xFF
                    r = v | (0xFFFFFF00 if v & 0x80 else 0)
                else:
                    v = d[dn] & 0xFFFF
                    r = v | (0xFFFF0000 if v & 0x8000 else 0)
                d[dn] = r & _68_MAX
                self._flags(f, d[dn], 2 if (op & 0xFFF8) == 0x48C0 else 1, 0, 0)
                continue
            if (op & 0xF1F8) in (0xC140, 0xC148, 0xC188):
                opn = op & 0xF1F8
                rx = (op >> 9) & 7
                ry = op & 7
                if opn == 0xC140:
                    d[rx], d[ry] = d[ry], d[rx]
                elif opn == 0xC148:
                    a[rx], a[ry] = a[ry], a[rx]
                else:
                    d[rx], a[ry] = a[ry], d[rx]
                continue
            if (op & 0xF1C0) in (0x80C0, 0x81C0, 0xC0C0, 0xC1C0):
                opn = op & 0xF1C0
                dn = (op >> 9) & 7
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 1, pc)
                v = self._get(c, 1, d, a)
                if opn in (0x80C0, 0x81C0):
                    dividend = d[dn]
                    if opn == 0x81C0:
                        divisor = self._signed16(v)
                        if divisor == 0:
                            raise AsmError("68000 divide by zero")
                        quot = int(dividend / divisor)
                        rem = dividend - quot * divisor
                    else:
                        divisor = v
                        if divisor == 0:
                            raise AsmError("68000 divide by zero")
                        quot = dividend // divisor
                        rem = dividend % divisor
                    if not -32768 <= quot <= 32767:
                        f[2] = 1
                        f[3] = 0
                        continue
                    d[dn] = ((rem & 0xFFFF) << 16) | (quot & 0xFFFF)
                    self._flags(f, quot & 0xFFFF, 1, 0, 0)
                else:
                    if opn == 0xC1C0:
                        p = self._signed16(d[dn] & 0xFFFF) * \
                            self._signed16(v)
                    else:
                        p = (d[dn] & 0xFFFF) * v
                    d[dn] = p & _68_MAX
                    self._flags(f, d[dn], 2, 0, 0)
                continue
            if (op & 0xFFF8) in (0x4E50, 0x4E58):
                an = op & 7
                if (op & 0xFFF8) == 0x4E50:
                    disp = self._signed16(self._read(pc, 2))
                    pc = (pc + 2) & _68_MAX
                    a[7] = (a[7] - 4) & _68_MAX
                    self._write(a[7], 4, a[an])
                    a[an] = a[7]
                    a[7] = (a[7] + disp) & _68_MAX
                else:
                    a[7] = a[an]
                    a[an] = self._read(a[7], 4)
                    a[7] = (a[7] + 4) & _68_MAX
                continue
            if (op & 0xF000) == 0xE000:
                if (op & 0x00C0) == 0x00C0:
                    shift_ea, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 1, pc)
                    v = self._get(shift_ea, 1, d, a)
                    index = (op >> 9) & 7
                    typ = index >> 1
                    direction = index & 1
                    count = 1
                    width = 1
                else:
                    dn = op & 7
                    size = (op >> 6) & 3
                    if size == 3:
                        raise AsmError("bad 68000 shift size")
                    count_field = (op >> 9) & 7
                    ir = (op >> 5) & 1
                    direction = (op >> 8) & 1
                    typ = (op >> 3) & 3
                    count = (d[count_field] & 63) if ir else \
                        (count_field if count_field else 8)
                    v = d[dn]
                    width = size
                    shift_ea = None
                if count:
                    bits = self._bits(width)
                    mask = (1 << bits) - 1
                    value = v & mask
                    carry = 0
                    over = 0
                    for _ in range(count):
                        if typ == 0:                       # arithmetic
                            if direction:
                                carry = (value >> (bits - 1)) & 1
                                new = (value << 1) & mask
                                if ((new ^ value) & (1 << (bits - 1))):
                                    over = 1
                            else:
                                carry = value & 1
                                new = (value >> 1) | (value & (1 << (bits - 1)))
                        elif typ == 1:                     # logical
                            if direction:
                                carry = (value >> (bits - 1)) & 1
                                new = (value << 1) & mask
                            else:
                                carry = value & 1
                                new = value >> 1
                        elif typ == 2:                     # rotate through X
                            if direction:
                                carry = (value >> (bits - 1)) & 1
                                new = ((value << 1) | xf) & mask
                            else:
                                carry = value & 1
                                new = (value >> 1) | (xf << (bits - 1))
                            xf = carry
                        else:                              # rotate
                            if direction:
                                carry = (value >> (bits - 1)) & 1
                                new = ((value << 1) | carry) & mask
                            else:
                                carry = value & 1
                                new = (value >> 1) | (carry << (bits - 1))
                        value = new
                    if typ != 2:
                        xf = carry
                    self._flags(f, value, width, carry, over)
                    if shift_ea is None:
                        d[dn] = (d[dn] & ~mask) | value
                    else:
                        self._set(shift_ea, width, value, d, a)
                continue
            if (op & 0xFFC0) in (0x0100, 0x0140, 0x0180, 0x01C0):
                opn = op & 0xFFC0
                dn = (op >> 9) & 7
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 0, pc)
                bit = d[dn] & (31 if c[0] in ("d", "a") else 7)
                value = self._get(c, 0, d, a)
                test = (value >> bit) & 1
                f[1] = int(test == 0)
                if opn != 0x0100:
                    if opn == 0x0140:
                        value ^= 1 << bit
                    elif opn == 0x0180:
                        value &= ~(1 << bit)
                    else:
                        value |= 1 << bit
                    self._set(c, 0, value, d, a)
                continue
            if (op & 0xFFC0) in (0x0800, 0x0840, 0x0880, 0x08C0):
                opn = op & 0xFFC0
                bit = self._read(pc, 2) & 0xFFFF
                pc = (pc + 2) & _68_MAX
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 0, pc)
                bit &= 31 if c[0] in ("d", "a") else 7
                value = self._get(c, 0, d, a)
                test = (value >> bit) & 1
                f[1] = int(test == 0)
                if opn != 0x0800:
                    if opn == 0x0840:
                        value ^= 1 << bit
                    elif opn == 0x0880:
                        value &= ~(1 << bit)
                    else:
                        value |= 1 << bit
                    self._set(c, 0, value, d, a)
                continue
            if (op & 0xF0C0) == 0x50C0 and (op & 0xF0F8) != 0x50C8:
                cc = (op >> 8) & 0xF
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 0, pc)
                value = 0xFF if self._cond(cc, f[0], f[1], f[2], f[3]) else 0
                self._set(c, 0, value, d, a)
                continue
            if (op & 0xFFC0) == 0x4AC0:
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 0, pc)
                value = self._get(c, 0, d, a)
                f[0] = (value >> 7) & 1
                f[1] = int(value == 0)
                f[2] = f[3] = 0
                self._set(c, 0, value | 0x80, d, a)
                continue
            if op == 0x4E76:                          # TRAPV
                if f[2]:
                    set_sr(get_sr() | 0x2000)
                    a[7] = (a[7] - 4) & _68_MAX
                    self._write(a[7], 4, pc)
                    a[7] = (a[7] - 2) & _68_MAX
                    self._write(a[7], 2, get_sr())
                    pc = self._read(7 * 4, 4) & _68_MAX
                continue
            if op == 0x4E70:                          # RESET
                continue
            if op == 0x4E73:                          # RTE
                sr = self._read(a[7], 2)
                a[7] = (a[7] + 2) & _68_MAX
                set_sr(sr)
                pc = self._read(a[7], 4) & _68_MAX
                a[7] = (a[7] + 4) & _68_MAX
                continue
            if op == 0x4AFC:                          # ILLEGAL
                set_sr(get_sr() | 0x2000)
                a[7] = (a[7] - 4) & _68_MAX
                self._write(a[7], 4, pc)
                a[7] = (a[7] - 2) & _68_MAX
                self._write(a[7], 2, get_sr())
                pc = self._read(4 * 4, 4) & _68_MAX
                continue
            if op == 0x4E72:                          # STOP
                set_sr(imm(2))
                return d[0]
            if (op & 0xF1F0) in (0xC100, 0x8100) and not (op & 0x08):
                opn = op & 0xF1F0
                dx = (op >> 9) & 7
                dy = op & 7
                add = opn == 0xC100
                vx, vy = d[dx], d[dy]
                if add:
                    lo = (vx & 0xF) + (vy & 0xF) + xf
                    hi = (vx >> 4) + (vy >> 4)
                else:
                    lo = (vx & 0xF) - (vy & 0xF) - xf
                    hi = (vx >> 4) - (vy >> 4)
                    if lo < 0:
                        lo -= 6
                        hi -= 1
                    if hi < 0:
                        hi -= 6
                if add:
                    if lo > 9:
                        lo += 6
                        hi += 1
                    if hi > 9:
                        hi += 6
                    carry = int(hi > 15)
                else:
                    carry = int(lo < 0 or hi < 0)
                d[dx] = ((hi & 0xF) << 4) | (lo & 0xF)
                f[1] = int(d[dx] == 0)
                f[0] = (d[dx] >> 7) & 1
                f[2] = int(carry and (d[dx] & 0x80) == 0)
                f[3] = carry
                xf = carry
                continue
            if (op & 0xF1F0) in (0xC108, 0x8108):
                opn = op & 0xF1F0
                ax = (op >> 9) & 7
                ay = op & 7
                a[ay] = (a[ay] - 1) & _68_MAX
                a[ax] = (a[ax] - 1) & _68_MAX
                vx = self._read(a[ax], 1)
                vy = self._read(a[ay], 1)
                add = opn == 0xC108
                if add:
                    lo = (vx & 0xF) + (vy & 0xF) + xf
                    hi = (vx >> 4) + (vy >> 4)
                    if lo > 9:
                        lo += 6
                        hi += 1
                    if hi > 9:
                        hi += 6
                    carry = int(hi > 15)
                else:
                    lo = (vx & 0xF) - (vy & 0xF) - xf
                    hi = (vx >> 4) - (vy >> 4)
                    if lo < 0:
                        lo -= 6
                        hi -= 1
                    if hi < 0:
                        hi -= 6
                    carry = int(lo < 0 or hi < 0)
                result = ((hi & 0xF) << 4) | (lo & 0xF)
                self._write(a[ax], 1, result)
                f[1] = int(result == 0)
                f[0] = (result >> 7) & 1
                f[2] = int(carry and (result & 0x80) == 0)
                f[3] = carry
                xf = carry
                continue
            if (op & 0xFFC0) == 0x4800:               # NBCD
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 0, pc)
                v = self._get(c, 0, d, a)
                lo = (v & 0xF) - xf
                hi = (v >> 4)
                if lo < 0:
                    lo -= 6
                    hi -= 1
                if hi < 0:
                    hi -= 6
                result = ((hi & 0xF) << 4) | (lo & 0xF)
                self._set(c, 0, result, d, a)
                f[1] = int(result == 0)
                f[0] = (result >> 7) & 1
                f[3] = int(lo < 0 or hi < 0)
                xf = f[3]
                continue
            if (op & 0xF138) == 0xB108:               # CMPM
                size = (op >> 6) & 3
                if size == 3:
                    raise AsmError("bad 68000 CMPM size")
                ax = (op >> 9) & 7
                ay = op & 7
                n = {0: 1, 1: 2, 2: 4}[size]
                vx = self._read(a[ax], n)
                vy = self._read(a[ay], n)
                a[ax] = (a[ax] + n) & _68_MAX
                a[ay] = (a[ay] + n) & _68_MAX
                mask = (1 << self._bits(size)) - 1
                r = (vx - vy) & mask
                self._flags(f, r, size, int(vx < vy), 0)
                continue
            if (op & 0xFFF8) == 0xF620:               # MOVE16 (Ax)+,(Ay)+
                ax = op & 7
                ay = (imm(2) >> 12) & 7
                src_addr = a[ax]
                dst_addr = a[ay]
                for i in range(16):
                    self._write((dst_addr + i) & _68_MAX, 1,
                                self._read((src_addr + i) & _68_MAX, 1))
                a[ax] = (a[ax] + 16) & _68_MAX
                a[ay] = (a[ay] + 16) & _68_MAX
                continue
            if (op & 0xFFF8) in (0xF600, 0xF608, 0xF610, 0xF618):
                kind = op & 0xFFF8
                ax = op & 7
                addr = imm(4)
                if kind in (0xF600, 0xF610):
                    src_addr = a[ax]
                    for i in range(16):
                        self._write((addr + i) & _68_MAX, 1,
                                    self._read((src_addr + i) & _68_MAX, 1))
                    if kind == 0xF600:
                        a[ax] = (a[ax] + 16) & _68_MAX
                else:
                    dst_addr = a[ax]
                    for i in range(16):
                        self._write((dst_addr + i) & _68_MAX, 1,
                                    self._read((addr + i) & _68_MAX, 1))
                    if kind == 0xF608:
                        a[ax] = (a[ax] + 16) & _68_MAX
                continue
            if (op & 0xFB80) == 0x4880:               # MOVEM
                direction = bool(op & 0x0400)
                size = 2 if op & 0x40 else 1
                n = {1: 2, 2: 4}[size]
                mask = self._read(pc, 2)
                pc = (pc + 2) & _68_MAX
                ea_mode = (op >> 3) & 7
                ea_reg = op & 7
                total = bin(mask).count("1") * n
                if not direction:
                    if ea_mode == 4:
                        a[ea_reg] = (a[ea_reg] - total) & _68_MAX
                        addr = a[ea_reg]
                        for reg in range(16):
                            if mask & (1 << (15 - reg)):
                                val = d[reg] if reg < 8 else a[reg - 8]
                                self._write(addr, n, val)
                                addr = (addr + n) & _68_MAX
                    else:
                        c, pc = self._ea(d, a, ea_mode, ea_reg, size, pc)
                        addr = c[1]
                        for reg in range(16):
                            if mask & (1 << reg):
                                val = d[reg] if reg < 8 else a[reg - 8]
                                self._write(addr, n, val)
                                addr = (addr + n) & _68_MAX
                else:
                    if ea_mode == 3:
                        addr = a[ea_reg]
                        a[ea_reg] = (a[ea_reg] + total) & _68_MAX
                    else:
                        c, pc = self._ea(d, a, ea_mode, ea_reg, size, pc)
                        addr = c[1]
                    for bit in range(16):
                        if mask & (1 << bit):
                            val = self._read(addr, n)
                            addr = (addr + n) & _68_MAX
                            if bit < 8:
                                d[bit] = val
                            else:
                                a[bit - 8] = val
                continue
            if (op & 0xF130) in (0xD100, 0x9100):     # ADDX / SUBX
                size = (op >> 6) & 3
                if size == 3:
                    raise AsmError("bad 68000 ADDX/SUBX size")
                addx = (op & 0xF000) == 0xD000
                rx = (op >> 9) & 7
                ry = op & 7
                bits = {0: 8, 1: 16, 2: 32}[size]
                mask = (1 << bits) - 1
                sign = 1 << (bits - 1)
                if op & 0x0008:
                    dec = 2 if (ry == 7 and size == 0) else (1, 2, 4)[size]
                    a[ry] = (a[ry] - dec) & _68_MAX
                    addx_src = self._read(a[ry], (1, 2, 4)[size]) & mask
                    a[rx] = (a[rx] - dec) & _68_MAX
                    addx_dst = self._read(a[rx], (1, 2, 4)[size]) & mask
                    if addx:
                        total = addx_dst + addx_src + xf
                        carry = int(total > mask)
                        result = total & mask
                        over = int(((addx_dst ^ result) & (addx_src ^ result) & sign) != 0)
                    else:
                        total = addx_dst - addx_src - xf
                        carry = int(total < 0)
                        result = total & mask
                        over = int(((addx_dst ^ addx_src) & (addx_dst ^ result) & sign) != 0)
                    self._write(a[rx], (1, 2, 4)[size], result)
                else:
                    addx_src = d[ry] & mask
                    addx_dst = d[rx] & mask
                    if addx:
                        total = addx_dst + addx_src + xf
                        carry = int(total > mask)
                        result = total & mask
                        over = int(((addx_dst ^ result) & (addx_src ^ result) & sign) != 0)
                    else:
                        total = addx_dst - addx_src - xf
                        carry = int(total < 0)
                        result = total & mask
                        over = int(((addx_dst ^ addx_src) & (addx_dst ^ result) & sign) != 0)
                    d[rx] = (d[rx] & ~mask) | result
                f[0] = (result >> (bits - 1)) & 1
                f[1] = f[1] & int(result == 0)
                f[2] = over
                f[3] = carry
                xf = carry
                continue
            top = op >> 12
            if top in (1, 2, 3):
                size = {1: 0, 2: 2, 3: 1}[top]
                dn = (op >> 9) & 7
                dmode = (op >> 6) & 7
                smode = (op >> 3) & 7
                src, pc = self._ea(d, a, smode, op & 7, size, pc)
                dst, pc = self._ea(d, a, dmode, dn, size, pc)
                v = self._get(src, size, d, a)
                if size == 1 and v & 0x8000:
                    if dst[0] in ("d", "a"):
                        v = (v | 0xFFFF0000) & _68_MAX
                self._set(dst, size, v, d, a)
                self._flags(f, v, size, 0, 0)
                continue
            if (op & 0xF000) in (0x8000, 0x9000, 0xB000, 0xC000, 0xD000):
                size = (op >> 6) & 3
                if size == 3:
                    raise AsmError("bad 68000 size")
                ea = op & 0x3F
                direction = (op >> 8) & 1
                dn = (op >> 9) & 7
                if direction:
                    src = ("d", dn)
                    dst, pc = self._ea(d, a, (ea >> 3) & 7, ea & 7, size, pc)
                else:
                    src, pc = self._ea(d, a, (ea >> 3) & 7, ea & 7, size, pc)
                    dst = ("d", dn)
                av = self._get(src, size, d, a)
                bv = self._get(dst, size, d, a)
                bits = self._bits(size)
                mask = (1 << bits) - 1
                sign = 1 << (bits - 1)
                opn = op & 0xF000
                if opn == 0xB000 and direction:
                    r = (bv ^ av) & mask
                    self._set(dst, size, r, d, a)
                    self._flags(f, r, size, 0, 0)
                    continue
                if opn == 0xB000:
                    r = (bv - av) & mask
                    carry = int(bv < av)
                    over = int(((bv ^ av) & (bv ^ r) & sign) != 0)
                    self._flags(f, r, size, carry, over)
                    continue
                if opn in (0x8000, 0xC000):
                    r = (bv & av) if opn == 0xC000 else (bv | av)
                    self._set(dst, size, r, d, a)
                    self._flags(f, r, size, 0, 0)
                    continue
                if opn == 0xD000:
                    r = (bv + av) & mask
                    carry = int(bv + av > mask)
                    over = int((~(bv ^ av) & (bv ^ r) & sign) != 0)
                else:
                    r = (bv - av) & mask
                    carry = int(bv < av)
                    over = int(((bv ^ av) & (bv ^ r) & sign) != 0)
                self._set(dst, size, r, d, a)
                self._flags(f, r, size, carry, over)
                continue
            if (op & 0xFF00) in (0x4200, 0x5200, 0x5300, 0x4A00):
                baseop = op & 0xFF00
                size = (op >> 6) & 3
                if size == 3:
                    raise AsmError("bad 68000 size")
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, size, pc)
                bits = self._bits(size)
                mask = (1 << bits) - 1
                if baseop == 0x4200:
                    self._set(c, size, 0, d, a)
                    f[0] = f[1] = f[2] = f[3] = 0
                elif baseop == 0x4A00:
                    v = self._get(c, size, d, a)
                    f[0] = (v >> (bits - 1)) & 1
                    f[1] = int((v & mask) == 0)
                    f[2] = f[3] = 0
                else:
                    v = self._get(c, size, d, a)
                    r = (v + (1 if baseop == 0x5200 else -1)) & mask
                    self._set(c, size, r, d, a)
                    self._flags(f, r, size,
                                int(baseop == 0x5300 and v == 0), 0)
                continue
            if (op & 0xF1C0) == 0x41C0:
                an = (op >> 9) & 7
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, 2, pc)
                if c[0] != "m":
                    raise AsmError("68000 LEA needs a memory address")
                a[an] = c[1] & _68_MAX
                continue
            if (op & 0xF000) == 0x6000:
                cc = (op >> 8) & 0xF
                disp = op & 0xFF
                if disp == 0:
                    disp = self._signed16(imm(2))
                elif disp == 0xFF:
                    disp = imm(4)
                    if disp & 0x80000000:
                        disp -= 0x100000000
                elif disp & 0x80:
                    disp -= 256
                if cc == 1:
                    a[7] = (a[7] - 4) & _68_MAX
                    self._write(a[7], 4, pc)
                    pc = (pc + disp) & _68_MAX
                    continue
                if self._cond(cc, f[0], f[1], f[2], f[3]):
                    pc = (pc + disp) & _68_MAX
                continue
            if (op & 0xF0F8) == 0x50C8:
                cc = (op >> 8) & 0xF
                dn = op & 7
                disp = self._signed16(imm(2))
                if not self._cond(cc, f[0], f[1], f[2], f[3]):
                    d[dn] = (d[dn] - 1) & 0xFFFF
                    if d[dn] != 0xFFFF:
                        pc = (pc + disp) & _68_MAX
                continue
            if (op & 0xF000) == 0x5000:
                size = (op >> 6) & 3
                if size == 3:
                    raise AsmError("bad 68000 size")
                data = (op >> 9) & 7
                if data == 0:
                    data = 8
                direction = (op >> 8) & 1
                c, pc = self._ea(d, a, (op >> 3) & 7, op & 7, size, pc)
                v = self._get(c, size, d, a)
                bits = self._bits(size)
                mask = (1 << bits) - 1
                sign = 1 << (bits - 1)
                if direction:
                    r = (v - data) & mask
                    carry = int(v < data)
                    over = int(((v ^ data) & (v ^ r) & sign) != 0)
                else:
                    r = (v + data) & mask
                    carry = int(v + data > mask)
                    over = int((~(v ^ data) & (v ^ r) & sign) != 0)
                self._set(c, size, r, d, a)
                self._flags(f, r, size, carry, over)
                continue
            raise AsmError("unsupported 68000 opcode %04X" % op)
        raise AsmError("68000 emulator step limit")
