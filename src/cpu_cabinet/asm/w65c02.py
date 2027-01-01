# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""65C02 additions on top of the 6502 backend."""
from __future__ import annotations

from .common import AsmError, _int_value, _word
from .mos6502 import _6502_DECODE, Asm6502, Emu6502

_65C02_IND = {
    "ORA": 0x12, "AND": 0x32, "EOR": 0x52, "ADC": 0x72,
    "STA": 0x92, "LDA": 0xB2, "CMP": 0xD2, "SBC": 0xF2,
}

_65C02_DECODE = dict(_6502_DECODE)
_65C02_DECODE.update({
    0x7C: ("JMP", "ind16x"), 0x80: ("BRA", "rel"),
    0x1A: ("INC", "acc"), 0x3A: ("DEC", "acc"),
    0x04: ("TSB", "zp"), 0x0C: ("TSB", "abs"),
    0x14: ("TRB", "zp"), 0x1C: ("TRB", "abs"),
    0x64: ("STZ", "zp"), 0x74: ("STZ", "zpx"),
    0x9C: ("STZ", "abs"), 0x9E: ("STZ", "absx"),
    0xDA: ("PHX", "imp"), 0xFA: ("PLX", "imp"),
    0x5A: ("PHY", "imp"), 0x7A: ("PLY", "imp"),
    0x89: ("BIT", "imm"), 0x34: ("BIT", "zpx"),
    0x3C: ("BIT", "absx"),
    0x12: ("ORA", "ind"), 0x32: ("AND", "ind"),
    0x52: ("EOR", "ind"), 0x72: ("ADC", "ind"),
    0x92: ("STA", "ind"), 0xB2: ("LDA", "ind"),
    0xD2: ("CMP", "ind"), 0xF2: ("SBC", "ind"),
    0xCB: ("WAI", "imp"), 0xDB: ("STP", "imp"),
})
# The zero-page bit operations overlap the NMOS unofficial RMW opcodes.
for _n in range(8):
    _65C02_DECODE[0x07 + (_n << 4)] = ("RMB%d" % _n, "zp")
    _65C02_DECODE[0x87 + (_n << 4)] = ("SMB%d" % _n, "zp")
    _65C02_DECODE[0x0F + (_n << 4)] = ("BBR%d" % _n, "zprel")
    _65C02_DECODE[0x8F + (_n << 4)] = ("BBS%d" % _n, "zprel")


def _zp(value: str) -> bool:
    try:
        v = _int_value(value, {})
    except AsmError:
        return False
    return 0 <= v <= 0xFF


def _indirect(op: str) -> bool:
    up = op.upper()
    return (op.startswith("(") and op.endswith(")") and
            not up.endswith(",X)") and not up.endswith("),Y"))


class Asm65C02(Asm6502):
    def _size(self, mnemonic: str, ops: list[str]) -> int:
        if mnemonic in ("WAI", "STP"):
            return 1
        if mnemonic.startswith(("RMB", "SMB")):
            return 2
        if mnemonic.startswith(("BBR", "BBS")):
            return 3
        if mnemonic in ("PHX", "PLX", "PHY", "PLY"):
            return 1
        if mnemonic == "BRA":
            return 2
        if mnemonic in ("STZ", "TSB", "TRB"):
            base = ops[0].rsplit(",", 1)[0] if ops[0].upper().endswith(",X") \
                else ops[0]
            return 2 if _zp(base) else 3
        if mnemonic == "BIT" and ops and ops[0].startswith("#"):
            return 2
        if mnemonic == "BIT" and ops and ops[0].upper().endswith(",X") and \
                _zp(ops[0].rsplit(",", 1)[0]):
            return 2
        if mnemonic in _65C02_IND and ops and _indirect(ops[0]):
            return 2
        if mnemonic in ("INC", "DEC") and ops and ops[0].upper() == "A":
            return 1
        if mnemonic == "JMP" and ops and ops[0].upper().endswith(",X)"):
            return 3
        return super()._size(mnemonic, ops)

    def _encode(self, mnemonic: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        def val(x: str) -> int:
            return _int_value(x, labels)

        if mnemonic in ("WAI", "STP"):
            return bytes([0xCB if mnemonic == "WAI" else 0xDB])
        if mnemonic.startswith(("RMB", "SMB")):
            bit = int(mnemonic[3:])
            base = 0x07 if mnemonic.startswith("RMB") else 0x87
            return bytes([base + (bit << 4), val(ops[0]) & 0xFF])
        if mnemonic.startswith(("BBR", "BBS")):
            bit = int(mnemonic[3:])
            base = 0x0F if mnemonic.startswith("BBR") else 0x8F
            off = val(ops[1]) - (pc + 3)
            if not -128 <= off <= 127:
                raise AsmError("branch out of range")
            return bytes([base + (bit << 4), val(ops[0]) & 0xFF,
                          off & 0xFF])
        if mnemonic in _65C02_IND and ops and _indirect(ops[0]):
            return bytes([_65C02_IND[mnemonic],
                          val(ops[0][1:-1]) & 0xFF])
        if mnemonic in ("PHX", "PLX", "PHY", "PLY"):
            return bytes([{"PHX": 0xDA, "PLX": 0xFA,
                           "PHY": 0x5A, "PLY": 0x7A}[mnemonic]])
        if mnemonic == "BRA":
            off = val(ops[0]) - (pc + 2)
            if not -128 <= off <= 127:
                raise AsmError("branch out of range")
            return bytes([0x80, off & 0xFF])
        if mnemonic == "STZ":
            indexed = ops[0].upper().endswith(",X")
            addr = ops[0].rsplit(",", 1)[0] if indexed else ops[0]
            if _zp(addr):
                return bytes([0x74 if indexed else 0x64, val(addr) & 0xFF])
            return bytes([0x9E if indexed else 0x9C]) + _word(val(addr))
        if mnemonic in ("TSB", "TRB"):
            addr = ops[0]
            if _zp(addr):
                return bytes([0x04 if mnemonic == "TSB" else 0x14,
                              val(addr) & 0xFF])
            return bytes([0x0C if mnemonic == "TSB" else 0x1C]) + \
                _word(val(addr))
        if mnemonic == "BIT":
            op = ops[0]
            if op.startswith("#"):
                return bytes([0x89, val(op) & 0xFF])
            if op.upper().endswith(",X"):
                addr = op.rsplit(",", 1)[0]
                if _zp(addr):
                    return bytes([0x34, val(addr) & 0xFF])
                return bytes([0x3C]) + _word(val(addr))
            return super()._encode(mnemonic, ops, pc, labels)
        if mnemonic == "INC" and ops[0].upper() == "A":
            return b"\x1A"
        if mnemonic == "DEC" and ops[0].upper() == "A":
            return b"\x3A"
        if mnemonic == "JMP" and ops[0].upper().endswith(",X)"):
            return b"\x7C" + _word(val(ops[0][1:-3]))
        return super()._encode(mnemonic, ops, pc, labels)


class Emu65C02(Emu6502):
    def __init__(self, mem: bytearray) -> None:
        super().__init__(mem)
        self.decode = _65C02_DECODE
        self.cmos = True
