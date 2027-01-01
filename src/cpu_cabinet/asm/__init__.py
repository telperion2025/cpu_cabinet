# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Inline assembler and emulator backends for SOPHIE BASIC.

Each backend is a deliberately compact instruction subset, not a full ISA
emulator.  Unsupported mnemonics raise :class:`AsmError`.
"""
from __future__ import annotations

from typing import Any

from .common import MEM_SIZE, AsmError

__all__ = ["MEM_SIZE", "AsmError", "CPU_NAMES", "CPU_NOTES",
           "normalize_cpu", "assemble", "run", "disassemble"]
from .arm import (
    AsmARM1,
    AsmARM2,
    AsmARM3,
    AsmARM4,
    AsmARM5,
    AsmARM6,
    AsmARM7,
    AsmARM64,
    EmuARM1,
    EmuARM2,
    EmuARM3,
    EmuARM4,
    EmuARM5,
    EmuARM6,
    EmuARM7,
    EmuARM64,
)
from .avr import AsmAVR, EmuAVR
from .disasm import disassemble
from .i8080 import Asm8080, Emu8080
from .m68k import Asm68k, Emu68k, m68k_variant
from .m88k import AsmM88k, EmuM88k
from .m6800 import Asm6800, Emu6800
from .m6809 import Asm6809, Emu6809
from .m8051 import Asm8051, Emu8051
from .mips import AsmMIPS, EmuMIPS
from .mos6502 import Asm6502, Emu6502
from .pdp11 import AsmPDP11, EmuPDP11
from .ppc import AsmPPC, EmuPPC
from .riscv import AsmRISCV, EmuRISCV
from .sh2 import AsmSH2, EmuSH2
from .sparc import AsmSPARC, EmuSPARC
from .thumb import AsmThumb, EmuThumb
from .w65c02 import Asm65C02, Emu65C02
from .w65816 import Asm65816, Emu65816
from .x86_16 import Asm8086, Emu8086
from .z80 import AsmZ80, EmuZ80
from .z8000 import AsmZ8000, EmuZ8000

CPU_ALIASES = {
    "6502": "6502", "6502A": "6502",
    "65816": "65816", "65C816": "65816",
    "65C02": "65C02", "65SC02": "65C02", "65C02S": "65C02",
    "8080": "8080", "I8080": "8080", "M8080": "8080",
    "RISCV": "RISCV", "RISCV32": "RISCV", "RV32": "RISCV", "RV32I": "RISCV",
    "MIPS": "MIPS", "MIPS32": "MIPS", "MIPS1": "MIPS", "MIPS I": "MIPS",
    "THUMB": "THUMB", "THUMB1": "THUMB", "ARMTHUMB": "THUMB",
    "AVR": "AVR", "AVR8": "AVR", "ATMEGA": "AVR",
    "8086": "8086", "8088": "8086", "X86-16": "8086", "X86_16": "8086",
    "8051": "8051", "MCS51": "8051",
    "PDP11": "PDP11", "PDP-11": "PDP11",
    "SH2": "SH2", "SUPERH": "SH2",
    "SPARC": "SPARC", "SPARCV8": "SPARC", "SPARC-V8": "SPARC",
    "Z80": "Z80", "Z80A": "Z80",
    "Z800": "Z80", "Z180": "Z80", "Z280": "Z80",
    "Z8000": "Z8000", "Z8001": "Z8000", "Z8002": "Z8000",
    "EZ80": "Z80", "HD64180": "Z80", "Z80180": "Z80",
    "6800": "6800", "M6800": "6800", "68HC11": "6800",
    "6811": "6800", "68HC12": "6800",
    "6809": "6809", "M6809": "6809", "HD6309": "6809", "6309": "6809",
    "68000": "68000", "68008": "68000", "68010": "68000",
    "68020": "68000", "68030": "68000", "68040": "68000",
    "68060": "68000",
    "68020+68851": "68000", "68030+68851": "68000",
    "68040+68851": "68000", "68060+68851": "68000",
    "68020P": "68000", "68030P": "68000",
    "68040P": "68000", "68060P": "68000",
    "ARM": "ARMv7", "ARM32": "ARMv7",
    "ARM1": "ARMv1", "ARMV1": "ARMv1",
    "ARM2": "ARMv2", "ARMV2": "ARMv2",
    "ARM3": "ARMv3", "ARMV3": "ARMv3",
    "ARM4": "ARMv4", "ARMV4": "ARMv4",
    "ARM5": "ARMv5", "ARMV5": "ARMv5",
    "ARMV6": "ARMv6", "ARMV7": "ARMv7",
    "ARMV8": "ARMv8", "AARCH64": "ARMv8", "ARM64": "ARMv8",
    "88000": "88000", "M88K": "88000", "MC88000": "88000",
    "PPC": "PowerPC", "POWERPC": "PowerPC", "POWERPC32": "PowerPC",
}


CPU_NAMES = sorted(set(CPU_ALIASES.values()))

# One-line cabinet notes, shown by `CPU CABINET` / `CPU CENSUS`.  The assembler
# families are SOPHIE's Tube second processors: one soft machine per CPU
# family, hostable from BASIC, in the spirit of the BBC Micro's Tube
# paravane (which hosted 6502, Z80, 80186, 32016 and ARM second
# processors behind one host).  Keys must cover CPU_NAMES exactly; this
# is asserted by tests/test_asm_catalogue.py.
CPU_NOTES = {
    "6502": "the ancestor - the BBC Micro's own CPU",
    "65C02": "the 6502 in its CMOS maturity",
    "65816": "the 8-bit bloodline stretched to 16 bits",
    "6800": "Motorola's first-born micro",
    "6809": "the 6800's elegant descendant (Dragon, CoCo)",
    "68000": "the 16/32-bit workhorse (Macintosh, ST, Amiga)",
    "8051": "the microcontroller that hid in everything",
    "8080": "the CP/M ancestor",
    "8086": "the DOS board - a nod to the 80186 second processor",
    "88000": "Motorola's brief RISC elegance",
    "ARMv1": "the evaluation unit - where Acorn's dream first booted",
    "ARMv2": "the Archimedes' own heart",
    "ARMv3": "the RISC OS 3 generation",
    "ARMv4": "the StrongARM era",
    "ARMv5": "the ARM9/ARM10 embedded era",
    "ARMv6": "the Pi's first heart (BCM2835)",
    "ARMv7": "the Pi 2/3 generation",
    "ARMv8": "AArch64 - the modern Pi heart",
    "AVR": "the hobbyist's microcontroller",
    "MIPS": "the workstation-and-console RISC",
    "PDP11": "the machine C was born on",
    "PowerPC": "the Power Mac's heart",
    "RISCV": "the open RISC newcomer",
    "SH2": "the Sega Saturn's CPU",
    "SPARC": "Sun's scalable RISC",
    "THUMB": "ARM's compressed companion",
    "Z8000": "Zilog's 16-bit road not taken",
    "Z80": "the CP/M board - the homebrew favourite",
}


def normalize_cpu(name: str) -> str:
    key = name.strip().upper()
    if key not in CPU_ALIASES:
        raise AsmError("unknown CPU %r" % name)
    return CPU_ALIASES[key]


_ASSEMBLERS: dict[str, Any] = {
    "6502": Asm6502, "65C02": Asm65C02, "65816": Asm65816,
    "8080": Asm8080, "Z80": AsmZ80,
    "RISCV": AsmRISCV, "MIPS": AsmMIPS,
    "THUMB": AsmThumb, "AVR": AsmAVR, "8086": Asm8086,
    "8051": Asm8051, "PDP11": AsmPDP11, "SH2": AsmSH2,
    "SPARC": AsmSPARC, "Z8000": AsmZ8000,
    "6800": Asm6800, "6809": Asm6809,
    "68000": Asm68k,
    "ARMv1": AsmARM1, "ARMv2": AsmARM2, "ARMv3": AsmARM3,
    "ARMv4": AsmARM4, "ARMv5": AsmARM5,
    "ARMv6": AsmARM6, "ARMv7": AsmARM7, "ARMv8": AsmARM64,
    "88000": AsmM88k, "PowerPC": AsmPPC,
}
_EMULATORS: dict[str, Any] = {
    "6502": Emu6502, "65C02": Emu65C02, "65816": Emu65816,
    "8080": Emu8080, "Z80": EmuZ80,
    "RISCV": EmuRISCV, "MIPS": EmuMIPS,
    "THUMB": EmuThumb, "AVR": EmuAVR, "8086": Emu8086,
    "8051": Emu8051, "PDP11": EmuPDP11, "SH2": EmuSH2,
    "SPARC": EmuSPARC, "Z8000": EmuZ8000,
    "6800": Emu6800, "6809": Emu6809,
    "68000": Emu68k,
    "ARMv1": EmuARM1, "ARMv2": EmuARM2, "ARMv3": EmuARM3,
    "ARMv4": EmuARM4, "ARMv5": EmuARM5,
    "ARMv6": EmuARM6, "ARMv7": EmuARM7, "ARMv8": EmuARM64,
    "88000": EmuM88k, "PowerPC": EmuPPC,
}


def assemble(cpu: str, lines: list[str], origin: int) -> tuple[bytes, int, dict]:
    raw = cpu
    cpu = normalize_cpu(cpu)
    if cpu == "68000":
        model, copro = m68k_variant(raw)
        return _ASSEMBLERS[cpu](model, copro).assemble(lines, origin)
    return _ASSEMBLERS[cpu]().assemble(lines, origin)


def run(cpu: str, mem: bytearray, start: int) -> int:
    raw = cpu
    cpu = normalize_cpu(cpu)
    if cpu == "68000":
        model, copro = m68k_variant(raw)
        return _EMULATORS[cpu](mem, model, copro).run(start)
    return _EMULATORS[cpu](mem).run(start)
