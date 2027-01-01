# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""MC8086/8088 core conformance tests.

The core is adapted from the user's Olivetti M19 8088 implementation.
These cases exercise segmentation, flags, strings, multiply/divide,
shifts, interrupts and the LOOP quirk through raw machine code so the
emulator can be tested independently of the inline assembler subset.
"""

from cpu_cabinet.asm.x86_16 import Emu8086


def run_code(code, max_steps=5000, **regs):
    mem = bytearray(65536)
    mem[0x1000:0x1000 + len(code)] = bytes(code)
    emu = Emu8086(mem)
    result = emu.run(0, max_steps=max_steps,
                     initial={"CS": 0x0100, "IP": 0, **regs})
    return emu, result, mem


def test_flags_add_and_inc_preserve_carry():
    emu, _, _ = run_code([0x05, 0x01, 0x00, 0xF4], AX=0xFFFF)
    assert emu.cpu.r["AX"] == 0
    assert emu.cpu.getf(0) == 1
    assert emu.cpu.getf(6) == 1

    emu, _, _ = run_code([0xF9, 0xB0, 0x00, 0xFE, 0xC8, 0xF4])
    assert emu.cpu.r["AX"] & 0xFF == 0xFF
    assert emu.cpu.getf(0) == 1


def test_segment_override_and_bp_defaults_to_ss():
    mem = bytearray(65536)
    code = bytes([0x2E, 0x8A, 0x16, 0x34, 0x12, 0xF4])
    mem[0x3000:0x3000 + len(code)] = code
    mem[0x4234] = 0xCC
    emu = Emu8086(mem)
    emu.run(0, initial={"CS": 0x0300, "IP": 0, "DS": 0x0100,
                        "SS": 0x0200})
    assert emu.cpu.get8("DL") == 0xCC

    mem = bytearray(65536)
    code = bytes([0x8A, 0x56, 0x04, 0xF4])
    mem[0x1000:0x1000 + len(code)] = code
    mem[0x2014] = 0xBB
    mem[0x1014] = 0xAA
    emu = Emu8086(mem)
    emu.run(0, initial={"CS": 0x0100, "IP": 0, "DS": 0x0100,
                        "SS": 0x0200, "BP": 0x0010})
    assert emu.cpu.get8("DL") == 0xBB


def test_string_operations_and_rep():
    emu, _, mem = run_code([0xF3, 0xAA, 0xF4], ES=0x0200, DI=0x0500,
                           CX=0x0010, AX=0x2A2A)
    assert mem[0x2500:0x2510] == b"\x2A" * 16
    assert emu.cpu.r["DI"] == 0x0510
    assert emu.cpu.r["CX"] == 0

    mem = bytearray(65536)
    code = bytes([0xF3, 0xA4, 0xF4])
    mem[0x1000:0x1000 + len(code)] = code
    mem[0x2000:0x2008] = bytes(range(8))
    emu = Emu8086(mem)
    emu.run(0, initial={"CS": 0x0100, "IP": 0, "DS": 0x0000,
                        "ES": 0x0000, "SI": 0x2000, "DI": 0x3000,
                        "CX": 8})
    assert mem[0x3000:0x3008] == bytes(range(8))
    assert emu.cpu.r["DI"] == 0x3008

    mem = bytearray(65536)
    code = bytes([0xF3, 0xA6, 0xF4])
    mem[0x1000:0x1000 + len(code)] = code
    mem[0x3000:0x3008] = bytes([1, 2, 3, 4, 5, 0xAA, 7, 8])
    mem[0x4000:0x4008] = bytes([1, 2, 3, 4, 5, 0xBB, 7, 8])
    emu = Emu8086(mem)
    emu.run(0, initial={"CS": 0x0100, "IP": 0, "DS": 0x0000,
                        "ES": 0x0000, "SI": 0x3000, "DI": 0x4000,
                        "CX": 8})
    assert emu.cpu.r["CX"] == 2
    assert emu.cpu.getf(6) == 0


def test_mul_div_and_shifts():
    emu, _, _ = run_code([0xF6, 0xE1, 0xF4], AX=0x0010, CX=0x0010)
    assert emu.cpu.r["AX"] == 0x0100
    assert emu.cpu.getf(0) == 1

    emu, _, _ = run_code([0xF7, 0xF1, 0xF4], AX=0x2345, DX=0x0001,
                         CX=0x0100)
    assert emu.cpu.r["AX"] == 0x0123
    assert emu.cpu.r["DX"] == 0x0045

    emu, _, _ = run_code([0xF7, 0xF9, 0xF4], AX=0xFFF9, DX=0xFFFF, CX=2)
    assert emu.cpu.r["AX"] == 0xFFFD
    assert emu.cpu.r["DX"] == 0xFFFF

    emu, _, _ = run_code([0xD1, 0xE0, 0xF4], AX=0x8000)
    assert emu.cpu.r["AX"] == 0
    assert emu.cpu.getf(0) == 1


def test_loop_quirk_and_interrupt_iret():
    emu, _, _ = run_code([0xE2, 0xFE, 0xF4], max_steps=70000, CX=0)
    assert emu.cpu.r["CX"] == 0
    assert emu.cpu.steps >= 65537

    mem = bytearray(65536)
    code = bytes([0xCD, 0x21, 0xF4])
    mem[0x1000:0x1000 + len(code)] = code
    mem[0x84:0x88] = bytes([0x00, 0x02, 0x00, 0x00])
    mem[0x0200:0x0203] = bytes([0xB0, 0x7F, 0xCF])
    emu = Emu8086(mem)
    emu.run(0, initial={"CS": 0x0100, "IP": 0})
    assert emu.cpu.get8("AL") == 0x7F
    assert emu.cpu.sreg["CS"] == 0x0100
    assert emu.cpu.halted


def test_segment_register_moves_and_stack():
    emu, _, _ = run_code([0x8C, 0xD8, 0xF4], DS=0x1234)
    assert emu.cpu.r["AX"] == 0x1234

    emu, _, _ = run_code([0x50, 0x5B, 0xF4], AX=0xBEEF)
    assert emu.cpu.r["BX"] == 0xBEEF
