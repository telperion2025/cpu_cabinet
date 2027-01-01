# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""8051 SFR, flag, timer, interrupt and full-form coverage."""

from cpu_cabinet.asm import assemble, disassemble, run


def execute(lines, origin=0x8000):
    code, _, _ = assemble("8051", lines, origin)
    mem = bytearray(65536)
    mem[origin:origin + len(code)] = code
    return mem, run("8051", mem, origin)


def test_8051_sfr_and_register_banks():
    _, result = execute(["MOV SP,#0x50", "MOV A,SP", "RET"])
    assert result == 0x50

    _, result = execute(["MOV P1,#0xAA", "MOV A,P1", "RET"])
    assert result == 0xAA

    _, result = execute([
        "MOV PSW,#8", "MOV R0,#0x42", "MOV PSW,#0",
        "MOV R0,#0", "MOV PSW,#8", "MOV A,R0", "RET"])
    assert result == 0x42

    _, result = execute([
        "MOV PSW,#0x80", "PUSH PSW", "MOV PSW,#0",
        "POP PSW", "MOV A,PSW", "RET"])
    assert result == 0x80


def test_8051_psw_flags():
    _, result = execute([
        "MOV A,#0x7F", "ADD A,#1", "MOV A,PSW", "RET"])
    assert result & 0x40                     # AC
    assert result & 0x04                     # OV
    assert not result & 0x80                 # no carry

    _, result = execute([
        "MOV A,#0xFF", "ADD A,#1", "MOV A,PSW", "RET"])
    assert result & 0x80                     # carry
    assert result & 0x40                     # AC

    _, result = execute([
        "MOV A,#0", "SUBB A,#1", "MOV A,PSW", "RET"])
    assert result & 0x80                     # borrow
    assert result & 0x40

    _, result = execute([
        "MOV A,#6", "MOV B,#7", "MUL AB", "MOV A,PSW", "RET"])
    assert not result & 0x80                 # MUL clears carry
    assert not result & 0x04                 # high byte != 0? OV is set


def test_8051_sfr_bits_and_direct_logic():
    _, result = execute([
        "SETB P1.0", "MOV C,P1.0", "MOV A,#0", "RLC A", "RET"])
    assert result == 1

    _, result = execute([
        "SETB 0x20", "MOV C,0x20", "JBC 0x20,skip",
        "MOV A,#9", "RET", "skip: MOV A,#7", "RET"])
    assert result == 7

    _, result = execute([
        "MOV 0x20,#0x0F", "MOV A,#0x55", "ANL 0x20,A",
        "MOV A,0x20", "RET"])
    assert result == 0x05

    _, result = execute([
        "MOV A,#0x55", "XRL 0x20,#0xFF",
        "MOV A,0x20", "RET"])
    assert result == 0xFF

    _, result = execute([
        "MOV 0x20,#5", "INC 0x20", "DEC 0x20", "DEC 0x20",
        "MOV A,0x20", "RET"])
    assert result == 4


def test_8051_jmp_and_b_direct_forms():
    _, result = execute([
        "MOV A,#0", "MOV DPTR,#target", "JMP @A+DPTR",
        "MOV A,#9", "RET", "target: MOV A,#7", "RET"])
    assert result == 7

    _, result = execute([
        "MOV 0x20,#0x5A", "MOV B,0x20", "MOV A,B", "RET"])
    assert result == 0x5A


def test_8051_timer_and_interrupt():
    _, result = execute([
        "MOV TMOD,#1", "MOV TH0,#0", "MOV TL0,#0",
        "SETB TR0", "NOP", "NOP", "NOP", "NOP",
        "MOV A,TL0", "RET"])
    assert result == 5

    main, _, _ = assemble("8051", [
        "MOV TMOD,#1", "MOV TH0,#0xFF", "MOV TL0,#0xFE",
        "MOV IE,#0x82", "SETB TR0", "loop: MOV A,0x20",
        "JZ loop", "MOV A,#1", "RET"], 0x8000)
    handler, _, _ = assemble("8051", ["MOV 0x20,#1", "RETI"], 0x000B)
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(main)] = main
    mem[0x000B:0x000B + len(handler)] = handler
    assert run("8051", mem, 0x8000) == 1


def test_8051_new_forms_roundtrip():
    lines = [
        "MOV PSW,#8", "MOV A,PSW", "MOV P1,#0xAA", "MOV A,P1",
        "JMP @A+DPTR", "ANL 0x20,A", "ANL 0x20,#0x0F",
        "ORL 0x21,A", "XRL 0x22,#0x55", "INC 0x20", "DEC 0x20",
        "SETB TR0", "CLR TF0", "MOV C,PSW.7", "MOV PSW.7,C",
        "PUSH PSW", "POP PSW", "MOV B,0x20", "MOV 0x20,B",
        "MOV TMOD,#1", "MOV TH0,#0", "MOV TL0,#0",
        "MOV IE,#0x82", "MOV SCON,#0x50", "MOV SBUF,#0x41",
    ]
    code, _, _ = assemble("8051", lines, 0x8000)
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("8051", mem, addr, 1)[0]
        rows.append(row[2])
        addr += len(row[1])
    assert assemble("8051", rows, 0x8000)[0] == code
