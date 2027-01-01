# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Z8000 coverage added from the Commodore_900/MAME-derived core."""

from cpu_cabinet.asm import assemble, disassemble, run


def execute(lines):
    code, _, _ = assemble("Z8000", lines, 0x8000)
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(code)] = code
    return mem, run("Z8000", mem, 0x8000)


def test_z8000_new_encodings():
    for line, expected in [
            ("ADD.B R0,R1", "8010"),
            ("ADD.L R2,R4", "9642"),
            ("LD.B R0,#5", "20000005"),
            ("LD.L R2,#$12345678", "140212345678"),
            ("MULT R6,R3", "9936"),
            ("MULT R6,#1000", "190603e8"),
            ("MULTL R6,R2", "9826"),
            ("DIV R6,R3", "9b36"),
            ("PUSH R3", "93f3"),
            ("PUSH #$1234", "0df91234"),
            ("POP R3", "97f3"),
            ("BIT R2,#12", "a72c"),
            ("BIT R2,R3", "27030200"),
            ("SET R2,#5", "a525"),
            ("RES R2,#5", "a325"),
            ("SLL R2,#1", "b3210001"),
            ("SRL R2,#1", "b321ffff"),
            ("SLA R2,#2", "b3290002"),
            ("RL R2,#1", "b320"),
            ("RRC R2,#1", "b32c"),
            ("EX R2,R3", "ad32"),
            ("EXB R2,R3", "ac32"),
            ("TCC EQ,R2", "af26"),
            ("LDK R2,#5", "bd25"),
            ("INC R2,#3", "a922"),
            ("DJNZ R2,$8000", "f281"),
            ("DBJNZ R2,$8000", "f201"),
            ("NOP", "8d07"),
            ("HALT", "7a00"),
            ("IRET", "7b00"),
            ("CALL target\ntarget: RET", "5f0080049e08"),
    ]:
        lines = line.split("\n")
        assert assemble("Z8000", lines, 0x8000)[0].hex() == expected


def test_z8000_mult_div_and_stack():
    _, result = execute([
        "LD R7,#100", "LD R3,#1000", "MULT R6,R3", "LD R0,R7", "SC #0"])
    assert result == 0x86A0

    _, result = execute([
        "LD R7,#100", "LD R3,#7", "DIV R6,R3", "LD R0,R7", "SC #0"])
    assert result == 14
    _, result = execute([
        "LD R7,#101", "LD R3,#7", "DIV R6,R3", "LD R0,R6", "SC #0"])
    assert result == 3                       # remainder

    _, result = execute([
        "LD R5,#$ABCD", "PUSH R5", "LD R5,#0", "POP R5",
        "LD R0,R5", "SC #0"])
    assert result == 0xABCD

    _, result = execute([
        "LD.L R6,#$12345678", "PUSHL R6", "LD.L R6,#0", "POPL R6",
        "LD.L R0,R6", "LD R0,R1", "SC #0"])
    assert result == 0x5678


def test_z8000_bits_shifts_and_exchange():
    _, result = execute([
        "LD R2,#$1000", "BIT R2,#12", "LD R0,#0", "JR EQ,no",
        "LD R0,#1", "no: SC #0"])
    assert result == 1

    _, result = execute([
        "LD R2,#0", "SET R2,#5", "RES R2,#5", "LD R0,R2", "SC #0"])
    assert result == 0

    _, result = execute([
        "LD R2,#1", "SLL R2,#3", "LD R0,R2", "SC #0"])
    assert result == 8
    _, result = execute([
        "LD R2,#$8000", "SRL R2,#1", "LD R0,R2", "SC #0"])
    assert result == 0x4000
    _, result = execute([
        "LD R2,#$8000", "SRA R2,#1", "LD R0,R2", "SC #0"])
    assert result == 0xC000
    _, result = execute([
        "LD R2,#$8001", "RL R2,#1", "LD R0,R2", "SC #0"])
    assert result == 3

    _, result = execute([
        "LD R2,#1", "LD R3,#2", "EX R2,R3", "LD R0,R2", "SC #0"])
    assert result == 2


def test_z8000_count_test_and_loop_forms():
    _, result = execute([
        "LD R2,#1", "INC R2,#3", "LD R0,R2", "SC #0"])
    assert result == 4

    _, result = execute([
        "LD R2,#0", "CP R2,#0", "TCC EQ,R2", "LD R0,R2", "SC #0"])
    assert result == 1

    _, result = execute([
        "LD R2,#3", "LD R3,#0", "loop: INC R3",
        "DJNZ R2,loop", "LD R0,R3", "SC #0"])
    assert result == 3


def test_z8000_new_forms_roundtrip():
    lines = [
        "LD.B R0,#5", "LD.L R2,#$12345678", "ADD.B R0,R1",
        "ADD.L R2,R4", "MULT R6,#1000", "MULTL R6,#$12345678",
        "PUSH #$1234", "POP R3", "PUSHL R6", "POPL R6",
        "BIT R2,#12", "BIT R2,R3", "SET R2,#5", "RES R2,#5",
        "SLL R2,#1", "SRL R2,#1", "SLA R2,#2", "SRA R2,#1",
        "SLLL R2,#1", "SRAL R2,#1", "SLLB R2,#1", "SRAB R2,#1",
        "RL R2,#1", "RRC R2,#1", "RLDB R1,R2", "RRDB R1,R2",
        "EX R2,R3", "EXB R2,R3", "TCC EQ,R2", "TCCB NE,R2",
        "LDK R2,#5", "INC R2,#3", "DEC R2,#3", "NOP", "HALT",
        "DI", "EI", "IRET", "LD @R1,R0", "LD 0x1000,R0",
        "LD.B R1,@R2", "DJNZ R2,$8000", "DBJNZ R2,$8000",
    ]
    code, _, _ = assemble("Z8000", lines, 0x8000)
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("Z8000", mem, addr, 1)[0]
        rows.append(row[2])
        addr += len(row[1])
    assert assemble("Z8000", rows, 0x8000)[0] == code


def test_z8000_vendored_core_block_move():
    # The assembler does not expose the block family yet; feed the MAME
    # encodings directly to prove the vendored core executes them.
    lines = [
        "LD R4,#$1111", "LD 0x100,R4",
        "LD R4,#$2222", "LD 0x102,R4",
        "LD R4,#$3333", "LD 0x104,R4",
        "LD R10,#$100", "LD R12,#$200", "LD R3,#3",
        "DW $BBA1,$03C0",              # LDIR @R12,@R10,R3
        "LD R0,0x204", "SC #0",
    ]
    mem, result = execute(lines)
    assert result == 0x3333
    assert mem[0x200:0x206] == b"\x11\x11\x22\x22\x33\x33"
