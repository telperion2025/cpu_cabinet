# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Opcode and execution tests for the shortlist CPU families."""
import pytest

from cpu_cabinet.asm import assemble, run


def code(cpu, lines, origin=0x8000):
    return assemble(cpu, lines, origin)[0].hex()


def execute(cpu, lines, origin=0x8000):
    mem = bytearray(65536)
    body = assemble(cpu, lines, origin)[0]
    mem[origin:origin + len(body)] = body
    return mem, run(cpu, mem, origin)


CASES = [
    # Z8000 (Z8002-style)
    ("Z8000", ["LD R0,#5"], "21000005"),
    ("Z8000", ["LD R0,R1"], "a110"),
    ("Z8000", ["ADD R0,R1"], "8110"),
    ("Z8000", ["SUB R0,R1"], "8310"),
    ("Z8000", ["CP R0,R1"], "8b10"),
    ("Z8000", ["INC R0"], "a900"),
    ("Z8000", ["CLR R0"], "8d08"),
    ("Z8000", ["LD R0,@R1"], "2110"),
    ("Z8000", ["LD R0,0x1234"], "61001234"),
    ("Z8000", ["LD R0,4(R1)"], "61100004"),
    ("Z8000", ["JR target", "target: SC #0"], "e8007f00"),
    ("Z8000", ["CALL target", "target: RET"], "5f0080049e08"),
    ("Z8000", ["RET"], "9e08"),
    ("Z8000", ["SC #0"], "7f00"),

    # 65C02
    ("65C02", ["LDA #$12"], "a912"),
    ("65C02", ["BRA next", "next: NOP"], "8000ea"),
    ("65C02", ["STZ $1000"], "9c0010"),
    ("65C02", ["PHX"], "da"),
    ("65C02", ["PLX"], "fa"),
    ("65C02", ["INC A"], "1a"),
    ("65C02", ["DEC A"], "3a"),
    ("65C02", ["TSB $1000"], "0c0010"),
    ("65C02", ["BIT #$80"], "8980"),
    ("65C02", ["JMP ($1234,X)"], "7c3412"),

    # 8080
    ("8080", ["MVI A,1"], "3e01"),
    ("8080", ["MOV B,A"], "47"),
    ("8080", ["LXI H,$1234"], "213412"),
    ("8080", ["LDA $1000"], "3a0010"),
    ("8080", ["ADD B"], "80"),
    ("8080", ["JMP $1234"], "c33412"),
    ("8080", ["CALL $1234"], "cd3412"),
    ("8080", ["RET"], "c9"),
    ("8080", ["PUSH BC"], "c5"),
    ("8080", ["HLT"], "76"),

    # RISC-V RV32I
    ("RISCV", ["LI A0,1"], "13051000"),
    ("RISCV", ["ADD A0,A0,A1"], "3305b500"),
    ("RISCV", ["SW A0,0(SP)"], "2320a100"),
    ("RISCV", ["LW A0,0(SP)"], "03250100"),
    ("RISCV", ["BEQ A0,A1,next", "next: ECALL"], "6302b50073000000"),
    ("RISCV", ["JAL RA,next", "next: ECALL"], "ef00400073000000"),
    ("RISCV", ["ECALL"], "73000000"),
    ("RISCV", ["RET"], "67800000"),

    # MIPS32
    ("MIPS", ["LI $V0,1"], "01000224"),
    ("MIPS", ["ADDU $V0,$A0,$A1"], "21108500"),
    ("MIPS", ["LW $V0,0($SP)"], "0000a28f"),
    ("MIPS", ["SW $V0,0($SP)"], "0000a2af"),
    ("MIPS", ["BEQ $A0,$A1,next", "next: SYSCALL"], "000085100c000000"),
    ("MIPS", ["J next", "next: SYSCALL"], "012000080c000000"),
    ("MIPS", ["SYSCALL"], "0c000000"),
    ("MIPS", ["RET"], "0800e003"),

    # Thumb-1
    ("THUMB", ["MOVS R0,#1"], "0120"),
    ("THUMB", ["MOV R8,R1"], "8846"),
    ("THUMB", ["ADDS R0,R1,#2"], "881c"),
    ("THUMB", ["SUBS R0,R1"], "401a"),
    ("THUMB", ["CMP R0,#1"], "0128"),
    ("THUMB", ["LDR R0,[R1,#4]"], "4868"),
    ("THUMB", ["STR R0,[R1,#4]"], "4860"),
    ("THUMB", ["B target", "NOP", "target: NOP"], "00e000bf00bf"),
    ("THUMB", ["BEQ target", "NOP", "target: NOP"], "00d000bf00bf"),
    ("THUMB", ["BX LR"], "7047"),
    ("THUMB", ["PUSH {R0,R1}"], "03b4"),
    ("THUMB", ["POP {R0,R1}"], "03bc"),
    ("THUMB", ["NOP"], "00bf"),

    # AVR8
    ("AVR", ["LDI R24,1"], "81e0"),
    ("AVR", ["MOV R0,R1"], "012c"),
    ("AVR", ["ADD R24,R25"], "890f"),
    ("AVR", ["RJMP target", "NOP", "target: NOP"], "01c000000000"),
    ("AVR", ["RET"], "0895"),
    ("AVR", ["PUSH R24"], "8f93"),
    ("AVR", ["POP R24"], "8f91"),
    ("AVR", ["LDS R24,0x100"], "80910001"),
    ("AVR", ["STS 0x100,R24"], "80930001"),

    # 8086 / 8088
    ("8086", ["MOV AX,#1"], "b80100"),
    ("8086", ["MOV AL,#1"], "b001"),
    ("8086", ["MOV BX,AX"], "89c3"),
    ("8086", ["ADD AX,#1"], "81c00100"),
    ("8086", ["INC AX"], "40"),
    ("8086", ["PUSH AX"], "50"),
    ("8086", ["POP BX"], "5b"),
    ("8086", ["MOV [0x1000],AX"], "a30010"),
    ("8086", ["MOV AX,[0x1000]"], "a10010"),
    ("8086", ["CALL $1000"], "e8fd8f"),
    ("8086", ["JNE target", "NOP", "target: NOP"], "75019090"),
    ("8086", ["RET"], "c3"),
    ("8086", ["HLT"], "f4"),

    # 8051
    ("8051", ["MOV A,#1"], "7401"),
    ("8051", ["MOV A,R0"], "e8"),
    ("8051", ["MOV R0,#1"], "7801"),
    ("8051", ["MOV DPTR,#0x1234"], "901234"),
    ("8051", ["ADD A,#1"], "2401"),
    ("8051", ["INC A"], "04"),
    ("8051", ["SJMP target", "NOP", "target: NOP"], "80010000"),
    ("8051", ["LJMP 0x1234"], "021234"),
    ("8051", ["LCALL 0x1234"], "121234"),
    ("8051", ["RET"], "22"),
    ("8051", ["MOVX A,@DPTR"], "e0"),
    ("8051", ["MOVX @DPTR,A"], "f0"),
    ("8051", ["CJNE A,#1,target", "target: NOP"], "b4010000"),
    ("8051", ["DJNZ R0,target", "target: NOP"], "d80000"),

    # PDP-11
    ("PDP11", ["MOV #1,R0"], "c0150100"),
    ("PDP11", ["ADD R0,R1"], "0160"),
    ("PDP11", ["SUB R0,R1"], "01e0"),
    ("PDP11", ["CMP R0,R1"], "0120"),
    ("PDP11", ["CLR R0"], "000a"),
    ("PDP11", ["INC R0"], "800a"),
    ("PDP11", ["BR target", "NOP", "target: HALT"], "0101a0000000"),
    ("PDP11", ["JMP R0"], "4000"),
    ("PDP11", ["HALT"], "0000"),
    ("PDP11", ["NOP"], "a000"),

    # SuperH SH-2
    ("SH2", ["MOV #1,R0"], "01e0"),
    ("SH2", ["MOV R1,R0"], "1360"),
    ("SH2", ["ADD R1,R0"], "1c30"),
    ("SH2", ["SUB R1,R0"], "1830"),
    ("SH2", ["CMP/EQ R1,R0"], "1030"),
    ("SH2", ["MOV.L @R1,R0"], "1260"),
    ("SH2", ["MOV.L R1,@R0"], "1220"),
    ("SH2", ["BRA target", "NOP", "target: NOP"], "00a009000900"),
    ("SH2", ["BT target", "NOP", "target: NOP"], "008909000900"),
    ("SH2", ["JMP @R1"], "2b41"),
    ("SH2", ["JSR @R1"], "0b41"),
    ("SH2", ["RTS"], "0b00"),
    ("SH2", ["SHLL R0"], "0040"),
    ("SH2", ["SHLR R0"], "0140"),
    ("SH2", ["SHAR R0"], "2140"),
    ("SH2", ["TST R1,R0"], "1820"),
    ("SH2", ["NOP"], "0900"),

    # SPARC V8
    ("SPARC", ["MOV 1,R8"], "90102001"),
    ("SPARC", ["ADD R1,R2,R3"], "86004002"),
    ("SPARC", ["SUB R1,R2,R3"], "86204002"),
    ("SPARC", ["LD [R1+4],R2"], "c4004004"),
    ("SPARC", ["ST R2,[R1+4]"], "c4204004"),
    ("SPARC", ["SETHI 0x12345,R1"], "03012345"),
    ("SPARC", ["CALL target", "NOP", "target: NOP"],
     "400000020100000001000000"),
    ("SPARC", ["BEQ target", "NOP", "target: NOP"],
     "020000020100000001000000"),
    ("SPARC", ["CMP R1,R2"], "80a04002"),
    ("SPARC", ["RET"], "81c3e008"),
    ("SPARC", ["NOP"], "01000000"),
]


@pytest.mark.parametrize("cpu,lines,expected", CASES)
def test_shortlist_opcode_bytes(cpu, lines, expected):
    assert code(cpu, lines) == expected


def test_z80_compatible_variants():
    for cpu in ("Z800", "Z180", "Z280", "eZ80", "HD64180"):
        _, result = execute(cpu, ["LD A,5", "ADD A,3", "RET"])
        assert result == 8


def test_shortlist_execution():
    _, result = execute("Z8000", [
        "LD R0,#5", "LD R1,#3", "ADD R0,R1", "SC #0"])
    assert result == 8

    _, result = execute("Z8000", [
        "LD R0,#5", "LD R1,#3", "ADD R0,R1", "CALL sub",
        "SC #0", "sub: LD R0,#9", "RET"])
    assert result == 9

    _, result = execute("Z8000", [
        "LD R0,#5", "CP R0,#5", "JR EQ,eq",
        "LD R0,#0", "SC #0", "eq: LD R0,#1", "SC #0"])
    assert result == 1

    mem, result = execute("65C02", [
        "LDA #5", "STA $1000", "LDA #0", "STZ $1001",
        "BRA next", "LDA #0", "next: PHX", "PLX", "INC A", "RTS"])
    assert result == 1
    assert mem[0x1000] == 5 and mem[0x1001] == 0

    mem, result = execute("8080", [
        "MVI A,5", "MVI B,3", "ADD B", "STA $1000", "HLT"])
    assert result == 8 and mem[0x1000] == 8

    _, result = execute("RISCV", [
        "LI A0,5", "LI A1,3", "ADD A0,A0,A1", "ECALL"])
    assert result == 8

    _, result = execute("MIPS", [
        "LI $V0,5", "LI $A0,3", "ADDU $V0,$V0,$A0", "SYSCALL"])
    assert result == 8

    _, result = execute("THUMB", [
        "MOVS R0,#5", "MOVS R1,#3", "ADDS R0,R1", "BX LR"])
    assert result == 8

    _, result = execute("AVR", [
        "LDI R24,5", "LDI R25,3", "ADD R24,R25", "RET"])
    assert result == 8

    _, result = execute("8086", [
        "MOV AX,#5", "MOV BX,#3", "ADD AX,BX", "RET"])
    assert result == 8

    _, result = execute("8051", ["MOV A,#5", "ADD A,#3", "RET"])
    assert result == 8

    _, result = execute("PDP11", [
        "MOV #5,R0", "MOV #3,R1", "ADD R0,R1", "MOV R1,R0", "HALT"])
    assert result == 8

    _, result = execute("SH2", [
        "MOV #5,R0", "MOV #3,R1", "ADD R1,R0", "RTS"])
    assert result == 8

    _, result = execute("SPARC", [
        "MOV 5,R8", "MOV 3,R9", "ADD R8,R9,R8", "RET"])
    assert result == 8
