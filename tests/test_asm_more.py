# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Broader assembler/emulator instruction coverage."""

from cpu_cabinet.asm import assemble, run


def execute(cpu, lines, origin=0x8000):
    mem = bytearray(65536)
    code, end, labels = assemble(cpu, lines, origin)
    mem[origin:origin + len(code)] = code
    return mem, run(cpu, mem, origin), end, labels


def test_6502_alu_flags_branches_and_transfers():
    mem, _, _, _ = execute("6502", [
        "LDA #10", "AND #6", "ORA #1", "EOR #3", "ADC #2", "STA $1000",
        "LDX #2", "LDY #3", "STX $1001", "STY $1002",
        "LDA #$80", "BMI neg", "LDA #0", "STA $1003",
        "neg: LDA #1", "BPL pos", "LDA #0", "STA $1004",
        "pos: CLC", "BCC c1", "LDA #0", "STA $1005",
        "c1: SEC", "BCS c2", "LDA #0", "STA $1006",
        "c2: JMP done", "LDA #0", "STA $1007",
        "done: NOP", "DEX", "DEY", "INX", "INY", "TXA", "TAY", "TYA",
        "PHA", "PLA", "RTS"])
    assert mem[0x1000] == 2
    assert mem[0x1001] == 2 and mem[0x1002] == 3
    assert mem[0x1003:0x1008] == b"\x00" * 5


def test_6502_absolute_and_indexed_modes():
    mem, _, _, _ = execute("6502", [
        "LDA #5", "STA $1000", "LDA $1000", "STA $1001",
        "LDX #1", "LDA data,X", "STA $1002",
        "LDY #1", "LDA data,Y", "STA $1003",
        "LDX #1", "LDA $1000,X", "STA $1004",
        "STX $1005", "STY $1006", "LDA #7", "STA $1000,X",
        "RTS", "data: .byte 1,2,3"])
    assert mem[0x1001:0x1007] == bytes([7, 2, 2, 5, 1, 1])


def test_6502_alu_absolute_and_incdec():
    mem, _, _, _ = execute("6502", [
        "LDA #1", "STA $1000", "LDA #2", "AND $1000", "ORA $1000",
        "EOR $1000", "ADC $1000", "CMP $1000", "INC $1000",
        "DEC $1000", "RTS"])
    assert mem[0x1000] == 1


def test_z80_assembler_forms():
    lines = [
        "LD A,1", "LD B,2", "LD C,3", "LD D,4", "LD E,5", "LD H,6",
        "LD L,7", "LD (HL),8", "LD A,(HL)", "LD BC,0x1234",
        "LD DE,0x1234", "LD HL,0x1234", "LD SP,0x1234",
        "LD A,(0x1000)", "LD (0x1000),A", "INC A", "DEC B",
        "INC (HL)", "DEC (HL)", "INC BC", "DEC DE",
        "JP 0x8000", "JP NZ,0x8000", "CALL 0x8000",
        "CALL Z,0x8000", "RET", "RET NZ", "JR 0x8000",
        "JR NZ,0x8000", "DJNZ 0x8000", "PUSH BC", "POP DE",
        "PUSH AF", "ADD A,B", "ADC A,1", "SUB 2", "SBC A,B",
        "AND 3", "OR B", "XOR 4", "CP 5", "NOP", "HALT", "DI", "EI"]
    code, _, _ = assemble("Z80", lines, 0x8000)
    assert code


def test_z80_emulator_ld_call():
    mem, _, _, _ = execute("Z80", [
        "LD A,1", "LD B,2", "LD C,3", "LD D,4", "LD E,5", "LD H,6",
        "LD L,7", "LD (HL),8", "LD A,(HL)", "LD ($1000),A", "RET"])
    assert mem[0x1000] == 8
    mem, _, _, _ = execute("Z80", [
        "CALL sub", "LD ($1000),A", "RET",
        "sub: LD A,42", "RET"])
    assert mem[0x1000] == 42


def test_arm32_assembler_forms():
    lines = [
        "MOV R0,#1", "MOV R1,R0", "ADD R2,R1,#2",
        "ADD R3,R1,R2", "SUB R4,R3,#1", "SUB R5,R4,R3",
        "CMP R5,#2", "LDR R6,[R7]", "LDR R6,[R7,#4]",
        "LDR R6,[R7,R8]", "STR R6,[R7]", "STR R6,[R7,#4]",
        "STR R6,[R7,R8]", "B 0x8000", "BL 0x8000", "BX LR",
        "RET", "NOP"]
    code, _, _ = assemble("ARMv7", lines, 0x8000)
    assert code


def test_arm32_branch_and_load_store():
    mem, _, _, _ = execute("ARMv7", [
        "MOV R4,#0x1000", "MOV R0,#1", "MOV R1,R0",
        "ADD R2,R1,#2", "SUB R3,R2,#1", "STR R3,[R4]", "BX LR"])
    assert mem[0x1000] == 2
    mem, _, _, _ = execute("ARMv7", [
        "MOV R4,#0x1000", "MOV R5,#0x1000", "ADD R5,R5,#4", "MOV R6,#9",
        "STR R6,[R4,#4]", "LDR R7,[R4,#4]", "STR R7,[R5]",
        "BX LR"])
    assert mem[0x1004] == 9
    _, result, _, _ = execute("ARMv7", [
        "B done", "MOV R0,#1", "done: MOV R0,#9", "BX LR"])
    assert result == 9


def test_arm64_assembler_and_emulator_forms():
    lines = [
        "MOV X0,#1", "MOV X1,#0x12345678", "MOV X2,X0",
        "ADD X3,X0,#2", "SUB X4,X3,#1", "CMP X4,#2",
        "LDR X5,[X6]", "LDR X5,[X6,#8]", "STR X5,[X6]",
        "STR X5,[X6,#8]", "B 0x8000", "BL 0x8000", "RET", "NOP"]
    code, _, _ = assemble("ARMv8", lines, 0x8000)
    assert code
    mem, result, _, _ = execute("ARMv8", [
        "MOV X1,#0x12345678", "MOV X2,#0x1000", "STR X1,[X2]",
        "LDR X3,[X2]", "MOV X0,X3", "RET"])
    assert result == 0x12345678
    assert mem[0x1000:0x1004] == b"\x78\x56\x34\x12"
    _, result, _, _ = execute("ARMv8", [
        "MOV X1,#5", "MOV X2,#2", "ADD X3,X1,X2",
        "SUB X0,X3,#1", "RET"])
    assert result == 6
