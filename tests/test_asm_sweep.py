# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Broad execution sweeps for the compact backend subsets."""
from cpu_cabinet.asm import assemble, run


def execute(cpu, lines, origin=0x8000):
    mem = bytearray(65536)
    code = assemble(cpu, lines, origin)[0]
    mem[origin:origin + len(code)] = code
    return mem, run(cpu, mem, origin)


def test_i8080_sweep():
    mem, result = execute("8080", [
        "MVI A,5", "MVI B,3", "ADD B", "MOV C,A", "MVI D,2",
        "ADC D", "MOV E,A", "MVI H,0", "MVI L,0x20", "MOV M,A",
        "LDA $2000", "STA $2001", "LXI H,$2002", "MVI M,7",
        "INR A", "DCR A", "CMP A", "JZ zero", "MVI A,0", "JMP done",
        "zero: MVI A,1", "done:", "LXI SP,$3000", "PUSH B", "POP D",
        "CALL sub", "HLT", "sub: MVI A,9", "RET"])
    assert mem[0x20] == 10
    assert mem[0x2001] == 0
    assert mem[0x2002] == 7
    assert result == 9


def test_m8051_sweep():
    mem, result = execute("8051", [
        "MOV A,#5", "MOV R0,#3", "ADD A,#3", "MOV 0x20,A",
        "MOV A,0x20", "MOV R1,A", "MOV @R0,A", "MOV A,@R0",
        "MOV DPTR,#0x1000", "MOVX @DPTR,A", "MOVX A,@DPTR",
        "INC A", "DEC A", "ANL A,#0x0F", "ORL A,#0x10",
        "XRL A,#0x01", "SUBB A,#1", "MOV 0x21,A",
        "CJNE A,#0x1E,skip", "MOV A,#1", "SJMP done",
        "skip: MOV A,#0", "done:", "LCALL sub", "RET",
        "sub: MOV R2,#9", "RET"])
    assert mem[0x1000] == 8
    assert result == 0


def test_pdp11_sweep():
    mem, result = execute("PDP11", [
        "MOV #5,R0", "MOV #3,R1", "ADD R0,R1", "SUB R1,R0",
        "CMP R0,R1", "CLR R2", "INC R2", "DEC R2",
        "MOV #0x1000,R3", "MOV #0x1234,R4", "MOV (R3),R4",
        "MOV 2(R3),R5", "MOV #4,R6", "JSR R5,sub",
        "MOV R0,R1", "BR done", "sub: MOV #9,R0", "RTS R5",
        "done: HALT"])
    assert result == 9


def test_avr_sweep():
    mem, result = execute("AVR", [
        "LDI R18,5", "LDI R19,3", "ADD R18,R19", "MOV R20,R18",
        "SUB R18,R19", "INC R20", "DEC R20", "LDI R26,0x00",
        "LDI R27,0x10", "ST X,R20", "LD R21,X", "LDS R22,0x100",
        "STS 0x100,R22", "PUSH R20", "POP R23", "RCALL sub",
        "MOV R24,R20", "RET", "sub: LDI R25,9", "RET"])
    assert mem[0x1000] == 8
    assert mem[0x100] == 0
    assert result == 8


def test_mips_sweep():
    mem, result = execute("MIPS", [
        "LI $V0,5", "LI $A0,3", "ADDU $V0,$V0,$A0",
        "LI $T0,0x1000", "SW $V0,0($T0)", "LW $T1,0($T0)",
        "ADD $V0,$T1,$A0", "LI $T2,0", "BEQ $V0,$T2,bad",
        "J done", "bad: LI $V0,0", "done:", "SLL $T3,$V0,2",
        "AND $T3,$T3,$V0", "OR $T3,$T3,$A0", "XOR $T3,$T3,$A0",
        "SLT $T4,$A0,$V0", "SYSCALL"])
    assert mem[0x1000] == 8
    assert result == 11


def test_riscv_sweep():
    mem, result = execute("RISCV", [
        "LI A0,5", "LI A1,3", "ADD A0,A0,A1", "LI T0,0x1000",
        "SW A0,0(T0)", "LW A1,0(T0)", "ADD A0,A1,A0",
        "LI T1,0", "BEQ A0,T1,zero", "J done", "zero: LI A0,0",
        "done:", "SLL A2,A0,T1", "SLT A3,A1,A0", "AND A4,A0,A1",
        "OR A5,A0,A1", "XOR A6,A0,A1", "SRL A7,A0,T1",
        "SRA S0,A0,T1", "ECALL"])
    assert mem[0x1000] == 8
    assert result == 16


def test_thumb_sweep():
    mem, result = execute("THUMB", [
        "MOVS R0,#5", "MOVS R1,#3", "ADDS R0,R1", "SUBS R0,R1",
        "CMP R0,#5", "BEQ eq", "MOVS R0,#0", "B done",
        "eq: MOVS R0,#1", "done: MOVS R2,#0x10", "STR R0,[R2]",
        "LDR R3,[R2]", "PUSH {R0,R1}", "POP {R0,R1}",
        "BL sub", "BX LR", "sub: MOVS R0,#9", "BX LR"])
    assert mem[0x10] == 1
    assert result == 9


def test_8086_sweep():
    mem, result = execute("8086", [
        "MOV AX,#5", "MOV BX,#3", "ADD AX,BX", "MOV CX,AX",
        "SUB CX,BX", "CMP CX,#5", "JE eq", "MOV AX,#0", "JMP done",
        "eq: MOV AX,#1", "done: MOV [0x1000],AX", "MOV AX,[0x1000]",
        "INC DX", "DEC DX", "PUSH AX", "POP BX", "MOV AL,#1",
        "MOV AH,#2", "MOV BL,AL", "CALL sub", "RET",
        "sub: MOV AX,#9", "RET"])
    assert mem[0x1000] == 1
    assert result == 9


def test_sparc_sweep():
    mem, result = execute("SPARC", [
        "MOV 0x100,R1", "MOV 5,R8", "MOV 3,R9", "ADD R8,R9,R10",
        "SUB R10,R9,R11", "AND R8,R9,R12", "OR R8,R9,R13",
        "XOR R8,R9,R14", "SLL R8,2,R5", "CMP R8,R9", "BEQ bad",
        "LD [R1+4],R2", "ST R2,[R1+4]", "SETHI 0x12345,R3",
        "CALL sub", "MOV 9,R8", "RET", "bad: MOV 0,R8", "RET",
        "sub: MOV 11,R8", "RET"])
    assert result == 9


def test_z8000_sweep():
    mem, result = execute("Z8000", [
        "LD R0,#5", "LD R1,#3", "ADD R0,R1", "SUB R0,R1",
        "OR R0,R1", "AND R0,R1", "XOR R0,R1", "CP R0,R1",
        "CLR R2", "INC R2", "DEC R2", "LD R3,0x1000",
        "LD R4,4(R3)", "LD R5,@R3", "CALL sub", "JR done",
        "sub: LD R0,#9", "RET", "done: SC #0"])
    assert result == 9


def test_sh2_sweep():
    mem, result = execute("SH2", [
        "MOV #5,R0", "MOV #3,R1", "ADD R1,R0", "SUB R1,R0",
        "CMP/EQ R1,R0", "MOV #0x10,R2", "MOV.L R0,@R2",
        "MOV.L @R2,R3", "BRA skip", "MOV #0,R0", "skip:",
        "SHLL R0", "SHLR R0", "SHAR R0", "TST R1,R0",
        "BSR sub", "RTS", "sub: MOV #9,R0", "RTS"])
    assert mem[0x10] == 5
    assert result == 9
