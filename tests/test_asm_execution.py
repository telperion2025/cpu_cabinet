# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Execution conformance and emulator edge-case tests.

These run small programs and check observable results: registers returned
through CALL/USR-style execution, memory contents, flags exercised through
conditional branches, stack behaviour and 64 KB address wrapping.
"""

import struct

import pytest

from cpu_cabinet.asm import AsmError, assemble, disassemble, run


def execute(cpu, lines, origin=0x8000):
    mem = bytearray(65536)
    code, end, labels = assemble(cpu, lines, origin)
    mem[origin:origin + len(code)] = code
    result = run(cpu, mem, origin)
    assert len(mem) == 65536
    return mem, result, labels


def markers(mem, base, count):
    return list(mem[base:base + count])


def test_6502_flags_arithmetic_and_stack():
    mem, result, _ = execute("6502", [
        "LDA #0", "BEQ zero", "LDA #0", "STA $1000",
        "zero: LDA #1", "STA $1000",
        "LDA #$80", "BMI neg", "LDA #0", "STA $1001",
        "neg: LDA #1", "STA $1001",
        "LDA #$FF", "CLC", "ADC #1", "STA $1004",
        "BCS carry", "LDA #0", "STA $1002",
        "carry: LDA #1", "STA $1002",
        "LDA #$7F", "CLC", "ADC #1", "BVS overflow",
        "LDA #0", "STA $1003",
        "overflow: LDA #1", "STA $1003",
        "SEC", "LDA #0", "SBC #1", "STA $1005",
        "BCC borrow", "LDA #0", "STA $1006",
        "borrow: LDA #1", "STA $1006",
        "LDA #$42", "PHA", "LDA #0", "PLA", "STA $1007",
        "RTS"])
    assert markers(mem, 0x1000, 3) == [1, 1, 1]
    assert mem[0x1004] == 0
    assert mem[0x1005] == 0xFF
    assert mem[0x1006] == 1
    assert mem[0x1007] == 0x42
    assert result == 0x42


def test_z80_alu_flags_stack_and_djnz():
    mem, result, _ = execute("Z80", [
        "LD A,$FF", "ADD A,1", "LD ($1000),A",
        "JR C,carry", "LD A,0", "LD ($1001),A", "JR done1",
        "carry: LD A,1", "LD ($1001),A",
        "done1: LD A,5", "SUB 5", "JR Z,zero",
        "LD A,0", "LD ($1002),A", "JR done2",
        "zero: LD A,1", "LD ($1002),A",
        "done2: LD BC,$1234", "PUSH BC", "POP DE",
        "LD A,D", "LD ($1003),A",
        "LD B,3", "LD A,0", "loop: ADD A,1", "DJNZ loop",
        "LD ($1004),A", "RET"])
    assert mem[0x1000] == 0
    assert mem[0x1001] == 1
    assert mem[0x1002] == 1
    assert mem[0x1003] == 0x12
    assert mem[0x1004] == 3
    assert result == 3


def test_68000_flags_and_addressing():
    mem, result, _ = execute("68000", [
        "MOVE.L #$FFFFFFFF,D0", "ADD.L #1,D0",
        "BEQ zero", "MOVE.B #0,$1000", "BRA zdone",
        "zero: MOVE.B #1,$1000", "zdone:",
        "MOVE.L #$7FFFFFFF,D1", "ADD.L #1,D1",
        "BVS ov", "MOVE.B #0,$1001", "BRA ovdone",
        "ov: MOVE.B #1,$1001", "ovdone:",
        "MOVE.L #0,D2", "SUB.L #1,D2",
        "BMI neg", "MOVE.B #0,$1002", "BRA ndone",
        "neg: MOVE.B #1,$1002", "ndone:",
        "MOVE.L #$1100,A0", "MOVE.L #$1234,D3",
        "MOVE.L D3,(A0)", "MOVE.L (A0),D0", "RTS"])
    assert markers(mem, 0x1000, 3) == [1, 1, 1]
    assert mem[0x1100:0x1104] == b"\x00\x00\x12\x34"
    assert result == 0x1234


def test_65816_flags_stack_and_wrap():
    mem, result, _ = execute("65816", [
        "LDA #$FF", "CLC", "ADC #1", "STA $1000",
        "BCS carry", "LDA #0", "STA $1001", "BRA cdone",
        "carry: LDA #1", "STA $1001", "cdone:",
        "LDA #$7F", "CLC", "ADC #1", "BVS ov",
        "LDA #0", "STA $1002", "BRA ovdone",
        "ov: LDA #1", "STA $1002", "ovdone:",
        "LDA #$80", "BMI neg", "LDA #0", "STA $1003", "BRA ndone",
        "neg: LDA #1", "STA $1003", "ndone:",
        "REP #$30", "LDA #$1234", "PHA", "LDA #0", "PLA",
        "STA $1004", "LDA #$AAAA", "LDX #1", "STA $FFFF,X",
        "RTS"])
    assert markers(mem, 0x1000, 3) == [0, 1, 1]
    assert mem[0x1004:0x1006] == b"\x34\x12"
    assert mem[0x0000:0x0002] == b"\xaa\xaa"
    assert result == 0xAAAA


def test_6800_flags_and_stack():
    mem, result, _ = execute("6800", [
        "LDAA #$FF", "ADDA #1", "STAA $1000",
        "BCS carry", "LDAA #0", "STAA $1001", "BRA cdone",
        "carry: LDAA #1", "STAA $1001", "cdone:",
        "LDAA #$7F", "ADDA #1", "BVS ov",
        "LDAA #0", "STAA $1002", "BRA ovdone",
        "ov: LDAA #1", "STAA $1002", "ovdone:",
        "LDAA #0", "SUBA #1", "BCS borrow",
        "LDAA #0", "STAA $1003", "BRA bdone",
        "borrow: LDAA #1", "STAA $1003", "bdone:",
        "LDAA #$42", "JSR sub", "RTS", "sub: ADDA #1", "RTS"])
    assert markers(mem, 0x1000, 2) == [0, 1]
    assert mem[0x1002] == 1
    assert mem[0x1003] == 1
    assert result == 0x43


def test_6809_flags_and_stack():
    mem, result, _ = execute("6809", [
        "LDA #$FF", "ADDA #1", "STA $1000",
        "BCS carry", "LDA #0", "STA $1001", "BRA cdone",
        "carry: LDA #1", "STA $1001", "cdone:",
        "LDA #$7F", "ADDA #1", "BVS ov",
        "LDA #0", "STA $1002", "BRA ovdone",
        "ov: LDA #1", "STA $1002", "ovdone:",
        "LDA #0", "SUBA #1", "BCS borrow",
        "LDA #0", "STA $1003", "BRA bdone",
        "borrow: LDA #1", "STA $1003", "bdone:",
        "LDA #$42", "JSR sub", "RTS", "sub: ADDA #1", "RTS"])
    assert markers(mem, 0x1000, 2) == [0, 1]
    assert mem[0x1002] == 1
    assert mem[0x1003] == 1
    assert result == 0x43


def test_arm_and_arm64_execution_and_wrap():
    mem, result, _ = execute("ARMv7", [
        "MOV R1,#0x1000", "MOV R2,#0x42", "STR R2,[R1]",
        "LDR R3,[R1]", "MOV R0,R3", "BX LR"])
    assert result == 0x42
    assert mem[0x1000:0x1004] == b"\x42\x00\x00\x00"
    mem, result, _ = execute("ARMv8", [
        "MOV X1,#0xFFFF", "MOV X2,#0x1234", "STR X2,[X1]",
        "LDR X3,[X1]", "MOV X0,X3", "RET"])
    assert result == 0x1234
    assert mem[0xFFFF] == 0x34
    assert mem[0x0000] == 0x12
    assert mem[0x0001] == 0x00
    assert mem[0x0002] == 0x00


def test_armv8_integer_core_and_address_modes():
    _, result, _ = execute("ARMv8", [
        "MOV X1,#5", "MOV X2,#3", "ADD X3,X1,X2",
        "SUB X0,X3,#1", "RET"])
    assert result == 7

    _, result, _ = execute("ARMv8", [
        "MOV X0,#5", "CMP X0,#5", "ADD X0,X0,#1",
        "BEQ yes", "MOV X0,#0", "RET",
        "yes: MOV X0,#1", "RET"])
    assert result == 1

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0", "SUB W1,W1,#1", "CMP W1,#0",
        "BMI yes", "MOV X0,#0", "RET",
        "yes: MOV X0,#1", "RET"])
    assert result == 1

    _, result, _ = execute("ARMv8", [
        "MOV X1,#6", "MOV X2,#7", "MUL X3,X1,X2",
        "MOV X4,#50", "MSUB X0,X1,X2,X4", "RET"])
    assert result == 8

    _, result, _ = execute("ARMv8", [
        "MOV X1,#20", "MOV X2,#3", "UDIV X3,X1,X2",
        "MOV X4,#0", "SUB X4,X4,#20", "SDIV X0,X4,X2", "RET"])
    assert result == -6 & 0xFFFFFFFFFFFFFFFF

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x80FF", "UBFX X2,X1,#8,#8",
        "SBFX X0,X1,#8,#8", "ADD X0,X0,X2", "RET"])
    assert result == 0

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x5678", "MOV X2,#0xF",
        "BFI X1,X2,#4,#8", "MOV X0,X1", "RET"])
    assert result == 0x50F8

    _, result, _ = execute("ARMv8", [
        "MOV X1,#1", "LSL X2,X1,#4", "ROR X0,X2,#1", "RET"])
    assert result == 8

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0x12345678", "AND W0,W1,#0xFF00FF00", "RET"])
    assert result == 0x12005600

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0x12345678", "ORR W0,W1,#0x0F0F0F0F", "RET"])
    assert result == 0x1F3F5F7F

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0x12345678", "EOR W0,W1,#0xFF00FF00", "RET"])
    assert result == 0xED34A978

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0x12345678", "BIC W0,W1,#0xFF", "RET"])
    assert result == 0x12345600

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0x12345678", "TST W1,#0x8", "BEQ bad",
        "MOV X0,#1", "RET", "bad: MOV X0,#0", "RET"])
    assert result == 1

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0x12345678", "ANDS W0,W1,#0xF0000000",
        "BNE yes", "MOV X0,#0", "RET", "yes: MOV X0,#1", "RET"])
    assert result == 1

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x1234", "REV16 X0,X1", "RET"])
    assert result == 0x3412

    mem, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#0x42", "STR X2,[X1,#8]!",
        "LDR X0,[X1]", "SUB X0,X0,#0x42", "RET"])
    assert result == 0
    assert mem[0x1008] == 0x42

    mem, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#1", "MOV X3,#2",
        "STP X2,X3,[X1]", "LDP X4,X5,[X1]",
        "ADD X0,X4,X5", "RET"])
    assert result == 3
    assert mem[0x1000:0x1010] == bytes.fromhex("01000000000000000200000000000000")

    mem, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#1", "MOV X3,#2",
        "STP X2,X3,[X1],#16", "SUB X0,X1,#1,LSL #12", "RET"])
    assert result == 0x10
    assert mem[0x1000:0x1010] == bytes.fromhex("01000000000000000200000000000000")

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#0x42", "STUR X2,[X1,#-8]",
        "LDUR X0,[X1,#-8]", "RET"])
    assert result == 0x42

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#1", "MOV X3,#0x42",
        "STR X3,[X1,X2,LSL #3]", "LDR X0,[X1,X2,LSL #3]", "RET"])
    assert result == 0x42

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#4", "MOV X3,#0x42",
        "STR W3,[X1,W2,UXTW]", "LDR W0,[X1,W2,UXTW]", "RET"])
    assert result == 0x42

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#1", "MOV X3,#0xF0",
        "STRB W3,[X1,X2]", "LDRSB X0,[X1,X2]", "RET"])
    assert result == 0xFFFFFFFFFFFFFFF0

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0xFFFFFFFF", "MOV X2,#0", "SUBS X3,X2,X2",
        "ADC X0,X1,X2", "RET"])
    assert result == 0x100000000

    _, result, _ = execute("ARMv8", [
        "MOV X1,#5", "MOV X2,#0", "SUBS X3,X2,#1",
        "SBC X0,X1,X2", "RET"])
    assert result == 4

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x4000000000000000", "MOV X2,#4",
        "SMULH X0,X1,X2", "RET"])
    assert result == 1

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0xFFFFFFFFFFFFFFFF", "MOV X2,#2",
        "UMULH X0,X1,X2", "RET"])
    assert result == 1

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0xFFFFFFFF", "MOV W2,#2", "MOV X3,#3",
        "SMADDL X0,W1,W2,X3", "RET"])
    assert result == 1

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0xFFFFFFFF", "MOV W2,#2", "MOV X3,#3",
        "UMADDL X0,W1,W2,X3", "RET"])
    assert result == 0x200000001

    _, result, _ = execute("ARMv8", [
        "MOV X0,#5", "CMP X0,#5", "CSET X0,EQ", "RET"])
    assert result == 1

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#1", "MOV X3,#2",
        "STNP X2,X3,[X1]", "LDNP X4,X5,[X1]",
        "ADD X0,X4,X5", "RET"])
    assert result == 3

    _, result, _ = execute("ARMv8", [
        "MOV X0,#5", "CMP X0,#4", "CCMP X0,#4,#4,EQ",
        "BEQ yes", "MOV X0,#0", "RET", "yes: MOV X0,#1", "RET"])
    assert result == 1

    _, result, _ = execute("ARMv8", [
        "MOV X0,#5", "CMP X0,#5", "CCMP X0,#5,#0,EQ",
        "BEQ yes", "MOV X0,#0", "RET", "yes: MOV X0,#1", "RET"])
    assert result == 1

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0xF0000000", "MSR NZCV,X1", "MRS X0,NZCV", "RET"])
    assert result == 0xF0000000

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x1234", "MSR TPIDR_EL0,X1",
        "MRS X0,TPIDR_EL0", "RET"])
    assert result == 0x1234

    _, result, _ = execute("ARMv8", [
        "MRS X0,CurrentEL", "RET"])
    assert result == 4

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0x3F800000", "MOV W2,#0x40000000",
        "FMOV S0,W1", "FMOV S1,W2", "FADD S0,S0,S1",
        "FMOV W0,S0", "RET"])
    assert result == 0x40400000

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0x40000000", "MOV W2,#0x40400000",
        "FMOV S0,W1", "FMOV S1,W2", "FMUL S0,S0,S1",
        "FMOV W0,S0", "RET"])
    assert result == 0x40C00000

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0x40A00000", "MOV W2,#0x40000000",
        "FMOV S0,W1", "FMOV S1,W2", "FDIV S0,S0,S1",
        "FMOV W0,S0", "RET"])
    assert result == 0x40200000

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0x40800000", "FMOV S0,W1",
        "FSQRT S0,S0", "FMOV W0,S0", "RET"])
    assert result == 0x40000000

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x3FF0000000000000",
        "MOV X2,#0x4000000000000000",
        "FMOV D0,X1", "FMOV D1,X2", "FADD D0,D0,D1",
        "FMOV X0,D0", "RET"])
    assert result == 0x4008000000000000

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0x40A00000", "FMOV S0,W1", "FMOV S1,W1",
        "FCMP S0,S1", "BEQ yes", "MOV X0,#0", "RET",
        "yes: MOV X0,#1", "RET"])
    assert result == 1

    _, result, _ = execute("ARMv8", [
        "MOV W1,#0x40A00000", "MOV W2,#0x40000000",
        "FMOV S0,W1", "FMOV S1,W2", "FCMP S0,S1",
        "BHI yes", "MOV X0,#0", "RET", "yes: MOV X0,#1", "RET"])
    assert result == 1

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#0x42", "LDXR X4,[X1]",
        "STXR W3,X2,[X1]", "LDR X0,[X1]", "RET"])
    assert result == 0x42

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#0x42", "STXR W3,X2,[X1]",
        "MOV X0,X3", "RET"])
    assert result == 1

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#1", "MOV X3,#2",
        "LDXP X4,X5,[X1]", "STXP W6,X2,X3,[X1]",
        "LDP X4,X5,[X1]", "ADD X0,X4,X5", "RET"])
    assert result == 3

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV W2,#0xF0", "STLRB W2,[X1]",
        "LDARB W0,[X1]", "RET"])
    assert result == 0xF0

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV W2,#0x80F0", "STLRH W2,[X1]",
        "LDARH W0,[X1]", "RET"])
    assert result == 0x80F0

    _, result, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#0x42", "STLR X2,[X1]",
        "LDAR X0,[X1]", "RET"])
    assert result == 0x42

    _, result, _ = execute("ARMv8", [
        "LDR X0,value", "RET", "value: DD $1234", "DD 0"])
    assert result == 0x1234

    _, result, _ = execute("ARMv8", [
        "LDRSW X0,value", "RET", "value: DD $FFFFFFF0"])
    assert result == 0xFFFFFFFFFFFFFFF0

    _, result, _ = execute("ARMv8", [
        "ADRP X1,page", "ADD X1,X1,#16", "LDR X0,[X1]",
        "RET", "page: DD $1234", "DD 0"])
    assert result == 0x1234


def test_88000_and_powerpc_execution_and_wrap():
    mem, result, _ = execute("88000", [
        "ADDU R10,R0,#0xFFFF", "ADDU R2,R0,#0x1234",
        "ST R2,0(R10)", "LD R0,0(R10)", "RET"])
    assert result == 0x1234
    assert mem[0xFFFF] == 0x00
    assert mem[0x0000] == 0x00
    assert mem[0x0001] == 0x12
    assert mem[0x0002] == 0x34
    mem, result, _ = execute("PowerPC", [
        "LI R10,0xFFFF", "LI R2,0x1234", "STW R2,0(R10)",
        "LWZ R3,0(R10)", "BLR"])
    assert result == 0x1234
    assert mem[0xFFFF] == 0x00
    assert mem[0x0000] == 0x00
    assert mem[0x0001] == 0x12
    assert mem[0x0002] == 0x34


@pytest.mark.parametrize("cpu,line", [
    ("6502", "BEQ 0x9000"),
    ("Z80", "JR 0x9000"),
    ("6800", "BRA 0x9000"),
    ("6809", "BRA 0x9000"),
    ("68000", "BRA 0x9000"),
    ("65816", "BNE 0x9000"),
    ("88000", "BEQ 0x90000000"),
    ("ARMv7", "B 0x90000000"),
])
def test_branch_range_errors(cpu, line):
    with pytest.raises(AsmError):
        assemble(cpu, [line], 0x8000)


def test_6502_shifts_bit_and_official_gaps():
    mem, result, _ = execute("6502", [
        "LDA #$81", "ASL A", "STA $1000",
        "LDA #$81", "LSR A", "STA $1001",
        "SEC", "LDA #$81", "ROL A", "STA $1002",
        "CLC", "LDA #$81", "ROR A", "STA $1003",
        "LDA #$C0", "BIT $1000", "RTS"])
    assert markers(mem, 0x1000, 4) == [0x02, 0x40, 0x03, 0x40]
    assert result == 0xC0


def test_z80_more_loads_bit_and_cb_ops():
    mem, result, _ = execute("Z80", [
        "LD HL,1000", "LD (2000),HL", "LD HL,(2000)",
        "LD A,$81", "BIT 7,A", "RL A", "LD (1001),A",
        "LD BC,$1234", "EXX", "EX DE,HL",
        "LD A,$80", "SET 0,A", "LD (1002),A",
        "SCF", "RET"])
    assert mem[2000:2002] == b"\xE8\x03"
    assert mem[1001] == 0x02
    assert mem[1002] == 0x81
    assert result == 0x81


def test_arm_data_processing_mul_and_byte_access():
    mem, result, _ = execute("ARMv6", [
        "MOV R1,#5", "MOV R2,#3",
        "AND R0,R1,R2", "ORR R3,R1,R2",
        "MUL R4,R1,R2", "STRB R4,[R5]",
        "LDRB R6,[R5]", "RET"])
    assert result == 1
    assert mem[0] == 15


def test_z80_block_transfer_and_compare():
    mem = bytearray(65536)
    mem[1000:1003] = b"ABC"
    code, _, _ = assemble("Z80", ["LD HL,1000", "LD DE,2000",
                                  "LD BC,3", "LDIR", "RET"], 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    run("Z80", mem, 0x8000)
    assert mem[2000:2003] == b"ABC"

    mem = bytearray(65536)
    mem[1000] = 65
    code, _, _ = assemble("Z80", ["LD HL,1000", "LD BC,1", "LD A,65",
                                  "CPI", "RET"], 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    run("Z80", mem, 0x8000)
    assert mem[1000] == 65


def test_6502_zero_page_and_indexed_forms():
    mem, result, _ = execute("6502", [
        "LDA #$81", "STA $10", "ASL $10", "LDA $10",
        "STA $1000", "LDX #1", "LDA $10,X", "STA $1001",
        "BIT $10", "RTS"])
    assert mem[0x10] == 0x02
    assert mem[0x1000] == 0x02
    assert mem[0x1001] == 0x00
    assert result == 0x00


def test_z80_index_register_forms():
    mem, result, _ = execute("Z80", [
        "LD IX,1000", "LD (2000),IX", "LD IX,(2000)",
        "PUSH IX", "POP IY", "ADD IX,DE", "INC IX", "RET"])
    assert mem[2000:2002] == b"\xE8\x03"
    assert result == 0
    assert assemble("Z80", ["LD SP,IX"], 0x8000)[0] == b"\xDD\xF9"
    assert assemble("Z80", ["LD SP,IY"], 0x8000)[0] == b"\xFD\xF9"


def test_z80_indexed_displacement_forms():
    mem, result, _ = execute("Z80", [
        "LD IX,1000", "LD A,65", "LD (IX+1),A",
        "LD B,(IX+1)", "ADD A,(IX+1)", "INC (IX+2)",
        "SET 0,(IX+3)", "RET"])
    assert mem[1001] == 65
    assert mem[1002] == 1
    assert mem[1003] == 1
    assert result == 130


def test_arm_shifts_and_multiple_register_transfer():
    mem, result, _ = execute("ARMv6", [
        "MOV R1,#5", "LSL R0,R1,#2",
        "STMIA R4,{R0,R1}", "LDMIA R4,{R2,R3}",
        "RET"])
    assert result == 20
    assert int.from_bytes(mem[0:4], "little") == 20
    assert int.from_bytes(mem[4:8], "little") == 5


def test_arm_condition_codes_and_conditional_branch():
    mem, result, _ = execute("ARMv6", [
        "MOV R0,#1", "CMP R0,#1", "ADDEQ R0,R0,#5",
        "CMP R0,#7", "ADDNE R0,R0,#1", "RET"])
    assert result == 7

    mem = bytearray(65536)
    code, _, _ = assemble("ARMv6", [
        "MOV R0,#1", "CMP R0,#1", "BEQ 0x8010",
        "MOV R0,#9", "RET"], 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x8010:0x8014] = assemble("ARMv6", ["RET"], 0x8010)[0]
    assert run("ARMv6", mem, 0x8000) == 1


def test_arm_halfword_and_signed_byte_access():
    mem, result, _ = execute("ARMv6", [
        "MOV R1,#0", "MOV R0,#0x12", "STRH R0,[R1,#2]",
        "LDRH R2,[R1,#2]", "LDRSB R3,[R1,#2]",
        "MOV R0,R2", "RET"])
    assert result == 0x12
    assert mem[2:4] == b"\x12\x00"

    mem, result, _ = execute("ARMv6", [
        "MOV R1,#0", "MOV R0,#0xF0", "STRB R0,[R1]",
        "LDRSB R2,[R1]", "MOV R0,R2", "RET"])
    assert result == 0xFFFFFFF0


def test_z80_port_input_output_forms():
    mem, result, _ = execute("Z80", ["IN A,(0x10)", "RET"])
    assert result == 0xFF
    assert assemble("Z80", ["OUT (0x20),A"], 0x8000)[0] == b"\xD3\x20"
    assert assemble("Z80", ["IN B,(C)"], 0x8000)[0] == b"\xED\x40"
    assert assemble("Z80", ["OUT (C),D"], 0x8000)[0] == b"\xED\x51"


def test_65c02_zero_page_bit_and_store_forms():
    mem, result, _ = execute("65C02", [
        "LDA #$0F", "STA $20", "LDA #$F0", "TSB $20",
        "LDA $20", "STA $1000", "LDA #$F0", "TRB $20",
        "LDA $20", "STA $1001", "LDX #5", "LDA #$AA",
        "STA $35", "STZ $30,X", "LDA #0", "RTS"])
    assert mem[0x1000] == 0xFF
    assert mem[0x1001] == 0x0F
    assert mem[0x35] == 0
    assert assemble("65C02", ["STZ $10"], 0x8000)[0] == b"\x64\x10"
    assert assemble("65C02", ["STZ $10,X"], 0x8000)[0] == b"\x74\x10"
    assert assemble("65C02", ["TSB $20"], 0x8000)[0] == b"\x04\x20"
    assert assemble("65C02", ["TRB $20"], 0x8000)[0] == b"\x14\x20"


def test_6502_unofficial_lax_sax_and_indirect_x():
    mem, result, _ = execute("6502", [
        "LDA #$0F", "STA $20", "LDX #$F0", "LAX $20",
        "SAX $21", "LDY #1", "LAX $20,Y", "STA $1000",
        "LDA #0", "LDX #$0F", "SAX $22", "RTS"])
    assert mem[0x21] == 0x0F
    assert mem[0x1000] == 0x0F
    assert mem[0x22] == 0
    assert assemble("6502", ["LAX $10"], 0x8000)[0] == b"\xA7\x10"
    assert assemble("6502", ["LAX $10,Y"], 0x8000)[0] == b"\xB7\x10"
    assert assemble("6502", ["SAX $10"], 0x8000)[0] == b"\x87\x10"
    assert assemble("6502", ["SAX ($10,X)"], 0x8000)[0] == b"\x83\x10"
    assert assemble("6502", ["LDA ($10,X)"], 0x8000)[0] == b"\xA1\x10"


def test_z80_block_io_execution():
    mem, result, _ = execute("Z80", [
        "LD HL,1000", "LD B,3", "INIR", "LD A,B", "RET"])
    assert result == 0
    assert mem[1000:1003] == b"\xFF\xFF\xFF"

    mem, result, _ = execute("Z80", [
        "LD HL,1000", "LD B,3", "LD A,0xAA", "LD (HL),A",
        "OUTI", "LD A,B", "RET"])
    assert result == 2
    assert mem[1000] == 0xAA

    mem, result, _ = execute("Z80", [
        "LD HL,1000", "LD B,2", "INI", "LD A,B", "RET"])
    assert result == 1
    assert mem[1000] == 0xFF


def test_6502_unofficial_read_modify_write_family():
    mem, result, _ = execute("6502", [
        "LDA #$05", "STA $10", "LDA #$05", "DCP $10", "RTS"])
    assert mem[0x10] == 4 and result == 5

    mem, result, _ = execute("6502", [
        "LDA #$01", "STA $10", "LDA #$10", "SEC", "ISC $10", "RTS"])
    assert mem[0x10] == 2 and result == 0x0E

    mem, result, _ = execute("6502", [
        "LDA #$81", "STA $10", "LDA #$01", "SLO $10", "RTS"])
    assert mem[0x10] == 2 and result == 3

    mem, result, _ = execute("6502", [
        "LDA #$81", "STA $10", "SEC", "LDA #$0F", "RLA $10", "RTS"])
    assert mem[0x10] == 3 and result == 3

    mem, result, _ = execute("6502", [
        "LDA #$03", "STA $10", "LDA #$FF", "SRE $10", "RTS"])
    assert mem[0x10] == 1 and result == 0xFE

    mem, result, _ = execute("6502", [
        "LDA #$02", "STA $10", "LDA #$10", "CLC", "RRA $10", "RTS"])
    assert mem[0x10] == 1 and result == 0x11

    mem, result, _ = execute("6502", [
        "LDA #$30", "STA $20", "LDA #$00", "STA $21",
        "LDA #$07", "STA $30", "LDY #0", "DCP ($20),Y", "RTS"])
    assert mem[0x30] == 6 and result == 7
    assert assemble("6502", ["DCP ($10,X)"], 0x8000)[0] == b"\xC3\x10"
    assert assemble("6502", ["RRA $1000,X"], 0x8000)[0] == b"\x7F\x00\x10"

    dis_mem = bytearray(65536)
    code, _, _ = assemble("6502", ["LDA $10", "DCP $10", "RTS"], 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("6502", dis_mem, 0x8000, 3)]
    assert texts == ["LDA $10", "DCP $10", "RTS"]


def test_arm_halfword_register_offsets():
    mem, result, _ = execute("ARMv6", [
        "MOV R1,#0x1000", "MOV R2,#2", "MOV R0,#0x34",
        "STRH R0,[R1,R2]", "LDRH R3,[R1,R2]", "MOV R0,R3", "RET"])
    assert result == 0x34
    assert mem[0x1002:0x1004] == b"\x34\x00"

    mem, result, _ = execute("ARMv6", [
        "MOV R1,#0x1000", "MOV R2,#0", "MOV R0,#0xF0",
        "STRB R0,[R1,R2]", "LDRSB R3,[R1,R2]", "MOV R0,R3", "RET"])
    assert result == 0xFFFFFFF0
    assert assemble("ARMv6", ["LDRH R0,[R1,R2]"], 0x8000)[0] == \
        b"\xB2\x00\x91\xE1"


def test_sh2_alu_flag_and_bit_operations():
    def sh2(lines):
        return execute("SH2", lines + ["RTS"])[1]

    assert sh2(["MOV #0x0F,R0", "MOV #0x70,R1", "OR R1,R0"]) == 0x7F
    assert sh2(["MOV #0x0F,R0", "MOV #0x70,R1", "XOR R1,R0"]) == 0x7F
    assert sh2(["MOV #0x0F,R0", "MOV #0xF0,R1", "AND R1,R0"]) == 0
    assert sh2(["MOV #0x0F,R0", "NOT R0"]) == 0xFFFFFFF0
    assert sh2(["MOV #1,R0", "NEG R0"]) == 0xFFFFFFFF
    assert sh2(["MOV #0x34,R0", "SWAP.B R0"]) == 0x3400
    assert sh2(["MOV #0x34,R0", "SWAP.W R0"]) == 0x00340000
    assert sh2(["MOV #0x80,R0", "EXTS.B R0"]) == 0xFFFFFF80
    assert sh2(["MOV #0x80,R0", "EXTU.B R0"]) == 0x80
    assert sh2(["SETT", "MOVT R1", "MOV R1,R0"]) == 1
    assert sh2(["CLRT", "MOVT R1", "MOV R1,R0"]) == 0
    assert sh2(["MOV #1,R0", "DT R0", "MOVT R1", "MOV R1,R0"]) == 1
    assert sh2(["MOV #0x0F,R0", "AND #0xF0,R0"]) == 0
    assert sh2(["MOV #0x0F,R0", "OR #0xF0,R0"]) == 0xFF
    assert sh2(["MOV #0x0F,R0", "TST #0xF0,R0", "MOVT R1",
                "MOV R1,R0"]) == 1
    assert sh2(["MOV #5,R0", "CMP/EQ #5,R0", "MOVT R1",
                "MOV R1,R0"]) == 1
    assert sh2(["MOV #1,R0", "SHAL R0"]) == 2


def test_8086_memory_mov_and_alu_operands():
    mem, result, _ = execute("8086", [
        "MOV BX,#0x1234", "MOV [0x1000],BX", "MOV CX,[0x1000]",
        "MOV AX,CX", "ADD [0x1000],AX", "MOV DX,[0x1000]",
        "MOV AX,DX", "RET"])
    assert result == 0x2468
    assert mem[0x1000:0x1002] == b"\x68\x24"

    mem, result, _ = execute("8086", [
        "MOV BL,#0x56", "MOV [0x1000],BL", "MOV CL,[0x1000]",
        "MOV AL,CL", "ADD [0x1000],AL", "MOV AL,[0x1000]", "RET"])
    assert result == 0xAC
    assert mem[0x1000] == 0xAC

    dis_mem = bytearray(65536)
    code, _, _ = assemble("8086", [
        "MOV [0x1000],BX", "MOV BX,[0x1000]",
        "ADD [0x1000],AX", "ADD AL,[0x1000]", "RET"], 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("8086", dis_mem, 0x8000, 5)]
    assert texts == [
        "MOV [$1000],BX", "MOV BX,[$1000]",
        "ADD [$1000],AX", "ADD AL,[$1000]", "RET"]


def test_8086_xchg_lea_test_unary_and_flags():
    mem, result, _ = execute("8086", [
        "MOV AX,#0x1234", "MOV BX,#0x5678", "XCHG AX,BX", "RET"])
    assert result == 0x5678

    mem, result, _ = execute("8086", [
        "LEA SI,[0x1000]", "MOV AX,SI", "RET"])
    assert result == 0x1000

    mem, result, _ = execute("8086", [
        "MOV AX,#5", "TEST AX,#4", "JZ zero", "MOV AX,#1",
        "RET", "zero:", "MOV AX,#2", "RET"])
    assert result == 1
    mem, result, _ = execute("8086", [
        "MOV AX,#5", "TEST AX,#2", "JZ zero", "MOV AX,#1",
        "RET", "zero:", "MOV AX,#2", "RET"])
    assert result == 2

    mem, result, _ = execute("8086", ["MOV AX,#1", "NEG AX", "RET"])
    assert result == 0xFFFF
    mem, result, _ = execute("8086", [
        "MOV AL,#0", "NOT AL", "MOV AH,#0", "RET"])
    assert result == 0xFF

    mem, result, _ = execute("8086", [
        "STC", "JC taken", "MOV AX,#1", "RET",
        "taken:", "MOV AX,#2", "RET"])
    assert result == 2
    mem, result, _ = execute("8086", [
        "STC", "CMC", "JC taken", "MOV AX,#3", "RET",
        "taken:", "MOV AX,#4", "RET"])
    assert result == 3

    dis_mem = bytearray(65536)
    code, _, _ = assemble("8086", [
        "XCHG AX,BX", "LEA SI,[0x1000]", "TEST AX,#5",
        "NEG AX", "NOT AL", "STC", "RET"], 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("8086", dis_mem, 0x8000, 7)]
    assert texts == [
        "XCHG AX,BX", "LEA SI,[$1000]", "TEST AX,#$0005",
        "NEG AX", "NOT AL", "STC", "RET"]


def test_65816_zero_page_and_indexed_forms():
    mem, result, _ = execute("65816", [
        "LDA #$12", "STA $10", "LDA #$34", "STA $11",
        "LDX #1", "LDA $10,X", "STA $1000",
        "LDY #1", "LDX $10,Y", "TXA", "STA $1001",
        "LDA #$AA", "STZ $12", "LDA $12", "STA $1002",
        "RTS"])
    assert mem[0x1000] == 0x34
    assert mem[0x1001] == 0x34
    assert mem[0x1002] == 0

    assert assemble("65816", ["LDA $10"], 0x8000)[0] == b"\xA5\x10"
    assert assemble("65816", ["LDA $10,X"], 0x8000)[0] == b"\xB5\x10"
    assert assemble("65816", ["LDX $10,Y"], 0x8000)[0] == b"\xB6\x10"
    assert assemble("65816", ["STZ $10"], 0x8000)[0] == b"\x64\x10"
    assert assemble("65816", ["DEC $10,X"], 0x8000)[0] == b"\xD6\x10"

    dis_mem = bytearray(65536)
    code, _, _ = assemble("65816", [
        "LDA $10", "LDA $10,X", "LDX $10,Y", "STZ $10"], 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("65816", dis_mem, 0x8000, 4)]
    assert texts == ["LDA $10", "LDA $10,X", "LDX $10,Y", "STZ $10"]


def test_65816_indirect_and_bit_forms():
    mem, result, _ = execute("65816", [
        "LDA #$30", "STA $20", "LDA #$00", "STA $21",
        "LDA #$07", "STA $30", "LDA #$08", "STA $31",
        "LDX #0", "LDA ($20,X)", "STA $1000",
        "LDY #0", "LDA ($20),Y", "STA $1001",
        "LDA #$30", "STA $22", "LDA #$00", "STA $23",
        "LDA #$00", "STA $24",
        "LDA [$22]", "STA $1002", "LDY #1",
        "LDA [$22],Y", "STA $1003",
        "LDA #$F0", "STA $11", "LDA #$0F", "TSB $11",
        "LDA $11", "STA $1004",
        "LDA #$F0", "TRB $11", "LDA $11", "STA $1005",
        "LDA #$01", "BIT $11", "BEQ bad", "LDA #0",
        "RTS", "bad:", "LDA #1", "RTS"])
    assert mem[0x1000] == 7
    assert mem[0x1001] == 7
    assert mem[0x1002] == 7
    assert mem[0x1003] == 8
    assert mem[0x1004] == 0xFF
    assert mem[0x1005] == 0x0F
    assert result == 0

    assert assemble("65816", ["LDA ($10,X)"], 0x8000)[0] == b"\xA1\x10"
    assert assemble("65816", ["LDA ($10),Y"], 0x8000)[0] == b"\xB1\x10"
    assert assemble("65816", ["LDA [$10]"], 0x8000)[0] == b"\xA7\x10"
    assert assemble("65816", ["LDA [$10],Y"], 0x8000)[0] == b"\xB7\x10"
    assert assemble("65816", ["BIT $10"], 0x8000)[0] == b"\x24\x10"
    assert assemble("65816", ["TSB $10"], 0x8000)[0] == b"\x04\x10"
    assert assemble("65816", ["TRB $10"], 0x8000)[0] == b"\x14\x10"
    assert assemble("65816", ["JMP ($1000,X)"], 0x8000)[0] == \
        b"\x7C\x00\x10"
    assert assemble("65816", ["JMP [$1000]"], 0x8000)[0] == \
        b"\xDC\x00\x10"

    dis_mem = bytearray(65536)
    code, _, _ = assemble("65816", [
        "LDA ($10,X)", "LDA ($10),Y", "LDA [$10]", "LDA [$10],Y",
        "BIT $10", "TSB $10", "JMP ($1000,X)", "JMP [$1000]"], 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("65816", dis_mem, 0x8000, 8)]
    assert texts == [
        "LDA ($10,X)", "LDA ($10),Y", "LDA [$10]", "LDA [$10],Y",
        "BIT $10", "TSB $10", "JMP ($1000,X)", "JMP [$1000]"]


def test_8086_shift_and_rotate_group():
    def run8086(lines):
        return execute("8086", lines + ["RET"])[1]

    assert run8086(["MOV AX,#1", "SHL AX,1"]) == 2
    assert run8086(["MOV AX,#1", "SHL AX,#2"]) == 4
    assert run8086(["MOV AX,#0x8000", "SHR AX,1"]) == 0x4000
    assert run8086(["MOV AX,#0x8000", "SAR AX,1"]) == 0xC000
    assert run8086(["MOV AX,#0x8001", "ROL AX,1"]) == 3
    assert run8086(["MOV AX,#1", "ROR AX,1"]) == 0x8000
    assert run8086(["MOV AX,#1", "MOV CL,#2", "SHL AX,CL"]) == 4
    assert run8086(["STC", "MOV AX,#0", "RCL AX,1"]) == 1
    assert run8086(["STC", "MOV AX,#1", "RCR AX,1"]) == 0x8000
    assert run8086(["MOV AL,#0x81", "SHL AL,1"]) == 2

    assert assemble("8086", ["SHL AX,1"], 0x8000)[0] == b"\xD1\xE0"
    assert assemble("8086", ["SHL AX,#2"], 0x8000)[0] == b"\xC1\xE0\x02"
    assert assemble("8086", ["SHR AX,CL"], 0x8000)[0] == b"\xD3\xE8"
    assert assemble("8086", ["SAR AL,#2"], 0x8000)[0] == b"\xC0\xF8\x02"
    assert assemble("8086", ["ROL BX,1"], 0x8000)[0] == b"\xD1\xC3"

    dis_mem = bytearray(65536)
    code, _, _ = assemble("8086", [
        "SHL AX,1", "SHL AX,#2", "SHR AX,CL",
        "SAR AL,#2", "ROL BX,1", "RCR DX,CL"], 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("8086", dis_mem, 0x8000, 6)]
    assert texts == [
        "SHL AX,1", "SHL AX,#$02", "SHR AX,CL",
        "SAR AL,#$02", "ROL BX,1", "RCR DX,CL"]


def test_avr_immediate_alu_unary_and_mul():
    def avr(lines):
        return execute("AVR", lines + ["RET"])[1]

    assert avr(["LDI R24,#5", "SUBI R24,#2"]) == 3
    assert avr(["LDI R24,#0x0F", "ANDI R24,#0x0F"]) == 0x0F
    assert avr(["LDI R24,#0x0F", "ORI R24,#0x80"]) == 0x8F
    assert avr(["LDI R24,#6", "LDI R25,#7", "MUL R24,R25",
                "MOV R24,R0"]) == 42
    assert avr(["LDI R24,#0x0F", "COM R24"]) == 0xF0
    assert avr(["LDI R24,#1", "NEG R24"]) == 0xFF
    assert avr(["LDI R24,#0x12", "SWAP R24"]) == 0x21
    assert avr(["LDI R24,#0x80", "ASR R24"]) == 0xC0
    assert avr(["LDI R24,#0x81", "LSR R24"]) == 0x40
    assert avr(["LDI R24,#3", "LSL R24"]) == 6
    assert avr(["LDI R24,#0x81", "ROL R24"]) == 2

    mem, result, _ = execute("AVR", [
        "LDI R24,#5", "CPI R24,#5", "BREQ eq",
        "LDI R24,#1", "RET", "eq:", "LDI R24,#2", "RET"])
    assert result == 2
    mem, result, _ = execute("AVR", [
        "LDI R24,#3", "TST R24", "BRNE nz",
        "LDI R24,#0", "RET", "nz:", "LDI R24,#7", "RET"])
    assert result == 7

    assert assemble("AVR", ["SUBI R16,#1"], 0x8000)[0] == b"\x01\x50"
    assert assemble("AVR", ["CPI R20,#3"], 0x8000)[0] == b"\x43\x30"
    assert assemble("AVR", ["MUL R1,R2"], 0x8000)[0] == b"\x12\x9C"

    dis_mem = bytearray(65536)
    code, _, _ = assemble("AVR", [
        "SUBI R16,#1", "ANDI R18,#0x0F", "CPI R20,#3",
        "MUL R1,R2", "COM R3", "NEG R4", "SWAP R5",
        "ASR R6", "LSR R7", "ROR R8"], 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("AVR", dis_mem, 0x8000, 10)]
    assert texts == [
        "SUBI R16,#$01", "ANDI R18,#$0F", "CPI R20,#$03",
        "MUL R1,R2", "COM R3", "NEG R4", "SWAP R5",
        "ASR R6", "LSR R7", "ROR R8"]


def test_8051_alu_direct_indirect_and_extended_ops():
    def mcs(lines):
        return execute("8051", lines + ["RET"])[1]

    assert mcs(["MOV A,#5", "MOV R1,#3", "ADD A,R1"]) == 8
    assert mcs(["MOV A,#5", "MOV 0x20,#3", "ADD A,0x20"]) == 8
    assert mcs(["MOV A,#5", "MOV R0,#0x20", "MOV @R0,#3",
                "ADD A,@R0"]) == 8
    assert mcs(["MOV A,#6", "MOV B,#7", "MUL AB"]) == 42
    assert mcs(["MOV A,#20", "MOV B,#3", "DIV AB"]) == 6
    assert mcs(["MOV A,#0x12", "MOV R0,#0x34", "XCH A,R0"]) == 0x34
    assert mcs(["SETB C", "MOV A,#0", "RLC A"]) == 1
    assert mcs(["SETB C", "MOV A,#1", "RRC A"]) == 0x80
    assert mcs(["MOV B,#7", "MOV A,B"]) == 7

    mem, result, _ = execute("8051", [
        "MOV A,#0x12", "MOV R0,#0x20", "MOV @R0,#0x34",
        "XCHD A,@R0", "MOV A,0x20", "RET"])
    assert result == 0x32

    mem, result, _ = execute("8051", [
        "MOV A,#0x50", "ADD A,#0x50", "DA A",
        "JC carry", "MOV A,#1", "RET", "carry:", "MOV A,#2", "RET"])
    assert result == 2

    mem, result, _ = execute("8051", [
        "MOV R0,#0x30", "MOV A,#0x55", "MOVX @R0,A",
        "MOVX A,@R0", "RET"])
    assert result == 0x55

    code_mem = bytearray(65536)
    code, _, _ = assemble("8051", [
        "MOV DPTR,#0x8010", "MOV A,#1", "MOVC A,@A+DPTR", "RET"],
        0x8000)
    code_mem[0x8000:0x8000 + len(code)] = code
    code_mem[0x8010] = 0xAA
    code_mem[0x8011] = 0xBB
    assert run("8051", code_mem, 0x8000) == 0xBB

    code_mem = bytearray(65536)
    code, _, _ = assemble("8051", [
        "MOV DPTR,#0x00FF", "INC DPTR", "MOVX A,@DPTR", "RET"], 0x8000)
    code_mem[0x8000:0x8000 + len(code)] = code
    code_mem[0x0100] = 0x5A
    assert run("8051", code_mem, 0x8000) == 0x5A

    assert assemble("8051", ["ADD A,R1"], 0x8000)[0] == b"\x29"
    assert assemble("8051", ["ADD A,@R0"], 0x8000)[0] == b"\x26"
    assert assemble("8051", ["ADD A,0x20"], 0x8000)[0] == b"\x25\x20"
    assert assemble("8051", ["INC DPTR"], 0x8000)[0] == b"\xA3"
    assert assemble("8051", ["MUL AB"], 0x8000)[0] == b"\xA4"
    assert assemble("8051", ["MOVC A,@A+DPTR"], 0x8000)[0] == b"\x93"

    dis_mem = bytearray(65536)
    code, _, _ = assemble("8051", [
        "ADD A,R1", "ADD A,@R0", "ADD A,0x20", "SUBB A,#1",
        "INC @R1", "INC DPTR", "CLR C", "RLC A", "MUL AB",
        "DIV AB", "DA A", "XCH A,R0", "XCHD A,@R0",
        "MOVC A,@A+DPTR", "MOVX A,@R0", "MOV B,#5",
        "MOV B,A", "MOV A,B"], 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("8051", dis_mem, 0x8000, 18)]
    assert texts == [
        "ADD A,R1", "ADD A,@R0", "ADD A,$20", "SUBB A,#$01",
        "INC @R1", "INC DPTR", "CLR C", "RLC A", "MUL AB",
        "DIV AB", "DA A", "XCH A,R0", "XCHD A,@R0",
        "MOVC A,@A+DPTR", "MOVX A,@R0", "MOV B,#$05",
        "MOV B,A", "MOV A,B"]


def test_avr_word_io_lpm_and_jump_forms():
    def avr(lines):
        return execute("AVR", lines + ["RET"])[1]

    assert avr(["LDI R24,#0xFF", "LDI R25,#0", "ADIW R24,1",
                "MOV R24,R25"]) == 1
    assert avr(["LDI R24,#1", "LDI R25,#0", "SBIW R24,2",
                "MOV R24,R25"]) == 0xFF
    assert avr(["LDI R24,#0x7F", "OUT 0x3F,R24",
                "IN R24,0x3F"]) == 0x7F

    code_mem = bytearray(65536)
    code, _, _ = assemble("AVR", [
        "LDI R30,#0x10", "LDI R31,#0x80", "LPM R24,Z", "RET"], 0x8000)
    code_mem[0x8000:0x8000 + len(code)] = code
    code_mem[0x8010] = 0xAA
    assert run("AVR", code_mem, 0x8000) == 0xAA

    mem, result, _ = execute("AVR", [
        "LDI R24,#5", "JMP target", "RET",
        "target:", "LDI R24,#7", "RET"])
    assert result == 7
    mem, result, _ = execute("AVR", [
        "LDI R24,#5", "CALL target", "RET",
        "target:", "LDI R24,#7", "RET"])
    assert result == 7

    assert assemble("AVR", ["ADIW R24,1"], 0x8000)[0] == b"\x01\x96"
    assert assemble("AVR", ["SBIW R26,2"], 0x8000)[0] == b"\x12\x97"
    assert assemble("AVR", ["IN R24,0x3F"], 0x8000)[0] == b"\x8F\xB7"
    assert assemble("AVR", ["OUT 0x3F,R24"], 0x8000)[0] == b"\x8F\xBF"
    assert assemble("AVR", ["LPM"], 0x8000)[0] == b"\xC8\x95"
    assert assemble("AVR", ["IJMP"], 0x8000)[0] == b"\x09\x94"
    assert assemble("AVR", ["ICALL"], 0x8000)[0] == b"\x09\x95"

    dis_mem = bytearray(65536)
    code, _, _ = assemble("AVR", [
        "ADIW R24,1", "SBIW R26,2", "IN R24,0x3F", "OUT 0x3F,R24",
        "LPM", "LPM R24,Z", "LPM R24,Z+", "JMP target",
        "target:", "IJMP", "ICALL"], 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("AVR", dis_mem, 0x8000, 10)]
    assert texts == [
        "ADIW R24,$01", "SBIW R26,$02", "IN R24,$3F",
        "OUT $3F,R24", "LPM", "LPM R24,Z", "LPM R24,Z+",
        "JMP $8012", "IJMP", "ICALL"]


def test_8051_direct_moves_and_jump_forms():
    mem, result, _ = execute("8051", [
        "MOV A,#5", "MOV R0,A", "MOV A,#0", "MOV A,R0", "RET"])
    assert result == 5
    mem, result, _ = execute("8051", [
        "MOV A,#5", "MOV 0x20,A", "MOV R1,#0",
        "MOV R1,0x20", "MOV A,R1", "RET"])
    assert result == 5
    mem, result, _ = execute("8051", [
        "MOV A,#5", "MOV 0x20,A", "MOV R0,#0x21",
        "MOV @R0,0x20", "MOV A,@R0", "RET"])
    assert result == 5
    mem, result, _ = execute("8051", [
        "MOV A,#5", "MOV 0x20,A", "MOV 0x21,0x20",
        "MOV A,0x21", "RET"])
    assert result == 5

    mem, result, _ = execute("8051", [
        "AJMP target", "MOV A,#1", "RET",
        "target:", "MOV A,#2", "RET"])
    assert result == 2
    mem, result, _ = execute("8051", [
        "ACALL target", "RET", "target:", "MOV A,#3", "RET"])
    assert result == 3

    mem, result, _ = execute("8051", [
        "MOV 0x20,#2", "DJNZ 0x20,done",
        "MOV A,#1", "RET", "done:", "MOV A,#2", "RET"])
    assert result == 2
    mem, result, _ = execute("8051", [
        "MOV A,#1", "CJNE A,#2,not_eq",
        "MOV A,#3", "RET", "not_eq:", "MOV A,#4", "RET"])
    assert result == 4
    mem, result, _ = execute("8051", [
        "MOV 0x20,#1", "MOV A,#1", "CJNE A,0x20,not_eq",
        "MOV A,#3", "RET", "not_eq:", "MOV A,#4", "RET"])
    assert result == 3
    mem, result, _ = execute("8051", [
        "MOV R0,#5", "CJNE R0,#6,not_eq",
        "MOV A,#3", "RET", "not_eq:", "MOV A,#4", "RET"])
    assert result == 4
    mem, result, _ = execute("8051", [
        "MOV R0,#0x20", "MOV @R0,#5", "CJNE @R0,#6,not_eq",
        "MOV A,#3", "RET", "not_eq:", "MOV A,#4", "RET"])
    assert result == 4

    assert assemble("8051", ["MOV R0,A"], 0x8000)[0] == b"\xF8"
    assert assemble("8051", ["MOV A,R0"], 0x8000)[0] == b"\xE8"
    assert assemble("8051", ["MOV 0x20,R1"], 0x8000)[0] == b"\x89\x20"
    assert assemble("8051", ["MOV R1,0x20"], 0x8000)[0] == b"\xA9\x20"
    assert assemble("8051", ["MOV 0x20,0x21"], 0x8000)[0] == b"\x85\x21\x20"
    assert assemble("8051", ["AJMP 0x8123"], 0x8000)[0] == b"\x21\x23"
    assert assemble("8051", ["ACALL 0x8123"], 0x8000)[0] == b"\x31\x23"
    assert assemble("8051", ["CJNE A,0x20,0x8000"], 0x8000)[0] == \
        b"\xB5\x20\xFD"
    assert assemble("8051", ["DJNZ 0x20,0x8000"], 0x8000)[0] == \
        b"\xD5\x20\xFD"

    dis_mem = bytearray(65536)
    code, _, _ = assemble("8051", [
        "MOV R0,A", "MOV A,R0", "MOV 0x20,R1", "MOV 0x20,@R0",
        "MOV R1,0x20", "MOV @R0,0x20", "MOV 0x20,0x21",
        "AJMP 0x8123", "ACALL 0x8123", "CJNE A,0x20,0x8000",
        "CJNE @R0,#5,0x8000", "CJNE R1,#5,0x8000",
        "DJNZ 0x20,0x8000"], 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("8051", dis_mem, 0x8000, 13)]
    assert texts == [
        "MOV R0,A", "MOV A,R0", "MOV $20,R1", "MOV $20,@R0",
        "MOV R1,$20", "MOV @R0,$20", "MOV $20,$21",
        "AJMP $8123", "ACALL $8123", "CJNE A,$20,$8000",
        "CJNE @R0,#$05,$8000", "CJNE R1,#$05,$8000",
        "DJNZ $20,$8000"]


def test_avr_pointer_modes_and_movw():
    mem, result, _ = execute("AVR", [
        "LDI R26,#0x00", "LDI R27,#0x01", "LDI R24,#0x42",
        "ST X,R24", "LDI R24,#0", "LD R24,X", "RET"])
    assert result == 0x42

    mem, result, _ = execute("AVR", [
        "LDI R26,#0x00", "LDI R27,#0x01", "LDI R24,#0x42",
        "ST X+,R24", "MOV R24,R26", "RET"])
    assert result == 1

    mem, result, _ = execute("AVR", [
        "LDI R26,#0x00", "LDI R27,#0x01", "LDI R24,#0x42",
        "ST X,R24", "LDI R26,#0x01", "LDI R27,#0x01",
        "LD R24,-X", "RET"])
    assert result == 0x42

    mem, result, _ = execute("AVR", [
        "LDI R28,#0x00", "LDI R29,#0x01", "LDI R24,#0x55",
        "ST Y,R24", "LDI R24,#0", "LD R24,Y", "RET"])
    assert result == 0x55
    mem, result, _ = execute("AVR", [
        "LDI R30,#0x00", "LDI R31,#0x01", "LDI R24,#0x66",
        "ST Z,R24", "LDI R24,#0", "LD R24,Z", "RET"])
    assert result == 0x66

    mem, result, _ = execute("AVR", [
        "LDI R24,#0x12", "LDI R25,#0x34",
        "MOVW R26,R24", "MOV R24,R26", "RET"])
    assert result == 0x12

    assert assemble("AVR", ["LD R24,X"], 0x8000)[0] == b"\x8C\x91"
    assert assemble("AVR", ["LD R24,X+"], 0x8000)[0] == b"\x8D\x91"
    assert assemble("AVR", ["LD R24,-X"], 0x8000)[0] == b"\x8E\x91"
    assert assemble("AVR", ["LD R24,Y"], 0x8000)[0] == b"\x88\x81"
    assert assemble("AVR", ["LD R24,Z"], 0x8000)[0] == b"\x80\x81"
    assert assemble("AVR", ["ST X+,R24"], 0x8000)[0] == b"\x8D\x93"
    assert assemble("AVR", ["MOVW R24,R26"], 0x8000)[0] == b"\xCD\x01"

    dis_mem = bytearray(65536)
    lines = [
        "LD R24,X", "LD R24,X+", "LD R24,-X",
        "LD R24,Y", "LD R24,Y+", "LD R24,-Y",
        "LD R24,Z", "LD R24,Z+", "LD R24,-Z",
        "ST X,R24", "ST X+,R24", "ST -X,R24",
        "ST Y,R24", "ST Y+,R24", "ST -Y,R24",
        "ST Z,R24", "ST Z+,R24", "ST -Z,R24",
        "MOVW R24,R26"]
    code, _, _ = assemble("AVR", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("AVR", dis_mem, 0x8000, 19)]
    assert texts == lines


def test_8051_bit_addressed_operations():
    mem, result, _ = execute("8051", [
        "SETB 0x20", "MOV C,0x20", "JC yes",
        "MOV A,#1", "RET", "yes:", "MOV A,#2", "RET"])
    assert result == 2

    mem, result, _ = execute("8051", [
        "CLR 0x20", "CPL 0x20", "MOV C,0x20", "JC yes",
        "MOV A,#1", "RET", "yes:", "MOV A,#2", "RET"])
    assert result == 2

    mem, result, _ = execute("8051", [
        "SETB 0x20", "JBC 0x20,yes",
        "MOV A,#1", "RET", "yes:", "MOV A,#2", "RET"])
    assert result == 2

    mem, result, _ = execute("8051", [
        "SETB 0x20", "CLR C", "ANL C,0x20", "JC yes",
        "MOV A,#1", "RET", "yes:", "MOV A,#2", "RET"])
    assert result == 1

    mem, result, _ = execute("8051", [
        "CLR 0x20", "SETB C", "ANL C,/0x20", "JC yes",
        "MOV A,#1", "RET", "yes:", "MOV A,#2", "RET"])
    assert result == 2

    mem, result, _ = execute("8051", [
        "CLR 0x20", "CLR C", "ORL C,0x20", "JNC yes",
        "MOV A,#1", "RET", "yes:", "MOV A,#2", "RET"])
    assert result == 2

    mem, result, _ = execute("8051", [
        "SETB C", "MOV 0x20,C", "CLR C",
        "MOV C,0x20", "JC yes", "MOV A,#1",
        "RET", "yes:", "MOV A,#2", "RET"])
    assert result == 2

    assert assemble("8051", ["SETB 0x20"], 0x8000)[0] == b"\xD2\x20"
    assert assemble("8051", ["CLR 0x07"], 0x8000)[0] == b"\xC2\x07"
    assert assemble("8051", ["CPL 0x00"], 0x8000)[0] == b"\xB2\x00"
    assert assemble("8051", ["MOV C,0x20"], 0x8000)[0] == b"\xA2\x20"
    assert assemble("8051", ["MOV 0x20,C"], 0x8000)[0] == b"\x92\x20"
    assert assemble("8051", ["ANL C,0x20"], 0x8000)[0] == b"\x82\x20"
    assert assemble("8051", ["ANL C,/0x20"], 0x8000)[0] == b"\xB0\x20"
    assert assemble("8051", ["ORL C,0x20"], 0x8000)[0] == b"\x72\x20"
    assert assemble("8051", ["ORL C,/0x20"], 0x8000)[0] == b"\xA0\x20"
    assert assemble("8051", ["JB 0x20,0x8000"], 0x8000)[0] == \
        b"\x20\x20\xFD"
    assert assemble("8051", ["JNB 0x20,0x8000"], 0x8000)[0] == \
        b"\x30\x20\xFD"
    assert assemble("8051", ["JBC 0x20,0x8000"], 0x8000)[0] == \
        b"\x10\x20\xFD"

    dis_mem = bytearray(65536)
    lines = [
        "SETB 0x20", "CLR 0x07", "CPL 0x00", "MOV C,0x20",
        "MOV 0x20,C", "ANL C,0x20", "ANL C,/0x20",
        "ORL C,0x20", "ORL C,/0x20",
        "JB 0x20,0x8000", "JNB 0x20,0x8000", "JBC 0x20,0x8000"]
    code, _, _ = assemble("8051", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("8051", dis_mem, 0x8000, 12)]
    assert texts == [
        "SETB $20", "CLR $07", "CPL $00", "MOV C,$20",
        "MOV $20,C", "ANL C,$20", "ANL C,/$20",
        "ORL C,$20", "ORL C,/$20",
        "JB $20,$8000", "JNB $20,$8000", "JBC $20,$8000"]


def test_sh2_displacement_and_pc_relative_movl():
    mem, result, _ = execute("SH2", [
        "MOV #16,R1", "MOV.L @(4,R1),R2", "MOV R2,R0", "RTS"])
    assert result == 0  # data is supplied below

    mem = bytearray(65536)
    lines = ["MOV #16,R1", "MOV.L @(4,R1),R2", "MOV R2,R0", "RTS"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x14:0x18] = (0x12345678).to_bytes(4, "little")
    assert run("SH2", mem, 0x8000) == 0x12345678

    mem = bytearray(65536)
    lines = [
        "MOV #16,R1", "MOV #0x34,R2", "MOV.L R2,@(8,R1)",
        "MOV.L @(8,R1),R3", "MOV R3,R0", "RTS"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    assert run("SH2", mem, 0x8000) == 0x34
    assert mem[0x18:0x1C] == b"\x34\x00\x00\x00"

    mem = bytearray(65536)
    lines = ["MOV.L @(4,PC),R0", "RTS", "NOP", "NOP"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x8008:0x800C] = (0x55).to_bytes(4, "little")
    assert run("SH2", mem, 0x8000) == 0x55

    assert assemble("SH2", ["MOV.L @(4,R1),R2"], 0x8000)[0] == \
        b"\x11\x52"
    assert assemble("SH2", ["MOV.L R2,@(8,R3)"], 0x8000)[0] == \
        b"\x22\x13"
    assert assemble("SH2", ["MOV.L @(12,PC),R4"], 0x8000)[0] == \
        b"\x03\xD4"

    dis_mem = bytearray(65536)
    lines = [
        "MOV.L @(4,R1),R2", "MOV.L R2,@(8,R3)",
        "MOV.L @(12,PC),R4", "MOV.L @R1,R2", "MOV.L R2,@R3"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("SH2", dis_mem, 0x8000, 5)]
    assert texts == [
        "MOV.L @(4,R1),R2", "MOV.L R2,@(8,R3)",
        "MOV.L @($8014,PC),R4", "MOV.L @R1,R2", "MOV.L R2,@R3"]


def test_sh2_byte_word_displacement_mova_and_pc_word():
    mem = bytearray(65536)
    lines = [
        "MOV #16,R4", "MOV #0x55,R0", "MOV.B R0,@(1,R4)",
        "MOV.B @(1,R4),R0", "RTS"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    assert run("SH2", mem, 0x8000) == 0x55
    assert mem[0x11] == 0x55

    mem = bytearray(65536)
    lines = [
        "MOV #16,R4", "MOV #0x34,R0", "MOV.W R0,@(2,R4)",
        "MOV.W @(2,R4),R0", "RTS"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    assert run("SH2", mem, 0x8000) == 0x34
    assert mem[0x12:0x14] == b"\x34\x00"

    mem = bytearray(65536)
    lines = ["MOV #16,R4", "MOV.B @(0,R4),R0", "RTS"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x10] = 0xF0
    assert run("SH2", mem, 0x8000) == 0xFFFFFFF0

    mem = bytearray(65536)
    lines = ["MOVA @(4,PC),R0", "RTS", "NOP", "NOP"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    assert run("SH2", mem, 0x8000) == 0x8008

    mem = bytearray(65536)
    lines = ["MOV.W @(2,PC),R0", "RTS"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x8006:0x8008] = (0x1234).to_bytes(2, "little")
    assert run("SH2", mem, 0x8000) == 0x1234

    assert assemble("SH2", ["MOV.B R0,@(1,R4)"], 0x8000)[0] == \
        b"\x41\x80"
    assert assemble("SH2", ["MOV.B @(1,R4),R0"], 0x8000)[0] == \
        b"\x41\x84"
    assert assemble("SH2", ["MOV.W R0,@(2,R4)"], 0x8000)[0] == \
        b"\x41\x81"
    assert assemble("SH2", ["MOV.W @(2,R4),R0"], 0x8000)[0] == \
        b"\x41\x85"
    assert assemble("SH2", ["MOV.W @(2,PC),R3"], 0x8000)[0] == \
        b"\x01\x93"
    assert assemble("SH2", ["MOVA @(4,PC),R0"], 0x8000)[0] == \
        b"\x01\xC7"

    dis_mem = bytearray(65536)
    lines = [
        "MOV.B R0,@(1,R4)", "MOV.B @(1,R4),R0",
        "MOV.W R0,@(2,R4)", "MOV.W @(2,R4),R0",
        "MOV.W @(2,PC),R3", "MOVA @(4,PC),R0"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("SH2", dis_mem, 0x8000, 6)]
    assert texts == [
        "MOV.B R0,@(1,R4)", "MOV.B @(1,R4),R0",
        "MOV.W R0,@(2,R4)", "MOV.W @(2,R4),R0",
        "MOV.W @($800E,PC),R3", "MOVA @($8010,PC),R0"]


def test_sh2_postincrement_predecrement_and_indexed_moves():
    mem = bytearray(65536)
    lines = ["MOV #16,R1", "MOV.B @R1+,R0", "MOV R1,R0", "RTS"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    assert run("SH2", mem, 0x8000) == 17

    mem = bytearray(65536)
    lines = ["MOV #16,R1", "MOV.B @R1+,R0", "RTS"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x10] = 0x55
    assert run("SH2", mem, 0x8000) == 0x55

    mem = bytearray(65536)
    lines = ["MOV #18,R3", "MOV #0x34,R2", "MOV.B R2,@-R3",
             "MOV R3,R0", "RTS"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    assert run("SH2", mem, 0x8000) == 17
    assert mem[0x11] == 0x34

    mem = bytearray(65536)
    lines = ["MOV #1,R0", "MOV #16,R1", "MOV.B @(R0,R1),R2",
             "MOV R2,R0", "RTS"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x11] = 0x66
    assert run("SH2", mem, 0x8000) == 0x66

    mem = bytearray(65536)
    lines = ["MOV #1,R0", "MOV #16,R3", "MOV #0x77,R2",
             "MOV.B R2,@(R0,R3)", "RTS"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    run("SH2", mem, 0x8000)
    assert mem[0x11] == 0x77

    mem = bytearray(65536)
    lines = ["MOV #16,R1", "MOV.L @R1+,R2", "MOV R1,R0", "RTS"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    assert run("SH2", mem, 0x8000) == 20

    assert assemble("SH2", ["MOV.B @R1+,R2"], 0x8000)[0] == \
        b"\x14\x62"
    assert assemble("SH2", ["MOV.W @R1+,R2"], 0x8000)[0] == \
        b"\x15\x62"
    assert assemble("SH2", ["MOV.L @R1+,R2"], 0x8000)[0] == \
        b"\x16\x62"
    assert assemble("SH2", ["MOV.B R2,@-R3"], 0x8000)[0] == \
        b"\x24\x23"
    assert assemble("SH2", ["MOV.L R2,@-R3"], 0x8000)[0] == \
        b"\x26\x23"
    assert assemble("SH2", ["MOV.B @(R0,R1),R2"], 0x8000)[0] == \
        b"\x1C\x02"
    assert assemble("SH2", ["MOV.L @(R0,R1),R2"], 0x8000)[0] == \
        b"\x1E\x02"
    assert assemble("SH2", ["MOV.B R2,@(R0,R3)"], 0x8000)[0] == \
        b"\x24\x03"
    assert assemble("SH2", ["MOV.L R2,@(R0,R3)"], 0x8000)[0] == \
        b"\x26\x03"

    dis_mem = bytearray(65536)
    lines = [
        "MOV.B @R1+,R2", "MOV.W @R1+,R2", "MOV.L @R1+,R2",
        "MOV.B R2,@-R3", "MOV.L R2,@-R3",
        "MOV.B @(R0,R1),R2", "MOV.L @(R0,R1),R2",
        "MOV.B R2,@(R0,R3)", "MOV.L R2,@(R0,R3)"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("SH2", dis_mem, 0x8000, 9)]
    assert texts == lines


def test_sh2_multiply_mac_and_system_registers():
    mem, result, _ = execute("SH2", [
        "MOV #6,R1", "MOV #7,R2", "MUL.L R1,R2",
        "STS MACL,R0", "RTS"])
    assert result == 42

    mem, result, _ = execute("SH2", [
        "MOV #-2,R1", "MOV #3,R2", "MULS.W R1,R2",
        "STS MACL,R0", "RTS"])
    assert result == 0xFFFFFFFA

    mem, result, _ = execute("SH2", [
        "MOV #-1,R1", "MOV #2,R2", "MULU.W R1,R2",
        "STS MACL,R0", "RTS"])
    assert result == 0x1FFFE

    mem, result, _ = execute("SH2", [
        "MOV #0x34,R1", "LDS R1,MACL", "STS MACL,R0", "RTS"])
    assert result == 0x34

    mem, result, _ = execute("SH2", [
        "MOV #0x56,R1", "LDS R1,MACH", "STS MACH,R0", "RTS"])
    assert result == 0x56

    mem, result, _ = execute("SH2", [
        "CLRMAC", "LDS R1,MACL", "STS MACL,R0", "RTS"])
    assert result == 0

    mem, result, _ = execute("SH2", [
        "MOV #0x34,R1", "LDS R1,MACL", "MOV #16,R15",
        "STS.L MACL,@-R15", "LDS.L @R15+,MACL",
        "STS MACL,R0", "RTS"])
    assert result == 0x34

    mem, result, _ = execute("SH2", [
        "MOV #0x56,R1", "LDS R1,MACH", "MOV #16,R15",
        "STS.L MACH,@-R15", "LDS.L @R15+,MACH",
        "STS MACH,R0", "RTS"])
    assert result == 0x56

    assert assemble("SH2", ["CLRMAC"], 0x8000)[0] == b"\x28\x00"
    assert assemble("SH2", ["MUL.L R1,R2"], 0x8000)[0] == b"\x17\x02"
    assert assemble("SH2", ["MULS.W R1,R2"], 0x8000)[0] == b"\x1F\x22"
    assert assemble("SH2", ["MULU.W R1,R2"], 0x8000)[0] == b"\x1E\x22"
    assert assemble("SH2", ["STS MACH,R1"], 0x8000)[0] == b"\x0A\x01"
    assert assemble("SH2", ["STS MACL,R1"], 0x8000)[0] == b"\x1A\x01"
    assert assemble("SH2", ["LDS R1,MACH"], 0x8000)[0] == b"\x0A\x41"
    assert assemble("SH2", ["STS.L MACL,@-R3"], 0x8000)[0] == \
        b"\x12\x43"
    assert assemble("SH2", ["LDS.L @R1+,MACL"], 0x8000)[0] == \
        b"\x16\x41"

    dis_mem = bytearray(65536)
    lines = [
        "CLRMAC", "MUL.L R1,R2", "MULS.W R1,R2", "MULU.W R1,R2",
        "STS MACH,R1", "STS MACL,R1", "STS PR,R1",
        "LDS R1,MACH", "LDS R1,MACL", "LDS R1,PR",
        "STS.L MACH,@-R3", "STS.L MACL,@-R3", "STS.L PR,@-R3",
        "LDS.L @R1+,MACH", "LDS.L @R1+,MACL", "LDS.L @R1+,PR"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("SH2", dis_mem, 0x8000, 16)]
    assert texts == lines


def test_sh2_divide_double_multiply_and_rotate():
    mem, result, _ = execute("SH2", [
        "MOV #-128,R1", "MOV #0,R2", "DIV0S R1,R2", "MOVT R0", "RTS"])
    assert result == 1

    mem, result, _ = execute("SH2", ["SETT", "DIV0U", "MOVT R0", "RTS"])
    assert result == 0

    mem, result, _ = execute("SH2", [
        "MOV #6,R2", "MOV #2,R1", "CLRT", "DIV1 R1,R2",
        "MOV R2,R0", "RTS"])
    assert result == 10

    mem, result, _ = execute("SH2", [
        "MOV #6,R2", "MOV #2,R1", "CLRT", "DIV1 R1,R2",
        "MOVT R0", "RTS"])
    assert result == 1

    mem = bytearray(65536)
    lines = ["MOV.L @(124,PC),R0", "MOV.L @(128,PC),R1"]
    lines += ["SHLL R0"] * 16
    lines += (["DIV0U"] + ["DIV1 R0,R1"] * 16 +
              ["ROTCL R1", "MOV R1,R0", "RTS"])
    code, _, _ = assemble("SH2", lines, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x8080:0x8084] = (0x100).to_bytes(4, "little")
    mem[0x8084:0x8088] = (0x12345).to_bytes(4, "little")
    assert run("SH2", mem, 0x8000) & 0xFFFF == 0x123

    mem, result, _ = execute("SH2", [
        "MOV #-2,R1", "MOV #3,R2", "DMULS.L R1,R2",
        "STS MACL,R0", "RTS"])
    assert result == 0xFFFFFFFA

    mem, result, _ = execute("SH2", [
        "MOV #-2,R1", "MOV #3,R2", "DMULS.L R1,R2",
        "STS MACH,R0", "RTS"])
    assert result == 0xFFFFFFFF

    mem, result, _ = execute("SH2", [
        "MOV #-1,R1", "MOV #2,R2", "DMULU.L R1,R2",
        "STS MACL,R0", "RTS"])
    assert result == 0xFFFFFFFE

    mem, result, _ = execute("SH2", [
        "MOV #-1,R1", "MOV #2,R2", "DMULU.L R1,R2",
        "STS MACH,R0", "RTS"])
    assert result == 1

    mem, result, _ = execute("SH2", ["SLEEP", "MOV #7,R0", "RTS"])
    assert result == 7

    mem, result, _ = execute("SH2", [
        "SETT", "ROTCL R1", "MOVT R0", "RTS"])
    assert result == 0

    mem, result, _ = execute("SH2", [
        "SETT", "ROTCR R1", "MOV R1,R0", "RTS"])
    assert result == 0x80000000

    assert assemble("SH2", ["DIV0U"], 0x8000)[0] == b"\x19\x00"
    assert assemble("SH2", ["DIV0S R1,R2"], 0x8000)[0] == b"\x17\x22"
    assert assemble("SH2", ["DIV1 R1,R2"], 0x8000)[0] == b"\x14\x32"
    assert assemble("SH2", ["DMULS.L R1,R2"], 0x8000)[0] == b"\x1D\x32"
    assert assemble("SH2", ["DMULU.L R1,R2"], 0x8000)[0] == b"\x15\x32"
    assert assemble("SH2", ["SLEEP"], 0x8000)[0] == b"\x1B\x00"
    assert assemble("SH2", ["ROTCL R1"], 0x8000)[0] == b"\x24\x41"
    assert assemble("SH2", ["ROTCR R2"], 0x8000)[0] == b"\x25\x42"

    dis_mem = bytearray(65536)
    lines = [
        "DIV0U", "DIV0S R1,R2", "DIV1 R1,R2", "DMULS.L R1,R2",
        "DMULU.L R1,R2", "ROTCL R1", "ROTCR R2", "SLEEP"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("SH2", dis_mem, 0x8000, 8)]
    assert texts == lines


def test_sh2_gbr_transfers_system_registers_and_tas():
    mem, result, _ = execute("SH2", [
        "MOV #0x40,R1", "LDC R1,GBR",
        "MOV #0x55,R0", "MOV.B R0,@(3,GBR)",
        "MOV.B @(3,GBR),R0", "RTS"])
    assert result == 0x55
    assert mem[0x43] == 0x55

    mem, result, _ = execute("SH2", [
        "MOV #0x40,R1", "LDC R1,GBR",
        "MOV #0x34,R0", "MOV.W R0,@(4,GBR)",
        "MOV.W @(4,GBR),R0", "RTS"])
    assert result == 0x34
    assert mem[0x44:0x46] == b"\x34\x00"

    mem, result, _ = execute("SH2", [
        "MOV #0x40,R1", "LDC R1,GBR",
        "MOV #0x34,R0", "MOV.L R0,@(8,GBR)",
        "MOV.L @(8,GBR),R0", "RTS"])
    assert result == 0x34
    assert mem[0x48:0x4C] == b"\x34\x00\x00\x00"

    mem, result, _ = execute("SH2", [
        "MOV #0x40,R1", "LDC R1,GBR",
        "MOV #0xF0,R0", "MOV.B R0,@(0,GBR)",
        "MOV.B @(0,GBR),R0", "RTS"])
    assert result == 0xFFFFFFF0

    mem = bytearray(65536)
    code, _, _ = assemble("SH2", [
        "MOV #0x10,R1", "LDC.L @R1+,GBR",
        "MOV.B @(1,GBR),R0", "RTS"], 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x10:0x14] = (0x40).to_bytes(4, "little")
    mem[0x41] = 0x99
    assert run("SH2", mem, 0x8000) == 0xFFFFFF99
    assert mem[0x14:0x18] == b"\x00\x00\x00\x00"

    mem, result, _ = execute("SH2", [
        "MOV #0x40,R1", "LDC R1,GBR", "MOV #0x20,R15",
        "STC.L GBR,@-R15", "MOV #0,R1", "LDC.L @R15+,GBR",
        "STC GBR,R0", "RTS"])
    assert result == 0x40
    assert mem[0x1C:0x20] == b"\x40\x00\x00\x00"

    mem, result, _ = execute("SH2", ["SETS", "STC SR,R0", "RTS"])
    assert result & 2

    mem, result, _ = execute("SH2", [
        "SETS", "CLRS", "STC SR,R0", "RTS"])
    assert not result & 2

    mem, result, _ = execute("SH2", [
        "MOV #1,R1", "LDC R1,SR", "MOVT R0", "RTS"])
    assert result == 1

    mem, result, _ = execute("SH2", [
        "MOV #0x12,R1", "LDC R1,VBR", "STC VBR,R0",
        "LDC R1,SSR", "LDC R1,SPC", "STC SPC,R0", "RTS"])
    assert result == 0x12

    mem, result, _ = execute("SH2", [
        "MOV #0x20,R1", "MOV.B @R1,R0", "TAS.B @R1",
        "MOVT R0", "RTS"])
    assert result == 1
    assert mem[0x20] == 0x80

    mem, result, _ = execute("SH2", [
        "MOV #0x20,R1", "MOV #1,R2", "MOV.B R2,@R1",
        "TAS.B @R1", "MOVT R0", "RTS"])
    assert result == 0
    assert mem[0x20] == 0x81

    assert assemble("SH2", ["MOV.B R0,@(3,GBR)"], 0x8000)[0] == \
        b"\x03\xC0"
    assert assemble("SH2", ["MOV.W R0,@(4,GBR)"], 0x8000)[0] == \
        b"\x02\xC1"
    assert assemble("SH2", ["MOV.L R0,@(8,GBR)"], 0x8000)[0] == \
        b"\x02\xC2"
    assert assemble("SH2", ["MOV.B @(3,GBR),R0"], 0x8000)[0] == \
        b"\x03\xC4"
    assert assemble("SH2", ["MOV.W @(4,GBR),R0"], 0x8000)[0] == \
        b"\x02\xC5"
    assert assemble("SH2", ["MOV.L @(8,GBR),R0"], 0x8000)[0] == \
        b"\x02\xC6"
    assert assemble("SH2", ["LDC R1,GBR"], 0x8000)[0] == b"\x1E\x41"
    assert assemble("SH2", ["LDC.L @R1+,GBR"], 0x8000)[0] == \
        b"\x17\x41"
    assert assemble("SH2", ["STC GBR,R1"], 0x8000)[0] == b"\x12\x01"
    assert assemble("SH2", ["STC.L GBR,@-R1"], 0x8000)[0] == \
        b"\x13\x41"
    assert assemble("SH2", ["LDC R1,SR"], 0x8000)[0] == b"\x0E\x41"
    assert assemble("SH2", ["STC VBR,R1"], 0x8000)[0] == b"\x22\x01"
    assert assemble("SH2", ["SETS"], 0x8000)[0] == b"\x58\x00"
    assert assemble("SH2", ["CLRS"], 0x8000)[0] == b"\x48\x00"
    assert assemble("SH2", ["TAS.B @R1"], 0x8000)[0] == b"\x1B\x41"

    dis_mem = bytearray(65536)
    lines = [
        "MOV.B R0,@(3,GBR)", "MOV.W R0,@(4,GBR)",
        "MOV.L R0,@(8,GBR)", "MOV.B @(3,GBR),R0",
        "MOV.W @(4,GBR),R0", "MOV.L @(8,GBR),R0",
        "LDC R1,GBR", "LDC.L @R1+,GBR", "STC GBR,R1",
        "STC.L GBR,@-R1", "LDC R1,SR", "LDC.L @R1+,SR",
        "STC SR,R1", "STC.L SR,@-R1", "LDC R1,VBR",
        "LDC R1,SSR", "LDC R1,SPC", "STC VBR,R1",
        "STC SSR,R1", "STC SPC,R1", "SETS", "CLRS", "TAS.B @R1"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("SH2", dis_mem, 0x8000, len(lines))]
    assert texts == lines


def test_sh2_multiply_accumulate_and_immediate_sign_extension():
    def run_mac(lines, poke):
        mem = bytearray(65536)
        code, _, _ = assemble("SH2", lines, 0x8000)
        mem[0x8000:0x8000 + len(code)] = code
        poke(mem)
        return run("SH2", mem, 0x8000), mem

    def long_operands(mem):
        mem[0x30:0x34] = (3).to_bytes(4, "little")
        mem[0x40:0x44] = (4).to_bytes(4, "little")

    result, mem = run_mac([
        "MOV #0x30,R1", "MOV #0x40,R2", "MAC.L @R1+,@R2+",
        "STS MACL,R0", "RTS"], long_operands)
    assert result == 12

    result, _ = run_mac([
        "MOV #0x30,R1", "MOV #0x40,R2", "MAC.L @R1+,@R2+",
        "MOV R1,R0", "RTS"], long_operands)
    assert result == 0x34

    result, _ = run_mac([
        "MOV #10,R3", "LDS R3,MACL", "MOV #0x30,R1",
        "MOV #0x40,R2", "MAC.L @R1+,@R2+", "STS MACL,R0", "RTS"],
        long_operands)
    assert result == 22

    def negative_long(mem):
        mem[0x30:0x34] = (-2 & 0xFFFFFFFF).to_bytes(4, "little")
        mem[0x40:0x44] = (3).to_bytes(4, "little")

    result, _ = run_mac([
        "MOV #0x30,R1", "MOV #0x40,R2", "MAC.L @R1+,@R2+",
        "STS MACL,R0", "RTS"], negative_long)
    assert result == 0xFFFFFFFA

    result, _ = run_mac([
        "MOV #0x30,R1", "MOV #0x40,R2", "MAC.L @R1+,@R2+",
        "STS MACH,R0", "RTS"], negative_long)
    assert result == 0xFFFFFFFF

    def negative_word(mem):
        mem[0x30:0x32] = (-2 & 0xFFFF).to_bytes(2, "little")
        mem[0x40:0x42] = (3).to_bytes(2, "little")

    result, _ = run_mac([
        "MOV #0x30,R1", "MOV #0x40,R2", "MAC.W @R1+,@R2+",
        "STS MACL,R0", "RTS"], negative_word)
    assert result == 0xFFFFFFFA

    result, _ = run_mac([
        "MOV #0x30,R1", "MOV #0x40,R2", "MAC.W @R1+,@R2+",
        "STS MACH,R0", "RTS"], negative_word)
    assert result == 0xFFFFFFFF

    def small_word(mem):
        mem[0x30:0x32] = (2).to_bytes(2, "little")
        mem[0x40:0x42] = (3).to_bytes(2, "little")

    result, _ = run_mac([
        "MOV #10,R3", "LDS R3,MACL", "MOV #0x30,R1",
        "MOV #0x40,R2", "MAC.W @R1+,@R2+", "STS MACL,R0", "RTS"],
        small_word)
    assert result == 16

    def one_word(mem):
        mem[0x30:0x32] = (1).to_bytes(2, "little")
        mem[0x40:0x42] = (1).to_bytes(2, "little")

    result, _ = run_mac(
        ["MOV #1,R3"] + ["SHLL R3"] * 31 + [
            "ADD R3,#-1", "LDS R3,MACL", "SETS", "MOV #0x30,R1",
            "MOV #0x40,R2", "MAC.W @R1+,@R2+", "STS MACL,R0", "RTS"],
        one_word)
    assert result == 0x7FFFFFFF

    def minus_one_word(mem):
        mem[0x30:0x32] = (1).to_bytes(2, "little")
        mem[0x40:0x42] = (0xFFFF).to_bytes(2, "little")

    result, _ = run_mac(
        ["MOV #1,R3"] + ["SHLL R3"] * 31 + [
            "LDS R3,MACL", "SETS", "MOV #0x30,R1",
            "MOV #0x40,R2", "MAC.W @R1+,@R2+", "STS MACL,R0", "RTS"],
        minus_one_word)
    assert result == 0x80000000

    result, _ = run_mac(
        ["MOV #1,R3"] + ["SHLL R3"] * 31 + [
            "ADD R3,#-1", "LDS R3,MACL", "MOV #0x30,R1",
            "MOV #0x40,R2", "MAC.W @R1+,@R2+", "STS MACL,R0", "RTS"],
        one_word)
    assert result == 0x80000000

    mem, result, _ = execute("SH2", [
        "MOV #5,R0", "ADD R0,#-1", "RTS"])
    assert result == 4

    assert assemble("SH2", ["MAC.L @R1+,@R2+"], 0x8000)[0] == \
        b"\x1F\x02"
    assert assemble("SH2", ["MAC.W @R3+,@R4+"], 0x8000)[0] == \
        b"\x3F\x44"

    dis_mem = bytearray(65536)
    lines = ["MAC.L @R1+,@R2+", "MAC.W @R3+,@R4+"]
    code, _, _ = assemble("SH2", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("SH2", dis_mem, 0x8000, 2)]
    assert texts == lines


def test_6502_official_completion_decimal_flags_and_addressing():
    mem, result, _ = execute("6502", [
        "SED", "LDA #$19", "CLC", "ADC #$01", "STA $1000",
        "LDA #$20", "SEC", "SBC #$01", "STA $1001",
        "CLD", "LDA #$0F", "CLC", "ADC #$01", "RTS"])
    assert mem[0x1000] == 0x20
    assert mem[0x1001] == 0x19
    assert result == 0x10

    mem, result, _ = execute("6502", [
        "SEI", "PHP", "PLA", "STA $1000",
        "CLI", "PHP", "PLA", "STA $1001",
        "SED", "PHP", "PLA", "STA $1002",
        "CLD", "TSX", "TXA", "RTS"])
    assert mem[0x1000] & 4
    assert not mem[0x1001] & 4
    assert mem[0x1002] & 8
    assert result == 0xFD

    mem, result, _ = execute("6502", [
        "LDA #1", "STA $1000", "LDX #0", "LDA #$41",
        "ADC $1000,X", "STA $1002",
        "LDY #0", "LDA #$01", "ADC $1000,Y", "RTS"])
    assert mem[0x1002] == 0x42
    assert result == 0x02

    mem, result, _ = execute("6502", [
        "LDA #$20", "STA $10", "LDA #0", "STA $11",
        "LDA #$42", "STA $0020",
        "LDX #0", "LDA ($10,X)", "STA $1000",
        "LDA #$20", "STA $10", "LDA #0", "STA $11",
        "LDA #$43", "STA $0021", "LDY #1", "LDA ($10),Y",
        "RTS"])
    assert mem[0x1000] == 0x42
    assert result == 0x43

    mem = bytearray(65536)
    code, _, _ = assemble("6502", ["JMP ($10FF)"], 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x10FF] = 0x00
    mem[0x1000] = 0x90
    code, _, _ = assemble("6502", ["LDA #$99", "RTS"], 0x9000)
    mem[0x9000:0x9000 + len(code)] = code
    assert run("6502", mem, 0x8000) == 0x99

    mem, result, _ = execute("6502", [
        "LDA #$F0", "ANC #$0F", "STA $1000",
        "LDA #$FF", "ALR #$FE", "STA $1001",
        "LDA #$FF", "CLC", "ARR #$FF", "STA $1002",
        "LDA #$0F", "LDX #$0F", "AXS #$05", "TXA", "RTS"])
    assert mem[0x1000] == 0x00
    assert mem[0x1001] == 0x7F
    assert mem[0x1002] == 0x7F
    assert result == 0x0A

    assert assemble("6502", ["ANC #$0F"], 0x8000)[0] == b"\x0B\x0F"
    assert assemble("6502", ["ALR #$FE"], 0x8000)[0] == b"\x4B\xFE"
    assert assemble("6502", ["ARR #$FF"], 0x8000)[0] == b"\x6B\xFF"
    assert assemble("6502", ["AXS #$05"], 0x8000)[0] == b"\xCB\x05"

    dis_mem = bytearray(65536)
    lines = ["ANC #$0F", "ALR #$FE", "ARR #$FF", "AXS #$05"]
    code, _, _ = assemble("6502", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("6502", dis_mem, 0x8000, 4)]
    assert texts == lines


def test_65816_extended_official_instructions_and_addressing():
    mem, result, _ = execute("65816", [
        "LDA #$81", "ASL A", "STA $1000",
        "LDA #$81", "LSR A", "STA $1001",
        "SEC", "LDA #$81", "ROL A", "STA $1002",
        "CLC", "LDA #$81", "ROR A", "STA $1003",
        "LDA #5", "INC A", "DEC A", "STZ $1004",
        "LDA #$0F", "BIT #$10", "BEQ zflag",
        "LDA #0", "BRA done", "zflag: LDA #1", "done: RTS"])
    assert markers(mem, 0x1000, 4) == [0x02, 0x40, 0x03, 0x40]
    assert mem[0x1004] == 0
    assert result == 1

    mem, result, _ = execute("65816", [
        "REP #$30", "LDA #$1234", "PHA", "LDA 1,S", "PLA", "RTS"])
    assert result == 0x1234

    mem, result, _ = execute("65816", [
        "LDA #$42", "STA $001234", "LDA $001234", "RTS"])
    assert result == 0x42

    mem, result, _ = execute("65816", [
        "LDA #$20", "STA $10", "LDA #0", "STA $11",
        "LDA #$42", "STA $0020", "LDA ($10)", "RTS"])
    assert result == 0x42

    mem, result, _ = execute("65816", [
        "REP #$30", "PEA #$1234", "PLA", "RTS"])
    assert result == 0x1234

    mem, result, labels = execute("65816", [
        "REP #$30", "PER target", "PLA", "RTS", "target: NOP"])
    assert result == labels["TARGET"]

    mem, result, _ = execute("65816", [
        "LDA #$20", "STA $10", "LDA #0", "STA $11",
        "REP #$30", "PEI ($10)", "PLA", "RTS"])
    assert result == 0x20

    mem, result, _ = execute("65816", [
        "LDA #$12", "PHA", "PLB", "PHB", "PLA", "RTS"])
    assert result == 0x12

    mem, result, _ = execute("65816", [
        "REP #$30", "LDA #$0040", "TCD", "TDC", "RTS"])
    assert result == 0x40

    mem, result, _ = execute("65816", [
        "REP #$30", "LDA #$01FD", "TCS", "TSC", "RTS"])
    assert result == 0x01FD

    mem, result, _ = execute("65816", [
        "REP #$30", "LDY #$1234", "TXY", "TXA", "RTS"])
    assert result == 0x1234

    mem, result, _ = execute("65816", [
        "REP #$30", "LDX #$1234", "TYX", "TYA", "RTS"])
    assert result == 0x1234

    mem = bytearray(65536)
    code, _, _ = assemble("65816", [
        "REP #$30", "LDX #$0010", "LDY #$0020", "LDA #$0002",
        "MVN $00,$00", "RTS"], 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x10:0x13] = b"ABC"
    run("65816", mem, 0x8000)
    assert mem[0x20:0x23] == b"ABC"

    mem = bytearray(65536)
    code, _, _ = assemble("65816", [
        "REP #$30", "LDX #$0012", "LDY #$0022", "LDA #$0002",
        "MVP $00,$00", "RTS"], 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x10:0x13] = b"XYZ"
    run("65816", mem, 0x8000)
    assert mem[0x20:0x23] == b"XYZ"

    mem = bytearray(65536)
    code, _, _ = assemble("65816", [
        "REP #$30", "LDX #$0000", "JSR ($1000,X)",
        "STA $1002", "RTS"], 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    sub, _, _ = assemble("65816", ["REP #$30", "LDA #$55", "RTS"], 0x8020)
    mem[0x8020:0x8020 + len(sub)] = sub
    mem[0x1000:0x1002] = (0x8020).to_bytes(2, "little")
    assert run("65816", mem, 0x8000) == 0x55
    assert mem[0x1002:0x1004] == b"\x55\x00"

    mem, result, _ = execute("65816", [
        "REP #$30", "SED", "LDA #$0019", "CLC",
        "ADC #$0001", "RTS"])
    assert result == 0x20

    mem, result, _ = execute("65816", [
        "REP #$30", "SED", "LDA #$0020", "SEC",
        "SBC #$0001", "RTS"])
    assert result == 0x19

    assert assemble("65816", ["ASL A"], 0x8000)[0] == b"\x0A"
    assert assemble("65816", ["ASL $10"], 0x8000)[0] == b"\x06\x10"
    assert assemble("65816", ["ASL $10,X"], 0x8000)[0] == b"\x16\x10"
    assert assemble("65816", ["ASL $1000"], 0x8000)[0] == b"\x0E\x00\x10"
    assert assemble("65816", ["ASL $1000,X"], 0x8000)[0] == b"\x1E\x00\x10"
    assert assemble("65816", ["LDA $03,S"], 0x8000)[0] == b"\xA3\x03"
    assert assemble("65816", ["LDA ($03,S),Y"], 0x8000)[0] == \
        b"\xB3\x03"
    assert assemble("65816", ["LDA ($10)"], 0x8000)[0] == b"\xB2\x10"
    assert assemble("65816", ["LDA $123456"], 0x8000)[0] == \
        b"\xAF\x56\x34\x12"
    assert assemble("65816", ["LDA $123456,X"], 0x8000)[0] == \
        b"\xBF\x56\x34\x12"
    assert assemble("65816", ["PEA #$1234"], 0x8000)[0] == b"\xF4\x34\x12"
    assert assemble("65816", ["PEI ($10)"], 0x8000)[0] == b"\xD4\x10"
    assert assemble("65816", ["MVN $12,$34"], 0x8000)[0] == \
        b"\x54\x34\x12"
    assert assemble("65816", ["MVP $12,$34"], 0x8000)[0] == \
        b"\x44\x34\x12"
    assert assemble("65816", ["JSR ($1000,X)"], 0x8000)[0] == \
        b"\xFC\x00\x10"
    assert assemble("65816", ["COP #$12"], 0x8000)[0] == b"\x02\x12"
    assert assemble("65816", ["PHB"], 0x8000)[0] == b"\x8B"
    assert assemble("65816", ["PLB"], 0x8000)[0] == b"\xAB"
    assert assemble("65816", ["PHD"], 0x8000)[0] == b"\x0B"
    assert assemble("65816", ["PLD"], 0x8000)[0] == b"\x2B"
    assert assemble("65816", ["TCD"], 0x8000)[0] == b"\x5B"
    assert assemble("65816", ["TCS"], 0x8000)[0] == b"\x1B"
    assert assemble("65816", ["TDC"], 0x8000)[0] == b"\x7B"
    assert assemble("65816", ["TSC"], 0x8000)[0] == b"\x3B"
    assert assemble("65816", ["TXY"], 0x8000)[0] == b"\x9B"
    assert assemble("65816", ["TYX"], 0x8000)[0] == b"\xBB"
    assert assemble("65816", ["STP"], 0x8000)[0] == b"\xDB"
    assert assemble("65816", ["WAI"], 0x8000)[0] == b"\xCB"

    dis_mem = bytearray(65536)
    lines = [
        "ASL A", "ASL $10", "ASL $10,X", "ASL $1000", "ASL $1000,X",
        "LDA $03,S", "LDA ($03,S),Y", "LDA ($10)", "LDA $123456",
        "LDA $123456,X", "PEA #$1234", "PEI ($10)", "MVN $12,$34",
        "MVP $12,$34", "JSR ($1000,X)", "COP #$12", "PHB", "PLB",
        "PHD", "PLD", "PHK", "TCD", "TCS", "TDC", "TSC", "TXY",
        "TYX", "STP", "WAI"]
    code, _, _ = assemble("65816", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("65816", dis_mem, 0x8000,
                                           len(lines))]
    assert texts == lines


def test_65c02_indirect_bit_ops_and_wai():
    mem, result, _ = execute("65C02", [
        "LDA #$20", "STA $10", "LDA #0", "STA $11",
        "LDA #$42", "STA $0020", "LDA ($10)", "STA $1000",
        "LDA #$FF", "STA $20", "RMB3 $20", "LDA $20", "STA $1001",
        "SMB5 $20", "LDA $20", "STA $1002",
        "LDA #0", "STA $10", "BBR2 $10,set", "LDA #1", "BRA done",
        "set: LDA #2", "done: RTS"])
    assert mem[0x1000] == 0x42
    assert mem[0x1001] == 0xF7
    assert mem[0x1002] == 0xF7
    assert result == 2

    mem, result, _ = execute("65C02", [
        "LDA #0", "STA $10", "BBS2 $10,set", "LDA #1", "BRA done",
        "set: LDA #2", "done: RTS"])
    assert result == 1

    mem, result, _ = execute("65C02", ["LDA #7", "WAI"])
    assert result == 7

    mem, result, _ = execute("65C02", ["LDA #8", "STP"])
    assert result == 8

    assert assemble("65C02", ["LDA ($10)"], 0x8000)[0] == b"\xB2\x10"
    assert assemble("65C02", ["STA ($10)"], 0x8000)[0] == b"\x92\x10"
    assert assemble("65C02", ["BIT $10,X"], 0x8000)[0] == b"\x34\x10"
    assert assemble("65C02", ["RMB3 $10"], 0x8000)[0] == b"\x37\x10"
    assert assemble("65C02", ["SMB5 $20"], 0x8000)[0] == b"\xD7\x20"
    assert assemble("65C02", ["WAI"], 0x8000)[0] == b"\xCB"
    assert assemble("65C02", ["STP"], 0x8000)[0] == b"\xDB"

    dis_mem = bytearray(65536)
    lines = [
        "LDA ($10)", "STA ($10)", "BIT $10,X", "RMB3 $10",
        "SMB5 $20", "BBR2 $10,$8010", "BBS7 $20,$8010",
        "WAI", "STP"]
    code, _, _ = assemble("65C02", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("65C02", dis_mem, 0x8000,
                                           len(lines))]
    assert texts == lines


def test_6502_unstable_unofficial_ops():
    mem, result, _ = execute("6502", [
        "LDX #$FF", "LDA #$FF", "LDY #0", "AHX $1000,Y", "KIL"])
    assert mem[0x1000] == 0x11
    assert result == 0xFF

    mem, result, _ = execute("6502", [
        "LDX #$FF", "LDY #0", "SHX $1000,Y", "KIL"])
    assert mem[0x1000] == 0x11
    assert result == 0

    mem, result, _ = execute("6502", [
        "LDX #0", "LDY #$FF", "SHY $1000,X", "KIL"])
    assert mem[0x1000] == 0x11
    assert result == 0

    mem, result, _ = execute("6502", [
        "LDX #$0F", "LDA #$FF", "LDY #0", "TAS $1000,Y", "KIL"])
    assert mem[0x1000] == 0x01
    assert result == 0xFF

    mem, result, _ = execute("6502", [
        "LDX #$0F", "TXS", "LDA #$F3", "STA $1000",
        "LDY #0", "LAS $1000,Y", "KIL"])
    assert result == 0x03

    mem, result, _ = execute("6502", ["LDA #9", "KIL"])
    assert result == 9

    assert assemble("6502", ["KIL"], 0x8000)[0] == b"\x02"
    assert assemble("6502", ["AHX $1000,Y"], 0x8000)[0] == \
        b"\x9F\x00\x10"
    assert assemble("6502", ["SHX $1000,Y"], 0x8000)[0] == \
        b"\x9E\x00\x10"
    assert assemble("6502", ["SHY $1000,X"], 0x8000)[0] == \
        b"\x9C\x00\x10"
    assert assemble("6502", ["TAS $1000,Y"], 0x8000)[0] == \
        b"\x9B\x00\x10"
    assert assemble("6502", ["LAS $1000,Y"], 0x8000)[0] == \
        b"\xBB\x00\x10"

    dis_mem = bytearray(65536)
    lines = ["KIL", "AHX $1000,Y", "SHX $1000,Y", "SHY $1000,X",
             "TAS $1000,Y", "LAS $1000,Y"]
    code, _, _ = assemble("6502", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("6502", dis_mem, 0x8000, 6)]
    assert texts == lines


def test_65816_wdm_brk_signature_and_xce():
    mem, result, _ = execute("65816", ["LDA #7", "WDM #$5A"])
    assert result == 7

    assert assemble("65816", ["BRK #$12"], 0x8000)[0] == b"\x00\x12"
    assert assemble("65816", ["COP #$12"], 0x8000)[0] == b"\x02\x12"
    assert assemble("65816", ["COP"], 0x8000)[0] == b"\x02\x00"
    assert assemble("65816", ["WDM #$5A"], 0x8000)[0] == b"\x42\x5A"

    mem, result, _ = execute("65816", [
        "SEC", "XCE", "BCC nc", "LDA #0", "BRA done",
        "nc: LDA #1", "done: RTS"])
    assert result == 1

    dis_mem = bytearray(65536)
    code, _, _ = assemble("65816", ["WDM #$5A"], 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    assert disassemble("65816", dis_mem, 0x8000, 1)[0][2] == "WDM #$5A"


def test_65816_full_24bit_banking():
    mem = bytearray(0x1000000)
    code, _, _ = assemble("65816", [
        "LDA #$42", "STA $123456", "LDA $123456", "RTS"], 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    assert run("65816", mem, 0x8000) == 0x42
    assert mem[0x123456] == 0x42

    mem = bytearray(0x1000000)
    code, _, _ = assemble("65816", [
        "LDA #$12", "PHA", "PLB", "LDA #$34", "STA $3456",
        "LDA $3456", "RTS"], 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    assert run("65816", mem, 0x8000) == 0x34
    assert mem[0x123456] == 0x34

    mem = bytearray(0x1000000)
    code, _, _ = assemble("65816", [
        "LDA #$77", "JSL $128000", "LDA $123456", "RTS"], 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    code, _, _ = assemble("65816", [
        "LDA #$12", "PHA", "PLB", "LDA #$77", "STA $3456",
        "RTL"], 0x128000)
    mem[0x128000:0x128000 + len(code)] = code
    assert run("65816", mem, 0x8000) == 0x77
    assert mem[0x123456] == 0x77

    mem = bytearray(0x1000000)
    code, _, _ = assemble("65816", [
        "REP #$30", "LDX #$1000", "LDY #$2000", "LDA #$0002",
        "MVN $02,$03", "RTS"], 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x021000:0x021003] = b"ABC"
    run("65816", mem, 0x8000)
    assert mem[0x032000:0x032003] == b"ABC"

    mem = bytearray(0x1000000)
    code, _, _ = assemble("65816", [
        "REP #$30", "LDX #$1002", "LDY #$2002", "LDA #$0002",
        "MVP $02,$03", "RTS"], 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x021000:0x021003] = b"XYZ"
    run("65816", mem, 0x8000)
    assert mem[0x032000:0x032003] == b"XYZ"

    mem = bytearray(0x1000000)
    lines = ["LDA #$42", "STA $123456", "LDA $123456",
             "JSL $128000", "RTS"]
    code, _, _ = assemble("65816", lines, 0x128000)
    mem[0x128000:0x128000 + len(code)] = code
    texts = [row[2] for row in disassemble("65816", mem, 0x128000,
                                           len(lines))]
    assert texts == lines


def test_65816_vectors_rti_and_emulation_mode():
    def place(mem, lines, addr):
        code, _, _ = assemble("65816", lines, addr)
        mem[addr:addr + len(code)] = code
        return code

    mem = bytearray(65536)
    place(mem, ["LDA #$12", "BRK #$34", "LDA #$99", "RTS"], 0x8000)
    place(mem, ["LDA #$77", "STA $1000", "RTI"], 0x9000)
    mem[0xFFE6:0xFFE8] = (0x9000).to_bytes(2, "little")
    assert run("65816", mem, 0x8000) == 0x99
    assert mem[0x1000] == 0x77

    mem = bytearray(65536)
    place(mem, ["LDA #$12", "COP #$34", "LDA #$99", "RTS"], 0x8000)
    place(mem, ["LDA #$66", "STA $1000", "RTI"], 0x9000)
    mem[0xFFE4:0xFFE6] = (0x9000).to_bytes(2, "little")
    assert run("65816", mem, 0x8000) == 0x99
    assert mem[0x1000] == 0x66

    mem = bytearray(65536)
    place(mem, ["SEC", "XCE", "BRK #$34", "LDA #$99", "RTS"], 0x8000)
    place(mem, ["LDA #$55", "STA $1000", "RTI"], 0x9000)
    mem[0xFFFE:0x10000] = (0x9000).to_bytes(2, "little")
    assert run("65816", mem, 0x8000) == 0x99
    assert mem[0x1000] == 0x55

    mem, result, _ = execute("65816", [
        "SEC", "XCE", "PHP", "PLA", "STA $1000", "RTS"])
    assert mem[0x1000] & 0x30 == 0x30
    assert result == 0x30

    mem, result, _ = execute("65816", [
        "REP #$30", "SEP #$20", "PHP", "PLA", "STA $1000", "RTS"])
    assert mem[0x1000] & 0x20 == 0x20
    assert not mem[0x1000] & 0x10
    assert result & 0x30 == 0x20

    assert assemble("65816", ["BRK"], 0x8000)[0] == b"\x00\x00"
    assert assemble("65816", ["BRK #$12"], 0x8000)[0] == b"\x00\x12"

    dis_mem = bytearray(65536)
    code, _, _ = assemble("65816", ["BRK #$12", "COP #$34"], 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("65816", dis_mem, 0x8000, 2)]
    assert texts == ["BRK #$12", "COP #$34"]


def test_6502_family_interrupt_vectors_and_wai():
    def place(cpu, mem, lines, addr):
        code, _, _ = assemble(cpu, lines, addr)
        mem[addr:addr + len(code)] = code

    mem = bytearray(65536)
    place("6502", mem, [
        "CLI", "LDA #1", "STA $FF00", "NOP", "LDA #$99", "RTS"], 0x8000)
    place("6502", mem, ["LDA #$77", "STA $1000", "RTI"], 0x9000)
    mem[0xFFFE:0x10000] = (0x9000).to_bytes(2, "little")
    assert run("6502", mem, 0x8000) == 0x99
    assert mem[0x1000] == 0x77

    mem = bytearray(65536)
    place("6502", mem, [
        "SEI", "LDA #1", "STA $FF01", "NOP", "LDA #$99", "RTS"], 0x8000)
    place("6502", mem, ["LDA #$88", "STA $1001", "RTI"], 0x9000)
    mem[0xFFFA:0xFFFC] = (0x9000).to_bytes(2, "little")
    assert run("6502", mem, 0x8000) == 0x99
    assert mem[0x1001] == 0x88

    mem = bytearray(65536)
    place("65C02", mem, [
        "SED", "CLI", "LDA #1", "STA $FF00", "NOP",
        "LDA #$99", "RTS"], 0x8000)
    place("65C02", mem, ["PHP", "PLA", "STA $1002", "RTI"], 0x9000)
    mem[0xFFFE:0x10000] = (0x9000).to_bytes(2, "little")
    assert run("65C02", mem, 0x8000) == 0x99
    assert not mem[0x1002] & 0x08

    mem = bytearray(65536)
    place("65C02", mem, [
        "SEI", "LDA #1", "STA $FF00", "WAI", "CLI",
        "LDA #$99", "RTS"], 0x8000)
    place("65C02", mem, ["LDA #$22", "STA $1004", "RTI"], 0x9000)
    mem[0xFFFE:0x10000] = (0x9000).to_bytes(2, "little")
    assert run("65C02", mem, 0x8000) == 0x99
    assert mem[0x1004] == 0x22

    mem = bytearray(65536)
    place("65816", mem, [
        "CLI", "LDA #1", "STA $FF00", "NOP", "LDA #$99", "RTS"], 0x8000)
    place("65816", mem, ["LDA #$66", "STA $1000", "RTI"], 0x9000)
    mem[0xFFEE:0xFFF0] = (0x9000).to_bytes(2, "little")
    assert run("65816", mem, 0x8000) == 0x99
    assert mem[0x1000] == 0x66

    mem = bytearray(65536)
    place("65816", mem, [
        "SEI", "LDA #1", "STA $FF01", "NOP", "LDA #$99", "RTS"], 0x8000)
    place("65816", mem, ["LDA #$44", "STA $1001", "RTI"], 0x9000)
    mem[0xFFEA:0xFFEC] = (0x9000).to_bytes(2, "little")
    assert run("65816", mem, 0x8000) == 0x99
    assert mem[0x1001] == 0x44

    mem = bytearray(65536)
    place("65816", mem, [
        "SEC", "XCE", "CLI", "LDA #1", "STA $FF00", "NOP",
        "LDA #$99", "RTS"], 0x8000)
    place("65816", mem, ["LDA #$55", "STA $1000", "RTI"], 0x9000)
    mem[0xFFFE:0x10000] = (0x9000).to_bytes(2, "little")
    assert run("65816", mem, 0x8000) == 0x99
    assert mem[0x1000] == 0x55

    mem = bytearray(65536)
    place("65816", mem, [
        "SEI", "LDA #1", "STA $FF00", "WAI", "CLI",
        "LDA #$99", "RTS"], 0x8000)
    place("65816", mem, ["LDA #$33", "STA $1003", "RTI"], 0x9000)
    mem[0xFFEE:0xFFF0] = (0x9000).to_bytes(2, "little")
    assert run("65816", mem, 0x8000) == 0x99
    assert mem[0x1003] == 0x33


def test_z80_official_completion_and_flags():
    mem, result, _ = execute("Z80", [
        "LD A,$09", "ADD A,$01", "DAA", "LD ($1000),A", "RET"])
    assert mem[0x1000] == 0x10
    assert result == 0x10

    mem, result, _ = execute("Z80", [
        "LD A,$81", "RLCA", "LD ($1000),A",
        "LD A,$81", "RRCA", "LD ($1001),A",
        "SCF", "LD A,$81", "RLA", "LD ($1002),A",
        "SCF", "LD A,$81", "RRA", "LD ($1003),A", "RET"])
    assert markers(mem, 0x1000, 4) == [0x03, 0xC0, 0x03, 0xC0]

    mem, result, _ = execute("Z80", [
        "LD HL,$1000", "LD BC,$0234", "AND A", "ADC HL,BC",
        "LD A,H", "RET"])
    assert result == 0x12

    mem, result, _ = execute("Z80", [
        "LD HL,$1000", "LD DE,$0234", "SCF", "CCF",
        "SBC HL,DE", "LD A,H", "RET"])
    assert result == 0x0D

    mem, result, _ = execute("Z80", [
        "LD A,I", "LD ($1000),A", "LD I,A", "LD A,R", "RET"])
    assert mem[0x1000] == 0
    assert result == 0

    mem, result, _ = execute("Z80", [
        "LD HL,$1000", "LD A,$34", "LD ($1000),A",
        "LD A,$12", "RRD", "LD A,($1000)", "LD ($1002),A", "RET"])
    assert mem[0x1000] == 0x23
    assert mem[0x1002] == 0x23

    mem, result, _ = execute("Z80", [
        "LD HL,$1000", "LD A,$34", "LD ($1000),A",
        "LD A,$12", "RLD", "LD A,($1000)", "LD ($1002),A", "RET"])
    assert mem[0x1000] == 0x42
    assert mem[0x1002] == 0x42

    mem, result, _ = execute("Z80", [
        "LD IX,$5678", "LD SP,$2000", "LD HL,$1234",
        "LD ($2000),HL", "EX (SP),IX", "LD A,H", "HALT"])
    assert mem[0x2000:0x2002] == b"\x78\x56"
    assert result == 0x12

    mem, result, _ = execute("Z80", ["IN B,(C)", "LD A,B", "RET"])
    assert result == 0xFF

    mem, result, _ = execute("Z80", [
        "LD A,$0F", "ADD A,$01", "PUSH AF", "POP HL",
        "LD A,L", "RET"])
    assert result & 0x10

    mem, result, _ = execute("Z80", [
        "LD A,$00", "SUB A,$01", "PUSH AF", "POP HL",
        "LD A,L", "RET"])
    assert result & 0x12 == 0x12

    mem, result, _ = execute("Z80", [
        "LD BC,$1000", "LD A,$42", "LD (BC),A", "LD A,(BC)",
        "LD ($1002),A", "LD DE,$1003", "LD (DE),A", "LD A,(DE)",
        "RET"])
    assert mem[0x1000] == 0x42
    assert mem[0x1002] == 0x42
    assert result == 0x42

    mem, result, _ = execute("Z80", [
        "LD HL,target", "JP (HL)", "LD A,$00", "RET",
        "target: LD A,$55", "RET"])
    assert result == 0x55

    assert assemble("Z80", ["LD A,(BC)"], 0x8000)[0] == b"\x0A"
    assert assemble("Z80", ["LD (DE),A"], 0x8000)[0] == b"\x12"
    assert assemble("Z80", ["JP (HL)"], 0x8000)[0] == b"\xE9"
    assert assemble("Z80", ["RLCA"], 0x8000)[0] == b"\x07"
    assert assemble("Z80", ["DAA"], 0x8000)[0] == b"\x27"
    assert assemble("Z80", ["ADC HL,BC"], 0x8000)[0] == b"\xED\x4A"
    assert assemble("Z80", ["SBC HL,DE"], 0x8000)[0] == b"\xED\x52"
    assert assemble("Z80", ["LD A,I"], 0x8000)[0] == b"\xED\x57"
    assert assemble("Z80", ["LD I,A"], 0x8000)[0] == b"\xED\x47"
    assert assemble("Z80", ["RRD"], 0x8000)[0] == b"\xED\x67"
    assert assemble("Z80", ["RLD"], 0x8000)[0] == b"\xED\x6F"
    assert assemble("Z80", ["EX (SP),IX"], 0x8000)[0] == b"\xDD\xE3"

    dis_mem = bytearray(65536)
    lines = [
        "RLCA", "RRCA", "RLA", "RRA", "DAA", "LD A,(BC)",
        "LD (DE),A", "ADC HL,BC", "SBC HL,DE", "LD A,I",
        "LD I,A", "RRD", "RLD", "EX (SP),IX", "JP (HL)",
        "LD A,(IX+5)", "LD (IY-3),B", "BIT 2,(IX+3)"]
    code, _, _ = assemble("Z80", lines, 0x8000)
    dis_mem[0x8000:0x8000 + len(code)] = code
    texts = [row[2] for row in disassemble("Z80", dis_mem, 0x8000,
                                           len(lines))]
    assert texts == lines


def test_68000_extended_instructions_and_indexed_addressing():
    mem, result, _ = execute("68000", [
        "MOVEQ #1,D0", "ADDI.L #2,D0", "MOVE.L D0,$1000",
        "MOVEQ #5,D1", "NEG.L D1", "MOVE.L D1,$1004",
        "MOVEQ #6,D2", "MOVEQ #7,D3", "MULU D3,D2", "MOVE.L D2,$1008",
        "MOVE.L #100,D4", "MOVEQ #7,D5", "DIVU D5,D4",
        "MOVE.L D4,$100C", "MOVE.L D4,D0", "RTS"])
    assert mem[0x1000:0x1004] == b"\x00\x00\x00\x03"
    assert mem[0x1004:0x1008] == b"\xFF\xFF\xFF\xFB"
    assert mem[0x1008:0x100C] == b"\x00\x00\x00\x2A"
    assert mem[0x100C:0x1010] == b"\x00\x02\x00\x0E"
    assert result == 0x0002000E

    mem, result, _ = execute("68000", [
        "MOVEQ #1,D0", "ASL.L #4,D0",
        "MOVE.L #$FFFFFFF0,D1", "ASR.L #4,D1",
        "MOVEQ #15,D2", "BCLR #3,D2",
        "MOVEQ #0,D3", "BSET #3,D3",
        "MOVEQ #0,D4", "ST D4", "MOVE.L D4,D0", "RTS"])
    assert result == 0xFF

    mem, result, _ = execute("68000", [
        "LINK A6,#-4", "UNLK A6",
        "MOVEA.L #$1000,A0", "PEA (A0)",
        "MOVE.L (A7)+,D0", "RTS"])
    assert result == 0x1000

    mem, result, _ = execute("68000", [
        "MOVEQ #1,D0", "MOVEQ #2,D1", "MOVEQ #3,D2",
        "MOVEA.L #$1000,A0",
        "MOVEM.L D0-D2/A0,-(A7)",
        "MOVEM.L (A7)+,D3-D5/A1",
        "MOVE.L D3,D0", "RTS"])
    assert result == 1

    mem, result, _ = execute("68000", [
        "MOVE.B #$19,D0", "MOVEQ #1,D1", "ABCD D0,D1",
        "MOVE.B D1,D0", "RTS"])
    assert result == 0x20

    mem, result, _ = execute("68000", [
        "MOVE.B #0,$1000", "TAS $1000",
        "MOVE.B $1000,D0", "RTS"])
    assert mem[0x1000] == 0x80
    assert result == 0x80

    mem, result, _ = execute("68000", [
        "MOVEA.L #$1000,A0", "MOVEQ #2,D1",
        "MOVE.W #$1234,2(A0)",
        "MOVE.W (0,A0,D1.W),D0", "RTS"])
    assert result == 0x1234

    mem, result, _ = execute("68000", [
        "MOVEA.L #$1000,A0", "MOVE.L #2,D1",
        "MOVE.W #$5678,2(A0)",
        "MOVE.W (0,A0,D1.L),D0", "RTS"])
    assert result == 0x5678

    assert assemble("68000", ["ADDI.L #1,D0"], 0x8000)[0] == \
        b"\x06\x80\x00\x00\x00\x01"
    assert assemble("68000", ["ADDA.L #1,A0"], 0x8000)[0] == \
        b"\xD1\xFC\x00\x00\x00\x01"
    assert assemble("68000", ["EXG D0,A1"], 0x8000)[0] == b"\xC1\x89"
    assert assemble("68000", ["MULU D1,D0"], 0x8000)[0] == b"\xC0\xC1"
    assert assemble("68000", ["LINK A6,#-4"], 0x8000)[0] == \
        b"\x4E\x56\xFF\xFC"
    assert assemble("68000", ["ASL.L #1,D0"], 0x8000)[0] == b"\xE3\x80"
    assert assemble("68000", ["BTST #3,D0"], 0x8000)[0] == \
        b"\x08\x00\x00\x03"
    assert assemble("68000", ["MOVEM.W D0-D2/A0,-(A7)"], 0x8000)[0] == \
        b"\x48\xA7\xE0\x80"
    assert assemble("68000", ["MOVE.W (0,A0,D1.W),D0"], 0x8000)[0] == \
        b"\x30\x30\x10\x00"

    lines = [
        "ADDI.L #1,D0", "SUBI.W #2,D0", "CMPI.B #3,D0",
        "ADDA.L #1,A0", "CMPA.L A0,A1",
        "NEG.L D0", "NOT.W D0", "SWAP D0", "EXT.L D0",
        "EXG D0,A1", "MULU D1,D0", "DIVS D1,D0",
        "LINK A6,#-4", "UNLK A6", "PEA (A0)",
        "ASL.L #1,D0", "ROR.W (A0)", "BSET D1,(A0)",
        "ST D0", "TAS (A0)", "ABCD D0,D1", "CMPM.W (A0)+,(A1)+",
        "MOVEM.W D0-D2/A0,-(A7)", "MOVEM.L (A0)+,D0-D7"]
    code, _, _ = assemble("68000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("68000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("68000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def test_88000_integer_logical_bitfield_and_load_store():
    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#5", "ADDU R3,R0,#7", "ADDU R4,R2,R3",
        "ADDU R0,R4,#0", "RET"])
    assert result == 12

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#0x0F", "ADDU R3,R0,#0x07",
        "AND R4,R2,R3", "ADDU R0,R4,#0", "RET"])
    assert result == 0x07

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#0x0F", "ADDU R3,R0,#0x10",
        "OR R4,R2,R3", "ADDU R0,R4,#0", "RET"])
    assert result == 0x1F

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#0x1234", "OR.U R2,R2,#0x5678",
        "ADDU R0,R2,#0", "RET"])
    assert result == 0x56781234

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#0x1234", "MASK R3,R2,#0xFF",
        "ADDU R0,R3,#0", "RET"])
    assert result == 0x34

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#0xFFFF", "CLR R3,R2,#8<4",
        "ADDU R0,R3,#0", "RET"])
    assert result == 0xF00F

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#0x0F0", "EXT R3,R2,#8<4",
        "ADDU R0,R3,#0", "RET"])
    assert result == 0x0F

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#0x0F", "MAK R3,R2,#4<8",
        "ADDU R0,R3,#0", "RET"])
    assert result == 0xF00

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#0x81", "ROT R3,R2,#4",
        "ADDU R0,R3,#0", "RET"])
    assert result == 0x10000008

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#0x80", "FF1 R3,R2",
        "ADDU R0,R3,#0", "RET"])
    assert result == 0x18

    mem, result, _ = execute("88000", [
        "ADDU R10,R0,#0x1000", "ADDU R2,R0,#0x1234",
        "ST.H R2,0(R10)", "LD.H R0,0(R10)", "RET"])
    assert mem[0x1000:0x1002] == b"\x12\x34"
    assert result == 0x1234

    mem, result, _ = execute("88000", [
        "ADDU R10,R0,#0x1000", "ADDU R2,R0,#0x1234",
        "ST.B R2,0(R10)", "LD.B R0,0(R10)", "RET"])
    assert mem[0x1000] == 0x34
    assert result == 0x34

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#8", "BB1 3,R2,done",
        "ADDU R0,R0,#9", "BRA end",
        "done: ADDU R0,R0,#1", "end: RET"])
    assert result == 1

    assert assemble("88000", ["ADD R1,R0,#5"], 0x8000)[0] == \
        b"\x70\x20\x00\x05"
    assert assemble("88000", ["OR.U R2,R2,#0x5678"], 0x8000)[0] == \
        b"\x5C\x42\x56\x78"
    assert assemble("88000", ["ST.H R2,0(R10)"], 0x8000)[0] == \
        b"\x28\x4A\x00\x00"
    assert assemble("88000", ["CLR R3,R2,#8<4"], 0x8000)[0] == \
        b"\xF0\x62\x81\x04"

    lines = [
        "ADDU R2,R0,#5", "SUBU R3,R2,#1", "MUL R4,R2,#3",
        "DIVU R5,R4,#2", "AND R6,R2,#0x0F", "OR.U R6,R6,#0x1234",
        "MASK R7,R6,#0xFF", "ADDU R3,R2,R4", "SUBU R5,R3,R4",
        "AND R6,R2,R3", "OR R7,R6,R3", "XOR R8,R7,R3",
        "CMP R9,R2,R3", "ADDU.CI R10,R2,R3",
        "CLR R12,R2,#8<4", "SET R13,R2,#4<2",
        "EXT R14,R2,#8<4", "EXTU R15,R2,#8<4",
        "MAK R16,R2,#4<8", "ROT R17,R2,#4",
        "FF0 R18,R2", "FF1 R19,R2", "ST.B R2,0(R10)",
        "ST.H R2,2(R10)", "LD.B R3,0(R10)", "LD.H R4,2(R10)",
        "BR end", "BB1 3,R2,sub", "BEQ R3,sub",
        "sub: NOP", "end: RET"]
    code, _, _ = assemble("88000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("88000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("88000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def _branch_result(cond, a, b):
    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#%d" % a, "ADDU R3,R0,#%d" % b, "CMP R2,R3",
        "%s target" % cond, "ADDU R0,R0,#1", "BRA end",
        "target: ADDU R0,R0,#2", "end: RET"])
    return result


def test_88000_branch_conditions_and_generic_bcnd():
    assert _branch_result("BGT", 5, 3) == 2
    assert _branch_result("BLT", 3, 5) == 2
    assert _branch_result("BGE", 4, 4) == 2
    assert _branch_result("BLE", 5, 5) == 2
    assert _branch_result("BEQ", 4, 4) == 2
    assert _branch_result("BNE", 4, 4) == 1
    assert _branch_result("BNE", 4, 5) == 2

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#1", "BCND NE0,R2,taken",
        "ADDU R0,R0,#1", "BRA done",
        "taken: ADDU R0,R0,#2", "done: RET"])
    assert result == 2

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#8", "BB1 3,R2,taken",
        "ADDU R0,R0,#1", "BRA done",
        "taken: ADDU R0,R0,#2", "done: RET"])
    assert result == 2

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#8", "BB0.N 2,R2,taken",
        "ADDU R0,R0,#1", "BRA done",
        "taken: ADDU R0,R0,#2", "done: RET"])
    assert result == 2

    assert assemble("88000", ["BEQ 0x8010"], 0x8000)[0] == \
        b"\xE8\x40\x00\x04"
    assert assemble("88000", ["BNE 0x8010"], 0x8000)[0] == \
        b"\xE9\xA0\x00\x04"
    assert assemble("88000", ["BLT 0x8010"], 0x8000)[0] == \
        b"\xE9\x80\x00\x04"
    assert assemble("88000", ["BLE 0x8010"], 0x8000)[0] == \
        b"\xE9\xC0\x00\x04"


def test_88000_indexed_scaled_control_and_traps():
    mem, result, _ = execute("88000", [
        "ADDU R10,R0,#0x1000", "ADDU R3,R0,#2",
        "ADDU R2,R0,#0x1234", "ST.W R2,R10,[R3]",
        "LD.W R0,R10,[R3]", "RET"])
    assert result == 0x1234
    assert mem[0x1008:0x100C] == b"\x00\x00\x12\x34"

    mem, result, _ = execute("88000", [
        "ADDU R10,R0,#0x1000", "ADDU R3,R0,#4",
        "ADDU R2,R0,#0x5678", "ST.H R2,R10,R3",
        "LD.H R0,R10,R3", "RET"])
    assert result == 0x5678
    assert mem[0x1004:0x1006] == b"\x56\x78"

    mem, result, _ = execute("88000", [
        "ADDU R10,R0,#0x1000", "ADDU R3,R0,#0",
        "ADDU R2,R0,#0xAB", "ST.B.USR R2,R10,R3",
        "LD.BU.USR R0,R10,R3", "RET"])
    assert result == 0xAB
    assert mem[0x1000] == 0xAB

    mem, result, _ = execute("88000", [
        "ADDU R10,R0,#0x1000", "ADDU R3,R0,#4",
        "LDA R0,R10,[R3]", "RET"])
    assert result == 0x1010

    mem, result, _ = execute("88000", [
        "ADDU R10,R0,#0x1000", "ADDU R2,R0,#0x34",
        "ST.B R2,0(R10)", "ADDU R3,R0,#0x56",
        "XMEM.BU R3,R10,R0", "ADDU R0,R3,R0", "RET"])
    assert result == 0x34
    assert mem[0x1000] == 0x56

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#0x1234", "STCR R2,VBR",
        "LDCR R0,VBR", "RET"])
    assert result == 0x1234

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#0x55", "FSTCR R2,FCR3",
        "FLDCR R0,FCR3", "RET"])
    assert result == 0x55

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#0x11", "ADDU R3,R0,#0x22",
        "STCR R2,CR9", "XCR R3,R3,CR9",
        "LDCR R0,CR9", "RET"])
    assert result == 0x22


def test_88000_signed_multiply_divide_and_trap_vectors():
    mem, result, _ = execute("88000", [
        "SUBU R2,R0,#3", "ADDU R3,R0,#5",
        "MULS R4,R2,R3", "ADDU R0,R4,#0", "RET"])
    assert result == 0xFFFFFFF1

    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#7", "ADDU R3,R0,#2",
        "DIVS R4,R2,R3", "ADDU R0,R4,#0", "RET"])
    assert result == 3

    mem, result, _ = execute("88000", [
        "SUBU R2,R0,#7", "ADDU R3,R0,#2",
        "DIVS R4,R2,R3", "ADDU R0,R4,#0", "RET"])
    assert result == 0xFFFFFFFD

    mem = bytearray(65536)
    main = ["ADDU R2,R0,#0x9000", "STCR R2,VBR", "TB0 3,R0,1",
            "ADDU R0,R0,#7", "RET"]
    code, _, _ = assemble("88000", main, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    handler, _, _ = assemble("88000", ["ADDU R0,R0,#5", "RTE"], 0x9008)
    mem[0x9008:0x9008 + len(handler)] = handler
    assert run("88000", mem, 0x8000) == 12

    mem = bytearray(65536)
    main = ["ADDU R2,R0,#0x9000", "STCR R2,VBR", "ADDU R3,R0,#9",
            "TBND R3,#5", "ADDU R0,R0,#7", "RET"]
    code, _, _ = assemble("88000", main, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    handler, _, _ = assemble("88000", ["ADDU R0,R0,#5", "RTE"], 0x9048)
    mem[0x9048:0x9048 + len(handler)] = handler
    assert run("88000", mem, 0x8000) == 12


def test_88000_extended_disassembly_roundtrip():
    lines = [
        "BEQ 0x8100", "BNE 0x8100", "BLT 0x8100", "BLE 0x8100",
        "BGE 0x8100", "BGT 0x8100", "BCND NE0,R2,0x8100",
        "BEQ.N 0x8100", "BB1.N 3,R2,0x8100",
        "TCND LE0,R2,7", "TB0 3,R1,4", "TB1 3,R1,4",
        "TBND R1,#5", "TBND R1,R2", "RTE", "ILLOP",
        "LDCR R1,VBR", "STCR R2,PSR", "XCR R1,R2,CR3",
        "FLDCR R1,FCR3", "FSTCR R1,FCR3", "FXCR R1,R2,FCR3",
        "XMEM.BU R2,0(R10)", "LD.BU R1,0(R2)", "LD.D R1,0(R2)",
        "ST.B R1,0(R2)", "ST.D R1,0(R2)", "LDA.X R1,R2,[R3]",
        "LD.B R1,R2,[R3]", "LD.D R1,R2,[R3]", "ST.H R1,R2,[R3]",
        "LD.USR R1,R2,R3", "XMEM.USR R1,R2,R3",
        "MULS R1,R2,R3", "MULU R1,R2,R3", "DIVS R1,R2,R3",
        "MULU R1,R2,#5", "DIVS R1,R2,#5",
        "ADD.CI R1,R2,R3", "SUBU.CIO R1,R2,R3",
        "AND.C R1,R2,R3", "MASK.U R1,R2,#0xFF",
    ]
    code, _, _ = assemble("88000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("88000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("88000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def _load_single(reg, value):
    bits = int.from_bytes(struct.pack(">f", value), "big")
    high = (bits >> 16) & 0xFFFF
    low = bits & 0xFFFF
    return ["OR.U R%d,R0,#%d" % (reg, high),
            "ADDU R%d,R%d,#%d" % (reg, reg, low)]


def _load_double(reg, value):
    bits = int.from_bytes(struct.pack(">d", value), "big")
    high = bits >> 32
    low = bits & 0xFFFFFFFF
    return ["OR.U R%d,R0,#%d" % (reg, high >> 16),
            "ADDU R%d,R%d,#%d" % (reg, reg, high & 0xFFFF),
            "OR.U R%d,R0,#%d" % (reg + 1, low >> 16),
            "ADDU R%d,R%d,#%d" % (reg + 1, reg + 1, low & 0xFFFF)]


def test_88000_floating_point_arithmetic_and_compare():
    mem, result, _ = execute("88000",
                             _load_single(2, 1.0) + _load_single(3, 2.0) +
                             ["FADD.SSS R4,R2,R3", "ADDU R0,R4,#0", "RET"])
    assert result == 0x40400000

    mem, result, _ = execute("88000",
                             _load_single(2, 3.0) + _load_single(3, 2.0) +
                             ["FSUB.SSS R4,R2,R3", "ADDU R0,R4,#0", "RET"])
    assert result == 0x3F800000

    mem, result, _ = execute("88000",
                             _load_single(2, 2.0) + _load_single(3, 3.0) +
                             ["FMUL.SSS R4,R2,R3", "ADDU R0,R4,#0", "RET"])
    assert result == 0x40C00000

    mem, result, _ = execute("88000",
                             _load_single(2, 3.0) + _load_single(3, 2.0) +
                             ["FDIV.SSS R4,R2,R3", "ADDU R0,R4,#0", "RET"])
    assert result == 0x3FC00000

    mem, result, _ = execute("88000",
                             _load_double(2, 1.0) + _load_double(4, 2.0) +
                             ["FADD.DDD R6,R2,R4", "ADDU R0,R6,#0", "RET"])
    assert result == 0x40080000

    mem, result, _ = execute("88000",
                             _load_double(2, 3.0) + _load_double(4, 1.0) +
                             ["FSUB.DDD R6,R2,R4", "ADDU R0,R6,#0", "RET"])
    assert result == 0x40000000

    mem, result, _ = execute("88000",
                             _load_double(2, 1.5) + _load_double(4, 2.0) +
                             ["FMUL.DDD R6,R2,R4", "ADDU R0,R6,#0", "RET"])
    assert result == 0x40080000

    mem, result, _ = execute("88000",
                             _load_double(2, 3.0) + _load_double(4, 2.0) +
                             ["FDIV.DDD R6,R2,R4", "ADDU R0,R6,#0", "RET"])
    assert result == 0x3FF80000

    mem, result, _ = execute("88000",
                             _load_single(2, 1.0) + _load_single(3, 2.0) +
                             ["FCMP.SS R4,R2,R3", "ADDU R0,R4,#0", "RET"])
    assert result == 0x66A

    mem, result, _ = execute("88000",
                             _load_double(2, 2.0) + _load_double(4, 2.0) +
                             ["FCMP.DD R6,R2,R4", "ADDU R0,R6,#0", "RET"])
    assert result == 0xAA4


def test_88000_floating_point_conversions_and_roundtrip():
    mem, result, _ = execute("88000", [
        "ADDU R2,R0,#5", "FLT.S R3,R2", "ADDU R0,R3,#0", "RET"])
    assert result == 0x40A00000

    mem, result, _ = execute("88000", [
        "SUBU R2,R0,#5", "FLT.D R4,R2", "ADDU R0,R4,#0", "RET"])
    assert result == 0xC0140000

    mem, result, _ = execute("88000",
                             _load_single(2, 5.9) +
                             ["INT.S R4,R2", "ADDU R0,R4,#0", "RET"])
    assert result == 6

    mem, result, _ = execute("88000",
                             _load_double(2, 2.5) +
                             ["NINT.D R4,R2", "ADDU R0,R4,#0", "RET"])
    assert result == 2

    mem, result, _ = execute("88000",
                             _load_single(2, -5.9) +
                             ["TRNC.S R4,R2", "ADDU R0,R4,#0", "RET"])
    assert result == 0xFFFFFFFB

    lines = [
        "FADD.SSS R1,R2,R3", "FADD.DDD R1,R2,R3",
        "FSUB.SDS R1,R2,R3", "FMUL.DSS R1,R2,R3",
        "FDIV.DDD R1,R2,R3", "FCMP.SS R1,R2,R3",
        "FCMP.DD R1,R2,R3", "FLT.S R1,R2", "FLT.D R1,R2",
        "INT.S R1,R2", "INT.D R1,R2", "NINT.S R1,R2",
        "TRNC.D R1,R2", "FLT.DS R1,R2", "INT.SD R1,R2",
    ]
    code, _, _ = assemble("88000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("88000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("88000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def test_68851_pmmu_branch_and_set_forms():
    mem, result, _ = execute("68020+68851", [
        "MOVE.W #$8000,$1000", "MOVEA.L #$1000,A0",
        "PMOVE (A0),MMUSR", "PBBS yes", "MOVEQ #0,D0", "RTS",
        "yes: MOVEQ #1,D0", "RTS"])
    assert result == 1

    mem, result, _ = execute("68020+68851", [
        "MOVE.W #$8000,$1000", "MOVEA.L #$1000,A0",
        "PMOVE (A0),MMUSR", "PSBS (A1)", "MOVE.B (A1),D0", "RTS"])
    assert result == 0xFF

    mem, result, _ = execute("68020+68851", [
        "MOVE.W #$8000,$1000", "MOVEA.L #$1000,A0",
        "PMOVE (A0),MMUSR", "PTRAPBS", "MOVEQ #0,D0", "RTS"])
    assert result == 0


def test_68000_trap_illegal_trapv_and_rte():
    main, _, _ = assemble("68000", [
        "MOVE.L #$8100,$80", "MOVEQ #7,D0", "TRAP #0", "RTS"], 0x8000)
    handler, _, _ = assemble("68000", ["MOVEQ #5,D0", "RTE"], 0x8100)
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(main)] = main
    mem[0x8100:0x8100 + len(handler)] = handler
    assert run("68000", mem, 0x8000) == 5

    main, _, _ = assemble("68000", [
        "MOVE.L #$8100,$10", "ILLEGAL", "RTS"], 0x8000)
    handler, _, _ = assemble("68000", ["MOVEQ #6,D0", "RTE"], 0x8100)
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(main)] = main
    mem[0x8100:0x8100 + len(handler)] = handler
    assert run("68000", mem, 0x8000) == 6

    main, _, _ = assemble("68000", [
        "MOVE.L #$8100,$1C", "MOVEQ #$7F,D0", "ADD.B #1,D0",
        "TRAPV", "RTS"], 0x8000)
    handler, _, _ = assemble("68000", ["MOVEQ #7,D0", "RTE"], 0x8100)
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(main)] = main
    mem[0x8100:0x8100 + len(handler)] = handler
    assert run("68000", mem, 0x8000) == 7


def test_68000_cache_and_mmu_instructions():
    mem, result, _ = execute("68000", [
        "MOVE.L #$12345678,D0", "MOVE.L #$1000,A0",
        "MOVE.L D0,(A0)", "PMOVE (A0),TC", "PMOVE TC,(A0)",
        "MOVE.L (A0),D0", "RTS"])
    assert result == 0x12345678

    mem, result, _ = execute("68000", [
        "MOVE.L #$CAFE0000,D0", "MOVE.L #$1000,A0",
        "MOVE.L D0,(A0)", "PMOVE (A0),TT0", "PMOVE TT0,(A0)",
        "MOVE.L (A0),D0", "RTS"])
    assert result == 0xCAFE0000

    mem, result, _ = execute("68000", [
        "MOVE.W #$1234,(A0)", "PMOVE (A0),MMUSR",
        "PMOVE MMUSR,(A0)", "MOVE.W (A0),D0", "RTS"])
    assert result == 0x1234

    mem, result, _ = execute("68000", [
        "CINVA #3", "CPUSHA #3", "PFLUSHA", "PTESTR (A0)",
        "PLOADR #5,(A0)", "MOVEQ #7,D0", "RTS"])
    assert result == 7

    mem, result, _ = execute("68000", [
        "PFLUSH #3,#7", "PFLUSH #3,#7,(A0)",
        "PFLUSH SFC,#4,(A1)", "PTESTR #5,(A1),#7,A0",
        "PTESTW #5,(A1),#7", "MOVEQ #7,D0", "RTS"])
    assert result == 7

    mem, result, _ = execute("68000", [
        "MOVEQ #7,D0", "LPSTOP #$2700", "MOVEQ #0,D0", "RTS"])
    assert result == 7

    mem, result, _ = execute("68000", [
        "MOVEA.L #$1000,A0", "PLPAR (A0)", "MOVE.L A0,D0",
        "PLPAW (A0)", "HALT", "PULSE", "RTS"])
    assert result == 0x1000

    mem, result, _ = execute("68000", [
        "PSAVE (A0)", "PRESTORE (A0)", "PFLUSHR (A0)",
        "PFLUSHS #3,#7", "PFLUSHS #3,#7,(A0)",
        "PVALID VAL,(A0)", "PVALID A1,(A0)", "MOVEQ #7,D0",
        "RTS"])
    assert result == 7


def test_68030_mmu_translation_and_ptest():
    setup = [
        "MOVEA.L #$1000,A0",
        "MOVE.L #$00008107,(A0)", "PMOVE (A0),TT0",
        "MOVE.L #$80C0AA00,(A0)", "PMOVE (A0),TC",
        "MOVE.L #$7FFF0002,$1010", "MOVE.L #$00001000,$1014",
        "MOVEA.L #$1010,A1", "PMOVE (A1),CRP",
        "MOVE.L #$2002,$1100", "MOVE.L #$3001,$2000",
    ]
    mem, result, _ = execute("68030", setup + [
        "MOVE.L #$12345678,$10000000",
        "MOVE.L $10000000,D0", "RTS"])
    assert result == 0x12345678
    assert mem[0x3000:0x3004] == b"\x12\x34\x56\x78"
    # The U and M bits are written back to the page descriptor.
    assert mem[0x2000:0x2004] == b"\x00\x00\x30\x19"

    mem, result, _ = execute("68030", setup + [
        "PTESTR #5,$10000000,#7,A2",
        "PMOVE MMUSR,(A0)", "MOVE.W (A0),D0", "RTS"])
    assert result == 0x42                    # translation + level 2

    mem, result, _ = execute("68030", setup + [
        "PTESTR #5,$20000000,#7,A2",
        "PMOVE MMUSR,(A0)", "MOVE.W (A0),D0", "RTS"])
    assert result == 0x401                   # invalid + level 1


def test_68030_mmu_write_protect_and_supervisor_only():
    setup = [
        "MOVEA.L #$1000,A0",
        "MOVE.L #$00008107,(A0)", "PMOVE (A0),TT0",
        "MOVE.L #$80C0AA00,(A0)", "PMOVE (A0),TC",
        "MOVE.L #$7FFF0002,$1010", "MOVE.L #$00001000,$1014",
        "MOVEA.L #$1010,A1", "PMOVE (A1),CRP",
        "MOVE.L #$2002,$1100", "MOVE.L #$3001,$2000",
    ]
    mem, result, _ = execute("68030", setup + [
        "MOVE.L #$3005,$2000",
        "PTESTR #5,$10000000,#7,A2",
        "PMOVE MMUSR,(A0)", "MOVE.W (A0),D0", "RTS"])
    assert result == 0x842                   # write protect + translation

    # Long-format descriptor with the supervisor-only bit.
    long_setup = [
        "MOVEA.L #$1000,A0",
        "MOVE.L #$00008107,(A0)", "PMOVE (A0),TT0",
        "MOVE.L #$80C0AA00,(A0)", "PMOVE (A0),TC",
        "MOVE.L #$7FFF0003,$1010", "MOVE.L #$00001000,$1014",
        "MOVEA.L #$1010,A1", "PMOVE (A1),CRP",
        "MOVE.L #$00000003,$1200", "MOVE.L #$00002000,$1204",
        "MOVE.L #$00008001,$2000", "MOVE.L #$00003000,$2004",
    ]
    mem, result, _ = execute("68030", long_setup + [
        "MOVE.L #$87654321,$10000000",
        "MOVE.L $10000000,D0", "RTS"])
    assert result == 0x87654321

    code, _, _ = assemble("68030", long_setup + [
        "MOVE #$0700,SR", "MOVE.L $10000000,D0", "RTS"], 0x8000)
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(code)] = code
    with pytest.raises(AsmError):
        run("68030", mem, 0x8000)


def test_68030_mmu_atc_flush():
    lines = [
        "MOVE.L #$AAAAAAAA,$3000", "MOVE.L #$BBBBBBBB,$4000",
        "MOVEA.L #$1000,A0",
        "MOVE.L #$00008107,(A0)", "PMOVE (A0),TT0",
        "MOVE.L #$80C0AA00,(A0)", "PMOVE (A0),TC",
        "MOVE.L #$7FFF0002,$1010", "MOVE.L #$00001000,$1014",
        "MOVEA.L #$1010,A1", "PMOVE (A1),CRP",
        "MOVE.L #$2002,$1100", "MOVE.L #$3001,$2000",
        "MOVE.L $10000000,D1",           # fill the ATC with page $3000
        "MOVE.L #$4001,$2000",           # retarget the descriptor
        "MOVE.L $10000000,D2",           # still the cached page
        "PFLUSHA", "MOVE.L $10000000,D0", "RTS"]
    mem, result, _ = execute("68030", lines)
    assert result == 0xBBBBBBBB


def test_68040_mmu_translation_ptest_and_roots():
    setup = [
        "MOVE.L #$0000E000,D0", "MOVEC D0,ITT0", "MOVEC D0,DTT0",
        "MOVE.L #$00001002,D0", "MOVEC D0,URP", "MOVEC D0,SRP",
        "MOVE.L #$00002002,$1020", "MOVE.L #$00002202,$2000",
        "MOVE.L #$00003001,$2200",
        "MOVE.L #$8000,D0", "MOVEC D0,TC",
    ]
    mem, result, _ = execute("68040", setup + [
        "MOVE.L #$13572468,$10000000",
        "MOVE.L $10000000,D0", "RTS"])
    assert result == 0x13572468
    assert mem[0x3000:0x3004] == b"\x13\x57\x24\x68"

    mem, result, _ = execute("68040", setup + [
        "MOVEA.L #$10000000,A2", "PTESTR (A2)",
        "MOVEC MMUSR,D0", "RTS"])
    assert result & 0x0003 == 0x0003          # translation + read
    assert result & 0x3000 == 0x3000          # physical page

    mem, result, _ = execute("68040", setup + [
        "MOVE.L #$3005,$2200", "MOVEA.L #$10000000,A2",
        "PTESTW (A2)", "MOVEC MMUSR,D0", "RTS"])
    assert result & 0x0004                   # write-protected

    # User and supervisor root pointers select different page tables.
    roots = [
        "MOVE.L #$AAAAAAAA,$3000", "MOVE.L #$BBBBBBBB,$4000",
        "MOVE.L #$0000E000,D0", "MOVEC D0,ITT0", "MOVEC D0,DTT0",
        "MOVE.L #$00001602,D0", "MOVEC D0,URP",
        "MOVE.L #$00001402,D0", "MOVEC D0,SRP",
        "MOVE.L #$00002002,$1620", "MOVE.L #$00002202,$2000",
        "MOVE.L #$00003001,$2200",
        "MOVE.L #$00002402,$1420", "MOVE.L #$00002602,$2400",
        "MOVE.L #$00004001,$2600",
        "MOVE.L #$8000,D0", "MOVEC D0,TC",
        "MOVE.L $10000000,D1",
        "MOVE #$0700,SR", "MOVE.L $10000000,D0", "RTS"]
    mem, result, _ = execute("68040", roots)
    assert result == 0xAAAAAAAA


def test_68060_uses_68040_mmu_walker():
    mem, result, _ = execute("68060", [
        "MOVE.L #$0000E000,D0", "MOVEC D0,ITT0", "MOVEC D0,DTT0",
        "MOVE.L #$00001002,D0", "MOVEC D0,URP", "MOVEC D0,SRP",
        "MOVE.L #$00002002,$1020", "MOVE.L #$00002202,$2000",
        "MOVE.L #$00003001,$2200",
        "MOVE.L #$8000,D0", "MOVEC D0,TC",
        "MOVE.L #$0BADF00D,$10000000",
        "MOVE.L $10000000,D0", "RTS"])
    assert result == 0x0BADF00D
    assert mem[0x3000:0x3004] == b"\x0B\xAD\xF0\x0D"


def test_68000_movep_chk_and_status_moves():
    mem, result, _ = execute("68000", [
        "LEA $1000,A0", "MOVE.L #$12345678,D0",
        "MOVEP.L D0,1(A0)", "CLR.L D1", "MOVEP.L 1(A0),D1",
        "MOVE.L D1,D0", "RTS"])
    assert mem[0x1001:0x1008:2] == b"\x12\x34\x56\x78"
    assert result == 0x12345678

    mem, result, _ = execute("68000", [
        "LEA $1000,A0", "MOVE.L #$12345678,D0",
        "MOVEP.W D0,1(A0)", "CLR.L D1", "MOVEP.W 1(A0),D1",
        "MOVE.L D1,D0", "RTS"])
    assert mem[0x1001:0x1005:2] == b"\x56\x78"
    assert result == 0x00005678

    mem, result, _ = execute("68000", [
        "MOVEQ #5,D0", "MOVEQ #10,D1", "CHK D1,D0", "RTS"])
    assert result == 5

    mem, result, _ = execute("68000", [
        "MOVEQ #10,D0", "MOVEQ #5,D1", "CHK D1,D0", "RTS"])
    assert result == 10

    mem, result, _ = execute("68000", [
        "MOVE #$2700,SR", "MOVE SR,D0", "RTS"])
    assert result == 0x2700

    mem, result, _ = execute("68000", [
        "MOVE #$1F,CCR", "MOVE CCR,D0", "RTS"])
    assert result == 0x1F

    mem, result, _ = execute("68000", [
        "MOVE #$2700,SR", "ORI #$1F,SR", "MOVE SR,D0", "RTS"])
    assert result == 0x271F

    mem, result, _ = execute("68000", [
        "MOVE #$1F,CCR", "ANDI #$0F,CCR", "MOVE CCR,D0", "RTS"])
    assert result == 0x0F

    mem, result, _ = execute("68000", [
        "MOVE.L #$1234,A0", "MOVE A0,USP", "MOVE USP,A1",
        "MOVE.L A1,D0", "RTS"])
    assert result == 0x1234

    lines = [
        "MOVEP.W 4(A0),D0", "MOVEP.L 4(A0),D1",
        "MOVEP.W D0,4(A0)", "MOVEP.L D1,4(A0)",
        "CHK (A0),D0", "CHK #5,D1",
        "MOVE SR,D0", "MOVE CCR,D0", "MOVE D0,SR", "MOVE D1,CCR",
        "MOVE USP,A0", "MOVE A0,USP",
        "ORI #$1F,CCR", "ANDI #$FF,SR", "EORI #$10,CCR",
    ]
    code, _, _ = assemble("68000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("68000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("68000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def test_68000_bitfields_and_68010_extras():
    mem, result, _ = execute("68000", [
        "MOVE.L #$12345678,D0", "BFEXTU D0{8:8},D1",
        "MOVE.L D1,D0", "RTS"])
    assert result == 0x34

    mem, result, _ = execute("68000", [
        "MOVE.L #$FF000000,D0", "BFEXTS D0{0:8},D1",
        "MOVE.L D1,D0", "RTS"])
    assert result == 0xFFFFFFFF

    mem, result, _ = execute("68000", [
        "MOVE.L #$12345678,D0", "BFCLR D0{0:8}",
        "MOVE.L D0,D1", "MOVE.L D1,D0", "RTS"])
    assert result == 0x00345678

    mem, result, _ = execute("68000", [
        "MOVE.L #$12345678,D0", "BFSET D0{0:8}",
        "MOVE.L D0,D1", "MOVE.L D1,D0", "RTS"])
    assert result == 0xFF345678

    mem, result, _ = execute("68000", [
        "MOVE.L #$12345678,D0", "BFCHG D0{0:8}",
        "MOVE.L D0,D1", "MOVE.L D1,D0", "RTS"])
    assert result == 0xED345678

    mem, result, _ = execute("68000", [
        "MOVE.L #$12345678,D0", "MOVE.L #$AB,D1",
        "BFINS D1,D0{8:8}", "MOVE.L D0,D2",
        "MOVE.L D2,D0", "RTS"])
    assert result == 0x12AB5678

    mem, result, _ = execute("68000", [
        "MOVE.L #$00010000,D0", "BFFFO D0{0:32},D1",
        "MOVE.L D1,D0", "RTS"])
    assert result == 15

    mem, result, _ = execute("68000", [
        "MOVE.L #$12345678,$1000", "LEA $1000,A0",
        "BFEXTU (A0){8:8},D1", "MOVE.L D1,D0", "RTS"])
    assert result == 0x34

    mem, result, _ = execute("68000", [
        "MOVE.L #$12345678,$1000", "LEA $1000,A0",
        "BFCLR (A0){0:8}", "MOVE.L $1000,D1",
        "MOVE.L D1,D0", "RTS"])
    assert mem[0x1000:0x1004] == b"\x00\x34\x56\x78"
    assert result == 0x00345678

    mem, result, _ = execute("68000", [
        "BKPT #3", "MOVEQ #1,D0", "RTS"])
    assert result == 0

    mem, result, _ = execute("68000", [
        "MOVE.L #cont,-(A7)", "RTD #8",
        "cont: MOVE.L A7,D0", "BKPT #0"])
    assert result == 0x10008

    lines = [
        "BFTST (A0){0:8}", "BFCHG (A0){4:8}", "BFCLR (A0){0:32}",
        "BFSET (A0){1:3}", "BFEXTU (A0){0:8},D1",
        "BFEXTS D2{4:8},D3", "BFFFO (A0){0:32},D4",
        "BFINS D0,(A0){8:8}", "BFINS D1,D2{0:4}",
        "BKPT #3", "RTD #4",
    ]
    code, _, _ = assemble("68000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("68000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("68000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def test_68020_pack_unpk_linkl_and_extb():
    mem, result, _ = execute("68000", [
        "MOVE.W #$3432,D0", "PACK D0,D1,#0",
        "MOVEQ #0,D0", "MOVE.B D1,D0", "RTS"])
    assert result == 0x42

    mem, result, _ = execute("68000", [
        "MOVE.B #$42,D0", "UNPK D0,D1,#$3030",
        "MOVE.W D1,D0", "RTS"])
    assert result == 0x3432

    mem, result, _ = execute("68000", [
        "MOVE.B #$34,$1000", "MOVE.B #$32,$1001",
        "LEA $1002,A0", "LEA $1010,A1",
        "PACK -(A0),-(A1),#0", "MOVE.B $100F,D0", "RTS"])
    assert mem[0x100F] == 0x42
    assert result == 0x42

    mem, result, _ = execute("68000", [
        "MOVE.B #$42,$1000", "LEA $1001,A0", "LEA $1010,A1",
        "UNPK -(A0),-(A1),#$3030", "MOVE.W $100E,D0", "RTS"])
    assert mem[0x100E:0x1010] == b"\x34\x32"
    assert result == 0x3432

    mem, result, _ = execute("68000", [
        "LINK.L A6,#-8", "MOVE.L A7,D0", "BKPT #0"])
    assert result == 0xFFF4

    mem, result, _ = execute("68000", [
        "MOVE.L #$80,D0", "EXTB.L D0", "MOVE.L D0,D1",
        "MOVE.L D1,D0", "RTS"])
    assert result == 0xFFFFFF80

    lines = [
        "LINK.L A6,#-8", "EXTB.L D3",
        "PACK D0,D1,#0", "PACK -(A0),-(A1),#0",
        "UNPK D2,D3,#$3030", "UNPK -(A2),-(A3),#$3030",
    ]
    code, _, _ = assemble("68000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("68000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("68000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def test_68010_movec_and_moves():
    mem, result, _ = execute("68000", [
        "MOVE.L #$1234,D0", "MOVEC D0,VBR", "MOVEC VBR,D1",
        "MOVE.L D1,D0", "RTS"])
    assert result == 0x1234

    mem, result, _ = execute("68000", [
        "MOVE.L #$5678,A2", "MOVEC A2,USP", "MOVEC USP,A3",
        "MOVE.L A3,D0", "RTS"])
    assert result == 0x5678

    mem, result, _ = execute("68000", [
        "MOVE.B #$42,$1000", "LEA $1000,A0",
        "MOVES.B (A0),D0", "MOVEQ #0,D1", "MOVE.B D0,D1",
        "MOVE.L D1,D0", "RTS"])
    assert result == 0x42

    mem, result, _ = execute("68000", [
        "MOVE.B #$42,D0", "LEA $1000,A0", "MOVES.B D0,(A0)",
        "MOVE.B $1000,D0", "RTS"])
    assert mem[0x1000] == 0x42
    assert result == 0x42

    mem, result, _ = execute("68000", [
        "MOVE.W #$FF80,$1002", "LEA $1002,A0",
        "MOVES.W (A0),D0", "MOVE.L D0,D1", "MOVE.L D1,D0", "RTS"])
    assert result == 0xFFFFFF80

    lines = [
        "MOVEC D0,VBR", "MOVEC VBR,D0", "MOVEC A2,USP",
        "MOVEC USP,A2", "MOVES.B (A0),D0", "MOVES.B D0,(A0)",
        "MOVES.W (A0),D0", "MOVES.L D0,(A0)",
    ]
    code, _, _ = assemble("68000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("68000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("68000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def test_68020_trapcc_chk2_and_cmp2():
    mem, result, _ = execute("68000", [
        "MOVEQ #0,D0", "TRAPEQ", "MOVEQ #7,D0", "RTS"])
    assert result == 0

    mem, result, _ = execute("68000", [
        "MOVEQ #1,D0", "TRAPEQ", "MOVEQ #7,D0", "RTS"])
    assert result == 7

    mem, result, _ = execute("68000", [
        "MOVE.B #10,$1000", "MOVE.B #20,$1001", "LEA $1000,A0",
        "MOVEQ #15,D0", "CHK2.B (A0),D0", "MOVEQ #9,D0", "RTS"])
    assert result == 9

    mem, result, _ = execute("68000", [
        "MOVE.B #10,$1000", "MOVE.B #20,$1001", "LEA $1000,A0",
        "MOVEQ #5,D0", "CHK2.B (A0),D0", "MOVEQ #9,D0", "RTS"])
    assert result == 5

    mem, result, _ = execute("68000", [
        "MOVE.B #10,$1000", "MOVE.B #20,$1001", "LEA $1000,A0",
        "MOVEQ #25,D0", "CMP2.B (A0),D0", "BCS above",
        "MOVEQ #0,D0", "RTS", "above: MOVEQ #1,D0", "RTS"])
    assert result == 1

    lines = [
        "TRAPEQ", "TRAPEQ.W #5", "TRAPEQ.L #$1234",
        "TRAPF", "TRAPCC",
        "CHK2.B (A0),D0", "CHK2.W (A0),D1", "CHK2.L (A0),D2",
        "CMP2.B (A0),D0", "CMP2.L (A0),A1",
    ]
    code, _, _ = assemble("68000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("68000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("68000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def test_68020_cas_and_cas2():
    mem, result, _ = execute("68000", [
        "MOVE.L #$1234,$1000", "LEA $1000,A0",
        "MOVE.L #$1234,D0", "MOVE.L #$5678,D1",
        "CAS.L D0,D1,(A0)", "MOVE.L $1000,D2",
        "MOVE.L D2,D0", "RTS"])
    assert mem[0x1000:0x1004] == b"\x00\x00\x56\x78"
    assert result == 0x5678

    mem, result, _ = execute("68000", [
        "MOVE.L #$1234,$1000", "LEA $1000,A0",
        "MOVE.L #$9999,D0", "MOVE.L #$5678,D1",
        "CAS.L D0,D1,(A0)", "MOVE.L D0,D2",
        "MOVE.L D2,D0", "RTS"])
    assert mem[0x1000:0x1004] == b"\x00\x00\x12\x34"
    assert result == 0x1234

    mem, result, _ = execute("68000", [
        "MOVE.L #1,$1000", "MOVE.L #2,$1004",
        "LEA $1000,A0", "LEA $1004,A1",
        "MOVE.L #1,D0", "MOVE.L #2,D1",
        "MOVE.L #3,D2", "MOVE.L #4,D3",
        "CAS2.L D0:D1,D2:D3,(A0):(A1)",
        "MOVE.L $1000,D4", "MOVE.L D4,D0", "RTS"])
    assert mem[0x1000:0x1004] == b"\x00\x00\x00\x03"
    assert mem[0x1004:0x1008] == b"\x00\x00\x00\x04"
    assert result == 3

    lines = [
        "CAS.B D0,D1,(A0)", "CAS.W D2,D3,(A1)",
        "CAS.L D4,D5,(A2)",
        "CAS2.W D0:D1,D2:D3,(A0):(A1)",
        "CAS2.L D4:D5,D6:D7,(A2):(A3)",
    ]
    code, _, _ = assemble("68000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("68000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("68000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def test_68020_long_multiply_and_divide():
    mem, result, _ = execute("68000", [
        "MOVE.L #100000,D1", "MULU.L #100000,D1",
        "MOVE.L D1,D0", "RTS"])
    assert result == (100000 * 100000) & 0xFFFFFFFF

    mem, result, _ = execute("68000", [
        "MOVE.L #100000,D1", "MULU.L #100000,D2:D1",
        "MOVE.L D2,D0", "RTS"])
    assert result == 2

    mem, result, _ = execute("68000", [
        "MOVE.L #100000,D1", "MULU.L #100000,D2:D1",
        "MOVE.L D1,D0", "RTS"])
    assert result == (100000 * 100000) & 0xFFFFFFFF

    mem, result, _ = execute("68000", [
        "MOVEQ #0,D1", "SUB.L #10,D1",
        "MULS.L #3,D1", "MOVE.L D1,D0", "RTS"])
    assert result == 0xFFFFFFE2

    mem, result, _ = execute("68000", [
        "MOVE.L #10,D1", "DIVU.L #3,D1",
        "MOVE.L D1,D0", "RTS"])
    assert result == 3

    mem, result, _ = execute("68000", [
        "MOVE.L #10,D1", "DIVU.L #3,D2:D1",
        "MOVE.L D2,D0", "RTS"])
    assert result == 1

    mem, result, _ = execute("68000", [
        "MOVE.L #10,D1", "DIVS.L #3,D2:D1",
        "MOVE.L D1,D0", "RTS"])
    assert result == 3

    lines = [
        "MULU.L #10,D1", "MULS.L #-10,D1",
        "MULU.L #100000,D2:D1", "MULS.L D0,D2:D1",
        "DIVU.L #10,D1", "DIVS.L #10,D1",
        "DIVU.L #10,D2:D1", "DIVS.L D0,D2:D1",
    ]
    code, _, _ = assemble("68000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("68000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("68000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def test_68020_memory_indirect_addressing():
    mem, result, _ = execute("68000", [
        "MOVE.L #$2000,$1000", "MOVE.L #$1234,$2000",
        "LEA $1000,A0", "MOVE.L ([0,A0]),D0", "RTS"])
    assert result == 0x1234

    mem, result, _ = execute("68000", [
        "MOVE.L #$2000,$1000", "MOVE.L #$1111,$2000",
        "MOVE.L #$2222,$2004", "LEA $1000,A0", "MOVEQ #4,D1",
        "MOVE.L ([0,A0],D1),D0", "RTS"])
    assert result == 0x2222

    mem, result, _ = execute("68000", [
        "MOVE.L #$3000,$1004", "MOVE.L #$3333,$3008",
        "LEA $1000,A0", "MOVEQ #4,D1",
        "MOVE.L ([0,A0,D1],8),D0", "RTS"])
    assert result == 0x3333

    lines = [
        "MOVE.L ([4,A0]),D0",
        "MOVE.L ([4,A0],D1),D0",
        "MOVE.L ([4,A0,D1]),D0",
        "MOVE.L ([4,A0],D1.L*4),D0",
        "MOVE.L ([4,A0,D1],8),D0",
        "MOVE.L ([4,A0],D1,8),D0",
        "MOVE.L ([4,PC]),D0",
    ]
    code, _, _ = assemble("68000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("68000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("68000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def test_68020_chkl_and_remainder_divide():
    mem, result, _ = execute("68000", [
        "MOVE.L #15,D1", "CHK.L #20,D1", "MOVEQ #9,D0", "RTS"])
    assert result == 9

    mem, result, _ = execute("68000", [
        "MOVE.L #25,D1", "CHK.L #20,D1", "MOVEQ #9,D0", "RTS"])
    assert result == 0

    mem, result, _ = execute("68000", [
        "MOVE.L #10,D1", "DIVUL.L #3,D2:D1",
        "MOVE.L D2,D0", "RTS"])
    assert result == 1

    mem, result, _ = execute("68000", [
        "MOVE.L #10,D1", "DIVUL.L #3,D2:D1",
        "MOVE.L D1,D0", "RTS"])
    assert result == 3

    lines = [
        "CHK.W (A0),D0", "CHK.L (A0),D0",
        "DIVUL.L #10,D2:D1", "DIVSL.L #10,D2:D1",
    ]
    code, _, _ = assemble("68000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("68000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("68000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def test_68000_addx_subx():
    mem, result, _ = execute("68000", [
        "MOVEQ #1,D0", "MOVEQ #2,D1", "MOVE #$10,CCR",
        "ADDX.B D0,D1", "MOVE.B D1,D0", "RTS"])
    assert result == 4

    mem, result, _ = execute("68000", [
        "MOVEQ #1,D0", "MOVEQ #2,D1", "MOVE #$10,CCR",
        "SUBX.B D0,D1", "MOVE.B D1,D0", "RTS"])
    assert result == 0

    mem, result, _ = execute("68000", [
        "MOVE.B #1,$1000", "MOVE.B #2,$1003",
        "LEA $1001,A0", "LEA $1004,A1", "MOVE #$10,CCR",
        "ADDX.B -(A0),-(A1)", "MOVE.B $1003,D0", "RTS"])
    assert result == 4

    mem, result, _ = execute("68000", [
        "MOVEQ #$11,D0", "MOVEQ #$22,D1", "MOVEQ #0,D2",
        "MOVE #$10,CCR", "ADDX.L D0,D1",
        "MOVE.L D1,D2", "MOVE.L D2,D0", "RTS"])
    assert result == 0x34

    lines = [
        "ADDX.B D0,D1", "ADDX.W D2,D3", "ADDX.L D4,D5",
        "SUBX.B D0,D1", "SUBX.W -(A0),-(A1)",
        "SUBX.L -(A2),-(A3)",
    ]
    code, _, _ = assemble("68000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("68000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("68000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def test_68020_callm_and_rtm():
    mem = bytearray(65536)
    main = [
        "LEA $1000,A0", "CALLM #4,(A0)", "MOVEQ #1,D0", "RTS",
    ]
    code, _, _ = assemble("68000", main, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    mem[0x1004:0x1008] = (0x9000).to_bytes(4, "big")
    sub, _, _ = assemble("68000", ["MOVEQ #7,D0", "RTM D0"], 0x9000)
    mem[0x9000:0x9000 + len(sub)] = sub
    assert run("68000", mem, 0x8000) == 1

    lines = ["CALLM #4,(A0)", "RTM D0", "RTM A2"]
    code, _, _ = assemble("68000", lines, 0x8000)
    dis_mem = bytearray(65536)
    dis_mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("68000", dis_mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    rebuilt = assemble("68000", [r[2] for r in rows], 0x8000)[0]
    assert rebuilt == code


def test_6809_full_core_stack_and_indexed_modes():
    mem, result, _ = execute("6809", [
        "LDD #$1234", "ADDD #$1111", "STD $1000",
        "PSHS A,B", "CLRA", "CLRB", "PULS A,B", "STD $1002", "RTS"])
    assert mem[0x1000:0x1002] == b"\x23\x45"
    assert mem[0x1002:0x1004] == b"\x23\x45"
    assert result == 0x23

    mem, result, _ = execute("6809", [
        "LDD #$1234", "TFR D,X", "TFR X,D", "STD $1000", "RTS"])
    assert mem[0x1000:0x1002] == b"\x12\x34"

    mem, result, _ = execute("6809", [
        "LDX #$1000", "LEAX 5,X", "TFR X,D", "STD $1000",
        "LDA #$55", "STA 1,X", "LDA 1,X", "RTS"])
    assert mem[0x1000:0x1002] == b"\x10\x05"
    assert mem[0x1006] == 0x55
    assert result == 0x55

    mem, result, _ = execute("6809", [
        "LDX #$1000", "LDA #$12", "STA ,X+",
        "LDA #$34", "STA ,X+", "LDA ,--X", "RTS"])
    assert mem[0x1000] == 0x12
    assert mem[0x1001] == 0x34
    assert result == 0x12

    mem, result, _ = execute("6809", [
        "LDX #$1000", "LDD #$2000", "STD 0,X",
        "LDD #$1234", "STD [$1000]", "LDD [$1000]",
        "STD $1002", "RTS"])
    assert mem[0x2000:0x2002] == b"\x12\x34"
    assert mem[0x1002:0x1004] == b"\x12\x34"

    mem, result, _ = execute("6809", [
        "LBRA far", "LDA #0", "RTS", "far: LDA #7", "RTS"])
    assert result == 7

    mem, result, _ = execute("6809", [
        "LDA #$81", "LSRA", "LSRA", "RTS"])
    assert result == 0x20

    mem, result, _ = execute("6809", [
        "LDA #$0F", "LDB #$03", "MUL", "TFR D,X",
        "TFR X,D", "STD $1000", "RTS"])
    assert mem[0x1000:0x1002] == b"\x00\x2D"


def test_6809_swi_and_rti():
    mem = bytearray(65536)
    main = ["LDS #$0FFF", "LDA #0", "SWI", "LDA #1",
            "LDS #$FFFF", "RTS"]
    code, _, _ = assemble("6809", main, 0x8000)
    mem[0x8000:0x8000 + len(code)] = code
    handler, _, _ = assemble("6809", [
        "LDA #5", "STA $1000", "RTI"], 0x9000)
    mem[0x9000:0x9000 + len(handler)] = handler
    mem[0xFFFA:0xFFFC] = (0x9000).to_bytes(2, "big")
    assert run("6809", mem, 0x8000) == 1
    assert mem[0x1000] == 5


def test_6809_shift_carry_and_index_postbytes():
    mem, result, _ = execute("6809", [
        "LDA #$FF", "ADDA #1", "LDB #0", "ADCB #0",
        "TFR B,A", "RTS"])
    assert result == 1

    mem, result, _ = execute("6809", [
        "LDA #$F0", "BITA #$0F", "BNE bad", "LDA #1",
        "RTS", "bad: LDA #0", "RTS"])
    assert result == 1

    mem, result, _ = execute("6809", [
        "LDA #$81", "LSRA", "RTS"])
    assert result == 0x40

    mem, result, _ = execute("6809", [
        "LDA #$81", "ASLA", "RTS"])
    assert result == 0x02

    mem, result, _ = execute("6809", [
        "LDX #$1000", "LDA #$40", "STA A,X",
        "LDB #$20", "STB B,X", "LDA A,X", "RTS"])
    assert mem[0x1040] == 0x40
    assert mem[0x1020] == 0x20
    assert result == 0x40

    mem, result, _ = execute("6809", [
        "LDX #$1000", "LDD #2", "STD D,X",
        "LDD D,X", "STD $1002", "RTS"])
    assert mem[0x1002:0x1004] == b"\x00\x02"

    mem, result, _ = execute("6809", [
        "LDA #$55", "STA 4,PCR", "LDA 1,PCR", "RTS"])
    assert result == 0x55


def test_68000_fpu_arithmetic_and_conversions():
    mem, result, _ = execute("68000", [
        "FMOVE.S #1.5,FP0", "FMOVE.S #2.5,FP1",
        "FADD FP0,FP1", "FMOVE.L FP1,D0", "RTS"])
    assert result == 4

    mem, result, _ = execute("68000", [
        "FMOVE.S #5.5,FP0", "FMOVE.S #2.0,FP1",
        "FSUB FP1,FP0", "FMOVE.L FP0,D0", "RTS"])
    assert result == 3

    mem, result, _ = execute("68000", [
        "FMOVE.S #3.0,FP0", "FMOVE.S #2.0,FP1",
        "FMUL FP0,FP1", "FMOVE.L FP1,D0", "RTS"])
    assert result == 6

    mem, result, _ = execute("68000", [
        "FMOVE.S #6.0,FP0", "FMOVE.S #2.0,FP1",
        "FDIV FP1,FP0", "FMOVE.L FP0,D0", "RTS"])
    assert result == 3

    mem, result, _ = execute("68000", [
        "FMOVE.S #9.0,FP0", "FSQRT FP0",
        "FMOVE.L FP0,D0", "RTS"])
    assert result == 3

    mem, result, _ = execute("68000", [
        "FMOVE.S #2.7,FP0", "FINT FP0",
        "FMOVE.L FP0,D0", "RTS"])
    assert result == 3

    mem, result, _ = execute("68000", [
        "FMOVE.S #2.7,FP0", "FINTRZ FP0",
        "FMOVE.L FP0,D0", "RTS"])
    assert result == 2

    mem, result, _ = execute("68000", [
        "FMOVE.S #-2.5,FP0", "FABS FP0",
        "FMOVE.L FP0,D0", "RTS"])
    assert result == 2

    mem, result, _ = execute("68000", [
        "FMOVE.S #2.5,FP0", "FNEG FP0",
        "FMOVE.L FP0,D0", "RTS"])
    assert result == 0xFFFFFFFE

    mem, result, _ = execute("68000", [
        "FMOVE.S #3.25,FP0", "FMOVE.S FP0,$1000",
        "FMOVE.S $1000,FP1", "FMOVE.L FP1,D0", "RTS"])
    assert mem[0x1000:0x1004] == b"\x40\x50\x00\x00"
    assert result == 3

    mem, result, _ = execute("68000", [
        "FMOVE.D #1.5,FP0", "FMOVE.D FP0,$1000",
        "FMOVE.D $1000,FP1", "FMOVE.L FP1,D0", "RTS"])
    assert mem[0x1000:0x1008] == b"\x3F\xF8\x00\x00\x00\x00\x00\x00"
    assert result == 1

    mem, result, _ = execute("68000", [
        "FMOVE.B #-2,FP0", "FMOVE.L FP0,D0", "RTS"])
    assert result == 0xFFFFFFFE

    mem, result, _ = execute("68000", [
        "FMOVE.S #4.0,FP0", "FMOVE.S #4.0,FP1",
        "FCMP FP0,FP1", "BEQ yes", "MOVEQ #1,D0", "RTS",
        "yes: MOVEQ #2,D0", "RTS"])
    assert result == 2


def test_68000_fpu_transcendentals():
    def run_fp(init, op):
        mem, result, _ = execute("68000", [
            "FMOVE.S #%s,FP0" % init, op,
            "FMOVE.L FP0,D0", "RTS"])
        return result

    assert run_fp("0.0", "FSIN FP0") == 0
    assert run_fp("0.0", "FCOS FP0") == 1
    assert run_fp("8.0", "FLOG2 FP0") == 3
    assert run_fp("0.0", "FETOX FP0") == 1
    assert run_fp("8.0", "FGETEXP FP0") == 3
    assert run_fp("8.0", "FGETMAN FP0") == 1
    assert run_fp("1.0", "FLOGNP1 FP0") == 0
    assert run_fp("0.0", "FTANH FP0") == 0

    mem, result, _ = execute("68000", [
        "FMOVE.S #7.0,FP0", "FMOVE.S #3.0,FP1",
        "FMOD FP1,FP0", "FMOVE.L FP0,D0", "RTS"])
    assert result == 1


def test_68000_fpu_movem_and_control_registers():
    mem, result, _ = execute("68000", [
        "LEA $1000,A0",
        "FMOVE.S #1.0,FP0", "FMOVE.S #2.0,FP1", "FMOVE.S #3.0,FP2",
        "FMOVE.S #4.0,FP3", "FMOVE.S #5.0,FP4", "FMOVE.S #6.0,FP5",
        "FMOVE.S #7.0,FP6", "FMOVE.S #8.0,FP7",
        "FMOVEM.X FP0-FP7,-(A0)",
        "FMOVE.S #0.0,FP0", "FMOVE.S #0.0,FP7",
        "FMOVEM.X (A0)+,FP0-FP7",
        "FMOVE.L FP7,D0", "FMOVE.L FP0,D1", "ADD.L D1,D0", "RTS"])
    assert result == 9

    mem, result, _ = execute("68000", [
        "LEA $1000,A0",
        "FMOVE.S #11.0,FP2", "FMOVE.S #22.0,FP5",
        "FMOVEM.X FP2/FP5,-(A0)",
        "FMOVE.S #0.0,FP2", "FMOVE.S #0.0,FP5",
        "FMOVEM.X (A0)+,FP2/FP5",
        "FMOVE.L FP5,D0", "FMOVE.L FP2,D1", "ADD.L D1,D0", "RTS"])
    assert result == 33

    mem, result, _ = execute("68000", [
        "LEA $1000,A0",
        "FMOVE.L #$12345678,FPCR",
        "FMOVE.L #$9ABCDEF0,FPSR",
        "FMOVE.L #$0BADF00D,FPIAR",
        "FMOVEM.L FPCR/FPSR/FPIAR,(A0)",
        "MOVE.L $1000,D0", "MOVE.L $1004,D1",
        "ADD.L D1,D0", "RTS"])
    assert mem[0x1000:0x100C] == bytes.fromhex(
        "123456789abcdef00badf00d")
    assert result == 0xACF13568

    mem, result, _ = execute("68000", [
        "FMOVE.L #$CAFEBABE,FPCR",
        "FMOVE.L FPCR,D0", "RTS"])
    assert result == 0xCAFEBABE


def test_68000_fpu_movecr_sincos_and_branches():
    mem, result, _ = execute("68000", [
        "FMOVECR #$0C,FP0", "FMOVE.L FP0,D0", "RTS"])
    assert result == 2

    mem, result, _ = execute("68000", [
        "FMOVECR #$30,FP0", "FMOVE.L FP0,D0", "RTS"])
    assert result == 0

    mem, result, _ = execute("68000", [
        "FMOVE.S #0.0,FP0", "FSINCOS.S FP0,FP1:FP2",
        "FMOVE.L FP1,D0", "FMOVE.L FP2,D1", "ADD.L D1,D0", "RTS"])
    assert result == 1

    mem, result, _ = execute("68000", [
        "FMOVE.S #1.0,FP0", "FMOVE.S #2.0,FP1",
        "FCMP FP1,FP0", "FSLT D0", "MOVE.B D0,D0", "RTS"])
    assert result == 0xFF

    mem, result, _ = execute("68000", [
        "FMOVE.S #1.0,FP0", "FMOVE.S #2.0,FP1",
        "FCMP FP1,FP0", "FBLT yes", "MOVEQ #1,D0", "RTS",
        "yes: MOVEQ #2,D0", "RTS"])
    assert result == 2

    mem, result, _ = execute("68000", [
        "MOVEQ #2,D0", "loop: FDBEQ D0,loop",
        "MOVEQ #7,D1", "RTS"])
    assert result == 0xFFFF


def test_68000_fpu_extended_and_packed_formats():
    mem, result, _ = execute("68000", [
        "LEA $1000,A0", "FMOVE.S #3.25,FP0",
        "FMOVE.X FP0,(A0)", "FMOVE.X (A0),FP1",
        "FMOVE.L FP1,D0", "RTS"])
    assert result == 3
    assert mem[0x1000:0x100C] == bytes.fromhex(
        "00004000d000000000000000")

    mem, result, _ = execute("68000", [
        "FMOVE.X #$00003FFF8000000000000000,FP0",
        "FMOVE.L FP0,D0", "RTS"])
    assert result == 1

    mem, result, _ = execute("68000", [
        "LEA $1000,A0", "FMOVE.S #3.25,FP0",
        "FMOVE.P FP0,(A0){#-2}", "FMOVE.P (A0),FP1",
        "FMOVE.L FP1,D0", "RTS"])
    assert result == 3
    assert mem[0x1000:0x100C] == bytes.fromhex(
        "000030002500000000000000")

    mem, result, _ = execute("68000", [
        "LEA $1000,A0", "FMOVE.S #3.25,FP0",
        "FMOVE.P FP0,(A0)", "FMOVE.P (A0),FP1",
        "FMOVE.L FP1,D0", "RTS"])
    assert result == 3
    assert mem[0x1000:0x100C] == bytes.fromhex(
        "000030000000000000000000")

    mem, result, _ = execute("68000", [
        "LEA $1000,A0", "FMOVE.S #-123.456,FP0",
        "FMOVE.P FP0,(A0)", "FMOVE.P (A0),FP1",
        "FMOVE.L FP1,D0", "RTS"])
    assert result == 0xFFFFFF85

    mem, result, _ = execute("68000", [
        "LEA $1000,A0", "FMOVE.S #-123.456,FP0",
        "FMOVE.P FP0,(A0){#-1}", "FMOVE.P (A0),FP1",
        "FMOVE.L FP1,D0", "RTS"])
    assert result == 0xFFFFFF85


def test_68000_move16_forms():
    mem, result, _ = execute("68000", [
        "LEA $1000,A0", "LEA $1100,A1",
        "MOVE.L #$11223344,(A0)", "MOVE.L #$55667788,4(A0)",
        "MOVE.L #$99AABBCC,8(A0)", "MOVE.L #$DDEEFF11,12(A0)",
        "MOVE16 (A0)+,(A1)+",
        "LEA $1100,A1",
        "MOVE.L (A1),D0", "MOVE.L 12(A1),D1", "ADD.L D1,D0", "RTS"])
    assert result == 0xEF113255
    assert mem[0x1100:0x1110] == bytes.fromhex(
        "112233445566778899aabbccddeeff11")

    mem, result, _ = execute("68000", [
        "LEA $1000,A0",
        "MOVE.L #$01020304,(A0)", "MOVE.L #$05060708,4(A0)",
        "MOVE.L #$090A0B0C,8(A0)", "MOVE.L #$0D0E0F10,12(A0)",
        "MOVE16 (A0)+,$1100",
        "MOVE.L $1100,D0", "MOVE.L $110C,D1", "ADD.L D1,D0", "RTS"])
    assert result == 0x0E101214
    assert mem[0x1100:0x1110] == bytes.fromhex(
        "0102030405060708090a0b0c0d0e0f10")


def test_68000_fpu_movem_edges_and_conditions():
    mem, result, _ = execute("68000", [
        "LEA $1000,A0",
        "FMOVE.S #11.0,FP0", "FMOVE.S #22.0,FP1",
        "MOVE.L #$03,D2",
        "FMOVEM.X D2,-(A0)",
        "FMOVE.S #0.0,FP0", "FMOVE.S #0.0,FP1",
        "MOVE.L #$C0,D2",
        "FMOVEM.X (A0)+,D2",
        "FMOVE.L FP1,D0", "FMOVE.L FP0,D1", "ADD.L D1,D0", "RTS"])
    assert result == 33

    mem, result, _ = execute("68000", [
        "LEA $100C,A0",
        "FMOVE.L #$11223344,FPCR",
        "FMOVE.L #$55667788,FPSR",
        "FMOVE.L #$99AABBCC,FPIAR",
        "FMOVEM.L FPCR/FPSR/FPIAR,-(A0)",
        "MOVE.L A0,D0", "RTS"])
    assert result == 0x1000
    assert mem[0x1000:0x100C] == bytes.fromhex(
        "112233445566778899aabbcc")

    mem, result, _ = execute("68000", [
        "LEA $1000,A0", "FMOVE.S #0.0,FP0",
        "FMOVE.S FP0,(A0)", "FSINCOS.D (A0),FP1:FP2",
        "FMOVE.L FP1,D0", "FMOVE.L FP2,D1", "ADD.L D1,D0", "RTS"])
    assert result == 1

    mem, result, _ = execute("68000", [
        "FMOVECR #$00,FP0", "FMOVE.L FP0,D0", "RTS"])
    assert result == 3

    mem, result, _ = execute("68000", [
        "LEA $1000,A0",
        "MOVE.L #$00004000,0(A0)",
        "MOVE.L #$D0000000,4(A0)",
        "MOVE.L #$00000000,8(A0)",
        "FMOVE.X (A0),FP0", "FMOVE.L FP0,D0", "RTS"])
    assert result == 3

    mem, result, _ = execute("68000", [
        "FMOVE.S #1.0,FP0", "FMOVE.S #1.0,FP1",
        "FCMP FP0,FP1", "FBEQ.L yes", "MOVEQ #1,D0", "RTS",
        "yes: MOVEQ #2,D0", "RTS"])
    assert result == 2

    mem, result, _ = execute("68000", [
        "FMOVE.S #1.0,FP0", "FMOVE.S #1.0,FP1",
        "FCMP FP1,FP0", "MOVEQ #0,D0", "loop: FDBEQ D0,loop",
        "MOVEQ #9,D1", "RTS"])
    assert result == 0

    for cc, expected in (("FSEQ", 0xFF), ("FSNE", 0x00)):
        mem, result, _ = execute("68000", [
            "FMOVE.S #2.0,FP0", "FMOVE.S #2.0,FP1",
            "FCMP FP1,FP0", cc + " D0", "MOVE.B D0,D0", "RTS"])
        assert result == expected


def test_8086_full_modrm_addressing_and_extended_forms():
    mem, result, _ = execute("8086", [
        "MOV BX,#0x1000", "MOV SI,#2", "MOV AX,#0x1234",
        "MOV [BX+SI],AX", "MOV CX,[BX+SI]", "MOV AX,CX", "RET"])
    assert result == 0x1234

    mem, result, _ = execute("8086", [
        "MOV BP,#0x1000", "MOV AX,#0x5678",
        "MOV [BP-2],AX", "MOV CX,[BP-2]", "MOV AX,CX", "RET"])
    assert result == 0x5678

    mem, result, _ = execute("8086", [
        "MOV BX,#0x1000", "MOV AX,#0xABCD",
        "MOV ES:[BX],AX", "MOV CX,ES:[BX]", "MOV AX,CX", "RET"])
    assert result == 0xABCD

    mem, result, _ = execute("8086", [
        "MOV WORD PTR [0x1000],#0x1234",
        "MOV AX,[0x1000]", "RET"])
    assert result == 0x1234
    assert mem[0x1000:0x1002] == b"\x34\x12"

    mem, result, _ = execute("8086", [
        "MOV WORD PTR [0x1000],#7",
        "ADD WORD PTR [0x1000],#5",
        "MOV AX,[0x1000]", "RET"])
    assert result == 12

    mem, result, _ = execute("8086", [
        "MOV BYTE PTR [0x1000],#1",
        "SHL BYTE PTR [0x1000],1",
        "MOV AL,[0x1000]", "MOV AH,#0", "RET"])
    assert result == 2

    mem, result, _ = execute("8086", [
        "MOV AL,#0xFF", "MOV [0x1000],AL",
        "INC BYTE PTR [0x1000]",
        "MOV AL,[0x1000]", "MOV AH,#0", "RET"])
    assert result == 0

    mem, result, _ = execute("8086", [
        "MOV AL,#3", "MOV [0x1000],AL",
        "ADC AL,[0x1000]", "RET"])
    assert result == 6


def test_8086_indirect_call_and_io_forms():
    code, _, _ = assemble("8086", [
        "CALL [BX]", "JMP FAR [BX]", "CALL AX", "JMP BX",
        "IN AL,#0x60", "IN AX,DX", "OUT #0x40,AL", "OUT DX,AX"], 0x8000)
    assert code == bytes.fromhex(
        "ff17ff2fffd0ffe3e460ed e640ef".replace(" ", ""))

    mem, result, _ = execute("8086", [
        "IN AL,#0x60", "MOV AH,#0", "RET"])
    assert result == 0xFF


def test_arm32_data_processing_flags_and_shifts():
    def arm(lines):
        return execute("ARMv7", lines + ["RET"])[1]

    assert arm(["MOV R1,#5", "MOV R2,#3", "ADD R0,R1,R2"]) == 8
    assert arm(["MOV R1,#5", "MOV R2,#3", "SUB R0,R1,R2"]) == 2
    assert arm(["MOV R1,#3", "MOV R2,#10", "RSB R0,R1,R2"]) == 7
    assert arm(["MVN R1,#0", "MOV R2,#0",
                "ADDS R3,R1,#1", "ADC R0,R2,#0"]) == 1
    assert arm(["MOV R1,#10", "MOV R2,#3",
                "SUBS R3,R1,R2", "SBC R0,R2,#0"]) == 3
    assert arm(["MOV R1,#3", "MOV R2,#10", "RSC R0,R1,R2"]) == 6
    assert arm(["MOV R1,#0xFF", "MOV R2,#0x0F", "BIC R0,R1,R2"]) == 0xF0
    assert arm(["MOV R1,#0", "MVN R0,R1"]) == 0xFFFFFFFF
    assert arm(["MOV R1,#1", "ADD R0,R1,R1,LSL #4"]) == 0x11
    assert arm(["MOV R1,#1", "MOV R2,#4",
                "ADD R0,R1,R1,LSL R2"]) == 0x11
    assert arm(["MOV R1,#0x80", "MOV R2,#3",
                "MOV R0,R1,LSR R2"]) == 0x10
    assert arm(["MOV R1,#2", "MOV R2,#0", "ADDS R3,R2,#0",
                "MOV R0,R1,RRX"]) == 1

    assert arm(["MOV R1,#0", "TST R1,#1",
                "MOVEQ R0,#7", "MOVNE R0,#9"]) == 7
    assert arm(["MOV R1,#5", "TEQ R1,#5", "MOVEQ R0,#7"]) == 7
    assert arm(["MVN R1,#0", "CMN R1,#1", "MOVEQ R0,#7"]) == 7
    assert arm(["MOV R1,#5", "CMP R1,#3",
                "MOVGT R0,#1", "MOVLE R0,#2"]) == 1


def test_arm32_multiplies_psr_and_system():
    def arm(lines):
        return execute("ARMv7", lines + ["RET"])[1]

    assert arm(["MOV R1,#6", "MOV R2,#7", "MUL R0,R1,R2"]) == 42
    assert arm(["MOV R1,#6", "MOV R2,#7", "MOV R3,#2",
                "MLA R0,R1,R2,R3"]) == 44
    assert arm(["MOV R1,#6", "MOV R2,#7", "MOV R3,#50",
                "MLS R0,R1,R2,R3"]) == 8
    assert arm(["MOV R1,#0x10000", "MOV R2,#0x10000",
                "UMULL R4,R0,R1,R2"]) == 1
    assert arm(["MVN R1,#0", "MOV R2,#2",
                "SMULL R4,R0,R1,R2"]) == 0xFFFFFFFF
    assert arm(["MOV R1,#100", "MOV R2,#100", "MOV R4,#1",
                "MOV R3,#0", "UMLAL R4,R3,R1,R2", "MOV R0,R4"]) == 10001
    assert arm(["MOV R1,#2", "MOV R2,#3", "MOV R4,#10",
                "MOV R3,#0", "UMAAL R4,R3,R1,R2", "MOV R0,R4"]) == 16

    assert arm(["MOV R0,#1", "CMP R0,#1", "MRS R0,CPSR"]) == 0x60000010
    assert arm(["MOV R1,#0xF0000000", "MSR CPSR_f,R1",
                "MRS R0,CPSR"]) == 0xF0000010
    assert arm(["MOV R1,#1", "CLZ R0,R1"]) == 31
    assert arm(["MOVW R1,#0x5678", "MOVT R1,#0x1234",
                "REV R0,R1"]) == 0x78563412
    assert arm(["MOVW R1,#0x5678", "MOVT R1,#0x1234",
                "REV16 R0,R1"]) == 0x78563412
    assert arm(["MOVW R1,#0x80FF", "MOVT R1,#0x1234",
                "REVSH R0,R1"]) == 0xFFFFFF80
    assert arm(["MOV R1,#1", "RBIT R0,R1"]) == 0x80000000
    assert arm(["MOV R1,#20", "MOV R2,#3", "UDIV R0,R1,R2"]) == 6
    assert arm(["MOVW R1,#0xFFEC", "MOVT R1,#0xFFFF", "MOV R2,#3",
                "SDIV R0,R1,R2"]) == 0xFFFFFFFA
    assert arm(["MOVW R0,#0x5678", "MOVT R0,#0x1234"]) == 0x12345678


def test_arm32_addressing_block_transfers_and_branches():
    def arm(lines):
        return execute("ARMv7", lines + ["RET"])[1]

    assert arm(["MOV R1,#0x1000", "MOV R2,#0x42",
                "STR R2,[R1,#4]!", "LDR R0,[R1]"]) == 0x42
    assert arm(["MOV R1,#0x1000", "MOV R2,#0x42",
                "STR R2,[R1],#4", "SUB R0,R1,#0x1000"]) == 4
    assert arm(["MOV R1,#0x1000", "ADD R1,R1,#4", "MOV R2,#0x42",
                "STR R2,[R1,#-4]", "LDR R0,[R1,#-4]"]) == 0x42
    assert arm(["MOV R1,#0x1000", "MOV R2,#0x42", "MOV R3,#1",
                "STR R2,[R1,R3,LSL #2]",
                "LDR R0,[R1,R3,LSL #2]"]) == 0x42
    assert arm(["MOV R1,#0x1000", "MOVW R2,#0x1234",
                "STRH R2,[R1]", "LDRH R0,[R1]"]) == 0x1234
    assert arm(["MOV R1,#0x1000", "MOV R2,#0xF0",
                "STRB R2,[R1]", "LDRSB R0,[R1]"]) == 0xFFFFFFF0

    assert arm(["MOV R1,#0x1000", "ADD R1,R1,#0x10", "MOV R2,#1",
                "MOV R3,#2", "STMFD R1!,{R2,R3}",
                "LDMFD R1!,{R4,R0}"]) == 1
    assert arm(["MOV R1,#0x1000", "MOV R2,#1", "MOV R3,#2",
                "STMDB R1!,{R2,R3}", "LDMIA R1!,{R0}"]) == 1

    assert arm(["MOV R1,#0x1000", "MOV R2,#0x42", "STR R2,[R1]",
                "MOV R2,#0x99", "SWP R0,R2,[R1]"]) == 0x42
    assert arm(["MOV R1,#0x1000", "MOV R2,#0x42", "STRB R2,[R1]",
                "MOV R2,#0x99", "SWPB R0,R2,[R1]"]) == 0x42

    assert arm(["MOV R4,LR", "BL sub", "MOV R0,#1", "MOV LR,R4",
                "RET", "sub: MOV R0,#2", "BX LR"]) == 1
    assert arm(["MOV R4,LR", "ADR R1,sub", "BLX R1", "MOV R0,#1",
                "MOV LR,R4", "RET", "sub: MOV R0,#2", "BX LR"]) == 1


def test_arm_version_gating_and_26bit_legacy():
    mem, result, _ = execute("ARMv1", ["MOV R0,#7", "RET"])
    assert result == 7

    mem, result, _ = execute("ARMv1", [
        "MOV R0,#0", "CMP R0,#0", "MOV R1,PC", "MOV R0,R1", "RET"])
    assert result & 0xF0000000 == 0x60000000
    assert result & 0x03FFFFFF == 0x8010

    mem, result, _ = execute("ARMv1", [
        "MOV R4,LR", "BL sub", "MOV R0,#1", "MOV LR,R4",
        "MOV PC,LR", "sub: MOV R0,#2", "MOV PC,LR"])
    assert result == 1

    mem, result, _ = execute("ARMv1", [
        "LDR R0,[PC,#0]", "RET", "DD $1234"])
    assert result == 0x1234

    mem, result, _ = execute("ARMv1", [
        "LDR R0,value", "RET", "value: DD $1234"])
    assert result == 0x1234

    mem, result, _ = execute("ARMv1", [
        "LDRB R0,value", "RET", "value: DB $42"])
    assert result == 0x42

    mem, result, _ = execute("ARMv1", [
        "ADR R0,target", "ADD R0,R0,#3", "MOV PC,R0",
        "MOV R0,#0", "RET", "target: MOV R0,#1", "RET"])
    assert result == 1

    mem, result, _ = execute("ARMv1", [
        "MOV R0,#5", "CMP R0,#5", "MOV R12,LR", "BL sub",
        "MOV LR,R12", "BEQ yes", "MOV R0,#0", "RET",
        "yes: MOV R0,#1", "RET",
        "sub: MOV R1,#0x1000", "STMIA R1,{LR}",
        "MOVS R2,#1", "LDMIA R1,{PC}"])
    assert result == 1

    mem, result, _ = execute("ARMv1", [
        "MOV R0,#5", "CMP R0,#5", "MOV R12,LR", "BL sub",
        "MOV LR,R12", "BEQ yes", "MOV R0,#0", "RET",
        "yes: MOV R0,#1", "RET",
        "sub: MOV R1,#0x1000", "STR LR,[R1]",
        "MOVS R2,#1", "LDR PC,[R1]"])
    assert result == 1

    for line in ("MUL R0,R1,R2", "SWP R0,R1,[R2]", "MRS R0,CPSR",
                 "MSR CPSR_f,R0", "UMULL R0,R1,R2,R3",
                 "BX LR", "LDRH R0,[R1]"):
        with pytest.raises(AsmError):
            assemble("ARMv1", [line], 0x8000)

    mem, result, _ = execute("ARMv2", [
        "MOV R1,#6", "MOV R2,#7", "MUL R0,R1,R2", "RET"])
    assert result == 42

    mem, result, _ = execute("ARMv2", [
        "MOV R1,#0x1000", "MOV R2,#0x42", "STR R2,[R1]",
        "MOV R2,#0x99", "SWP R0,R2,[R1]", "LDR R3,[R1]",
        "ADD R0,R0,R3", "RET"])
    assert result == 0xDB
    assert mem[0x1000] == 0x99

    for line in ("MRS R0,CPSR", "MSR CPSR_f,R0",
                 "UMULL R0,R1,R2,R3", "BX LR", "LDRH R0,[R1]"):
        with pytest.raises(AsmError):
            assemble("ARMv2", [line], 0x8000)

    mem, result, _ = execute("ARMv3", [
        "MOV R0,#1", "CMP R0,#1", "MRS R0,CPSR", "MOV PC,LR"])
    assert result == 0x60000010

    mem, result, _ = execute("ARMv3", [
        "MOV R0,#0", "CMP R0,#0", "MOV R1,#0",
        "MSR CPSR_f,R1", "MRS R0,CPSR", "MOV PC,LR"])
    assert result == 0x10

    mem, result, _ = execute("ARMv3", [
        "MOV R1,#0xD3", "MSR CPSR_c,R1", "MRS R0,CPSR",
        "MOV PC,LR"])
    assert result == 0xD3

    mem, result, _ = execute("ARMv3", [
        "MOV R1,#5", "MOV R1,R1,LSL #28", "MSR SPSR_f,R1",
        "MRS R0,SPSR", "MOV PC,LR"])
    assert result == 0x50000000

    mem, result, _ = execute("ARMv3", [
        "MOV R0,#5", "CMP R0,#5", "MOV R1,#0",
        "MSR SPSR_f,R1", "MRS R0,CPSR", "MOV PC,LR"])
    assert result == 0x60000010

    mem, result, _ = execute("ARMv3", [
        "LDR R0,value", "RET", "value: DD $1234"])
    assert result == 0x1234

    mem, result, _ = execute("ARMv3", [
        "MOV R1,#0x100", "MOV R2,#0x100",
        "UMULL R0,R3,R1,R2", "MOV PC,LR"])
    assert result == 0x10000

    for line in ("BX LR", "LDRH R0,[R1]", "LDRSB R0,[R1]"):
        with pytest.raises(AsmError):
            assemble("ARMv3", [line], 0x8000)

    mem, result, _ = execute("ARMv4", [
        "MOV R1,#0x1000", "MOV R2,#0x42",
        "STRH R2,[R1]", "LDRH R0,[R1]", "BX LR"])
    assert result == 0x42

    mem, result, _ = execute("ARMv5", [
        "MOV R1,#1", "CLZ R0,R1", "BX LR"])
    assert result == 31
    with pytest.raises(AsmError):
        assemble("ARMv5", ["UDIV R0,R1,R2"], 0x8000)


def test_armv5te_dsp_and_dual_transfers():
    def arm5(lines):
        return execute("ARMv5", lines + ["BX LR"])[1]

    assert arm5(["MOV R1,#0x1000", "MOV R2,#3", "MOV R3,#4",
                 "STRD R2,R3,[R1,#8]", "LDRD R4,R5,[R1,#8]",
                 "MOV R0,R4"]) == 3
    assert arm5(["MOV R1,#0x1000", "MOV R2,#3", "MOV R3,#4",
                 "STRD R2,R3,[R1]", "LDRD R4,R5,[R1],#8",
                 "SUB R0,R1,#0x1000"]) == 8
    assert arm5(["MOV R1,#0x1000", "MOV R2,#3", "MOV R3,#4",
                 "STRD R2,R3,[R1,#8]!", "LDRD R4,R5,[R1]",
                 "MOV R0,R5"]) == 4
    assert arm5(["MOV R1,#0x1000", "MOV R2,#3", "MOV R3,#4",
                 "STRD R2,R3,[R1]", "MOV R6,#0",
                 "LDRD R4,R5,[R1,R6]", "MOV R0,R5"]) == 4

    assert arm5(["MOV R1,#1", "MOV R2,#2", "QADD R0,R1,R2"]) == 3
    assert arm5(["MOV R1,#5", "MOV R2,#2", "QSUB R0,R1,R2"]) == 3
    assert arm5(["MOV R1,#3", "MOV R2,#2", "QDADD R0,R1,R2"]) == 7
    assert arm5(["MOV R1,#10", "MOV R2,#2", "QDSUB R0,R1,R2"]) == 6
    assert arm5(["MVN R1,#0x80000000", "MOV R2,#1",
                 "QADD R0,R1,R2", "MRS R3,CPSR",
                 "MOV R0,R3,LSR #27", "AND R0,R0,#1"]) == 1
    assert arm5(["MOV R1,#1", "MOV R1,R1,LSL #31", "MOV R2,#1",
                 "QSUB R0,R1,R2", "MRS R3,CPSR",
                 "MOV R0,R3,LSR #27", "AND R0,R0,#1"]) == 1

    assert arm5(["MOV R1,#0x12", "MOV R2,#0x34",
                 "SMULBB R0,R1,R2"]) == 0x3A8
    assert arm5(["MOV R1,#0x12", "MOV R1,R1,LSL #16",
                 "MOV R2,#0x34", "SMULTB R0,R1,R2"]) == 0x3A8
    assert arm5(["MOV R1,#0x12", "MOV R2,#0x34", "MOV R3,#1",
                 "SMLABB R0,R1,R2,R3"]) == 0x3A9
    assert arm5(["MOV R1,#0x12", "MOV R2,#0x34", "MOV R4,#0",
                 "MOV R3,#0", "SMLALBB R4,R3,R1,R2",
                 "MOV R0,R4"]) == 0x3A8
    assert arm5(["MOV R1,#1", "MOV R1,R1,LSL #16", "MOV R2,#0x34",
                 "SMULWB R0,R1,R2"]) == 0x34
    assert arm5(["MOV R1,#1", "MOV R1,R1,LSL #16", "MOV R2,#0x34",
                 "MOV R3,#7", "SMLAWB R0,R1,R2,R3"]) == 0x3B

    for line in ("LDRD R0,R1,[R2]", "QADD R0,R1,R2",
                 "SMULBB R0,R1,R2"):
        with pytest.raises(AsmError):
            assemble("ARMv4", [line], 0x8000)


def test_armv6_media_and_system_extensions():
    def arm7(lines):
        return execute("ARMv7", lines + ["BX LR"])[1]

    assert arm7(["MOVW R1,#0x0201", "MOVW R2,#0x0201",
                 "SADD8 R0,R1,R2"]) == 0x0402
    assert arm7(["MOVW R1,#0x0001", "MOVT R1,#0x0002",
                 "MOVW R2,#0x0001", "MOVT R2,#0x0002",
                 "SADD16 R0,R1,R2"]) == 0x00040002
    assert arm7(["MOVW R1,#0x0001", "MOVT R1,#0x0002",
                 "MOVW R2,#0x0003", "MOVT R2,#0x0004",
                 "SASX R0,R1,R2"]) == 0x0005FFFD
    assert arm7(["MOVW R1,#0x0001", "MOVT R1,#0x0002",
                 "MOVW R2,#0x0003", "MOVT R2,#0x0004",
                 "SSAX R0,R1,R2"]) == 0xFFFF0005
    assert arm7(["MOVW R1,#0x7F7F", "MOVW R2,#0x0101",
                 "QADD8 R0,R1,R2"]) == 0x7F7F
    assert arm7(["MOVW R1,#0x0006", "MOVT R1,#0x0008",
                 "MOVW R2,#0x0002", "MOVT R2,#0x0004",
                 "SHADD16 R0,R1,R2"]) == 0x00060004
    assert arm7(["MOVW R1,#0xFF01", "MOVW R2,#0x0102",
                 "UADD8 R0,R1,R2"]) == 0x00000003
    assert arm7(["MOVW R1,#0x0001", "MOVW R2,#0x0100",
                 "SADD8 R3,R1,R2", "SEL R0,R1,R2"]) == 0x0001

    assert arm7(["MOVW R1,#0x5678", "MOVT R1,#0x1234",
                 "MOVW R2,#0xABCD",
                 "PKHBT R0,R1,R2,LSL #16"]) == 0xABCD5678
    assert arm7(["MOVW R1,#0x5678", "MOVT R1,#0x1234",
                 "MOVW R2,#0xABCD",
                 "PKHTB R0,R1,R2,ASR #16"]) == 0x12340000

    assert arm7(["MOVW R1,#0x80FF", "SXTB R0,R1"]) == 0xFFFFFFFF
    assert arm7(["MOVW R1,#0x8000", "SXTH R0,R1"]) == 0xFFFF8000
    assert arm7(["MOVW R1,#0x80FF", "UXTB R0,R1"]) == 0xFF
    assert arm7(["MOVW R1,#0x8000", "UXTH R0,R1"]) == 0x8000
    assert arm7(["MOVW R1,#0x80FF", "SXTB16 R0,R1"]) == 0x0000FFFF
    assert arm7(["MOVW R1,#0x80FF", "UXTB16 R0,R1"]) == 0xFF
    assert arm7(["MOVW R1,#0x10", "MOVW R2,#0x80FF",
                 "SXTAB R0,R1,R2"]) == 0x0F

    assert arm7(["MOV R0,#7", "WFI", "WFE", "SEV", "YIELD",
                 "DMB SY", "DSB", "ISB", "CLREX"]) == 7

    for line in ("SADD16 R0,R1,R2", "PKHBT R0,R1,R2",
                 "SXTB R0,R1", "DMB"):
        with pytest.raises(AsmError):
            assemble("ARMv5", [line], 0x8000)


def test_armv6v7_bitfield_saturate_dsp_and_exclusives():
    def arm7(lines):
        return execute("ARMv7", lines + ["BX LR"])[1]

    assert arm7(["MOVW R1,#0x80FF", "SBFX R0,R1,#8,#8"]) == 0xFFFFFF80
    assert arm7(["MOVW R1,#0x80FF", "UBFX R0,R1,#8,#8"]) == 0x80
    assert arm7(["MOVW R1,#0x5678", "MOVW R2,#0x000F",
                 "BFI R1,R2,#4,#8", "MOV R0,R1"]) == 0x50F8
    assert arm7(["MOVW R1,#0xFFFF", "BFC R1,#4,#8",
                 "MOV R0,R1"]) == 0xF00F

    assert arm7(["MOVW R1,#0x1234", "SSAT R0,#8,R1"]) == 0x7F
    assert arm7(["MOVW R1,#0x1234", "SSAT R0,#8,R1,LSL #4"]) == 0x7F
    assert arm7(["MOVW R1,#0x1234", "USAT R0,#8,R1"]) == 0xFF
    assert arm7(["MOVW R1,#0x1234", "SSAT16 R0,#8,R1"]) == 0x7F
    assert arm7(["MOVW R1,#0x1234", "USAT16 R0,#8,R1"]) == 0xFF

    assert arm7(["MOVW R1,#0x0002", "MOVT R1,#0x0003",
                 "MOVW R2,#0x0004", "MOVT R2,#0x0005",
                 "SMUAD R0,R1,R2"]) == 0x17
    assert arm7(["MOVW R1,#0x0002", "MOVT R1,#0x0003",
                 "MOVW R2,#0x0004", "MOVT R2,#0x0005",
                 "SMUSD R0,R1,R2"]) == 0xFFFFFFF9
    assert arm7(["MOVW R1,#0x0002", "MOVT R1,#0x0003",
                 "MOVW R2,#0x0004", "MOVT R2,#0x0005",
                 "MOV R3,#10", "SMLAD R0,R1,R2,R3"]) == 0x21
    assert arm7(["MOVW R1,#0x0002", "MOVT R1,#0x0003",
                 "MOVW R2,#0x0004", "MOVT R2,#0x0005",
                 "MOV R3,#10", "SMLSD R0,R1,R2,R3"]) == 3
    assert arm7(["MOVW R1,#0x0002", "MOVW R2,#0x0004",
                 "MOV R4,#0", "MOV R3,#0",
                 "SMLALD R4,R3,R1,R2", "MOV R0,R4"]) == 8
    assert arm7(["MOVW R1,#0x0000", "MOVT R1,#0x4000",
                 "MOV R2,#4", "SMMUL R0,R1,R2"]) == 1
    assert arm7(["MOVW R1,#0x0000", "MOVT R1,#0x4000",
                 "MOV R2,#4", "MOV R3,#5",
                 "SMMLA R0,R1,R2,R3"]) == 6
    assert arm7(["MOVW R1,#0x0000", "MOVT R1,#0x4000",
                 "MOV R2,#4", "MOV R3,#5",
                 "SMMLS R0,R1,R2,R3"]) == 4
    assert arm7(["MOVW R1,#0x0102", "MOVW R2,#0x0304",
                 "USAD8 R0,R1,R2"]) == 4
    assert arm7(["MOVW R1,#0x0102", "MOVW R2,#0x0304",
                 "MOV R3,#5", "USADA8 R0,R1,R2,R3"]) == 9

    assert arm7(["MOV R1,#0x1000", "MOV R2,#0x42", "STR R2,[R1]",
                 "LDREX R0,[R1]"]) == 0x42
    assert arm7(["MOV R1,#0x1000", "LDREX R3,[R1]",
                 "MOV R4,#0x99", "STREX R0,R4,[R1]"]) == 0
    assert arm7(["MOV R1,#0x1000", "LDREX R3,[R1]",
                 "MOV R1,#0x2000", "STREX R0,R3,[R1]"]) == 1

    assert arm7(["MOV R0,#7", "PLD [R1,#16]"]) == 7

    for line in ("SBFX R0,R1,#8,#8", "LDREX R0,[R1]"):
        with pytest.raises(AsmError):
            assemble("ARMv6", [line], 0x8000)
    for line in ("SSAT R0,#8,R1", "SMUAD R0,R1,R2"):
        with pytest.raises(AsmError):
            assemble("ARMv5", [line], 0x8000)


def test_thumb1_full_instruction_set():
    mem, result, _ = execute("THUMB", [
        "MOVS R0,#1", "LSL R0,R0,#4", "MOVS R1,#3",
        "ADD R0,R1", "SUB R0,R1", "MOV R2,R0",
        "CMP R2,#0x10", "BEQ ok", "MOVS R0,#0",
        "B done", "ok: MOVS R0,#1", "done: BX LR"])
    assert result == 1

    mem, result, _ = execute("THUMB", [
        "MOVS R1,#0x10", "MOVS R0,#0x42", "STRB R0,[R1]",
        "LDRB R2,[R1]", "MOVS R3,#0x20", "STR R2,[R3]",
        "LDR R0,[R3]", "BX LR"])
    assert result == 0x42
    assert mem[0x10] == 0x42

    mem, result, _ = execute("THUMB", [
        "MOVS R1,#0x30", "MOVS R0,#7", "STRH R0,[R1]",
        "LDRH R2,[R1]", "MOVS R3,#0x40", "STR R2,[R3]",
        "LDR R0,[R3]", "BX LR"])
    assert result == 7

    mem, result, _ = execute("THUMB", [
        "MOVS R1,#0x50", "MOVS R0,#1", "MOVS R2,#2",
        "STMIA R1!,{R0,R2}", "MOVS R1,#0x50", "LDMIA R1!,{R3,R0}",
        "BX LR"])
    assert result == 1
    assert mem[0x50:0x58] == b"\x01\x00\x00\x00\x02\x00\x00\x00"

    mem, result, _ = execute("THUMB", [
        "MOVS R0,#5", "PUSH {R0}", "MOVS R0,#0", "POP {R1}",
        "MOV R0,R1", "BX LR"])
    assert result == 5

    mem, result, _ = execute("THUMB", [
        "MOVS R0,#9", "SWI #0", "BKPT #0", "MOVS R0,#0", "BX LR"])
    assert result == 9

    code, _, _ = assemble("THUMB", [
        "LSL R0,R1,#2", "AND R0,R1", "LDRB R0,[R1,R2]",
        "STRH R0,[R1,#4]", "PUSH {R0,R1}", "LDMIA R0!,{R1,R2}",
        "B $8010", "BEQ $8010", "BL $8010", "BX LR"], 0x8000)
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(code)] = code
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("THUMB", mem, addr, 1)[0]
        assert assemble("THUMB", [row[2]], addr)[0] == row[1]
        addr += len(row[1])


def test_armv3_cpsr_mode_register_banking():
    lines = [
        "MOV R13,#0x1000", "MOV R0,#0x12", "MSR CPSR_c,R0",
        "MOV R13,#0x2000", "MSR CPSR_c,#0x10", "MSR CPSR_c,R0",
        "MOV R0,R13", "MSR CPSR_c,#0x10", "MOV R15,R14",
    ]
    code, _, _ = assemble("ARMv3", lines, 0x8000)
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(code)] = code
    assert run("ARMv3", mem, 0x8000) == 0x2000


def test_armv8_scalar_fp_conversions():
    def arm8(lines):
        code, _, _ = assemble("ARMv8", lines + ["RET"], 0x8000)
        mem = bytearray(65536)
        mem[0x8000:0x8000 + len(code)] = code
        return run("ARMv8", mem, 0x8000)

    assert arm8(["MOV W1,#5", "SCVTF S0,W1", "FCVTZS W0,S0"]) == 5
    assert arm8(["MOVN W1,#4", "SCVTF S0,W1", "FCVTZS W0,S0"]) ==         0xFFFFFFFB
    assert arm8(["MOV X1,#5", "UCVTF D0,X1", "FCVTZU X0,D0"]) == 5

    lines = ["MOV W1,#5", "SCVTF S0,W1", "FCVT D0,S0",
             "FCVT S0,D0", "FCVTZS W0,S0"]
    code, _, _ = assemble("ARMv8", lines + ["RET"], 0x8000)
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("ARMv8", mem, addr, 1)[0]
        rows.append(row[2])
        addr += len(row[1])
    assert assemble("ARMv8", rows, 0x8000)[0] == code
