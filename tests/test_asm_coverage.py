# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Broader instruction coverage for the extended assembler backends."""

from cpu_cabinet.asm import AsmError, assemble, run


def execute(cpu, lines, origin=0x8000):
    mem = bytearray(65536)
    code, end, labels = assemble(cpu, lines, origin)
    mem[origin:origin + len(code)] = code
    return mem, run(cpu, mem, origin)


def test_68k_byte_word_and_addressing_modes():
    mem, result = execute("68000", [
        "MOVEA.L #$1000,A0", "MOVE.B #65,(A0)",
        "MOVE.B (A0),D0", "MOVE.W #0x1234,2(A0)",
        "MOVE.W 2(A0),D1", "MOVE.L #0x5678,D2",
        "MOVE.L D2,-(A0)", "MOVE.L (A0)+,D3",
        "MOVE.L D3,$1008", "MOVE.L D1,D0", "RTS"])
    assert mem[0x1000] == 65
    assert mem[0x1002:0x1004] == b"\x12\x34"
    assert result == 0x1234


def test_68k_clr_tst_inc_dec_lea_jmp():
    mem, result = execute("68000", [
        "MOVEA.L #$1000,A0", "MOVE.L #5,(A0)",
        "TST.L (A0)", "INC.L (A0)", "DEC.L (A0)",
        "CLR.L 4(A0)", "MOVE.L #9,(A0)",
        "LEA 4(A0),A1", "MOVE.L #7,(A1)",
        "JMP next", "MOVE.L #0,D0", "next: MOVE.L (A1),D0", "RTS"])
    assert mem[0x1000:0x1004] == b"\x00\x00\x00\x09"
    assert mem[0x1004:0x1008] == b"\x00\x00\x00\x07"
    assert result == 7


def test_68k_dbra_and_conditional_branches():
    _, result = execute("68000", [
        "MOVEQ #0,D0", "MOVEQ #2,D1",
        "loop: ADDQ #1,D0", "CMP.B #2,D0", "BGT done",
        "DBRA D1,loop", "done: RTS"])
    assert result == 3


def test_65816_alu_stack_and_store_forms():
    mem, result = execute("65816", [
        "REP #$30", "LDA #$0F0F", "STA $1000",
        "LDA #$00FF", "AND $1000", "STA $1002",
        "LDA #$F000", "ORA #$000F", "STA $1004",
        "LDA #$FFFF", "EOR #$00FF", "STA $1006",
        "LDA #5", "INC $1008", "DEC $1008",
        "STZ $100A", "LDX #$1234", "STX $100C",
        "PHX", "PLX", "TXA", "RTS"])
    assert mem[0x1002:0x1004] == b"\x0f\x00"
    assert mem[0x1004:0x1006] == b"\x0f\xf0"
    assert mem[0x1006:0x1008] == b"\x00\xff"
    assert mem[0x100C:0x100E] == b"\x34\x12"
    assert result == 0x1234


def test_65816_subroutines_and_branches():
    _, result = execute("65816", [
        "LDA #3", "STA $1000", "LDA #3", "CMP $1000",
        "BEQ done", "LDA #0", "BRA end",
        "done: JSR sub", "end: RTS", "sub: LDA #4", "RTS"])
    assert result == 4


def test_6800_alu_shift_and_jump():
    mem, result = execute("6800", [
        "LDAA #1", "ASLA", "LSRA", "ROLA", "RORA",
        "STAA $1000", "LDAA #5", "NEGA", "COMA",
        "STAA $1001", "LDX #$1002", "LDAA #9", "STAA 0,X",
        "JMP next", "LDAA #0", "next: LDAA 0,X", "RTS"])
    assert mem[0x1000] == 1
    assert result == 9


def test_6800_all_alu_and_branches():
    _, result = execute("6800", [
        "LDAA #6", "ANDA #7", "ORAA #8", "EORA #1",
        "ADDA #1", "SUBA #2", "CMPA #14", "BNE bad",
        "LDAA #1", "BRA done", "bad: LDAA #0",
        "done: SEI", "CLI", "CLC", "SEC", "CLV", "SEV", "RTS"])
    assert result == 1


def test_6809_alu_prefixed_indexed_and_jump():
    mem, result = execute("6809", [
        "LDA #6", "ANDA #7", "ORA #8", "EORA #1",
        "ADDA #1", "SUBA #2", "CMPA #14", "BNE bad",
        "LDA #1", "BRA done", "bad: LDA #0", "done:",
        "LDX #$1000", "LDA #9", "STA 0,X", "LDA 0,X",
        "LDY #$1002", "STY 4,X", "JMP next", "LDA #0",
        "next: RTS"])
    assert mem[0x1000] == 9
    assert mem[0x1004:0x1006] == b"\x10\x02"
    assert result == 9


def test_88000_logical_and_immediate_forms():
    mem, result = execute("88000", [
        "ADDU R10,R0,#0x1000", "ADDU R2,R0,#0x0F",
        "AND R3,R2,#0x07", "OR R4,R3,#0x10",
        "XOR R5,R4,#0x01", "SUBU R6,R5,#1",
        "ST R6,0(R10)", "LD R0,0(R10)", "RET"])
    assert mem[0x1000:0x1004] == b"\x00\x00\x00\x15"
    assert result == 0x15


def test_88000_conditional_branches_with_register():
    _, result = execute("88000", [
        "ADDU R2,R0,#5", "CMP R3,R2,#5", "BEQ R3,done",
        "ADDU R0,R0,#9", "BRA end", "done: ADDU R0,R0,#1",
        "end: RET"])
    assert result == 1


def test_powerpc_add_sub_and_branches():
    mem, result = execute("PowerPC", [
        "LI R10,0x1000", "LI R2,5", "LI R3,2",
        "ADD R4,R2,R3", "SUBF R5,R3,R2", "STW R4,0(R10)",
        "STW R5,4(R10)", "ORI R6,R4,1", "LWZ R3,0(R10)",
        "CMPWI R3,7", "BEQ ok", "LI R3,0", "B done",
        "ok: LI R3,1", "done: BLR"])
    assert mem[0x1000:0x1004] == b"\x00\x00\x00\x07"
    assert mem[0x1004:0x1008] == b"\x00\x00\x00\x03"
    assert result == 1


def test_powerpc_lis_mtlr_and_cmpw():
    mem, result = execute("PowerPC", [
        "LI R10,0x1000", "LIS R11,0x1", "STW R11,0(R10)",
        "LI R10,5", "LI R2,0",
        "loop: ADDI R2,R2,1", "CMPW R2,R10", "BLT loop",
        "MR R3,R2", "BLR"])
    assert mem[0x1000:0x1004] == b"\x00\x01\x00\x00"
    assert result == 5


def test_new_backend_error_paths():
    cases = [
        ("68000", ["MOVE.L #$1000,D0", "MOVEQ #200,D1"]),
        ("68000", ["MOVE.L #$1000,D0", "ADDQ #9,D0"]),
        ("65816", ["LDA (foo)"]),
        ("6800", ["LDAA #1", "BRA 0x9000"]),
        ("6809", ["LDA #1", "BNE 0x9000"]),
        ("88000", ["ADDU R99,R0,#1"]),
        ("PowerPC", ["LI R99,1"]),
    ]
    for cpu, lines in cases:
        try:
            assemble(cpu, lines, 0x8000)
        except AsmError:
            continue
        raise AssertionError("expected AsmError for %s" % cpu)
