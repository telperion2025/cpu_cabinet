# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Direct assembler/emulator unit tests."""

import pytest

from cpu_cabinet.asm import AsmError, assemble, normalize_cpu, run


def execute(cpu, lines, origin=0x8000):
    mem = bytearray(65536)
    code, end, labels = assemble(cpu, lines, origin)
    mem[origin:origin + len(code)] = code
    result = run(cpu, mem, origin)
    return mem, result, end, labels


def test_6502_alu_stack_index_jsr():
    mem, _, _, _ = execute("6502", [
        "LDA #10", "ADC #5", "STA $1000", "LDA $1000", "CMP #15",
        "BEQ ok", "LDA #0", "STA $1001", "ok: RTS"])
    assert mem[0x1000] == 15 and mem[0x1001] == 0

    mem, _, _, _ = execute("6502", [
        "LDA #1", "PHA", "LDA #2", "PLA", "STA $1000", "RTS"])
    assert mem[0x1000] == 1

    mem, _, _, _ = execute("6502", [
        "LDX #1", "LDA data,X", "STA $1000", "RTS", "data: .byte 10,20,30"])
    assert mem[0x1000] == 20

    mem, _, _, _ = execute("6502", [
        "JSR sub", "STA $1000", "RTS", "sub: LDA #42", "RTS"])
    assert mem[0x1000] == 42


def test_z80_ld_djnz():
    mem, _, _, _ = execute("Z80", [
        "LD B,3", "loop: DJNZ loop", "LD A,B", "LD ($1000),A", "RET"])
    assert mem[0x1000] == 0
    mem, _, _, _ = execute("Z80", [
        "LD HL,$1000", "LD A,65", "LD (HL),A", "RET"])
    assert mem[0x1000] == 65


def test_arm32_data_load_store():
    mem, _, _, _ = execute("ARMv7", [
        "MOV R1,#0x1000", "MOV R2,#5", "SUB R2,R2,#2",
        "STR R2,[R1]", "BX LR"])
    assert mem[0x1000] == 3
    mem, result, _, _ = execute("ARMv7", [
        "MOV R1,#0x1000", "MOV R2,#65", "STR R2,[R1]",
        "LDR R3,[R1]", "MOV R4,#0x1000", "ADD R4,R4,#4",
        "STR R3,[R4]", "BX LR"])
    assert mem[0x1004] == 65
    _, result, _, _ = execute("ARMv7", ["MOV R0,#7", "BX LR"])
    assert result == 7


def test_arm64_data_load_store():
    mem, _, _, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#5", "SUB X2,X2,#2",
        "STR X2,[X1]", "RET"])
    assert mem[0x1000] == 3
    mem, _, _, _ = execute("ARMv8", [
        "MOV X1,#0x1000", "MOV X2,#65", "STR X2,[X1]",
        "LDR X3,[X1]", "MOV X4,#0x1008", "STR X3,[X4]", "RET"])
    assert mem[0x1008] == 65
    _, result, _, _ = execute("ARMv8", ["MOV X0,#7", "RET"])
    assert result == 7


def test_word_directive_and_labels():
    code, end, labels = assemble("6502", [
        "A: .word $1234", "B: .byte 1,2", "RTS"], 0x8000)
    assert labels["A"] == 0x8000 and labels["B"] == 0x8002
    assert code[:4] == b"\x34\x12\x01\x02"


def test_asm_errors():
    with pytest.raises(AsmError):
        normalize_cpu("VAX")
    with pytest.raises(AsmError):
        assemble("6502", ["BNE missing"], 0x8000)
    with pytest.raises(AsmError):
        assemble("6502", ["LDA ($10"], 0x8000)
    with pytest.raises(AsmError):
        assemble("Z80", ["LD X,1"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv7", ["MOV R99,#1"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["MOV X99,#1"], 0x8000)


def test_assembler_range_and_immediate_errors():
    with pytest.raises(AsmError):
        assemble("6502", ["BEQ 0x9000"], 0x8000)
    with pytest.raises(AsmError):
        assemble("Z80", ["JR 0x9000"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv7", ["MOV R0,#0x12345678"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["MOV X0,#-1"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["LDR X0,[X1,#0x10000]"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["LSL X0,X1,#64"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["BFI X0,X1,#60,#8"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["MOVK X0,#0x10000"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["LDP X0,X1,[X2,#4]"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["AND X0,X1,#0x12345678"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["AND W0,W1,#0xFFFFFFFF"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["ORR W0,W1,#0x12345678"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["LDUR X0,[X1,#256]"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["LDUR X0,[X1],#8"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["LDR X0,[X1,X2,LSL #4]"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["LDR X0,[X1,W2,LSL #3]"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["LDR X0,[X1,X2,UXTW]"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["STXR X2,X0,[X1]"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["STXP X3,X0,X1,[X2]"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["LDXP X0,W1,[X2]"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["LDXR X0,[X1,#8]"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["LDAXR X0,[X1],#8"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["SMULH W0,W1,W2"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["SMADDL X0,X1,W2,X3"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["LDNP X0,X1,[X2,#16]!"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["MRS W0,NZCV"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["MRS X0,BOGUS"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["MSR NZCV,W0"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["CCMP W0,W1,#16,EQ"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["CCMP W0,#32,#0,EQ"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["CCMP W0,W1,#0,XX"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68000", ["CINVA #4"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68000", ["CINVL #1,D0"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68000", ["PMOVE D0,TC"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68000", ["PMOVE (A0),BOGUS"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68000", ["PMOVEFD TC,(A0)"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68000", ["PLOADR #5,D0"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68020", ["PBBS $8010"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68000", ["PFLUSH #3,#8"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68000", ["PTESTR #5,(A0),#8"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68000", ["PTESTR #5,(A0),#7,D0"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["FADD S0,D1,S2"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["FADD S0,S1,X2"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["FMOV S0,X1"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["FMOV D0,W1"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["FCMP S0,#1.0"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv8", ["FCMP S0,D1"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv1", ["LDR R0,$A000"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv1", ["LDRB R0,$A000"], 0x8000)
    with pytest.raises(AsmError):
        assemble("ARMv1", ["STR R0,$8010"], 0x8000)


def test_68k_model_gating():
    with pytest.raises(AsmError):
        assemble("68010", ["MULU.L #10,D0"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68020", ["PMOVE (A0),TC"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68030", ["CINVA #3"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68040", ["LPSTOP #$2700"], 0x8000)
    with pytest.raises(AsmError):
        assemble("68030", ["PSAVE (A0)"], 0x8000)

    assert assemble("68010", ["MOVEC D0,VBR"], 0x8000)[0]
    assert assemble("68020", ["MULU.L #10,D0"], 0x8000)[0]
    assert assemble("68020+68851", ["PMOVE (A0),TC"], 0x8000)[0]
    assert assemble("68030", ["PMOVE (A0),TC"], 0x8000)[0]
    assert assemble("68040", ["CINVA #3"], 0x8000)[0]
    assert assemble("68060", ["LPSTOP #$2700"], 0x8000)[0]
    # The plain 68000 selector remains the permissive family mode.
    assert assemble("68000", ["PMOVE (A0),TC"], 0x8000)[0]
