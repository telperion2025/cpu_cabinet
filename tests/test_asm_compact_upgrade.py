# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Coverage added while raising AVR, MIPS, PowerPC and SH-2 to moderate."""

from cpu_cabinet.asm import assemble, disassemble, run


def execute(cpu, lines, origin=0x8000):
    code, _, _ = assemble(cpu, lines, origin)
    mem = bytearray(65536)
    mem[origin:origin + len(code)] = code
    return mem, run(cpu, mem, origin)


def test_avr_flags_skip_bits_and_displacement():
    _, result = execute("AVR", [
        "LDI R24,0x7F", "LDI R25,1", "ADD R24,R25",
        "BRVS bad", "LDI R24,1", "RET", "bad: LDI R24,9", "RET"])
    assert result == 9                    # signed overflow

    _, result = execute("AVR", [
        "LDI R24,5", "LDI R25,5", "CPSE R24,R25",
        "LDI R24,1", "LDI R24,7", "RET"])
    assert result == 7

    _, result = execute("AVR", [
        "LDI R24,0", "SBI 0x10,2", "SBIC 0x10,2",
        "LDI R24,3", "RET"])
    assert result == 3

    _, result = execute("AVR", [
        "LDI R24,0x55", "BST R24,0", "CLT", "BLD R24,0",
        "MOV R24,R24", "RET"])
    assert result == 0x54

    _, result = execute("AVR", [
        "LDI R30,0", "LDI R31,2", "LDI R24,0xAB",
        "STD Z+1,R24", "LDI R24,0", "LDD R24,Z+1", "RET"])
    assert result == 0xAB

    _, result = execute("AVR", [
        "SEI", "BRBS 7,ok", "LDI R24,0", "RET",
        "ok: LDI R24,1", "RET"])
    assert result == 1


def test_mips_multiply_divide_shifts_and_sized_loads():
    _, result = execute("MIPS", [
        "ADDI $V0,$ZERO,5", "ADDI $V1,$ZERO,3",
        "MULT $V0,$V1", "MFLO $A0", "ADDIU $V0,$A0,0",
        "SYSCALL"])
    assert result == 15

    _, result = execute("MIPS", [
        "ADDI $V0,$ZERO,7", "ADDI $V1,$ZERO,2",
        "DIV $V0,$V1", "MFHI $A0", "ADDIU $V0,$A0,0",
        "SYSCALL"])
    assert result == 1

    _, result = execute("MIPS", [
        "ADDI $T0,$ZERO,1", "SLLV $V0,$T0,$T0", "SYSCALL"])
    assert result == 2

    _, result = execute("MIPS", [
        "ADDI $V0,$ZERO,300", "SB $V0,0($ZERO)",
        "LBU $V0,0($ZERO)", "SYSCALL"])
    assert result == 44

    _, result = execute("MIPS", [
        "ADDI $V0,$ZERO,5", "B skip", "ADDI $V0,$ZERO,9",
        "skip: SYSCALL"])
    assert result == 5


def test_ppc_arithmetic_logical_shifts_and_special_registers():
    _, result = execute("PowerPC", [
        "LI R3,5", "LI R4,3", "MULLW R3,R3,R4", "BLR"])
    assert result == 15

    _, result = execute("PowerPC", [
        "LI R3,7", "LI R4,2", "SUBFC R3,R3,R4", "BLR"])
    assert result == 5

    _, result = execute("PowerPC", [
        "LI R3,1", "LI R4,4", "SLW R3,R3,R4", "BLR"])
    assert result == 16

    _, result = execute("PowerPC", [
        "LI R3,0x80", "SRWI R3,R3,3", "BLR"])
    assert result == 16

    _, result = execute("PowerPC", [
        "LIS R3,0x8000", "LI R4,1", "SRAW R3,R3,R4", "BLR"])
    assert result == 0xC0000000

    _, result = execute("PowerPC", [
        "MFLR R5", "LI R3,5", "MTLR R3", "MFLR R4",
        "MR R3,R4", "MTLR R5", "BLR"])
    assert result == 5

    _, result = execute("PowerPC", [
        "LI R3,0x12", "STB R3,0(R0)", "LBZ R3,0(R0)", "BLR"])
    assert result == 0x12


def test_sh2_comparisons_shifts_and_gbr_byte_ops():
    _, result = execute("SH2", [
        "MOV #5,R1", "MOV #3,R2", "CMP/HS R2,R1",
        "BF bad", "MOV #7,R0", "RTS", "bad: MOV #9,R0", "RTS"])
    assert result == 7

    _, result = execute("SH2", [
        "MOV #3,R1", "MOV #5,R2", "CMP/HI R2,R1",
        "BT bad", "MOV #7,R0", "RTS", "bad: MOV #9,R0", "RTS"])
    assert result == 7

    _, result = execute("SH2", [
        "MOV #1,R1", "SHLL2 R1", "MOV R1,R0", "RTS"])
    assert result == 4

    _, result = execute("SH2", [
        "MOV #1,R1", "SHLL8 R1", "MOV R1,R0", "RTS"])
    assert result == 256

    _, result = execute("SH2", [
        "MOV #0x30,R0", "MOV #0x15,R2", "MOV.B R2,@R0",
        "MOV #0,R1", "LDC R1,GBR", "AND.B #0xF0,@(R0,GBR)",
        "MOV.B @R0,R3", "MOV R3,R0", "RTS"])
    assert result == 0x10


def test_compact_upgrade_roundtrips():
    programs = {
        "AVR": [
            "LDI R24,1", "ADD R24,R25", "CPSE R24,R25",
            "SBRC R24,0", "SBIC 0x10,0", "SBI 0x10,1",
            "BLD R24,0", "BST R24,0", "LDD R24,Z+1",
            "STD Z+2,R24", "MULS R16,R17", "FMUL R16,R17",
            "SEI", "CLI", "RETI", "SLEEP", "WDR", "BREAK",
            "SPM", "EIJMP", "EICALL", "ELPM R0,Z", "SET",
            "CLT", "XCH Z,R0", "BRBS 1,$8000", "BRBC 2,$8000",
        ],
        "MIPS": [
            "ADDI $V0,$ZERO,5", "MULT $V0,$V1", "DIV $V0,$V1",
            "MFHI $A0", "MFLO $A0", "MTHI $A0", "MTLO $A0",
            "SLLV $V0,$T0,$T0", "SRLV $V0,$T0,$T0",
            "SRAV $V0,$T0,$T0", "BLEZ $V0,$8000",
            "BGTZ $V0,$8000", "LB $V0,0($ZERO)", "LBU $V0,0($ZERO)",
            "LH $V0,0($ZERO)", "LHU $V0,0($ZERO)",
        ],
        "PowerPC": [
            "LI R3,5", "MULLW R3,R3,R4", "DIVW R3,R3,R4",
            "ADDIC R3,R3,1", "SLW R3,R3,R4", "SRAW R3,R3,R4",
            "AND R3,R3,R4", "OR R3,R3,R4", "XOR R3,R3,R4",
            "MFLR R3", "MTLR R3", "MFCTR R3", "MTCTR R3",
            "LBZ R3,0(R4)", "STB R3,0(R4)", "LHZ R3,0(R4)",
            "STH R3,0(R4)",
        ],
        "SH2": [
            "MOV #5,R1", "CMP/HS R2,R1", "CMP/HI R2,R1",
            "CMP/PZ R1", "CMP/PL R1", "SHLL2 R1", "SHLR2 R1",
            "SHLL8 R1", "SHLR8 R1", "SHLL16 R1", "SHLR16 R1",
            "ROTL R1", "ROTR R1", "TRAPA #1", "RTE",
            "AND.B #0x10,@(R0,GBR)", "OR.B #0x10,@(R0,GBR)",
            "XOR.B #0x10,@(R0,GBR)", "TST.B #0x10,@(R0,GBR)",
        ],
    }
    for cpu, lines in programs.items():
        code, _, _ = assemble(cpu, lines, 0x8000)
        mem = bytearray(65536)
        mem[0x8000:0x8000 + len(code)] = code
        rows = []
        addr = 0x8000
        while addr < 0x8000 + len(code):
            row = disassemble(cpu, mem, addr, 1)[0]
            rows.append(row[2])
            addr += len(row[1])
        assert assemble(cpu, rows, 0x8000)[0] == code, (cpu, rows)


def test_riscv_fence_and_zicsr_roundtrip():
    lines = [
        "MUL A0,A1,A2", "DIV A0,A1,A2", "FENCE",
        "CSRRW ZERO,MSCRATCH,A0", "CSRRS A1,MSCRATCH,ZERO",
        "CSRRC ZERO,MSCRATCH,A0", "CSRRWI A0,MSCRATCH,5",
        "CSRRSI ZERO,MSCRATCH,1", "CSRRCI ZERO,MSCRATCH,1",
    ]
    code, _, _ = assemble("RISCV", lines, 0x8000)
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble("RISCV", mem, addr, 1)[0]
        rows.append(row[2])
        addr += len(row[1])
    assert assemble("RISCV", rows, 0x8000)[0] == code

    _, result = execute("RISCV", [
        "ADDI A0,ZERO,5", "CSRRW ZERO,MSCRATCH,A0",
        "CSRRS A1,MSCRATCH,ZERO", "MOV A0,A1", "ECALL"])
    assert result == 5
