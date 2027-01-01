# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Assemble -> disassemble -> assemble round-trip tests."""
import pytest

from cpu_cabinet.asm import assemble, disassemble

PROGRAMS = {
    "6502": ["LDA #$12", "STA $1000", "RTS"],
    "65C02": ["LDA #$12", "STZ $1000", "RTS"],
    "65816": ["LDA #$12", "STA $1000", "RTS"],
    "Z80": ["LD A,$12", "LD ($1000),A", "RET"],
    "8080": ["MVI A,1", "STA $1000", "HLT"],
    "6800": ["LDAA #$12", "STAA $1000", "RTS"],
    "6809": ["LDA #$12", "STA $1000", "RTS"],
    "68000": ["MOVE.L #$1000,D0", "ADD.L #1,D0", "RTS"],
    "ARMv7": ["MOV R0,#1", "ADD R0,R0,#2", "BX LR"],
    "ARMv8": ["MOV X0,#1", "RET"],
    "88000": ["ADDU R1,R0,#1", "RET"],
    "PowerPC": ["LI R3,1", "BLR"],
    "RISCV": ["LI A0,1", "ECALL"],
    "MIPS": ["LI $V0,1", "SYSCALL"],
    "THUMB": ["MOVS R0,#1", "BX LR"],
    "AVR": ["LDI R24,1", "RET"],
    "8086": ["MOV AX,#1", "RET"],
    "8051": ["MOV A,#1", "RET"],
    "PDP11": ["MOV #1,R0", "HALT"],
    "SH2": ["MOV #1,R0", "RTS"],
    "SPARC": ["MOV 1,R8", "RET"],
    "Z8000": ["LD R0,#5", "SC #0"],
}

DECODED = {"6502", "65C02", "65816", "Z80",
           "6800", "6809", "68000", "ARMv7", "ARMv8",
           "RISCV", "MIPS", "8086", "THUMB", "AVR", "Z8000",
           "88000", "PowerPC", "8051", "PDP11", "SH2", "SPARC", "8080"}


EXTRA = {
    "RISCV": ["LI A0,5", "ADD A1,A0,A0", "SW A1,0(SP)", "LW A2,0(SP)",
              "BEQ A2,A1,done", "J done", "done: ECALL"],
    "MIPS": ["LI $V0,5", "ADDU $V1,$V0,$V0", "SW $V1,0($SP)",
             "LW $A0,0($SP)", "BEQ $A0,$V1,done", "J done",
             "done: SYSCALL"],
    "8086": ["MOV AX,#5", "MOV BX,AX", "ADD AX,#1", "MOV [0x1000],AX",
             "MOV AX,[0x1000]", "MOV [BX+SI+4],AX", "MOV CX,[BP-2]",
             "MOV ES:[BX],AX", "INC BYTE PTR [BX]",
             "SHL WORD PTR [SI],1", "TEST WORD PTR [BP],#4",
             "ADC AX,BX", "SBB AL,[SI]", "CALL [BX]",
             "JMP FAR [BX]", "IN AL,#0x60", "OUT DX,AX",
             "JNE done", "done: RET"],
    "Z8000": ["LD R0,#5", "LD R1,R0", "ADD R0,R1", "LD R2,0x1000",
              "JP done", "done: SC #0"],
    "THUMB": ["MOVS R0,#5", "MOVS R1,#3", "ADDS R0,R1", "SUBS R0,R1",
              "CMP R0,#5", "BEQ done", "B done", "done: BX LR"],
    "AVR": ["LDI R24,5", "MOV R25,R24", "ADD R24,R25", "RJMP done",
            "done: RET"],
    "88000": ["ADDU R1,R0,#1", "ADDU R2,R1,R0", "ST R2,0(R1)",
              "LD R3,0(R1)", "BR done", "done: RET"],
    "PowerPC": ["LI R3,1", "MR R4,R3", "ADD R5,R3,R4", "STW R5,0(R1)",
                "LWZ R6,0(R1)", "B done", "done: BLR"],
    "8051": ["MOV A,#1", "MOV R0,#2", "ADD A,#3", "MOV 0x20,A",
             "MOV A,0x20", "SJMP done", "done: RET"],
    "PDP11": ["MOV #5,R0", "ADD R0,R0", "MOV (R1),R2", "BR done",
              "done: HALT"],
    "SH2": ["MOV #5,R0", "ADD R1,R0", "MOV.L R0,@R2", "MOV.L @R2,R3",
            "BRA done", "done: RTS"],
    "SPARC": ["MOV 5,R8", "ADD R8,R9,R10", "LD [R1+4],R2",
              "ST R2,[R1+4]", "BEQ done", "done: RET"],
    "8080": ["MVI A,#1", "MVI B,#2", "MOV C,A", "ADD C", "LXI SP,#0x1000",
             "STA 0x1000", "LDA 0x1000", "JNZ done", "done: HLT"],
    "ARMv1": ["MOV R0,#5", "ADD R0,R0,#3", "LDR R1,[R2]",
              "STR R1,[R2,#4]", "LDR R0,[PC,#0]", "LDR R0,$8010",
              "LDRB R0,$8010", "STMIA R1,{LR}",
              "LDMIA R1,{PC}", "MOV PC,LR"],
    "ARMv2": ["MOV R1,#6", "MOV R2,#7", "MUL R0,R1,R2",
              "MLA R0,R1,R2,R3", "SWP R0,R1,[R2]",
              "SWPB R0,R1,[R2]", "MOV PC,LR"],
    "ARMv3": ["MOV R0,#1", "CMP R0,#1", "MRS R0,CPSR",
              "MRS R0,SPSR", "MSR CPSR_f,R0", "MSR CPSR_c,R0",
              "MSR SPSR_f,R0", "UMULL R0,R1,R2,R3",
              "UMLAL R0,R1,R2,R3", "SMULL R0,R1,R2,R3",
              "SMLAL R0,R1,R2,R3", "MOV PC,LR"],
    "ARMv4": ["MOV R1,#0x1000", "MOV R2,#0x42", "STRH R2,[R1]",
              "LDRH R0,[R1]", "BX LR"],
    "ARMv5": ["MOV R1,#1", "CLZ R0,R1", "BKPT #0",
              "LDRD R0,R1,[R2]", "STRD R2,R3,[R4,#8]",
              "QADD R0,R1,R2", "SMULBB R0,R1,R2",
              "SMLABB R0,R1,R2,R3", "SMULWB R0,R1,R2",
              "SMLAWB R0,R1,R2,R3", "BX LR"],
    "ARMv7": ["ADD R0,R1,R2", "ADDS R0,R1,#3", "ADC R0,R1,R2",
              "MUL R0,R1,R2", "MLA R0,R1,R2,R3",
              "UMULL R0,R1,R2,R3", "LDR R0,[R1,#4]!",
              "LDR R0,[R1],#4", "LDR R0,[R1,R2,LSL #2]",
              "LDRH R0,[R1,#2]", "LDRSB R0,[R1]",
              "LDMIA R0!,{R1-R3}", "STMDB R0!,{R1-R3}^",
              "MRS R0,CPSR", "MSR CPSR_fc,R0", "SWP R0,R1,[R2]",
              "CLZ R0,R1", "REV R0,R1", "REV16 R0,R1",
              "REVSH R0,R1", "RBIT R0,R1", "UDIV R0,R1,R2",
              "SDIV R0,R1,R2", "MOVW R0,#$1234", "MOVT R0,#$1234",
              "ADD R0,R1,R2,LSL #2", "ADD R0,R1,R2,LSR R3",
              "MOV R0,R1,RRX", "B $8010", "BL $8010", "BX R1",
              "BLX R1", "BLX $8010", "SADD16 R0,R1,R2",
              "SEL R0,R1,R2", "PKHBT R0,R1,R2,LSL #16",
              "SXTB R0,R1", "SXTAB R0,R1,R2", "WFI", "DMB SY",
              "SBFX R0,R1,#8,#8", "BFI R0,R1,#4,#8",
              "SSAT R0,#8,R1", "SMUAD R0,R1,R2",
              "SMLAD R0,R1,R2,R3", "USAD8 R0,R1,R2",
              "LDREX R0,[R1]", "STREX R0,R1,[R2]",
              "PLD [R1,#16]", "NOP", "RET"],
    "ARMv8": ["MOV X0,#0x12345678", "MOV W1,#0x1234",
              "MOV X2,X0", "MVN X3,X0", "NEG X4,X3",
              "ADD X0,X1,X2", "ADDS W0,W1,#1,LSL #12",
              "SUB X0,X1,X2,ASR #3", "CMP X0,#1", "CMN X0,X1",
              "AND X0,X1,X2", "ORR X0,X1,X2", "EOR X0,X1,X2",
              "BIC X0,X1,X2", "TST X0,X1",
              "AND W0,W1,#0xFF", "AND X0,X1,#0xFFFF",
              "ORR W0,W1,#0xF0F0F0F0",
              "EOR X0,X1,#0x00FF00FF00FF00FF",
              "ANDS W0,W1,#3", "TST W0,#0x100",
              "BIC W0,W1,#0xFF", "ORN W0,W1,#0xFF",
              "EON W0,W1,#0xFF", "BICS W0,W1,#0xFF",
              "MUL X0,X1,X2", "MADD X0,X1,X2,X3",
              "MSUB X0,X1,X2,X3", "UDIV X0,X1,X2",
              "SDIV W0,W1,W2", "LSLV X0,X1,X2", "RORV W0,W1,W2",
              "CSEL X0,X1,X2,EQ", "CSNEG X0,X1,X2,NE",
              "SBFX X0,X1,#8,#8", "UBFX W0,W1,#8,#8",
              "BFI X0,X1,#4,#8", "BFC W0,#4,#8",
              "SXTB X0,W1", "UXTH W0,W1",
              "LSL X0,X1,#4", "LSR W0,W1,#4", "ASR X0,X1,#4",
              "ROR X0,X1,#4", "EXTR X0,X1,X2,#4",
              "REV X0,X1", "REV16 W0,W1", "REV32 X0,X1",
              "RBIT X0,X1", "CLZ W0,W1",
              "LDR X0,[X1]", "LDR X0,[X1,#8]", "STR W0,[X1,#4]",
              "LDRB W0,[X1,#4]", "LDRH W0,[X1,#4]",
              "LDRSB W0,[X1,#4]", "LDRSB X0,[X1,#4]",
              "LDRSH W0,[X1,#4]", "LDRSH X0,[X1,#4]",
              "LDRSW X0,[X1,#4]", "STR X0,[X1,#8]!",
              "LDR X0,[X1],#8", "LDUR X0,[X1,#-8]",
              "STUR W0,[X1,#-4]", "LDURB W0,[X1,#-1]",
              "LDURSW X0,[X1,#-4]", "LDR X0,[X1,X2]",
              "STR X0,[X1,X2]", "LDR W0,[X1,W2,UXTW]",
              "LDR X0,[X1,W2,SXTW]",
              "LDR X0,[X1,X2,LSL #3]",
              "LDRSB W0,[X1,X2]", "LDRSW X0,[X1,X2,LSL #2]",
              "LDXR W0,[X1]", "LDAXR X0,[X1]",
              "STXR W2,W0,[X1]", "STLXR W2,X0,[X1]",
              "LDXP X0,X1,[X2]", "LDAXP W0,W1,[X2]",
              "STXP W3,X0,X1,[X2]", "STLXP W3,W0,W1,[X2]",
              "LDAR X0,[X1]", "STLR X0,[X1]",
              "LDARB W0,[X1]", "STLRB W0,[X1]",
              "LDARH W0,[X1]", "STLRH W0,[X1]",
              "ADC W0,W1,W2", "ADC X0,X1,X2",
              "ADCS W0,W1,W2", "SBC X0,X1,X2", "SBCS X0,X1,X2",
              "SMULH X0,X1,X2", "UMULH X0,X1,X2",
              "SMADDL X0,W1,W2,X3", "SMSUBL X0,W1,W2,X3",
              "UMADDL X0,W1,W2,X3", "UMSUBL X0,W1,W2,X3",
              "CSET W0,EQ", "CSETM X0,NE",
              "CINC W0,W1,EQ", "CINV X0,X1,NE", "CNEG W0,W1,EQ",
              "LDNP X0,X1,[X2,#16]", "STNP X0,X1,[X2,#16]",
              "LDNP W0,W1,[X2,#8]", "STNP W0,W1,[X2,#8]",
              "CCMP W0,W1,#0,EQ", "CCMP X0,#5,#0,NE",
              "CCMN W0,W1,#0,EQ", "CCMN X0,#5,#0,NE",
              "MRS X0,NZCV", "MSR NZCV,X0", "MRS X0,DAIF",
              "MSR DAIF,X0", "MRS X0,TPIDR_EL0",
              "MSR TPIDR_EL0,X0", "MRS X0,CNTVCT_EL0",
              "MRS X0,CurrentEL", "MSR SPSR_EL1,X0",
              "FADD S0,S1,S2", "FADD D0,D1,D2",
              "FSUB S0,S1,S2", "FMUL D0,D1,D2",
              "FDIV S0,S1,S2", "FMIN S0,S1,S2",
              "FMAX D0,D1,D2", "FABS S0,S1", "FNEG D0,D1",
              "FSQRT S0,S1", "FMOV S0,S1", "FMOV D0,D1",
              "FMOV S0,W1", "FMOV W0,S1", "FMOV D0,X1",
              "FMOV X0,D1", "FCMP S0,S1", "FCMP D0,D1",
              "FCMP S0,#0.0", "FCMP D0,#0.0",
              "LDP X0,X1,[X2,#16]",
              "STP W0,W1,[X2,#8]", "LDP X0,X1,[X2],#16",
              "STP X0,X1,[X2,#16]!", "MOVZ X0,#0x1234",
              "MOVN X0,#0x1234", "MOVK X0,#0x1234,LSL #16",
              "ADR X0,$8010", "ADRP X0,$9000", "LDR X0,$8010",
              "B $8010", "BL $8010", "BEQ $8010",
              "CBZ X0,$8010", "TBNZ X0,#3,$8010",
              "BR X1", "BLR X1", "SVC #7", "BRK #3", "RET"],
    "68020+68851": ["PBBS $8010", "PBLS.L $8010",
                     "PDBBS D0,$8010", "PSBS (A0)",
                     "PTRAPBS", "PTRAPBS.W #5", "PTRAPBS.L #$1234"],
    "68000": ["FMOVE.S #1.5,FP0", "FADD.S FP0,FP1",
              "FMOVECR #$0C,FP2", "FSINCOS.S FP0,FP1:FP2",
              "FMOVEM.X FP0-FP3,-(A0)",
              "FMOVEM.L FPCR/FPSR/FPIAR,(A0)",
              "FMOVE.P FP0,(A0){#-3}", "FMOVE.X (A0),FP3",
              "FBEQ done", "FDBEQ D0,done",
              "done: MOVE16 (A0)+,(A1)+", "MOVE16 (A0)+,$1000",
              "CINVA #3", "CINVL #1,(A0)", "CINVP #2,(A1)",
              "CPUSHA #3", "CPUSHL #1,(A0)", "CPUSHP #2,(A1)",
              "PFLUSHA", "PFLUSHAN", "PFLUSH (A0)", "PFLUSHN (A1)",
              "PTESTR (A0)", "PTESTW (A1)", "PMOVE (A0),TC",
              "PMOVE TC,(A0)", "PMOVE (A0),TT0", "PMOVE MMUSR,(A0)",
              "PMOVEFD (A0),TC", "PLOADR #5,(A0)", "PLOADW D1,(A0)",
              "PFLUSH #3,#7", "PFLUSH #3,#7,(A0)",
              "PFLUSH SFC,#4,(A1)", "PTESTR #5,(A1),#7,A0",
              "PTESTW #5,(A1),#7", "LPSTOP #$2700",
              "HALT", "PULSE", "PLPAR (A0)", "PLPAW (A1)",
              "MOVEC TC,D0", "MOVEC D0,TC", "MOVEC MMUSR,D0",
              "PSAVE (A0)", "PRESTORE (A0)", "PFLUSHR (A0)",
              "PFLUSHS #3,#7", "PFLUSHS #3,#7,(A0)",
              "PVALID VAL,(A0)", "PVALID A1,(A0)", "RTS"],
}


@pytest.mark.parametrize("cpu,lines", EXTRA.items())
def test_round_trip_extended(cpu, lines):
    code = assemble(cpu, lines, 0x8000)[0]
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble(cpu, mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    text = "\n".join(r[2] for r in rows)
    rebuilt = assemble(cpu, text.splitlines(), 0x8000)[0]
    assert rebuilt == code, text


@pytest.mark.parametrize("cpu,lines", PROGRAMS.items())
def test_round_trip(cpu, lines):
    code = assemble(cpu, lines, 0x8000)[0]
    mem = bytearray(65536)
    mem[0x8000:0x8000 + len(code)] = code
    rows = []
    addr = 0x8000
    while addr < 0x8000 + len(code):
        row = disassemble(cpu, mem, addr, 1)[0]
        rows.append(row)
        addr += len(row[1])
    text = "\n".join(r[2] for r in rows)
    rebuilt = assemble(cpu, text.splitlines(), 0x8000)[0]
    assert rebuilt == code, text
    if cpu in DECODED:
        assert any(not r[2].startswith((".byte", ".word")) for r in rows)
