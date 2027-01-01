# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""PDP-11 base/EIS conformance tests.

The emulator is informed by the user's eleven13 PDP-11 reference core.
These cases exercise byte forms, EIS, all indexed/deferred addressing
modes, traps and JSR/RTS through the SOPHIE assembler.
"""

from cpu_cabinet.asm import assemble, run


def execute(lines, origin=0x1000):
    mem = bytearray(65536)
    code, _, _ = assemble("PDP11", lines, origin)
    mem[origin:origin + len(code)] = code
    return run("PDP11", mem, origin), mem


def test_pdp11_byte_forms_and_single_ops():
    assert execute([
        "MOV #0x1234,R0", "MOVB R0,R1", "MOV R1,R0", "HALT"])[0] == 0x34
    assert execute([
        "MOV #0xFF0F,R0", "MOV #0x00F0,R1", "BICB R1,R0",
        "MOV R0,R2", "HALT"])[0] == 0xFF0F
    assert execute([
        "MOV #0x8000,R0", "SWAB R0", "HALT"])[0] == 0x0080
    assert execute([
        "MOV #0x8000,R0", "TST R0", "SXT R1", "MOV R1,R0",
        "HALT"])[0] == 0xFFFF


def test_pdp11_eis_mul_div_ash_xor_sob():
    assert execute([
        "MOV #10,R0", "MOV #12,R1", "MUL R0,R1",
        "MOV R1,R0", "HALT"])[0] == 120
    assert execute([
        "MOV #0,R0", "MOV #100,R1", "MOV #7,R2",
        "DIV R2,R0", "MOV R0,R3", "HALT"])[0] == 14
    assert execute([
        "MOV #1,R0", "MOV #4,R1", "ASH R1,R0", "HALT"])[0] == 16
    assert execute([
        "MOV #0x0F0F,R0", "MOV #0x00FF,R1", "XOR R0,R1",
        "MOV R1,R0", "HALT"])[0] == 0x0FF0
    assert execute([
        "MOV #3,R0", "loop: INC R1", "SOB R0,loop",
        "MOV R1,R0", "HALT"])[0] == 3


def test_pdp11_modes_and_jump_subroutine():
    assert execute([
        "MOV #0x2000,R0", "MOV #0x3000,(R0)",
        "MOV #0x1234,@(R0)+", "MOV @(R0)+,R1",
        "MOV R1,R0", "HALT"])[0] == 0
    assert execute([
        "MOV #0x1234,@#0x2000", "MOV @#0x2000,R0",
        "HALT"])[0] == 0x1234
    assert execute([
        "MOV #0x2000,R0", "MOV #0x3000,4(R0)",
        "MOV #0x1234,@4(R0)", "MOV @4(R0),R1",
        "MOV R1,R0", "HALT"])[0] == 0x1234
    assert execute([
        "MOV #5,R0", "JSR R5,sub", "MOV R0,R1", "HALT",
        "sub: MOV #9,R0", "RTS R5"])[0] == 9
    assert execute([
        "MOV data,R0", "HALT", "data: DW 0x1234"])[0] == 0x1234


def test_pdp11_traps_and_rti():
    for mnemonic, vector in (("EMT #1", 0x30), ("TRAP #1", 0x34),
                             ("BPT", 0x14), ("IOT", 0x20)):
        mem = bytearray(65536)
        code, _, _ = assemble("PDP11", [mnemonic, "HALT"], 0x1000)
        mem[0x1000:0x1000 + len(code)] = code
        handler, _, _ = assemble("PDP11", ["MOV #7,R0", "RTI"], 0x0200)
        mem[0x0200:0x0200 + len(handler)] = handler
        mem[vector:vector + 2] = (0x0200).to_bytes(2, "little")
        assert run("PDP11", mem, 0x1000) == 7
