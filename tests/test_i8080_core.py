# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Conformance tests for cpu_cabinet.cores.i8080 (the CPM_Workstation core).

The core runs real DRI CP/M 2.2 in CPM_Workstation; these tests pin the
instruction semantics that made that possible: flags (including AC and
DAA), CMP accumulator preservation, RST vectors, I/O, cycle counts and
undefined-opcode fault counting.
"""
import pytest

from cpu_cabinet.cores.i8080 import I8080, MachineError


class TestBus:
    """64K RAM plus recorded port traffic."""

    def __init__(self):
        self.mem = bytearray(0x10000)
        self.in_ports = {}
        self.out_log = []

    def read_mem(self, addr):
        return self.mem[addr & 0xFFFF]

    def write_mem(self, addr, val):
        self.mem[addr & 0xFFFF] = val & 0xFF

    def port_in(self, port):
        return self.in_ports.get(port, 0xFF)

    def port_out(self, port, val):
        self.out_log.append((port, val & 0xFF))


def cpu(code, start=0x0100, **regs):
    bus = TestBus()
    bus.mem[start:start + len(code)] = bytes(code)
    c = I8080(bus)
    c.pc = start
    c.sp = 0xFFFE
    for k, v in regs.items():
        setattr(c, k, v)
    return c, bus


def test_mov_and_mvi():
    c, _ = cpu([0x3E, 0x42, 0x47])          # mvi a,42h / mov b,a
    c.step(); c.step()
    assert c.a == 0x42 and c.b == 0x42


def test_mov_to_from_memory():
    c, _ = cpu([0x21, 0x00, 0x20,           # lxi h,2000h
                0x3E, 0x77, 0x77,           # mvi a,77h / mov m,a
                0x4E],                      # mov c,m
               hl=0x2000)
    for _ in range(4):
        c.step()
    assert c.bus.read_mem(0x2000) == 0x77 and c.c == 0x77


@pytest.mark.parametrize("a,val,exp_cy,exp_ac,exp_res", [
    (0x3A, 0xC7, 1, 1, 0x01),   # carry out, half carry
    (0x0F, 0x01, 0, 1, 0x10),   # half carry only
    (0xFF, 0x01, 1, 1, 0x00),   # wrap, zero
    (0x05, 0x05, 0, 0, 0x0A),
])
def test_add_flags(a, val, exp_cy, exp_ac, exp_res):
    c, _ = cpu([0xC6, val])  # adi val
    c.a = a
    c.step()
    assert c.a == exp_res
    assert c.cy == exp_cy and c.ac == exp_ac
    assert c.zf == (1 if exp_res == 0 else 0)


@pytest.mark.parametrize("a,val,exp_cy,exp_res", [
    (0x00, 0x01, 1, 0xFF),
    (0x10, 0x0F, 0, 0x01),
    (0x05, 0x05, 0, 0x00),
])
def test_sub_flags(a, val, exp_cy, exp_res):
    c, _ = cpu([0xD6, val])  # sui val
    c.a = a
    c.step()
    assert c.a == exp_res and c.cy == exp_cy
    assert c.zf == (1 if exp_res == 0 else 0)


def test_cmp_preserves_accumulator():
    c, _ = cpu([0xFE, 0x05])  # cpi 05h
    c.a = 0x30
    c.step()
    assert c.a == 0x30        # CMP must not alter A
    assert c.zf == 0 and c.cy == 0 and c.sf == 0
    c2, _ = cpu([0xFE, 0x40])
    c2.a = 0x30
    c2.step()
    assert c2.cy == 1 and c2.a == 0x30


def test_sbb_borrow_chain():
    # stc; mvi b,01; sbb b  -> a = 0 - 1 - cy
    c, _ = cpu([0x37, 0x06, 0x01, 0x98])
    c.a = 0x00
    c.run(3)
    assert c.a == 0xFE and c.cy == 1


def test_aux_carry_from_inr():
    c, _ = cpu([0x3C])  # inr a
    c.a = 0x0F
    c.step()
    assert c.a == 0x10 and c.ac == 1


@pytest.mark.parametrize("a,exp,exp_cy", [
    (0x2F, 0x35, 0),   # low nibble F>9 -> +6 -> 35h
    (0x05, 0x05, 0),   # already valid bcd, unchanged
    (0xB2, 0x12, 1),   # high nibble B>9 -> +60h, carry out
])
def test_daa(a, exp, exp_cy):
    c, _ = cpu([0x27])
    c.a = a
    c.step()
    assert c.a == exp and c.cy == exp_cy


def test_ana_sets_aux_carry():
    # ANA sets AC from bit 3 of (A | operand); 88h & 8Ah -> 88h, bit3 of or=1
    c, _ = cpu([0xE6, 0x8A])  # ani 8Ah
    c.a = 0x88
    c.step()
    assert c.a == 0x88 and c.ac == 1 and c.cy == 0


def test_dad_carry():
    c, _ = cpu([0x29])  # dad h
    c.hl = 0x8001
    c.step()
    assert c.hl == 0x0002 and c.cy == 1


def test_xchg_xthl_pchl():
    c, _ = cpu([0xEB, 0xE3, 0xE9])
    c.hl = 0x1234
    c.de = 0x5678
    c.sp = 0x2000
    c.bus.write_mem(0x2000, 0xAA)
    c.bus.write_mem(0x2001, 0xBB)
    c.run(3)
    assert c.hl == 0xBBAA
    # after xchg HL=5678h, so xthl stores 78/56 on the stack
    assert c.bus.read_mem(0x2000) == 0x78
    assert c.bus.read_mem(0x2001) == 0x56
    assert c.pc == 0xBBAA


def test_call_ret_and_stack():
    # call 0200h; at 0200: ret
    c, _ = cpu([0xCD, 0x00, 0x02])
    c.bus.mem[0x0200] = 0xC9
    c.run(2)
    assert c.pc == 0x0103 and c.sp == 0xFFFE


def test_conditional_flow():
    # jz 0200h with A==0
    c, _ = cpu([0x3E, 0x00, 0xB8, 0xCA, 0x00, 0x02])
    c.run(3)
    assert c.pc == 0x0200
    # jz not taken with A!=0
    c2, _ = cpu([0x3E, 0x01, 0xB8, 0xCA, 0x00, 0x02])
    c2.run(3)
    assert c2.pc == 0x0106


def test_rst_pushes_return_address():
    c, _ = cpu([0xCF])  # rst 1 -> 0x0008
    c.run(1)
    assert c.pc == 0x08
    assert c.bus.read_mem(0xFFFC) == 0x01 and c.bus.read_mem(0xFFFD) == 0x01


def test_push_pop_psw_roundtrip():
    c, _ = cpu([0xF5, 0xC1])  # push psw; pop bc
    c.a = 0xAB
    c.cy = 1
    c.zf = 1
    c.run(2)
    assert c.b == 0xAB
    assert c.c & 0x01 and c.c & 0x02 and (c.c & 0x40)


def test_in_out_ports():
    c, bus = cpu([0xDB, 0x05, 0xD3, 0x07])
    bus.in_ports[5] = 0x5A
    c.run(2)
    assert c.a == 0x5A
    assert bus.out_log == [(0x07, 0x5A)]


def test_halt():
    c, _ = cpu([0x76])
    c.step()
    assert c.halted          # HLT halts; it does NOT clear ien


def test_rotates():
    c, _ = cpu([0x07])  # rlc
    c.a = 0x80
    c.cy = 0
    c.step()
    assert c.a == 0x01 and c.cy == 1
    c2, _ = cpu([0x17])  # ral
    c2.a = 0x80
    c2.cy = 1
    c2.step()
    assert c2.a == 0x01 and c2.cy == 1


@pytest.mark.parametrize("op", [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x38,
                                0xCB, 0xD9, 0xDD, 0xED, 0xFD])
def test_undefined_opcodes_fault_and_nop(op):
    c, _ = cpu([op])
    cycles = c.step()
    assert c.fault_count == 1
    assert c.pc == 0x0101  # consumed exactly one byte
    assert cycles == 4


def test_parity_flag():
    c, _ = cpu([0xE6, 0x03])  # ani 03h -> 03h, two set bits -> even parity
    c.a = 0xFF
    c.step()
    assert c.pf == 1
    c2, _ = cpu([0xE6, 0x07])  # ani 07h -> 07h, three set bits -> odd
    c2.a = 0xFF
    c2.step()
    assert c2.a == 0x07 and c2.pf == 0


def test_sign_flag():
    c, _ = cpu([0x3C])  # inr a
    c.a = 0x7F
    c.step()
    assert c.a == 0x80 and c.sf == 1 and c.zf == 0


def test_cycle_counts():
    assert cpu([0x00])[0].step() == 4          # nop
    assert cpu([0x47])[0].step() == 5          # mov r,r
    assert cpu([0x3E, 0x00])[0].step() == 7    # mvi
    assert cpu([0x01, 0x00, 0x00])[0].step() == 10  # lxi
    assert cpu([0xCD, 0x00, 0x00])[0].step() == 17   # call
    assert cpu([0xC9])[0].step() == 10         # ret
    assert cpu([0x32, 0x00, 0x10])[0].step() == 13   # sta
    assert cpu([0x22, 0x00, 0x10])[0].step() == 16   # shld
    assert cpu([0xE3])[0].step() == 18         # xthl
    assert cpu([0xD3, 0x00])[0].step() == 10    # out


def test_unimplemented_opcode_raises():
    # 0x76 handled as HLT; use a gap: all 8080 opcodes are covered except
    # none - MachineError path is exercised via direct execute() call
    c, _ = cpu([0x00])
    with pytest.raises(MachineError):
        c.execute(0x100 | 0x00)  # not a byte opcode


def test_flags_byte_roundtrip():
    c, _ = cpu([])
    c.zf = c.sf = c.pf = c.cy = c.ac = 1
    f = c.flags_byte()
    assert f == (0x02 | 0x80 | 0x04 | 0x01 | 0x10 | 0x40)
    c2, _ = cpu([])
    c2.set_flags_byte(f)
    assert (c2.zf, c2.sf, c2.pf, c2.cy, c2.ac) == (1, 1, 1, 1, 1)


def test_sphl_sp():
    c, _ = cpu([0xF9])
    c.hl = 0x1234
    c.step()
    assert c.sp == 0x1234