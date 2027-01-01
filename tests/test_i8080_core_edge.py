# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Edge and conformance tests for cpu_cabinet.cores.i8080 (round-driven).

Each round of review added pinning tests for real-8080 semantics the core
must honor: PSW layout, sequential DAA, per-outcome conditional cycle
counts, HLT/interrupt behaviour, and address-wrap edges.
"""
import pytest

from cpu_cabinet.cores.i8080 import I8080, MachineError


class TestBus:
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


# ---------------------------------------------------------------- round 1
def test_psw_layout_matches_real_8080():
    """Flag byte: S=bit7, Z=bit6, 0=bit5, AC=bit4, 0=bit3, P=bit2, 1=bit1, CY=bit0."""
    c, _ = cpu([])
    c.zf = 1
    c.sf = c.pf = c.cy = c.ac = 0
    assert c.flags_byte() == 0x42          # constant 0x02 | Z 0x40
    c2, _ = cpu([])
    c2.sf = c2.pf = c2.cy = c2.ac = 1
    c2.zf = 0
    assert c2.flags_byte() == 0x02 | 0x80 | 0x04 | 0x01 | 0x10  # 0x97


def test_psw_roundtrip_preserves_every_flag():
    c, _ = cpu([0xF5])  # push psw
    c.zf = c.sf = c.pf = c.cy = c.ac = 1
    c.sp = 0x0100
    c.step()
    assert c.sp == 0x00FE
    pushed = c.bus.read_mem(0x00FE) | (c.bus.read_mem(0x00FF) << 8)
    assert pushed & 0xFF == 0x02 | 0x40 | 0x80 | 0x04 | 0x01 | 0x10
    c3, _ = cpu([0xF1], start=0x0200)  # pop psw, code away from stack
    c3.sp = 0x0100
    c3.bus.mem[0x0100] = 0xD7  # flags byte: S=1, AC=1, P=1, 1, CY=1
    c3.bus.mem[0x0101] = 0xAA  # accumulator
    c3.step()
    assert (c3.sf, c3.zf, c3.pf, c3.cy, c3.ac) == (1, 1, 1, 1, 1)
    assert c3.a == 0xAA and c3.sp == 0x0102


# ---------------------------------------------------------------- round 2
@pytest.mark.parametrize("a,ac_in,cy_in,exp,exp_cy,exp_ac", [
    # classic sequential case: low adjust first, then high check sees 0xA
    (0x9A, 0, 0, 0x00, 1, 1),
    # low nibble valid, high > 9
    (0xB2, 0, 0, 0x12, 1, 0),
    # AC set forces low adjust even with valid nibble
    (0x05, 1, 0, 0x0B, 0, 1),
    # incoming CY forces high adjust
    (0x05, 0, 1, 0x65, 1, 0),
    # low adjust overflows: A=FA+6=100h -> A=00, the carry forces +60h
    (0xFA, 0, 0, 0x60, 1, 1),
    # already valid: untouched, AC cleared
    (0x47, 0, 0, 0x47, 0, 0),
])
def test_daa_sequential(a, ac_in, cy_in, exp, exp_cy, exp_ac):
    c, _ = cpu([0x27])
    c.a = a
    c.ac = ac_in
    c.cy = cy_in
    c.step()
    assert c.a == exp and c.cy == exp_cy and c.ac == exp_ac


def test_daa_classic_bcd_add():
    # 27h + 15h = 3Ch, DAA -> 42 (decimal 27+15=42)
    c, _ = cpu([0x3E, 0x27, 0xC6, 0x15, 0x27])
    c.run(3)
    assert c.a == 0x42 and c.cy == 0


# ---------------------------------------------------------------- round 3
def test_conditional_ret_cycles_by_outcome():
    # rz taken: 11 cycles. code: xra a (clears zf->0? xra a sets zf=1!)
    # xra a -> zf=1, so rz is taken
    c, _ = cpu([0xAF, 0xC8, 0x00])
    c.sp = 0x0200
    c.bus.mem[0x0200] = 0x34
    c.bus.mem[0x0201] = 0x12
    c.step()                      # xra a: 4 cycles, zf=1
    assert c.step() == 11         # rz taken -> 11
    assert c.pc == 0x1234
    # rnz not taken (zf=1): 5 cycles
    c2, _ = cpu([0xAF, 0xC0])
    c2.step()
    assert c2.step() == 5
    assert c2.pc == 0x0102        # straight-line fallthrough
    # rnz taken (zf=0): 11 cycles
    c3, _ = cpu([0x3E, 0x01, 0xB8, 0xC0])  # mvi a,1 / cmp a / rnz
    c3.sp = 0x0200
    c3.bus.mem[0x0200] = 0x00
    c3.bus.mem[0x0201] = 0x20
    c3.run(2)
    assert c3.step() == 11         # rnz taken must report 11, not 5
    assert c3.pc == 0x2000


# ---------------------------------------------------------------- round 4
def test_conditional_call_cycles_by_outcome():
    # cnz not taken (zf=1): 11 cycles, pc past operand, stack untouched
    c, _ = cpu([0xAF, 0xC4, 0x00, 0x02])
    c.sp = 0x0200
    c.step()
    assert c.step() == 11
    assert c.pc == 0x0104 and c.sp == 0x0200
    # cnz taken (zf=0): 17 cycles, return address pushed
    c2, _ = cpu([0x3E, 0x01, 0xB8, 0xC4, 0x00, 0x02])
    c2.sp = 0x0300
    c2.run(2)
    cyc = c2.step()
    assert cyc == 17 and c2.pc == 0x0200 and c2.sp == 0x02FE
    assert c2.bus.read_mem(0x02FE) == 0x06 and c2.bus.read_mem(0x02FF) == 0x01  # return addr 0106h


# ---------------------------------------------------------------- round 5
def test_hlt_preserves_interrupt_enable():
    """HLT must not clear the interrupt flip-flops; only DI does."""
    c, _ = cpu([0xFB, 0x76])  # ei / hlt
    c.step()
    assert c.ien == 1
    c.step()
    assert c.halted is True
    assert c.ien == 1          # HLT does NOT disable interrupts
    c2, _ = cpu([0xF3])       # di alone
    c2.step()
    assert c2.ien == 0 and c2.halted is False


# ---------------------------------------------------------------- round 6
def test_halted_cpu_does_not_execute():
    c, _ = cpu([0x76, 0x3E, 0x55])  # hlt / mvi a,55h
    c.step()
    assert c.halted
    assert c.step() == 0            # no cycles, no state change
    assert c.pc == 0x0101 and c.a == 0x00
    total = c.run(1000)
    assert total == 0 and c.a == 0x00


def test_interrupt_vector_and_unwedge():
    c, _ = cpu([0x76])
    c.ien = 1
    c.step()
    assert c.halted
    c.interrupt(0xCF)                # RST 1
    assert c.halted is False
    assert c.pc == 0x08
    assert c.bus.read_mem(0xFFFC) == 0x01 and c.bus.read_mem(0xFFFD) == 0x01


# ---------------------------------------------------------------- round 7
def test_every_opcode_executes_without_error():
    """Sweep all 256 opcodes: defined ones run, undefined ones fault+NOP,
    nothing raises MachineError."""
    for op in range(0x100):
        c, _ = cpu([op, 0x00, 0x00, 0x00])
        c.hl = 0x3000
        c.sp = 0x0200
        c.ien = 1
        cycles = c.step()          # must not raise for any byte
        assert cycles > 0
        assert c.fault_count == (1 if op in (0x08, 0x10, 0x18, 0x20, 0x28,
                                             0x30, 0x38, 0xCB, 0xD9, 0xDD,
                                             0xED, 0xFD) else 0), hex(op)


def test_lxi_h_direct_and_pchl_single_path():
    c, _ = cpu([0x21, 0x34, 0x12])   # lxi h,1234h
    assert c.step() == 10
    assert c.hl == 0x1234
    c2, _ = cpu([0xE9])              # pchl
    c2.hl = 0xBEEF
    c2.step()
    assert c2.pc == 0xBEEF


# ---------------------------------------------------------------- round 8
def test_pc_fetch_wraps_at_64k():
    c, _ = cpu([0x47], start=0xFFFF)   # mov b,a at the very top of memory
    c.a = 0x99
    c.step()
    assert c.b == 0x99 and c.pc == 0x0000


def test_pc_wrap_on_three_byte_opcode():
    # jmp at FFFDh: opcode at FFFD, target bytes at FFFE/FFFF
    c, _ = cpu([0xC3, 0x00, 0x10], start=0xFFFD)
    c.step()
    assert c.pc == 0x1000


def test_push_at_sp_zero_wraps():
    c, _ = cpu([0xC5])   # push b
    c.sp = 0x0000
    c.bc = 0x1234
    c.step()
    assert c.sp == 0xFFFE
    assert c.bus.read_mem(0xFFFE) == 0x34 and c.bus.read_mem(0xFFFF) == 0x12


def test_xthl_at_top_of_memory_wraps():
    c, _ = cpu([0xE3])
    c.sp = 0xFFFF
    c.hl = 0x1234
    c.bus.write_mem(0xFFFF, 0xAA)   # lo of stacked word; hi wraps to 0x0000
    c.bus.write_mem(0x0000, 0xBB)
    c.step()
    assert c.hl == 0xBBAA
    assert c.bus.read_mem(0xFFFF) == 0x34 and c.bus.read_mem(0x0000) == 0x12


# ---------------------------------------------------------------- round 9
def _ref_flags(a, r):
    """Independent textbook 8080 flag computation."""
    r &= 0xFF
    return {
        "zf": int(r == 0),
        "sf": (r >> 7) & 1,
        "pf": int(bin(r).count("1") % 2 == 0),
    }


def test_alu_flags_match_reference():
    sample = list(range(0, 8)) + [0x0F, 0x10, 0x38, 0x3F, 0x40, 0x7F, 0x80,
                                  0x81, 0x99, 0xA0, 0xB5, 0xC0, 0xF0, 0xFE, 0xFF]
    ops = {
        0x87: "ADD A", 0x80: "ADD B", 0x88: "ADC B", 0x90: "SUB B",
        0x98: "SBB B", 0xA0: "ANA B", 0xA8: "XRA B", 0xB0: "ORA B",
        0xB8: "CMP B", 0x91: "SUB C", 0x99: "SBB C",
    }
    checked = 0
    for op in ops:
        for a in sample:
            for b in sample:
                c, _ = cpu([op])
                c.a = a
                c.b = c.c = b    # same value in B and C so the *C forms match
                c.cy = (a + b) & 1       # vary incoming carry
                cin_in = c.cy            # BEFORE the step mutates flags
                c.step()
                operand = a if op == 0x87 else b   # ADD A adds A to itself
                if op in (0x80, 0x87, 0x88):   # ADD r / ADC r
                    cin = cin_in if op == 0x88 else 0
                    total = a + operand + cin
                    exp_r = total & 0xFF
                    exp_cy = int(total > 0xFF)
                    exp_ac = int((a & 0xF) + (operand & 0xF) + cin > 0xF)
                elif op in (0x90, 0x98, 0x91, 0x99):   # SUB / SBB
                    cin = cin_in if op in (0x98, 0x99) else 0
                    total = a - operand - cin
                    exp_r = total & 0xFF
                    exp_cy = int(total < 0)
                    exp_ac = int((a & 0xF) - (operand & 0xF) - cin < 0)
                elif op == 0xA0:            # ANA
                    exp_r = a & operand
                    exp_cy = 0
                    exp_ac = int(((a | operand) & 0x08) != 0)
                elif op == 0xA8:            # XRA
                    exp_r, exp_cy, exp_ac = a ^ operand, 0, 0
                elif op == 0xB0:            # ORA
                    exp_r, exp_cy, exp_ac = a | operand, 0, 0
                else:                        # CMP
                    total = a - operand
                    exp_r, exp_cy = total & 0xFF, int(total < 0)
                    exp_ac = int((a & 0xF) - (operand & 0xF) < 0)
                    assert c.a == a, ("cmp clobbered A", hex(op), a, b)
                rf = _ref_flags(a, exp_r)
                assert c.a == exp_r or op == 0xB8, (ops[op], hex(a), hex(b), hex(c.a), hex(exp_r))
                assert c.zf == rf["zf"] and c.sf == rf["sf"] and c.pf == rf["pf"], \
                    (ops[op], hex(a), hex(b), "zsp")
                assert c.cy == exp_cy, (ops[op], hex(a), hex(b), "cy")
                assert c.ac == exp_ac, (ops[op], hex(a), hex(b), "ac",
                                         c.ac, exp_ac)
                checked += 1
    assert checked > 4000


# ---------------------------------------------------------------- round 10
def _copy_program():
    """10-byte block copy 3000h->2000h, then A=AAh; assembled by Asm8080."""
    from cpu_cabinet.asm import Asm8080, Emu8080
    src = ["mvi b, 10", "lxi h, 0x2000", "lxi d, 0x3000",
           "loop:", "ldax d", "mov m, a", "inx h", "inx d",
           "dcr b", "jnz loop", "mvi a, 0xAA", "hlt"]
    code, end, labels = Asm8080().assemble(src, 0x0100)
    return code, Asm8080, Emu8080


def test_core_runs_assembled_program_like_sophie_emu():
    code, Asm8080, Emu8080 = _copy_program()
    # reference: SOPHIE subset emulator
    ref_mem = bytearray(0x10000)
    ref_mem[0x3000:0x300A] = bytes(range(0x50, 0x5A))
    ref_mem[0x0100:0x0100 + len(code)] = code
    ref_a = Emu8080(ref_mem).run(0x0100)
    assert ref_a == 0xAA
    # our core
    c, bus = cpu(code)
    bus.mem[0x3000:0x300A] = bytes(range(0x50, 0x5A))
    cycles = c.run(1000)
    assert c.a == 0xAA == ref_a
    assert c.halted
    assert bytes(bus.mem[0x2000:0x200A]) == bytes(range(0x50, 0x5A))
    assert bytes(bus.mem[0x2000:0x200A]) == bytes(ref_mem[0x2000:0x200A])
    assert c.b == 0 and c.hl == 0x200A and c.de == 0x300A
    # setup mvi(7)+lxi(10)+lxi(10), 10x [ldax 7+mov 5+inx 5+inx 5+dcr 5+jnz 10],
    # tail mvi 7 + hlt 7 = 411
    assert cycles == 7 + 10 + 10 + 10 * (7 + 5 + 5 + 5 + 5 + 10) + 7 + 7


def test_core_call_tree_with_assembled_routines():
    """Assemble CALL/RET subroutine chain; verify stack depth and result."""
    code, _, _ = _copy_program()  # ensure assembler import works
    from cpu_cabinet.asm import Asm8080
    src = ["mvi a, 0x05",
           "call double", "call double",
           "sta 0x4000",
           "hlt",
           "double:", "add a", "ret"]
    code, _, _ = Asm8080().assemble(src, 0x0100)
    c, bus = cpu(code)
    c.run(20)
    assert c.halted
    assert bus.mem[0x4000] == 0x14 and c.sp == 0xFFFE