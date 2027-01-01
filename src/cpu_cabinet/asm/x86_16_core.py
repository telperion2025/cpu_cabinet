# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""MC8086/8088 CPU core.

Adapted, with permission, from the user's Olivetti M19 8088 core
(https://github.com/telperion2025/Olivetti_M19).  The base 8086/8088
instruction set is implemented; NEC V20 and 80186+ extensions raise
``UnimplementedOpcode``.
"""

REG16 = ("AX", "CX", "DX", "BX", "SP", "BP", "SI", "DI")
REG8 = ("AL", "CL", "DL", "BL", "AH", "CH", "DH", "BH")
SEGREG = ("ES", "CS", "SS", "DS")

CF, PF, AF, ZF, SF, TF, IF_, DF, OF = 0, 2, 4, 6, 7, 8, 9, 10, 11

PARITY = [bin(v).count("1") % 2 == 0 for v in range(256)]

def ea_cycles(mod, rm):
    return 0


def estimate(op, ea):
    return 1


class UnimplementedOpcode(Exception):
    """Raised for V20 extensions, 186+ opcodes, or unimplemented [TBD] ops."""


class CPU:
    def __init__(self, mem):
        self.mem = mem
        self.r = {n: 0 for n in REG16}
        self.sreg = {n: 0 for n in SEGREG}
        self.ip = 0
        self.f = 0x0002  # FLAGS bit 1 always set [C]
        self.steps = 0
        self.cycles = 0            # approximate 8088 cycle count [S]
        self.last_cycles = 0       # cycles consumed by the last step() [S]
        self._ilen = 0             # bytes fetched this step (instruction length)
        self.halted = False
        self.sentinel_ret = False
        self.intr_pending = []
        # port access is resolved DYNAMICALLY (machine wires mem.in_port
        # after CPU construction)
        self._seg = None   # active segment override
        self._rep = None
        self._cs = 0       # cached CS for fetch8 (updated once per step)
        self._ea = 0       # effective-address clocks for the optional ledger
        self.ledger = None # optional timing.Ledger (diagnostic; off by default)

    # ------------- registers -------------
    def get8(self, name):
        base = name[0] + "X"
        return (self.r[base] >> (8 if name[1] == "H" else 0)) & 0xFF

    def set8(self, name, v):
        base = name[0] + "X"
        if name[1] == "L":
            self.r[base] = (self.r[base] & 0xFF00) | (v & 0xFF)
        else:
            self.r[base] = (self.r[base] & 0x00FF) | ((v & 0xFF) << 8)

    def getf(self, b):
        return (self.f >> b) & 1

    def setf(self, b, on):
        self.f = (self.f | (1 << b)) if on else (self.f & ~(1 << b))

    # ------------- fetch -------------
    def fetch8(self):
        self._ilen += 1
        # Inlined mem.read8 (memory has no read hooks; this is the hottest
        # path in the interpreter): physical = (CS<<4)+IP, 20-bit wrap.
        # _cs is cached once per step; far jumps take effect next step.
        b = self.mem.m[((self._cs << 4) + self.ip) & 0xFFFFF]
        self.ip = (self.ip + 1) & 0xFFFF
        return b

    def fetch16(self):
        lo = self.fetch8()
        return lo | (self.fetch8() << 8)

    def fetch8s(self):
        v = self.fetch8()
        return v - 0x100 if v & 0x80 else v

    # ------------- modrm -------------
    def modrm(self, default_seg):
        """Decode modrm; returns (mod, reg, rm, off, segname). off None if reg form."""
        m = self.fetch8()
        mod, reg, rm = m >> 6, (m >> 3) & 7, m & 7
        seg = self._seg or default_seg
        if mod == 3:
            return mod, reg, rm, None, seg
        if rm == 0:
            off = self.r["BX"] + self.r["SI"]
        elif rm == 1:
            off = self.r["BX"] + self.r["DI"]
        elif rm == 2:
            off = self.r["BP"] + self.r["SI"]; seg = self._seg or "SS"
        elif rm == 3:
            off = self.r["BP"] + self.r["DI"]; seg = self._seg or "SS"
        elif rm == 4:
            off = self.r["SI"]
        elif rm == 5:
            off = self.r["DI"]
        elif rm == 6:
            off = self.r["BP"]; seg = self._seg or "SS"
        else:
            off = self.r["BX"]
        if mod == 1:
            off += self.fetch8s()
        elif mod == 2:
            off += self.fetch16()
        elif mod == 0 and rm == 6:
            # mod=00 rm=110 is a direct address: default segment DS, not SS
            # (the SS default applies only to BP-based encodings) [C]
            off = self.fetch16()
            seg = self._seg or default_seg
        if self.ledger is not None:
            self._ea = ea_cycles(mod, rm)
        return mod, reg, rm, off & 0xFFFF, seg

    def get_rm8(self, mod, rm, off, seg):
        if mod == 3:
            return self.get8(REG8[rm])
        return self.mem.read8(self.sreg[seg], off)

    def set_rm8(self, mod, rm, off, seg, v):
        if mod == 3:
            self.set8(REG8[rm], v)
        else:
            self.mem.write8(self.sreg[seg], off, v)

    def get_rm16(self, mod, rm, off, seg):
        if mod == 3:
            return self.r[REG16[rm]]
        return self.mem.read16(self.sreg[seg], off)

    def set_rm16(self, mod, rm, off, seg, v):
        if mod == 3:
            self.r[REG16[rm]] = v & 0xFFFF
        else:
            self.mem.write16(self.sreg[seg], off, v)

    # ------------- flags/ALU -------------
    def _logic_flags(self, res, w):
        res &= 0xFFFF if w else 0xFF
        self.setf(ZF, res == 0)
        self.setf(SF, bool(res & (0x8000 if w else 0x80)))
        self.setf(PF, PARITY[res & 0xFF])
        self.setf(CF, 0)
        self.setf(OF, 0)
        self.setf(AF, 0)

    def _add(self, a, b, w, cin=0):
        mask = 0xFFFF if w else 0xFF
        sign = 0x8000 if w else 0x80
        res = a + b + cin
        r = res & mask
        self.setf(CF, res > mask)
        self.setf(OF, bool(~(a ^ b) & (a ^ r) & sign))
        self.setf(AF, bool((a ^ b ^ r) & 0x10))
        self.setf(ZF, r == 0)
        self.setf(SF, bool(r & sign))
        self.setf(PF, PARITY[r & 0xFF])
        return r

    def _sub(self, a, b, w, bin_=0):
        mask = 0xFFFF if w else 0xFF
        sign = 0x8000 if w else 0x80
        r = (a - b - bin_) & mask
        self.setf(CF, a < b + bin_)
        self.setf(OF, bool((a ^ b) & (a ^ r) & sign))
        self.setf(AF, bool((a ^ b ^ r) & 0x10))
        self.setf(ZF, r == 0)
        self.setf(SF, bool(r & sign))
        self.setf(PF, PARITY[r & 0xFF])
        return r

    def _alu(self, op, a, b, w):
        """0 ADD 1 OR 2 ADC 3 SBB 4 AND 5 SUB 6 XOR 7 CMP."""
        if op == 0:
            return self._add(a, b, w)
        if op == 1:
            r = (a | b) & (0xFFFF if w else 0xFF); self._logic_flags(r, w); return r
        if op == 2:
            return self._add(a, b, w, self.getf(CF))
        if op == 3:
            return self._sub(a, b, w, self.getf(CF))
        if op == 4:
            r = (a & b) & (0xFFFF if w else 0xFF); self._logic_flags(r, w); return r
        if op in (5, 7):
            return self._sub(a, b, w)
        if op == 6:
            r = (a ^ b) & (0xFFFF if w else 0xFF); self._logic_flags(r, w); return r
        raise AssertionError(op)

    # ------------- stack -------------
    def push(self, v):
        self.r["SP"] = (self.r["SP"] - 2) & 0xFFFF
        self.mem.write16(self.sreg["SS"], self.r["SP"], v & 0xFFFF)

    def pop(self):
        v = self.mem.read16(self.sreg["SS"], self.r["SP"])
        self.r["SP"] = (self.r["SP"] + 2) & 0xFFFF
        return v

    # ------------- interrupts -------------
    def interrupt(self, vector):
        """INT: push FLAGS, CS, IP; jump through IVT; clear IF, TF. [C]"""
        self.push(self.f)
        self.push(self.sreg["CS"])
        self.push(self.ip)
        self.setf(IF_, False)
        self.setf(TF, False)
        v = vector & 0xFF
        self.sreg["CS"] = self.mem.read16(0, v * 4 + 2)
        self.ip = self.mem.read16(0, v * 4)

    # ------------- Jcc conditions -------------
    def _cond(self, op):
        c = op & 0xF
        f = self.f
        if c == 0:
            return bool(f & (1 << OF))
        if c == 1:
            return not (f & (1 << OF))
        if c == 2:
            return bool(f & (1 << CF))
        if c == 3:
            return not (f & (1 << CF))
        if c == 4:
            return bool(f & (1 << ZF))
        if c == 5:
            return not (f & (1 << ZF))
        if c == 6:
            return bool(f & (1 << CF)) or bool(f & (1 << ZF))
        if c == 7:
            return not (bool(f & (1 << CF)) or bool(f & (1 << ZF)))
        if c == 8:
            return bool(f & (1 << SF))
        if c == 9:
            return not (f & (1 << SF))
        if c == 0xA:
            return bool(f & (1 << PF))
        if c == 0xB:
            return not (f & (1 << PF))
        if c == 0xC:
            return bool(f & (1 << SF)) != bool(f & (1 << OF))
        if c == 0xD:
            return bool(f & (1 << SF)) == bool(f & (1 << OF))
        if c == 0xE:
            return bool(f & (1 << ZF)) or (bool(f & (1 << SF)) != bool(f & (1 << OF)))
        return not (bool(f & (1 << ZF)) or (bool(f & (1 << SF)) != bool(f & (1 << OF))))

    # ------------- string ops -------------
    def _string(self, op):
        w = op & 1
        size = 2 if w else 1
        delta = -size if self.getf(DF) else size
        low3 = op & 7
        rep = self._rep
        seg = self._seg or "DS"
        kind = "MOVS" if low3 in (4, 5) else ("CMPS" if low3 in (6, 7) else
               ("STOS" if low3 in (2, 3) else ("LODS" if low3 in (4,) and False else None)))
        # decode by opcode directly (clearer than bit archaeology):
        if op in (0xA4, 0xA5):
            kind = "MOVS"
        elif op in (0xA6, 0xA7):
            kind = "CMPS"
        elif op in (0xAA, 0xAB):
            kind = "STOS"
        elif op in (0xAC, 0xAD):
            kind = "LODS"
        else:
            kind = "SCAS"

        def one():
            if kind == "MOVS":
                v = (self.mem.read16(self.sreg[seg], self.r["SI"]) if w
                     else self.mem.read8(self.sreg[seg], self.r["SI"]))
                if w:
                    self.mem.write16(self.sreg["ES"], self.r["DI"], v)
                else:
                    self.mem.write8(self.sreg["ES"], self.r["DI"], v)
                self.r["SI"] = (self.r["SI"] + delta) & 0xFFFF
                self.r["DI"] = (self.r["DI"] + delta) & 0xFFFF
                return True
            if kind == "CMPS":
                a = (self.mem.read16(self.sreg[seg], self.r["SI"]) if w
                     else self.mem.read8(self.sreg[seg], self.r["SI"]))
                b = (self.mem.read16(self.sreg["ES"], self.r["DI"]) if w
                     else self.mem.read8(self.sreg["ES"], self.r["DI"]))
                self._sub(a, b, w)
                self.r["SI"] = (self.r["SI"] + delta) & 0xFFFF
                self.r["DI"] = (self.r["DI"] + delta) & 0xFFFF
                return self.getf(ZF)
            if kind == "STOS":
                if w:
                    self.mem.write16(self.sreg["ES"], self.r["DI"], self.r["AX"])
                else:
                    self.mem.write8(self.sreg["ES"], self.r["DI"], self.get8("AL"))
                self.r["DI"] = (self.r["DI"] + delta) & 0xFFFF
                return True
            if kind == "LODS":
                if w:
                    self.r["AX"] = self.mem.read16(self.sreg[seg], self.r["SI"])
                else:
                    self.set8("AL", self.mem.read8(self.sreg[seg], self.r["SI"]))
                self.r["SI"] = (self.r["SI"] + delta) & 0xFFFF
                return True
            # SCAS
            a = self.r["AX"] if w else self.get8("AL")
            b = (self.mem.read16(self.sreg["ES"], self.r["DI"]) if w
                 else self.mem.read8(self.sreg["ES"], self.r["DI"]))
            self._sub(a, b, w)
            self.r["DI"] = (self.r["DI"] + delta) & 0xFFFF
            return self.getf(ZF)

        if rep is None:
            one()
            return
        # REP tests CX BEFORE each iteration, so an initial CX=0 means ZERO
        # repetitions [C Intel 8086/8088 REP semantics; proven by the real
        # MSDOS.SYS: its filename parser at 019E:0x2EB5 runs `rep stosb` with
        # CX=0 on every "X.YYY\0" parse, which must be a no-op or it would
        # wipe 64K at ES:0x344]. The decrement-first CX=0 -> 65536 quirk
        # belongs to LOOP (0xE0-0xE2), implemented in _exec below.
        if rep == "REP":
            while self.r["CX"]:
                one()
                self.r["CX"] = (self.r["CX"] - 1) & 0xFFFF
                if kind in ("CMPS", "SCAS") and not self.getf(ZF):
                    break
        else:  # REPNE
            while self.r["CX"]:
                one()
                self.r["CX"] = (self.r["CX"] - 1) & 0xFFFF
                if kind in ("CMPS", "SCAS") and self.getf(ZF):
                    break

    # ------------- main -------------
    def enable_ledger(self, ledger):
        """Attach a diagnostic iAPX ledger; zero cost while not enabled.

        Wraps `_exec` so the default interpreter path has no per-step check.
        """
        if self.ledger is not None:
            raise RuntimeError("a timing ledger is already attached")
        self.ledger = ledger
        inner = self._exec

        def exec_with_ledger(op):
            inner(op)
            ledger.record(op, estimate(op, self._ea))

        self._exec = exec_with_ledger
        return ledger

    def step(self):
        if self.intr_pending and self.getf(IF_):
            self.interrupt(self.intr_pending.pop(0))
            self.steps += 1
            self.cycles += 61          # 8088 interrupt cycle ~61 clocks [S]
            self.last_cycles = 61
            return
        self._seg = None
        self._rep = None
        self._ilen = 0
        self._ea = 0
        self._cs = self.sreg["CS"]
        self.steps += 1
        tf0 = self.getf(TF)   # sampled before execution [C] one-instr delay
        while True:
            op = self.fetch8()
            if op in (0x26, 0x2E, 0x36, 0x3E):
                self._seg = SEGREG[(op >> 3) & 3]
            elif op == 0xF3:
                self._rep = "REP"
            elif op == 0xF2:
                self._rep = "REPNE"
            elif op == 0xF0:
                pass  # LOCK
            else:
                break
        self._exec(op)
        # [C] 8086 single-step trap: TF set at the instruction's start
        # -> INT 1 fires after the instruction completes. Sampling TF
        # before execution gives POPF/STI the documented one-instruction
        # delay. The M19 BIOS "Interrupts" POST test is entered through
        # this trap (ROM 0x1422-0x1436: DIV0 -> POPF TF|OF -> trap ->
        # INT2 -> INT3 -> INTO -> vector 4 = the test itself).
        if tf0:
            self.interrupt(1)
            self.cycles += 61          # interrupt cycle [S]
            self.last_cycles += 61
        # [S] coarse 8088 cycle model, tuned to the real instruction mix
        # the M19 BIOS rate-tests (PIT delta window 10..30 ticks over an
        # IN/OUT-heavy span): ~4 clocks for a 2-byte reg op (prefetch
        # queue keeps simple ops at EU rate), ~8-10 for port I/O with
        # bus turnaround. NOT cycle-exact; good enough to give the PIT a
        # realistic rate relative to code.
        portio = 12 if (0xE4 <= op <= 0xE7 or 0xEC <= op <= 0xEF
                        or 0x6C <= op <= 0x6F) else 0
        self.last_cycles = 2 + self._ilen + portio
        self.cycles += self.last_cycles

    def _exec(self, op):
        w = op & 1
        if op == 0x0F:
            raise UnimplementedOpcode("0x0F pop CS / V20 extension family [TBD]")
        if op < 0x40 and op not in (0x26, 0x2E, 0x36, 0x3E):
            form = (op >> 1) & 3
            aluop = (op >> 3) & 7
            if form == 2:  # 0x04/0x05 etc: acc,imm
                a = self.r["AX"] if w else self.get8("AL")
                b = self.fetch16() if w else self.fetch8()
                r = self._alu(aluop, a, b, w)
                if aluop != 7:
                    if w:
                        self.r["AX"] = r
                    else:
                        self.set8("AL", r)
                return
            if form == 3:  # push/pop sreg (0x06..0x1F) and BCD ops (0x27+)
                if op < 0x20:
                    sr = SEGREG[(op >> 3) & 3]
                    if op & 1:
                        self.sreg[sr] = self.pop()
                    else:
                        self.push(self.sreg[sr])
                    return
                if op == 0x27:  # DAA [C]
                    al = self.get8("AL")
                    old_al, old_cf = al, self.getf(CF)
                    cf = False
                    if (al & 0x0F) > 9 or self.getf(AF):
                        al += 6
                        cf = old_cf or old_al + 6 > 0xFF
                        self.setf(AF, True)
                    else:
                        self.setf(AF, False)
                    if old_al > 0x99 or old_cf:
                        al += 0x60
                        cf = True
                    self.set8("AL", al & 0xFF)
                    self.setf(CF, cf)
                    v = al & 0xFF
                    self.setf(ZF, v == 0)
                    self.setf(SF, bool(v & 0x80))
                    self.setf(PF, PARITY[v])
                    return
                if op == 0x2F:  # DAS [C]
                    al = self.get8("AL")
                    old_al, old_cf = al, self.getf(CF)
                    cf = False
                    if (al & 0x0F) > 9 or self.getf(AF):
                        al -= 6
                        cf = old_cf or old_al < 6
                        self.setf(AF, True)
                    else:
                        self.setf(AF, False)
                    if old_al > 0x99 or old_cf:
                        al -= 0x60
                        cf = True
                    self.set8("AL", al & 0xFF)
                    self.setf(CF, cf)
                    v = al & 0xFF
                    self.setf(ZF, v == 0)
                    self.setf(SF, bool(v & 0x80))
                    self.setf(PF, PARITY[v])
                    return
                if op == 0x37:  # AAA [C]
                    if (self.get8("AL") & 0x0F) > 9 or self.getf(AF):
                        self.r["AX"] = (self.r["AX"] + 0x106) & 0xFFFF
                        self.setf(AF, True)
                        self.setf(CF, True)
                    else:
                        self.setf(AF, False)
                        self.setf(CF, False)
                    self.set8("AL", self.get8("AL") & 0x0F)
                    return
                if op == 0x3F:  # AAS [C]
                    if (self.get8("AL") & 0x0F) > 9 or self.getf(AF):
                        self.r["AX"] = (self.r["AX"] - 6) & 0xFFFF
                        self.set8("AH", (self.get8("AH") - 1) & 0xFF)
                        self.setf(AF, True)
                        self.setf(CF, True)
                    else:
                        self.setf(AF, False)
                        self.setf(CF, False)
                    self.set8("AL", self.get8("AL") & 0x0F)
                    return
                raise UnimplementedOpcode("0x%02X [TBD]" % op)
            to_rm = not (op >> 1) & 1
            mod, reg, rm, off, seg = self.modrm("DS")
            rmv = self.get_rm8(mod, rm, off, seg) if not w else self.get_rm16(mod, rm, off, seg)
            regv = (self.r[REG16[reg]] if w else self.get8(REG8[reg]))
            # SUB/SBB/CMP are not commutative: dest must be the left operand.
            # 0x28/0x29: r/m <- r/m - reg; 0x2A/0x2B: reg <- reg - r/m.
            a, b = (rmv, regv) if to_rm else (regv, rmv)
            r = self._alu(aluop, a, b, w)
            if aluop == 7:
                return
            if to_rm:
                if w:
                    self.set_rm16(mod, rm, off, seg, r)
                else:
                    self.set_rm8(mod, rm, off, seg, r)
            else:
                if w:
                    self.r[REG16[reg]] = r
                else:
                    self.set8(REG8[reg], r)
            return
        if 0x40 <= op <= 0x4F:  # INC/DEC r16, CF preserved [C]
            name = REG16[op & 7]
            save = self.getf(CF)
            if op < 0x48:
                self.r[name] = self._add(self.r[name], 1, 1)
            else:
                self.r[name] = self._sub(self.r[name], 1, 1)
            self.setf(CF, save)
            return
        if 0x50 <= op <= 0x57:
            self.push(self.r[REG16[op & 7]])
            return
        if 0x58 <= op <= 0x5F:
            self.r[REG16[op & 7]] = self.pop()
            return
        if 0x60 <= op <= 0x6F:
            raise UnimplementedOpcode("0x%02X is 80186+ / not 8088" % op)
        if 0x70 <= op <= 0x7F:  # Jcc short
            d = self.fetch8s()
            if self._cond(op):
                self.ip = (self.ip + d) & 0xFFFF
            return
        if 0x80 <= op <= 0x83:  # group 1: ALU rm,imm
            mod, reg, rm, off, seg = self.modrm("DS")
            if op in (0x80, 0x82):
                a = self.get_rm8(mod, rm, off, seg)
                imm = self.fetch8()
                r = self._alu(reg, a, imm, 0)
                if reg != 7:
                    self.set_rm8(mod, rm, off, seg, r)
            else:
                a = self.get_rm16(mod, rm, off, seg)
                if op == 0x81:
                    imm = self.fetch16()
                else:  # 0x83: imm8 sign-extended [C]
                    imm = self.fetch8() 
                    if imm & 0x80:
                        imm -= 0x100
                    imm &= 0xFFFF
                r = self._alu(reg, a, imm, 1)
                if reg != 7:
                    self.set_rm16(mod, rm, off, seg, r)
            return
        if op in (0x84, 0x85):  # TEST rm,reg
            mod, reg, rm, off, seg = self.modrm("DS")
            if w:
                self._logic_flags(self.get_rm16(mod, rm, off, seg) & self.r[REG16[reg]], 1)
            else:
                self._logic_flags(self.get_rm8(mod, rm, off, seg) & self.get8(REG8[reg]), 0)
            return
        if op in (0x86, 0x87):  # XCHG rm,reg
            mod, reg, rm, off, seg = self.modrm("DS")
            if w:
                a = self.get_rm16(mod, rm, off, seg)
                b = self.r[REG16[reg]]
                self.set_rm16(mod, rm, off, seg, b)
                self.r[REG16[reg]] = a
            else:
                a = self.get_rm8(mod, rm, off, seg)
                b = self.get8(REG8[reg])
                self.set_rm8(mod, rm, off, seg, b)
                self.set8(REG8[reg], a)
            return
        if op in (0x88, 0x89):  # MOV rm,reg
            mod, reg, rm, off, seg = self.modrm("DS")
            if w:
                self.set_rm16(mod, rm, off, seg, self.r[REG16[reg]])
            else:
                self.set_rm8(mod, rm, off, seg, self.get8(REG8[reg]))
            return
        if op in (0x8A, 0x8B):  # MOV reg,rm
            mod, reg, rm, off, seg = self.modrm("DS")
            if w:
                self.r[REG16[reg]] = self.get_rm16(mod, rm, off, seg)
            else:
                self.set8(REG8[reg], self.get_rm8(mod, rm, off, seg))
            return
        if op in (0x8C, 0x8E):  # MOV rm,sreg / sreg,rm
            mod, reg, rm, off, seg = self.modrm("DS")
            sr = SEGREG[reg & 3]
            if op == 0x8C:
                self.set_rm16(mod, rm, off, seg, self.sreg[sr])
            else:
                self.sreg[sr] = self.get_rm16(mod, rm, off, seg)
            return
        if op == 0x8D:  # LEA reg,m
            mod, reg, rm, off, seg = self.modrm("DS")
            if mod == 3:
                raise UnimplementedOpcode("LEA with register operand is invalid")
            self.r[REG16[reg]] = off
            return
        if op == 0x8F:  # POP rm16 (reg field must be 0 on the 8088 [C])
            mod, reg, rm, off, seg = self.modrm("DS")
            if reg != 0:
                raise UnimplementedOpcode("0x8F reg=%d is invalid on 8088" % reg)
            self.set_rm16(mod, rm, off, seg, self.pop())
            return
        if 0x90 <= op <= 0x97:  # XCHG AX,r / NOP
            if op != 0x90:
                i = op & 7
                self.r["AX"], self.r[REG16[i]] = self.r[REG16[i]], self.r["AX"]
            return
        if op == 0x98:  # CBW
            al = self.get8("AL")
            self.r["AX"] = al | (0xFF00 if al & 0x80 else 0)
            return
        if op == 0x99:  # CWD
            self.r["DX"] = 0xFFFF if self.r["AX"] & 0x8000 else 0
            return
        if op == 0x9A:  # CALL far
            off = self.fetch16()
            seg = self.fetch16()
            self.push(self.sreg["CS"])
            self.push(self.ip)
            self.sreg["CS"] = seg
            self.ip = off
            return
        if op == 0x9C:
            self.push(self.f)
            return
        if op == 0x9D:
            self.f = self.pop() & 0xFFFF
            return
        if op == 0x9E:  # SAHF
            ah = self.get8("AH")
            for bit in (CF, PF, AF, ZF, SF):
                self.setf(bit, (ah >> bit) & 1)
            return
        if op == 0x9F:  # LAHF
            v = 0x02
            for bit in (CF, PF, AF, ZF, SF):
                v |= self.getf(bit) << bit
            self.set8("AH", v)
            return
        if 0xA0 <= op <= 0xA3:  # MOV acc,moffs / moffs,acc
            off = self.fetch16()
            seg = self._seg or "DS"
            if op == 0xA0:
                self.set8("AL", self.mem.read8(self.sreg[seg], off))
            elif op == 0xA1:
                self.r["AX"] = self.mem.read16(self.sreg[seg], off)
            elif op == 0xA2:
                self.mem.write8(self.sreg[seg], off, self.get8("AL"))
            else:
                self.mem.write16(self.sreg[seg], off, self.r["AX"])
            return
        if op in (0xA4, 0xA5, 0xA6, 0xA7, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAF):
            self._string(op)
            return
        if op in (0xA8, 0xA9):  # TEST acc,imm
            if w:
                self._logic_flags(self.r["AX"] & self.fetch16(), 1)
            else:
                self._logic_flags(self.get8("AL") & self.fetch8(), 0)
            return
        if 0xB0 <= op <= 0xB7:
            self.set8(REG8[op & 7], self.fetch8())
            return
        if 0xB8 <= op <= 0xBF:
            self.r[REG16[op & 7]] = self.fetch16()
            return
        if op in (0xC0, 0xC1):
            return self._grp2_imm(op)
        if op == 0xC2:  # RET imm16
            n = self.fetch16()
            self.ip = self.pop()
            self.r["SP"] = (self.r["SP"] + n) & 0xFFFF
            return
        if op == 0xC3:
            if getattr(self, "sentinel_ret", False) and self.r["SP"] == 0xFFFE:
                self.halted = True
                return
            self.ip = self.pop()
            return
        if op in (0xC4, 0xC5):  # LES / LDS
            mod, reg, rm, off, seg = self.modrm("DS")
            if mod == 3:
                raise UnimplementedOpcode("LES/LDS with register operand is invalid")
            s = self.sreg[seg]
            self.r[REG16[reg]] = self.mem.read16(s, off)
            self.sreg["ES" if op == 0xC4 else "DS"] = self.mem.read16(s, (off + 2) & 0xFFFF)
            return
        if op in (0xC6, 0xC7):  # MOV rm,imm (reg field must be 0 on the 8088 [C])
            mod, reg, rm, off, seg = self.modrm("DS")
            if reg != 0:
                raise UnimplementedOpcode("0x%02X reg=%d is invalid on 8088" % (op, reg))
            if w:
                self.set_rm16(mod, rm, off, seg, self.fetch16())
            else:
                self.set_rm8(mod, rm, off, seg, self.fetch8())
            return
        if op == 0xCA:  # RETF imm16
            n = self.fetch16()
            self.ip = self.pop()
            self.sreg["CS"] = self.pop()
            self.r["SP"] = (self.r["SP"] + n) & 0xFFFF
            return
        if op == 0xCB:
            self.ip = self.pop()
            self.sreg["CS"] = self.pop()
            return
        if op == 0xCC:
            self.interrupt(3)
            return
        if op == 0xCD:
            self.interrupt(self.fetch8())
            return
        if op == 0xCE:  # INTO
            if self.getf(OF):
                self.interrupt(4)
            return
        if op == 0xCF:  # IRET
            self.ip = self.pop()
            self.sreg["CS"] = self.pop()
            self.f = self.pop()
            return
        if 0xD0 <= op <= 0xD3:
            return self._grp2(op)
        if op == 0xD4:  # AAM
            base = self.fetch8()
            al = self.get8("AL")
            if base == 0:
                self.interrupt(0)
                return
            self.set8("AH", al // base)
            self.set8("AL", al % base)
            self._logic_flags(self.get8("AL"), 0)
            return
        if op == 0xD5:  # AAD
            base = self.fetch8()
            v = (self.get8("AH") * base + self.get8("AL")) & 0xFF
            self.set8("AL", v)
            self.set8("AH", 0)
            self._logic_flags(v, 0)
            return
        if op == 0xD6:  # SALC (undocumented, widely present) [S]
            self.set8("AL", 0xFF if self.getf(CF) else 0x00)
            return
        if op == 0xD7:  # XLAT
            seg = self._seg or "DS"
            self.set8("AL", self.mem.read8(self.sreg[seg], (self.r["BX"] + self.get8("AL")) & 0xFFFF))
            return
        if 0xD8 <= op <= 0xDF:
            raise UnimplementedOpcode("x87 ESC: no FPU socket modelled [TBD]")
        if 0xE0 <= op <= 0xE3:  # LOOPNZ/LOOPZ/LOOP/JCXZ
            d = self.fetch8s()
            if op == 0xE3:
                if self.r["CX"] == 0:
                    self.ip = (self.ip + d) & 0xFFFF
                return
            self.r["CX"] = (self.r["CX"] - 1) & 0xFFFF
            take = self.r["CX"] != 0
            if op == 0xE0:
                take = take and not self.getf(ZF)
            elif op == 0xE1:
                take = take and self.getf(ZF)
            if take:
                self.ip = (self.ip + d) & 0xFFFF
            return
        if op in (0xE4, 0xE5):  # IN acc,imm8
            port = self.fetch8()
            if getattr(self.mem, 'in_port', None):
                if w:
                    # word IN reads port -> AL and port+1 -> AH [C 8088]
                    lo = self.mem.in_port(port, 0)
                    hi = self.mem.in_port((port + 1) & 0xFFFF, 0)
                    self.r["AX"] = (lo | (hi << 8)) & 0xFFFF
                else:
                    self.set8("AL", self.mem.in_port(port, 0))
            elif w:
                self.r["AX"] = 0
            else:
                self.set8("AL", 0)
            return
        if op in (0xE6, 0xE7):  # OUT imm8,acc
            port = self.fetch8()
            if getattr(self.mem, 'out_port', None):
                if w:
                    # word OUT writes AL -> port and AH -> port+1 [C 8088]
                    self.mem.out_port(port, self.get8("AL"))
                    self.mem.out_port((port + 1) & 0xFFFF, self.get8("AH"))
                else:
                    self.mem.out_port(port, self.get8("AL"))
            return
        if op == 0xE8:  # CALL rel16
            d = self.fetch16()
            if d & 0x8000:
                d -= 0x10000
            self.push(self.ip)
            self.ip = (self.ip + d) & 0xFFFF
            return
        if op == 0xE9:  # JMP rel16
            d = self.fetch16()
            if d & 0x8000:
                d -= 0x10000
            self.ip = (self.ip + d) & 0xFFFF
            return
        if op == 0xEA:  # JMP far
            off = self.fetch16()
            self.sreg["CS"] = self.fetch16()
            self.ip = off
            return
        if op == 0xEB:  # JMP short
            d = self.fetch8s()
            self.ip = (self.ip + d) & 0xFFFF
            return
        if op in (0xEC, 0xED):  # IN acc,DX
            if getattr(self.mem, 'in_port', None):
                if w:
                    port = self.r["DX"]
                    lo = self.mem.in_port(port, 0)
                    hi = self.mem.in_port((port + 1) & 0xFFFF, 0)
                    self.r["AX"] = (lo | (hi << 8)) & 0xFFFF
                else:
                    self.set8("AL", self.mem.in_port(self.r["DX"], 0))
            elif w:
                self.r["AX"] = 0
            else:
                self.set8("AL", 0)
            return
        if op in (0xEE, 0xEF):  # OUT DX,acc
            if getattr(self.mem, 'out_port', None):
                if w:
                    self.mem.out_port(self.r["DX"], self.get8("AL"))
                    self.mem.out_port((self.r["DX"] + 1) & 0xFFFF, self.get8("AH"))
                else:
                    self.mem.out_port(self.r["DX"], self.get8("AL"))
            return
        if op == 0xF4:  # HLT
            self.halted = True
            return
        if op == 0xF5:  # CMC
            self.setf(CF, not self.getf(CF))
            return
        if op in (0xF6, 0xF7):
            return self._grp3(op)
        if op == 0xF8:
            self.setf(CF, False)
            return
        if op == 0xF9:
            self.setf(CF, True)
            return
        if op == 0xFA:
            self.setf(IF_, False)
            return
        if op == 0xFB:
            self.setf(IF_, True)
            return
        if op == 0xFC:
            self.setf(DF, False)
            return
        if op == 0xFD:
            self.setf(DF, True)
            return
        if op in (0xFE, 0xFF):
            return self._grp45(op)
        if op == 0x9B:  # WAIT
            return
        raise UnimplementedOpcode("opcode 0x%02X not implemented [TBD]" % op)

    # ------------- group 2: shifts/rotates -------------
    def _grp2(self, op):
        mod, reg, rm, off, seg = self.modrm("DS")
        w = op & 1
        n = self.get8("CL") if op in (0xD2, 0xD3) else 1
        if mod == 3:
            if w:
                val = self.r[REG16[rm]]
            else:
                val = self.get8(REG8[rm])
        else:
            s = self.sreg[seg]
            val = self.mem.read16(s, off) if w else self.mem.read8(s, off)
        r = self._shift(reg, val, w, n)
        if r is None:
            return  # count 0: no flags, no write [C]
        if mod == 3:
            if w:
                self.r[REG16[rm]] = r
            else:
                self.set8(REG8[rm], r)
        else:
            if w:
                self.mem.write16(self.sreg[seg], off, r)
            else:
                self.mem.write8(self.sreg[seg], off, r)

    def _grp2_imm(self, op):
        mod, reg, rm, off, seg = self.modrm("DS")
        w = op & 1
        n = self.fetch8()
        if mod == 3:
            val = self.r[REG16[rm]] if w else self.get8(REG8[rm])
        else:
            s = self.sreg[seg]
            val = self.mem.read16(s, off) if w else self.mem.read8(s, off)
        r = self._shift(reg, val, w, n)
        if r is None:
            return
        if mod == 3:
            if w:
                self.r[REG16[rm]] = r
            else:
                self.set8(REG8[rm], r)
        else:
            if w:
                self.mem.write16(self.sreg[seg], off, r)
            else:
                self.mem.write8(self.sreg[seg], off, r)

    def _shift(self, kind, val, w, n):
        mask = 0xFFFF if w else 0xFF
        bits = 16 if w else 8
        sign = 1 << (bits - 1)
        n &= 0x1F
        if n == 0:
            return None
        if kind == 0:  # ROL
            n %= bits
            r = ((val << n) | (val >> (bits - n))) & mask if n else val
            self.setf(CF, r & 1)
            if n == 1:
                self.setf(OF, bool(r & sign) != bool(r & 1))
            return r
        if kind == 1:  # ROR
            n %= bits
            r = ((val >> n) | (val << (bits - n))) & mask if n else val
            self.setf(CF, bool(r & sign))
            if n == 1:
                self.setf(OF, bool(r & sign) != bool(r & (sign >> 1)))
            return r
        if kind == 2:  # RCL
            width = bits + 1
            n %= width
            big = (val << 1) | self.getf(CF)
            if n:
                big = ((big << n) | (big >> (width - n))) & ((1 << width) - 1)
            r = (big >> 1) & mask
            self.setf(CF, big & 1)
            if n == 1:
                self.setf(OF, bool(r & sign) != bool(big & 1))
            return r
        if kind == 3:  # RCR
            width = bits + 1
            n %= width
            big = (val << 1) | self.getf(CF)
            if n:
                big = ((big >> n) | (big << (width - n))) & ((1 << width) - 1)
            r = (big >> 1) & mask
            # CF <- the bit rotated out of the bottom = big&1 AFTER the
            # rotation (r&sign would be the OLD CF shifted into the MSB) [C]
            self.setf(CF, bool(big & 1))
            if n == 1:
                self.setf(OF, bool(r & sign) != bool(r & (sign >> 1)))
            return r
        if kind in (4, 6):  # SHL/SAL (6 undefined; behaves as SHL [S])
            res = val << n
            r = res & mask
            self.setf(CF, bool((res >> bits) & 1))
            if n == 1:
                self.setf(OF, bool((r & sign)) != bool(self.getf(CF)))
            self.setf(ZF, r == 0)
            self.setf(SF, bool(r & sign))
            self.setf(PF, PARITY[r & 0xFF])
            return r
        if kind == 5:  # SHR
            r = (val >> n) & mask
            self.setf(CF, bool((val >> (n - 1)) & 1))
            if n == 1:
                self.setf(OF, bool(val & sign))
            self.setf(ZF, r == 0)
            self.setf(SF, bool(r & sign))
            self.setf(PF, PARITY[r & 0xFF])
            return r
        if kind == 7:  # SAR (undefined encoding on 8088; SAR [S])
            sv = val - (1 << bits) if val & sign else val
            r = (sv >> n) & mask
            self.setf(CF, bool((sv >> (n - 1)) & 1))
            if n == 1:
                self.setf(OF, False)
            self.setf(ZF, r == 0)
            self.setf(SF, bool(r & sign))
            self.setf(PF, PARITY[r & 0xFF])
            return r
        raise AssertionError(kind)

    # ------------- group 3 -------------
    def _grp3(self, op):
        w = op & 1
        mod, reg, rm, off, seg = self.modrm("DS")
        if mod == 3:
            if w:
                get = lambda: self.r[REG16[rm]]
                put = lambda v: self.r.__setitem__(REG16[rm], v & 0xFFFF)
            else:
                get = lambda: self.get8(REG8[rm])
                put = lambda v: self.set8(REG8[rm], v)
        else:
            s = self.sreg[seg]
            get = (lambda: self.mem.read16(s, off)) if w else (lambda: self.mem.read8(s, off))
            if w:
                def put(v):
                    self.mem.write16(s, off, v)
            else:
                def put(v):
                    self.mem.write8(s, off, v)
        if reg in (0, 1):  # TEST rm,imm
            imm = self.fetch16() if w else self.fetch8()
            self._logic_flags(get() & imm, w)
            return
        if reg == 2:  # NOT — no flags [C]
            put(~get() & (0xFFFF if w else 0xFF))
            return
        if reg == 3:  # NEG
            v = get()
            r = self._sub(0, v, w)
            self.setf(CF, v != 0)
            put(r)
            return
        if reg == 4:  # MUL
            v = get()
            if w:
                prod = self.r["AX"] * v
                self.r["AX"] = prod & 0xFFFF
                self.r["DX"] = (prod >> 16) & 0xFFFF
                hi = self.r["DX"] != 0
            else:
                prod = self.get8("AL") * v
                self.r["AX"] = prod & 0xFFFF
                hi = prod > 0xFF
            self.setf(CF, hi)
            self.setf(OF, hi)
            return
        if reg == 5:  # IMUL
            v = get()
            if w:
                a = self.r["AX"] - 0x10000 if self.r["AX"] & 0x8000 else self.r["AX"]
                bv = v - 0x10000 if v & 0x8000 else v
                prod = a * bv
                self.r["AX"] = prod & 0xFFFF
                self.r["DX"] = (prod >> 16) & 0xFFFF
                over = not (-0x8000 <= prod <= 0x7FFF)
            else:
                al = self.get8("AL")
                a = al - 0x100 if al & 0x80 else al
                bv = v - 0x100 if v & 0x80 else v
                prod = a * bv
                self.r["AX"] = prod & 0xFFFF
                over = not (-0x80 <= prod <= 0x7F)
            self.setf(CF, over)
            self.setf(OF, over)
            return
        if reg == 6:  # DIV
            v = get()
            if v == 0:
                self.interrupt(0)
                return
            if w:
                dividend = (self.r["DX"] << 16) | self.r["AX"]
                q, r2 = dividend // v, dividend % v
                if q > 0xFFFF:
                    self.interrupt(0)
                    return
                self.r["AX"] = q
                self.r["DX"] = r2
            else:
                dividend = self.r["AX"]
                q, r2 = dividend // v, dividend % v
                if q > 0xFF:
                    self.interrupt(0)
                    return
                self.set8("AL", q)
                self.set8("AH", r2)
            return
        if reg == 7:  # IDIV — quotient truncates toward zero [C]
            v = get()
            if v == 0:
                self.interrupt(0)
                return
            if w:
                dividend = (self.r["DX"] << 16) | self.r["AX"]
                if dividend & 0x80000000:
                    dividend -= 0x100000000
                bv = v - 0x10000 if v & 0x8000 else v
                q = int(dividend / bv)
                r2 = dividend - q * bv
                if not (-0x8000 <= q <= 0x7FFF):
                    self.interrupt(0)
                    return
                self.r["AX"] = q & 0xFFFF
                self.r["DX"] = r2 & 0xFFFF
            else:
                dividend = self.r["AX"]
                if dividend & 0x8000:
                    dividend -= 0x10000
                bv = v - 0x100 if v & 0x80 else v
                q = int(dividend / bv)
                r2 = dividend - q * bv
                if not (-0x80 <= q <= 0x7F):
                    self.interrupt(0)
                    return
                self.set8("AL", q & 0xFF)
                self.set8("AH", r2 & 0xFF)
            return

    # ------------- groups 4/5 -------------
    def _grp45(self, op):
        mod, reg, rm, off, seg = self.modrm("DS")
        if op == 0xFE:
            if mod == 3:
                get = lambda: self.get8(REG8[rm])
                put = lambda v: self.set8(REG8[rm], v)
            else:
                s = self.sreg[seg]
                get = lambda: self.mem.read8(s, off)
                def put(v):
                    self.mem.write8(s, off, v)
            if reg == 0:  # INC rm8 — CF is NOT affected by INC/DEC [C]
                save = self.getf(CF)
                put(self._add(get(), 1, 0))
                self.setf(CF, save)
            elif reg == 1:  # DEC rm8
                save = self.getf(CF)
                put(self._sub(get(), 1, 0))
                self.setf(CF, save)
            else:
                raise UnimplementedOpcode("0xFE reg=%d [TBD]" % reg)
            return
        # 0xFF
        if reg in (3, 5) and mod == 3:
            # CALL/JMP far r/m16 with a register operand is #UD on the
            # 8088 [C]; the far forms need a m16:16 memory operand.
            raise UnimplementedOpcode("0xFF reg=%d mod=3 is invalid on 8088" % reg)
        if mod == 3:
            get = lambda: self.r[REG16[rm]]
            setter = lambda v: self.r.__setitem__(REG16[rm], v)
        else:
            s = self.sreg[seg]
            get = lambda: self.mem.read16(s, off)
            setter = lambda v: self.mem.write16(s, off, v)
        if reg == 0:  # INC rm16 (CF preserved)
            save = self.getf(CF)
            setter(self._add(get(), 1, 1))
            self.setf(CF, save)
            return
        if reg == 1:  # DEC rm16
            save = self.getf(CF)
            setter(self._sub(get(), 1, 1))
            self.setf(CF, save)
            return
        if reg == 2:  # CALL rm16
            target = get()
            self.push(self.ip)
            self.ip = target
            return
        if reg == 3:  # CALL far m16:16
            s = self.sreg[seg]
            self.push(self.sreg["CS"])
            self.push(self.ip)
            self.ip = self.mem.read16(s, off)
            self.sreg["CS"] = self.mem.read16(s, (off + 2) & 0xFFFF)
            return
        if reg == 4:  # JMP rm16
            self.ip = get()
            return
        if reg == 5:  # JMP far m16:16
            s = self.sreg[seg]
            self.ip = self.mem.read16(s, off)
            self.sreg["CS"] = self.mem.read16(s, (off + 2) & 0xFFFF)
            return
        if reg == 6:  # PUSH rm16
            self.push(get())
            return
        raise UnimplementedOpcode("0xFF reg=%d [TBD]" % reg)
