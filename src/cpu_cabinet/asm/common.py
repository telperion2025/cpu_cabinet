# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Shared helpers and the two-pass assembler driver.

Backend modules provide ``_size`` and ``_encode`` hooks; this module owns
label collection, directive sizing, the two passes, and the per-instruction
state used by variable-width CPUs such as the 65816.
"""
from __future__ import annotations

import copy
import re
from typing import Any, Literal, cast

MEM_SIZE = 0x10000


class AsmError(ValueError):
    def __init__(self, message: str, index: int | None = None,
                 source: str | None = None) -> None:
        super().__init__(message)
        self.index = index
        self.source = source


def _clean(line: str) -> str:
    return line.split(";", 1)[0].rstrip()


def _split_operands(text: str) -> list[str]:
    out: list[str] = []
    depth = 0
    cur = ""
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


_LABEL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_{}$%]*):\s*(.*)$")


def _int_value(expr: str, labels: dict[str, int]) -> int:
    s = expr.strip()
    if s.startswith("#"):
        s = s[1:].strip()
    if not s:
        raise AsmError("missing operand")
    if s.upper() in labels:
        return labels[s.upper()]
    # label +/- decimal offset
    m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)([+-]\d+)?", s)
    if m:
        base = labels.get(m.group(1).upper())
        if base is None:
            raise AsmError("undefined label %r" % m.group(1))
        if m.group(2):
            return base + int(m.group(2))
        return base
    try:
        if s.startswith("$") or s.startswith("&"):
            return int(s[1:], 16)
        if s.lower().startswith("0x"):
            return int(s, 16)
        if s.startswith("%"):
            return int(s[1:], 2)
        return int(s, 0)
    except ValueError:
        raise AsmError("bad operand %r" % expr) from None


def _word(v: int) -> bytes:
    return bytes([v & 0xFF, (v >> 8) & 0xFF])


def _be16(v: int) -> bytes:
    return bytes([(v >> 8) & 0xFF, v & 0xFF])


def _combine_index(ops: list[str], allow_indirect: bool = False) -> list[str]:
    """Fold ``addr,X`` / ``addr,Y`` split by the generic operand parser."""
    if len(ops) == 2 and ops[1].upper() in ("X", "Y"):
        if not allow_indirect or not ops[0].startswith("("):
            return [ops[0] + "," + ops[1]]
    return ops


def _m6800_mode(op: str) -> str:
    s = op.strip()
    if s.startswith("#"):
        return "imm"
    if s.upper().endswith(",X"):
        return "idx"
    try:
        v = _int_value(s, {})
        if 0 <= v <= 0xFF:
            return "dir"
    except AsmError:
        pass
    return "ext"


def _read_mem(mem: bytearray, addr: int, n: int,
              order: Literal["little", "big"]) -> int:
    """Read ``n`` bytes with 64 KB address wrapping."""
    addr &= 0xFFFF
    return int.from_bytes(
        bytes(mem[(addr + i) & 0xFFFF] for i in range(n)), order)


def _write_mem(mem: bytearray, addr: int, data: bytes) -> None:
    """Write bytes with 64 KB address wrapping."""
    addr &= 0xFFFF
    for i, byte in enumerate(data):
        mem[(addr + i) & 0xFFFF] = byte


class _AnyLabels(dict):
    """Placeholder labels used while sizing, before label values exist."""

    def __contains__(self, key: object) -> bool:
        return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(key)))

    def __getitem__(self, key: object) -> int:
        return 0

    def get(self, key: object, default: object = None) -> int:
        return 0


_DATA_WIDTHS = {
    "DB": 1, ".BYTE": 1, "BYTE": 1,
    "DW": 2, ".WORD": 2, "WORD": 2,
    "DD": 4, ".DWORD": 4, "DWORD": 4,
    "DL": 4, ".LONG": 4, "LONG": 4,
}


class Assembler:
    """Two-pass assembler driver shared by all CPU backends."""

    endian: str = "little"

    def _initial_state(self) -> Any:
        return None

    def _normalize(self, mn: str, ops: list[str], state: Any) -> list[str]:
        return ops

    def _before_size(self, mn: str, ops: list[str], state: Any,
                     labels: dict[str, int]) -> Any:
        return state

    def _size(self, mn: str, ops: list[str]) -> int:
        raise NotImplementedError

    def _encode(self, mn: str, ops: list[str], pc: int,
                labels: dict[str, int]) -> bytes:
        raise NotImplementedError

    def _line_size(self, mn: str, ops: list[str], state: Any) -> int:
        return self._size(mn, ops)

    def _line_encode(self, mn: str, ops: list[str], pc: int,
                     labels: dict[str, int], state: Any) -> bytes:
        return self._encode(mn, ops, pc, labels)

    def _data_size(self, mn: str, ops: list[str]) -> int | None:
        width = _DATA_WIDTHS.get(mn)
        return None if width is None else width * len(ops)

    def _data_bytes(self, mn: str, ops: list[str],
                    labels: dict[str, int]) -> bytes | None:
        width = _DATA_WIDTHS.get(mn)
        if width is None:
            return None
        mask = (1 << (8 * width)) - 1
        return b"".join(
            (_int_value(x, labels) & mask).to_bytes(
                width, cast(Literal["little", "big"], self.endian))
            for x in ops)

    def assemble(self, lines: list[str], origin: int) -> tuple[bytes, int, dict]:
        labels: dict[str, int] = {}
        pc = origin
        parsed: list[tuple[int, str, list[str], Any, str, int]] = []
        state = self._initial_state()
        for idx, raw in enumerate(lines):
            line = _clean(raw).strip()
            if not line or line.upper().startswith("OPT"):
                continue
            m = _LABEL_RE.match(line)
            if m:
                labels[m.group(1).upper()] = pc
                line = m.group(2).strip()
                if not line:
                    continue
            parts = line.split(None, 1)
            mn = parts[0].upper()
            ops = _split_operands(parts[1]) if len(parts) > 1 else []
            ops = self._normalize(mn, ops, state)
            state = self._before_size(mn, ops, state, labels)
            saved = copy.copy(state)
            try:
                dsize = self._data_size(mn, ops)
                size = dsize if dsize is not None else \
                    self._line_size(mn, ops, saved)
            except AsmError as e:
                if e.index is None:
                    e.index = idx
                    e.source = line
                raise
            parsed.append((pc, mn, ops, saved, line, idx))
            pc += size
        out = bytearray()
        for pc, mn, ops, saved, source, idx in parsed:
            try:
                data = self._data_bytes(mn, ops, labels)
                if data is not None:
                    out.extend(data)
                else:
                    out.extend(self._line_encode(mn, ops, pc, labels, saved))
            except AsmError as e:
                if e.index is None:
                    e.index = idx
                    e.source = source
                raise
        return bytes(out), origin + len(out), labels
