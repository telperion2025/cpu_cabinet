# Copyright (c) 2026 Andrew Christison. MIT licence, see LICENSE.
"""Standalone software CPU cores (bus-based, cycle-counted).

Unlike the per-CPU emulator subsets in :mod:`cpu_cabinet.asm`, the cores
here are complete implementations intended to run real system software.
"""
from .i8080 import I8080, MachineError

__all__ = ["I8080", "MachineError"]