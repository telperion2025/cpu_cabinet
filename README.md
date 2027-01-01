# CPU Cabinet

Full CPU instruction sets, assemblers, disassemblers and software emulation cores extracted from SOPHIE BASIC.

```python
from cpu_cabinet.asm import assemble, run, disassemble, CPU_NAMES
```

## Cores

Complete, bus-based, cycle-counted CPU cores intended to run real system
software (unlike the per-CPU emulator subsets in `cpu_cabinet.asm`). The
core takes any bus object exposing `read_mem`, `write_mem`, `port_in`
and `port_out`, so memory mapping and I/O routing live outside the CPU.

| Core | Origin | Proven on |
| --- | --- | --- |
| `cores.i8080` (`I8080`) | CPM_Workstation | real DRI CP/M 2.2 CCP/BDOS boot to `A>` |

```python
from cpu_cabinet.cores.i8080 import I8080

cpu = I8080(bus)       # bus: read_mem, write_mem, port_in, port_out
cpu.pc = 0x0100
cycles = cpu.run(100_000)
```

Undefined 8080 opcodes (08/10/18/20/28/30/38/D9/DD/ED/FD) execute as NOP
but increment `cpu.fault_count`, so stray execution stays observable.

## Licence

Copyright (c) 2026 Andrew Christison, under the MIT licence: see [LICENSE](LICENSE). Other people's work in this repository keeps its own terms: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
