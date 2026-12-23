# Simulator & Verification Specification

Rev: 0.3
Last changed: 2026.12.22

IDs follow `docs/conventions.md`.

## 1. Role of the Python Simulator
The Python interpreter (`sim/core.py`) is both a **golden architectural oracle** and a **strict SIMT sanitizer**: it defines the correct result of a program and reports every program error it can detect.

**SIM-009** The simulator is functional (instruction-accurate) only. Each step executes one whole instruction of one warp, atomically across its 8 lanes. It models no cycles, beats or latencies. Cycle accuracy belongs to SystemVerilog and Verilator later, verified by step-on-commit tandem co-simulation against this simulator.

---

## 2. Requirements
- **SIM-001** **Encoding Verification:** Bijective round-trip (`asm -> u64 -> disasm -> u64`), disjoint opcode/bitfield check, and fault-on-reserved-bits.
- **SIM-002** **Poison / Uninitialized Tracking:** A `valid` shadow state per register lane, predicate lane and memory byte. Reading an uninitialized one in an active lane raises a simulator error. Registers are poisoned again for every new warp.
- **SIM-003** **SIMT Control-Flow Checks:** Detect `EXEC == 0` infinite loops (step budget watchdog), divergent `BAR` (active mask $\ne$ workgroup launch mask), partial-workgroup `BAR` deadlocks, and `EXIT` with `EXEC` $\ne$ `launch_mask` (ARCH-032).
- **SIM-004** **Warp-Interleaving Fuzzer:** Support both deterministic round-robin and seeded **random ready-warp selection** per step to expose missing `BAR` or `ATOM_ADD` synchronization.
- **SIM-005** **Memory Race Detector:** Flag intra-warp write-write conflicts (two active lanes writing different values to the same address in one `ST`) and cross-warp `LDS` or `GLOB` hazards within a workgroup without an intervening `BAR`. Concurrent `ATOM_ADD`s are race-free. (ARCH-043, ARCH-044, ISS-019)
- **SIM-006** **Analytic Profiling Counters:** Track lane utilization ($\text{popcount}(\text{EXEC}) / W$), global memory coalescing ratio (unique 64B cache lines per `LD`/`ST`), and LDS bank conflicts (`(addr >> 2) % 8`).
- **SIM-007** **Retirement Trace Output:** Emit optional JSONL/CSV commit logs (JSONL is implemented) with `(core_id, workgroup, warp_id, issue_seq_id, pc, exec_mask, rd_writes, mem_ops)` for future Verilator step-on-commit co-simulation. (ISS-020)
- **SIM-008** **Volatile Reads:** `sr_clock` has no architectural value. The co-simulation harness injects the RTL trace value into the functional model. (DEC-026)

---

## 3. Coverage

| Requirement | Stage 0 | Added in Stage 1 |
| :--- | :--- | :--- |
| SIM-001 | Done, for Stages 0 and 1 | |
| SIM-002 | Registers, predicates, global memory | `LDS`, `CONST` |
| SIM-003 | Step budget, `EXIT` mask | `BAR` checks |
| SIM-004 | Done | |
| SIM-005 | `GLOB` | `LDS`, `BAR` epochs, `ATOM_ADD` |
| SIM-006 | Lanes, global lines | `LDS` bank conflicts |
| SIM-007 | Done | |
| SIM-008 | Injection hook | |

---

## Changelog
- **0.3** (2026.12.22): Moved here from the project handoff (DEC-033). Added SIM-009, `workgroup` in SIM-007 (ISS-020), and predicates and re-poisoning for each warp in SIM-002.
