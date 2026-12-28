# Simulator & Verification Specification

Rev: 0.26
Last changed: 2026.12.28

IDs follow `docs/conventions.md`.

## 1. Role of the Python Simulator
The simulator (`sim/core.py`) is both a **golden architectural oracle** and a **strict SIMT sanitizer**: it defines the correct result of a program and reports every program error it can detect.

**SIM-009** The simulator is functional (instruction-accurate) only. Each step executes one whole instruction of one warp, atomically across its 8 lanes. It models no cycles, beats or latencies, except that the bank conflict counter groups lanes into beats (SIM-006, DEC-051). Estimates made from a trace afterwards are not part of the simulator (SIM-014). Cycle accuracy belongs to SystemVerilog and Verilator later, verified by step-on-commit tandem co-simulation against this simulator.

---

## 2. Requirements
- **SIM-001** **Encoding Verification:** Bijective round-trip (`asm -> u64 -> disasm -> u64`), disjoint opcode/bitfield check, and fault-on-reserved-bits.
- **SIM-002** **Poison / Uninitialized Tracking:** A `valid` shadow state per register lane, predicate lane and memory byte. Reading an uninitialized one in an active lane is a program error. Registers are poisoned again for every new warp. A register is valid as a whole, whatever part of it an instruction reads. `SEL` reads only the source that it selects. (DEC-096)
- **SIM-003** **SIMT Control-Flow Checks:** Detect `EXEC == 0` infinite loops (step budget watchdog), divergent `BAR` (`EXEC` $\ne$ `launch_mask`), partial-workgroup `BAR` deadlocks (one warp exits while another waits), `EXIT` with `EXEC` $\ne$ `launch_mask` (ARCH-032), and `SETEXEC` of lanes outside `launch_mask` (ARCH-031).
- **SIM-004** **Warp-Interleaving Fuzzer:** Support both deterministic round-robin and seeded **random ready-warp selection** per step to expose missing `BAR` or `ATOM_ADD` synchronization.
- **SIM-005** **Memory Race Detector:** Flag intra-warp write-write conflicts (two active lanes writing different values to the same address in one `ST`) and cross-warp `LDS` or `GLOB` races within a workgroup without an intervening `BAR`, even if the values match. Also flag `GLOB` conflicts between workgroups of one launch. (ARCH-043, ARCH-044, DEC-042)
  - Cross-workgroup checks cover `GLOB` only: `LDS` is private to each workgroup.
  - `BAR` does not clear cross-workgroup `GLOB` conflicts. They last until the launch ends.
  - `ATOM_ADD` against `ATOM_ADD` is always race-free. Against an unordered `LD` or `ST` of the same bytes it is a race (DEC-045).
- **SIM-006** **Analytic Profiling Counters:** Track lane utilization ($\text{popcount}(\text{EXEC}) / W$), global memory coalescing ratio (unique lines of `COALESCE_LINE_BYTES` per `GLOB` instruction), and LDS bank conflicts. Lanes share a beat if `lane // PHYS_LANES` is equal; inactive lanes leave gaps, which assumes that the RTL does not compact them. In each beat, every access to a bank (`(addr >> 2) % LDS_BANKS`) beyond its first is a conflict. Lanes that share a word count once, except for `ATOM_ADD`. The RTL has the banks (DEC-093), but there lanes that store to different bytes of one word conflict as well. It does not merge lanes in `GLOB` (ISS-044), so the coalescing ratio says what such hardware would meet, not what the core does. It also counts instructions, loads, stores, `ATOM_ADD`s and the lanes that accessed memory, in any address space. The performance counters of the hardware must have the same numbers (DEC-086), and count refetched lines as well (DEC-101), unless the result of the kernel depends on the order of its warps. (DEC-051)
- **SIM-007** **Retirement Trace Output:** Emit optional JSONL/CSV commit logs (JSONL is implemented) with `(core_id, workgroup, warp_id, issue_seq_id, pc, exec_mask, rd_writes, mem_ops)` for future Verilator step-on-commit co-simulation. `issue_seq_id` counts per warp. `rd_writes` includes predicates and `EXEC`. The record of a `LAUNCH` also has `launch`, with `kernel`, `grid_dim` and `const_base`. (DEC-043, DEC-135)
- **SIM-008** **Volatile Reads:** `sr_clock` has no architectural value. The co-simulation test bench injects the RTL trace value into the functional model. Without one it counts instructions issued by the core. (DEC-026, DEC-044)
- **SIM-010** **Launch Order:** Workgroups launch in row-major order, each as soon as all its warps, registers and `LDS` fit, so several can be resident. Programs must not rely on it. (DEC-044)
- **SIM-011** **Unmapped Memory:** Global access outside a buffer that the host allocated is a program error. Address 0 is never mapped. (DEC-041)
- **SIM-012** **Target Profiles:** The simulator runs as one target from `spec/targets.yaml`. The target sets the launch limits (TGT-002), the number of resident warps and the counters of SIM-006. Other parameters have no effect, because they change only timing or area (SIM-009). (DEC-048)
- **SIM-013** **Trace File:** A trace file is JSONL and can be read without any other file. (DEC-062)
  - The first line describes the launch: `trace` (format version, 1), `isa_rev`, `target`, `seed`, `kernel` (the descriptor of ARCH-050) and `program` (words as 16 hex digits). It may also have `about`, a plain explanation of what the kernel does, and `rtl`, which says how the RTL was set up: `cost_profile` (SIM-014), `phys_lanes` and `memory`, which is the kind of memory or the cycles until it answers.
  - The records of SIM-007 follow in issue order.
  - The last line has `end`: `exit`, `fault` or `interrupted`. A fault adds `message`, `workgroup`, `warp_id` and `pc`. A trace of the shader unit adds `counters`, with the fields of `Counts` in `shader/counters.py` (DEC-086).
  - A trace of the RTL may give its records `cycles`: when the instruction passed each stage, counted from the launch. Its names are `enter` (it is in the scoreboard), `ready` (it is the next of its warp, and the results it needs are there), `issue` (it is chosen), `first` and `last` (beat), `done` (its results can be used) and `write` (its last write). Accesses may add `lane` (the memory unit begins), `request` (first one to memory), `line` (the last line is in the cache) and `result` (last lane finished). A name is absent if that never happened. The simulator never writes `cycles`, and comparisons ignore them. (DEC-085)
  - Tools must also accept files without the first and last lines, such as traces from RTL, if they are given the program.

---
- **SIM-014** **Cost Estimates:** Tools may estimate cycles from a finished trace, using the costs in `spec/costs.yaml`. The file has profiles for the targets of interest, and made-up profiles that change costs or target parameters. (DEC-069)
  - For hardware that exists, the costs are measured, and the estimate of every kernel must be within 10% of the RTL. (DEC-085)
  - The simulator does not read the costs, and traces do not contain them, so an estimate never changes a result or the comparison with RTL.
  - Time lines and occupancy views are estimates too.
  - Every estimate names its profile and says that it is an estimate. The costs of `ecp5_85f` are measured on the RTL, and those of other profiles are guesses. (DEC-077)
- **SIM-015** **Co-Simulation:** The core has a commit port, `commit_t` in `rtl/core_pkg.sv`. For each commit, the test bench runs the next instruction of the same warp in the simulator and compares the two bit for bit. (DEC-073)
  - A commit describes one whole instruction, whatever its number of beats. It has the contents of a SIM-007 record, plus the instruction word and the value of `sr_clock` that the instruction saw (SIM-008).
  - Two instructions can commit in the same cycle, one of the pipeline and one that accessed memory. So the port has two places, one for each. (DEC-088, DEC-125)
  - It names the warp by workgroup and `sr_warp_id`, not by warp slot. The dispatcher may choose slots as it likes.
  - Every instruction commits exactly once, even if no lane is active. Warps may commit in any order. Instructions of one warp may too, because `seq` gives their program order.
  - `BAR` and `EXIT` commit after everything before them in their warp. Nothing after a `BAR` commits before all warps of the workgroup have committed theirs.
  - After the launch, every warp must have exited, and global memory must be the same byte for byte. This finds stores that the commit port shows but the bus does not, or the reverse.
  - The simulator runs with all its checks, so a program error is reported as such and not as a difference.
  - If the core reports a fault (ARCH-052), the simulator must refuse the same instruction, and its error says that the RTL found it too. (DEC-079)
- **SIM-016** **System Test:** The shader unit runs as a whole in simulation, with models of the SDRAM and of the host at the serial port. Every pixel must equal the simulator's, in memory and as the display gets it. The same comparison runs on the board. (DEC-081)
- **SIM-017** **Own Array:** An option, `check_arrays`, which is off by default. With it, each load, store and atomic of a compiled kernel belongs to one array of the source. An access outside of that array is a program error, also if it hits another buffer or another `shared` array. The message has the place in the source, the array and the element. Lengths come from the declaration and the words of the launch, and an unknown one goes to the end of the buffer. A launch whose buffer is smaller than the declared array is refused. (DEC-116)
- **SIM-018** **Command processor:** `sim/command.py` has the table, both queues and the order of ARCH-053 to ARCH-055. Each launch runs as a launch of its own, with all checks and its own trace. The host does nothing while it works. A limit for the number of launches that come out of one entry of the host finds kernels that launch each other for ever, which hardware would allow. After a fault of any kind, nothing starts any more, as in ARCH-055. The same entries run on the whole shader unit in simulation, and must leave the same memory. (DEC-135)

## 3. Coverage

| Requirement | State |
| :--- | :--- |
| SIM-001 to SIM-006 | Done for every encoded instruction |
| SIM-007 | JSONL done, analyzed by `tools/trace`. CSV not implemented |
| SIM-008 to SIM-014 | Done |
| SIM-015 | Done for every instruction, on both targets: random programs, `f16` edge cases, faults, and all proof, example and stress kernels (`tests/test_gpu_core.py`) |
| SIM-016 | Done (`tests/test_shader.py`). On the board: `just run shaders --board PORT --check` |
| SIM-017 | Done (`tests/test_lang_kernels.py`). Kernels written with `sim/asm.py` have no arrays, so SIM-011 is all that checks them |
| SIM-018 | Done in the simulator (`tests/test_command.py`). Entries of the host and launches of kernels are compared with the RTL (`tests/test_command_unit.py`), and each `LAUNCH` of the core with that of the simulator (`tests/test_gpu_core.py`) |

---

## Changelog
- **0.26** (2026.12.28): SIM-018: the limit is for each entry of the host, and nothing starts after a fault.
- **0.25** (2026.12.27): Applied DEC-138: `LAUNCH` is compared with the RTL, in SIM-015 and SIM-018.
- **0.24** (2026.12.27): Applied DEC-137: SIM-018 compares the entries of the host with the RTL.
- **0.23** (2026.12.27): Applied DEC-135: added SIM-018, and `launch` in SIM-007.
- **0.22** (2026.12.26): Applied DEC-125 to SIM-015: an access commits in its own place, also if it writes a register.
- **0.21** (2026.12.25): Applied DEC-116: added SIM-017.
- **0.20** (2026.12.24): Applied DEC-096 and DEC-098: no register halves in SIM-002, SIM-007 and SIM-015, and no `stage` in SIM-013.
- **0.19** (2026.12.24): Applied DEC-093 to SIM-006: the RTL has banks. The counters did not change.
- **0.18** (2026.12.24): SIM-006 says that the RTL has no banks and no coalescing. The counters did not change.
- **0.17** (2026.12.23): Applied DEC-088: two commits in one cycle in SIM-015.
- **0.16** (2026.12.23): SIM-014 says how good estimates must be, as DEC-085 decided.
- **0.15** (2026.12.23): Applied DEC-086: more counters in SIM-006, and `counters` in SIM-013.
- **0.14** (2026.12.23): SIM-013: `rtl` has `memory` instead of `memory_latency`, because kernels now run with the SDRAM.
- **0.13** (2026.12.23): Applied DEC-085: `cycles` and `rtl` in SIM-013.
- **0.12** (2026.12.23): Applied DEC-077, DEC-079 and DEC-081: added SIM-016, faults in SIM-015 and measured costs in SIM-014.
- **0.11** (2026.12.23): Applied DEC-073: added SIM-015.
- **0.10** (2026.12.23): Applied DEC-069: added SIM-014. SIM-013 allows an explanation in the first line.
- **0.9** (2026.12.22): Wording follows `docs/glossary.md` (DEC-065).
- **0.8** (2026.12.22): Applied DEC-062: added SIM-013.
- **0.7** (2026.12.22): Applied DEC-058: SIM-002 and SIM-007 track register halves.
- **0.6** (2026.12.22): Applied DEC-051: bank conflicts are counted per beat.
- **0.5** (2026.12.22): Applied DEC-045 and DEC-048. Added SIM-012.
- **0.4** (2026.12.22): Added SIM-010 and SIM-011. Applied DEC-038 and DEC-041 to DEC-044. Beyond those decisions: SIM-007 now records predicate and `EXEC` writes, and SIM-006 counts every `GLOB` instruction, including `ATOM_ADD`.
- **0.3** (2026.12.22): Moved here from the project handoff (DEC-033). Added SIM-009, `workgroup` in SIM-007 (DEC-043), and predicates and re-poisoning for each warp in SIM-002.
