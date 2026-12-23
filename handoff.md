# Project Handoff: Consumer-FPGA SIMT GPU Core

## 1. Project Goal & Philosophy
Build a simplified, modern **SIMT GPU core** targeting consumer FPGAs (e.g., Artix-7, Lattice ECP5-85F, or mid-range UltraScale+) capable of both general-purpose parallel compute and **tile-based pure-compute 3D rasterization**.

Rather than cloning a 32-lane desktop SM or bolting SIMT onto a scalar RISC-V core, this project uses a **clean-sheet, fixed 64-bit ISA** tailored to FPGA Block RAM (`512 x 72` instruction fetch, `1024 x 36` windowed vector register files) and integer DSP slices.

**Current Phase:** Software prototyping & ISA lock-down in **Python**.
- **Functional (instruction-accurate) only:** Do *not* build a cycle-accurate simulator in Python. Cycle accuracy belongs to SystemVerilog/Verilator later, verified via step-on-commit tandem co-simulation.
- **Single Source of Truth:** All instruction encodings, bitfields, legal modifiers, and stage tags must live in `spec/isa.yaml`. Documentation tables, Python encoder/decoder tables, and future SystemVerilog packages (`isa_pkg.sv`) will be generated from it.

---

## 2. Target Repository Layout
Bootstrap the repository with the following structure:

```text
.
├── handoff.md
├── docs/
│   ├── conventions.md        # ID scheme for requirements, decisions and issues
│   ├── architecture.md       # Microarchitecture, memory model, execution model (ARCH-nnn)
│   ├── isa.md                # 64-bit encoding, register map, staged instruction spec (ISA-nnn)
│   ├── decisions.md          # Decision register (DEC-nnn)
│   └── issues.md             # Open questions, defects and tasks (ISS-nnn)
├── spec/
│   └── isa.yaml              # Single source of truth for all opcodes & rules
├── sim/
│   ├── isa.py                # Auto-generated or YAML-driven encode/decode
│   ├── asm.py                # Python assembler DSL + text parser + .hex exporter
│   ├── typecheck.py          # Static register type checker used by asm.py
│   ├── disasm.py             # 64-bit word -> assembly string
│   ├── core.py               # Functional SIMT warp interpreter
│   ├── memory.py             # Flat Global, Constant, and Shared (LDS) memory spaces
│   └── sanitizers.py         # Poison tracking, barrier/EXEC checks, race detector, counters
├── tests/
│   ├── test_encoding.py      # Round-trip & disjointness tests
│   ├── test_docs.py          # Generated tables and ID consistency
│   ├── test_asm.py           # Text round-trip, DSL, .hex export
│   ├── test_typecheck.py     # Static type rules
│   ├── test_stage0.py        # Vector add, strided fill, 2D gradient
│   ├── test_stage1.py        # Divergent if/else, parallel reduction, tile binner
│   └── test_stage2.py        # Fixed-point FMA corner cases, GEMM, 64x64 compute rasterizer
└── tools/
    ├── gen_docs.py           # Sync isa.yaml -> docs/isa.md tables
    └── check_ids.py          # Check that every ID is defined exactly once
```

---

## 3. Core Architectural Invariants (Do Not Violate)
1. **Default Topology:** 4 physical execution lanes, 8-thread logical warp (pumped over 2 beats in hardware; atomic 8-lane step in functional sim), 8 resident warps per core (`MAX_WARPS`, configurable up to 16), 16 KB banked Shared Memory (LDS). (ARCH-001, ARCH-002, ARCH-006, ARCH-008)
2. **Untyped Register File:** Hardware registers (`v0`–`v127`, `s0`–`s63`) are raw 32-bit untyped words. Data types (`u32`, `i32`, `q16.16`, `q8.24`, `f16`, `f16x2`) are carried strictly by the instruction word and checked statically by the assembler. (ISA-020, ISA-082 to ISA-086)
3. **Windowed `vGPR` Addressing:** `phys_reg = warp_base[warp_id] + v_idx`. The simulator must enforce `v_idx < warp_vgpr_count` at runtime. The pool is 1024 words per *logical* lane. (ARCH-003, ARCH-023)
4. **Explicit `EXEC` Mask Divergence:** No hardware IPDOM stack in v1. Structured divergence uses `SAVEXEC` / `SETEXEC` with masks saved in `sGPR`s. (ARCH-030)
5. **Fixed-Point `FMA` Shift Rule:** Signed fixed-point `FMA` (`rs1 * rs2 + rs3`) does not encode per-source types. It encodes a single byte-aligned shift $S \in \{0, 8, 16, 24, 32\}$ in `imm16`, where $S = f_1 + f_2 - f_d$. The accumulator is 65 bits wide. (ISA-060, ISA-061)
6. **Staged Bring-Up:** Every instruction in `spec/isa.yaml` must carry a `stage: 0..3` tag, and its types, sub-ops and registers may raise it (ISA-005). The assembler and interpreter must accept a `--stage N` flag and reject any instruction above stage `N`.

---

## 4. Verification & Sanitizer Requirements
The Python interpreter (`sim/core.py`) must act as both a **golden architectural oracle** and a **strict SIMT sanitizer**:
- **SIM-001** **Encoding Verification:** Bijective round-trip (`asm -> u64 -> disasm -> u64`), disjoint opcode/bitfield check, and fault-on-reserved-bits.
- **SIM-002** **Poison / Uninitialized Tracking:** 1-bit `valid` shadow flag per register lane and memory byte. Reading an uninitialized register or address raises a simulator error.
- **SIM-003** **SIMT Control-Flow Checks:** Detect `EXEC == 0` infinite loops (step budget watchdog), divergent `BAR` (active mask $\ne$ workgroup launch mask), partial-workgroup `BAR` deadlocks, and `EXIT` with `EXEC` $\ne$ `launch_mask` (ARCH-032).
- **SIM-004** **Warp-Interleaving Fuzzer:** Support both deterministic round-robin and seeded **random ready-warp selection** per step to expose missing `BAR` or `ATOM_ADD` synchronization.
- **SIM-005** **Memory Race Detector:** Flag intra-warp write-write conflicts (two active lanes writing different values to the same address in one `ST`) and cross-warp LDS or global hazards within a workgroup without an intervening `BAR`. Concurrent `ATOM_ADD`s are race-free. (ARCH-043, ARCH-044)
- **SIM-006** **Analytic Profiling Counters:** Track lane utilization ($\text{popcount}(\text{EXEC}) / W$), global memory coalescing ratio (unique 64B cache lines per `LD`/`ST`), and LDS bank conflicts (`(addr >> 2) % 8`).
- **SIM-007** **Retirement Trace Output:** Emit optional JSONL/CSV commit logs keyed by `(core_id, warp_id, issue_seq_id, pc, exec_mask, rd_writes, mem_ops)` for future Verilator step-on-commit co-simulation.
- **SIM-008** **Volatile Reads:** `sr_clock` has no architectural value. The co-simulation harness injects the RTL trace value into the functional model. (DEC-026)

---

## 5. Immediate Next Steps (Sprint 1: Stage 0 & Stage 1)
1. *(Done)* **Create `spec/isa.yaml`** covering Stage 0 and Stage 1 instructions as defined in `docs/isa.md`.
2. *(Done)* **Implement `sim/isa.py` & `sim/disasm.py`** driven directly from `spec/isa.yaml`, plus `tests/test_encoding.py`.
3. *(Done)* **Implement `sim/asm.py`** with a clean Python DSL, static register type checker, `with warp_if(p):` helper (emitting `SAVEXEC`/`XOR`/`SETEXEC`), and `$readmemh`-compatible `.hex` export.
4. **Implement `sim/core.py`, `sim/memory.py`, and `sim/sanitizers.py`** for Stage 0 + Stage 1.
5. **Write & pass proof-of-life tests (`tests/test_stage0.py`, `tests/test_stage1.py`):**
   - Stage 0: Vector addition ($C = A + B$) verified against NumPy.
   - Stage 1: Divergent `if/else` kernel + workgroup parallel reduction in LDS, passing under randomized warp scheduling.