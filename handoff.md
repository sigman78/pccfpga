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
│   ├── architecture.md       # Microarchitecture, memory model, execution model
│   └── isa.md                # 64-bit encoding, register map, staged instruction spec
├── spec/
│   └── isa.yaml              # Single source of truth for all opcodes & rules
├── sim/
│   ├── isa.py                # Auto-generated or YAML-driven encode/decode
│   ├── asm.py                # Python assembler DSL + static type checker + .hex exporter
│   ├── disasm.py             # 64-bit word -> assembly string
│   ├── core.py               # Functional SIMT warp interpreter
│   ├── memory.py             # Flat Global, Constant, and Shared (LDS) memory spaces
│   └── sanitizers.py         # Poison tracking, barrier/EXEC checks, race detector, counters
├── tests/
│   ├── test_encoding.py      # Round-trip & disjointness tests
│   ├── test_stage0.py        # Vector add, strided fill, 2D gradient
│   ├── test_stage1.py        # Divergent if/else, parallel reduction, tile binner
│   └── test_stage2.py        # Fixed-point FMA corner cases, GEMM, 64x64 compute rasterizer
└── tools/
    └── gen_docs.py           # Optional: sync isa.yaml -> docs/isa.md tables
```

---

## 3. Core Architectural Invariants (Do Not Violate)
1. **Default Topology:** 4 physical execution lanes, 8-thread logical warp (pumped over 2 beats in hardware; atomic 8-lane step in functional sim), 8 resident warps per core, 16 KB banked Shared Memory (LDS).
2. **Untyped Register File:** Hardware registers (`v0`–`v127`, `s0`–`s63`) are raw 32-bit untyped words. Data types (`u32`, `i32`, `q16.16`, `q8.24`, `f16`, `f16x2`) are carried strictly by the instruction word and checked statically in `sim/asm.py`.
3. **Windowed `vGPR` Addressing:** `phys_reg = warp_base[warp_id] + v_idx`. The simulator must enforce `v_idx < warp_vgpr_count` at runtime.
4. **Explicit `EXEC` Mask Divergence:** No hardware IPDOM stack in v1. Structured divergence uses `SAVEXEC` / `SETEXEC` with masks saved in `sGPR`s.
5. **Fixed-Point `FMA` Shift Rule:** Signed fixed-point `FMA` (`rs1 * rs2 + rs3`) does not encode per-source types. It encodes a single byte-aligned shift $S \in \{0, 8, 16, 24, 32\}$ in `imm16`, where $S = f_1 + f_2 - f_d$.
6. **Staged Bring-Up:** Every instruction in `spec/isa.yaml` must carry a `stage: 0..3` tag. The assembler and interpreter must accept a `--stage N` flag and reject any instruction above stage `N`.

---

## 4. Verification & Sanitizer Requirements
The Python interpreter (`sim/core.py`) must act as both a **golden architectural oracle** and a **strict SIMT sanitizer**:
- **Encoding Verification:** Bijective round-trip (`asm -> u64 -> disasm -> u64`), disjoint opcode/bitfield check, and fault-on-reserved-bits.
- **Poison / Uninitialized Tracking:** 1-bit `valid` shadow flag per register lane and memory byte. Reading an uninitialized register or address raises a simulator error.
- **SIMT Control-Flow Checks:** Detect `EXEC == 0` infinite loops (step budget watchdog), divergent `BAR` (active mask $\ne$ workgroup launch mask), and partial-workgroup `BAR` deadlocks.
- **Warp-Interleaving Fuzzer:** Support both deterministic round-robin and seeded **random ready-warp selection** per step to expose missing `BAR` or `ATOM_ADD` synchronization.
- **Memory Race Detector:** Flag intra-warp write-write conflicts (two active lanes writing different values to the same address in one `ST`) and cross-warp LDS hazards without an intervening `BAR`.
- **Analytic Profiling Counters:** Track lane utilization ($\text{popcount}(\text{EXEC}) / W$), global memory coalescing ratio (unique 64B cache lines per `LD`/`ST`), and LDS bank conflicts (`(addr >> 2) % 8`).
- **Retirement Trace Output:** Emit optional JSONL/CSV commit logs keyed by `(core_id, warp_id, issue_seq_id, pc, exec_mask, rd_writes, mem_ops)` for future Verilator step-on-commit co-simulation.

---

## 5. Immediate Next Steps (Sprint 1: Stage 0 & Stage 1)
1. **Create `spec/isa.yaml`** covering Stage 0 and Stage 1 instructions as defined in `docs/isa.md`.
2. **Implement `sim/isa.py` & `sim/disasm.py`** driven directly from `spec/isa.yaml`, plus `tests/test_encoding.py`.
3. **Implement `sim/asm.py`** with a clean Python DSL, static register type checker, `with warp_if(p):` helper (emitting `SAVEXEC`/`XOR`/`SETEXEC`), and `$readmemh`-compatible `.hex` export.
4. **Implement `sim/core.py`, `sim/memory.py`, and `sim/sanitizers.py`** for Stage 0 + Stage 1.
5. **Write & pass proof-of-life tests (`tests/test_stage0.py`, `tests/test_stage1.py`):**
   - Stage 0: Vector addition ($C = A + B$) verified against NumPy.
   - Stage 1: Divergent `if/else` kernel + workgroup parallel reduction in LDS, passing under randomized warp scheduling.