# RTL Bring-Up Handoff: FPGA SIMT GPU Core

**Status:** In progress. M0 to M3 are done  
**Upstream Sources of Truth:** `spec/isa.yaml`, `spec/targets.yaml`, `docs/architecture.md`, `docs/isa.md`, `docs/fpga_target_profiles.md`, `sim/core.py`  
**Objective:** Translate the verified 64-bit SIMT ISA and target profiles into clean, synthesizable SystemVerilog RTL, verified bit-for-bit against `sim/core.py` via step-on-commit Verilator co-simulation.

---

## 1. Architectural Cuts (Explicit Non-Goals)

Hardware multithreading across 8 resident warps replaces classic out-of-order CPU machinery. **Do not implement** any of the following in v1:

* **No Branch Predictor (BHT/BTB) or Speculation:** On `BRA`/`CALL`/`RET`, set a per-warp `branch_pending` flag to pause fetch for that warp only until the target resolves (2–3 cycles). Whether `SAVEXEC` and `SETEXEC`, which can also branch (DEC-068), need the same pause is open (ISS-037). Other resident warps fill the cycles. No pipeline flushes or speculative state.
* **No Register Renaming (RAT/ROB):** Warps execute strictly in program order into their windowed physical BRAM slices (`warp_base + reg_idx`).
* **No Register-Bypass / Forwarding Muxes (v1):** Round-robin warp interleaving spaces same-warp instructions beyond ALU latency. Rare back-to-back intra-warp hazards stall cleanly on the scoreboard.
* **No Hardware IPDOM Stack:** Divergence uses `SAVEXEC`/`SETEXEC` into `sGPR`s per the ISA spec.
* **No Instruction Cache (v1):** Use a flat dual-port BRAM/EBR Instruction RAM (IRAM), `IMEM_DEPTH` × 64-bit words, loaded via host/testbench interface.
* **No ASIC-Style Operand Collector Crossbar:** Use duplicated BRAM banks (2R1W) instead of dynamic multi-bank steering crossbars.
* **No Write-Back L1 Data Cache:** When L1D is added in Stage 2+, keep it **write-through, no-write-allocate** so `BAR` never flushes dirty lines.

---

## 2. Target Microarchitecture Specification

### 2.1 Pipeline Stages (Primitive-Driven)
**Built in M3 (DEC-076), with 12 stages.** The comment at the top of `rtl/gpu_core.sv` lists them. There are no handshakes between the stages behind issue, because nothing there ever stops. The text below is the first plan, for what is still to come.

Let FPGA BRAM output registers and DSP pipeline stages dictate depth (~6–7 stages). **All inter-stage boundaries (Fetch/Decode, Issue/Execute, LSU/DRAM) must use explicit `valid`/`ready` handshakes** so adding pipeline registers for Fmax never breaks control FSMs.

1. **Fetch (1–2 cycles):** Round-robin picker selects a ready warp with a free slot in its 1- or 2-entry `IBuffer` and `branch_pending == 0`. Reads 64-bit word from BRAM IRAM (enable BRAM output register).
2. **Decode (1 cycle):** Direct bit-slice of fixed 64-bit word (`op`, `pred`, `type`, `space`, `rd`, `rs1`, `rs2`, `rs3`, `imm16`). Classify scalar vs. vector (`rd` bank per A4), resolve inline constants/special regs, and compute physical register addresses (`warp_base + reg_idx`).
3. **Issue & Scoreboard (1 cycle):** Check per-warp scoreboard for RAW/WAW hazards and check target execution pipe readiness. For pumped warps (`warp_size > physical_lanes`), an Issue FSM emits one beat per cycle (`beat = 0 .. (warp_size/physical_lanes)-1`).
   *Goal:* a scalar instruction takes 1 beat, not `warp_size / phys_lanes`. M3 has shown that it works and costs no clock speed (ISS-037).
4. **Operand Read (2 cycles):** Read `vGPR` and `sGPR` BRAMs with built-in output registers enabled.
5. **Execute (variable latency):**
   * Scalar/Vector INT ALU, `SEL`, `CMP`, `PLOG`, `VOTE`: **1 cycle**
   * Banked LDS: **2 cycles** (+ replay cycles on bank conflicts)
   * Fixed-point 65-bit `FMA` (Stage 2): **5–6 cycles** pipelined
   * Global `LD`/`ST` (DRAM): **40–100+ cycles**, decoupled via MSHRs
6. **Writeback / Commit (1 cycle):** Write results to `vGPR`/`sGPR`/predicates using native BRAM byte-enables (`BE[3:0]`), clear the scoreboard entry, and emit the co-sim commit tap event.

### 2.2 Per-Warp Scoreboard (Pending-Destination CAM)
**Built in M3, with one change (DEC-076):** decode compares the registers once and stores the entries to wait for, instead of comparing all warps in every cycle.

Avoid 128-bit raw bitmasks per warp. Use a compact **4- or 6-entry Pending-Destination CAM** per warp:
* **Entry format:** `{valid, reg_id[7:0], is_pred}` (~450 FFs total for an 8-warp core).
* **Hazard check at Issue:** Compare incoming `rs1`, `rs2`, `rs3`, `rd`, and `pred` against all valid entries for `warp_id`. Any match stalls that warp (handles RAW and WAW across variable-latency pipes; WAR cannot occur due to in-order operand read).
* **Release at Commit:** Clear the matching entry when the instruction's final beat commits.

### 2.3 Register File & Read-Port Topology
Xilinx 36 Kb BRAMs and Lattice ECP5 18 Kb EBRs natively provide **1R1W** in simple dual-port mode. Parameterize the register file per `spec/targets.yaml`:
* **2R1W Mode (both targets):** Duplicate each `vGPR` bank once (both copies receive every writeback; Copy A reads `rs1`, Copy B reads `rs2`). Instructions needing ≤2 distinct `vGPR`s issue at full rate. When an instruction requires **3 distinct `vGPR`s** (`FMA`, indexed `ST`, `PACK`), the Issue FSM first reads `rs3` through both ports, two beats per cycle: 2 extra cycles on `ecp5_85f` and 1 on `reference`.
* **Half-Word Write Enables:** Drive native BRAM `BE[1:0]` / `BE[3:2]` for Stage 3 scalar `f16` writes so the untouched half of the register is preserved with zero read-modify-write overhead.

### 2.4 Memory Subsystem
* **IRAM:** Flat 64-bit dual-port BRAM/EBR.
* **LDS (Shared Memory):** `lds_banks` (power of 2, `>= physical_lanes`) independent 1R1W BRAMs behind a `physical_lanes × lds_banks` crossbar. Detect bank collisions per beat among active lanes; serve one lane per bank and replay colliding lanes on subsequent cycles.
* **Global LSU & Coalescer:** Group active lane addresses hitting the same aligned bus/cache line into a single bus transaction. Track pending loads in a **4–8 entry MSHR** (`warp_id`, `rd`, `lane_offsets`, `subword_type`).
* **Write Buffer:** **4–8 entry FIFO** between LSU and DRAM/AXI master so stores retire in 1 cycle.
  * *Load snooping:* If an incoming `LD` matches an address in the write buffer, stall the `LD` until that write drains (no byte-level store-to-load forwarding needed).
  * *Barrier drain:* `BAR` must not release until the write buffer is empty and all outstanding global writes are acknowledged.
* **L1D Cache (Stage 2+ only, optional):** Direct-mapped, 2–4 KB, write-through, no-write-allocate. How it treats `ATOM_ADD`, and the size of the `CONST` cache, are postponed to M4 (ISS-039).

---

## 3. Verification & Co-Simulation Contract

**Do not build a cycle-accurate Python model.** Verify RTL directly against the existing functional oracle `sim/core.py` using **step-on-commit (tandem) co-simulation**:

The contract is SIM-015, and `rtl/core_pkg.sv` has the fields of the commit port. Points 2 and 4 were the first plan, which DEC-073 changed.

1. **Testbench Setup:** Verilator + `cocotb`, with a behavioral DRAM model with configurable latency (`tb/`).
2. **Commit Tap Interface:** Export a clean monitor port from the core's Commit stage:
   * `commit_valid`, `commit_warp_id`, `commit_pc`, `commit_exec_mask`
   * `commit_rd_en`, `commit_rd_id`, `commit_rd_data[warp_size-1:0]` (or per-beat assembled)
   * `commit_mem_en`, `commit_mem_addr[]`, `commit_mem_data[]`
   * `commit_clock_val` (for volatile `sr_clock` injection per D3)
3. **Lockstep Check:** Whenever `commit_valid` fires for `warp_w`, advance `sim/core.py` by **one instruction for `warp_w` only** (injecting `commit_clock_val` if the instruction read `sr_clock`), and assert bit-exact equality on PC, `EXEC`, predicates, destination registers, and memory writes.
4. **Binary Reuse:** Load the exact `.hex` images emitted by `sim/asm.py` into IRAM via `$readmemh`.

---

## 4. Vertical-Slice Bring-Up Milestones

Build strictly in vertical slices. **Run a synthesis check (Yosys + `nextpnr-ecp5` or Vivado) at the end of every milestone from M3 onward** to catch accidental LUTRAM inference or combinational timing explosions early.

| Milestone | Scope | Exit Criteria |
| :--- | :--- | :--- |
| **M0: Spec Codegen** | **Done.** `tools/gen_sv_pkg.py` reads `spec/isa.yaml` and `spec/targets.yaml` and writes `rtl/isa_pkg.sv` (opcodes, bitfield structs, `type`/`space` enums, special reg IDs, inline constant ROM) and `rtl/target_pkg.sv` (the targets as structs). | The packages pass `verilator --lint-only -Wall`, load in Yosys, match the assembler word for word, and stay 100% driven by YAML (`tests/test_rtl.py`). |
| **M1: Co-Sim Harness** | **Done.** `tb/` has the Verilator + `cocotb` testbench, behavioral DRAM model, `.hex` loader, and step-on-commit bridge to `sim/core.py`. | The stub core passes, and planted errors in every part of a commit are found (`tests/test_cosim.py`). |
| **M2: 1-Warp Stage 0 Core** | **Done.** IRAM, Decoder, 1 warp context, 2R1W `vGPR`/`sGPR` BRAMs, 1-cycle INT ALU, `MOVI`, `BRA`, `EXIT`, and simple blocking global `LD`/`ST` (no scoreboard, no coalescer, no cache). The datapath is already `PHYS_LANES` wide and takes one beat after another, so that M3 keeps the layout of the register files. | Existing Stage 0 `.hex` kernels (vector add, array fill, 2D gradient) pass bit-exact tandem co-sim, and so do random Stage 0 programs (`tests/test_gpu_core.py`). |
| **M3: 8 Warps + Beats + Scoreboard** | **Done.** 8-warp table, round-robin scheduler, 4-entry Pending-Destination CAM scoreboard, BRAM output registers, and beat-pumping FSM (`phys_lanes` = 4 or 2). | Stage 0 kernels pass with 8 warps and pumped beats; **first synthesis pass confirms BRAM/EBR inference and baseline Fmax**. Both hold: 22 EBRs as estimated, and 87 to 95 MHz on the ULX3S. |
| **M4: Stage 1 SIMT + Memory** | The dispatcher must also limit the resident workgroups by `lds_bytes`. Add `EXEC`, predicates (`p1–p7`), `CMP`/`PLOG`/`SEL`/`VOTE`/`SAVEXEC`/`SETEXEC`/`CALL`/`RET`, banked LDS with conflict replay, `BAR`, `ATOM_ADD`, coalescer + 4–8 entry MSHR, and FIFO write buffer. | Stage 1 kernels (Mandelbrot, histogram, parallel reduction, tile binner) pass tandem co-sim under randomized DRAM latency; synthesis check passes. |
| **M5: Stage 2 & 3 Exec Pipes** | Plug pipelined 65-bit fixed-point `FMA`, `MULHI`, `CVT`, `PACK`/`UNPACK` into the Issue/Commit bus. Add optional 2–4 KB write-through L1D. Later plug Stage 3 `FP16`/`SFU`/`SHFL`. | Stage 2 GEMM and 16×16 tiled compute rasterizer match Python oracle bit-for-bit; synthesis meets target FPGA LUT/EBR/DSP budget. |

---

## 5. Recommended Repository Additions

```text
tools/
  gen_sv_pkg.py          # spec/isa.yaml + targets.yaml -> rtl/*_pkg.sv (done)
rtl/
  isa_pkg.sv             # Auto-generated; never hand-edit (done)
  target_pkg.sv          # Auto-generated; never hand-edit (done)
  core_pkg.sv            # Kernel descriptor and commit port, by hand (done)
  gpu_core.sv            # Top-level single SIMT core: pipeline, fetch, register files (M3: Stage 0)
  dispatcher.sv          # Launches, warp slots and thread positions (done, except for LDS)
  scoreboard.sv          # Order of the instructions of each warp (done)
  round_robin.sv         # Choice among warps (done)
  decode_unit.sv         # 64-bit decoder, scalar/vector classifier (M3: Stage 0)
  ram_1r1w.sv            # Block RAM template for the register files (done)
  int_alu.sv             # Integer ALU of one lane, 2 stages (M3: Stage 0)
  lsu_blocking.sv        # One GLOB access at a time, until lsu_global.sv replaces it
  fma_pipe.sv            # Stage 2 pipelined 65-bit fixed-point FMA
  lds_unit.sv            # Banked scratchpad + conflict replay crossbar
  lsu_global.sv          # Coalescer, MSHR table, FIFO write buffer
tb/                      # Test bench (done), see docs/development.md
synth/                   # Wrapper and pins to place and route the core on the ULX3S (done)
tools/synth.py           # Yosys + nextpnr-ecp5 area/Fmax report: `just synth` (done)
```

---

## 6. RTL & Synthesis Guardrails

* **Tooling Compatibility:** Stick to the SystemVerilog-2012 synthesizable subset supported cleanly by both **Verilator** and **Yosys** (avoid exotic SV classes/queues in `rtl/`, keep structs packed). Yosys reads the sources with `read_slang`, because `read_verilog -sv` rejects struct constants.
* **Strict BRAM Inference:** Follow standard synchronous single-clock read/write templates with registered outputs so Yosys and Vivado reliably infer EBR/BRAM rather than LUTRAM. Never reset BRAM contents synchronously. On ECP5, mark memories `(* no_rw_check *)`, and write out the primitive where the output register is needed: `docs/targets/ecp5/README.md` has the measurements.
* **No Combinational Loops:** Keep `valid`/`ready` paths registered where needed (skid buffers) to prevent long combinational chains across ECP5 4-LUTs.
* **Zero-Warning Lint:** Every PR/milestone must pass `verilator --lint-only -Wall` with zero warnings.
