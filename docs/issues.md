# Issue Log

"Current behavior" is what the spec and code do until the issue is decided.

## Open

| ID | Needed before | Question | Current behavior |
| :--- | :--- | :--- | :--- |
| **ISS-031** | First target with `HAS_FP32` or a texture unit | How do optional units reach the ISA? `f32` needs a type code (`110` and `111` are free), a stage and semantics. `STAGE_MAX` cannot say whether a target has `f32` or `TEX`, so a binary needs another way to declare them. | `HAS_FP32` is accepted and has no effect. There is no `HAS_TMU`. |
| **ISS-035** | Not scheduled | Should special registers hold the position in the grid, `bid * bdim + tid`? Future proposal: `docs/proposals/ISS-035-grid-position.md`. | Kernels compute it |
| **ISS-037** | Milestone M3 (postponed) | How long do scalar, branch and `EXEC` instructions occupy the pipeline, and how long does their warp wait? This includes the branch of `SAVEXEC` and `SETEXEC`, which depends on the `EXEC` that the same instruction computes (ISA-044). Does a warp stop fetching at these two, as it does at `BRA`, or only if they have a target? The goal for scalar instructions is 1 beat, still to be proven in hardware. | Not specified. The simulator has no timing (SIM-009). Measured with M3: `docs/proposals/ISS-037-timing.md` has the numbers and recommendations, which wait for a decision. `rtl/gpu_core.sv` issues a scalar instruction in 1 cycle, and pauses a warp only at a branch with a condition |
| **ISS-039** | Milestone M4 (postponed) | How do the L1 and `CONST` caches treat stores and `ATOM_ADD`, and how large is the `CONST` cache? The specs name only `L1_MODE`. | `tools/trace/memory.py` assumes a write-through L1 that does not allocate on a store, atomics that remove the line, and a `CONST` cache that never evicts |
| **ISS-040** | Milestone M4 | What does the bus to global memory look like? The specs give only its width and the line size. Open are the protocol (AXI or Wishbone), bursts for a line, several requests at a time with answers out of order, and where `ATOM_ADD` adds. | The test bench has a simple bus: valid/ready handshakes, one bus word per request, answers in order, and an answer for each write (`tb/dram_model.py`). It is enough for M2. The SDRAM of the board has a 16-bit bus, but `MEM_BUS_WIDTH` allows only 32 and more, so something must join two transfers |
| **ISS-041** | Milestone M4 | How does the test bench learn the order in which the RTL performs the `ATOM_ADD`s of different warps? The old values that they return depend on it. | The simulator performs an `ATOM_ADD` when its commit is checked. A correct core would be reported if atomics commit in another order than memory performs them, or if one waits for an earlier instruction of its warp |
| **ISS-043** | Milestone M4 | What does hardware do at a fault, such as an illegal instruction word or a misaligned address, and how does the host learn of it? The specs say that it faults (ISA-003, ARCH-042) but not what follows. | In `rtl/gpu_core.sv`, a warp stops for good at an instruction that the core does not implement, so the launch never ends without a reset. It does not check reserved bits, addresses or register numbers, and it waits for ever at a launch that exceeds the limits of the target (TGT-002). In co-simulation the simulator reports all of these |

## Closed

The Rev 0.1 review items A1–D3 were closed as DEC-001 to DEC-026.

| ID | Question | Closed by |
| :--- | :--- | :--- |
| **ISS-001** | Final opcode numbers | DEC-071 |
| **ISS-002** | List of inline constants | DEC-047 |
| **ISS-003** | `SEL` with an `sGPR` destination | DEC-034 |
| **ISS-004** | Scalar `ATOM_ADD` | DEC-035 |
| **ISS-005** | Partly full warps | DEC-036 |
| **ISS-006** | Meaning of `sr_warp_id` | DEC-032 |
| **ISS-007** | `LDS` sharing between workgroups | DEC-037 |
| **ISS-008** | `SETEXEC` outside the launch mask | DEC-038 |
| **ISS-009** | Fetching three `FMA` operands | DEC-048 |
| **ISS-010** | Halves of an `f16` register | DEC-055 |
| **ISS-011** | `MIN`, `MAX` and `CMP` on `f16x2` | DEC-056 |
| **ISS-012** | Static types of `MOVI` and `LD` results | DEC-029 |
| **ISS-013** | Assembly text syntax | DEC-030 |
| **ISS-014** | Stage and type tags not covered by a decision | DEC-031 |
| **ISS-015** | Task: `FMA` in the assembler and type checker | Done in Rev 0.5 |
| **ISS-016** | Assembler details | DEC-039 |
| **ISS-017** | Type checker flow rules | DEC-040 |
| **ISS-018** | Bad global addresses | DEC-041 |
| **ISS-019** | Race detector strictness | DEC-042 |
| **ISS-020** | Trace key | DEC-043 |
| **ISS-021** | Workgroup launch and `sr_clock` default | DEC-044 |
| **ISS-022** | `ATOM_ADD` against plain accesses | DEC-045 |
| **ISS-023** | Changing `CONST` during a launch | DEC-064 |
| **ISS-024** | Counting `LDS` bank conflicts | DEC-051 |
| **ISS-025** | `CVT` encoding | DEC-046 |
| **ISS-026** | `PACK` and `UNPACK` | DEC-050 |
| **ISS-027** | `FMA` checker details | DEC-057 |
| **ISS-028** | Two-valued cells in the target proposal | DEC-053 |
| **ISS-029** | Warp count of `ecp5_25f` | DEC-052 |
| **ISS-030** | Rules between target parameters | DEC-054 |
| **ISS-032** | Definition of Stage 3 | DEC-058 to DEC-061 |
| **ISS-033** | Contents of a trace file | DEC-062 |
| **ISS-034** | Adjustments before RTL, from traces | DEC-063 |
| **ISS-036** | `SAVEXEC` and `SETEXEC` with a branch | DEC-068 |
| **ISS-038** | Gaps and unused parts of the ISA | DEC-071: no change. The evidence is in `docs/proposals/ISS-038-isa-usage.md` |
| **ISS-042** | Host side of the core | DEC-075 |
