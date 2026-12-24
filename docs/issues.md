# Issue Log

"Current behavior" is what the spec and code do until the issue is decided.

## Open

| ID | Needed before | Question | Current behavior |
| :--- | :--- | :--- | :--- |
| **ISS-031** | First target with `HAS_FP32` or a texture unit | How do optional units reach the ISA? `f32` needs a type code (`110` and `111` are free), a stage and semantics. `STAGE_MAX` cannot say whether a target has `f32` or `TEX`, so a binary needs another way to declare them. | `HAS_FP32` is accepted and has no effect. There is no `HAS_TMU`. |
| **ISS-044** | A kernel that `LDS` slows down | Should the memory unit serve several lanes per cycle? The profiles have banks (`LDS_BANKS`) and the plan has a coalescer, but `rtl/lsu.sv` serves one lane per cycle, for `LDS`, `CONST` and `GLOB`. A vector access takes 8 cycles there. Shaders hardly notice: they use memory for less than 1% of their time, except for very short ones. Measured in simulation (`docs/targets/ecp5/limits.md`): if all lanes that use one line pass at once, kernels take 6% to 7% fewer cycles in the mean, and up to 18%. With ISS-047 as well, `bitonic` takes 37% fewer. Shaders gain nothing. | One lane per cycle, and `LDS_BANKS` has no effect. SIM-006 counts bank conflicts as if there were banks, and SIM-014 does not know the limit |
| **ISS-045** | A default core clock above 75 MHz | Should a branch be decided in one cycle and change `pc` in the next? In `rtl/gpu_core.sv`, `x1` or the first operand decides `taken`, which goes over a wire of 3 to 4 ns from the lanes to `pc`. This was the slowest path in all 8 placements for 83.3 MHz. A register for `taken`, the target and the new `EXEC` would cut it. `paused` must then be cleared one cycle later too, so a branch probably takes 13 cycles and not 12. Accept it if `just bitstream --check --mhz 80` passes and the shaders gain more from the clock than they lose. Decoding the kind of branch one stage earlier, without another cycle, was tried once and gave no clear gain. But one synthesis is not enough to judge that (`docs/targets/ecp5/README.md`). | One cycle. 75 MHz is the default, and 80 MHz needs luck with the seed: `docs/targets/ecp5/README.md` |
| **ISS-046** | The next change to the core for speed | Which instructions, blocks and limits cost the most cycles on real kernels? Proposal: `docs/proposals/ISS-046-performance-study.md`. | Steps 1 to 6 are done: traces with real times (`just rtl-trace`), the cycles of every instruction (`docs/targets/ecp5/instructions.md`) and of every kind of memory access (`docs/targets/ecp5/memory.md`), and what real kernels wait for (`docs/targets/ecp5/bottlenecks.md`): most often the memory unit, which serves one lane per cycle (ISS-044), and rarely the SDRAM. What each limit is worth is in `docs/targets/ecp5/limits.md`, and led to ISS-047 to ISS-049. Estimates of `just trace cost` are within 2% of the RTL for every launch, so ideas can be tried without changing it. Step 7, the clock, is open |
| **ISS-047** | The next change to the core for speed | Should 8 memory instructions be on their way at a time, instead of 4? In simulation, kernels take 5% to 6% fewer cycles in the mean, `sad` 24%, `matmul` 13% and `raster` 11%. Shaders gain 1%. It doubles three small memories in `rtl/lsu.sv` and one in `rtl/gpu_core.sv`. The effect on the clock is not known. | `SLOTS` is 4 |
| **ISS-048** | The next change to the core for speed | Should a store be done without waiting for the write port? It writes no register, but waits up to 8 cycles for a gap and then stops the pipeline. In simulation, shaders take 4% fewer cycles in the mean, and 3% while the display shows an image. Nothing else that was tried gives them more than 1%. Then two memory instructions, or a store and another instruction, can finish in the same cycle, so the commit port of SIM-015 must carry both. | A store needs a gap |
| **ISS-049** | A kernel that `ATOM_ADD` slows down | Should atomic additions overlap? Each lane now takes 7 cycles, and everything behind it waits. In simulation with one cycle for each lane, `histogram` takes 56% fewer cycles and `bfs` 5%. All others use none, or gain nothing. | One lane after the other |
| **ISS-035** | Not scheduled | Should special registers hold the position in the grid, `bid * bdim + tid`? Future proposal: `docs/proposals/ISS-035-grid-position.md`. | Kernels compute it |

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
| **ISS-037** | Timing of scalar, branch and `EXEC` instructions | DEC-077 |
| **ISS-038** | Gaps and unused parts of the ISA | DEC-071: no change. The evidence is in `docs/proposals/ISS-038-isa-usage.md` |
| **ISS-039** | Caches with stores and `ATOM_ADD` | DEC-078 |
| **ISS-040** | Bus to global memory | DEC-078 |
| **ISS-041** | Order of `ATOM_ADD`s in co-simulation | DEC-078 |
| **ISS-043** | Faults in hardware | DEC-079 |
| **ISS-042** | Host side of the core | DEC-075 |
| **ISS-050** | A kernel language and its compiler | DEC-087 |
