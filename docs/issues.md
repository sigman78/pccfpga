# Issue Log

"Current behavior" is what the spec and code do until the issue is decided.

## Open

| ID | Needed before | Question | Current behavior |
| :--- | :--- | :--- | :--- |
| **ISS-001** | RTL | Are the opcode numbers final? DEC-006 fixes only `0x00` and `0x01`. | Numbers grouped by function in `spec/isa.yaml`, with later-stage opcodes reserved |
| **ISS-023** | RTL | Is `CONST` coherent with `GLOB` stores? Constants live in global memory (ARCH-041) but are read through a cache. | A `CONST` read counts as a `GLOB` read for races. A warp that reads back its own store sees the new value, which a real cache may not give. |
| **ISS-031** | First target with `HAS_FP32` or a texture unit | How do optional units reach the ISA? `f32` needs a type code (`110` and `111` are free), a stage and semantics. `STAGE_MAX` cannot say whether a target has `f32` or `TEX`, so a binary needs another way to declare them. | `HAS_FP32` is accepted and has no effect. There is no `HAS_TMU`. |
| **ISS-035** | Not scheduled | Should special registers hold the position in the grid, `bid * bdim + tid`? Future proposal: `docs/proposals/ISS-035-grid-position.md`. | Kernels compute it |
| **ISS-036** | RTL | Should `SAVEXEC` and `SETEXEC` jump when `EXEC` becomes 0? Working proposal: `docs/proposals/ISS-036-exec-branch.md`. | A separate `BRA.none` follows |
| **ISS-037** | RTL | How long do scalar, branch and `EXEC` instructions occupy the pipeline, and how long does their warp wait? | Not specified. The simulator has no timing (SIM-009) |

## Closed

The Rev 0.1 review items A1–D3 were closed as DEC-001 to DEC-026.

| ID | Question | Closed by |
| :--- | :--- | :--- |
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
