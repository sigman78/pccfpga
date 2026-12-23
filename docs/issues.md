# Issue Log

"Current behavior" is what the spec and code do until the issue is decided.

## Open

| ID | Needed before | Question | Current behavior |
| :--- | :--- | :--- | :--- |
| **ISS-001** | RTL | Are the opcode numbers final? DEC-006 fixes only `0x00` and `0x01`. | Numbers grouped by function in `spec/isa.yaml`, with later-stage opcodes reserved |
| **ISS-009** | RTL | How does `FMA` fetch three operands? DEC-010 counts 8 BRAMs *per read port*, so three ports by replication cost 24. | Not decided. The simulator is unaffected. |
| **ISS-010** | Stage 3 | Does a scalar `f16` write keep or clear the other half of `rd`? For `CVT`, which of `imm16[4:3]` is the source half? DEC-046 lists `src_hi` first. | Unspecified |
| **ISS-011** | Stage 3 | Are `MIN`, `MAX` and `CMP` legal on `f16x2`? `CMP` would produce two results per lane. | Unspecified. DEC-025 covers only `f16`. |
| **ISS-023** | RTL | Is `CONST` coherent with `GLOB` stores? Constants live in global memory (ARCH-041) but are read through a cache. | A `CONST` read counts as a `GLOB` read for races. A warp that reads back its own store sees the new value, which a real cache may not give. |
| **ISS-024** | RTL | How should `LDS` bank conflicts be counted? SIM-006 gives only the bank formula. | Per warp instruction, each bank's accesses beyond its first. Lanes sharing a word count once, except for `ATOM_ADD`. The two 4-lane beats are ignored, so this is an upper bound. |
| **ISS-026** | Stage 2 | What do `PACK` and `UNPACK` do? | Drafted in `docs/proposals/ISS-026-pack-unpack.md`, awaiting approval. Not encoded |
| **ISS-027** | Stage 3 | Are the `FMA` checker details right? DEC-029 does not cover them. | Integer registers and constants count as 0 fractional bits. `u32` factors are rejected. `sr_zero` as a factor accepts any shift. |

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
| **ISS-025** | `CVT` encoding | DEC-046 |
