# Issue Log

"Current behavior" is what the spec and code do until the issue is decided.

## Open

| ID | Needed before | Question | Current behavior |
| :--- | :--- | :--- | :--- |
| **ISS-001** | RTL | Are the opcode numbers final? DEC-006 fixes only `0x00` and `0x01`. | Numbers grouped by function in `spec/isa.yaml`, with later-stage opcodes reserved |
| **ISS-002** | Stage 2 | Which inline constants should exist? DEC-005 gives examples only. | 16 constants (IDs 208–223). The rest fault. |
| **ISS-003** | Stage 1 simulator | May `SEL` write an `sGPR`? Its selector is per-lane, and DEC-004 requires uniform sources for scalar instructions. | Illegal |
| **ISS-004** | Stage 1 simulator | Is a scalar `ATOM_ADD` intended? Under DEC-004 an `sGPR` destination makes it add once per warp, even when `EXEC == 0`. | Legal, as DEC-004 reads |
| **ISS-005** | Stage 1 simulator | Can a warp launch partly full? DEC-019 defines `launch_mask` by thread count, but `block_dim` must be a multiple of 8, which makes the mask always `0xFF`. | Multiple of 8 required |
| **ISS-007** | Stage 1 simulator | How is `LDS` divided when several workgroups are resident, such as two of 4 warps? | Unspecified. Proposed: addresses are relative to the workgroup and checked against `lds_bytes`. |
| **ISS-008** | Stage 1 simulator | What if `SETEXEC` enables lanes outside `launch_mask`? | Bits 31:8 are ignored. Proposed: the sanitizer reports an error. |
| **ISS-009** | RTL | How does `FMA` fetch three operands? DEC-010 counts 8 BRAMs *per read port*, so three ports by replication cost 24. | Not decided. The simulator is unaffected. |
| **ISS-010** | Stage 3 | Does a scalar `f16` write keep or clear the other half of `rd`? | Unspecified |
| **ISS-011** | Stage 3 | Are `MIN`, `MAX` and `CMP` legal on `f16x2`? `CMP` would produce two results per lane. | Unspecified. DEC-025 covers only `f16`. |
| **ISS-015** | Stage 2 | Task: when `FMA` is encoded, add its `.rnd`/`.sat` modifiers and `S` operand to the assembler, and the source check of ISA-086. | Specified, not implemented |
| **ISS-016** | Stage 1 simulator | Are these assembler details right? DEC-029 and DEC-030 do not cover them. | Addresses, shift amounts and sub-word store data accept `u32` or `i32`. Special registers and small integer constants count as either, and `sr_zero` fits any type. `CALL`, `SAVEXEC` and `VOTE` yield `u32`. `ST.b32` data and `BRA` conditions are not checked. A bitcast is written `v0:u32`. Comments start with `//`. |
| **ISS-017** | Stage 1 simulator | Are the checker's flow rules right? DEC-029 does not cover them. | A use is checked against every write that may reach it (ISA-085). `EXEC` counts as fully restored only by `SETEXEC` from a register that `SAVEXEC` filled at full `EXEC`, so reusing a register as another type around nested `warp_if` blocks may need a bitcast. `RET` may return to any `CALL`. Reading a register that nothing wrote is left to the simulator's poison check. |
| **ISS-018** | Stage 1 simulator | How do bad global addresses behave? | Addresses wrap at 32 bits. The simulator faults on any access outside a buffer the host allocated, and leaves address 0 unmapped. |
| **ISS-019** | Stage 1 simulator | How strict is the race detector? SIM-005 excuses equal values within one `ST` but does not mention them across warps. It covers only one workgroup, although ARCH-043 also leaves `GLOB` conflicts between workgroups unordered. | Two warps writing the same byte is a race even if the values match. Conflicts between workgroups are not reported. Proposed: report them too. |
| **ISS-020** | Co-simulation | Is the trace key right? `sr_warp_id` is local to the workgroup (DEC-032), so `(core_id, warp_id)` alone is ambiguous. | Records add `workgroup`. `issue_seq_id` counts per warp, so it does not depend on scheduling. |
| **ISS-021** | Stage 1 simulator | How are workgroups launched, and what does `sr_clock` read with no harness? | Row-major order, each as soon as all its warps fit, so several can be resident. `sr_clock` counts instructions issued by the core. |

## Closed

The Rev 0.1 review items A1–D3 were closed as DEC-001 to DEC-026.

| ID | Question | Closed by |
| :--- | :--- | :--- |
| **ISS-006** | Meaning of `sr_warp_id` | DEC-032 |
| **ISS-012** | Static types of `MOVI` and `LD` results | DEC-029 |
| **ISS-013** | Assembly text syntax | DEC-030 |
| **ISS-014** | Stage and type tags not covered by a decision | DEC-031 |
