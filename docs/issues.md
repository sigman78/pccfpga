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
| **ISS-006** | Stage 0 simulator | Is `sr_warp_id` the warp's index in its workgroup, or its hardware slot? DEC-022 needs the index. | Index in the workgroup |
| **ISS-007** | Stage 1 simulator | How is `LDS` divided when several workgroups are resident, such as two of 4 warps? | Unspecified. Proposed: addresses are relative to the workgroup and checked against `lds_bytes`. |
| **ISS-008** | Stage 1 simulator | What if `SETEXEC` enables lanes outside `launch_mask`? | Bits 31:8 are ignored. Proposed: the sanitizer reports an error. |
| **ISS-009** | RTL | How does `FMA` fetch three operands? DEC-010 counts 8 BRAMs *per read port*, so three ports by replication cost 24. | Not decided. The simulator is unaffected. |
| **ISS-010** | Stage 3 | Does a scalar `f16` write keep or clear the other half of `rd`? | Unspecified |
| **ISS-011** | Stage 3 | Are `MIN`, `MAX` and `CMP` legal on `f16x2`? `CMP` would produce two results per lane. | Unspecified. DEC-025 covers only `f16`. |
| **ISS-012** | `sim/asm.py` | What data type do the results of `MOVI` and `LD` have in the static checker? Neither instruction carries one. | Undefined. Proposed: untyped until first use, with an optional type annotation in the DSL. |
| **ISS-013** | `sim/asm.py` | Is the assembly text syntax acceptable? SIM-001 will depend on it. | `@~p1 ADD.i32 v2, v0, v1` and `LD.LDS.u8 s3, [s1 + sr_zero + -4]`: guard, then name, sub-op and type |
| **ISS-014** | `sim/asm.py` | Are these tags right? No decision covers them. | Sub-word memory formats and all `sr_*` are Stage 0. `AND`, `OR` and `XOR` accept only `u32`. `SHL` accepts `u32` and `i32`. |

## Closed

The Rev 0.1 review items A1–D3 were closed as DEC-001 to DEC-026.
