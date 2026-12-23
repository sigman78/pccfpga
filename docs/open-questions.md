# Open Questions: Review of the Rev 0.1 Drafts

Reviewed: `docs/architecture.md`, `docs/isa.md`, `handoff.md` (2026-12-22).

Every item has a proposed resolution. None is applied to the specs yet. When an item is settled,
update the spec and delete the item here.

| Group | Items | Needed before |
| :--- | :--- | :--- |
| A. Encoding gaps | A1–A9, plus B3, C1 and C2 | `spec/isa.yaml` and `sim/asm.py` |
| B. Errors and contradictions | B1–B5 | B1: hardware sizing. B2: Stage 2. B4, B5: `sim/core.py` |
| C. Undefined behavior | C3–C9 | `sim/core.py` |
| D. Later stages | D1–D3 | Stage 2 and 3 |

## A. Encoding gaps

### A1. Predicate operands have no encoding
`CMP`, `PLOG`, `VOTE` and `SAVEXEC` take `pd`, `ps1` or `ps2`, but predicates are not in the 0–255
register space and no field is assigned to them.

**Proposed:** `pd` in `rd[2:0]`, `ps1` in `rs1[2:0]`, `ps2` in `rs2[2:0]`. Bit 3 of a source inverts
it, matching the layout of the `pred` field. The remaining bits must be zero. `pd = p0` is illegal.

### A2. `LD`/`ST` cannot express 8-bit or 16-bit access
`isa.md` says `type` sets the width, but the type table has no 8-bit or 16-bit integer format.
RGBA8 and Z16 buffers and the byte-level poison flags all imply sub-word access.

**Proposed:** on `LD`/`ST` only, `type` selects a memory format: `000` b32, `001` u8, `010` i8,
`011` u16, `100` i16. Loads extend to 32 bits. `ST` accepts b32, u8 and u16.

### A3. `BRA` conditions are undefined
`isa.md` says "scalar-conditional" without naming an operand. `BRA.NONE` appears only in
`architecture.md`. Stage 0 has no `CMP`, so without a scalar condition it cannot express a loop.

**Proposed:** `space` selects the condition on scalar `rs1`: `00` always, `01` zero, `10` nonzero,
`11` reserved. `BRA.NONE` becomes an alias for `BRA.Z sr_exec`. Stage 0 loops count down with
`SUB s, s, one` and `BRA.NZ s`.

### A4. Nothing states what makes an instruction scalar
`XOR s_else, s_save, exec` uses the same opcode as the vector `XOR`. How `pred` applies to scalar
instructions is described only as "where applicable".

**Proposed:** the bank of `rd` decides. An `sGPR` destination makes the instruction scalar: it runs
once, ignores `EXEC`, requires uniform sources, and requires `pred = 0`. `LD` to an `sGPR` is a scalar
load. Control instructions also require `pred = 0`. `sr_zero` as a destination counts as vector.

### A5. Special registers and inline constants have no IDs
Fifteen slots (193–207) are reserved for ten named registers with no numbers. `c_*` values such as
`1.0` have a different bit pattern in each format, and the instruction's `type` cannot always pick one,
because `FMA` does not encode per-source types.

**Proposed:** number the ten names from 193 in the order listed and reserve 203–207. Give each constant
ID one fixed 32-bit pattern, so `1.0` in q16.16 and `1.0` in q8.24 are separate IDs.

### A6. No opcode numbers and no reserved-field map
Fault-on-reserved-bits needs the used fields of every instruction. Unused register fields are also
ambiguous, because 0 means `v0`.

**Proposed:** each instruction in `isa.yaml` lists its used fields, and every unused bit must be zero.
Opcode 0 is illegal, so running into zeroed memory faults at once.

### A7. One stage tag per instruction is too coarse
`LD` is Stage 0 for `GLOB` and Stage 1 for `LDS`/`CONST`. `ADD` is Stage 0 for integers and Stage 3
for `f16`.

**Proposed:** each instruction has a base stage, and individual `type` and `space` values may
override it with a higher one.

### A8. Fixed-point types are missing from the integer instructions
`ADD`, `SUB`, `CMP`, `MIN` and `MAX` list only `u32`/`i32`, or no types at all, so the static checker
would reject adding two q16.16 values.

**Proposed:** these accept q16.16 and q8.24 and behave exactly as `i32`. There is no saturating `ADD`
in v1. `MUL` stays integer-only.

### A9. Inverted `p0` is unspecified
`pred = 1000` means "never execute".

**Proposed:** reserve it, so the decoder faults. The assembler can use `sr_zero` writes for no-ops.

## B. Errors and contradictions

### B1. "Per lane" is ambiguous in the vGPR budget
The table gives each lane 1024 registers, next to a row that defines 4 *physical* lanes. The windowing
examples (8 warps × 128, 16 warps × 64) each fill 1024 words, which works only if "lane" means one of
the 8 *logical* lanes.

| Reading | BRAMs per core | Limit on the sum of `vgpr_count` over resident warps |
| :--- | :---: | :--- |
| Per logical lane | 8 | 1024, for example 8 warps × 128 |
| Per physical lane | 4 | 512, for example 8 warps × 64. The address also needs a beat bit. |

**Proposed:** per logical lane, which keeps the examples and the `phys_addr` formula as written. Under
either reading, `FMA` reads three operands from a two-port BRAM, so check operand fetch before RTL.

The 16-warp example also exceeds the default of 8 resident warps. State whether the warp count is a
configurable parameter.

### B2. The `FMA` saturation test misses overflow
The draft clamps when a bit *above* `31 + S` differs from `acc[63]`. Bit `31 + S` is the sign bit of
the result, so it must be tested too. Checked numerically:

| Input | Draft rule | Correct |
| :--- | :--- | :--- |
| q16.16, 200.0 × 200.0, S = 16 | `0x9C400000` | `0x7FFFFFFF` |
| q8.24, 12.0 × 12.0, S = 24 | `0x90000000` | `0x7FFFFFFF` |

At S = 32 the sum also needs 65 signed bits, so a 64-bit accumulator can wrap before the test.

**Proposed:** use an accumulator of at least 65 bits, and clamp unless all bits from `31 + S` up to the
top are equal.

### B3. Special registers are not all uniform
`architecture.md` §3.2 says special registers are broadcast to all lanes. `lane_id`, `tid.x` and
`tid.y` differ per lane.

**Proposed:** mark each special register uniform or varying. Scalar instructions reject varying ones.

### B4. `SEL` breaks the general predication rule
§3.2 gates vector writes with `EXEC & pred`. `SEL` uses `pred` as its selector, so that rule would
stop it from ever writing `rs2`.

**Proposed:** state the exception. `SEL` writes every lane in `EXEC`. Poison checking applies only to
the source selected in each lane.

### B5. Kernels cannot find their arguments
The descriptor has `const_base`, but no register exposes it, and it may point into either `CONST` or
`GLOB`.

**Proposed:** `CONST` addresses are offsets from `const_base`, applied by hardware. Stage 0 has no
`CONST`, so its tests embed pointers with `MOVI`.

## C. Undefined behavior

| # | Question | Proposed |
| :--- | :--- | :--- |
| C1 | Unit and base of PC, `imm16` branch offsets and `CALL` links | Instruction words. Target is `pc + 1 + signed imm16`. The link is `pc + 1`. |
| C2 | Signedness of `imm16` in addresses | Signed for `LD`, `ST` and `ATOM_ADD` |
| C3 | Shift amounts of 32 or more | Use the low 5 bits of `rs2` |
| C4 | Misaligned access and byte order | Misaligned access faults. Little-endian. |
| C5 | `EXIT` while some lanes are inactive | Ends the whole warp. The sanitizer reports an error if `EXEC` is not the launch mask. |
| C6 | Predicate bits of inactive lanes after `CMP` or `PLOG` | Unchanged, as for registers. `VOTE` looks only at lanes in `EXEC`. |
| C7 | `ATOM_ADD` address space, and order when lanes share an address | `GLOB` and `LDS`. Ascending lane order. |
| C8 | Mapping from `(tid.x, tid.y)` to warp and lane | Row-major: `tid.y * bdim.x + tid.x = warp * 8 + lane`. Revisit before `SHFL`, because 2 × 2 quads would favor a 4 × 2 warp. |
| C9 | Whether `BAR` orders `GLOB` accesses | Yes, within the workgroup. The handoff's race detector covers only `LDS` across warps; extend it to `GLOB`. |

## D. Later stages

- **D1. `FMA` fields (Stage 2).** `space[1]` is saturate, but the rounding bit is not named. Proposed:
  `space[0]`. Store `S` as its plain value in `imm16`, and have `type` carry the type of `rd`.
- **D2. `space` is overloaded for `f16` (Stage 3).** It selects the register half for scalar `f16`, but
  it is also the comparison on `CMP` and the function on `SFU`. Two bits also cannot select halves for
  three sources and a destination. `imm16` is free on these instructions.
- **D3. `clock` breaks tandem co-simulation.** The functional simulator cannot reproduce a hardware
  cycle count. Proposed: the co-simulation harness copies the hardware value from the trace.
