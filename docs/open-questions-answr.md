# Spec Review Decisions (Rev 0.1 $\to$ Rev 0.2)

**Instructions for Coding Agent:**
Apply all settled decisions below to `docs/architecture.md`, `docs/isa.md`, and `handoff.md`, then delete the resolved items from the open-questions list and proceed to generating `spec/isa.yaml`.

---

## Group A: Encoding Gaps

### A1. Predicate Operands & Sub-Op Encodings
- **Encoding:** `pd` in `rd[2:0]` (`p0` illegal), `ps1` in `rs1[3:0]`, `ps2` in `rs2[3:0]`. Bit 3 of a predicate source inverts it (matching `pred[3]`). All unused upper bits in these fields must be `0` or fault.
- **Constant predicate sources:** `p0` (`0000` = constant true) and `~p0` (`1000` = constant false) are **allowed** in `ps1`/`ps2` (so `PLOG` can express `NOT`/`MOV` without extra opcodes).
- **Locked `space` sub-ops:**
  - `CMP`: `00` = `EQ`, `01` = `NE`, `10` = `LT`, `11` = `LE` (`GT`/`GE` are assembler pseudo-ops swapping `rs1`/`rs2`).
  - `PLOG`: `00` = `AND`, `01` = `OR`, `10` = `XOR`, `11` = reserved (source inversion covers `NOT`/`NAND`/`NOR`/`ANDN`).
  - `VOTE`: `00` = `BALLOT`, `01` = `ANY`, `10` = `ALL`, `11` = reserved.

### A2. `LD` / `ST` / `ATOM_ADD` Widths & Operand Wiring
- On `LD`/`ST` only, `type` selects the memory element format:
  - `000` = `b32`, `001` = `u8`, `010` = `i8`, `011` = `u16`, `100` = `i16`, `101`–`111` = reserved.
  - `LD` zero- or sign-extends sub-word loads to 32 bits. `ST` accepts only `b32`, `u8`, and `u16`.
- **Uniform address/data operand wiring:**
  - `LD rd, [rs1 + rs2 + imm16]` (`rs3 = 0` unused)
  - `ST [rs1 + rs2 + imm16], rs3` (`rd = 0` unused)
  - `ATOM_ADD rd, [rs1 + rs2 + imm16], rs3` (`rd = sr_zero` to discard old value)
  - Pass `rs2 = sr_zero` when no index register is needed.

### A3. `BRA` Conditions
- `space` selects the branch condition on scalar `rs1`:
  - `00` = always (`rs1` unused, must be `0`)
  - `01` = zero (`rs1 == 0`)
  - `10` = nonzero (`rs1 != 0`)
  - `11` = reserved
- `BRA.NONE` is an assembler alias for `BRA.Z sr_exec`.

### A4. Scalar vs. Vector Execution Rules
- **Default rule:** The bank of `rd` decides. `rd` $\in$ `sGPR` (`128`–`191`) makes the instruction **scalar**: executes once per warp, ignores `EXEC`, requires uniform sources, and requires `pred = 0`. `LD` with `rd` $\in$ `sGPR` is a scalar load. `sr_zero` as `rd` counts as vector. Control-flow instructions require `pred = 0`.
- **Explicit edge cases:**
  1. `VOTE` and `SAVEXEC`: Cross-lane/control ops—write `sGPR`, require `pred = 0`, and read per-lane predicate `ps1`.
  2. `SETEXEC`: Executes unconditionally regardless of current `EXEC` (so a warp can restore `EXEC` after hitting `0`).
  3. `ST`: Always **vector** (masked by `EXEC & pred`), even if `rs1`, `rs2`, and `rs3` are all uniform. Single-thread stores must guard with a single-lane predicate (e.g., `lane_id == 0`).

### A5. Special Registers & Inline Constants
- `192`: `sr_zero` (`0x00000000`, valid in all formats; writes discarded).
- `193`–`202`: Number the 10 named special registers in order:
  - `193` `sr_lane_id`, `194` `sr_warp_id`, `195` `sr_tid_x`, `196` `sr_tid_y`, `197` `sr_bid_x`, `198` `sr_bid_y`, `199` `sr_bdim_x`, `200` `sr_bdim_y`, `201` `sr_exec`, `202` `sr_clock`.
- `203`–`207`: Reserved (fault on access).
- `208`–`255`: Inline constants, each with one fixed 32-bit bit pattern (separate IDs for `1.0` in `q16.16` `0x00010000`, `q8.24` `0x01000000`, `f16x2` `0x3C003C00`, etc.).

### A6. Opcode Numbers & Reserved Fields
- Every instruction in `spec/isa.yaml` must explicitly list its used fields; any unused bit must be `0` or fault at decode.
- Opcode `0x00` is **illegal** (zeroed memory faults immediately).
- Opcode `0x01` is reserved for **`NOP`** (all other bits must be `0`).

### A7. Granular Stage Tags
- Each instruction has a base `stage`, and individual `type`, `space`, and `sr` entries may carry higher stage overrides.
- Effective stage = $\max(\text{op.stage}, \text{type.stage}, \text{space.stage}, \text{sr.stage})$.

### A8. Fixed-Point Types on Integer ALU
- `ADD`, `SUB`, `CMP`, `MIN`, `MAX` accept `q16.16` and `q8.24` (Stage 2 via `type.stage`) and behave identically to `i32`.
- No saturating `ADD` in v1 (`FMA.sat rd, a, c_one, b` covers saturating fixed-point add if needed).
- `MUL` stays `u32`/`i32` only. `SEL` accepts any `type` as a bitwise mux.

### A9. Inverted `p0` in `pred`
- `pred = 1000` in bits `[56:53]` is **illegal** and faults at decode.

---

## Group B: Errors & Contradictions

### B1. `vGPR` Budget & Configurable Warp Count
- Define the `vGPR` pool explicitly **per logical lane**: `VGPR_POOL_PER_LANE = 1024`, default `WARP_SIZE = 8`, default `MAX_WARPS = 8` (configurable parameter up to `16`).
- Document in `docs/architecture.md` that on a 4-physical-lane / 2-beat core, 1024 words per logical lane = 8 BRAMs per read port (with a 512-word-per-logical-lane option halving that to 4 BRAMs for smaller FPGAs).
- Note that the `16 warps x 64` windowing example applies when `MAX_WARPS = 16`.

### B2. `FMA` Saturation & 65-Bit Accumulator
- Use a **65-bit signed accumulator** `acc[64:0]` (exact even at worst-case `S = 32`).
- Saturation test: check all bits **`acc[64 : 31 + S]`**. If they are not all identical, clamp to `0x7FFFFFFF` when `acc[64] == 0` and `0x80000000` when `acc[64] == 1`.

### B3. Uniform vs. Varying Special Registers
- **Varying (rejected by scalar instructions):** `sr_lane_id`, `sr_tid_x`, `sr_tid_y`.
- **Uniform:** `sr_zero`, `sr_warp_id`, `sr_bid_x`, `sr_bid_y`, `sr_bdim_x`, `sr_bdim_y`, `sr_exec`, `sr_clock`, and all inline constants `208`–`255`.

### B4. `SEL` Selector Encoding (No Predication Exception)
- Put `SEL`'s selector predicate `ps` in **`rs3[3:0]`** (matching A1's source predicate encoding; `rs3[7:4] = 0`).
- `SEL` now follows the universal vector write-mask rule (`write_mask = EXEC & pred`) with zero exceptions.
- Poison checking inspects only the selected source (`rs1` or `rs2`) per active lane.

### B5. `const_base` Kernel Arguments
- For `space = CONST`, hardware computes `phys_addr = const_base + byte_offset` (bounds-checked against `const_size` in the Kernel Descriptor) into global memory.
- Stage 0 tests embed buffer pointers directly via `MOVI`.

---

## Group C: Undefined Behavior

- **C1 (PC & branch units):** Instruction words. Branch target = `pc + 1 + sext(imm16)`. `CALL` link = `pc + 1`.
- **C2 (Address `imm16`):** Signed for `LD`, `ST`, and `ATOM_ADD`.
- **C3 (Shift amounts):** Mask `rs2` to its low 5 bits (`rs2 & 0x1F`).
- **C4 (Alignment & endianness):** Little-endian. Misaligned memory access faults.
- **C5 (`EXIT` with inactive lanes):** Ends the whole warp. Define `launch_mask = (1 << active_threads_in_warp) - 1`; sanitizer reports an error if `EXEC != launch_mask` at `EXIT`.
- **C6 (Inactive predicate lanes & `VOTE`):** `CMP`/`PLOG` leave inactive lane predicate bits unchanged. `VOTE` masks by `EXEC`:
  - `BALLOT`: `EXEC & ps_bits` (`0` if `EXEC == 0`)
  - `ANY`: `(EXEC & ps_bits) != 0` (`0` if `EXEC == 0`)
  - `ALL`: `(EXEC & ~ps_bits) == 0` (vacuously `1` if `EXEC == 0`)
- **C7 (`ATOM_ADD`):** Supported in `GLOB` and `LDS` on 32-bit integer words (`u32`/`i32` wraparound). When multiple active lanes target the same address, apply in ascending lane order; concurrent `ATOM_ADD`s are race-free.
- **C8 (`(tid.x, tid.y)` mapping):** Row-major permanently: `tid.y * bdim.x + tid.x = warp * 8 + lane`. (Stage 3 shaders swizzle `lane_id` in software if 2x2 quads are desired.)
- **C9 (`BAR` memory ordering):** Orders both `LDS` and `GLOB` accesses within the workgroup. Extend the handoff race detector to cover cross-warp `GLOB` hazards within a workgroup (cross-workgroup `GLOB` ordering still requires a kernel boundary).

---

## Group D: Later Stages

- **D1 (`FMA` fields, Stage 2):** `space[0]` = round (**round-half-up**, `+ (1 << (S - 1))` when `S > 0`, no-op when `S == 0`), `space[1]` = saturate. `imm16[5:0]` holds plain shift `S` $\in \{0, 8, 16, 24, 32\}$ (upper bits `0`, any other value faults). `type` carries the format of `rd`/`rs3` (`i32`, `q16.16`, `q8.24`).
- **D2 (`f16` `op_sel`, Stage 3):** On `type = f16` ops (`ADD`, `SUB`, `FMA`, `MIN`, `MAX`, `CMP`, `SFU`), encode half-word selectors in **`imm16[3:0]`** (`bit 0` = `rd_hi`, `bit 1` = `rs1_hi`, `bit 2` = `rs2_hi`, `bit 3` = `rs3_hi`; unused operand bits and `imm16[15:4]` must be `0`). This leaves `space` free for `CMP` and `SFU`.
- **D3 (`sr_clock` in tandem co-sim):** Treat `sr_clock` as a volatile read; the co-simulation harness injects the RTL commit-trace value into the functional model.