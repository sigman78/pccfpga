# 64-Bit SIMT ISA Specification

Rev: 0.2
Last changed: 2026.12.22

IDs follow `docs/conventions.md`. Tables between `gen` markers come from `spec/isa.yaml`: edit that file and run `just docs`.

## 1. Instruction Word Format
**ISA-001** All instructions are fixed **64-bit** words aligned to 8-byte boundaries.

```text
63    57 56  53 52 50 49 48 47   40 39   32 31   24 23   16 15            0
+-------+------+-----+-----+-------+-------+-------+-------+--------------+
|  op   | pred |type |space|  rd   |  rs1  |  rs2  |  rs3  |    imm16     |
| 7 bit |4 bit |3 bit|2 bit| 8 bit | 8 bit | 8 bit | 8 bit |   16 bit     |
+-------+------+-----+-----+-------+-------+-------+-------+--------------+
```

- **`op` `[63:57]` (7 bits):** Primary opcode (128 slots).
- **`pred` `[56:53]` (4 bits):** `[56]` = invert predicate; `[55:53]` = predicate register `p0`–`p7` (`p0` is hardwired true / all-1s).
- **`type` `[52:50]` (3 bits):** Operand data format or memory element format.
- **`space` `[49:48]` (2 bits):** Sub-op: address space on memory instructions, comparison on `CMP`, condition on `BRA`, function on `PLOG`, `VOTE` and `SFU`, round/saturate on fixed-point `FMA`.
- **`rd`, `rs1`, `rs2`, `rs3` `[47:16]` (4 $\times$ 8 bits):** Unified register IDs (`0`–`255`), or predicate operands.
- **`imm16` `[15:0]` (16 bits):** Signed address or branch offset, fixed-point shift `S`, or `f16` half selectors.

**ISA-002** **32-bit immediate (`MOVI`):** Concatenates `rs2:rs3:imm16` (`[31:0]`) into a single 32-bit literal.

**ISA-003** **Reserved bits:** Every bit outside an instruction's used fields must be 0. Any other value faults at decode, as do reserved codes in a used field. (DEC-006)

**ISA-004** **Fixed opcodes:** Opcode `0x00` is illegal, so running into zeroed memory faults at once. Opcode `0x01` is `NOP`. (DEC-006)

**ISA-005** **Stages:** The effective stage of an instruction is the highest stage among its opcode, type, sub-op and named registers. Tools given `--stage N` reject anything above `N`. (DEC-007)

---

## 2. Operands

### 2.1 Unified 8-Bit Register Space
**ISA-010** Register fields address one 8-bit space:

| ID Range | Mnemonic | Bank | Access | Description |
| :---: | :--- | :--- | :---: | :--- |
| `0`–`127` | `v0`–`v127` | Vector GPR | R/W | Windowed per-thread 32-bit registers (`warp_base + id`) |
| `128`–`191` | `s0`–`s63` | Scalar GPR | R/W | Warp-uniform 32-bit registers |
| `192`–`207` | `sr_*` | Special | R-Only | Hardware state. `sr_zero` also accepts and discards writes |
| `208`–`255` | `c_*` | Inline Const | R-Only | Fixed 32-bit patterns |

**ISA-011** **Special registers.** IDs not listed are reserved and fault. (DEC-005)

<!-- gen:special -->
| ID | Name | Per lane | Description |
| :--- | :--- | :--- | :--- |
| `192` | `sr_zero` | uniform | Reads 0; writes are discarded |
| `193` | `sr_lane_id` | varying | Lane within the warp |
| `194` | `sr_warp_id` | uniform | Warp within the workgroup (ISS-006) |
| `195` | `sr_tid_x` | varying | Thread x within the workgroup |
| `196` | `sr_tid_y` | varying | Thread y within the workgroup |
| `197` | `sr_bid_x` | uniform | Workgroup x within the grid |
| `198` | `sr_bid_y` | uniform | Workgroup y within the grid |
| `199` | `sr_bdim_x` | uniform | Workgroup width in threads |
| `200` | `sr_bdim_y` | uniform | Workgroup height in threads |
| `201` | `sr_exec` | uniform | `EXEC` mask, zero-extended |
| `202` | `sr_clock` | uniform | Cycle counter (volatile, DEC-026) |
<!-- /gen -->

**ISA-012** **Inline constants.** Each ID is one fixed bit pattern, whatever the instruction's `type`. IDs not listed are reserved and fault. The list is provisional (ISS-002). (DEC-005)

<!-- gen:constants -->
| ID | Name | Bits | Stage |
| :--- | :--- | :--- | :--- |
| `208` | `c_one` | `0x00000001` | 0 |
| `209` | `c_neg_one` | `0xFFFFFFFF` | 0 |
| `210` | `c_two` | `0x00000002` | 0 |
| `211` | `c_three` | `0x00000003` | 0 |
| `212` | `c_four` | `0x00000004` | 0 |
| `213` | `c_eight` | `0x00000008` | 0 |
| `214` | `c_sixteen` | `0x00000010` | 0 |
| `215` | `c_q16_half` | `0x00008000` | 2 |
| `216` | `c_q16_one` | `0x00010000` | 2 |
| `217` | `c_q16_neg_one` | `0xFFFF0000` | 2 |
| `218` | `c_q8_half` | `0x00800000` | 2 |
| `219` | `c_q8_one` | `0x01000000` | 2 |
| `220` | `c_q8_neg_one` | `0xFF000000` | 2 |
| `221` | `c_f16x2_half` | `0x38003800` | 3 |
| `222` | `c_f16x2_one` | `0x3C003C00` | 3 |
| `223` | `c_f16x2_neg_one` | `0xBC00BC00` | 3 |
<!-- /gen -->

### 2.2 Predicates
- **ISA-013** **Predicate operands:** `pd` is in `rd[2:0]` and must be `p1`–`p7`. Sources `ps1`, `ps2` and `ps3` are in `rs1[3:0]`, `rs2[3:0]` and `rs3[3:0]`, where bit 3 inverts the predicate. The upper bits must be 0. (DEC-001)
- **ISA-014** **Constant sources:** `p0` (true) and `~p0` (false) are legal as predicate *sources*, so `PLOG` covers `NOT` and `MOV`. (DEC-001)
- **ISA-015** **Guard:** `pred = 1000` (`~p0`, never execute) is illegal and faults. (DEC-009)
- **ISA-016** **`SEL`:** The selector is `ps3`, separate from the guard. Only the selected source of each active lane is checked for poison. (DEC-013)

---

## 3. Data Types & Typing Rules

### 3.1 Formats
**ISA-020** Registers are **untyped** 32-bit words in hardware. The `type` field defines how the instruction interprets them. Codes not listed are reserved: `110` for `f32` or `q24.8`, and `111` for `u8x4` or `unorm16x2`.

<!-- gen:types -->
| `type` | Mnemonic | Stage | Description |
| :--- | :--- | :--- | :--- |
| `000` | `u32` | 0 | Unsigned integer, pointer or raw bits (assembler alias `b32`) |
| `001` | `i32` | 0 | Signed two's-complement integer |
| `010` | `q16.16` | 2 | Signed fixed-point, 16 fractional bits |
| `011` | `q8.24` | 2 | Signed fixed-point, 24 fractional bits |
| `100` | `f16` | 3 | IEEE-754 half precision in one half of the register |
| `101` | `f16x2` | 3 | Two f16 values, in `[15:0]` and `[31:16]` |
<!-- /gen -->

**ISA-021** `ADD`, `SUB`, `CMP`, `MIN` and `MAX` treat `q16.16` and `q8.24` exactly as `i32`. There is no saturating `ADD`: `FMA.sat rd, a, c_one, b` with $S = 0$ does the same job. `MUL` accepts only `u32` and `i32`. `SEL` is a bitwise mux for every type. (DEC-008)

**ISA-022** On `LD` and `ST`, `type` selects a memory element format instead. `ST` accepts only `b32`, `u8` and `u16`. (DEC-002)

<!-- gen:mem_types -->
| `type` | Mnemonic | Stage | Description |
| :--- | :--- | :--- | :--- |
| `000` | `b32` | 0 | 32-bit word |
| `001` | `u8` | 0 | 8 bits, zero-extended on load |
| `010` | `i8` | 0 | 8 bits, sign-extended on load |
| `011` | `u16` | 0 | 16 bits, zero-extended on load |
| `100` | `i16` | 0 | 16 bits, sign-extended on load |
<!-- /gen -->

**ISA-023** Shifts use only the low 5 bits of `rs2`. (DEC-017)

### 3.2 Fixed-Point `FMA` (Stage 2)
**ISA-060** For signed fixed-point `FMA rd, rs1, rs2, rs3, #S`:
- Given fractional widths $f_1, f_2$ for `rs1, rs2` and $f_d$ for `rs3` / `rd`, the assembler computes:
  $$S = f_1 + f_2 - f_d, \quad S \in \{0, 8, 16, 24, 32\}$$
- `imm16[5:0]` holds the plain value of $S$. Any other value faults, and the upper bits must be 0.
- `type` is the format of `rd` and `rs3`: `i32`, `q16.16` or `q8.24`.
- `space[0]` enables rounding and `space[1]` enables saturation. (DEC-024)

**ISA-061** Hardware computes a **65-bit signed** accumulator, which is exact in every case:
$$\text{acc} = (\text{rs1} \times \text{rs2}) + (\text{sext}(\text{rs3}) \ll S) + \text{round\_bit}$$
- $\text{round\_bit} = 1 \ll (S - 1)$ if rounding is enabled and $S > 0$, otherwise 0. This rounds half up.
- The result is `acc[31 + S : S]`.
- If saturation is enabled and the bits `acc[64 : 31 + S]` are not all identical, the result is `0x7FFFFFFF` when `acc[64] == 0` and `0x80000000` when `acc[64] == 1`. (DEC-011, DEC-024)

### 3.3 Scalar `f16` (Stage 3)
**ISA-070** On `type = f16`, `imm16[3:0]` selects the high half of each operand: bit 0 = `rd`, bit 1 = `rs1`, bit 2 = `rs2`, bit 3 = `rs3`. Bits for unused operands and `imm16[15:4]` must be 0. This applies to `ADD`, `SUB`, `FMA`, `MIN`, `MAX`, `CMP` and `SFU`. (DEC-025)

---

## 4. Instruction Rules
- **ISA-030** **Addresses:** Memory instructions compute `rs1 + rs2 + sext(imm16)` in bytes. Use `sr_zero` when there is no index. (DEC-002, DEC-016)
- **ISA-031** **`ST` is always vector**, even when every operand is uniform. To store once per warp, guard it with a single-lane predicate such as `lane_id == 0`. (DEC-004)
- **ISA-040** **Program counter:** PC, branch offsets and links count instruction words. A branch target is `pc + 1 + sext(imm16)`, and a `CALL` link is `pc + 1`. (DEC-015)
- **ISA-041** **Branch conditions:** `BRA` tests one uniform value, `rs1`. `BRA.ALWAYS`, written `BRA`, has `rs1 = 0`. (DEC-003)
- **ISA-042** **Votes:** `VOTE` looks only at lanes in `EXEC`. When `EXEC == 0`, `BALLOT` and `ANY` return 0 and `ALL` returns 1. (DEC-020)
- **ISA-043** **Control instructions:** `NOP`, `EXIT`, `BRA`, `CALL`, `RET`, `BAR`, `SAVEXEC`, `SETEXEC` and `VOTE` run once per warp and must have `pred = 0`. (DEC-004)

**ISA-050** The assembler provides these aliases, which have no encoding of their own:

| Alias | Encoded as | Source |
| :--- | :--- | :--- |
| `BRA.NONE target` | `BRA.Z sr_exec, target` | DEC-003 |
| `CMP.GT pd, a, b` | `CMP.LT pd, b, a` | DEC-001 |
| `CMP.GE pd, a, b` | `CMP.LE pd, b, a` | DEC-001 |

---

## 5. Instruction Set

### 5.1 Stages 0 and 1
**ISA-051** Encoded instructions. Opcode numbers other than `0x00` and `0x01` are provisional (ISS-001). A sub-op or type marked `(Sn)` needs that stage.

<!-- gen:instructions -->
| Code | Opcode | Stage | Operands | `type` | `space` | Semantics |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0x01` | `NOP` | 0 | — | — | — | No operation |
| `0x02` | `EXIT` | 0 | — | — | — | End the whole warp |
| `0x03` | `BRA` | 0 | `rs1, imm16` | — | `00` `ALWAYS`, `01` `Z`, `10` `NZ` | If the condition on `rs1` holds, `pc = pc + 1 + imm16` |
| `0x04` | `CALL` | 1 | `sd, imm16` | — | — | `rd = pc + 1; pc = pc + 1 + imm16` |
| `0x05` | `RET` | 1 | `rs1` | — | — | `pc = rs1` |
| `0x06` | `BAR` | 1 | — | — | — | Workgroup barrier; orders `LDS` and `GLOB` accesses |
| `0x07` | `SAVEXEC` | 1 | `sd, ps1` | — | — | `rd = EXEC; EXEC = EXEC & ps1` |
| `0x08` | `SETEXEC` | 1 | `rs1` | — | — | `EXEC = rs1[7:0]`, even when `EXEC == 0` |
| `0x10` | `ADD` | 0 | `rd, rs1, rs2` | `u32`, `i32`, `q16.16` (S2), `q8.24` (S2) | — | `rs1 + rs2`, wrapping |
| `0x11` | `SUB` | 0 | `rd, rs1, rs2` | `u32`, `i32`, `q16.16` (S2), `q8.24` (S2) | — | `rs1 - rs2`, wrapping |
| `0x12` | `MUL` | 0 | `rd, rs1, rs2` | `u32`, `i32` | — | Low 32 bits of `rs1 * rs2` |
| `0x14` | `MIN` | 1 | `rd, rs1, rs2` | `u32`, `i32`, `q16.16` (S2), `q8.24` (S2) | — | Smaller of `rs1` and `rs2`; unsigned for `u32`, otherwise signed |
| `0x15` | `MAX` | 1 | `rd, rs1, rs2` | `u32`, `i32`, `q16.16` (S2), `q8.24` (S2) | — | Larger of `rs1` and `rs2`; unsigned for `u32`, otherwise signed |
| `0x18` | `AND` | 0 | `rd, rs1, rs2` | `u32` | — | `rs1 & rs2` |
| `0x19` | `OR` | 0 | `rd, rs1, rs2` | `u32` | — | `rs1 \| rs2` |
| `0x1A` | `XOR` | 0 | `rd, rs1, rs2` | `u32` | — | `rs1 ^ rs2` |
| `0x1B` | `SHL` | 0 | `rd, rs1, rs2` | `u32`, `i32` | — | `rs1 << rs2[4:0]` |
| `0x1C` | `SHR` | 0 | `rd, rs1, rs2` | `u32`, `i32` | — | `rs1 >> rs2[4:0]`; logical for `u32`, arithmetic for `i32` |
| `0x20` | `MOVI` | 0 | `rd, imm32` | — | — | `rd = imm32` |
| `0x21` | `SEL` | 1 | `rd, rs1, rs2, ps3` | `u32`, `i32`, `q16.16` (S2), `q8.24` (S2), `f16` (S3), `f16x2` (S3) | — | `ps3 ? rs1 : rs2`, bitwise for every type |
| `0x28` | `CMP` | 1 | `pd, rs1, rs2` | `u32`, `i32`, `q16.16` (S2), `q8.24` (S2) | `00` `EQ`, `01` `NE`, `10` `LT`, `11` `LE` | Per-lane compare; unsigned for `u32`, otherwise signed |
| `0x29` | `PLOG` | 1 | `pd, ps1, ps2` | — | `00` `AND`, `01` `OR`, `10` `XOR` | Per-lane predicate logic |
| `0x2A` | `VOTE` | 1 | `sd, ps1` | — | `00` `BALLOT`, `01` `ANY`, `10` `ALL` | `BALLOT`: `EXEC & ps1`. `ANY`: `(EXEC & ps1) != 0`. `ALL`: `(EXEC & ~ps1) == 0` |
| `0x30` | `LD` | 0 | `rd, [rs1 + rs2 + imm16]` | `b32`, `u8`, `i8`, `u16`, `i16` | `00` `GLOB`, `01` `LDS` (S1), `10` `CONST` (S1) | Load, extended to 32 bits |
| `0x31` | `ST` | 0 | `[rs1 + rs2 + imm16], rs3` | `b32`, `u8`, `u16` | `00` `GLOB`, `01` `LDS` (S1) | Store the low bits of `rs3` |
| `0x32` | `ATOM_ADD` | 1 | `rd, [rs1 + rs2 + imm16], rs3` | `u32`, `i32` | `00` `GLOB`, `01` `LDS` | Atomic wrapping add of `rs3`; `rd` gets the old value |
<!-- /gen -->

### 5.2 Stage 2: Fixed-Point Graphics & Compute
Not yet in `spec/isa.yaml`; the opcodes are reserved.

| Opcode | Operands | Semantics |
| :--- | :--- | :--- |
| `FMA` | `rd, rs1, rs2, rs3, #S` | Signed fixed-point MAC with shift $S \in \{0, 8, 16, 24, 32\}$, round/sat in `space` |
| `MULHI` | `rd, rs1, rs2` | High 32 bits of $32 \times 32$ multiply (`u32` or `i32`) |
| `CVT` | `rd, rs1, imm16` | Convert between `u32`, `i32`, `q16.16`, `q8.24` (explicit shift/round/sat in `imm16`) |
| `PACK`, `UNPACK` | `rd, rs1, rs2` | Pack/unpack 8-bit/16-bit channels (e.g., RGBA8888, Z16) |

### 5.3 Stage 3: FP16, SFU & Helpers
Not yet in `spec/isa.yaml`; the opcodes are reserved.

| Opcode | Operands | Semantics |
| :--- | :--- | :--- |
| `FMA` / `ADD` / `SUB` (`f16`, `f16x2`) | `rd, rs1, rs2, [rs3]` | Scalar or packed half-precision float math (FTZ denormals) |
| `MIN` / `MAX` / `CMP` (`f16`) | `rd, rs1, rs2` | Scalar half-precision min, max and compare |
| `SFU` | `rd, rs1` | Shared lookup unit (`space`: `RCP`, `RSQ`, `SIN`, `COS`) |
| `SHFL` | `rd, rs1, rs2` | Intra-warp lane shuffle (for $2 \times 2$ quad derivatives & reductions) |
| `TEX` | `rd, rs1, rs2, imm16` | Optional Texture Mapping Unit (TMU) bilinear sample request |

---

## Changelog
- **0.2** (2026.12.22): Added requirement IDs and generated tables. Applied DEC-001 to DEC-009, DEC-011, DEC-013, DEC-015 to DEC-017, DEC-020, DEC-024 and DEC-025.
- **0.1** (2026.12.22): Seed draft.
