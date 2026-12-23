# 64-Bit SIMT ISA Specification

Rev: 0.7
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
- **`space` `[49:48]` (2 bits):** Sub-op: address space on memory instructions, comparison on `CMP`, condition on `BRA`, function on `PLOG`, `VOTE` and `SFU`, round/saturate on `FMA` and `CVT`.
- **`rd`, `rs1`, `rs2`, `rs3` `[47:16]` (4 $\times$ 8 bits):** Unified register IDs (`0`–`255`), or predicate operands.
- **`imm16` `[15:0]` (16 bits):** Signed address or branch offset, fixed-point shift `S`, `CVT` source format, or `f16` half selectors.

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
| `194` | `sr_warp_id` | uniform | Warp within the workgroup (DEC-032) |
| `195` | `sr_tid_x` | varying | Thread x within the workgroup |
| `196` | `sr_tid_y` | varying | Thread y within the workgroup |
| `197` | `sr_bid_x` | uniform | Workgroup x within the grid |
| `198` | `sr_bid_y` | uniform | Workgroup y within the grid |
| `199` | `sr_bdim_x` | uniform | Workgroup width in threads |
| `200` | `sr_bdim_y` | uniform | Workgroup height in threads |
| `201` | `sr_exec` | uniform | `EXEC` mask, zero-extended |
| `202` | `sr_clock` | uniform | Cycle counter (volatile, DEC-026) |
<!-- /gen -->

**ISA-012** **Inline constants.** Each ID is one fixed bit pattern, whatever the instruction's `type`. IDs not listed are reserved and fault. (DEC-005, DEC-047)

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
- **ISA-016** **`SEL`:** The selector is `ps3`, separate from the guard. It cannot write an `sGPR`. Only the selected source of each active lane is checked for poison. (DEC-013, DEC-034)

---

## 3. Data Types & Typing Rules

### 3.1 Formats
**ISA-020** Registers are **untyped** 32-bit words in hardware. The `type` field defines how the instruction interprets them. Assembly text writes `q16.16` as `q16_16` and `q8.24` as `q8_24`. Codes not listed are reserved: `110` for `f32` or `q24.8`, and `111` for `u8x4` or `unorm16x2`.

<!-- gen:types -->
| `type` | Mnemonic | Stage | Description |
| :--- | :--- | :--- | :--- |
| `000` | `u32` | 0 | Unsigned integer, pointer or raw bits (assembler alias `b32`) |
| `001` | `i32` | 0 | Signed two's-complement integer |
| `010` | `q16_16` | 2 | Signed fixed-point, 16 fractional bits |
| `011` | `q8_24` | 2 | Signed fixed-point, 24 fractional bits |
| `100` | `f16` | 3 | IEEE-754 half precision in one half of the register |
| `101` | `f16x2` | 3 | Two f16 values, in `[15:0]` and `[31:16]` |
<!-- /gen -->

**ISA-021** `ADD`, `SUB`, `CMP`, `MIN` and `MAX` treat `q16.16` and `q8.24` exactly as `i32`. There is no saturating `ADD`: `FMA.type.sat rd, a, c_one, b, 0` does the same job. `MUL` and `SHR` accept only `u32` and `i32`. `AND`, `OR`, `XOR`, `SHL` and `ATOM_ADD` accept only `u32`. `SEL` is a bitwise mux for every type. (DEC-008, DEC-031)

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

### 3.2 Fixed-Point `FMA`
**ISA-060** For signed fixed-point `FMA rd, rs1, rs2, rs3, #S`:
- Given fractional widths $f_1, f_2$ for `rs1, rs2` and $f_d$ for `rs3` / `rd`, the shift must be:
  $$S = f_1 + f_2 - f_d, \quad S \in \{0, 8, 16, 24, 32\}$$
- The program writes $S$ out, and the assembler checks it against the formats of `rs1` and `rs2`.
- `imm16[5:0]` holds the plain value of $S$. Any other value faults, and the upper bits must be 0.
- `type` is the format of `rd` and `rs3`: `i32`, `q16.16` or `q8.24`.
- `space[0]` enables rounding and `space[1]` enables saturation. (DEC-024)

**ISA-061** Hardware computes a **65-bit signed** accumulator, which is exact in every case:
$$\text{acc} = (\text{rs1} \times \text{rs2}) + (\text{sext}(\text{rs3}) \ll S) + \text{round\_bit}$$
- $\text{round\_bit} = 1 \ll (S - 1)$ if rounding is enabled and $S > 0$, otherwise 0. This rounds half up.
- The result is `acc[31 + S : S]`.
- If saturation is enabled and the bits `acc[64 : 31 + S]` are not all identical, the result is `0x7FFFFFFF` when `acc[64] == 0` and `0x80000000` when `acc[64] == 1`. (DEC-011, DEC-024)

### 3.3 Conversion: `CVT`
**ISA-062** `CVT.dst.src[.rnd][.sat] rd, rs1` converts between `u32`, `i32`, `q16.16` and `q8.24`, such as `CVT.i32.q16_16.rnd.sat v1, v0`. (DEC-046)
- `type` is the destination format and `imm16[2:0]` holds the `type` code of the source. The two must differ. The other bits of `imm16` must be 0.
- `space[0]` enables rounding and `space[1]` enables saturation, as on `FMA`.
- A `u32` source is zero-extended and every other source is sign-extended. The value is then shifted left by $f_{dst} - f_{src}$, or right when that is negative. Rounding adds half of the last kept bit before a right shift.
- With saturation, a `u32` result clamps to $[0, 2^{32} - 1]$ and any other result to $[-2^{31}, 2^{31} - 1]$. Without it, the result is the low 32 bits.
- Conversions to and from `f16` need Stage 3. There, `imm16[3]` will select the high half of an `f16` source and `imm16[4]` that of an `f16` destination. Until ISS-032 is decided, both must be 0. (DEC-055)

### 3.4 Packing: `PACK` and `UNPACK`
Both are Stage 2 instructions and need no multiplier. Both follow the scalar rule: an `sGPR` as `rd` is legal when the sources are uniform and `pred = 0` (ARCH-021). (DEC-050)

**ISA-063** `PACK` (`0x1D`) builds one word from the low bits of its sources.

| `space` | Assembly | Legal `type` | Result |
| :---: | :--- | :--- | :--- |
| `00` | `PACK.u32.rgb8 rd, rs1, rs2, rs3, A` | `u32` | `rs1[7:0]`, `rs2[7:0]`, `rs3[7:0]` and `A` in bytes 0 to 3 |
| `01` | `PACK.type.rgb8.sat rd, rs1, rs2, rs3, A` | `u32`, `i32` | The same, with each source first clamped to $[0, 255]$ |
| `10` | `PACK.u32.h16 rd, rs1, rs2` | `u32` | `rs1[15:0]` in bits 15:0 and `rs2[15:0]` in bits 31:16 |
| `11` | reserved, faults | | |

- `type` says how `.sat` reads the sources: a negative `i32` clamps to 0. Every other `type` code faults.
- `A` is a constant in `imm16[7:0]`, and `imm16[15:8]` must be 0. On `h16`, `rs3` and `imm16` must be 0.
- `ST.b32` writes an `rgb8` result as R, G, B, A in memory order.
- Static types: `rgb8` sources have the instruction's type and `h16` sources are not checked. The result is `u32`; read two packed `f16` values with a bitcast to `f16x2`.

A pixel with `q16.16` channels in 0.0 to 1.0 takes 4 instructions. With `s1 = 255`, one `FMA` scales a channel and converts it to an integer:

```text
FMA.i32.rnd v4, v0, s1, sr_zero, 16
FMA.i32.rnd v5, v1, s1, sr_zero, 16
FMA.i32.rnd v6, v2, s1, sr_zero, 16
PACK.i32.rgb8.sat v7, v4, v5, v6, 255
```

**ISA-064** `UNPACK.elem rd, rs1, L` (`0x1E`) extracts one element of `rs1`.
- `type` holds the memory element code (section 2): `u8`, `i8`, `u16` or `i16`. Codes `000` (`b32`) and `101` to `111` fault.
- `L` is `imm16[1:0]`, and lane 0 is the least significant element. For 8-bit elements `L` is 0 to 3 and selects `rs1[8*L + 7 : 8*L]`. For 16-bit elements it is 0 or 1 and selects `rs1[16*L + 15 : 16*L]`. Other values fault.
- `u8` and `u16` are zero-extended, and `i8` and `i16` are sign-extended.
- `space`, `rs2`, `rs3` and `imm16[15:2]` must be 0.
- Static types: the source is not checked. The result is `u32` for `u8` and `u16`, and `i32` for `i8` and `i16`, as for `LD`.

### 3.5 Scalar `f16` (Stage 3)
**ISA-070** On `type = f16`, `imm16[3:0]` selects the high half of each operand: bit 0 = `rd`, bit 1 = `rs1`, bit 2 = `rs2`, bit 3 = `rs3`. Bits for unused operands and `imm16[15:4]` must be 0. This applies to `ADD`, `SUB`, `FMA`, `MIN`, `MAX`, `CMP` and `SFU`. (DEC-025)

A scalar `f16` write leaves the other half of `rd` unchanged. `MIN` and `MAX` also accept `f16x2`, but `CMP` does not, because it would give two results per lane. (DEC-055, DEC-056)

---

## 4. Instruction Rules
- **ISA-030** **Addresses:** Memory instructions compute `rs1 + rs2 + sext(imm16)` in bytes. The sum wraps at 32 bits. Use `sr_zero` when there is no index. (DEC-002, DEC-016, DEC-041)
- **ISA-031** **`ST` is always vector**, even when every operand is uniform. To store once per warp, guard it with a single-lane predicate such as `lane_id == 0`. (DEC-004)
- **ISA-040** **Program counter:** PC, branch offsets and links count instruction words. A branch target is `pc + 1 + sext(imm16)`, and a `CALL` link is `pc + 1`. (DEC-015)
- **ISA-041** **Branch conditions:** `BRA` tests one uniform value, `rs1`. `BRA.always`, written `BRA`, has `rs1 = 0`. (DEC-003)
- **ISA-042** **Votes:** `VOTE` looks only at lanes in `EXEC`. When `EXEC == 0`, `ballot` and `any` return 0 and `all` returns 1. (DEC-020)
- **ISA-043** **Control instructions:** `NOP`, `EXIT`, `BRA`, `CALL`, `RET`, `BAR`, `SAVEXEC`, `SETEXEC` and `VOTE` run once per warp and must have `pred = 0`. (DEC-004)

**ISA-050** The assembler provides these aliases, which have no encoding of their own:

| Alias | Encoded as | Source |
| :--- | :--- | :--- |
| `BRA.none target` | `BRA.z sr_exec, target` | DEC-003 |
| `CMP.type.gt pd, a, b` | `CMP.type.lt pd, b, a` | DEC-001 |
| `CMP.type.ge pd, a, b` | `CMP.type.le pd, b, a` | DEC-001 |

---

## 5. Instruction Set

### 5.1 Encoded Instructions
**ISA-051** Opcode numbers other than `0x00` and `0x01` are provisional (ISS-001). A sub-op or type marked `(Sn)` needs that stage.

<!-- gen:instructions -->
| Code | Opcode | Stage | Operands | `type` | `space` | Semantics |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0x01` | `NOP` | 0 | — | — | — | No operation |
| `0x02` | `EXIT` | 0 | — | — | — | End the whole warp |
| `0x03` | `BRA` | 0 | `rs1, imm16` | — | `00` `always`, `01` `z`, `10` `nz` | If the condition on `rs1` holds, `pc = pc + 1 + imm16` |
| `0x04` | `CALL` | 1 | `sd, imm16` | — | — | `rd = pc + 1; pc = pc + 1 + imm16` |
| `0x05` | `RET` | 1 | `rs1` | — | — | `pc = rs1` |
| `0x06` | `BAR` | 1 | — | — | — | Workgroup barrier; orders `LDS` and `GLOB` accesses |
| `0x07` | `SAVEXEC` | 1 | `sd, ps1` | — | — | `rd = EXEC; EXEC = EXEC & ps1` |
| `0x08` | `SETEXEC` | 1 | `rs1` | — | — | `EXEC = rs1[7:0]`, even when `EXEC == 0` |
| `0x10` | `ADD` | 0 | `rd, rs1, rs2` | `u32`, `i32`, `q16_16` (S2), `q8_24` (S2) | — | `rs1 + rs2`, wrapping |
| `0x11` | `SUB` | 0 | `rd, rs1, rs2` | `u32`, `i32`, `q16_16` (S2), `q8_24` (S2) | — | `rs1 - rs2`, wrapping |
| `0x12` | `MUL` | 0 | `rd, rs1, rs2` | `u32`, `i32` | — | Low 32 bits of `rs1 * rs2` |
| `0x13` | `MULHI` | 2 | `rd, rs1, rs2` | `u32`, `i32` | — | High 32 bits of the 64-bit `rs1 * rs2`; unsigned for `u32`, signed for `i32` |
| `0x14` | `MIN` | 1 | `rd, rs1, rs2` | `u32`, `i32`, `q16_16` (S2), `q8_24` (S2) | — | Smaller of `rs1` and `rs2`; unsigned for `u32`, otherwise signed |
| `0x15` | `MAX` | 1 | `rd, rs1, rs2` | `u32`, `i32`, `q16_16` (S2), `q8_24` (S2) | — | Larger of `rs1` and `rs2`; unsigned for `u32`, otherwise signed |
| `0x16` | `FMA` | 2 | `rd, rs1, rs2, rs3, imm16` | `i32`, `q16_16`, `q8_24` | `00` `plain`, `01` `rnd`, `10` `sat`, `11` `rnd.sat` | `(rs1 * rs2 + (rs3 << S) + round) >> S` with `S = imm16`; see ISA-061 |
| `0x17` | `CVT` | 2 | `rd, rs1` | `u32`, `i32`, `q16_16`, `q8_24`, `f16` (S3) | `00` `plain`, `01` `rnd`, `10` `sat`, `11` `rnd.sat` | Convert `rs1` from the format in `imm16[2:0]` to `type`; see ISA-062 |
| `0x18` | `AND` | 0 | `rd, rs1, rs2` | `u32` | — | `rs1 & rs2` |
| `0x19` | `OR` | 0 | `rd, rs1, rs2` | `u32` | — | `rs1 \| rs2` |
| `0x1A` | `XOR` | 0 | `rd, rs1, rs2` | `u32` | — | `rs1 ^ rs2` |
| `0x1B` | `SHL` | 0 | `rd, rs1, rs2` | `u32` | — | `rs1 << rs2[4:0]` |
| `0x1C` | `SHR` | 0 | `rd, rs1, rs2` | `u32`, `i32` | — | `rs1 >> rs2[4:0]`; logical for `u32`, arithmetic for `i32` |
| `0x1D` | `PACK` | 2 | `rd, rs1, rs2, rs3, imm16` | `u32`, `i32` | `00` `rgb8` (`u32` only), `01` `rgb8.sat`, `10` `h16` (`u32` only) | `rgb8`: bytes `{imm16[7:0], rs3, rs2, rs1}`, high to low. `h16`: `{rs2[15:0], rs1[15:0]}`; see ISA-063 |
| `0x1E` | `UNPACK` | 2 | `rd, rs1, imm16` | `u8`, `i8`, `u16`, `i16` | — | Element `L = imm16` of `rs1`, extended to 32 bits; see ISA-064 |
| `0x20` | `MOVI` | 0 | `rd, imm32` | — | — | `rd = imm32` |
| `0x21` | `SEL` | 1 | `rd, rs1, rs2, ps3` | `u32`, `i32`, `q16_16` (S2), `q8_24` (S2), `f16` (S3), `f16x2` (S3) | — | `ps3 ? rs1 : rs2`, bitwise for every type |
| `0x28` | `CMP` | 1 | `pd, rs1, rs2` | `u32`, `i32`, `q16_16` (S2), `q8_24` (S2) | `00` `eq`, `01` `ne`, `10` `lt`, `11` `le` | Per-lane compare; unsigned for `u32`, otherwise signed |
| `0x29` | `PLOG` | 1 | `pd, ps1, ps2` | — | `00` `and`, `01` `or`, `10` `xor` | Per-lane predicate logic |
| `0x2A` | `VOTE` | 1 | `sd, ps1` | — | `00` `ballot`, `01` `any`, `10` `all` | `ballot`: `EXEC & ps1`. `any`: `(EXEC & ps1) != 0`. `all`: `(EXEC & ~ps1) == 0` |
| `0x30` | `LD` | 0 | `rd, [rs1 + rs2 + imm16]` | `b32`, `u8`, `i8`, `u16`, `i16` | `00` `glob`, `01` `lds` (S1), `10` `const` (S1) | Load, extended to 32 bits |
| `0x31` | `ST` | 0 | `[rs1 + rs2 + imm16], rs3` | `b32`, `u8`, `u16` | `00` `glob`, `01` `lds` (S1) | Store the low bits of `rs3` |
| `0x32` | `ATOM_ADD` | 1 | `rd, [rs1 + rs2 + imm16], rs3` | `u32` | `00` `glob`, `01` `lds` | Atomic wrapping add of `rs3`; `rd` gets the old value |
<!-- /gen -->

### 5.2 Stage 3: FP16, SFU & Helpers
Not yet in `spec/isa.yaml`; the opcodes are reserved. The draft is in `docs/proposals/ISS-032-stage-3.md`.

| Opcode | Operands | Semantics |
| :--- | :--- | :--- |
| `FMA` / `ADD` / `SUB` (`f16`, `f16x2`) | `rd, rs1, rs2, [rs3]` | Scalar or packed half-precision float math (FTZ denormals) |
| `MIN` / `MAX` (`f16`, `f16x2`) | `rd, rs1, rs2` | Scalar or packed half-precision min and max |
| `CMP` (`f16`) | `pd, rs1, rs2` | Scalar half-precision compare |
| `SFU` | `rd, rs1` | Shared lookup unit (`space`: `RCP`, `RSQ`, `SIN`, `COS`) |
| `SHFL` | `rd, rs1, rs2` | Intra-warp lane shuffle (for $2 \times 2$ quad derivatives & reductions) |
| `TEX` | `rd, rs1, rs2, imm16` | Optional Texture Mapping Unit (TMU) bilinear sample request |

---

## 6. Assembly Language

### 6.1 Text
**ISA-080** Canonical form, which the disassembler prints and the assembler reads back to the same word (DEC-030):

```text
[@[~]pN] OP[.type][.source][.space][.mod...] operands

@~p1 ADD.i32 v2, v0, v1
LD.b32.glob v2, [s0 + v0 + 16]
ST.b32.glob [s0 + v0 + 0], v3
CMP.i32.lt p1, v0, v1
PLOG.and p3, p1, ~p2
SEL.u32 v2, v0, v1, ~p1
BRA.nz s4, -7
FMA.q16_16.rnd.sat v3, v0, v1, v2, 24
CVT.i32.q16_16.rnd.sat v1, v0
```

- Opcodes are upper case. Types, sub-ops and modifiers are lower case.
- Addresses always show all three terms. `MOVI` immediates are 8-digit hex and all others are decimal.
- An instruction without a guard has no `@p0`. `BRA.always` is written `BRA`.

**ISA-081** The assembler also accepts these, which the disassembler never prints: labels (`.loop:`) as `BRA` and `CALL` targets, the aliases of ISA-050, `@p0`, `//` comments, and the type marks of ISA-083 and ISA-084. (DEC-030, DEC-039)

### 6.2 Static Types
The assembler tracks the type of every register value. Types are not encoded, so a program that fails these checks still has a well-defined encoding. (DEC-029)

- **ISA-082** **Known results:** A typed instruction yields its own type. `LD.u8` and `LD.u16` yield `u32`. `LD.i8` and `LD.i16` yield `i32`. `CALL`, `SAVEXEC` and `VOTE` yield `u32`. (DEC-039)
- **ISA-083** **Untyped results:** `MOVI` and `LD.b32` yield an untyped value. The first typed use pins its type, and a later use as another type is an error. An annotation after the mnemonic sets the type at once: `MOVI:q16_16 v0, 0x00018000` or `LD.b32.glob:f16x2 v1, [s0 + v0 + 0]`. A typed register declared in the Python DSL does the same. Annotations and bitcasts also accept the spellings `q16.16` and `q8.24`.
- **ISA-084** **Bitcast:** `v0:u32` on a source operand reads the bits as that type, for that use only. It emits no instruction. (DEC-039)
- **ISA-085** **Merging:** A use is checked against every write that can reach it through branches. A guarded write, or a write while `EXEC` is narrowed, leaves the old value in the other lanes, so both types must fit the later use. `EXEC` counts as fully restored only by `SETEXEC` from a register that `SAVEXEC` filled at full `EXEC`. `RET` may return to any `CALL`. (DEC-040)
- **ISA-086** **`FMA` factors:** `rs1` and `rs2` of a fixed-point `FMA` must have a known format, because `S` depends on it. An unannotated `MOVI` or `LD.b32` result there is an error, even if another use has pinned its type. Integer registers and constants count as `i32`, with no fractional bits. `sr_zero` fits any shift. A `u32` value is rejected, because `FMA` is signed. (DEC-029, DEC-057)
- **ISA-087** **Integer operands:** Addresses, shift amounts and sub-word store data accept `u32` or `i32`. Special registers and the small integer constants count as either, and `sr_zero` fits any type. `ST.b32` data and `BRA` conditions are not checked. (DEC-039)

---

## Changelog
- **0.7** (2026.12.22): Applied DEC-055 to DEC-057.
- **0.6** (2026.12.22): Applied DEC-050. Added ISA-063 and ISA-064. Encoded `PACK` and `UNPACK`, which completes Stage 2.
- **0.5** (2026.12.22): Applied DEC-046 and DEC-047. Added ISA-062. Encoded `FMA`, `MULHI` and `CVT`. The assembler checks `S` instead of computing it. Detailed ISA-086.
- **0.4** (2026.12.22): Added ISA-087. Applied DEC-034 and DEC-039 to DEC-041.
- **0.3** (2026.12.22): Added section 6 and memory element sizes in `spec/isa.yaml`. Applied DEC-029 to DEC-032.
- **0.2** (2026.12.22): Added requirement IDs and generated tables. Applied DEC-001 to DEC-009, DEC-011, DEC-013, DEC-015 to DEC-017, DEC-020, DEC-024 and DEC-025.
- **0.1** (2026.12.22): Seed draft.
