# 64-Bit SIMT ISA Specification

Rev: 2.5
Last changed: 2026.12.27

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
- **`space` `[49:48]` (2 bits):** Sub-op: address space on memory instructions, comparison on `CMP`, condition on `BRA`, function on `PLOG`, `VOTE` and `SFU`, lane pattern on `SHFL`, rounding on `FMA` and `FTOI`, form on `PACK`.
- **`rd`, `rs1`, `rs2`, `rs3` `[47:16]` (4 $\times$ 8 bits):** Unified register IDs (`0`–`255`), or predicate operands.
- **`imm16` `[15:0]` (16 bits):** Signed address or branch offset, the shift `S` of `FMA`, the fraction bits `F` of `ITOF` and `FTOI`, the constant of `PACK` and `UNPACK`, or a number in the place of `rs2` (ISA-090).

**ISA-002** **32-bit immediate (`MOVI`):** Concatenates `rs2:rs3:imm16` (`[31:0]`) into a single 32-bit literal.

**ISA-003** **Reserved bits:** Every bit outside an instruction's used fields must be 0. Any other value faults at decode, as do reserved codes in a used field. (DEC-006)

**ISA-004** **Fixed opcodes:** Opcode `0x00` is illegal, so running into zeroed memory faults at once. Opcode `0x01` is `NOP`. (DEC-006)

**ISA-005** **Withdrawn** by DEC-098. It divided the instructions into stages 0 to 3.

---

## 2. Operands

### 2.1 Unified 8-Bit Register Space
**ISA-010** Register fields address one 8-bit space:

| ID Range | Mnemonic | Bank | Access | Description |
| :---: | :--- | :--- | :---: | :--- |
| `0`–`127` | `v0`–`v127` | Vector GPR | R/W | Windowed per-thread 32-bit registers (`warp_base + id`) |
| `128`–`191` | `s0`–`s63` | Scalar GPR | R/W | Warp-uniform 32-bit registers |
| `192`–`207` | `sr_*` | Special | R-Only | Hardware state. `sr_zero` also accepts and discards writes |
| `208`–`223` | `c_*` | Inline Const | R-Only | Fixed 32-bit patterns |
| `224` | `c_imm` | Immediate | R-Only | The number in `imm16`, only as `rs2` (ISA-090) |
| `225`–`255` | | Reserved | | |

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

**ISA-012** **Inline constants.** Each ID is one fixed bit pattern, whatever the instruction's `type`. IDs not listed are reserved and fault. The integers are those that programs need most often, and `f16` numbers have 0 in the upper half. (DEC-005, DEC-099)

<!-- gen:constants -->
| ID | Name | Bits |
| :--- | :--- | :--- |
| `208` | `c_one` | `0x00000001` |
| `209` | `c_neg_one` | `0xFFFFFFFF` |
| `210` | `c_two` | `0x00000002` |
| `211` | `c_three` | `0x00000003` |
| `212` | `c_four` | `0x00000004` |
| `213` | `c_eight` | `0x00000008` |
| `214` | `c_sixteen` | `0x00000010` |
| `215` | `c_32` | `0x00000020` |
| `216` | `c_64` | `0x00000040` |
| `217` | `c_128` | `0x00000080` |
| `218` | `c_255` | `0x000000FF` |
| `219` | `c_256` | `0x00000100` |
| `220` | `c_f16_half` | `0x00003800` |
| `221` | `c_f16_one` | `0x00003C00` |
| `222` | `c_f16_two` | `0x00004000` |
| `223` | `c_f16_neg_one` | `0x0000BC00` |
<!-- /gen -->

**ISA-090** **A number in the place of `rs2`.** If `rs2` is `c_imm` (ID `224`), the operand is the number in `imm16`, the same in every lane. (DEC-119)

- **Where:** in instructions that read `rs2` and have no other use for `imm16`: `ADD`, `SUB`, `MUL`, `MIN`, `MAX`, `AND`, `OR`, `XOR`, `SHL`, `SHR`, `SEL`, `SHFL`, `CMP`, `FMA.f16` and `PACK.h16`. Anywhere else, `c_imm` faults, also as `rs1` or `rs3`.
- **Value:** with the types `u32` and `i32`, the 16 bits are extended with their sign, so the numbers are -32,768 to 32,767, and for `u32` the same bits. With `f16`, they are any `f16`, and the upper half is 0.
- **`rs2` of `MOVI`** is a part of its literal (ISA-002), so there the ID has no meaning.

### 2.2 Predicates
- **ISA-013** **Predicate operands:** `pd` is in `rd[2:0]` and must be `p1`–`p7`. Sources `ps1`, `ps2` and `ps3` are in `rs1[3:0]`, `rs2[3:0]` and `rs3[3:0]`, where bit 3 inverts the predicate. The upper bits must be 0. (DEC-001)
- **ISA-014** **Constant sources:** `p0` (true) and `~p0` (false) are legal as predicate *sources*, so `PLOG` covers `NOT` and `MOV`. (DEC-001)
- **ISA-015** **Guard:** `pred = 1000` (`~p0`, never execute) is illegal and faults. (DEC-009)
- **ISA-016** **`SEL`:** The selector is `ps3`, separate from the guard. It cannot write an `sGPR`. Only the selected source of each active lane is checked for poison. (DEC-013, DEC-034)

---

## 3. Data Types & Typing Rules

### 3.1 Formats
**ISA-020** Registers are **untyped** 32-bit words in hardware. The `type` field defines how the instruction interprets them. All other codes are reserved. A fixed-point number is an `i32`, and only the program knows where its point is. (DEC-095)

<!-- gen:types -->
| `type` | Mnemonic | Description |
| :--- | :--- | :--- |
| `000` | `u32` | Unsigned integer, pointer or raw bits (assembler alias `b32`) |
| `001` | `i32` | Signed two's-complement integer, also for fixed-point numbers |
| `010` | `f16` | IEEE-754 half precision in `[15:0]`. Results have 0 in `[31:16]`, and operands ignore it |
<!-- /gen -->

**ISA-021** Integer results wrap, and there is no saturating `ADD`. `MUL` and `SHR` accept only `u32` and `i32`. `AND`, `OR`, `XOR`, `SHL` and `ATOM_ADD` accept only `u32`. `SEL` is a mux for every type. (DEC-031, DEC-095)

**ISA-022** On `LD` and `ST`, `type` selects a memory element format instead. `ST` accepts only `b32`, `u8`, `u16` and `f16`. `f16` moves the same bits as `u16`, and tells the static checker what they are. (DEC-002, DEC-097)

<!-- gen:mem_types -->
| `type` | Mnemonic | Description |
| :--- | :--- | :--- |
| `000` | `b32` | 32-bit word |
| `001` | `u8` | 8 bits, zero-extended on load |
| `010` | `i8` | 8 bits, sign-extended on load |
| `011` | `u16` | 16 bits, zero-extended on load |
| `100` | `i16` | 16 bits, sign-extended on load |
| `101` | `f16` | The same bits as `u16`, for an `f16` |
| `110` | `unorm8` | 8 bits that stand for 0.0 to 1.0, only for `UNPACK` |
<!-- /gen -->

**ISA-023** Shifts use only the low 5 bits of `rs2`. (DEC-017)

### 3.2 Integer `FMA`
**ISA-060** `FMA.type[.rnd] rd, rs1, rs2, rs3, S` multiplies, shifts and adds. `type` is `u32` or `i32`. `S` is any shift from 0 to 32 in `imm16`, and other values fault. (DEC-095)

**ISA-061** The product is exact, with 64 bits, and the sum wraps:
$$\text{rd} = \left(\left\lfloor \frac{\text{rs1} \times \text{rs2} + \text{round}}{2^S} \right\rfloor + \text{rs3}\right) \bmod 2^{32}$$
- `type` says whether `rs1` and `rs2` are signed. `rs3` is a word that is added after the shift.
- $\text{round} = 2^{S-1}$ with `.rnd` and $S > 0$, otherwise 0. This rounds half up.
- It does not saturate. Use `MIN` and `MAX` where a result may be too large. (DEC-095)

Some things that `FMA` does:

| Purpose | Instruction |
| :--- | :--- |
| Product of two numbers with 16 fraction bits | `FMA.i32.rnd rd, a, b, sr_zero, 16` |
| 24 fraction bits times 16, as a number with 16 | `FMA.i32.rnd rd, a, b, sr_zero, 24` |
| High word of a product | `FMA.u32 rd, a, b, sr_zero, 32` |
| Address of an element in a row | `FMA.u32 rd, row, width, column` |
| Round a number with 16 fraction bits to an integer | `FMA.i32.rnd rd, a, c_one, sr_zero, 16` |

### 3.3 Conversion
**ISA-062** **Withdrawn** by DEC-095. It defined `CVT`. A shift or an `FMA` changes the number of fraction bits, and ISA-073 converts to and from `f16`.

### 3.4 Packing: `PACK` and `UNPACK`
Both follow the scalar rule: an `sGPR` as `rd` is legal when the sources are uniform and `pred = 0` (ARCH-021). (DEC-050, DEC-097)

**ISA-063** `PACK` (`0x1D`) builds one word from its sources. `c(x)` makes a byte from a channel: `u32` and `i32` are clamped to $[0, 255]$. An `f16` is clamped to $[0, 1]$, multiplied by 255 and rounded to the nearest byte, half up. All of that is exact, so it rounds once. NaN gives 0.

| `space` | Assembly | Legal `type` | Result |
| :---: | :--- | :--- | :--- |
| `00` | `PACK.type.rgb8 rd, rs1, rs2, rs3, A` | `u32`, `i32`, `f16` | `c(rs1)`, `c(rs2)`, `c(rs3)` and `A` in bytes 0 to 3 |
| `01` | `PACK.type.put8 rd, rs1, rs2, L` | `u32`, `i32`, `f16` | `rs1`, with `c(rs2)` in byte `L` |
| `10` | `PACK.type.h16 rd, rs1, rs2` | `u32`, `f16` | `rs1[15:0]` in bits 15:0 and `rs2[15:0]` in bits 31:16 |
| `11` | reserved, faults | | |

- `A` is a constant from 0 to 255 in `imm16`, and `L` is a byte from 0 to 3. On `h16`, `imm16` must be 0. `rs3` must be 0 on `put8` and `h16`.
- `ST.b32` writes an `rgb8` result as R, G, B, A in memory order.
- Static types: the channels, and the sources of `h16`, have the instruction's type. `rs1` of `put8` and every result are `u32`.

A pixel with `f16` channels takes one instruction, or two if its alpha is computed too:

```text
PACK.f16.rgb8 v4, v0, v1, v2, 255
PACK.f16.put8 v4, v4, v3, 3
```

**ISA-064** `UNPACK.elem rd, rs1, L` (`0x1E`) extracts one element of `rs1`.
- `type` holds the memory element code (ISA-022): `u8`, `i8`, `u16`, `i16`, `f16` or `unorm8`. Codes `000` (`b32`) and `111` fault.
- `L` is `imm16[1:0]`, and element 0 is the least significant one. For 8-bit elements `L` is 0 to 3 and selects `rs1[8*L + 7 : 8*L]`. For 16-bit elements it is 0 or 1 and selects `rs1[16*L + 15 : 16*L]`. Other values fault.
- `u8` and `u16` are zero-extended, and `i8` and `i16` are sign-extended. `f16` is copied. `unorm8` gives the `f16` nearest to the byte divided by 255, and `PACK.f16` turns it back into the same byte.
- `space`, `rs2`, `rs3` and `imm16[15:2]` must be 0.
- Static types: the source is not checked. The result is `u32` for `u8` and `u16`, `i32` for `i8` and `i16`, and `f16` for `f16` and `unorm8`.

### 3.5 `f16` Arithmetic
**ISA-070** A register holds one `f16`, in bits 15:0. Every instruction with an `f16` result writes 0 to bits 31:16, also `SEL` and `SHFL`. No `f16` operand reads those bits. (DEC-096)

**ISA-071** These number rules apply to every instruction that computes on `f16`. (DEC-058)
- **Rounding:** to nearest, ties to even. There is no other mode.
- **Denormals:** a denormal input counts as a zero of the same sign. A result is rounded to 11 significant bits first. If it is then smaller than $2^{-14}$, it becomes a zero of the same sign.
- **Overflow:** a result that rounds beyond 65504 becomes infinity.
- **NaN:** any NaN result is `0x7E00`. $\infty - \infty$ and $0 \times \infty$ give NaN. There are no exceptions or flags.
- **Zero sign:** an exact sum of 0 is `+0`, unless both terms are `-0`.

**ISA-072** The arithmetic instructions are the following. All but `CMP` follow the scalar rule (ARCH-021). (DEC-056, DEC-058)

| Instruction | `type` | Result |
| :--- | :--- | :--- |
| `ADD`, `SUB` | `f16` | `rs1 + rs2`, `rs1 - rs2` |
| `FMA` | `f16` | `rs1 * rs2 + rs3`, rounded once |
| `MIN`, `MAX` | `f16` | If one input is NaN, the other one. `-0` is below `+0` |
| `CMP` | `f16` | `-0` equals `+0`. If an input is NaN, `ne` is true and `eq`, `lt` and `le` are false |

- `FMA.f16` has no shift operand, so `imm16` and `space` must be 0, and `.rnd` faults.
- To multiply, write `FMA.f16 rd, a, b, sr_zero`. A product of `-0` then gives `+0`.
- `~p` after `CMP.f16.lt` is not the same as `ge`, because both are false for NaN.

**ISA-073** `ITOF` and `FTOI` convert between `f16` and an integer with `F` fraction bits, where `imm16` holds `F` from 0 to 31 and other values fault. `type` is the type of the integer, `u32` or `i32`. (DEC-095)
- **`ITOF.type rd, rs1, F`** gives the `f16` nearest to $\text{rs1} / 2^F$, rounded as in ISA-071.
- **`FTOI.type[.rnd] rd, rs1, F`** gives $\text{rs1} \times 2^F$, rounded down, or half up with `.rnd`. A result outside the type becomes its nearest limit, also for infinity. NaN gives 0.

### 3.6 Lookup Functions: `SFU`
**ISA-074** `SFU.f16.fn rd, rs1` (`0x38`) evaluates one function by table lookup. (DEC-059)

| `space` | `fn` | Result | Accuracy |
| :---: | :--- | :--- | :--- |
| `00` | `rcp` | $1 / x$ | Correctly rounded for all inputs |
| `01` | `rsq` | $1 / \sqrt{x}$ | Correctly rounded for all inputs |
| `10` | `sin` | $\sin(2 \pi x)$ | Absolute error below 0.0009 |
| `11` | `cos` | $\cos(2 \pi x)$ | As `sin` |

- `type` must be `f16`. `imm16`, `rs2` and `rs3` must be 0.
- It follows the scalar rule and the number rules of ISA-071.
- Angles are in turns: 1.0 is a full circle. For radians, multiply by $1 / 2\pi$ first.
- `rcp` of a magnitude above 16384 is 0, because the true result is below $2^{-14}$.

| Input | `rcp` | `rsq` | `sin` | `cos` |
| :--- | :--- | :--- | :--- | :--- |
| `+0`, `-0` | $+\infty$, $-\infty$ | $+\infty$, $-\infty$ | `+0` | 1 |
| $+\infty$ | `+0` | `+0` | NaN | NaN |
| $-\infty$ | `-0` | NaN | NaN | NaN |
| Other negative | $1 / x$ | NaN | $-\sin(2 \pi \lvert x \rvert)$ | $\cos(2 \pi \lvert x \rvert)$ |
| NaN | NaN | NaN | NaN | NaN |

`sin` and `cos` are defined by a table `T`, where `T[i]` is the `f16` nearest to $\sin(\frac{\pi}{2} \cdot \frac{i}{1024})$ and `T[1024] = 1`:
- `phase = floor(|x| * 4096 + 0.5) mod 4096`. `cos` adds 1024, again modulo 4096. Then `quadrant = phase[11:10]` and `i = phase[9:0]`.
- The magnitude is `T[i]` in quadrants 0 and 2, and `T[1024 - i]` in quadrants 1 and 3. It is negative in quadrants 2 and 3. `sin` negates it again if `x < 0`. A zero result is `+0`.
- A magnitude below 1/8192 of a turn gives `sin = 0`, so `sin` is not accurate in relative terms near 0.

`sim/f16.py` generates all tables with exact arithmetic. The RTL must be loaded with the same contents.

### 3.7 Lane Shuffle: `SHFL`
**ISA-075** `SHFL.type.mode rd, rs1, rs2` (`0x22`) gives each lane the `rs1` value of another lane of its warp. (DEC-060)

| `space` | `mode` | Source lane |
| :---: | :--- | :--- |
| `00` | `idx` | `rs2[2:0]` |
| `01` | `xor` | `lane ^ rs2[2:0]` |
| `10`, `11` | reserved, fault | |

- `rs2` is read in the destination lane, and its bits 31:3 are ignored. A uniform `rs2` with `idx` broadcasts one lane.
- `type` is any register type. All 32 bits are copied, or 16 for `f16` (ISA-070), as on `SEL`. `rs2` is `u32` or `i32`. `rs3` and `imm16` must be 0.
- It is always vector: an `sGPR` as `rd` is illegal.
- `EXEC` and the guard decide which lanes are **written**. The source lane is read even if it is inactive, so it may hold an old value. The static checker therefore checks `rs1` against the writes that reach any lane, active or not.
- All sources are read before `rd` is written, so `rd` may equal `rs1`.

`xor` with the inline constants gives the neighbors in a $2 \times 2$ quad (`c_one`, `c_two`) and sums over a warp in three steps:

```text
SHFL.i32.xor v1, v0, c_one
ADD.i32 v0, v0, v1
SHFL.i32.xor v1, v0, c_two
ADD.i32 v0, v0, v1
SHFL.i32.xor v1, v0, c_four
ADD.i32 v0, v0, v1
```

---

## 4. Instruction Rules
- **ISA-030** **Addresses:** Memory instructions compute `rs1 + rs2 + sext(imm16)` in bytes. The sum wraps at 32 bits. Use `sr_zero` when there is no index. (DEC-002, DEC-016, DEC-041)
- **ISA-031** **`ST` is always vector**, even when every operand is uniform. To store once per warp, guard it with a single-lane predicate such as `lane_id == 0`. (DEC-004)
- **ISA-040** **Program counter:** PC, branch offsets and links count instruction words. A branch target is `pc + 1 + sext(imm16)`, and a `CALL` link is `pc + 1`. (DEC-015)
- **ISA-041** **Branch conditions:** `BRA` tests one uniform value, `rs1`. `BRA.always`, written `BRA`, has `rs1 = 0`. (DEC-003)
- **ISA-042** **Votes:** `VOTE` looks only at lanes in `EXEC`. When `EXEC == 0`, `ballot` and `any` return 0 and `all` returns 1. (DEC-020)
- **ISA-043** **Control instructions:** `NOP`, `EXIT`, `BRA`, `CALL`, `RET`, `BAR`, `SAVEXEC`, `SETEXEC`, `VOTE` and `LAUNCH` run once per warp and must have `pred = 0`. (DEC-004)
- **ISA-044** **`EXEC` branches:** `SAVEXEC` and `SETEXEC` first write `EXEC`. If the new value is 0, they then branch to `pc + 1 + sext(imm16)`, as `BRA` does. The target is optional: without one, `imm16` is 0 and the next instruction follows in any case. `SETEXEC` has the sub-ops `set` (`space = 00`, written `SETEXEC`) and `xor` (`01`), and codes `10` and `11` are illegal. `SAVEXEC` has no sub-ops, so its `space` must be `00`. (DEC-068)

**ISA-050** The assembler provides these aliases, which have no encoding of their own:

| Alias | Encoded as | Source |
| :--- | :--- | :--- |
| `BRA.none target` | `BRA.z sr_exec, target` | DEC-003 |
| `CMP.type.gt pd, a, b` | `CMP.type.lt pd, b, a` | DEC-001 |
| `CMP.type.ge pd, a, b` | `CMP.type.le pd, b, a` | DEC-001 |

---

## 5. Instruction Set

### 5.1 Encoded Instructions
**ISA-051** Version 2 keeps the opcode numbers of version 1. `0x13` was `MULHI`, `0x17` and `0x1F` changed their meaning, and programs of version 1 must be assembled again. (DEC-094)

<!-- gen:instructions -->
| Code | Opcode | Operands | `type` | `space` | Semantics |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0x01` | `NOP` | — | — | — | No operation |
| `0x02` | `EXIT` | — | — | — | End the whole warp |
| `0x03` | `BRA` | `rs1, imm16` | — | `00` `always`, `01` `z`, `10` `nz` | If the condition on `rs1` holds, `pc = pc + 1 + imm16` |
| `0x04` | `CALL` | `sd, imm16` | — | — | `rd = pc + 1; pc = pc + 1 + imm16` |
| `0x05` | `RET` | `rs1` | — | — | `pc = rs1` |
| `0x06` | `BAR` | — | — | — | Workgroup barrier; orders `LDS` and `GLOB` accesses |
| `0x07` | `SAVEXEC` | `sd, ps1[, imm16]` | — | — | `rd = EXEC; EXEC = EXEC & ps1`; then branch if `EXEC == 0` (ISA-044) |
| `0x08` | `SETEXEC` | `rs1[, imm16]` | — | `00` `set`, `01` `xor` | `EXEC = rs1[7:0]` or `EXEC = rs1[7:0] ^ EXEC`, even when `EXEC == 0`; then branch if the new `EXEC == 0` (ISA-044) |
| `0x10` | `ADD` | `rd, rs1, rs2` | `u32`, `i32`, `f16` | — | `rs1 + rs2`, wrapping; floating-point for `f16`, see ISA-072 |
| `0x11` | `SUB` | `rd, rs1, rs2` | `u32`, `i32`, `f16` | — | `rs1 - rs2`, wrapping; floating-point for `f16`, see ISA-072 |
| `0x12` | `MUL` | `rd, rs1, rs2` | `u32`, `i32` | — | Low 32 bits of `rs1 * rs2` |
| `0x14` | `MIN` | `rd, rs1, rs2` | `u32`, `i32`, `f16` | — | Smaller of `rs1` and `rs2`; unsigned for `u32`, otherwise signed; ISA-072 for `f16` |
| `0x15` | `MAX` | `rd, rs1, rs2` | `u32`, `i32`, `f16` | — | Larger of `rs1` and `rs2`; unsigned for `u32`, otherwise signed; ISA-072 for `f16` |
| `0x16` | `FMA` | `rd, rs1, rs2, rs3[, imm16]` | `u32`, `i32`, `f16` | `00` `plain`, `01` `rnd` (`u32`, `i32` only) | `((rs1 * rs2 + round) >> S) + rs3` with `S = imm16`, see ISA-061; `rs1 * rs2 + rs3` for `f16`, see ISA-072 |
| `0x17` | `ITOF` | `rd, rs1[, imm16]` | `u32`, `i32` | — | The `f16` nearest to `rs1 / 2^F` with `F = imm16`; see ISA-073 |
| `0x1F` | `FTOI` | `rd, rs1[, imm16]` | `u32`, `i32` | `00` `plain`, `01` `rnd` | The `f16` `rs1 * 2^F` with `F = imm16` as an integer, rounded down or half up, and clamped; see ISA-073 |
| `0x18` | `AND` | `rd, rs1, rs2` | `u32` | — | `rs1 & rs2` |
| `0x19` | `OR` | `rd, rs1, rs2` | `u32` | — | `rs1 \| rs2` |
| `0x1A` | `XOR` | `rd, rs1, rs2` | `u32` | — | `rs1 ^ rs2` |
| `0x1B` | `SHL` | `rd, rs1, rs2` | `u32` | — | `rs1 << rs2[4:0]` |
| `0x1C` | `SHR` | `rd, rs1, rs2` | `u32`, `i32` | — | `rs1 >> rs2[4:0]`; logical for `u32`, arithmetic for `i32` |
| `0x1D` | `PACK` | `rd, rs1, rs2, rs3, imm16` | `u32`, `i32`, `f16` | `00` `rgb8`, `01` `put8`, `10` `h16` (`u32`, `f16` only) | `rgb8`: bytes `{imm16[7:0], c(rs3), c(rs2), c(rs1)}`, high to low. `put8`: `rs1` with `c(rs2)` in byte `imm16`. `h16`: `{rs2[15:0], rs1[15:0]}`; see ISA-063 |
| `0x1E` | `UNPACK` | `rd, rs1, imm16` | `u8`, `i8`, `u16`, `i16`, `f16`, `unorm8` | — | Element `L = imm16` of `rs1` as a value of its type; see ISA-064 |
| `0x20` | `MOVI` | `rd, imm32` | — | — | `rd = imm32` |
| `0x21` | `SEL` | `rd, rs1, rs2, ps3` | `u32`, `i32`, `f16` | — | `ps3 ? rs1 : rs2`, bitwise for every type |
| `0x22` | `SHFL` | `rd, rs1, rs2` | `u32`, `i32`, `f16` | `00` `idx`, `01` `xor` | `rs1` of lane `rs2[2:0]` (`idx`) or `lane ^ rs2[2:0]` (`xor`), all 32 bits; see ISA-075 |
| `0x28` | `CMP` | `pd, rs1, rs2` | `u32`, `i32`, `f16` | `00` `eq`, `01` `ne`, `10` `lt`, `11` `le` | Per-lane compare; unsigned for `u32`, otherwise signed; ISA-072 for `f16` |
| `0x29` | `PLOG` | `pd, ps1, ps2` | — | `00` `and`, `01` `or`, `10` `xor` | Per-lane predicate logic |
| `0x2A` | `VOTE` | `sd, ps1` | — | `00` `ballot`, `01` `any`, `10` `all` | `ballot`: `EXEC & ps1`. `any`: `(EXEC & ps1) != 0`. `all`: `(EXEC & ~ps1) == 0` |
| `0x30` | `LD` | `rd, [rs1 + rs2 + imm16]` | `b32`, `u8`, `i8`, `u16`, `i16`, `f16` | `00` `glob`, `01` `lds`, `10` `const` | Load, extended to 32 bits |
| `0x31` | `ST` | `[rs1 + rs2 + imm16], rs3` | `b32`, `u8`, `u16`, `f16` | `00` `glob`, `01` `lds` | Store the low bits of `rs3` |
| `0x32` | `ATOM_ADD` | `rd, [rs1 + rs2 + imm16], rs3` | `u32` | `00` `glob`, `01` `lds` | Atomic wrapping add of `rs3`; `rd` gets the old value |
| `0x34` | `LAUNCH` | `[rs1 + rs2 + imm16], rs3` | — | — | Launch the kernel and grid in `rs1 + rs2 + imm16` with the arguments at `rs3`, and do not wait; see ISA-077 |
| `0x38` | `SFU` | `rd, rs1` | `f16` | `00` `rcp`, `01` `rsq`, `10` `sin`, `11` `cos` | `1 / rs1`, `1 / sqrt(rs1)`, `sin(2π * rs1)` or `cos(2π * rs1)`; see ISA-074 |
<!-- /gen -->

### 5.2 Texture Unit
**ISA-076** `TEX` (`0x33`) is reserved. A texture unit needs a descriptor format, a filter and a way for a binary to require it (ISS-031). Until then, kernels filter textures in software. (DEC-061)

### 5.3 Launches from Kernels
**ISA-077** `LAUNCH` hands a launch to the command processor (ARCH-053), and the warp goes on at once. The kernel cannot find out when the new launch runs or ends. (DEC-135)
- The sum `rs1 + rs2 + sext(imm16)`, which wraps at 32 bits, says what to launch: bits 7-0 are the number of the kernel in the table, bits 19-8 are `grid_dim.x`, and bits 31-20 are `grid_dim.y`.
- `rs3` is the `const_base` of the new launch. A value that is not a multiple of 4 faults (ARCH-042).
- It launches once per warp, whatever `EXEC` is. A kernel that wants one launch branches around it in all warps but one.

---

## 6. Assembly Language

### 6.1 Text
**ISA-080** Canonical form, which the disassembler prints and the assembler reads back to the same word (DEC-030):

```text
[@[~]pN] OP[.type][.space] operands

@~p1 ADD.i32 v2, v0, v1
LD.b32.glob v2, [s0 + v0 + 16]
LD.b32.lds v2, [v0]
LD.b32.const s0, [4]
ST.b32.glob [s0 + v0], v3
CMP.i32.lt p1, v0, v1
PLOG.and p3, p1, ~p2
SEL.u32 v2, v0, v1, ~p1
BRA.nz s4, -7
SAVEXEC s0, p1, 4
SETEXEC.xor s0, 2
SETEXEC s0
FMA.i32.rnd v3, v0, v1, v2, 24
FTOI.i32.rnd v1, v0, 16
PACK.f16.rgb8 v4, v0, v1, v2, 255
UNPACK.unorm8 v0, v4, 1
ADD.i32 v2, v0, -100
FMA.f16 v0, v1, 0x4248, v3
```

- Opcodes are upper case. Types and sub-ops are lower case.
- An address is `rs1 + rs2 + imm16`, and the text leaves out what adds nothing: an offset of 0, `sr_zero` in `rs2`, and `sr_zero` in both. At least one part stays, so address 0 is `[0]`. `[sr_zero + v0]` keeps its `sr_zero`, because `[v0]` is another word. The assembler also accepts all three parts. (DEC-107)
- `S` of `FMA` and `F` of `ITOF` and `FTOI` are left out if they are 0. The assembler also accepts a written 0. (DEC-107)
- `MOVI` immediates are 8-digit hex and all others are decimal. The listing of a compiled program knows the types, and shows the constant of an `f16` as a number: `MOVI s0, 20.25_f16`. (ISA-083)
- A number in the place of `rs2` stands there itself, in decimal with its sign, or as 4-digit hex with the type `f16`. The name `c_imm` never appears. The assembler accepts either base for `u32` and `i32`, and also the 32 bits that a negative number stands for, such as `0xFFFFFF00`. With the type `f16`, a decimal number is the value and a hexadecimal one the bits: `1` is `0x3C00`. The listing of a compiled program shows the value, `FMA.f16 v0, v1, 20.25, v3`. It needs no suffix, because the instruction says the type, but the assembler accepts `20.25_f16` as well. (DEC-119, DEC-120)
- An instruction without a guard has no `@p0`. `BRA.always` is written `BRA`, and `SETEXEC.set` is written `SETEXEC`.
- The branch offset of `SAVEXEC` and `SETEXEC` is left out if it is 0. The assembler also accepts a written 0. (DEC-068)

**ISA-081** The assembler also accepts these, which the disassembler never prints: labels (`.loop:`) as `BRA`, `CALL`, `SAVEXEC` and `SETEXEC` targets, the aliases of ISA-050, `@p0`, `//` comments, and the type marks of ISA-083 and ISA-084. (DEC-030, DEC-039)

### 6.2 Static Types
The assembler tracks the type of every register value. Types are not encoded, so a program that fails these checks still has a well-defined encoding. (DEC-029)

- **ISA-082** **Known results:** A typed instruction yields its own type. `LD.u8` and `LD.u16` yield `u32`. `LD.i8` and `LD.i16` yield `i32`, and `LD.f16` yields `f16`. `CALL`, `SAVEXEC` and `VOTE` yield `u32`. (DEC-039)
- **ISA-083** **Untyped results:** `MOVI` and `LD.b32` yield an untyped value. The first typed use pins its type, and a later use as another type is an error. An annotation after the mnemonic sets the type at once: `MOVI:f16 v0, 0x00003E00` or `LD.b32.glob:i32 v1, [s0 + v0]`. The suffix `_f16` on the number of a `MOVI`, as in the kernel language, does so too and stands for the value: `MOVI v0, 1.5_f16` is the same instruction as the first. A typed register declared in the Python DSL does the same.
- **ISA-084** **Bitcast:** `v0:u32` on a source operand reads the bits as that type, for that use only. It emits no instruction. (DEC-039)
- **ISA-085** **Merging:** A use is checked against every write that can reach it through branches. A guarded write, or a write while `EXEC` is narrowed, leaves the old value in the other lanes, so both types must fit the later use. `EXEC` counts as fully restored only by `SETEXEC`, not `SETEXEC.xor`, from a register that `SAVEXEC` filled at full `EXEC`. `RET` may return to any `CALL`. (DEC-040)
- **ISA-086** **`FMA` operands:** All three have the type of the instruction. The assembler does not know the fraction bits of a value, so it cannot check `S`. The kernel language does. (DEC-095)
- **ISA-088** **Withdrawn** by DEC-096. It defined `.h` for the high half of a register.
- **ISA-089** **Withdrawn** by DEC-096. It gave the static types of halves.
- **ISA-087** **Integer operands:** Addresses, shift amounts and sub-word store data accept `u32` or `i32`. Special registers and the integer constants count as either, and `sr_zero` fits any type. `ST.b32` data and `BRA` conditions are not checked. (DEC-039)

---

## Changelog
- **2.5** (2026.12.27): Applied DEC-138: the RTL has `LAUNCH`, so ISA-077 no longer says that it is missing. No encoding changed.
- **2.4** (2026.12.27): Applied DEC-135: added `LAUNCH` and ISA-077, and named it in ISA-043. Every program of 2.3 keeps its words and their meaning.
- **2.3** (2026.12.25): Applied DEC-119 and DEC-120: a number in the place of `rs2`, and how its text looks for `f16`. Added ISA-090, and changed ISA-010 and ISA-080. Every program of 2.1 keeps its words and their meaning.
- **2.2** (2026.12.25): Applied DEC-118: `MOVI` takes a decimal number with the suffix `_f16`, in ISA-080 and ISA-083. No encoding changed.
- **2.1** (2026.12.25): Applied DEC-107: a shorter canonical text in ISA-080. No encoding changed.
- **2.0** (2026.12.24): Version 2 (ISS-054). Applied DEC-094 to DEC-099. Withdrew ISA-005, ISA-062, ISA-088 and ISA-089. Changed ISA-012, ISA-020 to ISA-022, ISA-051, ISA-060, ISA-061, ISA-063, ISA-064, ISA-070, ISA-072, ISA-073, ISA-075 and ISA-086.
- **0.11** (2026.12.23): Applied DEC-071: the opcode numbers are final. No encoding changed.
- **0.10** (2026.12.23): Applied DEC-068: added ISA-044. Encoded branch targets on `SAVEXEC` and `SETEXEC`, and `SETEXEC.xor`. Older encodings keep their meaning.
- **0.9** (2026.12.22): Wording follows `docs/glossary.md` (DEC-065).
- **0.8** (2026.12.22): Applied DEC-058 to DEC-061. Added ISA-071 to ISA-076, ISA-088 and ISA-089. Encoded `f16` and `f16x2` arithmetic, `f16` in `CVT`, `SFU` and `SHFL`, which completes Stage 3.
- **0.7** (2026.12.22): Applied DEC-055 to DEC-057.
- **0.6** (2026.12.22): Applied DEC-050. Added ISA-063 and ISA-064. Encoded `PACK` and `UNPACK`, which completes Stage 2.
- **0.5** (2026.12.22): Applied DEC-046 and DEC-047. Added ISA-062. Encoded `FMA`, `MULHI` and `CVT`. The assembler checks `S` instead of computing it. Detailed ISA-086.
- **0.4** (2026.12.22): Added ISA-087. Applied DEC-034 and DEC-039 to DEC-041.
- **0.3** (2026.12.22): Added section 6 and memory element sizes in `spec/isa.yaml`. Applied DEC-029 to DEC-032.
- **0.2** (2026.12.22): Added requirement IDs and generated tables. Applied DEC-001 to DEC-009, DEC-011, DEC-013, DEC-015 to DEC-017, DEC-020, DEC-024 and DEC-025.
- **0.1** (2026.12.22): Seed draft.
