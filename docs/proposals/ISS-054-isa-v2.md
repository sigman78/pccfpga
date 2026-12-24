# Proposal: Version 2 of the ISA

Issue: ISS-054
Status: being built on the branch `v2`, as DEC-094 to DEC-099. The user asked for the direction on 2026-12-24. The
details were chosen without asking, and those marked **(open to change)** are the most open to discussion.

**Goal:** fewer and less unusual features. What no kernel needs goes away, in the ISA, the simulator, the RTL, the
compiler, the kernels and the docs. What works stays and gets better.

## 1. What goes, what stays, and why
Shares are means over the beats of 18 kernels (`just usage` on version 1).

| Feature of version 1 | Evidence | Version 2 |
| :--- | :--- | :--- |
| Types `q16_16` and `q8_24` | `ADD`, `SUB`, `MIN`, `MAX`, `CMP` and `SEL` treat them as `i32`. Only `FMA` and `CVT` know them, and `FMA` really needs only its shift | **Dropped** (DEC-095). `FMA.i32` with a shift does the same. The kernel language keeps both types, because there they only choose the shift |
| `f16x2`, and `.h` for halves | Without them, the compiler's programs take 1.5% to 2.4% more cycles, but `plasma` 33% and `blobs` 31%. It costs a second `f16` unit in each lane, byte enables, and rules for half-written registers in the simulator, checker, trace and compiler | **Dropped** (DEC-096). A register holds one `f16` |
| `FMA.sat` | 5 words in 3 kernels. In `matmul`, it never does anything. It needs a 65-bit sum and a test of its upper bits | **Dropped** (DEC-095). `MIN` and `MAX` do it where it matters |
| `CVT.sat` | One word each in 2 kernels, but a conversion that wraps is a trap | **Always on**, as in other GPUs |
| `CVT` between integers and fixed-point | 4 of 12 pairs are used. Each is one `FMA` or shift | **Dropped** (DEC-095) |
| `MULHI` | 1 kernel, and division by a constant in the compiler | **Dropped.** `FMA` with a shift of 32 is the same |
| Shifts of `FMA` in steps of 8 | They only fitted the two formats | **Any shift from 0 to 32** |
| `PACK.rgb8` without `.sat` | Never used | **Dropped.** `PACK` always clamps |
| `PACK` only from integers | Every shader needs 3 multiplications and 3 conversions in front of it | **`PACK.f16.rgb8`** takes 0.0 to 1.0 (DEC-097) |
| No variable alpha, no color to `f16` | `UNPACK` gives integers | **`PACK.put8`** and **`UNPACK.unorm8`** (DEC-097) |
| Constants for `q16.16` and `q8.24` | Used in at most 3 kernels each | **Replaced** by 32, 64, 128, 255 and 256, the most common `MOVI` values |
| Stages 0 to 3 | They ordered the work on version 1, which is done. Every target has stage 3 | **Dropped** (DEC-098) |
| `STAGE_MAX`, `FMA_UNITS`, `FMA_MODE`, `HAS_FP16`, `HAS_FP32`, `HAS_SFU`, `VGPR_READ_PORTS`, `REG_RAM_OUTREG` | The RTL accepts one value of each, or ignores it | **Dropped** (DEC-098) |
| `PLOG`, `VOTE`, `CALL`, `RET`, `SETEXEC.xor`, `SHFL`, `SFU`, `ATOM_ADD` | Some are rare, but all are ordinary, small and work | **Kept** |

## 2. The new instructions
The word keeps its fields (ISA-001). Opcodes keep their numbers. That of `MULHI` stays free.

### Types
| `type` | Name | Meaning |
| :---: | :--- | :--- |
| `000` | `u32` | Unsigned integer, pointer, raw bits |
| `001` | `i32` | Signed integer. A program may count some of its bits as a fraction |
| `010` | `f16` | IEEE-754 half precision in bits 15:0. An instruction with an `f16` result writes 0 to bits 31:16, and `f16` operands ignore them |

### Multiply-add
`FMA.i32[.rnd] rd, rs1, rs2, rs3, S` and `FMA.u32[.rnd]` with `S` from 0 to 32:

$$\text{rd} = ((\text{rs1} \times \text{rs2} + \text{round}) \gg S) + \text{rs3} \mod 2^{32}$$

- The product is exact, with 64 bits, and `type` says whether it is signed. `.rnd` adds $2^{S-1}$, if `S` is not 0.
- This equals version 1, which added `rs3 << S` in front of the shift. In this order the hardware needs no 65-bit
  sum and no shifter for `rs3`.
- `FMA.f16 rd, rs1, rs2, rs3` is as before: rounded once.

| Version 1 | Version 2 |
| :--- | :--- |
| `FMA.q16_16.rnd d, a, b, c, 24` | `FMA.i32.rnd d, a, b, c, 24` |
| `MULHI.u32 d, a, b` | `FMA.u32 d, a, b, sr_zero, 32` |
| `CVT.i32.q16_16 d, a` | `SHR.i32 d, a, c_sixteen` |
| `CVT.i32.q16_16.rnd d, a` | `FMA.i32.rnd d, a, c_one, sr_zero, 16` |
| `CVT.q16_16.i32 d, a` | `SHL.u32 d, a, c_sixteen` |

### Conversions between integers and `f16`
| Instruction | Result |
| :--- | :--- |
| `ITOF.i32 rd, rs1, F`, `ITOF.u32` | The `f16` nearest to `rs1 / 2^F` |
| `FTOI.i32[.rnd] rd, rs1, F`, `FTOI.u32[.rnd]` | `rs1 * 2^F`, rounded down, or half up with `.rnd`. It clamps to the limits of the type. NaN gives 0 |

`F` is the number of fraction bits, from 0 to 31. So `CVT.f16.q8_24` becomes `ITOF.i32` with `F = 24`. **(open to change:** two opcodes
instead of `CVT`, which had to name two types in one word.**)**

### Packing
`c(x)` makes a byte from a channel: a `u32` or `i32` is clamped to 0 to 255, and an `f16` from 0.0 to 1.0 becomes
0 to 255, rounded to the nearest. NaN gives 0.

| Instruction | Result |
| :--- | :--- |
| `PACK.type.rgb8 rd, rs1, rs2, rs3, A` | `{A, c(rs3), c(rs2), c(rs1)}`, for `u32`, `i32` and `f16` |
| `PACK.type.put8 rd, rs1, rs2, L` | `rs1` with byte `L` replaced by `c(rs2)`. With `rgb8` in front, it makes RGBA with a computed alpha |
| `PACK.type.h16 rd, rs1, rs2` | `{rs2[15:0], rs1[15:0]}`, for `u32` and `f16` |
| `UNPACK.u8`, `i8`, `u16`, `i16 rd, rs1, L` | Element `L`, as before |
| `UNPACK.f16 rd, rs1, L` | Half `L` as an `f16` |
| `UNPACK.unorm8 rd, rs1, L` | Byte `L` divided by 255, as the nearest `f16` |

`LD.f16` and `ST.f16` move 16 bits, as `u16` does, and give the value its type.

### Inline constants
Integers -1, 1, 2, 3, 4, 8, 16, 32, 64, 128, 255 and 256, and the `f16` numbers 0.5, 1, 2 and -1.

## 3. What was looked at for rounding
`f16` arithmetic rounds correctly: `sim/f16.py` computes with exact integers, and the RTL equals it. These are the places where
results still differ from what one may expect. Version 2 changes none of them:

| Place | Behavior |
| :--- | :--- |
| Numbers below $2^{-14}$ | Become 0, as inputs and as results (ISA-071). IEEE-754 would keep fewer bits of them |
| `FTOI.rnd` and `FMA.rnd` | Round half up, so -0.5 becomes 0 and 0.5 becomes 1. `f16` results round half to even |
| `a / b` and `sqrt` in the kernel language | Are two instructions, so they round twice |
| Sums that the compiler turns into `FMA` | Round once instead of twice, so they may differ from the two instructions |

With `PACK.f16.rgb8`, a color is rounded once and not twice. So images change by at most a step of 1 in 255 there.

## 4. Progress
Cycles are estimates for one core (`just trace cost`), compared with version 1.

| Step | State | Result |
| :--- | :--- | :--- |
| 0. Price of dropping `f16x2` | **Done** | +1.8% in the mean of 34 programs. Nearly all of it is `plasma.pcc` (+33%) and `blobs.pcc` (+31%) |
| 1. ISA, assembler, simulator | **Done** | All 32 shifts of `FMA`, all `f16` values as bytes and integers, and all codes of each field are tested against exact arithmetic |
| 2. Kernels by hand | **Done** | All 15 examples and stress kernels equal their references |
| 3. Compiler and its programs | **Done** | All 34 programs together take 0.1% less than version 1 in the mean. `plasma.pcc` takes 20% more and `blobs.pcc` 19% more. `shader-plasma`, `shader-blobs`, `shader-julia` and `shader-ball` take 5% to 9% less |
| 4. RTL, checked against the simulator | | |
| 5. Size and clock | | |
| 6. Board | | |
| 7. Reports and docs | | |
