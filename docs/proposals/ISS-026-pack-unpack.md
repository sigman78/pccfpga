# Proposal: `PACK` and `UNPACK`

Issue: ISS-026
Status: approved with changes as DEC-050. The specification is ISA-063 and ISA-064 in `docs/isa.md`;
this draft is kept as a record.

## 1. `PACK` (opcode `0x1D`)
Packs channels into one word. It needs only byte multiplexers and two comparators per channel.

| `space` | Assembly | Result |
| :---: | :--- | :--- |
| `00` | `PACK.u32.rgb8 rd, rs1, rs2, rs3, A` | `rs1[7:0]`, `rs2[7:0]`, `rs3[7:0]` and `A` in bytes 0 to 3 |
| `01` | `PACK.type.rgb8.sat rd, rs1, rs2, rs3, A` | The same, with each source first clamped to $[0, 255]$ |
| `10` | `PACK.u32.h16 rd, rs1, rs2` | `rs2[15:0] : rs1[15:0]` |
| `11` | reserved | |

- `A` is the constant alpha in `imm16[7:0]`. `imm16[15:8]` must be 0. On `h16`, `rs3` and `imm16` must be 0.
- `type` says how `.sat` reads the sources: a negative `i32` clamps to 0. The other forms ignore the sign, so they accept only `u32`, which avoids two encodings of one operation (as in DEC-031).
- Red lands in byte 0, so a little-endian `ST.b32` writes R, G, B, A in memory order.
- Static types: `rgb8` sources have the instruction's type. `h16` sources are not checked, so Stage 3 can pack two scalar `f16` values. The result is `u32`; read it as `f16x2` with a bitcast.

A pixel with q16.16 channels in 0.0 to 1.0 then takes 4 instructions, plus the store. With `s1 = 255`, one
`FMA` both scales a channel and converts it to an integer, because $S = 16 + 0 - 0$:

```text
FMA.i32.rnd v4, v0, s1, sr_zero, 16
FMA.i32.rnd v5, v1, s1, sr_zero, 16
FMA.i32.rnd v6, v2, s1, sr_zero, 16
PACK.i32.rgb8.sat v7, v4, v5, v6, 255
ST.b32.glob [s0 + v8 + 0], v7
```

## 2. `UNPACK` (opcode `0x1E`)
`UNPACK.elem rd, rs1, L` extracts one element and extends it to 32 bits.

- `type` uses the memory element codes of `LD`: `u8`, `i8`, `u16` or `i16`. `b32` is illegal.
- `imm16[1:0]` is the lane `L`: 0 to 3 for 8-bit elements, and 0 or 1 for 16-bit ones. Other values fault.
- `space` must be 0.
- Static types: the source is not checked. The result is `u32` for `u8`/`u16` and `i32` for `i8`/`i16`, as for `LD`.

Example: `UNPACK.u8 v1, v0, 2` reads the blue channel.

## 3. Choices to confirm
1. **Alpha is a constant.** The alternative, packing two bytes at a time, needs three instructions for RGBA with any alpha. With this proposal, a computed alpha costs a `SHL` and an `OR` on top of `PACK` with `A = 0`.
2. **`h16` has no `.sat`.** Depth values must already be in range. Code `11` could become `h16.sat`.
