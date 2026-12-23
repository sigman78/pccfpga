# Proposal: Stage 3 (`f16`, `SFU`, `SHFL`, `TEX`)

Issue: ISS-032
Status: approved as DEC-058 to DEC-061. The specification is ISA-070 to ISA-076, ISA-088 and ISA-089 in
`docs/isa.md`; this draft is kept as a record.

Every result below is defined bit for bit, because the RTL will be compared with the simulator after each
instruction. The measured numbers come from `uv run python -m tools.study_f16`. Each part ends with its
choices, so the parts can be approved separately.

## Part A: `f16` arithmetic

### A.1 Number rules
These apply to every instruction that computes on `f16` or `f16x2`.
- **Rounding:** to nearest, ties to even. There is no other mode.
- **Denormals:** a denormal input counts as a zero of the same sign. A result is rounded to 11 significant bits first. If it is then smaller than $2^{-14}$, it becomes a zero of the same sign.
- **Overflow:** a result that rounds beyond 65504 becomes infinity.
- **NaN:** any NaN result is `0x7E00`. $\infty - \infty$ and $0 \times \infty$ give NaN. There are no exceptions or flags.
- **Zero sign:** an exact sum of 0 is `+0`, unless both terms are `-0`.

### A.2 Instructions
All are Stage 3 and follow the scalar rule (ARCH-021), except `CMP`, which is always vector.

| Instruction | `type` | Result |
| :--- | :--- | :--- |
| `ADD`, `SUB` | `f16`, `f16x2` | `rs1 + rs2`, `rs1 - rs2` |
| `FMA` | `f16`, `f16x2` | `rs1 * rs2 + rs3`, rounded once |
| `MIN`, `MAX` | `f16`, `f16x2` | If one input is NaN, the other one. `-0` is below `+0` |
| `CMP` | `f16` | `-0` equals `+0`. If an input is NaN, `ne` is true and `eq`, `lt` and `le` are false |

- **`space`:** on `FMA` it must be 0 for `f16` and `f16x2`, so `.rnd` and `.sat` fault. `CMP` uses it as before.
- **`imm16`:** on `f16`, bits 3:0 select halves (ISA-070) and the rest must be 0. On `f16x2` it must be 0, and each half is computed on its own.
- **Multiply:** `FMA.f16 rd, a, b, sr_zero`. A product of `-0` then gives `+0`.
- **`CMP` and NaN:** `~p` after `CMP.f16.lt` is not the same as `ge`, because both are false for NaN.
- **`SEL`:** already encoded. It still copies all 32 bits, whatever the type.

### A.3 `CVT` with `f16`
- **To `f16`:** from `u32`, `i32`, `q16_16` or `q8_24`. Always rounds to nearest even. `space` must be 0. Values that round beyond 65504 become infinity, such as `u32` 70000.
- **From `f16`:** to the same four types. As between fixed-point formats, it rounds down, or half up with `.rnd`, and `.sat` clamps.
- **Special inputs from `f16`:** NaN gives 0. Infinity gives the limit of the type with `.sat`, and 0 without it.
- **Halves:** `imm16[3]` must be 0 unless the source is `f16`, and `imm16[4]` must be 0 unless the destination is. `imm16[15:5]` must be 0.
- `f16x2` stays illegal on `CVT`.

### A.4 Register halves
- **Syntax:** `.h` after a register means its high half, and no suffix means the low half: `ADD.f16 v0.h, v1, v2.h`. A bitcast follows it: `v1.h:f16`.
- **Hardware:** a half write needs only the byte enables of the block RAM. `rd` is not read first.
- **Poison (SIM-002):** validity is tracked per half. An instruction faults only for a half that it reads: `f16` operands, `ST.u8`, `ST.u16`, `PACK` and `UNPACK` read just the halves they use.
- **Trace (SIM-007):** `rd_writes` names the half, such as `v0.h`, and holds 16-bit values. The RTL does not know the other half.
- **Static types:** a half write makes the whole register `f16`. `f16` and `f16x2` are interchangeable on sources, so constants such as `c_f16x2_one` work as `f16`. If a half was never written, the poison check finds it, but a leftover `u32` in the other half is not detected.
- **Memory:** `LD.b32.glob:f16x2` loads two values. `LD.u16` loads one into the low half, to be read as `v0:f16`. `ST.u16` stores the low half.

### A.5 Choices
1. **`FMA` rounds once (fused).** Recommended. Rounding after the multiply as well would save some alignment logic, but it changes 24% of the results for inputs between 0.125 and 8.
2. **Denormals become 0.** Recommended, and already the plan. The visible effect is that magnitudes below 0.000061 vanish.
3. **No clamp to [0, 1] on `FMA.f16`.** Recommended for now. `MAX` then `MIN` does it in two instructions, and `space` codes `01` to `11` stay free.

## Part B: `SFU` (opcode `0x38`)
`SFU.f16.fn rd, rs1` evaluates one function by table lookup. Stage 3.

| `space` | `fn` | Result | Accuracy for finite inputs |
| :---: | :--- | :--- | :--- |
| `00` | `rcp` | $1 / x$ | Correctly rounded for all inputs |
| `01` | `rsq` | $1 / \sqrt{x}$ | Correctly rounded for all inputs |
| `10` | `sin` | $\sin(2 \pi x)$ | Absolute error at most 0.0009 |
| `11` | `cos` | $\cos(2 \pi x)$ | As `sin` |

- `type` must be `f16`. `imm16[0]` selects the half of `rd` and `imm16[1]` that of `rs1`. `imm16[15:2]`, `rs2` and `rs3` must be 0.
- It follows the scalar rule. The number rules of A.1 apply.

| Input | `rcp` | `rsq` | `sin` | `cos` |
| :--- | :--- | :--- | :--- | :--- |
| `+0`, `-0` | $+\infty$, $-\infty$ | $+\infty$, $-\infty$ | `+0` | 1 |
| $+\infty$ | `+0` | `+0` | NaN | NaN |
| $-\infty$ | `-0` | NaN | NaN | NaN |
| Other negative | $1 / x$ | NaN | $-\sin(2 \pi \lvert x \rvert)$ | $\cos(2 \pi \lvert x \rvert)$ |
| NaN | NaN | NaN | NaN | NaN |

**`rcp` of a large number is 0.** Above 16384 the true result is below $2^{-14}$, so it is flushed.

**Angles are in turns:** 1.0 is a full circle. Removing whole turns is then free, while radians would need an accurate multiplication by $1 / 2\pi$.

**`sin` in detail:** `phase = floor(|x| * 4096 + 0.5) mod 4096`, `quadrant = phase[11:10]`, `i = phase[9:0]`. `T[i]` is $\sin(\frac{\pi}{2} \cdot \frac{i}{1024})$ as the nearest `f16`, with `T[1024] = 1`.
- The magnitude is `T[i]` in quadrants 0 and 2, and `T[1024 - i]` in 1 and 3. It is negative in quadrants 2 and 3, and negated again if `x < 0`. A zero result is `+0`.
- `cos` adds 1024 to `phase` and ignores the sign of `x`.
- Inputs below 1/8192 of a turn give 0, so `sin` is not accurate in relative terms near 0.

**Tables:** `rcp` and `rsq` need three sets of 1024 mantissas of 10 bits, and `sin` needs 1024 entries of 14 bits. That is 3 EBRs of 18 Kb. The estimate for `ecp5_85f` allows 2 EBRs for the L1 and the `SFU` together, so it would grow. The tables will be generated with exact arithmetic and shared by the simulator and the RTL.

### Choices
1. **Angles in turns.** Recommended. Kernels in radians multiply by 0.15915 first.
2. **`f16` only.** Recommended. For a `q16.16` reciprocal, such as perspective division, convert to `f16`, take `rcp` and do one Newton step with two `FMA`s. For divisors from 1 to 16, that cuts the error from 43 to 0.9 units of $2^{-16}$.
3. **1024 `sin` entries.** Recommended. Doubling them costs one more EBR and improves the error to about 0.0006.

## Part C: `SHFL` (opcode `0x22`)
`SHFL.type.mode rd, rs1, rs2` gives each lane the `rs1` value of another lane of its warp. Stage 3.

| `space` | `mode` | Source lane |
| :---: | :--- | :--- |
| `00` | `idx` | `rs2[2:0]` |
| `01` | `xor` | `lane ^ rs2[2:0]` |
| `10`, `11` | reserved, fault | |

- `rs2` is read in the destination lane, and its bits 31:3 are ignored, as shifts ignore theirs. A uniform `rs2` with `idx` broadcasts one lane.
- `type` is any register format. All 32 bits are copied, and the type matters only to the static checker, as on `SEL`. `rs2` is `u32` or `i32`. `rs3` and `imm16` must be 0.
- It is always vector: an `sGPR` as `rd` is illegal, as on `SEL`.
- `EXEC` and the guard decide which lanes are **written**. The source lane is read even if it is inactive, so it may hold an old value. If it was never written, the simulator reports poison.
- All sources are read before `rd` is written, so `rd` may equal `rs1`.
- **Hardware:** the warp's 8 values collect in a buffer over the beats, and each physical lane then picks one. This works for any `PHYS_LANES`, and a single lane needs one 8-to-1 multiplexer.

`xor` with the inline constants covers the common cases without setup:

```text
SHFL.f16.xor v1, v0, c_one     // horizontal neighbor in a 2 x 2 quad
SHFL.f16.xor v2, v0, c_two     // vertical neighbor

SHFL.i32.xor v1, v0, c_one     // sum over the warp, in 3 steps
ADD.i32 v0, v0, v1
SHFL.i32.xor v1, v0, c_two
ADD.i32 v0, v0, v1
SHFL.i32.xor v1, v0, c_four
ADD.i32 v0, v0, v1
```

### Choices
1. **Inactive source lanes are readable.** Recommended, because pixel derivatives need neighbors outside the triangle. The risk is a silent stale value.
2. **No lane-to-`sGPR` read.** Recommended for now. A program must go through memory to do that. Code `10` could add it later.

## Part D: `TEX` (opcode `0x33`)
**Recommendation: move `TEX` out of Stage 3** and keep its opcode reserved.
- It needs a texture descriptor, addressing modes, a filter and probably a cache, none of which are designed.
- No target has a texture unit, and a binary cannot yet declare that it needs one (ISS-031).
- Stage 3 would then mean the same on every target that has it.
- Kernels can filter textures in software with `LD`, `UNPACK` and `FMA`.

## Part E: Proof
- **Exhaustive:** every 16-bit input of `SFU` and of `CVT` from `f16`.
- **Reference:** exact rational arithmetic for all operations, plus NumPy `float16` where its rules agree.
- **Kernels:** a lit sphere (normalize with `rsq`, shade in `f16`, `PACK`), an `f16x2` matrix multiply, and a warp reduction and quad derivatives with `SHFL`.
