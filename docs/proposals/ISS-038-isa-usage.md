# Proposal: What the kernels use of the ISA, and what they miss

Issue: ISS-038
Status: closed by DEC-071. The user decided on 2026-12-23 not to change the ISA. This stays as evidence for later.

## 1. How this was measured
- **Kernels:** the 10 stress kernels and the 5 examples, on `ecp5_85f`. A mean gives each kernel the same weight.
- **Command:** `just usage`. It prints all the numbers below and more.
- **Beats** and estimated times come from the assumed costs in `spec/costs.yaml` (SIM-014). They rank ideas and
  do not predict speed.
- **Chains** are pairs or triples in which each result has a single reader. Shares of triples are upper bounds.
- **Limits:** all kernels have the same author, and `matmul` and `matmul_tuned` draw the same image. A feature
  that no kernel uses is unproven, not useless. The proof kernels in `tests/` are not included; they use a few
  of the features listed as unused, such as `PLOG` and `SETEXEC.xor`.

## 2. Recommendations
| # | Question | Evidence | Recommendation |
| :---: | :--- | :--- | :--- |
| 1 | Speed of scalar instructions | 34% of all steps are scalar or control. If they wait for 4 beats like vector ones, kernels take 34% longer than with 1 beat | Yes, this matters. Aim for 1 beat. This is input for ISS-037, which decides it |
| 2 | Separate scalar pipeline | On top of 1 beat, at most 8% faster, and 30% in `scan` | Not now |
| 3 | `FMA` shift `S = 32` | Never used, in the proof kernels either | Decide with point 4 |
| 4 | 65th accumulator bit | Only `S = 32` can need it | Drop both, or keep both |
| 5 | Integer multiply-add in Stage 1 | `MUL` then `ADD` is in 14 of 15 kernels, 5.2% of beats | Use `FMA.i32` with `S = 0` in Stage 2 kernels. No new instruction |
| 6 | Absolute difference | In one instruction, it would save 32% of the beats of `sad`, or 48% if it also adds to a sum. Little elsewhere | Add only if video or matching workloads matter |
| 7 | Inline constants | 4 of 16 unused. 64 is loaded in 6 kernels, 32 and 128 in 3 | Add 32, 64 and 128 to free slots. Keep the others |
| 8 | Compare and narrow `EXEC` | `CMP` then `SAVEXEC` is 3.9% of beats in the mean, but 30% of `bfs` | Watch. Study it if more kernels with uneven loops appear |
| 9 | Scalar load of 4 words | 11% of the steps of `raster` | Study with the L1 design (ISS-039) |

## 3. Details
### Scalar and vector (points 1 and 2)
Scalar and control instructions are 34% of all steps, from 18% in `sobel` to 75% in `scan`. On two physical lanes a
vector instruction lasts 4 beats. The large gain is to let scalar ones last 1 beat instead of 4. They then fill
only 12% of the pipeline, so a second pipeline can add little. Both numbers assume the costs that ISS-037 still
has to settle. `just usage scalar profiles` shows each kernel.

### `FMA` shifts (points 3 and 4)
| Result | `S = 0` | `S = 8` | `S = 16` | `S = 24` | `S = 32` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `i32` | 0.6% | — | 0.3% | 0.4% | — |
| `q16.16` | 0.3% | 0.4% | — | 4.9% | — |
| `q8.24` | 0.1% | 0.3% | — | 2.1% | — |

- `S = 32` stands for two cases: `q16.16` × `q16.16` to `i32`, and `q8.24` × `q8.24` to `q16.16`. Without it, each
  needs a second instruction.
- A product is at most $2^{62}$. Up to `S = 24`, the shifted `rs3` is at most $2^{55}$, so the sum fits in 64 signed bits.
  With `S = 32`, `rs3` alone can reach $2^{63}$, and the sum needs the 65th bit.
- The bit costs one more adder position, and `S = 32` one more input on the result multiplexer. The saving is
  small, so this is about simplicity more than area.

### Chains (points 5 and 6)
| Chain | Beats | Kernels | Verdict |
| :--- | ---: | ---: | :--- |
| `LD.glob` > `FMA` | 8.8% | 3 | Not a candidate: the load takes far longer than the `FMA`, so a fused instruction would block |
| `MUL` > `ADD` | 5.2% | 14 | Address arithmetic. `FMA.i32` with `S = 0` already does it |
| `SUB` > `MAX` > `ADD` | 4.2% | 1 | Absolute difference, only in `sad` |
| `MUL` > `ADD` > `SHL` | 3.2% | 10 | The same addresses, scaled to bytes. The registers of ISS-035 would remove part of it |
| `SEL` > `ST.lds` | 2.6% | 1 | A guarded `ST` does the same in some kernels |
| `CMP` > `SAVEXEC` | 3.9% | 5 | The exit test of a loop (point 8). It is 30% of `bfs` and small elsewhere |
| `LD.glob` > `SHL` | 3.8% | 3 | A loaded index, scaled to bytes. Index scaling was rejected in ISS-034, which had no such kernel |

No chain is above 5% of beats, common to many kernels and impossible today.

### Unused features
- **Instructions:** `NOP`, `PLOG` and `VOTE`. A guarded `CMP` replaces most uses of `PLOG`. Both are cheap.
- **Sub-ops:** `SETEXEC.xor`, `PACK.rgb8` without `.sat`, and `SFU.rcp`. No stress kernel has an else part or a
  perspective divide, which is a gap in the kernels.
- **Conversions:** 17 of the 20 pairs of `CVT`. All use the same shifter and rounding, so removing pairs saves little.
- **Inline constants:** `c_q16_neg_one`, `c_q8_half`, `c_q8_one` and `c_q8_neg_one`. They complete a regular set, and
  free slots are not scarce.

### Constants (point 7)
Zero is the most common `MOVI` value, but it only clears registers. The next ones are 64, 32 and 128: strides, workgroup
sizes and limits. Part of this comes from our image sizes. The gain is one instruction outside of loops, so it is
convenience rather than speed.
