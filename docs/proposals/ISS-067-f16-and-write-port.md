# Proposal: `f16` comparisons in one beat, and a less strict write port

Issue: ISS-067.
Status: B is built (DEC-125), and A is proposed. All numbers are the estimates from before.
They come from the study in `docs/studies/2026-12-25-isa.md`, with ISA 2.1.

**Goal:** the same programs, without a change of the ISA, in fewer cycles.

## 1. Recommendation
**Try each on its own.** They have nothing in common but that no program has to change.

| Change | Cycles, in % |
| :--- | :--- |
| A. `MIN`, `MAX`, `CMP` and `SEL` of `f16` take one beat, as `ADD.f16` does | `cistern` -9.9, `plasma` -3.9, `lagoon` -3.4, `ball` -3.1, `sphere_trace` -3.0 |
| B. A result from memory waits only for an instruction that writes the same register file | `adpcm` -11, `mesh` -5.5, `scan_shuffle` -5, `raster` -4, `feedback` -3 |

Next to all changes of ISS-066, A still gives 0.6% in the mean over 42 programs. B was not tried together with others.

## 2. A: comparisons in one beat
Each lane has two units for `f16` (DEC-100), and only `ADD.f16`, `SUB.f16`, `FMA.f16` and `SFU` use both. The others go through the integer
unit, one thread at a time. In `cistern`, `MIN` and `MAX` alone take 14% of the time, `SEL` 5% and `CMP` 4%.

- **It needs** a second comparator of 16 bits in each lane, and the choice behind it.
- **`CMP` writes predicates** of two beats at once, which nothing does today.
- **The operands are there already,** because the second unit gets those of the next beat.

## 3. B: the write port
`lsu_write` in `rtl/gpu_core.sv` waits while any instruction is in the last stage. A branch or a store writes no register, and a `CMP` only
predicates. A scalar instruction writes another block RAM than a vector load.

- **It needs** one term for each kind of register, instead of one for all.
- **Checked:** the scoreboard takes two finished instructions in one cycle, one from the pipeline and one from memory. So
  the strict rule had no reason but the shared register in front of the write ports.

## 4. The risk
The clock and the space. The chip is 84% full, and no part of this was synthesized. A is the larger one.

## 5. What was not chosen
| Idea | Why not |
| :--- | :--- |
| More memory slots, a larger scoreboard | 16 slots gain little, and 8 entries make `storm` 5% slower |
| Shorter latencies, a faster fetch, a pipe for scalar instructions | Other warps fill the gaps already |
| Conversions in one beat | -11.6% for `lattice`, and at most 1.3% for any other program |
| Integers in one beat | -12 to -23% for five programs, but too large for this chip |

## 6. Done when
- The random programs and all kernels agree between the simulator and the RTL.
- `just measure` shows the gain, and `spec/costs.yaml` has the new beats.
- Two cores reach 80 MHz as reliably as before.
