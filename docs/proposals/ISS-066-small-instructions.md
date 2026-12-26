# Proposal: Four small additions to the ISA

Issue: ISS-066.
Status: proposed. Nothing is built, and all numbers are estimates.
They come from the study in `docs/studies/2026-12-25-isa.md`, which recorded 42 programs and changed their traces.

**Goal:** the short sequences that programs repeat most become one instruction, without a new unit in the core.

## 1. Recommendation
**Try them one at a time on the RTL,** in this order, and keep each only if two cores still reach 80 MHz. The number in
the place of `rs2` (DEC-119) had most of what the study found. These four share what is left.

| Step | Addition | Encoding | Cycles alone, in % |
| :---: | :--- | :--- | :--- |
| 1 | **Scaled index:** an address `rs1 + rs2 * size + offset` | Bit 15 of `imm16` in `LD`, `ST` and `ATOM_ADD` | `spmv` -11.2, `bitonic` -6.7, `bfs` -5.4 to -7.0, `fft` -4.5, `adpcm` -4 |
| 2 | **`SUB.i32.abs`:** the absolute difference, or the absolute value with 0 | A free `space` code of `SUB` | `sad` -18.4, `particles` -6.7, `sobel` -2.6 to -5.0 |
| 3 | **`CMP.tst`:** whether `rs1 & rs2` is 0 | A free `type` code, because `CMP` has no free `space`, or an opcode | `adpcm` -11.6, `bitonic_shuffle` -5.7, `ball.pcc` -2.4 |
| 4 | **`.pos`, `.sat`, `.abs`** on the result of `ADD.f16`, `SUB.f16` and `FMA.f16`: at least 0, from 0 to 1, or without its sign | Free `space` codes for this type | `cistern` -6.3 to -8.1, `lagoon` -2.1 to -5.7, `plasma` -3.9 to -5.6, `storm` -1.4 |

## 2. What each is worth next to the others
The mean over all 42 programs, if everything else in the shortlist is there as well, the immediate and ISS-067 included:
1.7% for the scaled index, 0.7% for the absolute difference, 0.5% for the bit test and 0.4% for the forms of `f16`.
**So each is for a few programs,** and nothing here helps all of them.

- **Scaled index:** `join` would gain 7.5%, but 7.0 of it come from the compiler alone (ISS-068). Offsets keep 15 bits. The
  largest in use is 3,072. Shaders and the scene gain nothing.
- **Forms of `f16`:** nearly all of the gain is in `cistern`, where `MIN` and `MAX` of `f16` are 15% of the beats. If those took one
  beat (ISS-067), less would be left. NaN gives 0, as it does with `MAX` and `MIN` now. All three leave `imm16` free for a number.

## 3. The risks
| Addition | Where it goes in the core (a guess) |
| :--- | :--- |
| Scaled index | A shift by 0 to 2 in front of the address adder of each lane |
| Absolute difference | One more subtraction, chosen by the comparator of `MAX` |
| Bit test | An `AND` in front of a test for 0 |
| Forms of `f16` | Behind the rounding, in the last stage. This is the riskiest for the clock |

The chip is 84% full, and nobody knows the LUTs or the clock of any of them.

## 4. Optional, each for one or two programs
| Idea | Cycles, in % | Needs |
| :--- | :--- | :--- |
| `CLAMP x, low, high` | `sobel` -4.0, `adpcm` -3.1, `cistern` -2.4 | A second comparator |
| `SAVEXEC` that leaves `EXEC` alone if no lane is left | `join` -5.7, `bfs` -3.6, `ball` -2.4 | A small change to `EXEC` |
| Scalar `LD` of two words | `raster` -5.3 to -6.1, `feedback` -5.0, `mesh` -3.2 | Pairs of registers |
| `MIX` of four bytes | `feedback` -32.6, `mesh` -9.0 | See ISS-060 |

## 5. Features that nothing uses
No recorded program uses `NOP`, `sr_clock`, `FTOI.rnd`, `FTOI.u32`, `FMA.u32.rnd`, `PACK.put8`, `UNPACK` of `unorm8`, `i8`, `i16` and `u16`, `PLOG.or`,
`VOTE.ballot` and `VOTE.all`, or accesses to `LDS` below 32 bits. **To decide:** whether some go when others come. `PACK.put8` and
`UNPACK.unorm8` are the ones with logic of their own.

## 6. What was not chosen
| Idea | Why not |
| :--- | :--- |
| Saturation at the limits of `i32` | No program needs it, which confirms DEC-095. They clamp to their own bounds |
| `SFU` then `FMA`, `FMA` then `FMA` | -5 to -10% for `storm` or `lattice`, but with two units in series, or a second multiplier |
| Compare two scalars and branch | At most -2.3%, on the path of DEC-089 |
| A negated product or addend | `spectral` -2.6, `fft` -1.0, and nothing else |
| Compare and select, sums of three, post-increment, atomic `MIN` and `MAX` | 0 to -3% |

## 7. Done when
- Random programs with the new forms agree between the simulator and the RTL.
- The compiler uses them, and the programs above need fewer cycles in simulation.
- Two cores reach 80 MHz as reliably as before.
