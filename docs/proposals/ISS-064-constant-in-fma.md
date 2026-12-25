# Proposal: A constant inside of `FMA.f16`

Issue: ISS-064.
Status: proposed. Nothing is built, and all numbers are estimates.

**Goal:** programs with many constants spend no instruction on loading them.

## 1. Recommendation
**Build it before the next full measurement (ISS-061),** together with ISS-058, so that everything is measured once.
Decide after a build: if two cores do not reach 80 MHz with it, it is not worth its price.

## 2. The problem
`shader/storm.pcc` has 389 instructions in its loop over pixels. 114 of them are `MOVI`, which only load a constant. All
64 sGPRs are in use, so the compiler loads many constants again next to each use:

```asm
MOVI s0, 20.25_f16
FMA.f16 v4, v0, s0, v4
```

## 3. The change
`FMA.f16` has no shift, so its `imm16` must be 0 today. An `f16` has 16 bits, so each one fits without a loss.

One of the reserved register numbers, 203 to 207, gets the meaning "the constant in `imm16`". It may stand for `rs1`, `rs2`
or `rs3` of `FMA.f16`:

```asm
FMA.f16 v4, v0, 20.25_f16, v4
```

- **All programs of today keep their encoding and their meaning.** The number is illegal now.
- **An instruction has room for one constant.** Of two different ones, the second stays in a register. The fixed ones, such
  as `c_f16_half`, need no room.
- **Without that register number,** `imm16` must be 0, as today. In any other instruction, the number stays illegal.

| Part | Change |
| :--- | :--- |
| Core | The value of an operand that is in no register file can be `imm16`. `MOVI` already has a way into operand B, and its low 16 bits are the same field. The decoder allows `imm16` if an operand asks for it |
| Simulator, assembler, checker | The same rule, and the text above. The constant has the type `f16` |
| Compiler | A constant that only `FMA.f16` reads goes into the instruction, and no longer needs an sGPR |

## 4. What it saves
Estimated with the cost model, for one image of 96 x 72 pixels or the usual run of a kernel. The `MOVI`s that are not needed
any more were left out of the trace of the simulator:

| Program | `FMA.f16` only | All `f16` instructions | Integers too |
| :--- | ---: | ---: | ---: |
| `storm` | -27.8% | -28.2% | -28.8% |
| `lagoon` | -17.8% | -18.0% | -18.4% |
| `ball` | -3.1% | -3.3% | -3.7% |
| `blobs` | -1.8% | -3.2% | -4.6% |
| `plasma` | -1.8% | -2.5% | -3.3% |
| `gradient` | 0.0% | 0.0% | -0.9% |
| `julia`, `lattice` and all kernels | 0 to -0.4% | +0.3 to -0.6% | 0 to -0.7% |

- **`FMA.f16` alone gives nearly everything.** The others would need the same rule in more places.
- **The registers that become free are not counted.** They could hold other constants or values.
- **Nothing was measured,** neither on the RTL nor on the board.

## 5. The risk
**The clock.** The value goes into a choice that ends in a register, so it should not be the slowest path, but only a build
can tell. Placements of nearly the same design differ by about 5 MHz, so one build proves little.

## 6. What was not chosen
- **A sub-op in `space`** for each place of the constant. There are three places and three free codes, so it would fit, but
  the register field of the constant would then be unused and need a rule of its own.
- **More fixed constants.** `storm` alone has more different ones than there are free numbers.
- **More sGPRs.** Their numbers end at 191, right in front of the special registers.

## 7. Done when
- `storm` and `lagoon` have no `MOVI` in the loop for a constant that only `FMA.f16` reads, except next to a second constant.
- Random programs agree between the simulator, the RTL and the tree of the compiler.
- Two cores reach 80 MHz as reliably as before, and the board shows the cycles.
