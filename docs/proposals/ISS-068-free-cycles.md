# Proposal: What the compiler and the kernels can save today

Issue: ISS-068.
Status: built, except for steps 4 to 6 and `join`. Numbers marked *real* were compiled, simulated and compared. The others are estimates from traces.
They come from the study in `docs/studies/2026-12-25-isa.md`, with ISA 2.1.

**Goal:** fewer cycles without any change to the hardware.

## 1. Recommendation
**Do the changes of the compiler first,** in this order. They help kernels that nobody has written yet. Some kernels are
different on the branch `feat/arrays`, so change the sources after it is merged.

## 2. In the compiler
**Steps 1 to 3 are built** (2026-12-25), and gave more than expected. Measured in the simulator with the cost model, against the compiler before them:

| Step | Gain, in % |
| :---: | :--- |
| 1 | `adpcm` -9.0, `spectral` -0.3 |
| 2 | `join` -6.4, `fft` -1.5, `raster` -1.1, `mesh` -0.5, `particles` -0.4 |
| 3 | `cistern` -1.5, at `t` = 8 |

- **No program got slower, and all results are the same.** On the RTL with two cores, no kernel got slower either. Launch 3 of
  `mesh` is 2.2% slower with one core and 2.3% faster with two: it has fewer instructions and the same misses, which overlap
  in another way.
- **Step 2 also takes a uniform factor:** `(x * u) << n` moves the shift into a scalar instruction.
- **Step 3 follows where an `f16` comes from.** `SUB` copies it only if every source is arithmetic, a conversion or a normal
  constant (`_raw_f16` in `lang/machine.py`). What comes from memory, parameters or `f16.bits` still takes `SEL`.
- **Step 4 is dropped.** Since DEC-119 it gives `cistern` 0.09%, and nothing to the others.
- **Step 5 is not exact.** `x + x` may wrap at 32 bits, and then a shift by 23 gives another result. It would be a change of the
  language, so it needs a decision.
- **Step 6 is not done in the compiler.** A store or another thread may come between two equal loads.

The plan was:

| Step | Change | Cycles, in % |
| :---: | :--- | :--- |
| 1 | `(a >> n) + b` becomes one `FMA`. `_fuse_integers` knows only `SHL` now | `adpcm` -5.7, `spectral` -0.4 (*real*) |
| 2 | `MUL` and then `SHL` by constants becomes one `MUL` | `join` -7.0, `fft` -1.4 |
| 3 | A copy of an `f16` is `SUB.f16 x, sr_zero`, with one beat, and not `SEL` with two | `cistern` -1.4 (*real*) |
| 4 | A better choice of constants to load again: the copies behind `EXIT` count as a loop now | `cistern` -0.9 (*real*, before DEC-119) |
| 5 | `(2 * x * y) >> 24` becomes one `FMA` with a shift by 23. Any shift is legal (DEC-095), and the compiler uses only multiples of 8 | `julia` -5 to -6, `mandelbrot` -5.1 |
| 6 | A value in one register for equal loads | `mesh` -1.9 (*real*, as a change of the source) |

- **Step 3 needs a rule.** `SUB.f16` turns a subnormal number into 0 and may change the bits of a NaN. That is right for a
  result of `f16` arithmetic, but not for raw bits.
- **Constants in spare vGPRs** gave `storm` -3.6 and `lagoon` -3.7. With numbers inside of instructions (DEC-119), little of that is left, so it
  is not in the list.
- **Two gaps of DEC-119:** `SEL` with a constant as `rs1` could exchange its sources and invert its predicate, and a comparison
  with a constant on the wrong side could do so, too. There are 8 such places in `cistern` and 2 in `spectral`, too few to be worth it.

## 3. In the kernels
**Built** (2026-12-25), except for `join`. In the simulator, on top of the steps above:

| Kernel | Change | Cycles, in % |
| :--- | :--- | :--- |
| `matmul.pcc` | It says its size, `kernel(8, 8)`, and the compiler does the rest | -26.7 |
| `matmul` and `matmul_tuned` by hand | The row through `sr_warp_id` | -23 and -29 (RTL, two cores) |
| `lattice` and `blobs` by hand | The first sum starts from `sr_zero`, without a `MOVI` | -6.2 and -2.2 (RTL, two cores) |
| `feedback`, `adpcm`, `mesh` | As in the plan below | -2.1, -1.1 and -1.1 |

- **The row is uniform if a kernel says its size** and the width is 8, 16, 32 or 64, because every warp is then inside of one
  row. This is a rule of the compiler and helps every such kernel: `mesh` and `raster` gained without a change.
- **Addresses in loops follow it.** The compiler now splits a sum if a part of it stays the same in the loop, and moves products
  of such parts into the start of a pointer. Without that, `raster` got 2.9% slower.
- **`join` is not changed.** To add up first needs a sum over a warp, which the language does not have.

The plan was:

| Kernel | Change | Cycles, in % |
| :--- | :--- | :--- |
| `matmul`, all versions | Load the row as a scalar, through `sr_warp_id` | -24 to -28 |
| `join` | Add up first, and then one atomic addition | up to -8.2 |
| `lattice` by hand | `sr_zero` instead of a `MOVI` of 0 in the loop | -6.2 |
| `mesh` | Name records that are used twice, compute `y` inside of the `if`, and use `+` for `\|` | -3.8 (*real*) |
| `blobs` by hand | An inline constant instead of a `MOVI` | -2.8 |
| `feedback` | Whole numbers for positions | -2.1 (*real*) |
| `adpcm` | `!= 0` instead of `== 1` | -2.1 (*real*) |

## 4. What it costs
The words of the programs change, so the baseline needs new measurements (ISS-061). Do this before them, as with ISS-058.

## 5. Done when
- Every result is the same as before.
- `just measure` shows no kernel that got slower by more than 1%.
