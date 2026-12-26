# Proposal: What the compiler and the kernels can save today

Issue: ISS-068.
Status: proposed. Numbers marked *real* were compiled, simulated and compared. The others are estimates from traces.
They come from the study in `docs/studies/2026-12-25-isa.md`, with ISA 2.1.

**Goal:** fewer cycles without any change to the hardware.

## 1. Recommendation
**Do the changes of the compiler first,** in this order. They help kernels that nobody has written yet. Some kernels are
different on the branch `feat/arrays`, so change the sources after it is merged.

## 2. In the compiler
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
  with a constant on the wrong side could do so, too. Nobody has counted either.

## 3. In the kernels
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
