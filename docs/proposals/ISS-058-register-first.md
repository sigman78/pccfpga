# Proposal: The compiler puts the register of an address first

Issue: ISS-058.
Status: proposed. Tried once and taken out again, only because of the saved measurements.

**Goal:** no `sr_zero` in the addresses of compiled kernels: `LD.b32.lds v0, [v1]` in place of `[sr_zero + v1]`.

## 1. Recommendation
**Do it together with the next change that gives the kernels other instructions,** such as a step of ISS-057. Such a
change needs new measurements on the board anyway, and then this one costs nothing more.

## 2. The problem
An address is `rs1 + rs2 + imm16`. A `shared` array starts at a constant, so the compiler has only one register to add.
It writes `sr_zero` into `rs1` and the register into `rs2`. The text must keep that `sr_zero`, because `[v1]` stands for
the word with the register in `rs1` (DEC-107). The compiled examples have 29 such addresses.

## 3. The change
In `Lowering.value` of `lang/machine.py`, for `LD`, `ST` and `ATOM_ADD`: if the first operand is `sr_zero`, exchange the
first two.

- **The address is the same,** and so is everything that the instruction does.
- **The time should be the same,** because `rs1` and `rs2` have a register port each. In simulation of the RTL,
  `histogram` took the same cycles with one and with two cores. The other programs were not measured.
- **Nothing else changed** in the 34 compiled examples: 29 words had the two fields exchanged, and all others were equal.

**One more change waits for the same measurements.** It came up with arrays that have rows (DEC-110):

- **Declare `codes[][length >> 1]` in `adpcm`.** Its rows are still computed by hand. With the declaration, one shift
  moves in front of the loop's first test, and the program is as long as before.

**Five saved results are already out of date:** `raster` and `spectral` since DEC-111, `particles` since DEC-113, `mesh`
since DEC-114 and `sobel` since DEC-115. `test_the_baseline_is_current` does not look at them. The user decided on
2026-12-25 to measure once, when the changes of ISS-057 and ISS-062 are done (ISS-061). The board then needs a bitstream with 75 MHz (`just bitstream --mhz 75`), like the baseline.

## 4. What it costs
Saved measurements belong to a hash of the words of a program (`tools/measure.py`). These five get another one:

| File | Kernel |
| :--- | :--- |
| `programs/kernels/fft.pcc` | `spectrum` |
| `programs/kernels/histogram.pcc` | `count` |
| `programs/kernels/mesh.pcc` | `tile` |
| `programs/kernels/raster.pcc` | `tile` |
| `programs/kernels/sobel.pcc` | `sobel` |

So `just measure --all` has to run again with `--cores 1` and `--cores 2`, in simulation and on the board, and then
`just measure --page`. Until then, `test_the_baseline_is_current` fails.

## 5. What was not chosen
**The disassembler could write `[v1]` for both words.** That needs no measurement, but then one text stands for two words,
and a listing no longer assembles to the program that it came from (ISA-080).

## 6. Done when
- No compiled example has `[sr_zero + ` in its listing.
- The programs differ from before only in the exchanged fields.
- The new measurements have the same cycles as the old ones, as far as nothing else changed.
