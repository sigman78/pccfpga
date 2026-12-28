# Proposal: Smaller lanes, with work moved to free multipliers

Issue: ISS-077.
Status: put off by the user on 2026-12-28, and **not proved**. From the review of the hardware on that day.

## What it would bring

The core uses 48 of 156 multipliers, but 84% of the LUTs. A prototype moves work from LUTs to multipliers. Yosys then counts
62,006 LUTs in place of 67,282 for the whole chip, 5,276 or 7.8% fewer. nextpnr reports 70,278 for the design of today.

| Change | Where | LUTs per lane | Notes |
| :--- | :--- | ---: | :--- |
| `SHL` and `SHR` in the multiplier | `execute_lane.sv`, `multiply_add.sv`, `decode_unit.sv` | -368 | `SHL` is `a * 2^b`, and `SHR` is `(a * 2^(31-b)) >> 31`. The power of 2 exists for `FTOI` |
| One multiplier per channel for `PACK.f16.put8` | `f16_to_byte.sv` | -218 | `mantissa * (255 << k)`, for a subtraction and a shifter. 24 more multipliers |
| Leading zeros in groups of 4 bits | `f16_fma.sv` | 0 | For the clock: 12% less delay in the model of ABC |
| One adder for sum and difference | `f16_fma.sv` | -21 | Only together with the row above |

A second prototype gives three small memories of the core a better shape. Each memory cell of the ECP5 has 16 words of 4 bits, and
these leave most of a cell empty. All three together save about 1,200 LUTs per core and need 1,215 more flip-flops.

| Change | Where | LUTs per core |
| :--- | :--- | ---: |
| `extra_even` and `extra_odd` with as many rows as are used, in registers | `gpu_core.sv:465` | -339 |
| Four predicates in one word, with a fourth copy to merge writes | `gpu_core.sv:376` | -421 |
| `SHFL` keeps its warp in registers. Place it alone, it brings many flip-flops near the lanes | `shuffle.sv:29` | -470 |

The two prototypes were never built together.

## What is known

- The first prototype passed 105 tests of the core and 28 of the unit, with the same cycles in 8 runs.
- Its netlist was counted a second time, with the same result.
- The second one passed the tests of the core for three targets, and 18 programs took the same cycles on two cores.

## What is not proved

- **The clock.** Nothing was placed. More multipliers need longer wires, so the core could also get slower.
- **The board.** Neither prototype ran on it.
- **The whole test suite**, and the profiles other than that of the ULX3S.

## If it is built

1. Place each change alone with 8 seeds, and keep only what does not cost clock.
2. Count shifts as integer work in the counters, or renew the baseline: they would now count as multiplications.
3. The free LUTs could go to `f16` comparisons in one beat (ISS-067), which were left out for lack of room.
