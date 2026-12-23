# Proposal: Timing of scalar, branch and `EXEC` instructions

Issue: ISS-037
Status: accepted as recommended (DEC-077). The numbers below are from milestone M3, a core with Stage 0 and 2
execute stages. The full core has 6, so its latencies are longer: `spec/costs.yaml` has them, and
`uv run python -m tools.study_instructions` measures them. The parameters `SCALAR_BEATS` and `EARLY_JUMP` are gone.

## 1. Recommendations
| # | Question | Evidence | Recommendation |
| :---: | :--- | :--- | :--- |
| 1 | How long does a scalar instruction occupy the pipeline? | 1 cycle works in the RTL and does not lower the clock. With 4 cycles, kernels would take 32% longer (estimate) | **1 cycle** |
| 2 | How long does a warp wait at a branch with a condition? | 11 cycles from one branch to the next instruction. 8 warps hide most of it: 3 cycles less would save 1% (estimate) | **Leave it** |
| 3 | Does `BRA` without a condition wait too? | Decode can resolve it, so the warp loses nothing. It costs about 170 LUTs and no clock speed | **Resolve it in decode** |
| 4 | Do `SAVEXEC` and `SETEXEC` pause fetch always, or only with a target? | Always pausing costs 0.3% in the mean and 3% in `bfs` (estimate) | **Always.** It is simpler, and M4 can still change it |
| 5 | Update `spec/costs.yaml`? | The guesses are too low. See section 4 | **Yes**, once 1 to 4 are decided |

The core is built this way now, except for point 4, which needs Stage 1. Points 1 and 3 are module parameters of
`rtl/gpu_core.sv` (`SCALAR_BEATS`, `EARLY_JUMP`), so another answer is a small change.

## 2. How this was measured
- **Cycles** are counted on the RTL in co-simulation, target `ecp5_85f`: `uv run python -m tools.study_timing`.
- **Clock** comes from Yosys and nextpnr for the ULX3S, with 8 placements each: `just synth`, or for a variant
  `just synth --set SCALAR_BEATS=4 --name scalar4`. LUTs are those of the core alone.
- **Every variant is correct:** each passed the random programs and the tests for dependencies and memory in
  co-simulation.
- **Estimates** use the traces of the 15 kernels and the cost model of SIM-014, with the measured latencies. The
  RTL has only Stage 0, so it cannot run these kernels yet. On loops that both can run, the model was within 7%
  of the RTL. It is up to 36% too slow on a loop with `BRA`, because it lets every branch wait.
- **Assumed:** instructions that do not exist in the RTL yet are at least as slow as the ALU. Memory costs are
  still guesses.

## 3. Results
Cycles that one more instruction adds to a launch:

| Instruction | 1 warp | 8 warps together |
| :--- | ---: | ---: |
| Scalar, independent | 4 | 8 |
| Scalar, needs the one before | 6 | 8 |
| Vector, independent | 4 | 32 |
| Vector, needs the one before | 9 | 32 |
| `BRA` with a condition, taken or not | 11 | 11 |
| `BRA` without a condition | 4 | 8 |

With 8 warps the pipeline is full: 8 scalar instructions take 8 cycles, and 8 vector ones take 32. One warp alone
gets an instruction every 4 cycles at best, because it has only one between fetch and decode.

| Variant | Clock, median (range) | LUTs | Loop with 4 vector and 3 scalar, 8 warps |
| :--- | ---: | ---: | ---: |
| **As built** | 91 MHz (87 to 95) | 6,386 | 6,600 cycles |
| Scalar instructions take 4 cycles | 90 MHz (87 to 94) | 6,298 | 9,625 cycles |
| `BRA` waits like a branch with a condition | 89 MHz (86 to 93) | 6,218 | 6,600 cycles |
| 2 scoreboard entries for each warp | 96 MHz (90 to 100) | 5,288 | 6,601 cycles |
| 8 scoreboard entries for each warp | 81 MHz (75 to 85) | 7,503 | 6,600 cycles |

Differences of 1 or 2 MHz are noise between placements. The first two variants are not faster in clock, so they
gain nothing.

**Scoreboard depth** is not part of ISS-037, but worth knowing. 4 entries were planned. 2 entries are about 6%
faster in clock, and slow down only launches with few warps, by up to 25%. M4 decides it better, because loads
that wait for memory will hold entries much longer.

Estimated time of the 15 kernels, relative to the core as built:

| | Scalar takes 4 cycles | `EXEC` always pauses | ALU 2 cycles faster | Branches 3 cycles faster |
| :--- | ---: | ---: | ---: | ---: |
| Mean | 1.32 | 1.00 | 0.99 | 0.99 |
| Largest change | 2.03 (`scan`) | 1.03 (`bfs`) | 0.96 (`bfs`) | 0.96 (`bfs`) |

So extra hardware for shorter latencies, such as forwarding, is not worth it with 8 warps.

## 4. New values for `spec/costs.yaml`
| Cost | Guess | Measured | |
| :--- | ---: | ---: | :--- |
| `scalar` | 1 | 1 | |
| `alu` | 2 | 5 | |
| `multiply` | 5 | 5 | `MUL` only. `FMA` comes with M5 |
| `branch` | 3 | 10 | with a condition |
| `third_vgpr` | 1 | 2 | 1 on `reference`. See below |
| `exec` | 2 | 5 or 10 | depends on point 4 |

- **A third vGPR costs more than assumed.** Four beats need 12 reads, and two ports deliver 10 in 5 cycles. So a
  vector instruction with three different vGPRs takes 6 cycles on `ecp5_85f`, not 5. In Stage 0 only stores can
  need this. `FMA` will be the important case.
- **The effect is small:** with these values the estimates rise by 3% in the mean, and by 18% in `bfs`.

## 5. What was unproven, and is now built
`SAVEXEC` and `SETEXEC` with a target branch on the `EXEC` that they compute. They resolve in the same stage as
`BRA.z`, as expected, and a warp waits 12 cycles at each of the three.
