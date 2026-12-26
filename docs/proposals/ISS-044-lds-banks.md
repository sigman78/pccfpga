# Proposal: Serve several lanes of `LDS` per cycle

Issue: ISS-044
Status: step 1 is built (DEC-093, results in section 7). Steps 2 to 4 of section 1 are not decided.

**Goal:** kernels that work in `LDS` stop waiting for one lane after the other, without a lower clock.

## 1. Recommendations
| # | Change | Kernels | Recommendation |
| :---: | :--- | ---: | :--- |
| 1 | 4 banks for `LDS`, so that up to 4 lanes of a beat pass in one cycle | -5.0% | **Build it first** |
| 2 | An `LDS` pipe of its own, so that `LDS` does not wait behind `GLOB` | -5.9% with 1 | **Decide after 1**, with numbers from the board |
| 3 | `GLOB` and `CONST`: all lanes of a beat that use one line pass in one cycle | -1.8% alone | **Not now.** `matmul` gets 6% slower |
| 4 | Hits go ahead of lines that are on their way | 0.7% more than the split alone | **No.** It gains little, and breaks what keeps accesses in order |

*Kernels* is the geometric mean of the cycles of the 12 stress kernels and 5 examples, for one core. The shaders gain
nothing from any of these, because they hardly wait for memory. So a change that costs clock speed makes them slower.

## 2. How this was estimated
- **The model of `just trace cost`** (`tools/trace/replay.py`) replayed all kernels and 5 shaders in a copy that was
  changed for each idea. The copy is not in the repository. Without a change, it gave exactly the cycles of the original,
  which is within 2% of the RTL for every launch.
- **These are estimates of cycles.** No RTL was built, so nothing here says what the changes cost in clock or in LUTs.
- **Two cores were not modeled.** As a rough stand-in, everything ran again with half the bandwidth of the SDRAM.
- **Banks** are 32 bits wide, and `bank = (addr >> 2) % 4`. In each beat of 4 lanes, loads of the same word share a cycle.
  Other lanes that need the same bank take one more cycle each. An `ATOM_ADD` still takes a cycle for each lane.

## 3. Results
Change in cycles. Programs that are not listed gain less than 1% from the first four columns.

| Program | 4 banks | 4 banks, 2 stages more | Split only | Split, 4 banks | 4 banks, 16 `SLOTS` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| bitonic | -31.5% | -29.4% | -1.6% | -32.0% | -37.4% |
| bitonic_shuffle | -13.4% | -12.5% | - | -13.4% | -14.0% |
| sobel | -12.6% | -11.7% | -4.2% | -14.4% | -13.9% |
| raster | -6.7% | -5.2% | -2.2% | -6.6% | -10.5% |
| histogram | -5.9% | -5.5% | -15.5% | -18.4% | -7.0% |
| scan | -5.3% | -3.6% | -2.0% | -5.3% | -5.8% |
| scan_shuffle | -1.1% | +0.1% | - | -1.1% | -3.1% |
| **Mean of the stress kernels** | -7.0% | -5.9% | -2.3% | -8.3% | -8.8% |
| **Mean of all kernels** | -5.0% | -4.0% | -1.6% | -5.9% | -6.8% |
| **Mean of the shaders** | - | +0.1% | - | - | - |
| **All kernels, half the SDRAM** | -4.6% | -3.7% | -2.1% | -6.3% | -6.2% |

- **The lanes are the limit, not the SDRAM.** In `bitonic`, the core is idle for 25% of all cycles while the memory unit
  serves lanes, and for less than 1% while it waits for a line (`docs/targets/ecp5/bottlenecks.md`).
- **4 banks are enough.** 2 banks give -3.4%, and 8 give -5.3%.
- **Longer latency costs a part of the gain.** With 2 more stages for all accesses, `bfs` takes 2.4% more cycles.
- **The split matters most for `histogram` and `sobel`.** With half the SDRAM, `sobel` gains 12.0% from the split alone and
  21.3% from both. In `histogram`, much of the gain probably comes from `ATOM_ADD` in `GLOB`, which holds up everything
  behind it. With two cores `memory_port` adds, and that is already gone (DEC-090). So the board may show less.
- **More `SLOTS`** gain 1.8 points once there are banks. Before, they gained 1% (DEC-088). Worth another look after step 1.

## 4. Step 1: banks in the pipe that exists
All accesses stay in one order, so barriers, faults and the order of accesses in a warp need no new rules.

- **Memory:** four `1024x32` memories instead of one of `4096x32`. That is 2 EBRs each, so 8 as today.
- **Groups:** a step stands for some lanes of one beat instead of one lane. Which lanes conflict depends only on their
  addresses, and all of them have the same `lds_base`. So it can be found when the beat arrives, and be stored with it.
  Choosing a group then takes no comparison of addresses in the `lane` stage.
- **What a step carries:** address and data of 3 more lanes are 138 bits more (14 and 32 for each) in every stage and in
  both queues. The alternative is a second copy of the memory that holds the beats, read again behind the queue. A slot
  is not used again before its instruction is done, so the values are still there. **Try the copy first:** the stages
  up to `act` then stay narrow.
- **Crossbar:** 4 lanes to 4 banks for address, data and byte enables, and back for loads. Both directions probably need a
  register, which is the column with 2 more stages.
- **Checks:** all lanes of a group are checked at once. If one is wrong, the group stores nothing.
- **Results** need no change: they already have a memory for each physical lane, and a group never has lanes of two beats.
- **`ATOM_ADD`** stays at one lane per cycle, with the forwarding of DEC-092. It uses the bank of its word.
- **`GLOB` and `CONST`** stay at one lane per cycle.
- **`LDS_BANKS`** gets its meaning in the RTL. Section 2.6 of `docs/fpga_target_profiles.md` and the notes on ISS-044 in
  the specs change with it.

## 5. Step 2: a pipe for `LDS`, only if step 1 leaves enough to gain
`LDS` and `GLOB` never share an address, so this keeps the order of accesses to each word. It still needs new rules:

- **Finishing:** two units finish instructions, but the registers have one write port, and `done` and the commit port carry
  one memory instruction per cycle. Slots are no longer free in the order in which they were used.
- **Faults:** the first wrong instruction of a warp counts (ARCH-052), but the other unit may find a later one first.

**Hits ahead of misses** (row 4) need more than that. The scoreboard allows results in any order, but it compares only
registers. That a load sees the store before it, in the same warp and at the same address, follows today only from the
order in the memory unit.

## 6. Plan
| Step | Work | Goes on if |
| :---: | :--- | :--- |
| **1. Model** | `LDS_BANKS` in `tools/trace/replay.py` and `spec/costs.yaml` | The numbers above come out again |
| **2. RTL** | Section 4. Tests for conflicts in a beat, stores of bytes into one word, loads of one word by all lanes, additions next to loads, and a wrong address in one lane of a group | Co-simulation passes, and the model is within 2% |
| **3. Clock** | `just bitstream --check` with two cores at 75 MHz, and a control without the change | At least 6 of 8 placements reach every clock (DEC-083) |
| **4. Board** | `just measure --board` before and after, with one core and with two | The stress kernels take at least 4% fewer cycles in the mean, and no program over 3% more |
| **5. Decision** | A `DEC` for the banks, and whether section 5 follows | |

**The clock is the risk.** At a fixed 75 MHz the gain is real if the placements still pass. If the clock had to go down,
4.0% to 5.0% fewer cycles would be lost at 71 to 72 MHz, and the shaders would lose from the first MHz. Two cores already
use 71% of the LUTs, and this logic is needed in each. Small edits have moved the middle placement by 5 MHz
(`docs/targets/ecp5/README.md`), so one synthesis is not enough to judge it.

## 7. Results of step 1
**Cycles** on the board, against the RTL before the change. Negative is faster. The simulation says nearly the same.

| Geometric mean | One core | Two cores |
| :--- | ---: | ---: |
| 12 stress kernels, without `spectral`, which is newer | -6.9% | -6.0% |
| The same without `bitonic` and `bitonic_shuffle` | -3.3% | -2.4% |
| Shaders | 0.0% | -0.2% |

| Kernel | One core | Two cores |
| :--- | ---: | ---: |
| `bitonic` | -31.6% | -30.5% |
| `bitonic_shuffle` | -13.2% | -12.5% |
| `sobel` | -12.5% | -11.0% |
| `raster` | -6.0% | -5.3% |
| `scan` | -5.3% | -5.4% |
| `histogram` | -5.6% | +2.3% |
| `programs/kernels/histogram.pcc` | -5.6% | +1.6% |

- **`histogram` gets a little slower with two cores.** Its numbers are medians of 8 runs with banks and 8 without, because
  single runs differ by up to 8%. The SDRAM is busy for 66% of its time, and opens 2.7 rows for 100 half words, not 2.3.
- **Step 4 of the plan holds:** the stress kernels gain more than 4%, and no program takes over 3% more.
- **`spectral`** takes exactly as many cycles as before in simulation.

**Clock and size** for 75 MHz:

| | Placements that pass | Core, slowest / middle / fastest | LUTs | Flip-flops |
| :--- | ---: | ---: | ---: | ---: |
| Two cores, without banks | 8 of 8 | 76.8 / 80.3 / 82.7 MHz | 58,748 | 27,035 |
| Two cores, first version | 5 of 8 | 73.3 / 76.9 / 80.3 MHz | 64,283 | 28,907 |
| Two cores, trimmed, the same cycles | 13 of 16 | 74.3 / 77.1 / 81.1 MHz | 62,899 | 28,645 |
| One core, without banks | 7 of 8 | 73.8 / 82.0 / 88.5 MHz | 30,274 | 14,412 |
| One core, trimmed | 2 of 8 | 69.0 / 72.1 / 78.2 MHz | 32,514 | 15,217 |

The trimmed version passes the gate of step 3 with two cores, which is the default, but not with one. There, the slowest
path of 5 placements is from `memory.pending` to `memory.taken`. The board ran all programs right with one core and with
two, with placements that reach every clock.
