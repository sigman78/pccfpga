# Proposal: Measure where the cycles go

Issue: ISS-046
Status: approved as DEC-085. The steps of section 4 are done one after the other. Steps 1 to 6 are done.

**Goal:** for any kernel, say which instruction, which block and which limit costs how many cycles, with numbers from the
RTL. Then make the estimates of the trace tools agree with them.

## 1. What we have, and what is missing
| We have | It cannot say |
| :--- | :--- |
| `tools/study_timing.py`: 16 hand-written cases and 3 loops on the RTL | How the other opcodes and types behave. Its memory answers after 1 cycle. It measures how much longer a launch takes, so it cannot tell the parts of a delay apart |
| `spent_*` in `tb/shader_tb.sv`: 7 sums for a launch | Which instruction or warp it was. Each cycle counts only for the first reason that fits |
| `just trace cost`: an estimate for each instruction | Whether it is right for a real kernel. It was compared with the RTL on the 3 loops only: -9% to +18% |
| `rtl.jsonl`, the trace of the RTL | When anything happened. It has no times |

## 2. What to measure
Three numbers describe an instruction, and they need different experiments:

- **Occupancy:** beats in which nothing else can start.
- **Latency:** cycles from the last beat until the result can be used.
- **Fetch interval:** cycles until the same warp can issue again, even if it waits for no result.

For the core as a whole, every cycle without a beat gets one reason, and a pc and warp that it belongs to.

## 3. What to look for
The measurements that exist, and the RTL, already suggest these limits. The study has to confirm or refute each one:

| # | Suspect | Why |
| :---: | :--- | :--- |
| 1 | **Only 4 memory instructions at a time** (`SLOTS`) | With 8 warps, a scalar load that hits takes 5.5 cycles. That is the latency of 22 cycles divided by 4 |
| 2 | **One lane per cycle in the memory unit** (ISS-044) | With 8 warps, a vector load that hits takes 8 cycles with 4 physical lanes and 8.75 with 2. More lanes do not help |
| 3 | **Stores are not merged** | 8 lanes that store one line send 8 requests, or 16 halves. That is at least 12 cycles of the core for 32 bytes |
| 4 | **A miss blocks the accesses behind it** | It sends its 8 requests one by one, and its line is copied before the first word can be used |
| 5 | **Fetch with few warps** | One warp gets an instruction every 6 cycles at best, even if none depends on another |
| 6 | **`hold`** | Memory results wait up to 8 cycles for a gap, and then stop the pipeline |
| 7 | **`ATOM_ADD`** | Accesses behind it wait until the sum is stored, for each lane again |
| 8 | **The display** | It goes first and takes about 9% of the 200 MB/s. It asks for whole lines, so a load may wait much longer than usual |
| 9 | **Only 4 instructions of a warp in the scoreboard** (`ENTRIES`) | Found in step 1. In `histogram`, a load waits 160 cycles because the `ATOM_ADD` 4 instructions before it is not done. With 8 entries `sobel` takes 8% fewer cycles, but `histogram`, `matmul` and `mandelbrot` gain nothing |
| 10 | **A line is copied before its lanes are served** | Found in step 3, see below |
| 11 | **A store waits for a gap in the pipeline** | Found in step 4. It writes no register, but it needs the write port for one cycle to say that it is done, and so it causes `hold` |
| 12 | **A result comes 10 cycles after the last beat** | Found in step 4. If few warps can run, they all wait for arithmetic |

### What step 3 says
The numbers are in `docs/targets/ecp5/memory.md`, for 8 warps that only access memory. Whether real kernels meet these
limits is the question of steps 4 and 5.

| # | Verdict |
| :---: | :--- |
| 1 | **Confirmed** for loads that hit and use 4 lanes or fewer: 5.5 to 6.8 cycles each, a quarter of the latency |
| 2, 10 | **Confirmed.** 8 lanes that hit take 8 cycles. If they miss, the memory unit copies the line for 8 cycles and then serves the lanes for 8 more. That is 16 of the 17.2 cycles, while the SDRAM is idle for 22% of the time |
| 3 | **Refuted** for words: 8 stores to one line move 174 MB/s and the SDRAM is almost never idle, so merged stores would need the same time there. Stores of bytes do waste half of each transfer |
| 4 | **Partly.** The 8 requests of a miss go out while the memory unit works on older accesses, so the copy is what counts. If the 8 lanes need 8 different lines, the SDRAM is the limit: it moves 256 bytes to deliver 32, in 100 cycles |
| 5, 6, 9 | Not part of step 3 |
| 7 | **Confirmed.** 56 cycles for 8 lanes, in `LDS` too, and everything behind it waits |
| 8 | **Confirmed.** What the SDRAM limits takes about 11% longer. A single load may wait 550 cycles instead of 59, because the display reads a whole line of the image at once |

### What step 4 says
The numbers are in `docs/targets/ecp5/bottlenecks.md`, for the 15 kernels and the 6 shaders on the whole shader unit.
They are shares of all cycles. They say where time was lost, and step 5 has to show what a change would win.

| # | Verdict for real kernels |
| :---: | :--- |
| 1, 2 | **The largest loss.** Memory instructions wait for one of the 4 `SLOTS`: 76% of `histogram-1`, and 27% to 37% of `bitonic`, `matmul-1`, `matmul_tuned-1` and `raster-2`. In these four the memory unit serves one lane after the other for half of that time or more, so more slots alone may not help |
| 3 | **Refuted as a gain.** While the display is dark, a full queue of stores costs 1% at most. With an image it is up to 9% (`gradient` shader), but in step 3 the SDRAM moved data for 86% of such a time, and a merged word still has two halves. So merging can win about 1% there. Only the byte stores of `histogram-2` have fewer halves if merged. What stores really cost is one cycle for each lane (2), and `hold` (11) |
| 4, 10 | **Small.** Waiting for a line and its copy costs 21% in `histogram-2`, and 13% or less in all others |
| 5 | **Small.** 11% in `scan`, 9% in `bitonic`, 6% or less in all others |
| 6, 11 | **The main limit of the shaders** apart from their own work: `hold` takes 12% of the `gradient` shader and 2% to 4% of four others. Nearly all of it comes from their `ST` |
| 7 | **Large where it is used:** 52% of `histogram-1`, 11% to 16% of `bfs` and `raster-1` |
| 8 | **Confirmed.** `matmul` takes 10% longer while the display shows an image, `sobel` 7%, and five of the six shaders 3% or less |
| 9 | **Not visible here.** A full scoreboard is almost never what the next instruction waited for. But with 8 entries `sobel` was 8% faster in step 1, because more warps then have something to run. Only step 5 can judge this one |
| 12 | **Large with few warps or long chains:** 38% of `raster-1`, 19% to 25% of `bfs`, 21% of `sad`, 17% of `sphere_trace` |

- **Shaders are different:** five of the six keep the lanes busy for 89% to 98% of the time. Only fewer or shorter
  instructions, or a faster clock, make them much faster.
- **The estimates** of `just trace cost` were within 10% for 9 of 31 launches. The others were 11% to 80% too low
  (before step 6).

### What step 5 says
The numbers were in `docs/targets/ecp5/limits.md`, which now describes the core after DEC-088: cycles of a copy of the core in which one limit is relaxed, with the
result of every kernel checked. This is the ranked list, by what we get for the work:

| Rank | Change | Stress kernels | Examples | Shaders | Work, as a guess | Issue |
| :---: | :--- | ---: | ---: | ---: | :--- | :--- |
| 1 | A store needs no gap (11) | -1% | - | **-4%** | Small | ISS-048 |
| 2 | 8 `SLOTS` (1) | -5% | -6% | -1% | Small | ISS-047 |
| 3 | All lanes of a line at once (2, 3) | -6% | -7% | - | Large: 8 banks for the cache and `LDS`, and a crossbar | ISS-044 |
| 4 | Faster `ATOM_ADD` (7) | -8%, all from `histogram` and `bfs` | - | - | Medium | ISS-049 |
| - | A faster SDRAM (3, 4, 8) | -2% | -3% | - | Not studied. Twice as fast was only a test | |
| - | 8 `ENTRIES` (9) | -1% | - | - | | |
| - | A line copied at once (10) | - | - | - | | |

- **The first two are first because they are cheap**, and because only the first one helps the shaders. Together: -6%, -6%
  and -3%.
- **2 and 3 need each other** in `bitonic`: -3% and -14% alone, but -37% together. In `matmul` they do not add up:
  -13% each, and -9% to -14% together, depending on how its warps line up. Then a load that misses is the limit,
  because all accesses behind it wait.
- **Step 4 could not predict this.** Only 9% of the cycles of `sad` were charged to `SLOTS`, but 8 of them save 24%.
  Its warps then wait for arithmetic in 2,300 cycles instead of 18,200, because others have something to run.
- **Merging stores is refuted:** even an SDRAM that is twice as fast saves 2% for the shaders with an image on the display,
  and 6% for the one that stores most. Merging alone can only win less.
- **Longer latency costs little** (12): results that come one cycle later cost about 1% in the mean, and 4% at most. So one
  more pipeline stage pays off if it makes the clock faster than that. This is a hint for step 7.

### What step 6 says
`just trace cost` now replays a trace on a model that follows the stages of the RTL (`tools/trace/replay.py`). The
errors are in the last column of `docs/targets/ecp5/bottlenecks.md`.

- **Every launch is within 2%** of the RTL, 31 of 31. The goal was 10%. The shaders are within 0.1%.
- **Nothing was fitted to these kernels.** The times come from the RTL, the clocks of the SDRAM and steps 2 and 3. With a
  memory that always takes the same time, each beat of 8 test programs is in the same cycle as in the RTL, for 2 and 4 lanes and for 1, 3
  and 8 warps.
- **It predicts changes of the core.** For 12 changes from step 5 and 20 programs, it differs from the changed RTL by
  0.5 points in the mean. The largest differences are with *lines*: 6 points for `matmul` and 4 for `gradient_blocks`.
- **What was missing,** the largest first: one lane at a time in the memory unit and its 4 `SLOTS`, the lines and their
  copies, `hold`, and fetching. The old model also missed beats: `rs3` needs an extra one if `rs1` and `rs2` are the
  same vGPR, and for a scalar instruction with three sGPRs. That was 5% of the `lattice` shader.
- **Why a cycle was idle** is less exact than how many were: a kind may differ from the counters by up to 9 points of
  all cycles (`matmul`), because the two have different rules for a warp that waited for several things.
- **What is left** is the SDRAM. 22 of the 24 kinds of accesses in `docs/targets/ecp5/memory.md` are within 2.5%, but if
  every lane needs another row, loads are 3.5% too slow and stores 5% too fast. The display is not in the model.
- `tests/test_replay.py` checks the model against the pages of the study. They now describe the core after DEC-088.
  Two costs had to change, and every launch is still within 2%. Loops that only wait for the SDRAM are up to 7% off.

## 4. Plan
Each step gives a result of its own, so we can stop after any of them.

| Step | Work | Result |
| :---: | :--- | :--- |
| **1. Times** | A probe in `tb/`, connected to the inside of the core, writes when each instruction enters, issues, has its first and last beat, is done and writes. For memory also: first lane, first request, last answer. The design itself does not change | Every kernel of the co-simulation gives a trace with real times |
| **2. Instruction table** | Cases made from `spec/isa.yaml`: all 33 instructions with each type, scalar and vector, 2 and 4 physical lanes, 1 and 8 warps | A generated table of occupancy, latency and fetch interval. It replaces the hand-written cases and fails if `spec/costs.yaml` differs |
| **3. Memory** | First the core alone, with memory of 1 to 100 cycles: this separates the memory unit from what is behind it. Then the shader unit with its SDRAM model, with and without the display. Load, store and `ATOM_ADD`; `GLOB`, `CONST` and `LDS`; 1 to 8 lanes; hit, miss, same line, other row | Latency and bytes per cycle for each kind of access, and which queue is full at the limit |
| **4. Bottlenecks** | The probe also gives each idle cycle its reason: no warp resident, fetch, branch, register, barrier, `SLOTS`, `hold`. The memory path gets the same: tag, request, bus, SDRAM row, refresh, display. Run the 15 example and stress kernels and the 6 shaders | One page for each kernel: which block, which instructions, how many cycles |
| **5. Proof** | For each large suspect, relax that one limit in simulation and run the kernels again. A reason in step 4 only shows where a cycle was lost, and this shows what we would gain | A ranked list: gain in cycles for each kernel. `SLOTS` has to become a parameter for this |
| **6. Better estimates** | Compare `just trace cost` with the RTL for all kernels. Then add what is missing to the model, the largest error first | A stated error for each kernel, checked by a test |
| **7. Clock** | For the best candidates of step 5 only: `just bitstream --check`, because more cycles saved can cost MHz. The scripts that found the paths of DEC-083 and DEC-084 go into `tools/` | Gain in images per second, not only in cycles |

**On the board:** at the end, run the kernels and the shaders there, to see that the SDRAM model is right. The probes of
the simulation do not exist there. Performance counters in the hardware take their place (DEC-086), and `just measure`
compares both.

**Done on 2026-12-23** (`docs/targets/ecp5/counters.md`): all 15 kernels and 6 shaders gave the right results on the
board, and 18 images of the shaders at full size were those of the simulator. The board and the simulation differ by less
than 1% of the cycles, as two runs on the board do, so the model of the SDRAM is right for these kernels, with a dark
display. The memory cases of step 3 did not run there. The floorplan (DEC-083) and the 7th stage (DEC-084) work on the
board.

## 5. Limits of the study
- **Hardware:** the shader unit with 4 lanes at 75 MHz comes first, because that is what runs. `ecp5_85f` with 2 lanes gets
  steps 1 and 2. `reference` stays a guess, because it has no board.
- **No repairs:** what we find becomes an issue with its numbers. Changes to the core come after the ranking.
- **Not now:** a second core, 8 physical lanes, textures.

## 6. Settled with the approval
- **Times go into the trace**, as an optional field `cycles` of a record. This extends SIM-013. `diff` ignores it, and the
  simulator never writes it.
- **Estimates must be within 10%** of the RTL for each kernel. If one part of the model costs more work than it is worth,
  the study says so and stops there.
- **The board is used once**, after step 5 and with a lease. It is also the first run there of the floorplan (DEC-083) and
  of the 7th stage (DEC-084).
