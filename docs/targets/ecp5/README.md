# ECP5-85F reference

What the RTL needs to know about the device of the target `ecp5_85f`. `spec/targets.yaml` has the target
itself, and `docs/fpga_target_profiles.md` explains it. No rule here is a requirement: this page collects
facts with their source.

| Mark | Source |
| :--- | :--- |
| **[D]** | Lattice document, listed at the end. The PDFs are not in this repository, because Lattice owns them |
| **[T]** | Timing or device data of Project Trellis, as shipped with the tools in `.tools/` |
| **[M]** | Measured on 2026-12-23 with those tools: Yosys 0.72+113 and nextpnr-0.11.1-228 |

The cycles of every instruction are in `docs/targets/ecp5/instructions.md`, and those of every kind of
memory access in `docs/targets/ecp5/memory.md`. What real kernels wait for is in
`docs/targets/ecp5/bottlenecks.md`, and what they would gain from other limits in
`docs/targets/ecp5/limits.md`.

## Resources
| Resource | LFE5U-85F | One core with 4 lanes ([below](#size-and-speed-of-the-core)) |
| :--- | ---: | :--- |
| 4-input LUTs **[T]** | 83,640 | 31,420 |
| Flip-flops **[T]** | 83,640 | 14,542 |
| EBR blocks of 18 Kbit **[D]** **[T]** | 208 | 54 |
| `18x18` multipliers **[D]** **[T]** | 156 | 24 |
| 54-bit ALUs in the DSP slices **[T]** | 78 | |
| PLLs **[D]** **[T]** | 4 | |

The core voltage is 1.1 V **[D]**. Speed grades are 6, 7 and 8, and 8 is the fastest. The LFE5UM-85F has the
same logic plus transceivers, but nextpnr needs a different option for it (`--um-85k` instead of `--85k`).

## Block RAM (EBR)
- **Shapes [D]:** `16384x1`, `8192x2`, `4096x4`, `2048x9`, `1024x18`, and `512x36` only in pseudo dual-port mode,
  with one write port and one read port. That mode suits register files.
- **Byte enables [D]:** only at 18 and 36 bits of width. A write of one `f16` half uses two of them.
- **Reads are synchronous [D].** Address and data are always registered at the input. The output register is
  optional.
- **Contents [D]** can be loaded with the bitstream, for ROMs. Reset clears only the output, not the contents.

Blocks that Yosys used, with one write and one read port **[M]**:

| Memory | EBRs | Used for in `ecp5_85f` |
| :--- | ---: | :--- |
| `512x32`, 4 byte enables | 1 | One copy of the sGPRs. Also one copy of the vGPRs of one physical lane, for the even or the odd beats (1 lane of the warp x 512) |
| `1024x32`, 4 byte enables | 2 | Each of the 4 banks of `LDS` |
| `2048x32`, 4 byte enables | 4 | The cache: 2 ways of 2 KB for `GLOB`, and 2 KB for `CONST` (DEC-105). A quarter is unused |
| `2048x64` | 8 | Instruction memory (DEC-132) |

Together: 16 for vGPRs (4 physical lanes, 2 copies, even and odd beats), 2 for sGPRs, 8 for `LDS`, 4 for
the cache and 8 for instructions. The tables of the `SFU` take the other 16 of the 54, 4 for each physical lane (DEC-100).

### Write block RAM like this
```systemverilog
(* no_rw_check *) logic [31:0] mem [512];
always_ff @(posedge clk) begin
  if (we)
    for (int b = 0; b < 4; b++)
      if (be[b]) mem[waddr][b*8 +: 8] <= wdata[b*8 +: 8];
  rdata <= mem[raddr];
end
```

- **`(* no_rw_check *)` matters.** Without it, Yosys adds logic so that a read of the address being written
  returns the old value. For this `512x32` memory that is 60 LUTs and 81 flip-flops instead of 4 LUTs and
  none **[M]**. With it, such a read returns an undefined value, so the scoreboard must prevent it or the
  result must be unused.
- **The output register is not used automatically.** Yosys left it off (`REGMODE` = `NOREG`) and put a
  following register into 32 flip-flops **[M]**. `REG_RAM_OUTREG = 1` therefore needs the primitive `DP16KD` or
  `PDPW16KD` written out. Otherwise it is a normal register after a slow path.

| Clock to data output, slowest pin **[T]** | Grade 6 | Grade 8 |
| :--- | ---: | ---: |
| Without the output register | 5.8 ns | 4.3 ns |
| With the output register | 1.0 ns | 0.7 ns |

At 75 MHz a cycle has 13.3 ns, so without the output register a grade 6 device has about 7.5 ns left for
routing and logic.

## Small memories in LUTs
An asynchronous read needs LUT memory, because an EBR cannot do it. A `16x32` memory with one write and one
read port takes 8 `TRELLIS_DPR16X4` **[M]**. The device has room for 669 Kbit in total **[D]**. This suits short
queues, but not register files.

## Multipliers
- **A DSP block [D]** does one `36x36`, four `18x18` or eight `9x9` multiplications. Each slice has two `18x18`
  multipliers, optional pre-adders and a 54-bit adder with accumulator. That adder is narrower than the 65-bit
  sum that `FMA` had in version 1, so the top part needs LUTs or a second slice.
- **Yosys** maps `32x32` and `33x33` signed products to 4 multipliers plus about 55 carry cells, and `18x18` and
  `11x11` (an `f16` mantissa) to 1 **[M]**.
- **Pipeline registers are not moved into the DSP.** The registers around the product stayed in flip-flops
  **[M]**. For a fast `FMA`, write out `MULT18X18D` and set its register options.

| `MULT18X18D`, grade 6 **[T]** | Delay to the product |
| :--- | ---: |
| No registers | 3.9 ns |
| Input registers only | 3.9 ns after the clock |
| Pipeline register | 1.3 ns after the clock |
| Output register | 0.7 ns after the clock |

## Speed of small designs
One run each with nextpnr, grade 6, package CABGA381, seed 1, each design alone on the device **[M]**. A full core
will be slower, and another seed changes the numbers.

| Design | Maximum clock |
| :--- | ---: |
| `512x32` EBR, then a register | 146 MHz |
| `18x18` product with 2 registers after it | 142 MHz |
| `512x32` EBR, then a 32-bit adder | 112 MHz |
| `32x32` product with 3 registers after it, inferred | 81 MHz |

The last row is inside the target range of 60 to 90 MHz, but with little room. An inferred `FMA`
multiplier would limit the clock.

## Size and speed of the core
The whole core of version 1, with 8 warps, caches and `LDS` **[M]**. The first two columns are `rtl/gpu_core.sv` placed
and routed alone between registers, which are not counted (`just synth`, and `--set PHYS_LANES=2 --name lanes2`). The
third is everything on the board (`just bitstream --seeds 16`), with the floorplan below, before it had performance
counters.

| | 2 lanes | 4 lanes (`ecp5_85f`) | Shader unit, 4 lanes |
| :--- | ---: | ---: | ---: |
| Clock of the core, all seeds | 78.0 to 88.9 MHz | 73.1 to 87.8 MHz | 76.5 to 86.4 MHz |
| Median | 85.3 MHz | 84.1 MHz | 82.2 MHz |
| LUTs, with those for carries and LUT memory | 16,109 (19%) | 25,786 (31%) | 28,521 (34%) |
| Flip-flops | 7,767 (9%) | 11,589 (14%) | 13,500 (16%) |
| EBRs | 36 (17%) | 40 (19%) | 43 (21%) |
| `18x18` multipliers | 12 (8%) | 24 (15%) | 24 (15%) |

- **Today the core alone** (`just synth --seeds 6`, 2026-12-24) has 31,420 LUTs (38%), 14,542 flip-flops, 50 EBRs and 24
  multipliers, and reaches 74.7 to 82.8 MHz, with a median of 77.4.
- **The board runs at 80 MHz (DEC-109),** and ran at 75 MHz before. The figures for 75 MHz below are from then, with the
  default options of the placer. Before the counters, all 16 placements of the shader unit reached every clock. After a change to the RTL, `just bitstream --check` places it with 8 seeds and fails if fewer than 6 of them do.
- **With the performance counters** (DEC-086), 7 of 8 placements reach every clock, and the core reaches 73.9 / 79.0 /
  85.0 MHz. They take 1,400 LUTs, 640 flip-flops and 1 EBR. `just bitstream --no-counters` leaves them out.
- **One synthesis says little about a small change.** The same unit without counters (`--no-counters`) reached 72.1 /
  76.5 / 80.4 MHz, and only 5 of 8 placements were fast enough. Before the counters were in the source, it was 76.5 /
  82.2 / 86.4. Both have the same flip-flops, and 150 of 28,500 LUTs differ. Five versions of the counters and of the
  branch logic had middles from 73.7 to 79.0 MHz. So a difference of 5 MHz between two versions can be chance, however
  many seeds it has. So any change to the RTL may need a second look at this check.
- **Before DEC-089, 80 MHz was not reliable.** With `--mhz 80`, 4 of 8 placements reach every clock (core 73.6 / 80.1 / 82.4
  MHz), and with `--mhz 83.3` none does (73.4 / 77.1 / 80.4). A higher goal did not make the placements faster.
- **Since DEC-088 and DEC-089,** all 8 placements reach every clock, for 75 MHz (core 78.0 / 80.9 / 84.9) and for 80
  MHz (81.9 / 85.2 / 87.7). The unit has 29,908 LUTs, 14,179 flip-flops and 44 EBRs, with the counters. Without the
  counters, which is another synthesis, all 8 do as well (76.8 / 86.1 / 88.3 for 75 MHz).
- **With banks in `LDS` (DEC-093),** 13 of 16 placements of two cores, the default, reach every clock for 75 MHz (core
  74.3 / 77.1 / 81.1). They need 62,899 LUTs (75%), 28,645 flip-flops, 85 EBRs and 48 multipliers.
- **One core with banks is not reliable at 75 MHz.** Only 2 of 8 placements reach it (69.0 / 72.1 / 78.2), with 32,514
  LUTs, 15,217 flip-flops and 44 EBRs. The slowest path of 5 of them is from `memory.pending` to `memory.taken`. Use
  `just bitstream --mhz 75 --cores 1`, which keeps the best placement, and see that it reaches every clock.
- **Before the banks, two cores (DEC-090) were nearly as fast as one.** For 75 MHz, all 8 placements reached every clock
  (core 76.8 / 80.3 / 82.7). They needed 58,748 LUTs (71%), 27,035 flip-flops, 85 EBRs and 48 multipliers. With the same
  source, 7 of 8 of a single core do (73.8 / 82.0 / 88.5), with 30,274 LUTs, 14,412 flip-flops and 44 EBRs. Before
  additions in `LDS` could overlap (DEC-092), it was 7 of 8 with two cores (75.0 / 82.1 / 86.4) and 8 of 8 with one
  (75.8 / 82.5 / 84.9). In 4 of the 8 placements with one core, the slowest path was from `memory.pending` to
  `memory.taken`, and it was in 1 of 8 before. For 80 MHz, 6 of 8 did with two
  (75.8 / 81.4 / 85.2) in an earlier version, and without the counters all 8 for 75 MHz (78.2 / 79.8 / 81.4). The board
  ran all kernels and shaders with two cores at both clocks. The vGPRs of the second core need fixed places, too: when
  the placer chose them, 2 of 6 placements were fast enough.
- **With version 2 of the ISA (DEC-094),** the unit with two cores needs 60,580 LUTs (72%), 28,417 flip-flops, 85 EBRs and
  40 multipliers. All 8 placements reach every clock for 75 MHz (core 76.0 / 79.0 / 83.1). Version 1, placed again on the same
  day with the same 8 seeds, reached 75.2 / 79.5 / 81.1. With one core, 3 of 4 placements reach 75 MHz (72.4 / 75.7 /
  76.2), with 31,243 LUTs, 15,103 flip-flops, 44 EBRs and 20 multipliers. All figures above this point are from version 1.
- **With two `f16` units and two `SFU` lookups in a lane (DEC-100),** the unit with two cores needs 69,283 LUTs (83%), 32,409
  flip-flops, 101 EBRs and 48 multipliers. Of 8 placements, 7 reach every clock for 75 MHz (core 79.7 / 80.4 / 81.5), and the
  router did not finish the eighth in 45 minutes. Each takes 13 to 14 minutes with 8 side by side, and 6 to 7 before. With one core, only 1
  of 4 placements reaches 75 MHz (67.2 / 70.7 / 75.4), with 35,411 LUTs, 17,099 flip-flops, 52 EBRs and 24 multipliers.
  Of the 8,700 more LUTs with two cores, the second `f16` units take about 5,400, and the `SFU` 1,800.
- **With the counter of refetched lines (DEC-101),** the unit with two cores needs 70,212 LUTs (84%), 32,479 flip-flops, 101
  EBRs and 48 multipliers. All 8 placements reach every clock for 75 MHz (core 76.1 / 79.5 / 80.6). With one core, 3 of 8 do
  (68.1 / 73.2 / 76.7), with 35,918 LUTs, 17,134 flip-flops, 52 EBRs and 24 multipliers.
- **Without it (DEC-104, the default),** two cores need 69,150 LUTs (83%) and 32,409 flip-flops, and 7 of 8 placements reach
  every clock (73.8 / 78.9 / 80.5).
- **With two ways in the cache for `GLOB` (DEC-105),** two cores need 69,937 LUTs (84%), 32,501 flip-flops, 105 EBRs and 48
  multipliers. All 8 placements reach every clock (76.9 / 79.2 / 83.5). The tag comparison is not among the slowest paths.
  With one core, only 3 of 24 placements do (62.1 / 72.8 / 77.1), with 35,672 LUTs, 17,117 flip-flops and 54 EBRs. The
  paths that are too slow go through the counters and the dispatcher. So one core is only for measurements.
- **With numbers in instructions (DEC-119),** two cores need 69,809 LUTs (83%), 32,501 flip-flops, 105 EBRs and 48 multipliers,
  at 80 MHz. The same design without them, placed on the same day, needed 69,850. In both, 7 of 8 placements reach every clock
  (core 80.4 / 81.1 / 83.4 with them, and 79.4 / 80.8 / 85.4 without). With them, the router did not finish the eighth.
- **For 80 MHz (DEC-109, the default),** the same design needs 69,850 LUTs (84%), 32,501 flip-flops, 105 EBRs and 48
  multipliers. Of 8 placements, 7 reach every clock (79.4 / 80.8 / 85.4). Before the PLL locked on a second output, it was
  7 of 8 as well (79.6 / 83.1 / 84.5), with the same logic. Each takes as long as before. The middle has little room, so
  a change to the RTL may fail the check without being slower. `--mhz 75` is the way out.
- **With 2,048 instructions (DEC-132),** two cores need 69,816 LUTs (83%), 32,675 flip-flops, 113 EBRs and 48 multipliers, at
  80 MHz. Only 4 of 8 placements reach every clock (core 79.4 / 80.6 / 85.6), which the user accepted with seed 6. Before, with
  the display in pieces (DEC-131), it was 6 of 8 (79.5 / 80.8 / 82.5).
- **With two shorter paths (DEC-133),** 7 of 8 placements reach every clock for 80 MHz (core 82.3 / 85.1 / 87.1), and the router
  did not finish the eighth. Two cores need 69,738 LUTs (83%), 33,031 flip-flops, 113 EBRs and 48 multipliers.
- **With shorter paths in the clock of the memory, too (DEC-136),** all 8 placements reach every clock (core 80.2 / 83.5 /
  85.6). Two cores need 69,816 LUTs (83%), 33,042 flip-flops, 113 EBRs and 48 multipliers. With the SDRAM at 125 MHz, 6 of
  8 do (core 74.3 / 85.0 / 87.4), with 69,989 LUTs and 33,043 flip-flops.
- **With the command processor for the host (DEC-137),** 6 of 8 placements reach every clock (core 79.0 / 83.1 / 84.5), with
  69,927 LUTs (83%), 33,071 flip-flops, 114 EBRs and 48 multipliers. It takes one EBR for the table and the queue.
- **With `LAUNCH` (DEC-138),** 7 of 8 placements reach every clock (core 79.0 / 82.9 / 84.1), with 70,323 LUTs (84%),
  33,214 flip-flops, 114 EBRs and 48 multipliers. None of the slowest paths is in the new logic.
- **With the six short paths of the review (DEC-142),** all 8 placements reach every clock (core 81.8 / 85.5 / 86.9), with
  70,112 LUTs (84%), 33,350 flip-flops, 114 EBRs and 48 multipliers. Without the registers inside of the multipliers for `f16`,
  which `synth/f16_product.sv` uses, it was 7 of 8 (79.9 / 83.2 / 87.2). Before, it was 7 of 8 as well (77.2 / 82.5 / 83.9).
- **Each physical lane has 6 multipliers:** 4 for the integer product, and 1 for each `f16` unit.
- **What limits the core now** is spread over several paths: rounding an `f16`, the start of an access, and the
  bookkeeping of the scoreboard and the dispatcher. Rounding an `f16` was among the slowest paths of every placement
  until it got a stage of its own (DEC-084).
- **Routing takes about three quarters of the slowest paths**, so fewer steps in one cycle help more than faster
  logic. Copies of control registers for each lane helped, too. Yosys merges equal registers, so `tools/synth.py` marks
  them to be kept.
- **The output register of the EBR was not needed.** `REG_RAM_OUTREG = 1` uses flip-flops behind the block, and
  this path was never the slowest.
- **The router sometimes does not finish.** The tools stop a placement after 30 minutes and go on with the other seeds.
- **The first core** (milestone M3, Stage 0 only) had 6,386 LUTs and reached 91 MHz.

## Floorplan of the shader unit
`synth/floorplan.py` gives 19 of the 43 EBRs their places before nextpnr starts **[M]** (DEC-083). The idea comes from the
projects vgafpga and pvrfpga. All rows are the same netlist, from before DEC-084, for a core at 75 MHz and
memory at 100 MHz. MHz are those of the worst, the middle and the best seed.

| Placed by hand | Seeds that reach every clock | Core | Memory |
| :--- | ---: | ---: | ---: |
| Nothing | 8 of 16 | 75.5 / 78.7 / 82.1 | 93.7 / 99.9 / 106.2 |
| Line buffer and answers of the memory | 9 of 16 | 69.8 / 77.1 / 82.1 | 114.3 / 121.8 / 132.3 |
| **Those, and the vGPRs, two lanes above two** | **16 of 16** | 78.7 / 81.4 / 84.4 | 108.7 / 118.1 / 124.2 |
| The same, 4 sites further left | 8 of 8 | 77.8 / 80.2 / 81.9 | 113.2 / 118.2 / 124.2 |
| The same, 4 sites further right | 8 of 8 | 77.1 / 81.7 / 83.6 | 113.8 / 115.9 / 127.2 |
| The same, and each lane's multipliers kept near | 8 of 8 | 75.6 / 80.8 / 82.7 | 109.1 / 114.6 / 125.8 |
| The same, and all other EBRs of the core | 6 of 8 | 71.3 / 76.8 / 83.7 | 113.6 / 119.0 / 128.8 |
| Line buffer and answers, and the vGPRs in one row | 8 of 8 | 76.8 / 78.9 / 81.3 | 109.6 / 120.6 / 128.0 |

- **The memory clock was the problem, not the core.** The line buffer stood at the pins of the display, about 55 columns
  and 55 rows from the SDRAM logic that fills it. Those paths had 1.2 ns of logic and 9 ns of wire.
- **Moving only these RAMs costs the core its margin**, because other logic takes their old place.
- **More is not better.** The placer needs freedom for the rest. The position of the lanes matters little.

With two cores and two `f16` units in a lane (DEC-100), other plans were tried again on one netlist, with 4 seeds each **[M]**:

| Plan | Seeds that reach every clock | Core | Minutes for each |
| :--- | ---: | ---: | ---: |
| **As it is:** the vGPRs of each lane next to its multipliers | 7 of 8 | 79.7 / 80.4 / 81.5 | 13 to 14 |
| The tables of the `SFU` between the vGPRs of their lane, which stand further apart | 4 of 4 | 79.4 / 81.1 / 81.3 | 11 to 14 |
| The core at the left moved 9 columns further left | 3 of 4 | 74.9 / 79.2 / 80.3 | 11 to 13 |
| The tables of the `SFU` outside of the vGPRs | 3 of 3, one stopped | 77.9 / 79.0 / 80.0 | 14 to 17 |

None is better by more than chance, so the plan stays.

## Search for a faster clock
Before DEC-109, plans and options of nextpnr were compared on one netlist, that of DEC-105 with two cores **[M]**. Seeds
1 to 4 chose what to look at, and seeds 9 to 12 were new. The memory reached its clock in all runs of the table.

| Variant | Seeds | Core | Reach 80 MHz |
| :--- | ---: | ---: | ---: |
| **`--placer-heap-timingweight 30`** | 8 | 80.4 / 83.3 / 84.7 | **8 of 8** |
| The same with 60, on the new seeds only | 4 | 82.3 / 84.4 / 84.7 | 4 of 4 |
| As before: weight 10, the floorplan above | 8 | 76.9 / 80.3 / 83.5 | 4 of 8 |
| `--parallel-refine` | 4 | 78.7 / 80.4 / 84.0 | 3 of 4 |
| Logic and flip-flops of each core kept in its half, with some overlap | 4 | 77.2 / 80.1 / 82.5 | 2 of 4 |
| Only the flip-flops kept there | 4 | 76.1 / 77.5 / 80.8 | 1 of 4 |
| Scoreboard, dispatcher and choice of a warp kept together | 4 | 75.6 / 77.1 / 79.5 | 0 of 4 |
| Only their flip-flops kept together | 4 | 69.1 / 74.7 / 79.3 | 0 of 4 |
| The vGPRs of one core one row of multipliers higher than the other's | 4 | 72.3 / 76.9 / 81.2 | 1 of 4 |
| The two rows of lanes swapped | 4 | 72.0 / 76.5 / 80.9 | 1 of 4 |
| `--router router2` | 4 | 65.3 / 71.5 / 72.1, one stopped | 0 of 4 |

- **Not one plan for the blocks helped.** The weight of timing did: it tells the placer how much more slow paths count than
  the length of all wires. It lifts the worst seeds most.
- **30 and 60 are too close to tell apart** with this many seeds, and 15 is no better than 10.
- **These change nothing:** a higher goal for the clock (75, 80 and 85 MHz give the same placement),
  `--placer-heap-critexp 4`, and `--placer-heap-beta 0.95`.
- **`--tmg-ripup` is not worth it:** at most 1 MHz more, and 1 of 4 placements did not end in 30 minutes.

## Clocks
| PLL limit **[D]** | From | To |
| :--- | ---: | ---: |
| Input | 8 MHz | 400 MHz |
| Output | 3.125 MHz | 400 MHz |
| Internal oscillator (VCO) | 400 MHz | 800 MHz |
| Phase detector: input divided by `REFERENCE` | 10 MHz | 400 MHz |

These are from table 3.23 of the datasheet (FPGA-DS-02012). Below 10 MHz at the phase detector it does not promise the
jitter, although `ecppll` accepts 3.125 MHz. If the PLL locked on 80 MHz itself, only 5 MHz would divide both that and the
input of 25 MHz. So the core's PLL locks on a second output of 100 MHz, a normal mode in the guide of the PLL
(FPGA-TN-02200, section 18.3.2). Then the phase detector runs at 25 MHz and the oscillator at 800 MHz.

The primary clock network allows 257 MHz at grade 6, 303 MHz at grade 7 and 370 MHz at grade 8 **[D]**. `ecppll`
in `.tools/` computes PLL settings.

## From source to device
| Step | Tool |
| :--- | :--- |
| Check | `verilator --lint-only -Wall` |
| Synthesize | Yosys: `read_slang`, then `synth_ecp5` |
| Place and route | `nextpnr-ecp5 --85k --package ... --speed ... --lpf pins.lpf` |
| Bitstream | `ecppack` |
| Load | `openFPGALoader` |

- **Use `read_slang`, not `read_verilog -sv`.** The older reader rejects struct constants such as those in
  `rtl/target_pkg.sv` **[M]**.
- **One unexplained failure:** three of four `synth_ecp5` runs that started together once stopped with `Bad map file`
  in the logic optimizer (ABC). 32 more runs, four at a time, were all fine. If it returns, run them one by one.

## The board
A ULX3S (DEC-074). Its files are at [emard/ulx3s](https://github.com/emard/ulx3s).

| Part | Value |
| :--- | :--- |
| FPGA | LFE5U-85F-6BG381C: `--85k --package CABGA381 --speed 6` |
| Oscillator | 25 MHz, on pin G2 |
| SDRAM | IS42S16160G-7, 32 MB, 16-bit bus, single data rate |
| Serial port | FTDI chip, tested at 3 Mbaud |
| Display | GPDI connector with DVI signals, 640 x 480 |

Clocks of the shader unit, from two PLLs: 100 MHz for the SDRAM by default, 25 and 125 MHz for the display, and one of
its own for the core. In simulation at 75 MHz, a load that misses the cache takes about 53 cycles of the core, and long runs of
loads or stores move about 1.8 bytes per cycle, or 130 MB/s, of the 200 MB/s of the SDRAM.

**SDRAM at 125 MHz:** the design can be built for it (`--memory 125`, DEC-136), and it works on the board, with a CAS
latency of 2. In steps of 22.5 degrees (0.5 ns), all phases from 67.5 to 315 degrees filled and checked 4 MB of memory 16
times without an error, and 180 is the default. There, 512 times had no error either, and the kernels, shaders and scenes
gave the right results. Compared with 100 MHz, both with a core at 80 MHz, the kernels and small shaders of `just measure`
take 4% fewer cycles in the mean, and up to 17% if they mostly wait for memory. Images of the simplest shaders in full size
take 21% fewer, and those of most scenes about as many as before.

This was one board at room temperature. The datasheet of a later revision of the chip allows a CAS latency of 2 at 133 MHz,
but the table for the revision on the board was not found.

100 MHz stays the default for now, because 8 of 8 placements reach every clock with it, and 6 of 8 at 125 MHz. To use the
faster clock, build and load a bitstream of its own: `just bitstream --name memory-125 --memory 125 --load`. If it becomes
the default, the baseline of `just measure` has to be renewed.

**Loading:** `just bitstream --load` writes only the memory of the FPGA. After a power cycle the board has its old content.

The figures above are for speed grade 6, so they apply to this board.

## Sources
| Document | Revision | Used for |
| :--- | :--- | :--- |
| [ECP5 and ECP5-5G Family Data Sheet](https://www.latticesemi.com/view_document?document_id=50461), FPGA-DS-02012 | 3.4 | Resources, EBR shapes, clock limits |
| [Memory User Guide](https://www.latticesemi.com/view_document?document_id=50466), FPGA-TN-02204 | 1.6 | Byte enables, output register, reset |
| [sysDSP User Guide](https://www.latticesemi.com/view_document?document_id=50469), FPGA-TN-02205 | 1.3 | Multiplier modes |
| [sysCLOCK PLL/DLL Design and User Guide](https://www.latticesemi.com/view_document?document_id=50465), FPGA-TN-02200 | 1.4 | Clock setup |
| [sysCONFIG User Guide](https://www.latticesemi.com/view_document?document_id=50462), FPGA-TN-02039 | 2.6 | Not used yet; for loading the device |
