# Study of the sizes of the core, 2026-12-26

Which sizes of the core could grow for speed, and which could shrink without loss, on the ECP5-85F of the ULX3S and on the larger AMD Kria KV260?
Could one large core replace the two of today on the ECP5? The programs are those of `programs/catalogue.py` in the kernel language, or by hand if there is
no other version, with ISA 2.1.

**What became of it**

| Part | Now |
| :--- | :--- |
| `GLOB` and `CONST` serve 16 bytes in one cycle | Built on the branch `feat/glob-port`, and left out: it misses the clock (section 7) |
| Less strict write port (ISS-067, B) | Built (DEC-125), see section 7 |
| `PHYS_LANES` = 8 does not build | ISS-071 |
| 16 warps | ISS-051. They need the larger cache as well |
| 8 KB cache, 16 `SLOTS`, one core with two pipelines, the KV260 | Not scheduled. This page has the numbers |

The scripts and results are not in git. They were in `build/design-scan/`.

## Result
1. **The core is well balanced.** No single size gives more than 2% in the mean, except for lanes and warps. Most sizes that look too large cost almost nothing, so
   shrinking them saves nothing either.
2. **Two sizes must grow together: warps and cache.** 16 warps alone make `adpcm` take 2.9 times as long, because the 4 KB cache thrashes. With 8 KB, two cores
   take 8% fewer cycles in the mean. The clock was the problem of 16 warps before (ISS-051), and still is unknown.
3. **For the ECP5, two small changes of the memory path are worth more than any size:** 16 bytes of `GLOB` in one cycle, and the less strict write port. Together about 3%.
4. **One large core does not beat two.** With 8 lanes it reaches 0.68 of their speed, and with everything that fits about 0.88. Only a second pipeline makes up for it.
   One core with two pipelines and a shared memory unit gives 1.06, the same as two cores with the same four fixes, for an estimated 2,000 to 6,000 fewer LUTs.
5. **The KV260 has room for four cores with 16 warps,** about 2.3 times the speed of today at the same clock, if they scale ideally.

## How sure this is
| Kind | What | How good |
| :--- | :--- | :--- |
| **RTL** | Cycles from `just measure` on changed copies of the sources, 28 programs, one and two cores | Exact for the simulation. The SDRAM is that of the ULX3S |
| **Model** | Cycles from the replay of `just trace cost`, all programs, one core | Against the RTL, the mean difference is 0.3 to 1.0 points for the 8 limits of `limits.md`, and 0.8 to 1.4 for changes combined. The worst is `join`, about 10 |
| **Yosys** | LUTs after synthesis, before placement | The core of today has 28,700 there and 31,400 when placed |
| **Estimate** | Everything about two pipelines in one core, and all of the KV260 | The model with two pipelines is the old one to the cycle if it has only one. It was never built. For programs with little memory it is 2 to 7% faster than two real cores, so it may be a little too good |

- **No clock was measured,** except for what was built (section 7). Nothing else was placed. Every gain in cycles can be lost again in MHz.
- **`cistern` is a sample** of 1 in 10 workgroups, or 1 in 3 where 16 warps matter, because the small one has too few warps to fill such a core.
- **Negative numbers are fewer cycles.** *Speed* is the other way round: more is better. All means are geometric.

## 1. One size at a time
Model, one core, all programs. LUTs from Yosys for one core on the ECP5.

### Larger
| Change | Cycles, % | LUTs | Who gains, and who loses |
| :--- | ---: | ---: | :--- |
| 8 lanes, 8 banks | -14.6 | +17,900 | `adpcm` -36, `sobel` -29 |
| 16 warps | -8.5 | +2,600 | `scan` -35, `join` -29; on the RTL some thrash, see section 2 |
| 16 `SLOTS` | -1.5 | +1,300 | `bitonic` -9, `matmul` -7 |
| 8 KB for `GLOB` | -1.4 | +600 | `matmul_tuned` -14, `spmv` -9 |
| Third read port | -1.4 | | `cistern2` -5 |
| Second pipeline for scalar instructions, at its best | -1.7 | | `adpcm` -6, `mesh` -6 |
| `MIN`, `MAX`, `CMP`, `SEL` of `f16` in one beat (ISS-067, A) | -1.3 | | `cistern2` -11, `cistern` -10 |
| `ATOM_ADD` in `GLOB` in 3 cycles, not 7 | -1.3 | | `histogram` -19, `spectral` -8 |
| All lanes of a line at once | -1.5 | | `histogram` -14, `fft` -8; `blobs` +3 |
| 8 `ENTRIES` | -0.4 | +1,000 | `spectral` -4; `blobs` +3 |
| 8 banks of `LDS` | -0.2 | +1,000 | `bitonic` -5 |
| `QUEUE` 32 | -0.3 | | `histogram` -4 |
| 8 `FILLS`, more vGPRs, more `LDS` | 0 | | Nobody |
| SDRAM twice as fast | -3.1 | | `gradient` -15, `spmv` -12 |

### Smaller
| Change | Cycles, % | LUTs | Who loses |
| :--- | ---: | ---: | :--- |
| `CONST` 256 bytes, not 2 KB | 0 | | Nobody |
| `LDS` 4 KB, not 16 | 0 | | Nobody. The largest use is 2,048 bytes in a workgroup |
| 384 vGPR words in a lane, not 512 | 0 | 0 | Nobody |
| 256 of them | +1.6 | 0 | `cistern` +24, `spectral` +20, `cistern2` +15 |
| 2 `FILLS`, not 4 | +0.3 | -130 | `spmv` +5 |
| 2 banks of `LDS`, not 4 | +0.8 | | `bitonic` +16 |
| 3 `ENTRIES`, not 4 | +1.2 | | `scan` +5 |
| 6 `SLOTS`, not 8 | +1.3 | | `matmul_tuned` +12 |
| `QUEUE` 8, not 16 | +1.5 | | `spmv` +9 |
| 2 KB for `GLOB`, direct-mapped | +4.8 | -200 | `fft` +59, `spmv` +48 |
| 2 `ENTRIES` | +6.8 | -600 | `spmv` +16 |
| 4 `SLOTS` | +7.8 | -150 | `matmul` +48 |
| One `f16` unit and one `SFU` lookup in a lane | +12.4 | | Shaders +38, `storm` +82 |
| 2 lanes | +52.8 | -10,700 | `lagoon` +95 |
| No cache for `GLOB` | +73.8 | | `matmul` 8 times as long |
| 4 warps | - | -1,400 | 27 of 33 programs cannot run |

- **What is free to shrink saves only block RAM.** `CONST`, `LDS` and the vGPRs are in block RAM, and the chip has enough of it. LUTs are what is short, and these sizes have next to none.
- **All programs are limited by the number of warps**, and none by vGPRs or `LDS`. The most vGPRs in a program are 47, and the longest has 883 words.

### Depth of the pipeline
| More stages | Everywhere | Only in arithmetic | Only in memory | With 16 warps, everywhere |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | -8.5 |
| +1 | +1.7 | +0.9 | | |
| +2 | +3.3 | +1.8 | +0.8 | -6.9 |
| +4 | +6.2 | +3.4 | +1.6 | -5.9 |
| +8 | +16.1 | | | |

So a stage pays for itself if it gives 1.7% more clock. With 16 warps, two more stages cost 1.7% in all, because other warps fill the gaps.

## 2. Several sizes together, on the RTL
Two cores, 28 programs, against two cores of today.

| | All | Stress | Examples | Study | Shaders | Best and worst |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 8 KB cache | -0.8 | +0.7 | -1.8 | -4.9 | +0.2 | `spmv` -15, `matmul_tuned` -10; `scan_shuffle` +4 |
| 16 KB cache | +0.6 | +2.6 | +1.4 | -5.9 | +1.5 | `spmv` -20; `scan_shuffle` +11 |
| 16 `SLOTS` | -1.7 | -2.1 | -2.9 | -1.1 | 0 | `bitonic` -8, `matmul` -8 |
| Both, with 8 KB | -2.2 | -0.8 | -4.4 | -5.7 | +0.2 | `spmv` -17, `matmul` -14 |
| 16 warps | -1.7 | -7.3 | -5.4 | +19.3 | -2.1 | `scan` -29; `adpcm` +190, `spmv` +34 |
| 16 warps, 8 KB | -8.2 | -6.6 | -6.4 | -19.7 | -1.6 | `join` -31, `adpcm` -26 |
| 16 warps, 8 KB, 16 `SLOTS` | -9.3 | -7.8 | -9.2 | -20.1 | -1.8 | `join` -32; `sad` +6 |
| 8 lanes | -12.3 | -12.6 | -12.0 | -15.8 | -8.5 | `adpcm` -31, `julia` -25 |
| 8 lanes, 16 warps, 16 `SLOTS`, 8 KB | -25.1 | -25.9 | -24.1 | -35.7 | -11.7 | `adpcm` -54, `mandelbrot` -42 |

- **16 warps need 8 KB.** The counters show why: `adpcm` fetches 11,027 lines a second time with 4 KB, and none with 8 KB.
- **16 KB is worse than 8 for small launches.** Each launch empties the cache one line at a time (ARCH-046), and that takes twice as long.
- **8 lanes do not fit twice.** One such core has about 46,600 LUTs, and two would need more than the 83,640 of the chip.
- **`histogram` and shaders gain least,** because the SDRAM limits the one, and `f16` units the others.

## 3. The Kria KV260
All of this is the model and synthesis, for a chip that nobody has here.

- **What it has:** 117,120 LUTs, 144 block RAMs of 36 Kbit, 64 UltraRAMs and 1,248 multipliers
  ([AMD DS987](https://docs.amd.com/r/en-US/ds987-k26-som/Programmable-Logic)), and 4 GB of DDR4 with 64 bits. The programmable logic reaches the memory through up to 7 ports of 128 bits.
- **What a core takes there** (Yosys, before packing):

| Core | LUTs | Block RAMs | Multipliers |
| :--- | ---: | ---: | ---: |
| Today | 20,500 | 25 | 24 |
| 16 warps, 8 KB, 16 `SLOTS` | 22,200 | 28 | 24 |
| 8 lanes | 33,300 | 33 | 40 |
| 8 lanes, 16 warps, 8 KB, 16 `SLOTS` | 34,900 | 36 | 40 |
| 2 lanes | 12,300 | 21 | 12 |

- **More cores beat larger ones.** Speed at the same clock as today's two cores, if cores scale ideally:

| | LUTs | Block RAMs | Speed |
| :--- | ---: | ---: | ---: |
| 2 cores with 8 lanes, 16 warps | 60% | 50% | 1.4 |
| 3 cores with 16 warps | 57% | 58% | 1.7 |
| 4 cores with 16 warps | 76% | 78% | 2.3 |

- **Warps matter more there.** A faster clock needs more stages, and memory is more cycles away. Four more stages cost 6% with 8 warps, and 2 points with 16.
- **A bus of 64 bits with lines of 32 bytes is within 1% of 128 bits with 64.** Several cores need `MEM_BUS_WIDTH` 32 today, because `memory_port` adds single words.
- **Not known:** the clock that this design reaches there, the real time of an answer (20, 40 and 80 cycles were tried), and how four cores share the ports.

## 4. One large core instead of two, on the ECP5
Two cores are 1.71 times as fast as one. Speed against the two cores of today, all programs without the scenes:

| One core with | Speed | Kind |
| :--- | ---: | :--- |
| Today's sizes | 0.58 | RTL |
| 8 lanes | 0.68 | Model, checked on the RTL |
| 8 lanes, 16 warps, 8 KB, 16 `SLOTS` | 0.82 | Model, checked on the RTL |
| The same, 16 bytes of `GLOB` at once, less strict write port | 0.88 | Model |
| And a second instruction in each cycle: scalar, memory, or arithmetic | 0.99 | Estimate |
| Integer and `f16` apart as well | 1.02, shaders 0.82 | Estimate |
| And a second set of `f16` and `SFU` units | 1.12, shaders 1.06 | Estimate, larger than two cores |
| **Two pipelines of 4 lanes, one memory unit** | | |
| Plain: 8 `SLOTS`, 4 KB | 0.93 | Estimate |
| With 8 KB, 16 `SLOTS`, the less strict write port and 16 bytes of `GLOB` | 1.06 | Estimate |
| **Two cores with these four fixes** | 1.06 | Model |

- **More lanes are the wrong way.** A warp has 8 threads. With 8 physical lanes a vector instruction takes one beat, but a scalar one, an access to memory and a branch take as
  long as before. And there is still one instruction at a time.
- **Two pipelines on one memory unit** have 8 warps, registers and a scoreboard each, and share the memory unit, the caches, `LDS`, the instruction memory and the dispatcher. They save one memory unit
  (7,500 LUTs), one instruction memory and one dispatcher, and need a way to choose between two accesses in front of the memory unit. That leaves an estimated 2,000 to 6,000 LUTs. At 76 MHz they would be as fast as two cores of today at 80.
- **`cistern`** would be 1.94 times as fast as one core, and is 1.98 times as fast with two. `MIN` and `MAX` of `f16` in one beat give 2.15.

## 5. When two cores are better, and when two pipelines are
Speed of one core with two pipelines and all four fixes, against two cores of today, and with the same fixes:

| Program | Two cores of today | With the fixes | Why |
| :--- | ---: | ---: | :--- |
| `histogram` | 0.80 | 0.66 | One memory unit adds one lane at a time |
| `bitonic` | 0.89 | 0.82 | `LDS` all the time |
| `particles` | 0.94 | 0.86 | Many accesses to `GLOB` |
| `spmv` | 1.08 | 0.92 | One cache for both pipelines |
| `matmul` | 1.21 | 1.01 | The fixes help both |
| `adpcm` | 1.32 | 1.19 | Few workgroups |
| `join` | 1.37 | 1.23 | Workgroups that take different times |
| Shaders | 1.06 | 1.07 | Arithmetic only: nearly a tie |

- **Two cores win if more than about a third of the instructions access memory.** They have two memory units, two caches and twice the banks of `LDS`.
- **Two pipelines win if the work does not divide well.** A launch with one workgroup of 8 warps uses one core of two. Here, both pipelines could share it if its warps are spread over them.
- **They also share what they load.** Two cores load the same line twice.
- **For arithmetic it makes little difference,** within the error of the model, and that is most of what shaders do.

**Recommendation:** keep two cores. The same fixes help both designs by about the same, and are far less work than a new core.

## 6. Which fixes
Model, one core, all programs. They are the ones to build next.

| | All | Stress | Examples | Study | Shaders | Best and worst |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Less strict write port | -1.6 | -1.8 | -2.1 | -3.2 | -0.1 | `adpcm` -10, `scan_shuffle` -5, `matmul` -5 |
| 16 bytes at once, lanes of a warp | -1.5 | -1.7 | -2.6 | -3.8 | +0.8 | `histogram` -14, `fft` -8; `blobs` +3 |
| 16 bytes at once, lanes of a beat | -1.4 | -1.7 | -2.6 | -3.4 | +0.8 | `histogram` -14, `fft` -7; `blobs` +3 |
| The same, only for loads | -1.1 | -1.4 | -0.9 | -3.0 | 0 | `histogram` -14, `fft` -6; `sad` +2 |
| Write port, and 16 bytes for lanes of a beat | -2.9 | -3.6 | -4.2 | -6.2 | +0.7 | `histogram` -15, `adpcm` -10; `blobs` +3 |

- **32 bytes at once give no more than 16.** A beat has 4 lanes, and 4 words are 16 bytes.
- **Lanes of one beat are enough.** Then the groups of `LDS` (DEC-093) can be used as they are.
- **One request for several small elements in a word gives nothing more,** although the programs then send 1.4% fewer writes.

## 7. What was built
RTL, all programs of `just measure --all`, against the core before. Means are over the plain names.

| | One core | Two cores | Model, one core |
| :--- | ---: | ---: | ---: |
| Less strict write port (DEC-125) | -1.6 | -1.4 | -1.6 |
| 16 bytes at once, lanes of a beat, against the row above | -1.1 | -1.1 | -1.2 |

Placements of the whole unit, two cores at 80 MHz, seeds 1 to 8. At least 6 of 8 must reach every clock (DEC-083):

| | Reach every clock | Core: slowest / median / fastest | Did not end in 30 minutes | LUTs |
| :--- | ---: | ---: | ---: | ---: |
| Before | 7 of 8 | 80.4 / 81.1 / 83.4 MHz | 1 | 69,809 |
| Less strict write port | **6 of 8** | 81.0 / 83.8 / 84.4 MHz | 2 | 70,007 |
| And 16 bytes at once | **4 of 8, too few** | 74.0 / 80.4 / 83.0 MHz | 1 | 71,551 |

- **The write port is worth it.** All of its placements that ended reach 80 MHz. That the median is higher does not mean that it makes the
  core faster: a new netlist alone can move the clock by some MHz.
- **The 16 bytes are not, as they are.** They gain 1.1% and miss the clock. In all three placements that fail, the slowest path is
  `core.x` to `core.paused`. It is not new: it was the slowest one in two placements before. The branch `feat/glob-port` keeps the RTL.
- **`cornell`,** a scene that was written later and reads a lot of memory, says the same. With two cores, the write port saves it 3.2%
  to 3.7% of the cycles, and the 16 bytes 1.2% to 1.6% more.

**On the board,** at 75 MHz, the less strict write port changes the cycles by -1.6% with one core and -1.1% with two, over the same
programs. That is about as much as in simulation. The baseline in `docs/targets/ecp5/baseline/` has it since 2026-12-26.
