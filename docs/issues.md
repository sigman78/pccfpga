# Issue Log

"Current behavior" is what the spec and code do until the issue is decided.

## Open

| ID | Needed before | Question | Current behavior |
| :--- | :--- | :--- | :--- |
| **ISS-031** | First target with `f32` or a texture unit | How do optional units reach the ISA? `f32` needs a type code (`011` to `111` are free) and semantics, and a binary needs a way to say that it uses `f32` or `TEX`. What `f32` would take and bring is in `docs/proposals/ISS-031-f32.md`: no program gets faster, so it is not recommended for the ULX3S. | Neither exists, and every target runs the whole ISA (DEC-098). |
| **ISS-044** | A kernel that `LDS` or loads from `GLOB` slow down | Should the memory unit serve more lanes per cycle? `LDS` has banks since DEC-093. Two ideas of `docs/proposals/ISS-044-lds-banks.md` are left: a pipe for `LDS` alone, so that it does not wait behind `GLOB`, and all lanes of a beat that use one line of `GLOB` or `CONST` in one cycle. The second would save the stress kernels 1% in the mean (`docs/targets/ecp5/limits.md`). Also open: with one core and banks, only 2 of 8 placements reach 75 MHz. | One memory unit in the order of issue, and one lane per cycle in `GLOB` and `CONST` |
| **ISS-046** | The next change to the core for speed | Which instructions, blocks and limits cost the most cycles on real kernels? Proposal: `docs/proposals/ISS-046-performance-study.md`. | Steps 1 to 6 are done: traces with real times (`just rtl-trace`), the cycles of every instruction (`docs/targets/ecp5/instructions.md`) and of every kind of memory access (`docs/targets/ecp5/memory.md`), and what real kernels wait for (`docs/targets/ecp5/bottlenecks.md`): most often the memory unit, which then served one lane per cycle (ISS-044), and rarely the SDRAM. What each limit is worth is in `docs/targets/ecp5/limits.md`, and led to DEC-088 and ISS-049. Estimates of `just trace cost` are within 2% of the RTL for every launch, so ideas can be tried without changing it. Step 7, the clock, is open |
| **ISS-051** | A kernel with workgroups of 8 warps that needs more speed | Should the core have 16 warps? Many workgroups have 8 warps, so with 8 slots the core runs empty before the next one starts. On the RTL, 16 warps with the same vGPRs take 15% fewer cycles for the stress kernels in the mean (`scan` 35%), 10% for the examples and 4% for the shaders. They need 3,500 more LUTs. But the core then reaches only 62.7 / 65.9 / 69.5 MHz, and 57.8 to 68.1 in the middle for other versions of the source, so about 64 MHz could be used. To be as fast as 8 warps at 75 MHz it needs 63.5 MHz for the stress kernels, 68 for the examples and 72 for the shaders, and against 80 MHz 68, 72 and 77. So it gains nothing yet. The slow paths are spread over the dispatcher, the scoreboard and the choice of a warp, so each needs one more stage. The branch `warps-16` has the experiment. A second core gains more and keeps the clock (DEC-090), so that is the better way to use the space. More warps would still help kernels with large workgroups, on each core. | 8 warps |
| **ISS-052** | Many small launches, or two kernels at a time | Should cores work on different launches? Now a launch ends when both cores are done, and one with a single workgroup uses one core (`bfs` gains nothing from the second). A queue of launches would let a free core go on with the next one, if the host says that it does not need the results of the one before. Two different kernels at a time would also need registers, a reset and a fault for each core. Only theoretical for now: section 5 of `docs/proposals/ISS-053-launch-queue.md` has what it could gain and what it takes. | One launch at a time, on all cores |
| **ISS-055** | Trust in results of the board | Why was one load of the bitstream bad? On 2026-12-24, `mesh` gave a wrong image on the unit with one core, 7 times in a row until the bitstream was loaded again. Its reciprocals were slightly too small. The 11 kernels that ran before it were right, and so were `raster`, `sobel` and `particles` after it. The same bitstream then gave the right results in 9 of 9 runs of `mesh`, in all of `just measure --all` after 3 fresh loads, and had no wrong entry in the tables of `rcp`, `rsq` and `sin` after 25. Two other placements of the same netlist were right as well, and so is the simulation. That fits a word of an SFU table that was damaged while the FPGA started, because these block RAMs are only written by the bitstream. This is a guess: the bad load is gone, and nobody looked at its tables. The placement has only 1.6% of room at 75 MHz, so timing is not ruled out either. The branch `core-v2-study` then saw 2 bad loads of 16 with three cores. In one of them the tables were read: a single word of one table was wrong, 0x3C62 in place of 0x3B62 at address 3838. So this does happen, but the other bad load is not explained, and neither is the cause. One guess: the clock of the core reaches the block RAMs before its PLL has locked. On 2026-12-27 it was seen again, with two cores: `rcp` had 0x3BD0 in place of 0x3BD5 at address 22, in one lane, which only workgroups 0 and 2 saw, so probably in one core. `particles`, `blobs`, `ball` and `ball_smooth` then had 1 to 28 wrong pixels in an image, and all others none. Two later loads of the same bitstream were right. | `just check-sfu PORT` compares the tables of all cores, but only if somebody runs it |
| **ISS-058** | The next change of the compiler that needs measurements on the board | Should the compiler put the register of an address first, so that `[sr_zero + v0]` becomes `[v0]`? Address and time stay the same, but five programs get other words, and their saved measurements no longer fit. Proposal: `docs/proposals/ISS-058-register-first.md`. | `sr_zero` comes first for `shared` arrays, 29 times in the examples |
| **ISS-059** | Not scheduled | Should there be a quick build for tests on the board, slower than the release? A lower clock alone saves no time, because nextpnr places the same way for any goal. Rougher tools could: with `--router router2` a placement took 7 to 8 minutes instead of 11 to 15, but the core reached only 65 to 72 MHz, and 1 of 4 did not end in 30 minutes. Leaving out the refinement (`--no-refine`) should save 4 to 6 minutes, but nobody has measured its clock. With fewer seeds, such a `just bitstream --draft` could run at about 60 MHz. It would be for tests of behavior only: the SDRAM takes fewer cycles of a slower core. | Every build is a release build |
| **ISS-060** | More kernels that mix colors or filter textures | Should an instruction mix all four bytes of two colors by one weight? `mix_colors` in `lang/library/texture.pcc` works on two channels at a time and takes 15 instructions, and mixing four pixels takes 34. With one instruction instead, the model says at most 30% fewer cycles for `feedback` and 10% for the last launch of `mesh`. No other kernel would gain now. The four multipliers of the integer product in each lane could do it, but the logic around them is a guess: 2 to 3% of the LUTs of the chip, which is 84% full, and 80 MHz has little room. An `UNPACK` for the bytes 0 and 2, or 1 and 3, is cheap, but saves only 3% and 1%. | Library functions |
| **ISS-065** | Not scheduled | Should assembly text write types in one way, without `:type`? As in the kernel language: `7_i32` for a constant, `LD.i32` for a loaded word, and `u32.bits(v0)` for the same bits as another type. Proposal: `docs/proposals/ISS-065-types-in-assembly.md`. | The suffix `_f16` exists (DEC-118), and `MOVI:i32`, `LD.b32.glob:i32` and `v0:u32` do the rest |
| **ISS-066** | After the compiler uses numbers in instructions (DEC-119) and the clock has room | Which small additions should the ISA get next? Four candidates: a scaled index in addresses, the absolute difference, a bit test, and `f16` results that are clamped or lose their sign. Each saves 5 to 18% of the cycles of a few programs, and 0.4 to 1.7% in the mean. Also open: whether features that nothing uses go. Proposal: `docs/proposals/ISS-066-small-instructions.md`. | Two instructions for each |
| **ISS-067** | The next change to the core for speed | Should `MIN`, `MAX`, `CMP` and `SEL` of `f16` take one beat? That saves about 10% of the cycles of `cistern`, and no program would change. Proposal: `docs/proposals/ISS-067-f16-and-write-port.md`. Its other half, a less strict write port, is built (DEC-125). | Two beats |
| **ISS-069** | With ISS-065 | Should assembly text have names for what an instruction is used for? `MUL.f16` for an `FMA` that adds nothing, `MULSHR` for a product in fixed-point, `SHRADD` for a shift and a sum, and `MOV` for a copy. They have no encoding of their own, and listings would print them. Proposal: `docs/proposals/ISS-069-instruction-aliases.md`. | Only `BRA.none`, `CMP.gt` and `CMP.ge` exist, and the disassembler prints none of them |
| **ISS-071** | A target with 8 physical lanes | `PHYS_LANES` = 8 does not build. `$clog2(BEATS)'(fresh_beat)` in `rtl/lsu.sv` has a width of 0 then, and `tb/core_probe.sv` assumes 8 `SLOTS`. With both changed in a copy, all programs of `docs/studies/2026-12-26-design-space.md` ran right with 8 lanes. | 2 and 4 lanes |
| **ISS-072** | A program that takes too long to compile | Should the compiler place registers without starting again? Since DEC-127 it gives up many constants at once, but two cases are left. If only a few sGPRs are missing, the count of what must go is too low, and constants go one at a time: `cistern` starts again 50 times. Predicates that move to vGPRs always go one at a time, because each choice depends on the one before: 50 conditions that live together take 0.4 s, and 150 take 4 s before the error that vGPRs are missing. For `cistern`, the check of types in `sim/typecheck.py` takes as long as the registers, so both would have to get faster. Any change should keep the instructions of all programs. | `cistern` compiles in 2 s, and all other programs in less |
| **ISS-074** | The next scene | `dive`, a scene whose kernels launch each other, is built (DEC-140). Open is `crawl`, text from outlines that runs away from the viewer, with the Slug algorithm. Proposal: `docs/proposals/ISS-074-launch-scenes.md`. The letters of `crawl` are built as the program `slug`, but without `LAUNCH`. | `search` and `dive` are the only programs that launch from kernels |
| **ISS-075** | A program that runs out of sGPRs | Why can the compiler read an sGPR before it is written, when too few of them are left? One random kernel of some 19,000 did so (`check_random(22529, launching=True)` in `tests/test_lang_kernels.py`, with `machine.SHORT` at 1000 and `registers.LIMITS` at 30 sGPRs and 3 predicates): `FMA.i32 s0, s0, s12, c_one` stands where `s0` has no value yet. It does so without its `launch`, too. | Seen only with these limits. With the real limits, none of some 13,000 did. The simulator reports it as a read of an uninitialized register |
| **ISS-076** | After the reviews of 2026-12-28. The user put it off until later | How should the board play sound? The user wants it in the HDMI signal, and the audio jack is only an option for tests. The PC would write samples into a ring buffer in SDRAM, and the board would play them at its own pace, so that images can follow the samples that were played. The serial line is fast enough: stereo with 48 kHz and 16 bits needs 192 of its 300 KB/s, with 32 kHz 128, and with 4 bits per sample (ADPCM) 48. HDMI needs packets between the lines of the image (data islands with the samples, the clock ratio and the InfoFrames), and a test with the real monitor. | The display output is plain DVI without sound (`synth/gpdi_out.sv`, `rtl/pvrfpga/dvi_out.sv`). `host/sound.py` plays the sound of a film on the PC |
| **ISS-077** | Not scheduled, and not proved. The user put it off on 2026-12-28 | Should shifts and the conversion of colors use the free multipliers? A prototype saves 5,276 LUTs (7.8%) with the same cycles, but it was never placed, so its clock is unknown. Proposal: `docs/proposals/ISS-077-smaller-lanes.md`. | Shifters and a subtraction in LUTs. 48 of 156 multipliers are used |
| **ISS-078** | User, 2026-12-28. Not scheduled | Should the start screen show more than the logo? The user wants the version in small letters in a corner, and a progress bar or another sign while the PC loads something. One block RAM could hold a font and two lines of text that the PC can write. Proposal: `docs/proposals/ISS-078-start-screen.md`. | Only the logo, until the first image (DEC-134) |
| **ISS-079** | More programs whose kernels launch each other. Not scheduled | Which tools should help with launches from kernels? Four ideas are left of the review of 2026-12-27, whose nine findings are fixed. (1) A check of the grid at run time that somebody can turn on, for the simulator. A width of 4096 now becomes a part of the height, and `LAUNCH` cannot show that any more, so the compiler has to help. (2) A warning of the compiler if a kernel is sure to launch more than the queue can hold. (3) The largest number of launches that waited in each queue. Measure this before the queues get more room. (4) Traces that say which launch came from which, so that the tools can also show programs such as `search` and `dive`. | A side that is known when the program is compiled is checked, and others are not (DEC-139). A full queue is a fault (DEC-135). `just measure` leaves out kernels that launch each other |
| **ISS-035** | Not scheduled | Should special registers hold the position in the grid, `bid * bdim + tid`? Future proposal: `docs/proposals/ISS-035-grid-position.md`. | Kernels compute it |

## Closed

The Rev 0.1 review items A1–D3 were closed as DEC-001 to DEC-026.

| ID | Question | Closed by |
| :--- | :--- | :--- |
| **ISS-001** | Final opcode numbers | DEC-071 |
| **ISS-002** | List of inline constants | DEC-047 |
| **ISS-003** | `SEL` with an `sGPR` destination | DEC-034 |
| **ISS-004** | Scalar `ATOM_ADD` | DEC-035 |
| **ISS-005** | Partly full warps | DEC-036 |
| **ISS-006** | Meaning of `sr_warp_id` | DEC-032 |
| **ISS-007** | `LDS` sharing between workgroups | DEC-037 |
| **ISS-008** | `SETEXEC` outside the launch mask | DEC-038 |
| **ISS-009** | Fetching three `FMA` operands | DEC-048 |
| **ISS-010** | Halves of an `f16` register | DEC-055 |
| **ISS-011** | `MIN`, `MAX` and `CMP` on `f16x2` | DEC-056 |
| **ISS-012** | Static types of `MOVI` and `LD` results | DEC-029 |
| **ISS-013** | Assembly text syntax | DEC-030 |
| **ISS-014** | Stage and type tags not covered by a decision | DEC-031 |
| **ISS-015** | Task: `FMA` in the assembler and type checker | Done in Rev 0.5 |
| **ISS-016** | Assembler details | DEC-039 |
| **ISS-017** | Type checker flow rules | DEC-040 |
| **ISS-018** | Bad global addresses | DEC-041 |
| **ISS-019** | Race detector strictness | DEC-042 |
| **ISS-020** | Trace key | DEC-043 |
| **ISS-021** | Workgroup launch and `sr_clock` default | DEC-044 |
| **ISS-022** | `ATOM_ADD` against plain accesses | DEC-045 |
| **ISS-023** | Changing `CONST` during a launch | DEC-064 |
| **ISS-024** | Counting `LDS` bank conflicts | DEC-051 |
| **ISS-025** | `CVT` encoding | DEC-046 |
| **ISS-026** | `PACK` and `UNPACK` | DEC-050 |
| **ISS-027** | `FMA` checker details | DEC-057 |
| **ISS-028** | Two-valued cells in the target proposal | DEC-053 |
| **ISS-029** | Warp count of `ecp5_25f` | DEC-052 |
| **ISS-030** | Rules between target parameters | DEC-054 |
| **ISS-032** | Definition of Stage 3 | DEC-058 to DEC-061 |
| **ISS-033** | Contents of a trace file | DEC-062 |
| **ISS-034** | Adjustments before RTL, from traces | DEC-063 |
| **ISS-036** | `SAVEXEC` and `SETEXEC` with a branch | DEC-068 |
| **ISS-037** | Timing of scalar, branch and `EXEC` instructions | DEC-077 |
| **ISS-038** | Gaps and unused parts of the ISA | DEC-071: no change. Version 2 took it up again (ISS-054) |
| **ISS-039** | Caches with stores and `ATOM_ADD` | DEC-078 |
| **ISS-040** | Bus to global memory | DEC-078 |
| **ISS-041** | Order of `ATOM_ADD`s in co-simulation | DEC-078 |
| **ISS-043** | Faults in hardware | DEC-079 |
| **ISS-042** | Host side of the core | DEC-075 |
| **ISS-045** | A default core clock above 75 MHz | DEC-109: 80 MHz |
| **ISS-050** | A kernel language and its compiler | DEC-087 |
| **ISS-047** | Number of memory instructions on their way | DEC-088 |
| **ISS-048** | Stores that wait for the write port | DEC-088 |
| **ISS-049** | Atomic additions that overlap | DEC-092 |
| **ISS-054** | Version 2 of the ISA | DEC-094 to DEC-100. `docs/proposals/ISS-054-isa-v2.md` compares it with version 1 |
| **ISS-062** | Indexes that change places | DEC-111 to DEC-113 |
| **ISS-057** | Arrays with lengths, and loops over ranges and arrays | DEC-110, DEC-111 and DEC-114 to DEC-117 |
| **ISS-064** | A constant inside of `FMA.f16` | DEC-119, for all instructions with room for it |
| **ISS-061** | A new baseline | Renewed on 2026-12-25 after ISS-068, at 75 MHz with one core and with two. There is none for 80 MHz |
| **ISS-068** | Cycles that the compiler and the kernels save without new hardware | Built, except for what `docs/proposals/ISS-068-free-cycles.md` gives a reason for |
| **ISS-063** | Records as values, and tables of constants | DEC-121 and DEC-123 |
| **ISS-070** | Very long programs | DEC-127 |
| **ISS-053** | Programs with several launches per image, at full speed | DEC-137 |
| **ISS-073** | One command processor, and kernels that launch kernels | DEC-135 and DEC-137 to DEC-139. The scene `dive` uses it (DEC-140) |
