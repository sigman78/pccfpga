# Trace Tools

Tools that analyze what a kernel did, from the trace that the simulator writes (SIM-007). They count
instructions, because the simulator has no timing (SIM-009). Only `cost` estimates cycles, from assumed costs, and
`times` and the time line in `report` show real ones, from a trace of the RTL.

```text
just example mandelbrot --report    draw, record and open the report
just example mandelbrot --trace     only record, in build/trace
just sim kernel.s --trace           the same for your own kernel

just trace                          list the recorded traces, newest first
just trace profile mandelbrot       analyze one by name
just trace warps                    analyze the newest one
```

`just trace` stands for `uv run python -m tools.trace`. A trace can be given by path too. The launch number
in a name, as in `matmul-2`, is needed only if there are several launches.

A warp is written as `X/Y/N`: warp `N` of workgroup `(X, Y)`. The tools print warps in the same way, so a
name can be copied into `-w`.

| Command | Question it answers |
| :--- | :--- |
| `profile` | Which instructions run most? How full are their lanes, and how do they use memory? |
| `cost` | How many cycles might it take, and what would the core wait for? |
| `cost --compare` | How would the other targets and made-up hardware do? |
| `times` | Where did instructions really wait? Only for a trace of `just rtl-trace` |
| `memory` | Which loads are scalar, uniform or scattered? How many lines and L1 hits do they need? Does the cache thrash? |
| `memory -w X/Y/N` | Which addresses did one warp access, in order? |
| `warps` | Which warps lose lanes, which instruction caused it, and who waits at barriers? |
| `warps -w X/Y/N` | How did `EXEC` change over the life of one warp? |
| `show` | What did an instruction write? Who wrote this register or address? What led to a fault? |
| `state -w X/Y/N --seq S` | What did every register hold after instruction `S` of a warp? |
| `diff A B` | Where do two runs first differ? |
| `report --open` | Profile, loops, branches and warps as one HTML page that works offline |

`-h` after a command lists its options. The exit code is 1 if `diff` finds a difference, and 2 if a file
cannot be analyzed.

## Examples
```text
just trace show --fault --tail 8                the last steps of the warp that faulted
just trace show -w 0/0/1 --writes v5            history of one register
just trace show --addr 0x1040                   every access to one byte
just trace show --writes v5 --type i32          the same bits, read as another type
just trace cost raster-2 --set memory=100       the same launch with slower memory
just rtl-trace sobel                            the same kernel on the RTL, with real times
just trace times sobel-rtl --top 10             the 10 instructions that cost the most cycles there
just rtl-trace shader-ball                      a shader. shader/ball.pcc is the compiled one
just trace report shader-ball-rtl --open        what each warp did in each cycle of it
just trace memory --space glob --pattern scalar --pattern uniform
                                                loads of one value for a whole warp
```

## How to read the numbers
- **Lanes** and **lane utilization** come from `EXEC`, as in SIM-006. Lanes that a guard such as `@p1`
  switches off still count as active.
- **Lost lanes** are the lanes that `EXEC` switched off in vector instructions. Each is charged to the
  instruction that switched the lane off: the `SAVEXEC` of a branch or loop, or the `SETEXEC` that starts
  an else part.
- **Idle** at a barrier is how many instructions a warp executes fewer than the longest warp of its
  workgroup since the last barrier. It compares work, not waiting time.
- **Paths** are equal if two warps executed the same sequence of `pc` values.
- **Resident warps** in the report are placed in the lowest free row. The rows need not match the warp slots
  of the hardware.
- Lane 0 is on the left in text, and at the top in the report.

## Estimated cycles
`cost` replays the trace on a model of the core (`tools/trace/replay.py`) with the costs in `spec/costs.yaml`
(SIM-014). The model follows the stages of the RTL. Every launch of the 17 kernels and 6 shaders comes out
within 4% of the RTL with its SDRAM, and most within 2%. The furthest off (3.2%) is the launch of `particles` that
adds to crowded pixels with `ATOM_ADD`. With a memory that always takes the same time, each beat of the test
programs is in the same cycle (`tests/test_replay.py`).

- **Fetch:** a warp gets an instruction every 6 cycles at best, has at most 4 of them on their way, and fetches
  nothing behind a branch until that is decided.
- **Choice:** the warps take turns. The next instruction of a warp waits for the registers and predicates that
  it uses, and an access also for one of the 8 places in the memory unit.
- **Beats** are how long an instruction keeps the pipeline busy. A third register can add some.
- **Memory unit:** it serves one lane after the other, in the order of the instructions. A miss requests its
  line word by word and copies it. An `ATOM_ADD` in `GLOB` holds up everything behind it, and one in `LDS` only
  the other kinds of access to `LDS`, for 4 cycles. A result waits for a gap in the pipeline, and stops the
  pipeline after 8 cycles without one.
- **SDRAM:** one word at a time, more for another row, and a queue that can be full.
- **Waits** are cycles in which no warp could issue. Each belongs to one cause: a result (`alu`, `memory` and so
  on), `fetch`, `branch`, `slots` (no place in the memory unit), `write` (the pipeline stopped for a memory
  result) or `launch` (the start and the end). Latency that other warps hide does not appear.
- **Not modeled:** the display, which makes kernels up to 13% slower, and single refreshes of the SDRAM.
- **Your own idea:** try it with `--set`, as in `just trace cost sad --set slots=16`, or add a profile to
  `spec/costs.yaml`. For the changes in `docs/targets/ecp5/limits.md`, the model says the same as the changed RTL
  within 1 point in the mean and 6 at most. It cannot say what a change costs in LUTs or in MHz.

## The time line in cycles
For a trace of `just rtl-trace`, the report begins with a time line. It has one core, and shows what the RTL did
(measured) next to what `cost` estimates from the same trace.

- **Lanes:** the kind of instruction that has a beat, for the RTL and the estimate.
- **Warps:** a row for each resident one, for the RTL or the estimate. A pixel shows the shares of all its cycles.
  Closer, the rows show single instructions with their pc, and hovering says what a warp waited for.
- **Waits** belong to the instruction that follows. They begin after the last beat of the one before. The trace has
  no reasons, so `tools/trace/clock.py` finds them from the program: the result that came last, the branch or barrier
  before, the instruction that kept a place in the scoreboard, or one of the 8 places in the memory unit.
- **Ready, but another warp runs** also has the cycles in which the core stops to write a memory result, because the
  trace does not tell them apart. In the estimate, those are waits for memory.
- **The estimate** gives a whole wait to what came last, and the RTL side can split it. In `matmul`, a warp waits for
  the branch of its loop and then for a place in the memory unit, and the estimate counts all of that as memory. There,
  that explains a difference of some points. In other programs, it can also be an error of the model.
- **Rows** need not match the warp slots of the hardware, and one warp can have another row in the estimate.
- A warp begins when its first instruction is in the scoreboard, so the start of a workgroup is an empty piece before.
- The time line ends after 60,000 instructions, because the page would be too large. The table covers the whole launch.

## Memory accesses
| Pattern | Addresses of the active lanes |
| :--- | :--- |
| `scalar` | One, loaded into an sGPR |
| `uniform` | The same for all lanes, but loaded into a vGPR |
| `one lane` | Only one lane is active |
| `consecutive` | Neighboring elements |
| `strided` | A constant distance apart |
| `scattered` | Anything else |

- **Read-only** is the share of loads whose bytes the launch never writes. If such a load is scalar or
  uniform, `CONST` could hold its data.
- **Hits** come from a direct-mapped L1 of the target (`L1_MODE`), in the order of the trace, as DEC-078
  describes it.
- **Refetched** lines are those that their place in the cache had lost just before, to a line that now has to be
  fetched again as well. If many are, the cache thrashes. The last table says which instructions replace each other's
  lines. The hardware counts the same (DEC-101), also with two cores, where the warps come in another order than in a
  trace. So if `just measure` shows more of them than `memory`, look at how the workgroups are divided.
- **Addresses** counts different ones. Many loads of few addresses mean that warps repeat each other.
- **Step** is the usual distance between two executions by one warp.

## All kernels at once
`just bench --open` runs every stress and example kernel and puts the results on one page: estimated time
lines of the pipeline, the memory bus and each resident warp, what warps wait for, memory accesses, cost
profiles and use of the ISA. `--profile` chooses other costs or hardware.

- **Black in a warp row** means that the warp issues, and **gray** that it is queued behind another warp.
  Colors are the kinds of blocking.
- **Warp time and pipeline idle** differ, because other warps hide most waits. The first says how long warps
  are blocked, and the second what it costs.

## Files for scripts and language models
Every HTML page comes with two files of the same name, made from the same data:

- **`.md`** has the main results as compact tables.
- **`.json`** has all the data of the page. `build/bench.md` ends with a description of its fields.

## The program in the report
- **Loops** come from the program: a branch to itself or backward closes one. A loop covers every pc
  from its head, the branch target, to the last branch back to that head. Nested loops have bars side
  by side.
- **Share** of a loop is the part of all executed instructions at these pcs. It includes inner
  loops, but not functions that the loop calls.
- **Entries** count how often a warp came from outside the loop. **Iterations** are the entries plus
  the branches back to the head, so the last one may be partial, for example if the loop tests at
  its top.
- **Taken** counts how often a branch or call went to its target. `SAVEXEC` and `SETEXEC` with a
  target count as branches. The percentage is for conditional branches. A conditional branch to the
  next pc has no number, because the trace cannot show it. `RET` has no arrow, because its destination is a register.
- Click `→ 30` to go to a branch target and `← 22` to go back. Hover or focus a row to see its
  arrows.
- The stronger the orange of a loop bar, the larger its share. The color of a count compares it with
  the most executed instruction. Hover over a loop bar to see its numbers.
- **Instruction groups** are listed in `tools/trace/listing.py`. A new opcode needs one.

## What `diff` compares
- It compares each warp with the same warp of the other trace, instruction by instruction: `pc`,
  `exec_mask`, `rd_writes` and `mem_ops`. It ignores how warps interleave.
- It reports only the first difference of each warp, because later ones usually follow from it.
- A kernel without races gives the same result for every seed and target, except for values that depend on
  `sr_clock` (SIM-008) or on the order of `ATOM_ADD`s.
- The second trace may lack the header and the last line, as one from RTL may. The program of the first one
  is then used, and only the instructions are compared.

## File format
The first line describes the launch: version, ISA revision, target, stage, seed, kernel descriptor and
program words. The last line says how the run ended, with the message, warp and `pc` of a fault. The lines between are
the records of SIM-007. SIM-013 defines the format.

## Adding an analysis
Write a class with an `add(record)` method. It then works on a file, or on a running simulation through
`Core(trace=analysis.add)`.
