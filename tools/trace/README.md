# Trace Tools

Tools that analyze what a kernel did, from the trace that the simulator writes (SIM-007). They count
instructions, because the simulator has no timing (SIM-009). Only `cost` estimates cycles, from assumed costs, and
`times` shows real ones, from a trace of the RTL.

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
| `memory` | Which loads are scalar, uniform or scattered? How many lines and L1 hits do they need? |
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
just trace show --writes v5 --type q16_16       the same bits, read as another type
just trace cost raster-2 --set memory=100       the same launch with slower memory
just rtl-trace sobel                            the same kernel on the RTL, with real times
just trace times sobel-rtl --top 10             the 10 instructions that cost the most cycles there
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
`cost` replays the trace on a simple core with the costs in `spec/costs.yaml` (SIM-014). Those of `ecp5_85f`
are measured on the RTL (DEC-077). Small loops without memory come out within about 10% of the RTL, or 20% with
`BRA`. Use estimates to compare kernels, targets and ideas, not as a speed.

- **The model:** one pipeline takes one instruction at a time, from the warp that is ready first. A warp waits
  for the registers, predicates and `EXEC` that its next instruction reads. Workgroups launch as space becomes
  free, as in SIM-010.
- **Beats** are how long an instruction keeps the pipeline busy. Bank conflicts, several lines, shared
  multipliers and a third vGPR add beats.
- **Waits** are cycles in which no warp could issue. They are charged to the instruction whose result was
  late. Latency that other warps hide does not appear.
- **Not modeled:** instruction fetch, the time to launch a workgroup, and loads that hit a line which is still
  on its way. The memory unit of the RTL serves one lane per cycle, and the model does not know that
  (ISS-044). A second pipeline can be tried only as `scalar_pipe`, which is its best case.
- **Your own idea:** add a profile to `spec/costs.yaml`. It may change costs and target parameters.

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
