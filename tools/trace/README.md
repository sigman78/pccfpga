# Trace Tools

Tools that analyze what a kernel did, from the trace that the simulator writes (SIM-007). They count
instructions, never cycles, because the simulator has no timing (SIM-009).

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
