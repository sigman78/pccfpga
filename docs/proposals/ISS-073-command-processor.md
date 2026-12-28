# Proposal: One command processor, and kernels that launch kernels

Issue: ISS-073. It takes up section 4 (a queue in order) and section 6 (launches from kernels) of
`docs/proposals/ISS-053-launch-queue.md`, and would replace both.
Status: built. The three questions of section 10 are decided (DEC-135), and the simulator, the command processor with
`LAUNCH` in the RTL (DEC-137, DEC-138) and `launch` in the kernel language (DEC-139) are done. A scene that uses it is ISS-074.
Where the RTL or the language differs from this page, the decisions count.

**Goal:** one part of the hardware decides what runs next, whoever asks for it: the host, the images of a shader, or a
kernel. A kernel asks with a new instruction, `LAUNCH`, and does not wait for what it has launched.

## 1. Recommendations
| Part | Recommendation | Why |
| :--- | :--- | :--- |
| Authority | A **command processor** takes the place of `frame_sequencer`. Only it starts the cores | Today, the host and the images already compete for one launch port. A third source needs one judge |
| What a launch names | The number of a kernel in a **table** that the host fills | The host still checks all sizes (TGT-002), and an entry is 3 words and not 9 |
| Instruction | `LAUNCH [rs1 + rs2 + imm16], rs3`: kernel and grid in the sum, address of the arguments in `rs3` | An indirect call: the number may be computed. It fits the format and the path of a store |
| Order | What a kernel launches runs **before the next entry of the host** | Otherwise an image would be shown before the work for it is done (section 4) |
| A full queue | A **fault**. `LAUNCH` never waits | The queue only empties after the running launch, so waiting could never end |
| Launches side by side | Not now (ISS-052) | One authority is what it would need later, and nothing here is in its way |

**What it brings:** programs whose next step depends on the last one no longer need the host. `bfs` is the example: its
cores work for 0.45 ms, and its host needs at least 13 ms to start its 5 launches. Shaders with one launch per image
gain nothing.

## 2. How it fits together
![The command processor and those who hand launches to it](../diagrams/command-processor.svg)

- **Kernel table:** 32 kernels, each with the fields of the descriptor (ARCH-050) that do not change from launch to
  launch: `entry_pc`, `block_dim`, `vgpr_count`, `lds_bytes` and `const_size`. The host writes and checks them when it
  loads the program.
- **Queue of the host:** 32 entries, `LAUNCH` or `SHOW`, as in section 4 of ISS-053.
- **Queue of the kernels:** 32 entries, only `LAUNCH`.
- **Images of a shader:** `RUN` stays. When both queues are empty, the command processor itself makes the entries for
  the next image: write the shader parameters, `LAUNCH`, `SHOW`.
- **Memory:** the table (32 x 8 words) and both queues (64 x 4 words) fill exactly one EBR of 512 words. 113 of 208 are
  in use.

It never reads global memory. All that it needs comes with the entry or is in the table.

## 3. The instruction
```text
LAUNCH [rs1 + rs2 + imm16], rs3
```

| Bits of the sum | Meaning |
| :--- | :--- |
| 7-0 | Number of the kernel |
| 19-8 | `grid_dim.x`, in workgroups |
| 31-20 | `grid_dim.y` |

- **`rs3`** is the `const_base` of the new launch. Its size is in the table.
- **Once per warp:** like a control instruction (ISA-043), it needs uniform sources and `pred = 0`, and it ignores
  `EXEC`. A kernel that wants to launch once branches around it in all warps but one.
- **No result.** The kernel cannot find out when the launch runs or ends. To go on afterwards, it launches a second
  kernel behind it.
- **A grid** has at most 4,095 workgroups each way. The largest one now has 1,200 in all. **A grid of 0** does nothing.
  So a list that has become empty ends a chain by itself, without a branch.
- **Opcode:** `0x34` is free, next to `LD`, `ST`, `ATOM_ADD` and the reserved `TEX`.

### What the new launch sees
Everything that its parent has written, because it starts only after its parent has ended and memory has answered
(ARCH-051). Its `CONST` cache is empty (ARCH-046). So the parent may write the arguments of the new launch with ordinary
stores, before or after `LAUNCH`. It must not write its own `CONST` region, as today. So a loop of launches uses two
blocks of arguments in turn.

### In the kernel language
```c
if (column == 0) launch expand[groups, 1](passes[next]);
```
`expand` is another kernel of the same program, `[groups, 1]` its grid, and `passes[next]` a record in `global` memory
that has its arguments. The compiler reports an error if a value differs between the threads of a warp. It gives the
numbers to the kernels, and `Board` fills the table. A plain launch by the host stays as it is.

## 4. Order
**A launch of the host is done when all that came out of it is done.** This one rule has three parts:

1. The entries of kernels run first, in the order in which they arrive.
2. Only when there are none and the cores are idle, the next entry of the host starts.
3. `DONE` counts entries of the host. So it goes on only when the whole family has ended.

![The order of launches in a search, without the host](../diagrams/launch-order.svg)

**Why not a single queue in order of arrival?** The host may have handed over `LAUNCH scene` and `SHOW` together. If the
scene launches a second pass, that would come after `SHOW`, and the display would get half an image. It is still one
authority. It only has two waiting lines, with a fixed rule between them.

- **Two launches of one warp** keep their order.
- **Launches of different warps** come in any order, because warps do. A program must not depend on it, as with the
  order of `ATOM_ADD` (ARCH-044). In co-simulation, the simulator takes the order of the RTL, as it does there.
- **One launch at a time:** each still has both cores.

## 5. Example: `bfs` without the host
Now, the host reads the size of the next level, clears it, writes the arguments, and launches again. A small kernel with
one warp does the same:

```c
struct Pass { u32 now; u32 next; u32 count; u32 level; };

kernel void step(global u32 tail[1], global Pass passes[2], u32 level) {
    if (column == 0) {
        u32 count = tail[0];
        ...  // the arguments of the next pass, and tail[0] = 0
        launch expand[(count + 31) >> 5, 1](passes[next]);
        if (count != 0) launch step[1, 1](steps[next]);
    }
}
```

| | Time | Where it is from |
| :--- | ---: | :--- |
| The 5 launches of `expand` | 34,051 cycles, 0.45 ms | Board with two cores at 75 MHz |
| `step`, for each level | 410 cycles, 5 us | RTL, with 4 stores in place of 2 launches |
| A launch that does nothing | 33 cycles | RTL |
| The host, for each level | at least 3 round trips, 2.7 ms | Calculated from the 0.9 ms of ISS-053 |

So `bfs` would take about 0.5 ms and not about 14. This is an estimate, and its host was never timed.

**Built (DEC-138):** in simulation of the whole unit, the search takes 36,836 cycles with two cores, in 10 launches. That is
0.46 ms at 80 MHz. The board needs 37,275 cycles at most, or 0.47 ms, and found the right levels in 10 of 10 runs.

**This is also why the command processor need not read memory.** Other hardware has indirect launches, whose grid is
read from memory when they start. Here, a kernel of 410 cycles does that, and can compute as well.

### Other uses
- **`mesh`:** a small kernel after `setup` launches `tile` only for the tiles that have triangles, from a list. The
  matrices still come from the host.
- **Scenes with several passes:** a scene draws lists of lights or a smaller image first, and launches the pass that
  shows it. `RUN` then repeats all of it for each image, without a change to the host.
- **Work without an end:** a simulation launches itself again and again, and the host only looks at the results.

## 6. In hardware
`LAUNCH` goes the way of a store, through the memory unit and `memory_port`. The port hands it to the command processor,
and not to the SDRAM.

- **It cannot come too late.** A core is only done when every request has its answer. So the entry is in the queue
  before the command processor can see that the launch has ended.
- **Waiting is solved.** If both cores launch in the same cycle, one waits at the port, as with any store.
- **Little is new in the cores:** one more kind of request, and up to 9 more bits of address on its way to the port. The
  check for misaligned addresses must leave it out.
- **Cost:** 1 EBR, and about 200 to 400 LUTs. The LUTs are a guess. The chip is 84% full.
- **Clock:** `memory_port` chooses between users in one cycle, and nothing may be added there. The start of a launch has
  been a slow path before, and does not change.

The other way is wires from each core to the command processor. That needs 60 to 70 flip-flops in each core, a way to
hold back a second `LAUNCH`, and a promise that none is on its way when the launch ends.

## 7. Faults and ends
| Case | What happens |
| :--- | :--- |
| The queue of the kernels is full | Fault, with a new cause. The status has the number of the kernel that found no room. The pc is not known |
| The number is not in the table | Fault, the same |
| `rs3` is not a multiple of 4 | Fault for a misaligned address, in the core (ARCH-042) |
| A fault in a launch | All stops until a reset, as today (DEC-079). The entry after the last in `DONE` is the one at fault |
| Kernels that launch each other for ever | Allowed. `STOP` in `CONTROL` drops all entries that wait or arrive, so the chain ends after the running launch, without a reset |

**32 waiting launches are enough for steps, and not for one launch per thread.** Many small pieces of work belong into
one list and one launch with a large grid. That is also faster, because each launch empties the caches and starts with
both cores idle.

## 8. What else was considered
| Idea | Why not |
| :--- | :--- |
| `LAUNCH` gets the address of a full descriptor in `GLOB` | The command processor must read memory and check every field, because no host has seen them. It gains free sizes for each launch, which no program needs |
| A store to a special address, without a new instruction | The simulator, the static checker and the compiler could not tell it from a store, and a wrong pointer could launch something |
| `LAUNCH` says whether there was room | The warp must wait for the answer, and each kernel needs a plan for "no". A fault finds the mistake at once |
| The new launch starts while its parent runs | Needs launches side by side (section 5 of ISS-053), and its parent could not hand over data without a new kind of barrier |
| A call that returns | The registers of the warp would have to wait somewhere. `CALL` and `RET` exist for code in the same warp |

## 9. Plan
| Step | Work | Goes on if |
| :---: | :--- | :--- |
| **0. Decide** | Done: section 10 | |
| **1. Simulator** | Done, in `sim/command.py`: the table, both queues and `LAUNCH` in the spec, the assembler and `sim/`. `bfs` with `step` | `bfs` finds the same levels as its reference |
| **2. Command processor** | Done (DEC-137): 44.2 and 48.5 images/s at 80 MHz, which is all that the cores allow. The host's side only: table, queue, `SHOW`, `DONE`. Shaders keep working | `mesh` and `particles` reach 95% of what the cores allow: 32 and 41 images/s |
| **3. `LAUNCH` in the RTL** | Done (DEC-138). Memory unit, port, second queue, faults. Tests: a full queue, both cores at once, a `LAUNCH` as the last instruction before `EXIT`, a grid of 0, a chain with `STOP` | Co-simulation passes |
| **4. Clock** | Done: 7 of 8 (core 79.0 / 82.9 / 84.1 MHz). `just bitstream --check` | At least 6 of 8 placements reach every clock (DEC-083) |
| **5. Language** | Done (DEC-139): `launch` in the compiler, and `bfs` in the kernel language as `search`. The scene is ISS-074 | |

Step 2 is of use without step 3. Step 0 of ISS-053, fewer round trips in software, would no longer be needed.

## 10. Decided
The user decided these on 2026-12-27, all as recommended (DEC-135):

1. **A full queue is a fault.** The other way was a result that says "no room".
2. **Launches of kernels go before the next entry of the host.** With a single queue in order of arrival, a program with
   several passes must not hand over `SHOW` before its last pass.
3. **The table has 32 kernels,** with all but the grid and the arguments fixed for each. The same code with two sizes of
   workgroup takes two places in the table.
