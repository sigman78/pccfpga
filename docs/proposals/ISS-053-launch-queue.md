# Proposal: A queue of launches (command processor)

Issue: ISS-053. Section 5 is about ISS-052.
Status: the queue of section 4 is built in another form, as part of `docs/proposals/ISS-073-command-processor.md` (DEC-137). This page
stays for section 5, which ISS-052 needs. The rest is as it was proposed. **Step 2 is only theoretical for now.**

**Goal:** the host hands over many launches at once and goes on with other work. The cores no longer wait for the serial
line between two launches.

## 1. Recommendations
| Step | Change | Gain | Recommendation |
| :---: | :--- | :--- | :--- |
| 0 | The host sends more per round trip. No RTL | `mesh` 19.8 to about 28 images/s, `particles` 28.8 to about 36 | **Do it first** |
| 1 | A queue in the shader unit, worked off strictly in order | At most 32 and 41 images/s | **Build it**, if step 0 leaves more than 10% |
| 2 | Launches that overlap, with their dependencies (ISS-052) | At most the `empty` time of section 5 | **Theoretical.** Not planned |
| 3 | Launches whose size or existence a kernel decides | Not estimated | **An idea for later** |

**A queue in order is enough for any graph of dependencies.** If the host submits every launch after those that it
needs, the results are right. Both cores already share the workgroups of each launch, so running two launches at a time
only helps while a core has nothing to do.

## 2. The problem
`programs/display.py` draws `mesh` and `particles` at 320 x 240 on the board, with two cores at 75 MHz. One image takes
several launches, and the host starts each of them over the serial line. Measured over 45 s:

| Program | Images/s | Time of an image | Cores run | Rest | Round trips |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `mesh` | 19.8 | 50.5 ms | 30.9 ms | 20 ms | about 17 |
| `particles` | 28.8 | 34.7 ms | 24.4 ms | 10 ms | about 12 |

- **Latency is the problem, not bandwidth.** The rest fits about 0.9 ms for each round trip. In `mesh`, 4 ms more go
  into sending 300 zeros for the counters of the tiles. This split is calculated: no single round trip was timed.
- **The display does not hold the images up.** There are three framebuffers, and both programs draw slower than it
  shows.
- **Shaders do not have this problem.** The sequencer repeats their only launch without the host.

## 3. Step 0: fewer round trips, in software
All of this follows from reading the RTL and still has to be tried.

- **Send writes together.** `host_port` takes the next command while it sends the `K` of a write. A read must come last,
  because bytes that arrive during its answer are lost.
- **Prepare the next launch while one runs.** The cores copy the descriptor when a launch starts, and `CONTROL` keeps a
  `LAUNCH` until the unit is idle. So one launch can already wait. The host must first see that the one before has
  started.
- **Upload the data of the next image early.** Matrices and centers then need a copy for each image on its way.
- **Clear the counters of the tiles with a kernel.**

Short launches, such as `transform`, still end long before the host can send the next one. That is left for step 1.

## 4. Step 1: a queue in order
It extends `rtl/shader/frame_sequencer.sv`, which already starts launches and changes framebuffers. The cores stay as
they are: every launch still starts with empty caches and ends when memory has answered everything (ARCH-046).

### Entries
An entry has 16 words, so 32 entries fit into one EBR of `512x32`. The highest 4 bits of the address choose the queue
(13, which is free). One `W` command can write many entries.

| Word | `LAUNCH` | `SHOW` |
| ---: | :--- | :--- |
| 0 | Kind: 1 | Kind: 2 |
| 1 | 0. Reserved for step 2 | 0 |
| 2-10 | The descriptor, in the order of the registers `ENTRY_PC` to `CONST_SIZE` | Word 2: address of the framebuffer |
| 11-15 | 0 | 0 |

- **Order is the default.** A 0 in word 1 means "after everything before it". Step 2 could use the word for launches
  that need not wait, and host programs written for step 1 would stay right.
- **`SHOW`** hands a finished image to the display. It waits as long as an older image still waits for the display,
  which is the rule of today. If the host uses three framebuffers in turn, no launch draws into the one that is shown.

### Registers
Numbers 59 to 62 are free.

| Register | Meaning |
| :--- | :--- |
| `SUBMITTED` | Entries that the host has handed over, as a running count. Writing it starts the work |
| `DONE` | Entries that are finished, as a running count. Read only |

- **Finished or not:** entry number `n` is done when `DONE` has reached `n`. The host has to ask, because the serial
  line has no interrupts.
- **Free space:** the host keeps `SUBMITTED - DONE` at 32 or less.
- **Image and run modes** stay for shaders. The queue only works while neither is on.

### Rules for the host
- **Data:** a buffer that an entry uses, also its arguments, must not change until the entry is done. Several images on
  their way need several copies.
- **Program:** all kernels of the queue are in the program memory together, at their own `entry_pc`. A new program needs
  an empty queue.
- **Limits:** the host checks each launch before it submits it, as today (TGT-002). One above the limits would never
  end.
- **Latency:** more images in the queue make input take effect later. Two or three are enough here.

### Faults
A launch with a fault does not end (DEC-079), so the queue stops there by itself. The entry after the last one in `DONE`
is the one at fault, and the `FAULT` registers say where. A reset of the core empties the queue and sets both counts to
0. Nothing after the fault runs, whether it depends on it or not. **This needs a decision**, but skipping only what
depends on the fault would need the dependencies of step 2.

### Counters
`CYCLES` and the performance counters describe the last launch only. `just measure` therefore keeps starting launches
one by one. If the cycles of each entry are needed, the unit can write them into a small memory with one word per entry.

### Bandwidth
An image of `mesh` needs 5 entries (4 launches and `SHOW`) or 6 with a kernel that clears the counters. With 36 words of
matrices, that is about 550 bytes, or 2 ms at 3,000,000 baud, while the cores need 31 ms.

### In software
- `Board` gets `submit`, which returns the number of the entry, and `wait` for a number. `programs/display.py` uses them.
- The same calls run on the simulator, one launch after the other.

## 5. Step 2: launches that overlap (theoretical)
**Not planned.** This section keeps what is known, so that nobody has to find it again.

The idea: an entry says which of the last 8 or so it does not wait for, and a core without work starts on the next entry
that is ready.

### What it could gain
No more than the time in which a core is `empty`. These are the baselines of the board with two cores
(`docs/targets/ecp5/baseline/board-2.json`), as shares of the time of both cores. `mesh` and `particles` are small there
(64 x 64 and 64 x 48) and were measured before the last changes to the compiler.

| Program | `empty` | Could overlap get it back? |
| :--- | ---: | :--- |
| `particles` | 0.8% | Hardly anything to gain |
| `mesh` | 2.4% | A part of it |
| Shaders, by hand and compiled | 5.8% to 10.2% | Only with the next image, which needs its own uniforms |
| `bfs` | 32.4% | Not by itself: each launch needs the one before. Only unrelated work could fill the gap |

### What it would take
- **Joining later:** each core counts the workgroups itself. That works only because all start in the same cycle. The
  count would have to be shared, or be handed to a core that joins.
- **Changing the launch:** `PREPARE` in the dispatcher divides vGPRs and `LDS` and numbers the threads for one launch.
  So a core must be empty first. Two launches in one core would be much harder still.
- **What exists once:** the descriptor, the reset, the reported fault and the count of cycles belong to all cores. The
  performance counters rely on that too.
- **Memory:** a core must empty its cache whenever it starts on a launch. A launch is done when every core that worked
  on it has its answers from memory.
- **Clock:** the start of a launch already is the slowest path of the core in one of 8 placements (`launch_ready` of one
  core to `lds_next` of the other). This change adds logic right there.
- **Mistakes of the host:** hardware cannot see a missing dependency. The simulator would have to check that launches
  that may overlap do not touch the same bytes.

### When to look at it again
When a real program on the board, with step 1, leaves the cores `empty` for more than 15% of the time, and has launches
that do not depend on each other.

## 6. Step 3: launches from kernels (idea)
- **Indirect launches:** the grid comes from global memory, so one kernel decides how much work the next one gets. This
  is what `bfs` lacks: its host reads the size of the next level before it can launch it.
- **A queue in global memory:** longer lists, or one that repeats and draws images without a host.

Both need the sequencer to read global memory, and today it only writes there. A grid from memory also has to be checked
in hardware, because the host no longer sees it (TGT-002). A grid of 0 would have to be allowed, and do nothing.

## 7. Plan
| Step | Work | Goes on if |
| :---: | :--- | :--- |
| **0. Software** | Section 3, in `shader/board.py` and `programs/display.py`. Measure both programs again | The host still costs more than 10% of the images/s that the cores allow |
| **1a. Decision** | A `DEC` for the entries, the registers and what a fault does | |
| **1b. RTL** | Section 4. Tests for a full queue, counts that wrap around, `SHOW` while an image waits, a fault in the middle, a reset, and a change between queue and shader | Tests of the shader unit pass, and images are equal to those of the simulator |
| **1c. Clock** | `just bitstream --check` with two cores at 75 MHz | At least 6 of 8 placements reach every clock (DEC-083) |
| **1d. Board** | `programs/display.py` with the queue | `mesh` and `particles` reach at least 95% of what the cores allow |

Steps 2 and 3 have no place in this plan.
