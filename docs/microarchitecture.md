# Block Structure of the Core and the Shader Unit

How the RTL is built, for work on its speed. The code is the source, and this page follows it: what the parts must do is
in `docs/architecture.md`, and what they cost on the chip in `docs/targets/ecp5/README.md`. Numbers are those of the
shader unit on the ULX3S: two cores at 75 MHz, with 4 physical lanes each.

The pictures come from `docs/diagrams/*.mmd` (Mermaid). After a change, `just diagrams` draws them again. In all of them,
a thick line is a queue with its size, and a dotted line is a signal back.

## Shader unit
`rtl/shader/shader_unit.sv`. Three clocks without a fixed relation.

![Blocks of the shader unit in three clock domains](diagrams/shader-unit.svg)

## Core
`rtl/gpu_core.sv`. Every instruction passes the same stages, and only memory instructions leave them. The
picture shows one of the two cores.

![Pipeline of the core](diagrams/core-pipeline.svg)

- **Fetch** has one instruction of each warp at a time. The next one can start when decode knows the next `pc`.
- **Issue** starts one instruction at a time, from any warp. It then has the lanes for its beats.
- **`ADD.f16`, `SUB.f16`, `FMA.f16` and `SFU`** need half the beats, because each lane has two units for them (DEC-100). The
  second one works on the thread of the next beat. The vGPRs of even and odd beats are in different block RAMs, so both
  can be read and written at once.
- **A result** can be used 10 cycles after the last beat, whatever computed it. The scoreboard learns of it at x5, early
  enough for the next reader to find it in the register.
- **A branch**, or an instruction that writes `EXEC`, stops fetch for its warp until x1.
- **Memory results** have no write port of their own. They wait for a cycle in which no other instruction writes, and
  after 8 cycles they stop the pipeline to get one. A store, or an `ATOM_ADD` without a destination, writes nothing
  and does not wait (DEC-088).

## Memory path
`rtl/lsu.sv`, then `rtl/shader/memory_port.sv` and `rtl/shader/sdram_port.sv`.

![From a memory instruction to the SDRAM and back](diagrams/memory-path.svg)

- **All address spaces share one path**, in the order of issue. An `LDS` access waits behind a `GLOB` load that misses.
- **`GLOB` and `CONST`** pass one lane per cycle, whatever the number of physical lanes (ISS-044). A vector access takes
  8 cycles.
- **`LDS`** has `LDS_BANKS` banks (DEC-093). Lanes of a beat pass in one cycle if they need different banks, or load the
  same word. So a vector access takes 2 cycles with 4 physical lanes, and up to 8 if its lanes need the same bank.
- **The cache** has two ways of 2 KB for `GLOB` and one for `CONST`, with lines of 32 bytes (DEC-105). So two lines that
  are a multiple of 2 KB apart can both stay in `GLOB`, and a third one replaces the line that came first. The tags are
  compared before the access enters the queue, and the way goes with it. So only one way is read.
- **A store to `GLOB`** sends a request for each active lane. Stores are not merged.
- **An `ATOM_ADD` to `GLOB`** does so, too, because `memory_port` adds. A unit with one core adds in its cache: it loads
  the line, and then sends the sum. Until then, no lane behind it goes on.
- **An `ATOM_ADD` to `LDS`** takes one cycle for each lane. It writes the sum 4 cycles after it has read, and
  other kinds of access to `LDS` wait for that (DEC-092).

## Limits
Each of these can hold back the parts before it. The names are those in the RTL.

| Where | Name | Size |
| :--- | :--- | ---: |
| Warp slots | `MAX_WARPS` | 8 |
| Scoreboard, for each warp | `ENTRIES` | 4 instructions |
| Memory instructions that are not finished, of all warps | `SLOTS` | 8 |
| Steps between check and tag. One is a lane, or lanes of `LDS` that pass together | `WAITING` | 8 |
| Steps that wait for data | `QUEUE` | 16 |
| Lines on their way | `FILLS` | 4 |
| Requests that wait for the bus | `REQUESTS` | 16 |
| Requests of the core without an answer | `ANSWERS` | 32 |
| Requests of all users without an answer | `DEPTH` of `memory_port` | 64 |
| Requests between the clocks | FIFO in `sdram_port` | 16 |
| Atomic additions of all cores, only with several | `ATOMICS` of `memory_port` | 8 |

Which of them memory accesses reach is in `docs/targets/ecp5/memory.md`. What they cost real kernels is in
`docs/targets/ecp5/bottlenecks.md`, and what a larger limit would gain in `docs/targets/ecp5/limits.md`.

## Several cores
The bitstream for the ULX3S has two cores (DEC-091), and `just bitstream --cores 1` builds it with one. `CORES` of
`shader_unit` sets their number. Both run the same launch (DEC-090):

- **The next workgroup goes to the core that has room for it.** Both dispatchers count through the same workgroups in
  row-major order. A core with enough free slots claims the next one, but only in its own turn, once every 4 cycles.
  Then both go on to the one after it. A workgroup stays on its core, with its `LDS` and its barriers.
- **A launch starts on both cores at once, and ends when both are done.** One of them can be without work at the end. A
  launch with one workgroup uses one core.
- **Each core has its own program memory and caches.** Nothing keeps the caches equal, and nothing has to: workgroups see
  what others wrote only after the launch (ARCH-043), and every launch starts with empty caches.
- **`memory_port` does the atomic additions**, because those of all cores count (ARCH-044). The request is a read. When
  its answer comes, the port adds and writes the sum, and until then no core gets to this word. The core gets the old
  value, and updates its cache. Up to 8 can be on their way, so nothing behind them waits as it does in a single core.
- **The cores take turns at the memory port**, of up to 16 requests. The SDRAM has one open row, and takes 8 of its
  cycles to open another. With turns of one request, the shader `gradient` took 3 times as long.

How much faster two cores are, and how much they disturb each other at the SDRAM, is in
[`docs/targets/ecp5/counters.md`](targets/ecp5/counters.md#one-core-and-two).

## Performance counters
`event_unit` watches the core and gives every cycle one kind, and `perf_counters` counts them for the host (DEC-086).
`shader/README.md` lists the counters.

- **They follow the core and never hold it back.** Everything goes through two registers first, so all counters are late
  by the same few cycles.
- **Each warp remembers what it waited for.** From the end of a wait to the first beat it takes about 4 cycles more, and
  they belong to that wait.
- **A warp behind a branch can wait for memory.** If all its entries in the scoreboard are in use and the oldest is an
  access, that access counts and not the branch. Before DEC-088 it was the branch.
- **A second memory of tags finds refetched lines** (DEC-101). It has the tag that each set lost last. A miss that asks for
  just that one is a line that takes turns with another. Nothing but the counter reads it. The bitstream has it only with `--refetched` (DEC-104).
- **Only 6 bits of each counter are in flip-flops.** They are added to 32-bit totals in one block RAM, one counter in each
  cycle. 34 whole counters in flip-flops took 2,700 LUTs instead of 1,400.
- **Their cost in clock is in `docs/targets/ecp5/README.md`**, and what they say about real kernels on the board in
  `docs/targets/ecp5/counters.md`.
- **They agree with `just bottlenecks`,** which knows the future and so charges each idle cycle to the instruction that
  really came next. In the mean over 31 launches, 4% of the cycles get another kind.
