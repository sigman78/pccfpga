# Shader Unit

A small Shadertoy in hardware: a kernel computes the color of every pixel from its position and the time, and the
result appears on the display of a ULX3S board (DEC-081). The core stays a general one. The same unit runs any other
kernel, too.

## Try it
| Command | What it does |
| :--- | :--- |
| `just shader --list` | List the shaders |
| `just shader ball --time 3.3` | Draw one image with the simulator into `build/shader/ball.png` |
| `just bitstream --load` | Build the unit for the ULX3S and load it, into the FPGA only and not into its flash. `report.md` and `report.json` in `build/shader/default/` have size and clocks |
| `just shader ball --board /dev/ttyUSB0` | Run a shader on the board. It stays on the display |
| `just shader --board /dev/ttyUSB0 --check` | Draw images on the board, read them back and compare them with the simulator, bit for bit |

The picture has 320 × 240 pixels, shown twice as large at 640 × 480 on the GPDI connector (DVI). FIRE1 on the board
resets everything, and the other buttons are a uniform.

## Write a shader
There are two ways. The kernel language is shorter and picks registers and instructions by itself:
[`lang/README.md`](../lang/README.md). `just shader shader/plasma.pcc` draws a file in it.

The other way has full control. A shader is a Python function that emits instructions for one pixel. Add it to
`shader/gallery.py`:

```python
def rings(t: Toy) -> Reg:
    x, square = t.x(), t.vreg("f16")
    t.FMA.f16(square, x, x, C.sr_zero)
    t.FMA.f16(square, t.y, t.y, square)
    return t.rainbow(square)
```

- **Position:** `t.x()` and `t.y` are `f16`, with 0 in the middle and 1 for the height of the image. `t.column()` and
  `t.row` are integers.
- **Time:** `t.phase(speed)` goes from 0 to 1 again and again, and `t.wave(...)` swings. `t.uniform(Uniform.TIME)` has
  seconds in `q16.16`.
- **Input:** `t.uniform(Uniform.BUTTONS)`, and `t.parameter(n)` for values that the host may change at any time.
- **Color:** `t.rgb`, `t.levels` or `t.rainbow`.
- **Everything else** is the DSL of `sim/asm.py`, with loops and branches.

**How it is fast (DEC-082):** each warp draws one row, 8 pixels at a time in a loop. Constants, uniforms, `y` and what is
computed inside `with t.setup():` go before the loop. They run once per row, most of them as scalar instructions, which
take 1 cycle and not one for each group of lanes. So put everything there that does not depend on x.

## Speed
Measured on the board on 2026-12-23, each shader for 40 s: core at 75 MHz with 4 physical lanes, 320 × 240 pixels. The
display shows 59.5 images per second, and faster shaders wait for it. No line of the display was ever late.

| Shader | Images per second | Cycles per image | Fastest possible, at the slowest image | Shows |
| :--- | ---: | ---: | ---: | :--- |
| `gradient` | 59.5 | 185,000 to 186,000 | 403 | Integers only. A quarter of the time goes into memory |
| `plasma` | 59.5 | 627,000 to 633,000 | 118 | Sines and a square root |
| `blobs` | 59.5 | 721,000 to 726,000 | 103 | Reciprocals |
| `ball` | 59.5 | 1,092,000 to 1,166,000 | 64 | A reflecting ball with shadow, solved exactly |
| `julia` | 50.8 | 1,040,000 to 2,193,000 | 34 | A fractal in `q8.24`, up to 32 rounds, that lanes leave at different times. Its cost changes with its shape |
| `lattice` | 9.1 | 7,642,000 to 8,798,000 | 8.5 | A ray that takes up to 20 steps, through endless balls |

`just shader NAME --board PORT --seconds 40` repeats this.

With two cores (`just bitstream --cores 2`), an image takes about half the cycles. `lattice` then draws 18.2 images per
second, and `julia` keeps up with the display. `gradient` gains nothing, because the SDRAM limits it, and some of
its images take 7% more cycles.

In all but `gradient`, vector arithmetic fills more than 75% of the cycles (measured in simulation), so more lanes or a
faster clock would help, and faster memory would not.

## The hardware
[`docs/microarchitecture.md`](../docs/microarchitecture.md) has pictures of the unit, the core and the way to memory.

![Blocks of the shader unit](../docs/diagrams/shader-unit.svg)

- **`frame_sequencer`** writes the uniforms of an image, launches the kernel, waits, and hands the image to the display.
  Three framebuffers are used in turn.
- **`memory_port`** joins the requests of host, sequencer and cores. Answers come in order.
- **More than one core** is possible: `just bitstream --cores 2`. They share each launch, see
  [`docs/microarchitecture.md`](../docs/microarchitecture.md#several-cores).
- **`sdram_port`** gives the display priority and makes two 16-bit accesses out of one.
- **Clocks:** the core has its own, `--mhz`. Memory runs at 100 MHz and the display at 25 MHz.
- **`rtl/pvrfpga/`** has the parts from the project pvrfpga: SDRAM controller, display output, serial port and clock
  crossings.

## Performance counters
The hardware counts what each launch or image spends its cycles on (DEC-086). `just shader NAME --board PORT` prints a
summary, `just measure` does it for all kernels, and `Board.counts()` returns everything. The counters are 32-bit
registers from number 25 on, in the order of `shader/counters.py`. They start at 0 with each launch, read as 0 while it
runs, and stay until the next one.

**Kinds of cycles.** Each cycle has one, so they add up to `CYCLES`:

| Kind | An instruction has a beat |
| :--- | :--- |
| `integer`, `multiply`, `f16`, `sfu` | It is computed by this unit. `sfu` includes `SHFL` |
| `memory` | `LD`, `ST` or `ATOM_ADD` |
| `control` | Branches, `SAVEXEC`, `SETEXEC`, `BAR` and `EXIT` |
| `operand` | The third operand is read in advance |

| Kind | No instruction has one |
| :--- | :--- |
| `wait_math`, `wait_integer` | A warp waits for a result: of a product, an `f16` or the `SFU`, or any other that is not from memory |
| `slots` | A warp could access memory, but 8 accesses are not finished |
| `wait_memory` | The warps wait for what memory instructions load |
| `write` | The lanes are held, because results of the memory unit wait for the write port of the registers |
| `wait_branch`, `wait_fetch` | A warp waits for its next instruction, after a branch or otherwise |
| `wait_barrier` | The warps wait for each other |
| `issue`, `empty` | No warp had to wait, or none is there |

**Access states.** For each cycle of `slots`, `wait_memory` and `write`, what the oldest access does:

| State | The oldest access |
| :--- | :--- |
| `load`, `store` | Moves the data of one lane after the other |
| `atomic` | Is an `ATOM_ADD` |
| `line`, `copy` | Waits for its line from the SDRAM, or copies it into the cache |
| `queue` | Waits because the SDRAM takes requests too slowly. These are mostly stores |
| `gap` | Is done, but the pipeline uses the write port |
| `stages` | Passes the stages around the memory unit, which take a fixed time |

**Events:** `instructions`, and of these `scalar` (once per warp), `loads`, `stores` and `atomics`; `lanes` that the
memory unit served, `lines` and `writes` that it requested, and `bus_busy` cycles in which a request waited for the bus.

- **A wait says where time was lost, not what a change would win.** Another limit may take its place. Compare two runs
  with `just measure --against FILE` for that.
- **If warps wait for different things**, the first in this order counts: `write`, `wait_math`, `wait_integer`, `slots`,
  `wait_branch`, `wait_fetch`, `wait_memory`, `wait_barrier`. So a wait for memory only shows if no warp waits for less.
- **Several cores** have counters each. The host writes the number of a core to register 63, and then reads those of this
  core. Tables show the sum, as shares of the cycles of all cores. A core that has no more work counts `empty`.
- **Not counted:** what the SDRAM itself does, and the display. They have another clock. `just bottlenecks` shows them in
  simulation.

## Other kernels
`Board.compute(words, kernel)` in `shader/board.py` runs any kernel once and returns its cycles. `Board.write` and
`Board.read` move its data. Memory from 1 MB to 32 MB is free at 320 × 240
pixels. If an instruction is wrong, `BoardError` names it (ARCH-052), and the next `load` or `compute` resets the core.

## The serial line
3,000,000 baud, 8 data bits, no parity. All numbers have the lowest byte first.

| Command | Answer |
| :--- | :--- |
| `W`, address (4 bytes), number of words (2 bytes), the words | `K` when all are written |
| `R`, address (4 bytes), number of words (2 bytes) | The words |

The highest 4 bits of the address choose memory (0), the program (14) or registers (15). `Register` in `shader/unit.py`
lists the registers. A command that stops in the middle is forgotten after about 0.1 s.
