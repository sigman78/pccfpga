# Shader Unit

A small Shadertoy in hardware: a kernel computes the color of every pixel from its position and the time, and the
result appears on the display of a ULX3S board (DEC-081). The core stays a general one. The same unit runs any other
kernel, too.

## Try it
| Command | What it does |
| :--- | :--- |
| `just run` | List all programs, with the shaders and scenes |
| `just run ball --time 3.3` | Draw one image with the simulator into `build/images/ball.png` |
| `just bitstream --load` | Build the unit for the ULX3S and load it, into the FPGA only and not into its flash. `report.md` and `report.json` in `build/shader/default/` have size and clocks |
| `just run ball --board /dev/ttyUSB0` | Run a shader on the board. It stays on the display |
| `just run shaders --board /dev/ttyUSB0 --check` | Draw images on the board, read them back and compare them with the simulator, bit for bit |

The picture has 320 × 240 pixels, shown twice as large at 640 × 480 on the GPDI connector (DVI). FIRE1 on the board
resets everything, and the other buttons are a uniform.

## Write a shader
There are two ways. The kernel language is shorter and picks registers and instructions by itself:
[`lang/README.md`](../lang/README.md). `just run plasma` draws a shader in it, and `just run my/own.pcc` any file.

The other way has full control. A shader is a Python function that emits instructions for one pixel. Add it to
`programs/shaders/gallery.py`:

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
  seconds in `q16`.
- **Input:** `t.uniform(Uniform.BUTTONS)`, and `t.parameter(n)` for values that the host may change at any time.
- **Color:** `t.rgb`, `t.levels` or `t.rainbow`.
- **Everything else** is the DSL of `sim/asm.py`, with loops and branches.

**How it is fast (DEC-082):** each warp draws one row, 8 pixels at a time in a loop. Constants, uniforms, `y` and what is
computed inside `with t.setup():` go before the loop. They run once per row, most of them as scalar instructions, which
take 1 cycle and not one for each group of lanes. So put everything there that does not depend on x.

## Draw a whole scene
A pixel shader computes every pixel alone. A *scene* is a kernel that draws blocks of pixels, so they can share work. It
runs without the host as well, because the unit writes its parameters for every image:

```c
const WIDTH = 320;
const HEIGHT = 240;
const BLOCK_X = 2;
const BLOCK_Y = 12;

kernel void cistern(global u32 image[], u32 frame, q16 time, u32 buttons) { ... }
```

Each thread draws `BLOCK_X` × `BLOCK_Y` pixels, at `column` and `workgroup_y`. A workgroup is one warp, so whatever
depends on `workgroup_y` and the time only can be `uniform`. The four constants and the names of the parameters are fixed,
and the image has one size. Its name runs it: `just run cistern --board /dev/ttyUSB0`.

[`scenes/cistern.pcc`](../programs/scenes/cistern.pcc) is a flight through a drowned hall of stone behind a lamp of spinning rings.
Rays walk through a distance field and are reflected by the water. The lamp throws the shadows of its rings, and
moonlight falls through openings in the vaults. The work that pixels share makes it possible:

- **One wide ray for each block** finds the empty space in front of it.
- **A row starts where the row above has hit.** The hall opens towards the water, so nothing comes much closer.
- **Blocks of 2 × 2 pixels share shadows and beams.** They change slowly. At edges, where the distance jumps, they are
  computed again.
- **Water has half the pixels**, because it moves anyway.

It has 883 of the 2,048 words that fit into the program memory.

[`scenes/cistern2.pcc`](../programs/scenes/cistern2.pcc) is the same flight with a better image, in 871 words. It traces half of the
pixels, in a pattern like a chessboard that changes sides with every image, and fills the others with the mean of the
pixels above, below and beside. The time that this saves goes into precise rays, also in the water, and into a shadow for
each traced pixel. At six places of the round, compared with 64 exact rays for each pixel:

| Scene | One image | Mean of two images in a row |
|---|---|---|
| `cistern` | 30.3 dB | 31.9 dB |
| `cistern2` | 34.2 dB | 37.5 dB |

**Colors of earlier images do not help where a ray was traced.** A numpy model of the scene moved them with exact motion vectors and limited
them to the range of the neighbors. At the speed of the scene, one exact ray for each pixel has 39.4 dB, and mixing in
the last images gave 30 to 38 dB. The lamp, its shadows and the light from the water move over the stone too fast. That
also speaks against rays with noise and a filter, which need the mean of many images. In the pixels between the rays, half
of the color from the last image gains about 1 dB in the model. `cistern2` does not do this, because a kernel does not
know the address of the last image.

### A scene that remembers
A scene may have memory of its own, which keeps what one image writes for the next ones (DEC-129). It needs a fifth parameter and
the size in bytes:

```c
const MEMORY = 245760;

kernel void cornell(global u32 image[], u32 frame, q16 time, u32 buttons, global f16 memory[]) { ... }
```

- **At the start it holds anything,** so image 0 must not read it.
- **Workgroups run in any order.** If one image reads what it also writes, the result depends on luck. Two copies in turn avoid
  that: read one and write the other.
- **`just run cornell --images 20`** draws the first 20 images with the simulator, all at the same time of the animation, and saves the
  last one. Without a number, it draws 6.

[`scenes/cornell.pcc`](../programs/scenes/cornell.pcc) is the Cornell box, in 1,009 words. Its light is computed and not
painted: the red and green on the white walls, the soft shadows and the light in them all come from rays.

- **Light maps** hold how bright each of the 15 visible faces is, at 32 × 32 points, as `f16`. Light may be brighter than white.
- **Two images are one round.** Every point looks at one place on the lamp and along one ray into the room, and mixes what it finds
  with what it had. All points of a face use the same direction, so there is no noise. After 256 rounds, or 9 s, the light is
  done, and only the camera moves on.
- **A pixel** needs one ray and one look into a map. The film curve ACES then turns light into color.
- **Tall blocks save time.** The pixels of a block are in one column, so they share what depends on x only.

Two cores at 80 MHz take at most 1,297,000 cycles for an image while the light changes, and about 950,000 afterwards. That is
enough for the 59.5 images per second of the display. Finished images have 35.5 to 36.3 dB against 16 rays
for each pixel and maps of 160 × 160 points. Nearly all of the difference is at edges, which are jagged, because a pixel has only one ray.

[`scenes/cornell_glass.pcc`](../programs/scenes/cornell_glass.pcc) puts a ball of glass on the short box. Its pixels follow two more rays,
one through the glass and one off it, and the ball gathers the light of the lamp on the box below. It takes about 1,200,000 cycles for
an image when the light is done. What made that possible:

- **Only blocks near the ball pay for it.** All others draw the room as before. When every pixel went through code that can also do glass,
  images took 2,120,000 cycles, although the ball itself needed only 3% of them.
- **The ball and the light maps share their code,** because only 1,024 words fitted when it was written. It has 1,020. Today 2,048 fit (DEC-132).

**Larger light maps** were tried with `cornell`, without the ball. 64 × 64 points need 8% more cycles, and 128 × 128 about 35%, because
more loads miss the cache. The light takes 4 and 16 times as long to settle. With 64 × 64 points it is then as bright as with 32 × 32. So both
scenes keep 32 × 32.

[`scenes/island.pcc`](../programs/scenes/island.pcc) is an island with a castle, in 1,016 words. A camera flies around it, close over the
towers and low over the water, while day and night pass:

- **The first 24 images, or 0.4 s, are black.** The scene makes a map of 128 × 128 heights, then its colors, and then its first light. So
  `just run island` needs `--images 25` to show land.
- **Each image lights an eighth of the map.** From every point, a walk over the map towards the sun finds out if the land hides it. The light
  is there twice, as in `cornell`: one copy is made while the other is seen.
- **A thread draws a whole column,** from near to far. Each step along the map serves all pixels of the column that it reaches.
- **Edges fade out over the rows that they cross on the way to the next column.** The slope of the land tells how many these are. That is smooth
  and costs one walk, while two walks for each column took almost twice as long.
- **The top of an edge is looked for again.** When the land goes down behind it, the walk goes back two steps and repeats them in eight short
  ones. Without this, each column would miss the top by another amount.
- **The castle leans.** Its walls take one point of the map to rise, and the noise of the land has no waves that are shorter than four
  points. The map cannot hold anything sharper, and it would shimmer.
- **The angle of the camera is a `q16`.** The steps of an `f16` moved the image by 0 or 1.3 pixels at a time.

[`scenes/lanterns.pcc`](../programs/scenes/lanterns.pcc) is a dark hall with 64 moving lamps, in 1,008 words. If every pixel looked at every
lamp, an image would take 10 million cycles. It takes 1.6 million, because lamps are first sorted into tiles, which is called *forward+*:

- **A tile is a warp.** It has 16 × 30 pixels, and its lists are in `LDS`, in less than 2 KB, so that all 8 warps fit. So one kernel makes the lists and draws with them, and nothing
  is a frame late. The 8 threads test 8 pillars, balls or lamps at a time, and `atomic_add` gives each its place in a list.
- **There are two lists of lights:** one for the floor or the ceiling, and one for pillars and balls. On average they have 6 and 4 lamps.
- **A mask of depths** keeps lamps out that are in the empty space between a near pillar and a far one. The tile sets a bit for each unit
  of depth where it has a surface, and a lamp must reach one of these.
- **The lists lose nothing:** `tests/test_lanterns.py` puts all lamps into all lists, and the image is the same on every bit.
- **Every pixel has its own light.** Only the pillars are shared: a ray meets them once for all rows of the tile.
- **The lamps are motes** of 1 or 2 pixels. One sees them by their light on the stone. Its color goes along the hall, from amber over rose and
  violet to blue and back, so lamps close to each other have similar colors.
- **The horizon is between two tiles,** so none has both the floor and the ceiling.

While FIRE2 or a direction button of the board is held, colors show how many lights each tile has: blue for none, green for 10, and red for 20 and more.

### A scene of several kernels
If the file has several kernels, the unit starts only the first one, with a single workgroup. That one launches the others (DEC-140):

```c
const WIDTH = 320;
const HEIGHT = 240;
const MEMORY = 1024;

struct Args { u32 image; u32 memory; };
struct Memory { Args args; ... };

kernel(8, 1) void begin(global u32 image[], u32 frame, q16 time, u32 buttons, global Memory memory) {
    if (thread != 0) return;
    memory.args.image = address(image);
    memory.args.memory = address(memory);
    launch draw[40, 30](memory.args);
}

kernel(8, 8) void draw(global u32 image[_, WIDTH], global Memory memory) { ... }
```

- **The image is done when all launches are.** Nothing else has to be said, and the host does nothing.
- **Each kernel says its size,** and `BLOCK_X` and `BLOCK_Y` are not needed.
- **All kernels share the 2,048 words** of program memory.

[`scenes/dive.pcc`](../programs/scenes/dive.pcc) is a dive into the Mandelbrot set that never ends, with 6 kernels in 2,018 words. The image decides how much work
there is. A pixel that is black would need 512 rounds and others 5 to 100, and nobody knows which it is before:

- **Every fourth point of every fourth row comes first.** Where these change evenly, a cell of 4 × 4 pixels is drawn from its corners. Only
  the others get into a list, and one launch is as large as that list.
- **Points go in passes.** What is still inside after a pass gets into the next list, and a single warp launches as much as is left. So no lane
  waits for a pixel that takes longer.
- **Black is found early** in two ways: the two largest parts of the set have a formula, and a point that is back where it was a pass before
  goes around for ever.
- **The first rounds are shared.** Near each other, all pixels do almost the same, so `begin` does them once, for a square function of the place.
- **Each dive ends at a small copy of the set,** which then stands as the whole set stood at the start. There are three dives of 32 s.
- **Pixels are the average of several images.** Only the camera moves and a point keeps its color, so the place of a pixel in the last image is known. Each
  image computes every other pixel of the cells in the list, elsewhere in the pixel each time, and takes the others from the last image. Against 16
  samples for each pixel, the error went from 26 to 18 of 255, and its change between two images from 36 to 21 (9 moments, only cells in the list). It also takes 23% fewer cycles.
- **The last seconds of a dive are slow,** down to 15 images per second, because the edge of the copy fills the image.

What did not pay off: to split the cells in the list again, into 2 × 2 pixels. That skips a fifth of the pixels, but the cheap ones, so it saved 7% of the
slowest images and nothing on average.

`tests/test_dive.py` compares it with every pixel computed on its own.

## Speed
Measured on the board, each shader for 10 s and `julia` for 40 s, with 4 physical lanes for each core and 320 × 240
pixels. The display shows 59.5 images per second, and faster shaders wait for it. No line of the display was ever late.
`plasma.hand` is written by hand, and `plasma` is the same shader in the kernel language. Two cores ran at 80 MHz (2026-12-25), and one
core at 75 MHz (2026-12-24). The compiled shaders have numbers in their instructions with two cores (DEC-119), and not yet with
one. `blobs` and `lattice` by hand became shorter after they were measured with one core (ISS-068).

| Shader | Images per second, two cores | Cycles per image | Fastest possible, at the slowest image | Images per second, one core | Cycles per image | Shows |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `gradient.hand` | 59.5 | 192,000 to 203,000 | 394 | 59.6 | 177,000 to 186,000 | Integers only. A quarter of the time goes into memory |
| `gradient` | 59.5 | 192,000 to 203,000 | 394 | 59.5 | 185,000 to 197,000 | |
| `plasma.hand` | 59.5 | 210,000 to 225,000 | 354 | 59.5 | 391,000 to 398,000 | Sines and a square root |
| `plasma` | 59.6 | 209,000 to 221,000 | 361 | 59.6 | 330,000 to 337,000 | |
| `blobs.hand` | 59.6 | 215,000 to 222,000 | 360 | 59.6 | 456,000 to 461,000 | Reciprocals |
| `blobs` | 59.5 | 213,000 to 226,000 | 354 | 59.5 | 350,000 to 359,000 | |
| `ball.hand` | 59.6 | 379,000 to 403,000 | 198 | 59.6 | 744,000 to 790,000 | A reflecting ball with shadow, solved exactly |
| `ball` | 59.5 | 243,000 to 259,000 | 308 | 59.5 | 440,000 to 469,000 | |
| `julia.hand` | 59.5 | 428,000 to 1,003,000 | 79 | 53.1 | 849,000 to 2,005,000 | A fractal with 24 fraction bits, up to 32 rounds, that lanes leave at different times. Its cost changes with its shape |
| `julia` | 59.5 | 406,000 to 931,000 | 85 | 54.6 | 805,000 to 1,860,000 | |
| `lattice.hand` | 23.1 | 3,262,000 to 3,668,000 | 21 | 10.2 | 6,926,000 to 7,791,000 | A ray that takes up to 20 steps, through endless balls |
| `lattice` | 32.0 | 2,366,000 to 2,654,000 | 30 | 15.0 | 4,719,000 to 5,304,000 | |
| `ball_smooth` | 59.5 | 897,000 to 1,038,000 | 77 | - | - | `ball` without jagged edges (2026-12-26) |
| `cornell`, a scene | 59.6 | 423,000 to 1,297,000 | 61 | - | - | The Cornell box. The slowest images are those of the first 9 s, while its light changes (2026-12-26) |
| `cornell_glass`, a scene | 57.3 | 650,000 to 1,592,000 | 50 | - | - | The same with a ball of glass, over 30 s. 59.4 images per second after the first 10 s (2026-12-26) |
| `island`, a scene | 56.8 | 230,000 to 1,611,000 | 47 | - | - | A flight around an island with a castle. Over 10 minutes of the scene, an image takes 1,354,000 cycles on average and 1,689,000 at most (2026-12-26) |
| `lanterns`, a scene | 51.3 | 1,406,000 to 1,774,000 | 45 | - | - | A dark hall with 64 moving lamps, sorted into tiles, with light for every pixel (2026-12-26) |
| `storm` | 55.1 | 1,452,000 to 1,454,000 | 55 | - | - | A sea of 16 waves that pull each other along, with foam and gusts |
| `lagoon` | 49.1 | 1,626,000 to 1,628,000 | 49 | - | - | 9 gentle waves over dunes of sand, with a web of light on the ground |
| `dive`, a scene | 44.5 | 698,000 to 5,482,000 | 15 | - | - | A dive into the Mandelbrot set, whose kernels launch each other. Over a whole round of 96 s (2026-12-27) |
| `cistern2`, a scene | 41.1 | 1,619,000 to 2,287,000 | 35 | - | - | The same flight with better rays for half of the pixels. Over a whole round of 25.6 s |
| `cistern`, a scene | 38.5 | 1,855,000 to 2,401,000 | 33 | - | - | A flight through a drowned hall, with reflections, shadows and beams of light. Over a whole round of 25.6 s |

`ball_smooth` draws `ball` without jagged edges. Against an image with 256 rays for each pixel it has 42.6 to 45.0 dB. `ball` has 25.7 to 28.2 dB, and 25 rays for each pixel give 42.0 to 43.5 dB.

`storm` and `lagoon` exist only in the kernel language. They share
[`parts/sea.pcc`](../programs/shaders/parts/sea.pcc). Their pixels have no `if`, so every image takes about the same time. They were not measured
with one core, and neither were the scenes.

`just run NAME --board PORT --seconds 10` repeats this, and `just bitstream --mhz 75 --cores 1 --seeds 24 --need 1 --load`
puts one core on the board. Few placements of one core reach 75 MHz (`docs/targets/ecp5/README.md`), so it needs many
seeds. The cycles of an animated shader depend on the part of the animation that was seen.

With two cores, an image takes about half the cycles. At 75 MHz for both, the compiled `plasma` and `blobs` took 60% to 62%
of them, and
`gradient` gains nothing, because the SDRAM is then busy for 93% of the time and opens nearly twice as many rows (small
image in simulation, `docs/targets/ecp5/counters.md`).

In all but `gradient`, arithmetic fills 76% to 93% of the cycles with one core, and 68% to 86% with two (small images, in simulation), so more lanes or a
faster clock would help, and faster memory would not.

## The hardware
[`docs/microarchitecture.md`](../docs/microarchitecture.md) has pictures of the unit, the core and the way to memory.

![Blocks of the shader unit](../docs/diagrams/shader-unit.svg)

- **`command_processor`** decides what runs next (ARCH-053). First comes what the last kernel has launched itself
  (`LAUNCH`), and then the entries of the host: launches of up to 32 kernels, and images for the display. When none waits, it draws the images of a shader: it writes the uniforms, launches
  the kernel, waits, and hands the image to the display. Three framebuffers are used in turn.
- **`memory_port`** joins the requests of host, command processor and cores. Answers come in order.
- **Two cores** share each launch. `just bitstream --mhz 75 --cores 1` builds the unit with one, see
  [`docs/microarchitecture.md`](../docs/microarchitecture.md#several-cores).
- **`sdram_port`** lets the display read its line in pieces that come in time (DEC-131), and makes two 16-bit accesses out
  of one.
- **`scanout`** shows the framebuffer, and the name of the project until there is a first image (`logo`, DEC-134).
- **Clocks:** the core has its own, 80 MHz or what `--mhz` says. Memory runs at 100 MHz, or
  what `--memory` says, and the display at 25 MHz.
- **`rtl/pvrfpga/`** has the parts from the project pvrfpga: SDRAM controller, display output, serial port and clock
  crossings.

## Performance counters
The hardware counts what each launch or image spends its cycles on (DEC-086). `just run NAME --board PORT` prints a
summary, `just measure` does it for all kernels, and `Board.counts()` returns everything. The counters are 32-bit
registers from number 25 on, in the order of `shader/counters.py`. They start at 0 with each launch, read as 0 while it
runs, and stay until the next one. What a kernel has launched itself adds to them.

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
| `atomic` | Is an `ATOM_ADD` that waits, or waits for the sum of one |
| `line`, `copy` | Waits for its line from the SDRAM, or copies it into the cache |
| `queue` | Waits because the SDRAM takes requests too slowly. These are mostly stores |
| `gap` | Is done, but the pipeline uses the write port |
| `stages` | Passes the stages around the memory unit, which take a fixed time |

**Events:** `instructions`, and of these `scalar` (once per warp), `loads`, `stores` and `atomics`; `lanes` that the
memory unit served, `lines` and `writes` that it requested, and `bus_busy` cycles in which a request waited for the bus.
`refetched` lines are those that their set of the cache had lost just before. The bitstream counts them only if it is
built with `--refetched` (DEC-104), and tables show a `-` otherwise. In simulation they are always counted.

- **A wait says where time was lost, not what a change would win.** Another limit may take its place. Compare two runs
  with `just measure --against FILE` for that.
- **If warps wait for different things**, the first in this order counts: `write`, `wait_math`, `wait_integer`, `slots`,
  `wait_branch`, `wait_fetch`, `wait_memory`, `wait_barrier`. So a wait for memory only shows if no warp waits for less.
- **The cache thrashes** if many lines are `refetched`: more lines take turns in a set than it has ways. `just measure` says so
  behind *limited by* if it is 40% of them and the core waits for lines in 5% of the cycles. `just trace memory` shows
  which instructions do it. With two cores, look at how the workgroups are divided, too: each core gets about every other
  one. If their data are 2 KB apart, they all need the same sets. This was the case in `adpcm`: with one way, it fetched
  9,672 lines on two cores and 2,411 on one. With two ways (DEC-105), it is 1,230 and 230.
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

The highest 4 bits of the address choose memory (0), the kernels and entries of the command processor (13, write only),
the program (14) or registers (15). `Register` in `shader/unit.py` lists the registers. A command that stops in the middle
is forgotten after about 0.1 s.

**Several launches at once:** the next command may follow a `W` without waiting for its `K`. So the host can send data, up
to 32 entries and their new count (`SUBMITTED`) in one go, and later ask how many are done (`DONE`). `Board.submit` and
`Board.wait` do this, and `programs/display.py` uses them. `Board.stop` drops all that waits, and also ends kernels that
launch each other for ever.
