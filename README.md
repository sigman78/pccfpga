# pccfpga

A multithreaded, single-issue SIMT GPU core for consumer-grade FPGAs. It runs compute tasks and 3D rasterization. It is
a clean-sheet design with a fixed 64-bit ISA, shaped around block RAM and hardware multipliers. There is a functional
simulator in Python, and the core itself in SystemVerilog, which Verilator simulates cycle by cycle. An assembler and a
small language like C for writing kernels are included.

| ![A brick ring over a checkered floor](docs/images/mesh.png) | ![Light through a prism and a lens](docs/images/spectral.png) | ![A mirror ball over a checkered floor](docs/images/ball.png) |
| :---: | :---: | :---: |
| 288 textured triangles, drawn in tiles | Paths of light through a prism and a lens | A mirror ball with a shadow |
| ![A Julia set](docs/images/julia.png) | ![Particles with trails](docs/images/particles.png) | ![Plasma](docs/images/plasma.png) |
| A Julia set | 1024 particles, pulled and pushed | Plasma, from three sines |

Kernels of this repository drew these pictures in the simulator, at 320 × 240, and all of them run on the board too. The
triangles, the light and the particles are from [`stress/`](stress/README.md), and the other three are pixel shaders from
[`shader/`](shader/README.md). The picture of the light adds up many images.

## The hardware
The default build is for the ULX3S board with a Lattice ECP5-85F. It has **two cores at 75 MHz**. With the memory
controller and the display, they use 84% of the LUTs.

- **Threads:** each core holds 8 warps of 8 threads. It issues one instruction per cycle at most, in order within a warp,
  and picks among the ready warps round robin, so that other warps fill the time one waits for a result or memory.
- **Lanes:** 4 physical lanes per core run a warp in 2 beats. `f16` additions,
  multiply-adds and lookups take only 1.
- **Arithmetic:** 32-bit integers with a multiply-add that shifts, for fixed-point, and 16-bit floats (`f16`). `rcp`,
  `rsq`, `sin` and `cos` come from tables. Together, the cores reach at most 1.2 billion `f16` multiply-adds per second.
- **Registers:** 512 vector registers of 32 bits per lane, shared by the warps (64 for each of 8, or 128 for each of 4).
  Each warp also has 64 scalar registers and 8 predicates. If threads take different ways at a branch, the program
  switches some of them off with a mask.
- **Memory on the chip,** per core: 16 KB of shared memory in 4 banks, 1024 instructions, a 4 KB cache with 2 ways for
  global memory and a 2 KB direct-mapped one for constants. Lines have 32 bytes, and writes go through to memory.
- **Memory on the board:** 32 MB of SDRAM with at most 200 MB/s, for both cores and the display.

What this gives, measured on the board with both cores:

| Task | Speed |
| :--- | :--- |
| Compiled pixel shaders at 320 × 240: `plasma`, `ball`, `julia` | Fast enough for 356, 291 and 80 images/s at the slowest image. The display shows 59.5 |
| 288 textured triangles at 320 × 240 | 19.8 images/s. The cores could do 32, but wait for the host |
| 1024 particles with trails at 320 × 240 | 28.8 images/s. The cores could do 41 |
| Edge filter (Sobel), 64 × 64 image | 0.53 ms |
| Histogram with 256 bins, 64 × 64 image | 0.19 ms |
| Sort of two blocks of 128 keys with a payload | 0.19 ms |
| Motion search, 32 × 32 image | 0.45 ms |

More is in [`shader/README.md`](shader/README.md#speed) for the shaders and in
[`docs/targets/ecp5/counters.md`](docs/targets/ecp5/counters.md) for all kernels, with what limits each.

## Kernels
A kernel in the [kernel language](lang/README.md), with one thread for each element:

```c
// y = a * x + y
kernel void saxpy(global f16 *x, global f16 *y, f16 a) {
    y[column] = a * x[column] + y[column];
}
```

Saved as `saxpy.pcc`, `just compile saxpy.pcc` shows the instructions that it becomes. The same kernel by hand, in
[assembly](docs/isa.md):

```text
    LD.b32.const s0, [sr_zero + sr_zero + 0]            // address of x
    LD.b32.const s1, [sr_zero + sr_zero + 4]            // address of y
    LD.b32.const s2, [sr_zero + sr_zero + 8]            // a
    FMA.u32 v0, sr_bid_x, sr_bdim_x, sr_tid_x, 0        // number of the thread in the whole launch
    SHL.u32 v0, v0, c_one                               // an f16 has 2 bytes
    LD.f16.glob v1, [s0 + v0 + 0]
    LD.f16.glob v2, [s1 + v0 + 0]
    FMA.f16 v2, s2, v1, v2
    ST.f16.glob [s1 + v0 + 0], v2
    EXIT
```

`s` registers hold one value for the whole warp, and `v` registers one for each thread.

## Getting started
You need [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).

```text
just sync                         install the locked environment into .venv
just check                        lint and all tests
just example mandelbrot           draw build/mandelbrot.png and compare it with its reference
just example mandelbrot --report  also analyze the run in the browser
```

To run a kernel of your own, save this one as `squares.s` in the repository root. Each of 8 threads stores the square of
its lane number:

```text
    MOVI s0, 0x1000                      // the first buffer starts here
    SHL.u32 v0, sr_lane_id, c_two        // byte offset: lane * 4
    MUL.u32 v1, sr_lane_id, sr_lane_id
    ST.b32.glob [s0 + v0 + 0], v1
    EXIT
```

```text
just sim squares.s --buffer-bytes 32 --dump squares.bin --trace
just trace show squares
```

## Commands
`just` alone lists all commands, and each prints its options with `-h`. The most important ones:

| Command | What it does |
| :--- | :--- |
| `just example NAME` | Draw an example. See [`examples/README.md`](examples/README.md) |
| `just stress NAME` | Run a small real workload. See [`stress/README.md`](stress/README.md) |
| `just shader NAME` or `FILE.pcc` | Draw a pixel shader, in the simulator or on the board. See [`shader/README.md`](shader/README.md) |
| `just compile FILE.pcc` | Show the instructions of a kernel next to its source. See [`lang/README.md`](lang/README.md) |
| `just sim FILE` | Run a kernel in assembly |
| `just trace` | Analyze a recorded run. See [`tools/trace/README.md`](tools/trace/README.md) |
| `just measure NAME` | Show what limits a kernel on the hardware, in simulation or on the board |

[`docs/development.md`](docs/development.md#commands) explains all of them.

## Documentation
- [`docs/isa.md`](docs/isa.md): the instruction set
- [`docs/architecture.md`](docs/architecture.md): warps, registers, memory and how a kernel is launched
- [`docs/microarchitecture.md`](docs/microarchitecture.md): pictures of the pipeline, a lane, the memory path and
  the shader unit
- [`docs/fpga_target_profiles.md`](docs/fpga_target_profiles.md): how the design scales to different FPGAs
- [`docs/verification.md`](docs/verification.md): what the simulator checks, and the trace format
- [`docs/glossary.md`](docs/glossary.md): the terms used here
- [`docs/roadmap.md`](docs/roadmap.md): what is done and what is next
- [`docs/development.md`](docs/development.md): design rules, source layout and commands for working on the project

## License
MIT, see [`LICENSE`](LICENSE).
