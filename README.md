# pccfpga

A simplified, modern SIMT GPU core for consumer FPGAs. It runs general parallel compute, and 3D
rasterization in tiles done purely in compute. It is a clean-sheet design with a fixed 64-bit ISA shaped
around block RAM and hardware multipliers, not a desktop GPU clone or a RISC-V extension.

**Status:** version 2 of the ISA is done ([why it changed](docs/proposals/ISS-054-isa-v2.md)), with an assembler, a
compiler and a functional simulator in Python. The RTL is checked against the simulator instruction by instruction. On a
ULX3S board with a Lattice ECP5-85F, the core draws pixel shaders of 320 × 240 pixels at 75 MHz, up to the 59.5 images per
second of the display: [`shader/README.md`](shader/README.md). See [`docs/roadmap.md`](docs/roadmap.md) for what is done and what is next.

## Getting started
You need [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).

```text
just sync                         install the locked environment into .venv
just check                        lint and all tests
just example mandelbrot           draw build/mandelbrot.png and compare it with its reference
just example mandelbrot --report  also analyze the run in the browser
```

A small kernel, in which each of 8 threads stores the square of its lane number:

```text
    MOVI s0, 0x1000                      // the first buffer starts here
    SHL.u32 v0, sr_lane_id, c_two        // byte offset: lane * 4
    MUL.u32 v1, sr_lane_id, sr_lane_id
    ST.b32.glob [s0 + v0 + 0], v1
    EXIT
```

Save it as `squares.s` in the repository root and run it:

```text
just sim squares.s --buffer-bytes 32 --dump squares.bin --trace
just trace show squares
```

## Commands
`just` alone lists all recipes. Each command prints its options with `-h`.

| Command | What it does |
| :--- | :--- |
| `just example NAME` | Draw an example into `build/`; `all` draws every one. See [`examples/README.md`](examples/README.md) |
| `just stress` | Run small real workloads that stress the ISA. See [`stress/README.md`](stress/README.md) |
| `just shader NAME` | Draw a pixel shader with the simulator or on a ULX3S board. See [`shader/README.md`](shader/README.md) |
| `just shader FILE.pcc` | The same for a shader in the kernel language. See [`lang/README.md`](lang/README.md) |
| `just compile FILE.pcc` | Show the instructions of such a shader, or of kernels in this language, next to their source lines |
| `just sim FILE` | Run a `.s` or `.hex` kernel. `--trace` records it in `build/trace` |
| `just bench --open` | Compare all these kernels on one page, with `--measure` or `--board PORT` also what limits them on the hardware: estimated time lines, occupancy, memory and use of the ISA. Also writes `build/bench.md` and `build/bench.json` for scripts and language models |
| `just usage` | Show which parts of the ISA all these kernels use, and what they are missing |
| `just measure [NAME ...]` | Show what limits kernels and shaders, from counters in the hardware. In simulation, or on the board with `--board PORT` |
| `just rtl-trace [NAME ...]` | Run kernels or shaders on the RTL, and save traces that say when each instruction ran. `just trace report` draws them |
| `just bottlenecks [NAME ...]` | Say which blocks and instructions of the core these kernels and the shaders wait for, on the RTL |
| `just trace [COMMAND NAME]` | List or analyze traces. See [`tools/trace/README.md`](tools/trace/README.md) |
| `uv run python -m sim.asm kernel.s -o kernel.hex` | Assemble to `.hex` |

A larger launch, with a workgroup of 8 threads, local memory, an input file and another target:

```text
just sim kernel.hex --target reference --block 8 1 --lds 256 --buffer in.bin --dump out.bin
```

## Documentation
- [`docs/isa.md`](docs/isa.md): the instruction set
- [`docs/architecture.md`](docs/architecture.md): warps, registers, memory and how a kernel is launched
- [`docs/microarchitecture.md`](docs/microarchitecture.md): pictures of the pipeline, the memory path and the shader unit
- [`docs/fpga_target_profiles.md`](docs/fpga_target_profiles.md): how the design scales to different FPGAs
- [`docs/verification.md`](docs/verification.md): what the simulator checks, and the trace format
- [`docs/glossary.md`](docs/glossary.md): the terms used here
- [`docs/roadmap.md`](docs/roadmap.md): what is done and what is next
- [`docs/development.md`](docs/development.md): design rules, source layout and commands for working on the project

## License
MIT, see [`LICENSE`](LICENSE).
