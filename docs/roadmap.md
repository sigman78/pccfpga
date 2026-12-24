# Roadmap

Version 1 of the ISA was built in stages: each added instructions to `spec/isa.yaml`, then the simulator, then kernels
that prove it. Version 2 has no stages any more (DEC-098).

| Stage | Instructions | Proof kernels | State |
| :---: | :--- | :--- | :--- |
| 0 | Integer ALU, `LD`/`ST` in `GLOB`, `BRA`, `EXIT` | Vector add, strided fill, 2D gradient (`tests/test_kernels_basic.py`) | **Done** |
| 1 | Predicates, `EXEC` control, calls, `LDS`/`CONST`, `ATOM_ADD`, `BAR` | Divergent `if/else`, parallel reduction in `LDS`, tile binner (`tests/test_kernels_groups.py`), all passing under random warp scheduling | **Done** |
| 2 | Fixed-point `FMA`, `MULHI`, `CVT`, `PACK`/`UNPACK` | `FMA` corner cases, GEMM, 64 × 64 compute rasterizer (`tests/test_kernels_fixed.py`, `tests/test_core_fma.py`) | **Done** |
| 3 | `f16`, `f16x2`, `SFU`, `SHFL` | Lit sphere, `f16x2` matrix multiply, warp sums and quad derivatives (`tests/test_kernels_f16.py`, `tests/test_core_f16.py`) | **Done** |

## Example kernels: done
Requested by the user on 2026-12-22. `examples/README.md` describes them, and `tests/test_examples.py`
checks them on every target.

| Level | Example |
| :--- | :--- |
| Basic | `gradient` |
| Medium | `matmul`, a blur made of two matrix products, and `matmul_tuned` |
| Advanced | `mandelbrot` in `q8.24` |
| Advanced | `plasma` in `f16` |

## Trace tools: done
Requested by the user on 2026-12-22. `tools/trace/README.md` describes them: profile, warp and divergence
analysis, register history and state, comparison of two runs, and an HTML report. `diff` is meant to
become the comparison between RTL and simulator. SIM-013 defines the file format.

## RTL: done
The plan was `docs/rtl_bring_up_handoff.md`, in milestones M0 to M5, for version 1 of the ISA (DEC-071). Each
milestone is checked against the simulator (SIM-007, SIM-009).

| Milestone | Content | State |
| :---: | :--- | :--- |
| M0 | SystemVerilog packages from `spec/`, and the hardware tools | **Done** |
| M1 | Test bench that runs the RTL and the simulator in step (SIM-015), proven with a stub core | **Done** |
| M2 | One warp, Stage 0. It runs the warps of a launch one after another | **Done** |
| M3 | 8 warps, pipelined beats, scoreboard, first place and route | **Done** |
| M4 | Stage 1 and the memory system (DEC-078, DEC-079) | **Done**. `LDS` got its banks later (DEC-093) |
| M5 | Stages 2 and 3 (DEC-080) | **Done** |

## Shader unit: done
A complete system on the ULX3S, in the way of Shadertoy: `shader/README.md`. It draws 320 × 240 pixels, with two cores
(DEC-091). Five of the six shaders keep up with the 59.5 images per second of the display, and the ray marcher reaches 18,
or 25 when it is compiled (DEC-081, DEC-082, DEC-090). Every image that was read back from the board equals the
simulator's.

## Kernel language: done
A language with a syntax like C, and its compiler (DEC-087). `lang/README.md` describes what works today, and
`docs/proposals/ISS-050-kernel-language.md` the plan.

| Milestone | Content | State |
| :---: | :--- | :--- |
| L1 | Parser, types, straight-line code, `FMA`, registers, interpreter | **Done**: `gradient` and `plasma` equal those written by hand, bit for bit |
| L2 | Work per row, common subexpressions | **Done**: so does `blobs` |
| L3 | `if`, loops, `break`, `continue`, `return` | **Done**: `julia` equals the one by hand, `ball` and `lattice` differ only in rounding. |
| L4 | Short `if`, reloading of constants, vectors, `just compile` | **Done**: all six shaders work, also on the board |
| L5 | General kernels with buffers, `LDS`, atomics and barriers | **Done**: `matmul`, `histogram`, `sobel` and `raster` give the results of their references, also on the board |
| L6 | Two `f16` in one instruction, regrouped sums, order of instructions | **Done**, for version 1 of the ISA. DEC-096 removed the pairs, and `lang/README.md` has today's numbers. Then, on the board, five of the six shaders take 8.3% to 44.8% fewer cycles than by hand (`julia`, `ball` and `lattice` partly because of better math), `matmul` 1.4% and `sobel` 5.0% fewer, and `histogram` as many. In simulation, `gradient` takes 0.3% more, and `raster` 0.6% fewer |
| L7 | `#include`, a library, larger programs | **Done**: `mesh` (textured triangles), `particles` and `spectral` (light in glass) equal their references, also on the board |

## Version 2 of the ISA: done on the branch `v2`
Fewer and less unusual features, from what the kernels of version 1 showed (DEC-094 to DEC-099).
`docs/proposals/ISS-054-isa-v2.md` has the reasons, the progress and the measurements.

| Change | Result |
| :--- | :--- |
| No fixed-point types in hardware. An integer `FMA` with any shift instead | Simpler, and new uses: thread numbers and addresses take one instruction less |
| One `f16` in a register, not two | Simpler everywhere. The compiled `plasma` and `blobs` took 18% to 19% more cycles, until the next row |
| Two `f16` units and `SFU` lookups in a lane, for two threads (DEC-100) | The same programs take 23% to 24% fewer cycles than in version 1. It costs 14% more LUTs |
| `PACK` and `UNPACK` for colors in `f16`, and for 16-bit halves | Shaders by hand take 5% to 10% fewer cycles |
| All 34 programs on the board | 9% fewer cycles than version 1 with one core and with two, in the mean. Without DEC-100 it was 1% |

## Next
Nothing here is decided. These are the steps with the most to gain, with what is known about them:

| Step | Why |
| :--- | :--- |
| A queue of launches | ISS-053: programs with several launches per image wait for the serial line. `mesh` shows 19.8 images/s, and the cores could do 32 |
| Launches that overlap | ISS-052: a core that has no more work could go on with the next launch. Only theoretical for now |
| A faster clock | ISS-045: 80 MHz by default. The placements reach it since DEC-089 |
| Several lanes per cycle in `GLOB` and `CONST` | ISS-044. `LDS` has it (DEC-093). Matters for kernels that load textures, not for the shaders so far |
| Input from the last image | Shadertoy calls it a buffer. Framebuffers are ordinary memory, so it needs only a uniform with their address |

Open issues that block a stage are listed in `docs/issues.md`.
