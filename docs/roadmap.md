# Roadmap

Each stage adds instructions to `spec/isa.yaml`, then the simulator, then kernels that prove it.

| Stage | Instructions | Proof kernels | State |
| :---: | :--- | :--- | :--- |
| 0 | Integer ALU, `LD`/`ST` in `GLOB`, `BRA`, `EXIT` | Vector add, strided fill, 2D gradient (`tests/test_stage0.py`) | **Done** |
| 1 | Predicates, `EXEC` control, calls, `LDS`/`CONST`, `ATOM_ADD`, `BAR` | Divergent `if/else`, parallel reduction in `LDS`, tile binner (`tests/test_stage1.py`), all passing under random warp scheduling | **Done** |
| 2 | Fixed-point `FMA`, `MULHI`, `CVT`, `PACK`/`UNPACK` | `FMA` corner cases, GEMM, 64 × 64 compute rasterizer (`tests/test_stage2.py`, `tests/test_core_fma.py`) | **Done** |
| 3 | `f16`, `f16x2`, `SFU`, `SHFL` | Lit sphere, `f16x2` matrix multiply, warp sums and quad derivatives (`tests/test_stage3.py`, `tests/test_core_f16.py`) | **Done** |

## Example kernels: done
Requested by the user on 2026-12-22. `examples/README.md` describes them, and `tests/test_examples.py`
checks them on every target.

| Level | Example | Stage |
| :--- | :--- | :---: |
| Basic | `gradient` | 1 |
| Medium | `matmul`, a blur made of two matrix products, and `matmul_tuned` | 2 |
| Advanced | `mandelbrot` in `q8.24` | 2 |
| Advanced | `plasma` in `f16` | 3 |

## Trace tools: done
Requested by the user on 2026-12-22. `tools/trace/README.md` describes them: profile, warp and divergence
analysis, register history and state, comparison of two runs, and an HTML report. `diff` is meant to
become the comparison between RTL and simulator. SIM-013 defines the file format.

## RTL: done for one core
The plan was `docs/rtl_bring_up_handoff.md`, in milestones M0 to M5. The ISA is final for it (DEC-071). Each
milestone is checked against the simulator (SIM-007, SIM-009).

| Milestone | Content | State |
| :---: | :--- | :--- |
| M0 | SystemVerilog packages from `spec/`, and the hardware tools | **Done** |
| M1 | Test bench that runs the RTL and the simulator in step (SIM-015), proven with a stub core | **Done** |
| M2 | One warp, Stage 0. It runs the warps of a launch one after another | **Done** |
| M3 | 8 warps, pipelined beats, scoreboard, first place and route | **Done** |
| M4 | Stage 1 and the memory system (DEC-078, DEC-079) | **Done**, but `LDS` serves one lane per cycle (ISS-044) |
| M5 | Stages 2 and 3 (DEC-080) | **Done** |

## Shader unit: done
A complete system on the ULX3S, in the way of Shadertoy: `shader/README.md`. It draws 320 × 240 pixels. Four of
the six shaders keep up with the 59.5 images per second of the display, the fractal reaches 34 to 59.5, and the ray
marcher 9 (DEC-081, DEC-082). Every image that
was read back from the board equals the simulator's.

## Kernel language: done in the simulator
A language with a syntax like C, and its compiler (DEC-087). `lang/README.md` describes what works today, and
`docs/proposals/ISS-050-kernel-language.md` the plan.

| Milestone | Content | State |
| :---: | :--- | :--- |
| L1 | Parser, types, straight-line code, `FMA`, registers, interpreter | **Done**: `gradient` and `plasma` equal those written by hand, bit for bit |
| L2 | Work per row, common subexpressions | **Done**: so does `blobs` |
| L3 | `if`, loops, `break`, `continue`, `return` | **Done**: `julia` equals the one by hand, `ball` and `lattice` differ only in rounding. |
| L4 | Short `if`, reloading of constants, vectors, `just compile` | **Done** in the simulator: all six shaders work. Still to do: a run on the board |
| L5 | General kernels with buffers, `LDS`, atomics and barriers | **Done** in the simulator: `matmul`, `histogram`, `sobel` and `raster` give the results of their references |
| L6 | Two `f16` in one instruction, regrouped sums, order of instructions | **Done** in simulation of the RTL: the six shaders take 7% to 43% fewer cycles than by hand (`julia`, `ball` and `lattice` partly because of better math), `matmul` 4.8% and `sobel` 3.4% fewer, and `histogram` as many. Still to do: a run on the board |
| L7 | `#include`, a library, larger programs | **Done** in simulation of the RTL: `mesh` (textured triangles) and `particles` equal their references. Still to do: a run on the board |

## Next
Nothing here is decided. These are the steps with the most to gain, with what is known about them:

| Step | Why |
| :--- | :--- |
| A second core, or 8 physical lanes | Vector arithmetic fills more than 75% of the cycles of the shaders. The unit uses 28,521 of 83,640 LUTs and 24 of 156 multipliers. Workgroups are independent, so a second core needs only a shared dispatcher and memory port |
| A faster clock | ISS-045: a stage between the decision of a branch and `pc`, for 80 MHz instead of 75. The scoreboard and the dispatcher are close behind, and three quarters of these paths is routing |
| Several lanes per cycle in memory | ISS-044. Matters for kernels that use `LDS` or load textures, not for the shaders so far |
| Input from the last image | Shadertoy calls it a buffer. Framebuffers are ordinary memory, so it needs only a uniform with their address |

Open issues that block a stage are listed in `docs/issues.md`.
