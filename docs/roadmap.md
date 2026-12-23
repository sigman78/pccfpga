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

## RTL: started
The plan is `docs/rtl_bring_up_handoff.md`, in milestones M0 to M5. The ISA is final for it (DEC-071). Each
milestone is checked against the simulator (SIM-007, SIM-009).

| Milestone | Content | State |
| :---: | :--- | :--- |
| M0 | SystemVerilog packages from `spec/`, and the hardware tools | **Done** |
| M1 | Test bench that runs the RTL and the simulator in step (SIM-015), proven with a stub core | **Done** |
| M2 | One warp, Stage 0. It runs the warps of a launch one after another | **Done** |
| M3 | 8 warps, pipelined beats, scoreboard, first place and route: about 90 MHz. ISS-037 is measured and waits for a decision | **Done** |
| M4 | Stage 1 and the memory system. ISS-039 to ISS-041 and ISS-043 are answered here | |
| M5 | Stages 2 and 3 | |

Open issues that block a stage are listed in `docs/issues.md`.
