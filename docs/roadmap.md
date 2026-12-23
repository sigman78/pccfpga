# Roadmap

Each stage adds instructions to `spec/isa.yaml`, then the simulator, then kernels that prove it.

| Stage | Instructions | Proof kernels | State |
| :---: | :--- | :--- | :--- |
| 0 | Integer ALU, `LD`/`ST` in `GLOB`, `BRA`, `EXIT` | Vector add, strided fill, 2D gradient (`tests/test_stage0.py`) | **Done** |
| 1 | Predicates, `EXEC` control, calls, `LDS`/`CONST`, `ATOM_ADD`, `BAR` | Divergent `if/else`, parallel reduction in `LDS`, tile binner (`tests/test_stage1.py`), all passing under random warp scheduling | **Done** |
| 2 | Fixed-point `FMA`, `MULHI`, `CVT`, `PACK`/`UNPACK` | `FMA` corner cases, GEMM, 64 × 64 compute rasterizer (`tests/test_stage2.py`, `tests/test_core_fma.py`) | **Done** |
| 3 | `f16`, `f16x2`, `SFU`, `SHFL` | Lit sphere, `f16x2` matrix multiply, warp sums and quad derivatives (`tests/test_stage3.py`, `tests/test_core_f16.py`) | **Done** |

## Next: example kernels
Requested by the user on 2026-12-22. A set of examples that run in the simulator, from basic to advanced:

| Level | Example |
| :--- | :--- |
| Basic | Not chosen, such as a vector operation or a gradient |
| Medium | Matrix multiplication |
| Advanced | A computed shader effect, such as the Mandelbrot set |

- An application draws into a framebuffer at a fixed memory address and dumps it as an image.
- Each example has a golden reference in plain Python that does the same work, and the two results are compared.

## Later
SystemVerilog comes later. `isa_pkg.sv` will be generated from `spec/isa.yaml`, and Verilator will check
the RTL against the simulator (SIM-007, SIM-009). The stage at which it starts is not decided.

Open issues that block a stage are listed in `docs/issues.md`.
