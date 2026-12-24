# Roadmap

What is done, and what could come next. The numbers are in the documents that each part names.

| Part | What it is | Described in |
| :--- | :--- | :--- |
| ISA, assembler, simulator | Version 2, with 8 threads in a warp. The proof kernels are `tests/test_kernels_*.py` | `docs/isa.md`, `docs/architecture.md` |
| Example and stress kernels | Images and small real workloads, each with a reference | `examples/README.md`, `stress/README.md` |
| Trace tools | Profiles, estimates, memory, comparison of two runs, reports | `tools/trace/README.md` |
| RTL | The core with 8 warps, `LDS`, caches and counters. It is checked against the simulator, instruction by instruction | `docs/microarchitecture.md`, `docs/verification.md` |
| Shader unit | A complete system on the ULX3S, with two cores | `shader/README.md` |
| Kernel language | A language with a syntax like C, and its compiler | `lang/README.md` |

## Shader unit: done
It draws 320 × 240 pixels in the way of Shadertoy. Five of the six shaders keep up with the 59.5 images per second of the
display, and `shader/README.md` has the speed of each. Every image that was read back from the board equals the simulator's.

## Version 2 of the ISA: done
Fewer and less unusual features, from what the kernels of version 1 showed (DEC-094 to DEC-100).
`docs/proposals/ISS-054-isa-v2.md` has the reasons and the measurements.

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
| A faster clock | ISS-045: 80 MHz by default. The placements reached it before DEC-100, which made the unit larger |
| Several lanes per cycle in `GLOB` and `CONST` | ISS-044. `LDS` has it (DEC-093). Matters for kernels that load textures, not for the shaders so far |
| Input from the last image | Shadertoy calls it a buffer. Framebuffers are ordinary memory, so it needs only a uniform with their address |

`docs/issues.md` has all open issues.
