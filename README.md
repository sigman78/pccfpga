# pccfpga

A simplified, modern SIMT GPU core for consumer FPGAs. It runs general parallel compute, and 3D
rasterization in tiles done purely in compute. It is a clean-sheet design with a fixed 64-bit ISA shaped
around block RAM and hardware multipliers, not a desktop GPU clone or a RISC-V extension.

**Status:** the ISA is being locked down in Python, with an assembler and a functional simulator. All four
ISA stages work. RTL comes later and will be checked against the simulator. The main target is the Lattice
ECP5-85F. See `docs/roadmap.md` for what is done and what is next.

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
| `just check` | Lint and all tests |
| `just test [pytest args]` | Tests only |
| `just fmt` | Format, and apply safe lint fixes |
| `just docs` | Regenerate the tables in the docs from `spec/` |
| `just example NAME` | Draw an example into `build/`; `all` draws every one. See `examples/README.md` |
| `just sim FILE` | Run a `.s` or `.hex` kernel. `--trace` records it in `build/trace` |
| `just trace [COMMAND NAME]` | List or analyze traces. See `tools/trace/README.md` |
| `uv run python -m sim.asm kernel.s -o kernel.hex --stage 1` | Assemble to `.hex` |
| `uv run python -m tools.check_ids` | Check the IDs in docs and code |

A larger launch, with a workgroup of 8 threads, local memory, an input file and another target:

```text
just sim kernel.hex --target ecp5_45f --block 8 1 --lds 256 --buffer in.bin --dump out.bin
```

## Design rules
These hold everywhere. Changing one needs a decision in `docs/decisions.md`.

- **The ISA is fixed and the hardware scales.** Lanes, resident warps, memory sizes and units come from a
  target profile. The 8-thread warp does not change (TGT-001, DEC-048). Code and specs name the parameter,
  not a number. The default target is `ecp5_85f` (DEC-049).
- **Registers are untyped 32-bit words.** Types live in the instruction and are checked by the assembler
  (ISA-020, ISA-082).
- **vGPRs are windowed:** `warp_base + v_idx`, with `v_idx < vgpr_count` enforced (ARCH-023).
- **Divergence uses explicit `EXEC` masks** saved in sGPRs. There is no hardware stack (ARCH-030).
- **Fixed-point `FMA` encodes one shift `S`,** not source formats (ISA-060).
- **Every instruction has a stage from 0 to 3,** and tools reject anything above `--stage N` (ISA-005).
- **The simulator has no timing** (SIM-009). Only the `LDS` bank conflict counter knows about beats
  (DEC-051).

## Where things are
| Path | Content |
| :--- | :--- |
| `spec/isa.yaml` | Only source for opcodes, bitfields, legal modifiers, stages and static types |
| `spec/targets.yaml` | Only source for target parameters and profiles |
| `docs/architecture.md`, `docs/isa.md`, `docs/verification.md` | Specs (`ARCH`, `ISA`, `SIM` requirements) |
| `docs/fpga_target_profiles.md` | Target profiles and launch limits (`TGT` requirements) |
| `docs/decisions.md`, `docs/issues.md` | Decision register (`DEC`) and open questions (`ISS`) |
| `docs/glossary.md` | The terms of the project, and words to avoid |
| `docs/conventions.md` | Rules for IDs and names |
| `docs/proposals/` | Drafts for a decision, named after their `ISS`; each states its status |
| `sim/isa.py`, `sim/disasm.py` | Encode, decode, disassemble |
| `sim/asm.py`, `sim/typecheck.py` | Python DSL, text assembler, `.hex` export, static types |
| `sim/core.py`, `sim/memory.py`, `sim/sanitizers.py` | Interpreter, memory, checks, counters, trace |
| `sim/f16.py` | Bit-exact `f16` arithmetic and the `SFU` tables |
| `sim/target.py` | Loads and validates target profiles |
| `examples/` | Kernels that draw into a framebuffer, with plain Python references |
| `tools/trace/` | Trace analysis: profile, warps, show, state, diff, HTML report |
| `tools/` | Doc table generator, ID checker, and exact `f16` reference (`study_f16.py`) |
| `tests/` | Tests, including the proof kernels of each stage |

`build/` holds generated files and is not in git.

## License
MIT, see `LICENSE`.
