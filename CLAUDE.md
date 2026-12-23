# pccfpga: SIMT GPU core for consumer FPGAs

A simplified, modern SIMT GPU core for consumer FPGAs (Artix-7, ECP5-85F, mid-range UltraScale+). It runs
general parallel compute and tile-based 3D rasterization done purely in compute. It is a clean-sheet
design with a fixed 64-bit ISA shaped around Block RAM and DSP slices, not a desktop GPU clone or a
RISC-V extension.

**Current phase:** lock down the ISA in Python with an assembler and a functional simulator. RTL comes
later and is checked against the simulator. `docs/roadmap.md` has the stages and what is next.

## Invariants
Do not break these without a new decision. The specs have the details.

- The ISA is fixed and the hardware scales. Lanes, resident warps, memory sizes and units come from a target
  profile; the 8-thread warp does not change (TGT-001, DEC-048). Code and specs name the parameter, not a number.
  The default target is `ecp5_85f` (DEC-049).
- Registers are untyped 32-bit words. Types live in the instruction and are checked by the assembler
  (ISA-020, ISA-082).
- vGPRs are windowed: `warp_base + v_idx`, with `v_idx < vgpr_count` enforced (ARCH-023).
- Divergence uses explicit `EXEC` masks saved in sGPRs. There is no hardware stack (ARCH-030).
- Fixed-point `FMA` encodes one shift `S`, not source formats (ISA-060).
- Every instruction has a stage from 0 to 3, and tools reject anything above `--stage N` (ISA-005).
- The simulator is instruction-accurate. Never add cycle timing (SIM-009). Only the `LDS` conflict
  counter knows about beats (DEC-051).

## Where things are
| Path | Content |
| :--- | :--- |
| `spec/isa.yaml` | Only source for opcodes, bitfields, legal modifiers, stages and static types |
| `spec/targets.yaml` | Only source for hardware parameters and target profiles |
| `docs/fpga_target_profiles.md` | Target profiles and launch limits (`TGT` requirements) |
| `docs/architecture.md`, `docs/isa.md`, `docs/verification.md` | Specs (`ARCH`, `ISA`, `SIM` requirements) |
| `docs/decisions.md`, `docs/issues.md` | Decision register (`DEC`) and open questions (`ISS`) |
| `docs/conventions.md` | Rules for the IDs |
| `docs/proposals/` | Drafts for a decision, named after their `ISS`; each states its status |
| `sim/target.py` | Loads and validates target profiles |
| `sim/isa.py`, `sim/disasm.py` | Encode, decode, disassemble |
| `sim/asm.py`, `sim/typecheck.py` | Python DSL, text assembler, `.hex` export, static types |
| `sim/f16.py` | Bit-exact `f16` arithmetic and the `SFU` tables |
| `sim/core.py`, `sim/memory.py`, `sim/sanitizers.py` | Interpreter, memory, fault checks, counters, trace |
| `examples/` | Kernels that draw into a framebuffer, with plain Python references |
| `tools/trace/` | Trace analysis: profile, warps, show, state, diff, HTML report |
| `tools/` | Doc table generator, ID checker, and exact `f16` reference (`study_f16.py`) |

## Working rules
- Never hard-code encodings in Python. Edit `spec/isa.yaml` or `spec/targets.yaml` and run `just docs`.
  Tables between `gen` markers in the docs are generated.
- If you find a gap or contradiction in the specs, log an `ISS` instead of choosing silently in code.
- Cite requirement, decision or issue IDs in code and tests that depend on them.
- Run Python only through uv (`uv run ...`) and add packages with `uv add`. Everything lives in the
  project's `.venv`. Never use the system Python or `pip`.

## Commands
```text
just sync                 install the locked environment
just check                lint and all tests; must pass before a commit
just test [pytest args]   tests only
just fmt | just docs      format | regenerate doc tables
just example all          draw the example kernels into build/; --report analyzes the run
just sim kernel.s         run a .s or .hex kernel; --trace records it in build/trace
just trace warps NAME     analyze a trace; see tools/trace/README.md
uv run python -m sim.asm kernel.s -o kernel.hex --stage 1
just sim kernel.hex --target ecp5_45f --block 8 1 --lds 256 --buffer in.bin --dump out.bin
```
