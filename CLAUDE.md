# pccfpga: SIMT GPU core for consumer FPGAs

A simplified, modern SIMT GPU core for consumer FPGAs (Artix-7, ECP5-85F, mid-range UltraScale+). It runs
general parallel compute and tile-based 3D rasterization done purely in compute. It is a clean-sheet
design with a fixed 64-bit ISA shaped around Block RAM and DSP slices, not a desktop GPU clone or a
RISC-V extension.

**Current phase:** lock down the ISA in Python with an assembler and a functional simulator. RTL comes
later and is checked against the simulator. `docs/roadmap.md` has the stages and what is next.

## Invariants
Do not break these without a new decision. The specs have the details.

- 4 physical lanes run 8-thread warps, with 8 resident warps and 16 KB of LDS per core (ARCH-001 to ARCH-008).
- Registers are untyped 32-bit words. Types live in the instruction and are checked by the assembler
  (ISA-020, ISA-082).
- vGPRs are windowed: `warp_base + v_idx`, with `v_idx < vgpr_count` enforced (ARCH-023).
- Divergence uses explicit `EXEC` masks saved in sGPRs. There is no hardware stack (ARCH-030).
- Fixed-point `FMA` encodes one shift `S`, not source formats (ISA-060).
- Every instruction has a stage from 0 to 3, and tools reject anything above `--stage N` (ISA-005).
- The simulator is instruction-accurate. Never add cycle timing (SIM-009).

## Where things are
| Path | Content |
| :--- | :--- |
| `spec/isa.yaml` | Only source for opcodes, bitfields, legal modifiers, stages and static types |
| `docs/architecture.md`, `docs/isa.md`, `docs/verification.md` | Specs (`ARCH`, `ISA`, `SIM` requirements) |
| `docs/decisions.md`, `docs/issues.md` | Decision register (`DEC`) and open questions (`ISS`) |
| `docs/conventions.md` | Rules for the IDs |
| `docs/proposals/` | Drafts awaiting a decision, named after their `ISS` |
| `sim/isa.py`, `sim/disasm.py` | Encode, decode, disassemble |
| `sim/asm.py`, `sim/typecheck.py` | Python DSL, text assembler, `.hex` export, static types |
| `sim/core.py`, `sim/memory.py`, `sim/sanitizers.py` | Interpreter, memory, fault checks, counters, trace |
| `tools/` | Doc table generator and ID checker |

## Working rules
- Never hard-code encodings in Python. Edit `spec/isa.yaml` and run `just docs`. Tables in `docs/isa.md`
  between `gen` markers are generated.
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
uv run python -m sim.asm kernel.s -o kernel.hex --stage 1
uv run python -m sim.core kernel.hex --stage 1 --block 8 1 --lds 256 --buffer in.bin --dump out.bin
```
