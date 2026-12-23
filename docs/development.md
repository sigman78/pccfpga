# Development

How the project is built and where its parts are. `README.md` has the overview and how to run kernels.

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

## Working rules
- **Encodings and parameters:** edit `spec/isa.yaml` or `spec/targets.yaml` and run `just docs`. Never
  hard-code them in Python, and never edit the tables between `gen` markers.
- **Timing:** never add cycles to the simulator or its trace records (SIM-009). Tools may estimate them from
  a finished trace, only with the costs in `spec/costs.yaml` (SIM-014).
- **Machine-readable output:** every page or chart for people also gets a counterpart for scripts and
  language models, from the same data: a compact Markdown summary and the full data as JSON. `write_page` in
  `tools/page.py` writes all three.
- **Gaps in the specs:** log an `ISS` in `docs/issues.md` instead of choosing silently in code.
- **Terms:** use `docs/glossary.md` in specs, code and tool output. Specs and technical docs use the main
  term; its listed synonyms are fine elsewhere. Do not invent others.
- **IDs:** follow `docs/conventions.md`, and cite requirement, decision or issue IDs in code and tests
  that depend on them.
- **Python:** only through uv (`uv run ...`, `uv add`), in the project's `.venv`. Never the system Python
  or `pip`.
- **Before a commit:** `just check` and `uv run python -m tools.check_ids` must pass.
- **Where to write things down:** what users of the project need goes into `README.md`, and what its
  developers need goes here.

## Where things are
| Path | Content |
| :--- | :--- |
| `spec/isa.yaml` | Only source for opcodes, bitfields, legal modifiers, stages and static types |
| `spec/targets.yaml` | Only source for target parameters and profiles |
| `spec/costs.yaml` | Assumed costs per profile, for estimates by the trace tools |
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
| `stress/` | Stress kernels with NumPy references, and what they revealed about the ISA |
| `tools/trace/` | Trace analysis: profile, costs, memory, warps, show, state, diff, HTML report |
| `tools/usage.py` | What all kernels together use of the ISA |
| `tools/bench.py`, `tools/bench.html` | One page about all kernels: time, occupancy, memory and ISA use |
| `tools/page.py`, `tools/page.css`, `tools/page.js` | Shared parts of the HTML pages, and their counterparts |
| `tools/` | Doc table generator, ID checker, and exact `f16` reference (`study_f16.py`) |
| `tests/` | Tests, including the proof kernels of each stage |

`build/` holds generated files and is not in git.

## Commands
`README.md` has the commands that run and analyze kernels.

| Command | What it does |
| :--- | :--- |
| `just check` | Lint and all tests |
| `just test [pytest args]` | Tests only |
| `just fmt` | Format, and apply safe lint fixes |
| `just docs` | Regenerate the tables in the docs from `spec/` |
| `uv run python -m tools.check_ids` | Check the IDs in docs and code |
