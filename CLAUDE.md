# pccfpga

SIMT GPU core for consumer FPGAs. Current phase: ISA lock-down and a functional simulator in Python.

- Read `handoff.md` first. Section 3 lists the architectural invariants.
- `docs/architecture.md` and `docs/isa.md` are the specs. `docs/decisions.md` records why they say what
  they do.
- `docs/issues.md` lists what is still open. If you find a gap or contradiction, log an `ISS` there
  instead of choosing silently in code.
- Requirements, decisions and issues carry permanent IDs. Follow `docs/conventions.md`, and cite IDs in
  code and tests that depend on them.
- `spec/isa.yaml` is the only place for opcodes, bitfields, legal modifiers and stage tags. Never
  hard-code them in Python. Tables in `docs/isa.md` between `gen` markers are generated.
- The simulator is instruction-accurate. Do not add cycle timing.
- Run Python only through uv (`uv run ...`), and add packages with `uv add`. Everything lives in the
  project's `.venv`. Never use the system Python or `pip`.

Commands: `just sync`, `just test [pytest args]`, `just lint`, `just fmt`, `just docs`, `just check`.
