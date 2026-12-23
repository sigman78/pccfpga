# pccfpga

SIMT GPU core for consumer FPGAs. Current phase: ISA lock-down and a functional simulator in Python.

- Read `handoff.md` first. Section 3 lists the architectural invariants.
- `docs/architecture.md` and `docs/isa.md` are the specs. `docs/open-questions.md` lists where they
  are incomplete or contradictory; settle a question there before writing code that depends on it.
- `spec/isa.yaml` is the only place for opcodes, bitfields, legal modifiers and stage tags. Never
  hard-code them in Python.
- The simulator is instruction-accurate. Do not add cycle timing.

Commands: `just sync`, `just test [pytest args]`, `just lint`, `just fmt`, `just check`.
