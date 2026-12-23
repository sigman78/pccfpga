# Instructions for pccfpga

SIMT GPU core for FPGAs, currently a Python assembler and simulator. Read `README.md` first: it has the
overview, design rules, file map and commands. `docs/roadmap.md` has what is next.

- **Design rules:** do not break those in `README.md` without a new decision from the user.
- **Encodings and parameters:** edit `spec/isa.yaml` or `spec/targets.yaml` and run `just docs`. Never
  hard-code them in Python, and never edit the tables between `gen` markers.
- **Timing:** never add cycles to the simulator or its tools (SIM-009).
- **Gaps in the specs:** log an `ISS` in `docs/issues.md` instead of choosing silently in code.
- **Terms:** use `docs/glossary.md` in specs, code, tool output and answers. Specs and
  technical docs use the main term; its listed synonyms are fine elsewhere. Do not invent others.
- **IDs:** follow `docs/conventions.md`, and cite requirement, decision or issue IDs in code and tests
  that depend on them.
- **Python:** only through uv (`uv run ...`, `uv add`), in the project's `.venv`. Never the system Python
  or `pip`.
- **Before a commit:** `just check` and `uv run python -m tools.check_ids` must pass.
- **This file:** keep it short. General knowledge about the project goes into `README.md`.
