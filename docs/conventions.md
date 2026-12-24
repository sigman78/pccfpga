# Documentation Conventions

Every requirement, decision and issue has a permanent ID, so code, tests and commits can refer to it.

| Prefix | Artifact | Defined in |
| :--- | :--- | :--- |
| `ARCH-nnn` | Architecture requirement | `docs/architecture.md` |
| `ISA-nnn` | Instruction set requirement | `docs/isa.md` |
| `SIM-nnn` | Simulator and verification requirement | `docs/verification.md` |
| `TGT-nnn` | Target profile requirement | `docs/fpga_target_profiles.md` |
| `DEC-nnn` | Decision, with its source and where it was applied | `docs/decisions.md` |
| `ISS-nnn` | Open question, defect or task | `docs/issues.md` |

## Rules

1. The definition of an ID is in bold, once. Every other mention is plain text.
2. IDs are never renumbered or reused. Gaps in the numbering are fine.
3. A retired requirement stays in place, marked "Withdrawn" with the decision that withdrew it.
4. An issue is closed by a decision. Move it to the Closed table in `docs/issues.md` and name the `DEC`,
   or the revision that completed it if it was a task.
5. A decision is not edited after it is applied. A new decision supersedes it, and both say so. The proposal of a
   closed issue is removed, unless something in it is still open or of use (DEC-103).
6. A spec change raises the revision and adds a changelog line that names its decisions.
7. Tests name the requirement, decision or issue they check in a docstring or test ID.
8. Names follow `docs/glossary.md`. A new term is added there before it is used.

`just check` fails on an ID that is defined twice or used without a definition, and on generated tables
that no longer match `spec/isa.yaml` or `spec/targets.yaml`. Run `just docs` to regenerate the tables.
