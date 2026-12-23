"""Where a program spends its instructions, and how well each one uses lanes and memory."""

from collections import Counter
from dataclasses import fields

from sim.sanitizers import Counters
from tools.trace.reader import Program, WarpKey, warp_key

TOTALS = [f.name for f in fields(Counters) if f.name != "target"]


class Profile:
    """The counters of SIM-006 for each pc. Their sum equals the simulator's own counters."""

    def __init__(self, program: Program):
        self.program = program
        self.at: dict[int, Counters] = {}
        self.taken: Counter[int] = Counter()  # branches by pc
        self._branches: dict[WarpKey, int] = {}  # warps whose last instruction was a branch

    def add(self, record: dict) -> None:
        pc, key = record["pc"], warp_key(record)
        instr = self.program.executed(record)
        if key in self._branches:
            branch = self._branches.pop(key)
            self.taken[branch] += pc != branch + 1
        if instr.name == "BRA":
            self._branches[key] = pc

        counters = self.at.setdefault(pc, Counters(self.program.target))
        counters.instructions += 1
        if not self.program.isa.is_scalar(instr):
            counters.vector(record["exec_mask"])
        addresses = {op["lane"] or 0: op["addr"] for op in record["mem_ops"]}
        if instr.space == "glob":
            counters.global_access(list(addresses.values()))
        elif instr.space == "lds":
            counters.lds_access(addresses, atomic=instr.name == "ATOM_ADD")

    @property
    def total(self) -> Counters:
        sums = {name: sum(getattr(c, name) for c in self.at.values()) for name in TOTALS}
        return Counters(self.program.target, **sums)

    def by_opcode(self) -> Counter[str]:
        mix: Counter[str] = Counter()
        for pc, counters in self.at.items():
            mix[self.program.instr(pc).name] += counters.instructions
        return mix

    def rows(self) -> list[dict]:
        """One row per instruction of the program. A value that does not apply is None."""
        total = self.total.instructions or 1
        rows = []
        for pc in range(len(self.program.words)):
            c = self.at.get(pc, Counters(self.program.target))
            instr = self.program.instr(pc)
            conditional = instr and instr.name == "BRA" and instr.space != "always"
            rows.append(
                {
                    "pc": pc,
                    "count": c.instructions,
                    "share": c.instructions / total,
                    "lanes": c.active_lanes / c.vector_instructions
                    if c.vector_instructions
                    else None,
                    "taken": self.taken[pc] / c.instructions
                    if conditional and c.instructions
                    else None,
                    "to": self.program.branch_target(pc),
                    "lines": c.lines_per_access if c.global_instructions else None,
                    "conflicts": c.lds_bank_conflicts if c.lds_instructions else None,
                    "text": self.program.text(pc),
                }
            )
        return rows
