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
        self.taken: Counter[int] = Counter()  # conditional branches by pc
        # How often a warp executed one pc right after another. -1 stands for the start of a warp.
        self.pairs: Counter[tuple[int, int]] = Counter()
        self._last: dict[WarpKey, int] = {}

    def add(self, record: dict) -> None:
        pc, key = record["pc"], warp_key(record)
        instr = self.program.executed(record)
        last = self._last.get(key, -1)
        self._last[key] = pc
        self.pairs[last, pc] += 1
        if last >= 0 and self.program.is_conditional(last):
            self.taken[last] += pc != last + 1

        counters = self.at.setdefault(pc, Counters(self.program.target))
        counters.instructions += 1
        if not self.program.isa.is_scalar(instr):
            counters.vector(record["exec_mask"])
        addresses = {op["lane"] or 0: op["addr"] for op in record["mem_ops"]}
        if instr.name in ("LD", "ST", "ATOM_ADD"):
            counters.access(instr.name, len(addresses))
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

    def vgpr_reads(self) -> Counter[int]:
        """Vector instructions by the number of different vGPRs they read (TGT-004)."""
        isa, reads = self.program.isa, Counter()
        for pc, counters in self.at.items():
            instr = self.program.instr(pc)
            operands = isa.by_name[instr.name].used_operands(instr.space, instr.type)
            used = {getattr(instr, name) for name, kind in operands.items() if kind == "src"}
            reads[sum(reg in isa.vgpr for reg in used)] += counters.vector_instructions
        return +reads

    def rows(self) -> list[dict]:
        """One row per instruction of the program. A value that does not apply is None."""
        total = self.total.instructions or 1
        rows = []
        for pc in range(len(self.program.words)):
            c = self.at.get(pc, Counters(self.program.target))
            conditional = self.program.is_conditional(pc)
            to = self.program.branch_target(pc)
            # A conditional branch to the next pc looks the same whether it was taken or not.
            known = to is not None and not (conditional and to == pc + 1)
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
                    "to": to,
                    "taken_count": self.pairs[pc, to] if known else None,
                    "lines": c.lines_per_access if c.global_instructions else None,
                    "conflicts": c.lds_bank_conflicts if c.lds_instructions else None,
                    "text": self.program.text(pc),
                }
            )
        return rows
