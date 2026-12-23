"""Where the instructions of a trace from the RTL waited (DEC-085).

The core needs some cycles for every instruction, even if nothing holds it back. These are left out,
so 0 means that it did not wait.
"""

from collections import defaultdict
from dataclasses import dataclass, field

from tools.trace.reader import Program, TraceError

# (name, from, to, cycles that it takes at least)
PARTS = (
    ("blocked", "enter", "ready", 2),  # on results of its warp
    ("queued", "ready", "first", 2),  # behind other warps, or behind too many memory instructions
    ("enters", "last", "lane", 6),  # the memory unit, behind other accesses
    ("memory", "lane", "result", 0),
    ("writes", "result", "done", 2),  # waits for a gap to write its result
)


@dataclass
class Instruction:
    """The sums over all executions of one pc."""

    count: int = 0
    beats: int = 0
    waits: dict[str, int] = field(default_factory=lambda: defaultdict(int))


class Times:
    def __init__(self, program: Program):
        self.program = program
        self.cycles = 0  # until the last instruction was finished
        self.at: dict[int, Instruction] = defaultdict(Instruction)

    def add(self, record: dict) -> None:
        if "cycles" not in record:
            raise TraceError("this trace has no times; record one with `just rtl-trace`")
        at, found = record["cycles"], self.at[record["pc"]]
        self.cycles = max(self.cycles, at["write"])
        found.count += 1
        found.beats += at["last"] - at["first"] + 1
        for name, start, end, least in PARTS:
            if start in at and end in at:
                found.waits[name] += at[end] - at[start] - least

    @property
    def beats(self) -> int:
        return sum(found.beats for found in self.at.values())
