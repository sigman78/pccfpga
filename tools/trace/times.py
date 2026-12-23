"""Where the instructions of a trace from the RTL waited (DEC-085).

The time of a warp is cut at the first beat of each instruction, so every cycle belongs to one
instruction and to one of three reasons (WARP_PARTS). The way through the memory unit happens at the
same time as later instructions, so MEMORY_PARTS are not a part of that.
"""

from collections import defaultdict
from dataclasses import dataclass, field

from tools.trace.reader import Program, TraceError, WarpKey, warp_key

# From the first beat of the instruction before to that of this one
WARP_PARTS = (
    "fetch",  # until it is in the scoreboard
    "blocked",  # until the results that it needs are there
    "queued",  # behind other warps, or behind too many memory instructions
)
# (name, from, to, cycles that it takes at least). These are left out, so 0 means no wait.
MEMORY_PARTS = (
    ("enters", "last", "lane", 6),  # the memory unit, behind other accesses
    ("memory", "lane", "result", 0),
    ("writes", "result", "done", 2),  # waits for a gap to write its result
)


@dataclass
class Instruction:
    """The sums over all executions of one pc."""

    count: int = 0
    beats: int = 0
    parts: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    @property
    def warp_cycles(self) -> int:
        return sum(self.parts[name] for name in WARP_PARTS)


class Times:
    def __init__(self, program: Program):
        self.program = program
        self.cycles = 0  # until the last instruction was finished
        self.at: dict[int, Instruction] = defaultdict(Instruction)
        # Instructions of one warp may commit in any order (SIM-015). These wait for the one before.
        self.waiting: dict[WarpKey, dict[int, dict]] = defaultdict(dict)
        self.last: dict[WarpKey, tuple[int, int]] = {}  # number and first beat

    def add(self, record: dict) -> None:
        if "cycles" not in record:
            raise TraceError("this trace has no times; record one with `just rtl-trace`")
        at, found = record["cycles"], self.at[record["pc"]]
        self.cycles = max(self.cycles, at["write"])
        found.count += 1
        found.beats += at["last"] - at["first"] + 1
        for name, start, end, least in MEMORY_PARTS:
            if start in at and end in at:
                found.parts[name] += at[end] - at[start] - least
        key = warp_key(record)
        waiting = self.waiting[key]
        waiting[record["issue_seq_id"]] = record
        number, before = self.last.get(key, (-1, None))
        while step := waiting.pop(number + 1, None):
            before = self.divide(step, before)
            number += 1
            self.last[key] = number, before

    def divide(self, record: dict, before: int | None) -> int:
        """Give each cycle since the first beat before this one a reason. Returns its first beat."""
        at, parts = record["cycles"], self.at[record["pc"]].parts
        time = at["enter"] if before is None else before
        for name, end in zip(WARP_PARTS, ("enter", "ready", "first"), strict=True):
            parts[name] += max(0, at[end] - time)
            time = max(time, at[end])
        return time

    @property
    def beats(self) -> int:
        return sum(found.beats for found in self.at.values())

    @property
    def warp_cycles(self) -> int:
        """The time of all warps together."""
        return sum(found.warp_cycles for found in self.at.values())
