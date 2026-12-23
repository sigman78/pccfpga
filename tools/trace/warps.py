"""How each warp ran: divergence, the instructions that cause it, barriers and paths."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from tools.trace.reader import Program, WarpKey, warp_key


@dataclass
class Segment:
    """Consecutive instructions of one warp with the same EXEC."""

    exec: int
    first: int  # issue_seq_id
    count: int
    low_pc: int
    high_pc: int


@dataclass
class WarpHistory:
    key: WarpKey
    instructions: int = 0
    vector: int = 0
    lost: int = 0  # lane slots of vector instructions that EXEC left empty
    path: int = 0  # equal for warps that executed the same sequence of pcs
    off_since: dict[int, int] = field(default_factory=dict)  # inactive lane: pc that disabled it
    segments: list[Segment] = field(default_factory=list)
    phases: list[int] = field(default_factory=list)  # instructions up to and including each BAR
    exited: bool = False


class WarpAnalysis:
    def __init__(self, program: Program):
        self.program = program
        self.warps: dict[WarpKey, WarpHistory] = {}
        self.lost_after: Counter[int] = Counter()  # lost slots by the pc that disabled the lane
        self.active_lanes: Counter[int] = Counter()  # vector instructions by popcount(EXEC)

    def add(self, record: dict) -> None:
        key, pc, mask = warp_key(record), record["pc"], record["exec_mask"]
        warp = self.warps.setdefault(key, WarpHistory(key))
        instr = self.program.executed(record)
        last = warp.segments[-1] if warp.segments else None
        if last and last.exec == mask:
            last.count += 1
            last.low_pc, last.high_pc = min(last.low_pc, pc), max(last.high_pc, pc)
        else:
            warp.segments.append(Segment(mask, warp.instructions, 1, pc, pc))
        warp.instructions += 1
        warp.path = hash((warp.path, pc))
        if not self.program.isa.is_scalar(instr):
            lost = self.program.target.warp_size - mask.bit_count()
            warp.vector += 1
            warp.lost += lost
            self.active_lanes[mask.bit_count()] += 1
            self.lost_after.update(warp.off_since.values())
        if "exec" in record["rd_writes"]:
            # A lane that stays off still belongs to the instruction that disabled it, which matters
            # when branches are nested.
            new = record["rd_writes"]["exec"]
            warp.off_since = {
                lane: pc if mask >> lane & 1 else warp.off_since[lane]
                for lane in range(self.program.target.warp_size)
                if not new >> lane & 1
            }
        if instr.name == "BAR":
            warp.phases.append(warp.instructions - sum(warp.phases))
        warp.exited |= instr.name == "EXIT"

    def utilization(self, warp: WarpHistory) -> float:
        """Share of lane slots in use, as in SIM-006."""
        slots = warp.vector * self.program.target.warp_size
        return 1 - warp.lost / slots if slots else 0.0

    def paths(self) -> Counter[int]:
        return Counter(warp.path for warp in self.warps.values())

    def barrier_waits(self) -> list[tuple[int, int]]:
        """For each barrier in program order: instructions issued before it, and the idle ones.

        A warp is idle for as many instructions as the longest warp of its workgroup executes more
        than itself before the BAR. This compares work, not time (SIM-009).
        """
        groups = defaultdict(list)
        for (core, y, x, _), warp in self.warps.items():
            groups[core, y, x].append(warp.phases)
        waits: list[tuple[int, int]] = []
        for phases in groups.values():
            for n in range(min(map(len, phases))):
                work = [p[n] for p in phases]
                if n == len(waits):
                    waits.append((0, 0))
                issued, idle = waits[n]
                waits[n] = issued + sum(work), idle + max(work) * len(work) - sum(work)
        return waits


class Timeline:
    """Resident warps over issue order, in at most `columns` cells per row.

    A row is reused when its warp exits, as a warp slot is. The trace has no slot numbers, so the
    rows need not match the slots of the simulator.
    """

    def __init__(self, program: Program, columns: int = 600):
        self.program, self.columns = program, columns
        self.width = 1  # instructions per column
        self.issued = 0
        self.rows = 0
        self.cells: dict[tuple[int, int], list] = {}  # [instructions, vector, active lanes, key]
        self._row_of: dict[WarpKey, int] = {}
        self._free: list[int] = []

    def add(self, record: dict) -> None:
        key = warp_key(record)
        if key not in self._row_of:
            if not self._free:
                self._free.append(self.rows)
                self.rows += 1
            self._row_of[key] = self._free.pop(self._free.index(min(self._free)))
        row = self._row_of[key]
        if self.issued == self.width * self.columns:
            self._halve()
        cell = self.cells.setdefault((row, self.issued // self.width), [0, 0, 0, key])
        self.issued += 1
        cell[0] += 1
        cell[3] = key
        instr = self.program.executed(record)
        if not self.program.isa.is_scalar(instr):
            cell[1] += 1
            cell[2] += record["exec_mask"].bit_count()
        if instr.name == "EXIT":
            self._free.append(self._row_of.pop(key))

    def _halve(self) -> None:
        """Merge neighboring columns, so that the timeline keeps fitting."""
        merged: dict[tuple[int, int], list] = {}
        for (row, column), (count, vector, active, key) in self.cells.items():
            cell = merged.setdefault((row, column // 2), [0, 0, 0, key])
            cell[0] += count
            cell[1] += vector
            cell[2] += active
            cell[3] = key
        self.cells, self.width = merged, 2 * self.width
