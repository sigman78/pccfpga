"""GLOB and CONST accesses: their pattern, the lines they need and what an L1 cache would hold.

The cache is the one of the RTL (DEC-078): write-through, a store does not fetch a line, an
`ATOM_ADD` reads one like a load, and CONST has a part of its own.
"""

from collections import Counter
from dataclasses import dataclass, field

from sim.target import Target
from tools.trace.reader import Program, WarpKey, warp_key

# Bytes for GLOB, and its ways, and bytes for CONST
L1_SHAPE = {
    "BYPASS": (0, 1, 2048),
    "DM_2KB": (2048, 1, 2048),
    "DM_4KB": (4096, 1, 4096),
    "SA_4KB": (4096, 2, 2048),
}
# Loads in the first two groups fetch one value for a whole warp.
PATTERNS = ("scalar", "uniform", "one lane", "consecutive", "strided", "scattered")


def pattern(addresses: dict[int | None, int], size: int) -> str:
    """How the addresses of one instruction relate to its lanes. A scalar load has lane None."""
    if None in addresses:
        return "scalar"
    if len(addresses) == 1:
        return "one lane"
    lanes = sorted(addresses)
    pairs = list(zip(lanes, lanes[1:], strict=False))
    steps = {(addresses[b] - addresses[a]) / (b - a) for a, b in pairs}
    if steps == {0}:
        return "uniform"
    if steps == {size}:
        return "consecutive"
    return "strided" if len(steps) == 1 else "scattered"


class LineCache:
    """A cache of lines. With no capacity, nothing hits.

    A miss takes the way that its set has filled the longest ago, or the only one.
    `refetched` counts the misses that fetch the line which their set has lost last, as the counter
    of the hardware does (DEC-101).
    """

    def __init__(self, capacity: int, line_bytes: int, ways: int = 1):
        self.sets = capacity // line_bytes // ways
        self._lines: dict[int, tuple[int | None, ...]] = {}  # of each set, the oldest one first
        self._empty = (None,) * ways
        self._lost: dict[int, int | None] = {}
        self.refetched = 0

    def load(self, line: int) -> bool:
        """Whether the line is present. Afterwards it is."""
        if not self.sets:
            return False
        place = line % self.sets
        before = self._lines.get(place, self._empty)
        if line in before:
            return True
        self.refetched += self._lost.get(place) == line
        self._lost[place], self._lines[place] = before[0], (*before[1:], line)
        return False


def caches(target: Target) -> tuple[LineCache, LineCache]:
    """Those for GLOB and for CONST."""
    glob, ways, const = L1_SHAPE[target.l1_mode]
    line = target.coalesce_line_bytes
    return LineCache(glob, line, ways), LineCache(const, line)


@dataclass
class Access:
    """What one GLOB or CONST instruction asked for."""

    key: WarpKey
    order: int  # position in the trace
    seq: int
    pc: int
    op: str
    space: str
    pattern: str
    addresses: dict[int | None, int]
    size: int
    lines: int
    hits: int  # lines found in a cache; always 0 for ST
    refetched: int  # lines that another one had just replaced in the cache


@dataclass
class Group:
    """Totals of the accesses that share a pc, or an instruction kind and a pattern."""

    count: int = 0
    lanes: int = 0
    lines: int = 0
    hits: int = 0
    refetched: int = 0
    patterns: Counter[str] = field(default_factory=Counter)
    addresses: set[int] = field(default_factory=set)
    read_only: int = 0  # loads of bytes that the launch never writes; set by finish()

    def add(self, access: Access) -> None:
        self.count += 1
        self.lanes += len(access.addresses)
        self.lines += access.lines
        self.hits += access.hits
        self.refetched += access.refetched
        self.patterns[access.pattern] += 1
        self.addresses.update(access.addresses.values())

    def merge(self, other: "Group") -> None:
        for name in ("count", "lanes", "lines", "hits", "refetched", "read_only"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.patterns.update(other.patterns)
        self.addresses |= other.addresses


class MemoryAnalysis:
    """Replays the accesses of a trace, in issue order, through the caches of the target."""

    def __init__(self, program: Program, target: Target | None = None):
        """`target` replaces the one that recorded the trace."""
        self.program, self.target = program, target or program.target
        self.accesses: list[Access] = []
        self.written: set[int] = set()  # bytes of GLOB
        # Refetched lines, by the instruction that loads one and that which had replaced it
        self.turns: Counter[tuple[int, int]] = Counter()
        self._fetched_by: dict[tuple[str, int], int] = {}  # the pc for each set
        self.records = 0
        self._l1, self._const = caches(self.target)

    def add(self, record: dict) -> Access | None:
        """Take a trace record. Returns None if it does not touch GLOB or CONST."""
        ops = record["mem_ops"]
        self.records += 1
        if not ops or ops[0]["space"] == "lds":
            return None
        op, space, size = ops[0]["op"], ops[0]["space"], ops[0]["size"]
        addresses = {o["lane"]: o["addr"] for o in ops}
        lines = sorted({a // self.target.coalesce_line_bytes for a in addresses.values()})
        hits = refetched = 0
        if op != "ST":
            cache = self._const if space == "const" else self._l1
            before = cache.refetched
            for line in lines:
                last = cache.refetched
                if cache.load(line):
                    hits += 1
                elif cache.sets:
                    place = space, line % cache.sets
                    if cache.refetched > last:
                        self.turns[record["pc"], self._fetched_by[place]] += 1
                    self._fetched_by[place] = record["pc"]
            refetched = cache.refetched - before
        if op != "LD":
            for a in set(addresses.values()):
                self.written.update(range(a, a + size))
        found = Access(
            warp_key(record),
            self.records - 1,
            record["issue_seq_id"],
            record["pc"],
            op,
            space,
            pattern(addresses, size),
            addresses,
            size,
            len(lines),
            hits,
            refetched,
        )
        self.accesses.append(found)
        return found

    def groups(self, accesses: list[Access], by) -> dict:
        """Totals per value of `by(access)`, in order of first use."""
        found: dict = {}
        for access in accesses:
            group = found.setdefault(by(access), Group())
            group.add(access)
            if access.op == "LD":
                group.read_only += not any(
                    byte in self.written
                    for a in set(access.addresses.values())
                    for byte in range(a, a + access.size)
                )
        return found

    def strides(self, accesses: list[Access]) -> dict[int, tuple[int, float]]:
        """For each pc: the most common step of a warp's first address, and how common it is."""
        last: dict[tuple[WarpKey, int], int] = {}
        steps: dict[int, Counter[int]] = {}
        for a in accesses:
            first = next(iter(a.addresses.values()), None)
            if first is None:
                continue
            if (a.key, a.pc) in last:
                steps.setdefault(a.pc, Counter())[first - last[a.key, a.pc]] += 1
            last[a.key, a.pc] = first
        found = {pc: counter.most_common(1)[0] for pc, counter in steps.items()}
        return {pc: (step, n / steps[pc].total()) for pc, (step, n) in found.items()}


def address_map(launches: list[MemoryAnalysis], columns: int = 300, rows: int = 96) -> dict:
    """Which GLOB lines were used when, over launches that follow each other.

    Lines that no instruction touched are left out. A cell is row, column, loads, and stores or
    atomics.
    """
    size = launches[0].target.coalesce_line_bytes
    total = sum(launch.records for launch in launches)
    used: list[tuple[int, bool, set[int]]] = []  # column, whether it loads, lines
    first = 0
    for launch in launches:
        for a in launch.accesses:
            if a.space == "glob":
                lines = {address // size for address in a.addresses.values()}
                used.append(((first + a.order) * columns // total, a.op == "LD", lines))
        first += launch.records
    order = sorted({line for _, _, lines in used for line in lines})
    rows = min(rows, len(order))
    row_of = {line: n * rows // len(order) for n, line in enumerate(order)}
    cells: dict[tuple[int, int], list[int]] = {}
    for column, loads, lines in used:
        for line in lines:
            cells.setdefault((row_of[line], column), [0, 0])[not loads] += 1
    spans: list[list[int]] = [[] for _ in range(rows)]
    for line in order:
        spans[row_of[line]].append(line * size)
    return {
        "columns": columns,
        "spans": [[starts[0], starts[-1] + size - 1] for starts in spans],
        "cells": [[*place, *counts] for place, counts in cells.items()],
    }
