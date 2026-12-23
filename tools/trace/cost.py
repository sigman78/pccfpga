"""Estimated cycles of a trace, from the assumed costs in spec/costs.yaml (SIM-014).

The trace says what each warp executed. This replays it on a simple core: one pipeline, in-order
warps, and always the ready warp that has waited longest. Instructions of a warp wait for the
registers, predicates and `EXEC` that they use. Compare estimates with each other, and do not take
one for a speed.
"""

from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import cache
from heapq import heappop, heappush
from pathlib import Path
from typing import NamedTuple

import yaml

from sim.isa import Instr, SpecError, load
from sim.sanitizers import Counters
from sim.target import Target, parse_targets, read_spec
from tools.trace.memory import MemoryAnalysis
from tools.trace.reader import Program, Trace, WarpKey, warp_key

COSTS_PATH = Path(__file__).resolve().parents[2] / "spec" / "costs.yaml"
OCCUPANCY = {"scalar", "third_vgpr", "iterations"}
LATENCY = {"alu", "multiply", "f16", "sfu", "lds", "const", "l1_hit", "memory"}
LATENCY |= {"branch", "exec", "barrier"}
PREDICATES = ("pdst", "psrc")
F16_ARITHMETIC = ("ADD", "SUB", "MIN", "MAX", "CMP", "FMA", "CVT")


@dataclass(frozen=True)
class Costs:
    """One profile of spec/costs.yaml: hardware, clock rate and costs."""

    name: str
    base: str  # the target that it starts from
    target: Target
    mhz: int
    occupancy: dict[str, int]
    latency: dict[str, int]
    classes: dict[str, str]  # instruction name to a name in `latency`

    def change(self, name: str, value: int) -> "Costs":
        """A copy with one cost replaced."""
        if name in self.occupancy:
            return replace(self, occupancy={**self.occupancy, name: value})
        if name in self.latency:
            return replace(self, latency={**self.latency, name: value})
        known = ", ".join([*self.occupancy, *self.latency])
        raise ValueError(f"unknown cost {name}; choose from {known}")

    def refusal(self, words: int, stage: int, kernel: dict) -> str | None:
        """Why this hardware cannot run a launch (TGT-002), or None if it can."""
        block = kernel.get("block_dim", [self.target.warp_size, 1])
        warps = block[0] * block[1] // self.target.warp_size
        needs = (
            ("STAGE_MAX", stage),
            ("IMEM_DEPTH", words),
            ("LDS_BYTES", kernel.get("lds_bytes", 0)),
            ("MAX_WARPS", warps),
            ("VGPR_POOL_PER_LANE", warps * kernel.get("vgpr_count", 0)),
        )
        for name, needed in needs:
            if needed > getattr(self.target, name.lower()):
                return f"needs {name} = {needed}"
        return None


def parse_costs(spec: dict) -> dict[str, Costs]:
    """Build and validate every profile."""

    def bad(why: str) -> SpecError:
        return SpecError(f"spec/costs.yaml: {why}")

    named = [(name, unit) for unit, names in spec["classes"].items() for name in names]
    classes = dict(named)
    if len(named) != len(classes) or set(classes) != set(load().by_name):
        raise bad("classes must name every instruction once")
    if set(spec["occupancy"]) != OCCUPANCY or set(spec["latency"]) != LATENCY:
        raise bad("missing or unknown costs")
    if not set(classes.values()) <= LATENCY:
        raise bad("a class has no latency")
    hardware = read_spec()
    profiles = {}
    for name, given in spec["profiles"].items():
        changes = dict(given)
        base, mhz = changes.pop("target", name), changes.pop("mhz")
        found = next((p for p in hardware["profiles"] if p["name"] == base), None)
        if found is None:
            raise bad(f"{name}: unknown target {base}")
        values = {**found["values"], **changes.pop("parameters", {})}
        entry = {"name": name, "values": values}
        target = parse_targets({**hardware, "profiles": [entry]})[name]
        costs = Costs(name, base, target, mhz, spec["occupancy"], spec["latency"], classes)
        for cost, value in changes.items():
            try:
                costs = costs.change(cost, value)
            except ValueError as e:
                raise bad(f"{name}: {e}") from None
        numbers = (mhz, *costs.occupancy.values(), *costs.latency.values())
        if any(not isinstance(n, int) or n < 0 for n in numbers) or not mhz:
            raise bad(f"{name}: costs must be whole numbers from 0 up")
        profiles[name] = costs
    return profiles


@cache
def load_costs() -> dict[str, Costs]:
    """Every profile in spec/costs.yaml, by name."""
    return parse_costs(yaml.safe_load(COSTS_PATH.read_text(encoding="utf-8")))


@dataclass
class Use:
    """What every execution of one pc has in common."""

    beats: int
    unit: str  # a name in `latency`
    reads: tuple[str, ...]
    writes: tuple[str, ...]


class CostModel:
    """Occupancy and latency of single instructions under one profile."""

    def __init__(self, program: Program, costs: Costs):
        self.program, self.costs = program, costs
        self.target = costs.target
        self._uses: dict[int, Use] = {}

    def use(self, pc: int) -> Use:
        if pc not in self._uses:
            self._uses[pc] = self._describe(self.program.instr(pc))
        return self._uses[pc]

    def _describe(self, i: Instr) -> Use:
        isa, occupancy = self.program.isa, self.costs.occupancy
        reads, writes = [], []
        for name, kind in isa.by_name[i.name].used_operands(i.space, i.type).items():
            value = getattr(i, name, 0)
            if kind in PREDICATES:
                register = f"p{value & 7}"
            elif "src" in kind or "dst" in kind:
                register = isa.reg_name(value)
            else:
                continue
            (writes if "dst" in kind else reads).append(register)
        if i.pred:
            reads.append(f"p{i.pred & 7}")
        scalar = isa.is_scalar(i)
        if not scalar or i.name in ("VOTE", "SAVEXEC") or "sr_exec" in reads:
            reads.append("exec")
        if i.name in ("SAVEXEC", "SETEXEC"):
            writes.append("exec")
        unit = self._unit(i)
        lanes = 1 if scalar else self.target.warp_size
        beats = occupancy["scalar"] if scalar else lanes // self.target.phys_lanes
        if unit == "multiply":
            each = occupancy["iterations"] if self.target.fma_mode == "ITER4" else 1
            beats = max(beats, -(-lanes // self.target.fma_units) * each)
        elif unit == "sfu":
            beats = max(beats, lanes)  # one unit for all lanes (HAS_SFU)
        if len({r for r in reads if r[0] == "v"}) > self.target.vgpr_read_ports:
            beats += occupancy["third_vgpr"]
        return Use(beats, unit, tuple(reads), tuple(writes))

    def _unit(self, i: Instr) -> str:
        isa, unit = self.program.isa, self.costs.classes[i.name]
        if i.space in ("lds", "const"):
            return i.space
        if unit == "exec" and isa.branch_offset(i) is not None:
            return "branch"
        source = isa.source_type(i) if i.name == "CVT" else None
        half = i.type in ("f16", "f16x2") or (source and source.name == "f16")
        return "f16" if half and i.name in F16_ARITHMETIC else unit


@dataclass
class _Step:
    pc: int
    beats: int
    latency: int
    bus: int = 0  # cycles on the memory bus


@dataclass
class _Warp:
    key: WarpKey
    steps: deque[_Step] = field(default_factory=deque)
    # Per register, or "next" for the next instruction: when it is ready, why not sooner, and the pc
    # that it waits for.
    ready: dict[str, tuple[int, str, int]] = field(default_factory=dict)
    waiting: bool = False  # at a barrier
    issued: int = -1
    row: int = 0
    free: int = 0  # end of its latest instruction, or its launch
    next: tuple[int, str, int] = (0, "launch", -1)  # the entry of `ready` that it waits for


class Issue(NamedTuple):
    """One instruction in the replay. All times are estimated cycles."""

    key: WarpKey
    row: int  # place of the warp among the resident ones
    pc: int
    since: int  # when the warp had finished issuing the instruction before, or was launched
    ready: int  # when everything that this instruction needs was there
    why: str  # what came last, as a name in `latency`
    late: int  # the pc that made it, or -1
    start: int
    end: int  # of the beats; the result takes longer
    bus: tuple[int, int]  # when the memory bus moved its lines


@dataclass
class Estimate:
    cycles: int
    busy: int
    waits: Counter[str]  # idle cycles of the pipeline by cause
    beats_at: Counter[int]
    waits_at: Counter[int]  # idle cycles by the pc whose result was late
    schedule: list[Issue] = field(default_factory=list)  # in time order, if it was asked for


class CostAnalysis:
    """Collects a trace. `estimate()` then replays it."""

    def __init__(self, program: Program, costs: Costs, kernel: dict | None = None):
        """`kernel` is the descriptor in the trace header. It limits the resident workgroups."""
        self.model = CostModel(program, costs)
        self.memory = MemoryAnalysis(program, costs.target)
        self.kernel = kernel or {}
        self._warps: dict[WarpKey, _Warp] = {}

    def add(self, record: dict) -> None:
        key, pc = warp_key(record), record["pc"]
        instr = self.model.program.executed(record)
        use, latency = self.model.use(pc), self.model.costs.latency
        step = _Step(pc, use.beats, latency[use.unit])
        target = self.model.target
        access = self.memory.add(record)
        if instr.space == "lds":
            counters = Counters(target)
            addresses = {op["lane"] or 0: op["addr"] for op in record["mem_ops"]}
            counters.lds_access(addresses, atomic=instr.name == "ATOM_ADD")
            step.beats += counters.lds_bank_conflicts
        elif access:
            step.beats = max(step.beats, access.lines)  # the coalescer sends a line per beat
            misses = access.lines - access.hits
            step.bus = misses * -(-target.coalesce_line_bytes * 8 // target.mem_bus_width)
            hit = latency["const" if access.space == "const" else "l1_hit"]
            step.latency = latency["memory"] if misses else hit
        elif instr.space in ("glob", "const"):
            step.latency = 0  # no active lane
        self._warps.setdefault(key, _Warp(key)).steps.append(step)

    def beats(self) -> Counter[int]:
        """Occupancy of all executions of each pc, without replaying the trace."""
        found: Counter[int] = Counter()
        for warp in self._warps.values():
            for step in warp.steps:
                found[step.pc] += step.beats
        return found

    def _resident_limit(self, warps: int) -> int:
        """Workgroups of `warps` warps that fit in the target at once."""
        target = self.model.target
        limits = [target.max_warps // warps]
        if vgprs := self.kernel.get("vgpr_count"):
            limits.append(target.vgpr_pool_per_lane // vgprs // warps)
        if lds := self.kernel.get("lds_bytes"):
            limits.append(target.lds_bytes // lds)
        return max(1, min(limits))

    def estimate(self, schedule: bool = False) -> Estimate:
        """Replay the trace. `schedule` also keeps every issue, which takes memory."""
        groups: dict[tuple, list[_Warp]] = {}
        for key, warp in self._warps.items():
            copy = _Warp(key, deque(warp.steps))
            groups.setdefault(key[:3], []).append(copy)
        limit = self._resident_limit(max(map(len, groups.values()), default=1))
        pending, resident = deque(groups.values()), []
        result = Estimate(0, 0, Counter(), Counter(), Counter())
        now = bus_free = turn = 0
        rows = list(range(limit * max(map(len, groups.values()), default=1)))
        while pending or resident:
            while pending and len(resident) < limit:
                group = pending.popleft()
                for warp in group:
                    warp.ready["next"] = warp.next = (now, "launch", -1)
                    warp.free, warp.row = now, heappop(rows)
                resident.append(group)
            choices = [
                (*warp.next, warp.issued, n, warp, group)
                for group in resident
                for n, warp in enumerate(group)
                if warp.steps and not warp.waiting
            ]
            if not choices:  # only possible if the trace stops in the middle of a run
                break
            # The warp that is ready first; among those ready now, the one that has waited longest.
            time, why, late, *_, warp, group = min(
                choices, key=lambda c: (max(c[0], now), c[3], c[4])
            )
            if time > now:
                result.waits[why] += time - now
                result.waits_at[late] += time - now
                now = time
            step = warp.steps.popleft()
            warp.issued, turn = turn, turn + 1
            use = self.model.use(step.pc)
            start, now = now, now + step.beats
            result.busy += step.beats
            result.beats_at[step.pc] += step.beats
            done = now + step.latency
            bus = (0, 0)
            if step.bus:
                bus = (max(bus_free, done), max(bus_free, done) + step.bus)
                done = bus_free = bus[1]
            if schedule:
                result.schedule.append(
                    Issue(warp.key, warp.row, step.pc, warp.free, time, why, late, start, now, bus)
                )
            warp.free = now
            why = "memory" if use.unit == "const" and step.bus else use.unit
            for register in use.writes:
                # Results arrive in program order, so a fast one waits behind a slow older one.
                older = warp.ready.get(register, (0, why, step.pc))
                warp.ready[register] = max((done, why, step.pc), older, key=lambda r: r[0])
            if use.unit in ("branch", "exec"):
                warp.ready["next"] = (done, why, step.pc)
            if use.unit == "barrier":
                warp.waiting = True
                if all(w.waiting or not w.steps for w in group):
                    for w in group:
                        w.waiting = False
                        w.ready["next"] = (done, why, step.pc)
                        w.next = self._ready(w)
            warp.next = self._ready(warp)
            if not any(w.steps for w in group):
                resident.remove(group)
                for w in group:
                    heappush(rows, w.row)
        result.cycles = now
        return result

    def _ready(self, warp: _Warp) -> tuple[int, str, int]:
        if not warp.steps:
            return warp.next
        use = self.model.use(warp.steps[0].pc)
        found = [warp.ready[r] for r in ("next", *use.reads) if r in warp.ready]
        return max(found, key=lambda entry: entry[0])


def estimate_all(
    trace: Trace, profiles: Iterable[Costs]
) -> list[tuple[Costs, str | None, Estimate | None]]:
    """The launch of a trace under each profile: why it cannot run there, or its estimate."""
    header, program = trace.header, trace.program
    kernel, stage = header.get("kernel", {}), header.get("stage", 0)
    found = [(costs, costs.refusal(len(program.words), stage, kernel)) for costs in profiles]
    analyses = {c.name: CostAnalysis(program, c, kernel) for c, refusal in found if not refusal}
    for record in trace:
        for analysis in analyses.values():
            analysis.add(record)
    return [(c, why, None if why else analyses[c.name].estimate()) for c, why in found]
