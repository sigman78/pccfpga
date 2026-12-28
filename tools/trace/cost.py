"""Estimated cycles of a trace, from the assumed costs in spec/costs.yaml (SIM-014).

The trace says what each warp executed. This replays it on a simple core: one pipeline, in-order
warps, and always the ready warp that has waited longest. Instructions of a warp wait for the
registers, predicates and `EXEC` that they use. Compare estimates with each other, and do not take
one for a speed.
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import yaml

from sim.isa import Instr, SpecError, load
from sim.target import Target, parse_targets, read_spec
from tools.trace.memory import MemoryAnalysis
from tools.trace.reader import Program, Trace, WarpKey, warp_key
from tools.trace.replay import Estimate, Replay, Step

COSTS_PATH = Path(__file__).resolve().parents[2] / "spec" / "costs.yaml"
OCCUPANCY = {"scalar", "third_vgpr", "f16_threads"}
LATENCY = {"alu", "multiply", "f16", "sfu", "lds", "const", "l1_hit", "memory"}
LATENCY |= {"branch", "exec", "barrier"}
CORE = {"fetch", "entries", "slots", "atomic", "lds_sum", "whole_lines", "hold", "store_waits"}
CORE |= {"transfer", "row", "queue"}
# What an idle cycle can wait for: a result, or one of these
CAUSES = LATENCY | {"fetch", "slots", "write", "launch"}
MEMORY = ("LD", "ST", "ATOM_ADD", "LAUNCH")  # take a slot of the memory unit
PREDICATES = ("pdst", "psrc")
F16_ARITHMETIC = ("ADD", "SUB", "MIN", "MAX", "CMP", "FMA")
TWO_THREADS = ("ADD", "SUB", "FMA", "SFU")  # in each physical lane, if they are f16 (DEC-100)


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
    core: dict[str, float]  # limits and times of the core and its memory

    def change(self, name: str, value: float) -> "Costs":
        """A copy with one cost replaced."""
        if name in self.occupancy:
            return replace(self, occupancy={**self.occupancy, name: value})
        if name in self.latency:
            return replace(self, latency={**self.latency, name: value})
        if name in self.core:
            return replace(self, core={**self.core, name: value})
        known = ", ".join([*self.occupancy, *self.latency, *self.core])
        raise ValueError(f"unknown cost {name}; choose from {known}")

    def vector_beats(self, name: str, type_: str | None) -> int:
        """Beats of a vector instruction, without those that only read registers."""
        beats = self.target.warp_size // self.target.phys_lanes
        if type_ == "f16" and name in TWO_THREADS:
            beats = max(1, beats // self.occupancy["f16_threads"])
        return beats

    def refusal(self, words: int, kernel: dict) -> str | None:
        """Why this hardware cannot run a launch (TGT-002), or None if it can."""
        block = kernel.get("block_dim", [self.target.warp_size, 1])
        warps = block[0] * block[1] // self.target.warp_size
        needs = (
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
    for part, names in (("occupancy", OCCUPANCY), ("latency", LATENCY), ("core", CORE)):
        if set(spec[part]) != names:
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
        parts = spec["occupancy"], spec["latency"], classes, spec["core"]
        costs = Costs(name, base, target, mhz, *parts)
        for cost, value in changes.items():
            try:
                costs = costs.change(cost, value)
            except ValueError as e:
                raise bad(f"{name}: {e}") from None
        numbers = (mhz, *costs.occupancy.values(), *costs.latency.values())
        if any(not isinstance(n, int) or n < 0 for n in numbers) or not mhz:
            raise bad(f"{name}: costs must be whole numbers from 0 up")
        for cost, value in costs.core.items():
            if value < (cost in ("entries", "slots", "queue", "fetch", "atomic")):
                raise bad(f"{name}: {cost} is too small")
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
    extra: int  # of these beats, the ones that only read registers
    unit: str  # a name in `latency`
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    is_memory: bool
    is_last: bool  # it waits for everything before it in its warp
    result: str  # the latency of its result, also if `unit` says how long a branch takes
    result_beats: int  # that it takes to write what was loaded. 0: it has no destination
    result_kind: str  # the registers that it writes: v for vGPR, s for sGPR, or none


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
        sources: dict[str, str] = {}  # registers in rs1, rs2 and rs3
        for name, kind in isa.by_name[i.name].used_operands(i.space, i.type).items():
            value = getattr(i, name, 0)
            if kind in PREDICATES:
                register = f"p{value & 7}"
            elif "src" in kind or "dst" in kind:
                register = isa.reg_name(value)
            else:
                continue
            (writes if "dst" in kind else reads).append(register)
            if name in ("rs1", "rs2", "rs3") and register[1:].isdigit():
                sources[name] = register
        if i.pred:
            reads.append(f"p{i.pred & 7}")
        scalar = isa.is_scalar(i)
        if not scalar or i.name in ("VOTE", "SAVEXEC") or "sr_exec" in reads:
            reads.append("exec")
        if i.name in ("SAVEXEC", "SETEXEC"):
            writes.append("exec")
        unit = self._unit(i)
        beats = occupancy["scalar"] if scalar else self.costs.vector_beats(i.name, i.type)
        # rs1 and rs2 have a port each, for vGPRs and for sGPRs. rs3 needs a free one of its kind.
        extra, third = 0, sources.pop("rs3", "")
        if len([r for r in sources.values() if r[0] == third[:1] and r != third]) == 2:
            extra = min(1, occupancy["third_vgpr"]) if scalar else occupancy["third_vgpr"]
        is_memory = i.name in MEMORY
        kind = "".join(r[0] for r in writes if r[0] in "vs" and r[1:].isdigit())
        wide = is_memory and not scalar and kind == "v"
        return Use(
            beats + extra,
            extra,
            unit,
            tuple(reads),
            tuple(writes),
            is_memory,
            i.name in ("BAR", "EXIT"),
            "alu" if unit in ("branch", "exec", "barrier") else unit,
            beats if wide else int(kind != ""),
            kind,
        )

    def _unit(self, i: Instr) -> str:
        isa, unit = self.program.isa, self.costs.classes[i.name]
        if i.space in ("lds", "const"):
            return i.space
        if unit == "exec" and isa.branch_offset(i) is not None:
            return "branch"
        if i.name in ("CALL", "EXIT") or i.name == "BRA" and not isa.is_conditional(i):
            return "alu"  # the next pc is known at once
        return "f16" if i.type == "f16" and i.name in F16_ARITHMETIC else unit


class CostAnalysis:
    """Collects a trace. `estimate()` then replays it."""

    def __init__(self, program: Program, costs: Costs, kernel: dict | None = None):
        """`kernel` is the descriptor in the trace header. It limits the resident workgroups."""
        self.model = CostModel(program, costs)
        self.memory = MemoryAnalysis(program, costs.target)
        self.kernel = kernel or {}
        self._warps: dict[WarpKey, list[Step]] = {}

    def add(self, record: dict) -> None:
        self.model.program.executed(record)  # it must be legal
        self.memory.add(record)
        step = Step(record["pc"])
        if ops := record["mem_ops"]:
            op = ops[0]
            addresses = tuple(op["addr"] for op in ops)
            lanes = tuple(op["lane"] or 0 for op in ops)  # a scalar access has none
            step = Step(record["pc"], op["space"], op["op"], op["size"], addresses, lanes)
        self._warps.setdefault(warp_key(record), []).append(step)

    def beats(self) -> Counter[int]:
        """Occupancy of all executions of each pc, without replaying the trace."""
        found: Counter[int] = Counter()
        for steps in self._warps.values():
            for step in steps:
                found[step.pc] += self.model.use(step.pc).beats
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

    def estimate(self, schedule: bool = False, costs: Costs | None = None) -> Estimate:
        """Replay the trace. `schedule` also keeps every issue, which takes memory. `costs` replaces
        those of the analysis."""
        model = CostModel(self.model.program, costs) if costs else self.model
        groups: dict[tuple, list[tuple[WarpKey, list[Step]]]] = {}
        for key, steps in self._warps.items():
            groups.setdefault(key[:3], []).append((key, steps))
        warps = max(map(len, groups.values()), default=1)
        target = self.model.target
        slots = target.max_warps
        if vgprs := self.kernel.get("vgpr_count"):
            slots = min(slots, target.vgpr_pool_per_lane // vgprs)
        slots = max(slots, warps)
        replay = Replay(
            model.costs,
            model.use,
            list(groups.values()),
            slots,
            self._resident_limit(warps),
            schedule,
        )
        # The core numbers the threads of a workgroup first.
        return replay.run(max(8, warps * target.warp_size) + 3)


def estimate_all(
    trace: Trace, profiles: Iterable[Costs]
) -> list[tuple[Costs, str | None, Estimate | None]]:
    """The launch of a trace under each profile: why it cannot run there, or its estimate."""
    header, program = trace.header, trace.program
    kernel = header.get("kernel", {})
    found = [(costs, costs.refusal(len(program.words), kernel)) for costs in profiles]
    analyses = {c.name: CostAnalysis(program, c, kernel) for c, refusal in found if not refusal}
    for record in trace:
        for analysis in analyses.values():
            analysis.add(record)
    return [(c, why, None if why else analyses[c.name].estimate()) for c, why in found]
