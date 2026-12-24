"""What each warp did at every cycle: on the RTL, and in the estimate of the cost model (DEC-085).

`measured` reads the `cycles` in a trace of the RTL (SIM-013), and `estimated` a schedule of the
cost model (SIM-014). Both give spans, so that a page can draw them in the same way.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

from tools.trace.cost import CostAnalysis, CostModel, load_costs
from tools.trace.reader import Program, Trace, TraceError, WarpKey, warp_key
from tools.trace.replay import ENTER, UNTIL_BEAT, Estimate

ENTRIES = 4  # instructions of a warp in the scoreboard
SLOTS = 8  # memory instructions that are not finished
MEMORY = ("LD", "ST", "ATOM_ADD")
JUMPS = ("BRA", "CALL", "RET", "SAVEXEC", "SETEXEC")
FORWARD = 3  # cycles from `done` until `ready` of an instruction that waited for it, at most
DECIDED = 9  # from the last beat of a branch until the next instruction can enter the scoreboard

# What a resident warp does at any time, and the causes in the cost model that count as each.
STATES = {
    "issuing": (),
    "memory": ("memory", "lds", "const", "slots", "write"),
    "math": ("alu", "multiply", "f16", "sfu"),
    "barrier": ("barrier",),
    "control": ("branch", "exec", "fetch", "launch"),
    "queued": (),
}
STATE_OF = {cause: state for state, causes in STATES.items() for cause in causes}


@dataclass
class Step:
    """An instruction that ran, and what it had to wait for."""

    pc: int
    at: dict[str, int]
    before: "Step | None"  # in the same warp
    replaced: "Step | None"  # the one whose entry in the scoreboard it takes
    source: "Step | None"  # the last one that gave it something


def link_warps(
    records: Iterable[dict], program: Program, model: CostModel, entries: int = ENTRIES
) -> dict[WarpKey, list[Step]]:
    """Connects the instructions of each warp, in the order of the program."""
    warps: dict[WarpKey, list[dict]] = defaultdict(list)
    for step in records:
        if "cycles" not in step:
            raise TraceError("this trace has no times; record one with `just rtl-trace`")
        warps[warp_key(step)].append(step)
    linked = {}
    for key, found in warps.items():
        own: list[Step] = []
        writers: dict[str, Step] = {}
        for step in sorted(found, key=lambda r: r["issue_seq_id"]):
            use, name = model.use(step["pc"]), program.instr(step["pc"]).name
            if name in ("BAR", "EXIT"):  # they wait for everything before them
                sources = own[-entries:]
            else:
                sources = [writers[r] for r in (*use.reads, *use.writes) if r in writers]
            source = max(sources, key=lambda s: s.at["done"], default=None)
            replaced = own[-entries] if len(own) >= entries else None
            own.append(Step(step["pc"], step["cycles"], own[-1] if own else None, replaced, source))
            writers |= dict.fromkeys(use.writes, own[-1])
        linked[key] = own
    return linked


def is_plain_jump(program: Program, pc: int) -> bool:
    """Decode follows it, so the warp does not wait."""
    instr = program.instr(pc)
    return instr.name == "CALL" or (instr.name == "BRA" and not program.is_conditional(pc))


def is_kept_out(step: Step) -> bool:
    """Whether the full scoreboard came last of all that kept it from entering.

    After a branch there may still be no room, and then the branch is not to blame.
    """
    if step.replaced is None or step.before is None:
        return False
    room = step.replaced.at["done"] + ENTER
    return room > step.before.at["last"] + DECIDED


@dataclass
class Wait:
    state: str  # one of STATES
    why: str  # one of the names in CAUSE of tools/trace/report.html
    late: int  # the pc that made the warp wait, or -1
    cycles: int


@dataclass
class Span:
    """One instruction, and the time of its warp since the last beat of the one before."""

    pc: int
    waits: list[Wait]
    beats: int

    @property
    def cycles(self) -> int:
        return sum(wait.cycles for wait in self.waits) + self.beats


@dataclass
class Life:
    """A warp from its first instruction in the scoreboard to its last beat."""

    key: WarpKey
    row: int  # a place for a resident warp. The RTL may have used another slot
    start: int
    spans: list[Span] = field(default_factory=list)

    @property
    def end(self) -> int:
        return self.start + sum(span.cycles for span in self.spans)


@dataclass
class Clock:
    cycles: int
    lives: list[Life]
    # pc, last beat and last write of each memory instruction, if that is known
    accesses: list[tuple[int, int, int]] = field(default_factory=list)

    def states(self) -> Counter[str]:
        """Cycles of all warps in each state."""
        found: Counter[str] = Counter()
        for life in self.lives:
            for span in life.spans:
                found["issuing"] += span.beats
                for wait in span.waits:
                    found[wait.state] += wait.cycles
        return found


def rows_of(lives: list[tuple[int, int]]) -> list[int]:
    """A row for each (start, end), so that nothing in a row overlaps."""
    free: list[int] = []  # when each row is empty again
    rows = [0] * len(lives)
    for n, (start, end) in sorted(enumerate(lives), key=lambda item: item[1]):
        row = next((r for r, time in enumerate(free) if time <= start), len(free))
        free[row:row] = [0] * (row == len(free))
        free[row], rows[n] = end, row
    return rows


def measured(trace: Trace) -> Clock:
    """The times of the RTL. Causes follow from the program and from what was late.

    The trace does not say when a result waited for a gap to be written and stopped the core for
    that (`hold`). Those cycles count as `queued`.
    """
    setup = trace.header.get("rtl", {})
    limits = setup.get("relaxed", {})
    entries, slots = limits.get("entries", ENTRIES), limits.get("slots", SLOTS)
    program = trace.program
    model = CostModel(program, load_costs()[setup.get("cost_profile", program.target.name)])
    warps = link_warps(trace, program, model, entries)
    names = {s.pc: program.instr(s.pc).name for steps in warps.values() for s in steps}

    # Memory instructions keep their order. Each needs the slot of the one `slots` before it.
    order = sorted(
        (s for steps in warps.values() for s in steps if names[s.pc] in MEMORY),
        key=lambda s: s.at["issue"],
    )
    blocker = {id(s): old for s, old in zip(order[slots:], order, strict=False)}

    def result(step: Step) -> tuple[str, str]:
        return ("memory", "memory") if names[step.pc] in MEMORY else ("math", "alu")

    def jumps(step: Step) -> bool:
        return names[step.pc] in JUMPS and not is_plain_jump(program, step.pc)

    def span(step: Step, time: int | None) -> Span:
        at, before, waits = step.at, step.before, []
        time = at["enter"] if time is None else time

        def until(end: int, state: str, why: str, late: int = -1) -> None:
            nonlocal time
            if end <= time:
                return
            if waits and (waits[-1].why, waits[-1].late) == (why, late):
                waits[-1].cycles += end - time
            else:
                waits.append(Wait(state, why, late, end - time))
            time = end

        if before and names[before.pc] == "BAR":
            until(at["enter"], "barrier", "barrier", before.pc)
        elif before and jumps(before) and not is_kept_out(step):
            until(at["enter"], "control", "branch", before.pc)
        elif step.replaced:
            state, _ = result(step.replaced)
            limit = step.replaced.at["done"] + ENTER + 2  # another warp may be fetched first
            until(min(at["enter"], limit), state, "entry", step.replaced.pc)
        until(at["enter"], "control", "fetch")
        if step.source:
            limit = min(at["ready"], step.source.at["done"] + FORWARD + 1)
            until(limit, *result(step.source), step.source.pc)
        until(at["ready"], "control", "fetch")
        if waits:  # the way from there to the first beat belongs to the wait, as in the cost model
            last = waits[-1]
            until(min(at["first"], at["ready"] + UNTIL_BEAT), last.state, last.why, last.late)
        if old := blocker.get(id(step)):
            until(min(at["issue"], old.at["write"]), "memory", "slots", old.pc)
        until(at["first"], "queued", "queued")
        return Span(step.pc, waits, at["last"] + 1 - time)

    keys = sorted(warps, key=lambda key: warps[key][0].at["enter"])
    rows = rows_of([(warps[key][0].at["enter"], warps[key][-1].at["write"]) for key in keys])
    lives = []
    for key, row in zip(keys, rows, strict=True):
        life, time = Life(key, row, warps[key][0].at["enter"]), None
        for step in warps[key]:
            life.spans.append(span(step, time))
            time = step.at["last"] + 1
        lives.append(life)
    last = max(s.at["write"] for steps in warps.values() for s in steps)
    accesses = [(s.pc, s.at["last"], s.at["write"]) for s in order]
    return Clock((trace.counters or {}).get("cycles", last), lives, accesses)


def estimated(estimate: Estimate) -> Clock:
    """The same from a schedule of the cost model."""
    lives: dict[WarpKey, Life] = {}
    for issue in estimate.schedule:
        life = lives.setdefault(issue.key, Life(issue.key, issue.row, issue.since))
        # A warp is blocked until its operands are there, and then queued until its turn comes.
        ready = max(issue.since, min(issue.ready, issue.start))
        waits = [
            Wait(STATE_OF[issue.why], issue.why, issue.late, ready - issue.since),
            Wait("queued", "queued", -1, issue.start - ready),
        ]
        waits = [wait for wait in waits if wait.cycles]
        life.spans.append(Span(issue.pc, waits, issue.end - issue.start))
    return Clock(estimate.cycles, list(lives.values()))


def estimate_of(trace: Trace) -> tuple[str, int, Clock]:
    """The profile that describes the RTL of a trace, its MHz, and what the cost model says."""
    name = trace.header.get("rtl", {}).get("cost_profile", trace.program.target.name)
    costs = load_costs()[name]
    analysis = CostAnalysis(trace.program, costs, trace.header.get("kernel"))
    for record in trace:
        analysis.add(record)
    return name, costs.mhz, estimated(analysis.estimate(schedule=True))
