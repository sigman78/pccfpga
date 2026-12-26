"""The core that `just trace cost` replays a trace on (SIM-014).

It follows the stages of rtl/gpu_core.sv and rtl/lsu.sv, but goes from event to event and computes
no values. What it needs to know of the hardware is in spec/costs.yaml. The numbers in this file are
the places of the stages in the RTL: they say how long before a first beat something has to happen.

All times are cycles since the launch. `choice` is when a warp is chosen, 2 cycles before its first
beat at the earliest.
"""

from collections import Counter, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from heapq import heappop, heappush
from math import ceil
from typing import TYPE_CHECKING, NamedTuple

from tools.trace.memory import caches
from tools.trace.reader import WarpKey

if TYPE_CHECKING:
    from tools.trace.cost import Costs, Use

NEVER = 1 << 60
ENTER = 6  # from the choice to fetch until the instruction can be chosen
UNTIL_BEAT = 2  # from the choice of a warp to its first beat, at least
COMMIT = 9  # from a beat to the cycle in which it writes. A memory result needs a free one
ARRIVE = 8  # from the end of the beats until the first lane is in the memory unit
STAGES = 3  # of the memory unit before it acts on a lane. They stand still if `act` does
SERVE = 2  # from there until its data is read or written
RESULT = 4  # from there until the result can be written
WRITTEN = 5  # from the last write of a memory result to the first beat that can use it
ROW_BYTES = 1024  # of the SDRAM


@dataclass(slots=True)
class Step:
    """One instruction that a warp has executed."""

    pc: int
    space: str = ""  # of an access
    op: str = ""
    size: int = 0
    addresses: tuple[int, ...] = ()  # of the active lanes, in their order
    lanes: tuple[int, ...] = ()  # their numbers


class Issue(NamedTuple):
    """One instruction in the replay. All times are estimated cycles."""

    key: WarpKey
    row: int  # place of the warp among the resident ones
    pc: int
    since: int  # when the warp had finished issuing the instruction before, or was launched
    ready: int  # when nothing but other warps could delay this instruction
    why: str  # what came last, as a name in CAUSES
    late: int  # the pc that made it, or -1
    start: int
    end: int  # of the beats; the result takes longer
    bus: tuple[int, int]  # when the memory bus moved its data


@dataclass
class Estimate:
    cycles: int
    busy: int
    waits: Counter[str]  # idle cycles of the pipeline by cause
    beats_at: Counter[int]
    waits_at: Counter[int]  # idle cycles by the pc whose result was late
    lines: int = 0  # that were loaded
    writes: int = 0  # requests to store
    schedule: list[Issue] = field(default_factory=list)  # in time order, if it was asked for


class Bus:
    """The memory behind the core. It serves all requests in their order, one after the other."""

    def __init__(self, costs: "Costs"):
        core, target = costs.core, costs.target
        self.word_bytes = target.mem_bus_width // 8
        self.word, self.row = core["transfer"], core["row"]
        # `memory` is the latency of a scalar load that misses. Its line has been copied then.
        copied = costs.latency["memory"] - costs.latency["l1_hit"] + SERVE - 1
        words = target.coalesce_line_bytes // self.word_bytes
        self.answer = max(0, copied - words * self.word)
        self.free = 0.0
        self.last_row, self.loaded = -1, False
        self.starts: deque[float] = deque(maxlen=int(core["queue"]))

    def request(self, time: int, address: int, store: bool, share: float = 1) -> tuple[int, float]:
        """Move a word, or a share of it. Returns when the queue had room, and when it is over."""
        if len(self.starts) == self.starts.maxlen:
            time = max(time, ceil(self.starts[0]))
        start = max(time, self.free)
        row = address // ROW_BYTES
        if row != self.last_row or store and self.loaded:
            start += self.row
        self.last_row, self.loaded = row, not store
        self.starts.append(start)
        self.free = start + self.word * share
        return time, self.free


class MemoryUnit:
    """Serves the lanes of all accesses, strictly in their order.

    In LDS, lanes of a beat pass together if each finds its bank free, or a load of the same word.
    """

    QUEUE = 16  # lanes between the look at the tags and the data
    LINES = 4  # on their way

    def __init__(self, costs: "Costs"):
        target, core = costs.target, costs.core
        self.bus = Bus(costs)
        self.line_bytes = target.coalesce_line_bytes
        self.beat, self.banks = target.phys_lanes, target.lds_banks
        self.caches = dict(zip(("glob", "const"), caches(target), strict=True))
        self.atomic, self.whole_lines = int(core["atomic"]), core["whole_lines"]
        self.lds_sum = int(core["lds_sum"])
        self.summed = -1  # when the last ATOM_ADD in LDS has written its sum
        # When `act` stands still. A launch first empties the caches, one line per cycle.
        self.stalls: deque[tuple[int, int]] = deque([(0, 2 * self.caches["const"].sets + 1)])
        self.act_free = 0  # when the lane before has left `act`
        self.data_free = 0  # when the copy or the lane before is done
        self.queued: deque[int] = deque([0] * self.QUEUE, maxlen=self.QUEUE)
        self.filled: deque[int] = deque([0] * self.LINES, maxlen=self.LINES)
        self.lines = self.writes = 0

    def groups(self, step: Step) -> Iterable[tuple[int, ...]]:
        """The addresses that are served together."""
        if not step.addresses:
            return [()]  # it passes all stages without an access
        if step.op != "ATOM_ADD" and step.space == "lds":
            return self.by_bank(step)
        if step.op == "ATOM_ADD" or not self.whole_lines:
            return [(address,) for address in step.addresses]
        found: dict[int, tuple[int, ...]] = {}
        for address in step.addresses:
            line = address // self.line_bytes
            found[line] = (*found.get(line, ()), address)
        return found.values()

    def by_bank(self, step: Step) -> list[tuple[int, ...]]:
        """Each lane goes with the first group that has room for it, like in rtl/lsu.sv."""
        found: list[tuple[int, ...]] = []
        groups: list[dict[int, int]] = []  # of the current beat: the word that each bank serves
        beat = -1
        for lane, address in zip(step.lanes, step.addresses, strict=True):
            if lane // self.beat != beat:
                beat, groups = lane // self.beat, []
            word = address // 4
            bank = word % self.banks
            for n, group in enumerate(groups, len(found) - len(groups)):
                if bank not in group or step.op == "LD" and group[bank] == word:
                    group[bank] = word
                    found[n] += (address,)
                    break
            else:
                groups.append({bank: word})
                found.append((address,))
        return found

    def reach_act(self, time: int) -> int:
        """When an access that arrives at `time` has passed the stages before `act`."""
        while self.stalls and self.stalls[0][1] <= time:
            self.stalls.popleft()
        passed = time + STAGES
        for start, stop in self.stalls:
            if start < passed:
                passed += stop - max(start, time)
        return passed

    def load_line(self, act: int, line: int) -> tuple[int, int]:
        """Request a line. Returns when the last request leaves, and when the line is copied."""
        act = leave = max(act, self.filled[0])
        copied = max(act + SERVE, self.data_free)
        word = self.bus.word_bytes
        for n in range(self.line_bytes // word):
            leave, moved = self.bus.request(act + n, line * self.line_bytes + n * word, False)
            copied = max(copied + word // 4, int(moved + self.bus.answer) + 1)
        self.filled.append(copied)
        self.lines += 1
        return leave, copied

    def access(self, step: Step, end: int) -> int:
        """An access whose beats end at `end`. Returns when its result can be written."""
        act, served = self.reach_act(end + ARRIVE), 0
        in_memory = step.space != "lds"
        for group in self.groups(step):
            entered = max(act, self.act_free)
            act = leave = max(entered, self.queued[0])
            data = max(act + SERVE, self.data_free)
            adds = bool(group) and step.op == "ATOM_ADD"
            if group and (adds if in_memory else not adds):
                data = max(data, self.summed + 1)
            if not group or not in_memory:
                pass
            elif step.op == "ST":
                share = 0.5 if step.size <= 2 else 1  # the SDRAM has 16 bits
                for address in dict.fromkeys(a // 4 * 4 for a in group):
                    leave, _ = self.bus.request(leave, address, True, share)
                    self.writes += 1
                data = max(data, leave + SERVE)
            elif not self.caches[step.space].load(line := group[0] // self.line_bytes):
                leave, data = self.load_line(act, line)
            self.queued.append(data)
            self.data_free, self.act_free = data + 1, leave + 1
            served = data
            if adds and not in_memory:
                self.summed = data + self.lds_sum
            elif adds:
                # The next lane waits until the sum is stored.
                stored = data + self.atomic - SERVE - 1
                stored, _ = self.bus.request(stored, group[0], True)
                self.writes += 1
                self.act_free, self.data_free = stored + 1, max(stored, served) + 1
            if self.act_free > entered + 1:
                self.stalls.append((entered, self.act_free - 1))
        return served + RESULT


@dataclass
class _Group:
    size: int
    running: int
    arrived: list["_Warp"] = field(default_factory=list)  # at a barrier


class _Warp:
    """A resident warp. Its lists have one item for each instruction that it has fetched."""

    __slots__ = ("after", "chosen", "done", "end", "entered", "fetch", "group", "key", "paused")
    __slots__ += ("reasons", "row", "steps")

    def __init__(self, key: WarpKey, steps: list[Step], row: int, start: int, group: _Group):
        self.key, self.steps, self.row, self.group = key, steps, row, group
        self.end = start  # of its latest beats
        self.fetch = (start + 2, "launch", -1)  # the next one: when, and what it waits for
        self.paused = False  # behind a branch or a barrier
        self.entered: list[int] = []  # when it could be chosen, if it needed no results
        self.reasons: list[tuple[str, int]] = []  # what `entered` waited for
        self.done: list[int] = []  # when a first beat may use its result. NEVER: not known yet
        self.chosen = 0  # how many instructions
        self.after = 0  # the next choice, at least


class _Access(NamedTuple):
    """A memory instruction that is not finished."""

    result: int  # when it can be written
    writes: int  # cycles that this takes, or 0
    waits_for: tuple[deque[tuple[int, int]], ...]  # what the pipeline writes in the same registers
    warp: _Warp
    number: int

    @property
    def pc(self) -> int:
        return self.warp.steps[self.number].pc


class _Choice(NamedTuple):
    warp: _Warp
    number: int  # of the instruction
    time: int
    ready: int  # when nothing but other warps could delay its first beat
    why: str
    late: int


class Replay:
    """`slots` is how many warps fit at once, and `resident` how many workgroups."""

    def __init__(
        self,
        costs: "Costs",
        use: Callable[[int], "Use"],
        groups: list[list[tuple[WarpKey, list[Step]]]],
        slots: int,
        resident: int,
        schedule: bool = False,
    ):
        self.use, self.schedule, self.latency = use, schedule, costs.latency
        core = costs.core
        self.entries, self.slots = int(core["entries"]), int(core["slots"])
        self.interval, self.patience = int(core["fetch"]), int(core["hold"])
        self.store_waits = int(core["store_waits"])
        self.memory = MemoryUnit(costs)
        self.pending = deque(groups)
        self.groups, self.resident = 0, resident
        self.free_rows = list(range(slots))
        self.warps: list[_Warp | None] = [None] * slots
        # For each row: when it can fetch, when it can be chosen, and what that waits for
        self.fetch_at, self.choose_at = [NEVER] * slots, [NEVER] * slots
        self.why = [("launch", -1)] * slots
        self.fetch_why = [("launch", -1)] * slots
        self.stops: list[tuple[int, int]] = []  # when a warp has ended, and its row
        self.accesses: deque[_Access] = deque()
        self.used = 0  # slots of the memory unit
        # When something is in the last stage of the pipeline, by the register that it writes
        self.writing: dict[str, deque[tuple[int, int]]] = {kind: deque() for kind in ("v", "s", "")}
        self.conflicts: dict[tuple[int, int], bool] = {}
        self.beats_end = 0  # of the instruction that has the pipeline
        self.result = Estimate(0, 0, Counter(), Counter(), Counter())

    # Warps ----------------------------------------------------------------------------------------

    def launch(self, time: int) -> int:
        """Start the workgroups that fit, one warp per cycle. Returns when the next can come."""
        while self.has_room():
            wanted = self.pending.popleft()
            group = _Group(len(wanted), len(wanted))
            self.groups += 1
            for key, steps in wanted:
                row = heappop(self.free_rows)
                self.warps[row] = warp = _Warp(key, steps, row, time, group)
                self.plan(warp)
                time += 1
            time += 1
        return time

    def has_room(self) -> bool:
        """Whether there is another workgroup, and it fits."""
        if not self.pending or self.groups >= self.resident:
            return False
        return len(self.pending[0]) <= len(self.free_rows)

    def plan(self, warp: _Warp) -> None:
        """Find out when the warp can fetch and be chosen, if that is known by now."""
        row, steps = warp.row, warp.steps
        number = len(warp.entered)
        if self.fetch_at[row] == NEVER and number < len(steps) and not warp.paused:
            time, why, late = warp.fetch
            room = warp.done[number - self.entries] if number >= self.entries else 0
            if room - UNTIL_BEAT > time:
                late = steps[number - self.entries].pc
                time, why = room - UNTIL_BEAT, self.use(late).unit
            if room != NEVER:
                self.fetch_at[row], self.fetch_why[row] = time, (why, late)
        number = warp.chosen
        if self.choose_at[row] == NEVER and number < len(warp.entered):
            time, (why, late) = warp.entered[number], warp.reasons[number]
            for n in range(max(0, number - self.entries + 1), number):
                done = warp.done[n] - UNTIL_BEAT
                if done > time and self.conflict(steps[n].pc, steps[number].pc):
                    if warp.done[n] == NEVER:
                        return
                    late = steps[n].pc
                    time, why = done, self.use(late).unit
            self.choose_at[row], self.why[row] = max(time, warp.after), (why, late)

    def conflict(self, before: int, pc: int) -> bool:
        """Whether an instruction has to wait for an earlier one of its warp."""
        if (before, pc) not in self.conflicts:
            use, written = self.use(pc), self.use(before).writes
            # Only the pipeline writes predicates, and it does so in order. So two writes of one
            # need no check. Constants and special registers such as `sr_zero` never change. Their
            # names have no digits behind the first letter.
            needs = {*use.reads, *(r for r in use.writes if r[0] != "p")}
            needs = {r for r in needs if r[1:].isdigit() and r != "p0"}
            found = use.is_last or not needs.isdisjoint(written)
            self.conflicts[before, pc] = found
        return self.conflicts[before, pc]

    def resume(self, warp: _Warp, end: int, pc: int) -> None:
        """A branch or a barrier is over. Its last beat was before `end`."""
        unit = self.use(pc).unit
        warp.paused = False
        warp.fetch = (end + self.latency[unit] - ENTER - UNTIL_BEAT, unit, pc)
        self.plan(warp)

    # Stages ---------------------------------------------------------------------------------------

    def do_fetch(self, now: int, last: int) -> int:
        """The next warp in turn fetches. Returns its row."""
        rows = len(self.warps)
        able = (row for row, time in enumerate(self.fetch_at) if time <= now)
        row = min(able, key=lambda row: (row - last - 1) % rows)
        warp = self.warps[row]
        assert warp
        pc = warp.steps[len(warp.entered)].pc
        warp.entered.append(now + ENTER)
        warp.reasons.append(self.fetch_why[row])
        warp.done.append(NEVER)
        warp.fetch = (now + self.interval, "fetch", pc)
        warp.paused = self.use(pc).unit in ("branch", "exec", "barrier")
        self.fetch_at[row] = NEVER
        self.plan(warp)
        return row

    def choose(self, now: int, last: int, room: bool) -> _Choice | None:
        """The next warp in turn whose instruction can run."""
        rows, found, best = len(self.warps), None, len(self.warps)
        for row, time in enumerate(self.choose_at):
            if time <= now:
                warp = self.warps[row]
                assert warp
                if not room and self.use(warp.steps[warp.chosen].pc).is_memory:
                    self.why[row] = ("slots", self.accesses[0].pc if self.accesses else -1)
                elif (row - last - 1) % rows < best:
                    found, best = warp, (row - last - 1) % rows
        if not found:
            return None
        why, late = self.why[found.row]
        ready = now if why == "slots" else self.choose_at[found.row]
        choice = _Choice(found, found.chosen, now, ready + UNTIL_BEAT, why, late)
        self.used += self.use(found.steps[found.chosen].pc).is_memory
        found.chosen += 1
        found.after = now + UNTIL_BEAT
        self.choose_at[found.row] = NEVER
        self.plan(found)
        return choice

    def execute(self, choice: _Choice, start: int, why: str, late: int) -> None:
        """The beats of an instruction."""
        warp, result, step = choice.warp, self.result, choice.warp.steps[choice.number]
        use, end = self.use(step.pc), start + self.use(step.pc).beats
        idle = start - self.beats_end
        if idle:
            result.waits[why] += idle
            result.waits_at[late] += idle
        result.busy += use.beats
        result.beats_at[step.pc] += use.beats
        bus = (0, 0)
        if use.is_memory:
            free = self.memory.bus.free
            written = self.memory.access(step, end)
            if self.memory.bus.free != free:
                bus = (int(max(free, end)), int(self.memory.bus.free))
            kind, writes = use.result_kind, use.result_beats or self.store_waits
            waits_for = (self.writing[kind],) if kind else ()
            if self.store_waits:
                waits_for = tuple(self.writing.values())
            self.accesses.append(_Access(written, writes, waits_for, warp, choice.number))
        else:
            warp.done[choice.number] = end + self.latency[use.result]
            self.writing[use.result_kind].append((start + use.extra + COMMIT, end + COMMIT))
        if self.schedule:
            ready = start if why == "write" else max(warp.end, min(start, choice.ready))
            result.schedule.append(
                Issue(warp.key, warp.row, step.pc, warp.end, ready, why, late, start, end, bus)
            )
        self.beats_end = warp.end = end
        if use.unit == "barrier":
            group = warp.group
            group.arrived.append(warp)
            if len(group.arrived) == group.size:
                for other in group.arrived:
                    self.resume(other, end, step.pc)
                group.arrived = []
        elif warp.paused and choice.number == len(warp.entered) - 1:
            self.resume(warp, end, step.pc)
        if choice.number + 1 == len(warp.steps):
            heappush(self.stops, (end + COMMIT + 1, warp.row))
        self.plan(warp)

    def run(self, begin: int) -> Estimate:
        """`begin` is when the first warp starts."""
        fetch_at, choose_at = self.fetch_at, self.choose_at
        now, launch_at = 0, self.launch(begin)
        last_fetch = last_choice = len(self.warps) - 1
        chosen: _Choice | None = None
        waiting = -1  # since when the oldest memory result waits for a gap
        written = 0  # parts of it
        slot_free = 0  # when a memory instruction can be chosen again
        held = False  # nothing starts, so that there will be a gap
        while True:
            # Warps end, and others take their place.
            while self.stops and self.stops[0][0] <= now:
                time, row = heappop(self.stops)
                warp = self.warps[row]
                assert warp
                warp.group.running -= 1
                self.groups -= not warp.group.running
                self.warps[row] = None
                heappush(self.free_rows, row)
                launch_at = max(launch_at, time + 1)
            if self.has_room():
                launch_at = self.launch(launch_at)

            # The oldest memory result is written, if the pipeline does not write the same kind of
            # register (DEC-125). If it does so for some time, nothing gets the pipeline until the
            # cycle after the write.
            held_now = waiting >= 0 and now - waiting >= self.patience
            if self.accesses and self.accesses[0].result <= now:
                access = self.accesses[0]
                waiting = now if waiting < 0 else waiting
                for writing in access.waits_for:
                    while writing and writing[0][1] <= now:
                        writing.popleft()
                if not any(writing and writing[0][0] <= now for writing in access.waits_for):
                    waiting = -1
                    written += 1
                    if written >= access.writes:
                        written = 0
                        self.accesses.popleft()
                        access.warp.done[access.number] = now + WRITTEN
                        self.plan(access.warp)
                        slot_free = now + 2 if self.used == self.slots else slot_free
                        self.used -= 1

            # An instruction gets the pipeline, and the next one is chosen.
            if chosen and chosen.time < now and now >= self.beats_end - 1:
                if held_now:
                    held = True
                else:
                    why = ("write", -1) if held else (chosen.why, chosen.late)
                    self.execute(chosen, now + 1, *why)
                    chosen, held = None, False
            stuck = False
            if not chosen and min(choose_at) <= now:
                chosen = self.choose(now, last_choice, self.used < self.slots and slot_free <= now)
                stuck = not chosen
                last_choice = chosen.warp.row if chosen else last_choice
            if min(fetch_at) <= now:
                last_fetch = self.do_fetch(now, last_fetch)

            # On to the next cycle in which something can happen
            time = min(fetch_at)
            if chosen:
                time = min(time, now + 1 if held else max(now + 1, self.beats_end - 1))
            elif stuck:
                time = min([time, *(t for t in choose_at if t > now)])
                time = slot_free if now < slot_free < time else time
            else:
                time = min(time, min(choose_at))
            if self.accesses:
                time = min(time, self.accesses[0].result)
            if self.stops:
                time = min(time, self.stops[0][0])
            if time == NEVER:
                break
            now = max(now + 1, time)
        result, starts = self.result, self.memory.bus.starts
        result.lines, result.writes = self.memory.lines, self.memory.writes
        # The launch ends when the last warp has, and all stores have left.
        result.cycles = max(now + 1, ceil(starts[0]) if len(starts) == starts.maxlen else 0)
        result.waits["launch"] += result.cycles - self.beats_end
        return result
