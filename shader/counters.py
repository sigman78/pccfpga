"""The performance counters of the shader unit: what a launch did in each of its cycles.

The hardware is in rtl/event_unit.sv and rtl/shader/perf_counters.sv. It is the same in simulation
and on the board. The counters start with a launch and keep their values until the next one, so they
belong to `Control.LAUNCH` and `Control.IMAGE`, and not to a shader that runs all the time.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from shader.unit import REGISTERS

# Every cycle is of one of these kinds, in the order of `cycle_e` in rtl/core_pkg.sv.
BEATS = ("integer", "multiply", "f16", "sfu", "control", "memory", "operand")
IDLE = ("write", "wait_math", "wait_integer", "slots", "wait_branch", "wait_fetch")
IDLE += ("wait_memory", "wait_barrier", "issue", "empty")
KINDS = BEATS + IDLE
IN_MEMORY = ("write", "slots", "wait_memory")
# What the oldest access did in the idle cycles of IN_MEMORY, in the order of `access_state_e`
STATES = ("stages", "load", "store", "atomic", "copy", "line", "queue", "gap")
EVENTS = ("instructions", "scalar", "loads", "stores", "atomics", "lanes", "lines", "writes")
EVENTS += ("bus_busy", "refetched")
COUNT = len(KINDS) + len(STATES) + len(EVENTS)
FIRST = 25  # register
ADDRESS = REGISTERS + 4 * FIRST
REFETCHED = 1 << 8  # in `Register.CORE`: this hardware counts refetched lines

# How tables group the kinds
MATH = ("multiply", "f16", "sfu")
GROUPS = {
    "integer": ("integer", "operand"),
    "math": MATH,
    "memory": ("memory",),
    "control": ("control",),
    "wait math": ("wait_math",),
    "wait integer": ("wait_integer",),
    "wait branch": ("wait_branch", "wait_fetch"),
    "wait barrier": ("wait_barrier",),
    "wait slot": ("slots",),
    "wait result": ("wait_memory",),
    "wait write": ("write",),
    "other": ("issue", "empty"),
}


@dataclass(frozen=True)
class Counts:
    """The counters after one launch, or the sums of several. Those of several cores are added."""

    cycles: int
    kinds: dict[str, int]
    states: dict[str, int]
    events: dict[str, int]
    cores: int = 1

    def share(self, *names: str) -> float:
        """Of all cycles of all cores. KINDS and STATES have no name in common."""
        both = self.kinds | self.states
        return sum(both[name] for name in names) / (self.cycles * self.cores)

    @property
    def refetched(self) -> float | None:
        """The share of the lines that the cache had just lost. None if nothing counts them."""
        if "refetched" not in self.events:
            return None
        return self.events["refetched"] / max(self.events["lines"], 1)

    @property
    def busy(self) -> float:
        return self.share(*BEATS)


def parse(words: Sequence[int], cycles: int, refetched: bool = True) -> Counts:
    """`words` are the COUNT registers from FIRST on, and `cycles` is CYCLES of the same launch.

    Without `refetched`, the hardware does not count such lines (`just bitstream --refetched`).
    """
    if len(words) != COUNT:
        raise ValueError(f"{len(words)} counters, but there are {COUNT}")
    states_at, events_at = len(KINDS), len(KINDS) + len(STATES)
    counts = Counts(
        cycles,
        dict(zip(KINDS, words[:states_at], strict=True)),
        dict(zip(STATES, words[states_at:events_at], strict=True)),
        dict(zip(EVENTS, words[events_at:], strict=True)),
    )
    if not refetched:
        del counts.events["refetched"]
    if cycles and not any(words):
        raise ValueError("this hardware has no performance counters (`just bitstream`)")
    if (total := sum(counts.kinds.values())) != cycles:
        raise ValueError(f"the counters have {total} cycles, but the launch took {cycles}")
    waits = sum(counts.kinds[name] for name in IN_MEMORY)
    if (total := sum(counts.states.values())) != waits:
        raise ValueError(f"the memory unit has {total} idle cycles, but there are {waits}")
    return counts


def merge(found: Iterable[Counts]) -> Counts:
    """Of the cores that shared one launch."""
    all_ = list(found)
    return replace(add(all_), cycles=all_[0].cycles, cores=len(all_))


def add(found: Iterable[Counts]) -> Counts:
    """Of several launches."""
    all_ = list(found)

    def sums(name: str) -> dict[str, int]:
        parts = [getattr(counts, name) for counts in all_]
        return {key: sum(part[key] for part in parts) for key in parts[0]}

    cycles = sum(counts.cycles for counts in all_)
    return Counts(cycles, sums("kinds"), sums("states"), sums("events"), all_[0].cores)


def describe(counts: Counts) -> str:
    """One line for people: how busy the lanes were, and where the other cycles went."""
    idle = {name: counts.share(*kinds) for name, kinds in GROUPS.items()}
    names = [name for name in idle if name.startswith("wait") or name == "other"]
    parts = [f"{name} {idle[name]:.0%}" for name in names if idle[name] >= 0.01]
    waits = counts.share(*IN_MEMORY)
    states = [f"{name} {counts.share(name):.0%}" for name in STATES if counts.share(name) >= 0.01]
    memory = f"; memory unit in {waits:.0%}: {', '.join(states)}" if states else ""
    if thrashes(counts):
        memory += f"; the cache had just lost {counts.refetched:.0%} of the lines"
    return f"beats {counts.busy:.0%}, {', '.join(parts) or 'nothing else'}{memory}"


def thrashes(counts: Counts) -> bool:
    """Whether lines that replace each other in the cache cost time. The limits are a choice."""
    return (counts.refetched or 0) >= 0.4 and counts.share("line", "copy") >= 0.05


def limit(counts: Counts) -> str:
    """In a few words, what cost the most of the idle cycles."""
    waits = {name: counts.share(*kinds) for name, kinds in GROUPS.items() if "wait" in name}
    memory = counts.share(*IN_MEMORY)
    others = {n: v for n, v in waits.items() if n not in ("wait slot", "wait result", "wait write")}
    name, most = max(others.items(), key=lambda item: item[1])
    if max(memory, most) < 0.05:
        return "the lanes"
    if most > memory:
        return f"{name.removeprefix('wait ')} {most:.0%}"
    state = max(STATES, key=lambda name: counts.states[name])
    again = f", refetched {counts.refetched:.0%}" if thrashes(counts) else ""
    return f"memory {memory:.0%}, {state} {counts.share(state):.0%}{again}"
