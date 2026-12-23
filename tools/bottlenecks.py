"""Say what kernels wait for on the RTL (DEC-085), and write docs/targets/ecp5/bottlenecks.md.

just bottlenecks                    all kernels and shaders, and write the page
just bottlenecks sobel --top 10     one of them, with the instructions that cost the most

They run on the whole shader unit with its SDRAM. A cycle without a beat belongs to the instruction
that starts next: what did that one wait for? If it was something in the memory unit, the oldest
access there says which block was slow. This shows where cycles were lost. How many would be won
without that limit is another question (step 5 of ISS-046).
"""

import argparse
import struct
import sys
import tempfile
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from shader.gallery import SHADERS
from shader.toy import STAGE
from shader.unit import SECOND, Layout
from sim.core import KernelDescriptor
from sim.memory import Memory
from tb import cosim, unit_run
from tools.rtl_trace import Setup, estimate, on_the_unit, record
from tools.study_instructions import CORES, ROOT, TARGET
from tools.trace.cost import CostModel, load_costs
from tools.trace.reader import Program, Trace, WarpKey, warp_key
from tools.usage import EXAMPLE_SIZE, KERNELS

PAGE = ROOT / "docs" / "targets" / "ecp5" / "bottlenecks.md"
PROFILE = CORES[unit_run.LANES][1]  # of spec/costs.yaml
SHADER_SIZE = (96, 72)
DARK, LIT = Setup(), Setup(display=True)
ENTRIES = DARK.entries
ALL = [*KERNELS, *(f"shader-{name}" for name in SHADERS)]
MEMORY = ("LD", "ST", "ATOM_ADD")
JUMPS = ("BRA", "CALL", "RET", "SAVEXEC", "SETEXEC")
# Why no instruction started. The first group has nothing to do with memory.
OTHER = ("arithmetic", "branch", "fetch", "barrier", "start", "issue", "end")
WAITS = ("slots", "result", "hold", "scoreboard")  # for something in the memory unit
# Which block was slow, by the state of the oldest access (tb/memory_probe.sv)
BLOCKS = {
    "serving": "lanes",
    "moving": "stages",
    "adding": "atomic",
    "copying": "copy",
    "arriving": "line",
    "stuck": "store",
    "writing": "gap",
}
BLOCK_NAMES = ("lanes", "gap", "stages", "atomic", "copy", "line", "store")
RESTART = 4  # cycles from the end of a wait to the first beat, at most


@dataclass
class Launch:
    """Where the cycles of one launch went."""

    name: str
    program: Program
    cycles: int
    beats: Counter[int] = field(default_factory=Counter)  # by pc
    idle: Counter[tuple[str, str, int]] = field(default_factory=Counter)  # why, block, guilty pc
    halves: Counter[str] = field(default_factory=Counter)  # half words that stores send
    sdram: dict[str, int] = field(default_factory=dict)
    estimate: int = 0  # cycles, by `just trace cost`

    def share(self, *names: str) -> float:
        """Of the cycles: `beats`, or the idle ones with one of these reasons or blocks."""
        if names == ("beats",):
            return self.beats.total() / self.cycles
        found = (n for (why, block, _), n in self.idle.items() if {why, block} & set(names))
        return sum(found) / self.cycles


@dataclass
class Step:
    """An instruction that ran, and what it had to wait for."""

    pc: int
    at: dict[str, int]
    before: "Step | None"  # in the same warp
    replaced: "Step | None"  # the one whose entry in the scoreboard it takes
    source: "Step | None"  # the last one that gave it something


def link(
    records: list[dict], program: Program, model: CostModel, entries: int = ENTRIES
) -> list[Step]:
    """Connects the instructions of each warp."""
    warps: dict[WarpKey, list[dict]] = defaultdict(list)
    for step in records:
        warps[warp_key(step)].append(step)
    steps = []
    for found in warps.values():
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
        steps += own
    return sorted(steps, key=lambda s: s.at["first"])


def blame_memory(states: cosim.States) -> cosim.States:
    """Copying a line does not take the time itself, as long as it has to wait for a later word."""
    arriving, copying, writing = map(cosim.UNIT_STATES.index, ("arriving", "copying", "writing"))
    found, waits = [], False
    for state in reversed(states):
        if state.unit == arriving:
            waits = True
        elif state.unit not in (copying, writing):
            waits = False  # this belongs to another line
        found.append(state._replace(unit=arriving) if waits and state.unit == copying else state)
    return found[::-1]


def explain(
    launch: Launch, records: list[dict], states: cosim.States, entries: int = ENTRIES
) -> None:
    """Give each cycle of the launch to an instruction."""
    program = launch.program
    names = {pc: program.instr(pc).name for pc in {r["pc"] for r in records}}
    model = CostModel(program, load_costs()[PROFILE])
    steps = link(records, program, model, entries)
    accesses = [s for s in steps if names[s.pc] in MEMORY]
    results = [s.at["result"] for s in accesses]
    writes = [s.at["write"] for s in accesses]
    if results != sorted(results) or writes != sorted(writes):
        raise RuntimeError(f"{launch.name}: the memory unit has changed the order of its accesses")
    states = blame_memory(states)
    changes = [s.cycle for s in states]

    def in_memory(why: str, cycle: int, unit: int, pc: int | None = None) -> tuple[str, str, int]:
        # A result that waits for a gap has left the memory unit, but is not written.
        waits = why == "hold" or cosim.UNIT_STATES[unit] == "writing"
        oldest = bisect_right(writes if waits else results, cycle)
        if pc is None:
            pc = accesses[min(oldest, len(accesses) - 1)].pc
        return why, BLOCKS[cosim.UNIT_STATES[unit]], pc

    def reason(cycle: int, step: Step) -> tuple[str, str, int]:
        state = states[bisect_right(changes, cycle) - 1]
        at, before = step.at, step.before
        if cycle < at["enter"]:
            if before is None:
                return "start", "", step.pc
            if names[before.pc] == "BAR":
                return "barrier", "", before.pc
            if names[before.pc] in JUMPS and not is_plain_jump(program, before.pc):
                return "branch", "", before.pc
            if step.replaced and cycle <= step.replaced.at["done"]:
                old = step.replaced.pc
                if names[old] in MEMORY:
                    return in_memory("scoreboard", cycle, state.unit, old)
                return "arithmetic", "", old
            return "fetch", "", step.pc
        if cycle < at["ready"]:
            if step.source is None or step.source.at["done"] + 3 < cycle:
                return "fetch", "", step.pc
            if names[step.source.pc] in MEMORY:
                return in_memory("result", cycle, state.unit, step.source.pc)
            return "arithmetic", "", step.source.pc
        if state.hold:
            return in_memory("hold", cycle, state.unit)
        if state.slots and names[step.pc] in MEMORY:
            return in_memory("slots", cycle, state.unit)
        # The cycles from the end of a wait to the first beat belong to that wait.
        for past in range(cycle - 1, max(cycle - RESTART, at["ready"]) - 1, -1):
            earlier = states[bisect_right(changes, past) - 1]
            if earlier.hold:
                return in_memory("hold", past, earlier.unit)
            if earlier.slots and names[step.pc] in MEMORY:
                return in_memory("slots", past, earlier.unit)
        if cycle < at["ready"] + RESTART:
            return reason(at["ready"] - 1, step)
        return "issue", "", step.pc

    free = 0  # the first cycle that has no owner
    for step in steps:
        for cycle in range(free, step.at["first"]):
            launch.idle[reason(cycle, step)] += 1
        launch.beats[step.pc] += step.at["last"] - step.at["first"] + 1
        free = step.at["last"] + 1
    launch.idle["end", "", steps[-1].pc] += launch.cycles - free


def is_plain_jump(program: Program, pc: int) -> bool:
    """Decode follows it, so the warp does not wait."""
    instr = program.instr(pc)
    return instr.name == "CALL" or (instr.name == "BRA" and not program.is_conditional(pc))


def count_stores(records: list[dict]) -> Counter[str]:
    """Half words that `ST.glob` sends to the SDRAM: as it is, and if stores were merged.

    `instruction` merges the lanes of one instruction. `line` also merges it with the stores before
    it, as long as they go to the same line.
    """
    counts: Counter[str] = Counter()
    line, seen = None, set()
    for step in sorted(records, key=lambda r: r["cycles"]["first"]):
        halves = [
            half
            for op in step["mem_ops"]
            if op["op"] == "ST" and op["space"] == "glob"
            for half in range(op["addr"] // 2, (op["addr"] + op["size"] + 1) // 2)
        ]
        counts["now"] += len(halves)
        counts["instruction"] += len(set(halves))
        for half in halves:
            if half // 16 != line:
                counts["line"] += len(seen)
                line, seen = half // 16, set()
            seen.add(half)
    counts["line"] += len(seen)
    return counts


def analyze(
    name: str,
    path: Path,
    cycles: int,
    states: cosim.States,
    sdram: dict[str, int],
    limits: dict[str, int],
    setup: Setup,
) -> Launch:
    trace = Trace(path)
    records = list(trace)
    launch = Launch(name, trace.program, cycles, sdram=sdram, halves=count_stores(records))
    explain(launch, records, states, setup.entries)
    if launch.beats.total() + launch.idle.total() != cycles:
        raise RuntimeError(f"{name}: some cycles have no reason, or two")
    # The memory unit sends a request for each lane, also for the sum of an atomic addition.
    writes = sum(
        op["op"] != "LD" and op["space"] == "glob" for step in records for op in step["mem_ops"]
    )
    merged = "lines" in dict(setup.relaxed or ())  # one request for all lanes that use a word
    if writes != limits["write_requests"] and not merged:
        raise RuntimeError(f"{name}: {limits['write_requests']} writes, but {writes} expected")
    launch.estimate = estimate(trace, PROFILE)
    return launch


def run_kernel(name: str, setup: Setup) -> list[Launch]:
    with tempfile.TemporaryDirectory() as folder:
        found = record(name, setup, Path(folder))
        many = len(found) > 1
        return [
            analyze(
                f"{name}-{n}" if many else name,
                r.path,
                r.cycles,
                r.states,
                r.sdram,
                r.limits,
                setup,
            )
            for n, r in enumerate(found, 1)
        ]


def run_program(
    name: str,
    words: list[int],
    kernel: KernelDescriptor,
    memory: Memory,
    setup: Setup = DARK,
    stage: int = STAGE,
) -> Launch:
    options = {"stage": stage, "target": TARGET, "setup": setup}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"{name}.jsonl"
        _, launch = on_the_unit(path, words, kernel, memory, "", **options)
        return analyze(name, path, launch.cycles, launch.states, launch.sdram, launch.limits, setup)


def run_shader(name: str, setup: Setup) -> Launch:
    """One image, but smaller than on the board."""
    shader, layout = SHADERS[name], Layout(*SHADER_SIZE)
    program = shader.program(*SHADER_SIZE)
    memory = Memory(size=layout.bytes)
    layout.allocate(memory)
    const = [layout.buffers[0], 0, 3 * SECOND, 0, 0, 0, 0, 0, *shader.parameters]
    memory.write(layout.const, struct.pack("<64I", *const, *[0] * (64 - len(const))))
    words, kernel = program.words(STAGE), layout.descriptor(program.vgpr_count)
    return run_program(f"shader-{name}", words, kernel, memory, setup)


def run(name: str, setup: Setup) -> list[Launch]:
    if name.startswith("shader-"):
        return [run_shader(name.removeprefix("shader-"), setup)]
    return run_kernel(name, setup)


def run_all(names: list[str], setups: tuple[Setup, ...] = (DARK,)) -> list[list[Launch]]:
    """All launches, for each setup."""
    for setup in setups:
        setup.build()
    with ProcessPoolExecutor(16) as pool:
        tasks = [[pool.submit(run, name, setup) for name in names] for setup in setups]
        return [[launch for task in found for launch in task.result()] for found in tasks]


INTRO = """# What kernels wait for

Generated by `just bottlenecks` from the RTL. Do not edit. All kernels run on the shader unit with 4
physical lanes and its SDRAM. The images are small: {} x {} pixels for the examples, and {} x {} for
the shaders.

A cycle in which no instruction has a beat is idle. It belongs to the instruction that starts next:
what did that one wait for? This shows where cycles were lost, and not how many would be won without
that limit, because another one may take its place (step 5 of ISS-046).

""".format(*EXAMPLE_SIZE, *SHADER_SIZE)
WHY_TEXT = """## Why the core is idle
Shares of all cycles of a launch.

- **Beats:** the lanes work. The rest is idle time.
- **Arithmetic, branch, fetch, barrier:** what was missing is the result of an instruction that
  does not access memory, the next `pc`, the next instruction, or other warps. *Other* is mostly the
  start and the end.
- **`SLOTS`:** the instruction accesses memory, and 4 others are not finished.
- **Result:** it needs what a memory instruction loads.
- **`hold`:** the memory unit has waited 8 cycles for a gap to write, and so no instruction starts.
- **Display:** how much longer the launch takes while the display shows an image. It reads a line of
  the image about every 4,800 cycles, so this says little about launches below 10,000 cycles.
- **Estimate:** the error of `just trace cost`.

"""
WHY_HEAD = ("Kernel", "Cycles", "Beats", "Arithmetic", "Branch", "Fetch", "Barrier", "Other")
WHY_HEAD += ("`SLOTS`", "Result", "`hold`", "Display", "Estimate")
BLOCK_TEXT = """## What the memory unit does meanwhile
The idle cycles of `SLOTS`, *result* and `hold`, by what the oldest access does:

- **Lanes:** it loads or stores the data of one lane after the other.
- **Gap:** its result is there, but the pipeline uses the write port of the registers.
- **Stages:** it passes the stages before and after the memory unit. They take a fixed time.
- **Atomic:** it is an `ATOM_ADD`.
- **Copy:** its line is copied into the cache, and all words are there in time.
- **Line:** its line, or the rest of it, has not arrived from the SDRAM.
- **Store:** the queue of requests is full, so stores leave only as fast as the SDRAM takes them.
- **Line and store with display:** the sum of these two while the display shows an image.

"""
BLOCK_HEAD = ("Kernel", "Memory", *(name.capitalize() for name in BLOCK_NAMES))
BLOCK_HEAD += ("Line and store with display",)
SDRAM_TEXT = """## What the SDRAM does
Shares of the time of a launch, while the display is dark:

- **Data:** it moves data.
- **Row:** a request waits until its row is open.
- **Turn:** a write waits until the pins are free of read data.
- **Refresh:** as it says. **Idle:** nobody asks for anything.
- **Display:** the share of the data for the image, in the launches with an image.
- **Stores:** the half words that `ST.glob` sends. **Merged:** how many would be left if the lanes
  of a store, and the stores before it to the same line, were merged.

"""
SDRAM_HEAD = ("Kernel", "Data", "Row", "Turn", "Refresh", "Idle", "Display", "Stores", "Merged")
TOP_TEXT = """## Which instructions cost the most
The three instructions that made others wait for the longest time, with their share of all cycles.
With `SLOTS` and `hold`, that is the oldest one in the memory unit. The number is the `pc`.

| Kernel | Instructions |
| :--- | :--- |
"""


def head(names: tuple[str, ...]) -> str:
    return f"| {' | '.join(names)} |\n| :--- |{' ---: |' * (len(names) - 1)}\n"


def percent(value: float) -> str:
    return "-" if value < 0.005 else f"{value:.0%}"


def why_row(launch: Launch, shown: Launch) -> str:
    parts = [("beats",), ("arithmetic",), ("branch",), ("fetch",), ("barrier",)]
    parts += [("start", "issue", "end"), ("slots",), ("result", "scoreboard"), ("hold",)]
    cells = [f"{launch.cycles:,}", *(percent(launch.share(*names)) for names in parts)]
    cells += [f"{n / launch.cycles - 1:+.0%}" for n in (shown.cycles, launch.estimate)]
    return f"| {launch.name} | {' | '.join(cells)} |"


def block_row(launch: Launch, shown: Launch) -> str:
    cells = [percent(launch.share(*WAITS)), *(percent(launch.share(b)) for b in BLOCK_NAMES)]
    cells.append(percent(shown.share("line", "store")))
    return f"| {launch.name} | {' | '.join(cells)} |"


def sdram_row(launch: Launch, shown: Launch) -> str:
    names = ("moving", "row", "turn", "refresh", "idle")
    cells = [percent(launch.sdram[name] / launch.sdram["all"]) for name in names]
    cells.append(percent(shown.sdram["display"] / shown.sdram["all"]))
    now, merged = launch.halves["now"], launch.halves["line"]
    cells += [f"{now:,}", f"{merged / now:.0%}" if now else "-"]
    return f"| {launch.name} | {' | '.join(cells)} |"


def guilty(launch: Launch) -> list[tuple[int, int]]:
    """Each pc that made others wait, with the cycles."""
    counts: Counter[int] = Counter()
    for (why, _, pc), cycles in launch.idle.items():
        if why not in ("start", "issue", "end"):
            counts[pc] += cycles
    return counts.most_common()


def top_row(launch: Launch) -> str:
    cells = [
        f"{pc}: `{launch.program.text(pc)}` {cycles / launch.cycles:.0%}"
        for pc, cycles in guilty(launch)[:3]
        if cycles >= 0.01 * launch.cycles
    ]
    return f"| {launch.name} | {'<br>'.join(cells) or '-'} |"


def rows(launch: Launch, shown: Launch) -> list[str]:
    """One for each table. `shown` is the same launch while the display shows an image."""
    return [
        why_row(launch, shown),
        block_row(launch, shown),
        sdram_row(launch, shown),
        top_row(launch),
    ]


def page(dark: list[Launch], shown: list[Launch]) -> str:
    # Launches of one program on other data say nothing new.
    seen: set[tuple[str, tuple[int, ...]]] = set()
    chosen = []
    for launch, other in zip(dark, shown, strict=True):
        key = launch.name.rpartition("-")[0], tuple(launch.program.words)
        if key not in seen or key[0] == "bfs":
            chosen.append((launch, other))
        seen.add(key)
    heads = [
        WHY_TEXT + head(WHY_HEAD),
        BLOCK_TEXT + head(BLOCK_HEAD),
        SDRAM_TEXT + head(SDRAM_HEAD),
        TOP_TEXT,
    ]
    tables = zip(*(rows(*pair) for pair in chosen), strict=True)
    parts = zip(heads, tables, strict=True)
    return INTRO + "\n".join(text + "\n".join(table) + "\n" for text, table in parts)


def show(launch: Launch, top: int) -> None:
    """Print one launch, with its instructions."""
    print(f"\n{launch.name}: {launch.cycles:,} cycles, {launch.share('beats'):.0%} with a beat")
    for names in (OTHER, WAITS, BLOCK_NAMES):
        found = [(launch.share(name), name) for name in names]
        print("  " + ", ".join(f"{name} {share:.1%}" for share, name in found if share))
    for pc, cycles in guilty(launch)[:top]:
        why = Counter()
        for (reason, block, at), count in launch.idle.items():
            if at == pc:
                why[f"{reason}: {block}" if block else reason] += count
        parts = ", ".join(f"{name} {n / launch.cycles:.1%}" for name, n in why.most_common(3))
        print(f"  {cycles / launch.cycles:6.1%}  {pc:4}  {launch.program.text(pc)}  ({parts})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="just bottlenecks",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("names", nargs="*", metavar="NAME", help=", ".join(ALL))
    parser.add_argument("--display", action="store_true", help="the display shows an image")
    parser.add_argument("--top", type=int, default=5, help="instructions to show, default: 5")
    args = parser.parse_args(argv)
    if unknown := set(args.names) - set(ALL):
        parser.error(f"unknown: {', '.join(sorted(unknown))}")
    if args.names:
        for launch in run_all(args.names, (Setup(args.display),))[0]:
            show(launch, args.top)
        return 0
    dark, shown = run_all(ALL, (DARK, LIT))
    PAGE.write_text(page(dark, shown), encoding="utf-8", newline="\n")
    print(f"{len(dark)} launches, saved as {PAGE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
