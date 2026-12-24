"""One HTML page about all stress and example kernels: time, occupancy, memory and use of the ISA.

just bench --open               run every kernel, then open the page
just bench --kernels sad bfs    only these kernels
just bench --profile four_lanes with other costs or hardware
just bench --measure            also run them on the RTL, and show what limits them there
just bench --board PORT         the same on the board

Times and occupancy are estimates from the costs in spec/costs.yaml (SIM-014). Next to the
page, a .md file has the main results as tables, and a .json file has all data.
"""

import argparse
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from math import ceil
from pathlib import Path

from shader.counters import limit
from sim.isa import load
from sim.target import DEFAULT_TARGET
from tools import measure, usage
from tools.page import markdown_table, open_page, write_page
from tools.trace.cost import CostAnalysis, load_costs
from tools.trace.listing import GROUP_OF, GROUPS
from tools.trace.memory import PATTERNS, Group, address_map
from tools.trace.profile import Profile
from tools.trace.reader import Program, Trace, warp_name
from tools.trace.replay import Issue
from tools.usage import EXAMPLE_SIZE, Usage

COLUMNS = 300
OUTPUT = Path("build") / "bench.html"
GROUP_NAMES = [name for name, *_ in GROUPS]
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


class Occupancy:
    """What the pipeline, the memory bus and each warp do in every column of a time line."""

    def __init__(self, cycles: int, columns: int = COLUMNS):
        self.cycles = cycles
        self.width = max(1, ceil(cycles / columns))  # cycles per column
        size = ceil(cycles / self.width)
        self.pipeline = [[0] * len(GROUPS) for _ in range(size)]
        self.bus = [0] * size
        # Place of the warp and column: cycles in each state, and the warp that was there last.
        self.warps: dict[tuple[int, int], list] = {}
        self.states: Counter[str] = Counter()  # cycles of all warps
        self.causes: Counter[str] = Counter()  # the blocked part of them, by name in `latency`

    def _columns(self, start: int, end: int):
        """The columns between two times, and how many cycles lie in each."""
        end = min(end, self.cycles)
        while start < end:
            column = start // self.width
            stop = min(end, (column + 1) * self.width)
            yield column, stop - start
            start = stop

    def _warp(self, issue: Issue, state: str, start: int, end: int) -> None:
        self.states[state] += end - start
        number = list(STATES).index(state)
        for column, cycles in self._columns(start, end):
            cell = self.warps.setdefault((issue.row, column), [[0] * len(STATES), ""])
            cell[0][number] += cycles
            cell[1] = warp_name(issue.key)

    def add(self, issue: Issue, group: str, first: int = 0) -> None:
        """Take one instruction of a launch that started at `first`."""
        since, start, end = issue.since, issue.start, issue.end
        for column, cycles in self._columns(first + start, first + end):
            self.pipeline[column][GROUP_NAMES.index(group)] += cycles
        for column, cycles in self._columns(first + issue.bus[0], first + issue.bus[1]):
            self.bus[column] += cycles
        # A warp is blocked until its operands are there, and then queued until its turn comes.
        ready = max(since, min(issue.ready, start))
        if ready > since:
            self.causes[issue.why] += ready - since
            self._warp(issue, STATE_OF[issue.why], first + since, first + ready)
        self._warp(issue, "queued", first + ready, first + start)
        self._warp(issue, "issuing", first + start, first + end)


@dataclass
class Detail:
    """Everything about one kernel that needs its traces. Launches follow each other in time."""

    launches: list[tuple[Program, CostAnalysis]] = field(default_factory=list)
    profile: list[Profile] = field(default_factory=list)

    def add(self, trace: Trace, analysis: CostAnalysis) -> None:
        self.launches.append((trace.program, analysis))
        self.profile.append(Profile(trace.program))
        for record in trace:
            self.profile[-1].add(record)

    def data(self) -> dict:
        estimates = [analysis.estimate(schedule=True) for _, analysis in self.launches]
        cycles = sum(e.cycles for e in estimates)
        occupancy = Occupancy(cycles)
        starts, idle = [], Counter()
        # A program that is launched several times has one entry per instruction.
        spent: dict[tuple[tuple[int, ...], int], list] = {}
        now = 0
        for (program, _), estimate in zip(self.launches, estimates, strict=True):
            starts.append(now)
            groups = {pc: GROUP_OF[program.instr(pc).name] for pc in estimate.beats_at}
            for issue in estimate.schedule:
                occupancy.add(issue, groups[issue.pc], now)
            idle.update(estimate.waits)
            for pc, beats in estimate.beats_at.items():
                row = spent.setdefault(
                    (tuple(program.words), pc), [pc, program.text(pc), groups[pc], 0, 0]
                )
                row[3] += beats
                row[4] += estimate.waits_at[pc]
            now += estimate.cycles
        totals = [p.total for p in self.profile]
        lanes = sum(t.vector_instructions for t in totals) * self.launches[0][0].target.warp_size
        return {
            "cycles": cycles,
            "busy": sum(e.busy for e in estimates),
            "starts": starts,
            "instructions": sum(t.instructions for t in totals),
            "utilization": sum(t.active_lanes for t in totals) / lanes if lanes else 0,
            "conflicts": sum(t.lds_bank_conflicts for t in totals),
            "lds": sum(t.lds_instructions for t in totals),
            "width": occupancy.width,
            "pipeline": occupancy.pipeline,
            "bus": occupancy.bus,
            "rows": 1 + max(row for row, _ in occupancy.warps),
            "warps": [[*place, *cell] for place, cell in occupancy.warps.items()],
            "states": [occupancy.states[state] for state in STATES],
            "causes": occupancy.causes.most_common(),
            "idle": idle,
            "spent": sorted(spent.values(), key=lambda row: -row[3] - row[4])[:15],
            "memory": self._memory(),
        }

    def _memory(self) -> dict:
        found: dict[tuple[str, str, str], Group] = defaultdict(Group)
        for _, analysis in self.launches:
            memory = analysis.memory
            groups = memory.groups(memory.accesses, lambda a: (a.space, a.op, a.pattern))
            for kind, group in groups.items():
                found[kind].merge(group)
        order = sorted(found, key=lambda k: (k[0], k[1], PATTERNS.index(k[2])))
        return {
            "kinds": [
                [*kind, g.count, len(g.addresses), g.lines, g.hits, g.read_only]
                for kind, g in ((kind, found[kind]) for kind in order)
            ],
            "map": address_map([analysis.memory for _, analysis in self.launches]),
        }


def study(name: str, profile: str) -> tuple[Usage, dict]:
    detail = Detail()
    used = usage.measure(name, profile, compare=True, visit=detail.add)
    return used, detail.data()


def isa_data(kernels: list[Usage]) -> dict:
    """Feature shares per kernel, the unused features, chains and constants."""
    isa = load()
    features = dict.fromkeys(usage.legal_features(isa))
    features.update(dict.fromkeys(sorted({f for u in kernels for f in u.words})))
    inline = usage.inline_constants(isa)
    return {
        "features": [
            [*f, [u.features[f] / u.total for u in kernels], sum(u.words[f] for u in kernels)]
            for f in features
        ],
        "chains": [
            [" > ".join(r.chain), r.share, r.saved, r.kernels, r.highest, r.where]
            for r in usage.chain_rows(kernels)
            if r.share >= usage.NOISE
        ],
        "candidate": usage.CANDIDATE,
        "constants": [
            [value, words, users, inline.get(value)]
            for value, words, users in usage.constant_rows(kernels)
            if len(users) > 1
        ],
        "unusedConstants": usage.unused_constants(kernels),
    }


# How to read the parts of the JSON data that do not explain themselves.
FIELDS = {
    "kernels[].starts": "estimated cycle at which each launch starts; launches follow each other",
    "kernels[].width": "cycles per column of the time line",
    "kernels[].pipeline": "per column: busy cycles by instruction group, in the order of `groups`",
    "kernels[].bus": "per column: cycles in which the memory bus is busy",
    "kernels[].warps": "place, column, cycles in each of `states`, name of the warp",
    "kernels[].states": "cycles of all resident warps in each of `states`",
    "kernels[].causes": "what warps waited for, in cycles of all warps",
    "kernels[].idle": "cycles in which no warp could issue, by cause",
    "kernels[].spent": "pc, instruction, group, beats, idle cycles that it caused",
    "kernels[].split": "scalar, control, vector share of steps; the same of beats; extra beats if "
    "scalar and control were as slow as vector; beats saved at most by a scalar pipeline",
    "kernels[].memory.kinds": "space, op, pattern, count, different addresses, lines, hits, "
    "accesses to data that the launch never writes",
    "kernels[].memory.map": "spans: first and last byte per row; cells: row, column, loads, stores",
    "measured": "with --measure or --board: counters of the hardware for each kernel, as in "
    "shader/counters.py, and the tables of `just measure`",
    "ratios": "time relative to the first of `profiles`, per kernel, then the mean",
    "isa.features": "group, feature, share of beats per kernel, program words",
    "isa.chains": "chain, mean share of beats, saved, kernels, highest share, kernel with it",
    "isa.constants": "value, program words, kernels, name of the same inline constant",
}


def measured_data(names: list[str], board: str | None) -> dict:
    """What the counters of the hardware say (tools/measure.py)."""
    if board:
        machine = measure.OnBoard(board)
        found = [measure.measure(name, machine) for name in names]
    else:
        found = measure.measure_all(names)
    return {
        "where": "the board" if board else "the RTL in simulation",
        "kernels": [asdict(m) | {"limit": limit(m.counts)} for m in found],
        "kinds": measure.kinds_table(found),
        "states": measure.states_table(found),
    }


def measured_text(measured: dict) -> list[str]:
    tables = [measured[name] for name in ("kinds", "states")]
    return [
        "## Measured\n",
        f"From the counters of the hardware, on {measured['where']}: 4 lanes at 75 MHz with the "
        "SDRAM. Shares of all cycles. First what they are, then what the oldest access did in the "
        "idle ones that belong to the memory unit.\n",
        *(markdown_table(header, rows) for header, *rows in tables),
    ]


def summary(data: dict) -> str:
    """The main results as Markdown, for scripts and language models."""

    def share(value: float | None) -> str | None:
        return None if value is None else f"{value:.3f}"

    kernels, isa = data["kernels"], data["isa"]
    names = [k["name"] for k in kernels]
    groups = [name for name, _ in data["groups"]]
    overview, waits, spent, memory = [], [], [], []
    for k in kernels:
        cycles, warp_time = k["cycles"], sum(k["states"]) or 1
        facts = [k["busy"] / cycles, sum(k["bus"]) / cycles, k["utilization"]]
        shares = [*facts, k["split"][0] + k["split"][1], *k["groups"]]
        numbers = [cycles, round(cycles / data["mhz"]), k["instructions"], len(k["starts"])]
        overview.append([k["name"], *numbers, *map(share, shares)])
        waits.append([k["name"], *(share(n / warp_time) for n in k["states"])])
        for pc, text, _, beats, idle in k["spent"][:5]:
            spent.append([k["name"], pc, share((beats + idle) / cycles), text])
        memory += [[k["name"], *kind] for kind in k["memory"]["kinds"]]
    unused = defaultdict(list)
    for group, name, _, words in isa["features"]:
        if not words:
            unused[group].append(name)
    parts = [
        "# Kernel bench\n",
        f"{len(names)} kernels. Cycles and times are estimates for the cost profile "
        f"{data['profile']} at {data['mhz']} MHz (spec/costs.yaml).",
        f"{data['sizes']}\n"
        "Shares are fractions of 1. The JSON file with the same name has all data.\n",
        "## What the kernels do\n",
        *(f"- {k['name']}: {k['about']}" for k in kernels),
        "\n## Kernels\n",
        "busy, bus: share of the estimated cycles. lane use: lane utilization. "
        "scalar: scalar and control share of steps. "
        "beats: share of beats by kind of instruction.\n",
        markdown_table(
            [
                *("kernel", "est. cycles", "est. us", "steps", "launches"),
                *("busy", "bus", "lane use", "scalar"),
                *(f"beats: {name}" for name in groups),
            ],
            overview,
        ),
        *(measured_text(data["measured"]) if data["measured"] else []),
        "## What resident warps do\n",
        "Share of the time of all resident warps. queued: ready, but another warp issues. "
        "memory, math, barrier, control: what the warp waits for. control: its next "
        "instruction.\n",
        markdown_table(["kernel", *data["states"]], waits),
        "## Most expensive instructions\n",
        markdown_table(["kernel", "pc", "time", "instruction"], spent),
        "## GLOB and CONST accesses\n",
        markdown_table(
            [
                "kernel",
                "space",
                "op",
                "pattern",
                "count",
                "addresses",
                "lines",
                "hits",
                "read-only",
            ],
            memory,
        ),
        f"## Time relative to {data['profiles'][0]}\n",
        markdown_table(
            ["kernel", *data["profiles"]],
            [
                [n, *map(share, row)]
                for n, row in zip([*names, "mean"], data["ratios"], strict=True)
            ],
        ),
        "## Chains\n",
        "Instructions whose result has a single reader. Shares are of beats and overlap.\n",
        markdown_table(
            ["chain", "mean", "saved", "kernels", "highest", "in"],
            [[c[0], share(c[1]), share(c[2]), c[3], share(c[4]), c[5]] for c in isa["chains"]],
        ),
        "## Constants that several kernels load with MOVI\n",
        markdown_table(
            ["value", "words", "same as", "kernels"],
            [[v, words, name, ", ".join(users)] for v, words, users, name in isa["constants"]],
        ),
        "## ISA features that no kernel uses\n",
        *(f"- {group}: {', '.join(found)}" for group, found in unused.items()),
        "\n## Fields of the JSON file\n",
        *(f"- `{name}`: {text}" for name, text in FIELDS.items()),
        "",
    ]
    return "\n".join(parts)


def bench_data(
    studies: list[tuple[Usage, dict]], profile: str, measured: dict | None = None
) -> dict:
    """Everything the page shows."""
    kernels = [used for used, _ in studies]
    costs = load_costs()[profile]
    groups = []
    for u in kernels:
        groups.append(Counter())
        for name, group in GROUP_OF.items():
            groups[-1][group] += u.features["op", name]
    return {
        "fields": FIELDS,
        "sizes": f"The examples draw {EXAMPLE_SIZE[0]} x {EXAMPLE_SIZE[1]} images here, smaller "
        "than their default. stress/README.md has the sizes of the stress kernels.",
        "profile": profile,
        "measured": measured,
        "target": costs.base,
        "mhz": costs.mhz,
        "costs": {"beats": costs.occupancy, "cycles until the result": costs.latency},
        "groups": [[name, text] for name, text, _ in GROUPS],
        "groupOf": GROUP_OF,
        "states": list(STATES),
        "kernels": [
            {
                "name": u.name,
                "about": usage.MODULES[u.name].ABOUT,
                "groups": [counter[g] / u.total for g in GROUP_NAMES],
                "split": usage.split_row(u),
                **detail,
            }
            for (u, detail), counter in zip(studies, groups, strict=True)
        ],
        "profiles": list(load_costs()),
        "ratios": usage.ratio_rows(kernels),
        "isa": isa_data(kernels),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="just bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    known = usage.KERNELS
    parser.add_argument("--kernels", nargs="+", choices=known, metavar="NAME", default=known)
    parser.add_argument("--profile", default=DEFAULT_TARGET, choices=load_costs())
    parser.add_argument("--measure", action="store_true", help="run them on the RTL as well")
    parser.add_argument("--board", metavar="PORT", help="run them on the board as well")
    parser.add_argument("-o", "--output", type=Path, default=OUTPUT, help=f"default: {OUTPUT}")
    parser.add_argument("--open", action="store_true", help="open it in the browser")
    args = parser.parse_args(argv)
    names = usage.runnable(args.kernels, args.profile)
    studies = usage.in_parallel(study, [(name, args.profile) for name in names])
    measured = measured_data(names, args.board) if args.measure or args.board else None
    data = bench_data(studies, args.profile, measured)
    template = Path(__file__).with_name("bench.html")
    files = write_page(template, data, summary(data), args.output)
    print(f"{len(names)} kernels with the costs of {args.profile}")
    print("\n".join(f"saved as {file}" for file in files))
    if args.open:
        open_page(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
