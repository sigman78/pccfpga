"""How real kernels use the ISA: dead weight, constants, instruction chains and the scalar share.

just usage                      run all stress and example kernels, then print every section
just usage chains constants     only these sections
just usage --kernels sad bfs    only these kernels
just usage profiles             compare the targets and made-up hardware

A mean gives each kernel the same weight, however long it runs. Beats come from the assumed costs in
spec/costs.yaml (SIM-014).
"""

import argparse
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import examples
import stress
from examples.host import Host as ExampleHost
from sim.isa import Instr, Isa, load
from sim.target import DEFAULT_TARGET
from stress.host import Host as StressHost
from tools.trace.__main__ import print_table
from tools.trace.cost import CostAnalysis, CostModel, Costs, estimate_all, load_costs
from tools.trace.reader import Program, Trace, WarpKey, warp_key

EXAMPLE_SIZE = (32, 32)  # enough for the mix; larger images only repeat it
SHIFTS = (0, 8, 16, 24, 32)
FMA_FORMATS = ("i32", "q16_16", "q8_24")
MEMORY = ("LD", "ST", "ATOM_ADD")
CANDIDATE, NOISE = 0.05, 0.01  # shares of beats: worth a proposal, and not worth a line


@dataclass
class Usage:
    """What one kernel used. Every counter is in beats unless its name says otherwise."""

    name: str
    steps: Counter[str] = field(default_factory=Counter)  # scalar, control and vector
    beats: Counter[str] = field(default_factory=Counter)
    vector_beats_if_scalar_were_slow: int = 0
    features: Counter[tuple[str, str]] = field(default_factory=Counter)  # (group, feature)
    words: Counter[tuple[str, str]] = field(default_factory=Counter)  # the same, in program words
    constants: Counter[int] = field(default_factory=Counter)  # MOVI immediates, in program words
    chains: Counter[tuple[str, ...]] = field(default_factory=Counter)
    saved: Counter[tuple[str, ...]] = field(default_factory=Counter)
    times: dict[str, float | None] = field(default_factory=dict)  # microseconds by profile

    @property
    def total(self) -> int:
        return self.beats.total()


def features(isa: Isa, i: Instr) -> list[tuple[str, str]]:
    """The parts of the encoding that an instruction uses, by group."""
    op = isa.by_name[i.name]
    found = [("op", i.name)]
    if i.type:
        found.append(("type", f"{i.name}.{i.type}"))
    if i.space and not op.spaces[i.space].implicit:
        found.append(("sub-op", f"{i.name}.{i.space}"))
    if i.name == "FMA" and i.type in FMA_FORMATS:
        found.append(("shift", f"{i.type} S={i.imm}"))
    if i.name == "CVT":
        found.append(("conversion", f"{i.type} from {isa.source_type(i).name}"))
    if i.pred:
        found.append(("modifier", "inverted guard" if i.pred & 8 else "guard"))
    kinds = op.used_operands(i.space, i.type)
    if any(kind == "psrc" and getattr(i, name) & 8 for name, kind in kinds.items()):
        found.append(("modifier", "inverted predicate source"))
    if i.high:
        found.append(("modifier", "high half"))
    if i.name in MEMORY:
        found.append(("modifier", "address offset" if i.imm else "no address offset"))
        registers = [isa.reg_name(r) for r in (i.rs1, i.rs2)]
        found.append(("modifier", "one address register" if "sr_zero" in registers else "index"))
    for name, kind in kinds.items():
        if kind == "src" and (known := isa.named_by_id.get(getattr(i, name))):
            found.append(("register", known.name))
    return found


def legal_features(isa: Isa) -> list[tuple[str, str]]:
    """Every feature that a kernel could use, in the order of the spec."""
    found = []
    for op in isa.by_name.values():
        found.append(("op", op.name))
        found += [("type", f"{op.name}.{t}") for t in op.types]
        found += [("sub-op", f"{op.name}.{s.name}") for s in op.spaces.values() if not s.implicit]
    found += [("shift", f"{t} S={s}") for t in FMA_FORMATS for s in SHIFTS]
    types = list(isa.by_name["CVT"].types)
    found += [("conversion", f"{a} from {b}") for a in types for b in types if a != b]
    named = ("guard", "inverted guard", "inverted predicate source", "high half")
    found += [("modifier", name) for name in named]
    found += [("register", r.name) for r in isa.named_by_id.values()]
    return found


def label(i: Instr) -> str:
    """Short name of an instruction in a chain: u32 and i32 do the same work, as do q types."""
    family = {"u32": "int", "i32": "int", "q16_16": "fixed", "q8_24": "fixed"}
    if i.name in (*MEMORY, "SFU", "SHFL"):
        return f"{i.name}.{i.space}"
    if i.name in ("ADD", "SUB", "FMA", "MIN", "MAX", "CMP"):
        return f"{i.name}.{family.get(i.type, i.type)}"
    return i.name


@dataclass
class _Value:
    """What one executed instruction wrote, and the pcs that read it."""

    pc: int
    cells: (
        int  # where it still stands: bit `lane` for the low half, `lane + LANES` for the high one
    )
    readers: list[int] = field(default_factory=list)


LANES = 8  # fixed for all targets (TGT-001)
WHOLE = (1 << 2 * LANES) - 1


class Chains:
    """Values with a single reader, so that writer and reader could be one instruction.

    Each lane and each half of a register is followed on its own. In a loop that some lanes have
    left, an instruction overwrites only the lanes that are still in it.
    """

    def __init__(self, program: Program, model: CostModel):
        self.program, self.model = program, model
        self.links: Counter[tuple[int, int]] = Counter()
        self._values: dict[WarpKey, dict[str, list[_Value]]] = defaultdict(dict)
        self._reads: dict[int, list[tuple[str, int]]] = {}

    def _read_halves(self, pc: int) -> list[tuple[str, int]]:
        """Registers that an instruction reads, with the cells of both halves in all its lanes."""
        if pc not in self._reads:
            isa, i = self.program.isa, self.program.instr(pc)
            low, single = (1 << LANES) - 1, isa.half_operands(i)
            cells: dict[str, int] = dict.fromkeys(self.model.use(pc).reads, 0)
            kinds = isa.by_name[i.name].used_operands(i.space, i.type)
            for name in (name for name, kind in kinds.items() if kind == "src"):
                half = (low << LANES if name in i.high else low) if name in single else WHOLE
                cells[isa.reg_name(getattr(i, name))] |= half
            # The others are predicates and EXEC, which have one bit per lane.
            self._reads[pc] = [(register, half or WHOLE) for register, half in cells.items()]
        return self._reads[pc]

    def add(self, record: dict) -> None:
        pc, values = record["pc"], self._values[warp_key(record)]
        instr, mask = self.program.instr(pc), record["exec_mask"]
        active = WHOLE if instr.name == "SHFL" else mask | mask << LANES
        for register, halves in self._read_halves(pc):
            lanes = active if register[0] in "vp" else WHOLE
            for value in values.get(register, ()):
                if value.cells & lanes & halves:
                    value.readers.append(pc)
        written: dict[str, int] = {}
        for name, content in record["rd_writes"].items():
            register, _, half = name.partition(".")
            lanes = (1 << LANES) - 1
            if isinstance(content, list):
                lanes = sum(1 << lane for lane, x in enumerate(content) if x is not None)
            cells = {"l": lanes, "h": lanes << LANES}.get(half, lanes | lanes << LANES)
            written[register] = written.get(register, 0) | cells
        for register, cells in written.items():
            kept = []
            for value in values.get(register, ()):
                value.cells &= ~cells
                if value.cells:
                    kept.append(value)
                else:
                    self._close(value)
            values[register] = [*kept, _Value(pc, cells)] if cells else kept
        if instr.name == "EXIT":
            for remaining in values.values():
                for value in remaining:
                    self._close(value)
            del self._values[warp_key(record)]

    def _close(self, value: _Value) -> None:
        if len(value.readers) == 1:
            self.links[value.pc, value.readers[0]] += 1

    def count(self) -> tuple[Counter, Counter]:
        """Beats in each chain of 2 or 3 instructions, and the beats that one instruction saves."""
        beats, saved = Counter(), Counter()
        cost = {pc: self.model.use(pc).beats for link in self.links for pc in link}
        found = dict(self.links)
        after = defaultdict(list)
        for first, second in self.links:
            after[first].append(second)
        for (first, second), n in self.links.items():
            for third in after[second]:
                # Which executions coincide is not recorded, so this is an upper bound.
                found[first, second, third] = min(n, self.links[second, third])
        # Two chains of one kind may share instructions, as when both inputs of MAX come from a SUB.
        runs: dict[tuple[str, ...], tuple[Counter, Counter]] = defaultdict(
            lambda: (Counter(), Counter())
        )
        for pcs, n in found.items():
            if len(set(pcs)) < len(pcs):
                continue  # a loop counter that feeds itself
            every, last = runs[tuple(label(self.program.instr(pc)) for pc in pcs)]
            for pc in pcs:
                every[pc] = max(every[pc], n)
            last[pcs[-1]] = max(last[pcs[-1]], n)
        for name, (every, last) in runs.items():
            beats[name] = sum(n * cost[pc] for pc, n in every.items())
            kept = sum(n * cost[pc] for pc, n in last.items() if every[pc] == n)
            saved[name] = beats[name] - kept
        return beats, saved


def measure_launch(usage: Usage, trace: Trace, costs: Costs) -> CostAnalysis:
    program, isa = trace.program, trace.program.isa
    analysis = CostAnalysis(program, costs, trace.header.get("kernel"))
    chains = Chains(program, analysis.model)
    executed: Counter[int] = Counter()
    for record in trace:
        analysis.add(record)
        chains.add(record)
        executed[record["pc"]] += 1
    beats = analysis.beats()
    warp_beats = costs.target.warp_size // costs.target.phys_lanes
    for pc, steps in executed.items():
        instr = program.instr(pc)
        kind = "vector"
        if isa.is_scalar(instr):
            kind = "control" if isa.by_name[instr.name].exec == "control" else "scalar"
            usage.vector_beats_if_scalar_were_slow += steps * warp_beats
        usage.steps[kind] += steps
        usage.beats[kind] += beats[pc]
        for feature in set(features(isa, instr)):
            usage.features[feature] += beats[pc]
    for pc in range(len(program.words)):
        instr = program.instr(pc)
        for feature in set(features(isa, instr)):
            usage.words[feature] += 1
        if instr.name == "MOVI":
            usage.constants[instr.imm] += 1
    for total, part in zip((usage.chains, usage.saved), chains.count(), strict=True):
        total.update(part)
    return analysis


def estimate(usage: Usage, trace: Trace) -> None:
    """Add the estimated time of a launch under every profile. None: it cannot run there."""
    for costs, _, result in estimate_all(trace, load_costs().values()):
        before = usage.times.get(costs.name, 0)
        if result and before is not None:
            usage.times[costs.name] = before + result.cycles / costs.mhz
        else:
            usage.times[costs.name] = None


def measure(
    name: str,
    profile: str,
    compare: bool,
    visit: Callable[[Trace, CostAnalysis], None] | None = None,
) -> Usage:
    """Run one kernel and tally all its launches. Launches of one program count its words once.

    `visit` sees every launch too, while its trace still exists.
    """
    usage, seen, costs = Usage(name), set(), load_costs()[profile]
    target = costs.base
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / name
        if name in stress.KERNELS:
            host = StressHost(MODULES[name].STAGE, target, trace=path, about=MODULES[name].ABOUT)
            stress.KERNELS[name].run(host)
        else:
            host = ExampleHost(*EXAMPLE_SIZE, target, trace=path, about=MODULES[name].ABOUT)
            examples.EXAMPLES[name].draw(host)
        for file in host.traces:
            trace = Trace(file)
            before = Counter(usage.words), Counter(usage.constants)
            analysis = measure_launch(usage, trace, costs)
            if visit:
                visit(trace, analysis)
            if compare:
                estimate(usage, trace)
            if tuple(trace.program.words) in seen:
                usage.words, usage.constants = before
            seen.add(tuple(trace.program.words))
    return usage


def mean_share(kernels: list[Usage], counter: str, key) -> float:
    return sum(getattr(u, counter)[key] / u.total for u in kernels) / len(kernels)


def percent(value: float) -> str:
    return "<0.1%" if 0 < value < 0.0005 else f"{value:.1%}"


def print_features(kernels: list[Usage]) -> None:
    isa = load()
    used = {f for u in kernels for f in u.words}

    def cell(feature: tuple[str, str]) -> str:
        return percent(mean_share(kernels, "features", feature)) if feature in used else "-"

    print("OPCODES AND TYPES: mean share of beats. '-' is legal but unused, blank is illegal\n")
    ops = isa.by_name.values()
    columns = list(dict.fromkeys(t for op in ops for t in op.types))
    rows = []
    for op in ops:
        count = sum(("op", op.name) in u.words for u in kernels)
        types = [cell(("type", f"{op.name}.{t}")) if t in op.types else None for t in columns]
        rows.append([op.name, count, cell(("op", op.name)), *types])
    print_table(["op", "kernels", "beats", *columns], rows)

    print("\nFMA SHIFT: mean share of beats, by format of the result\n")
    rows = [[t, *(cell(("shift", f"{t} S={s}")) for s in SHIFTS)] for t in FMA_FORMATS]
    print_table(["type", *(f"S={s}" for s in SHIFTS)], rows)

    for group, title in (
        ("sub-op", "SUB-OPS"),
        ("conversion", "CONVERSIONS"),
        ("modifier", "MODIFIERS AND ADDRESSES"),
        ("register", "SPECIAL REGISTERS AND INLINE CONSTANTS"),
    ):
        names = dict.fromkeys(n for g, n in [*legal_features(isa), *sorted(used)] if g == group)
        rows, unused = [], []
        for name in names:
            count = sum((group, name) in u.words for u in kernels)
            if count:
                share = mean_share(kernels, "features", (group, name))
                rows.append([name, count, sum(u.words[group, name] for u in kernels), share])
            else:
                unused.append(name)
        rows.sort(key=lambda row: -row[3])
        print(f"\n{title}\n")
        print_table(["name", "kernels", "words", "beats"], [[*r[:3], percent(r[3])] for r in rows])
        print(f"unused: {', '.join(unused) or 'none'}")


def inline_constants(isa: Isa) -> dict[int, str]:
    """What an operand can name instead of loading it with MOVI."""
    found = {r.bits: r.name for r in isa.named_by_id.values() if r.bits is not None}
    return {**found, 0: "sr_zero"}


def constant_rows(kernels: list[Usage]) -> list[tuple[int, int, list[str]]]:
    """MOVI immediates: value, program words, and the kernels that load it."""
    words: Counter[int] = Counter()
    for u in kernels:
        words.update(u.constants)
    where = {value: [u.name for u in kernels if value in u.constants] for value in words}
    order = sorted(words, key=lambda v: (-len(where[v]), -words[v], v))
    return [(value, words[value], where[value]) for value in order]


def unused_constants(kernels: list[Usage]) -> list[str]:
    names = [r.name for r in load().named_by_id.values() if r.bits is not None]
    return [n for n in names if not any(("register", n) in u.words for u in kernels)]


def print_constants(kernels: list[Usage], limit: int) -> None:
    """A constant that several kernels need is a candidate for an inline one."""
    inline, found = inline_constants(load()), constant_rows(kernels)
    total = sum(words for _, words, _ in found)
    print(f"MOVI IMMEDIATES: {total} words load {len(found)} different values\n")
    rows = []
    for value, words, users in found[:limit]:
        signed = value - (1 << 32) if value >> 31 else value
        names = ", ".join(users[:4]) + (", ..." if len(users) > 4 else "")
        note = f"same as {inline[value]}" if value in inline else ""
        rows.append([f"{value:#010x}", signed, words, len(users), note, names])
    print_table(["bits", "as i32", "words", "kernels", "note", "used by"], rows, left=2)
    shared = [v for v, _, users in found if len(users) > 1 and v not in inline]
    print(f"\n{len(shared)} values without an inline constant appear in more than one kernel")
    print(f"inline constants that no kernel uses: {', '.join(unused_constants(kernels)) or 'none'}")


@dataclass
class ChainRow:
    chain: tuple[str, ...]
    share: float  # mean share of beats
    saved: float
    kernels: int
    highest: float
    where: str  # the kernel with the highest share


def chain_rows(kernels: list[Usage]) -> list[ChainRow]:
    """Every chain, the most expensive first."""
    rows = []
    for name in {name for u in kernels for name in u.chains}:
        users = [u for u in kernels if u.chains[name]]
        top = max(users, key=lambda u: u.chains[name] / u.total)
        means = [mean_share(kernels, counter, name) for counter in ("chains", "saved")]
        rows.append(ChainRow(name, *means, len(users), top.chains[name] / top.total, top.name))
    return sorted(rows, key=lambda row: (-row.share, row.chain))


def print_chains(kernels: list[Usage], limit: int) -> None:
    print("CHAINS: a result with a single reader, which could be one instruction\n")
    found = chain_rows(kernels)
    shown = [row for row in found if row.share >= NOISE]
    rows = [
        [
            "*" if row.share >= CANDIDATE else "",
            percent(row.share),
            percent(row.saved),
            row.kernels,
            percent(row.highest),
            row.where,
            " > ".join(row.chain),
        ]
        for row in shown[:limit]
    ]
    print_table(["", "beats", "saved", "kernels", "highest", "in", "chain"], rows, left=2)
    print(f"\n{len(found)} different chains, {len(shown)} of them at {NOISE:.0%} of beats or more")
    print(f"beats: spent in the chain; * from {CANDIDATE:.0%}. saved: if it took one instruction")
    print("Chains overlap, so their shares do not add up")
    print("Shares of chains of 3 are upper bounds")


def split_row(u: Usage) -> list[float]:
    """Scalar, control and vector share of steps, the same of beats, then two what-ifs."""
    kinds = ("scalar", "control", "vector")
    cheap = u.beats["scalar"] + u.beats["control"]
    return [
        *(u.steps[k] / u.steps.total() for k in kinds),
        *(u.beats[k] / u.total for k in kinds),
        (u.total - cheap + u.vector_beats_if_scalar_were_slow) / u.total - 1,
        cheap / u.total,
    ]


def print_split(kernels: list[Usage]) -> None:
    print("SCALAR AND VECTOR: share of steps, and of beats\n")
    rows = [split_row(u) for u in kernels]
    rows.append([sum(column) / len(rows) for column in zip(*rows, strict=True)])
    header = ["kernel", "scalar", "control", "vector", "| scalar", "control", "vector"]
    header += ["| if slow", "if free"]
    signs = [""] * 6 + ["+", "-"]
    names = [*(u.name for u in kernels), "mean"]
    text = [
        [name, *(f"{sign}{value:.0%}" for sign, value in zip(signs, row, strict=True))]
        for name, row in zip(names, rows, strict=True)
    ]
    print_table(header, text)
    print("\nif slow: extra beats if scalar and control instructions took as long as vector ones")
    print("if free: beats saved at most by a separate scalar pipeline, compared with 1 beat each")


def ratio_rows(kernels: list[Usage]) -> list[list[float | None]]:
    """Time of each kernel under each profile, relative to the first one. The last row is the mean.

    None: that hardware cannot run the kernel.
    """
    first, *_ = profiles = list(load_costs())
    rows = [
        [None if u.times[name] is None else u.times[name] / u.times[first] for name in profiles]
        for u in kernels
    ]
    columns = [
        [ratio for ratio in column if ratio is not None] for column in zip(*rows, strict=True)
    ]
    return [*rows, [sum(c) / len(c) if c else None for c in columns]]


def print_profiles(kernels: list[Usage]) -> None:
    profiles = load_costs()
    first = next(iter(profiles))
    print(f"PROFILES: estimated time, relative to {first}\n")
    names = [[u.name, f"{u.times[first]:.0f}"] for u in kernels] + [["mean", None]]
    rows = [
        [*name, *(ratio and f"{ratio:.2f}" for ratio in row)]
        for name, row in zip(names, ratio_rows(kernels), strict=True)
    ]
    print_table(["kernel", "us", *profiles], rows)
    print("\nblank: the hardware cannot run the kernel, which also changes the mean of its column")


def runnable(names: list[str], profile: str) -> list[str]:
    """The kernels whose stage the hardware has."""
    limit = load_costs()[profile].target.stage_max
    return [name for name in dict.fromkeys(names) if MODULES[name].STAGE <= limit]


def in_parallel(work: Callable, calls: list[tuple]) -> list:
    """The results of all calls, in order, from at most 4 processes."""
    if len(calls) == 1:
        return [work(*calls[0])]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return [task.result() for task in [pool.submit(work, *call) for call in calls]]


MODULES = {**stress.KERNELS, **examples.EXAMPLES}
KERNELS = list(MODULES)
SECTIONS = ("features", "constants", "chains", "scalar", "profiles")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="just usage", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sections", nargs="*", metavar="SECTION", help=", ".join(SECTIONS))
    parser.add_argument("--kernels", nargs="+", choices=KERNELS, metavar="NAME", default=KERNELS)
    parser.add_argument("--profile", default=DEFAULT_TARGET, choices=load_costs())
    parser.add_argument("-n", "--limit", type=int, default=25, help="rows per list; default: 25")
    args = parser.parse_args(argv)
    if unknown := set(args.sections) - set(SECTIONS):
        parser.error(f"unknown section {', '.join(sorted(unknown))}; use {', '.join(SECTIONS)}")

    names = runnable(args.kernels, args.profile)
    if not names:
        parser.error(f"{args.profile} runs none of these kernels")
    compare = "profiles" in (args.sections or SECTIONS)
    kernels = in_parallel(measure, [(name, args.profile, compare) for name in names])
    print(f"{len(kernels)} kernels with the costs of {args.profile}: {', '.join(names)}")
    printers = {
        "features": lambda: print_features(kernels),
        "constants": lambda: print_constants(kernels, args.limit),
        "chains": lambda: print_chains(kernels, args.limit),
        "scalar": lambda: print_split(kernels),
        "profiles": lambda: print_profiles(kernels),
    }
    for section in args.sections or SECTIONS:
        print()
        printers[section]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
