"""Run kernels on the hardware, and read from its counters what they waited for.

just measure                          all kernels and shaders, in simulation of the shader unit
just measure --compiled               those in the kernel language, next to the ones by hand
just measure stress/sobel.pcc         one of them alone
just measure sobel --display          while the display reads an image
just measure --board /dev/ttyUSB0     the same on the board
just measure --against FILE           what has changed since that run
just measure --against baseline       or since the results in docs/targets/ecp5/baseline/
just measure --cores 1                on a unit with one core and not two
just measure --page                   write docs/targets/ecp5/counters.md from saved full runs

The counters are in the hardware (rtl/event_unit.sv), so simulation and board count the same things.
The results of the kernels must be right, and the instructions and accesses those of the simulator.
The last table compares the estimate of `just trace cost`, which has the same kinds of idle cycles.
Each run is saved as JSON in build/measure/.
"""

import argparse
import hashlib
import json
import struct
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol
from unittest import mock

import numpy as np

import examples.host
import stress.host
from lang.kernel import CompiledKernel
from lang.shader import CompiledShader
from shader import counters
from shader.counters import Counts
from shader.gallery import SHADERS
from shader.toy import Shader
from shader.unit import SECOND, Layout
from sim.core import Core, KernelDescriptor
from sim.memory import Memory
from sim.sanitizers import Counters
from sim.target import load_target
from tb import shader_sim, unit_run
from tools.page import markdown_table
from tools.study_instructions import CORES, ROOT, TARGET
from tools.trace.cost import CostAnalysis, load_costs
from tools.trace.reader import Program
from tools.usage import EXAMPLE_SIZE, KERNELS, MODULES

FOLDER = ROOT / "build" / "measure"
BASELINE = ROOT / "docs" / "targets" / "ecp5" / "baseline"
PAGE = ROOT / "docs" / "targets" / "ecp5" / "counters.md"
PROFILE = CORES[unit_run.LANES][1]  # of spec/costs.yaml
SHADER_SIZE = (96, 72)
ALL = [*KERNELS, *(f"shader-{name}" for name in SHADERS)]
FILES = {
    **{name: f"stress/{name}.pcc" for name in stress.KERNELS},
    **{name: f"examples/{name}.pcc" for name in examples.EXAMPLES},
    **{f"shader-{name}": f"shader/{name}.pcc" for name in SHADERS},
}
# Those that also exist in the kernel language, by their file
COMPILED = {
    FILES[name]: name
    for name in ALL
    if name not in stress.COMPILED_ONLY and (ROOT / FILES[name]).exists()
}
# Those that exist only there, by their file
ONLY = {FILES[name]: name for name in sorted(stress.COMPILED_ONLY)}
# Not part of a full run
STUDY = tuple(stress.STUDY)
# The kind of an idle cycle by the cause that the cost model gives (tools/trace/cost.py)
KIND_OF = {
    **dict.fromkeys(("multiply", "f16", "sfu"), "wait_math"),
    "alu": "wait_integer",
    **dict.fromkeys(("branch", "exec"), "wait_branch"),
    "fetch": "wait_fetch",
    "slots": "slots",
    "write": "write",
    **dict.fromkeys(("memory", "lds", "const"), "wait_memory"),
    "barrier": "wait_barrier",
    "launch": "empty",
}


@dataclass(frozen=True)
class Measured:
    """All launches of a kernel together."""

    name: str
    programs: str  # a hash of the words, to see whether a saved result still fits
    launches: int
    counts: Counts
    estimate: int  # cycles
    estimated_idle: dict[str, int]  # by kind
    same: bool  # memory is that of the simulator. If not, the results are right in another way
    sdram: dict[str, int] = field(default_factory=dict)  # tb/sdram_probe.sv, in simulation

    @classmethod
    def load(cls, data: dict) -> "Measured":
        return cls(**data | {"counts": Counts(**data["counts"])})


class Machine(Protocol):
    def __call__(
        self, words: list[int], kernel: KernelDescriptor, base: int, image: bytes
    ) -> tuple[Counts, bytes, dict[str, int]]:
        """Run a launch on a copy of memory. Returns what it counted, memory afterwards, and what
        the SDRAM did, if that is known."""
        ...


@dataclass(frozen=True)
class Simulated:
    display: bool = False
    cores: int = 1

    def __call__(
        self, words: list[int], kernel: KernelDescriptor, base: int, image: bytes
    ) -> tuple[Counts, bytes, dict[str, int]]:
        launch = unit_run.run(
            words, kernel, base, image, self.display, probes=False, cores=self.cores
        )
        return launch.counts, launch.image, launch.sdram


class OnBoard:
    """Sends only what has changed since the last launch, because the serial port is slow."""

    PART = 1024  # bytes

    def __init__(self, port: str):
        from shader.board import Board  # needs pyserial

        self.board = Board(port)
        self.base, self.known = 0, b""

    def __call__(
        self, words: list[int], kernel: KernelDescriptor, base: int, image: bytes
    ) -> tuple[Counts, bytes, dict[str, int]]:
        known = self.known if self.base == base else b""
        for start in range(0, len(image), self.PART):
            part = image[start : start + self.PART]
            if part != known[start : start + self.PART]:
                self.board.write(base + start, list(struct.unpack(f"<{len(part) // 4}I", part)))
        self.known = b""  # until all of it is there again
        self.board.compute(words, kernel)
        counts = self.board.counts()
        result = self.board.read(base, len(image) // 4)
        self.base, self.known = base, struct.pack(f"<{len(result)}I", *result)
        return counts, self.known, {}


def check_events(name: str, counts: Counts, wanted: Counters) -> None:
    """The hardware must have run the same instructions as the simulator."""
    expected = {
        "instructions": wanted.instructions,
        "scalar": wanted.instructions - wanted.vector_instructions,
        "loads": wanted.loads,
        "stores": wanted.stores,
        "atomics": wanted.atomics,
        "lanes": wanted.lanes,
    }
    for event, count in expected.items():
        if counts.events[event] != count:
            raise RuntimeError(f"{name}: {counts.events[event]} {event}, but {count} expected")


class Recorder:
    """Takes the place of `sim.core.run`: the machine runs the launch as well."""

    def __init__(self, name: str, machine: Machine):
        self.name, self.machine = name, machine
        self.counts: list[Counts] = []
        self.hash = hashlib.sha256()
        self.estimate, self.idle, self.same = 0, Counter[str](), True
        self.sdram = Counter[str]()

    def run(
        self,
        words: list[int],
        kernel: KernelDescriptor,
        memory: Memory,
        trace: Callable[[dict], None] | None = None,
        **options,
    ) -> Counters:
        counts, image, sdram = self.machine(words, kernel, memory.base, memory.image())
        self.sdram.update(sdram)
        analysis = CostAnalysis(
            Program(words, load_target(TARGET)), load_costs()[PROFILE], asdict(kernel)
        )

        def step(record: dict) -> None:
            analysis.add(record)
            if trace:
                trace(record)

        simulated = Core(words, kernel, memory, trace=step, **options).run()
        if memory.mismatches(image):
            # The order of the warps is another one. The next launch goes on with what the machine
            # has left, and the kernel checks the result.
            self.same = False
            memory.replace(image)
        elif self.same:
            check_events(self.name, counts, simulated)
        self.hash.update(struct.pack(f"<{len(words)}Q", *words))
        self.counts.append(counts)
        estimate = analysis.estimate()
        self.estimate += estimate.cycles
        for cause, cycles in estimate.waits.items():
            self.idle[KIND_OF[cause]] += cycles
        return simulated

    def result(self) -> Measured:
        return Measured(
            self.name,
            self.hash.hexdigest()[:16],
            len(self.counts),
            counters.add(self.counts),
            self.estimate,
            dict(self.idle),
            self.same,
            dict(self.sdram),
        )


def shader_launch(shader: Shader | CompiledShader) -> tuple[list[int], KernelDescriptor, Memory]:
    """One image, but smaller than on the board."""
    layout = Layout(*SHADER_SIZE)
    program = shader.program(*SHADER_SIZE)
    memory = Memory(size=layout.bytes)
    layout.allocate(memory)
    const = [layout.buffers[0], 0, 3 * SECOND, 0, 0, 0, 0, 0, *shader.parameters]
    memory.write(layout.const, struct.pack("<64I", *const, *[0] * (64 - len(const))))
    return program.words(), layout.descriptor(program.vgpr_count), memory


def launch_all(name: str, run: Callable[..., Counters]) -> bool:
    """Let `run` take the place of `sim.core.run`. Returns whether the results were checked.

    `name` is one of ALL, COMPILED or STUDY, or the file of another shader.
    """
    file, name = name if name.endswith(".pcc") else None, COMPILED.get(name, name)
    if file and name not in KERNELS or name.startswith("shader-"):
        shader = CompiledShader.load(ROOT / file) if file else SHADERS[name.removeprefix("shader-")]
        run(*shader_launch(shader), target=TARGET)
        return False
    instead = CompiledKernel.load_all(ROOT / file) if file else ()
    with mock.patch.object(stress.host, "run", run), mock.patch.object(examples.host, "run", run):
        module = {**MODULES, **stress.STUDY}[name]
        if name in examples.EXAMPLES:
            module.draw(examples.host.Host(*EXAMPLE_SIZE, TARGET, instead=instead))
            return False
        found = module.run(stress.host.Host(TARGET, instead=instead))
        for key, array in module.reference().items():
            if not np.array_equal(found[key], array):
                raise RuntimeError(f"{name}: `{key}` is wrong")
        return True


def estimates(name: str, *changes: dict[str, float]) -> list[list[int]]:
    """Estimated cycles of each launch, without any hardware: first with the costs of the shader
    unit, and then with each of `changes`."""
    base = load_costs()[PROFILE]
    variants = [base]
    for change_ in changes:
        costs = base
        for cost, value in change_.items():
            costs = costs.change(cost, value)
        variants.append(costs)
    found: list[list[int]] = [[] for _ in variants]

    def run(
        words: list[int], kernel: KernelDescriptor, memory: Memory, trace=None, **options
    ) -> Counters:
        analysis = CostAnalysis(Program(words, load_target(TARGET)), base, asdict(kernel))
        counted = Core(words, kernel, memory, trace=analysis.add, **options).run()
        for costs, cycles in zip(variants, found, strict=True):
            cycles.append(analysis.estimate(costs=costs).cycles)
        return counted

    launch_all(name, run)
    return found


def measure(name: str, machine: Machine) -> Measured:
    """`name` is one of ALL, COMPILED or STUDY, or the file of another shader."""
    recorder = Recorder(name, machine)
    checked = launch_all(name, recorder.run)
    if not recorder.same and not checked:
        raise RuntimeError(f"{name}: memory is not that of the simulator")
    return recorder.result()


def measure_all(names: list[str], display: bool = False, cores: int = 1) -> list[Measured]:
    """In simulation."""
    shader_sim.build(*unit_run.UNIT, cores=cores)
    with ProcessPoolExecutor(16) as pool:
        tasks = [pool.submit(measure, name, Simulated(display, cores)) for name in names]
        return [task.result() for task in tasks]


def save(path: Path, found: list[Measured]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(measured)) for measured in found]
    path.write_text("[\n" + ",\n".join(lines) + "\n]\n", encoding="utf-8", newline="\n")


def load(path: Path) -> dict[str, Measured]:
    found = map(Measured.load, json.loads(path.read_text(encoding="utf-8")))
    return {measured.name: measured for measured in found}


# Tables -------------------------------------------------------------------------------------------

Row = list[str]


def percent(value: float) -> str:
    return "-" if value < 0.005 else f"{value:.0%}"


def change(now: int, before: int) -> str:
    return f"{now / before - 1:+.1%}"


def kinds_table(found: list[Measured]) -> list[Row]:
    rows = [["kernel", "cycles", "beats", *counters.GROUPS]]
    for m in found:
        shares = [percent(m.counts.share(*kinds)) for kinds in counters.GROUPS.values()]
        rows.append([m.name, f"{m.counts.cycles:,}", percent(m.counts.busy), *shares])
    return rows


def states_table(found: list[Measured]) -> list[Row]:
    rows = [["kernel", "memory", *counters.STATES, "limited by"]]
    for m in found:
        shares = [percent(m.counts.share(state)) for state in counters.STATES]
        waits = percent(m.counts.share(*counters.IN_MEMORY))
        rows.append([m.name, waits, *shares, counters.limit(m.counts)])
    return rows


def events_table(found: list[Measured]) -> list[Row]:
    names = [name.replace("_", " ") for name in counters.EVENTS]
    rows = [["kernel", *names, "of lines"]]
    for m in found:
        events = [
            f"{m.counts.events[n]:,}" if n in m.counts.events else "-" for n in counters.EVENTS
        ]
        again = m.counts.refetched
        rows.append([m.name, *events, "-" if again is None else percent(again)])
    return rows


def estimate_table(found: list[Measured]) -> list[Row]:
    """The estimate of `just trace cost`, and what was measured, as shares of the real cycles."""
    groups = {name: kinds for name, kinds in counters.GROUPS.items() if name.startswith("wait")}
    rows = [["estimated / measured", "cycles", "beats", *groups]]
    for m in found:
        cycles = m.counts.cycles
        busy = (m.estimate - sum(m.estimated_idle.values())) / cycles
        cells = [f"{busy:.0%} / {m.counts.busy:.0%}"]
        for kinds in groups.values():
            guess = sum(m.estimated_idle.get(kind, 0) for kind in kinds) / cycles
            cells.append(f"{percent(guess)} / {percent(m.counts.share(*kinds))}")
        rows.append([m.name, change(m.estimate, cycles), *cells])
    return rows


def changes_table(found: list[Measured], before: dict[str, Measured]) -> list[Row]:
    """The cycles of each kernel in two runs, and which groups have changed by 1% of them."""
    rows = [["kernel", "before", "now", "change", "of all cycles before"]]
    for m in found:
        if (old := before.get(m.name)) is None:
            continue
        moved = {}
        for name, kinds in counters.GROUPS.items():
            now, was = (c.share(*kinds) * c.cycles for c in (m.counts, old.counts))
            moved[name] = (now - was) / old.counts.cycles
        parts = [f"{name} {moved[name]:+.0%}" for name in moved if abs(moved[name]) >= 0.01]
        if m.programs != old.programs:
            parts.insert(0, "ANOTHER PROGRAM")
        cycles = m.counts.cycles, old.counts.cycles
        rows.append([m.name, f"{cycles[1]:,}", f"{cycles[0]:,}", change(*cycles), ", ".join(parts)])
    return rows


def compiled_table(found: list[Measured], estimated: bool = True) -> list[Row]:
    """The kernels that were measured both by hand and compiled, and what the estimates say, which
    are for one core."""
    rows = [["compiled", "by hand", "compiled", "change", *["estimated change"] * estimated]]
    by_name = {m.name: m for m in found}
    for m in found:
        if hand := by_name.get(COMPILED.get(m.name, "")):
            cycles = m.counts.cycles, hand.counts.cycles
            row = [m.name, f"{cycles[1]:,}", f"{cycles[0]:,}", change(*cycles)]
            rows.append([*row, *[change(m.estimate, hand.estimate)] * estimated])
    return rows


def text(rows: list[Row]) -> str:
    """Columns for the terminal. The first one is on the left, and so is a last one with words."""
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    lines = []
    for row in rows:
        cells = [row[0].ljust(widths[0])]
        cells += [cell.rjust(width) for cell, width in zip(row[1:], widths[1:], strict=True)]
        lines.append("  ".join(cells).rstrip())
    return "\n".join(lines)


INTRO = """# What the counters of the hardware say

Generated by `just measure --page` from the files in `baseline/`. Do not edit. All programs ran on
the board and in simulation, on the same shader unit with 4 physical lanes for each core at 75 MHz,
and with the same data. The display was dark. Several launches of a kernel count together. The
images are small: {} x {} pixels for the examples, and {} x {} for the shaders. A name with `.pcc`
is a program in the kernel language, and all others are written by hand. `shader/README.md` explains
the counters.

""".format(*EXAMPLE_SIZE, *SHADER_SIZE)
CORES_TEXT = """## One core and two
The cycles are those of the board, and the rest is from the simulation:

- **Empty:** the share of the cycles of both cores in which a core has no warp, mostly because it
  is done before the other one.
- **SDRAM:** the share of the time in which it moves data, opens a row or refreshes.
- **Rows:** how many are opened for 100 half words. More of them with two cores means that these
  disturb each other.
- **Behind the other:** the share of the cycles of a core in which its request waits because that of
  the other core goes first.

A second run on the board took up to 0.2% more or fewer cycles with one core, and up to 2.4% with
two, because the order in which their requests meet at the SDRAM changes. In 8 runs with two cores,
`histogram` varied by 4% and `stress/histogram.pcc` by 8%. So a smaller difference with two cores
says nothing.

The kinds below name what the core waited for, and not always why. If warps wait for different
things, results of arithmetic count first. With two cores, `shader-gradient` has more *wait integer*
and *wait math* because the full SDRAM stops some warps, and the others cannot hide each other's
short waits any more.

"""
RUNS = ("board-1", "board-2", "unit-1", "unit-2")  # by the number of cores
Runs = dict[str, dict[str, Measured]]


def cores_rows(runs: Runs) -> list[Row]:
    rows = [["kernel", "one core", "two cores", "speed", "empty"]]
    rows[0] += ["SDRAM, one", "SDRAM, two", "rows, one", "rows, two", "behind the other"]
    for name, two in runs["board-2"].items():
        cycles = runs["board-1"][name].counts.cycles, two.counts.cycles
        units = [runs[run][name] for run in ("unit-1", "unit-2")]
        cells = [f"{cycles[0]:,}", f"{cycles[1]:,}", f"{cycles[0] / cycles[1]:.2f} x"]
        cells.append(percent(units[1].counts.share("empty")))
        cells += [percent(1 - m.sdram["idle"] / m.sdram["all"]) for m in units]
        cells += [f"{100 * m.sdram['rows'] / max(1, m.sdram['core']):.1f}" for m in units]
        counts = units[1].counts
        cells.append(percent(units[1].sdram["other"] / (counts.cycles * counts.cores)))
        rows.append([name, *cells])
    return rows


def compare_rows(board: list[Measured], unit: dict[str, Measured]) -> list[Row]:
    """How well the simulation of the SDRAM and the clocks fits."""
    rows = [["kernel", "board", "simulation", "difference", "largest difference of a share"]]
    for m in board:
        other = unit[m.name]
        if m.programs != other.programs:
            raise ValueError(f"{m.name}: the two runs had different programs")
        shares = {
            name: m.counts.share(*kinds) - other.counts.share(*kinds)
            for name, kinds in counters.GROUPS.items()
        }
        name = max(shares, key=lambda n: abs(shares[n]))
        cycles = m.counts.cycles, other.counts.cycles
        largest = f"{name} {100 * shares[name]:+.1f} points"
        rows.append([m.name, f"{cycles[0]:,}", f"{cycles[1]:,}", change(*cycles), largest])
    return rows


def page(runs: Runs) -> str:
    one, two = (list(runs[f"board-{cores}"].values()) for cores in (1, 2))
    parts = {
        "Compiled and by hand, on the board with one core": compiled_table(one),
        "Compiled and by hand, on the board with two cores": compiled_table(two, False),
        "What each cycle was, with one core": kinds_table(one),
        "What each cycle was, with two cores": kinds_table(two),
        "What the oldest access did in idle cycles of the memory unit, with one core": (
            states_table(one)
        ),
        "What the oldest access did in idle cycles of the memory unit, with two cores": (
            states_table(two)
        ),
        "Events in simulation, with one core": events_table(list(runs["unit-1"].values())),
        "Events in simulation, with two cores": events_table(list(runs["unit-2"].values())),
        "Board and simulation, with one core": compare_rows(one, runs["unit-1"]),
        "Board and simulation, with two cores": compare_rows(two, runs["unit-2"]),
    }
    rows = cores_rows(runs)
    tables = [CORES_TEXT + markdown_table(rows[0], rows[1:])]
    tables += [f"## {title}\n{markdown_table(rows[0], rows[1:])}" for title, rows in parts.items()]
    return INTRO + "\n".join(tables)


def write_page(folder: Path = FOLDER) -> None:
    """Make the last runs of all programs the baseline, and write the page about them."""
    runs = {
        name: load(folder / f"{name}.json") for name in RUNS if (folder / f"{name}.json").exists()
    }
    for name in RUNS:
        if set(runs.get(name, ())) != {*ALL, *COMPILED}:
            raise ValueError(
                f"no run of all programs in {name}.json: use --all, with --cores or --board"
            )
    for name, found in runs.items():
        save(BASELINE / f"{name}.json", list(found.values()))
    PAGE.write_text(page(runs), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="just measure",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    listed = ", ".join([*ALL, *STUDY])
    parser.add_argument("names", nargs="*", metavar="NAME", help=f"{listed}, or FILE.pcc")
    parser.add_argument(
        "--compiled", action="store_true", help="all in the kernel language, and those by hand"
    )
    parser.add_argument("--display", action="store_true", help="the display shows an image")
    parser.add_argument("--all", action="store_true", help="by hand and compiled, for --page")
    parser.add_argument("--cores", type=int, default=2, help="only in simulation (default 2)")
    parser.add_argument("--board", metavar="PORT", help="serial port, such as /dev/ttyUSB0")
    parser.add_argument("--against", type=Path, metavar="FILE", help="a saved run, or `baseline`")
    parser.add_argument("-o", "--output", type=Path, help="default: in build/measure/")
    parser.add_argument("--page", action="store_true", help="make the last runs the baseline")
    args = parser.parse_args(argv)
    if args.page:
        try:
            write_page()
        except ValueError as e:
            parser.error(str(e))
        print(f"saved as {PAGE.relative_to(ROOT)}")
        return 0
    names = [Path(n).as_posix().removeprefix("./") for n in args.names]
    names = [ONLY.get(n, n) for n in names]
    shaders = {n for n in names if Path(n).match("shader/*.pcc") and (ROOT / n).is_file()}
    if unknown := set(names) - {*ALL, *COMPILED, *STUDY} - shaders:
        parser.error(f"unknown: {', '.join(sorted(unknown))}")
    if args.board and args.display:
        parser.error("on the board, the display is on as soon as a shader has drawn an image")
    if args.compiled:
        names += [n for both in zip(COMPILED.values(), COMPILED, strict=True) for n in both]
    if args.all:
        names += [*ALL, *COMPILED]
    names = list(dict.fromkeys(names)) or ALL
    if args.board:
        machine = OnBoard(args.board)
        found = [measure(name, machine) for name in names]
    else:
        found = measure_all(names, args.display, args.cores)
    cores = found[0].counts.cores
    where = f"{'board' if args.board else 'unit'}-{cores}"
    before = {}
    if args.against:
        same = args.against == Path("baseline")
        before = load(BASELINE / f"{where}.json" if same else args.against)
    where += "-display" if args.display else ""
    where += "-compiled" if args.compiled else "-some" if args.names and not args.all else ""
    output = args.output or FOLDER / f"{where}.json"
    save(output, found)
    tables = [kinds_table(found), states_table(found), events_table(found)]
    if cores == 1:  # the estimate is for one
        tables.append(estimate_table(found))
    if before:
        tables.append(changes_table(found, before))
    if len(both := compiled_table(found, cores == 1)) > 1:
        tables.append(both)
    print("\n\n".join(map(text, tables)))
    if others := [m.name for m in found if not m.same]:
        print(
            f"\nright, but in another order of the warps than in the simulator: {', '.join(others)}"
        )
    print(f"\nsaved as {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
