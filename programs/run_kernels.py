"""Run kernels and images, compare them with their references, and count what they did."""

import argparse
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from host.launch import Host
from host.launch import Launch as Launched
from host.png import write_png
from programs.catalogue import NAMES
from programs.kernels import LAUNCHING
from programs.launch import differences, launch, reference
from sim.core import TRACES
from sim.target import DEFAULT_TARGET, load_target, load_targets
from tools.page import open_page
from tools.trace.reader import Trace
from tools.trace.report import write_report

if TYPE_CHECKING:
    from shader.board import Board

PICTURES = TRACES.parent / "images"
SHOWN_WIDTH = 512  # small images are enlarged to about this many pixels
COLUMNS = ["kernel", "words", "vGPRs", "steps", "scalar", "lanes", "lines", "conflicts"]
COLUMNS += ["3 vGPRs", "seconds", "result"]
WIDTHS = {"kernel": 15, "words": 11, "steps": 7}  # others are as wide as their titles


def add_options(parser: argparse.ArgumentParser | argparse._ArgumentGroup) -> None:
    """Those of `simulate` that are the same for all commands."""
    add = parser.add_argument
    add("--target", choices=load_targets())
    add("--seed", type=int, help="random warp scheduling; default: round-robin")
    text = "compiled kernels must stay in their own arrays"
    add("--check-arrays", action="store_true", help=text)
    add("--trace", action="store_true", help="write build/trace/NAME-LAUNCH.jsonl")
    add("--report", action="store_true", help="open the analysis of such traces in the browser")


def row(cells: list[str]) -> str:
    return "  ".join(
        f"{cell:>{WIDTHS.get(column, len(column))}}"
        for column, cell in zip(COLUMNS, cells, strict=True)
    )


def simulate(
    name: str,
    png: Path,
    size: tuple[int, int] | None = None,
    target: str = DEFAULT_TARGET,
    seed: int | None = None,
    check_arrays: bool = False,
    mix: bool = False,
    trace: bool = False,
    report: bool = False,
    scale: int | None = None,
) -> bool:
    """Print a row about all launches of one program. Returns whether its results are right."""
    options = {"seed": seed, "check_arrays": check_arrays, "profile": True}
    options["trace"] = TRACES / name if trace or report else None
    start = time.perf_counter()
    host, found = launch(name, size, target, **options)
    seconds = time.perf_counter() - start
    problems = differences(found, reference(name, size))
    print(row(summary(name, host, seconds, "differs" if problems else "ok")), flush=True)
    if mix:
        print_mix(host)
    for problem in problems:
        print(f"  {problem}")
    if (image := found.get("image")) is not None:
        height, width = image.shape
        pixels = [int(pixel) for pixel in image.ravel()]
        write_png(png, width, height, pixels, scale or max(1, SHOWN_WIDTH // width))
        print(f"  saved {png}")
    for path in host.traces:
        if report:
            page = path.with_suffix(".html")
            write_report(Trace(path), page)
            open_page(page)
            path = page
        print(f"  saved {path}")
    return not problems


def simulate_all(names: list[str], **options) -> bool:
    """With a picture of each that draws one. Returns whether all results are right."""
    print(row(COLUMNS))
    return all([simulate(name, PICTURES / f"{name}.png", **options) for name in names])


def ratio(part: float, whole: float, form: str = ".0%") -> str:
    return format(part / whole, form) if whole else "-"


def summary(name: str, host: Host, seconds: float, result: str) -> list[str]:
    """The counters of all launches of one program, as the cells of COLUMNS."""
    profiles = [launch.profile for launch in host.launches if launch.profile]

    def total(counter: str) -> int:
        return sum(getattr(profile.total, counter) for profile in profiles)

    reads = sum((profile.vgpr_reads() for profile in profiles), Counter())
    steps, vector = total("instructions"), total("vector_instructions")
    warp_size = load_target(host.target).warp_size
    return [
        name,
        "+".join(str(launch.words) for launch in unique_launches(host)),
        str(max(launch.vgprs for launch in host.launches)),
        str(steps),
        ratio(steps - vector, steps),
        ratio(total("active_lanes"), vector * warp_size),
        ratio(total("global_lines"), total("global_instructions"), ".1f"),
        ratio(total("lds_bank_conflicts"), total("lds_instructions"), ".2f"),
        ratio(reads[3], vector),
        f"{seconds:.1f}",
        result,
    ]


def unique_launches(host: Host) -> list[Launched]:
    """One launch per program, because some kernels run several times."""
    return list({tuple(x.profile.program.words): x for x in host.launches if x.profile}.values())


def print_mix(host: Host) -> None:
    mix = sum((x.profile.by_opcode() for x in host.launches if x.profile), Counter())
    total = mix.total()
    print("  mix: " + ", ".join(f"{name} {n / total:.0%}" for name, n in mix.most_common()))


def work_on_board(name: str, board: "Board") -> int:
    """Run kernels that launch each other. Returns the cycles of all their launches."""
    from host.board import BoardHost

    module = NAMES[name].module
    assert module
    host = BoardHost(board)
    if problems := differences(module.run(host), reference(name)):
        raise RuntimeError(f"{name} is wrong: {'; '.join(problems)}")
    return host.cycles


def on_board(names: list[str], port: str) -> bool:
    """Run them once on the board, with the data and the checks of `just measure`."""
    from tools.measure import OnBoard, measure  # needs pyserial, and the test benches

    machine, good = OnBoard(port), True
    from shader.counters import describe

    for name in names:
        try:
            if name in LAUNCHING:
                machine.known = b""  # what the last kernel has left is not there any more
                cycles = work_on_board(name, machine.board)
                print(f"{name}: right, {cycles:,} cycles for all launches", flush=True)
                continue
            counts = measure(name, machine).counts
        except RuntimeError as e:
            print(f"{name}: WRONG. {e}", flush=True)
            good = False
            continue
        print(f"{name}: right, {counts.cycles:,} cycles\n  {describe(counts)}", flush=True)
    return good
