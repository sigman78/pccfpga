"""Run stress kernels, compare them with their references and show where they strain the ISA.

python -m stress all
python -m stress bfs --target reference --seed 1
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from examples.host import write_png
from sim.core import TRACES
from sim.target import DEFAULT_TARGET, load_target, load_targets
from stress import KERNELS
from stress.host import Arrays, Host
from tools.page import open_page
from tools.trace.reader import Trace
from tools.trace.report import write_report

IMAGES, SCALE = TRACES.parent / "stress", 6
COLUMNS = ["kernel", "stage", "words", "vGPRs", "steps", "scalar", "lanes", "lines", "conflicts"]
COLUMNS += ["3 vGPRs", "seconds", "result"]


def differences(found: Arrays, expected: Arrays) -> list[str]:
    """What is wrong in the output, one line per array that differs."""
    problems = []
    if found.keys() != expected.keys():
        problems.append(f"arrays {sorted(found)} instead of {sorted(expected)}")
    for name in found.keys() & expected.keys():
        a, b = found[name], np.asarray(expected[name])
        if a.shape != b.shape:
            problems.append(f"{name} has shape {a.shape} instead of {b.shape}")
        elif len(wrong := np.argwhere(a != b)):
            at = tuple(map(int, wrong[0]))
            problems.append(f"{name}: {len(wrong)} of {a.size} differ, first {at}: ")
            problems[-1] += f"{a[at]} instead of {b[at]}"
    return problems


def ratio(part: float, whole: float, form: str = ".0%") -> str:
    return format(part / whole, form) if whole else "-"


def summary(name: str, host: Host, seconds: float, result: str) -> list[str]:
    """The counters of all launches of one kernel, as the cells of COLUMNS."""
    totals = [launch.profile.total for launch in host.launches]

    def total(counter: str) -> int:
        return sum(getattr(t, counter) for t in totals)

    reads = sum((launch.profile.vgpr_reads() for launch in host.launches), Counter())
    steps, vector = total("instructions"), total("vector_instructions")
    warp_size = load_target(host.target).warp_size
    return [
        name,
        str(host.stage),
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


def unique_launches(host: Host) -> list:
    """One launch per program, because some kernels run several times."""
    return list({tuple(x.profile.program.words): x for x in host.launches}.values())


def save_image(name: str, image: np.ndarray) -> Path:
    IMAGES.mkdir(parents=True, exist_ok=True)
    path, (height, width) = IMAGES / f"{name}.png", image.shape
    write_png(path, width, height, [int(pixel) for pixel in image.ravel()], SCALE)
    return path


def print_mix(host: Host) -> None:
    mix = sum((launch.profile.by_opcode() for launch in host.launches), Counter())
    total = mix.total()
    print("  mix: " + ", ".join(f"{name} {n / total:.0%}" for name, n in mix.most_common()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stress", description=__doc__.splitlines()[0])
    parser.add_argument("name", nargs="?", default="all", choices=[*KERNELS, "all"])
    parser.add_argument("--target", default=DEFAULT_TARGET, choices=load_targets())
    parser.add_argument("--seed", type=int, help="random warp scheduling; default: round-robin")
    parser.add_argument("--mix", action="store_true", help="also show the instruction mix")
    parser.add_argument(
        "--trace", action="store_true", help="write build/trace/<name>-<launch>.jsonl"
    )
    parser.add_argument(
        "--report", action="store_true", help="write a trace and open its analysis in the browser"
    )
    parser.add_argument(
        "--png", action="store_true", help="write build/stress/<name>.png if it draws an image"
    )
    args = parser.parse_args(argv)

    limit = load_target(args.target).stage_max
    names = list(KERNELS) if args.name == "all" else [args.name]
    print("  ".join(f"{column:>{width(column)}}" for column in COLUMNS))
    failed = False
    for name in names:
        module = KERNELS[name]
        if module.STAGE > limit:
            print(f"{name:>{width('kernel')}}  skipped: needs Stage {module.STAGE}")
            failed |= args.name != "all"
            continue
        trace = TRACES / name if args.trace or args.report else None
        host = Host(module.STAGE, args.target, args.seed, trace, module.ABOUT)
        start = time.perf_counter()
        found = module.run(host)
        seconds = time.perf_counter() - start
        problems = differences(found, module.reference())
        cells = summary(name, host, seconds, "differs" if problems else "ok")
        print("  ".join(f"{c:>{width(h)}}" for h, c in zip(COLUMNS, cells, strict=True)))
        if args.mix:
            print_mix(host)
        for problem in problems:
            print(f"  {problem}")
        if args.png and "image" in found:
            print(f"  saved {save_image(name, found['image'])}")
        for path in host.traces:
            if args.report:
                report = path.with_suffix(".html")
                write_report(Trace(path), report)
                open_page(report)
                path = report
            print(f"  saved {path}")
        failed |= bool(problems)
    return int(failed)


def width(column: str) -> int:
    return {"kernel": max(map(len, KERNELS)), "words": 7}.get(column, len(column))


if __name__ == "__main__":
    sys.exit(main())
