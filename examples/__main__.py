"""Draw an example in the simulator, compare it with its reference and save it as a PNG.

python -m examples mandelbrot --target reference -o mandelbrot.png
"""

import argparse
import sys
from pathlib import Path

from examples import EXAMPLES
from examples.host import Host, write_png
from sim.core import TRACES
from sim.target import DEFAULT_TARGET, load_target, load_targets
from tools.page import open_page
from tools.trace.reader import Trace
from tools.trace.report import write_report

SHOWN_WIDTH = 512  # small images are enlarged to about this many pixels


def run_example(name: str, args: argparse.Namespace) -> bool:
    """Draw, save and check one example. Returns whether every pixel matches."""
    example = EXAMPLES[name]
    width, height = args.size or example.SIZE
    trace = TRACES / name if args.trace or args.report else None
    host = Host(width, height, args.target, args.seed, trace, example.ABOUT)
    example.draw(host)
    pixels = host.pixels()
    path = args.output or Path("build") / f"{name}.png"
    write_png(path, width, height, pixels, args.scale or max(1, SHOWN_WIDTH // width))
    print(f"{name}: {width} x {height} on {args.target}, saved as {path}")
    for number, counters in enumerate(host.launches, 1):
        print(
            f"  launch {number}: {counters.instructions} instructions, "
            f"{counters.lane_utilization:.0%} lane utilization"
        )

    for trace in host.traces:
        if args.report:
            report = trace.with_suffix(".html")
            write_report(Trace(trace), report)
            open_page(report)
            trace = report
        print(f"  saved {trace}")

    expected = example.reference(width, height)
    wrong = [n for n, (a, b) in enumerate(zip(pixels, expected, strict=True)) if a != b]
    if wrong:
        y, x = divmod(wrong[0], width)
        print(
            f"  {len(wrong)} pixels differ from the reference, first ({x}, {y}): "
            f"{pixels[wrong[0]]:#010x} instead of {expected[wrong[0]]:#010x}"
        )
        return False
    print("  every pixel matches the reference")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="examples", description=__doc__.splitlines()[0])
    parser.add_argument("name", choices=[*EXAMPLES, "all"])
    parser.add_argument("--target", default=DEFAULT_TARGET, choices=load_targets())
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--seed", type=int, help="random warp scheduling; default: round-robin")
    parser.add_argument("--scale", type=int, help="PNG pixels per pixel; default: fit 512")
    parser.add_argument(
        "--trace", action="store_true", help="write build/trace/<name>-<launch>.jsonl"
    )
    parser.add_argument(
        "--report", action="store_true", help="write a trace and open its analysis in the browser"
    )
    parser.add_argument("-o", "--output", type=Path, help="default: build/<name>.png")
    args = parser.parse_args(argv)
    if args.scale is not None and args.scale < 1:
        parser.error("--scale must be at least 1")
    if args.name == "all" and args.output:
        parser.error("--output needs a single example")

    names = [args.name]
    if args.name == "all":
        limit = load_target(args.target).stage_max
        names = [name for name in EXAMPLES if EXAMPLES[name].STAGE <= limit]
        for name in EXAMPLES.keys() - names:
            print(f"{name}: skipped, because {args.target} has no Stage {EXAMPLES[name].STAGE}")
    try:
        return 0 if all([run_example(name, args) for name in names]) else 1
    except ValueError as e:
        print(f"{args.name}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
