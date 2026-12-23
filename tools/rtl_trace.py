"""Run kernels on the RTL, and save traces that say when each instruction ran (SIM-013, DEC-085).

just rtl-trace mandelbrot           save build/trace/mandelbrot-rtl-1.jsonl
just trace times mandelbrot-rtl     where its instructions waited

The core runs alone, with a simple memory behind it: each answer comes after --latency cycles, and
one word per cycle at best. The SDRAM of the ULX3S gives about 2 words in 3 cycles. By default, a
single miss takes about as long as there. The simulator checks every instruction on the way.
The last columns compare the cycles with the estimate of `just trace cost`.
"""

import argparse
import json
import sys
import tempfile
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest import mock

import examples.host
import stress.host
from sim.core import TRACES, KernelDescriptor
from sim.memory import Memory
from sim.sanitizers import Counters
from tb import cosim
from tools.study_instructions import CORES, TARGET
from tools.trace.cost import CostAnalysis, load_costs
from tools.trace.reader import Trace
from tools.usage import EXAMPLE_SIZE, KERNELS, MODULES


def record(name: str, lanes: int, latency: int, folder: Path = TRACES) -> list[tuple[Path, int]]:
    """Run all launches of a kernel. Returns the trace and the cycles of each."""
    found = []

    def on_rtl(
        path: Path, words: list[int], kernel: KernelDescriptor, memory: Memory, about="", **options
    ) -> Counters:
        text = "".join(f"{word:016x}\n" for word in words)
        with tempfile.TemporaryDirectory() as work:
            outcome = cosim.cosim(
                text,
                kernel,
                memory,
                Path(work),
                target=options["target"],
                stage=options["stage"],
                latency=(latency, latency),
                depth=2 * latency + 32,  # the core sends at most 32 requests without an answer
                timeout=100_000,
                parameters=CORES[lanes][0],
                times=True,
            )
            first, rest = (Path(work) / "rtl.jsonl").read_text(encoding="utf-8").split("\n", 1)
        how = {"cost_profile": CORES[lanes][1], "phys_lanes": lanes, "memory_latency": latency}
        header = json.loads(first) | {"about": about, "rtl": how}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{json.dumps(header)}\n{rest}", encoding="utf-8", newline="\n")
        memory.__dict__.update(outcome.memory.__dict__)
        found.append((path, outcome.cycles))
        return outcome.counters

    path = folder / f"{name}-rtl"
    with (
        mock.patch.object(stress.host, "run_traced", on_rtl),
        mock.patch.object(examples.host, "run_traced", on_rtl),
    ):
        if name in stress.KERNELS:
            module = MODULES[name]
            module.run(stress.host.Host(module.STAGE, TARGET, trace=path, about=module.ABOUT))
        else:
            host = examples.host.Host(*EXAMPLE_SIZE, TARGET, trace=path, about=MODULES[name].ABOUT)
            examples.EXAMPLES[name].draw(host)
    return found


def compare(name: str, lanes: int, latency: int) -> Iterator[tuple[Path, int, int]]:
    """Record a kernel. For each launch: its trace, its cycles and the estimate."""
    for path, cycles in record(name, lanes, latency):
        trace = Trace(path)
        costs = load_costs()[CORES[lanes][1]]
        analysis = CostAnalysis(trace.program, costs, trace.header["kernel"])
        for step in trace:
            analysis.add(step)
        yield path, cycles, analysis.estimate().cycles


def rows(name: str, lanes: int, latency: int) -> list[tuple[Path, int, int]]:
    return list(compare(name, lanes, latency))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="just rtl-trace",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("kernels", nargs="*", metavar="KERNEL", help=", ".join(KERNELS))
    parser.add_argument("--lanes", type=int, choices=CORES, default=4, help="default: 4")
    parser.add_argument("--latency", type=int, default=21, help="of the memory, default: 21")
    args = parser.parse_args(argv)
    if unknown := set(args.kernels) - set(KERNELS):
        parser.error(f"no kernel named {', '.join(sorted(unknown))}")
    cosim.build("gpu_core", TARGET, CORES[args.lanes][0])
    print(f"{'cycles':>9} {'estimate':>9} {'error':>6}  trace")
    with ProcessPoolExecutor(12) as pool:
        names = args.kernels or KERNELS
        for task in [pool.submit(rows, name, args.lanes, args.latency) for name in names]:
            for path, cycles, estimate in task.result():
                print(f"{cycles:9,} {estimate:9,} {estimate / cycles - 1:+6.0%}  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
