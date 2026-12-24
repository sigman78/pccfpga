"""Run kernels on the RTL, and save traces that say when each instruction ran (SIM-013, DEC-085).

just rtl-trace mandelbrot           save build/trace/mandelbrot-rtl-1.jsonl
just rtl-trace shader-ball          one small image of a shader
just rtl-trace shader/ball.pcc      the same shader in the kernel language: shader-ball-pcc-rtl-1
just trace times mandelbrot-rtl     where its instructions waited
just trace report mandelbrot-rtl    the same as a page, with a time line of the warps

They run on the whole shader unit with its SDRAM: 4 lanes at 75 MHz. With --display, the display
reads an image at the same time. With --latency, the core runs alone, and its memory answers after
that many cycles. Either way, the results must be those of the simulator. The estimate is that of
`just trace cost`. The shader unit also counts what limited it (`just measure`), and that is in the
last line of its traces.
"""

import argparse
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest import mock

import examples.host
import stress.host
from lang.kernel import CompiledKernel
from lang.shader import CompiledShader
from shader.counters import Counts, limit
from shader.gallery import SHADERS
from sim.core import TRACES, KernelDescriptor, run_traced
from sim.memory import Memory
from sim.sanitizers import Counters
from tb import cosim, shader_sim, unit_run
from tools.measure import ALL, COMPILED, ONLY, ROOT, STAGE, shader_launch
from tools.study_instructions import CORES, TARGET
from tools.trace.cost import CostAnalysis, load_costs
from tools.trace.reader import Trace
from tools.usage import EXAMPLE_SIZE, KERNELS, MODULES


@dataclass(frozen=True)
class Setup:
    """What runs the kernels."""

    display: bool = False
    latency: int | None = None  # of a simple memory behind the core alone. None: the shader unit
    lanes: int = unit_run.LANES
    relaxed: tuple[tuple[str, int], ...] | None = None  # limits of the unit (tb/limits.patch)

    def build(self) -> None:
        if self.latency is None:
            shader_sim.build(*unit_run.UNIT, relaxed=self.relaxed is not None)
        else:
            cosim.build("gpu_core", TARGET, CORES[self.lanes][0])

    @property
    def entries(self) -> int:
        """Instructions of a warp in the scoreboard."""
        return dict(self.relaxed or ()).get("entries", 4)

    @property
    def description(self) -> dict:
        """The field `rtl` of the first line of a trace (SIM-013)."""
        described = {"cost_profile": CORES[self.lanes][1], "phys_lanes": self.lanes}
        memory = "sdram and display" if self.display else "sdram"
        if self.relaxed is not None:
            described["relaxed"] = dict(self.relaxed)
        return described | {"memory": memory if self.latency is None else f"{self.latency} cycles"}


@dataclass
class Recorded:
    path: Path
    cycles: int
    limits: dict[str, int]  # tb/memory_probe.sv
    sdram: dict[str, int]  # tb/sdram_probe.sv, if there is an SDRAM
    states: cosim.States  # the same
    counts: Counts | None = None  # of the hardware, if it was the shader unit


def add_counters(path: Path, counts: Counts) -> None:
    """Into the last line (SIM-013)."""
    start, last = path.read_text(encoding="utf-8").rstrip("\n").rsplit("\n", 1)
    end = json.dumps(json.loads(last) | {"counters": asdict(counts)}, separators=(",", ":"))
    path.write_text(f"{start}\n{end}\n", encoding="utf-8", newline="\n")


def on_the_unit(
    path: Path,
    words: list[int],
    kernel: KernelDescriptor,
    memory: Memory,
    about: str,
    setup: Setup,
    **options,
) -> tuple[Counters, unit_run.Launch]:
    """The simulator repeats what the unit did and writes the trace, and the unit adds the times."""
    relaxed = None if setup.relaxed is None else dict(setup.relaxed)
    launch = unit_run.run(words, kernel, memory.base, memory.image(), setup.display, relaxed)
    counters = run_traced(path, words, kernel, memory, about, launch.order, **options)
    if wrong := memory.mismatches(launch.image):
        raise RuntimeError(f"{path.stem}: {len(wrong)} bytes differ, first at {wrong[0]:#x}")
    cosim.add_times(path, launch.times)
    add_counters(path, launch.counts)
    return counters, launch


def on_the_core(
    path: Path, words: list[int], kernel: KernelDescriptor, memory: Memory, setup: Setup, **options
) -> cosim.Outcome:
    text = "".join(f"{word:016x}\n" for word in words)
    assert setup.latency is not None
    with tempfile.TemporaryDirectory() as work:
        outcome = cosim.cosim(
            text,
            kernel,
            memory,
            Path(work),
            target=options["target"],
            stage=options["stage"],
            latency=(setup.latency, setup.latency),
            depth=2 * setup.latency + 32,  # the core sends at most 32 requests without an answer
            timeout=1_000_000,
            parameters=CORES[setup.lanes][0],
            times=True,
        )
        path.write_bytes((Path(work) / "rtl.jsonl").read_bytes())
    memory.__dict__.update(outcome.memory.__dict__)
    return outcome


def record(name: str, setup: Setup, folder: Path = TRACES) -> list[Recorded]:
    """Run all launches of a kernel or shader. `name` is one of ALL or COMPILED."""
    file, name = (ROOT / name if name in COMPILED else None), COMPILED.get(name, name)
    found = []
    folder.mkdir(parents=True, exist_ok=True)

    def on_rtl(
        path: Path, words: list[int], kernel: KernelDescriptor, memory: Memory, about="", **options
    ) -> Counters:
        if setup.latency is None:
            counters, launch = on_the_unit(path, words, kernel, memory, about, setup, **options)
            probes = launch.limits, launch.sdram, launch.states
            found.append(Recorded(path, launch.cycles, *probes, launch.counts))
        else:
            outcome = on_the_core(path, words, kernel, memory, setup, **options)
            counters = outcome.counters
            found.append(Recorded(path, outcome.cycles, outcome.limits, {}, []))
        first, rest = path.read_text(encoding="utf-8").split("\n", 1)
        header = json.loads(first) | {"about": about, "rtl": setup.description}
        path.write_text(f"{json.dumps(header)}\n{rest}", encoding="utf-8", newline="\n")
        return counters

    path = folder / f"{name}{'-pcc' if file else ''}-rtl"
    if name.startswith("shader-"):
        shader = CompiledShader.load(file) if file else SHADERS[name.removeprefix("shader-")]
        launch = path.with_name(f"{path.name}-1.jsonl")
        on_rtl(launch, *shader_launch(shader), stage=STAGE, target=TARGET)
        return found
    instead = CompiledKernel.load_all(file) if file else ()
    with (
        mock.patch.object(stress.host, "run_traced", on_rtl),
        mock.patch.object(examples.host, "run_traced", on_rtl),
    ):
        if name in stress.KERNELS:
            module = MODULES[name]
            options = {"trace": path, "about": module.ABOUT, "instead": instead}
            module.run(stress.host.Host(module.STAGE, TARGET, **options))
        else:
            options = {"trace": path, "about": MODULES[name].ABOUT, "instead": instead}
            examples.EXAMPLES[name].draw(examples.host.Host(*EXAMPLE_SIZE, TARGET, **options))
    return found


def estimate(trace: Trace, profile: str) -> int:
    """Cycles, as in `just trace cost`."""
    costs = load_costs()[profile]
    analysis = CostAnalysis(trace.program, costs, trace.header["kernel"])
    for step in trace:
        analysis.add(step)
    return analysis.estimate().cycles


def rows(name: str, setup: Setup) -> list[tuple[Path, int, int, str]]:
    """For each launch of a kernel: its trace, its cycles, the estimate and what limited it."""
    profile = CORES[setup.lanes][1]
    return [
        (r.path, r.cycles, estimate(Trace(r.path), profile), limit(r.counts) if r.counts else "")
        for r in record(name, setup)
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="just rtl-trace",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("kernels", nargs="*", metavar="NAME", help=", ".join([*ALL, *COMPILED]))
    parser.add_argument("--display", action="store_true", help="the display shows an image")
    parser.add_argument("--latency", type=int, help="run the core alone with this memory")
    parser.add_argument("--lanes", type=int, choices=CORES, help="of the core alone. Default: 4")
    args = parser.parse_args(argv)
    names = [Path(name).as_posix().removeprefix("./") for name in args.kernels]
    names = [ONLY.get(name, name) for name in names]
    if unknown := set(names) - set(ALL) - set(COMPILED):
        parser.error(f"no kernel or shader named {', '.join(sorted(unknown))}")
    if args.latency is None and args.lanes:
        parser.error("--lanes needs --latency, because the shader unit always has 4")
    if args.latency is not None and args.display:
        parser.error("the core alone has no display")
    setup = Setup(args.display, args.latency, args.lanes or unit_run.LANES)
    setup.build()
    print(f"{'cycles':>9} {'estimate':>9} {'error':>6}  {'limited by':24}  trace")
    with ProcessPoolExecutor(12) as pool:
        for task in [pool.submit(rows, name, setup) for name in names or KERNELS]:
            for path, cycles, estimated, why in task.result():
                error = estimated / cycles - 1
                print(f"{cycles:9,} {estimated:9,} {error:+6.0%}  {why:24}  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
