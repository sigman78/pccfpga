"""Measure every kind of memory access on the RTL (DEC-085), and write docs/targets/ecp5/memory.md.

Usage: python -m tools.study_memory

Each case is a loop over fresh addresses. One warp that waits for each access gives the latency, and
8 warps that do not wait give the rate. Both run on the core alone, with a memory that answers after
a fixed time, and on the shader unit with its SDRAM, while the display is dark and while it shows an
image. The probes in tb/ say which limits were reached.
"""

import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path
from statistics import median

from programs.shaders.gallery import SHADERS
from shader.unit import load_kernel
from sim.asm import parse
from sim.core import KernelDescriptor
from sim.isa import load
from sim.memory import Memory
from tb import cosim, shader_sim
from tools.study_instructions import CORES, ROOT, TARGET

PAGE = ROOT / "docs" / "targets" / "ecp5" / "memory.md"
MEMORY = ("LD", "ST", "ATOM_ADD")
LANES, CORE_HZ = 4, 75_000_000
UNIT = (LANES, 2, CORE_HZ)  # of shader_sim.build
LATENCIES = (1, 10, 26, 50, 100)
WARPS = 8
BASE = 0x300000  # no image is here
ALONE = 0x1000  # the same for the core alone
UNIT_ACCESSES, ALONE_ACCESSES, WAITING_ACCESSES = 2048, 512, 256
PER_SESSION = 4  # cases of the shader unit that share the drawing of one image


@dataclass(frozen=True)
class Case:
    name: str
    line: str  # {d} is a free vGPR or sGPR, {a} the address
    useful: int  # bytes that the program gets or stores with one access
    step: int = 0  # bytes to the next access. 0: all accesses are to the same place, and hit
    lane: int = 4  # bytes to the next lane. 0: a scalar access
    copies: int = 8  # in the body of the loop
    exec: int = 255
    second: str = ""  # another access, with {b} as its address

    @property
    def differs_alone(self) -> bool:
        """Whether a run on the core alone says anything new. That memory has no rows."""
        return bool(self.step) and "another row" not in self.name

    @property
    def accesses(self) -> int:
        """In each round of each warp."""
        return self.copies * (2 if self.second else 1)


LOAD, STORE = "LD.b32.glob {d}, {a}", "ST.b32.glob {a}, v1"
ADD = "ATOM_ADD.u32.glob {d}, {a}, v1"
SINGLE = "`LD.glob` 8 lanes, miss, same line"
CASES = [
    Case("`LD.glob` scalar, hit", LOAD, 4, lane=0),
    *(
        Case(f"`LD.glob` {n} lane{'s' * (n > 1)}, hit", LOAD, 4 * n, exec=(1 << n) - 1)
        for n in (1, 2, 4, 8)
    ),
    Case("`LD.glob` scalar, miss", LOAD, 4, 32, 0),
    Case(SINGLE, LOAD, 32, 32),
    Case(
        "`LD.glob` 8 lanes, miss, same line, each access in another row", LOAD, 32, 1024, copies=4
    ),
    Case("`LD.glob` 8 lanes, miss, 8 lines", LOAD, 32, 256, 32),
    Case(
        "`LD.glob` 8 lanes, miss, 8 lines, each lane in another row", LOAD, 32, 8192, 1024, copies=1
    ),
    Case("`LD.const` 8 lanes, hit", "LD.b32.const {d}, {o}", 32),
    Case("`LD.const` 8 lanes, miss, same line", "LD.b32.const {d}, {o}", 32, 32),
    Case("`LD.lds` scalar", "LD.b32.lds {d}, {o}", 4, lane=0),
    Case("`LD.lds` 8 lanes", "LD.b32.lds {d}, {o}", 32),
    Case("`ST.glob` 1 lane", STORE, 4, 32, exec=1),
    Case("`ST.glob` 8 lanes, same line", STORE, 32, 32),
    Case("`ST.glob` 8 lanes, same line, each access in another row", STORE, 32, 1024, copies=4),
    Case("`ST.glob` 8 lanes, each lane in another row", STORE, 32, 8192, 1024, copies=1),
    Case("`ST.glob.u8` 8 lanes, 8 bytes", "ST.u8.glob {a}, v1", 8, 8, 1),
    Case("`ST.lds` 8 lanes", "ST.b32.lds {o}, v1", 32),
    Case("`ATOM_ADD.glob` 8 lanes, hit", ADD, 32),
    Case("`ATOM_ADD.glob` 8 lanes, miss, same line", ADD, 32, 32),
    Case("`ATOM_ADD.lds` 8 lanes", "ATOM_ADD.u32.lds {d}, {o}, v1", 32),
    Case("Copy: `LD.glob` and `ST.glob` of a line", LOAD, 32, 32, second="ST.b32.glob {b}, v1"),
]


@dataclass
class Run:
    """One launch."""

    latencies: list[int]  # of each access, as in docs/targets/ecp5/instructions.md
    each: float  # cycles from one access to the next
    limits: dict[str, int] = field(default_factory=dict)
    sdram: dict[str, int] = field(default_factory=dict)


def program(case: Case, warps: int, accesses: int, base: int) -> tuple[list[int], int, int, int]:
    """The words, the bytes that it uses from `base`, and the rounds and the start of its loop."""
    copies, rounds = case.copies, max(2, accesses // (warps * case.accesses))
    round_step = case.step * warps * copies
    # Accesses that hit have a line for each warp, so that no warp waits for a line of another.
    warp_step = case.step or 32
    size = round_step * rounds + WARPS * 32 + 8 * case.lane + 4096
    lines = [
        *(f"MOVI s0, {base}", "MOVI s1, 0", f"MOVI s2, {rounds}", f"MOVI s3, {round_step}"),
        *(f"MOVI s4, {warp_step}", "MUL.u32 s5, sr_warp_id, s4", "ADD.u32 s0, s0, s5"),
        *("ADD.u32 s1, s1, s5", f"MOVI s6, {size}", "ADD.u32 s6, s0, s6", "MOVI v1, 1"),
        *(f"MOVI s7, {case.lane}", "MUL.u32 v3, sr_lane_id, s7", f"MOVI s8, {case.exec}"),
        "MOVI s9, 255",
    ]
    if ".lds" in case.line:  # nobody may read what was never written
        lines += ["SHL.u32 v2, sr_lane_id, c_two", "ST.b32.lds [s1 + v2 + 0], v1"]
    # `BAR` needs all lanes.
    narrow, widen = (["SETEXEC s8"], ["SETEXEC s9"]) if case.exec != 255 else ([], [])
    lines += narrow if warps > 1 else []
    start = len(lines)
    lines.append(".loop:")
    lane = "v3" if case.lane else "sr_zero"
    for n in range(copies):
        offset = n * warps * case.step
        places = {
            "d": f"v{4 + n}" if case.lane else f"s{16 + n}",
            "a": f"[s0 + {lane} + {offset}]",
            "b": f"[s6 + {lane} + {offset}]",
            "o": f"[s1 + {lane} + {offset}]",
        }
        for line in filter(None, (case.line, case.second)):
            access = line.format(**places)
            if warps == 1:  # `BAR` waits until the access is finished
                lines += [*narrow, access, *widen, "BAR"]
            else:
                lines.append(access)
    if case.step:
        lines += [f"ADD.u32 s{n}, s{n}, s3" for n in (0, 1, 6)]
    lines += ["ADD.u32 s2, s2, c_neg_one", "BRA.nz s2, .loop", *widen, "EXIT"]
    return parse("\n".join(lines)).words(), size * (2 if case.second else 1), rounds, start


def launch(case: Case, warps: int, accesses: int, base: int):
    words, size, rounds, start = program(case, warps, accesses, base)
    kernel = KernelDescriptor(
        (8 * warps, 1),
        13,
        lds_bytes=1024 if ".lds" in case.line else 0,
        const_base=base,
        const_size=size if ".const" in case.line else 0,
    )
    return words, kernel, size, rounds, start


def summarize(
    case: Case, words: list[int], times: cosim.Times, rounds: int, start: int, warm: bool
) -> Run:
    """Leaves out the first rounds, in which the caches fill, and the end, with fewer warps."""
    isa = load()
    memory = {n for n, word in enumerate(words) if isa.decode(word).name in MEMORY}
    found = [
        (at["done"], at["done"] - at["last"] + 3, seq)
        for (_, _, _, seq), (pc, at) in times.items()
        if pc >= start and pc in memory
    ]
    found.sort()
    skip = len(found) // max(2, min(rounds, 8)) if warm else len(found) // 8
    steady = found[skip : len(found) - len(found) // 8]
    each = (steady[-1][0] - steady[0][0]) / (len(steady) - 1)
    return Run([latency for _, latency, _ in found[skip:]], each)


def alone(case: Case, warps: int, latency: int) -> Run:
    """On the core, with a memory that takes a request in every cycle."""
    accesses = WAITING_ACCESSES if warps == 1 else ALONE_ACCESSES
    words, kernel, size, rounds, start = launch(case, warps, accesses, ALONE)
    memory = Memory(size=ALONE + size + 4096)
    memory.write(memory.alloc(size), bytes(size))
    with tempfile.TemporaryDirectory() as folder:
        text = "".join(f"{word:016x}\n" for word in words)
        outcome = cosim.cosim(
            text,
            kernel,
            memory,
            Path(folder),
            latency=(latency, latency),
            depth=2 * latency + 32,
            parameters=CORES[LANES][0],
            times=True,
        )
        times = {}
        for line in (Path(folder) / "rtl.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if "cycles" in record:
                key = (*record["workgroup"], record["warp_id"], record["issue_seq_id"])
                times[key] = record["pc"], record["cycles"]
    run = summarize(case, words, times, rounds, start, not case.step)
    run.limits = outcome.limits
    return run


def in_unit(cases: list[Case], shown: bool) -> list[tuple[Run, Run]]:
    """For each case, the runs with 1 warp and with 8, on the shader unit with its SDRAM."""
    steps: list[shader_sim.Step] = []
    if shown:
        steps += [("load", SHADERS["gradient"]), ("image",), ("refreshes", 2)]
    launches = []
    for case in cases:
        for warps in (1, WARPS):
            accesses = WAITING_ACCESSES if warps == 1 else UNIT_ACCESSES
            words, kernel, _, rounds, start = launch(case, warps, accesses, BASE)
            launches.append((case, words, rounds, start))
            steps += [("write", *write) for write in load_kernel(words, kernel)]
            steps += [("visible",), ("launch",)] if shown else [("launch",)]
    with tempfile.TemporaryDirectory() as folder:
        result = shader_sim.run(steps, Path(folder), *UNIT, times=True)
    assert not result.error, result.error
    skip = 1 if shown else 0  # the image
    runs = []
    for (case, words, rounds, start), times, limits, sdram in zip(
        launches, result.times[skip:], result.limits[skip:], result.sdram[skip:], strict=True
    ):
        assert bool(sdram["display"]) == shown, (case.name, sdram)
        run = summarize(case, words, times, rounds, start, not case.step)
        run.limits, run.sdram = limits, sdram
        runs.append(run)
    return list(zip(runs[::2], runs[1::2], strict=True))


@dataclass
class Study:
    alone: dict[tuple[int, int, int], Run]  # case, warps, latency
    unit: dict[tuple[int, bool], tuple[Run, Run]]  # case, whether the display shows an image


def study(chosen: list[int], latencies: tuple[int, ...] = LATENCIES) -> Study:
    with ProcessPoolExecutor(2) as pool:
        builds = [pool.submit(cosim.build, "gpu_core", TARGET, CORES[LANES][0])]
        builds.append(pool.submit(shader_sim.build, *UNIT))
        for build in builds:
            build.result()
    sessions = [list(group) for group in batched(chosen, PER_SESSION, strict=False)]
    with ProcessPoolExecutor(14) as pool:
        units = {
            (*group, shown): pool.submit(in_unit, [CASES[n] for n in group], shown)
            for shown in (True, False)
            for group in sessions
        }
        lone = {
            (n, warps, latency): pool.submit(alone, CASES[n], warps, latency)
            for n in chosen
            if CASES[n].differs_alone
            for warps in (1, WARPS)
            for latency in latencies
        }
        unit = {}
        for (*group, shown), task in units.items():
            unit |= {(n, shown): pair for n, pair in zip(group, task.result(), strict=True)}
        return Study({key: task.result() for key, task in lone.items()}, unit)


INTRO = f"""# Cycles of memory accesses

Generated by `uv run python -m tools.study_memory` from the RTL. Do not edit. The core has {LANES}
physical lanes and runs at {CORE_HZ // 10**6} MHz, and the SDRAM at 100 MHz. All cycles are those
of the core.

"Same line" means that the lanes access the 8 words of one cache line. A line has 32 bytes, and a
row of the SDRAM has 1 KB. Unless it says "another row", accesses that follow each other are to
addresses that follow each other. Every miss is the first access to its line.

"""
UNIT_TEXT = """## With the SDRAM
The whole shader unit in simulation. The bench reads the pins one memory cycle earlier than the
board does, so a miss takes about one cycle more there.

- **Latency:** one warp that waits for each access, from the last beat until the result can be used.
  `max` is the longest one while the display shows an image: it reads its line in pieces of 64 half
  words, and a piece that is due goes first. That of a store ends when the core is done with it. The
  SDRAM may get the data later.
- **Each:** cycles from one access to the next, if 8 warps have nothing else to do.
- **MB/s:** what the program gets or stores in that time, without the display. Bytes that were only
  loaded with a line do not count.
- **Limit:** what holds the 8 warps back. These are rules of thumb for the numbers below. Only a run
  with that limit relaxed can prove it (step 5 of ISS-046).
  - *8 at a time*: `SLOTS`. The time for each is about an eighth of the latency.
  - *Memory unit*: it copies one word or serves one step per cycle, for at least 85% of the time. A
    step is one lane, or lanes of a beat in different banks of `LDS`.
  - *Atomic*: one addition at a time.
  - *SDRAM*: it is idle for less than 10% of the time.
  - *Several*: none of these alone.

| Access | Latency | with display | max | Each | with display | MB/s | Limit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
"""
SHARES_TEXT = """## What is full
The same runs with 8 warps and without the display.

- The first six are shares of the time in which some memory instruction is not finished. They
  overlap. The names are those of `docs/microarchitecture.md`, and *crossing* is the queue between
  the clocks.
- *Copying* and *steps* are what the memory unit does in that time: it copies a line into the cache,
  or serves a step.
- The last three are shares of the memory clock: the SDRAM moves data, opens a row, or has no
  request. The rest goes to refreshes.

"""
_names = (
    "Access `SLOTS` `WAITING` `QUEUE` `FILLS` `REQUESTS` crossing copying steps moves rows idle"
)
SHARES_TEXT += f"| {' | '.join(_names.split())} |\n| :--- |{' ---: |' * 11}\n"
_times = [f"{what}, {n}" for what in ("Latency", "Each") for n in LATENCIES]
ALONE_TEXT = f"""## The core alone
The memory behind the core takes one request in every cycle, and answers each after a fixed time of
{", ".join(map(str, LATENCIES[:-1]))} or {LATENCIES[-1]} cycles. It has no rows. Accesses that never
wait for memory are left out.

| Access | {" | ".join(_times)} |
| :--- |{" ---: |" * len(_times)}
"""


def limit(dark: tuple[Run, Run]) -> str:
    one, many = dark
    share = {name: count / many.limits["busy"] for name, count in many.limits.items()}
    if share["atomic"] > 0.5:
        return "Atomic"
    if share["copying"] + share["data"] > 0.85:
        return "Memory unit"
    if many.sdram["idle"] < 0.1 * many.sdram["all"]:
        return "SDRAM"
    if many.each < 1.12 * median(one.latencies) / 8:
        return "8 at a time"
    return "Several"


def unit_row(case: Case, dark: tuple[Run, Run], shown: tuple[Run, Run]) -> str:
    speed = case.useful * CORE_HZ / dark[1].each / 1e6
    cells = [f"{median(dark[0].latencies):g}", f"{median(shown[0].latencies):g}"]
    cells += [f"{max(shown[0].latencies)}", f"{dark[1].each:.1f}", f"{shown[1].each:.1f}"]
    return f"| {case.name} | {' | '.join(cells)} | {speed:.0f} | {limit(dark)} |"


def shares_row(case: Case, dark: tuple[Run, Run]) -> str:
    run = dark[1]
    names = ("slots", "waiting", "queue", "fills", "requests", "crossing", "copying", "data")
    counts = run.limits | {"crossing": run.sdram["crossing"]}
    cells = [f"{counts[name] / run.limits['busy']:.0%}" for name in names]
    cells += [f"{run.sdram[name] / run.sdram['all']:.0%}" for name in ("moving", "row", "idle")]
    return f"| {case.name} | {' | '.join(cells)} |"


def alone_row(case: Case, runs: list[tuple[Run, Run]]) -> str:
    """`runs` has the pairs with 1 and 8 warps, for each of LATENCIES."""
    cells = [f"{median(one.latencies):g}" for one, _ in runs]
    cells += [f"{many.each:.1f}" for _, many in runs]
    return f"| {case.name} | {' | '.join(cells)} |"


def bus_text(dark: Run, shown: Run) -> str:
    """How long memory takes, seen from the core, for single lines."""

    def text(run: Run) -> str:
        low, high = run.limits["read_latency_min"], run.limits["read_latency_max"]
        mean = run.limits["read_latency_sum"] / run.limits["read_requests"]
        return f"{low} to {high} cycles, {mean:.0f} on average"

    return (
        "One warp that loads a line at a time gets the answer to a request after\n"
        f"{text(dark)}. With the display: {text(shown)}.\n"
    )


def page(s: Study) -> str:
    dark = [s.unit[n, False] for n in range(len(CASES))]
    unit = [unit_row(case, dark[n], s.unit[n, True]) for n, case in enumerate(CASES)]
    shares = [shares_row(case, dark[n]) for n, case in enumerate(CASES)]
    lone = [
        alone_row(case, [(s.alone[n, 1, x], s.alone[n, WARPS, x]) for x in LATENCIES])
        for n, case in enumerate(CASES)
        if case.differs_alone
    ]
    line = next(n for n, case in enumerate(CASES) if case.name == SINGLE)
    unit[-1] += "\n\n" + bus_text(dark[line][0], s.unit[line, True][0]).rstrip()
    parts = [(UNIT_TEXT, unit), (SHARES_TEXT, shares), (ALONE_TEXT, lone)]
    return INTRO + "\n".join(text + "\n".join(rows) + "\n" for text, rows in parts)


def main() -> None:
    PAGE.write_text(page(study(list(range(len(CASES))))), encoding="utf-8", newline="\n")
    print(f"{len(CASES)} cases, saved as {PAGE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
