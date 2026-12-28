"""Build the shader unit for the ULX3S, check its clocks, and load it into the board.

Usage: python -m tools.bitstream [--mhz F] [--lanes N] [--scale N] [--seeds M] [--need N]
                                 [--check | --load]

Several placements run side by side, and the one with the most room on its tightest clock becomes
`build/shader/<name>/shader.bit`. If none reaches every clock, the build fails: choose a lower
`--mhz`. Only the core has this clock; memory runs at 100 MHz (`--memory`) and the display at 25.
`report.md` and `report.json` next to it have the results of all placements.

`--check` makes no bitstream. It asks whether the design is fast enough or was only lucky: of M
placements, at least N must reach every clock, or the command fails. A placement that does not end
counts as one that fails.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import median

from sim.target import load_target
from tools import toolchain
from tools.synth import BOARD, CELLS, KEEP_COPIES, LIMIT, PACKAGES, ROOT, TARGET, location, run_tool

BUILD = ROOT / "build" / "shader"
TOP = "ulx3s_shader"
LANES = load_target(TARGET).phys_lanes
# The placer looks at slow paths this much more than at the length of all wires. The default is 10
# (docs/targets/ecp5/README.md).
TIMING_WEIGHT = 30


def pll(mhz: float) -> tuple[int, int, int, int]:
    """Dividers (reference, feedback, second output, output) for the clock that is closest to `mhz`.

    The limits are those of the datasheet: 10 MHz or more at the phase detector, and 400 to 800 MHz
    for the oscillator. A fast oscillator has less jitter. The feedback is close to 100 MHz.
    """
    choices = []
    for reference, feedback, second in product((1, 2), range(1, 33), range(1, 33)):
        oscillator = Fraction(25 * feedback * second, reference)
        if not 400 <= oscillator <= 800:
            continue
        output = max(1, round(oscillator / Fraction(mhz)))
        rank = abs(oscillator / output - Fraction(mhz)), -oscillator, abs(oscillator / second - 100)
        choices.append((*rank, reference, feedback, second, output))
    return min(choices)[3:]


def frequency(dividers: tuple[int, int, int, int]) -> Fraction:
    reference, feedback, second, output = dividers
    return Fraction(25_000_000 * feedback * second, reference * output)


def synthesize(folder: Path, parameters: dict[str, int]) -> None:
    files = [ROOT / "rtl" / name for name in PACKAGES]
    files += sorted(set((ROOT / "rtl").glob("*.sv")) - set(files))
    for part in ("rtl/pvrfpga", "rtl/shader"):
        files += sorted((ROOT / part).glob("*.sv"))
    board = ("pll_sys", "pll_core", "sdram_pads", "gpdi_out", "f16_product", TOP)
    files = [path for path in files if path.stem not in board]  # has a version for the ECP5
    files += [ROOT / "synth" / f"{name}.sv" for name in board]
    for path in files:  # relative names, because `read_slang` cannot read quoted ones
        shutil.copy(path, folder)
    shutil.copy(toolchain.SUITE / "share" / "yosys" / "ecp5" / "cells_bb.v", folder)
    names = " ".join([*(path.name for path in files), "cells_bb.v"])
    values = {"TARGET": f"target_pkg::{TARGET.upper()}"} | parameters
    options = " ".join(f"-G {name}={value}" for name, value in values.items())
    script = f"read_slang --top {TOP} {options} {names}; {KEEP_COPIES}"
    script += f"synth_ecp5 -abc9 -top {TOP} -json netlist.json"
    run_tool(folder / "yosys.log", "yosys", "-p", script)


def place(folder: Path, seed: int, paths: bool = False) -> dict | None:
    """Place and route once. Returns the report, or None if it took too long.

    With `paths`, its file also has the time at which each signal arrives.
    """
    report = folder / f"seed{seed}.json"
    report.unlink(missing_ok=True)
    try:
        run_tool(
            folder / f"seed{seed}.log",
            "nextpnr-ecp5",
            *BOARD,
            *("--json", "netlist.json", "--lpf", ROOT / "synth" / f"{TOP}.lpf"),
            *("--pre-place", ROOT / "synth" / "floorplan.py"),
            *("--seed", str(seed), "--timing-allow-fail"),
            *("--placer-heap-timingweight", str(TIMING_WEIGHT)),
            *("--textcfg", f"seed{seed}.config", "--report", report.name),
            *(["--detailed-timing-report"] if paths else []),
            timeout=LIMIT,
        )
    except subprocess.TimeoutExpired:
        return None
    return json.loads(report.read_text(encoding="utf-8"))


# For each clock of the SDRAM in MHz. Both phases are near the middle of those that work on the
# board (synth/sdram_pads.sv): 126 to 342 degrees at 100 MHz, and 67.5 to 315 at 125 MHz.
MEMORY = {
    100: {"MEMORY_DIV": 5, "MEMORY_PHASE": 234},
    125: {"MEMORY_DIV": 4, "MEMORY_PHASE": 180},
}
CLOCKS = {"clk_sys": "memory", "clk_shift": "display x5", "clk": "core"}


def clocks_of(report: dict) -> dict[str, tuple[float, float]]:
    """Clock reached and wanted, in MHz. The core and the pixels both have a net named `clk`."""
    found = {}
    for net, clock in report["fmax"].items():
        name = CLOCKS.get(net.split(".")[-1].removeprefix("$glbnet$"), net)
        if name == "core" and clock["constraint"] < 26:
            name = "pixels"
        found[name] = clock["achieved"], clock["constraint"]
    return found


def required(core_hz: float, memory_mhz: float = 100.0) -> dict[str, float]:
    """The clocks of the hardware in MHz: those of synth/pll_sys.sv, and that of the core."""
    return {"core": core_hz / 1e6, "memory": memory_mhz, "display x5": 125.0, "pixels": 25.0}


def failures(report: dict, wanted: dict[str, float]) -> list[str]:
    """Why a placement does not work. A clock without the right goal would pass unseen."""
    clocks, found = clocks_of(report), []
    for name, mhz in wanted.items():
        if name not in clocks:
            found.append(f"no result for the clock {name}")
            continue
        reached, goal = clocks[name]
        if goal < mhz * 0.999:  # the tools round the periods
            found.append(f"{name} was placed for {goal:.1f} MHz and not for {mhz:.1f}")
        if reached < mhz:
            found.append(f"{name} reaches {reached:.1f} of {mhz:.1f} MHz")
    return found


def verdict(placements: list[dict], seeds: int, need: int) -> tuple[bool, str]:
    """Whether at least `need` of `seeds` placements reach every clock, and a sentence about it."""
    good = sum(not run["failures"] for run in placements)
    text = f"{good} of {seeds} placements reach every clock, {need} must"
    if placements:
        core = [run["clocks"]["core"][0] for run in placements if "core" in run["clocks"]]
        text += f"; core {min(core):.1f} / {median(core):.1f} / {max(core):.1f} MHz" if core else ""
    if len(placements) < seeds:
        text += f"; {seeds - len(placements)} did not end"
    return good >= need, f"{'PASS' if good >= need else 'FAIL'}: {text}"


def slowest_path(report: dict) -> str:
    """Start and end of the slowest path inside the core."""
    paths = [p for p in report["critical_paths"] if p["from"] == p["to"] and "core" in p["from"]]
    if not paths:
        return "none"
    path = paths[0]["path"]
    return f"{location(path[0]['from']['cell'])} to {location(path[-1]['to']['cell'])}"


def margin(report: dict) -> float:
    """How much faster than wanted the tightest clock is, as a factor."""
    return min(reached / wanted for reached, wanted in clocks_of(report).values())


def markdown(title: str, data: dict) -> str:
    names = list(data["placements"][0]["clocks"])
    lines = [f"# {title}", "", data["verdict"], ""]
    if data["seed"]:
        lines[2] += f". The best placement is that of seed {data['seed']}."
    lines += ["| Resource | Used |", "| :--- | ---: |"]
    lines += [f"| {name} | {count:,} |" for name, count in data["cells"].items()]
    lines += ["", f"| Seed | {' | '.join(names)} | Slowest path of the core |"]
    lines += [f"| ---: |{' ---: |' * len(names)} :--- |"]
    for run in data["placements"]:
        clocks = " | ".join(f"{run['clocks'][name][0]:.1f}" for name in names)
        lines.append(f"| {run['seed']} | {clocks} | `{run['path']}` |")
    wanted = " | ".join(f"{data['placements'][0]['clocks'][name][1]:.1f}" for name in names)
    lines.append(f"| wanted | {wanted} | |")
    return "\n".join(lines) + "\n"


def build(
    name: str,
    mhz: float,
    lanes: int,
    scale: int,
    seeds: int,
    need: int,
    check: bool = False,
    count: int = 1,
    cores: int = 2,
    paths: bool = False,
    memory: int = 100,
    cas: int = 2,
    jobs: int | None = None,
) -> tuple[bool, Path | None]:
    """Whether enough placements reach every clock, and the bitstream of the best one."""
    folder = BUILD / name
    folder.mkdir(parents=True, exist_ok=True)
    dividers = pll(mhz)
    clock = frequency(dividers)
    print(f"core at {float(clock) / 1e6:.2f} MHz with {cores} x {lanes} lanes", flush=True)
    parameters = {"PHYS_LANES": lanes, "SCALE": scale, "CORE_HZ": round(clock)}
    parameters |= {"COUNTERS": count, "CORES": cores}
    parameters |= MEMORY[memory] | {"MEMORY_CAS": cas}
    names = ("PLL_REFERENCE", "PLL_FEEDBACK", "PLL_SECOND", "PLL_OUTPUT")
    synthesize(folder, parameters | dict(zip(names, dividers, strict=True)))
    wanted = required(float(clock), memory)
    placements: list[dict] = []
    best: tuple[float, int] | None = None
    used: dict[str, int] = {}
    with ThreadPoolExecutor(jobs or min(seeds, max(1, (os.cpu_count() or 2) // 2))) as pool:
        reports = pool.map(lambda seed: (seed, place(folder, seed, paths)), range(1, seeds + 1))
        for seed, report in reports:
            if report is None:
                print(f"seed {seed}: stopped after {LIMIT} s", flush=True)
                continue
            clocks, path = clocks_of(report), slowest_path(report)
            text = ", ".join(f"{n} {reached:.1f}" for n, (reached, _) in clocks.items())
            print(f"seed {seed}: {text} MHz; {path}", flush=True)
            wrong = failures(report, wanted)
            if wrong:
                print(f"seed {seed} fails: {', '.join(wrong)}", flush=True)
            placements.append({"seed": seed, "clocks": clocks, "path": path, "failures": wrong})
            used = {CELLS[cell]: report["utilization"][cell]["used"] for cell in CELLS}
            if not wrong and (best is None or margin(report) > best[0]):
                best = margin(report), seed
    passed, text = verdict(placements, seeds, need)
    print(text)
    if not placements:
        return False, None
    data = {
        "core_hz": round(clock),
        "lanes": lanes,
        "cores": cores,
        "scale": scale,
        "verdict": text,
        "seed": best and best[1],
        "cells": used,
        "placements": placements,
    }
    title = f"Shader unit `{name}`: {cores} x {lanes} lanes at {float(clock) / 1e6:.2f} MHz"
    (folder / "report.md").write_text(markdown(title, data), encoding="utf-8", newline="\n")
    text = json.dumps(data, indent=1) + "\n"
    (folder / "report.json").write_text(text, encoding="utf-8", newline="\n")
    if best is None or check:
        return passed, None
    print(", ".join(f"{name}: {count:,}" for name, count in used.items()))
    bitstream = folder / "shader.bit"
    config = f"seed{best[1]}.config"
    run_tool(folder / "ecppack.log", "ecppack", "--compress", config, bitstream.name)
    print(f"seed {best[1]} is in {bitstream}")
    return passed, bitstream


def load(bitstream: Path) -> None:
    """Load a bitstream into the FPGA, not into its flash memory."""
    result = toolchain.run("openFPGALoader", "-b", "ulx3s", bitstream, capture_output=False)
    if result.returncode:
        raise toolchain.ToolError("the board does not take the bitstream")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--mhz", type=float, default=80, help="clock of the core (default 80)")
    parser.add_argument("--lanes", type=int, default=LANES, choices=(2, 4))
    parser.add_argument("--cores", type=int, default=2, choices=(1, 2), help="default 2")
    parser.add_argument("--scale", type=int, default=2, choices=(1, 2), help="1: 640 x 480 pixels")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-counters", action="store_true", help="leave out the counters")
    group.add_argument("--refetched", action="store_true", help="count refetched lines as well")
    parser.add_argument("--seeds", type=int, default=8, help="number of placements (default 8)")
    parser.add_argument("--need", type=int, help="that must reach every clock (default: 3 of 4)")
    parser.add_argument("--check", action="store_true", help="only see whether enough of them do")
    parser.add_argument("--memory", type=int, default=100, choices=MEMORY, help="its clock in MHz")
    parser.add_argument("--cas", type=int, default=2, choices=(2, 3), help="latency of the SDRAM")
    parser.add_argument("--jobs", type=int, help="placements at a time, of about 2 GB each")
    parser.add_argument("--paths", action="store_true", help="save the time of every signal")
    parser.add_argument("--name", default="default", help="folder in build/shader/")
    parser.add_argument("--load", action="store_true", help="load it into the board as well")
    args = parser.parse_args()
    need = -(-3 * args.seeds // 4) if args.need is None else args.need
    if not 1 <= need <= args.seeds:
        parser.error("--need must be from 1 to the number of --seeds")
    if args.check and args.load:
        parser.error("--check makes no bitstream that --load could take")
    try:
        options = (args.name, args.mhz, args.lanes, args.scale, args.seeds, need, args.check)
        count = 0 if args.no_counters else 2 if args.refetched else 1
        passed, bitstream = build(
            *options, count, args.cores, args.paths, args.memory, args.cas, args.jobs
        )
        if args.check:
            sys.exit(not passed)
        if bitstream is None:
            sys.exit("no placement is fast enough; try a lower --mhz or more --seeds")
        if args.load:
            load(bitstream)
    except toolchain.ToolError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
