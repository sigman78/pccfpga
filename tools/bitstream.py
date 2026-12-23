"""Build the shader unit for the ULX3S, and load it into the board.

Usage: python -m tools.bitstream [--mhz F] [--lanes N] [--scale N] [--seeds N] [--load]

Several placements run side by side, and the one with the most room on its tightest clock becomes
`build/shader/<name>/shader.bit`. If none reaches every clock, the build fails: choose a lower
`--mhz`. Only the core has this clock; memory runs at 100 MHz and the display at 25. `report.md` and
`report.json` next to it have the results of all placements.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from tools import toolchain
from tools.synth import BOARD, CELLS, KEEP_COPIES, LIMIT, PACKAGES, ROOT, TARGET, location, run_tool

BUILD = ROOT / "build" / "shader"
TOP = "ulx3s_shader"


def pll(mhz: float) -> tuple[int, int, int]:
    """Dividers (reference, feedback, output) for the clock that is closest to `mhz`."""
    choices = [
        (abs(25 * feedback / reference - mhz), reference, feedback, output)
        for reference in range(1, 9)
        for feedback in range(1, 41)
        for output in range(2, 33)
        if 550 <= 25 * feedback / reference * output <= 650
    ]
    return min(choices)[1:]


def frequency(dividers: tuple[int, int, int]) -> Fraction:
    return Fraction(25_000_000 * dividers[1], dividers[0])


def synthesize(folder: Path, parameters: dict[str, int]) -> None:
    files = [ROOT / "rtl" / name for name in PACKAGES]
    files += sorted(set((ROOT / "rtl").glob("*.sv")) - set(files))
    for part in ("rtl/pvrfpga", "rtl/shader"):
        files += sorted((ROOT / part).glob("*.sv"))
    board = ("pll_sys", "pll_core", "sdram_pads", "gpdi_out", TOP)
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


def place(folder: Path, seed: int) -> dict | None:
    """Place and route once. Returns the report, or None if it took too long."""
    report = folder / f"seed{seed}.json"
    report.unlink(missing_ok=True)
    try:
        run_tool(
            folder / f"seed{seed}.log",
            "nextpnr-ecp5",
            *BOARD,
            *("--json", "netlist.json", "--lpf", ROOT / "synth" / f"{TOP}.lpf"),
            *("--seed", str(seed), "--timing-allow-fail"),
            *("--textcfg", f"seed{seed}.config", "--report", report.name),
            timeout=LIMIT,
        )
    except subprocess.TimeoutExpired:
        return None
    return json.loads(report.read_text(encoding="utf-8"))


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
    lines = [f"# {title}", "", f"The bitstream is from seed {data['seed']}.", ""]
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


def build(name: str, mhz: float, lanes: int, scale: int, seeds: int) -> Path | None:
    folder = BUILD / name
    folder.mkdir(parents=True, exist_ok=True)
    dividers = pll(mhz)
    clock = frequency(dividers)
    print(f"core at {float(clock) / 1e6:.2f} MHz with {lanes} lanes", flush=True)
    parameters = {"PHYS_LANES": lanes, "SCALE": scale, "CORE_HZ": round(clock)}
    names = ("PLL_REFERENCE", "PLL_FEEDBACK", "PLL_OUTPUT")
    synthesize(folder, parameters | dict(zip(names, dividers, strict=True)))
    placements: list[dict] = []
    best: tuple[float, int] | None = None
    used: dict[str, int] = {}
    with ThreadPoolExecutor(min(seeds, max(1, (os.cpu_count() or 2) // 2))) as pool:
        reports = pool.map(lambda seed: (seed, place(folder, seed)), range(1, seeds + 1))
        for seed, report in reports:
            if report is None:
                print(f"seed {seed}: stopped after {LIMIT} s", flush=True)
                continue
            clocks, path = clocks_of(report), slowest_path(report)
            text = ", ".join(f"{n} {reached:.1f}" for n, (reached, _) in clocks.items())
            print(f"seed {seed}: {text} MHz; {path}", flush=True)
            placements.append({"seed": seed, "clocks": clocks, "path": path})
            used = {CELLS[cell]: report["utilization"][cell]["used"] for cell in CELLS}
            if margin(report) >= 1 and (best is None or margin(report) > best[0]):
                best = margin(report), seed
    if not placements:
        return None
    data = {
        "core_hz": round(clock),
        "lanes": lanes,
        "scale": scale,
        "seed": best and best[1],
        "cells": used,
        "placements": placements,
    }
    title = f"Shader unit `{name}`: {lanes} lanes at {float(clock) / 1e6:.2f} MHz"
    (folder / "report.md").write_text(markdown(title, data), encoding="utf-8", newline="\n")
    text = json.dumps(data, indent=1) + "\n"
    (folder / "report.json").write_text(text, encoding="utf-8", newline="\n")
    if best is None:
        return None
    print(", ".join(f"{name}: {count:,}" for name, count in used.items()))
    bitstream = folder / "shader.bit"
    config = f"seed{best[1]}.config"
    run_tool(folder / "ecppack.log", "ecppack", "--compress", config, bitstream.name)
    print(f"seed {best[1]} is in {bitstream}")
    return bitstream


def load(bitstream: Path) -> None:
    """Load a bitstream into the FPGA, not into its flash memory."""
    result = toolchain.run("openFPGALoader", "-b", "ulx3s", bitstream, capture_output=False)
    if result.returncode:
        raise toolchain.ToolError("the board does not take the bitstream")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--mhz", type=float, default=75, help="clock of the core (default 75)")
    parser.add_argument("--lanes", type=int, default=4, choices=(2, 4))
    parser.add_argument("--scale", type=int, default=2, choices=(1, 2), help="1: 640 x 480 pixels")
    parser.add_argument("--seeds", type=int, default=8, help="number of placements (default 8)")
    parser.add_argument("--name", default="default", help="folder in build/shader/")
    parser.add_argument("--load", action="store_true", help="load it into the board as well")
    args = parser.parse_args()
    try:
        bitstream = build(args.name, args.mhz, args.lanes, args.scale, args.seeds)
        if bitstream is None:
            sys.exit("no placement is fast enough; try a lower --mhz or more --seeds")
        if args.load:
            load(bitstream)
    except toolchain.ToolError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
