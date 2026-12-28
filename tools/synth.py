"""Synthesize, place and route the core for the ULX3S, and report its size and clock.

Usage: python -m tools.synth [--seeds N] [--mhz F] [--set NAME=VALUE ...] [--name NAME]

The core sits between registers (synth/ulx3s_top.sv), so the clock is that of the core alone. The
result depends on the seed of the placement, so several run side by side. Writes `report.md` and
`report.json` to `build/synth/<name>/`, next to the logs.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

from tools import toolchain

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "synth"
TARGET = "ecp5_85f"  # the board has this one
TOP = "ulx3s_top"
BOARD = ["--85k", "--package", "CABGA381", "--speed", "6"]  # DEC-074
PACKAGES = ["isa_pkg.sv", "target_pkg.sv", "sfu_pkg.sv", "core_pkg.sv"]
# The registers behind these wires are equal copies and must stay so: one for each lane, and those
# of the counters (`early`), which may be far away from the scoreboard (`is_memory`).
KEEP_COPIES = (
    "setattr -set keep 1 w:*lane_instr w:*lane_decoded w:*lane_pick w:*is_odd "
    "w:*is_memory w:*early %u %u %u %u %u "
    "%ci1 c:* %i; "
)
LIMIT = 1800  # seconds for a placement, twice what most need. The router sometimes never ends.
CELLS = {
    "TRELLIS_COMB": "LUTs, with those for carries and LUT memory",
    "TRELLIS_FF": "Flip-flops",
    "DP16KD": "Block RAMs",
    "MULT18X18D": "Multipliers",
}


@dataclass
class SlowPath:
    """The slowest path of one run."""

    start: str
    end: str
    logic_ns: float
    routing_ns: float


@dataclass
class Run:
    seed: int
    mhz: float
    path: SlowPath


@dataclass
class Report:
    name: str
    parameters: dict[str, int]
    goal_mhz: float
    cells: dict[str, int]
    available: dict[str, int]
    runs: list[Run]

    def markdown(self) -> str:
        clocks = [run.mhz for run in self.runs]
        settings = ", ".join(f"`{k} = {v}`" for k, v in self.parameters.items()) or "the defaults"
        lines = [
            f"# Synthesis of `gpu_core`: {self.name}",
            "",
            f"Target `{TARGET}` on the ULX3S (LFE5U-85F, speed grade 6), with {settings}. "
            "The core is between registers, which are not counted, and without its commit port.",
            "",
            f"**Clock:** {min(clocks):.1f} to {max(clocks):.1f} MHz over {len(clocks)} seeds, "
            f"median {median(clocks):.1f} MHz. The tools aimed for {self.goal_mhz:g} MHz.",
            "",
            "| Resource | Used | Available |",
            "| :--- | ---: | ---: |",
            *(f"| {CELLS[c]} | {n:,} | {self.available[c]:,} |" for c, n in self.cells.items()),
            "",
            "| Seed | MHz | Slowest path | Logic | Routing |",
            "| ---: | ---: | :--- | ---: | ---: |",
        ]
        for r in self.runs:
            ends = f"`{r.path.start}` to `{r.path.end}`"
            times = f"{r.path.logic_ns:.1f} ns | {r.path.routing_ns:.1f} ns"
            lines.append(f"| {r.seed} | {r.mhz:.1f} | {ends} | {times} |")
        return "\n".join(lines) + "\n"


def run_tool(log: Path, tool: str, *args: str | Path, timeout: float | None = None) -> None:
    """Run a tool in the folder of its log."""
    result = toolchain.run(tool, *args, cwd=log.parent, timeout=timeout)
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-15:])
        raise toolchain.ToolError(f"{tool} failed, see {log}:\n{tail}")


def synthesize(folder: Path, parameters: dict[str, int]) -> None:
    """Write the netlist `netlist.json` of the core on the board."""
    design = sorted(p.name for p in (ROOT / "rtl").glob("*.sv") if p.name not in PACKAGES)
    names = [*PACKAGES, *design]
    for name in names:  # relative names, because `read_slang` cannot read quoted ones
        shutil.copy(ROOT / "rtl" / name, folder)
    shutil.copy(ROOT / "synth" / f"{TOP}.sv", folder)
    values = {"TARGET": f"target_pkg::{TARGET.upper()}"} | parameters
    options = " ".join(f"-G {name}={value}" for name, value in values.items())
    script = f"read_slang --top {TOP} {options} {' '.join(names)} {TOP}.sv; {KEEP_COPIES}"
    script += f"synth_ecp5 -abc9 -top {TOP} -json netlist.json"
    run_tool(folder / "yosys.log", "yosys", "-p", script)


def wrapper_cells(netlist: dict) -> dict[str, int]:
    """LUTs and flip-flops around the core, which do not belong to its size."""
    cells = netlist["modules"][TOP]["cells"]
    outside = [cell["type"] for name, cell in cells.items() if not name.startswith("core.")]
    return {"TRELLIS_COMB": outside.count("LUT4"), "TRELLIS_FF": outside.count("TRELLIS_FF")}


def location(name: str) -> str:
    """The register or memory in the source that a cell of the netlist comes from."""
    name = re.sub(r"^core\.", "", name)
    return re.split(r"_(?:TRELLIS|LUT4|CCU2C|PFUMX|L6MUX21|DP16KD|MULT18X18D)|\.0\.\d", name)[0]


def place(folder: Path, seed: int, mhz: float) -> tuple[Run, dict] | None:
    """Place and route once. Returns None if it took too long."""
    result = folder / f"seed{seed}.json"
    try:
        run_tool(
            folder / f"seed{seed}.log",
            "nextpnr-ecp5",
            *BOARD,
            *("--json", "netlist.json", "--lpf", ROOT / "synth" / "ulx3s.lpf", "--freq", str(mhz)),
            *("--timing-allow-fail", "--seed", str(seed), "--report", result.name),
            timeout=LIMIT,
        )
    except subprocess.TimeoutExpired:
        return None
    data = json.loads(result.read_text(encoding="utf-8"))
    (clock,) = data["fmax"].values()
    path = next(p for p in data["critical_paths"] if p["from"] == p["to"])["path"]
    delays = {"logic": 0.0, "routing": 0.0}
    for step in path:
        delays["routing" if step["type"] == "routing" else "logic"] += step["delay"]
    ends = location(path[0]["from"]["cell"]), location(path[-1]["to"]["cell"])
    slowest = SlowPath(*ends, round(delays["logic"], 2), round(delays["routing"], 2))
    return Run(seed, round(clock["achieved"], 1), slowest), data["utilization"]


def measure(name: str, parameters: dict[str, int], seeds: Sequence[int], mhz: float) -> Report:
    folder = BUILD / name
    folder.mkdir(parents=True, exist_ok=True)
    synthesize(folder, parameters)
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        placed = pool.map(lambda seed: place(folder, seed, mhz), seeds)
        results = [result for result in placed if result]
    if not results:
        raise toolchain.ToolError(f"no placement was done after {LIMIT} s")
    used = results[0][1]
    wrapper = wrapper_cells(json.loads((folder / "netlist.json").read_text(encoding="utf-8")))
    cells = {cell: used[cell]["used"] - wrapper.get(cell, 0) for cell in CELLS}
    available = {cell: used[cell]["available"] for cell in CELLS}
    report = Report(name, parameters, mhz, cells, available, [run for run, _ in results])
    (folder / "report.md").write_text(report.markdown(), encoding="utf-8", newline="\n")
    text = json.dumps(asdict(report), indent=2) + "\n"
    (folder / "report.json").write_text(text, encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--seeds", type=int, default=8, help="number of placements (default 8)")
    parser.add_argument("--mhz", type=float, default=75, help="clock to aim for (default 75)")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", dest="values")
    parser.add_argument("--name", default=TARGET, help=f"folder in build/synth/ ({TARGET})")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # ty: ignore[unresolved-attribute]
    parameters = {name: int(value) for name, value in (v.split("=") for v in args.values)}
    try:
        report = measure(args.name, parameters, range(1, args.seeds + 1), args.mhz)
    except toolchain.ToolError as e:
        sys.exit(str(e))
    print(report.markdown())
    print(f"written to {BUILD / args.name}")


if __name__ == "__main__":
    main()
