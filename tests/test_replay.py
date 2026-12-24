"""The core that estimates are made with, compared with the RTL and what was measured there."""

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest
from test_shader import needs_tools

from sim.asm import parse
from sim.core import KernelDescriptor
from sim.memory import Memory
from tb import cosim
from tools import bottlenecks, measure, study_limits
from tools.study_instructions import CORES, TARGET
from tools.trace.cost import CostAnalysis, load_costs
from tools.trace.reader import Trace, warp_key

BASE = 0x1000
# A line of 8 words for each warp
ADDRESSES = f"MOVI s0, {BASE}\nSHL.u32 v0, sr_tid_x, c_two\n"
LINES = range(1, 7)
PROGRAMS = {
    "arithmetic": "MOVI v0, 1\nADD.u32 v1, v0, c_one\nMOVI v1, 2\nMOVI v2, 3\nEXIT",
    "three registers": "ADD.i32 s1, c_one, c_one\nADD.i32 s2, c_one, c_one\nADD.i32 v1, c_one, s1\n"
    "FMA.i32 s4, s1, s1, s2, 0\nFMA.i32 v2, v1, v1, s1, 0\nFMA.i32 v3, v1, v1, v2, 0\nEXIT",
    "branches": "CMP.u32.lt p1, sr_lane_id, c_four\nSAVEXEC s1, p1\nNOP\nSETEXEC s1\nBRA .on\nNOP\n"
    ".on:\nMOVI s2, 3\n.loop:\nADD.u32 s2, s2, c_neg_one\nBRA.nz s2, .loop\nBAR\nEXIT",
    "loads": ADDRESSES
    + "".join(f"LD.b32.glob v{n}, [s0 + v0 + {256 * n}]\n" for n in LINES)
    + "ADD.u32 v7, v6, v5\nLD.b32.glob v1, [s0 + v0 + 256]\nLD.b32.glob s4, [s0 + sr_zero + 0]\n"
    "ADD.u32 v2, v1, s4\nEXIT",
    "stores": ADDRESSES
    + "".join(f"ST.b32.glob [s0 + v0 + {256 * n}], v0\nADD.u32 v2, v0, v0\n" for n in LINES)
    + "EXIT",
    # No gap for the store, so that the pipeline has to stop
    "hold": f"{ADDRESSES}ST.b32.glob [s0 + v0 + 0], v0\n" + "MUL.u32 v3, v0, v0\n" * 12 + "EXIT",
    "atomics": f"{ADDRESSES}ATOM_ADD.u32.glob v1, [s0 + v0 + 0], c_one\n"
    "ATOM_ADD.u32.glob s2, [s0 + sr_zero + 512], c_one\nADD.u32 v2, v1, s2\nEXIT",
    "LDS": "SHL.u32 v0, sr_tid_x, c_two\nST.b32.lds [v0 + sr_zero + 0], v0\nBAR\n"
    "LD.b32.lds v1, [v0 + sr_zero + 0]\nATOM_ADD.u32.lds v2, [v0 + sr_zero + 0], v1\n"
    "ADD.u32 v3, v2, v1\nEXIT",
}


@needs_tools
@pytest.mark.parametrize("name", PROGRAMS)
@pytest.mark.parametrize("lanes", CORES)
def test_every_beat_is_that_of_the_rtl(tmp_path, name, lanes):
    """With a memory that answers each request after one cycle, nothing is left to chance."""
    parameters, profile = CORES[lanes]
    costs = load_costs()[profile]
    for cost, value in {"memory": 31, "transfer": 1, "row": 0}.items():
        costs = costs.change(cost, value)
    for warps in (1, 3, 8):
        memory = Memory(size=2 * BASE)
        memory.write(memory.alloc(2048), bytes(2048))
        folder = tmp_path / str(warps)
        folder.mkdir()
        outcome = cosim.cosim(
            parse(PROGRAMS[name]).hex(),
            KernelDescriptor((8 * warps, 1), 8, lds_bytes=256),
            memory,
            folder,
            target=TARGET,
            parameters=parameters,
            times=True,
        )
        trace = Trace(folder / "rtl.jsonl")
        analysis = CostAnalysis(trace.program, costs, trace.header["kernel"])
        times = []
        for record in trace:
            at = record["cycles"]
            times.append((at["first"], at["last"] + 1, warp_key(record), record["pc"]))
        for record in sorted(trace, key=lambda r: r["cycles"]["first"]):
            analysis.add(record)
        found = analysis.estimate(schedule=True)
        assert [(i.start, i.end, i.key, i.pc) for i in found.schedule] == sorted(times)
        assert found.cycles == outcome.cycles


def table(page: Path, title: str) -> dict[str, dict[str, str]]:
    """The first table behind a heading: for each row, its cells by column."""
    text = page.read_text(encoding="utf-8").split(f"## {title}\n", 1)[1].split("\n## ")[0]
    lines = [line.split("|")[1:-1] for line in text.splitlines() if line[:1] == "|"]
    lines = [[cell.strip() for cell in line] for line in lines]
    header, _, *rows = lines
    return {row[0]: dict(zip(header, row, strict=True)) for row in rows}


def test_estimates_of_all_kernels():
    """DEC-085 allows 10%. The kernels run in the simulator only, and docs/ has their cycles on the
    RTL. The lattice shader is left out, because it takes long."""
    names = [name for name in measure.ALL if name != "shader-lattice"]
    with ProcessPoolExecutor(4) as pool:
        found = dict(zip(names, pool.map(measure.estimates, names), strict=True))
    measured = table(bottlenecks.PAGE, "Why the core is idle")
    checked = 0
    for name, [launches] in found.items():
        for n, estimate in enumerate(launches, 1):
            row = measured.get(f"{name}-{n}") or measured.get(name)
            if row:  # the page leaves out launches that repeat others
                cycles = int(row["Cycles"].replace(",", ""))
                assert estimate == pytest.approx(cycles, rel=0.03), f"{name}, launch {n}"
                checked += 1
    assert checked >= len(measured) - 1


@pytest.mark.parametrize(
    ("name", "column", "changes"),
    [
        ("sad", "Slots 8", {"slots": 8}),
        ("raster", "Slots 16", {"slots": 16}),
        ("bitonic", "Lines", {"whole_lines": 1}),
        ("histogram", "Atomic", {"atomic": 1}),
        ("sobel", "Entries 8", {"entries": 8}),
        ("shader-gradient", "Stores", {"store_waits": 0}),
    ],
)
def test_what_a_change_of_the_core_would_gain(name, column, changes):
    """The RTL was changed for docs/targets/ecp5/limits.md. The model was not made for that."""
    before, after = map(sum, measure.estimates(name, changes))
    measured = table(study_limits.PAGE, "One limit at a time")[name][column]
    gain = int(re.fullmatch(r"([+-]\d+)%", measured)[1])
    assert 100 * (after / before - 1) == pytest.approx(gain, abs=4)
