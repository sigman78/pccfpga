"""The core that estimates are made with, compared with the RTL and what was measured there."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import pytest
from test_shader import needs_tools

from sim.asm import parse
from sim.core import Core, KernelDescriptor
from sim.isa import load
from sim.memory import Memory
from sim.target import load_target
from tb import cosim
from tools import bottlenecks, measure, study_limits, study_memory
from tools.study_instructions import CORES, TARGET
from tools.trace.cost import CostAnalysis, load_costs
from tools.trace.reader import Program, Trace, warp_key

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
    # Results from memory that meet all kinds of writes (DEC-125)
    "kinds of registers": ADDRESSES
    + "".join(
        f"LD.b32.glob v{n}, [s0 + v0 + {256 * n}]\nLD.b32.glob s{n}, [s0 + sr_zero + {256 * n}]\n"
        + f"ADD.u32 s{n + 8}, s0, s0\nADD.u32 s{n + 16}, s0, s0\nCMP.u32.lt p{n}, v0, s0\n"
        + "ADD.f16 v7, c_f16_one, c_f16_one\nMUL.u32 v7, v0, v0\nNOP\n"
        for n in LINES
    )
    + "EXIT",
    "atomics": f"{ADDRESSES}ATOM_ADD.u32.glob v1, [s0 + v0 + 0], c_one\n"
    "ATOM_ADD.u32.glob s2, [s0 + sr_zero + 512], c_one\nADD.u32 v2, v1, s2\nEXIT",
    "LDS": "SHL.u32 v0, sr_tid_x, c_two\nST.b32.lds [v0 + sr_zero + 0], v0\nBAR\n"
    "LD.b32.lds v1, [v0 + sr_zero + 0]\nATOM_ADD.u32.lds v2, [v0 + sr_zero + 0], v1\n"
    "ADD.u32 v3, v2, v1\nEXIT",
    # In many words and in one, and then accesses that wait for the sums
    "LDS additions": f"{ADDRESSES}ST.b32.lds [v0 + sr_zero + 0], v0\nBAR\n"
    "LD.b32.glob s1, [s0 + sr_zero + 0]\n"
    "ATOM_ADD.u32.lds v2, [v0 + sr_zero + 0], c_one\n"
    "ATOM_ADD.u32.lds v3, [sr_zero + sr_zero + 0], v0\n"
    "ATOM_ADD.u32.glob v4, [s0 + v0 + 512], c_one\n"
    "ATOM_ADD.u32.lds s2, [sr_zero + sr_zero + 0], c_one\n"
    "ADD.u32 v4, v4, v3\n"
    "ATOM_ADD.u32.lds sr_zero, [v0 + sr_zero + 0], v2\n"
    "LD.b32.glob v5, [s0 + v0 + 0]\nBAR\n"
    "LD.b32.lds v5, [v0 + sr_zero + 0]\n"
    "ATOM_ADD.u32.lds v2, [v0 + sr_zero + 0], c_one\nBAR\n"
    "ST.b32.lds [v0 + sr_zero + 0], v2\n"
    "ATOM_ADD.u32.lds v2, [v0 + sr_zero + 0], c_one\nEXIT",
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
    RTL. The lattice shader is left out, because it takes long.

    The worst is launch 3 of mesh, with 4.1%: how its misses overlap is not in the model.
    """
    names = [name for name in measure.STUDIED if name != "lattice.hand"]
    with ProcessPoolExecutor(4) as pool:
        found = dict(zip(names, pool.map(measure.estimates, names), strict=True))
    measured = table(bottlenecks.PAGE, "Why the core is idle")
    checked = 0
    for name, [launches] in found.items():
        for n, estimate in enumerate(launches, 1):
            row = measured.get(f"{name}-{n}") or measured.get(name)
            if row:  # the page leaves out launches that repeat others
                cycles = int(row["Cycles"].replace(",", ""))
                assert estimate == pytest.approx(cycles, rel=0.05), f"{name}, launch {n}"
                checked += 1
    assert checked >= len(measured) - 1


LATER = {n: dict.fromkeys(("alu", "multiply", "f16", "sfu"), 10 + n) for n in (1, 2)}
RELAXED = {
    "Slots 4": {"slots": 4},
    "Slots 16": {"slots": 16},
    "Lines": {"whole_lines": 1},
    "Atomic": {"atomic": 1},
    "Gaps": {"store_waits": 1},
    "Entries 8": {"entries": 8},
    "SDRAM": {"transfer": 0.77, "row": 2.5, "memory": 42},
    "1 later": LATER[1],
    "2 later": LATER[2],
    "Slots 4, gaps": {"slots": 4, "store_waits": 1},
    "Slots 16, lines": {"slots": 16, "whole_lines": 1},
    "Lines, atomic": {"whole_lines": 1, "atomic": 1},
}


def test_what_changes_of_the_core_would_gain():
    """The RTL was changed for docs/targets/ecp5/limits.md. The model was not made for that."""
    single = table(study_limits.PAGE, "One limit at a time")
    several = table(study_limits.PAGE, "Several at once")
    names = [name for name in measure.STUDIED if name in single]
    changes = [[change] * len(names) for change in RELAXED.values()]
    with ProcessPoolExecutor(8) as pool:
        found = list(pool.map(measure.estimates, names, *changes))
    misses = {}
    for name, (before, *after) in zip(names, found, strict=True):
        for column, cycles in zip(RELAXED, after, strict=True):
            gain = (single[name] | several[name])[column].replace("-%", "-")
            measured = 0 if gain == "-" else int(gain.removesuffix("%"))
            misses[name, column] = abs(100 * (sum(cycles) / sum(before) - 1) - measured)
    assert len(misses) == 23 * len(RELAXED)
    assert mean(misses.values()) < 1
    # The worst one is a faster ATOM_ADD in `histogram`: the model says -27%, and the RTL -18%.
    assert max(misses.values()) < 9, max(misses, key=misses.get)


def cycles_of_each(number: int) -> float:
    """Cycles from one access to the next, for 8 warps that do nothing else."""
    case = study_memory.CASES[number]
    words, kernel, size, rounds, start = study_memory.launch(
        case, 8, study_memory.UNIT_ACCESSES, BASE
    )
    memory = Memory(size=BASE + size)
    memory.write(memory.alloc(size), bytes(size))
    target = load_target(TARGET)
    costs = load_costs()[measure.PROFILE]
    analysis = CostAnalysis(Program(words, target), costs, asdict(kernel))
    Core(words, kernel, memory, trace=analysis.add, target=target).run()
    isa = load()
    accesses = {pc for pc, word in enumerate(words) if isa.decode(word).name in study_memory.MEMORY}
    schedule = analysis.estimate(schedule=True).schedule
    times = sorted(i.start for i in schedule if i.pc >= start and i.pc in accesses)
    # As in study_memory: without the first rounds and the end
    skip = len(times) // (8 if case.step else max(2, min(rounds, 8)))
    steady = times[skip : len(times) - len(times) // 8]
    return (steady[-1] - steady[0]) / (len(steady) - 1)


def test_accesses_with_the_sdram():
    """The kernels rarely wait for the SDRAM alone, but these loops do."""
    measured = table(study_memory.PAGE, "With the SDRAM")
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(cycles_of_each, range(len(study_memory.CASES))))
    for case, cycles in zip(study_memory.CASES, found, strict=True):
        # If the SDRAM has no pause at all, the model is up to 7% off
        waits = "miss" in case.name or case.name.startswith("`ST.glob` 8 lanes")
        each = float(measured[case.name]["Each"])  # rounded
        assert cycles == pytest.approx(each, rel=0.08 if waits else 0.01, abs=0.11), case.name
