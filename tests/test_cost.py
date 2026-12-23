"""Trace estimates and memory analysis (SIM-014), and the ISA usage report."""

import copy
from collections import Counter
from dataclasses import replace

import pytest
import yaml
from test_trace import BASE, record_run

from sim.isa import SpecError, load
from sim.target import load_targets, read_spec
from tools import usage
from tools.trace.__main__ import main
from tools.trace.cost import COSTS_PATH, CostAnalysis, CostModel, load_costs, parse_costs
from tools.trace.memory import LineCache, MemoryAnalysis, pattern
from tools.trace.reader import Trace

# The arithmetic in these tests uses these numbers, whatever spec/costs.yaml says.
OCCUPANCY = {"scalar": 1, "third_vgpr": 1, "iterations": 4}
LATENCY = {"alu": 2, "multiply": 5, "f16": 4, "sfu": 6, "lds": 3, "const": 3, "l1_hit": 4}
LATENCY |= {"memory": 30, "branch": 3, "exec": 2, "barrier": 2}


def fixed(name="ecp5_85f"):
    """Costs of a target, also of those that have no profile."""
    return replace(
        load_costs()["ecp5_85f"],
        name=name,
        target=load_targets()[name],
        occupancy=OCCUPANCY,
        latency=LATENCY,
    )


def estimate(tmp_path, source, profile="ecp5_85f", costs=None, **options):
    path = tmp_path / "run.jsonl"
    record_run(path, source, **options)
    trace = Trace(path)
    analysis = CostAnalysis(trace.program, costs or fixed(profile), trace.header["kernel"])
    for record in trace:
        analysis.add(record)
    return analysis.estimate()


@pytest.mark.parametrize(
    ("source", "block", "cycles", "waits"),
    [
        # MOVI 0-1, its result after 2 more, ADD 3-4, EXIT 4-5
        ("MOVI s0, 1\nADD.u32 s1, s0, c_one\nEXIT", (8, 1), 5, {"alu": 2}),
        # MOVI 0-4, ADD 6-10, EXIT 10-11
        ("MOVI v0, 1\nADD.u32 v1, v0, c_one\nEXIT", (8, 1), 11, {"alu": 2}),
        # A second warp fills the gap: 4 vector instructions of 4 beats, and 2 EXIT
        ("MOVI v0, 1\nADD.u32 v1, v0, c_one\nEXIT", (16, 1), 18, {}),
        # The two do not depend on each other
        ("MOVI v0, 1\nMOVI v1, 2\nEXIT", (8, 1), 9, {}),
        # MOVI overwrites v0 without reading it, and so does not wait: 3 of 4 beats and EXIT
        ("MOVI v0, 1\nMOVI v0, 2\nMOVI v0, 3\nEXIT", (8, 1), 13, {}),
        # LD 3-4 is done at 42. MOVI 4-5 is faster, but its result waits its turn: ADD 42-43
        (
            f"MOVI s0, {BASE}\nLD.b32.glob s1, [s0 + sr_zero + 0]\nMOVI s1, 1\n"
            "ADD.u32 s2, s1, c_one\nEXIT",
            (8, 1),
            44,
            {"alu": 2, "memory": 37},
        ),
        # BRA 0-1, then 3 cycles
        ("BRA .on\n.on:\nEXIT", (8, 1), 5, {"branch": 3}),
        # CMP 0-4, SAVEXEC 6-7, NOP after 2 more 9-10, SETEXEC 10-11, EXIT 13-14
        (
            "CMP.u32.lt p1, sr_lane_id, c_four\nSAVEXEC s0, p1\nNOP\nSETEXEC s0\nEXIT",
            (8, 1),
            14,
            {"alu": 2, "exec": 4},
        ),
        # Warp 0 waits: BAR 0-1, BAR 1-2, both go on at 4, EXIT 4-5 and 5-6
        ("BAR\nEXIT", (16, 1), 6, {"barrier": 2}),
        # LD 3-4. The line takes 30 cycles and 8 transfers of 4 bytes, so ADD 42-43. The next load
        # hits: LD 43-44, ADD 48-49, EXIT 49-50
        (
            f"MOVI s0, {BASE}\nNOP\nNOP\nLD.b32.glob s1, [s0 + sr_zero + 0]\n"
            "ADD.u32 s1, s1, c_one\nLD.b32.glob s1, [s0 + sr_zero + 4]\n"
            "ADD.u32 s1, s1, c_one\nEXIT",
            (8, 1),
            50,
            {"memory": 42},
        ),
    ],
)
def test_estimated_cycles(tmp_path, source, block, cycles, waits):
    result = estimate(tmp_path, source, block=block)
    assert (result.cycles, dict(result.waits)) == (cycles, waits)
    assert result.busy + result.waits.total() == cycles
    assert result.busy == result.beats_at.total()
    assert result.waits == Counter(waits) and result.waits_at.total() == sum(waits.values())


def test_a_full_core_delays_the_next_workgroup(tmp_path):
    """SIM-010: 20 one-warp workgroups, of which 8 fit."""
    source = "BRA .a\n.a:\nBRA .b\n.b:\nEXIT"
    assert estimate(tmp_path, source, grid=(8, 1)).waits == Counter()
    alone = estimate(tmp_path, source, grid=(20, 1), costs=fixed("ecp5_85f"))
    assert alone.busy == 60
    one_slot = fixed()
    one_slot = replace(one_slot, target=replace(one_slot.target, max_warps=1))
    assert estimate(tmp_path, source, grid=(20, 1), costs=one_slot).waits == {"branch": 120}


@pytest.mark.parametrize(
    ("text", "beats"),
    [
        ("ADD.i32 v0, v1, v2", {"ecp5_85f": 4, "small": 8, "reference": 2}),
        ("ADD.i32 s0, s1, s2", {"ecp5_85f": 1, "small": 1, "reference": 1}),
        ("FMA.i32 v0, v1, v2, s0, 0", {"ecp5_85f": 4, "one_fma_unit": 8, "small": 32}),
        ("FMA.i32 v0, v1, v2, v3, 0", {"ecp5_85f": 5, "one_fma_unit": 9, "small": 33}),
        ("FMA.i32 v0, v1, v2, v2, 0", {"ecp5_85f": 4}),
        ("FMA.i32 s0, s1, s2, s3, 0", {"ecp5_85f": 1, "small": 4}),
        ("SFU.f16.rcp v0, v1", {"ecp5_85f": 8, "reference": 8}),
        ("ST.b32.glob [v0 + v1 + 0], v2", {"ecp5_85f": 5}),
        ("BAR", {"ecp5_85f": 1}),
    ],
)
def test_occupancy(small, one_fma_unit, text, beats):
    from sim.asm import parse
    from tools.trace.reader import Program

    words = parse(text + "\nEXIT").words()
    for name, expected in beats.items():
        costs = fixed(name)
        assert CostModel(Program(words, costs.target), costs).use(0).beats == expected, name


def test_conflicts_and_lines_take_beats(tmp_path):
    """SIM-006: all lanes in one bank need 8 beats, and lanes 32 bytes apart need 8 lines."""
    source = f"MOVI s0, {BASE}\nMOVI s1, 5\nSHL.u32 v0, sr_lane_id, s1\nMOVI s2, 4\n"
    lines = source + "ST.b32.glob [s0 + v0 + 0], c_one\nEXIT"
    assert estimate(tmp_path, lines).beats_at[4] == 8
    banks = "SHL.u32 v0, sr_lane_id, c_four\nST.b32.lds [v0 + sr_zero + 0], c_one\nEXIT"
    assert estimate(tmp_path, banks, lds=256).beats_at[1] == 8


def test_profiles():
    """A profile named after a target has its hardware, and a clock rate that it expects."""
    profiles = load_costs()
    assert "ecp5_85f" in profiles
    for profile in read_spec()["profiles"]:
        if profile["name"] not in profiles:
            continue
        low, high = profile["fmax_mhz"]
        costs = profiles[profile["name"]]
        assert low <= costs.mhz <= high
        assert costs.target == load_targets()[costs.name]
    assert profiles["four_lanes"].target.phys_lanes == 4
    assert profiles["four_lanes"].base == "ecp5_85f"
    assert profiles["slow_scalar"].occupancy["scalar"] == 4
    assert profiles["ecp5_85f"].occupancy["scalar"] == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s["profiles"].update(x={"mhz": 50}), "x: unknown target x"),
        (lambda s: s["profiles"]["ecp5_85f"].update(speed=1), "ecp5_85f: unknown cost speed"),
        (lambda s: s["profiles"]["ecp5_85f"].update(alu=-1), "whole numbers"),
        (lambda s: s["profiles"]["four_lanes"]["parameters"].update(LDS_BANKS=2), "LDS_BANKS"),
        (lambda s: s["latency"].pop("alu"), "missing or unknown costs"),
        (lambda s: s["classes"]["alu"].remove("ADD"), "every instruction once"),
        (lambda s: s["classes"].update(magic=["ADD"]), "every instruction once"),
        (lambda s: s["classes"].update(magic=[s["classes"]["alu"].pop()]), "no latency"),
    ],
)
def test_bad_cost_files(change, message):
    spec = copy.deepcopy(yaml.safe_load(COSTS_PATH.read_text(encoding="utf-8")))
    parse_costs(spec)
    change(spec)
    with pytest.raises(SpecError, match=message):
        parse_costs(spec)


def test_refusals(small):
    """TGT-002, without running the launch."""
    small = fixed(small)
    kernel = {"block_dim": [64, 1], "vgpr_count": 32, "lds_bytes": 8192}
    assert small.refusal(512, 2, kernel) is None
    assert small.refusal(513, 2, kernel) == "needs IMEM_DEPTH = 513"
    assert small.refusal(1, 3, kernel) == "needs STAGE_MAX = 3"
    assert small.refusal(1, 2, {**kernel, "vgpr_count": 33}) == "needs VGPR_POOL_PER_LANE = 264"
    assert small.refusal(1, 2, {**kernel, "lds_bytes": 8196}) == "needs LDS_BYTES = 8196"


@pytest.mark.parametrize(
    ("addresses", "expected"),
    [
        ({None: 8}, "scalar"),
        ({3: 8}, "one lane"),
        ({0: 8, 5: 8}, "uniform"),
        ({0: 0, 1: 4, 2: 8}, "consecutive"),
        ({0: 0, 2: 8, 3: 12}, "consecutive"),  # lane 1 is off
        ({0: 0, 1: 8, 2: 16}, "strided"),
        ({0: 8, 1: 4, 2: 0}, "strided"),
        ({0: 0, 1: 4, 2: 0}, "scattered"),
    ],
)
def test_patterns(addresses, expected):
    assert pattern(addresses, 4) == expected


def test_direct_mapped_cache():
    cache = LineCache(2048, 32)  # 64 lines
    assert [cache.load(n) for n in (0, 0, 64, 0, 1, 1)] == [False, True, False, False, False, True]
    cache.drop(65)  # not present, so line 1 stays
    assert cache.load(1)
    cache.drop(1)
    assert not cache.load(1)
    assert not any(LineCache(0, 32).load(0) for _ in range(3))  # BYPASS


MEMORY = f"""
    MOVI s0, {BASE}
    SHL.u32 v0, sr_tid_x, c_two
    LD.b32.glob s1, [s0 + sr_zero + 128]
    LD.b32.glob v1, [s0 + sr_zero + 128]
    LD.b32.glob v1, [s0 + v0 + 0]
    LD.b32.glob v1, [s0 + sr_zero + 0]
    ATOM_ADD.u32.glob v2, [s0 + sr_zero + 128], c_one
    BAR
    LD.b32.glob s1, [s0 + sr_zero + 128]
    ST.b32.glob [s0 + v0 + 0], v1
    EXIT
"""


@pytest.fixture
def accesses(tmp_path):
    path = tmp_path / "memory.jsonl"
    record_run(path, MEMORY.replace("[s0 + sr_zero + 0]", "[s0 + sr_zero + 192]"))
    return path


def test_memory_analysis(accesses):
    trace = Trace(accesses)
    analysis = MemoryAnalysis(trace.program)
    for record in trace:
        analysis.add(record)
    found = [(a.op, a.pattern, a.lines, a.hits) for a in analysis.accesses]
    assert found == [
        ("LD", "scalar", 1, 0),
        ("LD", "uniform", 1, 1),
        ("LD", "consecutive", 1, 0),
        ("LD", "uniform", 1, 0),
        ("ATOM_ADD", "uniform", 1, 0),
        ("LD", "scalar", 1, 0),  # the atomic removed the line
        ("ST", "consecutive", 1, 0),
    ]
    groups = analysis.groups(analysis.accesses, lambda a: a.pc)
    # Only the load of byte 192 reads data that nothing writes later.
    assert {pc: group.read_only for pc, group in groups.items() if group.read_only} == {5: 1}


def test_memory_command(accesses, capsys):
    assert main(["memory", str(accesses)]) == 0
    out = capsys.readouterr().out
    assert "4 of 5 GLOB loads fetch one value for the whole warp" in out
    assert "1 of them read data that this launch never writes" in out
    assert main(["memory", str(accesses), "--op", "LD", "--pattern", "scalar"]) == 0
    assert "2 of 7 GLOB and CONST accesses selected" in capsys.readouterr().out
    assert main(["memory", str(accesses), "--space", "const"]) == 0
    assert "0 of 7" in capsys.readouterr().out
    assert main(["memory", str(accesses), "-w", "0/0/0", "-n", "3"]) == 0
    out = capsys.readouterr().out
    assert f"{BASE + 128:#x}" in out and "... 4 more" in out


def test_strides(tmp_path):
    path = tmp_path / "x.jsonl"
    source = f"MOVI s0, {BASE}\nMOVI s1, 5\n.loop:\nLD.b32.glob s2, [s0 + sr_zero + 0]\n"
    source += "ADD.u32 s0, s0, c_eight\nSUB.u32 s1, s1, c_one\nBRA.nz s1, .loop\nEXIT"
    record_run(path, source)
    trace = Trace(path)
    analysis = MemoryAnalysis(trace.program)
    for record in trace:
        analysis.add(record)
    assert analysis.strides(analysis.accesses) == {2: (8, 1.0)}


def test_cost_command(accesses, capsys, small):
    assert main(["cost", str(accesses), "--top", "2"]) == 0
    assert "with the profile ecp5_85f" in capsys.readouterr().out
    assert main(["cost", str(accesses), "--profile", "slow_scalar", "--set", "memory=9"]) == 0
    assert "slow_scalar, memory = 9" in capsys.readouterr().out
    assert main(["cost", str(accesses), "--set", "magic=9"]) == 2
    assert "unknown cost magic" in capsys.readouterr().err
    assert main(["cost", str(accesses), "--target", small]) == 2
    assert "no costs for small; choose a --profile from ecp5_85f" in capsys.readouterr().err
    assert main(["cost", str(accesses), "--compare"]) == 0
    rows = {line.split()[0]: line for line in capsys.readouterr().out.splitlines() if line}
    assert rows["ecp5_85f"].split()[2] == "1.00"
    assert set(load_costs()) <= set(rows)


def test_hardware_that_cannot_run_the_launch(accesses, capsys, monkeypatch, small):
    profiles = {**load_costs(), small: fixed(small)}
    monkeypatch.setattr("tools.trace.__main__.load_costs", lambda: profiles)
    assert main(["cost", str(accesses), "--profile", small]) == 2
    assert "small cannot run this launch: it needs STAGE_MAX = 3" in capsys.readouterr().err
    assert main(["cost", str(accesses), "--compare"]) == 0
    rows = {line.split()[0]: line for line in capsys.readouterr().out.splitlines() if line}
    assert "needs STAGE_MAX = 3" in rows[small] and "needs" not in rows["ecp5_85f"]


def chains(tmp_path, source, **options):
    path = tmp_path / "chain.jsonl"
    record_run(path, source, **options)
    trace = Trace(path)
    found = usage.Chains(trace.program, CostModel(trace.program, fixed()))
    for record in trace:
        found.add(record)
    return found


def test_chains(tmp_path):
    """SUB, SUB and MAX share one MAX, and its result has a single reader too."""
    source = """
        SUB.i32 v0, sr_tid_x, c_four
        SUB.i32 v1, c_four, sr_tid_x
        MAX.i32 v0, v0, v1
        ADD.i32 v2, v0, c_one
        EXIT
    """
    found = chains(tmp_path, source)
    assert found.links == {(0, 2): 1, (1, 2): 1, (2, 3): 1}
    beats, saved = found.count()
    assert beats["SUB.int", "MAX.int"] == 12 and saved["SUB.int", "MAX.int"] == 8
    assert beats["SUB.int", "MAX.int", "ADD.int"] == 16
    assert saved["SUB.int", "MAX.int", "ADD.int"] == 12


def test_values_that_are_no_chain(tmp_path):
    twice = "MOVI v0, 1\nADD.u32 v1, v0, c_one\nADD.u32 v2, v0, c_two\nEXIT"
    assert chains(tmp_path, twice).links == {}
    # The guarded write keeps lanes of the first value, so that value has two readers.
    partial = """
        CMP.u32.lt p1, sr_lane_id, c_four
        MOVI v0, 1
        ADD.u32 v1, v0, c_one
        @p1 MOVI v0, 2
        ADD.u32 v2, v0, c_one
        EXIT
    """
    assert chains(tmp_path, partial).links == {(0, 3): 1, (3, 4): 1}


def test_chains_of_half_registers(tmp_path):
    """The halves of v1 hold two values. Each has one reader, and v0 has two."""
    source = """
        MOVI v0, 0x40004000
        SFU.f16.rcp v1, v0
        SFU.f16.rsq v1.h, v0.h
        FMA.f16 v2, v1, v1, sr_zero
        ADD.f16 v3, v1.h, c_f16x2_one
        EXIT
    """
    assert chains(tmp_path, source).links == {(1, 3): 1, (2, 4): 1}


def test_chains_in_a_loop_that_lanes_leave(tmp_path):
    """Lane n runs the body n + 1 times, so the warp runs it 8 times, on fewer lanes each time."""
    source = """
        MOVI v0, 0
        SAVEXEC s0, p0
    .loop:
        MUL.u32 v1, v0, c_three
        ADD.u32 v2, v1, c_one
        ST.b32.lds [sr_zero + sr_zero + 0], c_one
        CMP.u32.lt p1, v0, sr_lane_id
        ADD.u32 v0, v0, c_one
        SAVEXEC s1, p1, .done
        BRA .loop
    .done:
        SETEXEC s0
        EXIT
    """
    found = chains(tmp_path, source, lds=4)
    assert found.links[2, 3] == 8
    assert found.links[5, 7] == 8
    assert (6, 2) not in found.links  # v0 has three readers


def test_features():
    isa = load()
    legal = usage.legal_features(isa)
    assert len(legal) == len(set(legal))
    from sim.asm import parse

    source = """
        @~p1 FMA.q16_16.rnd.sat v0, v1, s0, sr_zero, 24
        CVT.f16.i32 v0.h, v1
        LD.b32.glob v0, [s0 + sr_zero + 4]
        SEL.u32 v0, v1, v2, ~p2
    """
    found = [set(usage.features(isa, i)) for i in parse(source).instrs]
    assert found[0] >= {("shift", "q16_16 S=24"), ("sub-op", "FMA.rnd.sat")}
    assert found[0] >= {("modifier", "inverted guard"), ("register", "sr_zero")}
    assert found[1] >= {("conversion", "f16 from i32"), ("modifier", "high half")}
    assert found[2] >= {("modifier", "address offset"), ("modifier", "one address register")}
    assert ("modifier", "inverted predicate source") in found[3]
    addresses = {"address offset", "no address offset", "one address register", "index"}
    assert {f for some in found for f in some if f[1] not in addresses} <= set(legal)


def test_usage_command(capsys):
    assert usage.main(["--kernels", "scan_shuffle", "gradient"]) == 0
    out = capsys.readouterr().out
    for title in ("OPCODES", "FMA SHIFT", "MOVI IMMEDIATES", "CHAINS", "SCALAR", "PROFILES"):
        assert title in out
    assert usage.main(["scalar", "--kernels", "scan_shuffle", "--profile", "slow_scalar"]) == 0
    out = capsys.readouterr().out
    assert "CHAINS" not in out and "scan_shuffle" in out
    with pytest.raises(SystemExit):
        usage.main(["magic"])
    with pytest.raises(SystemExit):
        usage.main(["scalar", "--kernels", "plasma", "--profile", "magic"])


def test_usage_shares_add_up():
    found = usage.measure("bfs", "ecp5_85f", compare=True)
    assert found.beats.total() == sum(n for (g, _), n in found.features.items() if g == "op")
    assert found.words["op", "EXIT"] == 1  # one program, although it was launched per level
    assert found.times["ecp5_85f"] < found.times["slow_memory"]
    assert set(found.times) == set(load_costs())
