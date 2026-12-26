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
OCCUPANCY = {"scalar": 1, "third_vgpr": 1, "f16_threads": 2}
LATENCY = {"alu": 10, "multiply": 10, "f16": 10, "sfu": 10, "lds": 22, "const": 22, "l1_hit": 22}
LATENCY |= {"memory": 51, "branch": 12, "exec": 12, "barrier": 13}
CORE = {
    "fetch": 6,
    "entries": 4,
    "slots": 4,
    "atomic": 7,
    "lds_sum": 4,
    "whole_lines": 0,
    "hold": 8,
}
CORE |= {"store_waits": 1, "transfer": 1.5, "row": 5, "queue": 36}
# A launch numbers its threads, 8 at least, and the first beat comes 13 cycles later. It ends 11
# cycles after the last beat.
END = 11
START = 8 + 13 + END


def fixed(name="two_lanes"):
    """Costs of a target, also of those that have no profile.

    The cycles in these tests are worked out for 2 lanes: a vector instruction takes 4 beats.
    """
    profiles = load_costs()
    return replace(
        profiles["ecp5_85f"],
        name=name,
        target=profiles[name].target if name in profiles else load_targets()[name],
        occupancy=OCCUPANCY,
        latency=LATENCY,
        core=CORE,
    )


def estimate(tmp_path, source, profile="two_lanes", costs=None, **options):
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
        # MOVI 21-22, its result after 10 more, ADD 32-33. EXIT waits for all before it: 43-44
        ("MOVI s0, 1\nADD.u32 s1, s0, c_one\nEXIT", (8, 1), 55, {"alu": 20}),
        # MOVI 21-25, ADD 35-39, EXIT 49-50
        ("MOVI v0, 1\nADD.u32 v1, v0, c_one\nEXIT", (8, 1), 61, {"alu": 20}),
        # A second warp fills the gaps: MOVI 29-33 and 33-37, ADD 43-47 and 47-51, EXIT 57 and 61
        ("MOVI v0, 1\nADD.u32 v1, v0, c_one\nEXIT", (16, 1), 73, {"alu": 15, "launch": 8}),
        # The two do not depend on each other, but the second is fetched 6 cycles after the first
        ("MOVI v0, 1\nMOVI v1, 2\nEXIT", (8, 1), 53, {"fetch": 2, "alu": 10}),
        # MOVI does not read v0, but the writes must stay in order: 21-25, 35-39, 49-53, EXIT 63-64
        ("MOVI v0, 1\nMOVI v0, 2\nMOVI v0, 3\nEXIT", (8, 1), 75, {"alu": 30}),
        # LD 32-33. The cache is empty from 132 on, and so the line is requested then. A row opens
        # in 5 cycles, 8 words take 12, and 18 later the last one can be copied. The result comes 10
        # after that: MOVI 177-178, ADD 188-189, EXIT 199-200
        (
            f"MOVI s0, {BASE}\nLD.b32.glob s1, [s0 + sr_zero + 0]\nMOVI s1, 1\n"
            "ADD.u32 s2, s1, c_one\nEXIT",
            (8, 1),
            211,
            {"alu": 30, "memory": 144},
        ),
        # A jump does not stop the warp: BRA 21-22. Only EXIT waits until it is finished: 32-33
        ("BRA .on\n.on:\nEXIT", (8, 1), 44, {"alu": 10}),
        # CMP 21-25, SAVEXEC 35-36, NOP after 12 more 48-49, SETEXEC 54-55, EXIT 67-68
        (
            "CMP.u32.lt p1, sr_lane_id, c_four\nSAVEXEC s0, p1\nNOP\nSETEXEC s0\nEXIT",
            (8, 1),
            79,
            {"alu": 10, "exec": 24, "fetch": 5},
        ),
        # Warp 0 waits: BAR 29-30, BAR 30-31, both go on at 44, EXIT 44-45 and 45-46
        ("BAR\nEXIT", (16, 1), 57, {"barrier": 13, "launch": 8}),
        # As above: LD 32-33, ADD 177-178. The next load hits: LD 188-189, ADD 211-212, EXIT 222-223
        (
            f"MOVI s0, {BASE}\nLD.b32.glob s1, [s0 + sr_zero + 0]\n"
            "ADD.u32 s1, s1, c_one\nLD.b32.glob s1, [s0 + sr_zero + 4]\n"
            "ADD.u32 s1, s1, c_one\nEXIT",
            (8, 1),
            234,
            {"alu": 30, "memory": 166},
        ),
    ],
)
def test_estimated_cycles(tmp_path, source, block, cycles, waits):
    result = estimate(tmp_path, source, block=block)
    waits = Counter(waits) + Counter(launch=START)
    assert (result.cycles, dict(result.waits)) == (cycles, waits)
    assert result.busy + result.waits.total() == cycles
    assert result.busy == result.beats_at.total()
    assert result.waits_at.total() == waits.total() - END  # the end belongs to no instruction


def test_a_full_core_delays_the_next_workgroup(tmp_path):
    """SIM-010: 20 workgroups of one warp and one instruction."""
    many = estimate(tmp_path, "EXIT", grid=(20, 1))
    one_slot = replace(fixed(), target=replace(fixed().target, max_warps=1))
    alone = estimate(tmp_path, "EXIT", grid=(20, 1), costs=one_slot)
    assert many.busy == alone.busy == 20
    # A workgroup starts 22 cycles after the one before: 10 until its beat, 1 for that, 10 until the
    # warp has ended, and 1 to see that there is room.
    assert alone.cycles == 1 + 19 * 22 + START
    assert many.cycles < alone.cycles / 3


@pytest.mark.parametrize(
    ("text", "beats"),
    [
        ("ADD.i32 v0, v1, v2", {"two_lanes": 4, "small": 8, "reference": 2, "ecp5_85f": 2}),
        ("ADD.i32 s0, s1, s2", {"two_lanes": 1, "small": 1, "reference": 1}),
        ("FMA.i32 v0, v1, v2, s0, 0", {"two_lanes": 4, "small": 8}),
        ("FMA.i32 v0, v1, v2, v3, 0", {"two_lanes": 5, "small": 9, "ecp5_85f": 3}),
        ("FMA.i32 v0, v1, v2, v2, 0", {"two_lanes": 4}),
        ("FMA.i32 v0, v1, v1, v2, 0", {"two_lanes": 5}),  # v1 is read through both ports
        ("FMA.i32 v0, v1, s1, v2, 0", {"two_lanes": 4}),  # sGPRs have ports of their own
        ("FMA.i32 s0, s1, s2, s3, 0", {"two_lanes": 2, "small": 2}),
        ("SFU.f16.rcp v0, v1", {"two_lanes": 2, "small": 4, "reference": 1}),
        ("ADD.f16 v0, v1, v2", {"two_lanes": 2, "small": 4, "ecp5_85f": 1}),
        ("FMA.f16 v0, v1, v2, v3", {"two_lanes": 3, "ecp5_85f": 2}),
        ("MIN.f16 v0, v1, v2", {"two_lanes": 4}),  # only the f16 unit and the SFU are there twice
        ("ITOF.i32 v0, v1, 0", {"two_lanes": 4}),
        ("SFU.f16.rcp s0, s1", {"two_lanes": 1, "reference": 1}),
        ("ST.b32.glob [v0 + v1 + 0], v2", {"two_lanes": 5}),
        ("BAR", {"two_lanes": 1}),
    ],
)
def test_occupancy(small, text, beats):
    from sim.asm import parse
    from tools.trace.reader import Program

    words = parse(text + "\nEXIT").words()
    for name, expected in beats.items():
        costs = fixed(name)
        assert CostModel(Program(words, costs.target), costs).use(0).beats == expected, name


@pytest.mark.parametrize(
    ("access", "changes", "cycles"),
    [
        # Two lanes in each beat, and 4 banks
        ("LD.b32.lds v2, [v0 + sr_zero + 0]", {}, 22 + 3 + 3),  # 3 more steps, and 4 writes
        ("LD.b32.lds v2, [v1 + sr_zero + 0]", {}, 22 + 7 + 3),  # all lanes need bank 0
        ("LD.b32.lds v2, [sr_zero + sr_zero + 0]", {}, 22 + 3 + 3),  # and here the same word
        ("LD.b32.glob v2, [s1 + v0 + 0]", {}, 22 + 7 + 3),
        ("LD.b32.glob v2, [s1 + v0 + 0]", {"whole_lines": 1}, 22 + 3),
        ("LD.b32.glob v2, [s1 + v1 + 0]", {"whole_lines": 1}, 22 + 7 + 3),  # 8 lines
        ("ATOM_ADD.u32.lds v2, [v0 + sr_zero + 0], c_one", {}, 22 + 7 + 3),  # a step for each
        ("ATOM_ADD.u32.lds v2, [v0 + sr_zero + 0], c_one", {"atomic": 2}, 22 + 7 + 3),  # only GLOB
    ],
)
def test_steps_of_an_access(tmp_path, access, changes, cycles):
    """The beats of an access do not depend on its addresses, but its latency does (DEC-093)."""
    before = [
        "MOVI s0, 5",
        "SHL.u32 v0, sr_lane_id, c_two",
        "SHL.u32 v1, sr_lane_id, s0",
        "ST.b32.lds [v0 + sr_zero + 0], c_one",
        "ST.b32.lds [v1 + sr_zero + 0], c_one",
        f"MOVI s1, {BASE}",
        "LD.b32.glob v4, [s1 + v1 + 0]",  # all lines come into the cache
        "ADD.u32 v4, v4, v4",
    ]
    source = "\n".join([*before, access, "ADD.u32 v3, v2, c_one", "EXIT"])
    costs = fixed()
    for name, value in changes.items():
        costs = costs.change(name, value)
    result = estimate(tmp_path, source, lds=256, costs=costs)
    assert result.beats_at[len(before)] == 4
    assert result.waits_at[len(before)] == cycles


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
    assert profiles["two_lanes"].target.phys_lanes == 2
    assert profiles["two_lanes"].base == "ecp5_85f"
    # As many beats as a vector instruction
    slow = profiles["slow_scalar"]
    assert slow.occupancy["scalar"] == slow.vector_beats("ADD", "u32") == 2
    assert profiles["ecp5_85f"].occupancy["scalar"] == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s["profiles"].update(x={"mhz": 50}), "x: unknown target x"),
        (lambda s: s["profiles"]["ecp5_85f"].update(speed=1), "ecp5_85f: unknown cost speed"),
        (lambda s: s["profiles"]["ecp5_85f"].update(alu=-1), "whole numbers"),
        (lambda s: s["profiles"]["ecp5_85f"].update(parameters={"LDS_BANKS": 2}), "LDS_BANKS"),
        (lambda s: s["latency"].pop("alu"), "missing or unknown costs"),
        (lambda s: s["core"].pop("slots"), "missing or unknown costs"),
        (lambda s: s["profiles"]["ecp5_85f"].update(slots=0), "slots is too small"),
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
    assert small.refusal(512, kernel) is None
    assert small.refusal(513, kernel) == "needs IMEM_DEPTH = 513"
    assert small.refusal(1, {**kernel, "vgpr_count": 33}) == "needs VGPR_POOL_PER_LANE = 264"
    assert small.refusal(1, {**kernel, "lds_bytes": 8196}) == "needs LDS_BYTES = 8196"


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

    assert cache.refetched == 1  # line 0, after 64
    assert not cache.load(64) and not cache.load(128) and not cache.load(0)
    assert cache.refetched == 2  # 64, but not 0: the set had lost 64 last
    assert not any(LineCache(0, 32).load(0) for _ in range(3))  # BYPASS


def test_cache_with_two_ways():
    cache = LineCache(4096, 32, 2)  # 64 sets
    assert [cache.load(n) for n in (0, 64, 0, 64, 1)] == [False, False, True, True, False]
    # The next line takes the way that was filled first, although line 0 was used after line 64.
    assert cache.load(0) and not cache.load(128) and cache.load(64)
    assert cache.refetched == 0 and not cache.load(0) and cache.refetched == 1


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
        ("ATOM_ADD", "uniform", 1, 1),
        ("LD", "scalar", 1, 1),  # the atomic wrote the line in the cache too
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


def test_lines_that_take_turns(tmp_path, capsys):
    path = tmp_path / "x.jsonl"
    loads = [f"LD.b32.glob s1, [s0 + sr_zero + {at}]" for at in (0, 2048, 4096, 0, 2048, 32)]
    record_run(path, "\n".join([f"MOVI s0, {BASE}", *loads, "EXIT"]), size=8192)
    trace = Trace(path)
    analysis = MemoryAnalysis(trace.program)
    for record in trace:
        analysis.add(record)
    assert [a.refetched for a in analysis.accesses] == [0, 0, 0, 1, 1, 0]
    assert analysis.turns == {(4, 3): 1, (5, 4): 1}
    assert main(["memory", str(path)]) == 0
    assert "Lines that were fetched again" in capsys.readouterr().out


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


def test_hardware_that_cannot_run_the_launch(tmp_path, capsys, monkeypatch, small):
    path = tmp_path / "long.jsonl"
    record_run(path, "NOP\n" * 512 + "EXIT")
    profiles = {**load_costs(), small: fixed(small)}
    monkeypatch.setattr("tools.trace.__main__.load_costs", lambda: profiles)
    assert main(["cost", str(path), "--profile", small]) == 2
    assert "small cannot run this launch: it needs IMEM_DEPTH = 513" in capsys.readouterr().err
    assert main(["cost", str(path), "--compare"]) == 0
    rows = {line.split()[0]: line for line in capsys.readouterr().out.splitlines() if line}
    assert "needs IMEM_DEPTH = 513" in rows[small] and "needs" not in rows["ecp5_85f"]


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
        @~p1 FMA.i32.rnd v0, v1, s0, sr_zero, 24
        ITOF.i32 v0, v1, 8
        LD.b32.glob v0, [s0 + sr_zero + 4]
        SEL.u32 v0, v1, v2, ~p2
    """
    found = [set(usage.features(isa, i)) for i in parse(source).instrs]
    assert found[0] >= {("shift", "i32 S=24"), ("sub-op", "FMA.rnd")}
    assert found[0] >= {("modifier", "inverted guard"), ("register", "sr_zero")}
    assert found[1] >= {("fraction", "ITOF.i32 F=8")}
    assert found[2] >= {("modifier", "address offset"), ("modifier", "one address register")}
    assert ("modifier", "inverted predicate source") in found[3]
    addresses = {"address offset", "no address offset", "one address register", "index"}
    assert {f for some in found for f in some if f[1] not in addresses} <= set(legal)


def test_usage_command(capsys):
    assert usage.main(["--kernels", "scan_shuffle", "gradient_blocks"]) == 0
    out = capsys.readouterr().out
    for title in ("OPCODES", "SHIFTS OF FMA", "MOVI IMMEDIATES", "CHAINS", "SCALAR", "PROFILES"):
        assert title in out
    assert usage.main(["scalar", "--kernels", "scan_shuffle", "--profile", "slow_scalar"]) == 0
    out = capsys.readouterr().out
    assert "CHAINS" not in out and "scan_shuffle" in out
    with pytest.raises(SystemExit):
        usage.main(["magic"])
    with pytest.raises(SystemExit):
        usage.main(["scalar", "--kernels", "plasma_blocks", "--profile", "magic"])


def test_usage_shares_add_up():
    found = usage.measure("bfs", "ecp5_85f", compare=True)
    assert found.beats.total() == sum(n for (g, _), n in found.features.items() if g == "op")
    assert found.words["op", "EXIT"] == 1  # one program, although it was launched per level
    assert found.times["ecp5_85f"] < found.times["slow_memory"]
    assert set(found.times) == set(load_costs())
