"""Trace files and the tools that analyze them (SIM-006, SIM-007, SIM-013).

tests/test_targets.py also checks the profile of every proof kernel on every target.
"""

import json
import os
import re
from collections import Counter

import pytest

from examples import EXAMPLES
from examples.__main__ import main as examples_main
from examples.host import Host
from sim import core as core_module
from sim.asm import parse
from sim.core import KernelDescriptor, run_traced
from sim.isa import Instr, load
from sim.memory import Memory
from sim.sanitizers import PoisonError
from sim.target import load_target
from tools.trace.__main__ import main
from tools.trace.diff import compare
from tools.trace.listing import GROUP_OF, GROUPS, arrows, branches_to, loops
from tools.trace.profile import Profile
from tools.trace.reader import Program, Trace, TraceError, find_trace
from tools.trace.report import report_data, summary
from tools.trace.state import WarpState
from tools.trace.warps import Timeline, WarpAnalysis

BASE = 0x1000


def record_run(path, source, block=(8, 1), grid=(1, 1), lds=0, size=256, **options):
    """Run a kernel with one buffer at BASE. Returns the counters."""
    memory = Memory()
    memory.write(memory.alloc(size), bytes(size))
    program = parse(source)
    kernel = KernelDescriptor(block, program.vgpr_count, grid, lds_bytes=lds)
    return run_traced(path, program.words(), kernel, memory, **options)


def analyze(path, kind):
    trace = Trace(path)
    analysis = kind(trace.program)
    for record in trace:
        analysis.add(record)
    return analysis


# Two warps. Lanes 0-3 of warp 0 run the loop body twice, and warp 1 skips it.
DIVERGENT = """
    MOVI s0, 2
    ADD.u32 v1, sr_zero, sr_zero
    MOVI s2, 12
    ADD.u32 v0, sr_tid_x, sr_zero
    MOVI s3, 4
    CMP.u32.lt p1, v0, s3
    SAVEXEC s1, p1
    BRA.z sr_exec, .done
.loop:
    ADD.u32 v1, v1, c_one
    SUB.u32 s0, s0, c_one
    BRA.nz s0, .loop
.done:
    SETEXEC s1
    BAR
    EXIT
"""


@pytest.fixture
def divergent(tmp_path):
    path = tmp_path / "divergent.jsonl"
    record_run(path, DIVERGENT, block=(16, 1), grid=(2, 1))
    return path


# Trace files


@pytest.mark.parametrize("name", ["t.jsonl", "t.jsonl.gz"])
def test_file_describes_the_run(tmp_path, small, name):
    path = tmp_path / name
    counters = record_run(
        path, "MOVI v0, 1\nEXIT", grid=(3, 1), target=small, seed=4, about="A test."
    )
    trace = Trace(path)
    assert trace.header["target"] == trace.program.target.name == small
    assert trace.header["about"] == "A test."
    assert (trace.header["seed"], trace.header["stage"]) == (4, 2)
    assert trace.header["kernel"]["grid_dim"] == [3, 1]
    assert trace.program.text(0) == "MOVI v0, 0x00000001"
    assert len(list(trace)) == counters.instructions == 6
    assert trace.end == "exit"


def test_file_ends_with_the_fault(tmp_path):
    path = tmp_path / "t.jsonl"
    with pytest.raises(PoisonError):
        record_run(path, "MOVI v0, 1\nADD.u32 v0, v0, v9\nEXIT")
    trace = Trace(path)
    assert len(list(trace)) == 1
    assert trace.end == "fault"
    assert "pc 1 `ADD.u32 v0, v0, v9`: read of uninitialized v9" in trace.message


def test_unusual_files(tmp_path, divergent):
    text = divergent.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    cut = tmp_path / "cut.jsonl"
    cut.write_text(text[: len(text) // 2], encoding="utf-8")
    trace = Trace(cut)
    assert 0 < len(list(trace)) < len(lines) - 2
    assert trace.end == "incomplete"

    bare = tmp_path / "rtl.jsonl"
    bare.write_text("".join(lines[1:-1]), encoding="utf-8")
    with pytest.raises(TraceError, match="--program"):
        Trace(bare)
    program = tmp_path / "k.hex"
    program.write_text(parse(DIVERGENT).hex(1), encoding="utf-8")
    assert len(list(Trace(bare, program))) == len(lines) - 2

    broken = tmp_path / "broken.jsonl"
    broken.write_text(lines[0] + "nonsense\n", encoding="utf-8")
    with pytest.raises(TraceError, match="line 2"):
        list(Trace(broken))
    broken.write_text(json.dumps({"trace": 2}) + "\n", encoding="utf-8")
    with pytest.raises(TraceError, match="version 2"):
        Trace(broken)


# Profile


@pytest.mark.parametrize("target", ["ecp5_85f", "small", "reference"])
@pytest.mark.parametrize("name", EXAMPLES)
def test_profile_equals_the_counters(tmp_path, small, name, target):
    if EXAMPLES[name].STAGE > load_target(target).stage_max:
        pytest.skip("the target lacks the stage")
    host = Host(16, 16, target, trace=tmp_path / name)
    EXAMPLES[name].draw(host)
    files = [tmp_path / f"{name}-{n}.jsonl" for n in range(1, len(host.launches) + 1)]
    assert sorted(tmp_path.iterdir()) == files
    for path, counters in zip(files, host.launches, strict=True):
        assert analyze(path, Profile).total == counters


def test_profile_of_guarded_and_lds_accesses(tmp_path):
    """Accesses without any lane count too, and lanes that share a bank conflict."""
    source = f"""
        MOVI s0, {BASE}
        CMP.u32.lt p1, sr_lane_id, sr_zero
        @p1 LD.b32.glob v0, [s0 + sr_zero + 0]
        SHL.u32 v1, sr_lane_id, c_four
        ST.b32.lds [v1 + sr_zero + 0], c_one
        ATOM_ADD.u32.lds v2, [sr_zero + sr_zero + 0], c_one
        LD.b32.glob s1, [s0 + sr_zero + 0]
        EXIT
    """
    path = tmp_path / "t.jsonl"
    counters = record_run(path, source, lds=256)
    profile = analyze(path, Profile)
    assert profile.total == counters
    assert (profile.at[2].global_instructions, profile.at[2].global_accesses) == (1, 0)
    assert profile.at[4].lds_bank_conflicts == profile.at[5].lds_bank_conflicts == 4
    assert profile.by_opcode()["LD"] == 2


def test_profile_rows(divergent):
    rows = analyze(divergent, Profile).rows()
    assert [r["count"] for r in rows] == [4] * 8 + [4] * 3 + [4] * 3
    assert rows[8]["lanes"] == 4 and rows[3]["lanes"] == 8 and rows[0]["lanes"] is None
    assert (rows[7]["taken"], rows[7]["to"]) == (0.5, 11)
    assert (rows[10]["taken"], rows[10]["to"]) == (0.5, 8)
    assert sum(r["share"] for r in rows) == pytest.approx(1)


# Listing


def test_every_opcode_has_one_group():
    listed = [opcode for _, _, opcodes in GROUPS for opcode in opcodes.split()]
    assert sorted(listed) == sorted(op.name for op in load().ops)
    # The control instructions of ISA-043 all steer the warp or its lanes.
    control = {op.name for op in load().ops if op.exec == "control"}
    assert {GROUP_OF[name] for name in control} == {"flow", "lanes"}


# pc 1-9 is a loop with two branches back, at 7 and 9. It contains the loop at pc 2-3.
NESTED = """
    MOVI s0, 3
.outer:
    MOVI s1, 2
.inner:
    SUB.u32 s1, s1, c_one
    BRA.nz s1, .inner
    SUB.u32 s0, s0, c_one
    BRA.z s0, .out
    AND.u32 s2, s0, c_one
    BRA.nz s2, .outer
    NOP
    BRA .outer
.out:
    BRA.z sr_zero, .end
.cold:
    NOP
    BRA .cold
.end:
    EXIT
"""


def loop_numbers(path):
    names = ("head", "end", "entries", "iterations", "instructions")
    return [tuple(loop[name] for name in names) for loop in loops(analyze(path, Profile))]


def test_nested_loops(tmp_path):
    path = tmp_path / "t.jsonl"
    counters = record_run(path, NESTED, block=(16, 1))
    profile = analyze(path, Profile)
    # Each of the two warps runs the outer loop 3 times and the inner one 2 times in each of them.
    # It leaves the outer loop at pc 5, and the loop at pc 11 never runs.
    assert loop_numbers(path) == [(1, 9, 2, 6, 54), (2, 3, 6, 12, 24), (11, 12, 0, 0, 0)]
    outer, inner, cold = loops(profile)
    assert (outer["back"], inner["back"], cold["back"]) == ([7, 9], [3], [12])
    assert [loop["depth"] for loop in (outer, inner, cold)] == [0, 1, 0]
    assert counters.instructions == 60
    assert [loop["share"] for loop in (outer, inner, cold)] == [54 / 60, 24 / 60, 0]


def test_loops_that_overlap_without_nesting():
    source = """
    .a:
        NOP
    .b:
        NOP
        BRA.nz sr_zero, .a
        BRA.nz sr_zero, .b
        EXIT
    """
    found = loops(Profile(Program(parse(source).words(), load_target())))
    assert [(x["head"], x["end"], x["depth"]) for x in found] == [(0, 2, 0), (1, 3, 1)]


def test_a_forward_branch_is_no_loop(divergent):
    profile = analyze(divergent, Profile)
    assert [loop["head"] for loop in loops(profile)] == [8]  # and not 11, the target of pc 7
    # Only one warp of each workgroup enters it.
    assert loop_numbers(divergent) == [(8, 10, 2, 4, 12)]


def test_loop_entries(tmp_path):
    """A loop may start at pc 0, be entered in the middle, or be one BRA. It may call a function."""
    path = tmp_path / "t.jsonl"
    record_run(path, ".start:\nNOP\nBRA.nz sr_zero, .start\nEXIT")
    assert loop_numbers(path) == [(0, 1, 1, 1, 2)]

    source = """
        MOVI s0, 3
        BRA .test
    .body:
        CALL s1, .function
        SUB.u32 s0, s0, c_one
    .test:
        BRA.nz s0, .body
    .self:
        BRA.nz s0, .self
        EXIT
    .function:
        NOP
        RET s1
    """
    record_run(path, source)
    # Three branches back and the partial iteration that starts at .test. A RET is no entry.
    assert loop_numbers(path) == [(2, 4, 1, 4, 10), (5, 5, 1, 1, 1)]

    # The function returns to the head from a CALL outside the loop, which is an entry.
    source = """
        CALL s1, .function
    .loop:
        BRA.nz sr_zero, .loop
        EXIT
    .function:
        RET s1
    """
    record_run(path, source)
    assert loop_numbers(path) == [(1, 1, 1, 1, 1)]


def test_exec_branches_count_as_branches(tmp_path):
    """ISA-044: with a target they are conditional branches, and without one they are none."""
    path = tmp_path / "t.jsonl"
    source = """
        CMP.u32.ge p1, sr_warp_id, c_one
        SAVEXEC s0, p1, .else
        NOP
    .else:
        SETEXEC.xor s0, .end
        NOP
    .end:
        SETEXEC s0
        MOVI s1, 2
    .again:
        SETEXEC s0
        SUB.u32 s1, s1, c_one
        CMP.u32.ne p2, sr_zero, s1
        SAVEXEC s2, ~p2, .again
        SETEXEC s0
        EXIT
    """
    record_run(path, source, block=(16, 1))
    profile = analyze(path, Profile)
    # Warp 0 skips the first part and warp 1 the second. Both run the loop twice.
    rows = [(r["to"], r["count"], r["taken_count"], r["taken"]) for r in profile.rows()]
    assert [rows[pc] for pc in (1, 3, 10)] == [(3, 2, 1, 0.5), (5, 2, 1, 0.5), (7, 4, 2, 0.5)]
    assert rows[5] == rows[11] == (None, 2, None, None)
    assert loop_numbers(path) == [(7, 10, 2, 4, 16)]


def outside_branches():
    """Words that the assembler rejects: a branch before the program and one behind it."""
    isa = load()
    return [isa.encode(Instr("BRA", space="always", imm=offset)) for offset in (-3, 7)]


def test_branch_targets(tmp_path):
    path = tmp_path / "t.jsonl"
    source = """
        CALL s1, .function
        CALL s1, .function
        BRA .next
    .next:
        BRA.z sr_zero, .last
    .last:
        BRA.nz sr_zero, .function
        EXIT
    .function:
        RET s1
    """
    record_run(path, source, block=(16, 1))
    rows = analyze(path, Profile).rows()
    # A conditional branch to the next pc does not show whether it was taken. RET has no fixed
    # target.
    assert [(r["to"], r["taken_count"]) for r in rows] == [
        (6, 2), (6, 2), (3, 2), (4, None), (6, 0), (None, None), (None, None),
    ]  # fmt: skip
    program = Trace(path).program
    assert branches_to(program) == {3: [2], 4: [3], 6: [0, 1, 4]}
    assert [(a["to"], a["from"]) for a in sorted(arrows(program), key=lambda a: a["to"])] == [
        (3, [2]),
        (4, [3]),
        (6, [0, 1, 4]),
    ]

    outside = Program(outside_branches(), load_target())
    assert outside.branch_target(0) == -2 and outside.branch_target(1) == 9
    assert arrows(outside) == loops(Profile(outside)) == []


# The branch target at pc 1 is a branch too.
CHAIN = "BRA .a\n.a:\nBRA .b\n.b:\nEXIT"


@pytest.mark.parametrize("source", [NESTED, CHAIN])
def test_arrows_in_one_column_share_no_row(source):
    program = Program(parse(source).words(), load_target())
    rows = {}
    for arrow in arrows(program):
        ends = [arrow["to"], *arrow["from"]]
        for pc in range(min(ends), max(ends) + 1):
            assert rows.setdefault((arrow["column"], pc), arrow) is arrow
    assert max(column for column, _ in rows) == 1


# Warps


def test_warp_analysis(divergent):
    analysis = analyze(divergent, WarpAnalysis)
    busy, idle = analysis.warps[0, 0, 0, 0], analysis.warps[0, 0, 0, 1]
    assert (busy.instructions, idle.instructions) == (17, 11)
    assert (busy.lost, idle.lost) == (8, 0)
    assert analysis.utilization(busy) == pytest.approx(1 - 8 / 40)
    assert [(s.exec, s.first, s.count, s.low_pc, s.high_pc) for s in busy.segments] == [
        (0xFF, 0, 7, 0, 6),
        (0x0F, 7, 8, 7, 11),
        (0xFF, 15, 2, 12, 13),
    ]
    assert dict(analysis.lost_after) == {6: 16}
    assert analysis.active_lanes == Counter({8: 12, 4: 4})
    assert sorted(analysis.paths().values()) == [2, 2]
    # Before the barrier, one warp of each workgroup issues 16 instructions and the other 10.
    assert analysis.barrier_waits() == [(52, 12)]
    assert all(w.exited for w in analysis.warps.values())


def test_nested_branches_share_the_loss(tmp_path):
    """A lane belongs to the instruction that switched it off, whatever writes EXEC later."""
    path = tmp_path / "t.jsonl"
    source = """
        MOVI v0, 0
        CMP.u32.lt p1, sr_lane_id, c_four
        CMP.u32.lt p2, sr_lane_id, c_one
        SAVEXEC s0, p1
        ADD.u32 v0, v0, c_one
        SAVEXEC s1, p2
        ADD.u32 v0, v0, c_one
        SETEXEC s1
        ADD.u32 v0, v0, c_one
        XOR.u32 s2, s0, sr_exec
        SETEXEC s2
        ADD.u32 v0, v0, c_one
        SETEXEC s0
        EXIT
    """
    record_run(path, source)
    analysis = analyze(path, WarpAnalysis)
    # Outer branch: 4 lanes in the vector instructions at pc 4, 6 and 8. Inner branch: 3 lanes at
    # pc 6. Else part: the first 4 lanes at pc 11.
    assert dict(analysis.lost_after) == {3: 12, 5: 3, 10: 4}
    assert analysis.warps[0, 0, 0, 0].lost == 19


def test_barriers_are_separate(tmp_path):
    """Warp n counts down from n + 1 before the first barrier and from 2 before the second."""
    path = tmp_path / "t.jsonl"
    source = """
        ADD.u32 s0, sr_warp_id, c_one
    .first:
        SUB.u32 s0, s0, c_one
        BRA.nz s0, .first
        BAR
        MOVI s0, 2
    .second:
        SUB.u32 s0, s0, c_one
        BRA.nz s0, .second
        BAR
        EXIT
    """
    record_run(path, source, block=(8, 4))
    assert analyze(path, WarpAnalysis).barrier_waits() == [(4 + 8 + 12 + 16 - 12, 12), (24, 0)]
    rows = analyze(path, Profile).rows()
    assert (rows[2]["count"], rows[2]["taken"]) == (10, 0.6)


def test_paths_depend_on_the_order():
    analysis = WarpAnalysis(Program(parse("NOP\nNOP\nNOP").words(), load_target()))
    for warp, path in enumerate([(0, 1, 2), (0, 2, 1), (0, 1, 2)]):
        for pc in path:
            record = {"core_id": 0, "workgroup": [0, 0], "warp_id": warp, "pc": pc}
            analysis.add(record | {"exec_mask": 0xFF, "rd_writes": {}, "mem_ops": []})
    assert sorted(analysis.paths().values()) == [1, 2]


def test_warp_analysis_agrees_with_the_counters(tmp_path):
    host = Host(16, 16, trace=tmp_path / "m")
    EXAMPLES["mandelbrot"].draw(host)
    analysis = analyze(tmp_path / "m-1.jsonl", WarpAnalysis)
    counters = host.launches[0]
    warps = analysis.warps.values()
    assert sum(w.instructions for w in warps) == counters.instructions
    assert sum(w.lost for w in warps) == 8 * counters.vector_instructions - counters.active_lanes
    assert sum(analysis.lost_after.values()) == sum(w.lost for w in warps) > 0
    assert all(sum(s.count for s in w.segments) == w.instructions for w in warps)


def test_timeline(tmp_path):
    path = tmp_path / "t.jsonl"
    counters = record_run(path, DIVERGENT, block=(16, 1), grid=(9, 1))
    trace = Trace(path)
    for columns in (4, 1000):
        timeline = Timeline(trace.program, columns)
        for record in trace:
            timeline.add(record)
        cells = timeline.cells
        assert timeline.rows == 8  # the ninth workgroup reuses the rows of an earlier one
        assert max(column for _, column in cells) < columns
        assert sum(c[0] for c in cells.values()) == timeline.issued == counters.instructions
        assert sum(c[1] for c in cells.values()) == counters.vector_instructions
        assert sum(c[2] for c in cells.values()) == counters.active_lanes
    assert timeline.width == 1


# State


def test_state_equals_the_simulator(tmp_path, monkeypatch):
    """Rebuild the final registers of each warp of an f16 kernel and compare them."""
    final = {}
    step = core_module.Core.step

    def spy(core, warp):
        step(core, warp)
        lanes = [
            core.vgprs[lane][warp.vgpr_base : warp.vgpr_base + core.kernel.vgpr_count]
            for lane in range(8)
        ]
        final[(*warp.group.id, warp.index)] = (lanes, list(warp.sgprs), warp.exec)

    monkeypatch.setattr(core_module.Core, "step", spy)
    EXAMPLES["plasma"].draw(Host(8, 16, trace=tmp_path / "p"))
    trace = Trace(tmp_path / "p-1.jsonl")
    states = {}
    for r in trace:
        states.setdefault((*r["workgroup"], r["warp_id"]), WarpState(trace.program)).add(r)
    assert states.keys() == final.keys() and len(states) == 16

    def word(register, lane):
        low, high = register.low[lane], register.high[lane]
        return None if low is None or high is None else high << 16 | low

    compared = 0
    for key, state in states.items():
        lanes, sgprs, exec_mask = final[key]
        assert state.exec == exec_mask
        for name in state.names():
            register, number = state.registers[name], int(name[1:])
            if name[0] == "p":
                continue
            cells = [lane[number] for lane in lanes] if name[0] == "v" else [sgprs[number]]
            for lane, cell in enumerate(cells):
                if isinstance(cell, int):
                    assert word(register, lane) == cell, name
                    compared += 1
                else:  # only one half was ever written
                    assert word(register, lane) is None
    assert compared > 1000


def test_values_as_text():
    program = Program([], load_target())
    for value, type_, text in [
        (0xFFFFFFFF, "i32", "-1"), (0xFFFFFFFF, "u32", "0xffffffff"), (12, "u32", "12"),
        (0xFFFF8000, "q16_16", "-0.5"), (0x01800000, "q8_24", "1.5"), (0x3E00, "f16", "1.5"),
        (0xC0003E00, "f16x2", "(1.5 -2)"), (0x7E00, "f16", "nan"), (255, None, "0xff"),
        (None, "i32", "-"), (True, None, "1"), (False, None, "0"),
    ]:  # fmt: skip
        assert program.format(value, type_) == text


# Differences


def test_schedules_do_not_differ(tmp_path):
    """SIM-004: a race-free kernel gives each warp the same history under every seed."""
    paths = [tmp_path / f"{seed}.jsonl" for seed in range(3)]
    for seed, path in enumerate(paths):
        record_run(path, DIVERGENT, block=(16, 1), grid=(5, 1), seed=seed)
    assert paths[0].read_text() != paths[1].read_text()
    for path in paths[1:]:
        assert compare(Trace(paths[0]), Trace(path)) == ([], 10)
        assert main(["diff", str(paths[0]), str(path)]) == 0


MEM_OP = {"op": "ST", "space": "glob", "lane": 0, "addr": BASE, "size": 4, "data": 1}


def edited(path, records, name):
    copy = path.with_name(name)
    copy.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return copy


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda r: r.update(pc=5), "pc"),
        (lambda r: r.update(exec_mask=1), "exec_mask"),
        (lambda r: r["rd_writes"]["v1"].__setitem__(2, 9), "rd_writes"),
        (lambda r: r["mem_ops"].append(MEM_OP), "mem_ops"),
    ],
)
def test_first_difference_of_a_warp(divergent, change, field, capsys):
    """The other trace has no header, as RTL traces may."""
    records = list(Trace(divergent))
    position = max(n for n, r in enumerate(records) if r["pc"] == 8 and r["workgroup"] == [1, 0])
    change(records[position])
    records[-1]["exec_mask"] = 0  # a later difference of the same or another warp
    other = edited(divergent, records, "other.jsonl")
    differences, warps = compare(Trace(divergent), Trace(other, fallback=Trace(divergent)))
    first = next(d for d in differences if d.key == (0, 0, 1, 0))
    assert (first.fields, warps) == ([field], 4)
    assert first.position == first.a["issue_seq_id"] == records[position]["issue_seq_id"]
    assert [r["issue_seq_id"] for r in first.before] == list(
        range(first.position - 4, first.position)
    )
    assert main(["diff", str(divergent), str(other)]) == 1
    output = capsys.readouterr().out
    assert f"warp 1/0/0: {first.position} instructions agree, then {field} differ" in output
    assert "no end line" in output


def test_a_trace_without_first_and_last_line_can_be_equal(divergent, tmp_path, capsys):
    bare = edited(divergent, list(Trace(divergent)), "bare.jsonl")
    assert main(["diff", str(divergent), str(bare)]) == 0
    assert "the same for all 4 warps" in capsys.readouterr().out

    lines = divergent.read_text(encoding="utf-8").splitlines()
    fault = {"end": "fault", "message": "x", "workgroup": [0, 0], "warp_id": 0, "pc": 0}
    other = tmp_path / "fault.jsonl"
    other.write_text("\n".join([*lines[:-1], json.dumps(fault)]) + "\n", encoding="utf-8")
    assert main(["diff", str(divergent), str(other)]) == 1
    assert "ended differently" in capsys.readouterr().out


def test_missing_records_and_lane_order(divergent):
    records = list(Trace(divergent))
    differences, _ = compare(records, records[:-1])
    assert [(d.fields, d.b) for d in differences] == [(["missing"], None)]
    gone = [r for r in records if r["warp_id"] == 0]
    assert {d.key for d in compare(gone, records)[0]} == {(0, 0, 0, 1), (0, 0, 1, 1)}

    a = dict(records[0], mem_ops=[{"lane": 0, "addr": 1}, {"lane": 1, "addr": 2}])
    b = dict(a, mem_ops=a["mem_ops"][::-1])
    assert compare([a], [b])[0] == []


# Command line


def output_of(capsys, *args):
    assert main([str(a) for a in args]) == 0
    text = capsys.readouterr().out
    assert text.isascii()  # a redirected Windows console may not take anything else
    return text


def test_text_commands(divergent, capsys):
    text = output_of(capsys, "profile", divergent)
    assert "56 instructions, 16 of them vector" in text
    assert re.search(r"8 +4 +7\.1% +4\.00 +> +ADD\.u32 v1, v1, c_one", text)
    assert len(output_of(capsys, "profile", divergent, "--top", 3).splitlines()) == 11

    text = output_of(capsys, "warps", divergent)
    assert "4 warps with 11 to 17 instructions, median 14" in text
    assert re.search(r"6 +16 +100\.0% +SAVEXEC s1, p1", text)
    assert re.search(r"1 +52 +12 +18\.8%", text)
    text = output_of(capsys, "warps", divergent, "-w", "0/0/0")
    assert re.search(r"7 +8 +7-11 +####\.\.\.\.", text)

    text = output_of(capsys, "state", divergent, "-w", "0/0/0", "--seq", 9)
    assert re.search(r"v1 +u32 +8 +1 1 1 1 0 0 0 0", text)
    assert "exec = ####...." in text


def test_show_filters(tmp_path, capsys):
    path = tmp_path / "t.jsonl"
    source = f"""
        MOVI s0, {BASE}
        SHL.u32 v0, sr_tid_x, c_two
        ST.b32.glob [s0 + v0 + 0], v0
        CVT.f16.i32 v1.h, c_three
        CVT.q16_16.i32 v2, c_three
        EXIT
    """
    record_run(path, source, block=(16, 1))

    def shown(*args):
        text = output_of(capsys, "show", path, *args)
        return [line for line in text.splitlines() if line.startswith("warp")], text

    lines, text = shown("--addr", hex(BASE + 37))
    assert len(lines) == 1 and "warp 0/0/1 seq 2 pc 2" in lines[0] and "1:[0x1024]=0x24" in text
    assert len(shown("--addr", hex(BASE + 28), "--bytes", 8)[0]) == 2
    assert len(shown("--addr", hex(BASE + 28), "--bytes", 4)[0]) == 1
    assert len(shown("--space", "glob")[0]) == 2
    assert len(shown("--pc", "1-3", "-w", "0/0/0")[0]) == 3
    assert len(shown("--seq", 4)[0]) == 2
    lines, text = shown("--writes", "v1")
    assert len(lines) == 2 and "v1.h = 3 3 3 3 3 3 3 3" in text
    assert "v2 = 3 3 3" in shown("--writes", "v2")[1]
    assert "v2 = 196608 196608" in shown("--writes", "v2", "--type", "u32")[1]
    lines, text = shown("--tail", 2)
    assert all("EXIT" in line for line in lines) and "ran to completion" in text
    assert "5 of 12 matching instructions; raise --limit" in shown("--limit", 5)[1]


def test_show_the_faulting_warp(tmp_path, capsys):
    path = tmp_path / "t.jsonl"
    source = """
        CMP.u32.ne p1, sr_warp_id, c_one
        @p1 MOVI v0, 1
        NOP
        ADD.u32 v1, v0, v0
        EXIT
    """
    with pytest.raises(PoisonError):
        record_run(path, source, block=(32, 1))
    text = output_of(capsys, "show", path, "--fault", "--tail", 2)
    lines = [line for line in text.splitlines() if line.startswith("warp")]
    assert [line.split("exec")[0] for line in lines] == [
        "warp 0/0/1 seq 1 pc 1 ",
        "warp 0/0/1 seq 2 pc 2 ",
    ]
    assert "Run: fault: core 0 workgroup (0, 0) warp 1 pc 3" in text


def test_errors(tmp_path, divergent, capsys):
    warp = ["-w", "7/7/0"]
    for args, message in [
        (["profile", str(tmp_path / "none.jsonl")], "none.jsonl"),
        (["warps", str(divergent), *warp], "no such warp"),
        (["state", str(divergent), *warp], "no such warp"),
        (["show", str(divergent), "--fault"], "did not fault"),
        (["state", str(divergent), "-w", "0/0/0", "--seq", "99"], "only 17"),
    ]:
        assert main(args) == 2
        assert message in capsys.readouterr().err


def test_report(tmp_path, divergent, capsys):
    data = report_data(Trace(divergent))
    assert data["lanes"] == [0, 0, 0, 0, 4, 0, 0, 0, 12]
    assert data["causes"] == [[6, "SAVEXEC s1, p1", 16]]
    assert (data["warpCount"], data["pathCount"], len(data["warps"])) == (4, 2, 4)
    assert data["clock"] is None  # the simulator has no times
    assert [row["group"] for row in data["code"]] == (
        "move math move math move lanes lanes flow math math flow lanes flow flow".split()
    )
    assert [(loop["head"], loop["end"]) for loop in data["loops"]] == [(8, 10)]
    assert {arrow["to"]: arrow["from"] for arrow in data["arrows"]} == {8: [10], 11: [7]}
    output_of(capsys, "report", divergent)
    page = divergent.with_suffix(".html").read_text(encoding="utf-8")
    embedded = re.search(r'id="data">(.*?)</script>', page, re.S)[1]
    assert json.loads(embedded) == json.loads(json.dumps(data))
    assert json.loads(divergent.with_suffix(".json").read_text(encoding="utf-8")) == json.loads(
        embedded
    )
    text = divergent.with_suffix(".md").read_text(encoding="utf-8")
    assert "| 6 | SAVEXEC s1, p1 | 16 |" in text and "ran to completion" in text
    assert len(re.findall(r"^\| \d+ \|.* \|$", text.split("## Program")[1], re.M)) == len(
        data["code"]
    )
    assert "http" not in page  # it must work offline
    for name, _ in data["groups"]:
        assert page.count(f"--{name}: #") == 2  # a color for light and one for dark mode


def test_report_explains_the_kernel(tmp_path):
    path = tmp_path / "x.jsonl"
    record_run(path, "EXIT", about="Does <nothing>.")
    data = report_data(Trace(path))
    assert data["about"] == "Does <nothing>." and "Does <nothing>." in summary(data)
    record_run(path, "EXIT")
    data = report_data(Trace(path))
    assert "about" not in Trace(path).header and data["about"] is None
    assert "None" not in summary(data)


def test_report_of_a_program_with_illegal_words(tmp_path, divergent):
    """An RTL trace may come with a program that holds data after its end."""
    program = tmp_path / "k.hex"
    program.write_text(parse(DIVERGENT).hex(1) + "\n" + "0" * 16 + "\n", encoding="utf-8")
    data = report_data(Trace(divergent, program))
    row = data["code"][-1]
    assert f"| {row['pc']} | 0 |" in summary(data)
    assert (row["group"], row["to"], row["count"]) == (None, None, 0)


def test_traces_by_name(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert "No traces yet" in output_of(capsys)
    assert main(["profile"]) == 2
    assert "recorded: none" in capsys.readouterr().err

    folder = tmp_path / "build" / "trace"
    for seconds, name in enumerate(["one-1.jsonl", "two-1.jsonl.gz", "two-2.jsonl", "plain.jsonl"]):
        record_run(folder / name, "EXIT", grid=(seconds + 1, 1))
        os.utime(folder / name, (1000 + seconds, 1000 + seconds))
    for name, trace in [
        ("one", "one-1.jsonl"), ("one-1", "one-1.jsonl"), ("two-1", "two-1.jsonl.gz"),
        ("plain", "plain.jsonl"), (None, "plain.jsonl"),
        (str(folder / "one-1.jsonl"), "one-1.jsonl"),
    ]:  # fmt: skip
        assert find_trace(name).name == trace
    for name, message in [("two", "choose one of two-1, two-2"), ("on", "recorded: one-1, plain")]:
        with pytest.raises(TraceError, match=message):
            find_trace(name)

    lines = output_of(capsys, "list").splitlines()
    assert [line.split()[0] for line in lines[1:5]] == ["plain", "two-2", "two-1", "one-1"]
    assert main(["profile"]) == 0
    captured = capsys.readouterr()
    assert "newest trace: plain" in captured.err and "4 instructions" in captured.out
    assert "1 instructions" in output_of(capsys, "profile", "one")
    assert main(["diff", "one", "two-1"]) == 1


def test_warp_notation(divergent, capsys):
    """The tools print warps as they accept them."""
    text = output_of(capsys, "warps", divergent)
    names = re.findall(r"warp (\d+/\d+/\d+)$", text, re.M)
    assert sorted(names) == ["0/0/0", "0/0/1", "1/0/0", "1/0/1"]
    for name in names:
        assert f"warp {name}: " in output_of(capsys, "warps", divergent, "-w", name)
    text = output_of(capsys, "warps", divergent, "-w", "1/0")
    assert re.findall(r"^warp (\S+):", text, re.M) == ["1/0/0", "1/0/1"]
    assert main(["state", str(divergent), "-w", "1/0"]) == 2
    for bad in ("1", "1,0,0", "a/b"):
        with pytest.raises(SystemExit):
            main(["warps", str(divergent), "-w", bad])


def test_simulator_runs_sources_and_names_traces(tmp_path, small, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "k.s").write_text("ADD.i32 v20, sr_lane_id, sr_lane_id\nEXIT", encoding="utf-8")
    assert core_module.main(["k.s", "--trace"]) == 0
    trace = Trace(tmp_path / "build" / "trace" / "k.jsonl")
    assert trace.header["kernel"]["vgpr_count"] == 21
    assert len(list(trace)) == 2
    assert "trace: " in capsys.readouterr().out
    assert core_module.main(["k.s", "--vgprs", "20"]) == 1  # an explicit count is respected
    (tmp_path / "k.s").write_text("SFU.f16.rcp v0, c_one\nEXIT", encoding="utf-8")
    assert core_module.main(["k.s", "--target", small]) == 1
    assert "stage" in capsys.readouterr().err

    (tmp_path / "k.s").write_text("NOP\nADD.u32 v0, v0, v0\nEXIT", encoding="utf-8")
    assert core_module.main(["k.s", "--trace"]) == 1
    hint = capsys.readouterr().err.splitlines()[-1]
    assert "seq 0 pc 0" in output_of(capsys, *hint.partition("just trace ")[2].split())


def test_reports_open_in_the_browser(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    assert examples_main(["gradient", "--size", "8", "8", "--report"]) == 0
    page = tmp_path / "build" / "trace" / "gradient-1.html"
    assert page.is_file() and opened == [page.as_uri()]
    capsys.readouterr()
    output_of(capsys, "report", "gradient")
    assert len(opened) == 1
    output_of(capsys, "report", "gradient", "--open")
    assert len(opened) == 2


def test_examples_app_writes_traces(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert examples_main(["matmul", "--size", "8", "8", "--trace"]) == 0
    capsys.readouterr()
    for n in (1, 2, 3):
        assert "ran to completion" in output_of(capsys, "profile", f"matmul-{n}")


def test_times_of_a_trace_from_the_rtl(divergent, tmp_path, capsys):
    """`times` needs `cycles` in the records, and `diff` ignores them (SIM-013)."""
    assert main(["times", str(divergent)]) == 2
    assert "no times" in capsys.readouterr().err
    records = [json.loads(line) for line in divergent.read_text(encoding="utf-8").splitlines()]
    steps = records[1:-1]
    passed = {"enter": 0, "ready": 5, "issue": 5, "first": 7, "last": 10, "done": 17, "write": 20}
    for record in steps:
        start = 10 * record["issue_seq_id"]
        record["cycles"] = {name: start + at for name, at in passed.items()}
    path = tmp_path / "timed.jsonl"
    path.write_text("\n".join(map(json.dumps, records)) + "\n", encoding="utf-8")
    text = output_of(capsys, "times", path, "--top", 1)
    assert f"{10 * max(record['issue_seq_id'] for record in steps) + 20} cycles" in text
    assert re.search(r" 3\.0 +5\.0 +2\.0 ", text)  # 10 cycles after the one before
    output_of(capsys, "diff", divergent, path)  # no difference
