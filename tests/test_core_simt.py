"""Stage 1 interpreter tests: predicates, EXEC, calls, barriers, LDS, CONST, atomics and races."""

import json

import numpy as np
import pytest
from test_core import BASE, EDGE, start, trace_of, words_at

from sim import core
from sim.asm import parse
from sim.core import KernelDescriptor, read_hex, run
from sim.memory import Memory
from sim.sanitizers import ControlFault, MemoryFault, PoisonError, RaceError
from sim.target import load_targets

# p1 holds in even lanes and p2 in lanes 0-3.
SETUP = """
    AND.u32 v7, sr_lane_id, c_one
    CMP.u32.eq p1, v7, sr_zero
    CMP.u32.lt p2, sr_lane_id, c_four
"""
EVEN, LOW = 0x55, 0x0F


def finish(source, **options):
    """Run one warp and return it with its core."""
    c = start(source, **options)
    c.dispatch()
    warp = c.ready[0]
    c.run()
    return c, warp


def vector(c, reg):
    return [c.vgprs[lane][reg] for lane in range(8)]


def mask(bits):
    return sum(1 << lane for lane, bit in enumerate(bits) if bit)


COMPARE = {"eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal}
COMPARE |= {"gt": np.greater, "ge": np.greater_equal}


@pytest.mark.parametrize("type_", ["u32", "i32", "q16_16", "q8_24"])  # DEC-008
@pytest.mark.parametrize("name", COMPARE)
def test_compare(name, type_):
    pairs = np.array([(a, b) for a in EDGE for b in EDGE], np.uint32)
    body = "".join(
        f"MOVI v0, {a}\nMOVI v1, {b}\nCMP.{type_}.{name} p1, v0, v1\nVOTE.all s0, p1\n"
        f"ST.b32.glob [s9 + sr_zero + {4 * n}], s0\n"
        for n, (a, b) in enumerate(pairs.tolist())
    )
    c = start(f"MOVI s9, {BASE}\n{body}EXIT", size=4 * len(pairs))
    c.run()
    typed = pairs.view(np.int32) if type_ != "u32" else pairs
    expected = COMPARE[name](typed[:, 0], typed[:, 1])
    assert words_at(c, len(pairs)) == expected.astype(int).tolist()


@pytest.mark.parametrize("type_", ["u32", "i32", "q16_16", "q8_24"])  # DEC-008
@pytest.mark.parametrize(("name", "reference"), [("MIN", np.minimum), ("MAX", np.maximum)])
def test_min_max(name, reference, type_):
    pairs = np.array([(a, b) for a in EDGE for b in EDGE], np.uint32)
    body = "".join(
        f"MOVI v0, {a}\nMOVI v1, {b}\n{name}.{type_} v2, v0, v1\n"
        f"ST.b32.glob [s9 + sr_zero + {4 * n}], v2\n"
        for n, (a, b) in enumerate(pairs.tolist())
    )
    c = start(f"MOVI s9, {BASE}\n{body}EXIT", size=4 * len(pairs))
    c.run()
    typed = pairs.view(np.int32) if type_ != "u32" else pairs
    expected = reference(typed[:, 0], typed[:, 1]).view(np.uint32)
    assert words_at(c, len(pairs)) == expected.tolist()


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("PLOG.and p3, p1, p2", EVEN & LOW),
        ("PLOG.or p3, p1, p2", EVEN | LOW),
        ("PLOG.xor p3, p1, p2", EVEN ^ LOW),
        ("PLOG.and p3, p1, ~p2", EVEN & ~LOW),
        ("PLOG.and p3, p0, ~p1", 0xAA),  # NOT
        ("PLOG.or p3, p1, ~p0", EVEN),  # MOV
    ],
)
def test_predicate_logic(operation, expected):
    """DEC-001: p0 and ~p0 are constant sources."""
    _, warp = finish(f"{SETUP}{operation}\nEXIT")
    assert mask(warp.preds[3]) == expected


def test_compare_leaves_inactive_lanes_unchanged():
    """ARCH-020 and DEC-020, for lanes masked by the guard and by EXEC."""
    source = f"""{SETUP}
        PLOG.and p3, p0, p0
        @p2 PLOG.and p3, p0, ~p0
        CMP.u32.eq p4, sr_zero, sr_zero
        SAVEXEC s0, p2
        CMP.u32.ne p4, sr_zero, sr_zero
        CMP.u32.eq p5, sr_zero, sr_zero
        SETEXEC s0
        EXIT
    """
    _, warp = finish(source)
    assert mask(warp.preds[3]) == mask(warp.preds[4]) == 0xF0
    assert warp.preds[5] == [True] * 4 + [None] * 4


def test_vote():
    """ISA-042, including EXEC == 0. Poisoned lanes outside EXEC are not read."""
    source = f"""{SETUP}
        VOTE.ballot s0, p1
        VOTE.any s1, p1
        VOTE.all s2, p1
        SAVEXEC s3, p2
        CMP.u32.eq p4, sr_zero, sr_zero
        VOTE.ballot s4, ~p1
        VOTE.all s5, p4
        SAVEXEC s6, ~p0
        VOTE.ballot s7, p4
        VOTE.any s8, p4
        VOTE.all s9, p4
        SETEXEC s3
        EXIT
    """
    _, warp = finish(source)
    assert warp.sgprs[:10] == [EVEN, 1, 0, 0xFF, 0x0A, 1, LOW, 0, 0, 1]


def test_select_reads_only_the_chosen_source():
    """ISA-016. v0 is written only where p1 holds, and v1 only where it does not."""
    source = f"{SETUP}@p1 MOVI v0, 1\n@~p1 MOVI v1, 2\nSEL.u32 v2, v0, v1, p1\nEXIT"
    c, _ = finish(source)
    assert vector(c, 2) == [1, 2] * 4
    with pytest.raises(PoisonError, match="v1 lane 0"):
        start(source.replace("v1, p1", "v1, ~p1")).run()


def test_exec_masks_writes_and_scalars_ignore_it():
    """ARCH-020, ARCH-021 and ARCH-031."""
    source = f"""{SETUP}
        MOVI v0, 1
        SAVEXEC s0, ~p0
        MOVI v0, 2
        MOVI s1, 3
        ADD.u32 s2, sr_exec, sr_zero
        SETEXEC s0
        EXIT
    """
    c, warp = finish(source)
    assert vector(c, 0) == [1] * 8
    assert warp.sgprs[:3] == [0xFF, 3, 0]


def test_exec_branches():
    """ISA-044: each branches only if it leaves EXEC at 0, also when EXEC was 0 before."""
    source = f"""{SETUP}
        SAVEXEC s0, p2, .bad        // lanes 0-3 stay
        SETEXEC.xor s0, .bad        // lanes 4-7
        SETEXEC.xor sr_exec, .a     // none
    .bad:
        MOVI s9, 1
    .a: SAVEXEC s1, p0, .b          // still none
        MOVI s9, 1
    .b: SETEXEC sr_zero, .c         // still none
        MOVI s9, 1
    .c: SETEXEC.xor s0, .bad        // all lanes
        SETEXEC sr_zero             // no target: the next instruction follows
        MOVI s2, 7
        SETEXEC s0, .bad
        EXIT
    """
    _, warp = finish(source)
    assert warp.sgprs[:3] == [0xFF, 0, 7]
    assert warp.sgprs[9] is None
    records = [json.loads(line) for line in trace_of(source).splitlines()]
    masks = [r["rd_writes"]["exec"] for r in records if "exec" in r["rd_writes"]]
    assert masks == [0x0F, 0xF0, 0, 0, 0, 0xFF, 0, 0xFF]


def test_exec_branch_equals_the_separate_instructions():
    """DEC-068: if/else in the new and the old form, for every mask, inside another block."""
    setup = """
        LD.b32.const s8, [sr_zero + sr_zero + 0]
        SHR.u32 v1, s8, sr_lane_id
        AND.u32 v1, v1, c_one
        CMP.u32.ne p1, v1, sr_zero
        CMP.u32.lt p2, sr_lane_id, c_four
        MOVI v0, 0
        MOVI s2, 0
        SAVEXEC s7, p2
    """
    then, other = (f"ADD.u32 v0, v0, {n}\nADD.u32 s2, s2, {n}\n" for n in ("c_one", "c_sixteen"))
    end = "SETEXEC s0\nADD.u32 s3, sr_exec, sr_zero\nSETEXEC s7\nEXIT"
    new = f"SAVEXEC s0, p1, .e\n{then}.e: SETEXEC.xor s0, .f\n{other}.f: {end}"
    old = f"""
        SAVEXEC s0, p1
        BRA.none .e
        {then}
    .e: XOR.u32 s1, s0, sr_exec
        SETEXEC s1
        BRA.none .f
        {other}
    .f: {end}"""
    for bits in range(256):
        results = []
        for body in (new, old):
            c, warp = finish(setup + body, const=4, data=bytes([bits, 0, 0, 0]))
            results.append((vector(c, 0), warp.sgprs[2:4], warp.exec))
        expected = [(1 if bits >> n & 1 else 16) if n < 4 else 0 for n in range(8)]
        taken = (1 if bits & 15 else 0) + (16 if bits & 15 != 15 else 0)
        assert results == [(expected, [taken, 0x0F], 0xFF)] * 2


def test_call_and_return():
    """DEC-015: a nested call, with links in different registers."""
    source = """
        MOVI s0, 1
        CALL s8, .outer
        ADD.u32 s0, s0, c_one
        EXIT
    .outer:
        CALL s9, .inner
        SHL.u32 s0, s0, c_one
        RET s8
    .inner:
        ADD.u32 s0, s0, c_four
        RET s9
    """
    _, warp = finish(source)
    assert warp.sgprs[0] == ((1 + 4) << 1) + 1


FAULTS = {
    "SIM-003 BAR in a divergent block": (
        f"{SETUP}SAVEXEC s0, p1\nBAR",
        ControlFault,
        "BAR with EXEC=0x55",
    ),
    "SIM-003 EXIT in a divergent block": (
        f"{SETUP}SAVEXEC s0, p1\nEXIT",
        ControlFault,
        "EXIT with EXEC=0x55",
    ),
    "DEC-038 SETEXEC outside the launch mask": (
        "MOVI s0, 0x100\nSETEXEC s0",
        ControlFault,
        "0x00000100 enables lanes",
    ),
    "DEC-068 SETEXEC.xor outside the launch mask": (
        "MOVI s0, 0x1ff\nSETEXEC.xor s0",
        ControlFault,
        "0x00000100 enables lanes",
    ),
    "SIM-003 loop with EXEC == 0": (
        "SAVEXEC s0, ~p0\n.a: BRA.none .a",
        ControlFault,
        "no EXIT after .*EXEC=0x00",
    ),
    "SIM-003 return to nowhere": ("MOVI s0, 99\nRET s0", ControlFault, "outside the program"),
    "SIM-002 LDS": ("LD.b32.lds v0, [sr_zero + sr_zero + 0]", PoisonError, "memory at 0x00000000"),
    "SIM-002 atomic": (
        "ATOM_ADD.u32.lds v0, [sr_zero + sr_zero + 0], c_one",
        PoisonError,
        "memory",
    ),
    "DEC-037 LDS bound": (
        "ST.b32.lds [sr_zero + sr_zero + 64], sr_zero",
        MemoryFault,
        "64 bytes of LDS",
    ),
    "DEC-014 CONST bound": (
        "LD.b32.const s0, [sr_zero + sr_zero + 16]",
        MemoryFault,
        "outside the 16 bytes of CONST",
    ),
    "DEC-014 negative CONST offset": (
        "LD.b32.const s0, [sr_zero + sr_zero + -4]",
        MemoryFault,
        "of CONST",
    ),
    "SIM-005 lanes disagree in LDS": (
        "ST.b32.lds [sr_zero + sr_zero + 0], sr_lane_id",
        RaceError,
        "lanes 0 and 1",
    ),
}


@pytest.mark.parametrize(("source", "error", "message"), FAULTS.values(), ids=FAULTS.keys())
def test_faults(source, error, message):
    with pytest.raises(error, match=message):
        start(source, lds=64, const=16, data=bytes(16), step_budget=50).run()


@pytest.mark.parametrize("seed", [None, 1, 2, 3])
def test_barrier_deadlock(seed):
    """SIM-003: warp 1 exits without reaching the barrier, before or after warp 0 waits."""
    for delay in ("NOP\n" * 4, ""):
        source = f"BRA.nz sr_warp_id, .out\nBAR\nEXIT\n.out:\n{delay}EXIT"
        with pytest.raises(ControlFault, match="can never complete"):
            start(source, block=(16, 1), seed=seed).run()


@pytest.mark.parametrize("seed", range(5))
def test_barrier_orders_a_workgroup(seed):
    """ARCH-043: warp 1 reads what warp 0 wrote, in both memories."""
    source = f"""
        MOVI s0, {BASE}
        BRA.nz sr_warp_id, .wait
        ST.b32.glob [s0 + sr_zero + 0], c_three
        ST.b32.lds [sr_zero + sr_zero + 0], c_four
    .wait:
        BAR
        LD.b32.glob s1, [s0 + sr_zero + 0]
        LD.b32.lds s2, [sr_zero + sr_zero + 0]
        ADD.u32 s1, s1, s2
        SHL.u32 s3, sr_warp_id, c_two
        ST.b32.glob [s0 + s3 + 4], s1
        EXIT
    """
    c = start(source, block=(16, 1), lds=16, seed=seed)
    c.run()
    assert words_at(c, 3) == [3, 7, 7]
    with pytest.raises((RaceError, PoisonError)):
        start(source.replace("BAR", "NOP"), block=(16, 1), lds=16, seed=seed).run()


def test_waiting_does_not_use_the_step_budget():
    source = "BRA.z sr_warp_id, .wait\n" + "NOP\n" * 40 + ".wait:\nBAR\nEXIT"
    start(source, block=(16, 1), step_budget=43).run()


STORE_WARP = f"MOVI s0, {BASE}\nST.b32.glob [s0 + sr_zero + 0], c_one\n"
ONE_AT_A_TIME = {"vgprs": 64, "block": (64, 1)}  # each workgroup fills the register pool


@pytest.mark.parametrize("seed", [None, 1, 2])
def test_equal_values_still_race(seed):
    """DEC-042."""
    with pytest.raises(RaceError, match="of the same workgroup"):
        start(STORE_WARP + "EXIT", block=(16, 1), seed=seed).run()


@pytest.mark.parametrize("seed", [None, 1, 2])
def test_barrier_does_not_clear_cross_workgroup_conflicts(seed):
    """DEC-042 guardrail, for workgroups that overlap in time."""
    source = f"MOVI s0, {BASE}\nBAR\nST.b32.glob [s0 + sr_zero + 0], c_one\nBAR\nEXIT"
    start(source, seed=seed).run()
    with pytest.raises(RaceError, match="by workgroup .*nothing orders workgroups"):
        start(source, grid=(2, 1), seed=seed).run()


def test_cross_workgroup_conflicts_outlive_a_workgroup():
    """DEC-042: the second workgroup starts only after the first has finished."""
    source = f"""
        BRA.nz sr_warp_id, .end
        MOVI s0, {BASE}
        BRA.nz sr_bid_x, .read
        ST.b32.glob [s0 + sr_zero + 0], c_one
        BRA .end
    .read:
        LD.b32.glob s1, [s0 + sr_zero + 0]
    .end:
        BAR
        EXIT
    """
    c = start(source, grid=(2, 1), **ONE_AT_A_TIME)
    c.dispatch()
    assert {w.group.id for w in c.ready} == {(0, 0)}
    with pytest.raises(RaceError, match=r"by workgroup \(0, 0\)"):
        c.run()


@pytest.mark.parametrize("seed", [None, 1, 2])
def test_lds_is_private_to_each_workgroup(seed):
    """DEC-042 guardrail and DEC-037: the same LDS address in many workgroups never conflicts."""
    source = f"""
        ST.b32.lds [sr_zero + sr_zero + 0], sr_bid_x
        BAR
        LD.b32.lds s1, [sr_zero + sr_zero + 0]
        MOVI s0, {BASE}
        SHL.u32 s2, sr_bid_x, c_two
        ST.b32.glob [s0 + s2 + 0], s1
        EXIT
    """
    c = start(source, grid=(12, 1), lds=4, seed=seed)
    c.run()
    assert words_at(c, 12) == list(range(12))


def test_lds_is_poisoned_for_each_workgroup():
    """ARCH-045."""
    source = """
        BRA.nz sr_bid_x, .read
        ST.b32.lds [sr_zero + sr_zero + 0], c_one
        EXIT
    .read:
        LD.b32.lds s0, [sr_zero + sr_zero + 0]
        EXIT
    """
    with pytest.raises(PoisonError, match=r"workgroup \(1, 0\)"):
        start(source, grid=(2, 1), lds=4).run()


def test_lds_limits_resident_workgroups():
    """ARCH-045: 16 KB hold three workgroups of 5000 bytes."""
    c = start("EXIT", grid=(7, 1), lds=5000)
    c.dispatch()
    assert len(c.ready) == 3
    assert c.run().instructions == 7


ATOMIC = f"MOVI s0, {BASE}\nATOM_ADD.u32.glob v0, [s0 + sr_zero + 0], c_one\n"


@pytest.mark.parametrize("seed", [None, 1, 2])
def test_atomics_never_race_with_each_other(seed):
    """DEC-042 guardrail, within and across workgroups. Each old value is handed out once."""
    source = f"""{ATOMIC}
        SHL.u32 v0, v0, c_two
        ST.b32.glob [s0 + v0 + 4], c_one
        EXIT
    """
    c = start(source, block=(16, 1), grid=(3, 1), data=bytes(4), seed=seed)
    c.run()
    assert words_at(c, 49) == [48] + [1] * 48


@pytest.mark.parametrize(
    "plain", ["LD.b32.glob s1, [s0 + sr_zero + 0]", "ST.b32.glob [s0 + sr_zero + 0], c_one"]
)
@pytest.mark.parametrize("shape", [{"block": (16, 1)}, {"grid": (2, 1)}])
@pytest.mark.parametrize("seed", [None, 1, 2])
def test_atomic_races_with_plain_access(plain, shape, seed):
    """DEC-045."""
    who = "sr_warp_id" if "block" in shape else "sr_bid_x"
    source = f"MOVI s0, {BASE}\nBRA.nz {who}, .plain\n{ATOMIC}EXIT\n.plain:\n{plain}\nEXIT"
    with pytest.raises(RaceError, match="atomic add"):
        start(source, data=bytes(4), seed=seed, **shape).run()


def test_atomic_lane_order_and_wrap():
    """ARCH-044: lanes apply in ascending order, and inactive lanes do nothing."""
    source = f"""{SETUP}
        MOVI s0, {BASE}
        @p1 ATOM_ADD.u32.glob v0, [s0 + sr_zero + 0], sr_lane_id
        EXIT
    """
    c, _ = finish(source, data=(0xFFFFFFFF).to_bytes(4, "little"))
    assert vector(c, 0) == [0xFFFFFFFF, None, 0xFFFFFFFF, None, 1, None, 5, None]
    assert words_at(c, 1) == [11]


def test_scalar_atomic_adds_once_even_without_active_lanes():
    """DEC-035."""
    source = f"""
        MOVI s0, {BASE}
        SAVEXEC s1, ~p0
        ATOM_ADD.u32.glob s2, [s0 + sr_zero + 0], c_four
        ATOM_ADD.u32.glob v0, [s0 + sr_zero + 0], c_four
        SETEXEC s1
        EXIT
    """
    c, warp = finish(source, data=bytes([1, 0, 0, 0]))
    assert (warp.sgprs[2], words_at(c, 1)) == (1, [5])


def test_const_is_relative_and_shared_by_workgroups():
    """ARCH-041."""
    load = "LD.u16.const s1, [sr_zero + c_two + 4]\n"
    c, warp = finish(load + "EXIT", grid=(3, 1), const=16, data=bytes(range(16)))
    assert warp.sgprs[1] == 0x0706


@pytest.mark.parametrize("space", ["glob", "lds"])
@pytest.mark.parametrize(
    ("write", "offset", "hits"),
    [
        ("ST.u8.{} [s0 + sr_zero + {}], c_one", 3, False),
        ("ST.u8.{} [s0 + sr_zero + {}], c_one", 4, True),
        ("ST.u8.{} [s0 + sr_zero + {}], c_one", 8, True),
        ("ST.u8.{} [s0 + sr_zero + {}], c_one", 9, False),
        ("ST.b32.{} [s0 + sr_zero + {}], c_one", 0, False),
        ("ST.b32.{} [s0 + sr_zero + {}], c_one", 8, True),  # only its first byte is CONST
        ("ATOM_ADD.u32.{} s1, [s0 + sr_zero + {}], c_one", 4, True),
        ("ATOM_ADD.u32.{} v0, [s0 + sr_zero + {}], c_one", 8, True),
        ("ATOM_ADD.u32.{} v0, [s0 + sr_zero + {}], c_one", 12, False),
    ],
)
def test_a_launch_cannot_write_its_constants(space, write, offset, hits):
    """ARCH-046: CONST is bytes 4 to 8 of the buffer. LDS has its own addresses."""
    memory = Memory()
    buffer = memory.alloc(16)
    memory.write(buffer, bytes(16))
    base = buffer if space == "glob" else 0
    zero = "ST.b32.lds [sr_zero + sr_zero + {}], sr_zero\n"
    source = "".join(zero.format(n) for n in range(0, 16, 4))
    source += f"MOVI s0, {base}\n{write.format(space, offset)}\nEXIT"
    words = read_hex(parse(source).hex(1))
    launch = KernelDescriptor((8, 1), 1, lds_bytes=16, const_base=buffer + 4, const_size=5)
    if hits and space == "glob":
        with pytest.raises(MemoryFault, match="which is CONST in this launch"):
            run(words, launch, memory)
        assert memory.read(buffer, 16) == bytes(16)
    else:
        run(words, launch, memory)


def test_a_launch_sees_constants_written_by_an_earlier_one():
    """ARCH-046."""
    memory = Memory()
    table, result = memory.alloc(4), memory.alloc(4)
    write = f"MOVI s0, {table}\nMOVI v0, 42\nST.b32.glob [s0 + sr_zero + 0], v0\nEXIT"
    run(read_hex(parse(write).hex(1)), KernelDescriptor((8, 1), 1), memory)
    copy = f"MOVI s0, {result}\nLD.b32.const s1, [sr_zero + sr_zero + 0]\n"
    copy += "ST.b32.glob [s0 + sr_zero + 0], s1\nEXIT"
    launch = KernelDescriptor((8, 1), 1, const_base=table, const_size=4)
    run(read_hex(parse(copy).hex(1)), launch, memory)
    assert memory.read(result, 4) == bytes([42, 0, 0, 0])


def test_lds_bank_conflicts(small):
    """SIM-006 and DEC-051: lanes of one beat conflict when they need the same bank."""

    def conflicts(stride, target, instruction="NOP", exec_mask=0xFF):
        source = f"""
            MOVI s0, {stride}
            MUL.u32 v0, sr_lane_id, s0
            MOVI s1, {exec_mask}
            SETEXEC s1
            ST.b32.lds [v0 + sr_zero + 0], c_one
            {instruction}
            MOVI s1, 0xFF
            SETEXEC s1
            EXIT
        """
        return start(source, lds=512, target=target).run().lds_bank_conflicts

    for target in load_targets():  # with the small one
        assert conflicts(4, target) == 0, "unit stride never conflicts (TGT-003)"
    assert conflicts(32, "reference") == 2 * 3  # 2 beats of 4 lanes, all in bank 0
    assert conflicts(16, "reference") == 2 * 2  # banks 0, 4, 0, 4
    assert conflicts(32, "ecp5_85f") == 4 * 1  # 4 beats of 2 lanes
    assert conflicts(8, "ecp5_85f") == 0  # banks 0, 2
    assert conflicts(32, small) == 0  # one lane per beat
    # Inactive lanes leave gaps: lanes 0, 2, 4 and 6 are in 4 different beats.
    assert conflicts(32, "ecp5_85f", exec_mask=0x55) == 0
    assert conflicts(32, "reference", exec_mask=0x55) == 2 * 1
    same_word = "[sr_zero + sr_zero + 0]"
    assert conflicts(4, "reference", f"LD.b32.lds v1, {same_word}") == 0
    assert conflicts(4, "reference", f"ATOM_ADD.u32.lds v1, {same_word}, c_one") == 2 * 3


def test_trace_includes_predicates_and_exec():
    """SIM-007."""
    source = "CMP.u32.lt p1, sr_lane_id, c_two\nSAVEXEC s0, p1\nSETEXEC s0\nEXIT"
    records = [json.loads(line) for line in trace_of(source).splitlines()]
    assert records[0]["rd_writes"] == {"p1": [True, True] + [False] * 6}
    assert records[1]["rd_writes"] == {"s0": 255, "exec": 3}
    assert (records[2]["exec_mask"], records[2]["rd_writes"]) == (3, {"exec": 255})


def test_random_schedules_are_reproducible_across_barriers():
    source = "NOP\nBAR\nNOP\nBAR\nEXIT"
    options = {"block": (32, 1), "grid": (3, 1)}
    first, again, other = (trace_of(source, seed=s, **options) for s in (5, 5, 6))
    assert first == again != other


def test_cli_lds_and_const(tmp_path):
    program, constants, out = (tmp_path / name for name in ("k.hex", "c.bin", "out.bin"))
    source = f"""
        MOVI s0, {BASE}
        LD.b32.const s1, [sr_zero + sr_zero + 4]
        ST.b32.lds [sr_zero + sr_zero + 12], s1
        LD.b32.lds s2, [sr_zero + sr_zero + 12]
        ST.b32.glob [s0 + sr_zero + 0], s2
        EXIT
    """
    program.write_text(parse(source).hex(1), encoding="utf-8")
    constants.write_bytes(bytes(range(8)))
    args = [str(program), "--lds", "16", "--const", str(constants), "--buffer-bytes", "4"]
    assert core.main([*args, "--dump", str(out)]) == 0
    assert out.read_bytes() == bytes([4, 5, 6, 7])
