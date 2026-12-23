"""Stage 0 interpreter tests: instruction semantics, launch rules, sanitizers and trace."""

import io
import json
from dataclasses import replace

import numpy as np
import pytest

from sim import core
from sim.asm import parse
from sim.core import HANDLERS, Core, KernelDescriptor
from sim.isa import IllegalInstruction, load
from sim.memory import Memory
from sim.sanitizers import (
    ControlFault,
    MemoryFault,
    PoisonError,
    RaceError,
    RegisterFault,
    jsonl_sink,
)
from sim.target import load_target

BASE = 0x1000  # address of the first buffer in a default Memory
EDGE = [0, 1, 2, 31, 32, 33, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFF, 0xDEADBEEF]


def start(
    source, block=(8, 1), grid=(1, 1), vgprs=8, size=256, data=None, lds=0, const=0, **options
):
    """A core ready to run `source`, with one buffer at BASE whose first `const` bytes are CONST."""
    memory = Memory()
    memory.alloc(size)
    if data is not None:
        memory.write(BASE, data)
    words = parse(source).words()
    kernel = KernelDescriptor(
        block, vgprs, grid, lds_bytes=lds, const_base=BASE if const else 0, const_size=const
    )
    return Core(words, kernel, memory, **options)


def words_at(c, count, addr=BASE):
    return np.frombuffer(c.memory.read(addr, 4 * count), np.uint32).tolist()


def test_every_instruction_has_a_handler():
    assert set(HANDLERS) == {op.name for op in load().ops}


def high_half(dtype, wide):
    def reference(a, b):
        return (a.view(dtype).astype(wide) * b.view(dtype).astype(wide) >> 32).astype(np.uint32)

    return reference


# Independent references: NumPy fixed-width arithmetic.
REFERENCE = {
    "ADD.u32": lambda a, b: a + b,
    "ADD.i32": lambda a, b: a + b,
    "SUB.u32": lambda a, b: a - b,
    "SUB.i32": lambda a, b: a - b,
    "MUL.u32": lambda a, b: a * b,
    "MUL.i32": lambda a, b: a * b,
    "MULHI.u32": high_half(np.uint32, np.uint64),
    "MULHI.i32": high_half(np.int32, np.int64),
    "ADD.q16_16": lambda a, b: a + b,  # DEC-008: fixed-point behaves as i32
    "SUB.q8_24": lambda a, b: a - b,
    "AND.u32": np.bitwise_and,
    "OR.u32": np.bitwise_or,
    "XOR.u32": np.bitwise_xor,
    "SHL.u32": lambda a, b: a << (b % 32),
    "SHR.u32": lambda a, b: a >> (b % 32),
    "SHR.i32": lambda a, b: (a.view(np.int32) >> (b % 32).view(np.int32)).view(np.uint32),
}


@pytest.mark.parametrize("bank", ["vector", "scalar"])
@pytest.mark.parametrize("name", REFERENCE)
def test_alu(name, bank):
    """ISA-023 and DEC-017 for shifts, wrapping for the rest, in both register banks."""
    pairs = np.array([(a, b) for a in EDGE for b in EDGE], np.uint32)
    r = "v" if bank == "vector" else "s"
    body = "".join(
        f"MOVI {r}0, {a}\nMOVI {r}1, {b}\n{name} {r}2, {r}0, {r}1\n"
        f"ST.b32.glob [s9 + sr_zero + {4 * n}], {r}2\n"
        for n, (a, b) in enumerate(pairs.tolist())
    )
    c = start(f"MOVI s9, {BASE}\n{body}EXIT", size=4 * len(pairs))
    c.run()
    assert words_at(c, len(pairs)) == REFERENCE[name](pairs[:, 0], pairs[:, 1]).tolist()


@pytest.mark.parametrize(
    ("load_type", "offset", "expected"),
    [
        ("b32", 0, 0x80FF7F01),
        ("u8", 3, 0x80),
        ("i8", 3, 0xFFFFFF80),
        ("i8", 1, 0x7F),
        ("u16", 2, 0x80FF),
        ("i16", 2, 0xFFFF80FF),
        ("i16", 0, 0x7F01),
    ],
)
def test_load_extension_and_byte_order(load_type, offset, expected):
    """DEC-002 and DEC-018. The address uses a negative immediate (DEC-016)."""
    source = f"""
        MOVI s0, {BASE + 16}
        LD.{load_type}.glob v0, [s0 + sr_zero + {offset - 16}]
        LD.{load_type}.glob s1, [s0 + sr_zero + {offset - 16}]
        ST.b32.glob [s0 + sr_zero + 0], v0
        ST.b32.glob [s0 + sr_zero + 4], s1
        EXIT
    """
    c = start(source, data=bytes([0x01, 0x7F, 0xFF, 0x80]))
    c.run()
    assert words_at(c, 2, BASE + 16) == [expected, expected]


def test_sub_word_store_truncates_and_leaves_neighbors():
    source = f"""
        MOVI s0, {BASE}
        MOVI s1, 0xAABBCCDD
        ST.u8.glob [s0 + sr_zero + 1], s1
        ST.u16.glob [s0 + sr_zero + 2], s1
        EXIT
    """
    c = start(source, data=bytes([0x11] * 4))
    c.run()
    assert c.memory.read(BASE, 4) == bytes([0x11, 0xDD, 0xDD, 0xCC])


def test_address_wraps_at_32_bits():
    """DEC-041."""
    source = f"MOVI s0, {BASE - 4}\nMOVI s1, -4\nLD.b32.glob v0, [s0 + s1 + 8]\nEXIT"
    c = start(source, data=b"abcd")
    c.run()
    assert c.vgprs[0][0] == int.from_bytes(b"abcd", "little")


def test_special_registers():
    """DEC-022 and DEC-032: row-major threads, workgroup-local warp index."""
    names = ["lane_id", "warp_id", "tid_x", "tid_y", "bid_x", "bid_y", "bdim_x", "bdim_y", "exec"]
    # Each thread owns a row of words at (((bid_y * 2 + bid_x) * 24) + warp * 8 + lane) * 64.
    source = f"""
        ADD.u32 s0, sr_bid_y, sr_bid_y
        ADD.u32 s0, s0, sr_bid_x
        MOVI s1, 24
        MUL.u32 s0, s0, s1
        MUL.u32 s2, sr_warp_id, c_eight
        ADD.u32 s0, s0, s2
        ADD.u32 v0, s0, sr_lane_id
        MOVI s3, 64
        MUL.u32 v0, v0, s3
        MOVI s4, {BASE}
    """
    source += "".join(
        f"ST.b32.glob [s4 + v0 + {4 * n}], sr_{name}\n" for n, name in enumerate(names)
    )
    c = start(source + "EXIT", block=(6, 4), grid=(2, 2), size=64 * 24 * 4)
    c.run()
    for group in range(4):
        for thread in range(24):
            row = words_at(c, len(names), BASE + 64 * (group * 24 + thread))
            place = [thread % 8, thread // 8, thread % 6, thread // 6]
            assert row == [*place, group % 2, group // 2, 6, 4, 0xFF]


def test_clock_is_injectable():
    """SIM-008."""
    c = start("ADD.u32 s0, sr_clock, sr_zero\nEXIT", clock=lambda: 1234)
    c.dispatch()
    warp = c.ready[0]
    c.run()
    assert warp.sgprs[0] == 1234


def test_guard_writes_only_selected_lanes():
    """ARCH-020."""
    c = start("MOVI v0, 1\n@p1 MOVI v0, 2\n@~p1 MOVI v1, 3\nEXIT")
    c.dispatch()
    c.ready[0].preds[1] = [lane % 2 == 0 for lane in range(8)]
    c.run()
    assert [c.vgprs[lane][0] for lane in range(8)] == [2, 1] * 4
    assert [c.vgprs[lane][1] for lane in range(8)] == [None, 3] * 4


def test_poison_is_checked_only_in_active_lanes():
    """SIM-002."""
    source = "@p1 MOVI v0, 1\n@p1 ADD.u32 v1, v0, v0\nADD.u32 v1, v0, v0\nEXIT"
    c = start(source)
    c.dispatch()
    c.ready[0].preds[1] = [True] * 7 + [False]
    with pytest.raises(PoisonError, match="pc 2 .*uninitialized v0 lane 7"):
        c.run()


def test_zero_register_discards_writes():
    c = start("MOVI sr_zero, 5\nADD.u32 s0, sr_zero, sr_zero\nEXIT")
    c.dispatch()
    warp = c.ready[0]
    c.run()
    assert warp.sgprs[0] == 0


@pytest.mark.parametrize(("value", "taken"), [(0, "z"), (7, "nz")])
def test_branch_conditions(value, taken):
    """DEC-003 and DEC-015."""
    for cond in ("z", "nz"):
        c = start(f"MOVI s0, {value}\nMOVI s1, 1\nBRA.{cond} s0, .end\nMOVI s1, 2\n.end: EXIT")
        c.dispatch()
        warp = c.ready[0]
        c.run()
        assert warp.sgprs[1] == (1 if cond == taken else 2)


FAULTS = {
    "SIM-002 vector register": ("ADD.u32 v0, v1, v1", PoisonError, "v1 lane 0"),
    "SIM-002 scalar register": ("ADD.u32 v0, s1, s1", PoisonError, "uninitialized s1"),
    "SIM-002 store data": (
        f"MOVI s0, {BASE}\nST.b32.glob [s0 + sr_zero + 0], v0",
        PoisonError,
        "uninitialized v0",
    ),
    "SIM-002 predicate": ("@p1 MOVI v0, 1", PoisonError, "uninitialized p1 lane 0"),
    "SIM-002 memory": (
        f"MOVI s0, {BASE}\nLD.b32.glob v0, [s0 + sr_zero + 0]",
        PoisonError,
        "memory at 0x00001000",
    ),
    "ARCH-023 register window": ("MOVI v8, 1", RegisterFault, "outside the warp's 8"),
    "ARCH-042 misaligned": (
        f"MOVI s0, {BASE}\nST.u16.glob [s0 + sr_zero + 1], s0",
        MemoryFault,
        "misaligned",
    ),
    "SIM-011 null pointer": ("LD.b32.glob v0, [sr_zero + sr_zero + 0]", MemoryFault, "outside"),
    "SIM-011 past the buffer": (
        f"MOVI s0, {BASE + 256}\nST.b32.glob [s0 + sr_zero + 0], s0",
        MemoryFault,
        "outside every buffer",
    ),
    "SIM-003 endless loop": (".a: BRA .a", ControlFault, "no EXIT after"),
    "SIM-003 end of program": ("NOP", ControlFault, "outside the program"),
    "SIM-005 lanes disagree": (
        f"MOVI s0, {BASE}\nST.b32.glob [s0 + sr_zero + 0], sr_lane_id",
        RaceError,
        "lanes 0 and 1",
    ),
}


@pytest.mark.parametrize(("source", "error", "message"), FAULTS.values(), ids=FAULTS.keys())
def test_faults(source, error, message):
    with pytest.raises(error, match=message) as caught:
        start(source, step_budget=50).run()
    assert "core 0 workgroup (0, 0) warp 0 pc" in str(caught.value)


def test_illegal_words_fault_when_fetched():
    """DEC-006: zeroed memory faults, but only if execution reaches it."""
    exit_word = parse("EXIT").words()[0]
    memory, kernel = Memory(), KernelDescriptor((8, 1), 0)
    core.run([exit_word, 0], kernel, memory)
    with pytest.raises(IllegalInstruction, match="pc 0: illegal opcode"):
        core.run([0, exit_word], kernel, memory)


def test_stage_limit():
    """ISA-005."""
    with pytest.raises(IllegalInstruction, match="stage"):
        start("BAR\nEXIT", stage=0).run()
    start("BAR\nEXIT", stage=1).run()
    with pytest.raises(ValueError, match="STAGE_MAX = 3"):
        start("EXIT", stage=4)


def test_exit_requires_the_launch_mask():
    """DEC-019. Stage 0 cannot change EXEC, so the test does."""
    c = start("EXIT")
    c.dispatch()
    c.ready[0].exec = 0x0F
    with pytest.raises(ControlFault, match="launch mask"):
        c.run()


def test_overrun_does_not_reach_the_next_buffer():
    """SIM-011."""
    memory = Memory()
    first, second = memory.alloc(64), memory.alloc(64)
    assert second > first + 64
    words = parse(f"MOVI s0, {first + 64}\nST.b32.glob [s0 + sr_zero + 0], s0\nEXIT").words()
    with pytest.raises(MemoryFault, match="outside every buffer"):
        core.run(words, KernelDescriptor((8, 1), 0), memory)


STORE_LANE = f"MOVI s0, {BASE}\nSHL.u32 v0, sr_lane_id, c_two\n"


@pytest.mark.parametrize("seed", [None, 1, 2])
def test_warps_of_a_workgroup_race(seed):
    """SIM-005: two warps write the same words with no barrier."""
    source = STORE_LANE + "ST.b32.glob [s0 + v0 + 0], sr_warp_id\nEXIT"
    start(source).run()
    with pytest.raises(RaceError, match="no BAR"):
        start(source, block=(16, 1), seed=seed).run()


@pytest.mark.parametrize("seed", range(6))
def test_read_write_race_is_found_in_either_order(seed):
    """Warp 0 writes a word that warp 1 reads."""
    source = f"""
        MOVI s0, {BASE}
        BRA.nz sr_warp_id, .reader
        ST.b32.glob [s0 + sr_zero + 0], c_one
        EXIT
    .reader:
        LD.b32.glob v0, [s0 + sr_zero + 0]
        EXIT
    """
    with pytest.raises(RaceError):
        start(source, block=(16, 1), data=bytes(4), seed=seed).run()


def test_shared_reads_and_separate_bytes_do_not_race():
    source = f"""
        MOVI s0, {BASE}
        LD.b32.glob v0, [s0 + sr_zero + 0]
        ST.u8.glob [s0 + sr_warp_id + 4], sr_warp_id
        EXIT
    """
    c = start(source, block=(16, 1), data=bytes(4))
    c.run()
    assert c.memory.read(BASE + 4, 2) == b"\x00\x01"


def test_registers_are_poisoned_for_each_new_warp():
    """A later workgroup reuses the slot but must not see old values (SIM-002)."""
    source = "BRA.nz sr_bid_x, .use\nMOVI v0, 1\nEXIT\n.use: ADD.u32 v1, v0, v0\nEXIT"
    with pytest.raises(PoisonError, match=r"workgroup \(1, 0\)"):
        start(source, grid=(2, 1), target=replace(load_target(), max_warps=1)).run()


def test_register_pool_limits_resident_warps():
    """DEC-010: 1024 words per lane hold 8 warps of 128 registers, or 16 of 64."""
    for vgprs, max_warps, expected in [(128, 8, 8), (128, 16, 8), (64, 16, 16), (0, 8, 8)]:
        target = replace(load_target("reference"), max_warps=max_warps)
        c = start("EXIT", grid=(20, 1), vgprs=vgprs, target=target)
        c.dispatch()
        assert len(c.ready) == expected
        c.run()
        assert c.counters.instructions == 20


@pytest.mark.parametrize(
    "bad",
    [
        {"block_dim": (7, 1)},
        {"block_dim": (72, 1)},
        {"block_dim": (0, 8)},
        {"vgpr_count": 129},
        {"grid_dim": (0, 1)},
        {"lds_bytes": 16385},
        {"const_base": 0x1002, "const_size": 4},
    ],
)
def test_bad_descriptors(bad):
    """ARCH-010 and ARCH-050."""
    kernel = KernelDescriptor(**{"block_dim": (8, 1), "vgpr_count": 8, **bad})
    with pytest.raises(ValueError):
        Core([], kernel, Memory())


def test_counters():
    """SIM-006."""
    source = f"""
        MOVI s0, {BASE}
        MOVI s1, 64
        MUL.u32 v0, sr_lane_id, s1
        ST.b32.glob [s0 + v0 + 0], s1
        LD.b32.glob s2, [s0 + sr_zero + 0]
        EXIT
    """
    counters = start(source, size=512).run()
    assert (counters.instructions, counters.vector_instructions) == (6, 2)
    assert (counters.global_instructions, counters.global_accesses) == (2, 9)
    assert counters.global_lines == 9  # one line per lane for the ST, one for the scalar LD


def trace_of(source, **options):
    out = io.StringIO()
    start(source, trace=jsonl_sink(out), **options).run()
    return out.getvalue()


def test_trace_records():
    """SIM-007."""
    source = f"MOVI s0, {BASE}\nMOVI v0, 7\nST.u8.glob [s0 + sr_lane_id + 0], v0\nEXIT"
    first, second, store, last = map(json.loads, trace_of(source).splitlines())
    key = {"core_id": 0, "workgroup": [0, 0], "warp_id": 0, "exec_mask": 255}
    assert first == key | {"issue_seq_id": 0, "pc": 0, "rd_writes": {"s0": BASE}, "mem_ops": []}
    assert second["rd_writes"] == {"v0": [7] * 8}
    op = {"op": "ST", "space": "glob", "size": 1, "data": 7}
    assert store["mem_ops"] == [op | {"lane": n, "addr": BASE + n} for n in range(8)]
    assert (last["issue_seq_id"], last["pc"]) == (3, 3)


def test_schedules_are_reproducible_and_differ():
    """SIM-004: a seed fixes the interleaving, but each warp's own history never changes."""
    source = "MOVI v0, 1\nADD.u32 v0, v0, v0\nEXIT"
    options = {"block": (32, 1), "grid": (3, 1)}
    traces = {seed: trace_of(source, seed=seed, **options) for seed in (None, 1, 2)}
    assert traces[1] == trace_of(source, seed=1, **options)
    assert len(set(traces.values())) == 3
    assert len({tuple(sorted(t.splitlines())) for t in traces.values()}) == 1


def test_order_of_the_warps_can_be_given():
    """A schedule that another run had, such as one of the RTL, is repeated exactly."""
    source = "MOVI v0, 1\nADD.u32 v0, v0, v0\nEXIT"
    options = {"block": (16, 1), "grid": (2, 1)}
    random = trace_of(source, seed=1, **options)
    order = [(*r["workgroup"], r["warp_id"]) for r in map(json.loads, random.splitlines())]

    def repeat(order):
        out = io.StringIO()
        start(source, trace=jsonl_sink(out), **options).run(order)
        return out.getvalue()

    assert repeat(order) == random != trace_of(source, **options)
    with pytest.raises(ValueError, match="ends before"):
        repeat(order[:-1])
    with pytest.raises(ValueError, match="cannot run"):
        repeat([*order, order[-1]])


def test_cli(tmp_path, capsys):
    program, data, out = tmp_path / "k.hex", tmp_path / "in.bin", tmp_path / "out.bin"
    trace = tmp_path / "trace.jsonl"
    program.write_text(
        parse(f"""
            MOVI s0, {BASE}
            LD.u8.glob v0, [s0 + sr_lane_id + 0]
            ADD.u32 v0, v0, c_one
            ST.u8.glob [s0 + sr_lane_id + 0], v0
            EXIT
        """).hex(0),
        encoding="utf-8",
    )
    data.write_bytes(bytes(range(8)))
    args = [str(program), "--stage", "0", "--buffer", str(data)]
    assert core.main([*args, "--dump", str(out), "--trace", str(trace)]) == 0
    assert out.read_bytes() == bytes(range(1, 9))
    header, *records, end = map(json.loads, trace.read_text(encoding="utf-8").splitlines())
    assert (header["trace"], len(records), end) == (1, 5, {"end": "exit"})
    assert core.main([*args, "--block", "16", "1"]) == 1
    assert "conflicts with a read by warp 1" in capsys.readouterr().err


def test_cli_dumps_unwritten_bytes_as_zero(tmp_path):
    program, out = tmp_path / "k.hex", tmp_path / "out.bin"
    source = f"MOVI s0, {BASE}\nST.u8.glob [s0 + sr_zero + 1], c_three\nEXIT"
    program.write_text(parse(source).hex(0), encoding="utf-8")
    assert core.main([str(program), "--buffer-bytes", "4", "--dump", str(out)]) == 0
    assert out.read_bytes() == b"\x00\x03\x00\x00"
