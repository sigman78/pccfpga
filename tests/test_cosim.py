"""The co-simulation test bench finds every difference between RTL and simulator (SIM-015).

There is no core yet, so tb/stub_core.sv replays recorded runs, with and without planted errors.
"""

import copy
import json
from dataclasses import dataclass, replace

import pytest

import examples.host
import stress.host
from examples import EXAMPLES
from sim.asm import parse
from sim.core import Core, KernelDescriptor, read_hex, trace_header
from sim.memory import Memory
from sim.sanitizers import PoisonError
from sim.target import load_target
from stress import KERNELS
from tb import cosim, stub
from tb.dram_model import BusError, DramModel, Request
from tb.lockstep import Commit, Lockstep, Mismatch
from tools import toolchain
from tools.trace.__main__ import main as trace_tool

needs_tools = pytest.mark.skipif(
    not cosim.available(), reason="needs g++, make and the tools of `just toolchain`"
)

# Everything that a commit can report: scalar, vector, half and predicate writes, EXEC, all three
# address spaces, elements of each size, lanes without an access, a barrier and sr_clock.
SOURCE = """
        LD.b32.const s0, [sr_zero + sr_zero + 0]    // output
        LD.b32.const s1, [sr_zero + sr_zero + 4]    // counter
        MUL.u32 v0, sr_bid_x, sr_bdim_x
        ADD.u32 v0, v0, sr_tid_x
        SHL.u32 v1, v0, c_two
        AND.u32 v2, v0, c_one
        CMP.u32.eq p1, v2, sr_zero
        SAVEXEC s2, p1, .else
        LD.i8.const v3, [v2 + sr_zero + 3]
        SETEXEC.xor s2, .end
.else:  MOVI v3, 0x80000001
.end:   SETEXEC s2
        SHL.u32 v4, sr_tid_x, c_two
        ST.b32.lds [v4 + sr_zero + 0], v3
        BAR
        LD.u16.lds v5, [v4 + sr_zero + 2]
        ATOM_ADD.u32.glob v6, [s1 + sr_zero + 0], c_one
        ADD.f16 v7.h, c_f16x2_one, c_f16x2_half
        SEL.f16 v8, v7, v7, p1
        PLOG.or p2, p1, ~p1
        VOTE.ballot s3, p1
        @p1 ST.b32.glob [s0 + v1 + 0], v3
        @~p1 ST.u16.glob [s0 + v1 + 0], v5
        @~p1 ST.u8.glob [s0 + v1 + 2], v5
        @~p1 ST.u8.glob [s0 + v1 + 3], sr_warp_id
        LD.i16.glob v9, [s0 + v1 + 2]
        ADD.u32 v9, sr_clock, v0
        CALL s4, .sub
        EXIT
.sub:   RET s4
"""


@dataclass
class Launch:
    words: list[int]
    kernel: KernelDescriptor
    memory: Memory  # before the launch
    stage: int | None = None

    def core(self, **options) -> Core:
        return Core(
            self.words, self.kernel, copy.deepcopy(self.memory), stage=self.stage, **options
        )

    def record(self, seed: int | None = 5) -> stub.Recording:
        memory = copy.deepcopy(self.memory)
        return stub.record(self.words, self.kernel, memory, stage=self.stage, seed=seed)


@pytest.fixture(scope="module")
def launch() -> Launch:
    """3 workgroups of 2 warps, so that seeds and slots matter."""
    memory = Memory(size=4096)
    output, counter, args = memory.alloc(4 * 48), memory.alloc(4), memory.alloc(8)
    memory.write(counter, bytes(4))
    memory.write(args, output.to_bytes(4, "little") + counter.to_bytes(4, "little"))
    kernel = KernelDescriptor((16, 1), 10, (3, 1), lds_bytes=64, const_base=args, const_size=8)
    return Launch(parse(SOURCE).words(), kernel, memory)


def kernel_launches(name: str, monkeypatch) -> list[Launch]:
    """The launches of an example or stress kernel, with the memory that each one starts from."""
    found = []
    host = examples.host if name in EXAMPLES else stress.host
    original = host.run

    def capture(words, kernel, memory, **options):
        found.append(Launch(words, kernel, copy.deepcopy(memory), options["stage"]))
        return original(words, kernel, memory, **options)

    monkeypatch.setattr(host, "run", capture)
    if name in EXAMPLES:
        EXAMPLES[name].draw(host.Host(16, 16))
    else:
        KERNELS[name].run(host.Host(KERNELS[name].STAGE))
    return found


def check(launch: Launch, commits: list[Commit]) -> Lockstep:
    """Give commits to the checker without an HDL simulator."""
    lockstep = Lockstep(launch.core())
    for commit in commits:
        lockstep.commit(commit)
    lockstep.finish()
    return lockstep


def find(launch: Launch, commits: list[Commit], name: str, nth: int = 7) -> int:
    """Position of the nth commit of an instruction that starts with `name` in assembly."""
    isa = launch.core().isa
    places = [n for n, c in enumerate(commits) if isa.decode(c.instr).name == name]
    return places[nth % len(places)]


# Name of the case: instruction, field of the commit, bits to flip, field that must be reported.
PLANTED = {
    "pc": ("ADD", "pc", 1, "pc"),
    "exec": ("MOVI", "exec_mask", 0x10, "exec_mask"),
    "exec_write": ("SETEXEC", "exec_data", 0x80, "rd_writes"),
    "no_exec_write": ("SAVEXEC", "exec_en", 1, "rd_writes"),
    "register": ("SHL", "rd_data", 1 << 32 * 7 + 31, "rd_writes"),
    "scalar_register": ("VOTE", "rd_data", 1, "rd_writes"),
    "register_number": ("SHL", "rd_id", 1, "rd_writes"),
    "register_lanes": ("MOVI", "rd_lanes", 1, "rd_writes"),
    "register_half": ("ADD", "rd_halves", 1, "rd_writes"),
    "special_register": ("SHL", "rd_id", 0xC9 ^ 4, "rd_writes"),
    "predicate": ("CMP", "pd_data", 0x08, "rd_writes"),
    "predicate_lanes": ("PLOG", "pd_lanes", 0x08, "rd_writes"),
    "store_data": ("ST", "mem_data", 1, "mem_ops"),
    "store_address": ("ST", "mem_addr", 4, "mem_ops"),
    "store_lanes": ("ST", "mem_lanes", 0x01, "mem_ops"),
    "stray_access": ("SHL", "mem_lanes", 1, "mem_ops"),
    "load_address": ("LD", "mem_addr", 4, "mem_ops"),
}


def plant(launch: Launch, commits: list[Commit], case: str) -> tuple[list[Commit], int]:
    """Copy the commits with one planted error, and say where it is."""
    name, field, bits, _ = PLANTED[case]
    at = find(launch, commits, name)
    commits = commits[:]
    commits[at] = replace(commits[at], **{field: getattr(commits[at], field) ^ bits})
    return commits, at


def expect_report(error: Mismatch, original: Commit, field: str) -> None:
    assert error.fields[0] == field, error
    assert error.warp == (0, original.bid_y, original.bid_x, original.warp_id)
    assert f"instruction {original.seq} pc {original.pc} `" in str(error)


# The checker alone


@pytest.mark.parametrize("seed", [None, 1, 2, 3])
def test_a_recorded_run_agrees_in_any_order_of_warps(launch, seed):
    """SIM-009: the checker follows the order of the commits, not that of its own scheduler."""
    recording = launch.record(seed)
    assert check(launch, recording.commits).instructions == len(recording.commits) > 150


@pytest.mark.parametrize("name", ["gradient", "plasma", "bfs", "bitonic_shuffle", "raster"])
def test_kernels_agree(name, monkeypatch):
    """Commits hold everything that the trace of a real kernel does."""
    for launch in kernel_launches(name, monkeypatch):
        records = []
        recording = launch.record()
        lockstep = Lockstep(launch.core(), records.append)
        for commit in recording.commits:
            lockstep.commit(commit)
        lockstep.finish()
        assert records == recording.records


@pytest.mark.parametrize("case", PLANTED)
def test_planted_errors_are_reported(launch, case):
    original = launch.record().commits
    commits, at = plant(launch, original, case)
    with pytest.raises(Mismatch) as caught:
        check(launch, commits)
    expect_report(caught.value, original[at], PLANTED[case][3])


def test_commits_written_by_hand():
    """The other tests make commits from traces. A mistake in both directions would cancel out."""
    source = """
        MOVI s1, 0x1000
        ADD.u32 v2, sr_lane_id, c_one
        CMP.u32.lt p3, sr_lane_id, c_three
        ADD.f16 v4.h, c_f16x2_one, c_f16x2_one
        @p3 ST.u8.glob [s1 + sr_lane_id + 2], v2
        ADD.u32 sr_zero, v2, v2
        SETEXEC c_four
        NOP
    """
    memory = Memory(size=4096)
    assert memory.alloc(16) == 0x1000
    words = parse(source).words()

    def lanes(*values: int) -> int:
        return int("".join(f"{v:08x}" for v in reversed(values)), 16)

    common = [{"seq": n, "pc": n, "instr": w, "exec_mask": 0xFF} for n, w in enumerate(words)]
    common[7]["exec_mask"] = 0b100
    changes = [
        {"rd_en": 1, "rd_id": 129, "rd_lanes": 1, "rd_halves": 3, "rd_data": 0x1000},
        {"rd_en": 1, "rd_id": 2, "rd_lanes": 0xFF, "rd_halves": 3}
        | {"rd_data": lanes(1, 2, 3, 4, 5, 6, 7, 8)},
        {"pd_en": 1, "pd_id": 3, "pd_lanes": 0xFF, "pd_data": 0b00000111},
        {"rd_en": 1, "rd_id": 4, "rd_lanes": 0xFF, "rd_halves": 2}
        | {"rd_data": lanes(*[0x40000000] * 8)},  # 2.0 in the high half
        {"mem_lanes": 0b111, "mem_addr": lanes(0x1002, 0x1003, 0x1004), "mem_data": lanes(1, 2, 3)},
        {},
        {"exec_en": 1, "exec_data": 0b100},
        {},
    ]
    kernel = KernelDescriptor((8, 1), 5)
    lockstep = Lockstep(Core(words, kernel, memory))
    for a, b in zip(common, changes, strict=True):
        lockstep.commit(Commit(**a, **b))
    assert lockstep.instructions == 8
    assert memory.read(0x1002, 3) == bytes([1, 2, 3])


def test_a_wrong_instruction_word_is_reported(launch):
    """Its result may be right by chance."""
    commits = launch.record().commits
    at = find(launch, commits, "ADD")
    wrong = replace(commits[at], instr=commits[at].instr ^ 1)
    with pytest.raises(Mismatch) as caught:
        check(launch, [*commits[:at], wrong, *commits[at + 1 :]])
    expect_report(caught.value, commits[at], "instr")


def test_uninitialized_halves_are_not_compared(launch):
    """SIM-007: the RTL copies a half that was never written, and cannot know it."""
    commits = launch.record().commits
    at = find(launch, commits, "SEL")
    assert commits[at].rd_halves == 3
    junk = sum(0xBEEF << 32 * lane for lane in range(8))
    check(launch, [*commits[:at], replace(commits[at], rd_data=commits[at].rd_data | junk)]
          + commits[at + 1 :])  # fmt: skip
    wrong = replace(commits[at], rd_data=commits[at].rd_data ^ 1 << 16)
    with pytest.raises(Mismatch, match="rd_writes"):
        check(launch, [*commits[:at], wrong, *commits[at + 1 :]])


def test_the_clock_comes_from_the_rtl(launch):
    """SIM-008: the simulator computes with the value that the RTL saw."""
    commits = launch.record().commits
    at = max(n for n, c in enumerate(commits) if launch.words[c.pc] == launch.words[26])
    late = replace(commits[at], clock=commits[at].clock + 5)
    with pytest.raises(Mismatch, match="rd_writes"):
        check(launch, [*commits[:at], late, *commits[at + 1 :]])
    data = sum((late.rd_data >> 32 * n & 0xFFFFFFFF) + 5 << 32 * n for n in range(8))
    check(launch, [*commits[:at], replace(late, rd_data=data), *commits[at + 1 :]])


def test_results_of_a_warp_may_overtake_each_other(launch):
    """`seq` restores the program order of each warp."""
    commits = launch.record().commits
    load = find(launch, commits, "LD", 0)
    warp = (commits[load].bid_x, commits[load].warp_id)
    same = [n for n, c in enumerate(commits) if (c.bid_x, c.warp_id) == warp]
    late = commits[:]
    late.insert(same[same.index(load) + 3] + 1, late[load])  # after its three successors
    del late[load]
    assert [c.seq for c in late] != [c.seq for c in commits]
    check(launch, late)


@pytest.mark.parametrize("name", ["BAR", "EXIT"])
def test_nothing_may_be_overtaken_by_a_barrier_or_an_exit(launch, name):
    """Other warps go on after these, so the simulator must be able to run them at once."""
    commits = launch.record().commits
    last = find(launch, commits, name)
    warp = (commits[last].bid_x, commits[last].warp_id)
    before = max(n for n in range(last) if (commits[n].bid_x, commits[n].warp_id) == warp)
    late = commits[:]
    late.insert(last, late.pop(before))
    message = f"BAR or EXIT, instruction {commits[last].seq}, before instruction"
    with pytest.raises(Mismatch, match=message):
        check(launch, late)


def test_missing_and_extra_commits_are_reported(launch):
    commits = launch.record().commits
    with pytest.raises(Mismatch, match="ended too early.*at instruction"):
        check(launch, commits[:-1])
    with pytest.raises(Mismatch, match="ended too early"):
        check(launch, [])
    with pytest.raises(Mismatch, match="instruction 27 .*has exited"):
        check(launch, [*commits, replace(commits[-1], seq=27)])
    with pytest.raises(Mismatch, match="committed instruction 0 twice"):
        check(launch, [commits[0], commits[0]])
    lost = next(n for n, c in enumerate(commits) if c.seq == 3)
    with pytest.raises(Mismatch):
        check(launch, commits[:lost] + commits[lost + 1 :])
    early = [c for c in commits if (c.bid_x, c.warp_id) == (0, 0) and c.seq in (0, 2)]
    with pytest.raises(Mismatch, match=r"warp 0/0/0 never committed the instruction before 2"):
        check(launch, early)


def test_a_warp_that_passes_a_barrier_alone_is_reported(launch):
    """ARCH-043."""
    commits = [c for c in launch.record().commits if (c.bid_x, c.warp_id) == (0, 0)]
    with pytest.raises(Mismatch, match="waits at a barrier") as caught:
        check(launch, commits)
    barrier = next(n for n, c in enumerate(commits) if c.pc == 14)
    assert f"committed instruction {barrier + 1} " in str(caught.value)


def test_a_program_error_keeps_its_own_report(launch):
    """The simulator still checks the program, whatever the RTL does."""
    words = parse("ADD.u32 v0, v1, v1\nEXIT").words()
    bad = replace(launch, words=words)
    with pytest.raises(PoisonError, match="pc 0 `ADD.u32"):
        check(bad, [Commit(instr=words[0], exec_mask=0xFF, rd_en=1, rd_lanes=0xFF, rd_halves=3)])


# The memory model


def dram(latency=(1, 1), stall=0.0, target="ecp5_85f"):
    memory = Memory(size=4096)
    address = memory.alloc(6)
    memory.write(address, bytes([1, 2, 3, 4]))
    return DramModel(memory, load_target(target), latency, stall), address


@pytest.mark.parametrize("latency", [(1, 1), (5, 5), (3, 20)])
def test_latency(latency):
    model, address = dram(latency)
    for _ in range(50):
        model.clock(Request(False, address), False)
        cycles = 1
        while model.response is None:
            model.clock(None, False)
            cycles += 1
        assert latency[0] <= cycles <= latency[1] and model.response == 0x04030201
        model.clock(None, True)
        assert model.idle


def test_responses_keep_the_order_of_requests():
    """A read sees the writes before it, whatever their latencies."""
    model, address = dram((1, 30))
    seen, sent = [], 0
    while len(seen) < 40:
        taken = model.response is not None
        if taken:
            seen.append(model.response)
        request = None
        if model.ready and sent < 40:
            request = Request(sent % 2 == 0, address, sent, 0b1111)
            sent += 1
        model.clock(request, taken)
    assert seen[1::2] == list(range(0, 40, 2))


def test_backpressure():
    model, address = dram((100, 100))
    accepted = 0
    for _ in range(50):
        accepted += model.ready
        model.clock(Request(False, address) if model.ready else None, False)
    assert accepted == model.depth
    model, _ = dram(stall=0.5)
    ready = sum((model.clock(None, False), model.ready)[1] for _ in range(1000))
    assert 400 < ready < 600


def test_wrong_bus_accesses_are_reported():
    model, address = dram()
    model.clock(Request(True, address + 4, 0xAABBCCDD, 0b0011), False)  # the last 2 of 6 bytes
    assert model.memory.read(address, 6) == bytes([1, 2, 3, 4, 0xDD, 0xCC])
    with pytest.raises(BusError, match="bus write"):
        model.clock(Request(True, address + 4, 0, 0b0100), False)
    with pytest.raises(BusError, match="not a multiple"):
        model.clock(Request(False, address + 2), False)
    model.clock(Request(False, address + 28), False)  # in the same line as the buffer
    with pytest.raises(BusError, match="no buffer"):
        model.clock(Request(False, address + 32), False)


def test_memory_without_a_value_reads_as_junk():
    """Otherwise a core could use it and be right by chance."""
    model, address = dram()
    words = set()
    for _ in range(8):
        model.clock(Request(False, address + 4), not model.idle)
        words.add(model.response)
    assert len(words) == 8


def test_differences_between_memories():
    memory = Memory(size=4096)
    address = memory.alloc(8)
    other = copy.deepcopy(memory)
    assert memory.differences(other) == []
    other.write(address + 5, b"\0")  # the same value, but only one copy has written it
    assert memory.differences(other) == [address + 5]


# With Verilator


def cosimulate(launch, commits, folder, max_gap=3, plusargs=(), **options):
    """Let the stub replay `commits`, which the bench compares with a run of `launch`."""
    folder.mkdir(exist_ok=True)
    replay = folder / "replay.txt"
    replay.write_text(stub.replay_file(commits, max_gap), encoding="utf-8")
    program = "\n".join(f"{word:016x}" for word in launch.words)
    assert read_hex(program) == launch.words
    options = {"core": cosim.STUB, "stage": launch.stage, **options}
    plusargs = (f"+replay={replay.as_posix()}", *plusargs)
    return cosim.cosim(program, launch.kernel, launch.memory, folder, plusargs=plusargs, **options)


@needs_tools
@pytest.mark.parametrize("target", ["ecp5_85f", "reference"])
def test_the_bench_passes_lint(target):
    options = cosim.verilator_options(cosim.STUB, target)
    result = toolchain.run("verilator", "--lint-only", *options, *cosim.sources(cosim.STUB))
    assert result.returncode == 0 and not result.stderr, result.stderr


@needs_tools
@pytest.mark.parametrize(
    ("target", "latency", "stall"),
    [("ecp5_85f", (1, 1), 0.0), ("ecp5_85f", (40, 100), 0.5), ("reference", (1, 60), 0.3)],
)
def test_the_stub_agrees(launch, tmp_path, target, latency, stall):
    """The whole path: .hex loader, commit port, memory bus and final memory."""
    recording = launch.record()
    options = {"target": target, "latency": latency, "stall": stall}
    outcome = cosimulate(launch, recording.commits, tmp_path, **options)
    assert outcome.counters.instructions == len(recording.commits)
    core = launch.core()
    core.run()
    assert outcome.memory.differences(core.memory) == []


@needs_tools
def test_a_real_kernel_agrees(tmp_path, monkeypatch):
    launch = kernel_launches("gradient", monkeypatch)[0]
    commits = launch.record().commits
    outcome = cosimulate(launch, commits, tmp_path, max_gap=0, latency=(1, 10))
    assert outcome.counters.instructions == len(commits)


@needs_tools
@pytest.mark.parametrize(
    "case", ["pc", "exec", "exec_write", "register", "scalar_register", "predicate", "store_data"]
)
def test_the_bench_detects_planted_errors(launch, tmp_path, case):
    original = launch.record().commits
    commits, at = plant(launch, original, case)
    with pytest.raises(Mismatch) as caught:
        cosimulate(launch, commits, tmp_path, latency=(1, 20))
    expect_report(caught.value, original[at], PLANTED[case][3])


@needs_tools
def test_the_bench_detects_a_store_that_only_the_bus_shows(launch, tmp_path):
    """The commit is right, but the memory gets something else."""
    with pytest.raises(Mismatch, match="1 bytes of global memory differ") as caught:
        cosimulate(launch, launch.record().commits, tmp_path, plusargs=("+flip_write=100",))
    assert caught.value.fields == ("memory",)


@needs_tools
def test_the_bench_detects_a_core_that_stops(launch, tmp_path):
    commits = launch.record().commits
    with pytest.raises(Mismatch, match="ended too early"):
        cosimulate(launch, commits[:50], tmp_path)
    with pytest.raises(Mismatch, match="no commit for 100 cycles: warp 0/0/0 at instruction 0"):
        cosimulate(launch, commits, tmp_path, max_gap=1 << 30, timeout=100)


@needs_tools
def test_a_bench_that_crashes_does_not_pass(launch, tmp_path):
    with pytest.raises(RuntimeError, match=r"without a result(.|\n)*\+replay is missing"):
        program = "\n".join(f"{word:016x}" for word in launch.words)
        cosim.cosim(program, launch.kernel, launch.memory, tmp_path, core=cosim.STUB)


@needs_tools
def test_the_trace_tools_read_the_trace_of_the_rtl(launch, tmp_path, capsys):
    """SIM-013: `diff` compares it with a trace of the simulator, and finds what the bench found."""
    expected, traced = tmp_path / "sim.jsonl", tmp_path / "rtl.jsonl"
    recording = launch.record()
    with expected.open("w", encoding="utf-8") as file:
        for entry in [trace_header(launch.core()), *recording.records, {"end": "exit"}]:
            file.write(json.dumps(entry) + "\n")
    cosimulate(launch, recording.commits, tmp_path)
    assert trace_tool(["diff", str(expected), str(traced)]) == 0
    assert "the same for all 6 warps" in capsys.readouterr().out

    commits, at = plant(launch, recording.commits, "register")
    with pytest.raises(Mismatch):
        cosimulate(launch, commits, tmp_path)
    assert trace_tool(["diff", str(expected), str(traced)]) == 1
    wrong = recording.commits[at]
    name = f"warp {wrong.bid_x}/{wrong.bid_y}/{wrong.warp_id}"
    output = capsys.readouterr().out
    assert f"{name}: {wrong.seq} instructions agree, then rd_writes differ" in output
