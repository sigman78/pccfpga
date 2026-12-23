"""The RTL core computes what the simulator does, instruction by instruction (SIM-015).

Milestone M3: Stage 0 with 8 warps. Only this file builds `gpu_core`, so test files can run in
parallel.
"""

import copy
import json
import random
import shutil

import pytest

from sim.asm import parse
from sim.core import Core, KernelDescriptor
from sim.isa import load
from sim.memory import Memory
from sim.sanitizers import MemoryFault
from sim.target import load_target
from tb import cosim
from tb.dram_model import BusError
from tb.lockstep import Mismatch
from tests import test_stage0
from tools import toolchain

pytestmark = pytest.mark.skipif(
    not cosim.available(), reason="needs g++, make and the tools of `just toolchain`"
)
TARGETS = ["ecp5_85f", "reference"]
SLOW = {"latency": (1, 40), "stall": 0.4}
BASE = 0x1000
EDGE = [0, 1, 2, 31, 32, 33, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFF, 0xDEADBEEF]


def run_rtl(words, kernel, memory, folder, target=TARGETS[0], **options):
    """Co-simulate, and give `memory` what the RTL wrote.

    The counters must be those of the simulator alone, unless the program reads sr_clock: then it
    may take other branches (SIM-008).
    """
    isa = load()
    sr_clock = isa.named_by_name["sr_clock"].id
    clock = any(sr_clock in (i.rs1, i.rs2, i.rs3) for i in map(isa.decode, words))
    simulated = Core(words, kernel, copy.deepcopy(memory), target=target).run()
    program = "\n".join(f"{word:016x}" for word in words)
    outcome = cosim.cosim(program, kernel, memory, folder, target=target, **options)
    assert clock or outcome.counters == simulated
    memory.__dict__.update(outcome.memory.__dict__)
    return outcome.counters


def run_source(source, folder, block=(8, 1), grid=(1, 1), size=256, data=None, vgprs=16, **options):
    memory = Memory(size=4096)
    assert memory.alloc(size) == BASE
    memory.write(BASE, bytes(size) if data is None else data)
    kernel = KernelDescriptor(block, vgprs, grid)
    run_rtl(parse(source).words(), kernel, memory, folder, **options)
    return memory


@pytest.mark.parametrize("target", TARGETS)
def test_lint(target):
    options = cosim.verilator_options("gpu_core", target)
    result = toolchain.run("verilator", "--lint-only", *options, *cosim.sources("gpu_core"))
    assert result.returncode == 0 and not result.stderr, result.stderr


@pytest.mark.parametrize("target", TARGETS)
def test_yosys_accepts_the_core(tmp_path, target):
    """Synthesis reads the same sources. The memories are 2 copies of the vGPRs for each physical
    lane, 2 of the sGPRs and the program."""
    memories = 2 * load_target(target).phys_lanes + 2 + 1
    files = cosim.sources("gpu_core")[:-1]
    for path in files:  # relative names, because `read_slang` cannot read quoted ones
        shutil.copy(path, tmp_path)
    names = " ".join(path.name for path in files)
    script = f"read_slang --top gpu_core -G T=target_pkg::{target.upper()} {names}; proc; opt; "
    script += "check -assert; flatten; select -assert-count 0 t:$dlatch; "
    script += f"memory -nomap; select -assert-count {memories} t:$mem_v2 n:*mem %i"
    result = toolchain.run("yosys", "-p", script, cwd=tmp_path)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("timing", [{}, SLOW], ids=["fast", "slow"])
@pytest.mark.parametrize("name", ["vector_add", "strided_fill", "2d_gradient"])
def test_proof_kernels(name, timing, target, tmp_path, monkeypatch):
    """The exit criterion of M2. The NumPy checks of Stage 0 look at the memory of the RTL."""

    def run(words, kernel, memory, seed):
        return run_rtl(words, kernel, memory, tmp_path, target=target, seed=seed, **timing)

    test = getattr(test_stage0, f"test_{name}")
    monkeypatch.setattr(test_stage0, "run", run)
    test(seed=1)


BLOCKS = [(1, 8), (2, 4), (3, 8), (5, 8), (7, 8), (12, 2), (64, 1), (1, 64), (8, 8)]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("block", BLOCKS, ids=lambda block: f"{block[0]}x{block[1]}")
def test_special_registers(block, target, tmp_path):
    """ARCH-012: also for widths at which a row ends inside a warp."""
    names = ["lane_id", "warp_id", "tid_x", "tid_y", "bid_x", "bid_y", "bdim_x", "bdim_y"]
    names += ["exec", "clock", "zero"]
    reads = "\n".join(f"ADD.u32 v{n}, sr_{name}, sr_zero" for n, name in enumerate(names))
    source = f"{reads}\nADD.u32 s0, sr_clock, sr_bid_y\nEXIT"
    run_source(source, tmp_path, block, (2, 3), target=target)


def random_program(rng: random.Random, clock: bool) -> str:
    """A Stage 0 program that uses every opcode, type and operand kind, with loops and branches."""
    isa = load()
    lines = [f"MOVI v{n}, {rng.choice(EDGE):#x}" for n in range(8)]
    lines += [f"MOVI s{n}, {rng.choice(EDGE):#x}" for n in range(8)]
    lines += ["ADD.u32 v3, v3, sr_tid_x", "MUL.u32 v4, v4, sr_lane_id"]
    lines += [
        f"MOVI s8, {BASE:#x}",
        f"MOVI s10, {BASE + 4096:#x}",
        "MUL.u32 v8, sr_bid_x, sr_bdim_x",
    ]
    lines += ["ADD.u32 v8, v8, sr_tid_x", "SHL.u32 v8, v8, c_eight", "SHR.u32 v8, v8, c_two"]
    lines.append(f"MOVI v9, {BASE:#x}")
    lines += ["SHR.u32 s11, sr_bdim_x, c_three", "MUL.u32 s11, s11, sr_bid_x"]
    lines += [
        "ADD.u32 s11, s11, sr_warp_id",
        "MUL.u32 s11, s11, c_eight",
        "MUL.u32 s11, s11, c_eight",
    ]
    uniform = [f"s{n}" for n in range(8)] + ["sr_zero", "sr_exec", "sr_bid_x"]
    uniform += ["sr_clock"] * clock
    uniform += [r.name for r in isa.named if r.bits is not None and r.stage == 0]
    varying = [f"v{n}" for n in range(8)] * 2 + ["sr_lane_id", "sr_tid_x"]
    alu = [
        f"{op.name}.{type_}"
        for op in isa.ops
        if op.stage == 0 and op.name not in ("LD", "ST") and op.types
        for type_ in op.types
        if isa.type_tables["types"][type_].stage == 0
    ]
    assert len(alu) == 12
    loads = [("b32", 4), ("u8", 1), ("i8", 1), ("u16", 2), ("i16", 2)]
    stores = [("b32", 4), ("u8", 1), ("u16", 2)]

    # s10 + 0 to 63 is shared, and only read.
    # Each thread has 64 bytes of its own at v8, and each warp reads the shared bytes at s8 + 4096.
    def address(index: str, offset: int) -> str:
        base, offset = rng.choice([("s8", offset), ("s10", offset - 4096), ("v9", offset)])
        if index == "sr_zero":
            base = "s8" if base == "v9" else base  # a scalar load needs uniform operands
        return f"[{base} + {index} + {offset}]"

    for number in range(120):
        kind = rng.random()
        if kind < 0.65:
            scalar = rng.random() < 0.3
            pool = uniform if scalar else uniform + varying
            rd = rng.choice([f"s{rng.randrange(8)}" if scalar else f"v{rng.randrange(8)}"] * 9)
            rd = rd if scalar or rng.random() < 0.95 else "sr_zero"
            lines.append(f"{rng.choice(alu)} {rd}, {rng.choice(pool)}, {rng.choice(pool)}")
        elif kind < 0.75:
            type_, size = rng.choice(loads)
            offset = rng.randrange(0, 64, size)
            lines.append(f"LD.{type_}.glob v{rng.randrange(8)}, {address('v8', offset)}")
        elif kind < 0.8:
            type_, size = rng.choice(loads)
            offset = 4096 + rng.randrange(0, 64, size)
            lines.append(f"LD.{type_}.glob s{rng.randrange(8)}, {address('sr_zero', offset)}")
        elif kind < 0.92:
            type_, size = rng.choice(stores)
            value = rng.choice(uniform + varying)
            place = address("v8", rng.randrange(0, 64, size))
            if rng.random() < 0.2:  # no vGPR at all: 64 bytes of each warp, behind the others
                value = f"s{rng.randrange(8)}"
                place = f"[s10 + s11 + {64 + rng.randrange(0, 64, size)}]"
            lines.append(f"ST.{type_}.glob {place}, {value}")
        elif kind < 0.97:
            condition = rng.choice(["", ".z", ".nz"])
            source = f"{rng.choice(uniform)}, " if condition else ""
            lines += [f"BRA{condition} {source}.skip{number}", "ADD.u32 v0, v0, c_one"]
            lines += ["NOP", f".skip{number}:"]
        else:
            lines += ["MOVI s9, 3", f".loop{number}: XOR.u32 v1, v1, s9", "SUB.i32 s9, s9, c_one"]
            lines.append(f"BRA.nz s9, .loop{number}")
    return "\n".join([*lines, "EXIT"])


# Workgroup, grid and vGPRs for each warp. Few resident warps bring dependent instructions close
# together. On ecp5_85f, 100 vGPRs leave 5 warp slots, and 128 leave 4.
SHAPES = [((16, 1), (3, 1), 10), ((8, 1), (1, 1), 10), ((8, 1), (2, 1), 10), ((8, 1), (8, 1), 10)]
SHAPES += [((64, 1), (1, 1), 64), ((16, 1), (4, 1), 100), ((24, 1), (2, 1), 128)]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("seed", range(2 * len(SHAPES)))
def test_random_programs(target, seed, tmp_path):
    rng = random.Random(seed)
    options = SLOW if seed // len(SHAPES) else {}
    block, grid, vgprs = SHAPES[seed % len(SHAPES)]
    size = 4096 + 64 + 8 * 64
    memory = Memory(size=1 << 14)
    assert memory.alloc(size) == BASE
    memory.write(BASE, rng.randbytes(size))
    words = parse(random_program(rng, clock=seed % 3 == 0)).words()
    kernel = KernelDescriptor(block, vgprs, grid)
    run_rtl(words, kernel, memory, tmp_path, target=target, seed=seed, **options)


def test_a_launch_may_start_anywhere(tmp_path):
    source = "MOVI v0, 1\nEXIT\nMOVI v0, 2\nMOVI s0, 0x1000\nST.b32.glob [s0 + sr_zero + 0], v0\n"
    memory = Memory(size=4096)
    memory.alloc(4)
    kernel = KernelDescriptor((8, 1), 1, entry_pc=2)
    run_rtl(parse(source + "EXIT").words(), kernel, memory, tmp_path)
    assert memory.read(BASE, 4) == bytes([2, 0, 0, 0])


@pytest.mark.parametrize("target", TARGETS)
def test_dependent_neighbors(target, tmp_path):
    """An instruction waits for the one before it, whatever operand it takes from there."""
    source = f"MOVI s0, {BASE}\nMOVI v1, {BASE}\nSHL.u32 v0, sr_lane_id, c_two\n"
    source += "MOVI v2, 7\nMOVI s2, 7\nMOVI v4, 0\nMOVI s4, 0\n"
    vector = ["ADD.u32 v2, v2, v0", "MUL.u32 v2, v2, v2", "LD.b32.glob v2, [s0 + v0 + 0]"]
    vector.append("MOVI v2, 0xABCDEF01")
    scalar = ["ADD.u32 s2, s2, c_three", "MUL.u32 s2, s2, s2", "LD.b32.glob s2, [s0 + sr_zero + 0]"]
    for producers, r, zero in (vector, "v2", "v4"), (scalar, "s2", "s4"):
        uses = [f"ADD.u32 v3, {r}, c_one", f"SUB.u32 v3, c_one, {r}", f"MOVI {r}, 5"]
        uses += [f"ST.b32.glob [s0 + v0 + 0], {r}", f"ST.b32.glob [v1 + v0 + 32], {r}"]
        for producer in producers:
            source += "".join(f"{producer}\n{use}\nADD.u32 v3, {r}, {r}\n" for use in uses)
            # The result as an address
            for place in f"[s0 + {zero} + 64]", f"[{zero} + s0 + 64]":
                source += f"XOR.u32 {zero}, {r}, {r}\nLD.b32.glob v5, {place}\n"
        source += f"MOVI {r}, 3\n"
    for number, timing in enumerate([{}, SLOW]):
        run_source(source + "EXIT", tmp_path / str(number), target=target, **timing)


@pytest.mark.parametrize("target", TARGETS)
def test_third_operand(target, tmp_path):
    """TGT-004: a store reads its data through any port that is free, or in extra cycles."""
    setup = f"""
        MOVI s0, {BASE}
        MOVI s1, 8
        MOVI s2, 77
        SHL.u32 v0, sr_lane_id, c_two
        MOVI v1, {BASE}
        ADD.u32 v2, sr_lane_id, c_eight
        MUL.u32 v2, v2, v2
        ADD.u32 v3, v1, v0
        ADD.u32 v4, v0, v0
        SHR.u32 v4, v4, c_one
    """
    stores = ["[v1 + v0 + 0], v2", "[v1 + v0 + 32], v0", "[v1 + v0 + 64], v1", "[s0 + v0 + 96], v2"]
    stores += ["[v3 + s1 + 128], s2", "[s0 + v0 + 160], s0"]
    stores += ["[v3 + sr_zero + 192], v2", "[v1 + v4 + 224], v2", "[v1 + v0 + 256], c_q16_half"]
    # Every lane stores the same value at one address
    stores += ["[s0 + s1 + 288], s2", "[s0 + s1 + 292], s1", "[s0 + s1 + 296], s0"]
    source = setup + "\n".join(f"ST.b32.glob {store}" for store in stores) + "\nEXIT"
    for number, timing in enumerate([{}, SLOW]):
        run_source(source, tmp_path / str(number), size=512, target=target, **timing)


@pytest.mark.parametrize("target", TARGETS)
def test_exit_waits_for_a_load(target, tmp_path):
    """SIM-015: EXIT commits last, and the slot is not used again before that."""
    source = (
        f"MOVI s0, {BASE}\nLD.b32.glob v0, [s0 + sr_zero + 0]\nLD.b32.glob s1, [s0 + sr_zero + 4]"
    )
    source += "\nEXIT"
    run_source(source, tmp_path, grid=(12, 1), vgprs=1, target=target, latency=(40, 40))


def loop(body: str) -> str:
    return f"MOVI s0, 40\n.loop:\n{body}\nADD.u32 s0, s0, c_neg_one\nBRA.nz s0, .loop\nEXIT"


@pytest.mark.parametrize("target", TARGETS)
def test_warps_overlap(target, tmp_path):
    """ARCH-002: 8 warps hide the latency of one. Without that they would take 8 times as long."""

    def cycles(warps, source, **options):
        program = parse(source).hex(0)
        kernel = KernelDescriptor((8, 1), 2, (warps, 1))
        memory = Memory(size=4096)
        memory.write(memory.alloc(64), bytes(64))
        folder = tmp_path / str(warps)
        return cosim.cosim(program, kernel, memory, folder, target=target, **options).cycles

    assert cycles(8, loop("ADD.u32 s1, sr_zero, s0")) < 2 * cycles(
        1, loop("ADD.u32 s1, sr_zero, s0")
    )
    # While one warp waits for memory, the others compute.
    source = f"MOVI s2, {BASE}\n" + loop("ADD.u32 v0, sr_lane_id, s0\nMUL.u32 v1, v0, v0")
    load = source.replace("EXIT", "LD.b32.glob s1, [s2 + sr_zero + 0]\nADD.u32 s1, s1, s1\nEXIT")
    slow = {"latency": (300, 300)}
    assert cycles(2, load, **slow) < cycles(2, source) + 2 * 300 + 50


def test_a_finished_load_is_not_starved(tmp_path):
    """Vector code of a single warp fills the pipeline. The loads of the others get through."""
    body = "\n".join(f"ADD.u32 v{n}, sr_lane_id, s0" for n in range(8))
    source = f"MOVI s2, {BASE}\nLD.b32.glob s1, [s2 + sr_zero + 0]\n" + loop(body)
    run_source(source, tmp_path, grid=(8, 1), vgprs=8)
    lines = (tmp_path / "rtl.jsonl").read_text(encoding="utf-8").splitlines()
    loads = [n for n, line in enumerate(lines) if json.loads(line).get("mem_ops")]
    assert len(loads) == 8 and loads[-1] < len(lines) / 10


INCREMENT = f"""
    MOVI s0, {BASE}
    SHL.u32 v0, sr_tid_x, c_two
    LD.b32.glob v1, [s0 + v0 + 0]
    ADD.u32 v1, v1, c_one
    ST.b32.glob [s0 + v0 + 0], v1
    EXIT
"""


def test_a_core_runs_launch_after_launch(tmp_path):
    """ARCH-051: `launch_ready` says that the core can take another one."""
    memory = Memory(size=4096)
    memory.write(memory.alloc(64), bytes(64))
    kernel = KernelDescriptor((16, 1), 2)
    program = parse(INCREMENT).hex(0)
    outcome = cosim.cosim(program, kernel, memory, tmp_path, launches=3, **SLOW)
    assert outcome.memory.read(BASE, 64) == bytes([3, 0, 0, 0]) * 16


@pytest.mark.parametrize("cycles", [1, 5, 20, *range(30, 52), 200])
def test_reset_ends_a_launch(cycles, tmp_path):
    """ARCH-051: at any point, also while an access waits for its answer."""
    memory = Memory(size=4096)
    memory.write(memory.alloc(64), bytes(64))
    kernel = KernelDescriptor((16, 1), 2)
    options = {"latency": (15, 15), "reset_after": cycles}
    outcome = cosim.cosim(parse(INCREMENT).hex(0), kernel, memory, tmp_path, **options)
    assert outcome.memory.read(BASE, 64) == bytes([1, 0, 0, 0]) * 16


def test_a_program_error_is_reported_by_the_simulator(tmp_path):
    """The core does not check addresses (ISS-043)."""
    program = "\n".join(
        f"{w:016x}" for w in parse("LD.b32.glob s0, [c_one + c_four + 0]\nEXIT").words()
    )
    kernel = KernelDescriptor((8, 1), 1)
    memory = Memory(size=4096)
    memory.alloc(4)
    with pytest.raises(BusError, match="no buffer.*warp 0/0/0 at instruction 0, pc 0"):
        cosim.cosim(program, kernel, memory, tmp_path)
    source = f"MOVI s0, {BASE + 2}\nLD.b32.glob s0, [s0 + sr_zero + 0]\nEXIT"
    program = "\n".join(f"{w:016x}" for w in parse(source).words())
    memory.write(BASE, bytes(4))
    with pytest.raises(MemoryFault, match="misaligned"):
        cosim.cosim(program, kernel, memory, tmp_path)


@pytest.mark.parametrize("source", ["CMP.u32.eq p1, sr_zero, sr_zero", "LD.b32.lds s0, [s0+s0+0]"])
def test_the_core_stops_at_what_it_does_not_implement(source, tmp_path):
    """ISS-043. Stage 1 comes with M4."""
    words = parse(f"MOVI s0, 0\n{source.replace('+', ' + ')}\nEXIT").words()
    program = "\n".join(f"{w:016x}" for w in words)
    kernel = KernelDescriptor((8, 1), 1, lds_bytes=16)
    with pytest.raises(Mismatch, match="no commit for 200 cycles: warp 0/0/0 at instruction 1"):
        cosim.cosim(program, kernel, Memory(size=4096), tmp_path, timeout=200)
