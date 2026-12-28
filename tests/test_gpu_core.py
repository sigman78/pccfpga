"""The RTL core computes what the simulator does, instruction by instruction (SIM-015)."""

import copy
import dataclasses
import json
import random
import shutil
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor

import pytest

from host.launch import Host, ImageHost
from programs import kernels
from programs.launch import differences
from sim.asm import parse
from sim.core import Core, KernelDescriptor
from sim.disasm import disasm
from sim.isa import IllegalInstruction, load
from sim.memory import Memory
from sim.sanitizers import SimError
from sim.target import load_target
from tb import cosim
from tb.dram_model import BusError
from tests import test_kernels_basic, test_kernels_f16, test_kernels_fixed, test_kernels_groups
from tests.test_encoding import VARIANTS, random_instr
from tools import rtl_trace, study_instructions, study_memory, toolchain
from tools.trace.cost import CostAnalysis, load_costs
from tools.trace.reader import Trace, warp_key
from tools.trace.times import MEMORY_PARTS, Times

pytestmark = pytest.mark.skipif(
    not cosim.available(), reason="needs g++, make and the tools of `just toolchain`"
)
TARGETS = ["ecp5_85f", "reference"]
CORES = {name: (name, ()) for name in TARGETS}
CORES["two lanes"] = ("ecp5_85f", (("PHYS_LANES", 2),))  # no target has them (DEC-106)
SLOW = {"latency": (1, 40), "stall": 0.4}
BASE = 0x1000
EDGE = [0, 1, 2, 31, 32, 33, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFF, 0xDEADBEEF]


def run_rtl(words, kernel, memory, folder, target=TARGETS[0], **options):
    """Co-simulate, and give `memory` what the RTL wrote.

    The counters must be those of the simulator alone, unless the program reads sr_clock: then it
    may take other branches (SIM-008), or adds atomically: then the order of the warps matters.
    """
    isa = load()
    sr_clock = isa.named_by_name["sr_clock"].id
    instrs = [isa.decode(word) for word in words]
    varies = any(sr_clock in (i.rs1, i.rs2, i.rs3) or i.name == "ATOM_ADD" for i in instrs)
    ignored = {"launch": lambda entry: None}  # the bench compares them
    simulated = Core(words, kernel, copy.deepcopy(memory), target=target, **ignored).run()
    program = "\n".join(f"{word:016x}" for word in words)
    outcome = cosim.cosim(program, kernel, memory, folder, target=target, **options)
    assert varies or outcome.counters == simulated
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
    """Synthesis reads the same sources. The memories are 2 copies of the vGPRs in 2 banks for each
    physical lane, 2 of the sGPRs, the program, the cache, the banks of LDS and the SFU tables of
    each lane."""
    lanes = load_target(target).phys_lanes
    memories = 4 * lanes + 2 + 1 + 1 + load_target(target).lds_banks + lanes
    files = [p for p in cosim.sources("gpu_core") if p.parent.name == "rtl"]
    for path in files:  # relative names, because `read_slang` cannot read quoted ones
        shutil.copy(path, tmp_path)
    names = " ".join(path.name for path in files)
    script = f"read_slang --top gpu_core -G T=target_pkg::{target.upper()} {names}; proc; opt; "
    script += "check -assert; flatten; select -assert-count 0 t:$dlatch; "
    script += f"memory -nomap; select -assert-count {memories} t:$mem_v2 n:*mem n:*rom %u %i"
    result = toolchain.run("yosys", "-p", script, cwd=tmp_path)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("timing", [{}, SLOW], ids=["fast", "slow"])
@pytest.mark.parametrize("name", ["vector_add", "strided_fill", "2d_gradient"])
def test_proof_kernels(name, timing, target, tmp_path, monkeypatch):
    """The exit criterion of M2. The NumPy checks look at the memory of the RTL."""

    def run(words, kernel, memory, seed):
        return run_rtl(words, kernel, memory, tmp_path, target=target, seed=seed, **timing)

    test = getattr(test_kernels_basic, f"test_{name}")
    monkeypatch.setattr(test_kernels_basic, "run", run)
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
    """A program of integer instructions with every kind of operand, loops, branches and `GLOB`."""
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
    uniform += [r.name for r in isa.named if r.bits is not None]
    varying = [f"v{n}" for n in range(8)] * 2 + ["sr_lane_id", "sr_tid_x"]
    names = ("ADD", "SUB", "MUL", "MIN", "MAX", "AND", "OR", "XOR", "SHL", "SHR")
    alu = [f"{name}.{t}" for name in names for t in isa.by_name[name].types if t != "f16"]
    assert len(alu) == 16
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
            second = rng.choice(pool)
            if rng.random() < 0.2:  # ISA-090
                second = rng.choice([rng.randrange(-1 << 15, 1 << 15), -1 << 15, -1, 0, 32767])
            lines.append(f"{rng.choice(alu)} {rd}, {rng.choice(pool)}, {second}")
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
    stores += ["[v3 + sr_zero + 192], v2", "[v1 + v4 + 224], v2", "[v1 + v0 + 256], c_128"]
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
        program = parse(source).hex()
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


@pytest.mark.parametrize("target", TARGETS)
def test_a_finished_load_is_not_starved(target, tmp_path):
    """Seven warps fill the pipeline without a gap. The load of the other one still gets through."""
    busy = "\n".join(f"ADD.u32 v{n % 8}, sr_lane_id, s0" for n in range(60))
    source = f"MOVI s2, {BASE}\nMOVI s0, 1\nSUB.u32 s3, sr_bid_x, c_three\nBRA.nz s3, .busy\n"
    source += f"LD.b32.glob s1, [s2 + sr_zero + 0]\nEXIT\n.busy:\n{busy}\nEXIT"
    run_source(source, tmp_path, target=target, grid=(8, 1), vgprs=8)
    lines = (tmp_path / "rtl.jsonl").read_text(encoding="utf-8").splitlines()
    (load,) = [n for n, line in enumerate(lines) if json.loads(line).get("mem_ops")]
    assert load < len(lines) / 3


LOAD, SCALAR_LOAD = "LD.b32.glob v6, [s2 + v7 + 0]", "LD.b32.glob s6, [s2 + sr_zero + 0]"
BUSY = {
    "vgpr": "ADD.u32 v{n}, sr_lane_id, s0",
    "two beats at once": "ADD.f16 v{n}, c_f16_one, c_f16_one",
    "sgpr": "ADD.u32 s{m}, s0, s0",
    "predicate": "CMP.u32.lt p{m}, v7, s0",
    "nothing": "NOP",
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    ("access", "busy", "waits"),
    [
        ("ST.b32.glob [s2 + v7 + 0], v7", "vgpr", False),
        ("ATOM_ADD.u32.glob sr_zero, [s2 + v7 + 0], c_one", "vgpr", False),
        ("ATOM_ADD.u32.glob v6, [s2 + v7 + 0], c_one", "vgpr", True),
        (LOAD, "vgpr", True),
        (LOAD, "two beats at once", True),
        (LOAD, "sgpr", False),
        (LOAD, "predicate", False),
        (LOAD, "nothing", False),
        (SCALAR_LOAD, "sgpr", True),
        (SCALAR_LOAD, "vgpr", False),
        (SCALAR_LOAD, "predicate", False),
    ],
)
def test_an_access_waits_only_for_its_kind_of_register(target, access, busy, waits, tmp_path):
    """DEC-088 and DEC-125: it finishes while the pipeline writes no register, or another kind."""
    text = "\n".join(BUSY[busy].format(n=n % 6, m=3 + n % 3) for n in range(30))
    source = f"MOVI s2, {BASE}\nMOVI s0, 1\nSHL.u32 v7, sr_tid_x, c_two\n{access}\n{text}\nEXIT"
    run_source(source, tmp_path, target=target, block=(64, 1), vgprs=8, times=True)
    lines = (tmp_path / "rtl.jsonl").read_text(encoding="utf-8").splitlines()
    records = [record for record in map(json.loads, lines) if "cycles" in record]
    found = [record["cycles"] for record in records if record.get("mem_ops")]
    others = {record["cycles"]["write"] for record in records if not record.get("mem_ops")}
    assert len(found) == 8
    if waits:  # never in the cycle in which the pipeline writes
        assert not {cycles["write"] for cycles in found} & others
    else:
        assert {cycles["write"] - cycles["result"] for cycles in found} <= {2, 3}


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
    program = parse(INCREMENT).hex()
    outcome = cosim.cosim(program, kernel, memory, tmp_path, launches=3, **SLOW)
    assert outcome.memory.read(BASE, 64) == bytes([3, 0, 0, 0]) * 16


@pytest.mark.parametrize("cycles", [1, 5, 20, *range(30, 52), 200])
def test_reset_ends_a_launch(cycles, tmp_path):
    """ARCH-051: at any point, also while an access waits for its answer."""
    memory = Memory(size=4096)
    memory.write(memory.alloc(64), bytes(64))
    kernel = KernelDescriptor((16, 1), 2)
    options = {"latency": (15, 15), "reset_after": cycles}
    outcome = cosim.cosim(parse(INCREMENT).hex(), kernel, memory, tmp_path, **options)
    assert outcome.memory.read(BASE, 64) == bytes([1, 0, 0, 0]) * 16


# Each warp launches 5 times. The cache has the line at the address of the arguments, which a store
# would change. The last LAUNCH has nothing but EXIT behind it.
LAUNCHES = f"""
    MOVI s0, {BASE}
    LD.b32.glob s1, [s0 + sr_zero + 4]
    SHL.u32 s2, sr_bid_y, 23
    SHL.u32 s3, sr_warp_id, c_eight
    ADD.u32 s2, s2, s3
    LAUNCH [s2 + s3 + 0x101], s0
    ADD.u32 s4, s0, c_four
    LAUNCH [s2 + sr_bid_x + -1], s4
    LD.b32.glob s5, [s0 + sr_zero + 4]
    ADD.u32 s5, s5, sr_warp_id
    CMP.u32.eq p1, sr_lane_id, sr_zero
    SAVEXEC s6, p1
    LAUNCH [s5], sr_zero
    SETEXEC s6
    SHL.u32 v0, sr_tid_x, c_two
    SHL.u32 s7, sr_warp_id, 5
    SHL.u32 s8, sr_bid_y, 7
    ADD.u32 s7, s7, s8
    ADD.u32 s7, s7, s0
    @p1 ST.b32.glob [v0 + s7 + 64], s5
    LAUNCH [sr_warp_id + sr_warp_id + 3], s7
    LAUNCH [s2 + s5 + 2], s0
    EXIT
"""


@pytest.mark.parametrize("config", CORES)
@pytest.mark.parametrize("options", [{}, SLOW], ids=["fast", "slow"])
def test_launches(config, options, tmp_path):
    """ISA-077: every LAUNCH leaves the core once, with all bits, and touches no memory."""
    target, parameters = CORES[config]
    data = struct.pack("<128I", *(n * 0x01234567 & 0xFFFFFFFF for n in range(128)))
    options = options | {"target": target, "parameters": parameters}
    memory = run_source(LAUNCHES, tmp_path, (8, 4), (1, 3), 512, data, 1, **options)
    assert memory.read(BASE, 64) == data[:64]
    launched = [r["launch"] for r in Trace(tmp_path / "rtl.jsonl") if "launch" in r]
    assert len(launched) == 5 * 4 * 3
    assert {entry["kernel"] % 4 for entry in launched} == {0, 1, 2, 3}
    assert max(entry["grid_dim"][1] for entry in launched) >= 32


@pytest.mark.parametrize("warps", [1, 8])
@pytest.mark.parametrize("count", [1, 8, 32])
def test_the_estimate_of_launches(count, warps, tmp_path):
    """SIM-014: a LAUNCH takes a slot of the memory unit, and waits like a store."""
    source = "MOVI s0, 0x100100\n" + count * "LAUNCH [s0], sr_zero\n" + "EXIT"
    memory = Memory(size=8192)
    memory.alloc(256)
    program, kernel = parse(source), KernelDescriptor((8, warps), 4)
    cycles = cosim.cosim(program.hex(), kernel, memory, tmp_path, latency=(20, 20)).cycles
    trace = Trace(tmp_path / "rtl.jsonl")
    analysis = CostAnalysis(trace.program, load_costs()["ecp5_85f"], trace.header["kernel"])
    for record in trace:
        analysis.add(record)
    assert analysis.estimate().cycles == cycles


FAULTS = {
    "launch": ("MOVI s0, 0x100100\nLAUNCH [s0], c_two", "const_base 0x00000002 is not", 2),
    "misaligned": (f"MOVI s0, {BASE + 2}\nLD.b32.glob s1, [s0 + sr_zero + 0]", "misaligned", 2),
    "misaligned store": (
        f"MOVI s0, {BASE + 33}\nST.u16.glob [s0 + sr_zero + 0], s0",
        "misaligned",
        2,
    ),
    "const": ("LD.b32.const s1, [sr_zero + sr_zero + 32]", "outside the 32 bytes of CONST", 3),
    "const, across the end": ("LD.b32.const s1, [sr_zero + sr_zero + 29]", "outside the 32", 3),
    "const, far behind": ("MOVI s0, -4\nLD.b32.const s1, [s0 + sr_zero + 0]", "outside the 32", 3),
    "lds": ("MOVI v0, 1\nST.b32.lds [sr_zero + sr_zero + 16], v0", "16", 4),
    "opcode": (".word", "illegal opcode", 1),
    "reserved bit": (".bit", "NOP", 1),
}


@pytest.mark.parametrize("name", FAULTS)
def test_faults(name, tmp_path):
    """ISS-043: the core stops at a wrong instruction and names it, and the simulator agrees."""
    source, message, cause = FAULTS[name]
    words = parse("NOP\nEXIT").words()
    if source.startswith("."):
        words[0] = 0 if source == ".word" else words[0] | 1
    else:
        words = parse(source + "\nEXIT").words()
    memory = Memory(size=4096)
    memory.write(memory.alloc(64), bytes(64))
    kernel = KernelDescriptor((8, 1), 1, lds_bytes=16, const_base=BASE, const_size=32)
    program = "\n".join(f"{word:016x}" for word in words)
    with pytest.raises((SimError, IllegalInstruction), match=message) as error:
        cosim.cosim(program, kernel, memory, tmp_path, timeout=2000)
    # Without this note, the core went on and only the simulator has seen it.
    assert error.value.__notes__ == [f"The RTL reports it too, as fault {cause}."]


@pytest.mark.parametrize("target", TARGETS)
def test_a_program_that_fills_the_memory(target, tmp_path):
    """TGT-002: a loop runs across the middle of the program memory and calls a function near its
    start, with a link in the upper half. The program ends in the last word."""
    depth = load_target(target).imem_depth
    lines = [f"MOVI s0, {BASE}", "MOVI s1, 2", "MOVI s2, 3", "MOVI s3, 3"]
    lines += ["SHL.u32 v1, sr_lane_id, s1", "MOVI v0, 0", "BRA .again"]
    lines += [".low:", "FMA.u32 v0, v0, s2, c_one, 0", "RET s4"]

    def fill(to: int) -> None:
        count = sum(not line.startswith(".") for line in lines)
        lines.extend(["NOP"] * (to - count))

    fill(depth // 2 - 3)
    lines += [".again:", "ADD.u32 v0, v0, sr_lane_id", "NOP", "NOP", "NOP", "CALL s4, .low"]
    lines += ["SUB.u32 s3, s3, c_one", "BRA.nz s3, .again", "BRA .end"]
    fill(depth - 2)
    lines += [".end:", "ST.b32.glob [s0 + v1], v0", "EXIT"]
    source = "\n".join(lines)
    assert len(parse(source).words()) == depth
    memory = run_source(source, tmp_path, target=target)
    # Three rounds of v = (v + lane) * 3 + 1
    assert memory.read(BASE, 32) == struct.pack("<8I", *(39 * n + 13 for n in range(8)))


def run_until_fault(source, folder, warps=1, **options):
    """Runs a program in which each NOP stands for an illegal word. Returns the error."""
    nop = parse("NOP").words()[0]
    words = [0 if word == nop else word for word in parse(source + "\nEXIT").words()]
    memory = Memory(size=4096)
    memory.write(memory.alloc(64), bytes(64))
    kernel = KernelDescriptor((8, warps), 4, lds_bytes=16)
    program = "\n".join(f"{word:016x}" for word in words)
    with pytest.raises((SimError, IllegalInstruction)) as error:
        cosim.cosim(program, kernel, memory, folder, timeout=2000, **options)
    return error.value


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("between", [0, 1, 2, 3])
@pytest.mark.parametrize("latency", [1, 40])
def test_the_first_fault_of_a_warp_counts(target, between, latency, tmp_path):
    """ARCH-052: an illegal word is found in decode, long before an older access is checked."""
    good = f"MOVI s0, {BASE}\nLD.b32.glob s1, [s0 + sr_zero + 0]\n"
    source = good + "LD.b32.glob s2, [s0 + sr_zero + 2]\n" + "ADD.u32 s3, s0, s0\n" * between
    options = {"target": target, "latency": (latency, latency)}
    error = run_until_fault(source + "NOP", tmp_path / "access", **options)
    assert "misaligned" in str(error)
    assert error.__notes__ == ["The RTL reports it too, as fault 2."]
    # Without the wrong access, the core still finds the illegal word.
    source = good * 3 + "ADD.u32 s3, s0, s0\n" * between
    error = run_until_fault(source + "NOP", tmp_path / "word", **options)
    assert isinstance(error, IllegalInstruction)
    assert error.__notes__ == ["The RTL reports it too, as fault 1."]


@pytest.mark.parametrize("target", TARGETS)
def test_the_first_wrong_lane_counts(target, tmp_path):
    """Lane 3 passes together with lane 0 and is misaligned. But lane 1 comes before it, and is
    outside the 16 bytes of LDS. It needs the bank of lane 0, so its turn would only be later."""
    source = "AND.u32 v1, sr_lane_id, c_three\nSHL.u32 v1, v1, c_two\n"
    source += "ST.b32.lds [v1 + sr_zero + 0], sr_zero\n"
    source += "CMP.u32.eq p1, sr_lane_id, c_one\nCMP.u32.eq p2, sr_lane_id, c_three\n"
    source += "@p1 MOVI v1, 32\n@p2 MOVI v1, 6\nLD.b32.lds v0, [v1 + sr_zero + 0]"
    error = run_until_fault(source, tmp_path, target=target)
    assert "16 bytes of LDS" in str(error)
    assert error.__notes__ == ["The RTL reports it too, as fault 4."]


def test_all_warps_have_an_illegal_word(tmp_path):
    """They all wait for the same time, and one of them is reported with its own pc and warp."""
    source = "MOVI v0, 1\nMUL.u32 v1, v0, v0\nCMP.u32.eq p1, v1, v0\nNOP"
    error = run_until_fault(source, tmp_path, warps=8)
    assert error.__notes__ == ["The RTL reports it too, as fault 1."]


@pytest.mark.parametrize("space", ["const", "lds"])
def test_regions_smaller_than_an_access(space, tmp_path):
    """Most kernels have no LDS at all. The limit minus the size must not wrap around."""
    program = parse(f"LD.b32.{space} s1, [sr_zero + sr_zero + 0]\nEXIT").hex()
    memory = Memory(size=4096)
    memory.write(memory.alloc(64), bytes(64))
    kernel = KernelDescriptor((8, 1), 1, lds_bytes=0, const_base=BASE, const_size=2)
    with pytest.raises(SimError, match="outside") as error:
        cosim.cosim(program, kernel, memory, tmp_path, timeout=2000)
    assert "The RTL reports it too" in error.value.__notes__[0]


def test_unmapped_memory_is_reported(tmp_path):
    """No hardware knows which addresses the host has allocated, so the bus model checks them."""
    program = parse("LD.b32.glob s0, [c_eight + sr_zero + 0]\nEXIT").hex()
    memory = Memory(size=4096)
    memory.alloc(4)
    with pytest.raises(BusError, match="no buffer.*warp 0/0/0 at instruction 0, pc 0"):
        cosim.cosim(program, KernelDescriptor((8, 1), 1), memory, tmp_path)


DECODE_BENCH = """
module tb;
  import isa_pkg::*, core_pkg::*;
  logic [63:0] words[{count}];
  instr_t instr;
  decoded_t decoded;
  logic legal;
  decode_unit unit (.*);
  initial begin
    $readmemh("words.hex", words);
    for (int n = 0; n < {count}; n++) begin
      instr = words[n];
      #1 $display("%b", legal);
    end
    $finish;
  end
endmodule
"""


def test_decoder_knows_every_legal_word(tmp_path):
    """ISA-003: legal words of every variant, and the same with one bit flipped."""
    isa, rng = load(), random.Random(1)
    words = []
    for variant in VARIANTS:
        for _ in range(12):
            word = isa.encode(random_instr(rng, *variant))
            words += [word, *(word ^ 1 << bit for bit in range(64))]
    words += [rng.getrandbits(64) for _ in range(2000)]
    first = isa.fields["rs1"][1], isa.fields["rs2"][1], isa.fields["rs3"][1]
    for word in words[::65]:  # a copy; c_imm in each place, with and without a number (ISA-090)
        for lsb in first:
            changed = word & ~(255 << lsb) | isa.reg_imm << lsb
            words += [changed, changed & ~0xFFFF, changed | 0x8001]

    def legal(word):
        try:
            isa.decode(word)
        except IllegalInstruction:
            return False
        return True

    (tmp_path / "words.hex").write_text("\n".join(f"{word:016x}" for word in words))
    (tmp_path / "tb.sv").write_text(DECODE_BENCH.format(count=len(words)))
    files = [*cosim.PACKAGES, cosim.ROOT / "rtl" / "decode_unit.sv", tmp_path / "tb.sv"]
    options = [
        "--binary",
        "-Wno-fatal",
        "-Wno-lint",
        "--top-module",
        "tb",
        "--Mdir",
        tmp_path / "o",
    ]
    built = toolchain.run("verilator", *options, *files, cwd=tmp_path)
    assert built.returncode == 0, built.stderr
    run = subprocess.run([tmp_path / "o" / "Vtb"], cwd=tmp_path, capture_output=True, text=True)
    lines = [line for line in run.stdout.splitlines() if line in ("0", "1")]
    assert len(lines) == len(words)
    wrong = [
        f"{word:016x} {word >> 57:#x}: RTL {line}"
        for word, line in zip(words, lines, strict=True)
        if (line == "1") != legal(word)
    ]
    assert not wrong, wrong[:20]


# Arithmetic -------------------------------------------------------------------------------------

F16_EDGE = [0x0000, 0x8000, 0x0001, 0x83FF, 0x0400, 0x8400, 0x3BFF, 0x3C00, 0xBC00, 0x3C01, 0x3555]
F16_EDGE += [0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0xFD01, 0x4248, 0xC000, 0x1400, 0x9400, 0x6400]
SKIPPED = {"NOP", "EXIT", "BRA", "CALL", "RET", "BAR", "SAVEXEC", "SETEXEC", "LD", "ST", "ATOM_ADD"}
SKIPPED |= {"LAUNCH"}
ARITHMETIC = [variant for variant in VARIANTS if variant[0].name not in SKIPPED]


PREDICATES = {("CMP", "rd"), ("PLOG", "rd"), ("PLOG", "rs1"), ("PLOG", "rs2"), ("VOTE", "rs1")}
PREDICATES |= {("SEL", "rs3")}


def random_word(rng: random.Random) -> int:
    kind = rng.random()
    if kind < 0.35:
        return rng.choice(F16_EDGE) << 16 | rng.choice(F16_EDGE)
    if kind < 0.6:  # f16 numbers close to 1, whose sums cancel
        return rng.randrange(0x3400, 0x4400) << 16 | rng.randrange(0xB400, 0xC400)
    if kind < 0.75:
        return rng.choice(EDGE)
    return rng.getrandbits(32) >> rng.randrange(0, 32, 4)


def random_arithmetic(rng: random.Random, count: int) -> str:
    """Every instruction without memory accesses, on few registers, under changing EXEC masks."""
    isa = load()
    sgpr, named = isa.sgpr.start, isa.named_by_name
    lines = [
        f"MOVI s14, {BASE:#x}",
        "SHL.u32 v14, sr_lane_id, c_two",
        "SHL.u32 v13, sr_warp_id, c_eight",
    ]
    lines.append("ADD.u32 v14, v14, v13")
    for n in range(12):
        lines.append(f"LD.b32.glob v{n}, [s14 + v14 + {64 * n}]")
        lines.append(f"LD.b32.glob s{n}, [s14 + sr_zero + {4 * rng.randrange(256)}]")
    lines += [f"CMP.u32.lt p{n}, v{n}, v{n + 1}" for n in range(1, 8)]

    def renamed(instr):
        """The same instruction on v0 to v11 and s0 to s11."""

        def register(name, reg):
            if name not in isa.by_name[instr.name].used_operands(instr.space, instr.type):
                return reg
            if (instr.name, name) in PREDICATES:
                return reg
            if reg in isa.sgpr:
                return sgpr + reg % 12
            return reg % 12 if reg in isa.vgpr else reg

        fields = {
            name: register(name, getattr(instr, name)) for name in ("rd", "rs1", "rs2", "rs3")
        }
        return dataclasses.replace(instr, **fields)

    def some(n):
        for _ in range(n):
            instr = renamed(random_instr(rng, *rng.choice(ARITHMETIC)))
            if named["sr_clock"].id in (instr.rs1, instr.rs2, instr.rs3):
                continue
            lines.append(disasm(isa, isa.encode(instr)))

    def predicate():
        return rng.choice(["", "~"]) + f"p{rng.randrange(1, 8)}"

    some(count // 4)
    for block in range(count // 16):
        kind = rng.random()
        if kind < 0.6:  # if and else, sometimes with another one inside
            lines.append(f"SAVEXEC s12, {predicate()}, .else{block}")
            some(rng.randrange(1, 8))
            if rng.random() < 0.5:
                lines.append(f"SAVEXEC s13, {predicate()}")
                some(rng.randrange(0, 4))
                lines.append("SETEXEC s13")
            lines.append(f".else{block}:")
            lines.append(f"SETEXEC.xor s12, .end{block}")
            some(rng.randrange(1, 6))
            lines += [f".end{block}:", "SETEXEC s12"]
        elif kind < 0.8:
            lines += [f"CALL s15, .sub{block}", f"BRA .after{block}", f".sub{block}:"]
            some(rng.randrange(1, 5))
            lines += ["RET s15", f".after{block}:"]
        else:
            lines += [f"VOTE.any s12, {predicate()}", f"BRA.z s12, .on{block}"]
            some(rng.randrange(1, 5))
            lines += [f".on{block}:", "BAR"]
        some(rng.randrange(0, 8))
    return "\n".join([*lines, "EXIT"])


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("seed", range(12))
def test_random_arithmetic(core, seed, tmp_path):
    target, parameters = CORES[core]
    rng = random.Random(seed)
    block, grid, vgprs = [((8, 1), (1, 1), 16), ((16, 1), (3, 1), 16), ((64, 1), (1, 1), 16)][
        seed % 3
    ]
    data = b"".join(random_word(rng).to_bytes(4, "little") for _ in range(1024))
    source = random_arithmetic(rng, 400)
    options = {"target": target, "parameters": parameters, "seed": seed}
    run_source(source, tmp_path, block, grid, 4096, data, vgprs, **options)


def test_every_f16_pair_of_edges(tmp_path):
    """Arithmetic on all pairs of special numbers, and SFU, FTOI, ITOF and PACK on many numbers."""
    rng = random.Random(3)
    pairs = [(a, b) for a in F16_EDGE for b in F16_EDGE]
    pairs += [(rng.getrandbits(16), rng.getrandbits(16)) for _ in range(1024 - len(pairs))]
    data = b"".join((a | b << 16).to_bytes(4, "little") for a, b in pairs)
    source = f"""
        MOVI s0, {BASE}
        SHL.u32 v0, sr_tid_x, c_two
        SHL.u32 v1, sr_bid_x, c_eight
        ADD.u32 v0, v0, v1
        LD.b32.glob v2, [s0 + v0 + 0]
        UNPACK.f16 v10, v2, 1
        ADD.f16 v3, v2, v10
        SUB.f16 v3, v2, v10
        FMA.f16 v4, v2, v10, v2
        FMA.f16 v5, v2, v2, v10
        FMA.f16 v5, v2, v4, v5
        MIN.f16 v6, v2, v10
        MAX.f16 v6, v2, v10
        CMP.f16.eq p1, v2, v10
        CMP.f16.ne p2, v2, v10
        CMP.f16.lt p3, v2, v10
        CMP.f16.le p4, v2, v10
        PACK.f16.rgb8 v7, v2, v10, v4, 77
        PACK.f16.put8 v7, v7, v10, 3
        PACK.f16.put8 v7, v7, v2, 1
        """
    for number, fn in enumerate(("rcp", "rsq", "sin", "cos")):
        source += f"SFU.f16.{fn} v{6 + number}, v2\nSFU.f16.{fn} v{6 + number}, v10\n"
    for kind in ("i32", "u32"):
        for fraction in range(32):
            source += f"FTOI.{kind} v11, v2, {fraction}\nFTOI.{kind}.rnd v11, v10, {fraction}\n"
            source += f"ITOF.{kind} v12, v2, {fraction}\nITOF.{kind} v12, v11, {fraction}\n"
    run_source(source + "EXIT", tmp_path, (64, 1), (16, 1), 4096, data)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("block", [(64, 1), (1, 64)], ids=["row", "column"])
def test_f16_of_special_registers(block, target, tmp_path):
    """The two f16 units of a lane share the special registers (DEC-100). That is right because
    those that differ between threads are below 1024, and an f16 that small counts as 0."""
    source = f"MOVI s0, {BASE}\nADD.u32 v0, sr_tid_x, sr_tid_y\nSHL.u32 v0, v0, c_two\n"
    source += "LD.b32.glob v1, [s0 + v0 + 0]\nMOVI s1, 0x3E00\n"
    for name in ("sr_tid_x", "sr_tid_y", "sr_lane_id", "sr_warp_id", "sr_bdim_x", "sr_exec"):
        source += f"""
            ADD.f16 v2, {name}, v1
            SUB.f16 v2, v1, {name}
            FMA.f16 v2, {name}, s1, v1
            FMA.f16 v2, v1, {name}, s1
            FMA.f16 v2, v1, s1, {name}
            FMA.f16 v2, v1, v2, {name}
            """
        source += "\n".join(f"SFU.f16.{fn} v3, {name}" for fn in ("rcp", "rsq", "sin", "cos"))
    data = b"".join((0x3C00 + 37 * n).to_bytes(4, "little") for n in range(64))
    run_source(source + "\nEXIT", tmp_path, block, data=data, target=target)


def test_every_f16_as_a_byte(tmp_path):
    """PACK.f16 on all 65536 numbers, and UNPACK.unorm8 on all bytes (ISA-063, ISA-064)."""
    source = """
        MUL.u32 v0, sr_bid_x, sr_bdim_x
        MUL.u32 v0, v0, c_three
        MUL.u32 v1, sr_tid_x, c_three
        ADD.u32 v0, v0, v1
        ADD.u32 v1, v0, c_one
        ADD.u32 v2, v0, c_two
        PACK.f16.rgb8 v3, v0:f16, v1:f16, v2:f16, 255
        UNPACK.unorm8 v4, v0, 0
        UNPACK.unorm8 v5, v0, 1
        SHL.u32 v6, v0, c_sixteen
        UNPACK.unorm8 v7, v6, 2
        UNPACK.unorm8 v7, v6, 3
        PACK.f16.rgb8 v3, v4, v5, v7, 0
        EXIT"""
    run_source(source, tmp_path, (64, 1), (342, 1))


def test_every_shift_of_a_product(tmp_path):
    """ISA-061: FMA with all shifts, on numbers of all sizes."""
    rng = random.Random(9)
    data = b"".join(random_word(rng).to_bytes(4, "little") for _ in range(1024))
    source = f"""
        MOVI s0, {BASE}
        SHL.u32 v0, sr_tid_x, c_two
        SHL.u32 v1, sr_bid_x, c_eight
        ADD.u32 v0, v0, v1
        LD.b32.glob v1, [s0 + v0 + 0]
        LD.b32.glob v2, [s0 + v0 + 256]
        LD.b32.glob v3, [s0 + v0 + 512]
        """
    for shift in range(33):
        for kind in ("u32", "i32"):
            cast = ", ".join(f"v{n}:{kind}" for n in (1, 2, 3))
            source += f"FMA.{kind} v4, {cast}, {shift}\nFMA.{kind}.rnd v4, {cast}, {shift}\n"
    run_source(source + "EXIT", tmp_path, (64, 1), (14, 1), 4096, data)


def random_memory(rng: random.Random) -> str:
    """Loads and stores of all spaces and sizes. Each thread has 32 bytes of its own in GLOB and in
    LDS, and all threads share 64 bytes that only ATOM_ADD changes."""
    lines = [f"MOVI s0, {BASE:#x}", f"MOVI s1, {BASE + 1024:#x}", "MUL.u32 v0, sr_bid_x, sr_bdim_x"]
    lines += ["ADD.u32 v0, v0, sr_tid_x", "SHL.u32 v0, v0, c_four", "ADD.u32 v0, v0, v0"]
    lines += [
        "SHL.u32 v1, sr_tid_x, c_four",
        "ADD.u32 v1, v1, v1",
        "MUL.u32 v2, sr_lane_id, c_four",
    ]
    lines += ["AND.u32 v3, sr_lane_id, c_three", "CMP.u32.lt p1, v3, c_two"]
    lines += [f"ST.b32.lds [v1 + sr_zero + {offset}], v0" for offset in range(0, 32, 4)]
    lines += ["MOVI v4, 5", "MOVI v5, 7", "MOVI v6, 9", "MOVI v7, 11", "MOVI s4, 13"]
    sizes = {"b32": 4, "u8": 1, "i8": 1, "u16": 2, "i16": 2, "f16": 2}
    epoch = 0
    for _ in range(70):
        guard = rng.choice(["", "", "", "@p1 ", "@~p1 "])
        reg = f"v{rng.randrange(4, 8)}"
        kind = rng.choice(sorted(sizes))
        offset = rng.randrange(0, 32, sizes[kind])
        space, base = rng.choice([("glob", "s1 + v0"), ("lds", "v1 + sr_zero")])
        what = rng.random()
        if what < 0.35:
            lines.append(f"{guard}LD.{kind}.{space} {reg}, [{base} + {offset}]")
        elif what < 0.65:
            kind = {"i8": "u8", "i16": "u16"}.get(kind, kind)
            lines.append(f"{guard}ST.{kind}.{space} [{base} + {offset}], {reg}")
        elif what < 0.75:
            lines.append(f"{guard}LD.{kind}.const {reg}, [v2 + sr_zero + {offset}]")
        elif what < 0.8:
            lines.append(f"LD.b32.const s4, [sr_zero + sr_zero + {4 * rng.randrange(64)}]")
        elif what < 0.9:
            place = rng.choice(["s0 + v2 + 256", "s0 + sr_zero + 256", "s0 + v3 + 252"])
            if "v3" in place:
                lines.append("SHL.u32 v3, sr_lane_id, c_two")
                place = "s0 + v3 + 256"
            rd = rng.choice([reg, "s5", "sr_zero"])
            place, value = ("s0 + sr_zero + 260", "s4") if rd == "s5" else (place, reg)
            guard = "" if rd == "s5" else guard
            lines.append(f"{guard}ATOM_ADD.u32.glob {rd}, [{place}], {value}")
        elif what < 0.95:
            lines.append(f"{guard}ATOM_ADD.u32.lds {reg}, [v1 + sr_zero + {offset & ~3}], v6")
        else:
            epoch += 1
            lines.append("BAR")
        lines.append(f"ADD.u32 v{rng.randrange(4, 8)}, {reg}, sr_lane_id")
    return "\n".join([*lines, "EXIT"])


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("seed", range(10))
def test_random_memory(core, seed, tmp_path):
    """Results of ATOM_ADD depend on the order of the warps, so the counters are not compared."""
    rng = random.Random(seed)
    memory = Memory(size=16384)
    memory.write(memory.alloc(1024 + 32 * 64), rng.randbytes(1024 + 32 * 64))
    block, grid = [((8, 1), (1, 1)), ((16, 1), (4, 1)), ((64, 1), (1, 1)), ((8, 1), (8, 1))][
        seed % 4
    ]
    kernel = KernelDescriptor(
        block, 8, grid, lds_bytes=32 * block[0], const_base=BASE, const_size=256
    )
    target, parameters = CORES[core]
    options = SLOW if seed % 2 else {"latency": (8, 12)}
    options = options | {"target": target, "parameters": parameters, "seed": seed}
    words = parse(random_memory(rng)).words()
    program = "\n".join(f"{word:016x}" for word in words)
    cosim.cosim(program, kernel, memory, tmp_path, **options)


OWN = 128  # bytes of LDS for each warp in `crowded_banks`


def crowded_banks(rng: random.Random, rounds: int) -> tuple[str, list[int]]:
    """Loads and stores in LDS whose lanes often need the same bank or the same word. Returns the
    program, and 8 offsets for each round: one for each lane, from CONST."""
    lines = [f"MOVI s0, {OWN}", "MUL.u32 s0, sr_warp_id, s0", "SHL.u32 v0, sr_lane_id, c_two"]
    lines += ["AND.u32 v3, sr_lane_id, c_three", "CMP.u32.lt p1, v3, c_two", "ADD.u32 v7, s0, v0"]
    lines += ["CMP.u32.ne p2, v3, c_one"]
    lines += [f"ST.b32.lds [v7 + sr_zero + {n}], v7" for n in range(0, OWN, 32)]
    lines += ["MOVI v4, 5", "MOVI v5, 7", "MOVI v6, 9"]
    sizes = {"b32": 4, "u8": 1, "i8": 1, "u16": 2, "i16": 2, "f16": 2}
    offsets: list[int] = []
    for n in range(rounds):
        guard = rng.choice(["", "", "", "@p1 ", "@~p1 ", "@p2 "])
        kind, reg = rng.choice(sorted(sizes)), f"v{rng.randrange(4, 7)}"
        size, what = sizes[kind], rng.random()
        window = rng.choice([4 * size, 8 * size, 16 * size, 32 * size, OWN])
        start = rng.randrange(0, OWN - min(window, OWN) + 1, 4)
        places = list(range(start, min(start + window, OWN), size))
        if rng.random() < 0.3:  # all in one bank, if there are 4 or 2 of them
            places = [place for place in places if place & 12 == start & 12] or places
        if what < 0.5:
            line = f"LD.{kind}.lds {reg}, [v2 + s0 + 0]"
        elif what < 0.9:  # no two lanes store the same byte
            kind = {"i8": "u8", "i16": "u16"}.get(kind, kind)
            places = places if len(places) >= 8 else list(range(0, OWN, size))
            line = f"ST.{kind}.lds [v2 + s0 + 0], {reg}"
        else:
            places = [place & ~3 for place in places]
            line = f"ATOM_ADD.u32.lds {reg}, [v2 + s0 + 0], v7"
        apart = line.startswith("ST")
        offsets += rng.sample(places, 8) if apart else rng.choices(places, k=8)
        lines += [f"LD.b32.const v2, [v0 + sr_zero + {32 * n}]", guard + line]
        # Often several accesses with the same addresses follow each other at once.
        for _ in range(rng.choice([0, 0, 1, 2])):
            other = f"v{rng.randrange(4, 7)}"
            lines.append(
                line.replace(reg, other) if apart else f"LD.{kind}.lds {other}, [v2 + s0 + 0]"
            )
        lines.append(f"ADD.u32 v{rng.randrange(4, 7)}, {reg}, sr_lane_id")
    return "\n".join([*lines, "EXIT"]), offsets


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("seed", range(8))
def test_crowded_banks(core, seed, tmp_path):
    """ISS-044. The LDS of the second workgroup does not begin at bank 0."""
    target, parameters = CORES[core]
    rng = random.Random(seed)
    source, offsets = crowded_banks(rng, 60)
    memory = Memory(size=16384)
    size = 4 * len(offsets)
    assert memory.alloc(size) == BASE
    memory.write(BASE, struct.pack(f"<{len(offsets)}I", *offsets))
    block, grid = [((8, 1), (12, 1)), ((64, 1), (2, 1)), ((16, 1), (6, 1))][seed % 3]
    lds_bytes = block[0] // 8 * OWN + 4 * (seed % 4)
    kernel = KernelDescriptor(block, 8, grid, lds_bytes=lds_bytes, const_base=BASE, const_size=size)
    options = SLOW if seed % 2 else {"latency": (8, 12)}
    program = "\n".join(f"{word:016x}" for word in parse(source).words())
    options = options | {"target": target, "parameters": parameters, "seed": seed}
    cosim.cosim(program, kernel, memory, tmp_path, **options)


def crowded_additions(rng: random.Random) -> str:
    """Atomic additions that often meet in one word, at all distances, also with other accesses in
    between. Lane L of a warp adds to word (L * factor + offset) & mask."""
    lines = [f"MOVI s0, {BASE:#x}", "MOVI s1, 0", "MOVI v6, 1", "ADD.u32 v7, sr_tid_x, c_two"]
    lines += ["AND.u32 v3, sr_lane_id, c_three", "CMP.u32.lt p1, v3, c_two", "MOVI v4, 0"]
    lines += ["SHL.u32 v5, sr_lane_id, c_two", "CMP.u32.eq p2, sr_warp_id, sr_zero"]
    lines += ["@p2 ST.b32.lds [v5 + sr_zero + 0], sr_zero", "BAR"]
    for _ in range(40):
        factor, mask = rng.choice([(0, 0), (1, 1), (1, 3), (3, 3), (1, 7), (5, 7), (3, 7)])
        lines += [f"MOVI s2, {factor}", f"MOVI s3, {rng.randrange(8)}", f"MOVI s4, {mask}"]
        lines += ["MUL.u32 v1, sr_lane_id, s2", "ADD.u32 v1, v1, s3", "AND.u32 v1, v1, s4"]
        lines += ["SHL.u32 v1, v1, c_two"]
        for _ in range(rng.randrange(1, 5)):
            guard = rng.choice(["", "", "@p1 ", "@~p1 "])
            space, base = rng.choice([("lds", "sr_zero"), ("lds", "sr_zero"), ("glob", "s0")])
            rd = rng.choice(["v4", "v5", "sr_zero"])
            value = rng.choice(["v6", "v7"])
            lines.append(f"{guard}ATOM_ADD.u32.{space} {rd}, [{base} + v1 + 0], {value}")
        if rng.random() < 0.6:
            # A single lane between two barriers. Behind a load from GLOB, its accesses to LDS
            # follow each other at once.
            lines += ["BAR", f"MOVI s2, {rng.randrange(8)}", "CMP.u32.eq p2, sr_tid_x, s2"]
            lines.append("@p2 LD.b32.glob v2, [s0 + sr_zero + 128]")
            for _ in range(rng.randrange(2, 5)):
                kind, place = rng.choice(["b32", "u8", "u16"]), 4 * rng.randrange(2)
                lines.append(
                    rng.choice(
                        [f"@p2 ATOM_ADD.u32.lds v5, [sr_zero + sr_zero + {place}], v7"] * 3
                        + [f"@p2 LD.{kind}.lds v4, [sr_zero + sr_zero + {place}]"]
                        + [f"@p2 ST.{kind}.lds [sr_zero + sr_zero + {place}], v7"]
                    )
                )
            lines.append("BAR")
    return "\n".join([*lines, "EXIT"])


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("seed", range(6))
def test_crowded_additions(target, seed, tmp_path):
    rng = random.Random(seed)
    memory = Memory(size=16384)
    memory.write(memory.alloc(256), rng.randbytes(256))
    block, grid = [((8, 1), (1, 1)), ((64, 1), (1, 1)), ((16, 1), (4, 1))][seed % 3]
    kernel = KernelDescriptor(block, 8, grid, lds_bytes=64)
    options = SLOW if seed % 2 else {"latency": (8, 12)}
    words = parse(crowded_additions(rng)).words()
    program = "\n".join(f"{word:016x}" for word in words)
    cosim.cosim(program, kernel, memory, tmp_path, target=target, seed=seed, **options)


def test_lds_limits_the_resident_workgroups(tmp_path):
    """ARCH-045: 4 warp slots are free, but the LDS has room for 2 workgroups of 8000 bytes only."""
    source = "SHL.u32 v0, sr_lane_id, c_two\nST.b32.lds [v0 + sr_zero + 7968], sr_bid_x\nBAR\n"
    source += "NOP\n" * 40 + "LD.b32.lds v1, [v0 + sr_zero + 7968]\n"
    source += f"MOVI s0, {BASE}\nSHL.u32 s1, sr_bid_x, c_two\nSHL.u32 s1, s1, c_three\n"
    source += "ADD.u32 s0, s0, s1\nST.b32.glob [s0 + v0 + 0], v1\nEXIT"
    memory = Memory(size=4096)
    memory.alloc(256)
    kernel = KernelDescriptor((8, 1), 2, (8, 1), lds_bytes=8000)
    run_rtl(parse(source).words(), kernel, memory, tmp_path)
    assert memory.read(BASE, 256) == b"".join(n.to_bytes(4, "little") * 8 for n in range(8))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("timing", [{}, SLOW], ids=["fast", "slow"])
@pytest.mark.parametrize("seed", range(4))
def test_lines_replace_each_other(seed, timing, target, tmp_path):
    """Loads, stores and atomic additions in more lines than two sets of the cache can hold.

    `s0` to `s3` are 2 KB apart. So are the lanes with `v2`, and with `v1` they are neighbors.
    """
    rng = random.Random(seed)
    source = [f"MOVI s{n}, {BASE + 2048 * n}" for n in range(4)]
    source += ["SHL.u32 v1, sr_lane_id, c_two", "MOVI s4, 9", "SHL.u32 v2, v1, s4"]
    source += [f"ADD.u32 v{n}, v1, v2" for n in range(3, 8)]
    for _ in range(200):
        rd, value = rng.randint(3, 7), rng.randint(3, 7)
        address = f"[s{rng.randrange(4)} + v{1 + (rng.random() < 0.1)} + {rng.choice((0, 32, 64))}]"
        scalar = f"[s{rng.randrange(4)} + sr_zero + {rng.choice((0, 4, 32, 60))}]"
        # A line comes, and the next access stores in another one of its set, which has to stay.
        came, other = rng.sample(range(4), 2)
        at = rng.choice((0, 32))
        same = f"[s{other} + v1 + {at}]"
        source += [f"LD.b32.glob s5, [s{came} + sr_zero + {at}]"]
        source += [f"ST.b32.glob {same}, v{value}", f"LD.b32.glob v{rd}, {same}"]
        source.append(
            rng.choice(
                (
                    f"LD.b32.glob v{rd}, {address}",
                    f"LD.b32.glob s{rng.randint(5, 7)}, {scalar}",
                    f"LD.b32.glob s5, [s8 + sr_zero + {rng.choice((0, 2048))}]",  # constants
                    f"LD.b32.const s6, [sr_zero + sr_zero + {rng.choice((0, 2048))}]",
                    f"ST.b32.glob {address}, v{value}",
                    f"ATOM_ADD.u32.glob v{rd}, {address}, v{value}",
                )
            )
        )
    memory = Memory(size=32768)
    data = bytes(rng.randrange(256) for _ in range(22 * 1024))
    memory.write(memory.alloc(len(data)), data)
    constants = memory.alloc(4096)
    memory.write(constants, data[:4096])
    kernel = KernelDescriptor((8, 1), 8, const_base=constants, const_size=4096)
    words = parse("\n".join([f"MOVI s8, {constants}", *source, "EXIT"])).words()
    run_rtl(words, kernel, memory, tmp_path, target=target, seed=seed, **timing)


def test_constants_are_fresh_in_every_launch(tmp_path):
    """ARCH-046: each launch reads what the one before has written elsewhere, through one cache."""
    source = f"""
        MOVI s0, {BASE}
        LD.b32.const s1, [sr_zero + sr_zero + 0]
        LD.b32.glob s2, [s0 + sr_zero + 64]
        ADD.u32 s2, s2, s1
        CMP.u32.eq p1, sr_lane_id, sr_zero
        @p1 ST.b32.glob [s0 + sr_zero + 64], s2
        EXIT"""
    memory = Memory(size=4096)
    memory.write(memory.alloc(256), (5).to_bytes(4, "little") * 64)
    kernel = KernelDescriptor((8, 1), 2, const_base=BASE, const_size=4)
    outcome = cosim.cosim(parse(source).hex(), kernel, memory, tmp_path, launches=3)
    assert outcome.memory.read(BASE + 64, 4) == (20).to_bytes(4, "little")


KERNEL_TESTS = [
    (test_kernels_groups, "divergent_if_else"),
    (test_kernels_groups, "parallel_reduction"),
    (test_kernels_groups, "tile_binner"),
    (test_kernels_fixed, "gemm"),
    (test_kernels_f16, "matrix_multiply"),
    (test_kernels_f16, "quad_derivatives_and_warp_sums"),
]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("timing", [{"latency": (8, 12)}, SLOW], ids=["fast", "slow"])
@pytest.mark.parametrize(("module", "name"), KERNEL_TESTS, ids=[name for _, name in KERNEL_TESTS])
def test_larger_proof_kernels(module, name, timing, target, tmp_path, monkeypatch):
    """The exit criteria of M4 and M5, with the checks of the simulator tests."""

    def run(words, kernel, memory, seed):
        return run_rtl(words, kernel, memory, tmp_path, target=target, **timing)

    monkeypatch.setattr(test_kernels_groups, "run", run)
    getattr(module, f"test_{name}")(seed=None)


EXAMPLE_SIZES = {"gradient_blocks": (24, 16), "matmul_tuned": (16, 16), "mandelbrot": (24, 16)}
EXAMPLE_SIZES |= {"plasma_blocks": (24, 16)}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", EXAMPLE_SIZES)
def test_examples(name, target, tmp_path, monkeypatch):
    """The example shaders draw the image of their plain Python reference."""

    def run(words, kernel, memory, seed, target):
        options = {"target": target, "latency": (8, 12)}
        return run_rtl(words, kernel, memory, tmp_path, **options)

    monkeypatch.setattr("host.launch.run", run)
    host = ImageHost(*EXAMPLE_SIZES[name], target)
    kernels.IMAGES[name].draw(host)
    assert host.pixels() == kernels.IMAGES[name].reference(*EXAMPLE_SIZES[name])


STRESS = ["histogram", "scan_shuffle", "bitonic_shuffle", "sphere_trace"]


@pytest.mark.parametrize("name", STRESS)
def test_stress_kernels(name, tmp_path, monkeypatch):
    """Shared memory, atomics, shuffles and f16 in larger kernels."""

    def run(words, kernel, memory, target, **_):
        program = "\n".join(f"{word:016x}" for word in words)
        options = {"target": target, "latency": (8, 12)}
        outcome = cosim.cosim(program, kernel, memory, tmp_path, **options)
        memory.__dict__.update(outcome.memory.__dict__)
        return outcome.counters

    monkeypatch.setattr("host.launch.run", run)
    module = kernels.KERNELS[name]
    assert differences(module.run(Host()), module.reference()) == []


TIMED = """MOVI s0, 0x1000
MOVI v0, 1
ADD.u32 v1, v0, v0
ADD.u32 v2, v1, v1
LD.b32.glob s1, [s0 + sr_zero + 0]
LD.b32.glob s2, [s1 + s0 + 4]
BRA.z sr_zero, .on
NOP
.on:
EXIT"""


@pytest.mark.parametrize("lanes", study_instructions.CORES)
def test_times(lanes, tmp_path):
    """The trace says when each instruction passed the pipeline (SIM-013)."""
    kernel, beats = KernelDescriptor((8, 1), 4), 8 // lanes
    parameters = study_instructions.CORES[lanes][0]
    traces = []
    for times in (False, True):
        memory = Memory(size=2 * BASE)
        memory.write(memory.alloc(64), bytes(64))
        options = {"parameters": parameters, "launches": 2, "latency": (20, 20), "times": times}
        cosim.cosim(parse(TIMED).hex(), kernel, memory, tmp_path, **options)
        text = (tmp_path / "rtl.jsonl").read_text(encoding="utf-8")
        traces.append([json.loads(line) for line in text.splitlines()[1:-1]])
    plain, timed = traces
    cycles = {record["pc"]: record.pop("cycles") for record in timed}
    assert timed == plain  # nothing else changes
    order = (
        "enter",
        "ready",
        "issue",
        "first",
        "last",
        "lane",
        "request",
        "line",
        "result",
        "done",
    )
    for at in cycles.values():
        passed = [at[name] for name in order if name in at]
        assert passed == sorted(passed) and at["done"] <= at["write"]
    assert [cycles[pc]["last"] - cycles[pc]["first"] + 1 for pc in (1, 2, 3, 4)] == [beats] * 3 + [
        1
    ]
    assert cycles[3]["first"] - cycles[2]["last"] == 11
    assert "request" in cycles[4] and cycles[4]["line"] - cycles[4]["request"] > 20
    assert "request" not in cycles[5]  # it hits
    assert "lane" not in cycles[3]


def test_every_instruction_is_measured():
    """The page about the instructions is current, and the cost model agrees with it."""
    chosen, results = study_instructions.study()
    measured = {(case.name, case.instr.type, case.instr.space) for case in chosen}
    assert measured == {(op.name, *rest) for op, *rest in VARIANTS if op.name != "EXIT"}
    assert study_instructions.problems(chosen, results) == []
    page = study_instructions.PAGE.read_text(encoding="utf-8")
    command = "uv run python -m tools.study_instructions"
    assert study_instructions.page(chosen, results) == page, f"run `{command}`"


def test_kernels_with_times(tmp_path):
    setup = rtl_trace.Setup(latency=26)
    setup.build()
    [recorded] = rtl_trace.record("gradient_blocks", setup, tmp_path)
    trace, cycles = Trace(recorded.path), recorded.cycles
    assert trace.header["rtl"] == setup.description and trace.header["about"]
    times = Times(trace.program)
    spans = {}
    for record in trace:
        times.add(record)
        span, at = spans.setdefault(warp_key(record), []), record["cycles"]
        span += [at["first"]] + ([at["enter"]] if record["issue_seq_id"] == 0 else [])
    assert 0 < times.beats < times.cycles <= cycles
    # Every cycle of a warp has one reason.
    assert times.warp_cycles == sum(max(span) - min(span) for span in spans.values())
    # No instruction is faster than the least that `times` assumes.
    for record in trace:
        at = record["cycles"]
        for name, start, end, least in MEMORY_PARTS:
            if start in at and end in at:
                assert at[end] - at[start] >= least, (record["pc"], name)


def test_memory_page_of_the_core_alone():
    """One row of the page about memory is measured again. tests/test_shader.py has the others."""
    [case] = [c for c in study_memory.CASES if c.name == "`LD.glob` 8 lanes, miss, same line"]
    parameters = study_instructions.CORES[study_memory.LANES][0]
    cosim.build("gpu_core", study_instructions.TARGET, parameters)
    with ProcessPoolExecutor(4) as pool:
        tasks = [
            [pool.submit(study_memory.alone, case, warps, n) for warps in (1, study_memory.WARPS)]
            for n in study_memory.LATENCIES
        ]
        runs = [(one.result(), many.result()) for one, many in tasks]
    page = study_memory.PAGE.read_text(encoding="utf-8")
    command = "uv run python -m tools.study_memory"
    assert study_memory.alone_row(case, runs) in page, f"run `{command}`"
