"""The shader unit: its shaders, its host and the whole system with its SDRAM and display."""

import random
import re
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import pytest

from lang.shader import CompiledShader
from programs.shaders.gallery import SHADERS
from shader.board import Board, BoardError
from shader.toy import Shader, Toy, Uniform
from shader.unit import (
    CONST_BYTES,
    SECOND,
    Control,
    Layout,
    Register,
    Status,
    load_kernel,
    read_command,
    simulate,
    write_command,
)
from sim.asm import C, parse
from sim.core import KernelDescriptor, run
from sim.memory import Memory
from tb import cosim, shader_sim, unit_run
from tools import bitstream, bottlenecks, study_limits, study_memory, toolchain
from tools.rtl_trace import Setup

needs_tools = pytest.mark.skipif(not cosim.available(), reason="needs the tools and a compiler")
ROOT = Path(__file__).resolve().parent.parent
FREE = 0x300000  # memory that no shader uses


def test_the_registers_are_those_of_the_hardware():
    source = (cosim.ROOT / "rtl" / "shader" / "command_processor.sv").read_text(encoding="utf-8")
    names = re.findall(r"^    R_(\w+)(?: = 6'd(\d+))?(?:,.*)?$", source, re.MULTILINE)
    found, number = {}, -1
    for name, given in names:
        number = int(given) if given else number + 1
        found[name] = number
    assert found == {register.name: register for register in Register}


def test_commands():
    assert write_command(0x1000, [1, -1]) == b"W\0\x10\0\0\2\0\1\0\0\0\xff\xff\xff\xff"
    assert read_command(0xF0000004, 300) == b"R\4\0\0\xf0\x2c\1"


@pytest.mark.parametrize("name", SHADERS)
def test_shaders_run_in_any_order_of_the_warps(name):
    pictures = [simulate(SHADERS[name], 64, 48, 7, SECOND, seed=seed)[0] for seed in (None, 1)]
    assert pictures[0] == pictures[1]
    assert len(set(pictures[0])) > 10
    later, _ = simulate(SHADERS[name], 64, 48, 70, 9 * SECOND)
    assert later != pictures[0]


def test_gradient():
    pixels, _ = simulate(SHADERS["gradient"], 64, 48, frame=300)
    for y in range(48):
        for x in range(64):
            red, green = x * ((255 << 16) // 63) >> 16, y * ((255 << 16) // 47) >> 16
            assert pixels[64 * y + x] == 0xFF000000 | (300 & 255) << 16 | green << 8 | red


def test_position_is_centered():
    """x and y are f16 in units of the height, with 0 in the middle and y upwards."""

    def position(t: Toy):
        both = t.vreg("u32")
        t.PACK.u32.h16(both, t.x(), t.y)
        return both

    pixels, _ = simulate(Shader("", position), 64, 48)
    for index, pixel in enumerate(pixels):
        x, y = struct.unpack("<2e", pixel.to_bytes(4, "little"))
        assert x == pytest.approx((index % 64 - 31.5) / 48, abs=2**-10)
        assert y == pytest.approx((23.5 - index // 64) / 48, abs=2**-10)


def test_the_body_cannot_get_a_register_of_the_setup():
    """Values of the setup that are first used late must not share a register with the body."""

    def pixel(t: Toy):
        first = t.sreg("u32")
        t.ADD.u32(first, C.sr_zero, C.c_one)
        t.free(first)
        total = t.vreg("u32")
        t.ADD.u32(total, t.bits(1000), first)
        return total

    pixels, _ = simulate(Shader("", pixel), 64, 48)
    assert set(pixels) == {1001}
    toy = Toy(64, 48)
    with pytest.raises(ValueError, match="cannot have branches"), toy.setup():
        toy.label("here")


def test_parameters():
    def pixel(t: Toy):
        color = t.vreg("u32")
        t.ADD.u32(color, t.parameter(1), t.uniform(Uniform.BUTTONS))
        return color

    pixels, _ = simulate(Shader("", pixel, (5, 6000)), 64, 48, buttons=64)
    assert set(pixels) == {6064}


def test_clock_dividers():
    for mhz in (60, 62.5, 70, 75, 80, 83.3):
        reference, feedback, second, output = bitstream.pll(mhz)
        clock = bitstream.frequency((reference, feedback, second, output)) / 10**6
        assert abs(clock - mhz) < 0.5
        oscillator = clock * output
        assert 400 <= oscillator <= 800 and 25 / reference >= 10
        assert oscillator / second / feedback == Fraction(25, reference)  # what the PLL locks on
        assert 8 <= oscillator / second <= 400


# The whole system -------------------------------------------------------------------------------


def buttons(t: Toy):
    """A shader whose color is the state of the buttons."""
    color = t.vreg("u32")
    t.ADD.u32(color, t.uniform(Uniform.BUTTONS), C.sr_zero)
    return color


def shown(pixels: list[int], scale: int) -> list[int]:
    """What the display gets for an image in memory."""
    width = 640 // scale
    rows = range(480)
    return [pixels[y // scale * width + x // scale] & 0xFFFFFF for y in rows for x in range(640)]


@needs_tools
@pytest.mark.parametrize(
    ("name", "lanes", "scale", "memory_mhz"),
    [("ball", 4, 2, 100), ("julia", 2, 2, 100), ("gradient", 4, 1, 100), ("gradient", 4, 1, 125)],
)
def test_images_are_those_of_the_simulator(name, lanes, scale, memory_mhz, tmp_path):
    """SIM-016: in memory, and as the display gets them. The SDRAM checks its times in ns."""
    at = 3 * SECOND
    steps = [("load", SHADERS[name], 100, at), ("image",), ("display",)]
    result = shader_sim.run(steps, tmp_path, lanes, scale, memory_hz=memory_mhz * 1_000_000)
    assert not result.error, result.error
    pixels, _ = simulate(SHADERS[name], 640 // scale, 480 // scale, 100, at)
    assert result.images == [pixels]
    assert result.display == shown(pixels, scale)
    assert result.late == 0


@needs_tools
def test_running(tmp_path):
    """DEC-081: three framebuffers in turn, one image for each refresh, and time that goes on."""
    at, control = 5 * SECOND, Register.CONTROL.address
    steps = [("load", SHADERS["gradient"], 3, at), ("write", control, [Control.RUN])]
    steps += [("refreshes", 6), ("write", control, [0]), ("display",)]
    steps += [("read", Register.FRAME.address, 2), ("read", Register.FINISHED.address, 1)]
    steps += [("read", base, 1) for base in Layout(320, 240).buffers]
    result = shader_sim.run(steps, tmp_path)
    assert not result.error, result.error
    (frame, now), (finished,), *corners = result.answers
    assert 3 + 6 <= frame <= 3 + 9  # it draws ahead until all three buffers are full
    assert finished == (frame - 3 - 1) % 3
    images = sorted(pixel >> 16 & 0xFF for (pixel,) in corners)
    assert images == [frame - 3, frame - 2, frame - 1]
    assert at + 5 * 1101 <= now <= at + 7 * 1101 and (now - at) % 1101 == 0
    last, _ = simulate(SHADERS["gradient"], 320, 240, frame - 1)
    assert result.display == shown(last, 2)
    assert result.late == 0


@needs_tools
def test_buttons_and_computation(tmp_path):
    """DEC-081: a plain launch runs any kernel, here with stores of bytes, and shows nothing."""

    rng = random.Random(2)
    before = [rng.getrandbits(32) for _ in range(64)]
    source = f"MOVI s0, {FREE}\nSHL.u32 v0, sr_lane_id, c_three\nSHL.u32 s1, sr_warp_id, c_three\n"
    source += "SHL.u32 s1, s1, c_three\nADD.u32 s0, s0, s1\nST.u8.glob [s0 + v0 + 1], sr_tid_x\n"
    source += "ST.u16.glob [s0 + v0 + 6], sr_tid_x\nST.u8.glob [s0 + v0 + 3], sr_tid_x\nEXIT"
    kernel = KernelDescriptor((32, 1), 4)
    steps = [("load", Shader("", buttons)), ("image",), ("write", FREE, before)]
    steps += [("write", *write) for write in load_kernel(parse(source).words(), kernel)]
    steps += [("launch",), ("read", FREE, 64), ("read", Register.FRAME.address, 1)]
    result = shader_sim.run(steps, tmp_path, buttons=0b1010101)
    assert not result.error, result.error
    assert set(result.images[0]) == {0b1010101}
    expected = bytearray(struct.pack("<64I", *before))
    for thread in range(32):
        expected[8 * thread + 1] = expected[8 * thread + 3] = thread
        expected[8 * thread + 6 : 8 * thread + 8] = thread.to_bytes(2, "little")
    assert struct.pack("<64I", *result.answers[0]) == expected
    assert result.answers[1] == [1]


@needs_tools
def test_the_unit_recovers_from_a_fault(tmp_path):
    """ARCH-052: the host resets the core while the warps that go on have accesses on their way."""
    source = f"MOVI s0, {FREE}\nMOVI v0, 1\nCMP.u32.eq p1, sr_warp_id, sr_zero\n"
    source += "LD.b32.const v1, [sr_warp_id + sr_zero + 0]\n"
    source += "ST.b32.glob [s0 + v0 + 3], v0\n" * 4
    words = parse(source + "EXIT").words()
    kernel = KernelDescriptor((64, 1), 4, const_base=0x1000, const_size=CONST_BYTES)
    steps = [("write", *write) for write in load_kernel(words, kernel)]
    steps += [("launch",), ("read", Register.FAULT_PC.address, 3)]
    steps += [("load", SHADERS["gradient"], 9), ("image",)]
    result = shader_sim.run(steps, tmp_path)
    assert not result.error, result.error
    (status,) = result.faults
    assert status & Status.READY and status >> 8 & 7 == 2  # misaligned
    assert result.answers == [[3, 0, 0]] and status >> 11 & 7 == 1
    assert result.images[0] == simulate(SHADERS["gradient"], 320, 240, 9)[0]


@pytest.mark.parametrize(
    "shader",
    [SHADERS["plasma"], CompiledShader.load(ROOT / "programs" / "shaders" / "plasma.pcc")],
    ids=("hand", "pcc"),
)
def test_plasma_has_no_block_in_the_middle(shader):
    """Squares below 2**-14 count as 0, which once gave 4 x 4 pixels in the middle one color."""
    width, height = 320, 240
    pixels, _ = simulate(shader, width, height)

    def jump(at: int, other: int) -> int:
        shifts = (0, 8, 16)
        return max(abs((pixels[at] >> n & 255) - (pixels[other] >> n & 255)) for n in shifts)

    middle = [y * width + x for y in range(112, 128) for x in range(152, 168)]
    assert max(jump(at, at + step) for at in middle for step in (1, width)) <= 30


TWO = 2  # cores


@needs_tools
def test_two_cores_add_to_the_same_words(tmp_path):
    """ARCH-044: every addition counts, whichever core does it. The old values are those of
    some order, and a load after a barrier sees the sum of its own warp in a word of its own."""
    source = f"""
        MOVI s0, {FREE}
        MOVI v0, 1
        ATOM_ADD.b32.glob v1, [s0 + sr_zero + 0], v0
        ATOM_ADD.b32.glob s1, [s0 + sr_zero + 4], c_one
        SHL.u32 v2, v1, c_two
        ST.b32.glob [s0 + v2 + 64], v1
        SHL.u32 s2, sr_bid_x, c_two
        ADD.u32 s2, s2, s0
        LD.b32.glob v3, [s2 + sr_zero + 8192]
        ATOM_ADD.b32.glob v4, [s2 + sr_zero + 8192], v0
        BAR
        LD.b32.glob v5, [s2 + sr_zero + 8192]
        ST.b32.glob [s2 + sr_zero + 12288], v5
        EXIT"""
    groups, threads = 60, 8
    kernel = KernelDescriptor((threads, 1), 8, grid_dim=(groups, 1))
    steps = [("write", *write) for write in load_kernel(parse(source).words(), kernel)]
    steps += [("fill", FREE, bytes(16384)), ("launch",), ("counts",), ("save", FREE, 16384)]
    result = shader_sim.run(steps, tmp_path, cores=TWO)
    assert not result.error and not result.faults, result.error
    words = struct.unpack("<4096I", result.saved[0])
    count = groups * threads
    assert words[:2] == (count, groups)
    assert words[16 : 16 + count] == tuple(range(count))  # each old value once
    assert words[2048 : 2048 + groups] == words[3072 : 3072 + groups] == (threads,) * groups
    each = [core.events["instructions"] for core in result.cores[0]]
    assert len(each) == TWO and min(each) > sum(each) // 3  # both had work


@needs_tools
def test_two_cores_add_in_memory_and_in_lds(tmp_path):
    """Additions in GLOB right behind some in LDS. The cache gets their sums, too (DEC-092)."""
    source = f"""
        MOVI s0, {FREE}
        MOVI s1, 5
        SHL.u32 s2, sr_bid_x, s1
        ADD.u32 s2, s2, s0
        SHL.u32 v0, sr_lane_id, c_two
        ADD.u32 v1, sr_lane_id, c_one
        ST.b32.lds [v0 + sr_zero + 0], sr_zero
        BAR
        LD.b32.glob v2, [s2 + v0 + 0]
        ADD.u32 v2, v2, v1"""
    turns = 6
    source += (
        """
        ATOM_ADD.u32.glob v3, [s2 + v0 + 0], v1
        ATOM_ADD.u32.lds v4, [sr_zero + sr_zero + 0], v1"""
        * turns
    )
    # Once per warp, so that memory has answered before the sums in LDS are written
    for n in range(8):
        source += f"""
        ATOM_ADD.u32.lds s{3 + n}, [sr_zero + sr_zero + 4], c_one
        ATOM_ADD.u32.glob s{11 + n}, [s2 + sr_zero + {4 * n}], c_two"""
    source += """
        LD.b32.glob v5, [s2 + v0 + 0]
        ST.b32.glob [s2 + v0 + 4096], v5
        ST.b32.glob [s2 + v0 + 8192], v3
        ST.b32.glob [s2 + v0 + 12288], v4
        EXIT"""
    groups = 40
    kernel = KernelDescriptor((8, 1), 8, grid_dim=(groups, 1), lds_bytes=32)
    steps = [("write", *write) for write in load_kernel(parse(source).words(), kernel)]
    steps += [("fill", FREE, bytes(16384)), ("launch",), ("save", FREE, 16384)]
    result = shader_sim.run(steps, tmp_path, cores=TWO)
    assert not result.error and not result.faults, result.error
    words = struct.unpack("<4096I", result.saved[0])
    sums = tuple(turns * n + 2 for n in range(1, 9)) * groups
    assert words[: 8 * groups] == sums
    assert words[1024 : 1024 + 8 * groups] == sums  # from the cache
    olds = tuple((turns - 1) * n for n in range(1, 9)) * groups
    assert words[2048 : 2048 + 8 * groups] == olds
    # All lanes add to one word, in ascending order.
    olds = tuple(36 * (turns - 1) + n * (n - 1) // 2 for n in range(1, 9)) * groups
    assert words[3072 : 3072 + 8 * groups] == olds


@needs_tools
def test_two_cores_recover_from_a_fault(tmp_path):
    """ARCH-052: only one core has a fault, and the reset ends the work of both."""
    source = f"MOVI s0, {FREE}\nMOVI v0, 1\nCMP.u32.eq p1, sr_bid_x, c_one\n"
    source += "ATOM_ADD.b32.glob v1, [s0 + sr_zero + 0], v0\n" * 4
    source += "@p1 ST.b32.glob [s0 + v0 + 6], v0\n"
    source += "ATOM_ADD.b32.glob v1, [s0 + sr_zero + 0], v0\n" * 4
    kernel = KernelDescriptor((8, 1), 4, grid_dim=(20, 1))
    steps = [("write", *write) for write in load_kernel(parse(source + "EXIT").words(), kernel)]
    steps += [("launch",), ("read", Register.FAULT_PC.address, 3)]
    steps += [("load", SHADERS["gradient"], 9), ("image",)]
    result = shader_sim.run(steps, tmp_path, cores=TWO)
    assert not result.error, result.error
    (status,) = result.faults
    assert status >> 8 & 7 == 2 and result.answers == [[7, 1, 0]]
    assert result.images[0] == simulate(SHADERS["gradient"], 320, 240, 9)[0]


def run_small_bench(name: str, folder: Path, *modules: str) -> str:
    """Build a bench of tb/ that needs no cocotb, with these files of rtl/. Returns its output."""
    files = [cosim.ROOT / "rtl" / f"{module}.sv" for module in modules]
    files.append(cosim.ROOT / "tb" / f"{name}.sv")
    options = ("--binary", "-Wno-fatal", "-Wno-lint", "-Wno-style", "--top-module", name)
    built = toolchain.run("verilator", *options, "--Mdir", folder / "o", *files, cwd=folder)
    assert built.returncode == 0, built.stderr
    return subprocess.run([folder / "o" / f"V{name}"], capture_output=True, text=True).stdout


@needs_tools
def test_memory_port_keeps_every_answer(tmp_path):
    """DEC-078: four users at once, and a memory that answers without a pause. Two of them are
    cores that add to the same words: no addition gets lost, and none sees a sum twice."""
    printed = run_small_bench("memory_port_tb", tmp_path, "pvrfpga/pipe_reg", "shader/memory_port")
    sent, received, errors = map(int, re.findall(r"(\d+) (?:req|ans|err)", printed))
    assert (received, errors) == (sent, 0) and sent >= 20000


@needs_tools
def test_the_logo_is_there_until_the_first_image(tmp_path):
    parts = ("sync_ff", "cdc_event", "ram_dual_clock", "video_timing")
    modules = [*(f"pvrfpga/{part}" for part in parts), "shader/logo", "shader/scanout"]
    waiting, shown = run_small_bench("logo_tb", tmp_path, *modules).split("image\n")[1:]
    lines = [line.split() for line in waiting.splitlines()]
    assert len(lines) == 480 and {len(line) for line in lines} == {640}
    assert {color for line in lines for color in (line[0], line[-1])} == {"000000"}
    dots = ["".join(" #"[c != "000000"] for c in line[156:484:8]) for line in lines[212:268:8]]
    assert dots == [
        "####   ###   ###  ##### ####   ###   ### ",
        "#   # #   # #   # #     #   # #   # #   #",
        "#   # #     #     #     #   # #     #   #",
        "####  #     #     ####  ####  # ### #####",
        "#     #     #     #     #     #   # #   #",
        "#     #   # #   # #     #     #   # #   #",
        "#      ###   ###  #     #      #### #   #",
    ]
    # Every dot is 8 x 8 pixels, and nothing else is lit.
    lit = sum(color != "000000" for line in lines for color in line)
    assert lit == 64 * "".join(dots).count("#")
    # The memory of the bench holds only this color.
    assert set(shown.split()[: 640 * 480]) == {"332211"}


@needs_tools
def test_a_late_line_does_not_move_the_lines_below(tmp_path):
    """A line that memory delays costs itself and the one that could not be requested meanwhile."""
    parts = ("sync_ff", "cdc_event", "ram_dual_clock", "video_timing")
    modules = [*(f"pvrfpga/{part}" for part in parts), "shader/logo", "shader/scanout"]
    printed = run_small_bench("scanout_tb", tmp_path, *modules)
    wrong = re.findall(r"^image \d wrong:(.*)$", printed, re.MULTILINE)
    # The memory stops at line 50 of image 1, and at the last line of image 2 until image 3 begins.
    assert [[int(n) for n in lines.split()] for lines in wrong] == [[50, 51], [239], [0]]
    assert "2 late" in printed


@needs_tools
def test_a_busy_sdram_shows_every_line_and_keeps_no_core_waiting_long(tmp_path):
    """DEC-131: the display reads its line in pieces."""
    parts = ("cdc_event", "fifo_async", "mem_arbiter", "mem_same_row", "pipe_reg", "promise")
    parts += ("ram_dual_clock", "sdram_ctrl", "sync_ff", "video_timing")
    modules = [
        *(f"pvrfpga/{part}" for part in parts),
        "shader/sdram_port",
        "shader/logo",
        "shader/scanout",
    ]
    printed = run_small_bench("sdram_port_tb", tmp_path, *modules, "../tb/sdram_model")
    found = re.findall(r"scale \d: (\d+) wrong, (\d+) late, (\d+) longest, (\d+) errors", printed)
    assert len(found) == 2, printed
    for wrong, late, longest, errors in (map(int, numbers) for numbers in found):
        assert (wrong, late, errors) == (0, 0, 0)
        assert 64 <= longest < 128  # a piece and a refresh, and not a line of 640


@needs_tools
def test_bytes_and_reads_in_one_row_keep_apart(tmp_path):
    """With a CAS latency of 3, the mask of a write once hid a part of the read in front of it."""
    parts = ("fifo_async", "mem_arbiter", "mem_same_row", "pipe_reg", "promise", "ram_dual_clock")
    modules = [*(f"pvrfpga/{part}" for part in (*parts, "sdram_ctrl")), "shader/sdram_port"]
    printed = run_small_bench("sdram_random_tb", tmp_path, *modules, "../tb/sdram_model")
    assert printed.count("10000 reads, 0 wrong, 0 errors") == 2, printed


class FakeBoard(Board):
    """The registers of a board that finishes an image at some of the reads of FRAME."""

    def __init__(self, cycles: list[int], fault: bool = False):
        self.images, self.fault = iter(cycles), fault
        self.registers = {Register.FRAME: 0, Register.CYCLES: 0, Register.CLOCK_HZ: 75_000_000}
        self.reads = 0

    def get(self, register: Register) -> int:
        if register == Register.STATUS:
            return Status.READY | (Status.FAULT if self.fault else 0)
        if register == Register.FRAME:
            self.reads += 1
            if self.reads % 3 == 0 and (cycles := next(self.images, None)) is not None:
                self.registers[Register.FRAME] += 1
                self.registers[Register.CYCLES] = cycles
        return self.registers.get(register, 0)

    def set(self, register: Register, value: int) -> None:
        self.registers[register] = value


@pytest.mark.parametrize("before", [0, 123])
@pytest.mark.parametrize("seconds", [0.0, 0.03])
def test_watch_waits_for_an_image_of_this_shader(before, seconds):
    """CYCLES keeps the value of the shader before, or 0 after power-up, until an image is done."""
    board = FakeBoard([5000])
    board.registers[Register.CYCLES] = before
    seen = board.watch(seconds)
    assert (seen.fewest_cycles, seen.most_cycles) == (5000, 5000)


def test_watch_without_an_image():
    with pytest.raises(BoardError, match="no image"):
        FakeBoard([]).watch(0.0, timeout=0.05)
    with pytest.raises(BoardError, match="fault"):
        FakeBoard([], fault=True).watch(0.0)


@needs_tools
def test_the_host_works_while_images_are_drawn(tmp_path):
    """Host, command processor, core and display use the memory at the same time."""
    rng = random.Random(3)
    blocks = [[rng.getrandbits(32) for _ in range(48)] for _ in range(12)]
    control = Register.CONTROL.address
    steps = [("load", SHADERS["gradient"]), ("write", control, [Control.RUN])]
    for n, block in enumerate(blocks):
        steps += [("write", FREE + 192 * n, block), ("read", FREE + 192 * n, 48)]
    steps += [("read", FREE, 48 * 12), ("write", control, [0]), ("display",)]
    steps += [("read", Register.FRAME.address, 1)]
    result = shader_sim.run(steps, tmp_path)
    assert not result.error, result.error
    *parts, whole, (frame,) = result.answers
    assert parts == blocks and whole == sum(blocks, [])
    assert frame >= 3
    last, _ = simulate(SHADERS["gradient"], 320, 240, frame - 1)
    assert result.display == shown(last, 2)
    assert result.late == 0


@needs_tools
def test_mixed_accesses(tmp_path):
    """Loads, stores and atomics of 8 warps in turn, through the real path to the SDRAM. 5 KB of
    data do not fit in the cache."""
    base, count = 0x1000, 1280
    source = f"""
        MOVI s0, {base}
        MOVI s2, 9
        MOVI s3, 512
        SHL.u32 v0, sr_tid_x, c_two
    .again:
        LD.b32.glob v1, [s0 + v0 + 0]
        MUL.u32 v1, v1, v1
        ADD.u32 v1, v1, sr_tid_x
        ST.b32.glob [s0 + v0 + 0], v1
        AND.u32 v2, v1, c_sixteen
        ATOM_ADD.u32.glob v3, [s0 + v2 + {4 * count}], c_one
        LD.b32.glob v4, [s0 + v0 + 0]
        ADD.u32 v4, v4, c_three
        ST.b32.glob [s0 + v0 + 0], v4
        ADD.u32 v0, v0, s3
        SUB.u32 s2, s2, c_one
        BRA.nz s2, .again
        EXIT"""
    words = parse(source).words()
    rng = random.Random(6)
    before = [rng.getrandbits(32) for _ in range(count)] + [0] * 8
    kernel = KernelDescriptor((64, 1), 5)
    memory = Memory(size=0x4000)
    assert memory.alloc(4 * len(before)) == base
    memory.write(base, struct.pack(f"<{len(before)}I", *before))
    run(words, kernel, memory, target="ecp5_85f")
    steps = [("write", base, before)]
    steps += [("write", *write) for write in load_kernel(words, kernel)]
    steps += [("launch",), ("read", base, len(before))]
    result = shader_sim.run(steps, tmp_path)
    assert not result.error, result.error
    after = memory.read(base, 4 * len(before))
    assert struct.pack(f"<{len(before)}I", *result.answers[0]) == after
    assert sum(result.answers[0][count:]) == 9 * 64


def test_a_launch_above_the_limits_is_refused():
    """TGT-002: the hardware would wait for ever (DEC-079)."""
    words = parse("EXIT").words()
    with pytest.raises(ValueError, match="VGPR_POOL_PER_LANE = 512"):
        load_kernel(words, KernelDescriptor((8, 8), 65))
    with pytest.raises(ValueError, match="LDS_BYTES"):
        load_kernel(words, KernelDescriptor((8, 1), 1, lds_bytes=1 << 15))


def test_layout():
    layout = Layout(320, 240)
    ends = [layout.const + CONST_BYTES, *(base + 4 * 320 * 240 for base in layout.buffers)]
    assert all(end <= start for end, start in zip(ends, layout.buffers, strict=False))
    assert ends[-1] <= FREE
    with pytest.raises(ValueError, match="multiples of 8"):
        Layout(321, 240)


# What limits an access was measured without this analysis, in docs/targets/ecp5/memory.md.
@needs_tools
@pytest.mark.parametrize(
    "name, blocks",
    [
        ("`LD.glob` scalar, hit", {"stages", "lanes"}),
        ("`LD.glob` 8 lanes, hit", {"lanes"}),
        ("`LD.glob` 8 lanes, miss, same line", {"copy", "lanes"}),
        ("`LD.glob` 8 lanes, miss, 8 lines", {"line"}),
        ("`ST.glob` 8 lanes, same line", {"store"}),
        ("`ATOM_ADD.glob` 8 lanes, hit", {"atomic"}),
    ],
)
def test_bottlenecks_of_known_cases(name, blocks):
    [case] = [c for c in study_memory.CASES if c.name == name]
    words, kernel, size, *_ = study_memory.launch(case, study_memory.WARPS, 512, 0x1000)
    memory = Memory(size=0x2000 + size)
    memory.write(memory.alloc(size), bytes(size))
    shader_sim.build(*unit_run.UNIT)
    launch = bottlenecks.run_program("case", words, kernel, memory)
    waits = launch.share(*bottlenecks.WAITS)
    assert launch.share("slots") > 0.8 * waits > 0.3
    assert sum(launch.share(block) for block in blocks) > 0.7 * waits


@needs_tools
def test_bottlenecks_page():
    """The page is current for these launches. The result of `bfs` depends on the order of warps."""
    names = ["bfs", "scan_shuffle", "gradient.hand"]
    dark, shown = bottlenecks.run_all(names, (bottlenecks.DARK, bottlenecks.LIT))
    page = bottlenecks.PAGE.read_text(encoding="utf-8").splitlines()
    assert len(dark) == 7
    for launch, other in zip(dark, shown, strict=True):
        for row in bottlenecks.rows(launch, other):
            assert row in page, "run `just bottlenecks`"


@needs_tools
def test_copy_with_other_limits():
    """tb/limits.patch fits the RTL and changes nothing by itself, and the page about it is current.

    Each run also compares the memory with that of the simulator.
    """
    names = ["bfs", "scan_shuffle", "gradient.hand"]
    [unit, copy] = bottlenecks.run_all([*names, "sobel"], (bottlenecks.DARK, Setup(relaxed=())))
    assert [launch.cycles for launch in copy] == [launch.cycles for launch in unit]
    setups = bottlenecks.LIT, Setup(display=True, relaxed=())
    [[unit], [copy]] = bottlenecks.run_all(["gradient.hand"], setups)
    assert copy.cycles == unit.cycles
    page = study_limits.PAGE.read_text(encoding="utf-8").splitlines()
    for found in study_limits.study(names):
        base, *changed = map(study_limits.cycles_of, found)
        for name in names:
            row = study_limits.row(name, base, changed)
            assert row in page, "run `uv run python -m tools.study_limits`"


@needs_tools
def test_memory_page_with_the_sdram():
    """The page about memory is current: all cases without the display, and one session with it."""
    size, cases = study_memory.PER_SESSION, study_memory.CASES
    sessions = [cases[n : n + size] for n in range(0, len(cases), size)]
    shader_sim.build(*study_memory.UNIT)
    with ProcessPoolExecutor(4) as pool:
        lit = pool.submit(study_memory.in_unit, sessions[1], True)
        tasks = [pool.submit(study_memory.in_unit, session, False) for session in sessions]
        dark = [pair for task in tasks for pair in task.result()]
        shown = lit.result()
    page = study_memory.PAGE.read_text(encoding="utf-8")
    old = "run `uv run python -m tools.study_memory`"

    def without_display(row: str) -> list[str]:
        return [cell for n, cell in enumerate(row.split("|")) if n not in (3, 4, 6)]

    rows = [without_display(line) for line in page.splitlines()]
    for case, pair in zip(cases, dark, strict=True):
        assert without_display(study_memory.unit_row(case, pair, pair)) in rows, old
        assert study_memory.shares_row(case, pair) in page, old
    for case, a, b in zip(sessions[1], dark[size:], shown, strict=False):
        assert study_memory.unit_row(case, a, b) in page, old
    for launch in (launch for pair in (*dark, *shown) for launch in pair):
        sdram, limits = launch.sdram, launch.limits
        parts = sum(sdram[name] for name in ("moving", "refresh", "row", "turn", "idle"))
        assert parts == sdram["all"]
        # Each word is two halves for the SDRAM. A store of bytes needs only one of them.
        words = limits["read_requests"] + limits["write_requests"]
        assert words <= sdram["core"] <= 2 * words + 2
        assert abs(sdram["core"] + sdram["display"] - sdram["moving"]) <= 16
