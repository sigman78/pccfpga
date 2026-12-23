"""The shader unit: its shaders, its host and the whole system with its SDRAM and display."""

import random
import re
import struct
import subprocess

import pytest

from shader.gallery import SHADERS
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
from tb import cosim, shader_sim
from tools import bitstream, toolchain

needs_tools = pytest.mark.skipif(not cosim.available(), reason="needs the tools and a compiler")
FREE = 0x300000  # memory that no shader uses


def test_the_registers_are_those_of_the_hardware():
    source = (cosim.ROOT / "rtl" / "shader" / "frame_sequencer.sv").read_text(encoding="utf-8")
    names = re.findall(r"^    R_(\w+?),?$", source, re.MULTILINE)
    assert names == [register.name for register in Register]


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
        reference, feedback, output = bitstream.pll(mhz)
        clock = bitstream.frequency((reference, feedback, output)) / 10**6
        assert abs(clock - mhz) < 0.5
        assert 400 <= clock * output <= 800 and 25 / reference >= 3.125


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
    ("name", "lanes", "scale"),
    [("ball", 4, 2), ("julia", 2, 2), ("gradient", 4, 1)],
)
def test_images_are_those_of_the_simulator(name, lanes, scale, tmp_path):
    """SIM-016: in memory, and as the display gets them."""
    at = 3 * SECOND
    steps = [("load", SHADERS[name], 100, at), ("image",), ("display",)]
    result = shader_sim.run(steps, tmp_path, lanes, scale)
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


@needs_tools
def test_memory_port_keeps_every_answer(tmp_path):
    """DEC-078: three users at once, and a memory that answers without a pause."""
    rtl, folder = cosim.ROOT / "rtl", tmp_path / "o"
    files = [rtl / "pvrfpga" / "pipe_reg.sv", rtl / "shader" / "memory_port.sv"]
    files.append(cosim.ROOT / "tb" / "memory_port_tb.sv")
    options = ("--binary", "-Wno-fatal", "-Wno-lint", "-Wno-style", "--top-module", files[-1].stem)
    built = toolchain.run("verilator", *options, "--Mdir", folder, *files, cwd=tmp_path)
    assert built.returncode == 0, built.stderr
    bench = subprocess.run([folder / f"V{files[-1].stem}"], capture_output=True, text=True)
    sent, received, errors = map(int, re.findall(r"(\d+) (?:req|ans|err)", bench.stdout))
    assert (received, errors) == (sent, 0) and sent >= 20000


@needs_tools
def test_the_host_works_while_images_are_drawn(tmp_path):
    """Host, sequencer, core and display use the memory at the same time."""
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
