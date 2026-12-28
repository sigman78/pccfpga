"""Scenes in the kernel language, which draw blocks of pixels (shader/scene.py)."""

import struct
from dataclasses import replace
from pathlib import Path

import pytest

from lang.kernel import interpret_kernel
from lang.source import CompileError
from programs.catalogue import find_shader
from shader.scene import Scene
from shader.unit import CONST_BYTES, SECOND, TARGET, Layout, launch_of, load_shader, simulate
from sim.core import run
from sim.memory import Memory
from tb import shader_sim
from tests.test_shader import needs_tools, shown

FILES = sorted((Path(__file__).parent.parent / "programs" / "scenes").glob("*.pcc"))
SMALL = """// Stripes
const WIDTH = 32;
const HEIGHT = 8;
const BLOCK_X = 2;
const BLOCK_Y = 4;
kernel void stripes(global u32 image[], u32 frame, q16 time, u32 buttons) {
    for (j in 0..<BLOCK_Y)
        for (i in 0..<BLOCK_X) {
            i32 y = row * BLOCK_Y + j;
            i32 x = column * BLOCK_X + i;
            image[y * WIDTH + x] = u32.bits(y * 1000 + x) + frame;
        }
}
"""


def scene(folder: Path, text: str) -> Scene:
    path = folder / "small.pcc"
    path.write_text(text, encoding="utf-8")
    found = find_shader(str(path))
    assert isinstance(found, Scene)
    return found


def test_a_scene_draws_every_pixel(tmp_path):
    small = scene(tmp_path, SMALL)
    assert (small.about, small.grid, small.block) == ("Stripes", (2, 2), (8, 1))
    pixels, _ = simulate(small, 32, 8, frame=5)
    assert pixels == [y * 1000 + x + 5 for y in range(8) for x in range(32)]


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("const BLOCK_X = 2;", "const BLOCK_X = 3;", "do not fill the image"),
        ("const WIDTH = 32;", "const WIDTH = 32.5;", "whole numbers"),
        ("u32 buttons", "u32 keys", "needs the parameters"),
        ("u32 buttons", "u32 buttons, global u32 memory[]", "need each other"),
        ("const WIDTH", "const MEMORY = 64;\nconst WIDTH", "need each other"),
    ],
)
def test_mistakes_in_a_scene_are_found(tmp_path, old, new, message):
    with pytest.raises(CompileError, match=message):
        scene(tmp_path, SMALL.replace(old, new))


def test_a_scene_has_one_size(tmp_path):
    with pytest.raises(CompileError, match="only draws 32 x 8 pixels"):
        simulate(scene(tmp_path, SMALL), 64, 8)


def test_a_scene_with_memory_keeps_it(tmp_path):
    """Each image adds its number to the word of its thread, and shows the sum."""
    text = SMALL.replace("u32 buttons", "u32 buttons, global u32 memory[]")
    text = "const MEMORY = 128;" + text.replace("+ frame", "* 0 + memory[row * 16 + column]")
    text = text.replace("    for (j in", "    memory[row * 16 + column] += frame;\n    for (j in")
    small, own = scene(tmp_path, text), bytearray(128)
    for frame in (1, 2, 5):
        pixels, _ = simulate(small, 32, 8, frame, own=own)
    assert set(pixels) == {8} and own == struct.pack("<I", 8) * 32
    layout = Layout(32, 8)
    ((address, const),) = [w for w in load_shader(small, layout) if w[0] == layout.const]
    assert const[4] == layout.own >= layout.buffers[2] + 4 * 32 * 8


SEVERAL = """// Stripes in two halves
const WIDTH = 32;
const HEIGHT = 16;
const MEMORY = 64;
struct Half { u32 out; u32 marks; u32 first; };
struct Own { u32 marks[4]; Half halves[2]; };

kernel(8, 1) void begin(global u32 image[], u32 frame, q16 time, u32 buttons, global Own memory) {
    if (thread != 0) return;
    for (n in 0..<2) {
        memory.halves[n].out = address(image[n * 256]);
        memory.halves[n].marks = address(memory.marks);
        memory.halves[n].first = u32(n * 256) + frame;
        launch half[4, 1](memory.halves[n]);
    }
}

kernel(8, 8) void half(global u32 image[_, WIDTH], global u32 marks[4], u32 first) {
    image[row, column] = first + u32(row * WIDTH + column);
    if (thread == 0) marks[workgroup_x] = first;
}
"""


def test_a_scene_of_several_kernels(tmp_path):
    """The unit starts the first one, and that one launches the others."""
    small = scene(tmp_path, SEVERAL)
    assert (small.sizes, small.grid, small.block) == ((32, 16), (1, 1), (8, 1))
    own = bytearray(small.memory_bytes)
    pixels, counters = simulate(small, 32, 16, frame=7, own=own)
    assert pixels == [n + 7 for n in range(512)]
    assert struct.unpack_from("<4I", own) == (263,) * 4
    assert counters.stores > 512 // 8


def test_every_kernel_of_a_scene_has_a_size(tmp_path):
    with pytest.raises(CompileError, match="`half` needs a size"):
        scene(tmp_path, SEVERAL.replace("kernel(8, 8)", "kernel"))


@needs_tools
@pytest.mark.parametrize("cores", [1, 2])
def test_a_scene_of_several_kernels_in_hardware(cores, tmp_path):
    text = SEVERAL.replace("WIDTH = 32", "WIDTH = 320").replace("HEIGHT = 16", "HEIGHT = 240")
    text = text.replace("n * 256", "n * 38400").replace("half[4, 1]", "half[40, 15]")
    text = text.replace("(thread == 0)", "(workgroup_x < 4 && workgroup_y + thread == 0)")
    small, layout = scene(tmp_path, text), Layout(320, 240)
    steps = [("write", *write) for write in load_shader(small, layout, 7)]
    steps += [("image",), ("image",), ("display",)]
    result = shader_sim.run(steps, tmp_path, cores=cores)
    assert not result.error and not result.faults, result.error
    for number, image in enumerate(result.images, 7):
        assert image == simulate(small, 320, 240, number)[0]
    assert result.display == shown(result.images[-1], 2)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_scenes_fit_the_board(path):
    found = Scene.load(path)
    width, height, *_ = found.sizes
    load_shader(found, Layout(width, height))  # checks the limits


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_scenes_equal_their_source(path):
    """The first 16 columns, from the top to the bottom of the image. 64 if they are more narrow
    than a workgroup, because the edge of the image may be black. Of several kernels, only the first
    one: what it launches is left out."""
    found = Scene.load(path)
    width, height, *_ = found.sizes
    layout, images = Layout(width, height), []
    launch = launch_of(found, layout, found.program(width, height).vgpr_count)
    launch = replace(launch, grid_dim=(8 if found.sizes[2:3] == (1,) else 1, found.grid[1]))
    words = [layout.buffers[0], 238, 4 * SECOND, 0, layout.own][: len(found.kernel.arguments)]
    size = found.memory_bytes
    for compiled in (True, False):
        memory = Memory(size=layout.bytes + size)
        layout.allocate(memory)
        if size:
            memory.alloc(size, align=4096)
            memory.write(layout.own, b"\x38" * size)  # 0.53 as an f16
        const = struct.pack(f"<{len(words)}I", *words)
        memory.write(layout.const, const.ljust(CONST_BYTES, b"\0"))
        memory.write(layout.buffers[0], bytes(4 * width * height))
        if compiled:
            code = found.program(width, height).words()
            run(code, launch, memory, target=TARGET, launch=lambda entry: None)
        else:
            interpret_kernel(
                found.kernel, words, memory, launch.block_dim, launch.grid_dim, fast=False
            )
        images.append(memory.read(layout.buffers[0], 4 * width * height))
        images[-1] += memory.read(layout.own, size) if size else b""
    assert images[0] == images[1]
