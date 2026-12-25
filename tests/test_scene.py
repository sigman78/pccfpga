"""Scenes in the kernel language, which draw blocks of pixels (shader/scene.py)."""

import struct
from dataclasses import replace
from pathlib import Path

import pytest

from lang.kernel import interpret_kernel
from lang.source import CompileError
from shader.__main__ import find
from shader.scene import Scene
from shader.unit import CONST_BYTES, SECOND, TARGET, Layout, launch_of, load_shader, simulate
from sim.core import run
from sim.memory import Memory

FILES = sorted((Path(__file__).parent.parent / "shader" / "scenes").glob("*.pcc"))
SMALL = """// Stripes
const WIDTH = 32;
const HEIGHT = 8;
const BLOCK_X = 2;
const BLOCK_Y = 4;
kernel void stripes(global u32 *image, u32 frame, q16 time, u32 buttons) {
    for (i32 j = 0; j < BLOCK_Y; j++)
        for (i32 i = 0; i < BLOCK_X; i++) {
            i32 y = row * BLOCK_Y + j;
            i32 x = column * BLOCK_X + i;
            image[y * WIDTH + x] = u32.bits(y * 1000 + x) + frame;
        }
}
"""


def scene(folder: Path, text: str) -> Scene:
    path = folder / "small.pcc"
    path.write_text(text, encoding="utf-8")
    found = find(str(path))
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
    ],
)
def test_mistakes_in_a_scene_are_found(tmp_path, old, new, message):
    with pytest.raises(CompileError, match=message):
        scene(tmp_path, SMALL.replace(old, new))


def test_a_scene_has_one_size(tmp_path):
    with pytest.raises(CompileError, match="only draws 32 x 8 pixels"):
        simulate(scene(tmp_path, SMALL), 64, 8)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_scenes_fit_the_board(path):
    found = Scene.load(path)
    width, height, *_ = found.sizes
    load_shader(found, Layout(width, height))  # checks the limits


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_scenes_equal_their_source(path):
    """The first 16 columns, from the top to the bottom of the image."""
    found = Scene.load(path)
    width, height, *_ = found.sizes
    layout, images = Layout(width, height), []
    launch = launch_of(found, layout, found.program(width, height).vgpr_count)
    launch = replace(launch, grid_dim=(1, found.grid[1]))
    words = [layout.buffers[0], 238, 4 * SECOND, 0]
    for compiled in (True, False):
        memory = Memory(size=layout.bytes)
        layout.allocate(memory)
        memory.write(layout.const, struct.pack("<4I", *words) + bytes(CONST_BYTES - 16))
        memory.write(layout.buffers[0], bytes(4 * width * height))
        if compiled:
            run(found.program(width, height).words(), launch, memory, target=TARGET)
        else:
            interpret_kernel(
                found.kernel, words, memory, launch.block_dim, launch.grid_dim, fast=False
            )
        images.append(memory.read(layout.buffers[0], 4 * width * height))
    assert images[0] == images[1]
