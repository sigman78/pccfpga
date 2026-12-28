"""The scene `dive`, whose kernels launch each other, against a plain Mandelbrot set."""

from functools import cache
from pathlib import Path

import numpy as np
import pytest

from shader.scene import Scene
from shader.unit import SECOND, simulate

PATH = Path(__file__).parent.parent / "programs" / "scenes" / "dive.pcc"
WIDTH, HEIGHT = 320, 240
SCENE = Scene.load(PATH)
# Of the first dive: where it goes, the way from there to the middle at the start, depth and turn
AIM, WAY = -0.21759415 + 1.11448692j, -0.38240585 - 1.11448692j
DEPTH, TURN = 13.888025, 0.14750640


def plain(seconds: float, right: float = 0, down: float = 0) -> np.ndarray:
    """Every pixel on its own, without fog. The sample may lie elsewhere in the pixel."""
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    w = (2 * (x + right) - (WIDTH - 1) - 1j * (2 * (y + down) - (HEIGHT - 1))) / HEIGHT
    t = seconds / 32
    zoom = 2 ** (-t * DEPTH) * np.exp(2j * np.pi * t * TURN)
    c = (AIM + WAY * (1 - 0.75 * (4 * t * (1 - t)) ** 2) * zoom + 1.3 * zoom * w).ravel()
    z, live, level = c.copy(), np.arange(c.size), np.zeros(c.size)
    for rounds in range(512):
        size = abs(z) ** 2
        out = size > 8
        level[live[out]] = np.log2(rounds + 2 - np.log2(np.log2(size[out]) / 3))
        live, z, c = live[~out], z[~out], c[~out]
        z = z * z + c
    turns = 0.55 * level[:, None] + (0.55, 0.68, 0.8)
    colors = np.where(level[:, None] > 0, np.cos(2 * np.pi * turns) * 127.5 + 127.5, 0)
    return colors.reshape(HEIGHT, WIDTH, 3)


@cache
def drawn(seconds: float, count: int = 1, seed: int = 0) -> list[np.ndarray]:
    """Images in a row, 30 for each second."""
    own, images = bytearray(b"\x38" * SCENE.memory_bytes), []
    for n in range(count):
        time = round((seconds + n / 30) * SECOND)
        pixels, _ = simulate(SCENE, WIDTH, HEIGHT, n, time, own=own, seed=seed)
        images.append(np.array(pixels, "<u4").view(np.uint8).reshape(HEIGHT, WIDTH, 4)[..., :3])
    return images


@pytest.mark.parametrize("seconds", [8, 28])
def test_the_image_is_the_mandelbrot_set(seconds):
    """Cells that are not computed look the same. At the edge of the black, a single pixel is chaos:
    there, the last bit of a number decides about its color."""
    wrong = abs(drawn(seconds)[0] - plain(seconds)).max(-1) > 24
    assert wrong.mean() < 0.02
    black = (drawn(seconds)[0] == 0).all(-1)
    assert abs(black.mean() - (plain(seconds) == 0).all(-1).mean()) < 0.005


def test_images_in_a_row_get_better():
    """Each one computes half of the rough pixels, and takes the others from the one before."""
    images = drawn(8, 4)
    at = 8 + 3 / 30
    steps = (-0.375, -0.125, 0.125, 0.375)
    fine = sum(plain(at, right, down) for right in steps for down in steps) / 16
    one, several = (np.sqrt(((a - fine) ** 2).mean()) for a in (plain(at), images[3]))
    assert several < 0.8 * one


def test_the_order_of_the_lists_does_not_matter():
    for one, other in zip(drawn(8, 4), drawn(8, 2, seed=5), strict=False):
        assert (one == other).all()
