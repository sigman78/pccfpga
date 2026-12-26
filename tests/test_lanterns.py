"""The scene lanterns, against an image in float64 where every pixel looks at everything."""

import numpy as np
import pytest

from programs.catalogue import file_of, find_shader
from shader.unit import SECOND, simulate

LAMPS, FLOOR, CEILING, FAR, REACH = 64, -0.55, 1.25, 15.0, 1.3
SPREAD = 1.1 / 240


def turns(a: np.ndarray | float) -> np.ndarray:
    return np.sin(2 * np.pi * np.asarray(a))


def even(n: np.ndarray, step: float) -> np.ndarray:
    return n * round(step * 2**24) % 2**24 / 2**24


class Hall:
    """Where everything is at a time, seen from the eye"""

    def __init__(self, at: float):
        turn = turns(at * 0.031) * 0.06
        self.c, self.s, self.along = turns(turn + 0.25), turns(turn), at * 0.6
        self.x = turns(at * 0.023) * 0.25
        n = np.arange(32)
        part = self.along / 2.4 % 1
        self.pillars = self.seen_from((n // 8) * 2.4 - 3.6, 0 * n, (n % 8 - part) * 2.4)

        n = np.arange(16)
        jump = turns((at * 0.21 + even(n, 0.618034) * 3) % 1 / 2) * 0.6
        side = (n & 3) * 1.3 - 1.95 + even(n, 0.754878) * 0.2 - 0.1
        balls = self.seen_from(side, FLOOR + 0.2 + jump, self.ahead(n))
        self.balls = balls[:, balls[2] > 0.5]

        n = np.arange(LAMPS)
        a, b = even(n, 0.618034), even(n, 0.754878)
        side = np.floor(even(n, 0.333334) * 3) * 2.7 - 2.7 + turns(at * 0.07 + a) * 0.85
        ahead = self.ahead(n / 4 + turns(at * 0.05 + b * 5) * 1.2)
        self.lamps = self.seen_from(side, turns(at * 0.11 + b) * 0.5 + 0.2, ahead)
        hue = [abs(b * 6 - 3) - 1, 2 - abs(b * 6 - 2), 2 - abs(b * 6 - 4)]
        power = np.minimum(np.minimum(FAR - 0.5 - ahead, ahead + 1.2), 1)
        self.colors = (np.clip(hue, 0, 1) * 0.9 + 0.1) * power

    def ahead(self, z: np.ndarray) -> np.ndarray:
        return (z - self.along) / 16 % 1 * 16 - 1.2

    def seen_from(self, x: np.ndarray, y: np.ndarray, ahead: np.ndarray) -> np.ndarray:
        x = x - self.x
        return np.array([x * self.c - ahead * self.s, y, x * self.s + ahead * self.c])


def draw(at: float) -> np.ndarray:
    hall = Hall(at)
    row, column = np.mgrid[:240, :320]
    ray = np.array([(column - 159.5) * SPREAD, (89.5 - row) * SPREAD, np.ones((240, 320))])
    plane = 1 / np.maximum(np.maximum(ray[1] / CEILING, ray[1] / FLOOR), 0.01)
    depth = plane = np.minimum(plane, FAR)
    normal = np.array([0 * plane, -np.sign(ray[1]), 0 * plane])
    thing = np.zeros((240, 320), bool)
    # A pillar is a ball that is endless along y.
    for middles, radius, tall in ((hall.pillars, 0.26, 0.0), (hall.balls, 0.2, 1.0)):
        for middle in middles.T:
            m, d = middle * [1, tall, 1], ray * np.array([1, tall, 1])[:, None, None]
            a, b = (d * d).sum(0), np.tensordot(m, d, 1)
            inside = b * b - a * (m @ m - radius**2)
            t = (b - np.sqrt(np.maximum(inside, 0))) / a
            hit = (inside > 0) & (t < depth) & (middle[2] > -0.2) & (t > 0)
            depth, thing = np.where(hit, t, depth), thing | hit
            normal = np.where(hit, (d * t - m[:, None, None]) / radius, normal)

    place = ray * depth
    # In the plane, fog hides the difference between the end of the hall and a floor there.
    light = np.zeros((3, 240, 320))
    for lamp, color in zip(hall.lamps.T, hall.colors.T, strict=True):
        to = lamp[:, None, None] - place
        square = (to * to).sum(0)
        near = np.maximum(1 - square / REACH**2, 0) ** 2 / np.sqrt(square)
        facing = (to * normal).sum(0)
        on_thing = np.maximum(facing * 2.4 * 0.26, facing * -0.4 * 0.26)
        balls = np.abs(normal[1]) > 0  # They are smaller, and their normals are, too.
        on_thing = np.where(balls, on_thing * 0.2 / 0.26, on_thing)
        up = np.abs(to[1])
        light += near * np.where(thing, on_thing, up) * color[:, None, None]

    u = (place[0] * hall.c + depth * hall.s + hall.x) * 1.25 % 1 - 0.5
    v = (place[0] * -hall.s + depth * hall.c + hall.along) * 1.25 % 1 - 0.5
    stone = np.clip(u * v * 800 / depth**2, -1, 1) * np.maximum(0.45 - depth * 0.04, 0) + 0.55
    light = np.where(thing, light, light * stone) * (1 - depth / FAR)
    light += np.array([0.004, 0.004, 0.008])[:, None, None]
    shine = np.where(thing | (ray[1] > 0), 0, 0.75 - stone * 0.5)

    for (x, y, z), color in zip(hall.lamps.T, hall.colors.T, strict=True):
        if z <= 0.2:
            continue
        for high, tall, part in ((y, 1.0, z < depth), (2 * FLOOR - y, 0.3, shine)):
            off = ((ray[0] - x / z) ** 2 + ((ray[1] - high / z) * tall) ** 2) * (z / 0.2) ** 2
            glow = np.maximum(1 - off, 0) ** 2
            light += (glow**8 * 3 + glow / 4) * part * (color * (1 - z / FAR))[:, None, None]
    return np.moveaxis(np.clip(light / (light * 0.981 + 0.125), 0, 1), 0, -1)


def colors_of(pixels: list[int]) -> np.ndarray:
    return np.array(pixels, "<u4").view(np.uint8).reshape(240, 320, 4)[..., :3] / 255


@pytest.mark.parametrize("at", [2.0, 38.0])
def test_the_image(at):
    pixels, _ = simulate(find_shader("lanterns"), 320, 240, 7, round(at * SECOND))
    wrong = abs(colors_of(pixels) - draw(at)).max(-1)
    assert np.median(wrong) < 0.006
    # Lamps light 2 x 2 pixels at once, so edges and the stone near the horizon differ more.
    assert np.quantile(wrong, 0.95) < 0.06
    assert np.sqrt((wrong**2).mean()) < 0.05


def test_the_lists_lose_nothing(tmp_path):
    """In some tiles, all lamps go into all lists. The image must be the same on every bit."""
    text = file_of("lanterns").read_text(encoding="utf-8")
    start = "    i32 top = workgroup_y * BLOCK_Y;\n"
    # The simulator takes long for this. So most tiles are black, and the others have fewer rows.
    some = """    for (j in 0..<BLOCK_Y) {
        image[(top + j) * WIDTH + column * 2] = 0;
        image[(top + j) * WIDTH + column * 2 + 1] = 0;
    }
    if ((workgroup_x * 3 + workgroup_y * 7 & 15) != 5) return;
"""
    rows = "    for (j in 0..<BLOCK_Y) {\n        f16 y ="
    fewer = {start: start + some, rows: rows.replace("BLOCK_Y", "BLOCK_Y step 3")}
    everything = {
        "if (y * y + z * z < REACH * REACH * 1.05) {": "{",
        "if (between(lamp.at.x, lamp.at.z, REACH, tile.low.x, tile.high.x)) {": "{",
        "if ((seen & reached) != 0) ": "",
        "MOST_GLOWS = 22": "MOST_GLOWS = 128",
        " && outside(sx, tile.low.x, tile.high.x) < size\n": "",
        "        && outside(sy, tile.low.y, tile.high.y) * tall < size) {": ") {",
    }
    images = []
    for changes in ({}, everything):
        changed = text
        for old, new in {**fewer, **changes}.items():
            assert changed.count(old) == 1, old
            changed = changed.replace(old, new)
        (tmp_path / "lanterns.pcc").write_text(changed, encoding="utf-8")
        scene = find_shader(str(tmp_path / "lanterns.pcc"))
        images.append(simulate(scene, 320, 240, 7, 17 * SECOND)[0])
    assert np.count_nonzero(images[0]) > 1000
    assert images[0] == images[1]
