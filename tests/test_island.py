"""The scene island, against its map, its light, its eye and its image in float64."""

import numpy as np
import pytest

from programs.catalogue import file_of, find_shader
from shader.unit import SECOND, simulate

SIDE, ROUND = 128, 8
PART = SIDE // ROUND  # rows of the map in one image
TURN = 2 * np.pi
AXIS = (np.arange(SIDE) + 0.5) / SIDE * 2 - 1
Z, X = np.meshgrid(AXIS, AXIS, indexing="ij")
RUIN = (0.34, -0.30)


def noise(x: np.ndarray, z: np.ndarray, seed: int) -> np.ndarray:
    i, j = np.floor(x).astype(np.int64), np.floor(z).astype(np.int64)
    a, b = ((v * v * (3 - 2 * v)) for v in (x - i, z - j))

    def corner(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        v = i * 0x27D4EB2D + j * 0x165667B1 + seed * 0x9E3779B1 & 0xFFFFFFFF
        return ((v ^ v >> 15) * 0x2C1B3C6D & 0xFFFFFFFF) >> 16

    near = corner(i, j) * (1 - a) + corner(i + 1, j) * a
    far = corner(i, j + 1) * (1 - a) + corner(i + 1, j + 1) * a
    return (near * (1 - b) + far * b) / 65536


def height_map() -> np.ndarray:
    h, size, x, z = np.zeros((SIDE, SIDE)), 0.61, X * 1.9 + 37.3, Z * 1.9 + 34.1
    for seed in range(4):
        h += (1 - abs(noise(x, z, seed) * 2 - 1)) ** 2 * size
        size, x, z = size * 0.42, x * 2.05 + 3.1, z * 2.05 + 1.7
    out = np.maximum(np.sqrt(X * X * 1.1 + Z * Z * 1.44) - 0.12, 0)
    h = h * 1.05 - out * (out * 0.52 + 0.63) - 0.02
    h = np.where(h > 0, h * (h * 0.34 + 0.28), h * 0.5)
    u, v = abs(X - RUIN[0]), abs(Z - RUIN[1])
    m = np.maximum(u, v)

    def wall(inside: np.ndarray) -> np.ndarray:
        return np.clip(inside * 55 + 0.5, 0, 1)

    walls = wall(0.0225 - abs(m - 0.150)) * wall(np.minimum(u, v) - 0.035) * 0.05
    towers = wall(0.040 - np.maximum(abs(u - 0.150), abs(v - 0.150))) * 0.12
    inside = wall(0.185 - m)
    h = h * (1 - inside) + 0.085 * inside
    h += np.maximum(np.maximum(walls, towers), wall(0.055 - m) * 0.17)
    return np.maximum(h, -0.25)


def normals(heights: np.ndarray) -> np.ndarray:
    h = np.maximum(heights, 0)
    x = (np.roll(h, 1, 1) - np.roll(h, -1, 1)) * SIDE / 4
    z = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * SIDE / 4
    return np.array([x, np.ones_like(x), z]) / np.sqrt(x * x + z * z + 1)


def ramp(a: np.ndarray, start: float, end: float) -> np.ndarray:
    return np.clip((a - start) / (end - start), 0, 1)[..., None]


def paint_of(heights: np.ndarray) -> np.ndarray:
    sand, h, steep = np.array([0.50, 0.40, 0.23]), heights, normals(heights)[1]
    c = sand + ([0.09, 0.17, 0.035] - sand) * ramp(h, 0.012, 0.030)
    c += ([0.19, 0.16, 0.135] - c) * ramp(steep, 0.80, 0.62)
    c += ([0.85, 0.87, 0.92] - c) * ramp(h, 0.20, 0.27) * ramp(steep, 0.50, 0.72)
    c[np.maximum(abs(X - RUIN[0]), abs(Z - RUIN[1])) < 0.19] = [0.36, 0.30, 0.23]
    left = 1 / (1 + np.maximum(-h, 0)[..., None] * [13, 4.5, 3.5]) ** 2
    water = sand * 0.8 * left + np.array([0.01, 0.06, 0.085]) * (1 - left)
    return np.where(h[..., None] < 0, water, c)


def open_of(heights: np.ndarray) -> np.ndarray:
    """How much of the sky the ground sees, by the height around it"""
    h = np.maximum(heights, 0)
    around = sum(np.roll(h, by, axis) for by in (5, -5) for axis in (0, 1))
    return np.clip((h * 4 - around) * 1.2 + 0.85, 0.3, 1)


def sun_on(heights: np.ndarray, to_light: np.ndarray) -> np.ndarray:
    """How much of the sun each point sees"""
    h, r, lit = np.maximum(heights, 0), 1.5, np.ones((SIDE, SIDE))
    way_x, rise, way_z = to_light / np.hypot(to_light[0], to_light[2])
    while r < 45:
        by = -int(np.floor(way_z * r + 0.5)), -int(np.floor(way_x * r + 0.5))
        lit = np.minimum(lit, (h + rise * 2 / SIDE * r - np.roll(h, by, (0, 1))) * 400 / r + 0.7)
        r = r * 1.2 + 0.6
    return np.maximum(lit, 0)


def sky_at(at: float) -> tuple[np.ndarray, ...]:
    """The direction to the sun or the moon, its light, and the sky above and at the horizon"""
    day = (at * 0.022 + 0.06) * TURN
    up, way = np.sin(day), np.array([np.cos(day) * 0.86, 0, np.cos(day) * -0.35 + 0.38])
    bright, red = np.clip(up * 4 + 0.5, 0, 1), np.clip(1 - up * 2.2, 0, 1)
    if up < -0.12:
        way, light = -way + [0, 0.5, 0], np.array([0.45, 0.62, 1.1])
        light = light * min((-0.12 - up) * 8, 0.9)
    else:
        way, light = way + [0, up, 0], np.array([1, 0.93 - red * 0.42, 0.82 - red * 0.68])
        light = light * min(up * 5 + 0.6, 2.8)
    dim = bright * np.array([0.86, 0.80, 0.64]) + [0.14, 0.20, 0.36]
    low = np.array([0.67, 0.76, 0.87]) * dim + [red * bright * 0.3, 0, 0]
    return way / np.linalg.norm(way), light, np.array([0.45, 0.60, 0.84]) * dim, low


def film(light: np.ndarray) -> np.ndarray:
    """The curve of the scene for the display, from 0 to 1"""
    r = 1 / np.sqrt(np.maximum(light, 1e-9))
    return np.clip((r * -0.11865 + 7.7303) / (r * (r - 0.60326) + 7.7499), 0, 1)


def lit_map(heights: np.ndarray, paint: np.ndarray, at: float) -> np.ndarray:
    to_light, light, top, _ = sky_at(at)
    normal = normals(heights)
    sun = np.maximum(np.tensordot(to_light, normal, 1), 0) * sun_on(heights, to_light)
    sky = open_of(heights) * (normal[1] * 0.35 + 0.35)
    return film(paint * (sun[..., None] * light + sky[..., None] * (top**2 + 0.10)) * 0.9)


def packed(colors: np.ndarray) -> np.ndarray:
    levels = np.rint(colors * 255).astype("<u4")
    return levels[..., 0] | levels[..., 1] << 8 | levels[..., 2] << 16


def unpacked(words: np.ndarray) -> np.ndarray:
    return words.astype("<u4").view(np.uint8).reshape(*words.shape, 4)[..., :3] / 255


# The struct Map of the scene
MAP = np.dtype(
    [
        ("heights", "<f2", (SIDE, SIDE)),
        ("paint", "<u4", (SIDE, SIDE)),
        ("lit", "<u4", (2, SIDE, SIDE)),
    ]
)


@pytest.fixture
def run(tmp_path):
    """Runs one image of the scene on a map, without drawing, which takes most of the time."""
    text, call = (
        file_of("island").read_text(encoding="utf-8"),
        "        draw(image, memory[0].heights, memory[0].lit, POINTS - write, sky, time);\n",
    )
    assert text.count(call) == 1
    text = text.replace(call, "        for (j in 0..<HEIGHT) image[j * WIDTH + column] = 0;\n")
    (tmp_path / "map.pcc").write_text(text, encoding="utf-8")
    scene = find_shader(str(tmp_path / "map.pcc"))

    def run(own: np.ndarray, frame: int) -> np.ndarray:
        kept = bytearray(own.tobytes())
        simulate(scene, 320, 240, frame, 7 * SECOND, own=kept)
        return np.frombuffer(bytes(kept), MAP)[0]

    return run


def empty_map() -> np.ndarray:
    """A map of NaN, which nobody may read"""
    return np.frombuffer(b"\xff" * MAP.itemsize, MAP).copy()


def part(number: int) -> slice:
    """The rows of the map that an image works on"""
    return slice(number % ROUND * PART, (number % ROUND + 1) * PART)


def test_the_heights(run):
    found = run(empty_map(), 4)["heights"]  # the part with the castle
    assert abs(found - height_map())[part(4)].max() < 0.004
    assert np.isnan(np.delete(found, np.r_[part(4)], 0)).all()


def test_the_paint(run):
    own = empty_map()
    own["heights"] = heights = height_map().astype("<f2")
    found = run(own, ROUND + 4)["paint"]
    wrong = abs(unpacked(found) - paint_of(heights.astype(float)))[part(4)]
    assert np.quantile(wrong, 0.999) < 0.015
    assert abs((found >> 24) / 255 - open_of(heights.astype(float)))[part(4)].max() < 0.02


@pytest.mark.parametrize("number", [3, 6])
def test_the_light(run, number):
    """It goes into one of the two copies, and leaves the other alone."""
    own = empty_map()
    own["heights"] = heights = height_map().astype("<f2")
    paint, sky = paint_of(heights.astype(float)), np.rint(open_of(heights.astype(float)) * 255)
    own["paint"] = packed(paint) | sky.astype("<u4") << 24
    found = run(own, 2 * ROUND + number)["lit"]
    wrong = abs(unpacked(found[0]) - lit_map(heights.astype(float), paint, 7.0))[part(number)]
    assert np.median(wrong) < 0.004
    assert np.quantile(wrong, 0.98) < 0.03  # the edge of a shadow may be a point off
    assert (np.delete(found[0], np.r_[part(number)], 0) == 0xFFFFFFFF).all()
    assert (found[1] == 0xFFFFFFFF).all()


def sample(values: np.ndarray, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    i, j = x.astype(int), z.astype(int)
    a, b = x - i, z - j
    if values.ndim == 3:
        a, b = a[..., None], b[..., None]
    near = values[j, i] * (1 - a) + values[j, i + 1] * a
    return near * (1 - b) + (values[j + 1, i] * (1 - a) + values[j + 1, i + 1] * a) * b


def eye_at(at: float) -> tuple[float, ...]:
    """The cosine and sine of its direction, its place, its height and the row of the horizon"""

    def wave(turns: float) -> float:
        return np.sin(turns * TURN)

    turn = (at * 0.0167 + 0.63 + wave(at * 0.029) * 0.05) * TURN
    dive, side, aside = wave(at * 0.0371 + 0.05), wave(at * 0.0613 + 0.4), wave(at * 0.0613 + 0.65)
    away, height = 1.16 - dive * 0.24 + side * 0.05, dive * 0.18 + side * 0.055 + 0.42
    c, s = np.cos(turn), np.sin(turn)
    aside *= 0.13
    horizon = 101 - (height - 0.1) / away * 240 / 1.1
    return c - s * aside, s + c * aside, c * away, s * away, height, horizon


def test_the_eye_stays_above_the_land():
    """For ten minutes, also for what is just ahead of it"""
    heights = height_map()
    for at in np.arange(0, 600, 0.25):
        c, s, x, z, height, _ = eye_at(at)
        r = np.linspace(0, 0.4, 9)[:, None]
        aside = np.linspace(-0.6, 0.6, 7) * r
        i, j = (
            np.clip(a * 64 + 63.5, 0, 127) for a in (x - c * r + s * aside, z - s * r - c * aside)
        )
        assert heights[np.rint(j).astype(int), np.rint(i).astype(int)].max() < height - 0.08, at


def view(heights: np.ndarray, lit: np.ndarray, at: float) -> np.ndarray:
    """The image, with much shorter steps than in the scene, and 4 points for each pixel"""
    to_light, light, top, low = sky_at(at)
    c, s, eye_x, eye_z, eye, horizon = eye_at(at)
    spread = 1.1 / 240
    x = (np.arange(320) - 159.5) * spread
    way_x, way_z, wide = x * s - c, -x * c - s, x * x + 1

    def seen(up: np.ndarray, bend: np.ndarray | float = 0.0) -> np.ndarray:
        length = 1 / np.sqrt(up * up + wide)
        t = (way_x * to_light[0] + way_z * to_light[2] + up * to_light[1]) * length + bend
        t = np.maximum(t, 0)
        glow = t**8 * 0.07 + t**32 * 0.1
        high = np.sqrt(up * length)[..., None]
        return low * (1 - high) + top * high + light * glow[..., None]

    def with_mirror(own: np.ndarray, up: np.ndarray, bend: np.ndarray | float) -> np.ndarray:
        part = ((1 - up / np.sqrt(up * up + wide)) ** 4 * 0.9 + 0.04)[..., None]
        return own * (1 - part) + seen(up, bend) * part

    def on_map(r: np.ndarray) -> list[np.ndarray]:
        start = (eye_x, way_x), (eye_z, way_z)
        return [np.clip((a + w * r) * 64 + 63.5, 0, SIDE - 1.01) for a, w in start]

    r = np.arange(0.2, np.hypot(eye_x, eye_z) + 1.2, 0.001)[:, None]
    screen = (eye - np.maximum(sample(heights, *on_map(r)), 0)) / (r * spread) + horizon
    screen = np.minimum.accumulate(screen, 0)
    rows = (np.arange(960) + 0.5) / 4
    first = np.array([np.searchsorted(-screen[:, i], -rows) for i in range(320)]).T
    far_away = r[np.minimum(first, len(r) - 1), 0]
    place = on_map(far_away)
    wave = np.sin(TURN * (place[0] * 0.21 + place[1] * 0.13 + at * 0.4))
    wave += np.sin(TURN * (place[1] * 0.29 - place[0] * 0.17 + at * 0.5 + wave * 0.17))
    up = (horizon - rows[:, None]) * spread * np.ones(320)
    color = sample(lit, *place)
    water = with_mirror(color, abs(up), wave * np.maximum(0.06 - far_away * 0.025, 0))
    color = np.where((sample(heights, *place) < 0)[..., None], water, color)
    far = np.where((up < 0)[..., None], with_mirror(lit[0, 0], abs(up), 0.0), seen(abs(up)))
    color = np.where((first == len(r))[..., None], far, color)
    return np.clip(color, 0, 1).reshape(240, 4, 320, 3).mean(1)


@pytest.mark.parametrize("at", [7.0, 26.0, 71.0])
def test_the_image(at):
    """From close by and from far away, by day and by night"""
    heights = height_map().astype("<f2").astype(float)
    paint = paint_of(heights)
    lit = lit_map(heights, paint, at)
    own = np.zeros(1, MAP)
    own["heights"], own["paint"], own["lit"] = heights, packed(paint), packed(lit)
    pixels, _ = simulate(
        find_shader("island"), 320, 240, 2468, round(at * SECOND), own=bytearray(own.tobytes())
    )
    wrong = abs(unpacked(np.array(pixels)).reshape(240, 320, 3) - view(heights, lit, at)).max(-1)
    assert np.median(wrong) < 0.012
    assert np.quantile(wrong, 0.99) < 0.2  # edges of the land are a little wider
    assert np.sqrt((wrong**2).mean()) < 0.04
