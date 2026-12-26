"""The scene island, against its map, its light and its image in float64."""

import numpy as np
import pytest

from programs.catalogue import file_of, find_shader
from shader.unit import SECOND, simulate

SIDE, HARMONICS, AROUND, UP = 128, 16, 32, 8
POINTS = SIDE * SIDE
TURN = 2 * np.pi
AXIS = (np.arange(SIDE) + 0.5) / SIDE * 2 - 1
Z, X = np.meshgrid(AXIS, AXIS, indexing="ij")
RUIN = (0.34, -0.30)
WINDOW = np.repeat([1, 0.93, 0.75, 0.5], [1, 3, 5, 7])  # less of the higher harmonics


def harmonics(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The first 16 real spherical harmonics, with y up"""
    return np.array(
        [
            0.282095 + 0 * x,
            0.488603 * z,
            0.488603 * y,
            0.488603 * x,
            1.092548 * x * z,
            1.092548 * z * y,
            0.315392 * (3 * y * y - 1),
            1.092548 * x * y,
            0.546274 * (x * x - z * z),
            0.590044 * z * (3 * x * x - z * z),
            2.890611 * x * z * y,
            0.457046 * z * (5 * y * y - 1),
            0.373176 * y * (5 * y * y - 3),
            0.457046 * x * (5 * y * y - 1),
            1.445306 * y * (x * x - z * z),
            0.590044 * x * (x * x - 3 * z * z),
        ]
    )


def test_the_harmonics_are_orthogonal():
    """Otherwise the model below would be wrong in the same way as the scene."""
    y = (np.arange(200) + 0.5) / 100 - 1
    y, turn = (a.ravel() for a in np.meshgrid(y, np.arange(64) / 64 * TURN))
    flat = np.sqrt(1 - y * y)
    all_of_them = harmonics(flat * np.cos(turn), y, flat * np.sin(turn))
    products = all_of_them @ all_of_them.T * (2 * TURN / len(y))
    np.testing.assert_allclose(products, np.eye(HARMONICS), atol=1e-3)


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
    for seed in range(5):
        h += (1 - abs(noise(x, z, seed) * 2 - 1)) ** 2 * size
        size, x, z = size * 0.42, x * 2.05 + 3.1, z * 2.05 + 1.7
    out = np.maximum(np.sqrt(X * X * 1.1 + Z * Z * 1.44) - 0.12, 0)
    h = h * 1.05 - out * (out * 0.52 + 0.63) - 0.02
    h = np.where(h > 0, h * (h * 0.34 + 0.28), h * 0.5)
    u, v = abs(X - RUIN[0]), abs(Z - RUIN[1])
    m = np.maximum(u, v)
    h[m < 0.17] = 0.085
    h[(m < 0.17) & (m > 0.145) & (np.minimum(u, v) > 0.03)] = 0.135
    h[np.maximum(abs(u - 0.155), abs(v - 0.155)) < 0.035] = 0.205
    h[m < 0.05] = 0.255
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


def transfer_of(heights: np.ndarray, rounds: int) -> np.ndarray:
    """What the open sky brings to each point, by harmonic: the sum over directions"""
    h, normal = np.maximum(heights, 0), normals(heights)
    total = np.zeros((HARMONICS, SIDE, SIDE))
    for number in range(rounds):
        turn = (number * 13 % AROUND + 0.5) / AROUND * TURN
        c, s, r, slope = np.cos(turn), np.sin(turn), 1.0, np.zeros((SIDE, SIDE))
        while r < 58:
            there = np.roll(h, (-round(s * r), -round(c * r)), (0, 1))
            slope = np.maximum(slope, (there - h) / (r * 2 / SIDE))
            r = max(r + 1, r * 1.22)
        hidden = slope / np.sqrt(slope * slope + 1)
        for y in (np.arange(UP) + 0.5) / UP:
            way = np.array([c * np.sqrt(1 - y * y), y, s * np.sqrt(1 - y * y)])
            light = np.clip((y - hidden) * UP + 0.5, 0, 1)
            light *= np.maximum(np.tensordot(way, normal, 1), 0)
            total += light * harmonics(*way)[:, None, None]
    return total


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


def lit_map(transfer: np.ndarray, paint: np.ndarray, at: float) -> np.ndarray:
    to_light, light, top, _ = sky_at(at)
    one = np.tensordot(harmonics(*to_light) * WINDOW, transfer, 1) * TURN / (AROUND * UP)
    sky = (top**2 + 0.10) * (transfer[0] * 0.0043 / 0.282095)[..., None]
    sky += (top**2 + 0.10) * (transfer[2] * 0.0026 / 0.488603)[..., None]
    return film(paint * (np.maximum(one, 0)[..., None] * light + sky) * 0.9)


def packed(colors: np.ndarray) -> np.ndarray:
    levels = np.rint(colors * 255).astype("<u4")
    return levels[..., 0] | levels[..., 1] << 8 | levels[..., 2] << 16


def unpacked(words: np.ndarray) -> np.ndarray:
    return words.astype("<u4").view(np.uint8).reshape(*words.shape, 4)[..., :3] / 255


# The struct Map of the scene. It keeps the harmonics without their factors.
MAP = np.dtype(
    [
        ("transfer", "<f2", (SIDE, SIDE, HARMONICS)),
        ("heights", "<f2", (SIDE, SIDE)),
        ("paint", "<u4", (SIDE, SIDE)),
        ("lit", "<u4", (2, SIDE, SIDE)),
    ]
)
FACTORS = np.array(
    [0.282095, 0.488603, 0.488603, 0.488603, 0.546274, 1.092548, 0.315392, 1.092548, 0.546274]
    + [0.590044, 1.445306, 0.457046, 0.373176, 0.457046, 1.445306, 0.590044]
)


@pytest.fixture
def run(tmp_path):
    """Runs one image of the scene on a map, without drawing, which takes most of the time."""
    text, call = file_of("island").read_text(encoding="utf-8"), "    draw(image, memory[0]"
    assert text.count(call) == 1
    black = "    for (j in 0..<HEIGHT) image[j * WIDTH + column] = 0;\n"
    text = text.replace(call, black + "    if (frame == 12345) draw(image, memory[0]")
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


FIRST, SECOND_HALF = slice(0, SIDE // 2), slice(SIDE // 2, SIDE)


def test_the_heights(run):
    found = run(empty_map(), 0)["heights"]
    assert abs(found - height_map())[FIRST].max() < 0.004
    assert np.isnan(found[SECOND_HALF]).all()


def test_the_paint(run):
    own = empty_map()
    own["heights"] = heights = height_map().astype("<f2")
    found = run(own, 3)
    wrong = abs(unpacked(found["paint"]) - paint_of(heights.astype(float)))[SECOND_HALF]
    assert np.quantile(wrong, 0.999) < 0.015
    assert (found["transfer"][SECOND_HALF] == 0).all()


@pytest.mark.parametrize("number", [0, 7])
def test_a_look_around(run, number):
    """Each round adds what one direction of the compass brings."""
    own = empty_map()
    heights = height_map().astype("<f2")
    own["heights"], own["paint"] = heights, 0
    before = transfer_of(heights.astype(float), number)
    own["transfer"] = np.moveaxis(before, 0, -1) / FACTORS
    found = run(own, 2 * (2 + number))["transfer"] * FACTORS
    wrong = abs(np.moveaxis(found, -1, 0) - transfer_of(heights.astype(float), number + 1))
    assert np.quantile(wrong[:, FIRST], 0.99) < 0.01


def sample(values: np.ndarray, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    i, j = x.astype(int), z.astype(int)
    a, b = x - i, z - j
    if values.ndim == 3:
        a, b = a[..., None], b[..., None]
    near = values[j, i] * (1 - a) + values[j, i + 1] * a
    return near * (1 - b) + (values[j + 1, i] * (1 - a) + values[j + 1, i + 1] * a) * b


def view(heights: np.ndarray, lit: np.ndarray, at: float) -> np.ndarray:
    """The image, with steps that are much shorter than those of the scene"""
    to_light, light, top, low = sky_at(at)
    turn, spread = (at * 0.0167 + 0.63) * TURN, 1.1 / 240
    c, s, eye = np.cos(turn), np.sin(turn), np.sin(at * 0.043 * TURN) * 0.08 + 0.42
    x = (np.arange(320) - 159.5) * spread
    way_x, way_z, wide = x * s - c, -x * c - s, x * x + 1

    def seen(up: np.ndarray, bend: np.ndarray | float = 0.0) -> np.ndarray:
        length = 1 / np.sqrt(up * up + wide)
        t = (way_x * to_light[0] + way_z * to_light[2] + up * to_light[1]) * length + bend
        glow = np.maximum(((t * 1.75 + 1.875) * t + 0.345) * t - 0.4, 0) * 0.05
        high = np.sqrt(up * length)[..., None]
        return low * (1 - high) + top * high + light * glow[..., None]

    def with_mirror(own: np.ndarray, up: np.ndarray, bend: np.ndarray | float) -> np.ndarray:
        part = ((1 - up / np.sqrt(up * up + wide)) ** 4 * 0.9 + 0.04)[..., None]
        return own * (1 - part) + seen(up, bend) * part

    def on_map(r: np.ndarray) -> list[np.ndarray]:
        start = (c * 1.22, way_x), (s * 1.22, way_z)
        return [np.clip((a + w * r) * 64 + 63.5, 0, SIDE - 1.01) for a, w in start]

    r = np.arange(0.2, 2.45, 0.001)[:, None]
    screen = (eye - np.maximum(sample(heights, *on_map(r)), 0)) / (r * spread) + 41
    screen = np.minimum.accumulate(screen, 0)
    rows = np.arange(1, 241)
    first = np.array([(screen[:, i, None] >= rows).sum(0) for i in range(320)]).T
    place = on_map(r[np.minimum(first, len(r) - 1), 0])
    bend = sum(
        0.05 * np.sin(TURN * (place[0] * u + place[1] * v + at * speed))
        for u, v, speed in ((0.21, 0.13, 0.4), (-0.17, 0.29, 0.5))
    )
    up = (41 - rows[:, None]) * spread * np.ones(320)
    color = sample(lit, *place)
    water = with_mirror(color, abs(up), bend)
    color = np.where((sample(heights, *place) < 0)[..., None], water, color)
    far = np.where((up < 0)[..., None], with_mirror(lit[0, 0], abs(up), 0.0), seen(abs(up)))
    return np.clip(np.where((first == len(r))[..., None], far, color), 0, 1)


@pytest.mark.parametrize("at", [7.0, 26.0])
def test_the_image(at):
    """By day and by night"""
    heights = height_map().astype("<f2").astype(float)
    transfer, paint = transfer_of(heights, AROUND), paint_of(heights)
    lit = lit_map(transfer, paint, at)
    own = np.zeros(1, MAP)
    own["transfer"], own["heights"] = np.moveaxis(transfer, 0, -1) / FACTORS, heights
    own["paint"], own["lit"] = packed(paint), packed(lit)
    kept = bytearray(own.tobytes())
    pixels, _ = simulate(find_shader("island"), 320, 240, 2468, round(at * SECOND), own=kept)
    after = np.frombuffer(bytes(kept), MAP)
    assert (after["transfer"] == own["transfer"]).all()  # after 68 images, nobody looks any more
    # An even image makes the light of the first half, and it does so in one copy only.
    new = unpacked(after["lit"][0, 0, : SIDE // 2])
    assert np.quantile(abs(new - lit[: SIDE // 2]), 0.99) < 0.02
    assert (after["lit"][0, 1] == own["lit"][0, 1]).all()

    wrong = abs(unpacked(np.array(pixels)).reshape(240, 320, 3) - view(heights, lit, at)).max(-1)
    assert np.median(wrong) < 0.004
    assert np.quantile(wrong, 0.99) < 0.2  # edges of the land may be a pixel off
    assert np.sqrt((wrong**2).mean()) < 0.04
