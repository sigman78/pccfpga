"""The light in programs/scenes/cornell.pcc, against rays through the same room in float64."""

import numpy as np

from programs.catalogue import file_of, find_shader
from shader.unit import SECOND, simulate

SIDE, BODIES, FACES = 32, 3, 5
LAMP, LAMP_SIZE = np.array([16.0, 12.6, 8.2]), np.array([0.234, 0.19])
WHITE, RED, GREEN = [0.73, 0.73, 0.73], [0.63, 0.065, 0.05], [0.14, 0.45, 0.091]
PAINT = np.array([RED, GREEN] + [WHITE] * 13)
# The middle, cosine and sine, and half of the size of the room and of each box
SPACES = [
    (np.array(middle), turn, np.array(size))
    for middle, turn, size in (
        ((0, 0, 0), (1, 0), (1, 1, 1)),
        ((0.335, -0.703, -0.395), (0.958, -0.287), (0.297, 0.297, 0.297)),
        ((-0.324, -0.405, 0.256), (0.955, 0.296), (0.297, 0.595, 0.297)),
    )
]
ALONG = ((2, 1), (0, 2), (0, 1))  # the axes of u and v on a face across x, y and z
# The axis across each face of the room and of a box, and on which side it is
SIDES = (((0, -1), (0, 1), (1, -1), (1, 1), (2, 1)), ((0, -1), (0, 1), (1, 1), (2, -1), (2, 1)))


def turned(v: np.ndarray, c: float, s: float) -> np.ndarray:
    x, y, z = np.moveaxis(v, -1, 0)
    return np.stack([x * c + z * s, y, z * c - x * s], -1)


def cross(body: int, at: np.ndarray, way: np.ndarray) -> tuple[np.ndarray, ...]:
    """The start and the direction in the space of a body, and where the ray enters and leaves
    each pair of sides."""
    middle, turn, size = SPACES[body]
    start, ray = turned(at - middle, *turn) / size, turned(way, *turn) / size
    inverse = 1 / np.where(abs(ray) < 1e-9, 1e-9, ray)
    enter, leave = -inverse * start - abs(inverse), -inverse * start + abs(inverse)
    return start, ray, enter, leave


def cast(maps: np.ndarray, at: np.ndarray, way: np.ndarray, own: int = 0) -> np.ndarray:
    """The light from where each ray ends, which starts at the body `own`."""
    start, ray, _, leave = cross(0, at, way)
    t, axis, body = leave.min(-1), leave.argmin(-1), np.zeros(len(at), int)
    place = start + ray * t[:, None]
    for n in {1, 2} - {own}:
        start, ray, enter, leave = cross(n, at, way)
        near, far = enter.max(-1), leave.min(-1)
        hit = (near < far) & (far > 0.01) & (near < t)
        t, body = np.where(hit, near, t), np.where(hit, n, body)
        axis = np.where(hit, enter.argmax(-1), axis)
        place = np.where(hit[:, None], start + ray * near[:, None], place)
    light = np.zeros((len(at), 3))
    for face in range(BODIES * FACES):
        across, side = SIDES[face >= FACES][face % FACES]
        here = (body == face // FACES) & (axis == across) & (t > 0.004)
        here &= np.sign(place[:, across]) == side
        u, v = (np.clip((place[here, a] + 1) * 15.5, 0, SIDE - 1.02) for a in ALONG[across])
        x, y = u.astype(int), v.astype(int)
        right, lower = (u - x)[:, None], (v - y)[:, None]
        left = maps[face, y, x] * (1 - lower) + maps[face, y + 1, x] * lower
        light[here] = left * (1 - right)
        light[here] += (
            maps[face, y, x + 1] * (1 - lower) + maps[face, y + 1, x + 1] * lower
        ) * right
    return light


def even(n: int) -> list[float]:
    return [(0.5 + n * 1.1673039782614187**-i) % 1 for i in (1, 2, 3, 4)]


def next_maps(maps: np.ndarray, number: int) -> np.ndarray:
    """One round of light."""
    a, b, square, turn = even(number + 1)
    lamp = np.array([(2 * a - 1) * LAMP_SIZE[0], 1, (2 * b - 1) * LAMP_SIZE[1]])
    angle, flat = 2 * np.pi * turn, np.sqrt(square)
    grid = np.linspace(-0.998, 0.998, SIDE)
    v, u = (a.ravel() for a in np.meshgrid(grid, grid, indexing="ij"))
    new = np.empty_like(maps)
    for face in range(BODIES * FACES):
        body, (across, side) = face // FACES, SIDES[face >= FACES][face % FACES]
        middle, (c, s), size = SPACES[body]
        place, way = np.empty((SIDE**2, 3)), np.empty(3)
        away = side if body else -side
        place[:, across], way[across] = side, away * np.sqrt(1 - square)
        place[:, ALONG[across][0]], way[ALONG[across][0]] = u, flat * np.cos(angle)
        place[:, ALONG[across][1]], way[ALONG[across][1]] = v, flat * np.sin(angle)
        at, normal = turned(place * size, c, -s) + middle, np.zeros(3)
        normal[across] = away
        to = lamp - at
        lit = np.maximum(to @ turned(normal, c, -s), 0) * to[:, 1]
        lit *= 4 * LAMP_SIZE.prod() / np.pi / np.maximum((to**2).sum(-1), 0.1) ** 2
        for n in {1, 2} - {body}:
            _, _, enter, leave = cross(n, at, to)
            near, far = enter.max(-1), leave.min(-1)
            lit[(near < far) & (far > 0.01) & (near < 1)] = 0
        ways = np.tile(turned(way, c, -s), (SIDE**2, 1))
        light = lit[:, None] * LAMP + cast(maps, at, ways, body)
        new[face] = (light * PAINT[face]).reshape(SIDE, SIDE, 3)
    return maps + (new - maps) * 2 / (number + 2)


def film(light: np.ndarray) -> np.ndarray:
    """ACES for the display, in levels from 0 to 255"""
    x = light * 1.3
    x = np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    bright = 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055
    return 255 * np.where(x < 0.0031308, 12.92 * x, bright)


def as_maps(own: bytes) -> np.ndarray:
    """Both copies of the maps"""
    return np.frombuffer(bytes(own), "<f2").reshape(2, BODIES * FACES, SIDE, SIDE, 4)[..., :3]


def test_the_light(tmp_path):
    """The first round finds the lamp, and later ones also light from the walls. No pixel is drawn,
    because that takes most of the time."""
    text, inside = file_of("cornell").read_text(encoding="utf-8"), "abs(x) < 1.0 && "
    assert text.count(inside) == 1
    (tmp_path / "light.pcc").write_text(text.replace(inside, "abs(x) < 0.0 && "), encoding="utf-8")
    scene = find_shader(str(tmp_path / "light.pcc"))
    maps = np.zeros((BODIES * FACES, SIDE, SIDE, 3))
    own = bytearray(b"\xff" * scene.memory_bytes)  # NaN, which nobody may read
    for number in range(2):
        for half in (0, 1):
            simulate(scene, 320, 240, 2 * number + half, own=own)
        maps = next_maps(maps, number)
        wrong = abs(as_maps(own)[1 - number % 2] - maps)
        # At the edge of a shadow, a point may be on the other side of it.
        assert np.quantile(wrong, 0.99) < 0.006 and np.sqrt((wrong**2).mean()) < 0.006


def test_the_image():
    """At 5 s, the eye is exactly as high as a row of pixels, so its rays go along the sides of the
    boxes there."""
    maps = np.zeros((BODIES * FACES, SIDE, SIDE, 3))
    for number in range(16):
        maps = next_maps(maps, number)
    own = np.zeros((2, BODIES * FACES, SIDE, SIDE, 4), "<f2")
    own[..., :3] = maps
    kept = bytearray(own.tobytes())
    pixels, _ = simulate(find_shader("cornell"), 320, 240, 600, 5 * SECOND, own=kept)
    assert kept == own.tobytes()  # after 512 images, the light is done

    eye = [np.sin(2 * np.pi * 0.35) * 0.8, np.sin(2 * np.pi * 0.25) * 0.35 + 0.1]
    eye.append(np.cos(2 * np.pi * 0.2) * 0.4 - 3.7)
    row, column = (a.ravel() for a in np.mgrid[:240, :320])
    x, y = (column - 159.5) * 2.02 / 240, (119.5 - row) * 2.02 / 240
    screen = np.stack([x, y, np.full(len(x), -1.0)], -1)
    way = screen - eye
    way /= way[:, 2:]
    wanted = film(cast(maps, screen, way))
    up = np.where(way[:, 1] > 0, way[:, 1], 1e-9)
    on_ceiling = (screen + way * ((1 - y) / up)[:, None])[:, [0, 2]]
    wanted[(way[:, 1] > 0) & (abs(on_ceiling) < LAMP_SIZE).all(-1)] = 255
    wanted[(abs(screen[:, :2]) >= 1).any(-1)] = 0
    found = np.array(pixels, "<u4").view(np.uint8).reshape(-1, 4)[:, :3]
    wrong = abs(found - wanted).max(-1).reshape(240, 320)
    assert (wrong > 5).mean() < 0.01  # only pixels right on an edge
    assert (wrong > 25).sum(axis=1).max() < 20  # and no whole line
