"""The program slug, against the shader of Slug in float64 and many samples in each pixel."""

import numpy as np
import pytest

from host.launch import Host
from programs.motion import slug
from programs.motion.show import MOST_GROUPS, PAPER, SHOTS, Group, color, show
from programs.motion.slug import (
    BEFORE,
    BEHIND,
    CURVE,
    EM,
    GROUP,
    LETTER,
    PART,
    PARTS,
    PLACED,
    SHAPE,
    TILE,
    Font,
)

WIDTH, HEIGHT = 320, 240
WHITE = 0xFFFFFF
SANS, SERIF = Font("sans"), Font("serif")
ONE = 2**16
Letter = tuple[Font, str, float, float, float, float, float]  # x, y, size, turn and squeeze


def words(array: np.ndarray) -> np.ndarray:
    return np.frombuffer(array.tobytes(), np.uint32)


def moved(points: np.ndarray, letter: Letter) -> np.ndarray:
    """From units of a letter to pixels, in float64"""
    _, _, x, y, size, turn, squeeze = letter
    c, s = np.cos(2 * np.pi * turn), np.sin(2 * np.pi * turn)
    across, up = points[..., 0] * squeeze * size / EM, points[..., 1] * size / EM
    return np.stack([x + across * c - up * s, y - across * s - up * c], -1)


def on_screen(letter: Letter) -> np.ndarray:
    """The curves of a letter in pixels. The kernels get them in whole units."""
    curves = np.array(letter[0].curves(letter[1]).tolist(), float)
    return moved(curves.reshape(-1, 3, 2), letter)


class Drawing:
    """What both kernels make of an image"""

    def __init__(self, arrays, room: int, back: int, tiles: tuple[int, int]):
        letters, groups, shapes, curves = arrays
        self.count = len(letters)
        host, kernels = Host(), slug.kernels()
        first, *others = [host.upload(words(a)) for a in (letters, groups, shapes, curves)]
        placed = host.upload(np.zeros(self.count * PLACED.itemsize // 4, np.uint32))
        parts = host.alloc(room * PART.itemsize // 4)
        image = host.upload(np.zeros(WIDTH * HEIGHT, np.uint32))
        place, draw = kernels["place"], kernels["draw"]
        arguments = [first, *others, placed, parts]
        host.launch(place, arguments, (8, 1), (self.count, 1), lds=place.lds_bytes)
        found = host.download(placed, self.count * PLACED.itemsize // 4)
        self.placed = np.frombuffer(found.tobytes(), PLACED)
        self.host, self.parts = host, parts
        arguments = [parts, placed, image, self.count, back]
        host.launch(draw, arguments, (8, 1), tiles, lds=draw.lds_bytes)
        self.pixels = host.download(image, WIDTH * HEIGHT).reshape(HEIGHT, WIDTH)

    def parts_of(self, n: int) -> np.ndarray:
        size = PART.itemsize // 4
        at = self.parts + int(self.placed["first"][n]) * PART.itemsize
        found = self.host.download(at, int(self.placed["count"][n]) * size)
        return np.frombuffer(found.tobytes(), PART)


def drawing(letters: list[Letter], tiles: tuple[int, int]) -> Drawing:
    rows, groups, shapes, curves, first, room = [], [], [], [], 0, 0
    for n, (font, name, x, y, size, turn, squeeze) in enumerate(letters):
        group = Group(x, y, size, turn, ink=WHITE, enter=1)
        if squeeze != 1:  # An orbit without a way squeezes the letter where it is.
            group.path = BEHIND if squeeze < 0 else BEFORE
            group.spin = np.arccos(squeeze) / (2 * np.pi)
        found = font.curves(name)
        shapes.append((*font.box(name), first, len(found)))
        rows.append((0, 0, 1, 0, n, n, room))
        groups.append(group.row())
        curves.append(found)
        first, room = first + len(found), room + PARTS * len(found)
    arrays = np.array(rows, LETTER), np.array(groups, GROUP), np.array(shapes, SHAPE)
    return Drawing((*arrays, np.concatenate(curves)), room, 0, tiles)


def draw(letters: list[Letter], tiles: tuple[int, int]) -> np.ndarray:
    """How much of each pixel is covered, in the tiles at the top left"""
    pixels = drawing(letters, tiles).pixels[: tiles[1] * TILE, : tiles[0] * TILE]
    return (pixels & 255) / 255


def ray(x: np.ndarray, y: np.ndarray, curves: np.ndarray, scale: float) -> tuple[np.ndarray, ...]:
    """The loop of SlugPixelShader.hlsl over the curves, by Eric Lengyel (MIT license)"""
    cover, weight = np.zeros_like(x), np.zeros_like(x)
    for curve in curves:
        (x1, y1), (x2, y2), (x3, y3) = ((px - x, py - y) for px, py in curve)
        code = 0x2E74 >> ((y1 < 0) * 1 + (y2 < 0) * 2 + (y3 < 0) * 4) & 0x101
        a, b, ax, bx = y1 - 2 * y2 + y3, y1 - y2, x1 - 2 * x2 + x3, x1 - x2
        with np.errstate(all="ignore"):
            root = np.sqrt(np.maximum(b * b - a * y1, 0))
            line = abs(a) < 1e-9
            ends = [np.where(line, y1 / 2 / b, (b + sign * root) / a) for sign in (-1, 1)]
            ends = [np.nan_to_num(end, posinf=0, neginf=0) for end in ends]  # those do not count
        for t, counts, sign in zip(ends, (code & 1 > 0, code > 1), (1, -1), strict=True):
            distance = np.where(counts, ((ax * t - 2 * bx) * t + x1) * scale, -9)
            cover += sign * np.clip(distance + 0.5, 0, 1)
            weight = np.maximum(weight, np.clip(1 - 2 * abs(distance), 0, 1))
    return cover, weight


def by_slug(letter: Letter, size: tuple[int, int]) -> np.ndarray:
    """With rays along the rows and columns of the screen. y goes up here, as in Slug."""
    curves = on_screen(letter) * (1, -1)
    x, y = np.meshgrid(np.arange(size[0]) + 0.5, -(np.arange(size[1]) + 0.5))
    a, wa = ray(x, y, curves, 1)
    b, wb = ray(y, x, curves[..., ::-1], 1)
    both = abs(a * wa - b * wb) / np.maximum(wa + wb, 1 / 65536)
    return np.clip(np.maximum(both, np.minimum(abs(a), abs(b))), 0, 1)


def by_samples(letter: Letter, size: tuple[int, int]) -> np.ndarray:
    """The part of 8 x 8 points in each pixel around which the outline goes. Curves become lines."""
    x, y = np.meshgrid(*((np.arange(n * 8) + 0.5) / 8 for n in size))
    around = np.zeros(x.shape, int)
    t = np.linspace(0, 1, 33)[:, None]
    for a, b, c in on_screen(letter):
        points = (1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c
        for (ax, ay), (bx, by) in zip(points, points[1:], strict=False):
            hit = (ay <= y) != (by <= y)
            if hit.any():
                at = ax + (y[hit] - ay) * (bx - ax) / (by - ay)
                around[hit] += np.where(at > x[hit], 1 if by > ay else -1, 0)
    return (around != 0).reshape(size[1], 8, size[0], 8).mean((1, 3))


def errors(found: np.ndarray, letter: Letter, size: tuple[int, int]) -> tuple[float, float]:
    """How far the kernel and Slug are from what is really covered, on average.

    Both are the same but for a few pixels, where a ray passes just beyond the place where a curve
    turns around. Slug takes that place for a crossing that is close to the pixel. The kernel cuts
    the curves there, so it does not. Which of them is closer is different from pixel to pixel.
    """
    like_slug, samples = by_slug(letter, size), by_samples(letter, size)
    other = abs(found - like_slug)
    assert (other > 0.03).sum() < 15 and other.max() < 0.3
    ours, theirs = abs(found - samples), abs(like_slug - samples)
    assert ours.max() < theirs.max() + 0.02
    return ours.mean(), theirs.mean()


@pytest.mark.parametrize("font", [SANS, SERIF])
def test_all_glyphs(font):
    """In one image. Their middles are at many places between the pixels."""
    glyphs = [(font, name) for name in font.glyphs if name != " "]
    letters, windows = [], []
    for n, glyph in enumerate(glyphs):
        left, top = n % 12 * 26, n // 12 * 26
        x, y = 13 + n % 7 / 7, 12 + n % 5 / 5
        letters.append((*glyph, left + x, top + y, 19, 0, 1))
        windows.append((slice(top, top + 26), slice(left, left + 26), (*glyph, x, y, 19, 0, 1)))
    assert len(glyphs) <= 9 * 12
    found = draw(letters, (WIDTH // TILE, HEIGHT // TILE))
    pairs = [errors(found[rows, columns], letter, (26, 26)) for rows, columns, letter in windows]
    ours, theirs = np.mean(pairs, 0)
    assert ours < theirs * 1.01


@pytest.mark.parametrize(
    "font, name, size, turn, squeeze",
    [
        (SANS, "S", 95, 0.0, 1.0),
        (SERIF, "&", 96, 0.07, 1.0),
        (SERIF, "g", 70, 0.3, 0.2),
        (SERIF, "a", 80, 0.55, -0.8),  # seen from behind
        (SANS, "H", 64, 0.0, 1.0),  # Its corners are right on the rays.
        (SANS, "g", 6, 0.0, 1.0),
    ],
)
def test_a_letter(font, name, size, turn, squeeze):
    letter = font, name, 48, 48, size, turn, squeeze
    ours, theirs = errors(draw([letter], (6, 6)), letter, (96, 96))
    assert ours < theirs * 1.01


@pytest.mark.parametrize("font, name, curve", [(SANS, "S", 3), (SERIF, "g", 28), (SERIF, "g", 9)])
@pytest.mark.parametrize("size", [1500, 8000])
def test_a_large_edge(font, name, curve, size):
    """The numbers of f16 alone would be wrong by several pixels here."""
    a, b, c = font.outline(name)[curve] / EM
    x, y = (a + 2 * b + c) / 4 * size
    letter = font, name, 32 - x, 32 + y, size, 0, 1
    found = draw([letter], (4, 4))
    assert 0.1 < found.mean() < 0.9
    assert abs(found - by_slug(letter, (64, 64))).max() < 0.12


@pytest.mark.parametrize("squeeze", [1, -0.6])
def test_parts(squeeze):
    """They follow each other around the letter, never turn around, and lie on its curves."""
    letter = SERIF, "&", 100, 90, 120, 0.1, squeeze
    parts = drawing([letter], (1, 1)).parts_of(0)
    curves = on_screen(letter)
    assert len(curves) < len(parts) <= PARTS * len(curves)
    first, last = (np.stack([parts[x], parts[y]], 1) / ONE for x, y in (("x1", "y1"), ("x3", "y3")))
    assert sorted(map(tuple, first)) == sorted(map(tuple, last))  # closed, without any gap
    bend = np.stack([parts["bend_x"], parts["bend_y"]], 1).astype(float)
    assert (bend >= 0).all() and (bend <= 2).all()
    x, y = first.T
    assert (x * last[:, 1] - last[:, 0] * y).sum() < 0  # The ink is on the left, and y goes down.
    t = np.linspace(0, 1, 2001)[:, None]
    lines = [(1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c for a, b, c in curves]
    points = np.concatenate(lines)
    for s in (0.2, 0.5, 0.8):
        for at in first + (last - first) * (bend * s + (1 - bend) * s * s):
            assert np.hypot(*(points - at).T).min() < 0.1


def test_too_many_curves(monkeypatch):
    monkeypatch.setattr(slug, "LISTED", 60)
    with pytest.raises(ValueError, match="'g' has 5. curves, and the kernel takes 20"):
        Font("sans").curves("g")


def test_place():
    """Where the ways of a group bring a letter"""
    groups = [
        Group(100, 90, 50, 0.1, enter=1, leave=0),
        Group(100, 90, 50, 0, enter=1, path=BEHIND, radius=2, spin=0.4, tilt=0.5),
        Group(100, 90, 50, 0, enter=0.5, over=0, come=(4, 0, 0, 1)),
        Group(100, 90, 3000, 0, enter=1),  # outside,
        Group(100, 90, 50, enter=0),  # not here yet,
        Group(100, 90, 50, leave=1),  # gone,
        Group(100, 90, 1),  # and too small
    ]
    curves = SERIF.curves("&")
    room = PARTS * len(curves)
    letters = [(ONE, ONE // 2, 1.5, 0, 0, group, group * room) for group in range(len(groups))]
    arrays = np.array(letters, LETTER), np.array([g.row() for g in groups], GROUP)
    shapes = np.array([(*SERIF.box("&"), 0, len(curves))], SHAPE)
    found = Drawing((*arrays, shapes, curves), room * len(groups), 0, (1, 1))
    assert (found.placed["box"][3:] == 0).all() and (found.placed["box"][:3] != 0).all()
    c, s = np.cos(0.2 * np.pi), np.sin(0.2 * np.pi)
    angle = 2 * np.pi * (1 / (4 * np.pi) + 0.4)
    front = np.cos(angle)
    wanted = [
        (SERIF, "&", 100 + 50 * (c - s / 2), 90 - 50 * (s + c / 2), 75, 0.1, 1),
        (SERIF, "&", 100 + 100 * np.sin(angle), 90 - 50 * (0.5 - 0.5 * front), 75, 0, front),
        (SERIF, "&", 100 + 50 * (1 + 4 / 8), 90 - 25, 75, 0, 1),
    ]
    for n, letter in enumerate(wanted):
        ends = on_screen(letter)[:, 0]
        parts, row = found.parts_of(n), found.placed[n]
        first = np.stack([parts["x1"], parts["y1"]], 1) / ONE
        for end in ends:
            assert np.hypot(*(first - end).T).min() < 0.15
        # The box around the turned box of the letter, and half a pixel more on each side
        left, bottom, right, top = SERIF.box("&")
        corners = moved(np.array([(x, y) for x in (left, right) for y in (bottom, top)]), letter)
        low, high = corners.min(0) - 0.6, corners.max(0) + 0.6
        assert (first.min(0) >= low + 0.4).all() and (first.max(0) <= high - 0.4).all()
        assert abs(row["top"] - np.floor(low[1])) <= 1 and abs(row["bottom"] - high[1]) <= 1.2
        cells = row["box"].tobytes()
        found_low, found_high = np.array([128 - cells[0], 128 - cells[2]]), np.array([*cells[1::2]])
        for cell, at in ((found_low, low), (found_high, high)):  # A tiny shift may change the cell.
            assert ((np.floor(at / 8 - 0.02) <= cell) & (cell <= np.floor(at / 8 + 0.02))).all()


def test_the_show_fits():
    program = show()
    assert program.curves.dtype == CURVE and len(program.shots) == len(SHOTS)
    assert max(len(shot.letters) for shot in program.shots) <= 256
    for seconds in np.arange(0, program.seconds, 0.05):
        image = program.at(seconds)
        assert 0 < len(image.groups) <= MOST_GROUPS
        letters = program.letters[image.first : image.first + image.count]
        assert letters["group"].max() < len(image.groups)
        for name in GROUP.names or ():
            assert np.isfinite(image.groups[name]).all()
    assert program.at(program.seconds + 1).groups.tobytes() == program.at(1).groups.tobytes()


@pytest.mark.parametrize("number", range(len(SHOTS)))
def test_no_shot_ends_with_a_cut(number):
    """The last image of each has a single color, which is the first of the next one."""
    program = show()
    end = sum(shot.seconds for shot in program.shots[: number + 1])
    image, after = program.at(end - 0.001), program.at(end + 0.001)
    letters = program.letters[image.first : image.first + image.count]
    arrays = letters, image.groups, program.shapes, program.curves
    found = Drawing(arrays, program.parts, image.back, (WIDTH // TILE, HEIGHT // TILE))
    assert set(found.pixels.ravel().tolist()) == {0xFF000000 | after.back}
    assert number + 1 < len(SHOTS) or after.back == color(PAPER)
