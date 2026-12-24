"""Light in a flat world of glass, mirrors and rough walls, with a color for each wavelength.

Paths of light start at a lamp and add their lines to a film, as in a renderer: there is no limit
for the length of a path, and all rounding is right on average. Each image adds more paths, while
the light of the images before fades. All paths of an image end before the prism moves on, so none
sees two scenes. The kernels are in spectral.pcc, in the kernel language only.

Looks at: one long program, a loop over shapes with two kinds of them, materials that send the lanes
different ways, lines of very different length, and six ATOM_ADDs for each pixel of a line.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from lang.kernel import CompiledKernel
from stress import fixed, half
from stress.fixed import Q16, Q24
from stress.host import Arrays, Host

ABOUT = (
    "Follows paths of light through a prism, a lens, a ball and mirrors in a flat world. Each has "
    "one wavelength, so the prism makes a rainbow. The prism moves between two images."
)
STAGE = 3
WIDTH, HEIGHT = 48, 36  # pixels, for a world of 4 x 3
# PATHS for each thread and image, BOUNCES for each launch. Two workgroups, one for each core.
THREADS, PATHS, BOUNCES = 64, 1, 8
IMAGES, FADE, SEED = 2, 64, 5  # FADE of 256 parts of the light, after each image
MIRROR, GLASS, ROUGH, ARC, TURNED = 1, 2, 3, 4, 8
NONE = 256  # a band that says that a thread has no path
BRIGHTNESS = 512  # of the film, for a pixel that all paths cross once

Point = Sequence[float]


@dataclass
class Shape:
    kind: int  # material, ARC and TURNED
    numbers: list[float]
    keeps: float  # how much of the light goes on

    def word(self) -> int:
        return min(int(self.keeps * 2**24), 2**24 - 1) << 8 | self.kind


@dataclass
class Scene:
    shapes: list[Shape]
    lamp: list[float]  # place, direction, width, and how much the light spreads

    def numbers(self) -> np.ndarray:
        return words([shape.numbers for shape in self.shapes])

    def kinds(self) -> np.ndarray:
        return np.array([shape.word() for shape in self.shapes], np.uint32)


@dataclass
class Lines:
    """What the paths of a reference did in one bounce, for tests."""

    number: np.ndarray  # of the path
    band: np.ndarray
    start: np.ndarray
    way: np.ndarray  # direction
    length: np.ndarray
    hit: np.ndarray  # shape
    after: np.ndarray  # direction after the hit, or 0 if the path ends


@cache
def kernels() -> dict[str, CompiledKernel]:
    found = CompiledKernel.load_all(Path(__file__).with_suffix(".pcc"))
    return {kernel.name: kernel for kernel in found}


def words(numbers: Sequence | np.ndarray, bits: int = Q24) -> np.ndarray:
    return np.round(np.asarray(numbers, float) * 2.0**bits).astype(np.int64).astype(np.int32)


# Scenes -----------------------------------------------------------------------------------------


def line(
    a: Point,
    b: Point,
    material: int,
    keeps: float = 0.95,
    middle: Point | None = None,
    glass: Point = (0, 0),
) -> Shape:
    """`middle` is a point inside of the glass that this line is a side of."""
    way = np.subtract(b, a)
    length = float(np.hypot(*way))
    x, y = way / length
    turned = middle is not None and np.dot([y, -x], np.subtract(a, middle)) < 0
    return Shape(material + TURNED * turned, [*glass, *a, x, y, length, 0], keeps)


def polygon(
    corners: Sequence[Point] | np.ndarray, glass: Point, keeps: float = 0.99
) -> list[Shape]:
    middle, others = np.mean(corners, 0), np.roll(corners, -1, 0)
    return [line(a, b, GLASS, keeps, middle, glass) for a, b in zip(corners, others, strict=True)]


def ball(center: Point, radius: float, glass: Point, keeps: float = 0.99) -> Shape:
    return Shape(GLASS + ARC, [*glass, *center, 1, 0, radius, -2 * radius], keeps)


def lens(center: Point, radius: float, depth: float, glass: Point, turn: float = 0) -> list[Shape]:
    """Two arcs whose middles are `depth` apart. The light goes along `turn`, in radians."""
    along, away = np.array([np.cos(turn), np.sin(turn)]), radius - depth / 2
    return [
        Shape(GLASS + ARC, [*glass, *(center - s * away * along), *(s * along), radius, away], 0.99)
        for s in (1, -1)
    ]


def walls(material: int, keeps: float) -> list[Shape]:
    corners = [(0.05, 0.05), (3.95, 0.05), (3.95, 2.95), (0.05, 2.95)]
    return [
        line(a, b, material, keeps) for a, b in zip(corners, corners[1:] + corners[:1], strict=True)
    ]


def prism(shift: Point = (0, 0), turn: float = 0, size: float = 0.58) -> list[Shape]:
    """Its glass spreads the colors more than a real one does."""
    angles = np.radians([150, 30, -90]) + turn  # the inside is on the other side
    corners = np.stack([np.cos(angles), np.sin(angles)], -1) * size + (1.3, 1.48) + shift
    return polygon(corners, (1.44, 0.05))


def scene(shift: Point = (0, 0), turn: float = 0) -> Scene:
    """One of everything, with the prism moved and turned. Measurements depend on it, so the
    demo in display.py has its own scene."""
    shapes = [*walls(ROUGH, 0.4), *prism(shift, turn)]
    shapes += lens((2.6, 2.1), 0.7, 0.24, (1.5, 0.01), 0.4)
    shapes += [ball((3.2, 1.0), 0.3, (1.5, 0.01)), line((2.2, 0.4), (2.8, 0.3), MIRROR)]
    angle = np.radians(-24)
    return Scene(shapes, [0.15, 1.78, np.cos(angle), np.sin(angle), 0.08, 0.02])


POSES = [((0, 0), 0.0), ((0.03, -0.05), 0.1)]  # of the prism, for each image


@cache
def spectrum() -> np.ndarray:
    """For each of 256 bands its color, as CIE X, Y and Z with 10 bits each, and 1 / wavelength^2.

    The colors are the fit of Wyman, Sloan and Shirley (2013) for the observer of 1931.
    """
    length = 390 + (np.arange(256) + 0.5) * 310 / 256  # in nm

    def lobe(middle: float, left: float, right: float) -> np.ndarray:
        return np.exp(-0.5 * ((length - middle) / np.where(length < middle, left, right)) ** 2)

    x = 1.056 * lobe(599.8, 37.9, 31.0) + 0.362 * lobe(442.0, 16.0, 26.7)
    x -= 0.065 * lobe(501.1, 20.4, 26.2)
    y = 0.821 * lobe(568.8, 46.9, 40.5) + 0.286 * lobe(530.9, 16.3, 31.1)
    z = 1.217 * lobe(437.0, 11.8, 36.0) + 0.681 * lobe(459.0, 26.0, 13.8)
    colors = np.round(np.stack([x, y, z]) * BRIGHTNESS).astype(np.uint32)
    packed = colors[0] | colors[1] << 10 | colors[2] << 20
    return np.stack([packed, words((1000 / length) ** 2).view(np.uint32)], -1)


def exposure(paths: float, gain: float = 6.0) -> int:
    """What `show` multiplies the film by, for so many paths. Those that faded count less."""
    return fixed.constant(gain * 2.0**24 / BRIGHTNESS / paths, Q16)


# The kernels ------------------------------------------------------------------------------------


def run(host: Host, launches: int = BOUNCES) -> Arrays:
    """`launches` is how far one launch goes on with each path. It must not change the result."""
    k, count, scale = kernels(), len(scene().shapes), WIDTH // 4 << Q16
    colors = host.upload(spectrum())
    rays = host.upload(np.zeros((THREADS, 4), np.int32))
    paths = host.upload(np.tile(np.array([0, NONE, 0, 0], np.uint32), (THREADS, 1)))
    film = host.upload(np.zeros((HEIGHT, WIDTH, 3), np.uint32))
    image, waiting, total = host.alloc(HEIGHT * WIDTH), host.alloc(1), 0.0
    for n, pose in enumerate(POSES[:IMAGES]):
        now = scene(*pose)
        shapes, kinds, lamp = (
            host.upload(a) for a in (now.numbers(), now.kinds(), words(now.lamp))
        )
        args = [shapes, kinds, lamp, colors, rays, paths, film, waiting, count, WIDTH, scale]
        args += [THREADS, SEED, PATHS * (n + 1), launches]
        while True:
            host.write(waiting, np.zeros(1, np.uint32))
            host.launch(k["trace"], args, (32, 1), (THREADS // 32, 1))
            if not host.download(waiting, 1)[0]:
                break
        total += THREADS * PATHS
        args = [film, image, shapes, kinds, count, WIDTH, fixed.constant(4 / WIDTH, Q24)]
        args += [exposure(total), FADE, SEED + n]
        host.launch(k["show"], args, (8, 4), (WIDTH // 8, HEIGHT // 4))
        total *= 1 - FADE / 256
    return {
        "image": host.download(image, HEIGHT * WIDTH).reshape(HEIGHT, WIDTH),
        "film": host.download(film, 3 * HEIGHT * WIDTH).reshape(HEIGHT, WIDTH, 3),
    }


# The reference ----------------------------------------------------------------------------------


def step(state: np.ndarray) -> np.ndarray:
    return state * 747796405 + 2891336453 & 0xFFFFFFFF


def mixed(state: np.ndarray) -> np.ndarray:
    state = np.asarray(state, np.int64)
    word = ((state >> (state >> 28) + 4 ^ state) * 277803737) & 0xFFFFFFFF
    return word >> 22 ^ word


def times(a: np.ndarray, b: np.ndarray, bits: int = Q24) -> np.ndarray:
    return fixed.near(a * b, bits)


def q24(x: float) -> int:
    return fixed.constant(x, Q24)


def to_half(x: np.ndarray) -> np.ndarray:
    return fixed.to_half(x, Q24)


def quotient(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    small = b < q24(1 / 64)
    a, b = (np.where(small, x * 256, x) for x in (a, b))
    inverse = fixed.from_half(half.rcp(to_half(b)), Q16)
    guess = times(a, inverse, Q16)
    return guess + times(a - times(guess, b), inverse, Q16)


def root(a: np.ndarray) -> np.ndarray:
    small = a < q24(1 / 1024)
    square = np.where(small, a * 4096, a)
    inverse = fixed.from_half(half.rsq(to_half(square)), Q24)
    guess = times(square, inverse)
    found = guess + times(square - times(guess, guess), times(inverse, q24(0.5)))
    return np.where(small, times(found, q24(1 / 64)), found)


def rcp_q16(a: np.ndarray) -> np.ndarray:
    """As in lang/library/reciprocal.pcc."""
    guess = fixed.from_half(half.rcp(to_half(a)), Q16)
    return guess + times(guess, q24(1) - times(a, guess, Q16), Q24)


def draw(film: np.ndarray, start, way, t, color, random) -> None:
    """Add lines to a film with rows, columns and three colors."""
    scale = film.shape[1] // 4 << Q16
    steep = np.abs(way[1]) > np.abs(way[0])
    along, across = np.where(steep, way[::-1], way)
    a, side = times(np.where(steep, start[::-1], start), scale)
    inverse = rcp_q16(along)
    slope, longer = times(across, inverse), np.abs(inverse)
    b = a + times(times(along, t), scale)
    low, high = np.minimum(a, b), np.maximum(a, b)
    colors = np.stack([color & 1023, color >> 10 & 1023, color >> 20], -1)
    while len(on := np.flatnonzero(low < high)):
        steep, slope, longer, a, side, low, high, random = (
            v[on] for v in (steep, slope, longer, a, side, low, high, random)
        )
        colors = colors[on]
        stop = np.minimum((low >> Q16) + 1 << Q16, high)
        middle = times(low + stop, 1 << Q16 - 1, Q16) - a
        place = side + times(middle, slope, Q16) - (1 << Q16 - 1)
        length, second = times(stop - low, longer, Q16), place >> 8 & 255
        random = step(random)
        for n, part in enumerate((256 - second, second)):
            light = (colors * length[:, None] >> 4) * part[:, None] + (random >> 12)[:, None] >> 20
            first, other = low >> Q16, (place >> Q16) + n
            np.add.at(film, (np.where(steep, first, other), np.where(steep, other, first)), light)
        low = stop


def nearest(scene: Scene, at: np.ndarray, way: np.ndarray, last: np.ndarray):
    """How far the nearest shape is, and which it is, or -1."""
    t, hit = np.full(at.shape[1], q24(8)), np.full(at.shape[1], -1)
    (x, y), (dx, dy) = at, way
    for n, (shape, numbers) in enumerate(
        zip(scene.shapes, scene.numbers().astype(np.int64), strict=True)
    ):
        _, _, px, py, ax, ay, size, limit = numbers
        to_x, to_y = px - x, py - y
        beside = times(to_x, dy) - times(to_y, dx)
        if not shape.kind & ARC:
            facing = times(dx, ay) - times(dy, ax)
            sign = np.where(facing < 0, -1, 1)
            reach = (times(to_x, ay) - times(to_y, ax)) * sign
            place, facing = beside * sign, facing * sign
            found = (n != last) & (facing > q24(0.000001)) & (reach > 0) & (place >= 0)
            found &= (reach < times(t, facing)) & (place <= times(size, facing))
            t[found], hit[found] = quotient(reach[found], facing[found]), n
            continue
        square = times(size, size) - times(beside, beside)
        on = np.flatnonzero(square > 0)
        middle, chord = (times(to_x, dx) + times(to_y, dy))[on], root(square[on])
        same = last[on] == n
        for far in (
            np.where(same, -1, middle - chord),
            np.where(same & (middle <= 0), -1, middle + chord),
        ):
            side = times(times(far, dx[on]) - to_x[on], ax) + times(
                times(far, dy[on]) - to_y[on], ay
            )
            found = (far > 0) & (far < t[on]) & (side >= limit)
            t[on[found]], hit[on[found]] = far[found], n
    return t, hit


def scatter(shape: Shape, numbers: np.ndarray, at, way, band, chance) -> np.ndarray:
    """The directions after a hit."""
    a, b, px, py, ax, ay, size, _ = numbers
    normal = np.stack([np.full(len(band), ay), np.full(len(band), -ax)])
    if shape.kind & ARC:
        inverse = fixed.from_half(half.rcp(to_half(size)), Q24)
        normal = times(at - np.array([[px], [py]]), inverse)
        normal = times(normal, q24(1.5) - times(times(normal, normal).sum(0), q24(0.5)))
    cosine = -times(way, normal).sum(0)
    behind = cosine < 0
    inside = behind != bool(shape.kind & TURNED)
    normal, cosine = np.where(behind, -normal, normal), np.abs(cosine)
    if shape.kind & 3 == ROUGH:
        sine = chance * 2 - q24(1)
        up = root(np.maximum(q24(1) - times(sine, sine), q24(0.000001)))
        return times(normal, up) + times(np.stack([-normal[1], normal[0]]), sine)
    through = np.zeros(len(band), bool)
    if shape.kind & 3 == GLASS:
        index = a + times(b, spectrum()[band, 1].astype(np.int64))
        ratio = np.where(inside, index, quotient(np.full(len(band), q24(1)), index))
        square = q24(1) - times(times(ratio, ratio), q24(1) - times(cosine, cosine))
        out = root(np.maximum(square, 1))
        c, o, r = to_half(cosine), to_half(out), to_half(ratio)
        s = half.fma(half.fma(r, c, -o), half.rcp(half.fma(r, c, o)), 0.0)
        p = half.fma(half.fma(r, o, -c), half.rcp(half.fma(r, o, c)), 0.0)
        reflected = half.fma(half.fma(s, s, half.fma(p, p, 0.0)), 0.5, 0.0)
        through = (square > 0) & (chance >= fixed.from_half(reflected, Q24))
        bent = times(ratio, way) + times(times(ratio, cosine) - out, normal)
    mirrored = way + times(cosine * 2, normal)
    return np.where(through, bent, mirrored) if through.any() else mirrored


def follow(film: np.ndarray | None, scene: Scene, numbers: np.ndarray, seed: int, most: int = 0):
    """Follow the paths with these numbers to their ends, or for `most` bounces, and add them to the
    film. Gives the `Lines` of each bounce."""
    lamp, table = words(scene.lamp).astype(np.int64), scene.numbers().astype(np.int64)
    number, key = np.asarray(numbers, np.int64), int(mixed(seed))
    first, second, third = (
        (number * factor + int(mixed(key + n + 1 & 0xFFFFFFFF))) & 0xFFFFFFFF
        for n, factor in enumerate((0xD1B54A33, 0xABC98389, 0x8CB92BA7))
    )
    random, band, last = mixed(number ^ key), first >> 24, np.full(len(number), -1)
    offset = times((second >> 8) - q24(0.5), lamp[4])
    lean = times((third >> 8) - q24(0.5), lamp[5])
    at = np.stack([lamp[0] - times(offset, lamp[3]), lamp[1] + times(offset, lamp[2])])
    way = np.stack([lamp[2] - times(lean, lamp[3]), lamp[3] + times(lean, lamp[2])])
    way = times(way, fixed.from_half(half.rsq(to_half(times(way, way).sum(0))), Q24))
    bounce = 0
    while len(number) and (not most or bounce < most):
        bounce += 1
        way = times(way, q24(1.5) - times(times(way, way).sum(0), q24(0.5)))
        t, last = nearest(scene, at, way, last)
        random, on = step(random), last >= 0
        number, band, last, random, t = (v[on] for v in (number, band, last, random, t))
        at, way = at[:, on], way[:, on]
        if film is not None:
            draw(film, at, way, t, spectrum()[band, 0].astype(np.int64), mixed(random))
        start, at = at, at + times(way, t)
        random = step(random)
        chance, after = mixed(random) >> 8, np.zeros_like(way)
        random = step(random)
        lives = chance < scene.kinds()[last].astype(np.int64) >> 8
        for n in np.unique(last[lives]):
            on = np.flatnonzero(lives & (last == n))
            draws = mixed(random[on]) >> 8
            after[:, on] = scatter(
                scene.shapes[n], table[n], at[:, on], way[:, on], band[on], draws
            )
        yield Lines(number, band, start, way, t, last, after)
        number, band, last, random = (v[lives] for v in (number, band, last, random))
        at, way = at[:, lives], after[:, lives]


def outlines(scene: Scene, width: int, height: int) -> np.ndarray:
    unit = fixed.constant(4 / width, Q24)
    x, y = (unit * n + times(unit, q24(0.5)) for n in np.mgrid[:height, :width][::-1])
    found = np.zeros((height, width), bool)
    for shape, numbers in zip(scene.shapes, scene.numbers().astype(np.int64), strict=True):
        _, _, px, py, ax, ay, size, limit = numbers
        u, v = x - px, y - py
        along = times(u, ax) + times(v, ay)
        if shape.kind & ARC:
            beside = times(u, u) + times(v, v) - times(size, size)
            found |= (np.abs(beside) < times(unit, size)) & (along >= limit)
        else:
            beside = times(u, ay) - times(v, ax)
            found |= (np.abs(beside) < times(unit, q24(0.5))) & (along >= 0) & (along <= size)
    return found


def show(film: np.ndarray, scene: Scene, bright: int) -> np.ndarray:
    a, b, c = (fixed.to_half(times(film[..., n], bright), Q16) for n in range(3))
    colors = []
    for row in ((3.2406, -1.5372, -0.4986), (-0.9689, 1.8758, 0.0415), (0.0557, -0.204, 1.057)):
        p, q, r = (half.nearest(np.float64(v)) for v in row)
        light = np.maximum(half.fma(a, p, half.fma(b, q, half.fma(c, r, 0.0))), 0.0)
        level = half.fma(light, half.rcp(half.add(light, 1.0)), 0.0)
        least = half.nearest(np.float64(0.0001))
        level = half.fma(level, half.rsq(np.maximum(level, least)), 0.0)
        colors.append(fixed.from_half_near(half.fma(level, 255.0, 0.0), 0))
    lines = 48 * outlines(scene, film.shape[1], film.shape[0])
    red, green, blue = (np.minimum(color + lines, 255) for color in colors)
    return (0xFF000000 | blue << 16 | green << 8 | red).astype(np.uint32)


def fade(film: np.ndarray, part: int, seed: int) -> np.ndarray:
    chance = mixed(np.arange(film[..., 0].size) ^ int(mixed(seed))).reshape(film.shape[:2])
    chance = np.stack([chance >> 8 * n & 255 for n in range(3)], -1)
    return film - ((film >> 8) * part + ((film & 255) * part + chance >> 8))


def reference() -> Arrays:
    film, total = np.zeros((HEIGHT, WIDTH, 3), np.int64), 0.0
    for n, pose in enumerate(POSES[:IMAGES]):
        now, count = scene(*pose), THREADS * PATHS
        for _ in follow(film, now, np.arange(n * count, (n + 1) * count), SEED):
            pass
        image = show(film, now, exposure(total := total + count))
        film, total = fade(film, FADE, SEED + n), total * (1 - FADE / 256)
    return {"image": image, "film": film.astype(np.uint32)}
