"""A ring above a floor: textured triangles in perspective with lit corners (Gouraud shading).

The launches are those of a small graphics pipeline. `transform` runs once for each object, `setup`
drops the triangles that face away and lists the others for each 16 x 16 tile, and `tile` draws the
tiles in LDS. All are written in the kernel language only, in mesh.pcc.

Looks at: programs of up to 250 instructions, 32 words for each triangle, reciprocals with a step of
Newton's method, and four loads for each pixel at places that depend on the image.
"""

from functools import cache
from pathlib import Path

import numpy as np

from lang.kernel import CompiledKernel
from stress import fixed, half
from stress.fixed import Q16, Q24
from stress.host import Arrays, Host

ABOUT = (
    "Draws a ring above a floor, with textures in perspective and with light. The first launches "
    "move the corners, the next one lists the triangles of each tile, and the last draws the tiles."
)
STAGE = 3
SIZE, TILE, CAPACITY = 64, 16, 96  # pixels, and how many triangles a tile can list
TILES = SIZE // TILE
TEXTURE = 32
BACKGROUND = 0xFF402818
AROUND, ACROSS, FLOOR = 16, 8, 4  # quads of the ring in both directions, and of the floor
FOCAL = 1.1 * SIZE
LIGHT = np.array([-0.45, 0.8, -0.4]) / np.linalg.norm([-0.45, 0.8, -0.4])


@cache
def kernels() -> dict[str, CompiledKernel]:
    found = CompiledKernel.load_all(Path(__file__).with_suffix(".pcc"))
    return {kernel.name: kernel for kernel in found}


def grid(across: int, down: int, first: int) -> np.ndarray:
    """The corners of the triangles of a grid of quads."""
    i = np.arange(down * (across + 1)).reshape(down, across + 1)[:, :-1].reshape(-1, 1) + first
    below = i + across + 1
    return np.hstack([i, i + 1, below, below, i + 1, below + 1]).reshape(-1, 3)


def scene() -> tuple[np.ndarray, np.ndarray]:
    """Corners as position, normal, u and v, and triangles. The ring comes first."""
    a, b = np.meshgrid(np.linspace(0, 1, AROUND + 1), np.linspace(0, 1, ACROSS + 1))
    ring, tube = 2 * np.pi * a, 2 * np.pi * b
    normal = np.stack([np.cos(ring) * np.cos(tube), np.sin(tube), np.sin(ring) * np.cos(tube)], -1)
    middle = np.stack([np.cos(ring), 0 * ring, np.sin(ring)], -1)
    ring_corners = np.concatenate(
        [middle + 0.45 * normal, normal, 6 * a[..., None], 2 * b[..., None]], -1
    )
    u, v = np.meshgrid(np.linspace(0, 1, FLOOR + 1), np.linspace(0, 1, FLOOR + 1))
    place = [6 * u - 3, 0 * u - 1.3, 4.6 - 6 * v, 0 * u, 0 * u + 1, 0 * u, 3 * u, 3 * v]
    corners = np.concatenate([ring_corners.reshape(-1, 8), np.stack(place, -1).reshape(-1, 8)])
    first = (AROUND + 1) * (ACROSS + 1)
    return corners, np.concatenate([grid(AROUND, ACROSS, 0)[:, ::-1], grid(FLOOR, FLOOR, first)])


def turned(x: float, z: float) -> np.ndarray:
    """A rotation around x and then around z, by angles in degrees."""
    (cx, cz), (sx, sz) = (f(np.radians([x, z])) for f in (np.cos, np.sin))
    return np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ [[1, 0, 0], [0, cx, -sx], [0, sx, cx]]


def objects(
    width: int = SIZE, height: int = SIZE, turn: np.ndarray | None = None
) -> list[tuple[int, int, np.ndarray]]:
    """For each object its first corner, how many it has, and what `transform` reads of it. `turn`
    is the rotation of the ring."""
    ring_turn = turned(-38, 24) if turn is None else turn
    focal = FOCAL * height / SIZE
    camera = np.eye(4)
    camera[:3, :3] = turned(-22, 0)
    camera[:3, 3] = 0, -0.1, 4.2
    to_eye = -camera[:3, :3].T @ [0, 0, 1]
    halfway = (LIGHT + to_eye) / np.linalg.norm(LIGHT + to_eye)
    screen = np.array([[focal, 0, width / 2, 0], [0, -focal, height / 2, 0], [0, 0, 1, 0]])
    ring = (AROUND + 1) * (ACROSS + 1)
    found = []
    for first, count, turn in ((0, ring, ring_turn), (ring, (FLOOR + 1) ** 2, np.eye(3))):
        place = np.eye(4)
        place[:3, :3] = turn
        words = [*(screen @ camera @ place).ravel(), *(turn.T @ LIGHT), *(turn.T @ halfway)]
        found.append((first, count, np.array(words)))
    return found


def textures() -> np.ndarray:
    """Bricks for the ring and squares for the floor, both with some noise."""
    y, x = np.mgrid[:TEXTURE, :TEXTURE]
    row = y // 8
    joint = (y % 8 == 0) | ((x + row % 2 * 8) % 16 == 0)
    bricks = np.where(joint[..., None], (200, 190, 175), (190, 80, 50))
    squares = np.where(((x // 16 + y // 16) % 2 == 0)[..., None], (225, 215, 190), (70, 90, 120))
    noise = np.random.default_rng(4).integers(-18, 19, (2, TEXTURE, TEXTURE, 1))
    levels = np.clip(np.stack([bricks, squares]) + noise, 0, 255).astype(np.uint32)
    return 0xFF000000 | levels[..., 2] << 16 | levels[..., 1] << 8 | levels[..., 0]


def words(numbers: np.ndarray) -> np.ndarray:
    return np.round(numbers * 2**Q16).astype(np.int32)


def run(host: Host) -> Arrays:
    corners, triangles = scene()
    count, k = len(triangles), kernels()
    source, indices = host.upload(words(corners)), host.upload(triangles.astype(np.uint16))
    screen, values = host.alloc(2 * len(corners)), host.alloc(6 * len(corners))
    for first, size, numbers in objects():
        args = [source, host.upload(words(numbers)), screen, values, first, size]
        host.launch(k["transform"], args, (32, 1), (-(-size // 32), 1))
    records, bins = host.alloc(32 * count), host.alloc(TILES * TILES * CAPACITY, np.uint16)
    counts = host.upload(np.zeros(TILES * TILES, np.uint32))
    args = [indices, screen, values, records, counts, bins, count, SIZE, SIZE, CAPACITY]
    host.launch(k["setup"], args, (32, 1), (-(-count // 32), 1))
    image, keys = host.alloc(SIZE * SIZE), host.alloc(SIZE * SIZE)
    split = 2 * AROUND * ACROSS
    args = [records, counts, bins, host.upload(textures()), image, keys, SIZE, CAPACITY, split]
    host.launch(k["tile"], args, (TILE, 4), (TILES, TILES), lds=k["tile"].lds_bytes)
    return {
        "screen": host.download(screen, 2 * len(corners), np.int32).reshape(-1, 2),
        "counts": host.download(counts, TILES * TILES).reshape(TILES, TILES),
        "image": host.download(image, SIZE * SIZE).reshape(SIZE, SIZE),
        "keys": host.download(keys, SIZE * SIZE).reshape(SIZE, SIZE),
    }


# The reference -----------------------------------------------------------------------------------


def inverse(a: np.ndarray, bits: int) -> np.ndarray:
    """1 / a, from q16.16 to q8.24 or back. `bits` are those of `a`."""
    guess = fixed.from_half(half.rcp(fixed.to_half(a, bits)), 40 - bits)
    error = (1 << Q24) - fixed.near(a * guess, Q16)
    return guess + fixed.near(guess * error, Q24)


def transformed() -> tuple[np.ndarray, np.ndarray]:
    """For each corner its place on the screen in 1/16 pixels, and its 6 values."""
    corners = words(scene()[0]).astype(np.int64)
    screen, values = [], []
    for first, count, numbers in objects():
        matrix, directions = np.split(words(numbers).astype(np.int64), [12])
        part = corners[first : first + count]
        rows = []
        for *factors, total in matrix.reshape(3, 4):
            for factor, x in zip(factors, part.T, strict=False):
                total = fixed.near(factor * x + (total << Q16), Q16)
            rows.append(total)
        near = inverse(rows[2], Q16)
        screen.append([fixed.near(fixed.near(row * near, Q24) * 16, Q16) for row in rows[:2]])
        normal = fixed.to_half(part[:, 3:6], Q16)
        light, shine = (
            np.maximum(
                half.fma(
                    normal[:, 2], z, half.fma(normal[:, 1], y, half.fma(normal[:, 0], x, 0.0))
                ),
                0,
            )
            for x, y, z in fixed.to_half(directions, Q16).reshape(2, 3)
        )
        for _ in range(3):
            shine = half.fma(shine, shine, 0.0)
        colors = [
            half.fma(shine, half.nearest(0.7), half.fma(light, half.nearest(a), half.nearest(b)))
            for a, b in ((1.0, 0.15), (0.9, 0.2), (0.7, 0.35))
        ]
        divided = [fixed.near(part[:, n] * near, Q16) for n in (6, 7)]
        divided += [fixed.near(fixed.from_half(color, Q24) * near, Q24) for color in colors]
        values.append([near, *divided])
    return np.hstack(screen).T, np.hstack(values).T


def mix(a: np.ndarray, b: np.ndarray, part: np.ndarray) -> np.ndarray:
    return a * (256 - part[..., None]) + b * part[..., None] >> 8


def bilinear(texture: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Red, green and blue at (u, v) in q16.16."""
    channels = np.stack([texture >> 8 * n & 255 for n in range(3)], -1).astype(np.int64)
    x, y = u * TEXTURE - (1 << Q16 - 1), v * TEXTURE - (1 << Q16 - 1)
    (left, along), (top, across) = ((a >> Q16, a >> 8 & 255) for a in (x, y))
    rows = [
        mix(*(channels[(top + dy) % TEXTURE, (left + dx) % TEXTURE] for dx in (0, 1)), along)
        for dy in (0, 1)
    ]
    return mix(*rows, across)


def reference() -> Arrays:
    screen, values = transformed()
    triangles, images = scene()[1], textures()
    keys = np.zeros((SIZE, SIZE), np.int64)
    image = np.full((SIZE, SIZE), BACKGROUND, np.int64)
    counts = np.zeros((TILES, TILES), np.int64)
    row, column = np.mgrid[:SIZE, :SIZE]
    for t, corners in enumerate(triangles):
        p, value = screen[corners], values[corners]
        (x1, y1), (x2, y2) = p[1] - p[0], p[2] - p[0]
        area = x1 * y2 - x2 * y1
        low, high = np.maximum(p.min(0) >> 4, 0), np.minimum(p.max(0) >> 4, SIZE - 1)
        if area <= 0 or (low > high).any():
            continue
        (left, top), (right, bottom) = low // TILE, high // TILE
        counts[top : bottom + 1, left : right + 1] += 1
        inside = np.ones((SIZE, SIZE), bool)
        for i, j in ((1, 2), (2, 0), (0, 1)):
            a, b = p[i, 1] - p[j, 1], p[j, 0] - p[i, 0]
            distance = a * (16 * column + 8 - p[i, 0]) + b * (16 * row + 8 - p[i, 1])
            inside &= distance >= (0 if a > 0 or a == 0 and b > 0 else 1)
        scale = half.rcp(fixed.to_half(area << 8, Q16))
        to1, to2 = value[1] - value[0], value[2] - value[0]
        along = fixed.near(to1 * (y2 << 12), Q24) + fixed.near(to2 * (-y1 << 12), Q24)
        across = fixed.near(to1 * (-x2 << 12), Q24) + fixed.near(to2 * (x1 << 12), Q24)
        slope_x, slope_y = (
            fixed.from_half(half.fma(fixed.to_half(a, Q16), scale, 0.0), Q24)
            for a in (along, across)
        )
        first_x, first_y = (p[0] - 8) << 12
        start = value[0] - fixed.near(slope_x * first_x, Q16) - fixed.near(slope_y * first_y, Q16)
        near, *others = (
            fixed.wrap(slope_x[n] * column + slope_y[n] * row + start[n]) for n in range(6)
        )
        key = near >> 8 << 16 | 0xFFFF - t
        visible = inside & (key > keys)
        if not visible.any():
            continue
        keys[visible] = key[visible]
        w = inverse(near[visible], Q24)
        u, v, *light = (fixed.near(a[visible] * w, Q24) for a in others)
        color = bilinear(images[int(t >= 2 * AROUND * ACROSS)], u, v)
        level = np.clip(fixed.near(color * np.stack(light, -1), Q16), 0, 255)
        image[visible] = 0xFF000000 | level[:, 2] << 16 | level[:, 1] << 8 | level[:, 0]
    return {"screen": screen, "counts": counts, "image": image, "keys": keys}
