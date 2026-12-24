"""Particles with mass fly around points that pull or push them, bounce off the walls and glow.

Each image takes three launches: `move` integrates several steps, `splat` adds the light of each
particle to four pixels, and `show` turns light into colors and lets it fade. All are written in the
kernel language only, in particles.pcc.

Looks at: a uniform loop with SFU.rsq inside another loop, bounces that few lanes take, and many
ATOM_ADDs that meet in the same pixels.
"""

from functools import cache
from pathlib import Path

import numpy as np

from lang.kernel import CompiledKernel
from stress import fixed, half
from stress.fixed import Q16, Q24
from stress.host import Arrays, Host

ABOUT = (
    "Moves 256 particles through the forces of a few centers, and draws them with trails. Heavy "
    "particles are slow to turn, and all of them bounce off the walls."
)
STAGE = 3
WIDTH, HEIGHT = 64, 48
COUNT, IMAGES, STEPS = 256, 3, 4
# Position in pixels, and strength: a negative one pushes away
CENTERS = np.array([(20, 18, 60), (46, 30, 45), (33, 8, -40), (9, 39, -25)], float)
GRAVITY, DRAG, BOUNCE, ROUGH = 0.01, 0.004, -0.8, 0.9
FASTEST = 4 << Q24
RIGHT, BOTTOM = WIDTH - 1 << Q16, HEIGHT - 1 << Q16


@cache
def kernels() -> dict[str, CompiledKernel]:
    found = CompiledKernel.load_all(Path(__file__).with_suffix(".pcc"))
    return {kernel.name: kernel for kernel in found}


def start() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions in q16.16, speeds in q8.24 and 1 / mass in f16. Masses are from 0.5 to 8."""
    rng = np.random.default_rng(5)
    position = rng.uniform((2, 2), (WIDTH - 2, HEIGHT - 2), (COUNT, 2))
    speed = rng.normal(0, 0.6, (COUNT, 2))
    position[:4], speed[:4] = (
        [(2, 9), (61, 9), (40, 2), (40, 45)],
        [(-3, 0), (3, 0), (0, -3), (0, 3)],
    )
    inverse_mass = (1 / np.exp2(rng.uniform(-1, 3, COUNT))).astype(np.float16)
    words = (
        np.round(a * 2.0**bits).astype(np.int32) for a, bits in ((position, Q16), (speed, Q24))
    )
    return *words, inverse_mass


def run(host: Host, images: int = IMAGES) -> Arrays:
    position, speed, inverse_mass = (host.upload(a) for a in start())
    center = host.upload((CENTERS[:, :2] * 2**Q16).astype(np.int32))
    strength = host.upload(CENTERS[:, 2].astype(np.float16))
    light = host.upload(np.zeros((HEIGHT, WIDTH, 2), np.uint32))
    image, count = host.alloc(HEIGHT * WIDTH), len(CENTERS)
    walls = [RIGHT, BOTTOM, fixed.constant(GRAVITY, Q24), fixed.constant(DRAG, Q24)]
    k = kernels()
    for _ in range(images):
        state = [position, speed, inverse_mass, center, strength, count, STEPS, *walls]
        host.launch(k["move"], state, (32, 1), (COUNT // 32, 1))
        host.launch(k["splat"], [position, speed, light, WIDTH], (32, 1), (COUNT // 32, 1))
        colors = [light, image, center, strength, count, WIDTH]
        host.launch(k["show"], colors, (8, 8), (WIDTH // 8, HEIGHT // 8))
    return {
        "image": host.download(image, HEIGHT * WIDTH).reshape(HEIGHT, WIDTH),
        "position": host.download(position, 2 * COUNT, np.int32).reshape(COUNT, 2),
        "speed": host.download(speed, 2 * COUNT, np.int32).reshape(COUNT, 2),
    }


def move(position: np.ndarray, speed: np.ndarray, inverse_mass: np.ndarray) -> None:
    """One step, in place. The columns are x and y."""
    force = np.zeros_like(position, float)
    for *center, strength in CENTERS:
        to = fixed.to_half((np.array(center) * 2**Q16).astype(np.int64) - position, Q16)
        square = half.fma(to[:, 0], to[:, 0], half.fma(to[:, 1], to[:, 1], 16.0))
        inverse = half.rsq(square)
        pull = half.fma(half.fma(strength, inverse, 0.0), inverse, 0.0)
        force = half.fma(half.fma(to, inverse[:, None], 0.0), pull[:, None], force)
    push = fixed.from_half(half.fma(force, inverse_mass[:, None], 0.0), Q24)
    speed += push - fixed.near(speed * fixed.constant(DRAG, Q24), Q24)
    speed[:, 1] += fixed.constant(GRAVITY, Q24)
    np.clip(speed, -FASTEST, FASTEST, out=speed)
    position += fixed.near(speed, Q24 - Q16)
    first, last = 1 << Q16, np.array([RIGHT, BOTTOM])
    low, high = position < first, position > last
    position[:] = np.where(low, 2 * first - position, np.where(high, 2 * last - position, position))
    back = fixed.near(speed * fixed.constant(BOUNCE, Q24), Q24)
    speed[:] = np.where(low | high, back, speed)
    rubbed = fixed.near(speed[:, 0] * fixed.constant(ROUGH, Q24), Q24)
    speed[:, 0] = np.where(high[:, 1], rubbed, speed[:, 0])


def splat(light: np.ndarray, position: np.ndarray, speed: np.ndarray) -> None:
    """Add to `light`, which has red, green and blue for each pixel."""
    square = fixed.near(speed * speed, Q24).sum(axis=1)
    heat = np.minimum(square, fixed.constant(1.2, Q24)) * 40 >> Q24
    color = np.stack([12 + heat, np.full(COUNT, 28), 60 - heat], axis=1)
    corner = position - (1 << Q16 - 1)
    (x, y), (right, lower) = (corner >> Q16).T, (corner >> 12 & 15).T
    for dy, dx in np.ndindex(2, 2):
        part = (right if dx else 16 - right) * (lower if dy else 16 - lower)
        np.add.at(light, (y + dy, x + dx), color * part[:, None] >> 4)


def show(light: np.ndarray) -> np.ndarray:
    a = fixed.to_half(light, 0)
    level = half.fma(half.fma(a, half.rcp(half.add(a, 400.0)), 0.0), 255.0, 0.0)
    level = np.minimum(fixed.from_half_near(level, 0) + [8, 8, 20], 255)
    image = 0xFF000000 | level[..., 2] << 16 | level[..., 1] << 8 | level[..., 0]
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    for center_x, center_y, strength in CENTERS:
        ring = np.maximum(abs(int(center_x) - x), abs(int(center_y) - y)) == 1
        image[ring] = 0xFF60E0FF if strength > 0 else 0xFFFF6060
    return image


def reference(images: int = IMAGES) -> Arrays:
    position, speed, inverse_mass = start()
    position, speed = position.astype(np.int64), speed.astype(np.int64)
    light = np.zeros((HEIGHT, WIDTH, 3), np.int64)
    for _ in range(images):
        for _ in range(STEPS):
            move(position, speed, inverse_mass.astype(float))
        splat(light, position, speed)
        image = show(light)
        light = np.minimum(light * 7 >> 3, 40000)
    return {"image": image, "position": position, "speed": speed}
