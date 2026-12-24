"""The spectrum of a sound over time: Fourier transforms of 256 points in f16, and what they show.

It is written in the kernel language only, in fft.pcc.

Looks at: long chains of f16 between loads and stores in LDS, whose strides change with each pass,
barriers, factors from a table, and a search through bytes.
"""

from functools import cache
from pathlib import Path

import numpy as np

from lang.kernel import CompiledKernel
from stress import half
from stress.host import Arrays, Host

ABOUT = "Finds the frequencies in a sound, with 32 Fourier transforms of 256 samples."
SIZE, THREADS, PIECES = 256, 64, 32
HOP = SIZE // 2


@cache
def kernel(name: str) -> CompiledKernel:
    return CompiledKernel.load(Path(__file__).with_suffix(".pcc"), name)


@cache
def samples() -> np.ndarray:
    """A tone that rises, a steady one that is softer, and noise. It is silent at the start."""
    n = np.arange(HOP * (PIECES + 1))
    rising = np.sin(2 * np.pi * (10 + 40 * n / n.size) * n / SIZE)
    steady = np.sin(2 * np.pi * 100 * n / SIZE)
    noise = np.random.default_rng(4).uniform(-1, 1, n.size)
    sound = 0.8 * rising + 0.1 * steady + 0.02 * noise
    return np.where(n < 2 * HOP, 0, np.rint(32767 * sound)).astype("<i2")


@cache
def turns() -> np.ndarray:
    """exp(-2 pi i n / SIZE) as pairs of f16."""
    angle = -2 * np.pi * np.arange(SIZE) / SIZE
    # Without the rounding errors of float64 around 0
    return half.nearest(np.round(np.stack([np.cos(angle), np.sin(angle)]), 12))


def packed(pair: np.ndarray) -> np.ndarray:
    low, high = pair.astype(np.float16).view(np.uint16).astype(np.uint32)
    return low | high << 16


def run(host: Host) -> Arrays:
    levels, found = host.alloc(PIECES * HOP, np.uint8), host.alloc(PIECES)
    spectrum = kernel("spectrum")
    sources = [host.upload(samples()), host.upload(packed(turns())), levels]
    host.launch(spectrum, sources, (THREADS, 1), (PIECES // 2, 1), lds=spectrum.lds_bytes)
    host.launch(kernel("loudest"), [levels, found], (PIECES // 2, 1), (2, 1))
    return {
        "levels": host.download(levels, PIECES * HOP, np.uint8),
        "found": host.download(found, PIECES),
    }


def times(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The product of complex numbers, with the real parts in the first row."""
    return np.stack(
        [
            half.fma(a[0], b[0], -half.nearest(a[1] * b[1])),
            half.fma(a[0], b[1], half.nearest(a[1] * b[0])),
        ]
    )


def transform(points: np.ndarray) -> np.ndarray:
    """The transforms of all rows of points[0] + i points[1], with the rounding of the kernel."""
    first = np.arange(SIZE // 4)
    for bits in range(0, 8, 2):
        place = first % (1 << bits)
        a, b, c, d = (
            times(points[..., first + 64 * n], turns()[:, None, n * place << 6 - bits])
            for n in range(4)
        )
        a = points[..., first]
        even, odd = half.add(a, c), half.add(b, d)
        even_less, odd_less = half.add(a, -c), half.add(b, -d)
        crossed = np.stack([odd_less[1], -odd_less[0]])  # times -i
        to = (first - place) * 4 + place
        points = np.empty_like(points)
        points[..., to] = half.add(even, odd)
        points[..., to + (1 << bits)] = half.add(even_less, crossed)
        points[..., to + (2 << bits)] = half.add(even, -odd)
        points[..., to + (3 << bits)] = half.add(even_less, -crossed)
    return points


def windowed() -> np.ndarray:
    """The samples of all pieces, those with even numbers as real parts."""
    window = half.fma(turns()[0], -0.5, 0.5)
    places = HOP * np.arange(PIECES)[:, None] + np.arange(SIZE)
    pieces = half.nearest(half.nearest(samples()[places].astype(float)) * 2.0**-16)
    pieces = half.nearest(pieces * window)
    return np.stack([pieces[0::2], pieces[1::2]])


def powers() -> np.ndarray:
    """4 times the power of each frequency, for each piece."""
    points = transform(windowed())
    a, b = points[..., :HOP], points[..., -np.arange(HOP) % SIZE]
    parts = [(half.add(a[0], b[0]), half.add(a[1], -b[1]))]
    parts += [(half.add(a[1], b[1]), half.add(a[0], -b[0]))]
    found = [half.fma(x, x, half.nearest(y * y)) for x, y in parts]
    return np.stack(found, axis=1).reshape(PIECES, HOP)


def reference() -> Arrays:
    levels = (powers().astype(np.float16).view(np.uint16) >> 7).astype(np.uint8)
    rest = levels[:, 1:].astype(np.uint32)
    best = rest.max(axis=1)
    place = np.where(best > 0, rest.argmax(axis=1) + 1, 0)
    close = (rest + 32 > best[:, None]).sum(axis=1)
    found = (place | best << 8 | close << 16).astype(np.uint32)
    return {"levels": levels.ravel(), "found": found}
