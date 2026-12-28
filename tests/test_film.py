"""The program film: its kernels against the reference for the format, `decode` in tiles.py."""

import numpy as np
import pytest

from host.launch import Host, TableKernel
from programs.display import Simulated, draw_film
from programs.motion import film
from programs.motion.tiles import (
    HEIGHT,
    TILES,
    TURNS,
    WIDTH,
    Dictionary,
    Film,
    Parts,
    decode,
    encode,
    image_of,
    upright,
)
from shader.unit import Layout
from sim.core import LaunchEntry

OPAQUE = 0xFF000000


def unpacked(words: np.ndarray, before: np.ndarray, book: Dictionary, seed=None) -> np.ndarray:
    """The gray image after the kernels. Every access must stay inside of its own array."""
    host, kernels = Host(check_arrays=True, seed=seed), film.kernels().values()
    gray = host.upload(before.astype(np.uint8))
    jobs = host.alloc(film.JOBS)
    arguments = host.upload([host.upload(words), gray, host.upload(film.book_words(book)), jobs])
    table = [TableKernel(k, k.size, len(k.arguments), k.lds_bytes) for k in kernels]
    host.work(table, [LaunchEntry(0, (1, 1), arguments)])
    return host.download(gray, HEIGHT * WIDTH, np.uint8).reshape(HEIGHT, WIDTH)


def noise(seed: int) -> tuple[np.ndarray, Dictionary]:
    """An image with tiles of all kinds in no order, and a dictionary for some of them, turned in
    all 8 ways"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:8, :8]
    entries = rng.integers(0, 9, (50, 64)) + (x * 0.7 + y * 0.3).astype(int).ravel()
    book = Dictionary(upright(entries)[0].astype(np.uint8))
    tiles = []
    for _ in range(TILES):
        tile = book.entries[rng.integers(50)][TURNS[rng.integers(8)]].reshape(8, 8) * 17.0
        slope = 100 + rng.uniform(-6, 6) * (x - 3.5) + rng.uniform(-6, 6) * (y - 3.5)
        blocks = np.kron(rng.integers(0, 2, (2, 2)), np.ones((4, 4))) * rng.integers(0, 256, (8, 8))
        shade = rng.integers(0, 256)
        kinds = [0 * tile, 0 * tile + 255, 0 * tile + shade, slope, blocks, tile, 51 + tile * 0.6]
        tiles.append(kinds[rng.integers(7)])
    return image_of(np.array(tiles).reshape(TILES, 64)), book


@pytest.mark.parametrize("seed", range(3))
def test_tiles_of_all_kinds(seed):
    image, book = noise(seed)
    before = np.random.default_rng(seed).integers(0, 256, (HEIGHT, WIDTH))
    before[40:120] = image[40:120]  # Those stay, so there are long steps between the others.
    words = encode(image, before, book)
    assert np.bincount(Parts.of(words).kinds, minlength=8).min() > 20
    assert (unpacked(words, before, book, seed) == decode(words, before, book)).all()


def test_all_turns_are_right():
    image, book = noise(9)
    parts = Parts.of(encode(image, book=book))
    assert len(set(parts.entries >> 13)) == len(set(parts.others >> 13)) == 8


def test_a_tile_that_is_there_twice():
    """The steps between these are too long. The simulator finds two warps that write one tile."""
    before = np.zeros((TILES, 64))
    after = before.copy()
    after[[3, 400, 401, 900]] = [[50], [60], [70], [80]]
    words = encode(image_of(after), image_of(before))
    assert len(Parts.of(words).flats) > 4
    assert (unpacked(words, image_of(before), film.made_up().book) == image_of(after)).all()


@pytest.mark.parametrize("words", [np.zeros(4, np.uint32), encode(np.zeros((HEIGHT, WIDTH)))])
def test_an_image_with_no_tile_or_one_kind(words):
    before = np.full((HEIGHT, WIDTH), 9)
    assert (unpacked(words, before, film.made_up().book) == decode(words, before)).all()


class Machine(Simulated):
    """Every image is seen after the same time."""

    def __init__(self, rate: float):
        super().__init__()
        self.rate = rate


@pytest.mark.parametrize("rate, numbers", [(30, [0, 1]), (0.8, [0, 37, 75, 22])])
def test_the_film_on_the_display(rate, numbers):
    """Images that are late are unpacked and not shown. After the end, the film starts again."""
    made, machine = film.made_up(), Machine(rate)
    images, before = [], None
    for words in made.images:
        before = decode(words, before, made.book)
        images.append(before.astype(np.uint32) * 0x010101 | OPAQUE)
    drawing = draw_film(machine, Layout(WIDTH, HEIGHT).buffers)
    for number, (buffer, _) in zip(numbers, drawing, strict=False):
        assert (np.array(machine.image(buffer)) == images[number].ravel()).all()


def test_a_film_that_is_too_slow_says_so():
    made = film.made_up()
    drawing = draw_film(
        Simulated(), Layout(WIDTH, HEIGHT).buffers, Film(1.0, made.book, made.images)
    )
    next(drawing)
    with pytest.raises(ValueError, match="more images"):
        next(drawing)


def test_what_to_unpack_for_an_image():
    made = film.made_up()
    twice = Film(30, made.book, [*made.images[:40], made.images[0], *made.images[1:40]])
    assert twice.steps(-1, 3) == range(4)
    assert twice.steps(3, 5) == range(4, 6)
    assert twice.steps(3, 45) == range(40, 46)
    assert twice.steps(50, 45) == range(40, 46)
