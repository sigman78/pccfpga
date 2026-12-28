"""Films of tiles: what is packed comes back, and every tile can be found on its own"""

import numpy as np
import pytest

from programs.motion.tiles import (
    BLACK,
    BLOCKS,
    ENTRY,
    FLAT,
    HEAD,
    HEIGHT,
    SAME,
    SHADED,
    SMOOTH,
    TILES,
    TURNS,
    WHITE,
    WIDTH,
    Dictionary,
    Film,
    Parts,
    Quality,
    between,
    blend,
    decode,
    encode,
    image_of,
    shaded,
    tiles_of,
    upright,
)

Y, X = np.mgrid[:HEIGHT, :WIDTH] + 0.5


def disc(x: float, y: float, radius: float) -> np.ndarray:
    return (radius - np.hypot(X - x, Y - y) + 0.5).clip(0, 1) * 255


def book_of(image: np.ndarray, every: int = 1) -> Dictionary:
    """A dictionary with the tiles of an image"""
    return Dictionary(np.rint(upright(tiles_of(image))[0][::every] / 17).astype(np.uint8))


def kinds(words: np.ndarray) -> list[int]:
    return np.bincount(Parts.of(words).kinds, minlength=8).tolist()


def test_the_shades_of_a_block_are_exact():
    for low in range(16):
        for high in range(low, 16):
            thirds = np.arange(4)
            assert (blend(low, high, thirds) == (low * 3 + (high - low) * thirds) * 17 // 3).all()


def test_corners_that_are_equal_make_a_flat_tile():
    shades = np.arange(256)
    assert (between(np.repeat(shades[:, None], 4, 1)) == shades[:, None]).all()


def test_the_shades_of_an_entry_are_exact():
    entry = np.arange(16)
    for low in range(16):
        for high in range(low, 16):
            exact = (low * 15 + (high - low) * entry) * 17 / 15
            assert abs(shaded(low, high, entry) - exact).max() <= 0.61
    assert (shaded(0, 15, entry) == entry * 17).all()
    assert (15 * 15) * 290 + 128 < 1 << 16


# An edge that no other kind can show, with a different direction in each corner of the screen
SLOPE = (abs(X - 160) + abs(Y - 120) * 0.5) * 16 % 256 // 17 * 17
PLACES = TILES // 4


@pytest.mark.parametrize(
    "image, kind, words, most",
    [
        (np.zeros((HEIGHT, WIDTH)), BLACK, 0, 0),
        (np.full((HEIGHT, WIDTH), 255.0), WHITE, 0, 0),
        (np.full((HEIGHT, WIDTH), 77.0), FLAT, 300, 0),
        (X * 0.5 + Y * 0.4, SMOOTH, 1200, 1.2),
        # Black and white in every block, with 75 words for the starts
        (((X + Y) % 2 > 0.5) * 255.0, BLOCKS, 75 + 1200 + 4800, 0),
    ],
)
def test_each_kind(image, kind, words, most):
    packed = encode(image)
    assert kinds(packed)[kind] == TILES
    assert len(packed) == HEAD + PLACES + words
    assert abs(decode(packed) - image).max() <= most


def test_tiles_of_the_dictionary_come_back_in_every_direction():
    book = book_of(SLOPE)
    packed = encode(SLOPE, book=book)
    assert kinds(packed)[ENTRY] == TILES
    assert len(packed) == HEAD + PLACES + TILES // 2
    assert len(set(Parts.of(packed).entries >> 13)) == 4  # what this image has
    assert (decode(packed, book=book) == SLOPE).all()


def test_the_turns_are_what_the_format_says():
    entry = np.arange(64)
    square = entry.reshape(8, 8)
    for turn in range(8):
        # In the order of the bits, and that is what a kernel has to undo for a pixel
        seen = square[:, ::-1] if turn & 1 else square
        seen = seen[::-1] if turn & 2 else seen
        seen = seen.T if turn & 4 else seen
        assert (entry[TURNS[turn]] == seen.ravel()).all()


def test_all_turns_of_a_tile_need_one_entry():
    rng = np.random.default_rng(1)
    tile = rng.random(64) * 40 + np.tile(np.arange(8), 8) * 20 + np.repeat(np.arange(8), 8) * 7
    turned = tile[TURNS]
    same, turns = upright(turned)
    assert (same == tile).all()
    assert turns.tolist() == list(range(8))


def test_an_entry_with_other_shades():
    book = book_of(SLOPE)
    other = 51 + SLOPE * (204 - 51) / 255
    packed = encode(other, book=book)
    assert kinds(packed)[SHADED] > TILES * 0.9
    assert abs(decode(packed, book=book) - other).mean() < 1


def test_an_image_with_all_kinds():
    first = disc(100, 90, 60)
    book = book_of(first)
    second = np.maximum(disc(104, 90, 60), (X - 200).clip(0, 119) * (Y > 100))
    second[200:208, :160] = 90
    second[208:216, :160] = 255
    second[216:224, :160] = 51 + first[80:88, :160] * 0.6  # its edge, with other shades
    second[120:128, :40] = first[80:88, 30:70]
    second[136:144, 80:120] = ((X + Y) % 2 > 0.5)[:8, :40] * 255
    before = decode(encode(first, book=book), book=book)
    before[232:] = 200  # to become black
    packed = encode(second, before, book)
    assert all(kinds(packed))
    after = decode(packed, before, book)
    assert abs(after - second).max() <= 90
    assert abs(after - second).mean() < 1.5


def test_tiles_far_from_each_other_are_found():
    """A step of 7 bits is too short for them, so some are there twice."""
    rng = np.random.default_rng(3)
    for count in (1, 2, 3, 5, 9, 40, 300):
        where = np.sort(rng.choice(TILES, count, replace=False))
        tiles = np.zeros((TILES, 64))
        tiles[where] = rng.integers(1, 255, (count, 1))
        black = np.zeros((HEIGHT, WIDTH), np.uint8)
        packed = encode(image_of(tiles), black)
        parts = Parts.of(packed)
        assert np.unique(parts.places[FLAT]).tolist() == where.tolist()
        assert len(parts.places[FLAT]) <= 4 * count
        assert (decode(packed, black) == image_of(tiles)).all()


def test_the_starts_say_how_many_patterns_come_before():
    parts = Parts.of(encode(disc(160, 120, 100)))
    assert len(parts.places[BLOCKS]) > 50
    used = (parts.heads & 15) != parts.heads >> 4
    before = np.concatenate([[0], np.cumsum(used.reshape(-1, 4).sum(1))])
    assert parts.starts.tolist() == before[:-1:8].tolist()
    assert before[-1] == len(parts.patterns)


@pytest.mark.parametrize("seed", range(4))
def test_noise_comes_back_as_well_as_it_can(seed):
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, (HEIGHT, WIDTH)).astype(float)
    image[: rng.integers(1, 200)] = 0
    before = rng.integers(0, 256, (HEIGHT, WIDTH))
    after = decode(encode(image, before), before)
    assert np.sqrt(((after - image) ** 2).mean()) < 40


def test_errors_do_not_add_up():
    """A slow fade, whose steps are all too small to be seen"""
    quality, before = Quality(), None
    for level in np.arange(0, 100, 0.7):
        image = np.full((HEIGHT, WIDTH), level)
        before = decode(encode(image, before), before)
        assert abs(before - image).max() <= quality.shift
    assert SAME == 0  # so words of zeros change nothing


def test_an_image_that_needs_another_one_says_so():
    image = disc(100, 100, 50)
    packed = encode(image, decode(encode(image)))
    assert kinds(packed)[SAME] > 1000
    with pytest.raises(ValueError, match="needs the one before"):
        decode(packed)
    with pytest.raises(ValueError, match="words"):
        decode(packed[:-1], image)
    with pytest.raises(ValueError, match="at least 4 words"):
        decode(packed[:2], image)


def test_a_film_is_the_same_after_saving(tmp_path):
    book = book_of(SLOPE)
    first = encode(disc(100, 100, 50), book=book)
    second = encode(disc(110, 100, 50), decode(first, book=book), book)
    Film(29.97, book, [first, second]).save(tmp_path / "film")
    film = Film.load(tmp_path / "film")
    assert film.rate == 29.97
    assert (film.book.entries == book.entries).all()
    assert [film.is_key(0), film.is_key(1)] == [True, False]
    assert all((a == b).all() for a, b in zip(film.images, (first, second), strict=True))


def test_tiles_are_in_the_order_of_reading():
    numbers = (Y // 8 * 40 + X // 8).astype(int)
    assert (tiles_of(numbers) == np.arange(TILES)[:, None]).all()
