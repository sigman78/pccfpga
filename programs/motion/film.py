"""Films in shades of gray, unpacked by kernels that launch each other. See film.pcc.

`tiles.py` has the format, and `tools/pack_film.py` packs a video. Without one, `made_up` is played.
`programs/display.py` launches the kernels.
"""

from functools import cache
from pathlib import Path

import numpy as np

from lang.kernel import CompiledKernel
from programs.motion.tiles import (
    ENTRIES,
    HEIGHT,
    TILE,
    WIDTH,
    Dictionary,
    Film,
    decode,
    encode,
    tiles_of,
    upright,
)

ABOUT = "A film in shades of gray, packed as tiles. Kernels unpack it and launch each other."
GRAY = WIDTH * HEIGHT // 4  # words of the gray image
BOOK = 2 * ENTRIES * TILE  # words of the dictionary, as it is and with x and y swapped
JOBS = 7 * 7  # words that `begin` writes for the other kernels
TILE_KERNELS = ("begin", "fill", "smooth", "blocks", "entry", "shaded")


@cache
def kernels() -> dict[str, CompiledKernel]:
    found = CompiledKernel.load_all(Path(__file__).with_suffix(".pcc"))
    return {kernel.name: kernel for kernel in found}


def book_words(book: Dictionary) -> np.ndarray:
    """The dictionary as the kernels read it: twice, and the second time with x and y swapped"""
    tiles = np.zeros((2, ENTRIES, TILE, TILE), np.uint32)
    count = len(book.entries)
    tiles[0, :count] = book.entries.reshape(-1, TILE, TILE)
    tiles[1] = tiles[0].swapaxes(1, 2)
    shifts = 4 * np.arange(TILE, dtype=np.uint32)
    return np.bitwise_or.reduce(tiles << shifts, axis=3).ravel().astype(np.uint32)


@cache
def made_up() -> Film:
    """Three seconds in which a disc and its shadow go around in front of a light"""
    y, x = np.mgrid[:HEIGHT, :WIDTH] + 0.5

    def image(n: int) -> np.ndarray:
        turn = 2 * np.pi * n / 90
        away = np.hypot(x - 160, y - 120)
        light = (300 - 1.6 * away).clip(0, 255)
        at_x, at_y = 160 + 90 * np.cos(turn), 120 + 60 * np.sin(turn)
        cover = (30.5 - np.hypot(x - at_x, y - at_y)).clip(0, 1)
        shadow = (34.5 - np.hypot(x - at_x - 14, y - at_y - 14)).clip(0, 1)
        beam = (np.sin(turn * 2 + np.arctan2(y - 120, x - 160) * 8) * 6 * (away > 125)).clip(0, 1)
        return np.maximum(light * (1 - 0.6 * shadow) * (1 - cover), beam * 255)

    tiles = np.concatenate([tiles_of(image(n)) for n in range(0, 90, 15)])
    tiles = np.rint(upright(tiles[np.ptp(tiles, 1) > 60])[0] / 17).astype(np.uint8)
    book = Dictionary(np.unique(tiles, axis=0)[:ENTRIES])
    images, before = [], None
    for n in range(90):
        images.append(encode(image(n), before, book))
        before = decode(images[-1], before, book)
    return Film(30.0, book, images)
