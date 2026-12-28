"""Pack a video in shades of gray into tiles for the board, and measure how much data that takes.

It reads the video twice: first to learn the tiles of the dictionary, and then to pack it.

python -m tools.pack_film film.mp4                          saves build/films/film.tiles
python -m tools.pack_film film.mp4 --start 90 --seconds 20
python -m tools.pack_film film.mp4 --weight 200             less data, but more errors
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import fields
from functools import partial
from multiprocessing import get_context

import numpy as np

from programs.motion.tiles import (
    ENTRIES,
    SAME,
    Dictionary,
    Film,
    Parts,
    Quality,
    decode,
    encode,
    tiles_of,
    upright,
)
from tools.video import OUT, convert, on_screen, options, prepared, shape_of

KEYS = 30  # images from one key image to the next
CLEAR = 10  # of 255. What is closer to black or white becomes that, because a video leaves noise
EVERY = 5  # images, from one that the dictionary learns from to the next
CONTRAST = 60  # of 255, in tiles for the dictionary
MOST = 300_000  # tiles to learn from


def cleaned(gray: np.ndarray) -> np.ndarray:
    return ((gray - CLEAR) * (255 / (255 - 2 * CLEAR))).clip(0, 255)


def samples(images: list[np.ndarray], shape: float | None) -> list[np.ndarray]:
    """What the dictionary learns from: the tiles with some contrast in every fifth image"""
    found = []
    for number, gray in enumerate(images):
        tiles = np.zeros((0, 64))
        if number % EVERY == 0:
            tiles = tiles_of(cleaned(on_screen(prepared(gray, shape))))
            tiles = upright(tiles[np.ptp(tiles, 1) > CONTRAST])[0]
        found.append(np.rint(tiles).astype(np.uint8))
    return found


def learned(tiles: np.ndarray, count: int, rounds: int = 8) -> Dictionary:
    """The entries that are nearest to all these tiles: each becomes the mean of the tiles that
    are nearest to it, again and again"""
    rng = np.random.default_rng(1)
    tiles = tiles[rng.permutation(len(tiles))[:MOST]].astype(np.float32)
    count = min(count, len(tiles))
    if not count:
        return Dictionary(np.zeros((1, 64), np.uint8))
    entries = tiles[:count].copy()
    for _ in range(rounds):
        squares = (entries * entries).sum(1)

        def nearest_to(first: int, entries=entries, squares=squares) -> np.ndarray:
            distance = tiles[first : first + 1024] @ entries.T
            distance *= -2
            distance += squares
            return distance.argmin(1)

        with ThreadPoolExecutor(8) as pool:
            nearest = np.concatenate(list(pool.map(nearest_to, range(0, len(tiles), 1024))))
        uses = np.bincount(nearest, minlength=count)
        sums = np.stack([np.bincount(nearest, tiles[:, n], count) for n in range(64)], 1)
        # An entry for a single tile is a waste, so it tries another one.
        others = tiles[rng.integers(0, len(tiles), count)]
        entries = np.where(uses[:, None] > 1, sums / np.maximum(uses, 1)[:, None], others)
        entries = entries.astype(np.float32)
    return Dictionary(np.rint(entries / 17).astype(np.uint8))


def pack(
    images: list[np.ndarray], book: Dictionary, quality: Quality, shape: float | None
) -> list[tuple]:
    """For each image from a key image on: its words, and how wrong it is on average and at how many
    pixels it is clearly wrong"""
    found, before = [], None
    for gray in images:
        wanted = on_screen(prepared(gray, shape))
        words = encode(cleaned(wanted), before, book, quality)
        before = decode(words, before, book)
        off = abs(before - wanted)
        found.append((words, off.mean(), (off > 64).mean()))
    return found


def report(film: Film, errors: np.ndarray) -> None:
    sizes = np.array([4 * len(words) for words in film.images])
    kinds = np.array([np.bincount(Parts.of(w).kinds, minlength=8) for w in film.images])
    keys = kinds[:, SAME] == 0
    same, black, white, flat, smooth, blocks, entry, shaded = kinds.mean(0)
    print(f"  tiles in an image, of 1200: {same:.0f} the same as before, ", end="")
    print(f"{black + white:.0f} black or white, {flat:.0f} flat, {smooth:.0f} smooth,")
    print(f"  {blocks:.0f} of blocks, {entry + shaded:.0f} of the dictionary, ", end="")
    print(f"{shaded:.0f} of these with other shades")
    book = film.book.entries.size / 2e6
    total, seconds = sizes.sum() / 1e6, len(sizes) / film.rate
    print(f"  {total + book:.2f} MB, of which {book:.2f} for the dictionary ", end="")
    print(f"and {sizes[keys].sum() / 1e6:.2f} in {keys.sum()} key images")
    second = round(film.rate)
    most = max(sizes[n : n + second].sum() for n in range(max(1, len(sizes) - second + 1)))
    print(f"  {total * 1000 / seconds:.0f} KB/s, and {most / 1000:.0f} KB in the worst second")
    print(
        f"  {sizes.mean():.0f} bytes for an image, 99% below {np.percentile(sizes, 99):.0f}, ",
        end="",
    )
    print(f"at most {sizes.max()} at {sizes.argmax() / film.rate:.1f} s")
    mean, clear = errors.T
    print(f"  wrong by {mean.mean():.2f} of 255 on average, {mean.max():.1f} at worst")
    print(f"  clearly wrong pixels: {clear.mean():.3%} on average, {clear.max():.2%} at worst")


def main() -> None:
    parser = options(__doc__)
    for each in fields(Quality):
        parser.add_argument(f"--{each.name}", type=float, default=each.default, help="see Quality")
    parser.add_argument("--entries", type=int, default=ENTRIES, help="of the dictionary")
    args = parser.parse_args()
    quality = Quality(*(getattr(args, each.name) for each in fields(Quality)))
    if not 0 < args.entries <= ENTRIES:
        parser.error(f"a dictionary has 1 to {ENTRIES} entries")
    shape = shape_of(args.shape)
    _, tiles = convert(args, partial(samples, shape=shape), KEYS)
    # In a process of its own, which has one thread for each product as those of `convert` do. With
    # more, the 8 threads of `learned` wait for each other.
    with ProcessPoolExecutor(1, get_context("spawn")) as pool:
        book = pool.submit(learned, np.concatenate(tiles), args.entries).result()
    print(f"learned {len(book.entries)} tiles")
    work = partial(pack, book=book, quality=quality, shape=shape)
    rate, found = convert(args, work, KEYS)
    film = Film(rate, book, [f[0] for f in found])
    report(film, np.array([f[1:] for f in found]))
    output = args.output or OUT / f"{args.video.stem}.tiles"
    output.parent.mkdir(parents=True, exist_ok=True)
    film.save(output)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
