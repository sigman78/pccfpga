"""A film in shades of gray, packed so that every tile can be unpacked on its own.

`encode` packs an image and `decode` is the reference for unpacking it. `tools/pack_film.py` packs
a video, and `tools/play_film.py` plays the result on the PC.

An image has 40 x 30 tiles of 8 x 8 pixels. Only those that change are in it, each as one of these:

BLACK, WHITE  nothing more to say
FLAT          one shade of 8 bits
SMOOTH        4 shades of 8 bits at the corners of the tile, and what lies between them
BLOCKS        4 blocks of 4 x 4 pixels. Each has two shades of 4 bits. If they differ, the block
              also has a pattern: 2 bits for each pixel, which say how far it is from the first
              shade to the second one, in thirds.
ENTRY         a tile of the dictionary, turned in one of 8 ways: 13 bits for its number, and then
              1 bit each to mirror it from left to right, to mirror it from top to bottom, and to
              swap x and y after that
SHADED        the same, with 2 shades of 4 bits that take the place of black and white

The dictionary belongs to the film. It has up to 8192 tiles with 4 bits for each pixel, which makes
one word for each row.

The words of an image have 32 bits. They are in this order, where parts of a word count from bit 0
on, and each line starts with a new word:

4 words   how many tiles there are of each kind, in the order above, and how many patterns: 16 bits
n / 4     for each kind, where its tiles are. A word is for 4 tiles: 11 bits for the first one, and
          3 x 7 bits for the steps from each to the next. Where a step would be
          too long, the same tile is there again, with a step of 0.
n / 16    for every 8 tiles of BLOCKS, the number of patterns before them: 16 bits each
n         for each tile of BLOCKS, the shades of its blocks: 2 x 4 bits each
          the corners of the smooth tiles: 4 x 8 bits
          the patterns
n / 2     what ENTRY tiles are: 16 bits each
n / 2     what SHADED tiles are: 16 bits each
n / 4     the shades of SHADED tiles: 2 x 4 bits
n / 4     the shades of the flat tiles: 8 bits

So the tile number n of a kind is found with a few reads, whatever the others are. A key image has
all tiles, so a film can start there.
"""

from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate
from pathlib import Path

import numpy as np

WIDTH, HEIGHT, TILE, BLOCK = 320, 240, 8, 4
ACROSS, DOWN = WIDTH // TILE, HEIGHT // TILE
TILES = ACROSS * DOWN
SAME, BLACK, WHITE, FLAT, SMOOTH, BLOCKS, ENTRY, SHADED = range(8)
GROUP = 8  # tiles of BLOCKS that share the number of the patterns before them
HEAD = 4  # words
PLACES, STEP = 4, 7  # tiles in a word that says where they are, and the bits of a step
ENTRIES = 1 << 13
MAGIC = b"TILES2\0\0"

_AT = 2 * np.arange(TILE) + 1  # of the middle of a pixel, in 16ths of a tile
CORNERS = np.stack(
    [np.outer(down, across).ravel() for down in (16 - _AT, _AT) for across in (16 - _AT, _AT)]
)  # the share of each corner in each pixel, in 256ths
_FIT = np.linalg.pinv(CORNERS / 256)


def _turns() -> np.ndarray:
    """For each way to turn a tile, which pixel of the dictionary each of its pixels shows"""
    y, x = np.divmod(np.arange(TILE * TILE), TILE)
    turns = []
    for turn in range(8):
        across, down = (y, x) if turn & 4 else (x, y)
        across = 7 - across if turn & 1 else across
        down = 7 - down if turn & 2 else down
        turns.append(down * TILE + across)
    return np.stack(turns)


TURNS = _turns()
_BACK = np.argsort(TURNS, axis=1)


@dataclass(frozen=True)
class Quality:
    """What the packing gives up for less data"""

    weight: float = 60  # the squared error, summed over a tile, that is worth one bit
    soft: float = 160  # tiles with less contrast than this get more bits: errors are seen there
    same: float = 2  # the squared error of a pixel at which a tile stays as it is
    shift: float = 0.7  # of a whole tile that stays the same, because an edge around it is seen


@dataclass(frozen=True)
class Dictionary:
    entries: np.ndarray  # 64 pixels each, from 0 to 15

    @cached_property
    def shades(self) -> np.ndarray:
        return self.entries.astype(np.float32) * 17

    @cached_property
    def squares(self) -> np.ndarray:
        return (self.shades**2).sum(1)

    @cached_property
    def spread(self) -> np.ndarray:
        """How far the pixels of each are from their mean, squared"""
        return np.maximum(self.squares - self.shades.mean(1) ** 2 * TILE * TILE, 1)


NOTHING = Dictionary(np.zeros((1, TILE * TILE), np.uint8))


def tiles_of(image: np.ndarray) -> np.ndarray:
    """The 64 pixels of each tile, row by row"""
    return image.reshape(DOWN, TILE, ACROSS, TILE).swapaxes(1, 2).reshape(TILES, TILE * TILE)


def image_of(tiles: np.ndarray) -> np.ndarray:
    return tiles.reshape(DOWN, ACROSS, TILE, TILE).swapaxes(1, 2).reshape(HEIGHT, WIDTH)


def blocks_of(tiles: np.ndarray) -> np.ndarray:
    """The 16 pixels of each of the 4 blocks of each tile"""
    parts = tiles.reshape(-1, 2, BLOCK, 2, BLOCK).swapaxes(2, 3)
    return parts.reshape(-1, 4, BLOCK * BLOCK)


def from_blocks(blocks: np.ndarray) -> np.ndarray:
    return blocks.reshape(-1, 2, 2, BLOCK, BLOCK).swapaxes(2, 3).reshape(-1, TILE * TILE)


def blend(low: np.ndarray, high: np.ndarray, thirds: np.ndarray) -> np.ndarray:
    """The shade of a pixel in a block. `>> 8` is right for all 46 sums: 1451 is 256 * 17 / 3."""
    return (low * 3 + (high - low) * thirds) * 1451 >> 8


def shaded(low: np.ndarray, high: np.ndarray, entry: np.ndarray) -> np.ndarray:
    """A pixel of the dictionary with other shades than black and white, for low <= high. It is
    never wrong by a whole shade, and all numbers stay below 65536. 290 is 256 * 17 / 15."""
    return (low * 15 + (high - low) * entry) * 290 + 128 >> 8


def between(corners: np.ndarray) -> np.ndarray:
    """The pixels of smooth tiles"""
    return corners @ CORNERS + 128 >> 8


def _pattern(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The best two shades found for each block, from 0 to 15, and the thirds of its pixels"""
    count = len(blocks)
    low, high = blocks.min(1) / 17, blocks.max(1) / 17
    best = np.full(count, np.inf)
    kept = [np.zeros(count, int), np.zeros(count, int), np.zeros((count, 16), int)]
    for _ in range(3):
        a, b = np.rint(low).clip(0, 15).astype(int), np.rint(high).clip(0, 15).astype(int)
        a, b = np.minimum(a, b), np.maximum(a, b)
        wide = np.maximum(b - a, 1)[:, None]
        thirds = np.rint((blocks / 17 - a[:, None]) * 3 / wide).clip(0, 3).astype(int)
        error = ((blend(a[:, None], b[:, None], thirds) - blocks) ** 2).sum(1)
        better = error < best
        best = np.where(better, error, best)
        for old, new in zip(kept, (a, b, thirds), strict=True):
            old[better] = new[better]
        # The two shades that fit these thirds best
        t = thirds / 3
        aa, ab, bb = ((1 - t) ** 2).sum(1), (t * (1 - t)).sum(1), (t * t).sum(1)
        ax, bx = ((1 - t) * blocks).sum(1) / 17, (t * blocks).sum(1) / 17
        size = aa * bb - ab * ab
        fine = size > 1e-6
        size = np.where(fine, size, 1)
        low = np.where(fine, (ax * bb - bx * ab) / size, a)
        high = np.where(fine, (bx * aa - ax * ab) / size, b)
    return kept[0], kept[1], kept[2]


def _packed(values: np.ndarray, bits: int) -> np.ndarray:
    """Numbers of a few bits each in words, the first one in the lowest bits"""
    each = 32 // bits
    values = np.concatenate([values, np.zeros(-len(values) % each, int)]).astype(np.uint32)
    shifts = np.arange(each, dtype=np.uint32) * bits
    return np.bitwise_or.reduce(values.reshape(-1, each) << shifts, axis=1).astype(np.uint32)


def _unpacked(words: np.ndarray, bits: int, count: int) -> np.ndarray:
    shifts = np.arange(32 // bits, dtype=np.uint32) * bits
    return (words[:, None] >> shifts & (1 << bits) - 1).ravel()[:count].astype(int)


def upright(tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The tiles, turned so that they get brighter to the right and, less so, downwards, and the
    turn that brings each back. So the dictionary needs only one of 8 such tiles."""
    at = np.arange(TILE) - (TILE - 1) / 2
    across, down = tiles @ np.tile(at, TILE), tiles @ np.repeat(at, TILE)
    swap = abs(down) > abs(across)
    first, second = np.where(swap, down, across), np.where(swap, across, down)
    turns = (first < 0) | (second < 0) << 1 | swap << 2
    return np.take_along_axis(tiles, _BACK[turns], 1), turns


def _places(tiles: np.ndarray) -> tuple[list[int], list[int]]:
    """Which of these tiles to pack, some of them twice, and the words that say where they are"""
    order: list[int] = []
    words = []
    where = tiles.tolist()
    n = 0
    while n < len(where):
        word = where[n]
        order.append(n)
        for slot in range(PLACES - 1):
            if n + 1 == len(where):
                break
            step = where[n + 1] - where[n]
            if step >> STEP:
                step = 0
            else:
                n += 1
            order.append(n)
            word |= step << 11 + STEP * slot
        words.append(word)
        n += 1
    return order, words


def _places_of(words: np.ndarray, count: int) -> np.ndarray:
    words = words.astype(int)
    steps = [words >> 11 + STEP * slot & (1 << STEP) - 1 for slot in range(PLACES - 1)]
    return np.cumsum([words & 2047, *steps], axis=0).T.ravel()[:count]


@dataclass(frozen=True)
class _Choices:
    """Every way to pack some tiles: the pixels, the bits, and the numbers to store"""

    pixels: np.ndarray  # for each kind from BLACK on
    bits: np.ndarray
    shades: np.ndarray
    corners: np.ndarray
    low: np.ndarray  # of the blocks
    high: np.ndarray
    thirds: np.ndarray
    entry: np.ndarray
    other: np.ndarray  # the entry for SHADED
    ends: np.ndarray  # its shades

    @classmethod
    def of(cls, wanted: np.ndarray, book: Dictionary, weight: np.ndarray) -> "_Choices":
        count = len(wanted)
        mean = wanted.mean(1)
        shades = np.rint(mean).astype(int)
        corners = np.rint(wanted @ _FIT).clip(0, 255).astype(int)

        blocks = blocks_of(wanted).reshape(-1, BLOCK * BLOCK)
        low, high, thirds = _pattern(blocks)
        plain = np.rint(blocks.mean(1) / 17).astype(int)
        error = ((blend(low[:, None], high[:, None], thirds) - blocks) ** 2).sum(1)
        even = ((plain[:, None] * 17 - blocks) ** 2).sum(1) <= error + 32 * np.repeat(weight, 4)
        low, high = np.where(even, plain, low), np.where(even, plain, high)
        thirds[low == high] = 0
        patterns = (low != high).reshape(-1, 4).sum(1)

        turned, turns = upright(wanted)
        turned = turned.astype(np.float32)
        entry = (book.squares - 2 * (turned @ book.shades.T)).argmin(1)
        # The entry that fits best after its shades are moved, and never one that is turned around
        middle = turned.mean(1)
        alike = (turned - middle[:, None]) @ book.shades.T
        other = (alike * abs(alike) / book.spread).argmax(1)
        slope = np.maximum(alike[np.arange(count), other] / book.spread[other], 0)
        least = middle - slope * book.shades[other].mean(1)
        ends = np.rint(np.stack([least, least + slope * 255], 1) / 17).clip(0, 15).astype(int)

        def seen(entries: np.ndarray) -> np.ndarray:
            return np.take_along_axis(book.entries[entries], TURNS[turns], 1).astype(int)

        pixels = np.stack(
            [
                np.zeros_like(wanted, int),
                np.full_like(wanted, 255, int),
                np.repeat(shades[:, None], TILE * TILE, 1),
                between(corners),
                from_blocks(blend(low[:, None], high[:, None], thirds)),
                seen(entry) * 17,
                shaded(ends[:, :1], ends[:, 1:], seen(other)),
            ]
        )
        bits = np.array([0, 0, 8, 32, 34, 16, 24])[:, None].repeat(count, 1) + 8
        bits[BLOCKS - BLACK] += 32 * patterns
        turns = turns << 13
        return cls(
            pixels, bits, shades, corners, low, high, thirds, entry | turns, other | turns, ends
        )


def encode(
    image: np.ndarray,
    before: np.ndarray | None = None,
    book: Dictionary = NOTHING,
    quality: Quality = Quality(),
) -> np.ndarray:
    """The words of an image. `before` is the image before it as `decode` gives it, or None for a
    key image. Every tile becomes what is best by its squared error and its bits."""
    wanted = tiles_of(image.astype(float))
    changed = np.arange(TILES)
    if before is not None:
        off = tiles_of(before) - wanted
        moved = abs(off.mean(1))
        error = (off**2).sum(1)
        changed = np.flatnonzero((error > quality.same * TILE * TILE) | (moved > quality.shift))
        wanted = wanted[changed]
    weight = quality.weight * (np.ptp(wanted, 1) / quality.soft).clip(0.03, 1)
    choices = _Choices.of(wanted, book, weight)
    off = choices.pixels - wanted
    costs = (off**2).sum(2) + weight * choices.bits
    best = costs.argmin(0)
    kinds = best + BLACK
    if before is not None:
        each = np.arange(len(changed))
        shift = np.maximum(quality.shift, abs(off[best, each].mean(1)))
        stays = (error[changed] <= costs[best, each]) & (moved[changed] <= shift)
        kinds[stays] = SAME

    chosen, places = {}, []
    for kind in range(BLACK, SHADED + 1):
        those = np.flatnonzero(kinds == kind)
        order, words = _places(changed[those])
        chosen[kind] = those[order]
        places += words
    four = (chosen[BLOCKS][:, None] * 4 + np.arange(4)).ravel()
    low, high = choices.low[four], choices.high[four]
    used = low != high
    starts = np.cumsum([0, *used.reshape(-1, 4).sum(1)])[:-1:GROUP]
    counts = [*(len(chosen[kind]) for kind in chosen), int(used.sum())]
    ends = choices.ends[chosen[SHADED]]
    return np.concatenate(
        [
            _packed(np.array(counts), 16),
            np.array(places, np.uint32),
            _packed(starts, 16),
            _packed(low | high << 4, 8),
            _packed(choices.corners[chosen[SMOOTH]].ravel(), 8),
            _packed(choices.thirds[four][used].ravel(), 2),
            _packed(choices.entry[chosen[ENTRY]], 16),
            _packed(choices.other[chosen[SHADED]], 16),
            _packed(ends[:, 0] | ends[:, 1] << 4, 8),
            _packed(choices.shades[chosen[FLAT]], 8),
        ]
    )


@dataclass(frozen=True)
class Parts:
    """What is in the words of an image"""

    places: list[np.ndarray]  # the tiles of each kind, with none for SAME
    starts: np.ndarray
    heads: np.ndarray
    corners: np.ndarray
    patterns: np.ndarray
    entries: np.ndarray
    others: np.ndarray
    ends: np.ndarray
    flats: np.ndarray

    @classmethod
    def of(cls, words: np.ndarray) -> "Parts":
        if len(words) < HEAD:
            raise ValueError(f"an image has at least {HEAD} words, not {len(words)}")
        *counts, patterns = _unpacked(words[:HEAD], 16, 8).tolist()
        _, _, flat, smooth, blocks, entry, other = counts
        groups = -(-blocks // GROUP)
        sizes = [-(-count // PLACES) for count in counts]
        sizes += [-(-groups // 2), blocks, smooth, patterns]
        sizes += [-(-entry // 2), -(-other // 2), -(-other // 4), -(-flat // 4)]
        ends = list(accumulate(sizes, initial=HEAD))
        if ends[-1] != len(words):
            raise ValueError(f"an image of {ends[-1]} words has {len(words)}")
        parts = [words[a:b] for a, b in zip(ends[:-1], ends[1:], strict=True)]
        places = [_places_of(part, n) for part, n in zip(parts[:7], counts, strict=True)]
        return cls(
            [np.zeros(0, int), *places],
            _unpacked(parts[7], 16, groups),
            _unpacked(parts[8], 8, 4 * blocks),
            _unpacked(parts[9], 8, 4 * smooth).reshape(-1, 4),
            _unpacked(parts[10], 2, 16 * patterns).reshape(-1, 16),
            _unpacked(parts[11], 16, entry),
            _unpacked(parts[12], 16, other),
            _unpacked(parts[13], 8, other),
            _unpacked(parts[14], 8, flat),
        )

    @property
    def kinds(self) -> np.ndarray:
        """The kind of each of the 1200 tiles"""
        kinds = np.full(TILES, SAME)
        for kind, places in enumerate(self.places):
            kinds[places] = kind
        return kinds


def decode(
    words: np.ndarray, before: np.ndarray | None = None, book: Dictionary = NOTHING
) -> np.ndarray:
    """The image, with shades from 0 to 255"""
    parts = Parts.of(words)
    if before is None:
        if (parts.kinds == SAME).any():
            raise ValueError("this image needs the one before it")
        before = np.zeros((HEIGHT, WIDTH), np.uint8)
    tiles = tiles_of(before).astype(int)
    low, high = parts.heads & 15, parts.heads >> 4
    thirds = np.zeros((len(low), 16), int)
    thirds[low != high] = parts.patterns

    def seen(entries: np.ndarray) -> np.ndarray:
        rows = book.entries[entries & ENTRIES - 1]
        return np.take_along_axis(rows, TURNS[entries >> 13], 1).astype(int)

    ends = parts.ends[:, None]
    tiles[parts.places[BLACK]] = 0
    tiles[parts.places[WHITE]] = 255
    tiles[parts.places[FLAT]] = parts.flats[:, None]
    tiles[parts.places[SMOOTH]] = between(parts.corners)
    tiles[parts.places[BLOCKS]] = from_blocks(blend(low[:, None], high[:, None], thirds))
    tiles[parts.places[ENTRY]] = seen(parts.entries) * 17
    tiles[parts.places[SHADED]] = shaded(ends & 15, ends >> 4, seen(parts.others))
    return image_of(tiles).astype(np.uint8)


@dataclass
class Film:
    rate: float  # images per second
    book: Dictionary
    images: list[np.ndarray]  # the words of each

    def save(self, path: Path) -> None:
        """The dictionary, the number of the first word of each image, and then the words"""
        entries = self.book.entries
        firsts = np.cumsum([0, *(len(image) for image in self.images)]).astype("<u4")
        head = np.array([round(self.rate * 1000), len(self.images), len(entries), 0], "<u4")
        parts = [head, _packed(entries.ravel(), 4), firsts, *self.images]
        path.write_bytes(MAGIC + b"".join(part.astype("<u4").tobytes() for part in parts))

    @classmethod
    def load(cls, path: Path) -> "Film":
        data = path.read_bytes()
        if data[:8] != MAGIC:
            raise ValueError(f"{path} is not a film of tiles, or an old one: pack it again")
        words = np.frombuffer(data, "<u4", offset=8)
        rate, count, size, _ = words[:4].tolist()
        after = 4 + size * TILE
        entries = _unpacked(words[4:after], 4, size * TILE * TILE).reshape(size, -1)
        firsts = words[after : after + count + 1].tolist()
        words = words[after + count + 1 :]
        images = [words[a:b] for a, b in zip(firsts[:-1], firsts[1:], strict=True)]
        return cls(rate / 1000, Dictionary(entries.astype(np.uint8)), images)

    def is_key(self, number: int) -> bool:
        return not (Parts.of(self.images[number]).kinds == SAME).any()

    def steps(self, last: int, number: int) -> range:
        """What to unpack for an image if `last` is there, or -1 for nothing: what is between them,
        or all from the last key image on, if that is after `last`."""
        first = number
        while first != last + 1 and not self.is_key(first):
            first -= 1
        return range(first, number + 1)
