"""Letters drawn from the curves of their outlines, after the Slug algorithm. See slug.pcc.

What they do is in show.py, and programs/display.py launches the kernels.

This prepares the outlines for the kernels. They come from `tools/font_outlines.py`, as they are in
the font.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np

from lang.kernel import CompiledKernel

EM = 8192  # units in the size of a letter
TILE, LISTED = 16, 160  # pixels, and parts of a letter at most, as in the kernel
PARTS = 3  # of a curve at most: it turns around once in x and once in y
OUTLINES = Path(__file__).with_name("fonts") / "outlines.json"
ABOUT = "Letters that move, drawn from the curves of their outlines and sharp at any size."
CURVE = np.dtype([(name, "i2") for name in "x1 y1 x2 y2 x3 y3".split()])
PART = np.dtype(
    [(name, "i4") for name in "x1 y1 x3 y3".split()]
    + [("bend_x", "f2"), ("bend_y", "f2"), ("long", "u4")]
)
PLACED = np.dtype(
    [(name, "u4") for name in "box first count ink".split()]
    + [("cover", "f2"), ("top", "i2"), ("bottom", "i2")],
    align=True,
)
SHAPE = np.dtype([(name, "i2") for name in "left bottom right top first count".split()])
LETTER = np.dtype(
    [("x", "i4"), ("y", "i4"), ("size", "f2"), ("delay", "f2"), ("shape", "u2"), ("group", "u2")]
    + [("room", "u4")]
)
GROUP = np.dtype(
    [(name, "i4") for name in ("x", "y", "scale", "cosine", "sine")]
    + [("ink", "u4"), ("cover", "f2"), ("enter", "f2"), ("leave", "f2"), ("over", "f2")]
    + [("from", "f2", 4), ("to", "f2", 4)]
    + [(name, "f2") for name in "wave waves rolled path radius around spin tilt".split()]
)
STRAIGHT, RING, BEHIND, BEFORE = range(4)  # paths of a group


@cache
def kernels() -> dict[str, CompiledKernel]:
    found = CompiledKernel.load_all(Path(__file__).with_suffix(".pcc"))
    return {kernel.name: kernel for kernel in found}


def quadratics(contour: list[tuple[int, int, int]]) -> np.ndarray:
    """The curves of a contour, each with its three points. A line has its middle as the second."""
    points = []
    for n, (x, y, on) in enumerate(contour):
        px, py, before = contour[n - 1]
        if (
            on == before
        ):  # A point is left out between two that are off. Two that are on make a line.
            points.append(((px + x) / 2, (py + y) / 2, not on))
        points.append((x, y, bool(on)))
    first = next(n for n, point in enumerate(points) if point[2])
    ring = np.array([p[:2] for p in points[first:] + points[: first + 1]])
    return np.stack([ring[:-2:2], ring[1:-1:2], ring[2::2]], 1)


def circle(radius: float) -> list[tuple[int, int, int]]:
    """A contour of 8 curves, whose points are all off the curve"""
    turns = (np.arange(8) + 0.5) / 8 * 2 * np.pi
    out = radius / np.cos(np.pi / 8)
    return [(round(out * np.sin(t)), round(out * np.cos(t)), 0) for t in turns]


BAR = [(-500, -85, 1), (-500, 85, 1), (500, 85, 1), (500, -85, 1)]
# Forms are letters like all others. They are 1 wide, and drawn around their middle.
FORMS = {"disc": [circle(500)], "bar": [BAR]}


class Font:
    """Glyphs of one font. The middle of each is halfway along its width and up a capital letter."""

    def __init__(self, name: str, path: Path = OUTLINES):
        if name == "forms":
            self.units, self.capital = 1000, 0.0
            self.glyphs = {c: {"width": 0, "contours": form} for c, form in FORMS.items()}
            return
        font = json.loads(path.read_text())[name]
        self.units, self.glyphs = font["units"], font["glyphs"]
        tops = [y for contour in self.glyphs["H"]["contours"] for _, y, _ in contour]
        self.capital = max(tops) / self.units  # the height of a capital letter

    def width(self, character: str) -> float:
        """How far the next letter is, for a size of 1"""
        return self.glyphs[character]["width"] / self.units

    @cache  # noqa: B019  there are only a few fonts, and they stay
    def outline(self, character: str) -> np.ndarray:
        """The curves around the middle of the glyph, in units of EM"""
        contours = self.glyphs[character]["contours"]
        middle = np.array([self.width(character), self.capital]) / 2
        curves = [quadratics(contour) for contour in contours]
        if not curves:
            return np.zeros((0, 3, 2))
        return (np.concatenate(curves) / self.units - middle) * EM

    @cache  # noqa: B019
    def curves(self, character: str) -> np.ndarray:
        """What the kernel reads: the CURVEs of the glyph, all with the ink on their left"""
        points = np.round(self.outline(character)).astype(np.int16)
        if PARTS * len(points) > LISTED:
            most = LISTED // PARTS
            raise ValueError(f"{character!r} has {len(points)} curves, and the kernel takes {most}")
        (x1, y1), (x2, y2), (x3, y3) = points.astype(float).transpose(1, 2, 0)
        area = (2 * (x1 * y2 - x2 * y1 + x2 * y3 - x3 * y2) + x1 * y3 - x3 * y1).sum()
        if area < 0:
            points = points[:, ::-1]
        return np.array([tuple(curve.ravel()) for curve in points], CURVE)

    @cache  # noqa: B019
    def box(self, character: str) -> tuple[int, int, int, int]:
        """left, bottom, right, top"""
        outline = self.outline(character)
        if not len(outline):
            return 0, 0, 0, 0
        t = np.linspace(0, 1, 65)[:, None, None]
        a, b, c = outline.transpose(1, 0, 2)
        points = (1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c
        low, high = np.floor(points.min((0, 1)) - 1), np.ceil(points.max((0, 1)) + 1)
        return int(low[0]), int(low[1]), int(high[0]), int(high[1])
