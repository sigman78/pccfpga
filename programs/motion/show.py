"""The show of `slug`: what the letters do, in shots that follow each other without a cut.

All letters are written once. A shot says for each of its groups of letters, such as a line of text,
where it is at some time. The kernel `place` does the rest for each letter. To change the show,
change only the functions `*_shot`: they get the time since the start of the shot, in seconds.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache

import numpy as np

from host.fixed import Q16, Q24
from programs.motion.slug import (
    BEFORE,
    BEHIND,
    EM,
    GROUP,
    LETTER,
    PARTS,
    RING,
    SHAPE,
    STRAIGHT,
    Font,
)

WIDTH, HEIGHT = 320, 240
PAPER, INK, CORAL, COBALT, SUN, MINT = (
    0xF3EDE0,
    0x16161F,
    0xFF5440,
    0x2743F5,
    0xFFC83A,
    0x3ED9A4,
)
MOST_LETTERS, MOST_GROUPS = 256, 16  # in one shot
EDGE = 28  # the curve of the g into which we zoom, on the left of its upper bowl


def color(rgb: int) -> int:
    """As in the framebuffer, with red in the low byte"""
    return (rgb >> 16) | (rgb & 0xFF00) | (rgb & 0xFF) << 16


def smooth(t: float, start: float, end: float) -> float:
    """From 0 at the start to 1 at the end, slow at both"""
    s = min(max((t - start) / (end - start), 0), 1)
    return s * s * (3 - 2 * s)


def settle(t: float, start: float, end: float) -> float:
    """From 0 to 1, fast at the start"""
    return 1 - (1 - min(max((t - start) / (end - start), 0), 1)) ** 3


@dataclass
class Group:
    """What the host says about some letters in one image. Lengths are in units of the group."""

    x: float = WIDTH / 2
    y: float = HEIGHT / 2
    scale: float = 1.0
    turn: float = 0.0
    ink: int = INK
    cover: float = 1.0
    swap: int | None = None  # with this color: `ink` becomes it, and it becomes `ink`
    enter: float = 9.0
    leave: float = 0.0
    over: float = 1.5
    come: tuple[float, float, float, float] = (0, 0, 0, 1)  # from x, y, turn and size
    go: tuple[float, float, float, float] = (0, 0, 0, 1)
    wave: float = 0.0
    waves: float = 0.0
    rolled: float = 0.0
    path: int = STRAIGHT
    radius: float = 0.0
    spin: float = 0.0
    tilt: float = 0.0

    def seen_from(self, x: float, y: float, zoom: float, to: tuple[float, float]) -> "Group":
        """A camera that brings the point (x, y) of the image to another one, and enlarges all."""
        self.x, self.y = to[0] + (self.x - x) * zoom, to[1] + (self.y - y) * zoom
        self.scale *= zoom
        return self

    def row(self) -> tuple:
        angle = 2 * math.pi * self.turn
        ink = color(self.ink)
        cover = self.cover
        if self.swap is not None:
            ink, cover = ink + color(self.swap), -cover
        q16 = [round(v * 2**Q16) for v in (self.x, self.y, self.scale)]
        q24 = [round(v * 2**Q24) for v in (math.cos(angle), math.sin(angle))]
        around = 1 / (2 * math.pi * self.radius) if self.radius else 0.0
        return (
            *(max(min(v, 2**31 - 1), -(2**31)) for v in q16),
            *q24,
            ink,
            cover,
            min(max(self.enter, 0), 32),
            min(max(self.leave, 0), 32),
            self.over,
            self.come,
            self.go,
            self.wave,
            self.waves,
            self.rolled % 1,
            self.path,
            self.radius,
            around,
            self.spin % 1,
            self.tilt,
        )


@dataclass
class Shot:
    """Letters, and where their groups are at a time. The numbers of groups are those of `at`."""

    seconds: float
    back: int
    at: Callable[[float], list[Group]]
    letters: list[tuple[float, float, float, float, int, int]] = field(default_factory=list)


class Shapes:
    """The curves of all glyphs that the show needs"""

    def __init__(self) -> None:
        self.fonts = {name: Font(name) for name in ("sans", "serif", "forms")}
        self.numbers: dict[tuple[str, str], int] = {}
        self.rows: list[tuple[int, ...]] = []
        self.curves: list[np.ndarray] = []
        self.next = 0

    def number(self, font: str, character: str) -> int:
        if (font, character) not in self.numbers:
            curves = self.fonts[font].curves(character)
            self.numbers[font, character] = len(self.rows)
            self.rows.append((*self.fonts[font].box(character), self.next, len(curves)))
            self.curves.append(curves)
            self.next += len(curves)
        return self.numbers[font, character]


# Pairs that would leave a hole in a large word, in sizes of the letter
CLOSER = {"LU": -0.01, "AT": -0.07, "TA": -0.07, "RV": -0.03, "XT": -0.03, "TU": -0.02, "AY": -0.08}


class Writer:
    """Puts letters into a shot."""

    def __init__(self, shapes: Shapes, shot: Shot):
        self.shapes, self.shot = shapes, shot

    def width(self, text: str, font: str, tracking: float = 0.0) -> float:
        width = self.shapes.fonts[font].width
        pairs = sum(CLOSER.get(a + b, 0) for a, b in zip(text, text[1:], strict=False))
        return sum(width(c) + tracking for c in text) - tracking + pairs

    def text(
        self,
        group: int,
        text: str,
        font: str = "sans",
        size: float = 1.0,
        at: tuple[float, float] = (0, 0),
        tracking: float = 0.0,
        step: float = 0.0,
        order: str = "left",
        first: float = 0.0,
    ) -> float:
        """A line around the point `at`. Each letter starts `step` after the one before."""
        x = at[0] - self.width(text, font, tracking) * size / 2
        seen = [c for c in text if c != " "]
        count, n = len(seen), 0
        for i, c in enumerate(text):
            width = self.shapes.fonts[font].width(c)
            if c != " ":
                rank = {"left": n, "right": count - 1 - n, "middle": abs(n - (count - 1) / 2)}[
                    order
                ]
                self.form(group, c, size, (x + width * size / 2, at[1]), first + rank * step, font)
                n += 1
            x += (width + tracking + CLOSER.get(text[i : i + 2], 0)) * size
        return x

    def form(
        self,
        group: int,
        name: str,
        size: float = 1.0,
        at: tuple[float, float] = (0, 0),
        delay: float = 0.0,
        font: str = "forms",
    ) -> None:
        number = self.shapes.number(font, name)
        self.shot.letters.append((*at, size, delay, number, group))

    def closed(
        self, group: int, text: str, font: str, size: float, radius: float, step: float
    ) -> None:
        """A line that goes around a circle and meets its own start"""
        around = 2 * math.pi * radius / size
        tracking = (around - self.width(text, font)) / len(text)
        if tracking < -0.03:
            raise ValueError(f"{text!r} is {-tracking * len(text):.1f} too long for its circle")
        self.text(group, text, font, size, tracking=tracking, step=step)


def title_shot(shapes: Shapes) -> Shot:
    """The name falls down, and a disc jumps in as its full stop. We fly into the disc."""
    dot = (287.0, 132.0)

    def at(t: float) -> list[Group]:
        zoom = 60 ** (smooth(t, 3.7, 5.0) ** 1.5)
        there = smooth(t, 3.5, 4.8)
        to = (dot[0] + (160 - dot[0]) * there, dot[1] + (120 - dot[1]) * there)
        hop = abs(math.cos(min(max(t - 1.35, 0) * 5.2, 5 * math.pi / 2))) * math.exp(
            -max(t - 1.35, 0) * 2.6
        )
        groups = [
            Group(146, 112, 84, enter=(t - 0.25) / 0.7, over=1.9, come=(0, 2.0, 0.09, 1)),
            Group(146, 172, 15.5, enter=(t - 1.7) / 0.45, over=0.5, come=(0, -1.6, 0, 0.6)),
            Group(dot[0], dot[1] - 150 * hop, 21, ink=CORAL, enter=9 if t > 1.35 else 0),
        ]
        return [g.seen_from(*dot, zoom, to) for g in groups]

    shot = Shot(5.0, PAPER, at)
    write = Writer(shapes, shot)
    write.text(0, "SLUG", tracking=-0.02, step=0.17)
    write.text(1, "LETTERS ARE CURVES", tracking=0.06, step=0.12)
    write.form(2, "disc")
    return shot


def words_shot(shapes: Shapes) -> Shot:
    """Words hit the screen in turn. A bar swaps the colors of what it passes."""
    beats = (0.15, 1.65, 3.15)

    def slam(
        t: float, start: float, end: float, x: float, y: float, scale: float, way: float
    ) -> Group:
        return Group(
            x, y, scale, enter=(t - start) / 0.38, leave=(t - end) / 0.3, over=1.2,
            come=(0, 0, 0.02 * way, 3.2), go=(way * 340 / scale, 0, 0, 1),
        )  # fmt: skip

    def at(t: float) -> list[Group]:
        a, b, c = beats
        bar = settle(t, a + 0.55, a + 1.1) - settle(t, a + 1.2, a + 1.6)
        leaves = t >= a + 1.2
        size = 330 * bar
        wide = 700 * smooth(t, 5.0, 5.75) ** 1.6
        return [
            slam(t, a, a + 1.4, 92, 78, 40, -1),
            slam(t, a + 0.16, a + 1.44, 160, 138, 66, -1),
            slam(t, b, b + 1.4, 228, 78, 40, 1),
            slam(t, b + 0.16, b + 1.44, 160, 138, 55, 1),
            slam(t, c, 99, 160, 62, 30, 1),
            Group(160, 132, 88, ink=PAPER, enter=(t - c - 0.2) / 0.55, over=2.2,
                  come=(0, -0.7, -0.08, 0), wave=0.05 * smooth(t, c + 1, c + 1.5), waves=0.22,
                  rolled=-t * 0.9),
            Group(320 - 165 * bar if leaves else 165 * bar, 141, max(size, 1), ink=INK, swap=CORAL,
                  enter=9 if size > 8 else 0),
            Group(160, 141, max(wide, 1), ink=COBALT, enter=9 if wide > 6 else 0),
        ]  # fmt: skip

    shot = Shot(5.8, CORAL, at)
    write = Writer(shapes, shot)
    write.text(0, "No", "serif", step=0.1)
    write.text(1, "PIXELS", tracking=-0.02, step=0.09)
    write.text(2, "No", "serif", step=0.1)
    write.text(3, "TEXTURE", tracking=-0.02, step=0.09, order="right")
    write.text(4, "ONLY", tracking=0.2, step=0.12)
    write.text(5, "Curves", "serif", step=0.16)
    write.form(6, "bar")
    write.form(7, "disc")
    return shot


def rings_shot(shapes: Shapes) -> Shot:
    """Two lines of text turn around a letter, against each other. We fly into the letter."""

    def at(t: float) -> list[Group]:
        zoom = 34 ** (smooth(t, 5.0, 6.4) ** 1.7)
        spot = (172.4, 131.8)  # in the thickest part of the &
        there = smooth(t, 4.8, 6.1)
        to = (spot[0] + (160 - spot[0]) * there, spot[1] + (120 - spot[1]) * there)
        beat = 1 + 0.03 * math.sin(2 * math.pi * t * 0.9) * (1 - there)
        groups = [
            Group(scale=1, ink=SUN, enter=(t - 0.5) / 0.4, over=2, come=(0, 0, 0.2, 0),
                  path=RING, radius=103, spin=t * 0.045),
            Group(scale=1, ink=MINT, enter=(t - 1.0) / 0.4, over=2, come=(0, 0, -0.2, 0),
                  path=RING, radius=77, spin=-t * 0.07),
            Group(161, 120, 98 * beat, ink=PAPER, enter=(t - 0.1) / 0.8, over=1.8,
                  come=(0, 0, -0.45, 0)),
        ]  # fmt: skip
        return [g.seen_from(*spot, zoom, to) for g in groups]

    shot = Shot(6.4, COBALT, at)
    write = Writer(shapes, shot)
    write.closed(0, "ANY SIZE · ANY ANGLE · ANY SIZE · ANY ANGLE · ", "sans", 19, 103, 0.09)
    write.closed(1, "sharp · sharp · sharp · sharp · sharp · ", "serif", 20, 77, 0.09)
    write.form(2, "&", font="serif")
    return shot


def rows_shot(shapes: Shapes) -> Shot:
    """Tilted rows run against each other, and a disc swaps the colors on its way."""
    texts = ("SCALE ", "TURN ", "SLIDE ", "SQUEEZE ")
    rows, size, tilt = 6, 47, 0.028
    lengths = [0.0] * rows

    def at(t: float) -> list[Group]:
        groups = []
        for n in range(rows):
            way = 1 if n % 2 else -1
            y = (rows - 1) / 2 - n
            come = 1 - settle(t, 0.1 + 0.07 * n, 0.9 + 0.07 * n)
            go = max(t - 4.45 - 0.05 * n, 0) ** 2 * 40
            run = t * (1.5 + 0.25 * (n % 3))
            along = (run % lengths[n] - lengths[n] / 2) * way + way * (go - come * 14)
            a = 2 * math.pi * tilt
            x = 160 + size * (along * math.cos(a) - y * 1.0 * math.sin(a))
            down = 120 - size * (along * math.sin(a) + y * 1.0 * math.cos(a))
            groups.append(Group(x, down, size, tilt, ink=CORAL if n % 3 == 1 else INK))
        s = smooth(t, 1.5, 4.6)
        groups.append(Group(-100 + 520 * s, 120 + 45 * math.sin(s * 7), 170, ink=INK, swap=PAPER))
        return groups

    shot = Shot(5.4, PAPER, at)
    write = Writer(shapes, shot)
    for n in range(rows):
        text = texts[n % len(texts)]
        lengths[n] = write.width(text + "I", "sans") - write.width("I", "sans")
        copies = math.ceil(9.5 / lengths[n]) + 1
        write.text(n, text * copies)
    write.form(rows, "disc")
    return shot


def zoom_shot(shapes: Shapes) -> Shot:
    """One letter from 7 pixels to thousands, with its size next to it"""
    digits = 4
    curve = shapes.fonts["serif"].outline("g")[EDGE] / EM
    edge = (curve[0] + 2 * curve[1] + curve[2]) / 4
    along = curve[2] - curve[0]
    inwards = np.array([along[1], -along[0]]) / np.hypot(*along)  # The ink is on the right.

    def at(t: float) -> list[Group]:
        way = smooth(t, 0.6, 6.3)
        size = 7 * 1300**way
        turn = -0.06 * math.sin(math.pi * way)
        # What we look at: first the middle, then a point on the outline, and at last the ink
        near, inside = smooth(t, 0.8, 3.0), smooth(t, 5.2, 6.4)
        px, py = edge * near + inwards * 0.05 * inside
        c, s = math.cos(2 * math.pi * turn), math.sin(2 * math.pi * turn)
        rise = 34 * (1 - settle(t, 0.3, 0.8) + smooth(t, 6.35, 6.65))
        groups = [
            Group(160 - size * (px * c - py * s), 116 + size * (px * s + py * c), size, turn,
                  enter=(t - 0.1) / 0.4, over=2, come=(0, 0, 0, 0)),
            Group(268, 218 + rise, 17, ink=INK, swap=PAPER),
        ]  # fmt: skip
        # A group has all ten digits in one place. Each comes one step after the one before, and
        # goes one step later. So only one of them is there.
        for n, digit in enumerate(f"{min(round(size), 9999):4}"):
            shown = int(digit) if digit != " " else -1
            groups.append(
                Group(
                    182 + 12.5 * n,
                    218 + rise,
                    17,
                    ink=INK,
                    swap=PAPER,
                    enter=shown + 1,
                    leave=max(shown, 0),
                )
            )
        return groups

    shot = Shot(6.7, PAPER, at)
    write = Writer(shapes, shot)
    write.form(0, "g", font="serif")
    write.text(1, "PIXELS")
    for n in range(digits):
        for d in range(10):
            write.form(2 + n, str(d), delay=d, font="sans")
    return shot


def orbit_shot(shapes: Shapes) -> Shot:
    """What it runs on goes around in two orbits. At the end, a disc brings back the first color."""

    def at(t: float) -> list[Group]:
        come = settle(t, 0.1, 1.5)
        lean = 0.03 * math.sin(t * 0.9)
        wide = 460 * smooth(t, 5.9, 6.7) ** 1.6
        orbits = []
        for n, (radius, y, ink, dim, way) in enumerate(
            ((138, 120, SUN, 0x6B5A2E, 1), (112, 120, MINT, 0x2B6353, -1))
        ):
            for path, shade in ((BEHIND, dim), (BEFORE, ink)):
                orbits.append(
                    Group(160, y, 1 + 1.5 * (1 - come), (0.03 if n else -0.03) + lean, ink=shade,
                          enter=(t - 0.2 - 0.5 * n) / 0.5, over=1.5, come=(0, 0, 0, 0), path=path,
                          radius=radius, spin=way * (t * 0.075 + (1 - come) * 0.4),
                          tilt=48 if n else 80,
                          leave=(t - 5.5) / 0.3, go=(0, 0, 0, 0))
                )  # fmt: skip
        middle = [
            Group(160, 120, 58, ink=PAPER, enter=(t - 0.9) / 0.6, over=2.2, come=(0, 0, 0.12, 0),
                  wave=0.06, waves=0.3, rolled=-t * 0.5),
        ]  # fmt: skip
        disc = Group(160, 120, max(wide, 1), ink=PAPER, enter=9 if wide > 6 else 0)
        return [orbits[0], orbits[2], *middle, orbits[1], orbits[3], disc]

    shot = Shot(6.8, INK, at)
    write = Writer(shapes, shot)
    lines = (
        ("320 × 240 PIXELS · 80 MHz · 320 × 240 PIXELS · 80 MHz · ", "sans", 20, 138, 0.05),
        ("two cores · eight lanes · two cores · eight lanes · ", "serif", 19, 112, 0.05),
    )
    write.closed(0, *lines[0])
    write.closed(1, *lines[1])
    write.text(2, "FPGA", tracking=0.0, step=0.18)
    write.closed(3, *lines[0])
    write.closed(4, *lines[1])
    write.form(5, "disc")
    return shot


SHOTS = (title_shot, words_shot, rings_shot, rows_shot, zoom_shot, orbit_shot)


@dataclass(frozen=True)
class Image:
    """What the host writes for one image"""

    first: int  # of the letters
    count: int
    back: int
    groups: np.ndarray


class Show:
    def __init__(self) -> None:
        shapes = Shapes()
        self.shots = [make(shapes) for make in SHOTS]
        self.firsts, rows = [], []
        self.parts = 0  # for which there must be room
        for shot in self.shots:
            self.firsts.append(len(rows))
            if len(shot.letters) > MOST_LETTERS:
                raise ValueError(f"a shot has {len(shot.letters)} letters")
            room = 0
            for x, y, size, delay, shape, group in shot.letters:
                rows.append((round(x * 2**Q16), round(y * 2**Q16), size, delay, shape, group, room))
                room += PARTS * shapes.rows[shape][-1]
            self.parts = max(self.parts, room)
        self.letters = np.array(rows, LETTER)
        self.shapes = np.array(shapes.rows, SHAPE)
        self.curves = np.concatenate(shapes.curves)
        self.seconds = sum(shot.seconds for shot in self.shots)

    def at(self, seconds: float) -> Image:
        seconds %= self.seconds
        n = 0
        while seconds >= self.shots[n].seconds and n + 1 < len(self.shots):
            seconds -= self.shots[n].seconds
            n += 1
        first, shot = self.firsts[n], self.shots[n]
        groups = np.array([group.row() for group in shot.at(seconds)], GROUP)
        return Image(first, len(shot.letters), color(shot.back), groups)


@cache
def show() -> Show:
    return Show()
