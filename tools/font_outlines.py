"""Take the outlines of some characters out of TrueType fonts, for programs/motion/slug.py.

    uv run python -m tools.font_outlines OUT.json NAME=FONT.ttf:CHARACTERS ...

The outlines stay as they are in the font: contours of points, each on or off the curve. Only fonts
with quadratic curves (`glyf`) work, and only outlines and widths are read. Look at the license of a
font before its outlines go into the repository.
"""

import json
import struct
import sys
from pathlib import Path

type Point = tuple[int, int, int]  # x, y, and 1 if it is on the curve


class Font:
    def __init__(self, data: bytes):
        self.data = data
        count = struct.unpack(">H", data[4:6])[0]
        self.tables = {}
        for n in range(count):
            tag, _, start, size = struct.unpack(">4sIII", data[12 + 16 * n : 28 + 16 * n])
            self.tables[tag.decode()] = data[start : start + size]
        head, hhea = self.tables["head"], self.tables["hhea"]
        self.units = struct.unpack(">H", head[18:20])[0]
        glyphs = struct.unpack(">H", self.tables["maxp"][4:6])[0]
        long = struct.unpack(">h", head[50:52])[0]
        places = struct.unpack(
            f">{glyphs + 1}{'I' if long else 'H'}",
            self.tables["loca"][: (glyphs + 1) * (4 if long else 2)],
        )
        self.places = places if long else tuple(2 * p for p in places)
        self.wide = struct.unpack(">H", hhea[34:36])[0]
        self.numbers = self._characters()

    def _characters(self) -> dict[int, int]:
        """The number of the glyph for each character, from a table of format 4."""
        cmap = self.tables["cmap"]
        for n in range(struct.unpack(">H", cmap[2:4])[0]):
            start = struct.unpack(">I", cmap[8 + 8 * n : 12 + 8 * n])[0]
            t = cmap[start:]
            if struct.unpack(">H", t[:2])[0] != 4:
                continue
            segments = struct.unpack(">H", t[6:8])[0] // 2

            def column(at: int, kind: str, t: bytes = t, size: int = segments) -> tuple[int, ...]:
                return struct.unpack(f">{size}{kind}", t[at : at + 2 * size])

            ends, starts = column(14, "H"), column(16 + 2 * segments, "H")
            deltas = column(16 + 4 * segments, "h")
            offsets_at = 16 + 6 * segments
            offsets, found = column(offsets_at, "H"), {}
            for i in range(segments):
                for code in range(starts[i], min(ends[i], 0xFFFE) + 1):
                    glyph = code
                    if offsets[i]:
                        at = offsets_at + 2 * i + offsets[i] + 2 * (code - starts[i])
                        glyph = struct.unpack(">H", t[at : at + 2])[0]
                        if not glyph:
                            continue
                    found[code] = (glyph + deltas[i]) & 0xFFFF
            return found
        raise ValueError("the font has no `cmap` of format 4")

    def width(self, glyph: int) -> int:
        at = 4 * min(glyph, self.wide - 1)
        return struct.unpack(">H", self.tables["hmtx"][at : at + 2])[0]

    def contours(self, glyph: int) -> list[list[Point]]:
        data = self.tables["glyf"][self.places[glyph] : self.places[glyph + 1]]
        if not data:
            return []
        count = struct.unpack(">h", data[:2])[0]
        return self._parts(data) if count < 0 else self._points(data, count)

    def _parts(self, data: bytes) -> list[list[Point]]:
        """A glyph that is put together from others, such as an accent on a letter."""
        found, at, more = [], 10, True
        while more:
            flags, glyph = struct.unpack(">HH", data[at : at + 4])
            words, more = flags & 1, flags & 0x20
            if not flags & 2:
                raise ValueError("a part of a glyph is placed by its points")
            dx, dy = struct.unpack(
                ">hh" if words else ">bb", data[at + 4 : at + (8 if words else 6)]
            )
            at += 8 if words else 6
            a, b, c, d = 1.0, 0.0, 0.0, 1.0
            if flags & 8:
                a = d = struct.unpack(">h", data[at : at + 2])[0] / 16384
                at += 2
            elif flags & 0x40:
                a, d = (v / 16384 for v in struct.unpack(">hh", data[at : at + 4]))
                at += 4
            elif flags & 0x80:
                a, b, c, d = (v / 16384 for v in struct.unpack(">hhhh", data[at : at + 8]))
                at += 8
            for contour in self.contours(glyph):
                found.append(
                    [
                        (round(a * x + c * y) + dx, round(b * x + d * y) + dy, on)
                        for x, y, on in contour
                    ]
                )
        return found

    def _points(self, data: bytes, count: int) -> list[list[Point]]:
        ends = struct.unpack(f">{count}H", data[10 : 10 + 2 * count])
        at = 10 + 2 * count
        at += 2 + struct.unpack(">H", data[at : at + 2])[0]
        flags: list[int] = []
        while len(flags) <= ends[-1]:
            flag, at = data[at], at + 1
            repeat = 1
            if flag & 8:
                repeat, at = data[at] + 1, at + 1
            flags += [flag] * repeat
        axes = []
        for short, same in ((2, 16), (4, 32)):
            value, values = 0, []
            for flag in flags:
                if flag & short:
                    value += data[at] if flag & same else -data[at]
                    at += 1
                elif not flag & same:
                    value += struct.unpack(">h", data[at : at + 2])[0]
                    at += 2
                values.append(value)
            axes.append(values)
        points = [(x, y, flag & 1) for x, y, flag in zip(*axes, flags, strict=True)]
        starts = [0, *(end + 1 for end in ends[:-1])]
        return [points[start : end + 1] for start, end in zip(starts, ends, strict=True)]


def take(font: Font, characters: str) -> dict:
    numbers = {c: font.numbers[ord(c)] for c in sorted(set(characters))}
    return {
        "units": font.units,
        "glyphs": {
            c: {"width": font.width(n), "contours": font.contours(n)} for c, n in numbers.items()
        },
    }


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    found = {}
    for text in argv[1:]:
        name, rest = text.split("=", 1)
        path, characters = rest.split(":", 1)
        found[name] = take(Font(Path(path).read_bytes()), characters)
    lines = []
    for name, font in found.items():
        glyphs = ",\n".join(
            f"      {json.dumps(c)}: {json.dumps(g, separators=(',', ':'))}"
            for c, g in font["glyphs"].items()
        )
        lines.append(
            f'  {json.dumps(name)}: {{\n    "units": {font["units"]},\n'
            f'    "glyphs": {{\n{glyphs}\n    }}\n  }}'
        )
    Path(argv[0]).write_text("{\n" + ",\n".join(lines) + "\n}\n")
    for name, font in found.items():
        print(f"{name}: {len(font['glyphs'])} glyphs")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
