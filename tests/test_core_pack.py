"""PACK and UNPACK against NumPy views of little-endian bytes (ISA-063, ISA-064, DEC-097)."""

from fractions import Fraction
from math import floor

import numpy as np
import pytest
from test_core import BASE, EDGE, start, words_at

from sim import f16
from tools import study_f16 as exact

WORDS = [*EDGE, 254, 255, 256, 0xFFFFFF01, 0x80000000, 0x12345678, 0x89ABCDEF]


def run_each(lines, bank):
    """Run one-line programs that leave their result in register 3, and return the results."""
    body = "".join(
        f"{line}\nST.b32.glob [s9 + sr_zero + {4 * n}], {bank}3\n" for n, line in enumerate(lines)
    )
    core = start(f"MOVI s9, {BASE}\n{body}EXIT", size=4 * len(lines))
    core.run()
    return words_at(core, len(lines))


@pytest.mark.parametrize("bank", ["v", "s"])
@pytest.mark.parametrize("form", ["u32.rgb8", "i32.rgb8"])
def test_rgb8(form, bank):
    channels = [(a, WORDS[n - 1], WORDS[n - 2]) for n, a in enumerate(WORDS)]
    lines = [
        "".join(f"MOVI {bank}{r}, {x}\n" for r, x in enumerate(c))
        + f"PACK.{form} {bank}3, {bank}0, {bank}1, {bank}2, {17 * n % 256}"
        for n, c in enumerate(channels)
    ]
    values = np.array(channels, np.uint32)
    if form.startswith("i32"):
        values = values.view(np.int32)
    values = values.clip(0, 255)
    alpha = 17 * np.arange(len(WORDS)).reshape(-1, 1)
    pixels = np.hstack([values.astype(np.uint8), alpha.astype(np.uint8)])
    assert run_each(lines, bank) == np.frombuffer(pixels.tobytes(), "<u4").tolist()


def unorm8(bits):
    """The byte nearest to an f16 from 0 to 1, by exact arithmetic."""
    if bits & 0x7FFF > 0x7C00:
        return 0
    x = Fraction(1 if bits < 0x8000 else 0) if bits & 0x7C00 == 0x7C00 else exact.value(bits)
    return floor(min(max(x, 0), 1) * 255 + Fraction(1, 2))


def test_every_f16_as_a_byte():
    assert [f16.to_unorm8(n) for n in range(1 << 16)] == [unorm8(n) for n in range(1 << 16)]


def test_every_byte_as_f16():
    """The nearest f16, which becomes the same byte again."""
    for byte in range(256):
        assert f16.from_unorm8(byte) == exact.nearest(Fraction(byte, 255))
        assert f16.to_unorm8(f16.from_unorm8(byte)) == byte


HALVES = [0, 0x3800, 0x3C00, 0x3BFF, 0x4000, 0xB800, 0x7C00, 0x7E00, 0x1C04, 0x3412, 0xFFFF3800]


@pytest.mark.parametrize("bank", ["v", "s"])
def test_rgb8_from_f16(bank):
    channels = [(a, HALVES[n - 1], HALVES[n - 2]) for n, a in enumerate(HALVES)]
    lines = [
        "".join(f"MOVI {bank}{r}, {x}\n" for r, x in enumerate(c))
        + f"PACK.f16.rgb8 {bank}3, {bank}0, {bank}1, {bank}2, 255"
        for c in channels
    ]
    expected = [
        255 << 24 | sum(unorm8(x & 0xFFFF) << 8 * n for n, x in enumerate(c)) for c in channels
    ]
    assert run_each(lines, bank) == expected


@pytest.mark.parametrize("bank", ["v", "s"])
@pytest.mark.parametrize(
    ("type_", "value", "byte"),
    [("u32", 300, 255), ("i32", -5, 0), ("i32", 77, 77), ("f16", 0x3800, 128)],
)
def test_put8(type_, value, byte, bank):
    word = 0x89ABCDEF
    lines = [
        f"MOVI {bank}0, {word}\nMOVI {bank}1, {value}\n"
        f"PACK.{type_}.put8 {bank}3, {bank}0, {bank}1, {n}"
        for n in range(4)
    ]
    expected = [word & ~(0xFF << 8 * n) | byte << 8 * n for n in range(4)]
    assert run_each(lines, bank) == expected


@pytest.mark.parametrize("bank", ["v", "s"])
def test_h16(bank):
    pairs = [(a, WORDS[n - 1]) for n, a in enumerate(WORDS)]
    lines = [
        f"MOVI {bank}0, {a}\nMOVI {bank}1, {b}\nPACK.u32.h16 {bank}3, {bank}0, {bank}1"
        for a, b in pairs
    ]
    halves = np.array(pairs, np.uint32).astype("<u2")
    assert run_each(lines, bank) == np.frombuffer(halves.tobytes(), "<u4").tolist()


@pytest.mark.parametrize("bank", ["v", "s"])
@pytest.mark.parametrize("element", ["u8", "i8", "u16", "i16"])
def test_unpack(element, bank):
    dtype = np.dtype(element[0] + str(int(element[1:]) // 8)).newbyteorder("<")
    lines = [
        f"MOVI {bank}0, {x}\nUNPACK.{element} {bank}3, {bank}0, {lane}"
        for x in WORDS
        for lane in range(4 // dtype.itemsize)
    ]
    elements = np.frombuffer(np.array(WORDS, "<u4").tobytes(), dtype)
    expected = elements.astype(np.int64) % (1 << 32)
    assert run_each(lines, bank) == expected.tolist()


def test_unpack_to_f16():
    words = [0x3C00B800, 0x12345678]
    lines = [
        f"MOVI v0, {x}\nUNPACK.{element} v3, v0, {lane}"
        for x in words
        for element, lanes in (("f16", 2), ("unorm8", 4))
        for lane in range(lanes)
    ]
    expected = []
    for x in words:
        expected += [x & 0xFFFF, x >> 16]
        expected += [exact.nearest(Fraction(x >> 8 * n & 255, 255)) for n in range(4)]
    assert run_each(lines, "v") == expected


# Worked out by hand from the wording of DEC-050.
KNOWN = [
    ("MOVI v0, 0x80000000\nPACK.u32.rgb8 v3, v0, v0, v0, 1", 0x01FFFFFF),
    ("MOVI v0, 0x80000000\nPACK.i32.rgb8 v3, v0, v0, v0, 1", 0x01000000),
    ("PACK.u32.rgb8 v3, c_one, c_two, c_three, 4", 0x04030201),
    ("PACK.u32.h16 v3, c_one, c_two", 0x00020001),
    ("MOVI v0, 0x44332280\nUNPACK.u8 v3, v0, 0", 0x80),
    ("MOVI v0, 0x44332280\nUNPACK.i8 v3, v0, 0", 0xFFFFFF80),
    ("MOVI v0, 0x44332280\nUNPACK.u16 v3, v0, 1", 0x4433),
]


@pytest.mark.parametrize(("line", "expected"), KNOWN)
def test_known_words(line, expected):
    assert run_each([line], "v") == [expected]


def test_shaded_pixels_reach_memory_in_rgba_order():
    """f16 channels from memory, then PACK and ST."""
    colors = np.array([[0.0, 0.5, 1.0], [0.25, 1.5, -0.5]] * 4, np.float16)
    source = f"""
        MOVI s0, {BASE}
        MOVI s2, 6
        MUL.u32 v0, sr_lane_id, s2
        LD.f16.glob v1, [s0 + v0 + 0]
        LD.f16.glob v2, [s0 + v0 + 2]
        LD.f16.glob v3, [s0 + v0 + 4]
        PACK.f16.rgb8 v4, v1, v2, v3, 255
        SHL.u32 v0, sr_lane_id, c_two
        ST.b32.glob [s0 + v0 + 96], v4
        EXIT
    """
    core = start(source, size=128, data=colors.tobytes())
    core.run()
    pixels = np.frombuffer(core.memory.read(BASE + 96, 32), np.uint8).reshape(8, 4)
    assert pixels.tolist() == [[0, 128, 255, 255], [64, 255, 0, 255]] * 4
