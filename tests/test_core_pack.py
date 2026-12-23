"""PACK and UNPACK against NumPy views of little-endian bytes (ISA-063, ISA-064, DEC-050)."""

import numpy as np
import pytest
from test_core import BASE, EDGE, start, words_at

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
@pytest.mark.parametrize("form", ["u32.rgb8", "u32.rgb8.sat", "i32.rgb8.sat"])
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
    if form.endswith("sat"):
        values = values.clip(0, 255)
    alpha = 17 * np.arange(len(WORDS)).reshape(-1, 1)
    pixels = np.hstack([values.astype(np.uint8), alpha.astype(np.uint8)])
    assert run_each(lines, bank) == np.frombuffer(pixels.tobytes(), "<u4").tolist()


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


# Worked out by hand from the wording of DEC-050.
KNOWN = [
    ("MOVI v0, 0x80000000\nPACK.u32.rgb8.sat v3, v0, v0, v0, 1", 0x01FFFFFF),
    ("MOVI v0, 0x80000000\nPACK.i32.rgb8.sat v3, v0, v0, v0, 1", 0x01000000),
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
    """q16.16 channels, one FMA each to scale and convert, then PACK and ST."""
    colors = np.array([[0.0, 0.5, 1.0], [0.25, 1.5, -0.5]] * 4)
    fixed = (colors * 65536).astype("<i4")
    source = f"""
        MOVI s0, {BASE}
        MOVI:i32 s1, 255
        MOVI s2, 12
        MUL.u32 v0, sr_lane_id, s2
        LD.b32.glob:q16_16 v1, [s0 + v0 + 0]
        LD.b32.glob:q16_16 v2, [s0 + v0 + 4]
        LD.b32.glob:q16_16 v3, [s0 + v0 + 8]
        FMA.i32.rnd v1, v1, s1, sr_zero, 16
        FMA.i32.rnd v2, v2, s1, sr_zero, 16
        FMA.i32.rnd v3, v3, s1, sr_zero, 16
        PACK.i32.rgb8.sat v4, v1, v2, v3, 255
        SHL.u32 v0, sr_lane_id, c_two
        ST.b32.glob [s0 + v0 + 96], v4
        EXIT
    """
    core = start(source, size=128, data=fixed.tobytes())
    core.run()
    pixels = np.frombuffer(core.memory.read(BASE + 96, 32), np.uint8).reshape(8, 4)
    assert pixels.tolist() == [[0, 128, 255, 255], [64, 255, 0, 255]] * 4
