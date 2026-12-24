"""ITOF and FTOI against exact fractions and float64 (ISA-073, DEC-095)."""

import random
from fractions import Fraction

import numpy as np
import pytest
from test_core import BASE, EDGE, start, words_at

from sim import f16
from tools import study_f16 as exact

ALL = np.arange(1 << 16, dtype=np.uint16)


@pytest.mark.parametrize("fraction", range(32))
@pytest.mark.parametrize("signed", [False, True])
def test_from_integer(signed, fraction):
    """Always to nearest even."""
    rng = random.Random(fraction)
    words = [0, 1, 0x3FF, 0x400, 2049, 2051, 65504, 65519, 65520, 70000, 0x7FFFFFFF, 0x80000000]
    words += [0xFFFFFFFF, 0xFFFFF7FF]
    words += [rng.randrange(1 << 32) >> rng.randrange(32) for _ in range(600)]
    for word in words:
        n = word - (1 << 32) if signed and word >> 31 else word
        expected = exact.nearest(Fraction(n, 1 << fraction))
        assert f16.from_int(word, signed, fraction) == expected, hex(word)


@pytest.mark.parametrize("fraction", [0, 1, 8, 16, 24, 25, 31])
@pytest.mark.parametrize("signed", [False, True])
def test_every_f16_to_integer(signed, fraction):
    """float64 holds every intermediate value exactly."""
    x = np.where(ALL & 0x7C00, ALL, ALL & 0x8000).view(np.uint16).astype(np.uint16)
    x = x.view(np.float16).astype(np.float64)
    finite = np.isfinite(x)
    low, high = (-(2**31), 2**31 - 1) if signed else (0, 2**32 - 1)
    limits = np.where(np.isnan(x), 0, np.where(x > 0, high, low))
    for rnd in (False, True):
        scaled = np.floor(np.where(finite, x, 0) * 2.0**fraction + (0.5 if rnd else 0))
        clamped = np.where(finite, np.clip(scaled, low, high), limits).astype(np.int64)
        results = [f16.to_int(n, signed, fraction, rnd) for n in range(1 << 16)]
        assert results == (clamped % (1 << 32)).tolist()


@pytest.mark.parametrize("fraction", range(32))
def test_there_and_back(fraction):
    """An integer of 11 bits survives if the f16 can hold it."""
    for n in range(-2048, 2049, 7):
        half = f16.from_int(n & 0xFFFFFFFF, True, fraction)
        if half & 0x7C00 not in (0, 0x7C00):
            assert f16.to_int(half, True, fraction) == n & 0xFFFFFFFF


# Worked out by hand from the wording of ISA-073.
CASES = [
    ("ITOF.i32", 0x00018000, 16, 0x3E00),
    ("ITOF.i32", 0xFFFFFFFF, 0, 0xBC00),
    ("ITOF.u32", 0xFFFFFFFF, 0, 0x7C00),
    ("ITOF.u32", 0xFFFFFFFF, 31, 0x4000),
    ("FTOI.i32", 0x3E00, 0, 1),
    ("FTOI.i32.rnd", 0x3E00, 0, 2),
    ("FTOI.i32", 0xBE00, 0, 0xFFFFFFFE),
    ("FTOI.i32.rnd", 0xBE00, 0, 0xFFFFFFFF),  # -1.5 rounds up to -1
    ("FTOI.i32", 0x3E00, 16, 0x18000),
    ("FTOI.i32", 0x5800, 24, 0x7FFFFFFF),  # 128.0 with 24 fraction bits
    ("FTOI.u32", 0x5800, 24, 0x80000000),
    ("FTOI.u32", 0xBC00, 0, 0),
    ("FTOI.i32", 0x7E00, 8, 0),
    ("FTOI.i32", 0xFFFF3E00, 0, 1),  # the upper bits of an f16 are ignored
]


@pytest.mark.parametrize("bank", ["v", "s"])
@pytest.mark.parametrize(("name", "value", "fraction", "expected"), CASES)
def test_known_conversions(name, value, fraction, expected, bank):
    source = f"MOVI s9, {BASE}\nMOVI {bank}0, {value}\n{name} {bank}1, {bank}0, {fraction}\n"
    core = start(f"{source}ST.b32.glob [s9 + sr_zero + 0], {bank}1\nEXIT")
    core.run()
    assert words_at(core, 1) == [expected]


@pytest.mark.parametrize("fraction", [0, 5, 16, 31])
def test_instructions_use_the_whole_word(fraction):
    lines = "".join(
        f"MOVI v0, {x}\nITOF.i32 v1, v0, {fraction}\nST.b32.glob [s9 + sr_zero + {4 * n}], v1\n"
        for n, x in enumerate(EDGE)
    )
    core = start(f"MOVI s9, {BASE}\n{lines}EXIT", size=4 * len(EDGE))
    core.run()
    signed = [int(x) - (1 << 32) if int(x) >> 31 else int(x) for x in EDGE]
    assert words_at(core, len(EDGE)) == [exact.nearest(Fraction(n, 1 << fraction)) for n in signed]
