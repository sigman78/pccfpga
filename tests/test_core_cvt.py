"""CVT against exact rational arithmetic (ISA-062, DEC-046)."""

import random
from fractions import Fraction
from math import floor

import pytest
from test_core import BASE, EDGE, start, words_at

FRACTION_BITS = {"u32": 0, "i32": 0, "q16_16": 16, "q8_24": 24}
PAIRS = [(d, s) for d in FRACTION_BITS for s in FRACTION_BITS if d != s]


def reference(word, target, source, rnd, sat):
    """The real value, rescaled, rounded and then clamped or wrapped."""
    integer = word - (1 << 32) if source != "u32" and word >> 31 else word
    real = Fraction(integer, 1 << FRACTION_BITS[source])
    scaled = floor(real * (1 << FRACTION_BITS[target]) + (Fraction(1, 2) if rnd else 0))
    if sat and target == "u32":
        scaled = min(max(scaled, 0), 0xFFFFFFFF)
    elif sat:
        scaled = min(max(scaled, -0x80000000), 0x7FFFFFFF)
    return scaled % (1 << 32)


@pytest.mark.parametrize("bank", ["v", "s"])
@pytest.mark.parametrize("modifiers", ["", ".rnd", ".sat", ".rnd.sat"])
@pytest.mark.parametrize(("target", "source"), PAIRS)
def test_conversion(target, source, modifiers, bank):
    rng = random.Random(0)
    values = [*EDGE, 0x7FFF, 0x8000, 0x7FFF8000, 0xFFFF8000, 0x7FFFFF80, 0xFF800000, 0x00800000]
    values += [rng.randrange(1 << 32) >> rng.randrange(32) for _ in range(30)]
    body = "".join(
        f"MOVI {bank}0, {x}\nCVT.{target}.{source}{modifiers} {bank}1, {bank}0\n"
        f"ST.b32.glob [s9 + sr_zero + {4 * n}], {bank}1\n"
        for n, x in enumerate(values)
    )
    core = start(f"MOVI s9, {BASE}\n{body}EXIT", size=4 * len(values))
    core.run()
    rnd, sat = ".rnd" in modifiers, ".sat" in modifiers
    assert words_at(core, len(values)) == [reference(x, target, source, rnd, sat) for x in values]


# Worked out by hand from the wording of DEC-046.
CASES = [
    ("i32.q16_16", 0x00018000, 1),
    ("i32.q16_16.rnd", 0x00018000, 2),
    ("i32.q16_16.rnd", 0xFFFE8000, 0xFFFFFFFF),  # -1.5 rounds up to -1
    ("i32.u32.sat", 0xFFFFFFFF, 0x7FFFFFFF),  # u32 inputs are zero-extended
    ("u32.i32.sat", 0xFFFFFFFF, 0),
    ("u32.i32", 0xFFFFFFFF, 0xFFFFFFFF),
    ("q16_16.i32.sat", 40000, 0x7FFFFFFF),
    ("q16_16.i32", 40000, 0x9C400000),
    ("q8_24.u32.sat", 128, 0x7FFFFFFF),
    ("q16_16.q8_24.rnd", 0x7FFFFFFF, 0x00800000),
]


@pytest.mark.parametrize(("name", "value", "expected"), CASES)
def test_known_conversions(name, value, expected):
    core = start(f"MOVI v0, {value}\nCVT.{name} v1, v0\nEXIT")
    core.run()
    assert core.vgprs[0][1] == expected
