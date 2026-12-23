"""Fixed-point FMA against the accumulator rule of ISA-061 (DEC-011, DEC-024)."""

import itertools
import random

import pytest
from test_core import BASE, start, words_at

from sim.core import fma

MIN, MAX = -(1 << 31), (1 << 31) - 1
SHIFTS = [0, 8, 16, 24, 32]
MODIFIERS = ["", ".rnd", ".sat", ".rnd.sat"]


def spec_fma(a, b, c, shift, rnd, sat):
    """ISA-061 taken literally: a 65-bit accumulator and a test of its top bits."""
    round_bit = 1 << (shift - 1) if rnd and shift > 0 else 0
    acc = (a * b + (c << shift) + round_bit) & (1 << 65) - 1
    top = acc >> (31 + shift)
    if sat and top not in (0, (1 << (65 - 31 - shift)) - 1):
        return 0x80000000 if acc >> 64 else 0x7FFFFFFF
    return acc >> shift & 0xFFFFFFFF


@pytest.mark.parametrize("shift", SHIFTS)
def test_fma_matches_the_accumulator_rule(shift):
    edges = [MIN, MIN + 1, -(1 << 16), -1, 0, 1, 1 << 15, 1 << 16, 200 << 16, 12 << 24, MAX]
    rng = random.Random(shift)
    # Shifting by a random amount covers small and large magnitudes evenly.
    samples = [
        tuple(rng.randrange(MIN, MAX) >> rng.randrange(32) for _ in "abc") for _ in range(9000)
    ]
    for (a, b, c), rnd, sat in itertools.product(
        [*itertools.product(edges, repeat=3), *samples], (False, True), (False, True)
    ):
        words = (x & 0xFFFFFFFF for x in (a, b, c))
        assert fma(*words, shift, rnd, sat) == spec_fma(a, b, c, shift, rnd, sat)


# (a, b, c, S) and the result without modifiers, with .rnd, .sat and .rnd.sat. Worked out by hand.
CASES = {
    "1.5 * 2.0 + 0.25 in q16.16": ((0x18000, 0x20000, 0x4000, 16), [0x34000] * 4),
    "200.0 * 200.0 in q16.16": (
        (200 << 16, 200 << 16, 0, 16),
        [0x9C400000, 0x9C400000, 0x7FFFFFFF, 0x7FFFFFFF],
    ),
    "-200.0 * 200.0 in q16.16": (
        (-200 << 16, 200 << 16, 0, 16),
        [0x63C00000, 0x63C00000, 0x80000000, 0x80000000],
    ),
    "min * min + max at S = 32": (
        (MIN, MIN, MAX, 32),
        [0xBFFFFFFF, 0xBFFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF],
    ),
    "half rounds up": ((1, 0x8000, 0, 16), [0, 1, 0, 1]),
    "just under half rounds down": ((1, 0x7FFF, 0, 16), [0, 0, 0, 0]),
    "minus half rounds up to zero": ((-1, 0x8000, 0, 16), [0xFFFFFFFF, 0, 0xFFFFFFFF, 0]),
    "minus one and a half": (
        (-3, 0x8000, 0, 16),
        [0xFFFFFFFE, 0xFFFFFFFF, 0xFFFFFFFE, 0xFFFFFFFF],
    ),
    "S = 0 has nothing to round": ((7, 3, -1, 0), [20] * 4),
    "saturating add": ((MAX, 1, 1, 0), [0x80000000, 0x80000000, 0x7FFFFFFF, 0x7FFFFFFF]),
    "rounding alone overflows": (
        (0x7FFFFFFF, 0x10000, 0, 16),
        [0x7FFFFFFF] * 4,
    ),
    "rounding into saturation": (
        (1, 0x8000, MAX, 16),
        [0x7FFFFFFF, 0x80000000, 0x7FFFFFFF, 0x7FFFFFFF],
    ),
}


@pytest.mark.parametrize("bank", ["v", "s"])
@pytest.mark.parametrize(("operands", "expected"), CASES.values(), ids=CASES.keys())
def test_fma_instruction(operands, expected, bank):
    a, b, c, shift = operands
    r = bank
    source = f"MOVI s9, {BASE}\nMOVI {r}0, {a}\nMOVI {r}1, {b}\nMOVI {r}2, {c}\n"
    for n, modifiers in enumerate(MODIFIERS):
        source += f"FMA.i32{modifiers} {r}3, {r}0, {r}1, {r}2, {shift}\n"
        source += f"ST.b32.glob [s9 + sr_zero + {4 * n}], {r}3\n"
    core = start(source + "EXIT")
    core.run()
    assert words_at(core, 4) == expected
