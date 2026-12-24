"""Integer FMA against the rule of ISA-061 (DEC-095)."""

import itertools
import random

import pytest
from test_core import BASE, start, words_at

from sim.core import fma

MIN, MAX = -(1 << 31), (1 << 31) - 1


def by_division(a, b, c, shift, rnd):
    """The quotient rounded down, or to the nearest and up if halfway."""
    whole, rest = divmod(a * b, 1 << shift)
    if rnd and 2 * rest >= 1 << shift and shift:
        whole += 1
    return (whole + c) % (1 << 32)


@pytest.mark.parametrize("shift", range(33))
@pytest.mark.parametrize("signed", [False, True])
def test_fma_matches_the_rule(shift, signed):
    edges = [MIN, MIN + 1, -(1 << 16), -1, 0, 1, 1 << 15, 1 << 16, 200 << 16, 12 << 24, MAX]
    rng = random.Random(shift)
    # Shifting by a random amount covers small and large magnitudes evenly.
    samples = [
        tuple(rng.randrange(MIN, MAX) >> rng.randrange(32) for _ in "abc") for _ in range(2000)
    ]
    for values, rnd in itertools.product(
        [*itertools.product(edges, repeat=3), *samples], (False, True)
    ):
        words = [x & 0xFFFFFFFF for x in values]
        expected = by_division(*(values if signed else words), shift, rnd)
        assert fma(*words, signed, shift, rnd) == expected


# (a, b, c, S) and the results without and with .rnd. Worked out by hand.
CASES = {
    "1.5 * 2.0 + 0.25 with 16 fraction bits": ((0x18000, 0x20000, 0x4000, 16), [0x34000] * 2),
    "200.0 * 200.0 with 16 fraction bits wraps": (
        (200 << 16, 200 << 16, 0, 16),
        [0x9C400000] * 2,
    ),
    "the high word of min * min": ((MIN, MIN, 0, 32), [0x40000000] * 2),
    "half rounds up": ((1, 0x8000, 0, 16), [0, 1]),
    "just under half rounds down": ((1, 0x7FFF, 0, 16), [0, 0]),
    "minus half rounds up to zero": ((-1, 0x8000, 0, 16), [0xFFFFFFFF, 0]),
    "minus one and a half": ((-3, 0x8000, 0, 16), [0xFFFFFFFE, 0xFFFFFFFF]),
    "S = 0 has nothing to round": ((7, 3, -1, 0), [20] * 2),
    "S = 1": ((5, 1, 10, 1), [12, 13]),
    "the sum wraps after rounding": ((1, 0x8000, MAX, 16), [0x7FFFFFFF, 0x80000000]),
}


@pytest.mark.parametrize("bank", ["v", "s"])
@pytest.mark.parametrize(("operands", "expected"), CASES.values(), ids=CASES.keys())
def test_fma_instruction(operands, expected, bank):
    a, b, c, shift = operands
    r = bank
    source = f"MOVI s9, {BASE}\nMOVI {r}0, {a}\nMOVI {r}1, {b}\nMOVI {r}2, {c}\n"
    for n, modifier in enumerate(["", ".rnd"]):
        source += f"FMA.i32{modifier} {r}3, {r}0, {r}1, {r}2, {shift}\n"
        source += f"ST.b32.glob [s9 + sr_zero + {4 * n}], {r}3\n"
    core = start(source + "EXIT")
    core.run()
    assert words_at(core, 2) == expected


def test_the_type_says_if_the_factors_are_signed():
    source = f"""
        MOVI s9, {BASE}
        FMA.u32 v0, c_neg_one, c_neg_one, sr_zero, 32
        FMA.i32 v1, c_neg_one, c_neg_one, sr_zero, 32
        ST.b32.glob [s9 + sr_zero + 0], v0
        ST.b32.glob [s9 + sr_zero + 4], v1
        EXIT
    """
    core = start(source)
    core.run()
    assert words_at(core, 2) == [0xFFFFFFFE, 0]
