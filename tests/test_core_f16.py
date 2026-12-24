"""f16 arithmetic, SFU and SHFL (ISA-070 to ISA-075). Conversions are in test_core_convert.py.

References are NumPy and the exact rational arithmetic in tools/study_f16.py. Neither shares
code with sim/f16.py.
"""

import math
import random
from fractions import Fraction

import numpy as np
import pytest
from test_core import BASE, start, words_at

from sim import f16
from sim.sanitizers import PoisonError
from tools import study_f16 as exact

NAN = 0x7E00
ALL = np.arange(1 << 16, dtype=np.uint16)
EDGES = [0, 1, 0x3FF, 0x400, 0x401, 0x3800, 0x3BFF, 0x3C00, 0x3C01, 0x4200, 0x7BFF, 0x7C00]
EDGES += [x | 0x8000 for x in EDGES] + [NAN, 0x7C01, 0xFFFF]


def flushed(bits):
    """Denormals become zeros of the same sign."""
    bits = np.asarray(bits, np.uint16)
    return np.where(bits & 0x7C00, bits, bits & 0x8000).astype(np.uint16)


def reals(bits):
    """Values as float64, which holds every f16 exactly."""
    return flushed(bits).view(np.float16).astype(np.float64)


def canonical(values):
    """float16 results as bits, with one NaN and no denormals."""
    values = np.asarray(values, np.float16)
    return np.where(np.isnan(values), NAN, flushed(values.view(np.uint16)))


def operands(count, arity, seed=0):
    """All combinations of a few edges, then random values, many of them of similar size."""
    rng = random.Random(seed)
    grid = np.array(np.meshgrid(*[EDGES] * arity)).reshape(arity, -1).T
    near = [
        [rng.randrange(0x3000, 0x4800) | rng.randrange(2) << 15 for _ in range(arity)]
        for _ in range(count)
    ]
    anything = [[rng.randrange(1 << 16) for _ in range(arity)] for _ in range(count)]
    return np.vstack([grid, near, anything]).astype(np.uint16)


@pytest.mark.parametrize(("name", "ufunc"), [("add", np.add), ("sub", np.subtract)])
def test_add_and_sub(name, ufunc):
    """ISA-071 and ISA-072. NumPy rounds a float16 sum once, to nearest even."""
    pairs = operands(20_000, 2)
    a, b = (flushed(pairs[:, n]).view(np.float16) for n in (0, 1))
    with np.errstate(all="ignore"):
        expected = canonical(ufunc(a, b))
    function = getattr(f16, name)
    assert [function(int(x), int(y)) for x, y in pairs] == expected.tolist()


def test_fma_rounds_once():
    """ISA-072: float64 settles the special cases, and rational arithmetic the rounding."""
    for a, b, c in operands(15_000, 3).tolist():
        x, y, z = (float(reals(n)) for n in (a, b, c))
        with np.errstate(all="ignore"):
            rough = x * y + z
        if math.isnan(rough):
            expected = NAN
        elif math.isinf(rough):
            expected = 0x7C00 if rough > 0 else 0xFC00
        elif rough == 0:
            expected = 0x8000 if math.copysign(1, rough) < 0 else 0
        else:
            expected = exact.nearest(Fraction(x) * Fraction(y) + Fraction(z))
        assert f16.fma(a, b, c) == expected, f"{a:#x} * {b:#x} + {c:#x}"


def test_min_and_max():
    pairs = operands(10_000, 2)
    a, b = reals(pairs[:, 0]), reals(pairs[:, 1])
    for function, ufunc, zero_sign in [
        (f16.minimum, np.fmin, np.bitwise_or),
        (f16.maximum, np.fmax, np.bitwise_and),
    ]:
        expected = canonical(ufunc(a, b).astype(np.float16))
        # NumPy may return either zero; ISA-072 puts -0 below +0.
        both_zero = (a == 0) & (b == 0)
        expected[both_zero] = zero_sign(pairs[:, 0], pairs[:, 1])[both_zero] & 0x8000
        assert [function(int(x), int(y)) for x, y in pairs] == expected.tolist()


def test_compare():
    pairs = operands(10_000, 2)
    a, b = reals(pairs[:, 0]), reals(pairs[:, 1])
    for form, ufunc in [
        ("eq", np.equal),
        ("ne", np.not_equal),
        ("lt", np.less),
        ("le", np.less_equal),
    ]:
        results = [f16.compare(form, int(x), int(y)) for x, y in pairs]
        assert results == ufunc(a, b).tolist(), form


def test_every_reciprocal():
    """ISA-074: correctly rounded for all normal inputs."""
    for bits in exact.NORMALS:
        x = exact.value(bits)
        assert f16.SFU["rcp"](bits) == exact.nearest(1 / x)
        assert f16.SFU["rcp"](bits | 0x8000) == exact.nearest(-1 / x)
        assert f16.SFU["rsq"](bits) == exact.reciprocal_root(x)


def test_every_sine():
    """ISA-074: the stated formula with an independent table, then the stated error bound."""
    table = [exact.nearest(Fraction(exact.sine(Fraction(i, 4096)))) for i in range(1024)]
    table.append(0x3C00)
    finite = [n for n in range(1 << 16) if n & 0x7C00 != 0x7C00]
    x = reals(finite)
    for name, offset, function in [("sin", 0, np.sin), ("cos", 1024, np.cos)]:
        results = [f16.SFU[name](n) for n in finite]
        phases = (np.floor(np.abs(x) * 4096 + 0.5) + offset) % 4096
        for bits, phase, result in zip(finite, phases.astype(int).tolist(), results, strict=True):
            entry = table[1024 - phase % 1024 if phase // 1024 % 2 else phase % 1024]
            negative = (phase >= 2048) != (name == "sin" and bits >= 0x8000)
            assert result == (entry | 0x8000 if negative and entry else entry)
        error = np.abs(reals(results) - function(2 * np.pi * (x % 1)))
        assert error.max() < 0.0009


# From the table of special inputs in ISA-074.
SPECIAL = {
    "rcp": {0: 0x7C00, 0x8000: 0xFC00, 0x7C00: 0, 0xFC00: 0x8000, 0x7C01: NAN, 0x7801: 0},
    "rsq": {0: 0x7C00, 0x8000: 0xFC00, 0x7C00: 0, 0xFC00: NAN, 0xBC00: NAN, 0xFFFF: NAN},
    "sin": {0: 0, 0x8000: 0, 0x7C00: NAN, 0xFC00: NAN, NAN: NAN, 0x3400: 0x3C00, 0xB400: 0xBC00},
    "cos": {0: 0x3C00, 0x8000: 0x3C00, 0x7C00: NAN, 0xFC00: NAN, NAN: NAN, 0x3800: 0xBC00},
}


@pytest.mark.parametrize("name", SPECIAL)
def test_special_inputs(name):
    assert {n: f16.SFU[name](n) for n in SPECIAL[name]} == SPECIAL[name]


# Programs. The upper half of each word is something else, which no instruction may read.
A, B, C = 0xC0003E00, 0x34004200, 0x3C004000
OPERATIONS = {
    "ADD": 1.5 + 3.0,
    "SUB": 1.5 - 3.0,
    "MIN": 1.5,
    "MAX": 3.0,
    "FMA": 1.5 * 3.0 + 2.0,
}


def bits(x):
    return int(np.float16(x).view(np.uint16))


@pytest.mark.parametrize("bank", ["v", "s"])
def test_only_the_low_half_counts(bank):
    """ISA-070 and DEC-096: operands ignore [31:16] and results have 0 there."""
    lines, r = [f"MOVI s9, {BASE}"], bank
    lines += [f"MOVI {r}{n}, {word}" for n, word in enumerate((A, B, C))]
    lines += [f"ADD.f16 {r}5, {r}1, sr_zero"]  # to copy without the upper half
    for n, name in enumerate(OPERATIONS):
        third = f", {r}2" if name == "FMA" else ""
        lines += [f"MOVI {r}4, 0xAAAA5555", f"{name}.f16 {r}4, {r}0, {r}1{third}"]
        lines += [f"ST.b32.glob [s9 + sr_zero + {4 * n}], {r}4"]
    lines += [f"SFU.f16.rcp {r}4, {r}2", f"ST.b32.glob [s9 + sr_zero + 20], {r}4"]
    core = start("\n".join([*lines, "EXIT"]))
    core.run()
    assert words_at(core, 6) == [*map(bits, OPERATIONS.values()), bits(0.5)]


def test_compare_ignores_the_upper_half():
    source = f"""
        MOVI v0, {A}
        ITOF.i32 v1, sr_lane_id, 0
        CMP.f16.lt p1, v1, v0
        VOTE.ballot s0, p1
        EXIT
    """
    core = start(source)
    core.dispatch()
    warp = core.ready[0]
    core.run()
    assert warp.sgprs[0] == 0b11


@pytest.mark.parametrize("operation", ["SEL.f16 v1, v0, v0, p0", "SHFL.f16.idx v1, v0, sr_zero"])
def test_moves_clear_the_upper_half_too(operation):
    """ISA-070 has no exceptions. The f16 itself is copied, also if it is a denormal."""
    core = start(f"MOVI v0, 0xC0000005\n{operation}\nEXIT")
    core.run()
    assert core.vgprs[0][1] == 5


# SHFL


def shuffled(source):
    core = start(source)
    core.run()
    return [core.vgprs[lane][1] for lane in range(8)]


def test_shuffle_modes():
    """ISA-075. Bits 31:3 of rs2 are ignored."""
    setup = "MOVI v0, 100\nADD.u32 v0, v0, sr_lane_id\n"
    for number, by in [("c_one", 1), ("c_two", 2), ("c_four", 4), ("c_neg_one", 7)]:
        result = shuffled(f"{setup}SHFL.u32.xor v1, v0, {number}\nEXIT")
        assert result == [100 + (lane ^ by) for lane in range(8)]
    assert shuffled(f"{setup}SHFL.u32.idx v1, v0, c_three\nEXIT") == [103] * 8
    reverse = "SUB.u32 v2, c_neg_one, sr_lane_id\nSHFL.u32.idx v1, v0, v2\n"
    assert shuffled(f"{setup}{reverse}EXIT") == [107 - lane for lane in range(8)]
    in_place = "ADD.u32 v1, v0, sr_zero\nSHFL.u32.xor v1, v1, c_one\n"
    assert shuffled(f"{setup}{in_place}EXIT") == [100 + (lane ^ 1) for lane in range(8)]


def test_shuffle_reads_inactive_lanes_and_writes_active_ones():
    """DEC-060."""
    source = """
        ADD.u32 v0, sr_lane_id, c_eight
        MOVI v1, 0
        MOVI s0, 0x0F
        SETEXEC s0
        ADD.u32 v0, v0, c_sixteen
        CMP.u32.ne p1, sr_lane_id, sr_zero
        @p1 SHFL.u32.xor v1, v0, c_four
        MOVI s0, 0xFF
        SETEXEC s0
        EXIT
    """
    assert shuffled(source) == [0, 13, 14, 15, 0, 0, 0, 0]


def test_shuffle_from_a_lane_never_written():
    source = """
        CMP.u32.lt p1, sr_lane_id, c_four
        @p1 MOVI v0, 1
        SHFL.u32.xor v1, v0, c_four
        EXIT
    """
    with pytest.raises(PoisonError, match="v0 lane 4"):
        start(source).run()
