"""f16 arithmetic, conversion, SFU, SHFL and register halves (ISA-070 to ISA-075, ISA-089).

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
from sim.isa import load
from sim.sanitizers import PoisonError
from tools import study_f16 as exact

NAN = 0x7E00
ALL = np.arange(1 << 16, dtype=np.uint16)
EDGES = [0, 1, 0x3FF, 0x400, 0x401, 0x3800, 0x3BFF, 0x3C00, 0x3C01, 0x4200, 0x7BFF, 0x7C00]
EDGES += [x | 0x8000 for x in EDGES] + [NAN, 0x7C01, 0xFFFF]
FORMATS = {"u32": 0, "i32": 0, "q16_16": 16, "q8_24": 24}
TYPES = load().type_tables["types"]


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


@pytest.mark.parametrize("source", FORMATS)
def test_convert_to_f16(source):
    """ISA-073: always to nearest even."""
    rng = random.Random(source)
    words = [0, 1, 0x3FF, 0x400, 2049, 2051, 65504, 65519, 65520, 70000, 0x7FFFFFFF, 0x80000000]
    words += [0xFFFFFFFF, 0xFFFFF7FF]
    words += [rng.randrange(1 << 32) >> rng.randrange(32) for _ in range(5000)]
    for word in words:
        n = word - (1 << 32) if source != "u32" and word >> 31 else word
        expected = exact.nearest(Fraction(n, 1 << FORMATS[source]))
        assert f16.from_fixed(word, TYPES[source]) == expected, hex(word)


@pytest.mark.parametrize("rnd", [False, True])
@pytest.mark.parametrize("target", FORMATS)
def test_convert_from_every_f16(target, rnd):
    """ISA-073: float64 holds every intermediate value exactly."""
    x = reals(ALL)
    finite = np.isfinite(x)
    scaled = np.floor(np.where(finite, x, 0) * 2.0 ** FORMATS[target] + (0.5 if rnd else 0))
    low, high = (0, 2**32 - 1) if target == "u32" else (-(2**31), 2**31 - 1)
    wrapped = scaled.astype(np.int64) % (1 << 32)
    limits = np.where(np.isnan(x), 0, np.where(x > 0, high, low))
    clamped = np.where(finite, np.clip(scaled, low, high), limits).astype(np.int64) % (1 << 32)
    for sat, expected in [(False, wrapped), (True, clamped)]:
        results = [f16.to_fixed(n, TYPES[target], rnd, sat) for n in range(1 << 16)]
        assert results == expected.tolist()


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


# Programs. A and B hold different values in each half: 1.5 and -2, 3 and 0.25.
A, B, C = 0xC0003E00, 0x34004200, 0x3C004000
VALUES = {0x3E00: 1.5, 0xC000: -2.0, 0x4200: 3.0, 0x3400: 0.25, 0x4000: 2.0, 0x3C00: 1.0}
OPERATIONS = {
    "ADD": lambda a, b: a + b,
    "SUB": lambda a, b: a - b,
    "MIN": min,
    "MAX": max,
    "FMA": lambda a, b, c: a * b + c,
}


def bits(x):
    return int(np.float16(x).view(np.uint16))


@pytest.mark.parametrize("bank", ["v", "s"])
@pytest.mark.parametrize("name", OPERATIONS)
def test_every_selection_of_halves(name, bank):
    """ISA-070 and DEC-055: each selector picks its half, and the other half of rd survives."""
    words = [A, B, C][: 3 if name == "FMA" else 2]
    count = len(words)
    lines, expected = [], []
    for choice in range(2 ** (count + 1)):
        sources = ", ".join(f"{bank}{n}{'.h' if choice >> n + 1 & 1 else ''}" for n in range(count))
        lines += [f"MOVI {bank}4, 0xAAAA5555"]
        lines += [f"{name}.f16 {bank}4{'.h' if choice & 1 else ''}, {sources}"]
        lines += [f"ST.b32.glob [s9 + sr_zero + {4 * choice}], {bank}4"]
        halves = [
            VALUES[w >> 16 if choice >> n + 1 & 1 else w & 0xFFFF] for n, w in enumerate(words)
        ]
        result = bits(OPERATIONS[name](*halves))
        expected.append(result << 16 | 0x5555 if choice & 1 else 0xAAAA0000 | result)
    sources = ", ".join(f"{bank}{n}" for n in range(count))
    lines += [f"{name}.f16x2 {bank}4, {sources}", f"ST.b32.glob [s9 + sr_zero + 64], {bank}4"]
    low, high = (OPERATIONS[name](*(VALUES[w >> s & 0xFFFF] for w in words)) for s in (0, 16))
    setup = [f"MOVI {bank}{n}, {w}" for n, w in enumerate(words)]
    core = start("\n".join([f"MOVI s9, {BASE}", *setup, *lines, "EXIT"]))
    core.run()
    assert words_at(core, len(expected)) == expected
    assert words_at(core, 1, BASE + 64) == [bits(high) << 16 | bits(low)]


@pytest.mark.parametrize("bank", ["v", "s"])
def test_convert_and_sfu_halves(bank):
    source = f"""
        MOVI {bank}0, {A}
        MOVI {bank}1, 0xAAAA5555
        CVT.i32.f16 {bank}2, {bank}0.h
        CVT.q16_16.f16 {bank}3, {bank}0
        CVT.f16.i32 {bank}1.h, {bank}2
        SFU.f16.rcp {bank}1, {bank}0.h
        SFU.f16.rcp {bank}0.h, {bank}0.h
        EXIT
    """
    core = start(source)
    core.dispatch()
    warp = core.ready[0]
    core.run()
    held = warp.sgprs if bank == "s" else core.vgprs[7]
    assert held[:4] == [0xB8003E00, 0xC000B800, 0xFFFFFFFE, 0x18000]


def test_compare_selects_halves_per_lane():
    source = f"""
        MOVI v0, {A}
        CVT.f16.i32 v1, sr_lane_id
        CMP.f16.lt p1, v1, v0
        CMP.f16.lt p2, v0.h, v1
        VOTE.ballot s0, p1
        VOTE.ballot s1, p2
        EXIT
    """
    core = start(source)
    core.dispatch()
    warp = core.ready[0]
    core.run()
    assert warp.sgprs[:2] == [0b11, 0xFF]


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


# Validity of halves (ISA-089)


@pytest.mark.parametrize(
    ("use", "poisoned"),
    [
        ("ADD.f16 v1, v0, v0", None),
        ("ADD.f16 v1, v0, v0.h", "v0.h"),
        ("ADD.f16x2 v1, v0, v0", "v0.h"),
        ("OR.u32 v1, v0, v0", "v0.h"),
        ("ST.u16.glob [s0 + sr_zero + 0], v0", None),
        ("ST.b32.glob [s0 + sr_zero + 0], v0", "v0.h"),
        ("PACK.u32.h16 v1, v0, v0", None),
        ("PACK.u32.rgb8 v1, v0, v0, v0, 0", None),
        ("PACK.u32.rgb8.sat v1, v0, v0, v0, 0", "v0.h"),
        ("UNPACK.u8 v1, v0, 1", None),
        ("UNPACK.u8 v1, v0, 2", "v0.h"),
        ("UNPACK.u16 v1, v0, 1", "v0.h"),
        ("CVT.f16.i32 v0.h, c_one\nADD.f16x2 v1, v0, v0", None),
        ("SEL.f16 v1, v0, v0, p0\nADD.f16 v1, v1, v1", None),
        ("SHFL.f16.xor v1, v0, c_one\nADD.f16 v1, v1, v1.h", "v1.h"),
        ("SHFL.u32.idx v1, v0, sr_zero", "v0.h"),
    ],
)
def test_half_written_register(use, poisoned):
    source = f"MOVI s0, {BASE}\nCVT.f16.i32 v0, c_three\n{use}\nEXIT"
    if poisoned:
        with pytest.raises(PoisonError, match=f"uninitialized {poisoned} lane 0"):
            start(source).run()
    else:
        start(source).run()


def test_a_second_write_to_the_same_half_does_not_validate_the_other():
    source = "CVT.f16.i32 s0.h, c_one\nCVT.f16.i32 s0.h, c_two\n"
    core = start(source + "ADD.f16 s1, s0.h, s0.h\nEXIT")
    core.dispatch()
    warp = core.ready[0]
    core.run()
    assert warp.sgprs[1].value == bits(4.0)
    with pytest.raises(PoisonError, match="uninitialized s0.l"):
        start(source + "ADD.f16 s1, s0, s0\nEXIT").run()


def test_trace_names_the_half():
    """SIM-007: the RTL does not know the half it keeps."""
    records = []
    source = """
        MOVI v0, 0x12345678
        CVT.f16.i32 v0.h, c_one
        CVT.f16.i32 s0, c_two
        CVT.f16.i32 v1, c_one
        SHFL.f16.xor v2, v1, c_one
        ADD.f16x2 v3, v0, v0
        EXIT
    """
    start(source, trace=records.append).run()
    writes = [r["rd_writes"] for r in records]
    assert writes[1:5] == [
        {"v0.h": [0x3C00] * 8},
        {"s0.l": 0x4000},
        {"v1.l": [0x3C00] * 8},
        {"v2.l": [0x3C00] * 8, "v2.h": [None] * 8},
    ]
    assert list(writes[5]) == ["v3"]
