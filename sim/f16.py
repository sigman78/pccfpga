"""Bit-exact `f16` arithmetic (ISA-063, ISA-064, ISA-071 to ISA-074).

Every finite f16 is a whole number of units of 2**-24, so Python integers hold all intermediate
results exactly. `encode` is the only place that rounds.
"""

import struct
from functools import cache
from math import isqrt

NAN = 0x7E00
INFINITY = 0x7C00
ONE = 0x3C00
SIGN = 0x8000
UNIT = 24  # a finite f16 is n * 2**-UNIT
STEPS = 1024  # entries per SFU table
WORD = 0xFFFFFFFF


def encode(n: int, scale: int, negative_zero: bool = False) -> int:
    """The f16 nearest to `n * 2**-scale`, ties to even, with denormal results flushed to zero."""
    if n == 0:
        return SIGN if negative_zero else 0
    sign, n = SIGN if n < 0 else 0, abs(n)
    exponent = n.bit_length() - 1 - scale
    drop = n.bit_length() - 11
    if drop <= 0:
        mantissa = n << -drop
    else:
        mantissa, rest, half = n >> drop, n & (1 << drop) - 1, 1 << drop - 1
        if rest > half or (rest == half and mantissa & 1):
            mantissa += 1
        if mantissa == 2048:
            mantissa, exponent = 1024, exponent + 1
    if exponent > 15:
        return sign | INFINITY
    if exponent < -14:
        return sign
    return sign | exponent + 15 << 10 | mantissa - 1024


def is_nan(a: int) -> bool:
    return a & 0x7FFF > INFINITY


def from_text(text: str) -> int:
    """The bits of the f16 nearest to a decimal number. ValueError if there is none."""
    try:
        return int.from_bytes(struct.pack("<e", float(text)), "little")
    except OverflowError:
        raise ValueError(f"{text} is too large for an f16") from None


def to_text(a: int) -> str | None:
    """The shortest decimal number that gives these bits, with a point. None if it is not finite."""
    if a & 0x7FFF >= INFINITY:
        return None
    value = struct.unpack("<e", a.to_bytes(2, "little"))[0]
    numbers = (float(f"{value:.{n}g}") for n in range(1, 6))
    # Fewer digits may round the largest numbers up, out of the range.
    return next(
        (repr(n) for n in numbers if abs(n) < 65520 and from_text(repr(n)) == a), repr(value)
    )


def _flush(a: int) -> int:
    return a if a & INFINITY else a & SIGN


def _is_infinite(a: int) -> bool:
    return a & 0x7FFF == INFINITY


def _units(a: int) -> int:
    """A finite f16 in units of 2**-24. Denormals count as zero."""
    exponent = a >> 10 & 31
    n = (1024 + (a & 1023)) << exponent - 1 if exponent else 0
    return -n if a & SIGN else n


def fma(a: int, b: int, c: int) -> int:
    """`a * b + c`, rounded once."""
    a, b, c = _flush(a), _flush(b), _flush(c)
    if is_nan(a) or is_nan(b) or is_nan(c):
        return NAN
    product_sign = (a ^ b) & SIGN
    if _is_infinite(a) or _is_infinite(b):
        if 0 in (a & 0x7FFF, b & 0x7FFF) or (_is_infinite(c) and c & SIGN != product_sign):
            return NAN
        return product_sign | INFINITY
    if _is_infinite(c):
        return c
    # If the sum is 0 and both signs are negative, both terms are -0.
    total = _units(a) * _units(b) + (_units(c) << UNIT)
    return encode(total, 2 * UNIT, negative_zero=bool(product_sign & c))


def add(a: int, b: int) -> int:
    return fma(a, ONE, b)


def sub(a: int, b: int) -> int:
    return fma(a, ONE, b ^ SIGN)


def _order(a: int) -> int:
    """Sort key in which -0 comes just before +0."""
    return ~(a & 0x7FFF) if a & SIGN else a


def _pick(a: int, b: int, choose) -> int:
    numbers = [_flush(x) for x in (a, b) if not is_nan(x)]
    return choose(numbers, key=_order) if numbers else NAN


def minimum(a: int, b: int) -> int:
    return _pick(a, b, min)


def maximum(a: int, b: int) -> int:
    return _pick(a, b, max)


def compare(form: str, a: int, b: int) -> bool:
    if is_nan(a) or is_nan(b):
        return form == "ne"
    # Infinity gets a value beyond every finite one.
    x, y = (
        (-1 if n & SIGN else 1) << 48 if _is_infinite(n) else _units(n)
        for n in (_flush(a), _flush(b))
    )
    return {"eq": x == y, "ne": x != y, "lt": x < y, "le": x <= y}[form]


def from_int(word: int, signed: bool, fraction: int = 0) -> int:
    """The f16 nearest to a 32-bit integer with `fraction` bits behind the point."""
    return encode(word - (1 << 32) if signed and word >> 31 else word, fraction)


def to_int(a: int, signed: bool, fraction: int = 0, rnd: bool = False) -> int:
    """`a * 2**fraction` as a 32-bit integer, rounded down or half up, and clamped."""
    low, high = (-(1 << 31), (1 << 31) - 1) if signed else (0, WORD)
    if is_nan(a):
        return 0
    if _is_infinite(a):
        return (low if a & SIGN else high) & WORD
    value = (_units(a) << fraction) + ((1 << UNIT - 1) if rnd else 0) >> UNIT
    return max(low, min(high, value)) & WORD


def to_unorm8(a: int) -> int:
    """0.0 to 1.0 as 0 to 255, rounded to the nearest and clamped. The only tie is 0.5: 128."""
    if is_nan(a) or a & SIGN:
        return 0
    if a >= ONE:
        return 255
    return (_units(a) * 255 >> UNIT - 1) + 1 >> 1


def from_unorm8(byte: int) -> int:
    """The f16 nearest to `byte / 255`. No byte is halfway between two of them."""
    return encode(byte * 0x01010101, 32)


# SFU. The tables are normative: the RTL will be loaded with the same contents.


@cache
def rcp_table() -> list[int]:
    """1 / (1 + m / 1024) for each mantissa m."""
    entries = []
    for m in range(STEPS):
        quotient, rest = divmod(1 << 60, 1024 + m)
        entries.append(encode(2 * quotient + bool(rest), 51))  # the last bit records inexactness
    return entries


@cache
def rsq_table(odd: int) -> list[int]:
    """1 / sqrt(2**odd * (1 + m / 1024)) for each mantissa m."""
    entries = []
    for m in range(STEPS):
        square, rest = divmod(1 << 110, (1024 + m) << odd)
        root = isqrt(square)
        entries.append(encode(2 * root + bool(rest or root * root != square), 51))
    return entries


@cache
def sin_table() -> list[int]:
    """sin(pi / 2 * i / 1024) for i from 0 to 1024."""
    bits = 120
    pi = 0x3243F6A8885A308D313198A2E037073  # with 120 fraction bits
    entries = []
    for i in range(STEPS + 1):
        angle = pi * i // (2 * STEPS)
        square = angle * angle >> bits
        term = total = angle
        n = 1
        while term:
            term = -(term * square >> bits) // ((n + 1) * (n + 2))
            if abs(term) <= 1:
                break
            total, n = total + term, n + 2
        entries.append(encode(total, bits))
    return entries


def _sine(a: int, cosine: bool) -> int:
    if a & INFINITY == INFINITY:
        return NAN
    phase = (abs(_units(a)) * 4 * STEPS + (1 << UNIT - 1) >> UNIT) + (STEPS if cosine else 0)
    quadrant, i = divmod(phase % (4 * STEPS), STEPS)
    magnitude = sin_table()[STEPS - i if quadrant & 1 else i]
    negative = (quadrant >= 2) != (bool(a & SIGN) and not cosine)
    return magnitude | SIGN if negative and magnitude else magnitude


def _rcp(a: int) -> int:
    sign, exponent = a & SIGN, a >> 10 & 31
    if exponent in (0, 31):
        return NAN if is_nan(a) else sign | (0 if exponent else INFINITY)
    entry = rcp_table()[a & 1023]
    result = (entry >> 10) + 15 - exponent
    return sign | (result << 10 | entry & 1023 if result > 0 else 0)


def _rsq(a: int) -> int:
    sign, exponent = a & SIGN, a >> 10 & 31
    if exponent == 0:
        return sign | INFINITY
    if sign or is_nan(a):
        return NAN
    if exponent == 31:
        return 0
    odd = exponent - 15 & 1
    return rsq_table(odd)[a & 1023] - ((exponent - 15 - odd) // 2 << 10)


SFU = {
    "rcp": _rcp,
    "rsq": _rsq,
    "sin": lambda a: _sine(a, cosine=False),
    "cos": lambda a: _sine(a, cosine=True),
}
