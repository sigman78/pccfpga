"""Exhaustive measurements of `f16` and the `SFU`, behind DEC-058 to DEC-061.

Usage: python -m tools.study_f16

All arithmetic is exact (fractions, integers and 50-digit decimals), so the tables printed here can
become the normative SFU tables.
"""

import random
from decimal import Decimal, localcontext
from fractions import Fraction
from math import isqrt

STEPS = 1024  # table entries, one per f16 mantissa or per step of a quarter turn
NORMALS = range(0x0400, 0x7C00)  # positive normal f16 values
PI = Decimal("3.14159265358979323846264338327950288419716939937510")


def value(bits: int) -> Fraction:
    """Exact value of a finite f16, with denormals read as zero."""
    exponent, mantissa = bits >> 10 & 31, bits & 1023
    if exponent == 0:
        return Fraction(0)
    magnitude = Fraction(1024 + mantissa) * Fraction(2) ** (exponent - 25)
    return -magnitude if bits >> 15 else magnitude


def nearest(x: Fraction) -> int:
    """Round to the nearest f16, ties to even, then flush a denormal result to zero."""
    sign, x = 0x8000 if x < 0 else 0, abs(x)
    if x == 0:
        return 0
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if Fraction(2) ** exponent > x:
        exponent -= 1
    mantissa = round(x / Fraction(2) ** (exponent - 10))  # round() ties to even
    if mantissa == 2048:
        mantissa, exponent = 1024, exponent + 1
    if exponent > 15:
        return sign | 0x7C00
    if exponent < -14:
        return sign
    return sign | exponent + 15 << 10 | mantissa - 1024


def reciprocal_root(x: Fraction) -> int:
    """The f16 nearest to x ** -0.5."""
    root = isqrt((x.denominator << 120) // x.numerator)
    return nearest(Fraction(2 * root + 1, 1 << 61))  # the extra half step records inexactness


def sine(turns: Fraction) -> Decimal:
    """sin(2 * pi * turns) by its Taylor series."""
    with localcontext() as context:
        context.prec = 50
        angle = 2 * PI * turns.numerator / turns.denominator
        term = total = angle
        n = 1
        while abs(term) > Decimal(10) ** -40:
            term *= -angle * angle / ((n + 1) * (n + 2))
            total, n = total + term, n + 2
        return total


def study_rcp() -> None:
    table = [nearest(Fraction(1024, 1024 + m)) for m in range(STEPS)]
    wrong, flushed = 0, []
    for bits in NORMALS:
        want = nearest(1 / value(bits))
        entry = table[bits & 1023]
        exponent = (entry >> 10) + 15 - (bits >> 10)
        wrong += want != (exponent << 10 | entry & 1023 if exponent > 0 else 0)
        if want == 0:
            flushed.append(float(value(bits)))
    print(f"RCP: {wrong} of {len(NORMALS)} inputs differ from correct rounding")
    print(f"RCP: {len(flushed)} inputs give 0, from {min(flushed)} up")


def study_rsq() -> None:
    tables = [
        [reciprocal_root(Fraction(1024 + m, 1024) * 2**odd) for m in range(STEPS)] for odd in (0, 1)
    ]
    wrong = 0
    for bits in NORMALS:
        exponent = (bits >> 10) - 15
        odd = exponent & 1
        entry = tables[odd][bits & 1023]
        wrong += entry - (exponent - odd) // 2 * 1024 != reciprocal_root(value(bits))
    print(f"RSQ: {wrong} of {len(NORMALS)} inputs differ from correct rounding")


def study_sin() -> None:
    table = [nearest(Fraction(sine(Fraction(i, 4 * STEPS)))) for i in range(STEPS)] + [0x3C00]
    worst = (0.0, 0.0)
    for bits in range(0x0400, 0x3C00):  # one turn; larger inputs repeat it
        x = value(bits)
        phase = int(x * 4 * STEPS + Fraction(1, 2)) % (4 * STEPS)
        quadrant, step = divmod(phase, STEPS)
        result = value(table[STEPS - step if quadrant & 1 else step])
        result = -result if quadrant & 2 else result
        worst = max(worst, (abs(float(Fraction(sine(x)) - result)), float(x)))
    width = max(table[:-1]).bit_length()
    print(f"SIN: largest absolute error {worst[0]:.2e} at {worst[1]}; entries need {width} bits")
    print(f"SIN: inputs below {float(Fraction(1, 8 * STEPS))} turns give 0")


def study_fma() -> None:
    rng, count, differ = random.Random(1), 50_000, 0
    for _ in range(count):
        a, b, c = (value(rng.randrange(0x3000, 0x4800) | rng.randrange(2) << 15) for _ in "abc")
        differ += nearest(a * b + c) != nearest(value(nearest(a * b)) + c)
    print(f"FMA: rounding twice changes {differ / count:.0%} of results for inputs in 0.125 to 8")


def study_newton() -> None:
    """q16 reciprocal of 1 to 16: f16 estimate, then one Newton step in fixed point."""
    before = after = 0.0
    for d in range(1 << 16, 1 << 20, 37):
        r = int(value(nearest(1 / value(nearest(Fraction(d, 1 << 16))))) * (1 << 16))
        error = (2 << 16) - ((d * r + (1 << 15)) >> 16)
        refined = (r * error + (1 << 15)) >> 16
        before = max(before, abs(r - 2**32 / d))
        after = max(after, abs(refined - 2**32 / d))
    print(f"Newton: error falls from {before:.1f} to {after:.1f} units of 2^-16")


if __name__ == "__main__":
    study_rcp()
    study_rsq()
    study_sin()
    study_fma()
    study_newton()
