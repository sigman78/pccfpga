"""NumPy model of the f16 rules in ISA-071, for the references of stress kernels.

Values are float64 arrays that hold f16 values. np.float16 does not fit, because it keeps denormals.
tests/test_stress.py compares this model with the exact one in tools/study_f16.py.
"""

import numpy as np

Array = np.ndarray


def nearest(x: Array) -> Array:
    """Round to 11 significant bits, ties to even. Then flush small results and overflow."""
    mantissa, exponent = np.frexp(x)
    rounded = np.ldexp(np.rint(np.ldexp(mantissa, 11)), exponent - 11)
    rounded = np.where(np.abs(rounded) < 2.0**-14, np.copysign(0.0, x), rounded)
    return np.where(np.abs(rounded) > 65504, np.copysign(np.inf, x), rounded)


def add(a: Array, b: Array) -> Array:
    """a + b. Raises ArithmeticError if float64 cannot hold the sum exactly."""
    total = np.asarray(a + b)
    part = total - a  # Knuth's error term: 0 if and only if the sum is exact
    with np.errstate(invalid="ignore"):
        error = (a - (total - part)) + (b - part)
    if np.any(error[np.isfinite(total)]):
        raise ArithmeticError("this sum needs more than float64")
    return nearest(total)


def fma(a: Array, b: Array, c: Array) -> Array:
    """a * b + c, rounded once. The product of two f16 values is exact in float64."""
    return add(np.asarray(a * b), c)


def rsq(x: Array) -> Array:
    """1 / sqrt(x) for x >= 0."""
    with np.errstate(divide="ignore"):
        return nearest(1 / np.sqrt(x))


def rcp(x: Array) -> Array:
    """1 / x."""
    with np.errstate(divide="ignore"):
        return nearest(1 / np.asarray(x))


def unorm8(x: Array) -> Array:
    """0.0 to 1.0 as a byte, like PACK.f16.rgb8 (ISA-063)."""
    return np.floor(np.clip(x, 0.0, 1.0) * 255 + 0.5).astype(np.int64)


def bits(x: float) -> int:
    """Encoding of a value that is an f16 already."""
    return int(np.float16(x).view(np.uint16))
