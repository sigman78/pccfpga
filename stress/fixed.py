"""NumPy model of fixed-point arithmetic, for the references of stress kernels.

Values are int64 arrays that hold the words of i32, q16.16 or q8.24. The names say how to round.
"""

import numpy as np

from stress import half

Array = np.ndarray
Q16, Q24 = 16, 24  # bits behind the point


def wrap(x: Array) -> Array:
    """The low 32 bits, with their sign."""
    return (np.asarray(x) + (1 << 31) & 0xFFFFFFFF) - (1 << 31)


def down(x: Array, bits: int) -> Array:
    """Drop bits behind the point, rounding down."""
    return wrap(np.asarray(x) >> bits)


def near(x: Array, bits: int) -> Array:
    """Drop bits behind the point, rounding half up."""
    return wrap(np.asarray(x) + (1 << bits - 1) >> bits)


def to_half(x: Array, bits: int) -> Array:
    """An f16 from a word with `bits` behind the point."""
    return half.nearest(np.asarray(x) / 2.0**bits)


def from_half(x: Array, bits: int) -> Array:
    """A word with `bits` behind the point from an f16, rounded down (ISA-073)."""
    return wrap(np.floor(np.asarray(x) * 2.0**bits).astype(np.int64))


def from_half_near(x: Array, bits: int) -> Array:
    """The same, but rounded half up."""
    return wrap(np.floor(np.asarray(x) * 2.0**bits + 0.5).astype(np.int64))


def constant(x: float, bits: int) -> int:
    """The nearest word."""
    return int(np.floor(x * 2.0**bits + 0.5))
