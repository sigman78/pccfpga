"""Advanced: a plasma effect in f16, with sin, cos and rsq from the SFU.

Three waves are added: one along x, one along y and one around the center. Cosines a third of a turn
apart then turn the sum into red, green and blue. SFU angles are in turns (ISA-074).
"""

import math
import struct

from examples.host import Host, argument, constant, pixel_position, store_pixel
from sim.asm import C, Kernel

ABOUT = "Draws a colorful wave pattern by adding three waves."
STAGE = 3
SIZE = (128, 96)
WAVES_X, WAVES_Y, RINGS = 1.5, 1.25, 3.0
COLOR_TURNS = 0.25
PHASES = (0.0, 1 / 3, 2 / 3)
MIDDLE = 127.5


def pair(low: float, high: float | None = None) -> int:
    """Two f16 numbers in one word. One number fills both halves."""
    return int.from_bytes(struct.pack("<2e", low, low if high is None else high), "little")


def kernel() -> Kernel:
    k = Kernel()
    width, scale = argument(k, 0, "i32"), argument(k, 1, "f16x2")
    x, y = pixel_position(k)

    # Coordinates from 0 to 1: x in the low half and y in the high half.
    at = k.vreg("f16x2")
    k.CVT.f16.i32(at, x)
    k.CVT.f16.i32(at.h, y)
    k.FMA.f16x2(at, at, scale, C.sr_zero)

    # Distance from the center: d = dd * (1 / sqrt(dd)). At the center this is 0 * infinity,
    # which is NaN, and MAX returns its other operand for a NaN (ISA-072).
    offset, square, distance = k.vreg("f16x2"), k.vreg("f16x2"), k.vreg("f16")
    inverse = k.vreg("f16")
    k.SUB.f16x2(offset, at, C.c_f16x2_half)
    k.FMA.f16x2(square, offset, offset, C.sr_zero)
    k.ADD.f16(square, square, square.h)
    k.SFU.f16.rsq(inverse, square)
    k.FMA.f16(distance, square, inverse, C.sr_zero)
    k.MAX.f16(distance, distance, C.sr_zero)

    wave, angle = k.vreg("f16x2"), k.vreg("f16")
    k.FMA.f16x2(at, at, constant(k, pair(WAVES_X, WAVES_Y), "f16x2"), C.sr_zero)
    k.SFU.f16.sin(wave, at)
    k.SFU.f16.sin(wave.h, at.h)
    k.ADD.f16(wave, wave, wave.h)
    k.FMA.f16(angle, distance, constant(k, pair(RINGS), "f16x2"), C.sr_zero)
    k.SFU.f16.sin(angle, angle)
    k.ADD.f16(wave, wave, angle)

    turns, middle = constant(k, pair(COLOR_TURNS), "f16x2"), constant(k, pair(MIDDLE), "f16x2")
    channels = []
    for phase in PHASES:
        level = k.vreg("i32")
        k.FMA.f16(angle, wave, turns, constant(k, pair(phase), "f16x2"))
        k.SFU.f16.cos(angle, angle)
        k.FMA.f16(angle, angle, middle, middle)
        k.CVT.i32.f16.rnd(level, angle)
        channels.append(level)
    color = k.vreg("u32")
    k.PACK.i32.rgb8.sat(color, *channels, 255)
    store_pixel(k, x, y, width, color)
    k.EXIT()
    return k


def draw(host: Host) -> None:
    host.launch(kernel(), [host.width, pair(1 / host.width, 1 / host.height)], STAGE)


def f16(x: float) -> float:
    """Round to nearest even f16, with results below 2**-14 becoming 0 (ISA-071).

    Python floats hold every product and sum in this file exactly, so one call after `a * b + c`
    rounds only once.
    """
    if abs(x) < 2**-14 - 2**-26:
        return math.copysign(0.0, x)
    return struct.unpack("<e", struct.pack("<e", x))[0]


def sin(x: float, quarter: int = 0) -> float:
    """Sine of `x` turns plus `quarter` quarter turns, on the 4096 angles of the table (ISA-074)."""
    phase = math.floor(abs(x) * 4096 + 0.5) + 1024 * quarter
    result = f16(math.sin(2 * math.pi * (phase % 4096) / 4096))
    return -result if x < 0 and not quarter else result


def cos(x: float) -> float:
    return sin(x, quarter=1)


def reference(width: int, height: int) -> list[int]:
    scale_x, scale_y = f16(1 / width), f16(1 / height)
    phases = [f16(phase) for phase in PHASES]
    pixels = []
    for row in range(height):
        for column in range(width):
            x, y = f16(f16(column) * scale_x), f16(f16(row) * scale_y)
            dx, dy = f16(x - 0.5), f16(y - 0.5)
            square = f16(f16(dx * dx) + f16(dy * dy))
            distance = f16(square * f16(1 / math.sqrt(square))) if square else 0.0
            wave = f16(sin(f16(x * WAVES_X)) + sin(f16(y * WAVES_Y)))
            wave = f16(wave + sin(f16(distance * RINGS)))
            levels = []
            for phase in phases:
                level = f16(cos(f16(wave * COLOR_TURNS + phase)) * MIDDLE + MIDDLE)
                levels.append(max(0, min(255, math.floor(level + 0.5))))
            red, green, blue = levels
            pixels.append(255 << 24 | blue << 16 | green << 8 | red)
    return pixels
