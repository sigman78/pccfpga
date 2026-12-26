"""Advanced: a plasma effect in f16, with sin, cos and rsq from the SFU.

Three waves are added: one along x, one along y and one around the center. Cosines a third of a turn
apart then turn the sum into red, green and blue. SFU angles are in turns (ISA-074).
"""

import math
import struct

from host.launch import ImageHost
from host.snippets import argument, constant, pixel_position, store_pixel
from sim.asm import C, Kernel

ABOUT = "Draws a colorful wave pattern by adding three waves."
SIZE = (128, 96)
WAVES_X, WAVES_Y, RINGS = 1.5, 1.25, 3.0
COLOR_TURNS = 0.25
PHASES = (0.0, 1 / 3, 2 / 3)


def bits(value: float) -> int:
    """The word that holds an f16."""
    return int.from_bytes(struct.pack("<e", value), "little")


def kernel() -> Kernel:
    k = Kernel()
    width = argument(k, 0, "i32")
    pixel = pixel_position(k)
    zero, half = C.sr_zero, C.c_f16_half

    # Coordinates from 0 to 1, and the square of the distance from the center.
    at, offset, square = [k.vreg("f16"), k.vreg("f16")], k.vreg("f16"), k.vreg("f16")
    for axis, position in enumerate(at):
        k.ITOF.i32(position, pixel[axis], 0)
        k.FMA.f16(position, position, argument(k, 1 + axis, "f16"), zero)
        k.SUB.f16(offset, position, half)
        k.FMA.f16(square, offset, offset, square if axis else zero)

    # Its root is d = dd * (1 / sqrt(dd)). At the center this is 0 * infinity, which is NaN, and
    # MAX returns its other operand for a NaN (ISA-072).
    distance, inverse = k.vreg("f16"), k.vreg("f16")
    k.SFU.f16.rsq(inverse, square)
    k.FMA.f16(distance, square, inverse, zero)
    k.MAX.f16(distance, distance, zero)

    wave, angle = k.vreg("f16"), k.vreg("f16")
    for position, waves in ((at[0], WAVES_X), (at[1], WAVES_Y), (distance, RINGS)):
        result = wave if position is at[0] else angle
        k.FMA.f16(result, position, constant(k, bits(waves), "f16"), zero)
        k.SFU.f16.sin(result, result)
        if result is angle:
            k.ADD.f16(wave, wave, angle)

    turns, channels = constant(k, bits(COLOR_TURNS), "f16"), []
    for phase in PHASES:
        level = k.vreg("f16")
        k.FMA.f16(level, wave, turns, constant(k, bits(phase), "f16"))
        k.SFU.f16.cos(level, level)
        k.FMA.f16(level, level, half, half)
        channels.append(level)
    color = k.vreg("u32")
    k.PACK.f16.rgb8(color, *channels, 255)
    store_pixel(k, *pixel, width, color)
    k.EXIT()
    return k


def draw(host: ImageHost) -> None:
    host.draw(kernel(), [host.width, bits(1 / host.width), bits(1 / host.height)])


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
            square = f16(dy * dy + f16(dx * dx))
            distance = f16(square * f16(1 / math.sqrt(square))) if square else 0.0
            wave = f16(sin(f16(x * WAVES_X)) + sin(f16(y * WAVES_Y)))
            wave = f16(wave + sin(f16(distance * RINGS)))
            levels = []
            for phase in phases:
                level = f16(cos(f16(wave * COLOR_TURNS + phase)) * 0.5 + 0.5)
                levels.append(max(0, min(255, math.floor(level * 255 + 0.5))))
            red, green, blue = levels
            pixels.append(255 << 24 | blue << 16 | green << 8 | red)
    return pixels
