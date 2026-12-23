"""Advanced: the Mandelbrot set in q8.24 fixed point.

Every pixel repeats z = z * z + c until |z| > 2 or the limit is reached. Lanes that are done leave
EXEC, and a warp stops as soon as none is left (ARCH-030).
"""

from examples.host import Host, argument, constant, pixel_position, store_pixel
from sim.asm import P0, C, Kernel, bitcast

ABOUT = (
    "Draws the Mandelbrot set. Each pixel repeats a formula until its value grows too large or "
    "a limit is reached."
)
STAGE = 2
SIZE = (128, 96)
LIMIT_BITS = 6
LIMIT = 1 << LIMIT_BITS
CENTER = (-0.7, 0.0)
VIEW_WIDTH = 3.2
ONE = 1 << 24
# With t = iterations / LIMIT, the channels are multiples of (1 - t) t^3, (1 - t)^2 t^2 and
# (1 - t)^3 t. All are 0 at t = 1, so the set itself is black.
RED, GREEN, BLUE = 9 * 255, 15 * 255, 17 * 255 // 2


def view(width: int, height: int) -> tuple[int, int, int]:
    """Center of the top left pixel and the distance between pixels, in q8.24."""
    step = round(VIEW_WIDTH / width * ONE)
    left = round(CENTER[0] * ONE) - step * (width - 1) // 2
    top = round(CENTER[1] * ONE) + step * (height - 1) // 2
    # Within 4 of the origin, z * z + c stays small enough for its squares to fit in q8.24.
    if max(abs(left), abs(top), abs(top - step * (height - 1))) > 4 * ONE:
        raise ValueError("the image is too tall for q8.24; use a height up to 2.5 times the width")
    return left, top, step


def kernel() -> Kernel:
    k = Kernel()
    width = argument(k, 0, "i32")
    left, top, step = (argument(k, index, "q8_24") for index in (1, 2, 3))
    x, y = pixel_position(k)
    cx, cy, zx, zy, xx, yy, size = (k.vreg("q8_24") for _ in range(7))
    down = k.sreg("q8_24")
    k.SUB.q8_24(down, C.sr_zero, step)
    k.FMA.q8_24(cx, x, step, left, 0)
    k.FMA.q8_24(cy, y, down, top, 0)

    count = k.vreg("u32")
    for reg in (zx, zy, count):
        k.MOVI(reg, 0)
    four, turns = constant(k, 4 * ONE, "q8_24"), constant(k, LIMIT, "u32")
    everyone, scratch, inside = k.sreg("u32"), k.sreg("u32"), k.preg()
    k.SAVEXEC(everyone, P0)
    k.label("iterate")
    k.FMA.q8_24.rnd(xx, zx, zx, C.sr_zero, 24)
    k.FMA.q8_24.rnd(yy, zy, zy, C.sr_zero, 24)
    k.ADD.q8_24(size, xx, yy)
    k.CMP.q8_24.le(inside, size, four)
    k.SAVEXEC(scratch, inside, "color")  # lanes that escaped keep their count
    k.ADD.q8_24(zx, zx, zx)
    k.FMA.q8_24.rnd(zy, zx, zy, cy, 24)
    k.SUB.q8_24(zx, xx, yy)
    k.ADD.q8_24(zx, zx, cx)
    k.ADD.u32(count, count, C.c_one)
    k.SUB.u32(turns, turns, C.c_one)
    k.BRA.nz(turns, "iterate")

    k.label("color")
    k.SETEXEC(everyone)
    fraction, t, rest = k.vreg("u32"), k.vreg("q8_24"), k.vreg("q8_24")
    k.SHL.u32(fraction, count, constant(k, 24 - LIMIT_BITS, "u32"))
    k.ADD.q8_24(t, bitcast(fraction, "q8_24"), C.sr_zero)
    k.SUB.q8_24(rest, constant(k, ONE, "q8_24"), t)
    both, tt, rr = (k.vreg("q8_24") for _ in range(3))
    k.FMA.q8_24.rnd(both, rest, t, C.sr_zero, 24)
    k.FMA.q8_24.rnd(tt, t, t, C.sr_zero, 24)
    k.FMA.q8_24.rnd(rr, rest, rest, C.sr_zero, 24)
    channels = []
    for factor, scale in ((tt, RED), (both, GREEN), (rr, BLUE)):
        product, level = k.vreg("q8_24"), k.vreg("i32")
        k.FMA.q8_24.rnd(product, both, factor, C.sr_zero, 24)
        k.FMA.i32.rnd(level, product, constant(k, scale, "i32"), C.sr_zero, 24)
        channels.append(level)
    color = k.vreg("u32")
    k.PACK.i32.rgb8.sat(color, *channels, 255)
    store_pixel(k, x, y, width, color)
    k.EXIT()
    return k


def draw(host: Host) -> None:
    host.launch(kernel(), [host.width, *view(host.width, host.height)], STAGE)


def multiply(a: int, b: int) -> int:
    """Product of a q8.24 number and another number, rounded half up."""
    return a * b + (1 << 23) >> 24


def iterations(cx: int, cy: int) -> int:
    zx = zy = 0
    for count in range(LIMIT):
        xx, yy = multiply(zx, zx), multiply(zy, zy)
        if xx + yy > 4 * ONE:
            return count
        zx, zy = xx - yy + cx, multiply(2 * zx, zy) + cy
    return LIMIT


def reference(width: int, height: int) -> list[int]:
    left, top, step = view(width, height)
    pixels = []
    for y in range(height):
        for x in range(width):
            t = iterations(left + x * step, top - y * step) * ONE // LIMIT
            rest = ONE - t
            both = multiply(rest, t)
            red = multiply(multiply(both, multiply(t, t)), RED)
            green = multiply(multiply(both, both), GREEN)
            blue = multiply(multiply(both, multiply(rest, rest)), BLUE)
            red, green, blue = (min(255, level) for level in (red, green, blue))
            pixels.append(255 << 24 | blue << 16 | green << 8 | red)
    return pixels
