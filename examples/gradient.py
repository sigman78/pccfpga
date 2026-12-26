"""Basic: a color gradient with integer arithmetic only. Red follows x, green y and blue x + y."""

from host.launch import ImageHost
from host.snippets import argument, constant, pixel_position, store_pixel
from sim.asm import C, Kernel, bitcast

ABOUT = "Colors each pixel by its position: red follows x, green follows y and blue follows both."
SIZE = (128, 96)


def steps(width: int, height: int) -> tuple[int, int]:
    """Color change per pixel with 16 fraction bits, rounded up so that the last pixel gets 255."""
    return tuple(-(-(255 << 16) // (size - 1)) for size in (width, height))


def kernel() -> Kernel:
    k = Kernel()
    width = argument(k, 0, "i32")
    step_x, step_y = argument(k, 1), argument(k, 2)
    x, y = pixel_position(k)
    sixteen, eight = C.c_sixteen, C.c_eight

    red, green, blue, color = (k.vreg("u32") for _ in range(4))
    k.MUL.u32(red, bitcast(x, "u32"), step_x)
    k.SHR.u32(red, red, sixteen)
    k.MUL.u32(green, bitcast(y, "u32"), step_y)
    k.SHR.u32(green, green, sixteen)
    k.ADD.u32(blue, red, green)
    k.SHR.u32(blue, blue, C.c_one)

    k.OR.u32(color, constant(k, 0xFF00, "u32"), blue)  # alpha and blue, then shift in the others
    k.SHL.u32(color, color, eight)
    k.OR.u32(color, color, green)
    k.SHL.u32(color, color, eight)
    k.OR.u32(color, color, red)
    store_pixel(k, x, y, width, color)
    k.EXIT()
    return k


def draw(host: ImageHost) -> None:
    host.draw(kernel(), [host.width, *steps(host.width, host.height)])


def reference(width: int, height: int) -> list[int]:
    step_x, step_y = steps(width, height)
    pixels = []
    for y in range(height):
        for x in range(width):
            red, green = x * step_x >> 16, y * step_y >> 16
            blue = (red + green) // 2
            pixels.append(255 << 24 | blue << 16 | green << 8 | red)
    return pixels
