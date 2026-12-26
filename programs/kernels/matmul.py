"""Medium: matrix multiplication, shown as an image.

The input is a square image M, and each row of the matrix W holds the weights of a blur. W x M blurs
the columns, and (W x M) x transpose(W) also blurs the rows. One kernel does both products, and a
second one colors the result.
"""

from math import comb

from host.launch import FRAMEBUFFER, ImageHost
from host.snippets import argument, constant, pixel_position, store_pixel, word_offset
from sim.asm import C, Kernel, bitcast

ABOUT = (
    "Blurs an image with two matrix multiplications. A third launch turns the result into colors."
)
SIZE = (48, 48)
RADIUS = 3
HOT = (0, -255, -510)  # red, green and blue start to rise at 0, 1/3 and 2/3


def multiply_kernel(left_type: str, right_type: str) -> Kernel:
    """C = A x B for n x n matrices, one thread per element of C, which is q16.

    One factor must be q16 and the other q24.
    """
    k = Kernel()
    a, b, c = (argument(k, index) for index in range(3))
    n = argument(k, 3, "i32")
    column, row = pixel_position(k)
    # Each warp is inside of one row (host.launch.BLOCK), so one load of A serves all of its lanes.
    warp_row, at_a = k.sreg("i32"), k.sreg("u32")  # at_a walks along a row of A
    k.FMA.i32(warp_row, C.sr_bid_y, C.sr_bdim_y, bitcast(C.sr_warp_id, "i32"), 0)
    k.MUL.i32(warp_row, warp_row, n)
    k.SHL.u32(at_a, bitcast(warp_row, "u32"), C.c_two)
    at_b = word_offset(k, column, C.sr_zero, n)  # walks down a column of B
    at_c = word_offset(k, column, row, n)
    row_bytes, left = k.sreg("u32"), k.sreg("i32")
    k.MUL.u32(row_bytes, bitcast(n, "u32"), C.c_four)
    k.ADD.i32(left, n, C.sr_zero)

    x, y, total = k.sreg(left_type), k.vreg(right_type), k.vreg("i32")
    k.MOVI(total, 0)
    k.label("term")
    k.LD.b32.glob(x, a, at_a, 0)
    k.LD.b32.glob(y, b, at_b, 0)
    k.FMA.i32.rnd(total, x, y, total, 24)  # 24 + 16 - 16 fraction bits
    k.ADD.u32(at_a, at_a, C.c_four)
    k.ADD.u32(at_b, at_b, row_bytes)
    k.SUB.i32(left, left, C.c_one)
    k.BRA.nz(left, "term")
    k.ST.b32.glob(c, at_c, 0, total)
    k.EXIT()
    return k


def show_kernel() -> Kernel:
    """Color a q16 matrix with values from 0 to 1: black, red, yellow, white."""
    k = Kernel()
    matrix, n = argument(k, 0), argument(k, 1, "i32")
    x, y = pixel_position(k)
    value, color = k.vreg("i32"), k.vreg("u32")
    k.LD.b32.glob(value, matrix, word_offset(k, x, y, n), 0)
    slope = constant(k, 3 * 255, "i32")
    channels = []
    for start in HOT:
        level = k.vreg("i32")
        k.FMA.i32.rnd(level, value, slope, constant(k, start, "i32"), 16)
        channels.append(level)
    k.PACK.i32.rgb8(color, *channels, 255)
    store_pixel(k, x, y, n, color)
    k.EXIT()
    return k


def blur_weights(n: int) -> list[int]:
    """n x n matrix in q24. Binomial weights around the diagonal, scaled so each row sums to 1."""
    matrix = []
    for row in range(n):
        taps = [
            comb(2 * RADIUS, column - row + RADIUS) if abs(column - row) <= RADIUS else 0
            for column in range(n)
        ]
        matrix += [(tap << 24) // sum(taps) for tap in taps]
    return matrix


def picture(n: int) -> list[int]:
    """n x n matrix in q16: a bright ring on a dim checkerboard."""
    matrix = []
    for y in range(n):
        for x in range(n):
            distance = (2 * x + 1 - n) ** 2 + (2 * y + 1 - n) ** 2  # 4 times the square
            ring = n * n // 4 <= distance <= 5 * n * n // 8
            checker = (x * 8 // n + y * 8 // n) % 2
            matrix.append(1 << 16 if ring else checker << 14)
    return matrix


def transpose(matrix: list[int], n: int) -> list[int]:
    return [matrix[row * n + column] for column in range(n) for row in range(n)]


def blur(host: ImageHost, kernel=multiply_kernel) -> int:
    """Run both products with a kernel like multiply_kernel and return the address of the result."""
    n = host.width
    if n != host.height:
        raise ValueError("matmul needs a square image")
    weights = blur_weights(n)
    image, left, right = (host.upload(m) for m in (picture(n), weights, transpose(weights, n)))
    columns, result = host.memory.alloc(4 * n * n), host.memory.alloc(4 * n * n)
    host.draw(kernel("i32", "i32"), [left, image, columns, n])
    host.draw(kernel("i32", "i32"), [columns, right, result, n])
    return result


def draw(host: ImageHost, kernel=multiply_kernel) -> None:
    # The kernel here knows where the framebuffer is, and the one of matmul.pcc does not.
    host.draw(show_kernel(), [blur(host, kernel), host.width, FRAMEBUFFER])


def multiply(a: list[int], b: list[int], n: int) -> list[int]:
    """Matrix product, rounded half up to 16 fraction bits after every term like the kernel."""
    result = []
    for row in range(n):
        for column in range(n):
            total = 0
            for i in range(n):
                total = a[row * n + i] * b[i * n + column] + (total << 24) + (1 << 23) >> 24
            result.append(total)
    return result


def reference_matrix(n: int) -> list[int]:
    weights = blur_weights(n)
    return multiply(multiply(weights, picture(n), n), transpose(weights, n), n)


def reference(width: int, height: int) -> list[int]:
    pixels = []
    for value in reference_matrix(width):
        levels = [(value * 3 * 255 + (1 << 15) >> 16) + start for start in HOT]
        red, green, blue = (max(0, min(255, level)) for level in levels)
        pixels.append(255 << 24 | blue << 16 | green << 8 | red)
    return pixels
