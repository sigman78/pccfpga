"""Sobel edge filter on a 64 x 64 color image, one workgroup per 16 x 16 tile.

The workgroup first copies the brightness of its tile and a border of one pixel into LDS, clamped at
the edges of the image. Each thread then filters 4 pixels from LDS alone.

Looks at: loading a border (18 is not a power of 2, so this needs a division), mixed fixed-point
FMA, saturation as a clamp, |x| without an ABS, and PACK.rgb8.sat.
"""

import numpy as np

from sim.asm import C, Kernel, Reg, bitcast
from stress.host import Arrays, Host, arguments, constant, thread_index

ABOUT = (
    "Finds the edges in a 64 x 64 color image by comparing the brightness of neighboring pixels."
)
STAGE = 2
SIZE, TILE = 64, 16
SPAN = TILE + 2  # tile and border
THREADS = 64
WEIGHTS = [round(w * 2**24) for w in (0.299, 0.587, 0.114)]  # q8.24
GAIN = round(0.4 * 2**16)  # q16.16


def image() -> np.ndarray:
    """RGBA pixels: a disc and a bar with hard edges on a smooth ramp."""
    y, x = np.mgrid[:SIZE, :SIZE]
    pixels = np.stack([x * 3, y * 3, 255 - x * 2 - y, np.full_like(x, 255)], axis=-1)
    pixels[(x - 22) ** 2 + (y - 24) ** 2 < 180] = 255, 240, 30, 255
    pixels[abs(x + y - 90) < 5] = 0, 0, 60, 255
    return pixels.astype(np.uint8).view("<u4")[..., 0]


def filter_kernel() -> Kernel:
    k = Kernel()
    s_in, s_out = arguments(k, 2)
    thread = thread_index(k)
    left, top = k.sreg("i32"), k.sreg("i32")
    k.MUL.i32(left, C.sr_bid_x, C.c_sixteen)
    k.MUL.i32(top, C.sr_bid_y, C.c_sixteen)

    border_x, border_y = k.sreg("i32"), k.sreg("i32")
    k.SUB.i32(border_x, left, C.c_one)
    k.SUB.i32(border_y, top, C.c_one)

    # Texel n of the tile with its border is at (n % 18, n / 18).
    n, slot = k.vreg("u32"), k.vreg("u32")
    x, y, row, at = k.vreg("i32"), k.vreg("i32"), k.vreg("u32"), k.vreg("i32")
    reciprocal, minus_span = constant(k, (1 << 32) // SPAN + 1), constant(k, -SPAN, "i32")
    edge, size = constant(k, SIZE - 1, "i32"), constant(k, SIZE, "i32")
    texels, step = constant(k, SPAN * SPAN), constant(k, THREADS)
    weights = [constant(k, w, "q8_24") for w in WEIGHTS]
    color, part, light = k.vreg("u32"), k.vreg("u32"), k.vreg("q16_16")
    todo, scratch, everyone = k.preg(), k.sreg("u32"), k.sreg("u32")
    k.ADD.u32(n, thread, C.sr_zero)
    k.ADD.u32(everyone, C.sr_exec, C.sr_zero)
    k.label("next_texel")
    k.CMP.u32.lt(todo, n, texels)
    k.SAVEXEC(scratch, todo, "loaded")
    k.MULHI.u32(row, n, reciprocal)
    k.FMA.i32(x, bitcast(row, "i32"), minus_span, bitcast(n, "i32"), 0)
    for position, first, source in ((x, border_x, x), (y, border_y, bitcast(row, "i32"))):
        k.ADD.i32(position, source, first)
        k.MAX.i32(position, position, C.sr_zero)
        k.MIN.i32(position, position, edge)
    k.FMA.i32(at, y, size, x, 0)
    k.SHL.u32(part, bitcast(at, "u32"), C.c_two)
    k.LD.b32.glob(color, s_in, part, 0)
    for channel, weight in enumerate(weights):
        k.UNPACK.u8(part, color, channel)
        k.FMA.q16_16(light, bitcast(part, "i32"), weight, light if channel else C.sr_zero, 8)
    k.SHL.u32(slot, n, C.c_two)
    k.ST.b32.lds(slot, C.sr_zero, 0, light)
    k.ADD.u32(n, n, step)
    k.BRA("next_texel")
    k.label("loaded")
    k.SETEXEC(everyone)
    k.BAR()

    # Each thread filters 4 pixels: column tid_x, and rows tid_y, tid_y + 4, + 8 and + 12.
    local, out = k.vreg("u32"), k.vreg("u32")
    k.MUL.u32(local, C.sr_tid_y, constant(k, SPAN))
    k.ADD.u32(local, local, C.sr_tid_x)
    k.SHL.u32(local, local, C.c_two)
    k.FMA.i32(at, C.sr_tid_y, size, C.sr_tid_x, 0)
    k.FMA.i32(at, top, size, at, 0)
    k.ADD.i32(at, at, left)
    k.SHL.u32(out, bitcast(at, "u32"), C.c_two)
    here, there, rows_left = constant(k, 0), s_out, constant(k, 4)
    lds_step, out_step = constant(k, 4 * 4 * SPAN), constant(k, 4 * 4 * SIZE)
    a, b = k.vreg("q16_16"), k.vreg("q16_16")
    gx, gy, minus = k.vreg("q16_16"), k.vreg("q16_16"), k.vreg("q16_16")
    diagonal, other = k.vreg("q16_16"), k.vreg("q16_16")
    gain, both = constant(k, GAIN, "q16_16"), k.vreg("q16_16")
    level = k.vreg("q8_24")
    channels = [k.vreg("i32") for _ in range(3)]

    def load(reg: Reg, column: int, line: int) -> None:
        k.LD.b32.lds(reg, local, here, 4 * (line * SPAN + column))

    k.label("next_row")
    load(a, 2, 2)
    load(b, 0, 0)
    k.SUB.q16_16(diagonal, a, b)
    load(a, 2, 0)
    load(b, 0, 2)
    k.SUB.q16_16(other, a, b)
    for gradient, ends in ((gx, ((2, 1), (0, 1))), (gy, ((1, 2), (1, 0)))):
        load(a, *ends[0])
        load(b, *ends[1])
        k.SUB.q16_16(a, a, b)
        k.FMA.q16_16(gradient, a, C.c_two, diagonal, 0)
        combine = k.ADD if gradient is gx else k.SUB
        combine.q16_16(gradient, gradient, other)
        k.SUB.q16_16(minus, C.sr_zero, gradient)
        k.MAX.q16_16(gradient, gradient, minus)
    k.ADD.q16_16(both, gx, gy)
    for channel, strength in zip(channels, (both, gx, gy), strict=True):
        k.FMA.q8_24.sat(level, strength, gain, C.sr_zero, 8)  # clamps just below 128
        k.FMA.i32.rnd(channel, level, C.c_two, C.sr_zero, 24)
    k.PACK.i32.rgb8.sat(color, *channels, 255)
    k.ST.b32.glob(there, out, 0, color)
    k.ADD.u32(here, here, lds_step)
    k.ADD.u32(there, there, out_step)
    k.SUB.u32(rows_left, rows_left, C.c_one)
    k.BRA.nz(rows_left, "next_row")
    k.EXIT()
    return k


def run(host: Host) -> Arrays:
    source, result = host.upload(image()), host.alloc(SIZE * SIZE)
    grid = (SIZE // TILE, SIZE // TILE)
    host.launch(filter_kernel(), [source, result], (TILE, 4), grid, lds=4 * SPAN * SPAN)
    return {"image": host.download(result, SIZE * SIZE).reshape(SIZE, SIZE)}


def reference() -> Arrays:
    channels = image()[..., None].view(np.uint8)[..., :3].astype(np.int64)
    light = np.zeros((SIZE, SIZE), np.int64)
    for channel, weight in enumerate(WEIGHTS):
        light = (channels[..., channel] * weight + (light << 8)) >> 8
    p = np.pad(light, 1, mode="edge")
    gx = p[:-2, 2:] - p[:-2, :-2] + 2 * (p[1:-1, 2:] - p[1:-1, :-2]) + p[2:, 2:] - p[2:, :-2]
    gy = p[2:, :-2] - p[:-2, :-2] + 2 * (p[2:, 1:-1] - p[:-2, 1:-1]) + p[2:, 2:] - p[:-2, 2:]
    result = np.full((SIZE, SIZE), 0xFF000000, np.int64)
    for channel, strength in enumerate((abs(gx) + abs(gy), abs(gx), abs(gy))):
        level = np.minimum(strength * GAIN >> 8, (1 << 31) - 1)
        result |= np.minimum((level * 2 + (1 << 23)) >> 24, 255) << 8 * channel
    return {"image": result}
