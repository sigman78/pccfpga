"""Sphere tracing of a ball on a floor at 24 x 24, all in f16.

Every ray advances by the distance to the nearest surface until it is close enough or too far away.
There is no analytic normal: each 2 x 2 quad derives it from the points that its rays found.

Looks at: f16 precision over many steps, SFU.rsq in a loop, a loop that lanes leave at different
times, quads through SHFL.xor, and negated operands.
"""

import numpy as np

from host import half
from host.launch import Arrays, Host
from host.snippets import arguments, constant
from sim.asm import C, Kernel, Reg, bitcast

ABOUT = "Draws a lit ball on a floor. For each pixel, it moves along a ray until it hits a surface."
SIZE, STEPS = 24, 40
CAMERA = (0.0, 0.5, -3.0)  # the ball has radius 1 around the origin, and the floor is at y = -1
FOCAL, CLOSE, FAR = 1.5, 1 / 64, 16.0
LIGHT = [float(np.float16(x)) for x in (-0.48, 0.74, -0.47)]
AMBIENT, DIFFUSE = (float(np.float16(x / 255)) for x in (40, 200))
BACKGROUND = 0xFF503020


def f16(k: Kernel, value: float):
    return constant(k, half.bits(value), "f16")


def dot(k: Kernel, total: Reg, a: list[Reg], b: list[Reg]) -> None:
    for x, y in zip(a, b, strict=True):
        k.FMA.f16(total, x, y, C.sr_zero if x is a[0] else total)


def trace_kernel() -> Kernel:
    k = Kernel()
    s_image, s_depth = arguments(k, 2)

    # A warp covers 4 x 2 pixels as two quads: lane bit 0 is x, bit 1 is y and bit 2 the quad.
    lane, warp = C.sr_tid_x, C.sr_tid_y
    column, row, part = k.vreg("u32"), k.vreg("u32"), k.vreg("u32")
    k.AND.u32(column, lane, C.c_one)
    k.AND.u32(part, lane, C.c_four)
    k.SHR.u32(part, part, C.c_one)
    k.ADD.u32(column, column, part)
    k.AND.u32(part, warp, C.c_one)
    k.SHL.u32(part, part, C.c_two)
    k.ADD.u32(column, column, part)
    k.SHR.u32(row, lane, C.c_one)
    k.AND.u32(row, row, C.c_one)
    k.SHR.u32(part, warp, C.c_one)
    k.SHL.u32(part, part, C.c_one)
    k.ADD.u32(row, row, part)
    right, lower = k.preg(), k.preg()
    k.AND.u32(part, lane, C.c_one)
    k.CMP.u32.ne(right, part, C.sr_zero)
    k.AND.u32(part, lane, C.c_two)
    k.CMP.u32.ne(lower, part, C.sr_zero)
    origin = k.sreg("u32")
    x, y = k.vreg("i32"), k.vreg("i32")
    for pixel, inside, block in ((x, column, C.sr_bid_x), (y, row, C.sr_bid_y)):
        k.SHL.u32(origin, block, C.c_three)
        k.ADD.i32(pixel, bitcast(inside, "i32"), bitcast(origin, "i32"))
    out = k.vreg("u32")
    k.FMA.u32(out, bitcast(y, "u32"), constant(k, SIZE), bitcast(x, "u32"), 0)

    # Direction (u, -v, FOCAL) of unit length, with u and v from -1 to 1 at the pixel centers.
    odd, focal = constant(k, 1 - SIZE, "i32"), f16(k, FOCAL)
    way = [k.vreg("f16") for _ in range(3)]
    length, inverse = k.vreg("f16"), k.vreg("f16")
    k.FMA.f16(length, focal, focal, C.sr_zero)
    for pixel, part_, scale in zip((x, y), way, (1 / SIZE, -1 / SIZE), strict=False):
        k.FMA.i32(pixel, pixel, C.c_two, odd, 0)
        k.ITOF.i32(part_, pixel, 0)
        k.FMA.f16(part_, part_, f16(k, scale), C.sr_zero)
        k.FMA.f16(length, part_, part_, length)
    k.SFU.f16.rsq(inverse, length)
    for part_, source in zip(way, (*way[:2], focal), strict=True):
        k.FMA.f16(part_, source, inverse, C.sr_zero)

    start = [f16(k, value) if value else C.sr_zero for value in CAMERA]
    close, distant = f16(k, CLOSE), f16(k, FAR)
    at = [k.vreg("f16") for _ in range(3)]
    travelled, gap, floor = k.vreg("f16"), k.vreg("f16"), k.vreg("f16")
    going, everyone, scratch = k.preg(), k.sreg("u32"), k.sreg("u32")
    left = constant(k, STEPS)
    k.MOVI(travelled, 0)
    k.ADD.u32(everyone, C.sr_exec, C.sr_zero)
    k.label("march")
    for point, direction, origin_ in zip(at, way, start, strict=True):
        k.FMA.f16(point, direction, travelled, origin_)
    dot(k, length, at, at)
    k.SFU.f16.rsq(inverse, length)
    k.FMA.f16(gap, length, inverse, C.c_f16_neg_one)
    k.ADD.f16(floor, at[1], C.c_f16_one)
    k.MIN.f16(gap, gap, floor)
    k.CMP.f16.gt(going, gap, close)
    k.CMP.f16.lt(going, travelled, distant, guard=going)
    k.SAVEXEC(scratch, going, "stopped")
    k.ADD.f16(travelled, travelled, gap)
    k.SUB.u32(left, left, C.c_one)
    k.BRA.nz(left, "march")
    k.label("stopped")
    k.SETEXEC(everyone)

    # The normal is the cross product of the steps to the right and down. Both need unit length
    # first: a step is about 0.05, so the square of a plain product would flush to 0 (ISA-071).
    other, sides = k.vreg("f16"), []
    for bit, second in ((C.c_one, right), (C.c_two, lower)):
        side = [k.vreg("f16") for _ in range(3)]
        for step, point in zip(side, at, strict=True):
            k.SHFL.f16.xor(other, point, bit)
            k.SUB.f16(step, other, point)
            k.SUB.f16(step, point, other, guard=second)
        dot(k, length, side, side)
        k.SFU.f16.rsq(inverse, length)
        for step in side:
            k.FMA.f16(step, step, inverse, C.sr_zero)
        sides.append(side)
    a, b = sides
    minus, normal = k.vreg("f16"), [k.vreg("f16") for _ in range(3)]
    for axis, part_ in enumerate(normal):
        first, second_ = (axis + 1) % 3, (axis + 2) % 3
        k.SUB.f16(minus, C.sr_zero, a[second_])
        k.FMA.f16(part_, a[first], b[second_], C.sr_zero)
        k.FMA.f16(part_, minus, b[first], part_)
    shade = k.vreg("f16")
    dot(k, length, normal, normal)
    dot(k, shade, normal, [f16(k, light) for light in LIGHT])
    k.SFU.f16.rsq(inverse, length)
    k.FMA.f16(shade, shade, inverse, C.sr_zero)
    k.MAX.f16(shade, shade, C.sr_zero)  # also turns the NaN of an empty normal into 0
    k.FMA.f16(shade, shade, f16(k, DIFFUSE), f16(k, AMBIENT))
    color, hit = k.vreg("u32"), k.preg()
    k.PACK.f16.rgb8(color, shade, shade, shade, 255)
    k.CMP.f16.le(hit, gap, close)
    k.SEL.u32(color, color, constant(k, BACKGROUND), hit)
    k.SHL.u32(part, out, C.c_two)
    k.ST.b32.glob(s_image, part, 0, color)
    k.SHL.u32(part, out, C.c_one)
    k.ST.f16.glob(s_depth, part, 0, travelled)
    k.EXIT()
    return k


def run(host: Host) -> Arrays:
    image, depth = host.alloc(SIZE * SIZE), host.alloc(SIZE * SIZE, np.uint16)
    host.launch(trace_kernel(), [image, depth], (8, 8), (SIZE // 8, SIZE // 8))
    return {
        "image": host.download(image, SIZE * SIZE).reshape(SIZE, SIZE),
        "depth": host.download(depth, SIZE * SIZE, np.float16).reshape(SIZE, SIZE),
    }


def reference() -> Arrays:
    axis = half.fma(2.0 * np.arange(SIZE) + 1 - SIZE, half.nearest(1 / SIZE), 0.0)
    v, u = np.meshgrid(-axis, axis, indexing="ij")
    inverse = half.rsq(half.fma(v, v, half.fma(u, u, FOCAL**2)))
    way = [half.fma(part, inverse, 0.0) for part in (u, v, np.full_like(u, FOCAL))]
    travelled, going = np.zeros((SIZE, SIZE)), np.ones((SIZE, SIZE), bool)
    at, gap = [np.zeros((SIZE, SIZE)) for _ in "xyz"], np.zeros((SIZE, SIZE))
    for _ in range(STEPS):
        now = [half.fma(w, travelled, c) for w, c in zip(way, CAMERA, strict=True)]
        x, y, z = now
        square = half.fma(z, z, half.fma(y, y, half.fma(x, x, 0.0)))
        ball = half.fma(square, half.rsq(square), -1.0)
        gap = np.where(going, np.minimum(ball, half.add(y, 1.0)), gap)
        at = [np.where(going, new, old) for new, old in zip(now, at, strict=True)]
        going = going & (gap > CLOSE) & (travelled < FAR)
        travelled = np.where(going, half.add(travelled, gap), travelled)

    def slope(axis: int) -> list[np.ndarray]:
        """Unit vector from the first to the second pixel of each quad along an axis."""
        first, second = np.arange(SIZE) & ~1, np.arange(SIZE) | 1
        x, y, z = (half.add(p.take(second, axis), -p.take(first, axis)) for p in at)
        square = half.fma(z, z, half.fma(y, y, half.fma(x, x, 0.0)))
        return [half.fma(part, half.rsq(square), 0.0) for part in (x, y, z)]

    ax, ay, az = slope(1)
    bx, by, bz = slope(0)
    pairs = ((ay, bz, az, by), (az, bx, ax, bz), (ax, by, ay, bx))
    normal = [half.fma(-c, d, half.fma(a, b, 0.0)) for a, b, c, d in pairs]
    square = shade = np.zeros((SIZE, SIZE))
    for part, light in zip(normal, LIGHT, strict=True):
        square, shade = half.fma(part, part, square), half.fma(part, light, shade)
    with np.errstate(invalid="ignore"):
        shade = np.fmax(half.fma(shade, half.rsq(square), 0.0), 0.0)
    level = half.unorm8(half.fma(shade, DIFFUSE, AMBIENT))
    color = 0xFF000000 | level * 0x010101
    return {"image": np.where(gap <= CLOSE, color, BACKGROUND), "depth": travelled}
