"""Sphere tracing of a ball on a floor at 24 x 24, all in f16.

Every ray advances by the distance to the nearest surface until it is close enough or too far away.
There is no analytic normal: each 2 x 2 quad derives it from the points that its rays found.

Looks at: f16 precision over many steps, SFU.rsq in a loop, a loop that lanes leave at different
times, quads through SHFL.xor, and negated operands.
"""

import numpy as np

from sim.asm import C, Kernel, bitcast
from stress import half
from stress.host import Arrays, Host, arguments, constant

ABOUT = "Draws a lit ball on a floor. For each pixel, it moves along a ray until it hits a surface."
STAGE = 3
SIZE, STEPS = 24, 40
CAMERA = (0.0, 0.5, -3.0)  # the ball has radius 1 around the origin, and the floor is at y = -1
FOCAL, CLOSE, FAR = 1.5, 1 / 64, 16.0
LIGHT = [float(np.float16(x)) for x in (-0.48, 0.74, -0.47)]
AMBIENT, DIFFUSE = 40.0, 200.0
BACKGROUND = 0xFF503020


def f16(k: Kernel, value: float):
    """A constant in both halves of a scalar register."""
    return constant(k, half.bits(value) * 0x10001, "f16x2")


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
    k.MUL.u32(out, bitcast(y, "u32"), constant(k, SIZE))
    k.ADD.u32(out, out, bitcast(x, "u32"))

    # Direction (u, -v, FOCAL) of unit length, with u and v from -1 to 1 at the pixel centers.
    odd, scale = constant(k, 1 - SIZE, "i32"), k.sreg("f16x2")
    k.MOVI(scale, half.bits(1 / SIZE) | half.bits(-1 / SIZE) << 16)
    way, way_z, squares = k.vreg("f16x2"), k.vreg("f16"), k.vreg("f16x2")
    length, inverse, twice = k.vreg("f16"), k.vreg("f16"), k.vreg("u32")
    for pixel, end in ((x, way), (y, way.h)):
        k.FMA.i32(pixel, pixel, C.c_two, odd, 0)
        k.CVT.f16.i32(end, pixel)
    k.FMA.f16x2(way, way, scale, C.sr_zero)
    k.FMA.f16x2(squares, way, way, C.sr_zero)
    k.ADD.f16(length, squares, squares.h)
    k.ADD.f16(length, length, f16(k, FOCAL**2))
    k.SFU.f16.rsq(inverse, length)
    k.PACK.u32.h16(twice, inverse, inverse)
    k.FMA.f16x2(way, way, bitcast(twice, "f16x2"), C.sr_zero)
    k.FMA.f16(way_z, inverse, f16(k, FOCAL), C.sr_zero)

    start, start_z = k.sreg("f16x2"), f16(k, CAMERA[2])
    k.MOVI(start, half.bits(CAMERA[0]) | half.bits(CAMERA[1]) << 16)
    close, distant = f16(k, CLOSE), f16(k, FAR)
    at, at_z = k.vreg("f16x2"), k.vreg("f16")
    travelled, gap, floor = k.vreg("f16"), k.vreg("f16"), k.vreg("f16")
    going, everyone, scratch = k.preg(), k.sreg("u32"), k.sreg("u32")
    left = constant(k, STEPS)
    k.MOVI(travelled, 0)
    k.ADD.u32(everyone, C.sr_exec, C.sr_zero)
    k.label("march")
    k.PACK.u32.h16(twice, travelled, travelled)
    k.FMA.f16x2(at, way, bitcast(twice, "f16x2"), start)
    k.FMA.f16(at_z, way_z, travelled, start_z)
    k.FMA.f16x2(squares, at, at, C.sr_zero)
    k.ADD.f16(length, squares, squares.h)
    k.FMA.f16(length, at_z, at_z, length)
    k.SFU.f16.rsq(inverse, length)
    k.FMA.f16(gap, length, inverse, C.c_f16x2_neg_one)
    k.ADD.f16(floor, at.h, C.c_f16x2_one)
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
    other, other_z = k.vreg("f16x2"), k.vreg("f16")
    sides = []
    for bit, second in ((C.c_one, right), (C.c_two, lower)):
        side, side_z = k.vreg("f16x2"), k.vreg("f16")
        k.SHFL.f16x2.xor(other, at, bit)
        k.SHFL.f16.xor(other_z, at_z, bit)
        k.SUB.f16x2(side, other, at)
        k.SUB.f16x2(side, at, other, guard=second)
        k.SUB.f16(side_z, other_z, at_z)
        k.SUB.f16(side_z, at_z, other_z, guard=second)
        k.FMA.f16x2(squares, side, side, C.sr_zero)
        k.ADD.f16(length, squares, squares.h)
        k.FMA.f16(length, side_z, side_z, length)
        k.SFU.f16.rsq(inverse, length)
        k.PACK.u32.h16(twice, inverse, inverse)
        k.FMA.f16x2(side, side, bitcast(twice, "f16x2"), C.sr_zero)
        k.FMA.f16(side_z, side_z, inverse, C.sr_zero)
        sides.append((side, side_z))
    (a, a_z), (b, b_z) = sides
    minus, minus_z = k.vreg("f16x2"), k.vreg("f16")
    k.SUB.f16x2(minus, C.sr_zero, a)
    k.SUB.f16(minus_z, C.sr_zero, a_z)
    normal = [k.vreg("f16") for _ in range(3)]
    products = (
        ((a.h, b_z), (minus_z, b.h)),
        ((a_z, b), (minus, b_z)),
        ((a, b.h), (minus.h, b)),
    )
    for part_, (first, second) in zip(normal, products, strict=True):
        k.FMA.f16(part_, *first, C.sr_zero)
        k.FMA.f16(part_, *second, part_)
    shade = k.vreg("f16")
    k.FMA.f16(length, normal[0], normal[0], C.sr_zero)
    k.FMA.f16(shade, normal[0], f16(k, LIGHT[0]), C.sr_zero)
    for part_, light in zip(normal[1:], LIGHT[1:], strict=True):
        k.FMA.f16(length, part_, part_, length)
        k.FMA.f16(shade, part_, f16(k, light), shade)
    k.SFU.f16.rsq(inverse, length)
    k.FMA.f16(shade, shade, inverse, C.sr_zero)
    k.MAX.f16(shade, shade, C.sr_zero)  # also turns the NaN of an empty normal into 0
    k.FMA.f16(shade, shade, f16(k, DIFFUSE), f16(k, AMBIENT))
    level, color, hit = k.vreg("i32"), k.vreg("u32"), k.preg()
    k.CVT.i32.f16.rnd.sat(level, shade)
    k.PACK.i32.rgb8.sat(color, level, level, level, 255)
    k.CMP.f16.le(hit, gap, close)
    k.SEL.u32(color, color, constant(k, BACKGROUND), hit)
    k.SHL.u32(part, out, C.c_two)
    k.ST.b32.glob(s_image, part, 0, color)
    k.SHL.u32(part, out, C.c_one)
    k.ST.u16.glob(s_depth, part, 0, bitcast(travelled, "u32"))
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
    inverse = half.rsq(half.add(half.add(half.fma(u, u, 0.0), half.fma(v, v, 0.0)), FOCAL**2))
    way = [half.fma(part, inverse, 0.0) for part in (u, v, np.full_like(u, FOCAL))]
    travelled, going = np.zeros((SIZE, SIZE)), np.ones((SIZE, SIZE), bool)
    at, gap = [np.zeros((SIZE, SIZE)) for _ in "xyz"], np.zeros((SIZE, SIZE))
    for _ in range(STEPS):
        now = [half.fma(w, travelled, c) for w, c in zip(way, CAMERA, strict=True)]
        x, y, z = now
        square = half.fma(z, z, half.add(half.fma(x, x, 0.0), half.fma(y, y, 0.0)))
        ball = half.fma(square, half.rsq(square), -1.0)
        gap = np.where(going, np.minimum(ball, half.add(y, 1.0)), gap)
        at = [np.where(going, new, old) for new, old in zip(now, at, strict=True)]
        going = going & (gap > CLOSE) & (travelled < FAR)
        travelled = np.where(going, half.add(travelled, gap), travelled)

    def slope(axis: int) -> list[np.ndarray]:
        """Unit vector from the first to the second pixel of each quad along an axis."""
        first, second = np.arange(SIZE) & ~1, np.arange(SIZE) | 1
        x, y, z = (half.add(p.take(second, axis), -p.take(first, axis)) for p in at)
        square = half.fma(z, z, half.add(half.fma(x, x, 0.0), half.fma(y, y, 0.0)))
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
    level = np.minimum(np.floor(half.fma(shade, DIFFUSE, AMBIENT) + 0.5), 255).astype(np.int64)
    color = 0xFF000000 | level * 0x010101
    return {"image": np.where(gap <= CLOSE, color, BACKGROUND), "depth": travelled}
