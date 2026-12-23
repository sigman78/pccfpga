"""Stage 3 kernels: a lit sphere, an f16x2 matrix multiply, and SHFL reductions and derivatives.

The expected results come from tools/study_f16.py, which computes with exact fractions, or from
NumPy. The sphere and the matrix product are also compared with float64, to show that the kernels
compute the right thing.
"""

from fractions import Fraction

import numpy as np
import pytest
from test_stage1 import argument, download, launch, upload

from sim.asm import C, Kernel, bitcast
from sim.memory import Memory
from tools.study_f16 import nearest, reciprocal_root, value

SEEDS = [None, 1, 2, 3]


def f16_bits(x):
    return int(np.float16(x).view(np.uint16))


def pair(x):
    """The same f16 in both halves."""
    return f16_bits(x) * 0x10001


# A sphere of radius 1, seen from +z, with one directional light.
SIZE = 32
LIGHT = (-0.5, 0.75, 1.0)  # normalized by the kernel
AMBIENT, DIFFUSE = 0.125, 0.75
BACKGROUND = 0xFF402010


def sphere_kernel():
    k = Kernel()
    out = argument(k, 0)
    light = [k.sreg("f16") for _ in range(3)]
    raw = k.sreg("u32")
    for index, reg in enumerate(light):
        k.LD.u16.const(raw, C.sr_zero, C.sr_zero, 4 + 2 * index)
        k.ADD.f16(reg, bitcast(raw, "f16"), C.sr_zero)

    # Scalar f16: light / |light|
    norm = k.sreg("f16")
    k.FMA.f16(norm, light[0], light[0], C.sr_zero)
    k.FMA.f16(norm, light[1], light[1], norm)
    k.FMA.f16(norm, light[2], light[2], norm)
    k.SFU.f16.rsq(norm, norm)
    for reg in light:
        k.FMA.f16(reg, reg, norm, C.sr_zero)

    # Pixel centers from -1 to 1: ((2 * p + 1) - SIZE) / SIZE. x is the low half, y the high one.
    size, odd = k.sreg("i32"), k.sreg("i32")
    k.MOVI(size, SIZE)
    k.SUB.i32(odd, C.c_one, size)
    scale = k.sreg("f16x2")
    k.MOVI(scale, pair(1 / SIZE))
    pixel, xy = k.vreg("i32"), k.vreg("f16x2")
    offset = k.vreg("i32")
    for half, block, dim, thread in [
        (xy, C.sr_bid_x, C.sr_bdim_x, C.sr_tid_x),
        (xy.h, C.sr_bid_y, C.sr_bdim_y, C.sr_tid_y),
    ]:
        k.MUL.i32(pixel, block, dim)
        k.ADD.i32(pixel, pixel, thread)
        if half.high:
            k.FMA.i32(offset, pixel, size, offset, 0)
        else:
            k.ADD.i32(offset, pixel, C.sr_zero)
        k.FMA.i32(pixel, pixel, C.c_two, odd, 0)
        k.CVT.f16.i32(half, pixel)
    k.FMA.f16x2(xy, xy, scale, C.sr_zero)

    # rest = 1 - x * x - y * y, and z = sqrt(rest) = rest * rsq(rest)
    squares, rest, z = k.vreg("f16x2"), k.vreg("f16"), k.vreg("f16")
    k.FMA.f16x2(squares, xy, xy, C.sr_zero)
    k.SUB.f16(rest, C.c_f16x2_one, squares)
    k.SUB.f16(rest, rest, squares.h)
    hit = k.preg()
    k.CMP.f16.gt(hit, rest, C.sr_zero)
    color, shade, level = k.vreg("u32"), k.vreg("f16"), k.vreg("i32")
    k.MOVI(color, BACKGROUND)
    with k.warp_if(hit):
        k.SFU.f16.rsq(z, rest)
        k.FMA.f16(z, rest, z, C.sr_zero)
        k.FMA.f16(shade, xy, light[0], C.sr_zero)
        k.FMA.f16(shade, xy.h, light[1], shade)
        k.FMA.f16(shade, z, light[2], shade)
        k.MAX.f16(shade, shade, C.sr_zero)
        diffuse, ambient, full = (k.sreg("f16x2") for _ in range(3))
        k.MOVI(diffuse, pair(DIFFUSE))
        k.MOVI(ambient, pair(AMBIENT))
        k.MOVI(full, pair(255.0))
        k.FMA.f16(shade, shade, diffuse, ambient)
        k.FMA.f16(shade, shade, full, C.sr_zero)
        k.CVT.i32.f16.rnd.sat(level, shade)
        k.PACK.i32.rgb8.sat(color, level, level, level, 255)
    address = k.vreg("u32")
    k.SHL.u32(address, bitcast(offset, "u32"), C.c_two)
    k.ST.b32.glob(out, address, 0, color)
    k.EXIT()
    return k


def exact_sphere():
    """The same steps, each rounded by the reference."""

    def r(x):
        return value(nearest(x))

    light = [Fraction(x) for x in LIGHT]
    norm = r(light[0] ** 2)
    norm = r(light[1] ** 2 + norm)
    norm = r(light[2] ** 2 + norm)
    light = [r(x * value(reciprocal_root(norm))) for x in light]
    image = np.full((SIZE, SIZE), BACKGROUND, np.uint32)
    for row in range(SIZE):
        for column in range(SIZE):
            x, y = (r(Fraction(2 * p + 1 - SIZE, SIZE)) for p in (column, row))
            rest = r(r(1 - r(x * x)) - r(y * y))
            if rest <= 0:
                continue
            z = r(rest * value(reciprocal_root(rest)))
            shade = r(z * light[2] + r(y * light[1] + r(x * light[0])))
            shade = r(max(shade, 0) * Fraction(DIFFUSE) + Fraction(AMBIENT))
            level = int(r(shade * 255) + Fraction(1, 2))
            image[row, column] = 0xFF000000 | min(level, 255) * 0x010101
    return image


@pytest.fixture(scope="module")
def sphere():
    return exact_sphere()


def run_sphere(seed):
    memory = Memory()
    out = memory.alloc(4 * SIZE * SIZE)
    half_words = np.array([*map(f16_bits, LIGHT), 0], np.uint16)
    args = [out, *half_words.view(np.uint32)]
    launch(sphere_kernel(), memory, args, (8, 8), (4, 4), seed, stage=3)
    return download(memory, out, SIZE * SIZE).reshape(SIZE, SIZE)


@pytest.mark.parametrize("seed", SEEDS)
def test_lit_sphere(seed, sphere):
    np.testing.assert_array_equal(run_sphere(seed), sphere)


def test_sphere_reference_is_a_lit_sphere(sphere):
    """The exact f16 reference stays within 2 levels of float64."""
    axis = (2 * np.arange(SIZE) + 1 - SIZE) / SIZE
    x, y = np.meshgrid(axis, axis)
    inside = x * x + y * y < 1
    z = np.sqrt(np.where(inside, 1 - x * x - y * y, 0))
    light = np.array(LIGHT) / np.linalg.norm(LIGHT)
    shade = np.maximum(x * light[0] + y * light[1] + z * light[2], 0) * DIFFUSE + AMBIENT
    levels = (sphere & 0xFF).astype(int)
    assert ((sphere != BACKGROUND) == inside).all()
    assert np.abs(levels - shade * 255)[inside].max() < 2
    assert levels[inside].min() < 40 and levels[inside].max() > 210


# C = A * B on 8 x 8 matrices of f16. Each thread computes two neighboring columns at once.
N = 8


def matmul_kernel():
    k = Kernel()
    a, b, c = (argument(k, n) for n in range(3))
    row_bytes, row, rows = k.sreg("u32"), k.vreg("u32"), k.vreg("u32")
    k.MOVI(row_bytes, 2 * N)
    k.MUL.u32(row, C.sr_tid_y, row_bytes)  # offset of row i in A and C
    column = k.vreg("u32")
    k.SHL.u32(column, C.sr_tid_x, C.c_two)  # offset of the column pair in B and C
    total, left, right = k.vreg("f16x2"), k.vreg("u32"), k.vreg("f16x2")
    k.MOVI(total, 0)
    k.ADD.u32(rows, column, C.sr_zero)
    walk, count = k.vreg("u32"), k.sreg("u32")
    k.ADD.u32(walk, row, C.sr_zero)
    k.MOVI(count, N)
    k.label("loop")
    k.LD.u16.glob(left, a, walk, 0)
    k.PACK.u32.h16(left, left, left)
    k.LD.b32.glob(right, b, rows, 0)
    k.FMA.f16x2(total, bitcast(left, "f16x2"), right, total)
    k.ADD.u32(walk, walk, C.c_two)
    k.ADD.u32(rows, rows, row_bytes)
    k.SUB.u32(count, count, C.c_one)
    k.BRA.nz(count, "loop")
    k.ADD.u32(row, row, column)
    k.ST.b32.glob(c, row, 0, total)
    k.EXIT()
    return k


@pytest.mark.parametrize("seed", SEEDS)
def test_packed_matrix_multiply(seed):
    rng = np.random.default_rng(0)
    a, b = (rng.uniform(-4, 4, (N, N)).astype(np.float16) for _ in range(2))
    memory = Memory()
    source_a, source_b = upload(memory, a), upload(memory, b)
    out = memory.alloc(2 * N * N)
    launch(matmul_kernel(), memory, [source_a, source_b, out], (N // 2, N), (1, 1), seed, stage=3)

    expected = np.zeros((N, N), np.uint16)
    for i in range(N):
        for j in range(N):
            total = 0
            for n in range(N):
                total = nearest(Fraction(float(a[i, n])) * Fraction(float(b[n, j])) + value(total))
            expected[i, j] = total
    result = np.frombuffer(memory.read(out, 2 * N * N), np.uint16).reshape(N, N)
    np.testing.assert_array_equal(result, expected)
    product = a.astype(float) @ b.astype(float)
    np.testing.assert_allclose(result.view(np.float16), product, atol=0.1)


# Each warp covers 4 x 2 pixels as two 2 x 2 quads: lane bit 0 is x, bit 1 is y, bit 2 is the quad.


def quad_kernel():
    """Derivatives of an f16 image within quads, and the sum of an integer over each warp."""
    k = Kernel()
    image, slopes, sums = (argument(k, n) for n in range(3))
    offset, texel = k.vreg("u32"), k.vreg("u32")
    k.MUL.u32(offset, C.sr_tid_y, C.sr_bdim_x)
    k.ADD.u32(offset, offset, C.sr_tid_x)
    k.SHL.u32(texel, offset, C.c_one)
    here, other, slope = k.vreg("u32"), k.vreg("f16"), k.vreg("f16x2")
    k.LD.u16.glob(here, image, texel, 0)
    v = bitcast(here, "f16")
    second = k.preg()
    bit = k.vreg("u32")
    for half, step in [(slope, C.c_one), (slope.h, C.c_two)]:
        k.SHFL.f16.xor(other, v, step)
        k.AND.u32(bit, C.sr_lane_id, step)
        k.CMP.u32.ne(second, bit, C.sr_zero)
        k.SUB.f16(half, other, v)
        k.SUB.f16(half, v, other, guard=second)
    k.SHL.u32(texel, offset, C.c_two)
    k.ST.b32.glob(slopes, texel, 0, slope)

    total, part = k.vreg("u32"), k.vreg("u32")
    k.ADD.u32(total, here, C.sr_zero)
    for step in (C.c_one, C.c_two, C.c_four):
        k.SHFL.u32.xor(part, total, step)
        k.ADD.u32(total, total, part)
    k.ST.b32.glob(sums, texel, 0, total)
    k.EXIT()
    return k


@pytest.mark.parametrize("seed", SEEDS)
def test_quad_derivatives_and_warp_sums(seed):
    values = np.random.default_rng(1).uniform(-8, 8, (8, 2, 2, 2)).astype(np.float16)
    memory = Memory()
    image = upload(memory, values)  # [warp][quad][y][x], which is thread order
    slopes, sums = memory.alloc(4 * 64), memory.alloc(4 * 64)
    launch(quad_kernel(), memory, [image, slopes, sums], (8, 8), (1, 1), seed, stage=3)

    ddx = np.repeat(values[..., 1:] - values[..., :1], 2, axis=3)
    ddy = np.repeat(values[:, :, 1:] - values[:, :, :1], 2, axis=2)
    expected = np.stack([ddx, ddy], axis=-1).ravel()
    result = np.frombuffer(memory.read(slopes, 4 * 64), np.float16)
    np.testing.assert_array_equal(result, expected)
    totals = values.view(np.uint16).reshape(8, 8).astype(np.uint32).sum(axis=1)
    np.testing.assert_array_equal(download(memory, sums, 64), np.repeat(totals, 8))
