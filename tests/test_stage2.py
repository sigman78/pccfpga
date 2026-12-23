"""Stage 2 kernels: mixed-format GEMM and a 64 x 64 tile-based compute rasterizer.

Both match an integer model bit for bit, under both schedulers (SIM-004). FMA corner cases are in
tests/test_core_fma.py.
"""

import numpy as np
import pytest
from test_stage1 import argument, download, launch, upload

from sim.asm import P0, C, Kernel, bitcast
from sim.memory import Memory

SEEDS = [None, 1, 2, 3]


@pytest.mark.parametrize("seed", SEEDS)
def test_gemm(seed):
    """C = A x B with q8.24 weights and q16.16 data, one thread per element of C."""
    block, grid = (8, 8), (2, 2)
    rows, cols, depth = 16, 16, 12
    rng = np.random.default_rng(3)
    a_real, b_real = rng.uniform(-2, 2, (rows, depth)), rng.uniform(-50, 50, (depth, cols))
    a = np.round(a_real * 2**24).astype(np.int32)
    b = np.round(b_real * 2**16).astype(np.int32)
    memory = Memory()
    pa, pb, pc = upload(memory, a), upload(memory, b), memory.alloc(4 * rows * cols)

    k = Kernel()
    s_a, s_b, s_c, s_cols, s_depth = (argument(k, i) for i in range(5))
    row, col, at_a, at_b, at_c = (k.vreg("u32") for _ in range(5))
    left = k.sreg("u32")
    weight, value, total = k.vreg("q8_24"), k.vreg("q16_16"), k.vreg("q16_16")
    k.MUL.u32(col, C.sr_bid_x, C.sr_bdim_x)
    k.ADD.u32(col, col, C.sr_tid_x)
    k.MUL.u32(row, C.sr_bid_y, C.sr_bdim_y)
    k.ADD.u32(row, row, C.sr_tid_y)
    k.MUL.u32(at_a, row, s_depth)
    k.SHL.u32(at_a, at_a, C.c_two)
    k.SHL.u32(at_b, col, C.c_two)
    k.MUL.u32(at_c, row, s_cols)
    k.ADD.u32(at_c, at_c, col)
    k.SHL.u32(at_c, at_c, C.c_two)
    row_bytes = k.sreg("u32")
    k.SHL.u32(row_bytes, s_cols, C.c_two)
    k.MOVI(total, 0)
    k.ADD.u32(left, s_depth, C.sr_zero)
    k.label("term")
    k.LD.b32.glob(weight, s_a, at_a, 0)
    k.LD.b32.glob(value, s_b, at_b, 0)
    k.FMA.q16_16.rnd.sat(total, weight, value, total, 24)
    k.ADD.u32(at_a, at_a, C.c_four)
    k.ADD.u32(at_b, at_b, row_bytes)
    k.SUB.u32(left, left, C.c_one)
    k.BRA.nz(left, "term")
    k.ST.b32.glob(s_c, at_c, 0, total)
    k.EXIT()

    launch(k, memory, [pa, pb, pc, cols, depth], block, grid, seed, stage=2)
    expected = np.zeros((rows, cols), np.int64)
    for i in range(depth):  # the kernel rounds after every term, so the model must too
        product = a[:, i, None].astype(np.int64) * b[None, i, :]
        expected = (product + (expected << 24) + (1 << 23)) >> 24
    result = download(memory, pc, rows * cols).view(np.int32).reshape(rows, cols)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_allclose(result / 2**16, a_real @ b_real, atol=depth * 2**-16 * 2)


SIZE, TILE = 64, 16
TILES = SIZE // TILE
FAR = 0x7FFFFFFF
NO_TRIANGLE = 0xFFFFFFFF
BACKGROUND = 0xFF201010
# Triangle record, in words: three vertices, depth at the first one, depth slopes, color.
X0, Y0, X1, Y1, X2, Y2, Z0, DZDX, DZDY, COLOR = range(10)
RECORD = 10


def make_triangles(count):
    """Random triangles as records of 32-bit words, wound so that edge functions are positive."""
    rng = np.random.default_rng(4)
    records = np.zeros((count, RECORD), np.int64)
    for record in records:
        area, slopes = 0, [0.0]
        while abs(area) < 60 or np.abs(slopes).max() > 100:  # slopes must fit in q8.24
            x, y = rng.integers(0, SIZE, 3), rng.integers(0, SIZE, 3)
            area = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
            if area == 0:
                continue
            if area < 0:
                x[[1, 2]], y[[1, 2]] = x[[2, 1]], y[[2, 1]]
            z = rng.uniform(1, 100, 3)
            sides = [[x[1] - x[0], y[1] - y[0]], [x[2] - x[0], y[2] - y[0]]]
            slopes = np.linalg.solve(sides, z[1:] - z[0])
        record[[X0, X1, X2]], record[[Y0, Y1, Y2]] = x, y
        record[Z0] = round(z[0] * 2**16)
        record[[DZDX, DZDY]] = np.round(slopes * 2**24)
        record[COLOR] = 0xFF000000 | rng.integers(0, 1 << 24)
    records[-1] = records[0]  # equal depth everywhere: the lower index must win
    records[-1, COLOR] = 0xFFFFFFFF
    return records.astype(np.uint32)


def model_image(triangles):
    """Integer model of the rasterizer: (color, depth, triangle index) per pixel."""
    py, px = np.mgrid[:SIZE, :SIZE].astype(np.int64)
    depth = np.full((SIZE, SIZE), FAR, np.int64)
    owner = np.full((SIZE, SIZE), NO_TRIANGLE, np.int64)
    color = np.full((SIZE, SIZE), BACKGROUND, np.int64)
    for index, record in enumerate(triangles.view(np.int32).astype(np.int64)):
        x, y = record[[X0, X1, X2]], record[[Y0, Y1, Y2]]
        inside = np.ones_like(px, bool)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            inside &= (x[j] - x[i]) * (py - y[i]) - (y[j] - y[i]) * (px - x[i]) >= 0
        z = ((px - x[0]) * record[DZDX] + (record[Z0] << 8) + 128) >> 8
        z = ((py - y[0]) * record[DZDY] + (z << 8) + 128) >> 8
        nearer = inside & (z < depth)
        depth[nearer], owner[nearer] = z[nearer], index
        color[nearer] = triangles[index, COLOR]
    return color, depth, owner


def binning_kernel():
    """Pass 1: each thread appends its triangle to every tile that its bounding box touches."""
    k = Kernel()
    s_triangles, s_counts, s_bins, s_capacity = (argument(k, i) for i in range(4))
    index, at = k.vreg("u32"), k.vreg("u32")
    k.MUL.u32(index, C.sr_tid_y, C.sr_bdim_x)
    k.ADD.u32(index, index, C.sr_tid_x)
    words = k.sreg("u32")
    k.MOVI(words, 4 * RECORD)
    k.MUL.u32(at, index, words)
    v = k.vreg("i32")
    bounds = []
    for first in (X0, Y0):
        low, high = k.vreg("i32"), k.vreg("i32")
        k.LD.b32.glob(low, s_triangles, at, 4 * first)
        k.ADD.i32(high, low, C.sr_zero)
        for vertex in (1, 2):
            k.LD.b32.glob(v, s_triangles, at, 4 * (first + 2 * vertex))
            k.MIN.i32(low, low, v)
            k.MAX.i32(high, high, v)
        k.SHR.i32(low, low, C.c_four)  # pixels to tiles
        k.SHR.i32(high, high, C.c_four)
        bounds += [low, high]
    left, right, top, bottom = bounds
    tx, ty, tile, slot, to = k.vreg("i32"), k.vreg("i32"), *(k.vreg("u32") for _ in range(3))
    k.ADD.i32(tx, left, C.sr_zero)
    k.ADD.i32(ty, top, C.sr_zero)
    everyone, scratch = k.sreg("u32"), k.sreg("u32")
    inside, wrap = k.preg(), k.preg()
    tiles = k.sreg("i32")
    k.MOVI(tiles, TILES)
    k.SAVEXEC(everyone, P0)
    k.label("next_tile")
    k.CMP.i32.le(inside, ty, bottom)
    k.SAVEXEC(scratch, inside)
    k.BRA.none("done")
    cell = k.vreg("i32")
    k.FMA.i32(cell, ty, tiles, tx, 0)
    k.ADD.u32(tile, bitcast(cell, "u32"), C.sr_zero)
    k.SHL.u32(to, tile, C.c_two)
    k.ATOM_ADD.u32.glob(slot, s_counts, to, 0, C.c_one)
    k.MUL.u32(to, tile, s_capacity)
    k.ADD.u32(to, to, slot)
    k.SHL.u32(to, to, C.c_two)
    k.ST.b32.glob(s_bins, to, 0, index)
    k.ADD.i32(tx, tx, C.c_one)
    k.CMP.i32.gt(wrap, tx, right)
    k.ADD.i32(tx, left, C.sr_zero, guard=wrap)
    k.ADD.i32(ty, ty, C.c_one, guard=wrap)
    k.BRA("next_tile")
    k.label("done")
    k.SETEXEC(everyone)
    k.EXIT()
    return k


def tile_kernel(tuned=False):
    """Pass 2: one workgroup per 16 x 16 tile, with its depth and owner buffers in LDS.

    Each thread owns 4 pixels: column tid_x, and rows tid_y, tid_y + 4, tid_y + 8 and tid_y + 12.

    `tuned` computes a * px + c once per triangle instead of once per row. It also uses CMP with a
    guard to narrow a predicate: `@p1 CMP p1` clears lanes of p1, so no PLOG is needed.
    """
    k = Kernel()
    s_triangles, s_counts, s_bins, s_capacity, s_color, s_depth = (argument(k, i) for i in range(6))
    tile, left, at = k.sreg("u32"), k.sreg("u32"), k.sreg("u32")
    k.SHL.u32(tile, C.sr_bid_y, C.c_two)  # 4 tiles per row
    k.ADD.u32(tile, tile, C.sr_bid_x)
    k.SHL.u32(at, tile, C.c_two)
    k.LD.b32.glob(left, s_counts, at, 0)
    k.MUL.u32(at, tile, s_capacity)
    k.SHL.u32(at, at, C.c_two)
    k.ADD.u32(at, at, s_bins)  # next entry of this tile's list

    px, origin_y, local = k.vreg("i32"), k.vreg("i32"), k.vreg("u32")
    origin = k.sreg("i32")
    k.MUL.i32(origin, C.sr_bid_x, C.c_sixteen)
    k.ADD.i32(px, origin, C.sr_tid_x)
    k.MUL.i32(origin, C.sr_bid_y, C.c_sixteen)
    k.ADD.i32(origin_y, origin, C.sr_tid_y)
    # LDS: 256 depths at 0, then 256 owners at 1024. Rows are 64 bytes.
    k.SHL.u32(local, C.sr_tid_y, C.c_four)
    k.ADD.u32(local, local, C.sr_tid_x)
    k.SHL.u32(local, local, C.c_two)
    far = k.sreg("u32")
    k.MOVI(far, FAR)
    for row in range(4):
        k.ST.b32.lds(local, C.sr_zero, 256 * row, far)
        k.ST.b32.lds(local, C.sr_zero, 1024 + 256 * row, C.c_neg_one)

    k.BRA.z(left, "resolve")
    k.label("next_triangle")
    index, record = k.sreg("u32"), k.sreg("u32")
    k.LD.b32.glob(index, at, C.sr_zero, 0)
    k.MOVI(record, 4 * RECORD)
    k.MUL.u32(record, index, record)
    k.ADD.u32(record, record, s_triangles)
    xs, ys = [k.sreg("i32") for _ in range(3)], [k.sreg("i32") for _ in range(3)]
    for n in range(3):
        k.LD.b32.glob(xs[n], record, C.sr_zero, 8 * n)
        k.LD.b32.glob(ys[n], record, C.sr_zero, 8 * n + 4)
    z0, dzdx, dzdy = k.sreg("q16_16"), k.sreg("q8_24"), k.sreg("q8_24")
    k.LD.b32.glob(z0, record, C.sr_zero, 4 * Z0)
    k.LD.b32.glob(dzdx, record, C.sr_zero, 4 * DZDX)
    k.LD.b32.glob(dzdy, record, C.sr_zero, 4 * DZDY)

    # Edge i -> j as a * px + b * py + c >= 0, with uniform coefficients.
    edges = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b, c = (k.sreg("i32") for _ in range(3))
        k.SUB.i32(a, ys[i], ys[j])
        k.SUB.i32(b, xs[j], xs[i])
        k.FMA.i32(c, a, xs[i], C.sr_zero, 0)
        k.FMA.i32(c, b, ys[i], c, 0)
        k.SUB.i32(c, C.sr_zero, c)
        edges.append((a, b, c))

    py, e, dx, dy = (k.vreg("i32") for _ in range(4))
    z_row, z, old_z, old_owner = k.vreg("q16_16"), k.vreg("q16_16"), k.vreg("q16_16"), k.vreg("u32")
    inside, test, tie = k.preg(), k.preg(), k.preg()
    k.SUB.i32(dx, px, xs[0])
    k.FMA.q16_16.rnd(z_row, dx, dzdx, z0, 8)
    k.ADD.i32(py, origin_y, C.sr_zero)
    columns = [k.vreg("i32") for _ in edges] if tuned else []
    for column, (a, _, c) in zip(columns, edges, strict=False):
        k.FMA.i32(column, a, px, c, 0)
    for row in range(4):
        if tuned:
            for n, (column, (_, b, _)) in enumerate(zip(columns, edges, strict=True)):
                k.FMA.i32(e, b, py, column, 0)
                k.CMP.i32.ge(inside, e, C.sr_zero, guard=inside if n else P0)
        else:
            k.PLOG.and_(inside, P0, P0)
            for a, b, c in edges:
                k.FMA.i32(e, a, px, c, 0)
                k.FMA.i32(e, b, py, e, 0)
                k.CMP.i32.ge(test, e, C.sr_zero)
                k.PLOG.and_(inside, inside, test)
        with k.warp_if(inside):
            k.SUB.i32(dy, py, ys[0])
            k.FMA.q16_16.rnd(z, dy, dzdy, z_row, 8)
            k.LD.b32.lds(old_z, local, C.sr_zero, 256 * row)
            k.LD.b32.lds(old_owner, local, C.sr_zero, 1024 + 256 * row)
            # Bin order depends on scheduling, so equal depths go to the lower triangle index.
            k.CMP.q16_16.eq(tie, z, old_z)
            if tuned:
                k.CMP.u32.lt(tie, index, old_owner, guard=tie)
            else:
                k.CMP.u32.lt(test, index, old_owner)
                k.PLOG.and_(tie, tie, test)
            k.CMP.q16_16.lt(test, z, old_z)
            k.PLOG.or_(test, test, tie)
            k.ST.b32.lds(local, C.sr_zero, 256 * row, z, guard=test)
            k.ST.b32.lds(local, C.sr_zero, 1024 + 256 * row, index, guard=test)
        k.ADD.i32(py, py, C.c_four)
    k.ADD.u32(at, at, C.c_four)
    k.SUB.u32(left, left, C.c_one)
    k.BRA.nz(left, "next_triangle")

    k.label("resolve")
    pixel, to, color, owner, hit = *(k.vreg("u32") for _ in range(4)), k.preg()
    width = k.sreg("i32")
    k.MOVI(width, SIZE)
    position = k.vreg("i32")
    k.FMA.i32(position, origin_y, width, px, 0)
    k.ADD.u32(pixel, bitcast(position, "u32"), C.sr_zero)
    k.SHL.u32(to, pixel, C.c_two)
    background, record_bytes = k.sreg("u32"), k.sreg("u32")
    k.MOVI(background, BACKGROUND)
    k.MOVI(record_bytes, 4 * RECORD)
    for row in range(4):
        k.LD.b32.lds(owner, local, C.sr_zero, 1024 + 256 * row)
        k.CMP.u32.ne(hit, owner, C.c_neg_one)
        k.ADD.u32(color, background, C.sr_zero)
        k.MUL.u32(pixel, owner, record_bytes)
        k.LD.b32.glob(color, s_triangles, pixel, 4 * COLOR, guard=hit)
        k.LD.b32.lds(old_z, local, C.sr_zero, 256 * row)
        k.ST.b32.glob(s_color, to, 4 * SIZE * 4 * row, color)
        k.ST.b32.glob(s_depth, to, 4 * SIZE * 4 * row, old_z)
    k.EXIT()
    return k


def rasterize(seed, tuned=False):
    """Two launches: tile lists built with ATOM_ADD, then read with LD (DEC-045)."""
    count = 24
    triangles = make_triangles(count)
    memory = Memory()
    source = upload(memory, triangles)
    counts = upload(memory, np.zeros(TILES * TILES, np.uint32))
    bins = memory.alloc(4 * TILES * TILES * count)
    color, depth = memory.alloc(4 * SIZE * SIZE), memory.alloc(4 * SIZE * SIZE)

    args = [source, counts, bins, count]
    launch(binning_kernel(), memory, args, (12, 2), (1, 1), seed, stage=2)
    args += [color, depth]
    grid = (TILES, TILES)
    counters = launch(tile_kernel(tuned), memory, args, (16, 4), grid, seed, lds=2048, stage=2)

    expected_color, expected_depth, owner = model_image(triangles)
    result = download(memory, color, SIZE * SIZE).reshape(SIZE, SIZE)
    np.testing.assert_array_equal(result, expected_color)
    result = download(memory, depth, SIZE * SIZE).reshape(SIZE, SIZE)
    np.testing.assert_array_equal(result, expected_depth)
    # The scene must exercise overlap, background and the tie-break to prove anything.
    assert len(np.unique(owner)) > count // 4
    assert (owner == NO_TRIANGLE).any() and (owner == 0).any() and (owner != count - 1).all()
    return counters


@pytest.mark.parametrize("seed", SEEDS)
def test_tile_rasterizer(seed):
    rasterize(seed)


@pytest.mark.parametrize("seed", [None, 1])
def test_tuned_tile_rasterizer(seed):
    rasterize(seed, tuned=True)
