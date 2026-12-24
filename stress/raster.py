"""Tile-based rasterizer: triangles go into bins, and each 16 x 16 tile is drawn in LDS.

The first launch appends each triangle to the tiles that its bounding box touches. The second one
runs a workgroup per tile. Depth (Z16) and triangle number share one word, so one unsigned compare
settles both the depth test and a tie, whatever the order of the bin.

Looks at: appending with ATOM_ADD, q8.24 slopes on q16.16 positions, a branch that skips shading if
the depth test fails in all lanes, and how many uniform values a triangle needs.
"""

import numpy as np

from sim.asm import P0, C, Kernel, bitcast
from stress.host import Arrays, Host, arguments, constant

ABOUT = (
    "Draws overlapping triangles into a 64 x 64 image. The first launch lists the triangles of "
    "each 16 x 16 tile, and the second draws the tiles with a depth test."
)
SIZE, TILE, COUNT = 64, 16, 8
TILES = SIZE // TILE
BACKGROUND = 0xFF281C14
# Triangle record in words: A, B and C of three edges, then of depth and of brightness, then color.
# Each is A * x + B * y + C, with q8.24 slopes and a q16.16 constant. Records are 64 bytes.
EDGES, DEPTH, LIGHT, COLOR = 0, 9, 12, 15


def triangles() -> tuple[np.ndarray, np.ndarray]:
    """Records, and bounding boxes in pixels as 4 bytes: left, top, right, bottom."""
    rng = np.random.default_rng(8)
    records, boxes = np.zeros((COUNT, 16), np.int64), np.zeros((COUNT, 4), np.uint8)
    for record, box in zip(records, boxes, strict=True):
        while True:  # until the size and the slopes suit the formats
            points = rng.integers(0, SIZE * 16, 2) + rng.integers(-400, 400, (3, 2))
            points = np.clip(points, 0, SIZE * 16 - 1) / 16  # vertices on 1/16 of a pixel
            sides = np.hstack([points, np.ones((3, 1))])
            area = np.linalg.det(sides)
            if area < 0:
                points[[1, 2]], sides[[1, 2]] = points[[2, 1]], sides[[2, 1]]
            if abs(area) < 150:
                continue
            depth = np.linalg.solve(sides, rng.uniform(100, 3000, 3))
            light = np.linalg.solve(sides, rng.uniform(0.2, 1.3, 3))
            if abs(depth[:2]).max() < 100:
                break
        planes = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = points[i, 1] - points[j, 1], points[j, 0] - points[i, 0]
            planes.append((a, b, -(a * points[i, 0] + b * points[i, 1])))
        planes += [depth, light]
        record[:COLOR] = np.round(np.array(planes) * [2**24, 2**24, 2**16]).ravel()
        record[COLOR] = rng.integers(0, 1 << 24)
        box[:] = *np.floor(points.min(axis=0)), *np.floor(points.max(axis=0))
    records[-1, :COLOR], boxes[-1] = records[0, :COLOR], boxes[0]  # a tie: the first one wins
    return records.astype(np.uint32), boxes


def binning_kernel() -> Kernel:
    k = Kernel()
    s_boxes, s_counts, s_bins, s_capacity = arguments(k, 4)
    box = k.vreg("u32")
    todo, wrap = k.preg(), k.preg()
    everyone, scratch = k.sreg("u32"), k.sreg("u32")
    k.CMP.u32.lt(todo, C.sr_tid_x, s_capacity)
    k.SAVEXEC(everyone, todo, "done")
    k.SHL.u32(box, C.sr_tid_x, C.c_two)
    bounds = [k.vreg("u32") for _ in range(4)]
    for byte, bound in enumerate(bounds):
        k.LD.u8.glob(bound, s_boxes, box, byte)
        k.SHR.u32(bound, bound, C.c_four)  # pixels to tiles
    left, top, right, bottom = bounds
    x, tile, slot, at = (k.vreg("u32") for _ in range(4))
    k.ADD.u32(x, left, C.sr_zero)
    k.label("next_tile")
    k.CMP.u32.le(todo, top, bottom)
    k.SAVEXEC(scratch, todo, "done")
    k.SHL.u32(tile, top, C.c_two)  # 4 tiles per row
    k.ADD.u32(tile, tile, x)
    k.SHL.u32(at, tile, C.c_two)
    k.ATOM_ADD.u32.glob(slot, s_counts, at, 0, C.c_one)
    k.MUL.u32(at, tile, s_capacity)
    k.ADD.u32(at, at, slot)
    k.SHL.u32(at, at, C.c_two)
    k.ST.b32.glob(s_bins, at, 0, C.sr_tid_x)
    k.ADD.u32(x, x, C.c_one)
    k.CMP.u32.gt(wrap, x, right)
    k.ADD.u32(x, left, C.sr_zero, guard=wrap)
    k.ADD.u32(top, top, C.c_one, guard=wrap)
    k.BRA("next_tile")
    k.label("done")
    k.SETEXEC(everyone)
    k.EXIT()
    return k


def tile_kernel() -> Kernel:
    """Each thread owns 4 pixels: column tid_x, and rows tid_y, tid_y + 4, + 8 and + 12."""
    k = Kernel()
    s_records, s_counts, s_bins, s_capacity, s_color, s_keys = arguments(k, 6)
    tile, left, at = k.sreg("u32"), k.sreg("u32"), k.sreg("u32")
    k.SHL.u32(tile, C.sr_bid_y, C.c_two)
    k.ADD.u32(tile, tile, C.sr_bid_x)
    k.SHL.u32(at, tile, C.c_two)
    k.LD.b32.glob(left, s_counts, at, 0)
    k.MUL.u32(at, at, s_capacity)
    k.ADD.u32(at, at, s_bins)

    # Pixel centers in q16.16, and offsets of the first pixel in LDS and in the image.
    origin, whole = k.sreg("i32"), k.vreg("i32")
    column, row = k.vreg("i32"), k.vreg("i32")
    x, first_y, y = (k.vreg("i32") for _ in range(3))
    one, middle = constant(k, 1 << 16, "i32"), constant(k, 1 << 15, "i32")
    for pixel, center, block, thread in (
        (column, x, C.sr_bid_x, C.sr_tid_x),
        (row, first_y, C.sr_bid_y, C.sr_tid_y),
    ):
        k.MUL.i32(origin, block, C.c_sixteen)
        k.ADD.i32(pixel, origin, thread)
        k.FMA.i32(center, pixel, one, middle, 0)
    local, out = k.vreg("u32"), k.vreg("u32")
    k.SHL.u32(local, C.sr_tid_y, C.c_four)
    k.ADD.u32(local, local, C.sr_tid_x)
    k.SHL.u32(local, local, C.c_two)
    k.FMA.i32(whole, row, constant(k, SIZE, "i32"), column, 0)
    k.SHL.u32(out, bitcast(whole, "u32"), C.c_two)
    background, keys = constant(k, BACKGROUND), TILE * TILE * 4  # LDS: colors, then keys
    for n in range(4):
        k.ST.b32.lds(local, C.sr_zero, 256 * n, background)
        k.ST.b32.lds(local, C.sr_zero, keys + 256 * n, C.c_neg_one)

    k.BRA.z(left, "resolve")
    k.label("next_triangle")
    index, record = k.sreg("u32"), k.sreg("u32")
    k.LD.b32.glob(index, at, C.sr_zero, 0)
    k.SHL.u32(record, index, constant(k, 6))
    planes = []
    for first in (*range(EDGES, DEPTH, 3), DEPTH, LIGHT):
        plane = k.sreg("i32"), k.sreg("i32"), k.sreg("i32"), k.vreg("i32")
        for n, reg in enumerate(plane[:3]):
            k.LD.b32.glob(reg, s_records, record, 4 * (first + n))
        k.FMA.i32(plane[3], plane[0], x, plane[2], 24)  # A * x + C holds for all rows
        planes.append(plane)
    *edges, depth, light = planes
    color, channels = k.sreg("u32"), [k.sreg("u32") for _ in range(3)]
    k.LD.b32.glob(color, s_records, record, 4 * COLOR)
    for n, channel in enumerate(channels):
        k.UNPACK.u8(channel, color, n)

    value, far, key, old = k.vreg("i32"), k.vreg("u32"), k.vreg("u32"), k.vreg("u32")
    lit, shaded = [k.vreg("i32") for _ in range(3)], k.vreg("u32")
    visible, slot, rows_left = k.preg(), k.sreg("u32"), k.sreg("i32")
    everyone, scratch = k.sreg("u32"), k.sreg("u32")
    four_rows, row_step = constant(k, 4 << 16, "i32"), constant(k, 256)
    k.ADD.i32(y, first_y, C.sr_zero)
    k.MOVI(slot, 0)
    k.MOVI(rows_left, 4)
    k.label("next_row")
    for n, (_, b, _, along) in enumerate(edges):
        k.FMA.i32(value, b, y, along, 24)
        k.CMP.i32.ge(visible, value, C.sr_zero, guard=visible if n else P0)
    k.SAVEXEC(everyone, visible, "hidden")
    k.FMA.i32(value, depth[1], y, depth[3], 24)
    k.MAX.i32(value, value, C.sr_zero)
    k.SHR.u32(far, bitcast(value, "u32"), C.c_sixteen)
    k.PACK.u32.h16(key, index, far)
    k.LD.b32.lds(old, local, slot, keys)
    k.CMP.u32.lt(visible, key, old)
    k.SAVEXEC(scratch, visible, "hidden")
    k.ST.b32.lds(local, slot, keys, key)
    k.FMA.i32(value, light[1], y, light[3], 24)
    for result, channel in zip(lit, channels, strict=True):
        k.FMA.i32.rnd(result, bitcast(channel, "i32"), value, C.sr_zero, 16)
    k.PACK.i32.rgb8(shaded, *lit, 255)
    k.ST.b32.lds(local, slot, 0, shaded)
    k.label("hidden")
    k.SETEXEC(everyone)
    k.ADD.i32(y, y, four_rows)
    k.ADD.u32(slot, slot, row_step)
    k.SUB.i32(rows_left, rows_left, C.c_one)
    k.BRA.nz(rows_left, "next_row")
    k.ADD.u32(at, at, C.c_four)
    k.SUB.u32(left, left, C.c_one)
    k.BRA.nz(left, "next_triangle")

    k.label("resolve")
    for n in range(4):
        for base, start in ((s_color, 0), (s_keys, keys)):
            k.LD.b32.lds(old, local, C.sr_zero, start + 256 * n)
            k.ST.b32.glob(base, out, 4 * SIZE * 4 * n, old)
    k.EXIT()
    return k


def run(host: Host) -> Arrays:
    records, boxes = (host.upload(array) for array in triangles())
    counts = host.upload(np.zeros(TILES * TILES, np.uint32))
    bins = host.alloc(TILES * TILES * COUNT)
    color, keys = host.alloc(SIZE * SIZE), host.alloc(SIZE * SIZE)
    host.launch(binning_kernel(), [boxes, counts, bins, COUNT], (16, 1))
    args = [records, counts, bins, COUNT, color, keys]
    host.launch(tile_kernel(), args, (TILE, 4), (TILES, TILES), lds=8 * TILE * TILE)
    return {
        "counts": host.download(counts, TILES * TILES),
        "image": host.download(color, SIZE * SIZE).reshape(SIZE, SIZE),
        "keys": host.download(keys, SIZE * SIZE).reshape(SIZE, SIZE),
    }


def reference() -> Arrays:
    records, boxes = triangles()
    y, x = (np.mgrid[:SIZE, :SIZE].astype(np.int64) << 16) + (1 << 15)
    keys = np.full((SIZE, SIZE), 0xFFFFFFFF, np.int64)
    image = np.full((SIZE, SIZE), BACKGROUND, np.int64)
    counts = np.zeros((TILES, TILES), np.int64)
    for index, record in enumerate(records.view(np.int32).astype(np.int64)):
        x0, y0, x1, y1 = boxes[index] // TILE
        counts[y0 : y1 + 1, x0 : x1 + 1] += 1
        # The kernel rounds down after each FMA, so the reference must too.
        planes = record[:COLOR].reshape(5, 3)
        along = [(a * x + (c << 24)) >> 24 for a, _, c in planes]
        rows = zip(planes, along, strict=True)
        *edges, depth, light = [(b * y + (start << 24)) >> 24 for (_, b, _), start in rows]
        key = np.maximum(depth >> 16, 0) << 16 | index
        visible = (np.min(edges, axis=0) >= 0) & (key < keys)
        keys[visible] = key[visible]
        color = np.full((SIZE, SIZE), 0xFF000000, np.int64)
        for n in range(3):
            channel = (record[COLOR] >> 8 * n & 255) * light + (1 << 15) >> 16
            color |= np.clip(channel, 0, 255) << 8 * n
        image[visible] = color[visible]
    return {"counts": counts.ravel(), "image": image, "keys": keys}
