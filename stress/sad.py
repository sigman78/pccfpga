"""Block motion search by the sum of absolute differences, after Parboil SAD.

One workgroup per 8 x 8 block of a 32 x 32 frame, and one thread per candidate offset. Each thread
computes the SAD of the four 4 x 4 parts, and a tree in LDS picks the best offset of the block.

Looks at: LD.u8 at every alignment, the cost of |a - b| without an ABS, and a minimum over a
workgroup without an ATOM_MIN.
"""

import numpy as np

from sim.asm import C, Kernel, bitcast
from stress.host import Arrays, Host, arguments, constant, thread_index

ABOUT = (
    "Finds where each 8 x 8 block of an image came from in an earlier frame. It tries 32 "
    "positions per block and keeps the one with the smallest difference, as video encoders do."
)
STAGE = 1
FRAME, BLOCK, PART = 32, 8, 4
SEARCH_X, SEARCH_Y = 8, 4  # offsets from -4 to 3, and from -2 to 1
CANDIDATES = SEARCH_X * SEARCH_Y
MARGIN = SEARCH_X // 2
WIDTH = FRAME + 2 * MARGIN  # the reference frame has a margin, so that no offset leaves it
BLOCKS = FRAME // BLOCK
PARTS = (BLOCK // PART) ** 2


def frames() -> tuple[np.ndarray, np.ndarray]:
    """The current and the reference frame. The current one is the other, moved and with noise."""
    rng = np.random.default_rng(1)
    y, x = np.mgrid[:WIDTH, :WIDTH]
    texture = 128 + 60 * np.sin(x / 3) + 50 * np.cos(y / 4 + x / 9) + rng.normal(0, 12, x.shape)
    reference = np.clip(texture, 0, 255).astype(np.uint8)
    moved = reference[MARGIN + 1 :, MARGIN - 1 :][:FRAME, :FRAME]
    current = np.clip(moved + rng.integers(-6, 7, moved.shape), 0, 255).astype(np.uint8)
    current[:BLOCK, :BLOCK] = 90  # flat, so many offsets are equally good
    return current, reference


def search_kernel() -> Kernel:
    k = Kernel()
    at_current, at_reference, s_parts, s_best = arguments(k, 4)
    thread = thread_index(k)

    # The corner of this block in the current frame, and of this candidate in the reference frame.
    x, y, size = k.sreg("u32"), k.sreg("u32"), constant(k, FRAME)
    k.SHL.u32(x, C.sr_bid_x, C.c_three)
    k.SHL.u32(y, C.sr_bid_y, C.c_three)
    k.MUL.u32(size, y, size)
    k.ADD.u32(at_current, at_current, size)
    k.ADD.u32(at_current, at_current, x)
    stride = constant(k, WIDTH)
    row, candidate = k.vreg("u32"), k.vreg("u32")
    k.ADD.u32(row, C.sr_tid_y, y)
    k.ADD.u32(row, row, C.c_two)  # the first offset is MARGIN - 2 rows down
    k.MUL.u32(candidate, row, stride)
    k.ADD.u32(candidate, candidate, C.sr_tid_x)
    k.ADD.u32(candidate, candidate, x)

    group, out = k.sreg("u32"), k.vreg("u32")
    k.MUL.u32(group, C.sr_bid_y, C.c_four)
    k.ADD.u32(group, group, C.sr_bid_x)
    k.SHL.u32(out, thread, C.c_four)  # four parts of 4 bytes
    k.MOVI(size, CANDIDATES * PARTS * 4)
    k.MUL.u32(size, size, group)
    k.ADD.u32(s_parts, s_parts, size)

    pixel, other = k.sreg("u32"), k.vreg("u32")
    a, b = bitcast(other, "i32"), bitcast(pixel, "i32")
    up, down = k.vreg("i32"), k.vreg("i32")
    sums = [k.vreg("i32") for _ in range(BLOCK // PART)]
    total = k.vreg("i32")
    rows, halves = k.sreg("u32"), k.sreg("u32")
    k.MOVI(total, 0)
    k.MOVI(halves, BLOCK // PART)
    frame = constant(k, FRAME)
    k.label("next_parts")
    for part in sums:
        k.MOVI(part, 0)
    k.MOVI(rows, PART)
    k.label("next_row")
    for column in range(BLOCK):
        k.LD.u8.glob(pixel, at_current, C.sr_zero, column)
        k.LD.u8.glob(other, at_reference, candidate, column)
        k.SUB.i32(up, a, b)
        k.SUB.i32(down, b, a)
        k.MAX.i32(up, up, down)
        k.ADD.i32(sums[column // PART], sums[column // PART], up)
    k.ADD.u32(at_current, at_current, frame)
    k.ADD.u32(candidate, candidate, stride)
    k.SUB.u32(rows, rows, C.c_one)
    k.BRA.nz(rows, "next_row")
    for n, part in enumerate(sums):
        k.ST.b32.glob(s_parts, out, 4 * n, part)
        k.ADD.i32(total, total, part)
    k.ADD.u32(out, out, C.c_eight)
    k.SUB.u32(halves, halves, C.c_one)
    k.BRA.nz(halves, "next_parts")

    # The minimum of (SAD, thread), so that equally good offsets have one winner.
    key, rival, slot = k.vreg("u32"), k.vreg("u32"), k.vreg("u32")
    index_bits = constant(k, 5)
    k.SHL.u32(key, bitcast(total, "u32"), index_bits)
    k.OR.u32(key, key, thread)
    k.SHL.u32(slot, thread, C.c_two)
    k.ST.b32.lds(slot, C.sr_zero, 0, key)
    step, reach = constant(k, CANDIDATES // 2), k.sreg("u32")
    low = k.preg()
    k.label("halve")
    k.BAR()
    k.SHL.u32(reach, step, C.c_two)
    k.CMP.u32.lt(low, thread, step)
    with k.warp_if(low):
        k.LD.b32.lds(rival, slot, reach, 0)
        k.MIN.u32(key, key, rival)
        k.ST.b32.lds(slot, C.sr_zero, 0, key)
    k.SHR.u32(step, step, C.c_one)
    k.BRA.nz(step, "halve")
    k.CMP.u32.eq(low, thread, C.sr_zero)
    k.SHL.u32(group, group, C.c_two)
    k.ST.b32.glob(s_best, group, 0, key, guard=low)
    k.EXIT()
    return k


def run(host: Host) -> Arrays:
    current, reference = (host.upload(frame) for frame in frames())
    count = BLOCKS**2
    parts = host.alloc(count * CANDIDATES * PARTS)
    best = host.alloc(count)
    args = [current, reference, parts, best]
    host.launch(search_kernel(), args, (SEARCH_X, SEARCH_Y), (BLOCKS, BLOCKS), lds=4 * CANDIDATES)
    return {
        "parts": host.download(parts, count * CANDIDATES * PARTS).reshape(count, CANDIDATES, PARTS),
        "best": host.download(best, count),
    }


def reference() -> Arrays:
    current, frame = (f.astype(np.int64) for f in frames())
    parts = np.zeros((BLOCKS**2, CANDIDATES, PARTS), np.int64)
    corners = [(y, x) for y in range(0, FRAME, BLOCK) for x in range(0, FRAME, BLOCK)]
    for group, (y, x) in enumerate(corners):
        block = current[y : y + BLOCK, x : x + BLOCK]
        for candidate in range(CANDIDATES):
            dy, dx = divmod(candidate, SEARCH_X)
            dy += MARGIN - SEARCH_Y // 2
            other = frame[y + dy : y + dy + BLOCK, x + dx : x + dx + BLOCK]
            error = np.abs(block - other).reshape(2, PART, 2, PART)
            parts[group, candidate] = error.sum(axis=(1, 3)).ravel()
    totals = parts.sum(axis=2)
    return {"parts": parts, "best": totals.min(axis=1) << 5 | totals.argmin(axis=1)}
