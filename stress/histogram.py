"""Histogram of 256 bins that saturate at 255, after Parboil HISTO.

Each workgroup counts 1024 of 4096 pixels in LDS and then adds its bins to GLOB. A second launch
clamps the sums and packs them to bytes. The clamp needs its own launch, because ATOM_ADD wraps and
no workgroup may read a bin while others still add to it (SIM-005).

Looks at: ATOM_ADD in LDS and GLOB, bank conflicts on crowded bins, and the missing saturating
atomic.
"""

import numpy as np

from sim.asm import C, Kernel
from stress.host import Arrays, Host, arguments, constant, thread_index

ABOUT = (
    "Counts how often each of 256 brightness values occurs in a 64 x 64 image. Counts stop at 255."
)
STAGE = 1
SIZE, BINS, LIMIT = 64, 256, 255
THREADS, GROUPS = 64, 4
PIXELS = SIZE * SIZE // (THREADS * GROUPS)  # per thread


def image() -> np.ndarray:
    """Dark, with a few flat areas, so that some bins overflow and neighbors often agree."""
    rng = np.random.default_rng(2)
    pixels = np.clip(rng.gamma(2, 25, (SIZE, SIZE)), 0, 255).astype(np.uint8)
    pixels[10:30, 5:40] = 17
    pixels[40:60, 20:50] = 200
    return pixels


def count_kernel() -> Kernel:
    k = Kernel()
    s_pixels, s_bins = arguments(k, 2)
    thread = thread_index(k)
    mine = k.vreg("u32")
    k.SHL.u32(mine, thread, C.c_two)  # clears and merges bins t, t + 64, t + 128 and t + 192
    for n in range(BINS // THREADS):
        k.ST.b32.lds(mine, C.sr_zero, 4 * THREADS * n, C.sr_zero)
    k.BAR()

    at, stride = k.sreg("u32"), constant(k, THREADS)
    k.MUL.u32(at, C.sr_bid_x, constant(k, THREADS * PIXELS))
    k.ADD.u32(at, at, s_pixels)
    left, slot = constant(k, PIXELS), k.vreg("u32")
    k.label("next_pixel")
    k.LD.u8.glob(slot, at, thread, 0)
    k.SHL.u32(slot, slot, C.c_two)
    k.ATOM_ADD.u32.lds(C.sr_zero, slot, C.sr_zero, 0, C.c_one)
    k.ADD.u32(at, at, stride)
    k.SUB.u32(left, left, C.c_one)
    k.BRA.nz(left, "next_pixel")
    k.BAR()

    for n in range(BINS // THREADS):
        k.LD.b32.lds(slot, mine, C.sr_zero, 4 * THREADS * n)
        k.ATOM_ADD.u32.glob(C.sr_zero, s_bins, mine, 4 * THREADS * n, slot)
    k.EXIT()
    return k


def clamp_kernel() -> Kernel:
    k = Kernel()
    s_bins, s_bytes = arguments(k, 2)
    index, offset, value = k.vreg("u32"), k.vreg("u32"), k.vreg("u32")
    k.MUL.u32(index, C.sr_bid_x, C.sr_bdim_x)
    k.ADD.u32(index, index, C.sr_tid_x)
    k.SHL.u32(offset, index, C.c_two)
    k.LD.b32.glob(value, s_bins, offset, 0)
    k.MIN.u32(value, value, constant(k, LIMIT))
    k.ST.u8.glob(s_bytes, index, 0, value)
    k.EXIT()
    return k


def run(host: Host) -> Arrays:
    pixels, bins = host.upload(image()), host.upload(np.zeros(BINS, np.uint32))
    packed = host.alloc(BINS, np.uint8)
    host.launch(count_kernel(), [pixels, bins], (8, 8), (GROUPS, 1), lds=4 * BINS)
    host.launch(clamp_kernel(), [bins, packed], (THREADS, 1), (BINS // THREADS, 1))
    return {"counts": host.download(bins, BINS), "bytes": host.download(packed, BINS, np.uint8)}


def reference() -> Arrays:
    counts = np.bincount(image().ravel(), minlength=BINS)
    return {"counts": counts, "bytes": np.minimum(counts, LIMIT)}
