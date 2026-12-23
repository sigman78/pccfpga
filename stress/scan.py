"""Exclusive prefix sum of 64 values per workgroup, as Blelloch's two trees in LDS.

Looks at: LDS strides that are powers of 2 and so hit few banks, many barriers, and steps in which
only a few threads have work.
"""

import numpy as np

from sim.asm import C, Kernel
from stress.host import Arrays, Host, arguments, constant

ABOUT = (
    "Replaces each value in a block of 64 with the sum of all values before it, a building "
    "block of many parallel algorithms."
)
STAGE = 1
THREADS, GROUPS = 64, 8


def values() -> np.ndarray:
    return np.random.default_rng(4).integers(0, 1 << 32, (GROUPS, THREADS), np.uint32)


def scan_kernel() -> Kernel:
    k = Kernel()
    s_in, s_out = arguments(k, 2)
    index, local, number = k.vreg("u32"), k.vreg("u32"), k.vreg("u32")
    k.MUL.u32(index, C.sr_bid_x, C.sr_bdim_x)
    k.ADD.u32(index, index, C.sr_tid_x)
    k.SHL.u32(index, index, C.c_two)
    k.SHL.u32(local, C.sr_tid_x, C.c_two)
    k.ADD.u32(number, C.sr_tid_x, C.c_one)
    a, b = k.vreg("u32"), k.vreg("u32")
    k.LD.b32.glob(a, s_in, index, 0)
    k.ST.b32.lds(local, C.sr_zero, 0, a)

    # Thread t handles the pair of nodes that ends at element (t + 1) * 2 * step - 1.
    step, span, back = constant(k, 4), k.sreg("u32"), k.sreg("u32")  # in bytes
    count, right, busy = constant(k, THREADS // 2), k.vreg("u32"), k.preg()

    def open_step() -> None:
        k.BAR()
        k.SHL.u32(span, step, C.c_one)
        k.SUB.u32(back, C.sr_zero, step)
        k.CMP.u32.lt(busy, C.sr_tid_x, count)

    def load_pair() -> None:
        k.MUL.u32(right, number, span)
        k.LD.b32.lds(a, right, back, -4)
        k.LD.b32.lds(b, right, C.sr_zero, -4)

    k.label("up")
    open_step()
    with k.warp_if(busy):
        load_pair()
        k.ADD.u32(b, a, b)
        k.ST.b32.lds(right, C.sr_zero, -4, b)
    k.SHL.u32(step, step, C.c_one)
    k.SHR.u32(count, count, C.c_one)
    k.BRA.nz(count, "up")

    k.BAR()
    k.CMP.u32.eq(busy, C.sr_tid_x, C.sr_zero)
    k.ST.b32.lds(C.sr_zero, C.sr_zero, 4 * (THREADS - 1), C.sr_zero, guard=busy)
    k.MOVI(count, 1)
    k.MOVI(step, 4 * (THREADS // 2))
    k.label("down")
    open_step()
    with k.warp_if(busy):
        load_pair()
        k.ST.b32.lds(right, back, -4, b)
        k.ADD.u32(b, a, b)
        k.ST.b32.lds(right, C.sr_zero, -4, b)
    k.SHR.u32(step, step, C.c_one)
    k.SHL.u32(count, count, C.c_one)
    k.SUB.u32(back, step, C.c_two)  # 0 after the step of 4 bytes
    k.BRA.nz(back, "down")

    k.BAR()
    k.LD.b32.lds(a, local, C.sr_zero, 0)
    k.ST.b32.glob(s_out, index, 0, a)
    k.EXIT()
    return k


def run(host: Host) -> Arrays:
    source, result = host.upload(values()), host.alloc(GROUPS * THREADS)
    host.launch(scan_kernel(), [source, result], (THREADS, 1), (GROUPS, 1), lds=4 * THREADS)
    return {"sums": host.download(result, GROUPS * THREADS).reshape(GROUPS, THREADS)}


def reference() -> Arrays:
    sums = np.cumsum(values(), axis=1, dtype=np.uint32)
    return {"sums": np.hstack([np.zeros((GROUPS, 1), np.uint32), sums[:, :-1]])}
