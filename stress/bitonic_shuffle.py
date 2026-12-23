"""Bitonic sort of 64 signed keys per workgroup, with SHFL for all steps within a warp.

Each lane holds one key. 15 of the 21 steps compare lanes of one warp and need no LDS. Steps between
warps are a subroutine, and so is the end of each merge.

Looks at: SHFL.xor with MIN and MAX, CALL and RET, and exchanging registers between warps.
"""

import numpy as np

from sim.asm import C, Kernel, Pred, Reg
from stress.host import Arrays, Host, arguments, constant

ABOUT = (
    "Sorts blocks of 64 numbers in the same way as bitonic, but compares them directly between "
    "lanes where it can, instead of through LDS."
)
STAGE = 3
THREADS, GROUPS = 64, 4


def keys() -> np.ndarray:
    """With duplicates and both ends of the range."""
    rng = np.random.default_rng(6)
    keys = rng.integers(-40, 40, (GROUPS, THREADS), np.int32)
    keys[1] = rng.integers(-(1 << 31), 1 << 31, THREADS)
    keys[2, [3, 40]] = -(1 << 31), (1 << 31) - 1
    return keys


def sort_kernel() -> Kernel:
    k = Kernel()
    s_in, s_out = arguments(k, 2)
    index, local, bit = k.vreg("u32"), k.vreg("u32"), k.vreg("u32")
    key, other = k.vreg("i32"), k.vreg("i32")
    k.MUL.u32(index, C.sr_bid_x, C.sr_bdim_x)
    k.ADD.u32(index, index, C.sr_tid_x)
    k.SHL.u32(index, index, C.c_two)
    k.SHL.u32(local, C.sr_tid_x, C.c_two)
    k.LD.b32.glob(key, s_in, index, 0)
    upper = {}
    for distance, reg in ((1, C.c_one), (2, C.c_two), (4, C.c_four)):
        upper[distance] = k.preg()
        k.AND.u32(bit, C.sr_lane_id, reg)
        k.CMP.u32.ne(upper[distance], bit, C.sr_zero)

    def keep(is_upper: Pred) -> None:
        """The lower lane of a pair keeps the smaller key, and the upper lane the larger one."""
        k.MIN.i32(key, key, other, guard=~is_upper)
        k.MAX.i32(key, key, other, guard=is_upper)

    def in_warp(mask: Reg, distance: int) -> None:
        k.SHFL.i32.xor(other, key, mask)
        keep(upper[distance])

    link, mask, distance = k.sreg("u32"), k.sreg("u32"), k.sreg("u32")
    in_warp(C.c_one, 1)
    in_warp(C.c_three, 2)
    in_warp(C.c_one, 1)
    in_warp(constant(k, 7), 4)
    k.CALL(link, "last_two")
    for size in (16, 32, 64):
        k.MOVI(mask, 4 * (size - 1))
        k.MOVI(distance, 4 * (size // 2))
        k.CALL(link, "between_warps")
        while size > 16:
            size //= 2
            k.MOVI(mask, 4 * (size // 2))
            k.MOVI(distance, 4 * (size // 2))
            k.CALL(link, "between_warps")
        k.CALL(link, "last_three")
    k.ST.b32.glob(s_out, index, 0, key)
    k.EXIT()

    k.label("last_three")
    in_warp(C.c_four, 4)
    k.label("last_two")
    in_warp(C.c_two, 2)
    in_warp(C.c_one, 1)
    k.RET(link)

    k.label("between_warps")  # with `mask` and `distance` in bytes
    partner, is_upper = k.vreg("u32"), k.preg()
    k.ST.b32.lds(local, C.sr_zero, 0, key)
    k.XOR.u32(partner, local, mask)
    k.AND.u32(bit, local, distance)
    k.CMP.u32.ne(is_upper, bit, C.sr_zero)
    k.BAR()
    k.LD.b32.lds(other, partner, C.sr_zero, 0)
    k.BAR()  # before the next call stores again
    keep(is_upper)
    k.RET(link)
    return k


def run(host: Host) -> Arrays:
    source, result = host.upload(keys()), host.alloc(GROUPS * THREADS)
    host.launch(sort_kernel(), [source, result], (THREADS, 1), (GROUPS, 1), lds=4 * THREADS)
    return {"keys": host.download(result, GROUPS * THREADS, np.int32).reshape(GROUPS, THREADS)}


def reference() -> Arrays:
    return {"keys": np.sort(keys(), axis=1)}
