"""The same prefix sum as `scan`, within warps by SHFL and only between warps through LDS.

Looks at: SHFL.idx toward lower lanes, one lane that speaks for its warp, and what SHFL saves
compared with the trees in LDS.
"""

from sim.asm import C, Kernel
from stress.host import Arrays, Host, arguments, constant
from stress.scan import GROUPS, THREADS, reference, values

__all__ = ["STAGE", "reference", "run"]

ABOUT = (
    "Computes the same running sums as scan, but passes values directly between lanes where it "
    "can, instead of through LDS."
)
STAGE = 3
WARPS = THREADS // 8


def scan_kernel() -> Kernel:
    k = Kernel()
    s_in, s_out = arguments(k, 2)
    index, value, total = k.vreg("u32"), k.vreg("u32"), k.vreg("u32")
    k.MUL.u32(index, C.sr_bid_x, C.sr_bdim_x)
    k.ADD.u32(index, index, C.sr_tid_x)
    k.SHL.u32(index, index, C.c_two)
    k.LD.b32.glob(value, s_in, index, 0)

    # Inclusive sums within the warp: add the lane 1, 2 and then 4 below, if there is one.
    k.ADD.u32(total, value, C.sr_zero)
    source, other, has = k.vreg("u32"), k.vreg("u32"), k.preg()
    for distance in (C.c_one, C.c_two, C.c_four):
        k.SUB.u32(source, C.sr_lane_id, distance)
        k.CMP.u32.ge(has, C.sr_lane_id, distance)
        k.SHFL.u32.idx(other, total, source)
        k.ADD.u32(total, total, other, guard=has)

    # Lane 7 has the sum of the warp. Every lane then loads the sum of another warp.
    last, slot = k.preg(), k.sreg("u32")
    seven = constant(k, 7)
    k.CMP.u32.eq(last, C.sr_lane_id, seven)
    k.SHL.u32(slot, C.sr_warp_id, C.c_two)
    k.ST.b32.lds(slot, C.sr_zero, 0, total, guard=last)
    k.BAR()
    before, lane = k.vreg("u32"), k.vreg("u32")
    k.SHL.u32(lane, C.sr_lane_id, C.c_two)
    k.MOVI(before, 0)
    k.CMP.u32.lt(has, C.sr_lane_id, C.sr_warp_id)
    k.LD.b32.lds(before, lane, C.sr_zero, 0, guard=has)
    for distance in (C.c_one, C.c_two, C.c_four):
        k.SHFL.u32.xor(other, before, distance)
        k.ADD.u32(before, before, other)

    k.ADD.u32(total, total, before)
    k.SUB.u32(total, total, value)  # exclusive
    k.ST.b32.glob(s_out, index, 0, total)
    k.EXIT()
    return k


def run(host: Host) -> Arrays:
    source, result = host.upload(values()), host.alloc(GROUPS * THREADS)
    host.launch(scan_kernel(), [source, result], (THREADS, 1), (GROUPS, 1), lds=4 * WARPS)
    return {"sums": host.download(result, GROUPS * THREADS).reshape(GROUPS, THREADS)}
