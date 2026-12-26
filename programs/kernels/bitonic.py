"""Bitonic sort of 128 signed keys with a payload per workgroup, in LDS.

Each of the 64 threads handles one pair per step, so no lane is ever idle. The first step of every
merge compares mirrored elements, which lets all comparisons go in the same direction.

Looks at: compare and swap without branches (CMP and SEL), constant LDS traffic with every stride,
and a barrier per step.
"""

import numpy as np

from host.launch import Arrays, Host
from host.snippets import arguments, constant
from sim.asm import C, Kernel

ABOUT = (
    "Sorts blocks of 128 numbers, each with an attached value, in a fixed pattern of compare "
    "and swap steps."
)
THREADS, COUNT, GROUPS = 64, 128, 2


def keys() -> np.ndarray:
    """Different within a workgroup, so that only one order of the payload is right."""
    rng = np.random.default_rng(5)
    steps = rng.integers(1, 1 << 24, (GROUPS, COUNT)).cumsum(axis=1) - (1 << 29)
    return rng.permuted(steps, axis=1).astype(np.int32)


def sort_kernel() -> Kernel:
    k = Kernel()
    s_keys, s_out, s_payload = arguments(k, 3)
    thread, local = C.sr_tid_x, k.vreg("u32")
    group = k.sreg("u32")
    k.MUL.u32(group, C.sr_bid_x, constant(k, 4 * COUNT))
    for base in (s_keys, s_out, s_payload):
        k.ADD.u32(base, base, group)
    k.SHL.u32(local, thread, C.c_two)
    key, other = k.vreg("i32"), k.vreg("i32")
    tag, other_tag = k.vreg("u32"), k.vreg("u32")
    half, payload = 4 * THREADS, 4 * COUNT  # LDS: keys at 0, then their payload
    for part in (0, half):
        k.LD.b32.glob(key, s_keys, local, part)
        k.ST.b32.lds(local, C.sr_zero, part, key)
        k.ADD.u32(tag, thread, constant(k, part // 4))
        k.ST.b32.lds(local, C.sr_zero, payload + part, tag)

    # Element `low` is compared with `low ^ mask`. `low` skips over every other run of `distance`.
    size, distance, mask, minus = constant(k, 1), k.sreg("u32"), k.sreg("u32"), k.sreg("u32")
    low, high, swap = k.vreg("u32"), k.vreg("u32"), k.preg()
    at_low, at_high = k.vreg("u32"), k.vreg("u32")
    first, second = k.vreg("i32"), k.vreg("i32")
    first_tag, second_tag = k.vreg("u32"), k.vreg("u32")
    limit = constant(k, COUNT)
    left = k.sreg("u32")
    k.label("merge")
    k.ADD.u32(distance, size, C.sr_zero)
    k.SHL.u32(size, size, C.c_one)
    k.SUB.u32(mask, size, C.c_one)
    k.label("step")
    k.BAR()
    k.SUB.u32(minus, C.sr_zero, distance)
    k.AND.u32(low, thread, minus)
    k.ADD.u32(low, low, thread)
    k.XOR.u32(high, low, mask)
    k.SHL.u32(at_low, low, C.c_two)
    k.SHL.u32(at_high, high, C.c_two)
    k.LD.b32.lds(key, at_low, C.sr_zero, 0)
    k.LD.b32.lds(other, at_high, C.sr_zero, 0)
    k.LD.b32.lds(tag, at_low, C.sr_zero, payload)
    k.LD.b32.lds(other_tag, at_high, C.sr_zero, payload)
    k.CMP.i32.lt(swap, other, key)
    k.SEL.i32(first, other, key, swap)
    k.SEL.i32(second, key, other, swap)
    k.SEL.u32(first_tag, other_tag, tag, swap)
    k.SEL.u32(second_tag, tag, other_tag, swap)
    k.ST.b32.lds(at_low, C.sr_zero, 0, first)
    k.ST.b32.lds(at_high, C.sr_zero, 0, second)
    k.ST.b32.lds(at_low, C.sr_zero, payload, first_tag)
    k.ST.b32.lds(at_high, C.sr_zero, payload, second_tag)
    k.SHR.u32(distance, distance, C.c_one)
    k.ADD.u32(mask, distance, C.sr_zero)
    k.BRA.nz(distance, "step")
    k.SUB.u32(left, limit, size)
    k.BRA.nz(left, "merge")

    k.BAR()
    for part in (0, half):
        k.LD.b32.lds(key, local, C.sr_zero, part)
        k.LD.b32.lds(tag, local, C.sr_zero, payload + part)
        k.ST.b32.glob(s_out, local, part, key)
        k.ST.b32.glob(s_payload, local, part, tag)
    k.EXIT()
    return k


def run(host: Host) -> Arrays:
    source = host.upload(keys())
    result, payload = host.alloc(GROUPS * COUNT), host.alloc(GROUPS * COUNT)
    args = [source, result, payload]
    host.launch(sort_kernel(), args, (THREADS, 1), (GROUPS, 1), lds=2 * 4 * COUNT)
    return {
        "keys": host.download(result, GROUPS * COUNT, np.int32).reshape(GROUPS, COUNT),
        "payload": host.download(payload, GROUPS * COUNT).reshape(GROUPS, COUNT),
    }


def reference() -> Arrays:
    return {"keys": np.sort(keys(), axis=1), "payload": np.argsort(keys(), axis=1)}
