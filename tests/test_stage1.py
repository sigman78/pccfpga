"""Stage 1 kernels: divergent if/else, parallel reduction in LDS and a tile binner.

Each is type-checked, assembled through .hex text and run on several multi-warp workgroups under
both schedulers (SIM-004). Arguments come from CONST (ARCH-041).
"""

import numpy as np
import pytest

from sim.asm import P0, C, Kernel
from sim.core import KernelDescriptor, read_hex, run
from sim.memory import Memory
from sim.sanitizers import RaceError

SEEDS = [None, *range(1, 6)]


def launch(k, memory, args, block, grid, seed, lds=0, stage=1):
    """Write `args` as words of CONST, then assemble and run."""
    data = np.array(args, np.uint32).tobytes()
    const_base = memory.alloc(len(data))
    memory.write(const_base, data)
    program = k.program()
    kernel = KernelDescriptor(
        block,
        program.vgpr_count,
        grid,
        lds_bytes=lds,
        const_base=const_base,
        const_size=len(data),
    )
    return run(read_hex(program.hex(stage)), kernel, memory, seed=seed, stage=stage)


def argument(k, index):
    """Load one word of CONST into a new scalar register."""
    reg = k.sreg("u32")
    k.LD.b32.const(reg, C.sr_zero, C.sr_zero, 4 * index)
    return reg


def global_x(k):
    x = k.vreg("u32")
    k.MUL.u32(x, C.sr_bid_x, C.sr_bdim_x)
    k.ADD.u32(x, x, C.sr_tid_x)
    return x


def upload(memory, array):
    address = memory.alloc(array.nbytes)
    memory.write(address, array.tobytes())
    return address


def download(memory, address, count):
    return np.frombuffer(memory.read(address, 4 * count), np.uint32)


@pytest.mark.parametrize("seed", SEEDS)
def test_divergent_if_else(seed):
    """Nested: x < 0 ? (x odd ? -x : 3x) : x + 1."""
    block, grid = (24, 1), (4, 1)
    n = block[0] * grid[0]
    x = np.random.default_rng(0).integers(-1000, 1000, n, dtype=np.int32)
    memory = Memory()
    source, result = upload(memory, x), memory.alloc(4 * n)

    k = Kernel()
    s_in, s_out = argument(k, 0), argument(k, 1)
    offset, value, out, bit = global_x(k), k.vreg("i32"), k.vreg("i32"), k.vreg("u32")
    negative, odd = k.preg(), k.preg()
    k.SHL.u32(offset, offset, C.c_two)
    k.LD.b32.glob(value, s_in, offset, 0)
    k.CMP.i32.lt(negative, value, C.sr_zero)
    with k.warp_if(negative) as outer:
        k.LD.u8.glob(bit, s_in, offset, 0)
        k.AND.u32(bit, bit, C.c_one)
        k.CMP.u32.ne(odd, bit, C.sr_zero)
        with k.warp_if(odd) as inner:
            k.SUB.i32(out, C.sr_zero, value)
            inner.otherwise()
            k.MUL.i32(out, value, C.c_three)
        outer.otherwise()
        k.ADD.i32(out, value, C.c_one)
    k.ST.b32.glob(s_out, offset, 0, out)
    k.EXIT()

    counters = launch(k, memory, [source, result], block, grid, seed)
    expected = np.where(x < 0, np.where(x % 2 != 0, -x, 3 * x), x + 1)
    np.testing.assert_array_equal(download(memory, result, n).view(np.int32), expected)
    assert 0 < counters.lane_utilization < 1


def reduction(barrier_in_loop=True):
    """Sum a workgroup's values by halving: threads below the stride add the value above it."""
    k = Kernel()
    s_in, s_out, stride = argument(k, 0), argument(k, 1), argument(k, 2)
    index, offset = global_x(k), k.vreg("u32")
    a, b = k.vreg("u32"), k.vreg("u32")
    span, group = k.sreg("u32"), k.sreg("u32")
    low, first = k.preg(), k.preg()
    k.SHL.u32(index, index, C.c_two)
    k.SHL.u32(offset, C.sr_tid_x, C.c_two)
    k.LD.b32.glob(a, s_in, index, 0)
    k.ST.b32.lds(C.sr_zero, offset, 0, a)
    k.BAR()
    k.label("halve")
    k.SHL.u32(span, stride, C.c_two)
    k.CMP.u32.lt(low, C.sr_tid_x, stride)
    with k.warp_if(low):
        k.LD.b32.lds(a, C.sr_zero, offset, 0)
        k.LD.b32.lds(b, span, offset, 0)
        k.ADD.u32(a, a, b)
        k.ST.b32.lds(C.sr_zero, offset, 0, a)
    if barrier_in_loop:
        k.BAR()
    k.SHR.u32(stride, stride, C.c_one)
    k.BRA.nz(stride, "halve")
    k.CMP.u32.eq(first, C.sr_tid_x, C.sr_zero)
    k.SHL.u32(group, C.sr_bid_x, C.c_two)
    k.LD.b32.lds(a, C.sr_zero, C.sr_zero, 0, guard=first)
    k.ST.b32.glob(s_out, group, 0, a, guard=first)
    k.EXIT()
    return k


@pytest.mark.parametrize("seed", SEEDS)
def test_parallel_reduction(seed):
    block, grid = (32, 1), (5, 1)
    values = np.random.default_rng(1).integers(0, 1 << 32, 160, dtype=np.uint32)
    memory = Memory()
    source, result = upload(memory, values), memory.alloc(4 * grid[0])
    launch(reduction(), memory, [source, result, 16], block, grid, seed, lds=128)
    expected = values.reshape(5, 32).sum(axis=1, dtype=np.uint32)
    np.testing.assert_array_equal(download(memory, result, 5), expected)


@pytest.mark.parametrize("seed", SEEDS)
def test_reduction_without_its_barrier_is_caught(seed):
    """SIM-005: the bug is reported under every schedule, not only when the sum comes out wrong."""
    memory = Memory()
    source, result = upload(memory, np.ones(32, np.uint32)), memory.alloc(4)
    with pytest.raises(RaceError, match="no BAR"):
        k = reduction(barrier_in_loop=False)
        launch(k, memory, [source, result, 16], (32, 1), (1, 1), seed, lds=128)


@pytest.mark.parametrize("seed", SEEDS)
def test_tile_binner(seed):
    """Append each primitive to the list of every tile its bounding box covers.

    Lanes leave the loop at different times. ATOM_ADD hands out list slots, so the order in a bin
    depends on the schedule but its contents do not.
    """
    tiles, block, grid = 4, (48, 1), (2, 1)
    n = block[0] * grid[0]
    rng = np.random.default_rng(2)
    corner, size = rng.integers(0, tiles, (n, 2)), rng.integers(0, 3, (n, 2))
    boxes = np.hstack([corner, np.minimum(corner + size, tiles - 1)]).astype(np.uint8)
    boxes[::7] = [0, 1, 0, 0]  # empty: covers no tile
    memory = Memory()
    source = upload(memory, boxes)
    counts = upload(memory, np.zeros(tiles * tiles, np.uint32))
    bins = memory.alloc(4 * tiles * tiles * n)

    k = Kernel()
    s_boxes, s_counts, s_bins, s_tiles, s_capacity = (argument(k, i) for i in range(5))
    prim, offset = global_x(k), k.vreg("u32")
    x0, y0, x1, y1 = (k.vreg("u32") for _ in range(4))
    x, y, tile, slot = (k.vreg("u32") for _ in range(4))
    everyone, scratch = k.sreg("u32"), k.sreg("u32")
    inside, row_done = k.preg(), k.preg()
    k.SHL.u32(offset, prim, C.c_two)
    for byte, reg in enumerate((x0, y0, x1, y1)):
        k.LD.u8.glob(reg, s_boxes, offset, byte)
    k.ADD.u32(x, x0, C.sr_zero)
    k.ADD.u32(y, y0, C.sr_zero)
    k.SAVEXEC(everyone, P0)
    k.label("next_tile")
    k.CMP.u32.le(inside, y, y1)
    k.SAVEXEC(scratch, inside)
    k.BRA.none("done")
    k.MUL.u32(tile, y, s_tiles)
    k.ADD.u32(tile, tile, x)
    k.SHL.u32(offset, tile, C.c_two)
    k.ATOM_ADD.u32.glob(slot, s_counts, offset, 0, C.c_one)
    k.MUL.u32(offset, tile, s_capacity)
    k.ADD.u32(offset, offset, slot)
    k.SHL.u32(offset, offset, C.c_two)
    k.ST.b32.glob(s_bins, offset, 0, prim)
    k.ADD.u32(x, x, C.c_one)
    k.CMP.u32.gt(row_done, x, x1)
    k.ADD.u32(x, x0, C.sr_zero, guard=row_done)
    k.ADD.u32(y, y, C.c_one, guard=row_done)
    k.BRA("next_tile")
    k.label("done")
    k.SETEXEC(everyone)
    k.EXIT()

    launch(k, memory, [source, counts, bins, tiles, n], block, grid, seed)
    count = download(memory, counts, tiles * tiles)
    for ty in range(tiles):
        for tx in range(tiles):
            tile = ty * tiles + tx
            covered = {
                i
                for i, (bx0, by0, bx1, by1) in enumerate(boxes.tolist())
                if bx0 <= tx <= bx1 and by0 <= ty <= by1
            }
            assert count[tile] == len(covered)
            listed = download(memory, bins + 4 * tile * n, len(covered))
            assert set(listed.tolist()) == covered
