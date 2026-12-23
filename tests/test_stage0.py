"""Stage 0 kernels: vector add, strided fill and 2D gradient, checked against NumPy.

Each runs on several multi-warp workgroups under both schedulers (SIM-004).
"""

import numpy as np
import pytest

from sim.asm import C, Kernel
from sim.core import KernelDescriptor, read_hex, run
from sim.memory import Memory

SEEDS = [None, 1, 2, 3]


def launch(k, memory, block, grid, seed):
    """Type-check, assemble through .hex text, and run."""
    program = k.program()
    words = read_hex(program.hex(stage=0))
    return run(words, KernelDescriptor(block, program.vgpr_count, grid), memory, seed=seed)


def global_xy(k):
    """Emit code for the thread's position in the whole grid."""
    x, y = k.vreg("u32"), k.vreg("u32")
    k.MUL.u32(x, C.sr_bid_x, C.sr_bdim_x)
    k.ADD.u32(x, x, C.sr_tid_x)
    k.MUL.u32(y, C.sr_bid_y, C.sr_bdim_y)
    k.ADD.u32(y, y, C.sr_tid_y)
    return x, y


@pytest.mark.parametrize("seed", SEEDS)
def test_vector_add(seed):
    block, grid = (24, 1), (5, 1)
    n = block[0] * grid[0]
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 1 << 32, (2, n), dtype=np.uint32)
    memory = Memory()
    pa, pb, pc = (memory.alloc(4 * n) for _ in range(3))
    memory.write(pa, a.tobytes())
    memory.write(pb, b.tobytes())

    k = Kernel()
    sa, sb, sc = (k.sreg("u32") for _ in range(3))
    k.MOVI(sa, pa)
    k.MOVI(sb, pb)
    k.MOVI(sc, pc)
    index, _ = global_xy(k)
    offset, va, vb = k.vreg("u32"), k.vreg("u32"), k.vreg("u32")
    k.SHL.u32(offset, index, C.c_two)
    k.LD.b32.glob(va, sa, offset, 0)
    k.LD.b32.glob(vb, sb, offset, 0)
    k.ADD.u32(va, va, vb)
    k.ST.b32.glob(sc, offset, 0, va)
    k.EXIT()

    counters = launch(k, memory, block, grid, seed)
    result = np.frombuffer(memory.read(pc, 4 * n), np.uint32)
    np.testing.assert_array_equal(result, a + b)
    assert counters.lane_utilization == 1.0
    # Each access is 8 consecutive words of an aligned buffer.
    assert counters.lines_per_access == max(1, 32 / counters.target.coalesce_line_bytes)


@pytest.mark.parametrize("seed", SEEDS)
def test_strided_fill(seed):
    """Each thread fills every Nth word in a counted loop."""
    block, grid, rounds = (16, 1), (2, 1), 5
    n = block[0] * grid[0]
    memory = Memory()
    buffer = memory.alloc(4 * n * rounds)

    k = Kernel()
    base, stride, left = k.sreg("u32"), k.sreg("u32"), k.sreg("u32")
    k.MOVI(base, buffer)
    k.MOVI(stride, 4 * n)
    k.MOVI(left, rounds)
    index, _ = global_xy(k)
    offset, value = k.vreg("u32"), k.vreg("u32")
    k.SHL.u32(offset, index, C.c_two)
    k.MUL.u32(value, index, index)
    k.label("loop")
    k.ST.b32.glob(base, offset, 0, value)
    k.ADD.u32(offset, offset, stride)
    k.ADD.u32(value, value, C.c_one)
    k.SUB.u32(left, left, C.c_one)
    k.BRA.nz(left, "loop")
    k.EXIT()

    launch(k, memory, block, grid, seed)
    result = np.frombuffer(memory.read(buffer, 4 * n * rounds), np.uint32).reshape(rounds, n)
    index = np.arange(n, dtype=np.uint32)
    np.testing.assert_array_equal(result, index**2 + np.arange(rounds, dtype=np.uint32)[:, None])


@pytest.mark.parametrize("seed", SEEDS)
def test_2d_gradient(seed):
    """RGBA8 color by byte stores and a 16-bit depth buffer (DEC-031)."""
    block, grid = (8, 4), (3, 2)
    width, height = block[0] * grid[0], block[1] * grid[1]
    memory = Memory()
    color, depth = memory.alloc(4 * width * height), memory.alloc(2 * width * height)

    k = Kernel()
    s_color, s_depth, s_width = (k.sreg("u32") for _ in range(3))
    k.MOVI(s_color, color)
    k.MOVI(s_depth, depth)
    k.MOVI(s_width, width)
    x, y = global_xy(k)
    pixel, offset, value = k.vreg("u32"), k.vreg("u32"), k.vreg("u32")
    k.MUL.u32(pixel, y, s_width)
    k.ADD.u32(pixel, pixel, x)
    k.SHL.u32(offset, pixel, C.c_two)
    k.SHL.u32(value, x, C.c_three)
    k.ST.u8.glob(s_color, offset, 0, value)
    k.SHL.u32(value, y, C.c_four)
    k.ST.u8.glob(s_color, offset, 1, value)
    k.XOR.u32(value, x, y)
    k.ST.u8.glob(s_color, offset, 2, value)
    k.ST.u8.glob(s_color, offset, 3, C.c_neg_one)
    k.SHL.u32(offset, pixel, C.c_one)
    k.SHL.u32(value, pixel, C.c_four)
    k.ST.u16.glob(s_depth, offset, 0, value)
    k.EXIT()

    launch(k, memory, block, grid, seed)
    ys, xs = np.mgrid[:height, :width]
    expected = np.stack([xs * 8, ys * 16, xs ^ ys, np.full_like(xs, 255)], axis=-1)
    pixels = np.frombuffer(memory.read(color, 4 * width * height), np.uint8)
    np.testing.assert_array_equal(pixels.reshape(height, width, 4), expected & 0xFF)
    z = np.frombuffer(memory.read(depth, 2 * width * height), np.uint16)
    np.testing.assert_array_equal(z.reshape(height, width), (ys * width + xs) * 16)
