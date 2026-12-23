"""The same image as matmul, with a shorter inner loop: 6 instructions per term instead of 7.

One scalar index both walks along the row of A and ends the loop, so no loop counter is needed. The
walk down B is scalar too, which leaves only the two loads and the FMA as vector instructions.
"""

from examples import matmul
from examples.host import Host, argument
from examples.matmul import SIZE, STAGE, reference
from sim.asm import C, Kernel, bitcast

__all__ = ["ABOUT", "SIZE", "STAGE", "draw", "reference"]

ABOUT = "Draws the same blurred image as matmul, with a shorter inner loop."


def multiply_kernel(left_type: str, right_type: str) -> Kernel:
    """See matmul.multiply_kernel."""
    k = Kernel()
    a, b, c, n = (argument(k, index, "i32") for index in range(4))
    row_bytes, end = k.sreg("i32"), k.sreg("i32")
    k.MUL.i32(row_bytes, n, C.c_four)
    k.ADD.i32(end, a, row_bytes)

    # The workgroup's corner is uniform, so it costs scalar instructions only.
    left, top, column, row = k.sreg("i32"), k.sreg("i32"), k.vreg("i32"), k.vreg("i32")
    k.MUL.i32(left, C.sr_bid_x, C.sr_bdim_x)
    k.MUL.i32(top, C.sr_bid_y, C.sr_bdim_y)
    k.ADD.i32(column, left, C.sr_tid_x)
    k.ADD.i32(row, top, C.sr_tid_y)

    # Addresses: just past this row of A, the top of this column of B, and the result.
    at_a, at_b, at_c = (k.vreg("i32") for _ in range(3))
    k.FMA.i32(at_a, row, row_bytes, end, 0)
    k.FMA.i32(at_b, column, C.c_four, b, 0)
    k.FMA.i32(at_c, column, C.c_four, c, 0)
    k.FMA.i32(at_c, row, row_bytes, at_c, 0)

    along, down = k.sreg("i32"), k.sreg("i32")
    k.SUB.i32(along, C.sr_zero, row_bytes)  # counts up to 0
    k.MOVI(down, 0)
    x, y, total = k.vreg(left_type), k.vreg(right_type), k.vreg("q16_16")
    k.MOVI(total, 0)
    k.label("term")
    k.LD.b32.glob(x, bitcast(at_a, "u32"), along, 0)
    k.LD.b32.glob(y, bitcast(at_b, "u32"), down, 0)
    k.FMA.q16_16.rnd.sat(total, x, y, total, 24)
    k.ADD.i32(along, along, C.c_four)
    k.ADD.i32(down, down, row_bytes)
    k.BRA.nz(along, "term")
    k.ST.b32.glob(bitcast(at_c, "u32"), C.sr_zero, 0, total)
    k.EXIT()
    return k


def draw(host: Host) -> None:
    matmul.draw(host, multiply_kernel)
