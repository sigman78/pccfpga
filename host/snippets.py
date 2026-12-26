"""Small parts that many kernels written by hand have in common."""

from host.launch import FRAMEBUFFER
from sim.asm import C, Kernel, Reg, bitcast


def argument(k: Kernel, index: int, type_: str = "u32") -> Reg:
    """Load word `index` of the launch arguments into a scalar register."""
    reg = k.sreg(type_)
    k.LD.b32.const(reg, C.sr_zero, C.sr_zero, 4 * index)
    return reg


def arguments(k: Kernel, count: int, type_: str = "u32") -> list[Reg]:
    """Load the first `count` launch arguments into scalar registers."""
    regs = [k.sreg(type_) for _ in range(count)]
    for index, reg in enumerate(regs):
        k.LD.b32.const(reg, C.sr_zero, C.sr_zero, 4 * index)
    return regs


def constant(k: Kernel, value: int, type_: str = "u32") -> Reg:
    """Put a 32-bit constant into a scalar register."""
    reg = k.sreg(type_)
    k.MOVI(reg, value)
    return reg


def thread_index(k: Kernel) -> Reg:
    """This thread's number within its workgroup, row by row (ARCH-012)."""
    index = k.vreg("u32")
    k.FMA.u32(index, C.sr_tid_y, C.sr_bdim_x, C.sr_tid_x, 0)
    return index


def pixel_position(k: Kernel) -> tuple[Reg, Reg]:
    """The x and y of this thread's pixel, as i32."""
    x, y = k.vreg("i32"), k.vreg("i32")
    k.FMA.i32(x, C.sr_bid_x, C.sr_bdim_x, C.sr_tid_x, 0)
    k.FMA.i32(y, C.sr_bid_y, C.sr_bdim_y, C.sr_tid_y, 0)
    return x, y


def word_offset(k: Kernel, x: Reg, y: Reg, width: Reg) -> Reg:
    """Byte offset of element (x, y) in an array of words with `width` columns."""
    index, offset = k.vreg("i32"), k.vreg("u32")
    k.FMA.i32(index, y, width, x, 0)
    k.SHL.u32(offset, bitcast(index, "u32"), C.c_two)
    return offset


def store_pixel(k: Kernel, x: Reg, y: Reg, width: Reg, color: Reg) -> None:
    offset = word_offset(k, x, y, width)
    k.ST.b32.glob(constant(k, FRAMEBUFFER, "u32"), offset, 0, color)
