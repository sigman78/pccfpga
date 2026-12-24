"""Write a pixel shader as one function, in the way of Shadertoy: position and time in, color out.

    def rings(t: Toy) -> Reg:
        x, square = t.x(), t.vreg("f16")
        t.FMA.f16(square, x, x, C.sr_zero)
        t.FMA.f16(square, t.y, t.y, square)
        return t.rainbow(square)

A `Toy` is a `Kernel` that knows its pixel. The program has two parts:

- The setup runs once per warp. It has everything that is the same for a whole row of the image:
  constants, uniforms, and what depends on y and time only. Most of it is scalar.
- The body runs once for 8 pixels. Each warp draws one row from left to right in a loop.

Constants, uniforms, `y` and `phase` go into the setup by themselves. Other instructions go there
inside `with t.setup():`. Registers of the setup keep their values, so the body must not write them.
"""

import struct
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum

from sim.asm import P0, C, Kernel, Line, Pred, Program, Reg, bitcast

BLOCK = 8  # a workgroup draws 8 rows, one with each warp
STAGE = 3
FIXED = 8  # words of CONST before the parameters of the shader


class Uniform(IntEnum):
    """Words of CONST. The unit writes the first four for every image."""

    FRAMEBUFFER = 0
    FRAME = 1
    TIME = 2
    BUTTONS = 3


def f16(value: float) -> int:
    return int.from_bytes(struct.pack("<e", value), "little")


def pair(low: float, high: float | None = None) -> int:
    """Two f16 numbers in one word. One number fills both halves."""
    return f16(low) | f16(low if high is None else high) << 16


class Toy(Kernel):
    def __init__(self, width: int, height: int, setup_registers: tuple[int, int] = (0, 0)):
        """`setup_registers` is how many vector and scalar registers the setup needs at most. The
        body gets the others, so none of its registers can be one of the setup."""
        super().__init__()
        self.width, self.height = width, height
        vectors, scalars = setup_registers
        self._setup_lines: list[Line] = []
        self._in_setup = False
        self._setup_v, self._setup_s = self._free_v, self._free_s
        self._free_v, self._free_s = self._free_v[vectors:], self._free_s[scalars:]
        self._most = [0, 0]  # registers that the setup needs, as above
        self._shared: dict[tuple, Reg] = {}

    # The two parts ------------------------------------------------------------------------------

    @contextmanager
    def setup(self) -> Iterator[None]:
        """What is emitted inside goes into the setup, and registers taken inside belong to it."""
        if self._in_setup:
            yield
            return
        self._in_setup = True
        self._swap_registers()
        try:
            yield
        finally:
            self._swap_registers()
            self._in_setup = False

    def _swap_registers(self) -> None:
        self._free_v, self._setup_v = self._setup_v, self._free_v
        self._free_s, self._setup_s = self._setup_s, self._free_s

    def emit(
        self,
        name: str,
        mods: list[str],
        operands: list[Reg | Pred | int | str],
        guard: Pred = P0,
        annotation: str | None = None,
    ) -> None:
        super().emit(name, mods, operands, guard, annotation)
        if self._in_setup:
            self._setup_lines.append(self._lines.pop())

    def label(self, name: str) -> None:
        if self._in_setup:
            raise ValueError("the setup cannot have branches")
        super().label(name)

    def _take(self, pool: list[int], what: str) -> int:
        index = super()._take(pool, what)
        if self._in_setup and what != "predicate":
            kind = what == "scalar"
            first = (self.isa.sgpr if kind else self.isa.vgpr).start
            self._most[kind] = max(self._most[kind], index - first + 1)
        return index

    def program(self) -> Program:
        shift = len(self._setup_lines)
        labels = {name: at + shift for name, at in self._labels.items()}
        return Program(self.isa, self._setup_lines + self._lines, labels)

    # Values of the setup, each computed once ----------------------------------------------------

    def _once(
        self, key: tuple, type_: str, compute: Callable[[Reg], None], vector: bool = False
    ) -> Reg:
        if key not in self._shared:
            with self.setup():
                reg = self.vreg(type_) if vector else self.sreg(type_)
                compute(reg)
            self._shared[key] = reg
        return self._shared[key]

    def bits(self, value: int, type_: str = "u32") -> Reg:
        """A 32-bit constant."""
        value &= 0xFFFFFFFF
        return self._once(("bits", value, type_), type_, lambda reg: self.MOVI(reg, value))

    def number(self, low: float, high: float | None = None) -> Reg:
        """One f16 constant in both halves of a register, or two."""
        return self.bits(pair(low, high), "f16x2")

    def _const(self, index: int, type_: str) -> Reg:
        load = self.LD.b32.const
        return self._once(
            ("word", index, type_), type_, lambda reg: load(reg, C.sr_zero, C.sr_zero, 4 * index)
        )

    def uniform(self, which: Uniform, type_: str = "u32") -> Reg:
        return self._const(which, type_)

    def parameter(self, index: int, type_: str = "u32") -> Reg:
        """Word `index` of the values that the host gives to this shader."""
        return self._const(FIXED + index, type_)

    def phase(self, speed: float) -> Reg:
        """The time in turns, from 0 to 1 again and again: `speed` turns per second, as f16."""

        def compute(reg: Reg) -> None:
            scaled = self.sreg("u32")
            self.MUL.u32(scaled, self.uniform(Uniform.TIME), self.bits(round(speed * 256)))
            self.SHR.u32(scaled, scaled, C.c_eight)
            self.AND.u32(scaled, scaled, self.bits(0xFFFF))
            self.CVT.f16.q16_16(reg, bitcast(scaled, "q16_16"))
            self.free(scaled)

        return self._once(("phase", speed), "f16", compute)

    def wave(self, speed: float, size: float, middle: float = 0.0, turn: float = 0.0) -> Reg:
        """`middle + size * sin(...)`: a value that swings with the time, f16."""

        def compute(reg: Reg) -> None:
            self.ADD.f16(reg, self.phase(speed), self.number(turn))
            self.SFU.f16.sin(reg, reg)
            self.FMA.f16(reg, reg, self.number(size), self.number(middle))

        return self._once(("wave", speed, size, middle, turn), "f16", compute)

    @property
    def row(self) -> Reg:
        """y of the pixel, an integer from the top."""

        def compute(reg: Reg) -> None:
            self.SHL.u32(reg, C.sr_bid_y, C.c_three)
            self.ADD.u32(reg, reg, C.sr_warp_id)

        return self._once(("row",), "u32", compute)

    @property
    def y(self) -> Reg:
        """The height of the pixel, f16: 0 in the middle, 0.5 at the top edge, -0.5 at the bottom.

        It is scalar, because it is the same for the whole row.
        """

        def compute(reg: Reg) -> None:
            self.CVT.f16.i32(reg, bitcast(self.row, "i32"))
            middle = self.number((self.height - 1) / 2 / self.height)
            self.FMA.f16(reg, reg, self.number(-1 / self.height), middle)

        return self._once(("y",), "f16", compute)

    # The body -----------------------------------------------------------------------------------

    @property
    def _position(self) -> Reg:
        """First column of the 8 pixels, minus the width: the loop ends at 0."""
        return self._once(("position",), "i32", lambda reg: self.MOVI(reg, -self.width))

    def column(self) -> Reg:
        """x of the pixel, an integer."""

        def compute(reg: Reg) -> None:
            self.ADD.i32(reg, self.bits(self.width, "i32"), C.sr_lane_id)

        lanes = self._once(("lanes",), "i32", compute, vector=True)
        x = self.vreg("i32")
        self.ADD.i32(x, self._position, lanes)
        return x

    def x(self, scale: float = 1) -> Reg:
        """x of the pixel, f16, in the unit of `y`: 0 in the middle, larger to the right.

        `scale` multiplies it, at no cost.
        """
        column, x = self.column(), self.vreg("f16")
        self.CVT.f16.i32(x, column)
        middle = self.number(-scale * (self.width - 1) / 2 / self.height)
        self.FMA.f16(x, x, self.number(scale / self.height), middle)
        self.free(column)
        return x

    def length(self, square: Reg) -> Reg:
        """The square root of an f16. At 0 the product is NaN, and MAX makes it 0 (ISA-072).

        A `square` below 2**-14 counts as 0 (ISA-071). The pixels in the middle have less than that,
        so take the squares of larger coordinates: `x(scale=8)`.
        """
        root = self.vreg("f16")
        self.SFU.f16.rsq(root, square)
        self.FMA.f16(root, square, root, C.sr_zero)
        self.MAX.f16(root, root, C.sr_zero)
        return root

    def rainbow(self, turns: Reg, phases: tuple[float, float, float] = (0, 1 / 3, 2 / 3)) -> Reg:
        """A color whose channels are cosines of `turns`, each with its own phase."""
        half, channels = self.number(127.5), []
        for phase in phases:
            level, channel = self.vreg("f16"), self.vreg("i32")
            self.ADD.f16(level, turns, self.number(phase))
            self.SFU.f16.cos(level, level)
            self.FMA.f16(level, level, half, half)
            self.CVT.i32.f16.rnd(channel, level)
            self.free(level)
            channels.append(channel)
        return self.rgb(*channels)

    def levels(self, *values: Reg) -> Reg:
        """A color from three f16 between 0 and 255. Values outside are cut off."""
        channels = [self.vreg("i32") for _ in values]
        for channel, value in zip(channels, values, strict=True):
            self.CVT.i32.f16.rnd(channel, value)
        return self.rgb(*channels)

    def rgb(self, red: Reg, green: Reg, blue: Reg) -> Reg:
        """Pack three i32 from 0 to 255 into a color. Values outside are cut off."""
        color = self.vreg("u32")
        self.PACK.i32.rgb8.sat(color, red, green, blue, 255)
        self.free(red, green, blue)
        return color

    def draw(self, pixel: Callable[["Toy"], Reg]) -> None:
        """Emit the whole program: a loop over the row, around the body that `pixel` makes."""

        def first_address(reg: Reg) -> None:
            self.MUL.u32(reg, self.row, self.bits(4 * self.width))
            self.ADD.u32(reg, reg, self.uniform(Uniform.FRAMEBUFFER))

        def lane_offset(reg: Reg) -> None:
            self.SHL.u32(reg, C.sr_lane_id, C.c_two)

        address = self._once(("address",), "u32", first_address)
        offset = self._once(("offset",), "u32", lane_offset, vector=True)
        step = self.bits(4 * BLOCK)
        self.label("body")
        color = pixel(self)
        self.ST.b32.glob(address, offset, 0, color)
        self.ADD.u32(address, address, step)
        self.ADD.i32(self._position, self._position, C.c_eight)
        self.BRA.nz(self._position, "body")
        self.EXIT()


@dataclass(frozen=True)
class Shader:
    """A shader and the values that it starts with."""

    about: str
    pixel: Callable[[Toy], Reg]
    parameters: tuple[int, ...] = field(default=())

    def program(self, width: int, height: int) -> Program:
        trial = Toy(width, height)  # only to count the registers of the setup
        trial.draw(self.pixel)
        toy = Toy(width, height, (trial._most[0], trial._most[1]))
        toy.draw(self.pixel)
        return toy.program()
