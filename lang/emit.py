"""From values to a program: the loop over a row, registers and instructions (DEC-082).

Values that do not change along the row are computed once, in front of the loop.
"""

from heapq import heapify, heappop, heappush

from lang.ir import INTEGERS, Graph, Value
from lang.source import CompileError
from sim.asm import C, Kernel, Program, Reg, bitcast
from sim.isa import load

VGPRS = 64  # so that 8 warps fit into the 512 registers of a lane (ARCH-023)
SGPRS = 64
LOOP = "pixels"
NO_REGISTER = ("SPECIAL", "BITS")


class Registers:
    """Free registers. A vGPR only ever holds one type, or the static checker would refuse a
    correct program (DEC-085)."""

    def __init__(self):
        isa = load()
        self.scalar = list(isa.sgpr)[:SGPRS]
        self.fresh = list(isa.vgpr)[:VGPRS]
        self.vector: dict[str, list[int]] = {}
        heapify(self.scalar)

    def take(self, value: Value) -> Reg:
        pool = self.vector.setdefault(value.type, []) if value.varying else self.scalar
        if value.varying and not pool and self.fresh:
            pool.append(self.fresh.pop(0))
        if not pool:
            kind, most = ("varying", VGPRS) if value.varying else ("uniform", SGPRS)
            message = (
                f"too many {kind} values are needed at the same time: there are {most} registers"
            )
            raise CompileError(message, value.at) if value.at else ValueError(message)
        return Reg(heappop(pool), value.type)

    def free(self, value: Value, reg: Reg) -> None:
        heappush(self.vector[value.type] if value.varying else self.scalar, reg.id)


def named_constant(value: Value) -> Reg | None:
    """The special register or inline constant with these bits, if there is one (ISA-012)."""
    if value.imm == 0:
        return C.sr_zero
    for register in load().named_by_id.values():
        if register.bits is None:
            continue
        if value.type == "f16":
            if register.static == "f16x2" and register.bits & 0xFFFF == value.imm:
                return Reg(register.id)
        elif register.bits == value.imm and register.static != "f16x2":
            fits = register.static == value.type or (
                register.static == "int" and value.type in INTEGERS
            )
            return Reg(register.id) if fits else bitcast(Reg(register.id), value.type)
    return None


class Emitter:
    def __init__(self):
        self.kernel, self.registers = Kernel(), Registers()
        self.places: dict[int, Reg] = {}  # by the id of a value

    def operand(self, value: Value) -> Reg:
        """The register of a value. BITS reads the register of its argument as another type."""
        root = value.root
        if root.op == "SPECIAL":
            reg = getattr(C, root.mods[0])
            fits = value.type in INTEGERS
        else:
            reg = self.places[id(root)]
            fits = value.type == root.type
        return reg if fits else bitcast(reg, value.type)

    def emit(self, value: Value) -> None:
        """One instruction. Its operands must have registers already."""
        if value.op == "CONST":
            if reg := named_constant(value):
                self.places[id(value)] = reg
                return
            self.places[id(value)] = reg = self.registers.take(value)
            self.kernel.MOVI(reg, value.imm)
            return
        sources = [self.operand(a) for a in value.args]
        self.release(value)
        self.places[id(value)] = reg = self.registers.take(value)
        if value.op == "WORD":
            self.kernel.LD.b32.const(reg, C.sr_zero, C.sr_zero, 4 * value.imm)
            return
        immediate = [] if value.imm is None else [value.imm]
        self.kernel.emit(value.op, list(value.mods), [reg, *sources, *immediate])

    def release(self, value: Value) -> None:
        """Free the registers that `value` reads for the last time. Its result may take one."""
        isa = self.kernel.isa
        for root in {id(a.root): a.root for a in value.args}.values():
            reg = self.places.get(id(root))  # a special register has no place
            if self.last[id(root)] is value and reg and (reg.id in isa.vgpr or reg.id in isa.sgpr):
                self.registers.free(root, reg)

    def run(
        self, order: list[Value], position: Value, address: Value, offset: Value, step: Value,
        color: Value, width: int,
    ) -> Program:  # fmt: skip
        """`order` holds everything needed. `address` is that of the first 8 pixels of a row."""
        k = self.kernel
        row = [v for v in order if not v.pixel and v.op not in NO_REGISTER]
        pixel = [v for v in order if v.pixel and v.op not in (*NO_REGISTER, "POSITION")]
        self.last: dict[int, Value | None] = {}
        for value in row + pixel:
            for a in value.args:
                self.last[id(a.root)] = value
        # The loop reads these again in the next round, so nothing in it may take their registers.
        for value in pixel:
            for a in value.args:
                if not a.root.pixel:
                    self.last[id(a.root)] = None
        for value in (position, address, offset, step, color):
            self.last[id(value.root)] = None
        for value in row:
            self.emit(value)
        self.places[id(position)] = counter = self.registers.take(position)
        k.MOVI(counter, -width)
        k.label(LOOP)
        for value in pixel:
            self.emit(value)
        base = self.operand(address)
        k.ST.b32.glob(base, self.operand(offset), 0, self.operand(color))
        k.ADD.u32(base, base, self.operand(step))
        k.ADD.i32(counter, counter, C.c_eight)
        k.BRA.nz(counter, LOOP)
        k.EXIT()
        return k.program()


def emit(graph: Graph, color: Value, position: Value, framebuffer: Value, width: int) -> Program:
    """The whole program: each warp draws one row, 8 pixels in each round of the loop."""
    graph.at = None
    row = row_number(graph)
    start = graph.binary("MUL", row, graph.constant("u32", 4 * width))
    # The loop changes this register. No shader can read it, because none can name the framebuffer.
    address = graph.binary("ADD", start, framebuffer)
    offset = graph.binary("SHL", graph.special("sr_lane_id"), graph.constant("u32", 2))
    step = graph.constant("u32", 32)
    order = graph.needed(color, address, offset, step, position)
    return Emitter().run(order, position, address, offset, step, color, width)


def row_number(graph: Graph) -> Value:
    """The row of the image, u32. A workgroup draws 8 rows, one with each warp."""
    first = graph.binary("SHL", graph.special("sr_bid_y"), graph.constant("u32", 3))
    return graph.binary("ADD", first, graph.special("sr_warp_id"))
