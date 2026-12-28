"""From the tree to instructions with virtual registers. This is where EXEC masks appear.

A construct that lanes may leave at different times keeps a mask: the lanes that go on after it.
Lanes that leave several constructs at once are taken out of all their masks but the last. EXEC may
then be 0, so each construct ends with a branch to the place where the next lanes wait (ARCH-030).
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from lang.ir import (
    FLOATING,
    MEMORY,
    Array,
    Block,
    If,
    Item,
    Leave,
    Loop,
    Scope,
    Set,
    Value,
    blocks_of,
    machine,
    reads,
    walk,
)
from lang.source import CompileError, Position
from sim import f16
from sim.asm import C, Reg, bitcast
from sim.isa import load

FULL = 0xFF  # every warp starts with all lanes (ARCH-032)
SHORT = 4  # instructions of an `if` that are cheaper with guards than with EXEC


@dataclass(eq=False)
class Register:
    """A register before it has a number. `kind` is v, s or p for vGPR, sGPR and predicate."""

    kind: str
    type: str
    at: Position | None = None
    constant: bool = False  # only MOVI writes it, at the start of the program
    short: bool = False  # it lives for one instruction, because there were too few registers


@dataclass(frozen=True)
class Operand:
    """A read of a register as `type`. A predicate can be inverted."""

    # A number is in the instruction itself. None is the predicate that is always true.
    reg: Register | Reg | int | None
    type: str = "bool"
    inverted: bool = False


@dataclass(eq=False)
class Label:
    name: str


@dataclass(eq=False)
class Node:
    """One instruction. Its name is that of the ISA, except for COPY, LEAVE, SHORT and SKIP.

    COPY becomes the cheapest instruction for its registers, or nothing if both are the same.
    LEAVE is the exit of some lanes: those of `guard` do `edge` and go to `target`. It becomes the
    copies of `edge` with that guard and a SAVEXEC.
    SHORT is an `if` that does not touch EXEC: `edge` runs with `guard` and `other` with
    its opposite.
    SKIP is no instruction. It ends the first side of an `if`: these lanes do not run the other one.

    `target` is where the warp may branch to, and `lanes` where its lanes go on, if that differs.
    An empty list means that they just go on with the next instruction.
    """

    name: str
    mods: tuple[str, ...] = ()
    result: Register | None = None
    reads: list[Operand] = field(default_factory=list)
    imm: int | None = None
    target: Label | None = None
    guard: Operand | None = None
    edge: list["Node"] = field(default_factory=list)
    other: list["Node"] = field(default_factory=list)
    at: Position | None = None
    array: Array | None = None  # what a memory instruction reads or writes
    lanes: list[Label] | None = None
    keeps: bool = False  # lanes that its guard leaves out have a value already


Code = list[Node | Label]


@dataclass(eq=False)
class Frame:
    """A construct around the current place."""

    item: Item
    mask: Register | None
    next: Label  # where its waiting lanes are switched on
    changed: bool = False  # lanes were taken out of the mask


def named_constant(type_: str, bits: int) -> Reg | None:
    """The special register or inline constant to read these bits from as `type_` (ISA-012)."""
    if bits == 0:
        return C.sr_zero
    for register in load().named_by_id.values():
        if register.bits == bits:
            fits = type_ in (("u32", "i32") if register.static == "int" else (register.static,))
            return Reg(register.id) if fits else bitcast(Reg(register.id), type_)
    return None


def _need_masks(program: Block) -> set[int]:
    """Ids of the scopes that some lanes leave while others go on inside."""
    leaves: list[tuple[Scope, list[Item]]] = []

    def visit(block: Block, around: list[Item]) -> None:
        for item in block.items:
            if isinstance(item, Leave):
                leaves.append((item.scope, around[around.index(item.scope) + 1 :]))
            for inner in blocks_of(item):
                visit(inner, [*around, item])

    visit(program, [])
    found: set[int] = set()
    while True:
        more = {
            id(scope)
            for scope, between in leaves
            if any(isinstance(i, If) and i.cond.varying or id(i) in found for i in between)
        }
        if more <= found:
            return found
        found |= more


F16_RESULTS = frozenset("ADD SUB MIN MAX FMA SFU ITOF".split())


def _raw_f16(program: Block) -> set[int]:
    """Ids of the copied f16 that may hold bits which no arithmetic gives: subnormals and odd NaNs.

    They come from memory, parameters and `f16.bits`, and `x - 0` would change them (ISA-072).
    """
    sources: dict[int, list[Value]] = defaultdict(list)  # of values that only choose one
    for item in walk(program):
        if isinstance(item, Set):
            for phi, value in item.moves:
                sources[id(phi)].append(value)
        elif isinstance(item, Value) and item.op == "SEL":
            sources[id(item)] += item.args[:2]

    def is_raw(v: Value) -> bool:
        if v.op == "CONST":
            return f16.sub(v.imm, 0) != v.imm
        return v.op not in F16_RESULTS and v.mods != ("unorm8",) and id(v) not in sources

    copied = [v for found in sources.values() for v in found if v.type == "f16"]
    raw: set[int] = set()
    more = {id(v) for v in copied if is_raw(v)}
    while more - raw:
        raw |= more
        more = {i for i, found in sources.items() if any(id(v) in raw for v in found)}
    return raw


class Lowering:
    def __init__(self, program: Block):
        self.code: Code = []
        self.constants: list[Node] = []  # they go in front of everything
        self.registers: dict[int, Register] = {}  # by the id of a value
        self.pool: dict[tuple[str, int], Register] = {}
        self.frames: list[Frame] = []
        self.ends: dict[int, Label] = {}  # by the id of a scope
        self.masks = _need_masks(program)
        self.at: Position | None = None  # the source of what is added
        self.array: Array | None = None
        self.uses = Counter(id(v.root) for item in walk(program) for v in reads(item))
        self.raw = _raw_f16(program)
        self.guarded: set[int] = set()  # ids of comparisons that run as a part of `and` or `or`
        self.block(program)
        self.add("EXIT")

    # Small parts --------------------------------------------------------------------------------

    def add(self, name: str, mods=(), result=None, reads=(), imm=None, target=None) -> Node:
        node = Node(name, tuple(mods), result, list(reads), imm, target, at=self.at)
        node.array = self.array if name in MEMORY else None
        self.code.append(node)
        return node

    def register(self, value: Value) -> Register:
        if id(value) not in self.registers:
            kind = "s"
            if value.varying:
                kind = "p" if value.type == "bool" else "v"
            self.registers[id(value)] = Register(kind, machine(value.type), value.at)
        return self.registers[id(value)]

    def constant(self, type_: str, bits: int) -> Register:
        kind = "f16" if type_ == "f16" else "word"  # a word can be read as any other type
        if (kind, bits) not in self.pool:
            self.pool[kind, bits] = reg = Register("s", type_, constant=True)
            self.constants.append(Node("MOVI", (), reg, [], bits))
        return self.pool[kind, bits]

    def operand(self, value: Value) -> Operand:
        if value.op == "NOT":
            inner = self.operand(value.args[0])
            return Operand(inner.reg, "bool", not inner.inverted)
        if value.op == "CONST" and value.type == "bool":
            return Operand(None, "bool", not value.imm)
        root, type_ = value.root, machine(value.type)
        if root.op == "CONST":
            # `value` may read the bits of a constant of another type.
            reg = named_constant(type_, root.imm) or self.constant(machine(root.type), root.imm)
        elif root.op == "SPECIAL":
            reg = getattr(C, root.mods[0])
        else:
            reg = self.register(root)
        return Operand(reg, type_)

    def exec(self) -> Operand:
        return Operand(C.sr_exec, "u32")

    def mask_register(self) -> Register:
        return Register("s", "u32")

    # Blocks -------------------------------------------------------------------------------------

    def block(self, block: Block) -> None:
        self.find_guarded(block)
        for item in block.items:
            match item:
                case Value():
                    self.value(item)
                case Set():
                    self.code += self.moves(item)
                case If():
                    self.if_(item)
                case Scope():
                    self.scope(item)
                case Loop():
                    top = Label("loop")
                    self.code.append(top)
                    self.block(item.body)
                    self.add("BRA", target=top)
                case Leave():
                    self.leave(item.scope)

    def find_guarded(self, block: Block) -> None:
        """Find each comparison that only decides if another condition does not.

        It can wait for the `and` or `or`, if all between them are values. Nothing then writes what
        it reads.
        """
        near: set[int] = set()
        for item in block.items:
            if not isinstance(item, Value):
                near.clear()
                continue
            if item.op == "CMP" and self.uses[id(item)] == 1:
                near.add(id(item))
            if item.op == "PLOG" and item.mods[0] != "xor":
                for own, other in (item.args[::-1], item.args):
                    if id(own) in near and other.op != "NOT":
                        self.guarded.add(id(own))
                        break

    def chain(self, value: Value) -> bool:
        """`a and b` is `a`, but where it holds the comparison `b` replaces it. `or` is the same
        where `a` does not hold. The copy of `a` mostly needs no instruction."""
        own = next((a for a in value.args if id(a) in self.guarded), None)
        if own is None:
            return False
        first = next(a for a in value.args if a is not own)
        result = self.register(value)
        self.add("COPY", (), result, [self.operand(first)])
        node = self.add("CMP", own.mods, result, [self.operand(a) for a in own.args])
        node.guard = Operand(result, "bool", value.mods[0] == "or")
        node.keeps = True
        return True

    def value(self, value: Value) -> None:
        if id(value) in self.guarded or value.op == "PLOG" and self.chain(value):
            return
        op, mods, imm = value.op, value.mods, value.imm
        self.at, self.array = value.at, value.array
        if op in ("BITS", "NOT", *FLOATING):
            return
        if op == "BAR" and any(f.mask for f in self.frames):
            message = "some threads may not get to this barrier, and then the others wait for ever"
            raise CompileError(message, value.at)
        operands = [self.operand(a) for a in value.args]
        if op == "LAUNCH":
            self.add(op, (), None, operands, imm)
            return
        if op in ("ST", "BAR") or op == "ATOM_ADD" and id(value) not in self.uses:
            self.add(op, mods, None, operands, imm)
            return
        result = self.register(value)
        zero = Operand(C.sr_zero, "u32")
        if op == "TEST":
            self.add("CMP", ("u32", "ne"), result, [*operands, zero])
        elif op == "WORD":
            self.add("LD", ("b32", "const"), result, [zero, zero], 4 * imm)
        else:
            self.add(op, mods, result, operands, imm)

    def moves(self, item: Set) -> list[Node]:
        """Copies one after the other that do the same as all at once."""

        def copy(to: Register, source: Operand, value: Value) -> Node:
            number = value.type == "f16" and id(value) not in self.raw
            return Node("COPY", ("number",) if number else (), to, [source], at=self.at)

        phis = {id(self.register(phi)): phi for phi, _ in item.moves}
        pending = []
        for phi, value in item.moves:
            if value.op == "CONST" and value.type != "bool":
                source = Operand(None, machine(value.type))  # MOVI needs no register
            else:
                source = self.operand(value)
            if source.reg is not self.register(phi) or source.inverted:
                pending.append((self.register(phi), source, value))
        found = []
        while pending:
            read = {id(source.reg) for _, source, _ in pending}
            ready = next((m for m in pending if id(m[0]) not in read), None)
            if ready is None or id(ready[0]) in read:
                # Only cycles are left: keep one value in another register.
                reg, _, _ = pending[0]
                ready = next((m for m in pending if m[1].reg is m[0]), None)
                if ready is None:
                    spare = Register(reg.kind, reg.type, reg.at)
                    found.append(copy(spare, Operand(reg, reg.type), phis[id(reg)]))
                    pending = [
                        (d, Operand(spare, s.type, s.inverted) if s.reg is reg else s, v)
                        for d, s, v in pending
                    ]
                    continue
            pending.remove(ready)
            reg, source, value = ready
            if value.op == "CONST" and value.type != "bool":
                found.append(Node("MOVI", (), reg, [], value.imm, at=self.at))
            else:
                found.append(copy(reg, source, value))
        return found

    # Control flow -------------------------------------------------------------------------------

    def between(self, scope: Scope) -> list[Frame]:
        """The masks of the constructs inside `scope` around this place, from outside to inside."""
        at = next(n for n, f in enumerate(self.frames) if f.item is scope)
        return [f for f in self.frames[at + 1 :] if f.mask]

    def leave(self, scope: Scope) -> None:
        waiting = self.between(scope)
        if not waiting:  # every lane that is still on leaves
            self.add("BRA", target=self.ends[id(scope)])
            return
        for frame in waiting:
            frame.changed = True
            self.add("XOR", ("u32",), frame.mask, [Operand(frame.mask, "u32"), self.exec()])
        zero = [Operand(C.sr_zero, "u32")]
        node = self.add("SETEXEC", (), None, zero, target=waiting[-1].next)
        node.lanes = [self.ends[id(scope)]]

    def restore(self, frame: Frame) -> None:
        """Switch the waiting lanes on. If there are none, go where others wait."""
        target = None
        if frame.changed:
            outer = [f for f in self.frames if f.mask]
            target = outer[-1].next if outer else None
        self.add("SETEXEC", (), None, [Operand(frame.mask, "u32")], target=target).lanes = []

    def scope(self, item: Scope) -> None:
        end = self.ends[id(item)] = Label("end")
        frame = Frame(item, None, end)
        if id(item) in self.masks:
            if any(f.mask for f in self.frames):
                frame.mask = self.mask_register()
                self.add("COPY", (), frame.mask, [self.exec()])
            else:
                frame.mask = self.constant("u32", FULL)
        self.frames.append(frame)
        self.block(item.body)
        self.frames.pop()
        self.code.append(end)
        if frame.mask:
            self.restore(frame)

    def if_(self, item: If) -> None:
        condition = self.operand(item.cond)
        inverted = condition.inverted != item.inverted
        then, other = item.then, item.other
        if not then.items:
            then, other, inverted = other, then, not inverted
        if not item.cond.varying:
            self.uniform_if(condition, then, other, inverted)
            return
        for block, rest, holds in ((then, other, not inverted), (other, then, inverted)):
            if scope := self.only_leaves(block):
                edge = self.moves(block.items[0]) if len(block.items) > 1 else []
                node = self.add("LEAVE", (), self.mask_register(), target=self.ends[id(scope)])
                node.guard = Operand(condition.reg, "bool", not holds)
                node.edge = edge
                self.block(rest)
                return
        if _is_short(then) and _is_short(other) and _length(then) + _length(other) <= SHORT:
            self.short_if(Operand(condition.reg, "bool", inverted), then, other)
            return
        middle, end = Label("else"), Label("endif")
        frame = Frame(item, self.mask_register(), middle if other.items else end)
        taken = Operand(condition.reg, "bool", inverted)
        self.add("SAVEXEC", (), frame.mask, [taken], target=frame.next)
        self.frames.append(frame)
        self.block(then)
        if other.items:
            self.add("SKIP").lanes = [end]
            self.code.append(middle)
            frame.next = end
            # If no lane comes out of the first part, the mask has just the others.
            mods = () if _never_ends(then) else ("xor",)
            self.add("SETEXEC", mods, None, [Operand(frame.mask, "u32")], target=end).lanes = []
            self.block(other)
        self.frames.pop()
        self.code.append(end)
        self.restore(frame)

    def short_if(self, taken: Operand, then: Block, other: Block) -> None:
        sides = []
        for block in (then, other):
            for item in block.items:  # what is uniform may run for all lanes
                if isinstance(item, Value) and not item.varying:
                    self.value(item)
        for block in (then, other):
            code, self.code = self.code, []
            for item in block.items:  # one by one, as `chain` needs the guards for itself
                if isinstance(item, Set):
                    self.code += self.moves(item)
                elif item.varying:
                    self.value(item)
            sides.append(self.code)
            self.code = code
        node = self.add("SHORT")
        node.guard, node.edge, node.other = taken, *sides

    def uniform_if(self, condition: Operand, then: Block, other: Block, inverted: bool) -> None:
        middle, end = Label("else"), Label("endif")
        self.add("BRA", ("nz" if inverted else "z",), None, [condition], target=middle)
        self.block(then)
        if other.items:
            self.add("BRA", target=end)
        self.code.append(middle)
        self.block(other)
        self.code.append(end)

    def only_leaves(self, block: Block) -> Scope | None:
        """The scope that `block` leaves at once, if no lanes wait in between."""
        *before, last = block.items or [None]
        simple = isinstance(last, Leave) and (
            not before or len(before) == 1 and isinstance(before[0], Set)
        )
        return last.scope if simple and not self.between(last.scope) else None


def _is_short(block: Block) -> bool:
    """A load into an sGPR and a launch have no guard, so they may only run if lanes go this way."""
    return all(
        isinstance(i, Set)
        or isinstance(i, Value)
        and i.op not in ("BAR", "LAUNCH")
        and (i.varying or i.op not in ("LD", "ST"))
        for i in block.items
    )


def _length(block: Block) -> int:
    """About how many instructions a side of a short `if` has."""
    values = [i for i in block.items if isinstance(i, Value) and i.varying]
    here = {id(v) for v in values}
    copies = [v for i in block.items if isinstance(i, Set) for _, v in i.moves]
    count = sum(v.op not in ("BITS", "NOT") for v in values)
    return count + sum(id(v) not in here for v in copies) + 3 * sum(v.op == "SFU" for v in values)


def _never_ends(block: Block) -> bool:
    """Does every lane leave the block before its end?"""
    if not block.items:
        return False
    last = block.items[-1]
    if isinstance(last, If):
        return _never_ends(last.then) and _never_ends(last.other)
    return isinstance(last, Leave | Loop)
