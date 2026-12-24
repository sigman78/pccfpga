"""The program between source and instructions, and how to run it for one thread.

A program is a tree. A `Block` has items in order: a `Value`, a `Set`, an `If`, a `Scope`, a `Loop`
or a `Leave`. Every value is computed in one place. Where paths meet, a PHI has the value that the
last `Set` on the way gave it.

There are no other jumps than `Leave`, which goes to the end of a scope around it. `break` leaves
the scope around a loop, `continue` the one around its body, and `return` the one around a function.

An operation has the name of its instruction. These are the others:

- CONST    `imm` holds its bits. It belongs to no block, like SPECIAL and ARGUMENT
- SPECIAL  the special register `mods[0]`
- ARGUMENT an argument of a function that nothing calls, only to check it
- WORD     word `imm` of CONST, the same for the whole image
- PHI      see above
- BITS     the bits of its argument as another type, in the same register
- NOT      the opposite of a bool
- LD, ST and ATOM_ADD have the address `args[0] + args[1] + imm`, and then what they store
- TEST     a varying bool: is this uniform u32 different from 0?

`lang/pairs.py` adds these for two f16 in one register, which have the type f16x2:

- JOIN     its two arguments as the low and the high half
- HALF     the low (0) or high (1) half of its argument. It belongs to no block
- PLACED   its two arguments, which wrote their halves themselves (`slot`). It belongs to no block
"""

from collections.abc import Iterator
from dataclasses import dataclass, field

from lang.source import Position
from sim import f16
from sim.core import ALU, COMPARE, F16_ALU, LOGIC, WORD, convert, fma, pack, unpack
from sim.isa import load

INTEGERS = ("u32", "i32")
FRACTIONS = {"i32": 0, "q16_16": 16, "q8_24": 24}  # types of a fixed-point FMA
FLOATING = ("CONST", "SPECIAL", "ARGUMENT")  # they belong to no block
EFFECTS = ("ST", "ATOM_ADD", "BAR")  # these must run
VIEWS = ("HALF", "PLACED")  # another way to read registers. They belong to no block
MEMORY = ("LD", *EFFECTS)  # these stay where they are, in order


@dataclass(eq=False)
class Value:
    op: str
    type: str
    args: tuple["Value", ...] = ()
    mods: tuple[str, ...] = ()
    imm: int | None = None
    varying: bool = False  # the lanes may differ. Final after `passes.find_varying`
    at: Position | None = None
    # For ADD and SUB: which sides are products written in the same expression. They may become
    # one FMA with the sum (`passes.fuse`).
    products: tuple[bool, bool] = (False, False)
    # For a PHI: the `If` or `Scope` after which it is read, or None if it is read inside a loop
    # and changes with each round.
    join: "Item | None" = None
    rounds: bool = False  # for a PHI after a scope: lanes come from different rounds of a loop
    slot: "Value | None" = None  # the PLACED value whose register holds this one in one half

    @property
    def root(self) -> "Value":
        """The value whose register holds this one."""
        return self.args[0].root if self.op == "BITS" else self

    def parts(self) -> "tuple[Value, ...]":
        """What has to be computed before this can be read: itself, unless it is a view."""
        return tuple(p for a in self.args for p in a.parts()) if self.op in VIEWS else (self,)


@dataclass(eq=False)
class Set:
    """Gives PHIs their values, all at once."""

    moves: list[tuple[Value, Value]] = field(default_factory=list)


@dataclass(eq=False)
class Block:
    items: list["Item"] = field(default_factory=list)


@dataclass(eq=False)
class If:
    """`cond` is a bool, or later a u32 if it is uniform. `inverted` swaps the meaning."""

    cond: Value
    then: Block
    other: Block
    inverted: bool = False


@dataclass(eq=False)
class Scope:
    body: Block


@dataclass(eq=False)
class Loop:
    """Repeats for ever. Only a `Leave` ends it."""

    body: Block


@dataclass(eq=False)
class Leave:
    scope: Scope


Item = Value | Set | If | Scope | Loop | Leave


def blocks_of(item: Item) -> tuple[Block, ...]:
    if isinstance(item, If):
        return item.then, item.other
    return (item.body,) if isinstance(item, Scope | Loop) else ()


def reads(item: Item) -> tuple[Value, ...]:
    match item:
        case Value():
            return item.args
        case Set():
            return tuple(value for _, value in item.moves)
        case If():
            return (item.cond,)
    return ()


def walk(block: Block) -> Iterator[Item]:
    """Every item, those outside before those inside."""
    for item in block.items:
        yield item
        for inner in blocks_of(item):
            yield from walk(inner)


def compute(op: str, type_: str, mods: tuple[str, ...], imm: int | None, args: list[int]) -> int:
    """The result of one operation on words. An f16 is a word below 0x10000 and a bool 0 or 1."""
    if op in ("JOIN", "PLACED"):
        return args[0] | args[1] << 16
    if op == "HALF":
        return args[0] >> 16 * imm & 0xFFFF
    if type_ == "f16x2" and op != "SEL":
        low, high = ([a >> n & 0xFFFF for a in args] for n in (0, 16))
        return F16_ALU[op](*low) | F16_ALU[op](*high) << 16
    if op == "BITS":
        return args[0] & 0xFFFF if type_ == "f16" else args[0]
    if op == "CMP":
        kind, form = mods
        if kind == "f16":
            return int(f16.compare(form, *args))
        a, b = args if kind == "u32" else (a - (a >> 31 << 32) for a in args)
        return int(COMPARE[form](a, b))
    if op == "PLOG":
        return int(LOGIC[mods[0]](*args))
    if op == "NOT":
        return 1 - args[0]
    if op in ("TEST", "VOTE"):
        return int(args[0] != 0)
    if op == "SEL":
        return args[0] if args[2] else args[1]
    if op == "CVT":
        types = load().type_tables["types"]
        source, target, rnd, sat = types[mods[1]], types[mods[0]], "rnd" in mods, "sat" in mods
        if source.name == "f16":
            return f16.to_fixed(args[0], target, rnd, sat)
        if target.name == "f16":
            return f16.from_fixed(args[0], source)
        return convert(args[0], source, target, rnd, sat)
    if op == "SFU":
        return f16.SFU[mods[1]](args[0])
    if op == "PACK":
        return pack("rgb8.sat", mods[0] == "i32", *args, imm)
    if op == "UNPACK":
        return unpack(args[0], {"u8": 1, "u16": 2}[mods[0]], False, imm)
    if type_ == "f16":
        return F16_ALU[op](*args)
    if op == "FMA":
        return fma(*args, imm, "rnd" in mods, "sat" in mods)
    return ALU[op](*args, type_ != "u32") & WORD


class Graph:
    """Adds values to the current block. What depends only on constants is computed at once."""

    def __init__(self, fast: bool = True):
        self.block = Block()
        self.at: Position | None = None  # where new values come from
        self.fast = fast  # may the checker already choose what is faster?
        self._floating: dict[tuple, Value] = {}

    def add(self, item: Item) -> Item:
        self.block.items.append(item)
        return item

    def value(
        self,
        op: str,
        type_: str,
        *args: Value,
        mods: tuple[str, ...] = (),
        imm: int | None = None,
        products: tuple[bool, bool] = (False, False),
    ) -> Value:
        if args and op not in MEMORY and all(a.op == "CONST" for a in args):
            return self.constant(type_, compute(op, type_, mods, imm, [a.imm for a in args]))
        varying = any(a.varying for a in args) or op in ("TEST", "ATOM_ADD")
        return self.add(Value(op, type_, args, mods, imm, varying, self.at, products))

    def floating(
        self, op: str, type_: str, mods: tuple = (), imm: int | None = None, varying: bool = False
    ) -> Value:
        key = (op, type_, mods, imm, varying)
        if key not in self._floating:
            self._floating[key] = Value(op, type_, (), mods, imm, varying, self.at)
        return self._floating[key]

    def constant(self, type_: str, bits: int) -> Value:
        return self.floating("CONST", type_, imm=bits & WORD)

    def special(self, name: str, type_: str = "u32") -> Value:
        varying = not load().named_by_name[name].uniform
        return self.floating("SPECIAL", type_, (name,), varying=varying)

    def argument(self, index: int, type_: str, varying: bool) -> Value:
        return self.floating("ARGUMENT", type_, imm=index, varying=varying)

    def word(self, index: int, type_: str) -> Value:
        return self.value("WORD", type_, imm=index)

    def phi(self, type_: str, join: Item | None = None) -> Value:
        return Value("PHI", type_, at=self.at, join=join)

    def bits(self, a: Value, type_: str) -> Value:
        """The same bits as another type. The high half of an f16 may hold anything, so cut it."""
        if a.type == type_:
            return a
        if a.type == "f16":
            return self.bits(self.value("UNPACK", "u32", a, mods=("u16",), imm=0), type_)
        return self.value("BITS", type_, a)

    def binary(
        self, op: str, a: Value, b: Value, products: tuple[bool, bool] = (False, False)
    ) -> Value:
        """An ALU instruction on two values of one type. Some exist only for u32."""
        if a.type == "f16":  # 0.0 changes nothing but the sign of another zero (lang/README.md)
            if op in ("ADD", "SUB") and b.op == "CONST" and not b.imm:
                return a
            if op == "ADD" and a.op == "CONST" and not a.imm:
                return b
        elif self.fast:
            if a.op == "CONST" and op in ("ADD", "MUL", "AND", "OR", "XOR", "MIN", "MAX"):
                a, b, products = b, a, products[::-1]
            neutral = {"MUL": 1}.get(
                op, 0 if op in ("ADD", "SUB", "OR", "XOR", "SHL", "SHR") else None
            )
            if b.op == "CONST" and b.imm == neutral:
                return a
        if op in ("AND", "OR", "XOR", "SHL") and a.type != "u32":
            result = self.value(op, "u32", *(self.bits(v, "u32") for v in (a, b)), mods=("u32",))
            return self.bits(result, a.type)
        return self.value(op, a.type, a, b, mods=(a.type,), products=products)

    def compare(self, form: str, a: Value, b: Value) -> Value:
        if form in ("gt", "ge"):
            form, a, b = {"gt": "lt", "ge": "le"}[form], b, a
        return self.value("CMP", "bool", a, b, mods=(a.type, form))

    def opposite(self, a: Value) -> Value:
        return a.args[0] if a.op == "NOT" else self.value("NOT", "bool", a)

    def logic(self, op: str, a: Value, b: Value) -> Value:
        """`and`, `or` or `xor` of two bools, shorter if one of them is constant."""
        for one, other in ((a, b), (b, a)):
            if one.op == "CONST":
                if op == "xor":
                    return self.opposite(other) if one.imm else other
                return other if one.imm == (op == "and") else one
        return self.value("PLOG", "bool", a, b, mods=(op,))

    def convert(self, a: Value, type_: str, mods: tuple[str, ...] = ()) -> Value:
        return self.value("CVT", type_, a, mods=(type_, a.type, *mods))

    def sfu(self, function: str, a: Value) -> Value:
        return self.value("SFU", "f16", a, mods=("f16", function))


class Machine:
    """What a thread sees: the special registers, CONST and memory."""

    def __init__(self, words: list[int]):
        self.words = words

    def special(self, name: str) -> int:
        raise NotImplementedError

    def load(self, space: str, address: int, format: str) -> int:
        raise NotImplementedError

    def store(self, space: str, address: int, format: str, value: int) -> None:
        raise NotImplementedError

    def add(self, space: str, address: int, value: int) -> int:
        """The word before the atomic addition."""
        old = self.load(space, address, "b32")
        self.store(space, address, "b32", old + value & WORD)
        return old


def interpret(program: Block, machine: Machine, steps: int = 1_000_000) -> Iterator[None]:
    """Run a program for one thread, without warps, lanes or registers. Stops at each barrier."""
    found: dict[int, int] = {}

    def read(v: Value) -> int:
        if v.op == "CONST":
            return v.imm
        if v.op == "SPECIAL":
            return machine.special(v.mods[0])
        if v.op in VIEWS:
            return compute(v.op, v.type, v.mods, v.imm, [read(a) for a in v.args])
        return found[id(v)]

    def compute_value(v: Value) -> None:
        args = [read(a) for a in v.args]
        if v.op == "WORD":
            word = machine.words[v.imm]
            found[id(v)] = word & 0xFFFF if v.type == "f16" else word
        elif v.op in MEMORY:
            address = args[0] + args[1] + v.imm & WORD
            format, space = v.mods
            if v.op == "ST":
                machine.store(space, address, format, args[2])
            elif v.op == "LD":
                found[id(v)] = machine.load(space, address, format)
            else:
                found[id(v)] = machine.add(space, address, args[2])
        else:
            found[id(v)] = compute(v.op, v.type, v.mods, v.imm, args)

    def run(block: Block) -> Iterator[None]:
        """Returns the scope that is being left, if any."""
        nonlocal steps
        for item in block.items:
            steps -= 1
            if steps < 0:
                raise RuntimeError("the program does not end")
            left = None
            match item:
                case Value(op="BAR"):
                    yield
                case Value():
                    compute_value(item)
                case Set():
                    values = [read(value) for _, value in item.moves]
                    for (phi, _), value in zip(item.moves, values, strict=True):
                        found[id(phi)] = value
                case If():
                    taken = (read(item.cond) != 0) != item.inverted
                    left = yield from run(item.then if taken else item.other)
                case Scope():
                    left = yield from run(item.body)
                    left = None if left is item else left
                case Loop():
                    while left is None:
                        left = yield from run(item.body)
                case Leave():
                    left = item.scope
            if left is not None:
                return left
        return None

    yield from run(program)
