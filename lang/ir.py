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
- LAUNCH   the same sum has the number of a kernel and its grid (ISA-077), and then comes the
           address of its arguments. `mods` has its name. Once for all threads of a warp that get
           there
- TEST     a varying bool: is this uniform u32 different from 0?

The types `q16` and `q24` exist only here and in the source. They say where the point of an i32
is, and `mods` has the type of the instruction, which is i32 for both.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from math import prod
from typing import NamedTuple

from lang.source import Position
from sim import f16
from sim.core import ALU, COMPARE, F16_ALU, LOGIC, WORD, fma, pack, unpack
from sim.isa import load

INTEGERS = ("u32", "i32")
FRACTIONS = {"u32": 0, "i32": 0, "q16": 16, "q24": 24}  # bits behind the point
FLOATING = ("CONST", "SPECIAL", "ARGUMENT")  # they belong to no block
EFFECTS = ("ST", "ATOM_ADD", "BAR", "LAUNCH")  # these must run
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
    array: "Array | None" = None  # what a memory operation reads or writes

    @property
    def root(self) -> "Value":
        """The value whose register holds this one."""
        return self.args[0].root if self.op == "BITS" else self


@dataclass(eq=False)
class Array:
    """A whole array of the host or in LDS, so that the simulator can check each access to it."""

    name: str
    element: int  # size in bytes
    lengths: tuple["Value | int | None", ...]  # None is unknown. A record has none
    word: int | None = None  # the launch argument with its address
    start: int = 0  # its address in LDS

    def count(self, words: Sequence[int], block: tuple[int, int]) -> int | None:
        """The number of its elements in a launch, or None if nothing says it."""
        known = [_known(length, words, block) for length in self.lengths]
        return None if None in known else prod(known)


def copied(v: Value) -> Value:
    """The same expression again, which no pass will change."""
    return Value(v.op, v.type, tuple(map(copied, v.args)), v.mods, v.imm)


def _known(v: "Value | int | None", words: Sequence[int], block: tuple[int, int]) -> int | None:
    """An integer that depends only on the launch, or None."""
    if v is None or isinstance(v, int):
        return v

    def find(v: Value) -> int:
        if v.op == "CONST":
            return v.imm
        if v.op == "WORD":
            word = words[v.imm] & WORD
            return word & 0xFFFF if v.type == "f16" else word
        if v.op == "SPECIAL":
            return {"sr_bdim_x": block[0], "sr_bdim_y": block[1]}[v.mods[0]]
        if v.op in ("PHI", "ARGUMENT", *MEMORY):
            raise KeyError(v.op)
        return compute(v.op, v.type, v.mods, v.imm, [find(a) for a in v.args])

    try:
        found = find(v)
    except KeyError:  # it differs between threads, or an `if` decides it
        return None
    return max(found - (found >> 31 << 32 if v.type == "i32" else 0), 0)


@dataclass(eq=False)
class Set:
    """Gives PHIs their values, all at once."""

    moves: list[tuple[Value, Value]] = field(default_factory=list)


class Written(NamedTuple):
    """A loop whose rounds stand one after the other because something in them must be known."""

    at: Position
    rounds: int
    size: int  # operations in all rounds, before anything is optimized


@dataclass(eq=False)
class Block:
    items: list["Item"] = field(default_factory=list)
    written: list[Written] = field(default_factory=list)  # only in that of a whole program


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


def machine(type_: str) -> str:
    """The type that instructions have for it."""
    return "i32" if type_ in ("q16", "q24") else type_


def compute(op: str, type_: str, mods: tuple[str, ...], imm: int | None, args: list[int]) -> int:
    """The result of one operation on words. An f16 is a word below 0x10000 and a bool 0 or 1."""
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
    if op == "ITOF":
        return f16.from_int(args[0], mods[0] == "i32", imm)
    if op == "FTOI":
        return f16.to_int(args[0], mods[0] == "i32", imm, "rnd" in mods)
    if op == "SFU":
        return f16.SFU[mods[1]](args[0])
    if op == "PACK":
        return pack(mods[1], mods[0], *args, *[0] * (3 - len(args)), imm)
    if op == "UNPACK":
        return unpack(args[0], mods[0], imm)
    if type_ == "f16":
        return F16_ALU[op](*args)
    if op == "FMA":
        return fma(*args, mods[0] == "i32", imm, "rnd" in mods)
    return ALU[op](*args, type_ != "u32") & WORD


def possible(v: Value, depth: int = 8) -> int:
    """The bits that can be 1. After `depth` steps, all of them."""
    if v.op == "CONST":
        return v.imm
    if v.type == "f16" or not depth:
        return WORD
    if v.op == "UNPACK":
        return {"u8": 0xFF, "u16": 0xFFFF}.get(v.mods[0], WORD)
    if v.op == "BITS" and v.args[0].type != "f16":
        return possible(v.args[0], depth - 1)
    if v.op in ("AND", "OR", "XOR"):
        a, b = (possible(arg, depth - 1) for arg in v.args)
        return a & b if v.op == "AND" else a | b
    if v.op in ("SHL", "SHR") and v.type == "u32" and v.args[1].op == "CONST":
        a, amount = possible(v.args[0], depth - 1), v.args[1].imm & 31
        return a << amount & WORD if v.op == "SHL" else a >> amount
    return WORD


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
        """The same bits as another type. An f16 that no instruction made may have more than 16."""
        if a.type == type_:
            return a
        if a.type == "f16" and a.op in ("BITS", "WORD", "PHI", "ARGUMENT"):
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
            if op in ("MUL", "AND") and b.op == "CONST" and not b.imm:
                return self.constant(a.type, 0)
            if op == "AND" and b.op == "CONST":
                a = self.needed(a, b.imm)
                if not possible(a) & ~b.imm:
                    return a
                inner = a.root
                if inner.op == "AND" and inner.args[1].op == "CONST":  # two masks are one
                    mask = self.constant(a.type, inner.args[1].imm & b.imm)
                    return self.binary("AND", self.bits(inner.args[0], a.type), mask)
        if op in ("AND", "OR", "XOR", "SHL") and a.type != "u32":
            result = self.value(op, "u32", *(self.bits(v, "u32") for v in (a, b)), mods=("u32",))
            return self.bits(result, a.type)
        return self.value(op, a.type, a, b, mods=(machine(a.type),), products=products)

    def needed(self, v: Value, mask: int) -> Value:
        """`v` or something shorter that has the same bits where `mask` has ones.

        So a color that is put together from its channels and taken apart again costs nothing.
        """
        if v.op == "BITS" and v.type != "f16" and v.args[0].type != "f16":
            return self.bits(self.needed(v.args[0], mask), v.type)
        if v.op in ("OR", "XOR"):
            for one, other in (v.args, v.args[::-1]):
                if not possible(one) & mask:
                    return self.needed(other, mask)
        if v.op not in ("AND", "SHL", "SHR") or v.args[1].op != "CONST":
            return v
        a, amount = v.args[0], v.args[1].imm
        if v.op == "AND":
            return v if possible(a) & mask & ~amount else self.needed(a, mask)
        if v.type != "u32" or amount > 31:
            return v
        if v.op == "SHL":
            a = self.needed(a, mask >> amount)
        else:
            a = self.needed(a, mask << amount & WORD)
            if a.op == "SHL" and a.args[1].op == "CONST" and a.args[1].imm == amount:
                if not possible(a.args[0]) & mask & ~(WORD >> amount):
                    return self.needed(a.args[0], mask)
        return v if a is v.args[0] else self.binary(v.op, a, v.args[1])

    def compare(self, form: str, a: Value, b: Value) -> Value:
        if form in ("gt", "ge"):
            form, a, b = {"gt": "lt", "ge": "le"}[form], b, a
        return self.value("CMP", "bool", a, b, mods=(machine(a.type), form))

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

    def convert(self, a: Value, type_: str, rnd: bool = False) -> Value:
        """The same number as another type, rounded down or half up. Only from f16 it is clamped."""
        mods = ("rnd",) if rnd else ()
        if type_ == "f16":
            return self.value("ITOF", "f16", a, mods=(machine(a.type),), imm=FRACTIONS[a.type])
        if a.type == "f16":
            return self.value("FTOI", type_, a, mods=(machine(type_), *mods), imm=FRACTIONS[type_])
        shift = FRACTIONS[type_] - FRACTIONS[a.type]
        if shift >= 0:
            left = self.binary("SHL", self.bits(a, "u32"), self.constant("u32", shift))
            return self.bits(left, type_)
        whole = self.bits(a, "i32")
        if rnd:
            one, zero = self.constant("i32", 1), self.constant("i32", 0)
            result = self.value("FMA", "i32", whole, one, zero, mods=("i32", "rnd"), imm=-shift)
        else:
            result = self.binary("SHR", whole, self.constant("i32", -shift))
        return self.bits(result, type_)

    def high(self, a: Value, b: Value) -> Value:
        """The high word of the product of two u32."""
        return self.value("FMA", "u32", a, b, self.constant("u32", 0), mods=("u32",), imm=32)

    def pack(self, form: str, *values: Value, imm: int | None = None) -> Value:
        return self.value("PACK", "u32", *values, mods=(values[-1].type, form), imm=imm)

    def unpack(self, word: Value, element: str, lane: int) -> Value:
        type_ = {"f16": "f16", "unorm8": "f16"}.get(element, "u32")
        return self.value("UNPACK", type_, word, mods=(element,), imm=lane)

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

    def launch(self, place: tuple, what: int, address: int) -> None:
        """`place` is the same for all threads of a warp that launch together, and larger for what
        the warp launches later."""
        raise NotImplementedError

    def add(self, space: str, address: int, value: int) -> int:
        """The word before the atomic addition."""
        old = self.load(space, address, "b32")
        self.store(space, address, "b32", old + value & WORD)
        return old


def interpret(program: Block, machine: Machine, steps: int = 1_000_000) -> Iterator[None]:
    """Run a program for one thread, without warps, lanes or registers. Stops at each barrier."""
    found: dict[int, int] = {}
    # Where the program is: the item, then the branch of an `if` (0 or 1) or the round of a loop,
    # then the item in there, and so on. So of two places, the smaller one comes first.
    path: list[int] = []

    def read(v: Value) -> int:
        if v.op == "CONST":
            return v.imm
        if v.op == "SPECIAL":
            return machine.special(v.mods[0])
        return found[id(v)]

    def compute_value(v: Value) -> None:
        args = [read(a) for a in v.args]
        if v.op == "WORD":
            word = machine.words[v.imm]
            found[id(v)] = word & 0xFFFF if v.type == "f16" else word
        elif v.op == "LAUNCH":
            machine.launch(tuple(path), args[0] + args[1] + v.imm & WORD, args[2])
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
        depth = len(path)
        for number, item in enumerate(block.items):
            path[depth:] = [number]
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
                    path.append(0 if taken else 1)
                    left = yield from run(item.then if taken else item.other)
                case Scope():
                    left = yield from run(item.body)
                    left = None if left is item else left
                case Loop():
                    round_ = 0
                    while left is None:
                        path[depth + 1 :] = [round_]
                        left = yield from run(item.body)
                        round_ += 1
                case Leave():
                    left = item.scope
            if left is not None:
                return left
        return None

    yield from run(program)
