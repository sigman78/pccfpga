"""The program between source and instructions: values, and how to evaluate them.

Each value is computed once.

An operation has the name of its instruction. Those without an instruction of their own are:

- CONST    `imm` holds its bits
- WORD     word `imm` of CONST, the same for the whole image
- SPECIAL  the special register `mods[0]`
- POSITION the first column of the 8 pixels, minus the width. The loop over the row counts it
- ARGUMENT stands for an argument of a function that nothing calls, only to check it
- BITS     the bits of its argument as another type, in the same register
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from lang.source import Position
from sim import f16
from sim.core import ALU, F16_ALU, WORD, convert, fma, pack, unpack
from sim.isa import load

INTEGERS = ("u32", "i32")
FRACTIONS = {"i32": 0, "q16_16": 16, "q8_24": 24}  # types of a fixed-point FMA


@dataclass(frozen=True, eq=False)
class Value:
    """`varying`: the lanes may differ. `pixel`: it changes along the row, so it is in the loop."""

    op: str
    type: str
    args: tuple["Value", ...]
    mods: tuple[str, ...]
    imm: int | None
    varying: bool
    pixel: bool
    at: Position | None

    @property
    def root(self) -> "Value":
        """The value whose register holds this one."""
        return self.args[0].root if self.op == "BITS" else self


def compute(op: str, type_: str, mods: tuple[str, ...], imm: int | None, args: list[int]) -> int:
    """The result of one operation on words. An f16 is a word below 0x10000."""
    if op == "BITS":
        return args[0] & 0xFFFF if type_ == "f16" else args[0]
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
        return unpack(args[0], 2, False, imm)
    if type_ == "f16":
        return F16_ALU[op](*args)
    if op == "FMA":
        return fma(*args, imm, "rnd" in mods, "sat" in mods)
    return ALU[op](*args, type_ != "u32") & WORD


class Graph:
    """Creates values. It computes constants at once and, with `optimize`, reuses equal values.

    Constants are always computed, because the checker looks at them to form an FMA. So `optimize`
    never changes a result.
    """

    def __init__(self, optimize: bool = True):
        self.optimize = optimize
        self.values: list[Value] = []
        self._known: dict[tuple, Value] = {}
        self.at: Position | None = None  # where new values come from

    def value(
        self,
        op: str,
        type_: str,
        *args: Value,
        mods: tuple[str, ...] = (),
        imm: int | None = None,
        varying: bool = False,
        pixel: bool = False,
    ) -> Value:
        if args and all(a.op == "CONST" for a in args):
            return self.constant(type_, compute(op, type_, mods, imm, [a.imm for a in args]))
        varying = varying or any(a.varying for a in args)
        pixel = pixel or any(a.pixel for a in args)
        key = (op, type_, tuple(map(id, args)), mods, imm, varying)
        if self.optimize and key in self._known:
            return self._known[key]
        found = Value(op, type_, args, mods, imm, varying, pixel, self.at)
        self.values.append(found)
        self._known[key] = found
        return found

    def constant(self, type_: str, bits: int) -> Value:
        return self.value("CONST", type_, imm=bits & WORD)

    def word(self, index: int, type_: str) -> Value:
        return self.value("WORD", type_, imm=index)

    def special(self, name: str, type_: str = "u32") -> Value:
        varying = not load().named_by_name[name].uniform
        return self.value("SPECIAL", type_, mods=(name,), varying=varying)

    def bits(self, a: Value, type_: str) -> Value:
        """The same bits as another type. The high half of an f16 may hold anything, so cut it."""
        if a.type == type_:
            return a
        if a.type == "f16":
            return self.bits(self.value("UNPACK", "u32", a, mods=("u16",), imm=0), type_)
        return self.value("BITS", type_, a)

    def binary(self, op: str, a: Value, b: Value) -> Value:
        """An ALU instruction on two values of one type. Some exist only for u32."""
        if op in ("AND", "OR", "XOR", "SHL") and a.type != "u32":
            result = self.value(op, "u32", *(self.bits(v, "u32") for v in (a, b)), mods=("u32",))
            return self.bits(result, a.type)
        return self.value(op, a.type, a, b, mods=(a.type,))

    def convert(self, a: Value, type_: str, mods: tuple[str, ...] = ()) -> Value:
        return self.value("CVT", type_, a, mods=(type_, a.type, *mods))

    def sfu(self, function: str, a: Value) -> Value:
        return self.value("SFU", "f16", a, mods=("f16", function))

    def needed(self, *results: Value) -> list[Value]:
        """What the results depend on, in the order of creation. The rest is dead."""
        found: set[int] = set()
        pending = list(results)
        while pending:
            value = pending.pop()
            if id(value) not in found:
                found.add(id(value))
                pending += value.args
        return [v for v in self.values if id(v) in found]


def evaluate(graph: Graph, result: Value) -> Callable[[dict[str, int], list[int]], int]:
    """A function that computes `result` for one thread, without warps, lanes or registers.

    It takes the special registers and the position by name, and the words of CONST.
    """
    order = graph.needed(result)
    place = {id(v): n for n, v in enumerate(order)}
    steps = [(v, [place[id(a)] for a in v.args]) for v in order]
    cached = cache(compute_hashable)

    def run(inputs: dict[str, int], words: list[int]) -> int:
        found: list[int] = []
        for v, args in steps:
            if v.op == "CONST":
                found.append(v.imm)
            elif v.op == "WORD":
                word = words[v.imm]
                found.append(word & 0xFFFF if v.type == "f16" else word)
            elif v.op in ("SPECIAL", "POSITION"):
                found.append(inputs[v.mods[0] if v.mods else "position"] & WORD)
            else:
                found.append(cached(v.op, v.type, v.mods, v.imm, *(found[a] for a in args)))
        return found[-1]

    return run


def compute_hashable(op: str, type_: str, mods: tuple, imm: int | None, *args: int) -> int:
    return compute(op, type_, mods, imm, list(args))
