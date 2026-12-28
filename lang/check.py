"""From source to the tree of `ir.py`: names, types, literals and built-in functions.

Every call is inlined. A variable is only a name for its present value, so a statement that changes
one creates no instruction. Where paths meet with different values, a PHI joins them.
"""

import itertools
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from math import ceil, floor, prod

from lang import syntax
from lang.ir import (
    FRACTIONS,
    INTEGERS,
    MEMORY,
    Array,
    Block,
    Graph,
    If,
    Leave,
    Loop,
    Scope,
    Set,
    Value,
    Written,
    copied,
    machine,
    walk,
)
from lang.source import CompileError, Position, Source, not_too_deep
from lang.syntax import (
    POSITION,
    VECTORS,
    Assign,
    Binary,
    Call,
    Function,
    Module,
    Name,
    Number,
    Return,
    Unary,
)
from sim import f16
from sim.command import LONGEST
from sim.core import pack

COMPARE = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}
ALU = {"+": "ADD", "-": "SUB", "&": "AND", "|": "OR", "^": "XOR", "<<": "SHL", ">>": "SHR"}
LARGEST = {"u32": (1 << 32) - 1, "i32": (1 << 31) - 1}
MAX_DEPTH = 100
MAX_ROUNDS, MAX_UNROLLED = 8, 40  # rounds and operations of a loop that is unrolled
MAX_KNOWN = 2048  # rounds of one that must be, and also the instructions of a program
# Elements of arrays: the format of the memory instruction, their size as a power of 2, and the type
# of the value.
ELEMENTS = {type_: ("b32", 2, type_) for type_ in ("u32", "i32", "q16", "q24")} | {
    "f16": ("f16", 1, "f16"),
    "u16": ("u16", 1, "u32"),
    "i16": ("i16", 1, "i32"),
    "u8": ("u8", 0, "u32"),
    "i8": ("i8", 0, "i32"),
}


@dataclass(eq=False)
class Local:
    """A variable. `value` is None as long as it has none on some way to this place."""

    name: str
    type: str
    uniform: bool
    value: Value | None = None
    # One for each element of a vector or field of a record, which have no value themselves
    parts: tuple["Local", ...] = ()
    constant: bool = False  # its value may also be a Fraction or a whole vector
    fixed: str = ""  # why nothing can be assigned to the name of a loop

    @classmethod
    def new(cls, name: str, type_: str, uniform: bool) -> "Local":
        count = VECTORS.get(type_, 0)
        element = "i32" if type_ == POSITION else "f16"
        parts = tuple(cls(f"{name}.{'xyzw'[n]}", element, uniform) for n in range(count))
        return cls(name, type_, uniform, parts=parts)

    @property
    def single(self) -> tuple["Local", ...]:
        """The variables that have a value, also those inside of a record in a record."""
        return tuple(v for part in self.parts for v in part.single) if self.parts else (self,)

    @property
    def whole(self) -> "Result | None":
        """The present value of all parts together."""
        if not self.parts:
            return self.value
        values = tuple(part.whole for part in self.parts)
        return Vector(values) if self.type in VECTORS else Fields(self.type, values)


@dataclass(frozen=True)
class Promise:
    """A value that was declared as `uniform`. Loops decide late whether it is."""

    value: Value
    error: CompileError


class Unknown(CompileError):
    """Something must be known now, and may be so if the loop around it is written out."""


State = dict[Local, Value | None]


@dataclass
class Exit:
    """A place that a scope is left from: the values there, and the item that gives them on."""

    set: Set
    state: State
    loops: int


@dataclass
class Open:
    """A scope that is being built."""

    scope: Scope
    loops: int
    exits: list[Exit]
    outer: Block
    before: State
    left: bool = False  # can any thread leave it so far?


# A Fraction is an exact constant without a type.


@dataclass(frozen=True)
class Either:
    """`if (condition) 1 else 0`: its type comes from where it is used, as for a constant."""

    condition: Value
    first: "Fraction | Either"
    second: "Fraction | Either"

    def __neg__(self) -> "Either":
        return Either(self.condition, -self.first, -self.second)


@dataclass(frozen=True)
class Vector:
    """2 to 4 values of the type f16, or 2 of the type i32.

    It exists only here: every element is a value of its own.
    """

    values: tuple[Value, ...]
    written: tuple["Result", ...] = ()  # what `ivec2(a, b)` got, where 1 is still a plain number

    @property
    def type(self) -> str:
        if self.values[0].type == "i32":
            return POSITION
        return f"vec{len(self.values)}"


@dataclass(frozen=True)
class Fields:
    """A record as a value, with its fields in their order. It exists only here, as a vector."""

    type: str
    values: tuple["Value | Vector | Fields", ...]


@dataclass(frozen=True)
class Table:
    """The rows of a `const` with [ ], which are in no memory."""

    element: str
    values: tuple["Value | Vector | Fields", ...]

    @property
    def type(self) -> str:
        return f"const {self.element} []"


@dataclass(frozen=True)
class Buffer:
    """An array in memory. `base` is the address of its first element, plus `offset`.

    A row of an array is one as well. Its number is `row`, and rows have `lengths[0]` elements.
    So is a record, without lengths. For what is inside of one, `outer` has the numbers of the
    records around it, each with its size in bytes.
    """

    space: str  # global or shared
    element: str  # also the name of a record
    base: Value
    offset: int = 0
    lengths: tuple["Value | Fraction | None", ...] = (None,)  # None is unknown
    row: "Value | Fraction | None" = None
    outer: tuple[tuple[Value, int], ...] = ()
    image: bool = False  # takes a position in place of two indexes
    whole: Array | None = None  # what the simulator checks

    @property
    def type(self) -> str:
        return syntax.place_type(self.space, self.element, len(self.lengths), self.image)


@dataclass(frozen=True)
class Record:
    """Where the fields of a `struct` in memory are, in bytes, and what they hold."""

    # The offset, the element, the lengths, and whether it is an image
    fields: dict[str, tuple[int, str, tuple[Fraction, ...], bool]]
    size: int
    align: int


Exact = Fraction | Either  # what adapts to the type that is needed
Result = Value | Vector | Fields | Exact | Buffer | Table


class Checker:
    def __init__(self, module: Module, graph: Graph, built_in: dict[str, Result]):
        """`built_in` holds what every function can read, such as `row` and `width`."""
        self.graph, self.built_in = graph, built_in
        self.workgroup: tuple[int, int] | None = None  # of a workgroup, if the kernel says it
        self.functions: dict[str, Function] = {}
        self.calls: list[Position] = []
        self.stack: list[str] = []
        self.used: set[str] = set()
        self.names: list[dict[str, Local]] = []
        self.loops = 0  # around the current place
        self.breaks: list[tuple[Open, Open]] = []  # for `break` and `continue`
        self.returns: list[tuple[Open, Local]] = []
        self.dead: str | None = None  # the statement that ended this path
        # Can any thread come here? Not behind a constant condition that is false, for example.
        # `dead` is only about what the source says, whatever the constants are.
        self.runs = True
        self.promises: list[Promise] = []
        self.shared_bytes = 0  # of all arrays in LDS
        self.spare: list[Block] = []  # code that never runs, but must be correct
        self.written: list[Written] = []
        self.for_rows: dict[int, Value] = {}  # by id: what finds a row and was not written
        self.source_constants: dict[str, syntax.Constant] = {}  # those outside of functions
        self.constants: dict[str, Result] = {}  # the values of those that were needed so far
        self.finding: list[str] = []  # constants whose values are being computed
        for constant in module.constants:
            if constant.name in self.source_constants or constant.name in built_in:
                raise self.error(f"there already is a `{constant.name}`", constant.at)
            self.source_constants[constant.name] = constant
        self.structs: dict[str, syntax.Struct] = {}
        self.records: dict[str, Record] = {}  # those that were needed in memory so far
        self.fields: dict[str, dict[str, str]] = {}  # the types in those needed as a value so far
        self.placing: list[str] = []  # records whose fields are being looked at
        for struct in module.structs:
            if struct.name in self.structs:
                raise self.error(f"there already is a record `{struct.name}`", struct.at)
            self.structs[struct.name] = struct
        for function in module.functions:
            if function.name in (*self.functions, *BUILT_IN, *EFFECTS):
                known = self.functions.get(function.name)
                where = (
                    f", in {known.at}" if known and known.at.source != function.at.source else ""
                )
                message = f"there already is a function `{function.name}`{where}"
                raise self.error(message, function.at)
            self.functions[function.name] = function

    def error(self, message: str, at: Position) -> CompileError:
        return CompileError(message, at, tuple(self.calls))

    # Constants ----------------------------------------------------------------------------------

    def literal_bits(self, value: Fraction, type_: str, at: Position) -> int:
        """The word nearest to an exact value. It must be in range, and only 0 may become 0."""
        if type_ == "f16":
            scaled = value * (1 << 60)
            whole = floor(scaled)
            bits = f16.encode(2 * whole + (scaled != whole), 61)
            if bits & 0x7FFF == f16.INFINITY:
                raise self.error(f"{show(value)} is too large for f16: the limit is 65504", at)
        else:
            fraction = FRACTIONS.get(type_, 0)
            if not fraction and value.denominator != 1:
                raise self.error(f"{show(value)} is not an integer, but {type_} is needed", at)
            bits = floor(value * (1 << fraction) + Fraction(1, 2))
            low, high = (0, 1 << 32) if type_ == "u32" else (-(1 << 31), 1 << 31)
            if not low <= bits < high:
                limits = f"{show(Fraction(low, 1 << fraction))} to below {high >> fraction}"
                raise self.error(f"{show(value)} does not fit in {type_}: {limits}", at)
        if value and not bits & (0x7FFF if type_ == "f16" else -1):
            raise self.error(f"{show(value)} would become 0 in {type_}", at)
        return bits

    def constant(self, node: syntax.Constant) -> Result:
        """The value of `const`: exact if nothing gives it a type."""
        if node.name in self.finding:
            raise self.error(f"the constant `{node.name}` needs its own value", node.at)
        self.finding.append(node.name)
        old = self.into(Block())
        if node.type:
            self.variable(node.name, node.type, True, node.at)  # the type must exist
        if node.table:
            value = self.table(node)
        else:
            value = self.expression(node.value, node.type or "")
        if node.type and not node.table:
            value = self.typed(value, node.type, node.value.at, f"`{node.name}`")
        self.into(old)
        self.finding.pop()
        for part in leaves(value):
            if not isinstance(part, Fraction) and not (
                isinstance(part, Value) and part.op == "CONST"
            ):
                raise self.error(f"the value of `{node.name}` is not constant", node.value.at)
        return value

    def table(self, node: syntax.Constant) -> Table:
        rows = node.value.values
        if not rows:
            raise self.error(f"`{node.name}` has no rows", node.at)
        if node.length:
            length = self.checked_length(self.expression(node.length), node.length.at)
            if length != len(rows):
                known = length if isinstance(length, Fraction) else "another number of"
                message = f"`{node.name}` needs {known} rows, but here are {len(rows)}"
                raise self.error(message, node.at)
        found = [
            self.typed(self.expression(row, node.type), node.type, row.at, f"row {n}")
            for n, row in enumerate(rows)
        ]
        return Table(node.type, tuple(found))

    def source_constant(self, name: str) -> Result:
        """A constant outside of functions, which cannot see the names inside of one."""
        if name not in self.constants:
            outer, self.names = self.names, []
            self.constants[name] = self.constant(self.source_constants[name])
            self.names = outer
        return self.constants[name]

    def typed(self, value: Result, type_: str, at: Position, what: str = "this") -> Value:
        """`value` where `type_` is needed. Only constants without a type adapt."""
        if type_ in self.structs or isinstance(value, Fields):
            if isinstance(value, Exact) or value.type != type_:
                kind = "a number" if isinstance(value, Exact) else value.type
                if type_ in self.structs:
                    hint = f"make one with {{ {', '.join(self.fields_of(type_, at))} }}"
                elif in_memory(type_):
                    hint = "only a parameter or a shared array can be used here"
                else:
                    hint = self.take_a_field(value)
                raise self.error(f"{what} must be {type_} but is {kind}; {hint}", at)
            return value
        if type_ in VECTORS and (isinstance(value, Exact) or value.type != type_):
            kind = "a number" if isinstance(value, Exact) else value.type
            raise self.error(f"{what} must be {type_} but is {kind}; write {type_}(...)", at)
        if isinstance(value, Exact) and in_memory(type_):
            raise self.error(f"{what} must be {type_} but is a number", at)
        if isinstance(value, Either) and type_ != "bool":
            a, b = (self.typed(v, type_, at, what) for v in (value.first, value.second))
            return self.graph.value("SEL", type_, a, b, value.condition, mods=(machine(type_),))
        if isinstance(value, Fraction) and type_ != "bool":
            return self.graph.constant(type_, self.literal_bits(value, type_, at))
        if isinstance(value, Exact):
            raise self.error(f"{what} must be bool but is a number; compare it, such as a != 0", at)
        if value.type != type_:
            hint = f"convert it with {type_}(...)"
            if isinstance(value, Vector):
                hint = "take an element, such as .x"
            if isinstance(value, Buffer) and in_memory(type_):
                hint = "the number of lengths and the type of the elements must be the same"
            elif isinstance(value, Buffer):
                hint = self.part_of(value)
            elif in_memory(type_):
                hint = "only a parameter or a shared array can be used here"
            if "bool" in (type_, value.type):
                hint = "compare it, such as a != 0" if type_ == "bool" else "write if (a) 1 else 0"
            raise self.error(f"{what} must be {type_} but is {value.type}; {hint}", at)
        return value

    def need_type(self, value: Result, at: Position) -> Value:
        while isinstance(value, Either):
            value = value.first
        if isinstance(value, Fraction):
            example = "i32" if value.denominator == 1 else "f16"
            raise self.error(
                f"nothing here says which type {show(value)} has; add a suffix, "
                f"such as {show(value)}_{example}",
                at,
            )
        return value

    def pair(self, op: str, a: Result, b: Result, at: Position) -> tuple[Value, Value]:
        """Both sides of an operator. A constant takes the type of the other side."""
        if isinstance(a, Exact):
            a = self.typed(a, self.need_type(b, at).type, at)
        b = self.typed(b, a.type, at) if isinstance(b, Exact) else b
        if a.type != b.type:
            raise self.error(
                f"`{op}` needs one type on both sides, not {a.type} and {b.type}; "
                f"convert one of them, such as {a.type}(...)",
                at,
            )
        return a, b

    # Expressions --------------------------------------------------------------------------------

    def expression(self, node: syntax.Expression, type_: str = "") -> Result:
        """A value. Only a parameter and `[]` take a whole array.

        `type_` is what the place around it needs, if that is known. Only `{ }` looks at it, and a
        choice between plain numbers that runs only one side.
        """
        value = self.anything(node, type_)
        if value is None:
            raise self.error(f"`{node.name}` gives no value", node.at)
        if isinstance(value, Buffer):
            what = "an array" if value.lengths else "a record in memory"
            raise self.error(f"{what} is no value; {self.part_of(value)}", node.at)
        if isinstance(value, Table):
            raise self.error("a table is no value; take a row, such as [0]", node.at)
        return value

    def anything(self, node: syntax.Expression, type_: str = "") -> Result | None:
        match node:
            case Number():
                if node.type is None:
                    return node.value
                return self.graph.constant(
                    node.type, self.literal_bits(node.value, node.type, node.at)
                )
            case Name():
                return self.read(node)
            case Unary():
                return self.unary(node)
            case Binary():
                return self.operator(node)
            case Call():
                return self.call(node)
            case syntax.Choice():
                return self.choice(node, type_)
            case syntax.Match():
                return self.match_(node, type_)
            case syntax.Braces():
                return self.braces(node, type_)
            case syntax.Elements():
                return self.elements(node)
            case syntax.Index():
                array = self.anything(node.array)
                if isinstance(array, Table):
                    return self.table_row(array, node)
                return self.value_at(self.row(node, array), node.at)
            case syntax.Truth():
                return self.graph.constant("bool", node.value)

    def condition(self, node: syntax.Expression) -> Value:
        value = self.typed(self.expression(node), "bool", node.at, "a condition")
        self.graph.at = node.at
        return value

    def braces(self, node: syntax.Braces, type_: str) -> Fields:
        """`{ a, b, c }`: a record with these fields, in their order."""
        if type_ not in self.structs:
            message = "nothing here says which record `{ }` makes; put it in a variable first"
            if type_:
                message = f"`{{ }}` makes a record, but this must be {type_}"
            raise self.error(message, node.at)
        fields = self.fields_of(type_, node.at)
        if len(node.values) != len(fields):
            counts = f"{len(fields)} fields, not {len(node.values)}"
            raise self.error(f"a `{type_}` has {counts}: {', '.join(fields)}", node.at)
        values = [
            self.typed(self.expression(value, wanted), wanted, value.at, f"`{name}`")
            for value, (name, wanted) in zip(node.values, fields.items(), strict=True)
        ]
        return Fields(type_, tuple(values))

    def choice(self, node: syntax.Choice, type_: str = "") -> Result:
        condition = self.condition(node.condition)
        first, a = self.side(node.first, type_, runs=may_be(condition, True))
        second, b = self.side(node.second, type_, runs=may_be(condition, False))
        self.graph.at = node.at
        if self.uses_memory(first, second):
            if type_ in syntax.TYPES and isinstance(a, Exact) and isinstance(b, Exact):
                old = self.into(first)
                a = self.typed(a, type_, node.first.at)
                self.into(old)
            return self.branch(condition, (first, a), (second, b), node.at, node.word)
        self.graph.block.items += first.items + second.items
        if isinstance(a, Exact) and isinstance(b, Exact):
            if condition.op == "CONST":
                return a if condition.imm else b
            return Either(condition, a, b)
        a, b = self.pair(node.word, a, b, node.at)
        pairs = zip(leaves(a), leaves(b), strict=True)
        return rebuilt(a, iter([self.select(condition, *both) for both in pairs]))

    def match_(self, node: syntax.Match, type_: str = "") -> Result:
        """The same as an `if` with another one behind each `else`. The value is found once."""
        name, seen = "value of match", set()  # nobody can write a name with a space
        if node.value:
            for case in node.cases:
                if (number := self.written_number(case.what)) is None:
                    continue
                if number in seen:
                    raise self.error(f"there already is a case for {show(number)}", case.at)
                seen.add(number)
            value = self.expression(node.value)
            self.names.append({name: Local(name, "", True, value, constant=True)})
        found = node.other
        for case in reversed(node.cases):
            what = case.what
            if node.value:
                what = Binary(case.at, "==", Name(node.value.at, name), what)
            found = syntax.Choice(case.at, what, case.value, found, "match")
        result = self.expression(found, type_)
        if node.value:
            self.names.pop()
        return result

    def written_number(self, node: syntax.Expression) -> Fraction | None:
        """A number, or a constant outside of functions, but not the counter of a loop."""
        if isinstance(node, Unary) and node.op == "-":
            number = self.written_number(node.value)
            return None if number is None else -number
        if isinstance(node, Name) and node.name in self.source_constants:
            value = None if self.find(node.name) else self.source_constant(node.name)
            return value if isinstance(value, Fraction) else None
        return node.value if isinstance(node, Number) else None

    def side(
        self, node: syntax.Expression, type_: str = "", runs: bool = True
    ) -> tuple[Block, Result]:
        """A value that may not be needed, and what computes it: for `if`, `match`, `&&`, `||`."""
        block = Block()
        old, before = self.into(block), self.runs
        self.runs = before and runs
        value = self.expression(node, type_)
        self.runs = before
        self.into(old)
        return block, value

    def uses_memory(self, *blocks: Block) -> bool:
        items = [item for block in blocks for item in walk(block)]
        return any(isinstance(item, Value) and item.op in MEMORY for item in items)

    def branch(
        self,
        condition: Value,
        first: tuple[Block, Result],
        second: tuple[Block, Result],
        at: Position,
        word: str = "",
    ) -> Result:
        """Run only one side, because a load can be out of range and `atomic_add` has effects."""
        sides = [first, second]
        for n, (block, value) in enumerate(sides):
            other = sides[1 - n][1]
            if isinstance(value, Exact):  # its type comes from the other side
                old = self.into(block)
                sides[n] = block, self.typed(value, self.need_type(other, at).type, at)
                self.into(old)
        a, b = self.pair(word, sides[0][1], sides[1][1], at)
        item = self.graph.add(If(condition, first[0], second[0]))
        ends = [block.items for block, _ in sides]
        pairs = list(zip(leaves(a), leaves(b), strict=True))
        phis = tuple(self.graph.phi(x.type, item) for x, _ in pairs)
        for n, end in enumerate(ends):
            end.append(Set([(phi, both[n]) for phi, both in zip(phis, pairs, strict=True)]))
        return rebuilt(a, iter(phis))

    # Records ------------------------------------------------------------------------------------

    def struct(self, name: str, at: Position) -> tuple[syntax.Field, ...]:
        """The fields of a record as they are written. The caller looks at their types."""
        if name not in self.structs:
            raise self.error(f"unknown type `{name}`", at)
        if name in self.placing:
            raise self.error(f"a `{name}` cannot be a part of itself", at)
        fields = self.structs[name].fields
        if not fields:
            raise self.error(f"`{name}` has no fields", self.structs[name].at)
        for n, field in enumerate(fields):
            if any(field.name == other.name for other in fields[:n]):
                raise self.error(f"there already is a field `{field.name}`", field.at)
        return fields

    def known_types(self, fields: tuple[syntax.Field, ...]) -> None:
        """An unknown type is the first thing to say about a record."""
        for field in fields:
            if field.type not in (*ELEMENTS, "bool", *VECTORS, *self.structs):
                raise self.error(f"unknown type `{field.type}`", field.at)

    def fields_of(self, name: str, at: Position) -> dict[str, str]:
        """The fields of a record that is a value, with their types."""
        if name in self.fields:
            return self.fields[name]
        fields = self.struct(name, at)
        self.placing.append(name)
        for field in fields:
            if field.lengths or field.type in syntax.SMALL:
                what = f"the array `{field.name}`"
                if not field.lengths:
                    what = f"`{field.name}`, and a {field.type} is no value"
                raise self.error(f"a `{name}` stays in memory, because it has {what}", at)
            if field.type not in (*syntax.TYPES, "bool", *VECTORS):
                self.fields_of(field.type, field.at)
        self.placing.pop()
        self.fields[name] = {field.name: field.type for field in fields}
        return self.fields[name]

    def variable(self, name: str, type_: str, uniform: bool, at: Position) -> Local:
        """A variable without a value. That of a record has one for each field."""
        if in_memory(type_) or type_ in (*syntax.TYPES, "bool", *VECTORS, "void"):
            return Local.new(name, type_, uniform)
        fields = self.fields_of(type_, at).items()
        parts = tuple(self.variable(f"{name}.{f}", kind, uniform, at) for f, kind in fields)
        return Local(name, type_, uniform, parts=parts)

    def field_number(self, type_: str, node: syntax.Elements) -> int:
        fields = list(self.fields_of(type_, node.at))
        if node.name not in fields:
            raise self.no_field(type_, node, fields)
        return fields.index(node.name)

    def no_field(self, type_: str, node: syntax.Elements, fields: list[str]) -> CompileError:
        known = ", ".join(fields)
        return self.error(f"a `{type_}` has no field `{node.name}`, but: {known}", node.at)

    def take_a_field(self, value: Fields) -> str:
        return f"take a field, such as .{next(iter(self.fields[value.type]))}"

    def record(self, name: str, at: Position) -> Record:
        """The places of the fields. Each is at a multiple of its own size, as in C."""
        if name in self.records:
            return self.records[name]
        written = self.struct(name, at)
        self.placing.append(name)
        fields, end, most = {}, 0, 1
        for field in written:
            if field.type in ("bool", *VECTORS):
                self.known_types(written)
                what = f"`{field.name}`, and a {field.type} has no place there"
                raise self.error(f"a `{name}` cannot be in memory, because it has {what}", at)
            size, align = self.size(field.type, field.at)
            lengths = tuple(self.constant_length(n, field.at) for n in field.lengths)
            offset = -(-end // align) * align
            fields[field.name] = offset, field.type, lengths, field.image
            end, most = offset + size * int(prod(lengths)), max(most, align)
        self.placing.pop()
        self.records[name] = Record(fields, -(-end // most) * most, most)
        return self.records[name]

    def size(self, element: str, at: Position) -> tuple[int, int]:
        """The size of an element or a record in bytes, and what its address is a multiple of."""
        if element in ELEMENTS:
            return (1 << ELEMENTS[element][1],) * 2
        record = self.record(element, at)
        return record.size, record.align

    def constant_length(self, node: syntax.Expression | None, at: Position) -> Fraction:
        """A length outside of functions, where only constants have a name."""
        outer, self.names = self.names, []
        constant = syntax.Constant(at, None, "a length", node) if node else None
        value = constant and self.checked_length(self.constant(constant), node.at)
        self.names = outer
        if value is None:
            raise self.error("the size must be a constant integer above 0", at)
        return value

    def field(self, record: Buffer, node: syntax.Elements) -> Buffer:
        fields = self.record(record.element, node.at).fields
        if node.name not in fields:
            raise self.no_field(record.element, node, list(fields))
        offset, element, lengths, image = fields[node.name]
        size, _ = self.size(record.element, node.at)
        outer = record.outer
        if isinstance(record.row, Fraction):
            offset += int(record.row) * size
        elif record.row is not None:
            outer += ((record.row, size),)
        return replace(
            record,
            element=element,
            offset=record.offset + offset,
            lengths=lengths,
            row=None,
            outer=outer,
            image=image,
        )

    def part_of(self, place: Buffer) -> str:
        """What to write in place of a whole array or record."""
        if place.image:
            return f"take an element, such as [{POSITION}(x, y)]"
        if place.lengths:
            more = place.row is not None or len(place.lengths) > 1
            return "take an element, such as " + ("[y, x]" if more else "[0]")
        return f"take a field, such as .{next(iter(self.records[place.element].fields))}"

    # Arrays -------------------------------------------------------------------------------------

    def place(self, node: syntax.Expression) -> Buffer | None:
        """What an expression names in memory, if it does. It is not read."""
        if isinstance(node, syntax.Index):
            return self.row(node)
        if isinstance(node, syntax.Elements):
            value = self.anything(node.value)
            if isinstance(value, Buffer) and not value.lengths:
                return self.field(value, node)
        return None

    def value_at(self, place: Buffer, at: Position) -> "Value | Buffer":
        """Reads an element. An array, a row and a record stay places."""
        if place.lengths or place.element not in ELEMENTS:
            return place
        return self.load(self.address(place, at), at)

    def table_row(self, table: Table, node: syntax.Index) -> Value | Vector | Fields:
        """A row of a table. In code that never runs, any row will do."""
        index, at = self.expression(node.index), node.index.at
        self.in_table(index, table, at)
        number = self.typed(index, "i32", at, "a row") if isinstance(index, Exact) else index
        if number.type not in INTEGERS:
            raise self.error(f"a row must be u32 or i32, not {number.type}", at)
        if not self.runs:
            return table.values[0]
        if number.op != "CONST":
            message = (
                "the row of a table must be known when the program is compiled: a constant, or "
            )
            message += "the counter of a loop with constant limits. An array of the host takes any"
            raise self.unknown(message, at)
        n = int(known_number(number))
        self.in_table(Fraction(n), table, at)
        return table.values[n]

    def in_table(self, index: Result, table: Table, at: Position) -> None:
        """A loop around may show that a wrong row is never read, so it is written out to see."""
        try:
            self.inside(index, Fraction(len(table.values)), at)
        except CompileError as e:
            raise self.unknown(e.message, at) from None

    def unknown(self, message: str, at: Position) -> Unknown:
        return Unknown(message, at, tuple(self.calls))

    def row(self, node: syntax.Index, array: Result | None = None) -> Buffer:
        """What `array[index]` names. Without lengths it is an element, whose number is `row`."""
        array = array or self.anything(node.array)
        if isinstance(array, Table):
            raise self.error("a table is constant and cannot be changed", node.at)
        if not isinstance(array, Buffer):
            raise self.error("only an array has elements in [ ]", node.at)
        if not array.lengths:
            raise self.error(f"one record has no elements in [ ]; {self.part_of(array)}", node.at)
        index = self.expression(node.index)
        if array.image:
            if not isinstance(index, Vector) or index.type != POSITION:
                message = f"this array takes a position, such as [{POSITION}(x, y)]"
                raise self.error(message, node.index.at)
            self.graph.at = node.at
            for value, length in zip(index.written, reversed(array.lengths), strict=False):
                self.inside(value, length, node.index.at)
            x, y = index.values
            element = self.flat(y, array.lengths[1], x, node.at)
            return replace(array, lengths=(), row=element, image=False)
        self.inside(index, array.lengths[0], node.index.at)
        if isinstance(index, Exact):
            value = self.typed(index, "i32", node.index.at, "an index")
            index = index if isinstance(index, Fraction) else value
        elif index.type not in INTEGERS:
            raise self.error(f"an index must be u32 or i32, not {index.type}", node.index.at)
        self.graph.at = node.at
        if array.row is not None:
            index = self.flat(array.row, array.lengths[0], index, node.at)
        return replace(array, lengths=array.lengths[1:], row=index)

    def inside(self, index: Result, length: Value | Fraction | None, at: Position) -> None:
        """Check an index that is a number or a constant without a type.

        One with a type looks like the counter of a loop that is written out. That may be outside
        of the array in code that never runs, such as `if (n > 0) a[n - 1]`.
        """
        if isinstance(index, Either):
            self.inside(index.first, length, at)
            self.inside(index.second, length, at)
        if not isinstance(index, Fraction):
            return
        if index < 0:
            raise self.error(f"the index {show(index)} is in front of the array", at)
        if isinstance(length, Fraction) and index >= length:
            raise self.error(f"the index {show(index)} is too large: the length is {length}", at)

    def flat(
        self, row: Value | Fraction, length: Value | Fraction, index: Value | Fraction, at: Position
    ) -> Value | Fraction:
        """`row * length + index`, in the type of the first of them that is not constant."""
        start = row * length if isinstance(row, Fraction) and isinstance(length, Fraction) else None
        if start is not None and isinstance(index, Fraction):
            return start + index
        if start == 0:
            return index
        type_ = next(v.type for v in (row, index, length) if isinstance(v, Value))
        g, first = self.graph, len(self.graph.block.items)

        def same(v: Value | Fraction) -> Value:
            return self.typed(v, type_, at) if isinstance(v, Fraction) else g.bits(v, type_)

        product = same(start) if start is not None else g.binary("MUL", same(row), same(length))
        flags = (product.op == "MUL" and type_ != "u32", False)
        found = g.binary("ADD", product, same(index), flags)
        self.for_rows |= {id(v): v for v in g.block.items[first:]}
        return found

    def address(self, element: Buffer, at: Position) -> tuple[Buffer, Value]:
        """The array and the distance of the element from its start, in bytes."""
        if element.lengths or element.element not in ELEMENTS:
            what = "row" if element.lengths else "record"
            part = self.part_of(element).replace(",", " of it,", 1)
            raise self.error(f"this is a whole {what}; {part}", at)
        g, shift = self.graph, ELEMENTS[element.element][1]
        g.at, index = at, element.row
        for number, size in reversed(element.outer):  # each size is a multiple of the element's
            index = self.flat(number, Fraction(size >> shift), index or Fraction(0), at)
        if index is None or isinstance(index, Fraction):
            index = self.typed(index or Fraction(0), "i32", at)
        return element, g.binary("SHL", g.bits(index, "u32"), g.constant("u32", shift))

    def length(self, array: Buffer, at: Position) -> Result:
        if array.image:
            raise self.error("an array of positions has a width and a height, no length", at)
        if array.lengths[0] is None:
            raise self.error("nothing says how long this array is; write it in its [ ]", at)
        return array.lengths[0]

    def shape(self, p: syntax.Variable, array: Buffer) -> Buffer:
        """The array that a parameter gets, with the lengths that it declares or already has."""
        lengths = []
        for n, (node, known) in enumerate(zip(p.lengths, array.lengths, strict=True)):
            if node is None:
                lengths.append(known)
                continue
            block, value = self.side(node)
            if self.uses_memory(block):
                raise self.error("a length cannot come from memory", node.at)
            self.graph.block.items += block.items
            value = self.checked_length(value, node.at)
            exact = isinstance(value, Fraction) and isinstance(known, Fraction)
            # The length of a row decides where its elements are, so there it must be the same one.
            strict = n > 0 or array.row is not None
            if known is not None and (exact or strict) and not _same_length(value, known):
                wanted = f"{value}" if isinstance(value, Fraction) else "that it declares"
                found = f"{known}" if isinstance(known, Fraction) else "another one"
                what = "the rows of this array have" if n and not p.image else "this array has"
                kind = ("width" if n else "height") if p.image else "length"
                raise self.error(
                    f"`{p.name}` needs the {kind} {wanted}, but {what} {found}", node.at
                )
            lengths.append(value)
        if array.whole and len(self.stack) == 1:  # a kernel says how long the array really is
            array.whole.lengths = tuple(
                copied(n) if isinstance(n, Value) else n and int(n) for n in lengths
            )
        return replace(array, lengths=tuple(lengths))

    def checked_length(self, value: Result, at: Position) -> Value | Fraction:
        if isinstance(value, Value) and value.op == "CONST" and value.type in INTEGERS:
            value = Fraction(value.imm)
        if isinstance(value, Fraction):
            if value.denominator != 1 or value <= 0:
                raise self.error("a length must be an integer above 0", at)
            return value
        if not isinstance(value, Value) or value.type not in INTEGERS:
            raise self.error("a length must be u32 or i32", at)
        return value

    def memory(self, op: str, type_: str, place: tuple[Buffer, Value], *data: Value) -> Value:
        buffer, offset = place
        format = "u32" if op == "ATOM_ADD" else ELEMENTS[buffer.element][0]
        if op == "ST":
            format = format.replace("i", "u")
        mods = (format, {"global": "glob", "shared": "lds"}[buffer.space])
        args = (buffer.base, offset, *data)
        value = self.graph.value(op, type_, *args, mods=mods, imm=buffer.offset)
        value.array = buffer.whole
        return value

    def load(self, place: tuple[Buffer, Value], at: Position) -> Value:
        self.graph.at = at
        type_ = ELEMENTS[place[0].element][2]
        return self.memory("LD", type_, place)

    def store(self, node: syntax.Store) -> None:
        if isinstance(node.target, syntax.Elements) and node.target.name == "length":
            if isinstance(array := self.anything(node.target.value), Buffer) and array.lengths:
                raise self.error("the length of an array cannot be changed", node.target.at)
        if (target := self.place(node.target)) is None:
            raise self.error("only an element or a field can be changed here", node.target.at)
        place = self.address(target, node.target.at)
        type_ = ELEMENTS[place[0].element][2]
        value = self.expression(node.value, "" if node.op else type_)
        if node.op:
            both = Binary(node.at, node.op, node.target, node.value)
            value = self.combine(both, self.load(place, node.at), value)
        value = self.typed(value, type_, node.value.at, "this element")
        self.graph.at = node.at
        self.memory("ST", "none", place, value)

    def atomic_add(self, node: Call) -> Value:
        """`atomic_add(array[index], value)` gives the old value."""
        self.count(node, 2)
        target, addend = node.arguments
        if (found := self.place(target)) is None:
            raise self.error("the first value must be an element, such as a[i]", target.at)
        place = self.address(found, target.at)
        element = place[0].element
        if element not in INTEGERS:
            raise self.error(f"`atomic_add` needs u32 or i32 elements, not {element}", target.at)
        value = self.typed(self.expression(addend, element), element, addend.at)
        self.graph.at = node.at
        old = self.memory("ATOM_ADD", "u32", place, self.graph.bits(value, "u32"))
        return self.graph.bits(old, element)

    def launch(self, node: syntax.Launch) -> None:
        """Hand a launch to the command processor (ISA-077). Its number is its place in the file."""
        if self.functions[self.stack[0]].role == "pixel":
            raise self.error("a pixel shader cannot launch a kernel, only another kernel", node.at)
        kernels = [f.name for f in self.functions.values() if f.role == "kernel"]
        if node.kernel not in kernels:
            known = ", ".join(kernels) or "none"
            raise self.error(f"this file has no kernel `{node.kernel}`, but: {known}", node.at)
        width, height = (
            self.grid_side(side, what)
            for side, what in zip(node.grid, ("width", "height"), strict=True)
        )
        address = self.arguments_at(node)
        g = self.graph
        g.at = node.at
        # What is known goes into the instruction as far as it fits there.
        known, unknown = kernels.index(node.kernel), []
        for side, shift in ((width, 8), (height, 20)):
            if side.op == "CONST":
                known += side.imm << shift
            else:
                unknown.append(g.binary("SHL", g.bits(side, "u32"), g.constant("u32", shift)))
        small = known if len(unknown) == 2 else known & 0x7FFF
        parts = [*unknown, g.constant("u32", known - small), g.constant("u32", 0)][:2]
        g.value("LAUNCH", "none", *parts, address, mods=(node.kernel,), imm=small)

    def grid_side(self, node: syntax.Expression, what: str) -> Value:
        value = self.expression(node)
        if isinstance(value, Exact):
            value = self.typed(value, "i32", node.at, f"the {what} of a grid")
        if not isinstance(value, Value) or value.type not in INTEGERS:
            raise self.error(f"the {what} of a grid must be u32 or i32", node.at)
        if value.op == "CONST" and not 0 <= known_number(value) <= LONGEST:
            raise self.error(f"the {what} of a grid is 0 to {LONGEST} workgroups", node.at)
        message = f"the {what} of a grid must be the same for all threads, but this is varying"
        self.promises.append(Promise(value, self.error(message, node.at)))
        return value

    def arguments_at(self, node: syntax.Launch) -> Value:
        """The address of the record with the arguments, whose fields must be what a kernel gets."""
        at, kernel = node.record.at, self.functions[node.kernel]
        place = self.place(node.record) or self.anything(node.record)
        whole = isinstance(place, Buffer) and not place.lengths and place.element not in ELEMENTS
        if not whole or place.space != "global":
            message = "the arguments of a launch are a record in `global` memory, such as passes[n]"
            raise self.error(message, at)
        words = self.words_of(place.element, place.element, at)
        if len(words) != len(kernel.parameters):
            wanted, found = len(kernel.parameters), len(words)
            message = f"`{kernel.name}` needs {wanted} words, but `{place.element}` has {found}"
            raise self.error(message, at)
        for parameter, (field, type_) in zip(kernel.parameters, words, strict=True):
            array = in_memory(parameter.type)
            wanted = "u32" if array or parameter.type in ("bool", "f16") else parameter.type
            if type_ != wanted:
                what = "the address of an array" if array else f"a {parameter.type}"
                message = f"`{parameter.name}` of `{kernel.name}` is {what}, so `{field}` must be"
                raise self.error(f"{message} {wanted}, not {type_}", at)
        address = self.start_of(place, at)
        message = "all threads of a launch must name the same record, but this one is varying"
        self.promises.append(Promise(address, self.error(message, at)))
        return address

    def start_of(self, place: Buffer, at: Position) -> Value:
        """The address of a whole array or record, or of an element."""
        offset, outer = place.offset, place.outer
        if place.row is not None:
            size, _ = self.size(place.element, at)
            if isinstance(place.row, Fraction):
                offset += int(place.row) * size
            else:
                outer += ((place.row, size),)
        # `address` counts in elements, so take the largest whose size divides every distance.
        unit = next(
            name
            for name in ("u32", "u16", "u8")
            if all(size % (1 << ELEMENTS[name][1]) == 0 for _, size in outer)
        )
        first = replace(place, element=unit, lengths=(), image=False, row=None, outer=outer)
        _, distance = self.address(first, at)
        g = self.graph
        g.at = at
        address = g.binary("ADD", place.base, distance)
        return g.binary("ADD", address, g.constant("u32", offset))

    def address_of(self, node: Call) -> Value:
        """`address(place)`: what the record of a launch needs for a parameter that is an array."""
        self.count(node, 1)
        (argument,) = node.arguments
        place = self.place(argument) or self.anything(argument)
        if not isinstance(place, Buffer) or place.space != "global":
            message = "only an array, a record or an element in `global` memory has an address"
            raise self.error(message, argument.at)
        if place.row is not None and place.lengths:
            message = "take the address of the whole array, or that of an element"
            raise self.error(message, argument.at)
        return self.start_of(place, argument.at)

    def words_of(self, record: str, path: str, at: Position) -> list[tuple[str, str]]:
        """The name and the type of each word of a record in memory."""
        found = []
        for name, (_, element, lengths, _) in self.record(record, at).fields.items():
            here = f"{path}.{name}"
            if element not in ELEMENTS:
                part = self.words_of(element, here, at)
            elif ELEMENTS[element][1] != 2:
                message = f"each argument of a launch fills a word, but `{here}` is {element}"
                raise self.error(message, at)
            else:
                part = [(here, element)]
            found += part * int(prod(lengths))
        return found

    def array(self, node: syntax.Array) -> None:
        if len(self.stack) != 1 or self.functions[self.stack[0]].role != "kernel":
            raise self.error("a shared array must be declared in a kernel function", node.at)
        if node.name in self.names[-1]:
            raise self.error(f"there already is a `{node.name}`", node.at)
        lengths = []
        for length in node.lengths:
            value = length and self.checked_length(self.expression(length), length.at)
            if not isinstance(value, Fraction):
                at = length.at if length else node.at
                raise self.error("the size must be a constant integer above 0", at)
            lengths.append(value)
        base = self.graph.constant("u32", 0)
        size, start = self.size(node.element, node.at)[0], self.shared_bytes
        whole = Array(node.name, size, tuple(map(int, lengths)), start=start)
        buffer = Buffer(
            "shared", node.element, base, start, tuple(lengths), image=node.image, whole=whole
        )
        self.shared_bytes += int(prod(lengths)) * size + 3 & ~3
        self.names[-1][node.name] = Local(node.name, buffer.type, False, buffer)

    def select(self, condition: Value, a: Value, b: Value) -> Value:
        if condition.op == "CONST":
            return a if condition.imm else b
        if a.type == "bool":
            g = self.graph
            first = g.logic("and", condition, a)
            return g.logic("or", first, g.logic("and", g.opposite(condition), b))
        return self.graph.value("SEL", a.type, a, b, condition, mods=(machine(a.type),))

    def read(self, node: Name) -> Result:
        if local := self.find(node.name):
            if self.finding and not local.constant:
                message = f"`{self.finding[-1]}` is constant, but `{node.name}` is a variable"
                raise self.error(message, node.at)
            self.need_value(local, node.at, node.name if local.type in VECTORS else "")
            return local.whole
        if node.name in self.source_constants:
            return self.source_constant(node.name)
        if node.name in self.built_in:
            return self.built_in[node.name]
        raise self.error(f"unknown name `{node.name}`", node.at)

    def elements(self, node: syntax.Elements) -> Result:
        """Of a vector. Also a field of a record, or the length of an array."""
        local = None if self.finding else self.part(node.value)
        if local and local.parts:  # the other parts may have no value yet
            parts = self.parts(local, node)
            for part in parts:
                self.need_value(part, node.at)
            values = [part.whole for part in parts]
        else:
            whole = self.anything(node.value)
            if isinstance(whole, Buffer) and not whole.lengths:
                return self.value_at(self.field(whole, node), node.at)
            if isinstance(whole, Fields):
                return whole.values[self.field_number(whole.type, node)]
            if isinstance(whole, Table):
                if node.name == "length":
                    return Fraction(len(whole.values))
                raise self.error(f"a table has no `.{node.name}`; take a row, such as [0]", node.at)
            if node.name == "length":
                if isinstance(whole, Buffer):
                    return self.length(whole, node.at)
                message = "only an array has a length; that of a vector is length(a)"
                raise self.error(message, node.at)
            if isinstance(whole, Buffer):
                message = f"an array has no `.{node.name}`; {self.part_of(whole)}"
                raise self.error(message, node.at)
            if not isinstance(whole, Vector):
                raise self.error("only a vector has elements", node.at)
            self.count_elements(node, whole.type)
            values = [whole.values[n] for n in node.which]
        if len(values) > 2 and values[0].type == "i32":
            raise self.error(f"an {POSITION} has only 2 elements", node.at)
        return values[0] if len(values) == 1 else Vector(tuple(values))

    def need_value(self, local: Local, at: Position, name: str = "") -> None:
        for part in local.single:
            if part.value is None:
                raise self.error(f"`{name or part.name}` has no value yet on some way here", at)

    def part(self, node: syntax.Expression) -> Local | None:
        """The variable that an expression names, or the one part of it."""
        if isinstance(node, Name):
            return self.find(node.name)
        if isinstance(node, syntax.Elements):
            local = self.part(node.value)
            if local and local.parts and len(parts := self.parts(local, node)) == 1:
                return parts[0]
        return None

    def parts(self, local: Local, node: syntax.Elements) -> list[Local]:
        """What `node` names in a vector or a record."""
        if local.type not in VECTORS:
            return [local.parts[self.field_number(local.type, node)]]
        self.count_elements(node, local.type)
        return [local.parts[n] for n in node.which]

    def count_elements(self, node: syntax.Elements, type_: str) -> None:
        if not node.which:
            message = f"`.{node.name}` are no elements; write such as .x, .xy or .rgb"
            raise self.error(message, node.at)
        if max(node.which) >= VECTORS[type_]:
            article = "an" if type_ == POSITION else "a"
            message = f"{article} {type_} has only {VECTORS[type_]} elements"
            raise self.error(message, node.at)

    def unary(self, node: Unary) -> Result:
        inner = node.value
        if node.op == "!":
            return self.graph.opposite(self.condition(inner))
        if node.op == "-" and isinstance(inner, Number) and inner.type:
            # The sign counts for the range: -128_q24 is legal and 128_q24 is not.
            self.graph.at = node.at
            return self.graph.constant(
                inner.type, self.literal_bits(-inner.value, inner.type, node.at)
            )
        value = self.expression(inner)
        self.graph.at = node.at
        if isinstance(value, Fields) or isinstance(value, Value) and value.type == "bool":
            raise self.error(f"`{node.op}` needs a number, not {value.type}", node.at)
        if node.op == "+":
            return value
        if node.op == "~":
            value = self.need_type(value, node.at)
            if value.type not in INTEGERS:
                raise self.error(f"`~` needs an integer, not {value.type}", node.at)
            return self.graph.binary("XOR", value, self.graph.constant(value.type, 0xFFFFFFFF))
        if isinstance(value, Exact):
            return -value
        if isinstance(value, Vector):
            return Vector(tuple(self.negated(v, node.at) for v in value.values))
        return self.negated(value, node.at)

    def negated(self, value: Value, at: Position) -> Value:
        if value.type == "u32":
            raise self.error("a u32 has no negative values; convert it with i32(...)", at)
        return self.graph.binary("SUB", self.graph.constant(value.type, 0), value)

    def operator(self, node: Binary) -> Result:
        op, at = node.op, node.at
        if op in ("&&", "||"):
            a = self.condition(node.left)
            block, b = self.side(node.right, runs=may_be(a, op == "&&"))
            b = self.typed(b, "bool", node.right.at, "a condition")
            self.graph.at = at
            if self.uses_memory(block):
                known = Block(), self.graph.constant("bool", op == "||")
                sides = (known, (block, b)) if op == "||" else ((block, b), known)
                return self.branch(a, *sides, at)
            self.graph.block.items += block.items
            return self.graph.logic("and" if op == "&&" else "or", a, b)
        left, right = self.expression(node.left), self.expression(node.right)
        self.graph.at = at
        if op in COMPARE:
            return self.compare(op, left, right, at)
        return self.combine(node, left, right)

    def combine(self, node: Binary, left: Result, right: Result) -> Result:
        op, at = node.op, node.at
        for side in (left, right):
            if isinstance(side, Fields) or isinstance(side, Value) and side.type == "bool":
                raise self.error(f"`{op}` needs numbers, not {side.type}", at)
        if isinstance(left, Vector) or isinstance(right, Vector):
            kind = (left if isinstance(left, Vector) else right).type
            if op not in "+-*/" and kind != POSITION:
                raise self.error(f"`{op}` needs integers, not {kind}", at)
            pairs = self.each(op, [left, right], at)
            return Vector(tuple(self.arithmetic(node, *both) for both in pairs))
        return self.arithmetic(node, left, right)

    def each(self, what: str, values: list[Result], at: Position) -> list[list[Result]]:
        """The values for each element. What is no vector is the same for all of them."""
        counts = sorted({len(v.values) for v in values if isinstance(v, Vector)})
        if len(counts) > 1:
            raise self.error(f"`{what}` cannot mix vec{counts[0]} and vec{counts[1]}", at)
        return [
            [v.values[n] if isinstance(v, Vector) else v for v in values] for n in range(counts[0])
        ]

    def arithmetic(self, node: Binary, left: Result, right: Result) -> Result:
        op, at = node.op, node.at
        if isinstance(left, Fraction) and isinstance(right, Fraction):
            return self.exact(op, left, right, at)
        if op == "*":
            return self.product(left, right, at)
        if op in ("<<", ">>"):
            left = self.need_type(left, node.left.at)
            if isinstance(right, Exact):
                right = self.typed(right, "u32", node.right.at)
            for side in (left, right):
                if side.type not in INTEGERS:
                    raise self.error(f"`{op}` needs integers, not {side.type}", at)
            return self.graph.binary(ALU[op], left, right)
        left, right = self.pair(op, left, right, at)
        if op in "+-":
            products = (is_product(node.left, left), is_product(node.right, right))
            return self.graph.binary(ALU[op], left, right, products)
        if op in "/%":
            return self.divide(op, left, right, at)
        if left.type not in INTEGERS:
            raise self.error(f"`{op}` needs integers, not {left.type}", at)
        return self.graph.binary(ALU[op], left, right)

    def compare(self, op: str, a: Result, b: Result, at: Position) -> Value:
        form = COMPARE[op]
        if isinstance(a, Fraction) and isinstance(b, Fraction):
            holds = {"eq": a == b, "ne": a != b, "lt": a < b, "le": a <= b}
            holds |= {"gt": a > b, "ge": a >= b}
            return self.graph.constant("bool", holds[form])
        a, b = self.pair(op, a, b, at)
        if isinstance(a, Vector):
            raise self.error(f"`{op}` needs numbers, not {a.type}; compare the elements", at)
        if isinstance(a, Fields):
            raise self.error(f"`{op}` needs numbers, not {a.type}; compare the fields", at)
        if a.type != "bool":
            return self.graph.compare(form, a, b)
        if form not in ("eq", "ne"):
            raise self.error(f"`{op}` needs numbers, not bool", at)
        differ = self.graph.logic("xor", a, b)
        return differ if form == "ne" else self.graph.opposite(differ)

    def exact(self, op: str, a: Fraction, b: Fraction, at: Position) -> Fraction:
        """Constants without a type are exact, so 1 / 3 is a third."""
        if op in "+-*":
            return {"+": a + b, "-": a - b, "*": a * b}[op]
        if op in "/%" and not b:
            raise self.error("division by 0", at)
        if op == "/":
            return a / b
        if a.denominator != 1 or b.denominator != 1:
            raise self.error(f"`{op}` needs integers", at)
        x, y = int(a), int(b)
        if op in ("<<", ">>"):
            if not 0 <= y < 32:
                raise self.error("a shift must be from 0 to 31", at)
            return Fraction(x << y if op == "<<" else x >> y)
        if op == "%":
            if x < 0 or y < 0:
                raise self.error("`%` needs positive integers", at)
            return Fraction(x % y)
        return Fraction({"&": x & y, "|": x | y, "^": x ^ y}[op])

    def product(self, a: Result, b: Result, at: Position) -> Value:
        if isinstance(a, Value) and isinstance(b, Value) and a.type != b.type:
            types = {a.type, b.type}
            if "i32" in types and "u32" not in types and types <= FRACTIONS.keys():
                return self.multiply(a, b, (types - {"i32"}).pop())
            if "u32" not in types and types <= FRACTIONS.keys():
                raise self.error(
                    f"`*` cannot tell the type of the result of {a.type} and {b.type}; "
                    f"write {a.type}.mul.rnd(...) or {b.type}.mul.rnd(...)",
                    at,
                )
        a, b = self.pair("*", a, b, at)
        return self.multiply(a, b, a.type)

    def multiply(self, a: Value, b: Value, type_: str) -> Value:
        if type_ in INTEGERS:
            return self.graph.binary("MUL", a, b)
        if type_ == "f16" or self.graph.fast:
            for x, y in ((a, b), (b, a)):
                one = f16.ONE if y.type == "f16" else 1 << FRACTIONS[y.type]
                if y.op == "CONST" and y.imm == one and x.type == type_:
                    return x
        return self.multiply_add(a, b, self.graph.constant(type_, 0))

    def multiply_add(self, a: Value, b: Value, c: Value) -> Value:
        """`a * b + c`. For fixed-point it equals the rounded product plus `c`, bit for bit."""
        if c.type == "f16":
            return self.graph.value("FMA", "f16", a, b, c, mods=("f16",))
        shift = FRACTIONS[a.type] + FRACTIONS[b.type] - FRACTIONS[c.type]
        mods = (machine(c.type), *(["rnd"] if shift else []))
        return self.graph.value("FMA", c.type, a, b, c, mods=mods, imm=shift)

    def divide(self, op: str, a: Value, b: Value, at: Position) -> Value:
        if op == "/" and a.type == "f16":
            inverse = self.graph.sfu("rcp", b)
            if a.op == "CONST" and a.imm == f16.ONE:
                return inverse
            return self.multiply(a, inverse, "f16")
        if op == "%" and (a.type != "u32" or b.op != "CONST" or b.imm & b.imm - 1):
            hint = {"f16": "write a - b * floor(a / b)", "u32": "write a - a / b * b"}.get(
                a.type, "convert it to u32"
            )
            raise self.error(f"`%` works only for u32 by a power of 2; {hint}", at)
        if a.type != "u32" or b.op != "CONST":
            hint = " or >> for a power of 2" if a.type in INTEGERS else ""
            raise self.error(
                "there is no divider: `/` works for f16 and for u32 by a constant. "
                f"Use a * with the inverse{hint}",
                at,
            )
        n = b.imm
        if not n:
            raise self.error("division by 0", at)
        if n & n - 1 == 0:
            if op == "%":
                return self.graph.binary("AND", a, self.graph.constant("u32", n - 1))
            return self.graph.binary("SHR", a, self.graph.constant("u32", n.bit_length() - 1))
        return self.divide_by(a, n)

    def divide_by(self, a: Value, n: int) -> Value:
        """Multiply by a rounded inverse with 33 bits, whose highest bit is added by hand."""
        g, extra = self.graph, n.bit_length()
        for shift in range(extra + 1):
            factor = -(-(1 << 32 + shift) // n)
            # Exact for all 32-bit numbers if the error of the factor is small enough.
            if factor < 1 << 32 and factor * n - (1 << 32 + shift) <= 1 << shift:
                high = g.high(a, g.constant("u32", factor))
                return g.binary("SHR", high, g.constant("u32", shift)) if shift else high
        factor = -(-(1 << 32 + extra) // n) - (1 << 32)
        high = g.high(a, g.constant("u32", factor))
        half = g.binary("SHR", g.binary("SUB", a, high), g.constant("u32", 1))
        return g.binary("SHR", g.binary("ADD", half, high), g.constant("u32", extra - 1))

    # Calls --------------------------------------------------------------------------------------

    def call(self, node: Call) -> Result:
        if node.name in syntax.TYPES:
            return self.type_call(node)
        if node.name in VECTORS:
            return self.vector(node)
        if self.finding and node.name not in BUILT_IN:
            message = f"`{self.finding[-1]}` is constant, so it cannot call `{node.name}`"
            raise self.error(message, node.at)
        if node.name == "atomic_add":
            return self.atomic_add(node)
        if node.name == "address" and node.name not in self.functions:
            return self.address_of(node)
        if node.name == "barrier":
            self.count(node, 0)
            if self.functions[self.stack[0]].role == "pixel":
                raise self.error("a pixel shader cannot use `barrier`, only a kernel", node.at)
            self.graph.at = node.at
            self.graph.value("BAR", "none")
            return None
        if node.suffixes:
            raise self.error(f"`{node.name}` has no .{node.suffixes[0]}", node.at)
        if built_in := BUILT_IN.get(node.name):
            count, function = built_in
            self.count(node, count)
            values = self.numbers(node)
            self.graph.at = node.at
            if node.name in WHOLE:
                return function(self, node, values)
            if not any(isinstance(v, Vector) for v in values):
                return function(self, node, values)
            each = self.each(node.name, values, node.at)
            return Vector(tuple(function(self, node, one) for one in each))
        if node.name not in self.functions:
            raise self.error(f"unknown function `{node.name}`", node.at)
        function = self.functions[node.name]
        self.count(node, len(function.parameters))
        values = [
            self.anything(a) if in_memory(p.type) else self.expression(a, p.type)
            for a, p in zip(node.arguments, function.parameters, strict=True)
        ]
        self.calls.append(node.at)
        try:
            return self.inline(function, values, [a.at for a in node.arguments])
        finally:
            self.calls.pop()

    def vector(self, node: Call) -> Vector:
        """`vec3(a, b, c)`, `vec3(a.xy, b)`, or `vec3(a)` with the same number three times."""
        count, values, written = VECTORS[node.name], [], []
        type_ = "i32" if node.name == POSITION else "f16"
        for argument in node.arguments:
            value = self.expression(argument)
            if isinstance(value, Vector):
                values += [self.typed(v, type_, argument.at) for v in value.values]
                written += value.written or value.values
            else:
                written.append(value)
                values.append(self.typed(value, type_, argument.at))
        if len(values) == 1 and len(node.arguments) == 1:
            values, written = values * count, written * count
        if len(values) != count:
            raise self.error(f"{node.name} needs {count} numbers, not {len(values)}", node.at)
        return Vector(tuple(values), tuple(written))

    def numbers(self, node: Call) -> list[Result]:
        """The arguments of a function that takes no bool."""
        values = [self.expression(a) for a in node.arguments]
        for value, argument in zip(values, node.arguments, strict=True):
            if isinstance(value, Value) and value.type == "bool":
                message = f"`{node.name}` needs a number, not bool; write if (a) 1 else 0"
                raise self.error(message, argument.at)
            if isinstance(value, Fields):
                message = f"`{node.name}` needs a number, not {value.type}"
                raise self.error(f"{message}; {self.take_a_field(value)}", argument.at)
        return values

    def count(self, node: Call, count: int) -> None:
        if len(node.arguments) != count:
            what = "value" if count == 1 else "values"
            raise self.error(
                f"`{node.name}` takes {count} {what}, not {len(node.arguments)}", node.at
            )

    def inline(
        self, function: Function, values: list[Result], at: list[Position]
    ) -> Value | Vector | Fields | None:
        if function.name in self.stack or len(self.stack) > MAX_DEPTH:
            raise self.error(f"`{function.name}` calls itself, but there is no stack", function.at)
        self.used.add(function.name)
        names: dict[str, Local] = {}
        for p, value, place in zip(function.parameters, values, at, strict=True):
            if p.name in names:
                raise self.error(f"there already is a `{p.name}`", p.at)
            if in_memory(p.type):
                self.size(p.type.split()[1], p.at)  # a record must exist
            names[p.name] = self.variable(p.name, p.type, p.uniform, p.at)
            value = self.typed(value, p.type, place, f"`{p.name}`")
            if p.constant:
                if not self.runs:
                    value = rebuilt(value, map(self.some_constant, leaves(value)))
                if any(v.op != "CONST" for v in leaves(value)):
                    message = f"`{p.name}` must be known when the program is compiled"
                    raise self.unknown(message, place)
                names[p.name] = Local(p.name, p.type, True, value, constant=True)
                continue
            self.change(names[p.name], value, place)
        result = self.variable("result", function.type, False, function.at)
        outer, self.names = self.names, [{"return": result}, names]  # no name is a keyword
        breaks, self.breaks = self.breaks, []
        self.stack.append(function.name)
        for p in function.parameters:
            if p.lengths:
                names[p.name].value = self.shape(p, names[p.name].value)
        scope = self.open()
        self.returns.append((scope, result))
        self.block(function.body)
        if self.dead is None and function.type != "void":
            raise self.error(f"`{function.name}` must end with `return` on every way", function.at)
        self.close(scope)
        self.returns.pop()
        self.stack.pop()
        self.names, self.breaks = outer, breaks
        if function.type == "void" and self.dead is None:
            return None
        if any(part.value is None for part in result.single):
            raise self.error(f"`{function.name}` never ends", function.at)
        return result.whole

    def change(self, local: Local, value: Value | Vector | Fields, at: Position) -> None:
        if isinstance(value, Vector | Fields):
            for part, element in zip(local.parts, value.values, strict=True):
                self.change(part, element, at)
            return
        if local.uniform:
            message = f"`{local.name}` is uniform, but this value is varying"
            self.promises.append(Promise(value, self.error(message, at)))
        local.value = value

    # Paths --------------------------------------------------------------------------------------

    def state(self) -> State:
        every = [local for names in self.names for local in names.values()]
        return {part: part.value for local in every for part in local.single}

    def restore(self, state: State) -> None:
        for local, value in state.items():
            local.value = value

    def into(self, block: Block) -> Block:
        """New values go into `block` from now on. Returns the block before."""
        old, self.graph.block = self.graph.block, block
        return old

    def join(self, item: If | Scope, exits: list[Exit], before: State) -> None:
        """Go on after `item`, with the values that the exits have. The others are dead."""
        self.dead = None if exits else self.dead or "this"
        for local, old in before.items():
            values = [e.state[local] for e in exits]
            if not values or any(v is None for v in values):
                local.value = None
                continue
            # Lanes may leave a loop in different rounds, so even one value can differ between them.
            again = isinstance(item, Scope) and any(e.loops > self.loops for e in exits)
            first = values[0]
            if all(v is first for v in values) and (not again or first is old or not _moves(first)):
                local.value = first
                continue
            local.value = phi = self.graph.phi(local.type, item)
            phi.rounds = again
            for e, value in zip(exits, values, strict=True):
                e.set.moves.append((phi, value))
            if local.uniform:
                message = f"`{local.name}` is uniform, but lanes may set it differently before this"
                self.promises.append(Promise(phi, self.error(message, self.graph.at)))

    def open(self) -> Open:
        """Start a scope. What follows goes into it."""
        scope = Scope(Block())
        found = Open(scope, self.loops, [], self.graph.block, self.state())
        self.graph.add(scope)
        self.into(scope.body)
        return found

    def leave(self, target: Open, what: str) -> None:
        target.left |= self.runs
        self.runs = False
        target.exits.append(Exit(self.graph.add(Set()), self.state(), self.loops))
        self.graph.add(Leave(target.scope))
        self.dead = what

    def close(self, scope: Open) -> None:
        if self.dead is None:
            scope.exits.append(Exit(self.graph.add(Set()), self.state(), self.loops))
        self.runs |= scope.left
        self.into(scope.outer)
        self.join(scope.scope, scope.exits, scope.before)

    def apart(self, build: Callable[[], None], runs: bool = False) -> None:
        """Check code that never runs. With `runs`, only try what comes again."""
        state, dead, block, before = self.state(), self.dead, Block(), self.runs
        old = self.into(block)
        exits = [len(s.exits) for s in self.opened()]
        self.runs = before and runs
        build()
        self.runs = before
        for s, count in zip(self.opened(), exits, strict=True):
            del s.exits[count:]
        self.into(old)
        self.spare.append(block)
        self.restore(state)
        self.dead = dead

    def opened(self) -> list[Open]:
        return [s for pair in self.breaks for s in pair] + [s for s, _ in self.returns]

    # Statements ---------------------------------------------------------------------------------

    def block(self, block: syntax.Block) -> None:
        self.names.append({})
        for statement in block.statements:
            if self.dead is not None:
                raise self.error(f"nothing runs after `{self.dead}`", statement.at)
            self.statement(statement)
        self.names.pop()

    def statement(self, node: syntax.Statement) -> None:
        with not_too_deep(lambda: node.at):
            self.run_statement(node)

    def run_statement(self, node: syntax.Statement) -> None:
        match node:
            case syntax.Block():
                self.block(node)
            case Return():
                scope, result = self.returns[-1]
                if (node.value is None) != (result.type == "void"):
                    wrong = "needs a value" if node.value is None else "in a void function has none"
                    raise self.error(f"`return` {wrong}", node.at)
                if node.value is None:
                    self.leave(scope, "return")
                    return
                value = self.expression(node.value, result.type)
                self.graph.at = node.at
                value = self.typed(value, result.type, node.value.at, "the result")
                self.change(result, value, node.at)
                self.leave(scope, "return")
            case Assign():
                self.assign(node)
            case syntax.Store():
                self.store(node)
            case syntax.Launch():
                self.launch(node)
            case Call():
                self.anything(node)
            case syntax.Array():
                self.array(node)
            case syntax.Variable():
                self.declare(node)
            case syntax.Constant():
                if node.name in self.names[-1]:
                    raise self.error(f"there already is a `{node.name}`", node.at)
                value = self.constant(node)
                type_ = "" if isinstance(value, Fraction) else value.type
                local = Local(node.name, type_, True, value, constant=True)
                self.names[-1][node.name] = local
            case syntax.Condition():
                self.if_(node)
            case syntax.Repeat():
                self.repeat(node)
            case syntax.Each():
                self.names.append({})
                if node.end is not None:
                    self.repeat(self.over_range(node))
                elif isinstance(array := self.anything(node.start), Table):
                    self.over_table(node, array)
                else:
                    self.repeat(self.over_array(node, array))
                self.names.pop()
            case syntax.Element():
                self.element(node)
            case syntax.Jump():
                if not self.breaks:
                    raise self.error(f"`{node.kind}` is not in a loop", node.at)
                self.leave(self.breaks[-1][node.kind == "continue"], node.kind)

    def if_(self, node: syntax.Condition) -> None:
        """A constant condition is no special case here, so that it changes no error."""
        condition = self.condition(node.condition)
        item, before, exits, dead = If(condition, Block(), Block()), self.state(), [], None
        self.graph.add(item)
        reached, ends = self.runs, []
        for source, block in ((node.then, item.then), (node.other, item.other)):
            old = self.into(block)
            self.restore(before)
            self.runs = reached and may_be(condition, block is item.then)
            self.block(source)
            ends.append(self.runs)
            if self.dead is None:
                exits.append(Exit(self.graph.add(Set()), self.state(), self.loops))
            dead, self.dead = self.dead or dead, None
            self.into(old)
        self.graph.at = node.at
        self.dead, self.runs = dead, any(ends)
        self.join(item, exits, before)

    def over_range(self, node: syntax.Each) -> syntax.Repeat:
        """Declares the counter, and gives the loop to repeat. The limits are computed only here."""
        start, end = self.expression(node.start), self.expression(node.end)
        known = (v.type for v in (start, end) if not isinstance(v, Exact))
        type_ = node.type or next(known, "i32")
        for value, at in ((start, node.start.at), (end, node.end.at)):
            wrong = type_ if type_ not in INTEGERS else getattr(value, "type", type_)
            if wrong not in INTEGERS:
                raise self.error(f"a range counts in i32 or u32, not {wrong}", at)
        if isinstance(start, Fraction) and isinstance(end, Fraction) and start > end:
            dots = "..=" if node.includes_end else "..<"
            message = f"a range only counts up, but this is {show(start)}{dots}{show(end)}"
            raise self.error(message, node.end.at)
        step = Fraction(1)
        if node.step:
            step = self.expression(node.step)
            if isinstance(step, Value) and step.op == "CONST" and step.type in INTEGERS:
                step = Fraction(step.imm)
            if not isinstance(step, Fraction) or step.denominator > 1 or not 0 < step < 1 << 31:
                raise self.error("the step must be a constant integer above 0", node.step.at)
        first = self.typed(start, type_, node.start.at, "the start of the range")
        last = self.typed(end, type_, node.end.at, "the end of the range")
        begin, stop = known_number(first), known_number(last)
        if node.includes_end:
            stop = self.behind(stop, type_, node.end.at)
        return self.counted(node, node.names[0].name, type_, begin, stop, step, node.body)

    def behind(self, last: Value | Fraction, type_: str, at: Position) -> Value | Fraction:
        """The end of a range that includes `last`."""
        if isinstance(last, Value):
            return self.graph.binary("ADD", last, self.graph.constant(type_, 1))
        if last == LARGEST[type_]:
            raise self.error(f"a range cannot include {show(last)}, the largest {type_}", at)
        return last + 1

    def counted(
        self,
        node: syntax.Each,
        name: str,
        type_: str,
        start: Value | Fraction,
        end: Value | Fraction,
        step: Fraction,
        body: syntax.Block,
    ) -> syntax.Repeat:
        """A loop from `start` to `end`. Its shape is that of `while (n < end) { ...; n += step; }`.

        The counter could wrap around if it steps over an end that is close to the largest number.
        If that is not known to be impossible, the distance to the end is tested instead.
        """
        at, largest = node.at, LARGEST[type_]
        if node.share:
            name, start, end, step, body = self.shared_out(
                node, name, type_, start, end, step, body, largest
            )
        first = self.typed(start, type_, at) if isinstance(start, Fraction) else start
        fixed = "counts the rounds of its loop and cannot be changed"
        self.names[-1][name] = Local(name, type_, False, first, fixed=fixed)
        counter, by = Name(at, name), Number(at, step, None)
        limit = self.hidden(at, f"end of {name}", type_, end)
        again = None
        if step > 1 and not (isinstance(end, Fraction) and end - 1 + step <= largest):
            again = Binary(at, ">", self.distance(at, limit, counter), by)
        return syntax.Repeat(
            at,
            Binary(at, "<", counter, limit),
            syntax.Step(at, name, Binary(at, "+", counter, by)),
            body,
            again=again,
        )

    def hidden(self, at: Position, name: str, type_: str, value: Value | Fraction) -> Name:
        """A variable that no kernel can name, because there is a space in it."""
        exact = isinstance(value, Fraction)
        self.names[-1][name] = Local(name, "" if exact else type_, exact, value, constant=exact)
        return Name(at, name)

    def distance(self, at: Position, end: Name, start: Name) -> Call:
        """`end - start` as u32, which is right for any two limits that are in order."""
        return Call(at, "u32", ("bits",), (Binary(at, "-", end, start),))

    def shared_out(
        self,
        node: syntax.Each,
        name: str,
        type_: str,
        start: Value | Fraction,
        end: Value | Fraction,
        step: Fraction,
        body: syntax.Block,
        largest: int,
    ) -> tuple[str, Value | Fraction, Value | Fraction, Fraction, syntax.Block]:
        """The part of a range that belongs to this thread: every `count`th number of it.

        If all threads get equally many and that is known, they count their rounds together.
        """
        if "thread" not in self.built_in:
            raise self.error(f"a pixel shader cannot use `{node.share}`, only a kernel", node.at)
        if self.workgroup is None:
            message = f"`{node.share}` needs the size of the workgroup, such as `kernel(8, 8) void`"
            raise self.error(message, node.at)
        at, (width, height) = node.at, self.workgroup
        number, count = {
            "share": ("thread", width * height),
            "share_x": ("thread_x", width),
            "share_y": ("thread_y", height),
        }[node.share]
        self.graph.at = at
        own = self.graph.bits(self.built_in[number], type_)
        thread, by = self.hidden(at, f"thread of {name}", type_, own), Number(at, step, None)
        exact = isinstance(start, Fraction) and isinstance(end, Fraction)
        rounds = ceil((end - start) / step) if exact else 0
        if rounds and rounds % count == 0:
            turn = f"round of {name}"
            all_before = Binary(at, "*", Number(at, Fraction(count), None), Name(at, turn))
            place: syntax.Expression = Binary(at, "+", thread, all_before)
            place = place if step == 1 else Binary(at, "*", place, by)
            place = Binary(at, "+", Number(at, start, None), place) if start else place
            found = syntax.Element(at, type_, name, place, counts=True)
            together = Fraction(rounds // count)
            return turn, Fraction(0), together, Fraction(1), syntax.Block(at, (found, body))
        if step * count > (1 << 31) - 1:
            raise self.error("this step is too large to share the range", at)
        shift = thread if step == 1 else Binary(at, "*", thread, by)
        begin = self.hidden(at, f"start of {name}", type_, start)
        first: syntax.Expression = Binary(at, "+", begin, shift) if start != 0 else shift
        if not isinstance(start, Fraction) or start + (count - 1) * step > largest:
            # The first number of a thread may be behind the end, and even wrap around.
            typed = self.typed(end, type_, at) if isinstance(end, Fraction) else end
            last = self.hidden(at, f"last of {name}", type_, typed)
            offset = Call(at, "u32", ("bits",), (shift,))
            inside = Binary(at, ">", self.distance(at, last, begin), offset)
            some = Binary(at, "&&", Binary(at, "<", begin, last), inside)
            first = syntax.Choice(at, some, first, last)
        return name, self.need_type(self.expression(first), at), end, step * count, body

    def over_table(self, node: syntax.Each, table: Table) -> None:
        """All rounds, one after the other. The names of the loop are constants."""
        element, number = node.names[-1], node.names[0] if len(node.names) > 1 else None
        if node.share:
            message = f"`{node.share}` cannot divide a table, because all threads run the same code"
            raise self.error(message, node.start.at)
        if number and number.name == element.name:
            raise self.error(f"there already is a `{element.name}`", element.at)
        around = self.open()
        for n, row in enumerate(table.values):
            row = self.typed(row, node.type or table.element, element.at, f"`{element.name}`")
            names = {element.name: Local(element.name, table.element, True, row, constant=True)}
            if number:
                value = self.graph.constant("i32", n)
                names[number.name] = Local(number.name, "i32", True, value, constant=True)
            self.names.append(names)
            self.round(node.body, around)
            self.names.pop()
            if self.dead is not None:
                break
        self.write_down(node.at, n + 1, around)
        self.close(around)

    def write_down(self, at: Position, rounds: int, around: Open) -> None:
        """Remember a loop that was written out, in case that the program is too long."""
        size = sum(isinstance(i, Value) for i in walk(around.scope.body))
        self.written.append(Written(at, rounds, size))

    def round(self, node: syntax.Block, around: Open) -> None:
        """One round of a loop that ends with `around`."""
        body = self.open()
        self.breaks.append((around, body))
        self.block(node)
        self.breaks.pop()
        self.close(body)

    def over_array(self, node: syntax.Each, array: Result | None) -> syntax.Repeat:
        """The same for the elements of an array."""
        at = node.start.at
        if not isinstance(array, Buffer) or not array.lengths:
            raise self.error("a loop needs an array, or a range such as 0..<count", at)
        if array.image:
            raise self.error("this loop needs a list, but the array takes positions", at)
        end, element = self.length(array, at), node.names[-1]
        named = len(node.names) > 1
        name = node.names[0].name if named else f"number of {element.name}"
        if name == element.name:
            raise self.error(f"there already is a `{name}`", element.at)
        type_ = "i32" if isinstance(end, Fraction) else end.type
        hidden = f"array of {element.name}"
        self.names[-1][hidden] = Local(hidden, array.type, False, array)
        value = syntax.Index(element.at, Name(at, hidden), Name(at, name))
        body = syntax.Block(
            node.at, (syntax.Element(element.at, node.type, element.name, value), node.body)
        )
        return self.counted(node, name, type_, Fraction(0), end, Fraction(1), body)

    def element(self, node: syntax.Element) -> None:
        value = self.anything(node.value)
        if isinstance(value, Buffer) and node.type:
            what = "a row" if value.lengths else "a record"
            raise self.error(f"`{node.name}` is {what} and takes no type", node.at)
        if not isinstance(value, Buffer):
            value = self.typed(value, node.type or value.type, node.at, f"`{node.name}`")
        fixed = f"is only a copy; write to the array itself, with `for (n, {node.name} in ...)`"
        if node.counts:
            fixed = "counts the rounds of its loop and cannot be changed"
        elif isinstance(value, Buffer):
            fixed = ""
        self.names[-1][node.name] = Local(node.name, value.type, False, value, fixed=fixed)

    def repeat(self, node: syntax.Repeat) -> None:
        """A loop, written out if something in it must be known in each round."""
        go_back = self.bookmark()
        try:
            self.repeat_or_unroll(node)
        except Unknown:
            go_back()
            if not self.unroll(node, must=True):
                raise

    def bookmark(self) -> Callable[[], None]:
        """Gives a function that forgets everything that was built since now."""
        block, count, state = self.graph.block, len(self.graph.block.items), self.state()
        exits = [(s, len(s.exits)) for s in self.opened()]
        names, calls = self.names, self.calls
        lists = [names, calls, self.breaks, self.returns, self.stack, self.finding]
        lists += [self.promises, self.spare, self.written]
        lengths = [(found, len(found)) for found in lists]
        breaks, left = self.breaks, [(s, s.left) for s in self.opened()]
        others = self.loops, self.dead, self.runs, self.shared_bytes

        def go_back() -> None:
            self.into(block)
            del block.items[count:]
            self.names, self.breaks = names, breaks
            for found, length in lengths:
                del found[length:]
            for s, length in exits:
                del s.exits[length:]
            for s, before in left:
                s.left = before
            self.loops, self.dead, self.runs, self.shared_bytes = others
            self.restore(state)

        return go_back

    def repeat_or_unroll(self, node: syntax.Repeat) -> None:
        """The condition is tested at the end of each round, and once before the first."""
        if self.graph.fast and self.unroll(node):
            return
        test_first = node.first
        if test_first:
            found: list[Value] = []
            self.apart(lambda: found.append(self.condition(node.condition)), runs=True)
            if found[0].op == "CONST":
                test_first = False
                if not found[0].imm:
                    self.apart(lambda: self.rounds(node, False))
                    return
        self.rounds(node, test_first)

    def unroll(self, node: syntax.Repeat, must: bool = False) -> bool:
        """Write the rounds one after the other, if they are few and small. Else change nothing.

        With `must`, they may be many and large.
        """
        if node.again:
            return False
        go_back = self.bookmark()

        count = 0

        def rounds() -> bool:
            nonlocal count
            for n in range((MAX_KNOWN if must else MAX_ROUNDS) + 1):
                if n or node.first:
                    condition = self.condition(node.condition)
                    if condition.op != "CONST":
                        return False
                    if not condition.imm:
                        return n > 0  # without a round, the body would not be checked
                self.round(node.body, around)
                count += 1
                if self.dead is not None or must and not self.runs:
                    return True
                if node.step:
                    self.assign(node.step)
                if must:
                    continue
                written = (i for i in walk(around.scope.body) if id(i) not in self.for_rows)
                if sum(isinstance(i, Value) for i in written) > MAX_UNROLLED:
                    return False
            return False

        around = self.open()
        if rounds():
            if must:
                self.write_down(node.at, count, around)
            self.close(around)
            return True
        go_back()
        return False

    def rounds(self, node: syntax.Repeat, test_first: bool) -> None:
        self.graph.at = node.at
        around = self.open()
        if test_first:
            self.leave_unless(node.condition, around)
        start, end, loop = self.graph.add(Set()), Set(), Loop(Block())
        phis: list[tuple[Local, Value]] = []
        for local in self.changed(node):
            if local.value is None or in_memory(local.type):
                continue
            phi = self.graph.phi(local.type)
            start.moves.append((phi, local.value))
            phis.append((local, phi))
            if local.uniform:
                message = f"`{local.name}` is uniform, but it changes differently in this loop"
                self.promises.append(Promise(phi, self.error(message, node.at)))
            local.value = phi
        self.graph.add(loop)
        old = self.into(loop.body)
        self.loops += 1
        self.round(node.body, around)
        if self.dead is None:
            if node.again:
                self.leave_unless(node.again, around)
            if node.step:
                self.assign(node.step)
            if not node.again:
                self.leave_unless(node.condition, around)
        if self.dead is None:
            end.moves = [(phi, local.value) for local, phi in phis if local.value is not None]
            self.graph.add(end)
        self.loops -= 1
        self.into(old)
        self.dead, self.runs = "a loop without end", False
        self.graph.at = node.at
        self.close(around)

    def changed(self, node: syntax.Repeat) -> list[Local]:
        """What a loop assigns to. The other parts of a vector or a record stay as they are."""
        found: list[Local] = []
        for assign in sorted(assignments(node), key=lambda a: a.name):
            local = self.find(assign.name)
            if local is None:
                continue
            parts = [local]
            if assign.elements and local.parts:
                try:
                    outer = self.part(assign.elements.value)
                    parts = self.parts(outer, assign.elements) if outer and outer.parts else []
                except CompileError:  # another variable in the loop has this name, or a mistake
                    continue
            found += [v for part in parts for v in part.single]
        return list(dict.fromkeys(found))

    def leave_unless(self, node: syntax.Expression, scope: Open) -> None:
        condition = self.condition(node)
        if condition.op == "CONST":
            if not condition.imm:
                self.leave(scope, "this")
            return
        item = If(condition, Block(), Block(), inverted=True)
        self.graph.add(item)
        old, runs = self.into(item.then), self.runs
        self.leave(scope, "this")
        self.dead, self.runs = None, runs
        self.into(old)

    def find(self, name: str) -> Local | None:
        return next((n[name] for n in reversed(self.names) if name in n), None)

    def declare(self, node: syntax.Variable) -> None:
        if node.name in self.names[-1]:
            raise self.error(f"there already is a `{node.name}`", node.at)
        local = self.variable(node.name, node.type, node.uniform, node.at)
        if node.value is not None:
            at, value = node.value.at, self.expression(node.value, node.type)
            value = self.typed(value, node.type, at, f"`{node.name}`")
            self.change(local, value, at)
        self.names[-1][node.name] = local

    def assign(self, node: Assign) -> None:
        local = self.find(node.name)
        if local is None:
            known = node.name in self.built_in or node.name in self.source_constants
            why = "cannot be changed" if known else "is not a variable"
            raise self.error(f"`{node.name}` {why}", node.at)
        if local.constant:
            raise self.error(f"`{node.name}` is constant and cannot be changed", node.at)
        if local.fixed and not isinstance(node, syntax.Step):
            raise self.error(f"`{node.name}` {local.fixed}", node.at)
        if in_memory(local.type):
            if node.elements and (not local.value.lengths or node.elements.name == "length"):
                self.store(syntax.Store(node.at, node.elements, None, node.value))
                return
            what = "an array" if local.value.lengths else "a record"
            parts = "elements" if local.value.lengths else "fields"
            raise self.error(f"{what} cannot be changed, only its {parts}", node.at)
        at = node.value.at
        if not node.elements:
            value = self.expression(node.value, local.type)
            self.change(local, self.typed(value, local.type, at, f"`{node.name}`"), at)
            return
        local = self.part(node.elements.value)
        if local is None:
            raise self.error("only an element or a field can be changed here", node.elements.at)
        if not local.parts:
            raise self.error("only a vector has elements", node.at)
        parts = self.parts(local, node.elements)
        if len({id(part) for part in parts}) < len(parts):
            raise self.error("an element can only be changed once", node.elements.at)
        type_ = parts[0].type
        if len(parts) > 1:
            type_ = POSITION if type_ == "i32" else f"vec{len(parts)}"
        value = self.typed(self.expression(node.value, type_), type_, at, "this")
        if len(parts) == 1:
            self.change(parts[0], value, at)
            return
        for part, element in zip(parts, value.values, strict=True):
            self.change(part, element, at)

    # Built-in functions -------------------------------------------------------------------------

    def type_call(self, node: Call) -> Value:
        """`i32(a)`, `u32.bits(a)`, `q24.mul.rnd(a, b)` and so on."""
        type_, suffixes, at = node.name, list(node.suffixes), node.at
        kind = suffixes.pop(0) if suffixes and suffixes[0] in ("bits", "mul", "fma") else None
        if suffixes not in ([], ["rnd"]):
            hint = "bits, mul, fma or rnd"
            hint += "; a number is limited with clamp(...)" if "sat" in suffixes else ""
            raise self.error(f"{type_} has no .{'.'.join(node.suffixes)}, only {hint}", at)
        self.count(node, {"mul": 2, "fma": 3}.get(kind, 1))
        values = self.numbers(node)
        if any(isinstance(v, Vector) for v in values):
            raise self.error(f"`{type_}` needs a number; take an element, such as .x", at)
        places = [a.at for a in node.arguments]
        self.graph.at = at
        if kind == "bits":
            if suffixes:
                raise self.error("`bits` does not round", at)
            return self.graph.bits(self.need_type(values[0], places[0]), type_)
        if kind:
            return self.mixed(type_, bool(suffixes), values, places, at)
        value = values[0]
        if isinstance(value, Exact) and not suffixes:
            return self.typed(value, type_, places[0])
        value = self.need_type(value, places[0])
        if type_ == "f16" and suffixes:
            raise self.error("a conversion to f16 always rounds to the nearest value", at)
        if value.type == type_:
            return value
        if {value.type, type_} == set(INTEGERS):
            return self.graph.bits(value, type_)
        return self.graph.convert(value, type_, bool(suffixes))

    def mixed(
        self,
        type_: str,
        rnd: bool,
        values: list[Result],
        places: list[Position],
        at: Position,
    ) -> Value:
        known = [t for t in FRACTIONS if t != "u32"]
        if type_ not in known:
            raise self.error(f"{type_} has no mul or fma of this kind; use * and +", at)
        a, b = (self.need_type(v, p) for v, p in zip(values[:2], places, strict=False))
        for factor, place in ((a, places[0]), (b, places[1])):
            if factor.type not in known:
                raise self.error(f"a factor must be {', '.join(known)}, not {factor.type}", place)
        shift = FRACTIONS[a.type] + FRACTIONS[b.type] - FRACTIONS[type_]
        if not 0 <= shift <= 32:
            raise self.error(f"{a.type} times {b.type} cannot give {type_}", at)
        c = self.typed(values[2], type_, places[2]) if len(values) > 2 else None
        c = c or self.graph.constant(type_, 0)
        mods = ("i32", "rnd") if rnd else ("i32",)
        return self.graph.value("FMA", type_, a, b, c, mods=mods, imm=shift)

    def unused(self, *sources: Source) -> None:
        """Check what these files have but nothing uses. Functions get made-up arguments.

        Another kernel may use them, so they may need the size of a workgroup.
        """
        self.workgroup = self.workgroup or (8, 8)
        written = len(self.written)
        for constant in self.source_constants.values():
            if constant.at.source in sources:
                self.source_constant(constant.name)
        for struct in self.structs.values():
            if struct.at.source in sources:
                self.possible(struct)
        for function in self.functions.values():
            own = function.at.source in sources
            if own and function.name not in self.used and not function.role:
                values, number = [], itertools.count()
                for p in function.parameters:
                    if in_memory(p.type):
                        space, element, *_ = p.type.split()
                        base = self.graph.argument(next(number), "u32", False)
                        some = self.graph.argument(next(number), "i32", False)  # for `.length`
                        lengths = [None if length else some for length in p.lengths]
                        array = Buffer(space, element, base, lengths=tuple(lengths), image=p.image)
                        values.append(array)
                        continue
                    some_value = self.variable(p.name, p.type, p.uniform, p.at)
                    for part in some_value.single:
                        part.value = self.graph.argument(next(number), part.type, not p.uniform)
                        if p.constant:
                            part.value = self.some_constant(part.value)
                    values.append(some_value.whole)
                places = [p.at for p in function.parameters]
                self.apart(partial(self.inline, function, values, places))
        del self.written[written:]  # none of it is in the program

    def some_constant(self, value: Value) -> Value:
        """A 1 in place of a value, for code that never runs."""
        one = f16.ONE if value.type == "f16" else 1 << FRACTIONS.get(value.type, 0)
        return self.graph.constant(value.type, one)

    def possible(self, struct: syntax.Struct) -> None:
        """A record must be possible in memory or as a value."""
        try:
            self.record(struct.name, struct.at)
        except CompileError as in_memory_not:
            self.placing.clear()
            try:
                self.fields_of(struct.name, struct.at)
            except CompileError:
                raise in_memory_not from None


def in_memory(type_: str) -> bool:
    """Is this an array or a record in memory, and not a value? A record may be named `globals`."""
    return type_.split(" ")[0] in syntax.SPACES


def may_be(condition: Value, wanted: bool) -> bool:
    return condition.op != "CONST" or bool(condition.imm) == wanted


def leaves(value: Result) -> tuple[Result, ...]:
    """The single values of a vector, a record or a table, or the value itself."""
    if isinstance(value, Vector | Fields | Table):
        return tuple(leaf for part in value.values for leaf in leaves(part))
    return (value,)


def rebuilt(value: Result, singles: Iterator[Value]) -> Result:
    """A vector or a record like `value`, but with other single values."""
    if isinstance(value, Vector):
        return Vector(tuple(next(singles) for _ in value.values))
    if isinstance(value, Fields):
        return Fields(value.type, tuple(rebuilt(part, singles) for part in value.values))
    return next(singles)


def known_number(value: Value) -> Value | Fraction:
    """A constant integer as an exact number."""
    if value.op != "CONST":
        return value
    return Fraction(value.imm - (value.imm >> 31 << 32 if value.type == "i32" else 0))


def _same_length(a: Value | Fraction, b: Value | Fraction) -> bool:
    if isinstance(a, Value) and isinstance(b, Value):
        return a.root is b.root
    return isinstance(a, Fraction) and a == b


def is_product(node: syntax.Expression, value: Value) -> bool:
    """Is this side of a sum a product that may become one FMA with it?"""
    written = isinstance(node, Binary) and node.op == "*"
    return written and value.op in ("FMA", "MUL") and value.type != "u32"


def _moves(value: Value) -> bool:
    """Can this value be another one in the next round of a loop?"""
    return value.op not in ("CONST", "SPECIAL", "ARGUMENT")


def assignments(node: object) -> list[Assign]:
    """All of them in a piece of source."""
    if isinstance(node, tuple):
        return [found for part in node for found in assignments(part)]
    match node:
        case Assign():
            return [node]
        case syntax.Block():
            return assignments(node.statements)
        case syntax.Condition():
            return assignments((node.then, node.other))
        case syntax.Repeat():
            return assignments((node.step, node.body))
        case syntax.Each():
            return assignments(node.body)
    return []


def show(value: Fraction) -> str:
    """An exact constant in the way that a person would write it."""
    if max(abs(value.numerator), value.denominator).bit_length() > 1000:
        return "a number with hundreds of digits"  # Python refuses to write some of them
    if value.denominator == 1:
        return str(value.numerator)
    text = f"{float(value):.6g}"
    return text if Fraction(text) == value else f"{value.numerator}/{value.denominator}"


BuiltIn = Callable[[Checker, Call, list[Result]], Result]


def _limit(op: str) -> BuiltIn:
    def function(c: Checker, node: Call, values: list[Result]) -> Result:
        if all(isinstance(v, Fraction) for v in values):
            return min(values) if op == "MIN" else max(values)
        return c.graph.binary(op, *c.pair(node.name, *values, node.at))

    return function


def _clamp(c: Checker, node: Call, values: list[Result]) -> Result:
    value, low, high = values
    return _limit("MIN")(c, node, [_limit("MAX")(c, node, [value, low]), high])


def _sfu(function: str) -> BuiltIn:
    def call(c: Checker, node: Call, values: list[Result]) -> Result:
        return c.graph.sfu(function, c.typed(values[0], "f16", node.arguments[0].at))

    return call


def _abs(c: Checker, node: Call, values: list[Result]) -> Result:
    value = values[0]
    if isinstance(value, Fraction):
        return abs(value)
    value = c.need_type(value, node.at)
    return c.graph.binary("MAX", value, c.negated(value, node.at))


def _sqrt(c: Checker, node: Call, values: list[Result]) -> Result:
    """At 0 the product is NaN, and MAX makes it 0 (ISA-072)."""
    value = c.typed(values[0], "f16", node.arguments[0].at)
    return _root(c, value)


def _root(c: Checker, value: Value) -> Value:
    root = c.multiply(value, c.graph.sfu("rsq", value), "f16")
    return c.graph.binary("MAX", root, c.graph.constant("f16", 0))


def _floor(c: Checker, node: Call, values: list[Result]) -> Result:
    value, g = values[0], c.graph
    if isinstance(value, Fraction):
        return Fraction(floor(value))
    value = c.need_type(value, node.at)
    if value.type == "f16":
        return g.convert(g.convert(value, "i32"), "f16")
    if value.type in INTEGERS:
        raise c.error(f"a {value.type} has no fraction", node.at)
    mask = g.constant(value.type, -(1 << FRACTIONS[value.type]))
    return g.binary("AND", value, mask)


def _fract(c: Checker, node: Call, values: list[Result]) -> Result:
    whole = _floor(c, node, values)
    if isinstance(whole, Fraction):
        return values[0] - whole
    value = c.need_type(values[0], node.at)
    if value.type == "f16":
        return c.graph.binary("SUB", value, whole)
    return c.graph.binary(
        "AND", value, c.graph.constant(value.type, (1 << FRACTIONS[value.type]) - 1)
    )


def _mix(c: Checker, node: Call, values: list[Result]) -> Result:
    a, b, t = (c.typed(v, "f16", n.at) for v, n in zip(values, node.arguments, strict=True))
    return c.multiply_add(t, c.graph.binary("SUB", b, a), a)


def _fma(c: Checker, node: Call, values: list[Result]) -> Result:
    a, b, d = (c.typed(v, "f16", n.at) for v, n in zip(values, node.arguments, strict=True))
    return c.multiply_add(a, b, d)


def _dot(c: Checker, node: Call, values: list[Result]) -> Value:
    """A sum of products, which become FMAs."""
    for v, argument in zip(values, node.arguments, strict=True):
        if not isinstance(v, Vector):
            raise c.error(f"`{node.name}` needs a vector", argument.at)
        if v.type == POSITION:
            raise c.error(f"`{node.name}` needs a vector of f16, not {POSITION}", argument.at)
    products = [c.multiply(a, b, "f16") for a, b in c.each(node.name, values, node.at)]
    total = products[0]
    for n, product in enumerate(products[1:]):
        total = c.graph.binary("ADD", total, product, products=(n == 0, True))
    return total


def _length(c: Checker, node: Call, values: list[Result]) -> Value:
    return _root(c, _square(c, node, values))


def _square(c: Checker, node: Call, values: list[Result]) -> Value:
    both = Call(node.at, node.name, (), node.arguments * 2)
    return _dot(c, both, values * 2)


def _normalize(c: Checker, node: Call, values: list[Result]) -> Vector:
    inverse = c.graph.sfu("rsq", _square(c, node, values))
    return Vector(tuple(c.multiply(v, inverse, "f16") for v in values[0].values))


def _rgb8(c: Checker, node: Call, values: list[Result]) -> Result:
    """A color from integers between 0 and 255, or from f16 between 0 and 1 (ISA-063)."""
    first = next((v for v in values if not isinstance(v, Exact)), None)
    type_ = "f16" if first is not None and first.type == "f16" else "i32"
    channels = [c.typed(v, type_, n.at) for v, n in zip(values, node.arguments, strict=True)]
    *colors, alpha = [*channels, None][:4]
    opaque = alpha is None or alpha.op == "CONST"
    known = 255 if alpha is None or not opaque else pack("put8", type_, 0, alpha.imm, 0, 0)
    color = c.graph.pack("rgb8", *colors, imm=known)
    return color if opaque else c.graph.pack("put8", color, alpha, imm=3)


def _unpack(element: str, count: int) -> BuiltIn:
    """The first elements of a word, as a vector."""

    def call(c: Checker, node: Call, values: list[Result]) -> Vector:
        word = c.typed(values[0], "u32", node.arguments[0].at)
        return Vector(tuple(c.graph.unpack(word, element, n) for n in range(count)))

    return call


def _pack_f16(c: Checker, node: Call, values: list[Result]) -> Value:
    return c.graph.pack(
        "h16", *(c.typed(v, "f16", n.at) for v, n in zip(values, node.arguments, strict=True))
    )


EFFECTS = ("atomic_add", "barrier")  # built in as well, but they do more than give a value
BUILT_IN: dict[str, tuple[int, BuiltIn]] = {
    "min": (2, _limit("MIN")),
    "max": (2, _limit("MAX")),
    "clamp": (3, _clamp),
    "abs": (1, _abs),
    "rcp": (1, _sfu("rcp")),
    "rsq": (1, _sfu("rsq")),
    "sin": (1, _sfu("sin")),
    "cos": (1, _sfu("cos")),
    "sqrt": (1, _sqrt),
    "floor": (1, _floor),
    "fract": (1, _fract),
    "mix": (3, _mix),
    "fma": (3, _fma),
    "dot": (2, _dot),
    "length": (1, _length),
    "normalize": (1, _normalize),
    "rgb8": (3, _rgb8),
    "rgba8": (4, _rgb8),
    "pack_f16": (2, _pack_f16),
    "unpack_rgb8": (1, _unpack("unorm8", 3)),
    "unpack_rgba8": (1, _unpack("unorm8", 4)),
    "unpack_f16": (1, _unpack("f16", 2)),
}
# The others work on each element of a vector.
WHOLE = {"dot", "length", "normalize", "rgb8", "rgba8", "pack_f16"}
WHOLE |= {"unpack_rgb8", "unpack_rgba8", "unpack_f16"}
