"""From the tree to values: names, types, literals and built-in functions. Every call is inlined."""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import floor

from lang import syntax
from lang.ir import FRACTIONS, INTEGERS, Graph, Value
from lang.source import CompileError, Position
from lang.syntax import Assign, Binary, Block, Call, Function, Module, Name, Number, Return, Unary
from sim import f16

SHORT = {"q16_16": "q16", "q8_24": "q8"}
ALU = {"+": "ADD", "-": "SUB", "&": "AND", "|": "OR", "^": "XOR", "<<": "SHL", ">>": "SHR"}
SHIFTS = (0, 8, 16, 24, 32)  # of a fixed-point FMA (ISA-060)
MAX_DEPTH = 100


@dataclass(frozen=True)
class Product:
    """`a * b` that has not been computed yet, because a sum around it may become one FMA."""

    a: Value
    b: Value
    type: str

    @property
    def varying(self) -> bool:
        return self.a.varying or self.b.varying


@dataclass
class Local:
    type: str
    uniform: bool
    value: Value | None


# A Fraction is an exact constant without a type.
Result = Value | Fraction


class Checker:
    def __init__(self, module: Module, graph: Graph, built_in: dict[str, Result]):
        """`built_in` holds what every function can read, such as `row` and `width`."""
        self.graph, self.built_in = graph, built_in
        self.functions: dict[str, Function] = {}
        self.calls: list[Position] = []
        self.stack: list[str] = []
        self.used: set[str] = set()
        self.scopes: list[dict[str, Local]] = []
        for function in module.functions:
            if function.name in self.functions or function.name in BUILT_IN:
                raise self.error(f"there already is a function `{function.name}`", function.at)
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

    def typed(self, value: Result, type_: str, at: Position, what: str = "this") -> Value:
        """`value` where `type_` is needed. Only constants without a type adapt."""
        if isinstance(value, Fraction):
            return self.graph.constant(type_, self.literal_bits(value, type_, at))
        if value.type != type_:
            hint = f"convert it with {type_}(...)"
            raise self.error(f"{what} must be {type_} but is {value.type}; {hint}", at)
        return value

    def need_type(self, value: Result, at: Position) -> Value:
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
        if isinstance(a, Fraction):
            a = self.typed(a, self.need_type(b, at).type, at)
        b = self.typed(b, a.type, at) if isinstance(b, Fraction) else b
        if a.type != b.type:
            raise self.error(
                f"`{op}` needs one type on both sides, not {a.type} and {b.type}; "
                f"convert one of them, such as {a.type}(...)",
                at,
            )
        return a, b

    # Expressions --------------------------------------------------------------------------------

    def expression(self, node: syntax.Expression) -> Result:
        return self.finish(self.term(node), node.at)

    def term(self, node: syntax.Expression) -> Result | Product:
        """Like `expression`, but a product may stay open for the sum around it."""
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

    def read(self, node: Name) -> Result:
        for scope in reversed(self.scopes):
            if local := scope.get(node.name):
                if local.value is None:
                    raise self.error(f"`{node.name}` has no value yet", node.at)
                return local.value
        if node.name in self.built_in:
            return self.built_in[node.name]
        raise self.error(f"unknown name `{node.name}`", node.at)

    def unary(self, node: Unary) -> Result | Product:
        inner = node.value
        if node.op == "-" and isinstance(inner, Number) and inner.type:
            # The sign counts for the range: -128_q8 is legal and 128_q8 is not.
            self.graph.at = node.at
            return self.graph.constant(
                inner.type, self.literal_bits(-inner.value, inner.type, node.at)
            )
        value = self.expression(inner)
        self.graph.at = node.at
        if node.op == "+":
            return value
        if node.op == "~":
            if isinstance(value, Fraction):
                self.need_type(value, node.at)
            if value.type not in INTEGERS:
                raise self.error(f"`~` needs an integer, not {value.type}", node.at)
            return self.graph.binary("XOR", value, self.graph.constant(value.type, 0xFFFFFFFF))
        if isinstance(value, Fraction):
            return -value
        return self.negated(value, node.at)

    def negated(self, value: Value, at: Position) -> Value:
        if value.type == "u32":
            raise self.error("a u32 has no negative values; convert it with i32(...)", at)
        return self.graph.binary("SUB", self.graph.constant(value.type, 0), value)

    def operator(self, node: Binary) -> Result | Product:
        op, at = node.op, node.at
        left, right = self.term(node.left), self.term(node.right)
        self.graph.at = at
        if isinstance(left, Fraction) and isinstance(right, Fraction):
            return self.exact(op, left, right, at)
        if op in "+-":
            return self.sum(op, left, right, at)
        left, right = self.finish(left, node.left.at), self.finish(right, node.right.at)
        self.graph.at = at
        if op == "*":
            return self.product(left, right, at)
        if op in ("<<", ">>"):
            left = self.need_type(left, node.left.at)
            if isinstance(right, Fraction):
                right = self.typed(right, "u32", node.right.at)
            for side in (left, right):
                if side.type not in INTEGERS:
                    raise self.error(f"`{op}` needs integers, not {side.type}", at)
            return self.graph.binary(ALU[op], left, right)
        left, right = self.pair(op, left, right, at)
        if op in "/%":
            return self.divide(op, left, right, at)
        if left.type not in INTEGERS:
            raise self.error(f"`{op}` needs integers, not {left.type}", at)
        return self.graph.binary(ALU[op], left, right)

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

    def product(self, a: Result, b: Result, at: Position) -> Value | Product:
        if isinstance(a, Value) and isinstance(b, Value) and a.type != b.type:
            types = {a.type, b.type}
            if "i32" in types and types <= FRACTIONS.keys():
                return Product(a, b, (types - {"i32"}).pop())
            if types <= FRACTIONS.keys():
                raise self.error(
                    f"`*` cannot tell the type of the result of {a.type} and {b.type}; "
                    f"write {a.type}.mul.rnd(...) or {b.type}.mul.rnd(...)",
                    at,
                )
        a, b = self.pair("*", a, b, at)
        if a.type == "u32":
            return self.graph.binary("MUL", a, b)
        return Product(a, b, a.type)

    def finish(self, value: Result | Product, at: Position) -> Result:
        if not isinstance(value, Product):
            return value
        self.graph.at = at
        if value.type == "i32":
            return self.graph.binary("MUL", value.a, value.b)
        return self.multiply_add(value, self.graph.constant(value.type, 0))

    def multiply_add(self, p: Product, c: Value) -> Value:
        """`p + c`. For fixed-point it equals the rounded product plus `c`, bit for bit."""
        if p.type == "f16":
            return self.graph.value("FMA", "f16", p.a, p.b, c, mods=("f16",))
        shift = FRACTIONS[p.a.type] + FRACTIONS[p.b.type] - FRACTIONS[p.type]
        mods = (p.type, "rnd") if shift else (p.type,)
        return self.graph.value("FMA", p.type, p.a, p.b, c, mods=mods, imm=shift)

    def sum(self, op: str, a: Result | Product, b: Result | Product, at: Position) -> Value:
        """An FMA, if a side is a product and nothing has to be negated for it.

        If both are products, the varying one goes into the FMA, so that the other can move out of
        the loop. A uniform product is computed on its own if the other side is varying.
        """
        minus = op == "-"
        if isinstance(a, Product) and isinstance(b, Product):
            if minus or a.varying or not b.varying:
                b = self.finish(b, at)
            else:
                a = self.finish(a, at)
        self.graph.at = at
        if isinstance(a, Product):
            c = self.typed(b, a.type, at, "the other side of the sum")
            if minus and c.op == "CONST":
                c = self.negative_constant(c)
                minus = False
            if not minus and (a.varying or not c.varying):
                return self.multiply_add(a, c)
            a, b = self.finish(a, at), b if minus else c
        elif isinstance(b, Product):
            c = self.typed(a, b.type, at, "the other side of the sum")
            exact = b.type in ("f16", "i32")  # rounding half up is not symmetric
            if minus and exact and "CONST" in (b.a.op, b.b.op):
                first, second = (b.b, b.a) if b.a.op == "CONST" else (b.a, b.b)
                b, minus = Product(first, self.negative_constant(second), b.type), False
            if not minus and (b.varying or not c.varying):
                return self.multiply_add(b, c)
            a, b = c, self.finish(b, at)
            return self.graph.binary("SUB" if minus else "ADD", a, b)
        a, b = self.pair(op, a, b, at)
        return self.graph.binary("SUB" if minus else "ADD", a, b)

    def negative_constant(self, c: Value) -> Value:
        return self.graph.constant(c.type, c.imm ^ 0x8000 if c.type == "f16" else -c.imm)

    def divide(self, op: str, a: Value, b: Value, at: Position) -> Value:
        if op == "/" and a.type == "f16":
            inverse = self.graph.sfu("rcp", b)
            if a.op == "CONST" and a.imm == f16.ONE:
                return inverse
            return self.finish(Product(a, inverse, "f16"), at)
        if a.type != "u32" or b.op != "CONST":
            hint = " or >> for a power of 2" if a.type in INTEGERS else ""
            raise self.error(
                f"there is no divider: `{op}` works for f16 and for u32 by a constant. "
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
        if op == "%":
            raise self.error("`%` works only by a power of 2", at)
        return self.divide_by(a, n)

    def divide_by(self, a: Value, n: int) -> Value:
        """Multiply by a rounded inverse with 33 bits, whose highest bit is added by hand."""
        g, extra = self.graph, n.bit_length()
        for shift in range(extra + 1):
            factor = -(-(1 << 32 + shift) // n)
            # Exact for all 32-bit numbers if the error of the factor is small enough.
            if factor < 1 << 32 and factor * n - (1 << 32 + shift) <= 1 << shift:
                high = g.binary("MULHI", a, g.constant("u32", factor))
                return g.binary("SHR", high, g.constant("u32", shift)) if shift else high
        factor = -(-(1 << 32 + extra) // n) - (1 << 32)
        high = g.binary("MULHI", a, g.constant("u32", factor))
        half = g.binary("SHR", g.binary("SUB", a, high), g.constant("u32", 1))
        return g.binary("SHR", g.binary("ADD", half, high), g.constant("u32", extra - 1))

    # Calls --------------------------------------------------------------------------------------

    def call(self, node: Call) -> Result:
        if node.name in syntax.TYPES:
            return self.type_call(node)
        if node.suffixes:
            raise self.error(f"`{node.name}` has no .{node.suffixes[0]}", node.at)
        if built_in := BUILT_IN.get(node.name):
            count, function = built_in
            self.count(node, count)
            values = [self.expression(a) for a in node.arguments]
            self.graph.at = node.at
            return function(self, node, values)
        if node.name not in self.functions:
            raise self.error(f"unknown function `{node.name}`", node.at)
        function = self.functions[node.name]
        self.count(node, len(function.parameters))
        values = [self.expression(a) for a in node.arguments]
        self.calls.append(node.at)
        try:
            return self.inline(function, values, [a.at for a in node.arguments])
        finally:
            self.calls.pop()

    def count(self, node: Call, count: int) -> None:
        if len(node.arguments) != count:
            what = "value" if count == 1 else "values"
            raise self.error(
                f"`{node.name}` takes {count} {what}, not {len(node.arguments)}", node.at
            )

    def inline(self, function: Function, values: list[Result], at: list[Position]) -> Value:
        if function.name in self.stack or len(self.stack) > MAX_DEPTH:
            raise self.error(f"`{function.name}` calls itself, but there is no stack", function.at)
        self.used.add(function.name)
        scope: dict[str, Local] = {}
        for p, value, place in zip(function.parameters, values, at, strict=True):
            if p.name in scope:
                raise self.error(f"there already is a `{p.name}`", p.at)
            value = self.typed(value, p.type, place, f"`{p.name}`")
            scope[p.name] = self.local(p, value, place)
        outer, self.scopes = self.scopes, [scope]
        self.stack.append(function.name)
        try:
            result = self.block(function.body, function)
        finally:
            self.scopes = outer
            self.stack.pop()
        if result is None:
            raise self.error(f"`{function.name}` must end with `return`", function.at)
        return result

    def local(self, variable: syntax.Variable, value: Value | None, at: Position) -> Local:
        if variable.uniform and value and value.varying:
            raise self.error(f"`{variable.name}` is uniform, but this value is varying", at)
        return Local(variable.type, variable.uniform, value)

    # Statements ---------------------------------------------------------------------------------

    def block(self, block: Block, function: Function) -> Value | None:
        """Returns the value of `return`, which must be the last statement."""
        self.scopes.append({})
        result = None
        for statement in block.statements:
            if result is not None:
                raise self.error("nothing runs after `return`", statement.at)
            match statement:
                case Block():
                    result = self.block(statement, function)
                case Return():
                    value, at = self.expression(statement.value), statement.value.at
                    result = self.typed(value, function.type, at, "the result")
                case Assign():
                    self.assign(statement)
                case syntax.Variable():
                    self.declare(statement)
        self.scopes.pop()
        return result

    def declare(self, node: syntax.Variable) -> None:
        if node.name in self.scopes[-1]:
            raise self.error(f"there already is a `{node.name}`", node.at)
        value = None
        if node.value is not None:
            at = node.value.at
            value = self.typed(self.expression(node.value), node.type, at, f"`{node.name}`")
        self.scopes[-1][node.name] = self.local(node, value, node.value.at if value else node.at)

    def assign(self, node: Assign) -> None:
        local = next((s[node.name] for s in reversed(self.scopes) if node.name in s), None)
        if local is None:
            known = node.name in self.built_in
            why = "cannot be changed" if known else "is not a variable"
            raise self.error(f"`{node.name}` {why}", node.at)
        at = node.value.at
        value = self.typed(self.expression(node.value), local.type, at, f"`{node.name}`")
        if local.uniform and value.varying:
            raise self.error(f"`{node.name}` is uniform, but this value is varying", at)
        local.value = value

    # Built-in functions -------------------------------------------------------------------------

    def type_call(self, node: Call) -> Value:
        """`i32(a)`, `u32.bits(a)`, `q8_24.mul.rnd(a, b)` and so on."""
        type_, suffixes, at = node.name, list(node.suffixes), node.at
        kind = suffixes.pop(0) if suffixes and suffixes[0] in ("bits", "mul", "fma") else None
        if suffixes not in ([], ["rnd"], ["sat"], ["rnd", "sat"]):
            allowed = "bits, mul, fma, rnd, sat or rnd.sat"
            raise self.error(f"{type_} has no .{'.'.join(node.suffixes)}, only {allowed}", at)
        self.count(node, {"mul": 2, "fma": 3}.get(kind, 1))
        values = [self.expression(a) for a in node.arguments]
        places = [a.at for a in node.arguments]
        self.graph.at = at
        if kind == "bits":
            if suffixes:
                raise self.error("`bits` does not round", at)
            return self.graph.bits(self.need_type(values[0], places[0]), type_)
        if kind:
            return self.mixed(type_, tuple(suffixes), values, places, at)
        value = values[0]
        if isinstance(value, Fraction) and not suffixes:
            return self.typed(value, type_, places[0])
        value = self.need_type(value, places[0])
        if type_ == "f16" and suffixes:
            raise self.error("a conversion to f16 always rounds to the nearest value", at)
        if value.type == type_:
            return value
        if {value.type, type_} == set(INTEGERS) and "sat" not in suffixes:
            return self.graph.bits(value, type_)
        return self.graph.convert(value, type_, tuple(suffixes))

    def mixed(
        self,
        type_: str,
        mods: tuple[str, ...],
        values: list[Result],
        places: list[Position],
        at: Position,
    ) -> Value:
        if type_ not in FRACTIONS:
            raise self.error(f"{type_} has no mul or fma of this kind; use * and +", at)
        a, b = (self.need_type(v, p) for v, p in zip(values[:2], places, strict=False))
        for factor, place in ((a, places[0]), (b, places[1])):
            if factor.type not in FRACTIONS:
                raise self.error(
                    f"a factor must be {', '.join(FRACTIONS)}, not {factor.type}", place
                )
        shift = FRACTIONS[a.type] + FRACTIONS[b.type] - FRACTIONS[type_]
        if shift not in SHIFTS:
            raise self.error(f"{a.type} times {b.type} cannot give {type_}", at)
        c = self.typed(values[2], type_, places[2]) if len(values) > 2 else None
        c = c or self.graph.constant(type_, 0)
        return self.graph.value("FMA", type_, a, b, c, mods=(type_, *mods), imm=shift)

    def unused(self) -> None:
        """Check the functions that nothing calls, with made-up arguments."""
        for name, function in self.functions.items():
            if name not in self.used and not function.pixel:
                values = [
                    self.graph.value("ARGUMENT", p.type, imm=n, varying=not p.uniform)
                    for n, p in enumerate(function.parameters)
                ]
                self.inline(function, values, [p.at for p in function.parameters])


def show(value: Fraction) -> str:
    """An exact constant in the way that a person would write it."""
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
    return c.graph.binary("MAX", value, c.negated(value, node.at))


def _sqrt(c: Checker, node: Call, values: list[Result]) -> Result:
    """At 0 the product is NaN, and MAX makes it 0 (ISA-072)."""
    value = c.typed(values[0], "f16", node.arguments[0].at)
    root = c.finish(Product(value, c.graph.sfu("rsq", value), "f16"), node.at)
    return c.graph.binary("MAX", root, c.graph.constant("f16", 0))


def _floor(c: Checker, node: Call, values: list[Result]) -> Result:
    value, g = values[0], c.graph
    if isinstance(value, Fraction):
        return Fraction(floor(value))
    if value.type == "f16":
        return g.convert(g.convert(value, "i32", ("sat",)), "f16")
    if value.type in INTEGERS:
        raise c.error(f"a {value.type} has no fraction", node.at)
    mask = g.constant(value.type, -(1 << FRACTIONS[value.type]))
    return g.binary("AND", value, mask)


def _fract(c: Checker, node: Call, values: list[Result]) -> Result:
    whole = _floor(c, node, values)
    if isinstance(whole, Fraction):
        return values[0] - whole
    return c.graph.binary("SUB", values[0], whole)


def _mix(c: Checker, node: Call, values: list[Result]) -> Result:
    a, b, t = (c.typed(v, "f16", n.at) for v, n in zip(values, node.arguments, strict=True))
    return c.multiply_add(Product(t, c.graph.binary("SUB", b, a), "f16"), a)


def _fma(c: Checker, node: Call, values: list[Result]) -> Result:
    a, b, d = (c.typed(v, "f16", n.at) for v, n in zip(values, node.arguments, strict=True))
    return c.multiply_add(Product(a, b, "f16"), d)


def _rgb8(c: Checker, node: Call, values: list[Result]) -> Result:
    channels = [c.typed(v, "i32", n.at) for v, n in zip(values, node.arguments, strict=True)]
    return c.graph.value("PACK", "u32", *channels, mods=("i32", "rgb8", "sat"), imm=255)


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
    "rgb8": (3, _rgb8),
}
