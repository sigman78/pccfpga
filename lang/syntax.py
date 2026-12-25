"""Lexer and parser: source text to a tree. Nothing here knows about types or instructions."""

import re
from dataclasses import dataclass
from fractions import Fraction

from lang.source import CompileError, Position, Source

TYPES = ("u32", "i32", "q16", "q24", "f16")  # also what a number can end with
VECTORS = {"vec2": 2, "vec3": 3, "vec4": 4}  # and how many f16 they have
SMALL = ("u8", "i8", "u16", "i16")  # elements of an array only
SPACES = ("global", "shared")
FLOW = {"if", "else", "for", "while", "do", "break", "continue", "return"}
NEVER = {"goto", "switch", "struct", "float", "double", "int", "unsigned"}
KEYWORDS = {
    "const",
    "uniform",
    "varying",
    "param",
    "pixel",
    "kernel",
    "void",
    "bool",
    "true",
    "false",
}
KEYWORDS |= {*TYPES, *VECTORS, *FLOW, *SMALL, *SPACES, *NEVER}
# From loose to tight, as in C
BINARY = [
    ["||"],
    ["&&"],
    ["|"],
    ["^"],
    ["&"],
    ["==", "!="],
    ["<", "<=", ">", ">="],
    ["<<", ">>"],
    ["+", "-"],
    ["*", "/", "%"],
]
ASSIGN = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}

TOKEN = re.compile(
    r"(?P<space>\s+|//[^\n]*|/\*.*?\*/)"
    r"|(?P<include>\#[ \t]*include\b[^\n]*)"
    r"|(?P<number>(?:0[xX][0-9a-fA-F]+|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?:_(?P<suffix>[A-Za-z]\w*(?:\.\d+)?))?)"
    r"|(?P<name>[A-Za-z_]\w*)"
    r"|(?P<symbol><<=|>>=|\+\+|--|&&|\|\||<<|>>|[-+*/%&|^=!<>]=|[-+*/%&|^~!<>=?:;,.(){}\[\]])",
    re.DOTALL,
)


@dataclass(frozen=True)
class Token:
    kind: str  # number, name, symbol, include or end
    text: str
    at: Position


@dataclass(frozen=True)
class Number:
    at: Position
    value: Fraction
    type: str | None


@dataclass(frozen=True)
class Name:
    at: Position
    name: str


@dataclass(frozen=True)
class Unary:
    at: Position
    op: str
    value: "Expression"


@dataclass(frozen=True)
class Binary:
    at: Position
    op: str
    left: "Expression"
    right: "Expression"


@dataclass(frozen=True)
class Call:
    """`name(...)`, or with suffixes: `i32.mul.rnd(...)`."""

    at: Position
    name: str
    suffixes: tuple[str, ...]
    arguments: tuple["Expression", ...]


@dataclass(frozen=True)
class Choice:
    """`condition ? first : second`"""

    at: Position
    condition: "Expression"
    first: "Expression"
    second: "Expression"


@dataclass(frozen=True)
class Truth:
    at: Position
    value: bool


@dataclass(frozen=True)
class Elements:
    """`value.x`, `value.zy` and so on. `which` has their numbers."""

    at: Position
    value: "Expression"
    which: tuple[int, ...]


@dataclass(frozen=True)
class Index:
    """`array[index]`: an element, or a row if the array has more than one length."""

    at: Position
    array: "Expression"
    index: "Expression"


@dataclass(frozen=True)
class Length:
    """`array.length`"""

    at: Position
    array: "Expression"


Expression = Number | Name | Unary | Binary | Call | Choice | Truth | Elements | Index | Length
Lengths = tuple[Expression | None, ...]  # of an array and its rows. None is unknown


@dataclass(frozen=True)
class Variable:
    """A declaration, a function parameter without `value`, or a shader parameter."""

    at: Position
    uniform: bool
    type: str
    name: str
    value: Expression | None = None
    lengths: Lengths = ()  # of an array, whose type is such as `global u32 [][]`


@dataclass(frozen=True)
class Constant:
    """`const name = value;`, or with a type in front of the name."""

    at: Position
    type: str | None
    name: str
    value: Expression


@dataclass(frozen=True)
class Assign:
    """`name = value`. `which` has the numbers of the elements, if not all of a vector change."""

    at: Position
    name: str
    value: Expression
    which: tuple[int, ...] = ()


@dataclass(frozen=True)
class Store:
    """`array[index] = value`, or with an operator: `array[index] += value`."""

    at: Position
    target: Index
    op: str | None
    value: Expression


@dataclass(frozen=True)
class Array:
    """`shared u32 name[count];`, or with more lengths"""

    at: Position
    element: str
    name: str
    lengths: Lengths


@dataclass(frozen=True)
class Return:
    at: Position
    value: Expression | None


@dataclass(frozen=True)
class Block:
    at: Position
    statements: tuple["Statement", ...]


@dataclass(frozen=True)
class Condition:
    """`if`. Without `else`, `other` is empty."""

    at: Position
    condition: Expression
    then: Block
    other: Block


@dataclass(frozen=True)
class Repeat:
    """`for`, `while` and `do`. `first` tells if the condition is tested before the first round."""

    at: Position
    condition: Expression | None
    step: Assign | None
    body: Block
    first: bool = True


@dataclass(frozen=True)
class Jump:
    at: Position
    kind: str  # break or continue


Statement = Call | Store | Array | Variable | Constant | Assign | Return | Block
Statement |= Condition | Repeat | Jump


@dataclass(frozen=True)
class Function:
    at: Position
    role: str  # pixel, kernel or nothing
    type: str
    name: str
    parameters: tuple[Variable, ...]
    body: Block


@dataclass(frozen=True)
class Include:
    """`#include "file"` next to this file, or `#include <file>` from the library."""

    at: Position
    file: str
    library: bool


@dataclass(frozen=True)
class Module:
    functions: tuple[Function, ...]
    parameters: tuple[Variable, ...]
    includes: tuple[Include, ...] = ()
    constants: tuple[Constant, ...] = ()


def tokens(source: Source) -> list[Token]:
    found, offset, text = [], 0, source.text
    while offset < len(text):
        at, m = Position(source, offset), TOKEN.match(text, offset)
        if not m:
            raise CompileError("unknown sign", at)
        if m[0] == "/" and text.startswith("/*", offset):
            raise CompileError("this comment has no end", at)
        offset = m.end()
        if m["number"]:
            _check_number(m, text[offset : offset + 1], at)
        if m.lastgroup != "space" and not m["space"]:
            kind = next(k for k in ("number", "name", "include", "symbol") if m[k])
            found.append(Token(kind, m[0], at))
    return [*found, Token("end", "end of file", Position(source, max(len(text.rstrip()) - 1, 0)))]


def _check_number(m: re.Match, after: str, at: Position) -> None:
    if re.match(r"\w", after):
        raise CompileError(
            "a number may only end with a type, such as 1.5_f16, 2_u32 or 0.5_q16. "
            "`_` does not group digits",
            at,
        )
    if m["suffix"] and m["suffix"] not in TYPES:
        raise CompileError(f"unknown type {m['suffix']}; use one of {', '.join(TYPES)}", at)


def _include(token: Token) -> Include:
    m = re.fullmatch(r'#\s*include\s*(?:"([^"]+)"|<([^>]+)>)\s*(?://.*)?', token.text)
    if not m:
        raise CompileError('write #include "file.pcc", or <file.pcc> for the library', token.at)
    return Include(token.at, m[1] or m[2], bool(m[2]))


class Parser:
    def __init__(self, source: Source):
        self.tokens, self.index = tokens(source), 0

    @property
    def next(self) -> Token:
        return self.tokens[self.index]

    def advance(self) -> Token:
        token = self.next
        self.index += token.kind != "end"
        return token

    def accept(self, *texts: str) -> Token | None:
        return self.advance() if self.next.text in texts else None

    def error(self, wanted: str) -> CompileError:
        token = self.next
        if token.text in NEVER:
            return CompileError(f"the language has no `{token.text}`", token.at)
        shown = token.text if token.kind == "end" else f"`{token.text}`"
        return CompileError(f"expected {wanted} but found {shown}", token.at)

    def expect(self, text: str) -> Token:
        if token := self.accept(text):
            return token
        raise self.error(f"`{text}`")

    def name(self, what: str) -> Token:
        if self.next.kind != "name" or self.next.text in KEYWORDS:
            raise self.error(what)
        return self.advance()

    def parameter(self) -> Variable:
        """Also `global u8 a[]`, `shared u32 a[ROWS][COLUMNS]`, and `global u8 *a` for the first."""
        uniform = bool(self.accept("uniform"))
        if not (space := self.accept(*SPACES)):
            kind, name = self.type(), self.name("a name")
            return Variable(name.at, uniform, kind, name.text)
        element, pointer = self.element(), self.accept("*")
        name = self.name("a name")
        lengths = (None,) if pointer else self.lengths()
        kind = f"{space.text} {element} {'[]' * len(lengths)}"
        return Variable(name.at, uniform, kind, name.text, lengths=lengths)

    def lengths(self) -> Lengths:
        """`[]`, `[count]`, `[][width]` and so on."""
        found: list[Expression | None] = []
        while not found or self.next.text == "[":
            at = self.expect("[").at
            if self.next.text == "]" and found:
                raise CompileError("only the first length may be unknown", at)
            found.append(None if self.next.text == "]" else self.expression())
            self.expect("]")
        return tuple(found)

    def element(self) -> str:
        if token := self.accept(*TYPES, *SMALL):
            return token.text
        raise self.error("the type of an element")

    def type(self) -> str:
        if token := self.accept(*TYPES, "bool", *VECTORS):
            return token.text
        raise self.error("a type")

    # Declarations -------------------------------------------------------------------------------

    def module(self) -> Module:
        functions, parameters, includes, constants = [], [], [], []
        while self.next.kind != "end":
            if self.next.kind == "include":
                includes.append(_include(self.advance()))
            elif self.accept("const"):
                constants.append(self.constant())
                self.expect(";")
            elif self.accept("param"):
                kind, name = self.type(), self.name("a name")
                self.expect("=")
                parameters.append(Variable(name.at, True, kind, name.text, self.expression()))
                self.expect(";")
            else:
                functions.append(self.function())
        return Module(tuple(functions), tuple(parameters), tuple(includes), tuple(constants))

    def constant(self) -> Constant:
        """What follows `const`. Without a type, it has that of its value."""
        kind = self.type() if self.next.text in (*TYPES, "bool", *VECTORS) else None
        name = self.name("a name")
        self.expect("=")
        return Constant(name.at, kind, name.text, self.expression())

    def function(self) -> Function:
        special = self.accept("pixel", "kernel")
        kind = "void" if self.accept("void") else self.type()
        name = self.name("the name of a function")
        self.expect("(")
        parameters = []
        while not self.accept(")"):
            if parameters:
                self.expect(",")
            parameters.append(self.parameter())
        role = special.text if special else ""
        return Function(name.at, role, kind, name.text, tuple(parameters), self.block())

    def block(self) -> Block:
        at, statements = self.expect("{").at, []
        while not self.accept("}"):
            statements.append(self.statement())
        return Block(at, tuple(statements))

    def statement(self) -> Statement:
        if self.next.text == "{":
            return self.block()
        if self.next.text in ("if", "for", "while", "do"):
            return getattr(self, f"{self.next.text}_")(self.advance().at)
        if token := self.accept("return"):
            found = Return(token.at, None if self.next.text == ";" else self.expression())
        elif token := self.accept("break", "continue"):
            found = Jump(token.at, token.text)
        elif self.accept("const"):
            found = self.constant()
        elif self.accept("shared"):
            element, name = self.element(), self.name("a name")
            found = Array(name.at, element, name.text, self.lengths())
        elif self.next.kind == "name" and self.tokens[self.index + 1].text == "(":
            found = self.primary()
        else:
            found = self.simple()
        self.expect(";")
        return found

    def simple(self) -> Statement:
        """A declaration or an assignment."""
        if self.next.text not in ("uniform", "bool", *TYPES, *VECTORS):
            return self.assignment()
        uniform = bool(self.accept("uniform"))
        kind, name = self.type(), self.name("a name")
        value = self.expression() if self.accept("=") else None
        return Variable(name.at, uniform, kind, name.text, value)

    def branch(self) -> Block:
        """One statement as a block, so that names in it end with it."""
        found = self.statement()
        return found if isinstance(found, Block) else Block(found.at, (found,))

    def condition(self) -> Expression:
        self.expect("(")
        found = self.expression()
        self.expect(")")
        return found

    def if_(self, at: Position) -> Statement:
        condition, then = self.condition(), self.branch()
        other = self.branch() if self.accept("else") else Block(at, ())
        return Condition(at, condition, then, other)

    def while_(self, at: Position) -> Statement:
        return Repeat(at, self.condition(), None, self.branch())

    def do_(self, at: Position) -> Statement:
        body = self.branch()
        self.expect("while")
        condition = self.condition()
        self.expect(";")
        return Repeat(at, condition, None, body, first=False)

    def for_(self, at: Position) -> Statement:
        self.expect("(")
        start = () if self.next.text == ";" else (self.simple(),)
        self.expect(";")
        condition = None if self.next.text == ";" else self.expression()
        self.expect(";")
        step = None if self.next.text == ")" else self.assignment()
        self.expect(")")
        return Block(at, (*start, Repeat(at, condition, step, self.branch())))

    def assignment(self) -> Assign | Store:
        name = self.name("a statement")
        old: Expression = Name(name.at, name.text)
        which: tuple[int, ...] = ()
        if self.next.text == ".":
            old = self.elements(old)
            if isinstance(old, Length):
                raise CompileError("the length of an array cannot be changed", old.at)
            which = old.which
            if len(set(which)) < len(which):
                raise CompileError("an element can only be changed once", old.at)
        if self.next.text == "[":
            target = self.index_of(old)
            while self.next.text == "[":
                target = self.index_of(target)
            if step := self.accept("++", "--"):
                return Store(name.at, target, step.text[0], _one(step.at))
            if self.next.text not in ASSIGN:
                raise self.error("`=`")
            op = self.advance().text[:-1]
            return Store(name.at, target, op or None, self.expression())
        if step := self.accept("++", "--"):
            value = Binary(step.at, step.text[0], old, _one(step.at))
            return Assign(name.at, name.text, value, which)
        if self.next.text not in ASSIGN:
            raise self.error("`=`")
        op = self.advance()
        value = self.expression()
        if op.text != "=":
            value = Binary(op.at, op.text[:-1], old, value)
        return Assign(name.at, name.text, value, which)

    # Expressions --------------------------------------------------------------------------------

    def expression(self) -> Expression:
        condition = self.binary(0)
        if not (token := self.accept("?")):
            return condition
        first = self.expression()
        self.expect(":")
        return Choice(token.at, condition, first, self.expression())

    def binary(self, level: int) -> Expression:
        if level == len(BINARY):
            return self.unary()
        left = self.binary(level + 1)
        while op := self.accept(*BINARY[level]):
            left = Binary(op.at, op.text, left, self.binary(level + 1))
        return left

    def unary(self) -> Expression:
        if op := self.accept("-", "~", "+", "!"):
            return Unary(op.at, op.text, self.unary())
        found = self.primary()
        while self.next.text in (".", "["):
            found = self.elements(found) if self.next.text == "." else self.index_of(found)
        return found

    def index_of(self, array: Expression) -> Index:
        at = self.expect("[").at
        index = self.expression()
        self.expect("]")
        return Index(at, array, index)

    def elements(self, value: Expression) -> Elements | Length:
        self.expect(".")
        name = self.name("elements, such as .xy")
        if name.text == "length":
            return Length(name.at, value)
        for letters in ("xyzw", "rgba"):
            if len(name.text) <= 4 and set(name.text) <= set(letters):
                return Elements(name.at, value, tuple(map(letters.index, name.text)))
        raise CompileError(
            f"`.{name.text}` are no elements; write such as .x, .xy or .rgb", name.at
        )

    def primary(self) -> Expression:
        token = self.next
        if self.accept("("):
            inner = self.expression()
            self.expect(")")
            return inner
        if token.kind == "number":
            self.advance()
            digits, _, suffix = token.text.partition("_")
            hexadecimal = digits[:2] in ("0x", "0X")
            value = Fraction(int(digits, 16)) if hexadecimal else Fraction(digits)
            return Number(token.at, value, suffix or None)
        if self.accept("true", "false"):
            return Truth(token.at, token.text == "true")
        if token.kind != "name" or token.text in KEYWORDS - {*TYPES, *VECTORS}:
            raise self.error("a value")
        self.advance()
        suffixes = []
        while token.text in TYPES and self.accept("."):
            if self.next.kind != "name":
                raise self.error("a name")
            suffixes.append(self.advance().text)
        if token.text not in (*TYPES, *VECTORS) and self.next.text != "(":
            return Name(token.at, token.text)
        self.expect("(")
        arguments = []
        while not self.accept(")"):
            if arguments:
                self.expect(",")
            arguments.append(self.expression())
        return Call(token.at, token.text, tuple(suffixes), tuple(arguments))


def _one(at: Position) -> Number:
    return Number(at, Fraction(1), None)


def parse(source: Source) -> Module:
    return Parser(source).module()
