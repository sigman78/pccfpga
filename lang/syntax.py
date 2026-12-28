"""Lexer and parser: source text to a tree. Nothing here knows about types or instructions."""

import re
from dataclasses import dataclass
from fractions import Fraction

from lang.source import CompileError, Position, Source, not_too_deep

TYPES = ("u32", "i32", "q16", "q24", "f16")  # also what a number can end with
POSITION = "ivec2"  # the type that finds an element of an image
VECTORS = {"vec2": 2, "vec3": 3, "vec4": 4, POSITION: 2}  # and how many elements they have
SMALL = ("u8", "i8", "u16", "i16")  # elements of an array only
SPACES = ("global", "shared")
SHARES = ("share", "share_x", "share_y")  # the part of a range for each thread, in a `for`
FLOW = {"if", "else", "match", "for", "while", "do", "break", "continue", "return"}
NEVER = {"goto", "switch", "float", "double", "int", "unsigned"}
KEYWORDS = {
    "const",
    "struct",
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
DECIDES = {op for level in (0, 1, 5, 6) for op in BINARY[level]}  # these give a bool
ASSIGN = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}

TOKEN = re.compile(
    r"(?P<space>\s+|//[^\n]*|/\*.*?\*/)"
    r"|(?P<include>\#[ \t]*include\b[^\n]*)"
    r"|(?P<number>(?:0[xX][0-9a-fA-F]+|(?:\d+(?:\.(?!\.)\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?:_(?P<suffix>[A-Za-z]\w*(?:\.\d+)?))?)"
    r"|(?P<name>[A-Za-z_]\w*)"
    r"|(?P<symbol><<=|>>=|=>|\+\+|--|\.\.[<=]?|&&|\|\||<<|>>|[-+*/%&|^=!<>]=|[-+*/%&|^~!<>=?:;,.(){}\[\]])",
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
    """`if (condition) first else second` as a value, or a case of `match` and all after it"""

    at: Position
    condition: "Expression"
    first: "Expression"
    second: "Expression"
    word: str = "if"  # or match, for errors


@dataclass(frozen=True)
class Case:
    """`what => value`. `what` is a condition if `match` has no value to compare with."""

    at: Position
    what: "Expression"
    value: "Expression"


@dataclass(frozen=True)
class Match:
    """`match (value) { 1 => a, 2 => b, else => c }`, or `match { condition => a, else => b }`"""

    at: Position
    value: "Expression | None"
    cases: tuple[Case, ...]
    other: "Expression"


@dataclass(frozen=True)
class Truth:
    at: Position
    value: bool


@dataclass(frozen=True)
class Elements:
    """`value.name`: elements of a vector, a field of a record, or the length of an array."""

    at: Position
    value: "Expression"
    name: str

    @property
    def which(self) -> tuple[int, ...]:
        """The numbers of the elements of a vector. Empty if the name is none of them."""
        for letters in ("xyzw", "rgba"):
            if len(self.name) <= 4 and set(self.name) <= set(letters):
                return tuple(map(letters.index, self.name))
        return ()


@dataclass(frozen=True)
class Index:
    """`array[index]`: an element, or a row if the array has more lengths. `a[y, x]` is two."""

    at: Position
    array: "Expression"
    index: "Expression"


@dataclass(frozen=True)
class Braces:
    """`{ a, b, c }`: a record from its fields, where something else says which record it is."""

    at: Position
    values: tuple["Expression", ...]


Expression = Number | Name | Unary | Binary | Call | Choice | Match | Truth
Expression |= Elements | Index | Braces
Lengths = tuple[Expression | None, ...]  # of an array and its rows. None is unknown


@dataclass(frozen=True)
class Variable:
    """A declaration, a function parameter without `value`, or a shader parameter."""

    at: Position
    uniform: bool
    type: str
    name: str
    value: Expression | None = None
    lengths: Lengths = ()  # of an array, whose type is such as `global u32 [_, _]`
    image: bool = False  # an array that takes a position, `global u32 [ivec2]`
    constant: bool = False  # a parameter that must be known when the program is compiled


@dataclass(frozen=True)
class Constant:
    """`const name = value;`, or with a type in front of the name. Also a table with its rows,
    `const type name[length] = { ... };`"""

    at: Position
    type: str | None
    name: str
    value: Expression
    table: bool = False
    length: Expression | None = None


@dataclass(frozen=True)
class Assign:
    """`name = value`, or `name.xy = value` and `name.field.x = value` with `elements`."""

    at: Position
    name: str
    value: Expression
    elements: Elements | None = None


@dataclass(frozen=True)
class Store:
    """`array[index] = value`, or with an operator: `array[index].field += value`."""

    at: Position
    target: Index | Elements
    op: str | None
    value: Expression


@dataclass(frozen=True)
class Array:
    """`shared u32 name[count];`, or with more lengths"""

    at: Position
    element: str
    name: str
    lengths: Lengths
    image: bool = False


@dataclass(frozen=True)
class Launch:
    """`launch kernel[width, height](record);`"""

    at: Position
    kernel: str
    grid: tuple[Expression, Expression]
    record: Expression  # its fields are the words that the kernel gets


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


class Step(Assign):
    """Changes the counter of a range, which nothing else can."""


@dataclass(frozen=True)
class Repeat:
    """`while` and `do`, and what becomes of a `for`. Only that one has a `step`.

    `first` tells if the condition is tested before the first round.
    """

    at: Position
    condition: Expression
    step: Step | None
    body: Block
    first: bool = True
    again: Expression | None = None  # tested in front of `step`, in place of the condition behind


@dataclass(frozen=True)
class Each:
    """`for (n in start..<end step 2)`, or `for (n, element in array)` with no end."""

    at: Position
    type: str | None
    names: tuple[Name, ...]
    start: Expression  # or the array
    end: Expression | None
    step: Expression | None
    body: Block
    share: str = ""  # one of SHARES
    includes_end: bool = False  # `..=`


@dataclass(frozen=True)
class Element:
    """The name for an element of an array in a round of a loop, or for a number of a range."""

    at: Position
    type: str | None
    name: str
    value: Expression
    counts: bool = False


@dataclass(frozen=True)
class Jump:
    at: Position
    kind: str  # break or continue


Statement = Call | Store | Array | Variable | Constant | Assign | Return | Block
Statement |= Condition | Repeat | Each | Element | Jump | Launch


@dataclass(frozen=True)
class Field:
    """`q24 name;` or `Edge name[3];` of a record. `type` can also be the name of a record."""

    at: Position
    type: str
    name: str
    lengths: Lengths
    image: bool = False


@dataclass(frozen=True)
class Struct:
    """`struct name { fields };`"""

    at: Position
    name: str
    fields: tuple[Field, ...]


@dataclass(frozen=True)
class Function:
    at: Position
    role: str  # pixel, kernel or nothing
    type: str
    name: str
    parameters: tuple[Variable, ...]
    body: Block
    size: tuple[Expression, ...] = ()  # width and height of a workgroup, if the kernel says it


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
    structs: tuple[Struct, ...] = ()


def place_type(space: str, element: str, lengths: int, image: bool) -> str:
    """The name of a type in memory: `global Edge`, or `global u32` with [], [_, _] or [ivec2]."""
    if image:
        return f"{space} {element} [{POSITION}]"
    brackets = f" [{', '.join('_' * lengths)}]" if lengths > 1 else " []" * lengths
    return f"{space} {element}{brackets}"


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


LONGEST = 100  # digits of a number, and its exponent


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
        """Also `global u8 a[]`, `shared u32 a[ROWS, COLUMNS]`, and `global Edge edge`."""
        if self.accept("const"):
            kind, name = self.type(records=True), self.name("a name")
            return Variable(name.at, True, kind, name.text, constant=True)
        uniform = bool(self.accept("uniform"))
        if not (space := self.accept(*SPACES)):
            kind, name = self.type(records=True), self.name("a name")
            return Variable(name.at, uniform, kind, name.text)
        if uniform:
            message = f"leave out `uniform`; it is only for values, and `{space.text}` is in memory"
            raise CompileError(message, space.at)
        element = self.element()
        if self.next.text == "*":
            message = f"there are no pointers; an array is `{space.text} {element} name[]`"
            raise CompileError(message, self.next.at)
        name = self.name("a name")
        single = element not in (*TYPES, *SMALL) and self.next.text != "["  # one record
        lengths, image = ((), False) if single else self.lengths()
        kind = place_type(space.text, element, len(lengths), image)
        return Variable(name.at, uniform, kind, name.text, None, lengths, image)

    def lengths(self) -> tuple[Lengths, bool]:
        """`[]`, `[count]`, `[_, width]` and so on, and whether it is `[ivec2(width, height)]`."""
        self.expect("[")
        if self.accept("]"):
            self.no_more_brackets("[_, width]")
            return (None,), False
        if self.accept(POSITION):
            return self.image_lengths(), True
        first = self.accept("_")
        found = [None if first else self.expression()]
        if first and self.next.text == "]":
            raise CompileError("write [] for one unknown length", first.at)
        while self.accept(","):
            if self.next.text == "_":
                raise CompileError("only the first length may be unknown", self.next.at)
            found.append(self.expression())
        self.expect("]")
        self.no_more_brackets("[height, width]")
        return tuple(found), False

    def image_lengths(self) -> Lengths:
        """What follows `[ivec2`. The height comes first in the result, as rows do."""
        self.expect("(")
        if self.next.text == "_":
            raise CompileError("only the height may be unknown", self.next.at)
        width = self.expression()
        self.expect(",")
        height = None if self.accept("_") else self.expression()
        self.expect(")")
        self.expect("]")
        self.no_more_brackets("[ivec2(width, height)]")
        return height, width

    def no_more_brackets(self, form: str) -> None:
        if self.next.text == "[":
            raise CompileError(
                f"all lengths and indexes share one pair of brackets: {form}", self.next.at
            )

    def element(self) -> str:
        """The type of an element, or the name of a record."""
        if token := self.accept(*TYPES, *SMALL):
            return token.text
        return self.name("the type of an element").text

    def type(self, records: bool = False) -> str:
        if token := self.accept(*TYPES, "bool", *VECTORS):
            return token.text
        if records and self.names_a_record():
            return self.advance().text
        raise self.error("a type")

    def names_a_record(self) -> bool:
        """Two names in a row are a type and what has it, such as `Sea sea`."""
        two = self.tokens[self.index : self.index + 2]
        return all(t.kind == "name" and t.text not in KEYWORDS for t in two)

    # Declarations -------------------------------------------------------------------------------

    def launches(self) -> bool:
        """`launch` is an ordinary name everywhere else, even that of a record."""
        return self.names_a_record() and self.tokens[self.index + 2].text in ("[", "(")

    def module(self) -> Module:
        functions, parameters, includes, constants, structs = [], [], [], [], []
        while self.next.kind != "end":
            if self.next.kind == "include":
                includes.append(_include(self.advance()))
            elif self.accept("const"):
                constants.append(self.constant())
                self.expect(";")
            elif self.accept("struct"):
                structs.append(self.struct())
            elif self.accept("param"):
                kind, name = self.type(), self.name("a name")
                self.expect("=")
                parameters.append(Variable(name.at, True, kind, name.text, self.expression()))
                self.expect(";")
            else:
                functions.append(self.function())
        return Module(*map(tuple, (functions, parameters, includes, constants, structs)))

    def struct(self) -> Struct:
        """What follows `struct`."""
        name, fields = self.name("the name of a record"), []
        self.expect("{")
        while not self.accept("}"):
            token = self.accept("bool", *VECTORS)
            kind = token.text if token else self.element()
            field = self.name("the name of a field")
            lengths = self.lengths() if self.next.text == "[" else ((), False)
            fields.append(Field(field.at, kind, field.text, *lengths))
            if self.next.text == ",":
                message = f"each field has its own type; write `{kind} {field.text}; {kind} ...;`"
                raise CompileError(message, self.next.at)
            self.expect(";")
        self.expect(";")
        return Struct(name.at, name.text, tuple(fields))

    def constant(self) -> Constant:
        """What follows `const`. Without a type, it has that of its value."""
        typed = self.next.text in (*TYPES, "bool", *VECTORS) or self.names_a_record()
        kind = self.type(records=True) if typed else None
        name, length = self.name("a name"), None
        if table := self.accept("["):
            if kind is None:
                message = f"a table needs the type of its rows, such as `const f16 {name.text}[]`"
                raise CompileError(message, name.at)
            if self.next.text != "]":
                length = self.expression()
            self.expect("]")
        self.expect("=")
        if table and self.next.text != "{":
            raise self.error("the rows of a table in { }")
        value = self.expression()
        return Constant(name.at, kind, name.text, value, bool(table), length)

    def function(self) -> Function:
        special, size = self.accept("pixel", "kernel"), ()
        if special and special.text == "kernel" and self.accept("("):
            width = self.expression()
            self.expect(",")
            size = width, self.expression()
            self.expect(")")
        kind = "void" if self.accept("void") else self.type(records=True)
        name = self.name("the name of a function")
        self.expect("(")
        parameters = []
        while not self.accept(")"):
            if parameters:
                self.expect(",")
            parameters.append(self.parameter())
        role = special.text if special else ""
        return Function(name.at, role, kind, name.text, tuple(parameters), self.block(), size)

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
        if self.next.text == "match":
            message = "`match` only gives a value; to choose between statements, use `if`"
            raise CompileError(message, self.next.at)
        if token := self.accept("return"):
            found = Return(token.at, None if self.next.text == ";" else self.expression())
        elif token := self.accept("break", "continue"):
            found = Jump(token.at, token.text)
        elif self.accept("const"):
            found = self.constant()
        elif self.accept("shared"):
            element, name = self.element(), self.name("a name")
            found = Array(name.at, element, name.text, *self.lengths())
        elif self.next.text == "launch" and self.launches():
            found = self.launch(self.advance().at)
        elif self.next.kind == "name" and self.tokens[self.index + 1].text == "(":
            found = self.primary()
        else:
            found = self.simple()
        self.expect(";")
        return found

    def launch(self, at: Position) -> Launch:
        """`launch expand[groups, 1](passes[next])`"""
        kernel = self.name("the name of a kernel")
        if self.next.text != "[":
            message = f"a launch needs its grid: `launch {kernel.text}[width, height](record)`"
            raise CompileError(message, self.next.at)
        self.expect("[")
        width = self.expression()
        self.expect(",")
        height = self.expression()
        self.expect("]")
        self.expect("(")
        record = self.expression()
        self.expect(")")
        return Launch(at, kernel.text, (width, height), record)

    def simple(self) -> Statement:
        """A declaration or an assignment."""
        known = self.next.text in ("uniform", "bool", *TYPES, *VECTORS)
        if not known and not self.names_a_record():
            return self.assignment()
        uniform = bool(self.accept("uniform"))
        kind, name = self.type(records=True), self.name("a name")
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

    def for_(self, at: Position) -> Each:
        """`in`, `step` and `share` are ordinary names everywhere else."""
        self.expect("(")
        typed = self.next.text in ("bool", *TYPES, *VECTORS)
        typed |= self.names_a_record() and self.tokens[self.index + 2].text == "in"
        name, after = self.tokens[self.index + typed :][:2]
        if name.kind != "name" or after.text not in ("in", ","):
            message = (
                "a loop is `for (n in 0..<count)` or `for (x in array)`; `while` does the rest"
            )
            raise CompileError(message, self.next.at)
        start = self.next.at
        kind = self.type(records=True) if typed else None
        names = [self.name("a name")]
        if self.accept(","):
            if kind:
                raise CompileError("two names take no type", start)
            names.append(self.name("a name"))
        self.expect("in")
        share = ""
        if self.next.text in SHARES and self.tokens[self.index + 1].text == "(":
            share = self.advance().text
            self.expect("(")
        first, end, step = self.expression(), None, None
        if self.next.text == "..":
            message = "does `..` include the end? Write `..<` if not, or `..=` if it does"
            raise CompileError(message, self.next.at)
        if dots := self.accept("..<", "..="):
            if len(names) > 1:
                raise CompileError("a range has only one name, an array may have two", dots.at)
            end = self.expression()
            step = self.expression() if self.accept("step") else None
        if share:
            self.expect(")")
        self.expect(")")
        found = tuple(Name(n.at, n.text) for n in names)
        includes_end = bool(dots) and dots.text == "..="
        return Each(at, kind, found, first, end, step, self.branch(), share, includes_end)

    def assignment(self) -> Assign | Store:
        name = self.name("a statement")
        old = self.places(Name(name.at, name.text))
        root = old
        while isinstance(root, Elements):
            root = root.value
        elements = old if isinstance(old, Elements) and isinstance(root, Name) else None
        if not isinstance(old, Name) and not elements:
            if step := self.accept("++", "--"):
                return Store(name.at, old, step.text[0], _one(step.at))
            if self.next.text not in ASSIGN:
                raise self.error("`=`")
            op = self.advance().text[:-1]
            return Store(name.at, old, op or None, self.expression())
        if step := self.accept("++", "--"):
            value = Binary(step.at, step.text[0], old, _one(step.at))
            return Assign(name.at, name.text, value, elements)
        if self.next.text not in ASSIGN:
            raise self.error("`=`")
        op = self.advance()
        value = self.expression()
        if op.text != "=":
            value = Binary(op.at, op.text[:-1], old, value)
        return Assign(name.at, name.text, value, elements)

    # Expressions --------------------------------------------------------------------------------

    def expression(self) -> Expression:
        if token := self.accept("if"):
            return self.choice(token.at)
        found = self.binary(0)
        if self.next.text == "?":
            message = "there is no `a ? b : c`; write `if (a) b else c`, or `match` for more"
            raise CompileError(message, self.next.at)
        return found

    def choice(self, at: Position) -> Choice:
        """`if (a) b else c`. To keep it readable, neither side is another one."""
        condition, first = self.condition(), self.expression()
        if not self.accept("else"):
            if self.next.text == ";":
                raise CompileError("an `if` that gives a value needs an `else`", at)
            raise self.error("`else`")
        second = self.expression()
        for side in (first, second):
            if isinstance(side, Choice):
                message = "an `if` directly inside of another; write `match { a => b, else => c }`"
                raise CompileError(message, side.at)
        return Choice(at, condition, first, second)

    def match_(self, at: Position) -> Match:
        value = self.condition() if self.next.text == "(" else None
        self.expect("{")
        cases: list[Case] = []
        while not self.accept("else"):
            if self.next.text == "}":
                message = "`match` needs `else => ...` at its end, so that it always has a value"
                raise CompileError(message, self.next.at)
            start, what = self.next.at, self.expression()
            decides = isinstance(what, Binary) and what.op in DECIDES
            if value and (decides or isinstance(what, Unary) and what.op == "!"):
                message = "this `match` compares with a value; for conditions, use `match { ... }`"
                raise CompileError(message, start)
            self.expect("=>")
            cases.append(Case(start, what, self.expression()))
            if self.next.text != "}":
                self.expect(",")
        self.expect("=>")
        other = self.expression()
        self.accept(",")
        if self.next.text != "}":
            raise self.error("`}`, because `else` is the last case,")
        self.expect("}")
        return Match(at, value, tuple(cases), other)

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
        return self.places(self.primary())

    def places(self, value: Expression) -> Expression:
        """The `[index]` and `.name` behind a value."""
        while self.next.text in (".", "["):
            if self.accept("."):
                name = self.name("elements, such as .xy")
                value = Elements(name.at, value, name.text)
            else:
                value = self.index_of(value)
        return value

    def index_of(self, array: Expression) -> Index:
        """`a[y, x]` is the element `x` of the row `a[y]`."""
        at = self.expect("[").at
        found = Index(at, array, self.expression())
        while self.accept(","):
            found = Index(at, found, self.expression())
        self.expect("]")
        self.no_more_brackets("a[y, x]")
        return found

    def primary(self) -> Expression:
        token = self.next
        if self.accept("("):
            inner = self.expression()
            self.expect(")")
            return inner
        if self.accept("{"):
            values = []
            while not self.accept("}"):  # a comma may follow the last value
                values.append(self.expression())
                if self.next.text != "}":
                    self.expect(",")
            return Braces(token.at, tuple(values))
        if self.accept("match"):
            return self.match_(token.at)
        if token.text == "if":
            raise CompileError("put an `if` that is only a part of a value in ( )", token.at)
        if token.kind == "number":
            self.advance()
            digits, _, suffix = token.text.partition("_")
            hexadecimal = digits[:2] in ("0x", "0X")
            exponent = "" if hexadecimal else digits.lower().partition("e")[2]
            if len(digits) > LONGEST or abs(int(exponent or 0)) > LONGEST:
                raise CompileError("this number has too many digits", token.at)
            value = Fraction(int(digits, 16)) if hexadecimal else Fraction(digits)
            return Number(token.at, value, suffix or None)
        if self.accept("true", "false"):
            return Truth(token.at, token.text == "true")
        if token.kind != "name" or token.text in KEYWORDS - {*TYPES, *VECTORS, "pixel"}:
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
    parser = Parser(source)
    with not_too_deep(lambda: parser.next.at):
        return parser.module()
