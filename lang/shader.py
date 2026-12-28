"""Compile a pixel shader. The result can be used like `shader.toy.Shader`."""

from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property, lru_cache
from pathlib import Path

from lang.build import COSTS, finish, make
from lang.check import Checker, Local, Result, Vector
from lang.emit import Places
from lang.include import read, whole
from lang.ir import Block, Graph, If, Leave, Loop, Machine, Scope, Set, Value
from lang.ir import interpret as run
from lang.source import CompileError, Position, Source, not_too_deep
from lang.syntax import VECTORS, Function, Module, parse
from shader.toy import BLOCK, FIXED, Uniform
from sim import f16
from sim.asm import Program

PRELUDE = Path(__file__).with_name("prelude.pcc")
PRELUDE_SOURCE = Source(PRELUDE.name, PRELUDE.read_text(encoding="utf-8"))
PARAMETERS = 64 - FIXED  # words of CONST that are left


@lru_cache
def prelude() -> Module:
    return parse(PRELUDE_SOURCE)


@dataclass(frozen=True)
class CompiledShader:
    source: Source
    costs: str = COSTS  # the profile of spec/costs.yaml to make it fast for
    _made: dict[tuple[int, int], tuple[Program, Places]] = field(
        default_factory=dict, compare=False
    )

    @classmethod
    def load(cls, path: Path, costs: str = COSTS) -> "CompiledShader":
        shader = cls(read(path), costs)
        _ = shader.parameters  # find most mistakes now
        return shader

    @cached_property
    def module(self) -> Module:
        return whole(self.source)

    @property
    def about(self) -> str:
        """The comment at the start of the file."""
        first = self.source.text.lstrip().split("\n")[0]
        return first.removeprefix("//").strip() if first.startswith("//") else ""

    @cached_property
    def names(self) -> tuple[str, ...]:
        """The shader parameters, in the order of their words. A vector has several words."""
        return tuple(
            part.name
            for p in self.module.parameters
            for part in Local.new(p.name, p.type, True).single
        )

    @cached_property
    def parameters(self) -> tuple[int, ...]:
        """The first values of the shader parameters, as words."""
        known = Module((), (), (), self.module.constants, self.module.structs)
        checker = Checker(known, Graph(), {})
        words = []
        for p in self.module.parameters:
            value = checker.typed(checker.expression(p.value), p.type, p.value.at, f"`{p.name}`")
            values = value.values if isinstance(value, Vector) else (value,)
            if any(v.op != "CONST" for v in values):
                raise CompileError(f"`{p.name}` must start with a constant", p.value.at)
            words += [v.imm for v in values]
            if len(words) > PARAMETERS:
                raise CompileError(f"there is room for {PARAMETERS} shader parameters", p.at)
        return tuple(words)

    def entry(self) -> Function:
        found = [f for f in self.module.functions if f.role == "pixel"]
        start = Position(self.source, 0)
        if not found:
            raise CompileError("a shader needs a function `pixel u32 name(f16 x, f16 y)`", start)
        if len(found) > 1:
            raise CompileError("a file has only one `pixel` function", found[1].at)
        types = [p.type for p in found[0].parameters]
        if found[0].type != "u32" or types != ["f16", "f16"]:
            raise CompileError("it must be `pixel u32 name(f16 x, f16 y)`", found[0].at)
        return found[0]

    def tree(self, width: int, height: int, fast: bool = True) -> Block:
        """The whole kernel for one size of the image: each warp draws a row, 8 pixels at a time.

        Without `fast` it is what the source says, step by step. Both must draw the same image.
        """
        entry, g = self.entry(), Graph(fast)
        program = g.block
        row = g.binary("SHL", g.special("sr_bid_y"), g.constant("u32", 3))
        row = g.binary("ADD", row, g.special("sr_warp_id"))
        start = g.binary("MUL", row, g.constant("u32", 4 * width))
        start = g.binary("ADD", start, g.word(Uniform.FRAMEBUFFER, "u32"))
        offset = g.binary("SHL", g.special("sr_lane_id"), g.constant("u32", 2))
        # The columns are counted from -width up to 0, so the loop can end at 0.
        lane = g.special("sr_lane_id", "i32")
        lanes = g.binary("ADD", g.constant("i32", width), lane)
        position, address = g.phi("i32"), g.phi("u32")
        first = [(position, g.constant("i32", -width)), (address, start)]
        # f16 has every integer up to 2048, so there the columns can be counted in f16 as well.
        exact = g.phi("f16") if fast and width + BLOCK <= 2048 else None
        if exact:
            first.append((exact, g.convert(lane, "f16")))
        g.add(Set(first))
        scope, loop = Scope(Block()), Loop(Block())
        g.add(scope)
        scope.body.items.append(loop)
        g.block = loop.body

        built_in: dict[str, Result] = {
            "row": g.bits(row, "i32"),
            "width": Fraction(width),
            "height": Fraction(height),
            "frame": g.word(Uniform.FRAME, "u32"),
            "time": g.word(Uniform.TIME, "q16"),
            "buttons": g.word(Uniform.BUTTONS, "u32"),
        }
        index = FIXED
        for p in self.module.parameters:
            if p.name in (*built_in, "column"):
                raise CompileError(f"there already is a `{p.name}`", p.at)
            parts = Local.new(p.name, p.type, True).single
            values = [self.parameter(g, index + n, part.type) for n, part in enumerate(parts)]
            index += len(values)
            built_in[p.name] = Vector(tuple(values)) if p.type in VECTORS else values[0]
        functions = (*prelude().functions, *self.module.functions)
        constants = (*prelude().constants, *self.module.constants)
        checker = Checker(Module(functions, (), (), constants, self.module.structs), g, built_in)
        y = _scaled(
            checker,
            g.convert(built_in["row"], "f16"),
            Fraction(-1, height),
            Fraction(height - 1, 2 * height),
        )
        built_in["column"] = column = g.binary("ADD", position, lanes)
        number = exact or g.convert(column, "f16")
        x = _scaled(checker, number, Fraction(1, height), Fraction(1 - width, 2 * height))
        color = checker.inline(entry, [x, y], [p.at for p in entry.parameters])
        # What a file includes is checked only as far as it is used.
        with not_too_deep(lambda: entry.at):
            checker.unused(PRELUDE_SOURCE, self.source)

        g.at = None  # the rest belongs to no line
        g.value("ST", "none", address, offset, color, mods=("b32", "glob"), imm=0)
        moves = [
            (address, g.binary("ADD", address, g.constant("u32", 4 * BLOCK))),
            (position, next_position := g.binary("ADD", position, g.constant("i32", BLOCK))),
        ]
        if exact:
            by = g.constant("f16", f16.encode(BLOCK, 0))
            moves.append((exact, g.binary("ADD", exact, by)))
        done = g.compare("eq", next_position, g.constant("i32", 0))
        g.add(If(done, Block([Leave(scope)]), Block()))
        g.add(Set(moves))

        with not_too_deep(lambda: entry.at):
            finish(program, g, checker, fast)
        return program

    def parameter(self, g: Graph, index: int, type_: str) -> Value:
        if type_ == "bool":
            return g.compare("ne", g.word(index, "u32"), g.constant("u32", 0))
        return g.word(index, type_)

    def program(self, width: int, height: int) -> Program:
        return self.make(width, height)[0]

    def make(self, width: int, height: int) -> tuple[Program, Places]:
        if (width, height) not in self._made:
            tree = self.tree(width, height)
            with not_too_deep(lambda: self.entry().at):
                self._made[width, height] = make(tree, self.costs)
        return self._made[width, height]


def _scaled(checker: Checker, number: Value, factor: Result, middle: Result) -> Value:
    """A number times a constant plus another. This makes x and y as in shader/toy.py."""
    g = checker.graph
    at = Position(Source("", ""), 0)
    a, b = checker.typed(factor, "f16", at), checker.typed(middle, "f16", at)
    return g.value("FMA", "f16", number, a, b, mods=("f16",))


def interpret(
    shader: CompiledShader,
    width: int,
    height: int,
    frame: int = 0,
    time: int = 0,
    buttons: int = 0,
    fast: bool = True,
) -> list[int]:
    """Draw an image from the tree alone, thread by thread. The program must give the same one."""
    tree = shader.tree(width, height, fast)
    words = [0, frame, time, buttons, *[0] * (FIXED - 4), *shader.parameters]
    pixels: dict[int, int] = {}
    for row in range(height):
        for lane in range(BLOCK):
            for _ in run(tree, Pixels(words, row, lane, pixels)):
                raise RuntimeError("a shader has no barriers")
    return [pixels[4 * n] for n in range(width * height)]


class Pixels(Machine):
    def __init__(self, words: list[int], row: int, lane: int, pixels: dict[int, int]):
        super().__init__(words)
        self.pixels = pixels
        self.specials = {"sr_bid_y": row // BLOCK, "sr_warp_id": row % BLOCK, "sr_lane_id": lane}

    def special(self, name: str) -> int:
        return self.specials[name]

    def store(self, space: str, address: int, format: str, value: int) -> None:
        self.pixels[address] = value
