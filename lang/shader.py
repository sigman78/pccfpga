"""Compile a pixel shader. The result can be used like `shader.toy.Shader`."""

from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property, lru_cache
from pathlib import Path

from lang.check import Checker, Result
from lang.emit import emit, row_number
from lang.ir import Graph, Value, evaluate
from lang.source import CompileError, Position, Source
from lang.syntax import Function, Module, parse
from shader.toy import BLOCK, FIXED, STAGE, Uniform
from sim.asm import Program

PRELUDE = Path(__file__).with_name("prelude.pcc")
PARAMETERS = 64 - FIXED  # words of CONST that are left


@lru_cache
def prelude() -> Module:
    return parse(Source(PRELUDE.name, PRELUDE.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Pixel:
    """The values of one shader for one size of the image."""

    graph: Graph
    color: Value
    position: Value
    framebuffer: Value


@dataclass(frozen=True)
class CompiledShader:
    source: Source
    optimize: bool = True
    _programs: dict[tuple[int, int], Program] = field(default_factory=dict, compare=False)

    @classmethod
    def load(cls, path: Path) -> "CompiledShader":
        shader = cls(Source(str(path), path.read_text(encoding="utf-8")))
        _ = shader.parameters  # find most mistakes now
        return shader

    @cached_property
    def module(self) -> Module:
        return parse(self.source)

    @property
    def about(self) -> str:
        """The comment at the start of the file."""
        first = self.source.text.lstrip().split("\n")[0]
        return first.removeprefix("//").strip() if first.startswith("//") else ""

    @cached_property
    def names(self) -> tuple[str, ...]:
        """The shader parameters, in the order of their words."""
        return tuple(p.name for p in self.module.parameters)

    @cached_property
    def parameters(self) -> tuple[int, ...]:
        """The first values of the shader parameters, as words."""
        checker = Checker(Module((), ()), Graph(), {})
        words = []
        for p in self.module.parameters:
            value = checker.typed(checker.expression(p.value), p.type, p.value.at, f"`{p.name}`")
            if value.op != "CONST":
                raise CompileError(f"`{p.name}` must start with a constant", p.value.at)
            words.append(value.imm)
            if len(words) > PARAMETERS:
                raise CompileError(f"there is room for {PARAMETERS} shader parameters", p.at)
        return tuple(words)

    def entry(self) -> Function:
        found = [f for f in self.module.functions if f.pixel]
        start = Position(self.source, 0)
        if not found:
            raise CompileError("a shader needs a function `pixel u32 name(f16 x, f16 y)`", start)
        if len(found) > 1:
            raise CompileError("a file has only one `pixel` function", found[1].at)
        types = [p.type for p in found[0].parameters]
        if found[0].type != "u32" or types != ["f16", "f16"]:
            raise CompileError("it must be `pixel u32 name(f16 x, f16 y)`", found[0].at)
        return found[0]

    def pixel(self, width: int, height: int) -> Pixel:
        entry, g = self.entry(), Graph(self.optimize)
        row = g.bits(row_number(g), "i32")
        # The columns are counted from -width up to 0, so the loop can end at 0.
        position = g.value("POSITION", "i32", pixel=True)
        lanes = g.binary("ADD", g.constant("i32", width), g.special("sr_lane_id", "i32"))
        column = g.binary("ADD", position, lanes)
        built_in: dict[str, Result] = {
            "row": row,
            "column": column,
            "width": Fraction(width),
            "height": Fraction(height),
            "frame": g.word(Uniform.FRAME, "u32"),
            "time": g.word(Uniform.TIME, "q16_16"),
            "buttons": g.word(Uniform.BUTTONS, "u32"),
        }
        for index, p in enumerate(self.module.parameters):
            if p.name in built_in:
                raise CompileError(f"there already is a `{p.name}`", p.at)
            built_in[p.name] = g.word(FIXED + index, p.type)
        functions = (*prelude().functions, *self.module.functions)
        checker = Checker(Module(functions, ()), g, built_in)
        x = _scaled(checker, column, Fraction(1) / height, -Fraction(width - 1) / 2 / height)
        y = _scaled(checker, row, -Fraction(1) / height, Fraction(height - 1) / 2 / height)
        color = checker.inline(entry, [x, y], [p.at for p in entry.parameters])
        checker.unused()
        return Pixel(g, color, position, g.word(Uniform.FRAMEBUFFER, "u32"))

    def program(self, width: int, height: int) -> Program:
        if (width, height) not in self._programs:
            p = self.pixel(width, height)
            program = emit(p.graph, p.color, p.position, p.framebuffer, width)
            program.check(STAGE)  # an independent check of the compiler
            self._programs[width, height] = program
        return self._programs[width, height]


def _scaled(checker: Checker, number: Value, factor: Result, middle: Result) -> Value:
    """An integer as f16, times a constant plus another. This makes x and y as in shader/toy.py."""
    g = checker.graph
    at = Position(Source("", ""), 0)
    a, b = checker.typed(factor, "f16", at), checker.typed(middle, "f16", at)
    return g.value("FMA", "f16", g.convert(number, "f16"), a, b, mods=("f16",))


def interpret(
    shader: CompiledShader, width: int, height: int, frame: int = 0, time: int = 0, buttons: int = 0
) -> list[int]:
    """Draw an image from the values alone, pixel by pixel. The program must give the same one."""
    p = shader.pixel(width, height)
    run = evaluate(p.graph, p.color)
    words = [0, frame, time, buttons, *[0] * (FIXED - 4), *shader.parameters]
    pixels = []
    for row in range(height):
        for column in range(width):
            lane = column % BLOCK
            inputs = {"sr_bid_y": row // BLOCK, "sr_warp_id": row % BLOCK, "sr_lane_id": lane}
            pixels.append(run(inputs | {"position": column - lane - width}, words))
    return pixels
