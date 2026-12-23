"""The kernel language and its compiler (DEC-085)."""

import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from lang.ir import compute, evaluate
from lang.shader import CompiledShader, interpret
from lang.source import CompileError, Source
from shader.gallery import SHADERS
from shader.toy import STAGE
from shader.unit import SECOND, simulate
from sim import f16
from sim.asm import Program

ROOT = Path(__file__).resolve().parent.parent
FILES = sorted((ROOT / "shader").glob("*.pcc"))


def shader(body: str, before: str = "", optimize: bool = True) -> CompiledShader:
    text = f"{before}\npixel u32 test(f16 x, f16 y) {{ {body} }}"
    return CompiledShader(Source("test.pcc", text), optimize)


def one(expression: str, type_: str = "u32", before: str = "") -> int:
    """The value of an expression, computed by the program on every pixel, as a word."""
    bits = expression if type_ == "u32" else f"u32.bits({type_}({expression}))"
    s = shader(f"return {bits};", before)
    (value,) = set(simulate(s, 8, 8)[0])
    assert set(interpret(s, 8, 8)) == {value}
    return value


def error(body: str, before: str = "") -> str:
    with pytest.raises(CompileError) as e:
        shader(body, before).program(16, 8)
    return str(e.value)


def names(program: Program) -> list[str]:
    return [line.instr.name for line in program.lines]


# Whole shaders ----------------------------------------------------------------------------------


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
@pytest.mark.parametrize("frame, at", [(0, 0), (61, 1), (1234, 20)])
def test_shaders_equal_those_written_by_hand(path, frame, at):
    compiled = CompiledShader.load(path)
    pixels, counters = simulate(compiled, 64, 48, frame, at * SECOND)
    by_hand, counters_by_hand = simulate(SHADERS[path.stem], 64, 48, frame, at * SECOND)
    assert pixels == by_hand
    assert counters.instructions <= counters_by_hand.instructions * 1.1
    assert pixels == interpret(compiled, 64, 48, frame, at * SECOND)
    assert compiled.about


def test_work_moves_out_of_the_loop():
    """What does not depend on x runs once per row, as scalar instructions (DEC-082)."""
    program = shader("return u32.bits(q16_16(x + sin(y * 3.0)));").program(64, 48)
    loop = program.lines[program.labels["pixels"] :]
    assert "SFU" in names(program) and "SFU" not in [line.instr.name for line in loop]
    program.check(STAGE)


def test_equal_values_are_computed_once():
    program = shader("return u32(column * column) + u32(column * column);").program(64, 48)
    assert names(program).count("MUL") == 2  # one of them is for the address


def test_shader_parameters():
    s = shader("return zoom * 2 + u32.bits(turn);", "param u32 zoom = 5; param q16_16 turn = -1.5;")
    assert s.parameters == (5, -98304 & 0xFFFFFFFF)
    assert s.names == ("zoom", "turn")
    assert set(simulate(s, 8, 8)[0]) == {10 - 98304 & 0xFFFFFFFF}


# Literals ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, word",
    [
        ("u32.bits(1.5_f16)", 0x3E00),
        ("u32.bits(1e-3_f16)", 0x1419),
        ("u32.bits(3.2_q16)", 209715),
        ("u32.bits(3.2_q16.16)", 209715),
        ("u32.bits(3.2_q16_16)", 209715),
        ("u32.bits(0.25_q8)", 1 << 22),
        ("u32.bits(0.25_q8.24)", 1 << 22),
        ("u32.bits(-128_q8)", 1 << 31),
        ("u32.bits(-2147483648_i32)", 1 << 31),
        ("u32.bits(-1.5_f16)", 0xBE00),
        ("0xFF00_u32", 0xFF00),
        ("u32.bits(0x3C00_f16)", f16.encode(0x3C00, 0)),
        ("u32.bits(f16.bits(0x3C00_u32))", 0x3C00),
        ("u32.bits(f16(1.0 / 3.0))", 0x3555),
        ("7 / 2 * 2", 7),  # constants without a type are exact
        ("floor(7 / 2) << 4", 48),
    ],
)
def test_literals(text, word):
    assert one(text) == word


def test_literals_round_once_to_the_nearest_value():
    rng = random.Random(1)
    for _ in range(300):
        text = f"{rng.uniform(-100, 100):.{rng.randrange(1, 9)}f}"
        found = one_constant(f"{text}_f16")
        near = [found + d for d in (-1, 0, 1)]
        exact = Fraction(text)
        distances = [abs(Fraction(f16._units(n), 1 << 24) - exact) for n in near]
        assert distances[1] == min(distances)


def one_constant(text: str) -> int:
    value = shader(f"return u32.bits({text});").pixel(8, 8).color
    assert value.op == "CONST"
    return value.imm


@pytest.mark.parametrize(
    "body, message",
    [
        ("return 1.5_i32;", "1.5 is not an integer"),
        ("return u32.bits(128_q8);", "128 does not fit in q8_24: -128 to below 128"),
        ("return u32.bits(70000_f16);", "too large for f16"),
        ("return u32.bits(1e-9_q16);", "would become 0 in q16_16"),
        ("return u32.bits(1e-9_f16);", "would become 0 in f16"),
        ("return 4294967296;", "does not fit in u32"),
        ("return -1;", "does not fit in u32"),
        ("return u32.bits(1.5);", "add a suffix, such as 1.5_f16"),
        ("return u32(i32.mul.rnd(0.5_q8, 255));", "add a suffix, such as 255_i32"),
        ("f16 a = 1.5_q16; return 0;", "`a` must be f16 but is q16_16"),
        ("return u32(1.5f);", "a number may only end with a type"),
        ("return 1u;", "a number may only end with a type"),
        ("return 1_000;", "does not group digits"),
        ("return 1_q9;", "unknown type q9"),
    ],
)
def test_wrong_literals(body, message):
    assert message in error(body)


# Meaning of operators and functions --------------------------------------------------------------

BOTH = "param i32 a = %d; param i32 b = %d; param f16 h = %s; param q8_24 q = %s; param u32 n = %d;"


@pytest.mark.parametrize(
    "text, type_, wanted",
    [
        ("a + b * 2", "i32", -1),
        ("a - b", "i32", -10),
        ("a >> 1", "i32", -4),
        ("n >> 1", "u32", 0x7FFFFFFF),
        ("~n", "u32", 1),
        ("abs(a)", "i32", 7),
        ("clamp(a, -2, 5)", "i32", -2),
        ("i32(h)", "i32", -3),  # down, not toward 0 as in C
        ("i32.rnd(h)", "i32", -2),
        ("u32.sat(a)", "u32", 0),
        ("u32(a)", "u32", -7),
        ("floor(h)", "f16", 0xC200),
        ("fract(h)", "f16", 0x3800),
        ("abs(h)", "f16", 0x4100),
        ("h / 2.0", "f16", 0xBD00),
        ("1.0 / h", "f16", 0xB666),
        ("sqrt(h * h)", "f16", 0x4100),
        ("sqrt(h - h)", "f16", 0),
        ("sin(0.25)", "f16", 0x3C00),  # in turns
        ("mix(h, 1.5, 0.5)", "f16", 0xB800),
        ("fma(h, 2.0, 1.0)", "f16", 0xC400),
        ("max(h, 1.0)", "f16", 0x3C00),
        ("q * q", "q8_24", 9 << 22),
        ("q * b", "q8_24", 9 << 23),
        ("i32.mul.rnd(q, 255_i32)", "i32", 383),
        ("i32.mul(q, 255_i32)", "i32", 382),
        ("i32.fma.rnd(q, 255_i32, a)", "i32", 376),
        ("q16_16.mul(q, q16_16(q))", "q16_16", 9 << 14),
        ("floor(q)", "q8_24", 1 << 24),
        ("fract(q)", "q8_24", 1 << 23),
        ("-q", "q8_24", -(3 << 23)),
        ("n % 8", "u32", 6),
        ("rgb8(a, 300, 7)", "u32", 0xFF07FF00),
    ],
)
def test_meaning(text, type_, wanted):
    values = BOTH % (-7, 3, "-2.5", "1.5", 0xFFFFFFFE)
    assert one(text, type_, values) == wanted & 0xFFFFFFFF


def test_division_by_every_kind_of_constant():
    rng = random.Random(2)
    divisors = [1, 2, 3, 5, 6, 7, 9, 10, 11, 255, 641, 65537, 0x7FFFFFFF, 0x80000001, 0xFFFFFFFF]
    divisors += [rng.randrange(1, 1 << rng.randrange(2, 33)) for _ in range(60)]
    for n in divisors:
        s = shader(f"return a / {n};", "param u32 a = 0;")
        p = s.pixel(8, 8)
        run = evaluate(p.graph, p.color)
        numbers = [0, 1, n - 1, n, 2 * n - 1, 0xFFFFFFFF, 0xFFFFFFFF // n * n - 1, 0x80000000]
        for a in [*numbers, *(rng.randrange(1 << 32) for _ in range(20))]:
            a &= 0xFFFFFFFF
            assert run({}, [0] * 8 + [a]) == a // n, (a, n)


def test_sums_of_products_become_one_instruction():
    def count(expression: str) -> int:
        loop = shader(f"return u32.bits(q16_16({expression}));").pixel(16, 8)
        return sum(v.op in ("FMA", "ADD", "SUB") for v in loop.graph.needed(loop.color)) - base

    base = 0
    base = count("x")
    assert count("x * 2.0 + 1.0") == 1
    assert count("1.0 - x * 2.0") == 1
    assert count("x * x - 3.0") == 1
    assert count("x * x + x * 3.0") == 2
    assert count("x - x * x") == 2  # a negation would cost as much


def test_fixed_point_fma_equals_the_rounded_product_and_a_sum():
    rng = random.Random(3)
    for _ in range(2000):
        a, b, c = (rng.randrange(1 << 32) for _ in range(3))
        product = compute("FMA", "q8_24", ("q8_24", "rnd"), 24, [a, b, 0])
        both = compute("FMA", "q8_24", ("q8_24", "rnd"), 24, [a, b, c])
        assert both == product + c & 0xFFFFFFFF


# Names, types and functions ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "body, message",
    [
        ("return u32(z);", "unknown name `z`"),
        ("return u32(foo(x));", "unknown function `foo`"),
        ("u32 a; return a;", "`a` has no value yet"),
        ("u32 a = 1; u32 a = 2; return a;", "there already is a `a`"),
        ("uniform f16 a = x * 2.0; return 0;", "`a` is uniform, but this value is varying"),
        ("uniform f16 a = y; a = x; return 0;", "`a` is uniform, but this value is varying"),
        ("return frame + column;", "not u32 and i32"),
        ("return x;", "the result must be u32 but is f16"),
        ("u32 a = 1;", "must end with `return`"),
        ("return 1; u32 a = 1;", "nothing runs after `return`"),
        ("frame = 1; return 0;", "`frame` cannot be changed"),
        ("return -frame;", "a u32 has no negative values"),
        ("return u32(row / 3);", "there is no divider"),
        ("return u32(time * 0.5_q8);", "write q16_16.mul.rnd"),
        ("return u32(sin(x, y));", "`sin` takes 1 value, not 2"),
        ("return u32(phase(q16_16(x)));", "`speed` is uniform"),
        ("return x & 1;", "`&` needs integers"),
        ("if (1) return 0;", "`if` is not supported yet"),
        ("return x < y;", "`<` is not supported yet"),
        ("float a; return 0;", "the language has no `float`"),
        ("return 0", "expected `;`"),
        ("/* open", "this comment has no end"),
    ],
)
def test_mistakes(body, message):
    assert message in error(body)


def test_an_error_shows_the_line_and_the_calls():
    text = error("return u32(half(x));", "\nf16 half(f16 a) {\n    return a * b;\n}")
    assert text.split("\n")[:3] == [
        "test.pcc:3:16: unknown name `b`",
        "        return a * b;",
        "                   ^",
    ]
    assert "called from test.pcc:5:43" in text


def test_functions():
    before = "f16 twice(f16 a) { a += a; return a; } f16 four(f16 a) { return twice(twice(a)); }"
    assert one("four(1.5)", "f16", before) == 0x4600
    assert "calls itself" in error("return f(1);", "u32 f(u32 a) { return f(a); }")
    assert "there already is a function `sin`" in error("return 0;", "f16 sin(f16 a) { return a; }")


def test_functions_that_nothing_calls_are_checked():
    assert "must be u32 but is f16" in error("return 0;", "u32 bad(f16 a) { return a; }")


def test_blocks_hide_names():
    assert one("f()", "u32", "u32 f() { u32 a = 1; { u32 a = 5; a++; } a += 2; return a; }") == 3


@pytest.mark.parametrize(
    "text, message",
    [
        ("u32 f() { return 0; }", "a shader needs a function"),
        ("pixel f16 f(f16 x, f16 y) { return x; }", "it must be `pixel u32"),
        ("pixel u32 f(f16 x) { return 0; }", "it must be `pixel u32"),
        ("param u32 a = 1.5; pixel u32 f(f16 x, f16 y) { return 0; }", "not an integer"),
        ("", "a shader needs a function"),
    ],
)
def test_wrong_files(text, message):
    with pytest.raises(CompileError, match=message):
        s = CompiledShader(Source("test.pcc", text))
        _ = s.parameters
        s.program(8, 8)


def test_too_many_registers_is_an_error():
    lines = ["u32 v0 = u32(column);"]
    lines += [f"u32 v{n} = v{n - 1} * v0;" for n in range(1, 70)]
    total = " + ".join(f"v{n}" for n in reversed(range(70)))
    assert "too many varying values" in error(f"{' '.join(lines)} return {total};")


# Random programs --------------------------------------------------------------------------------


class Random:
    """Writes a legal shader without control flow, whose statements use everything before them."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.names = {
            "f16": ["x", "y"],
            "i32": ["column", "row"],
            "u32": ["frame", "p"],
            "q16_16": ["time"],
            "q8_24": ["q"],
        }

    def literal(self, type_: str) -> str:
        if type_ == "u32":
            return str(self.rng.choice([0, 1, 7, 255, 0xFFFFFFFF, self.rng.randrange(1 << 32)]))
        if type_ == "i32":
            return f"({self.rng.choice([0, 1, -1, 100, self.rng.randrange(-(1 << 31), 1 << 31)])})"
        return f"({self.rng.randrange(-512, 512) / 16})"

    def value(self, type_: str, depth: int) -> str:
        rng = self.rng
        if depth == 0:
            return rng.choice(self.names[type_]) if rng.random() < 0.8 else self.typed(type_)
        a, b, c = (self.value(type_, depth - 1) for _ in range(3))
        other = rng.choice([t for t in self.names if t != type_])
        forms = [
            f"({a} + {b})", f"({a} - {b})", f"{a} * {b}", f"({a} * {b} + {c})",
            f"({c} - {a} * {self.typed(type_)})", f"min({a}, {b})",
            f"max({a}, {self.literal(type_)})", f"{type_}({self.value(other, depth - 1)})",
            f"{type_}.bits({self.value(other, depth - 1)})",
        ]  # fmt: skip
        if type_ == "f16":
            forms += [
                f"sin({a})",
                f"sqrt({a})",
                f"({a} / {b})",
                f"floor({a})",
                f"mix({a}, {b}, {c})",
            ]
        elif type_ in ("u32", "i32"):
            forms += [f"({a} {op} {b})" for op in ("&", "|", "^", "<<", ">>")]
            forms += [f"{type_}.rnd.sat({self.value('f16', depth - 1)})", f"(~{a})"]
        if type_ == "u32":
            forms += [f"({a} / {rng.randrange(1, 1 << 32)})", f"({a} % 16)"]
        else:
            forms += [f"(-{a})", f"abs({a})"]
        if type_ in ("q16_16", "q8_24"):
            i = self.value("i32", depth - 1)
            forms += [f"({a} * {i} + {b})", f"{type_}.fma({a}, {i}, {b})", f"fract({a})"]
        return rng.choice(forms)

    def typed(self, type_: str) -> str:
        return f"{type_}({self.literal(type_)})"

    def shader(self, optimize: bool) -> CompiledShader:
        lines = []
        for n in range(6):
            type_ = self.rng.choice(list(self.names))
            lines.append(f"{type_} v{n} = {self.value(type_, 2)};")
            self.names[type_].append(f"v{n}")
        every = [f"u32.bits({name})" for kind in self.names.values() for name in kind]
        body = " ".join(lines) + f" return {' ^ '.join(every)};"
        return shader(body, "param u32 p = 0x12345678; param q8_24 q = -1.625;", optimize)


@pytest.mark.parametrize("seed", range(60))
def test_random_programs(seed):
    """The program, its values, and its values before any optimization agree on every bit."""
    s = Random(seed).shader(True)
    pixels, _ = simulate(s, 16, 16, 12345, 3 * SECOND + 77, seed=seed)
    assert pixels == interpret(s, 16, 16, 12345, 3 * SECOND + 77), s.source.text
    plain = Random(seed).shader(False)
    assert pixels == interpret(plain, 16, 16, 12345, 3 * SECOND + 77), s.source.text
    s.program(16, 16).check(STAGE)


def test_the_command_draws_a_file(tmp_path):
    source, png = tmp_path / "blue.pcc", tmp_path / "blue.png"
    command = [sys.executable, "-m", "shader", str(source), "--size", "16", "8", "--png", str(png)]
    source.write_text("pixel u32 blue(f16 x, f16 y) { return 0xFFFF0000; }")
    subprocess.run(command, check=True, cwd=ROOT, capture_output=True)
    assert png.read_bytes().startswith(b"\x89PNG")
    source.write_text("pixel u32 blue(f16 x, f16 y) { return z; }")
    failed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert failed.returncode == 1 and "unknown name `z`" in failed.stderr
    assert "Traceback" not in failed.stderr


def test_a_function_that_nothing_calls_does_not_change_the_program():
    body = "return frame + u32(column);"
    unused = "u32 spare(u32 a, u32 b) { return a + b; }"
    programs = [shader(body, before).program(16, 8).text() for before in ("", unused)]
    assert programs[0] == programs[1]
    bad = "u32 bad(u32 a) { uniform u32 c = a; return c; }"
    for before in (bad, "u32 good(uniform u32 a) { return a; }" + bad):
        assert "`c` is uniform" in error(body, before)
