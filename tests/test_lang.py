"""The kernel language and its compiler (DEC-087)."""

import random
import re
import struct
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from lang import emit, machine, registers
from lang.ir import Value, compute, walk
from lang.ir import interpret as run
from lang.listing import listing, loop_of_pixels
from lang.schedule import schedule
from lang.shader import CompiledShader, Pixels, interpret
from lang.source import CompileError, Source
from programs.shaders.gallery import SHADERS
from shader.unit import SECOND, simulate
from sim import f16
from sim.asm import Program
from tools.trace.cost import load_costs

ROOT = Path(__file__).resolve().parent.parent
FILES = sorted((ROOT / "programs" / "shaders").glob("*.pcc"))


def shader(body: str, before: str = "") -> CompiledShader:
    text = f"{before}\npixel u32 test(f16 x, f16 y) {{ {body} }}"
    return CompiledShader(Source("test.pcc", text))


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


def values(s: CompiledShader) -> list[Value]:
    return [item for item in walk(s.tree(16, 8)) if isinstance(item, Value)]


def in_the_loop(program: Program) -> list[str]:
    """Instructions that run for every 8 pixels."""
    return [program.instrs[n].name for n in loop_of_pixels(program)]


# Whole shaders ----------------------------------------------------------------------------------


# `ball` by hand rounds in other places, and `lattice` by hand measures positions in other units.
# These are the pixels of 3072 that may differ by more than 4 of 255. In `ball` they are at the
# edges of the squares in the mirror, and in both shaders others differ a little.
EDGES = {"ball": 40, "lattice": 10}
BY_HAND = [path for path in FILES if path.stem in SHADERS]


@pytest.mark.parametrize("path", BY_HAND, ids=lambda p: p.stem)
@pytest.mark.parametrize("frame, at", [(0, 0), (61, 1), (1234, 20)])
def test_shaders_equal_those_written_by_hand(path, frame, at):
    compiled = CompiledShader.load(path)
    pixels, counters = simulate(compiled, 64, 48, frame, at * SECOND)
    by_hand, counters_by_hand = simulate(SHADERS[path.stem], 64, 48, frame, at * SECOND)
    channels = [
        max(abs((a >> n & 255) - (b >> n & 255)) for n in (0, 8, 16, 24))
        for a, b in zip(pixels, by_hand, strict=True)
    ]
    if path.stem in EDGES:
        assert sum(c > 4 for c in channels) <= EDGES[path.stem]
    else:
        assert pixels == by_hand
    assert counters.instructions <= counters_by_hand.instructions * 1.1
    assert compiled.about


def test_ball_smooth_is_like_many_rays():
    """Its image is close to `ball` with 16 rays for each pixel, and `ball` with one ray is not."""
    width, height, rays = 80, 56, 4
    folder = ROOT / "programs/shaders"

    def drawn(name: str, scale: int) -> np.ndarray:
        shader = CompiledShader.load(folder / f"{name}.pcc")
        pixels, _ = simulate(shader, width * scale, height * scale, 0, 3 * SECOND)
        channels = np.array(pixels, np.uint32).view(np.uint8).reshape(-1, width * scale, 4)
        return channels[:, :, :3].astype(float)

    many = drawn("ball", rays).reshape(height, rays, width, rays, 3).mean((1, 3))
    smooth, jagged = (((drawn(n, 1) - many) ** 2).mean() for n in ("ball_smooth", "ball"))
    assert smooth < 0.1 * jagged


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_shaders_equal_their_source(path):
    compiled = CompiledShader.load(path)
    pixels, _ = simulate(compiled, 32, 24, 61, SECOND)
    assert pixels == interpret(compiled, 32, 24, 61, SECOND, fast=False)


def test_work_moves_out_of_the_loop():
    """What does not depend on x runs once per row, as scalar instructions (DEC-082)."""
    program = shader("return u32.bits(q16(x + sin(y * 3.0)));").program(64, 48)
    assert "SFU" in names(program) and "SFU" not in in_the_loop(program)
    assert "FMA" in in_the_loop(program)
    program.check()


def test_equal_values_are_computed_once():
    program = shader("return u32(column * column) + u32(column * column);").program(16, 8)
    assert names(program).count("MUL") == 1


def test_integer_products_become_one_instruction_with_their_sum():
    """`x << 4` is a product too, and it need not be written in the sum."""
    program = shader("i32 a = column << 4; return u32(a + row);").program(16, 8)
    assert "SHL" not in in_the_loop(program)
    program = shader("i32 a = column * column; return u32((a + row) ^ a);").program(16, 8)
    assert "MUL" in in_the_loop(program)  # which is needed anyway, so FMA would save nothing


@pytest.mark.parametrize(
    "source, fma",
    [
        ("(column >> 3) + row", "FMA.i32 {}, {}, c_one, {}, 3"),
        ("(column - 9 >> 3) - row", "FMA.i32 {}, {}, c_one, {}, 3"),
        ("row + i32(u32(column - 9) >> 3)", "FMA.u32 {}, {}, c_one, {}, 3"),  # zeros come in
        ("(column * 3 << 2) + row", "FMA.i32 {}, {}, {}, {}, 0"),
    ],
)
def test_shifts_become_a_part_of_a_sum(source, fma):
    s = shader(f"return u32.bits({source});")
    program = s.program(16, 8)
    pattern = re.escape(fma.removesuffix(", 0")).replace(r"\{\}", r"\w+")
    assert re.search(pattern, program.text()), program.text()
    assert not {"SHL", "SHR"} & set(in_the_loop(program))
    agree(s, 0)


def test_a_shifted_sum_that_is_subtracted_stays():
    """`a - (b >> n)` rounds the other way than `a + (-b >> n)`."""
    s = shader("return u32.bits(row - (column >> 1));")
    assert "SHR" in in_the_loop(s.program(16, 8))
    agree(s, 0)


SWAP = "for (n in 0..<column & 3) {{ f16 old = a; a = b; b = old; }} return {}(a) << 16 | {}(b);"


@pytest.mark.parametrize("raw", [True, False])
def test_copies_of_f16_keep_every_bit(raw):
    """SUB copies faster than SEL, but changes subnormal numbers and NaNs with other bits."""
    start = "f16.bits(u32(column))" if raw else "x * 3.0"
    s = shader(f"f16 a = {start}; f16 b = 0.5; {SWAP.format('u32.bits', 'u32.bits')}")
    text = s.program(16, 8).text()
    assert ("SEL.f16" in text) == raw and ("SUB.f16" in text) != raw, text
    agree(s, 0)


def test_columns_can_be_counted_in_f16():
    """Every integer up to 2048 is exact, also one block after the last pixel."""
    for n in range(0, 2041):
        eight = f16.from_int(8, True, 0)
        assert f16.add(f16.from_int(n, True, 0), eight) == f16.from_int(n + 8, True, 0)


@pytest.mark.parametrize("width", [2032, 2048])  # with and without counting in f16
def test_wide_images(width):
    s = shader("return u32.bits(x) << 16 | u32.bits(f16(column));")
    assert simulate(s, width, 8)[0] == interpret(s, width, 8, fast=False)


def test_shader_parameters():
    s = shader("return zoom * 2 + u32.bits(turn);", "param u32 zoom = 5; param q16 turn = -1.5;")
    assert s.parameters == (5, -98304 & 0xFFFFFFFF)
    assert s.names == ("zoom", "turn")
    assert set(simulate(s, 8, 8)[0]) == {10 - 98304 & 0xFFFFFFFF}


# Constants --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "constants, text, type_, wanted",
    [
        ("const A = 3;", "A * 2", "u32", 6),
        ("const A = 3;", "A * 1.5", "f16", 0x4480),  # exact, so it has the type that is needed
        ("const A = 7 / 2;", "A * 2", "u32", 7),
        ("const A = 3_i32;", "A - 4", "i32", 0xFFFFFFFF),  # the type of the literal
        ("const i32 A = 3;", "A - 4", "i32", 0xFFFFFFFF),
        ("const q16 A = 1.5;", "u32.bits(A)", "u32", 0x18000),
        ("const bool A = 3 > 2;", "if (A) 1 else 2", "u32", 1),
        ("const B = 2 * A; const A = 4;", "A + B", "u32", 12),  # in any order, like functions
        ("const f16 A = sin(0.25);", "A", "f16", 0x3C00),
        ("const vec2 A = vec2(1.0, 2.0);", "A.y + dot(A, A)", "f16", 0x4700),
        ("const vec3 A = vec3(1.0, 2.0, 3.0);", "A.zx.x", "f16", 0x4200),
        ("const A = 3; u32 f(u32 A) { return A; }", "f(A + 1)", "u32", 4),  # a parameter hides it
        ("const A = 3; const B = A; u32 f(u32 A) { return A + B; }", "f(1)", "u32", 4),
        ("u32 f() { const A = 3; const u32 B = A + 1; return A * B; }", "f()", "u32", 12),
        ("const A = 3; u32 f() { const A = 5; { const A = 7; } return A; }", "f()", "u32", 5),
    ],
)
def test_constants(constants, text, type_, wanted):
    """DEC-108"""
    assert one(text, type_, constants) == wanted


def test_a_constant_costs_as_much_as_its_literal():
    named = shader(
        "f16 a = x; for (n in 0..<N) { const STEP = 0.5; a = a * STEP + W; }return rainbow(a);",
        "const N = 20; const W = width / 4;",
    )
    plain = shader("f16 a = x; for (n in 0..<20) a = a * 0.5 + 4; return rainbow(a);")
    assert named.program(16, 8).words() == plain.program(16, 8).words()


def test_a_shader_parameter_can_start_with_a_constant():
    assert shader("return zoom;", "param u32 zoom = 2 * A; const A = 5;").parameters == (10,)


@pytest.mark.parametrize(
    "body, before, message",
    [
        ("A = 4; return 0;", "const A = 3;", "`A` cannot be changed"),
        ("const A = 3; A++; return 0;", "", "`A` is constant and cannot be changed"),
        ("while (true) { const A = 3; A++; } return 0;", "", "`A` is constant and cannot"),
        ("return 0;", "const A = 3; const A = 4;", "there already is a `A`"),
        ("return 0;", "const width = 3;", "there already is a `width`"),
        ("return 0;", "param u32 A = 1; const A = 3;", "there already is a `A`"),
        ("u32 A = 1; const A = 2; return 0;", "", "there already is a `A`"),
        ("return A;", "const A = B; const B = A;", "the constant `A` needs its own value"),
        ("return 0;", "const A = B;", "unknown name `B`"),  # also if nothing uses it
        ("return 0;", "const A = time;", "the value of `A` is not constant"),
        ("u32 b = 1; const A = b; return 0;", "", "`A` is constant, but `b` is a variable"),
        ("vec2 b = vec2(x); const A = b.x; return 0;", "", "`b` is a variable"),
        ("return 0;", "u32 f() { return 1; } const A = f();", "so it cannot call `f`"),
        ("return 0;", "const i32 A = 1.5;", "1.5 is not an integer"),
        ("return 0;", "const u32 A = 1.5_f16;", "`A` must be u32 but is f16"),
        ("return A;", "const A = 3_i32;", "must be u32 but is i32"),
        ("return 0;", "const A;", "expected `=`"),
        ("return 0;", "const uniform u32 A = 1;", "expected a name"),
    ],
)
def test_wrong_constants(body, before, message):
    assert message in error(body, before)


# Literals ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, word",
    [
        ("u32.bits(1.5_f16)", 0x3E00),
        ("u32.bits(1e-3_f16)", 0x1419),
        ("u32.bits(3.2_q16)", 209715),
        ("u32.bits(0.25_q24)", 1 << 22),
        ("u32.bits(-128_q24)", 1 << 31),
        ("u32.bits(-2147483648_i32)", 1 << 31),
        ("u32.bits(-1.5_f16)", 0xBE00),
        ("0xFF00_u32", 0xFF00),
        ("u32.bits(0x3C00_f16)", f16.from_int(0x3C00, True, 0)),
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
    (color,) = (v.args[2] for v in values(shader(f"return u32.bits({text});")) if v.op == "ST")
    assert color.op == "CONST"
    return color.imm


@pytest.mark.parametrize(
    "body, message",
    [
        ("return 1.5_i32;", "1.5 is not an integer"),
        ("return u32.bits(128_q24);", "128 does not fit in q24: -128 to below 128"),
        ("return u32.bits(70000_f16);", "too large for f16"),
        ("return u32.bits(1e-9_q16);", "would become 0 in q16"),
        ("return u32.bits(1e-9_f16);", "would become 0 in f16"),
        ("return 4294967296;", "does not fit in u32"),
        ("return -1;", "does not fit in u32"),
        ("return u32.bits(1.5);", "add a suffix, such as 1.5_f16"),
        ("return u32(i32.mul.rnd(0.5_q24, 255));", "add a suffix, such as 255_i32"),
        ("f16 a = 1.5_q16; return 0;", "`a` must be f16 but is q16"),
        ("return u32(1.5f);", "a number may only end with a type"),
        ("return 1u;", "a number may only end with a type"),
        ("return 1_000;", "does not group digits"),
        ("return 1_q9;", "unknown type q9"),
    ],
)
def test_wrong_literals(body, message):
    assert message in error(body)


# Meaning of operators and functions --------------------------------------------------------------

BOTH = "param i32 a = %d; param i32 b = %d; param f16 h = %s; param q24 q = %s; param u32 n = %d;"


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
        ("q * q", "q24", 9 << 22),
        ("q * b", "q24", 9 << 23),
        ("i32.mul.rnd(q, 255_i32)", "i32", 383),
        ("i32.mul(q, 255_i32)", "i32", 382),
        ("i32.fma.rnd(q, 255_i32, a)", "i32", 376),
        ("q16.mul(q, q16(q))", "q16", 9 << 14),
        ("floor(q)", "q24", 1 << 24),
        ("fract(q)", "q24", 1 << 23),
        ("-q", "q24", -(3 << 23)),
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
        tree = s.tree(8, 8)
        numbers = [0, 1, n - 1, n, 2 * n - 1, 0xFFFFFFFF, 0xFFFFFFFF // n * n - 1, 0x80000000]
        for a in [*numbers, *(rng.randrange(1 << 32) for _ in range(20))]:
            a &= 0xFFFFFFFF
            pixels: dict[int, int] = {}
            assert not list(run(tree, Pixels([0] * 8 + [a], 0, 0, pixels)))
            assert pixels == {0: a // n}, (a, n)


def test_sums_of_products_become_one_instruction():
    def count(expression: str) -> int:
        found = values(shader(f"return u32.bits(q16({expression}));"))
        return sum(v.op in ("FMA", "ADD", "SUB") for v in found) - base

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
        product = compute("FMA", "q24", ("i32", "rnd"), 24, [a, b, 0])
        both = compute("FMA", "q24", ("i32", "rnd"), 24, [a, b, c])
        assert both == product + c & 0xFFFFFFFF


@pytest.mark.parametrize(
    "body, subtractions",
    [
        ("f16 a = x * column_ - y;", 0),  # -y is computed once per row
        ("f16 a = column_ - x * y;", 0),  # and so is this one
        ("f16 a = column_ - x * (2.0 * (x + column_));", 0),  # -2.0 takes the place of 2.0
        ("f16 a = x * column_ - max(x, y);", 1),  # here every lane would have to negate
        ("f16 a = column_ - x * column_;", 1),
    ],
)
def test_a_difference_is_one_fma_if_no_lane_has_to_negate(body, subtractions):
    s = shader(f"f16 column_ = f16(column); {body} return u32.bits(a);")
    program = s.program(24, 8)
    assert in_the_loop(program).count("SUB") == subtractions
    program.check()
    assert simulate(s, 24, 8, 0, 0)[0] == interpret(s, 24, 8, fast=False)


@pytest.mark.parametrize("name", ["fma", "fma.rnd"])
def test_a_product_keeps_its_own_rounding_in_a_sum(name):
    """`a * 1.0` is `a`, so here an FMA stands where a product may become one with the sum."""
    s = shader(f"q16 a = q16.{name}(time, p, 0.0) * 1.0 + 3.5;"
               " return u32.bits(a) + u32(column);", "param q16 p = 1234.56789;")  # fmt: skip
    for time in (12345, 0x7FFFFFFF, 0x80000001, 0xFFFF1234):
        at = (16, 8, 0, time)
        assert simulate(s, *at)[0] == interpret(s, *at) == interpret(s, *at, fast=False)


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
        ("return u32(time * 0.5_q24);", "write q16.mul.rnd"),
        ("return u32(sin(x, y));", "`sin` takes 1 value, not 2"),
        ("return u32(phase(q16(x)));", "`speed` is uniform"),
        ("return x & 1;", "`&` needs integers"),
        ("vec3 a = 1.0; return 0;", "`a` must be vec3 but is a number; write vec3(...)"),
        ("vec3 a = vec2(x, y); return 0;", "`a` must be vec3 but is vec2"),
        ("vec3 a = vec3(x, y); return 0;", "vec3 needs 3 numbers, not 2"),
        ("vec2 a = vec2(x, y); return u32(a.z);", "a vec2 has only 2 elements"),
        ("vec2 a = vec2(x, y); a.z = x; return 0;", "a vec2 has only 2 elements"),
        ("vec2 a = vec2(x, y); a.xx = a; return 0;", "an element can only be changed once"),
        ("vec2 a = vec2(x, y); return u32(a.q);", "`.q` are no elements"),
        ("vec2 a; a.x = x; return u32(a.y);", "`a.y` has no value yet"),
        ("return u32(x.x);", "only a vector has elements"),
        ("return u32(vec2(x, y));", "`u32` needs a number; take an element"),
        ("return if (vec2(x, y) < vec2(y, x)) 1 else 0;", "compare the elements"),
        ("return u32((vec2(x, y) + vec3(x)).x);", "`+` cannot mix vec2 and vec3"),
        ("return u32((vec2(x, y) & vec2(x)).x);", "`&` needs integers, not vec2"),
        ("return u32(dot(x, y));", "`dot` needs a vector"),
        ("uniform vec2 a = vec2(y, x); return 0;", "`a.y` is uniform, but this value is varying"),
        ("if (1) return 0; return 1;", "a condition must be bool but is a number"),
        ("if (frame) return 0; return 1;", "compare it, such as a != 0"),
        ("return x < y;", "the result must be u32 but is bool; write if (a) 1 else 0"),
        ("return u32(x + (x < y));", "`+` needs numbers, not bool"),
        ("bool a = true; return u32(a < true);", "`<` needs numbers, not bool"),
        ("return if (frame < row) 1 else 0;", "`<` needs one type on both sides, not u32 and i32"),
        ("return u32(x < y);", "`u32` needs a number, not bool; write if (a) 1 else 0"),
        ("return u32(max(x < y, true));", "`max` needs a number, not bool"),
        ("return (if (x < y) 1 else 0) + (if (y > x) 1 else 0);", "says which type 1 has"),
        ("break; return 0;", "`break` is not in a loop"),
        ("if (x > y) return 0;", "must end with `return` on every way"),
        ("while (x > y) return 0;", "must end with `return` on every way"),
        ("while (true) { continue; } return 0;", "nothing runs after `a loop without end`"),
        ("while (true) { }", "never ends"),
        ("while (x > y) { break; x = y; } return 0;", "nothing runs after `break`"),
        ("u32 a; if (x > y) a = 1; return a;", "`a` has no value yet on some way here"),
        ("u32 a; while (x > y) { a = 1; break; } return a;", "`a` has no value yet"),
        ("uniform u32 a = 0; if (x > y) a = 1; return a;", "`a` is uniform, but lanes may"),
        (
            "uniform u32 a = 0; while (a < 9) { if (x > f16(a)) break; a++; } return a;",
            "`a` is uniform, but lanes may",
        ),
        ("if (x > y) { u32 a = 1; } return a;", "unknown name `a`"),
        ("if (false) return z; return 0;", "unknown name `z`"),
        ("while (false) { z = 1; } return 0;", "`z` is not a variable"),
        ("float a; return 0;", "the language has no `float`"),
        ("return 0", "expected `;`"),
        ("barrier(); return 0;", "a pixel shader cannot use `barrier`"),
        ("shared u32 a[4]; return 0;", "must be declared in a kernel function"),
        ("return u32(thread);", "unknown name `thread`"),
        ("return;", "`return` needs a value"),
        ("/* open", "this comment has no end"),
    ],
)
def test_mistakes(body, message):
    assert message in error(body)


def test_a_shader_cannot_share_a_loop():
    before = "u32 f() { u32 t = 0; for (n in share(0..<4)) t += 1; return t; }"
    for body in ("return f();", "return 0;"):  # also if nothing uses the function
        assert "a pixel shader cannot use `share`, only a kernel" in error(body, before)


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


# Control flow -----------------------------------------------------------------------------------


def image(body: str, before: str = "") -> list[int]:
    """The first row of the image, if the program does what the source says."""
    s = shader(body, before)
    pixels, _ = simulate(s, 16, 8)
    assert pixels == interpret(s, 16, 8, fast=False)
    return pixels[:16]


@pytest.mark.parametrize(
    "condition, holds",
    [
        ("%s < 5", lambda n: n < 5),
        ("%s <= 5", lambda n: n <= 5),
        ("%s > 5", lambda n: n > 5),
        ("%s >= 5", lambda n: n >= 5),
        ("%s == 5", lambda n: n == 5),
        ("%s != 5", lambda n: n != 5),
        ("!(%s < 5)", lambda n: n >= 5),
        ("%s > 2 && column < 9", lambda n: 2 < n < 9),
        ("%s < 2 || column > 9", lambda n: n < 2 or n > 9),
        ("(column < 5) != (column > 2)", lambda n: (n < 5) != (n > 2)),
        ("(column < 5) == true", lambda n: n < 5),
        ("if (%s < 5) column > 1 else column > 8", lambda n: n > (1 if n < 5 else 8)),
    ],
)
@pytest.mark.parametrize("value", ["column", "f16(column)", "q16(column)"])
def test_varying_conditions(condition, holds, value):
    condition = condition.replace("%s", value)
    assert image(f"return if ({condition}) 1 else 0;") == [int(holds(n)) for n in range(16)]
    assert image(f"if ({condition}) return 1; return 0;") == [int(holds(n)) for n in range(16)]


# `if` and `match` as values ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, wanted",
    [
        ("if (column < 5) 7 else 9", lambda n: 7 if n < 5 else 9),
        ("1 + (if (column < 5) 7_u32 else 9) * 2", lambda n: 15 if n < 5 else 19),
        ("match (column) { 3 => 30, 5 => 50, else => 7 }", lambda n: {3: 30, 5: 50}.get(n, 7)),
        ("match (column) { 3 => 30, 5 => 50, else => 7, }", lambda n: {3: 30, 5: 50}.get(n, 7)),
        ("match (row) { 0 => 30, 5 => 50, else => 7 }", lambda n: 30),
        ("match (column) { B => 30, A => 50, else => 7 }", lambda n: {4: 30, 3: 50}.get(n, 7)),
        ("match (column - 2) { -1 => 3, -2 => 5, else => 7 }", lambda n: {1: 3, 0: 5}.get(n, 7)),
        # The first one that is true
        ("match { column < 3 => 1, column < 9 => 2, else => 3 }", lambda n: 1 + (n > 2) + (n > 8)),
        ("match { column < 9 => 2, column < 3 => 1, else => 3 }", lambda n: 2 + (n > 8)),
        ("match { else => 4 }", lambda n: 4),
        ("match (column) { else => 4 }", lambda n: 4),
        ("match (column < 5) { true => 1, else => 2 }", lambda n: 1 + (n > 4)),
        ("match (A) { 3 => u32(column), 4 => 9, else => 8 }", lambda n: n),
        # In each other. The inner one has its own value.
        (
            "match (column & 3) { 1 => match (row) { 0 => 5, else => 7 }, 2 => 8, else => 9 }",
            lambda n: {1: 5, 2: 8}.get(n & 3, 9),
        ),
        (
            "match (match (column & 1) { 0 => 2_i32, else => 3 }) { 2 => 5, 3 => 6, else => 7 }",
            lambda n: 5 + (n & 1),
        ),
        ("if (column < 9) match { row > 3 => 1, else => 2 } else 3", lambda n: 2 + (n > 8)),
        ("match (column) { 3 => if (row == 0) 1 else 2, else => 3 }", lambda n: 1 if n == 3 else 3),
        ("u32(match (row) { 3 => vec2(4.0), else => vec2(6.0, 7.0) }.y)", lambda n: 7),
        ("match (column) { 3 => 1_u32, else => 2 } + 10", lambda n: 11 if n == 3 else 12),
    ],
)  # fmt: skip
def test_if_and_match_give_values(value, wanted):
    before = "const A = 3; const B = A + 1;\n"
    assert image(f"return {value};", before) == [wanted(n) for n in range(16)]


def test_a_record_from_if_and_match():
    before = "struct Way { vec2 to; u32 steps; };\nconst Way STAY = { vec2(0.0), 2 };\n"
    before += "const Way WAYS[] = { { vec2(1.0, 5.0), 3 }, { vec2(3.0, 4.0), 6 } };\n"
    body = """Way a = match (column) { 1 => WAYS[0], 2 => { vec2(9.0), 4 }, else => STAY };
        Way b = if (column < 8) { vec2(2.0), if (column < 4) 10 else 20 } else WAYS[1];
        return u32(a.to.y) + a.steps * 16 + u32(b.to.y) * 256 + b.steps * 4096;"""
    wanted = []
    for n in range(16):
        (y, steps), (z, more) = {1: (5, 3), 2: (9, 4)}.get(n, (0, 2)), (2, 10) if n < 4 else (2, 20)
        z, more = (z, more) if n < 8 else (4, 6)
        wanted.append(y + steps * 16 + z * 256 + more * 4096)
    assert image(body, before) == wanted


def test_match_costs_as_much_as_statements():
    """And its value is found once."""
    match = "u32 a = match (column * row) { 1 => frame, 2 => 7, else => 9 }; return a;"
    nested = """i32 n = column * row; u32 b = if (n == 2) 7 else 9;
        u32 a = if (n == 1) frame else b; return a;"""
    lengths = [len(shader(body).program(16, 8).instrs) for body in (match, nested)]
    assert lengths[0] == lengths[1]


@pytest.mark.parametrize(
    "body, message",
    [
        ("return x > y ? 1 : 0;", "there is no `a ? b : c`; write `if (a) b else c`, or `match`"),
        ("return u32(x > y ? 1.0 : x);", "there is no `a ? b : c`"),
        ("return if (x > y) 1;", "an `if` that gives a value needs an `else`"),
        ("return u32(if (x > y) x);", "expected `else` but found `)`"),
        ("return if (x > y) 1 else if (x > 0.0) 2 else 3;", "directly inside of another"),
        ("return if (x > y) if (x > 0.0) 2 else 3 else 1;", "directly inside of another"),
        ("return if (x > y) 1 else (if (x > 0.0) 2 else 3);", "directly inside of another"),
        ("return 1 + if (x > y) 1 else 2;", "that is only a part of a value in ( )"),
        ("return if (x) 1 else 2;", "a condition must be bool but is f16"),
        ("return if (x > y) frame else row;", "`if` needs one type on both sides, not u32 and i32"),
        ("return match (row) { 1 => 2 };", "`match` needs `else => ...` at its end"),
        ("return match (row) { };", "`match` needs `else => ...` at its end"),
        ("return match (row) { else => 2, 1 => 3 };", "because `else` is the last case"),
        ("return match (row) { 1 => 2 2 => 3, else => 4 };", "expected `,` but found `2`"),
        ("return match (row) { 1: 2, else => 4 };", "expected `=>` but found `:`"),
        ("return match (row) { row > 1 => 2, else => 4 };", "for conditions, use `match { ... }`"),
        ("return match { 1 => 2, else => 4 };", "a condition must be bool but is a number"),
        ("return match (row) { 1 => 2, 2 => 3, 1 => 4, else => 5 };", "already is a case for 1"),
        ("const i32 A = 1; return match (row) { x => 2, else => 5 };", "not i32 and f16"),
        ("return match (row) { 1 => frame, else => row };", "`match` needs one type on both sides"),
        ("return match (vec2(x, y)) { vec2(x) => 1, else => 2 };", "compare the elements"),
        ("match (row) { 1 => 2, else => 3 }; return 0;", "`match` only gives a value"),
        ("match { x > y => 2, else => 3 }; return 0;", "`match` only gives a value"),
        ("u32 match = 1; return match;", "expected a name but found `match`"),
    ],
)  # fmt: skip
def test_mistakes_in_if_and_match(body, message):
    assert message in error(body)


def test_two_constants_with_the_same_number_are_one_case():
    body = "return match (row) { A => 1, B => 2, else => 3 };"
    assert "already is a case for 4" in error(body, "const A = 4; const B = 2 * 2;\n")


NUMBERS = {
    "u32": [0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF],
    "i32": [0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF],
    "f16": [0, 0x8000, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7E00],  # with -0, infinity and NaN
}


@pytest.mark.parametrize("type_", NUMBERS)
def test_uniform_conditions(type_):
    """BRA needs a register that is 0 or not, so each comparison becomes other instructions."""
    forms = ("a < b", "a <= b", "a > b", "a >= b", "a == b", "a != b", "!(a < b)")
    forms += (
        "a < b && b != c",
        "a < b || !(a == c)",
        "(a < b) != (a < c)",
        "if (a < b) b < c else c < b",
    )
    body = "u32 bits = 0;"
    for name, bits in (("a", "p"), ("b", "q"), ("c", "3_i32")):
        body += f" {type_} {name} = {type_}.bits({bits});"
    for n, form in enumerate(forms):
        body += f" if ({form}) bits |= {1 << n}; bits |= if ({form}) {1 << 16 + n} else 0;"
    text = "param u32 p = %d; param u32 q = %d; pixel u32 test(f16 x, f16 y) { BODY return bits; }"
    text = text.replace("BODY", body)
    for a in NUMBERS[type_]:
        for b in NUMBERS[type_]:
            s = CompiledShader(Source("test.pcc", text % (a, b)))
            (found,) = set(simulate(s, 8, 8)[0])
            assert set(interpret(s, 8, 8, fast=False)) == {found}
            assert found & 0xFFFF == found >> 16
            if type_ != "f16":
                a_, b_ = (n - (n >> 31 << 32) if type_ == "i32" else n for n in (a, b))
                wanted = [a_ < b_, a_ <= b_, a_ > b_, a_ >= b_, a_ == b_, a_ != b_, a_ >= b_]
                assert [bool(found >> n & 1) for n in range(7)] == wanted, (a, b)


def test_loops():
    body = "u32 n = 0; while (n * n < u32(column)) n++; return n;"
    assert image(body) == [next(r for r in range(9) if r * r >= n) for n in range(16)]
    body = "u32 n = 0; do { n += 3; } while (n < u32(column)); return n;"
    assert image(body) == [max(3, -(-n // 3) * 3) for n in range(16)]
    body = """
        u32 total = 0;
        for (i in 0..<column) {
            if ((i & 1) == 1) continue;
            if (i > 9) break;
            total += u32(i);
        }
        return total;"""
    assert image(body) == [sum(i for i in range(n) if i % 2 == 0 and i <= 9) for n in range(16)]
    body = "f16 a = 0.0; for (n in 1..<4) a += f16(n * column); return u32(a);"
    assert image(body) == [6 * n for n in range(16)]


def test_lanes_return_from_inside_two_loops():
    before = """
        u32 find(u32 wanted) {
            for (u32 a in 0..<5)
                for (u32 b in 0..<4) {
                    if (a * b == wanted) return a << 4 | b;
                    if (b > a) break;
                }
            return 255;
        }"""

    def find(wanted: int) -> int:
        for a in range(5):
            for b in range(4):
                if a * b == wanted:
                    return a << 4 | b
                if b > a:
                    break
        return 255

    assert image("return find(u32(column));", before) == [find(n) for n in range(16)]


def test_a_counter_is_varying_after_lanes_left_at_different_times():
    body = "u32 n = 0; while (n < 9) { if (n > u32(column)) break; n++; } return n;"
    assert image(body) == [min(n + 1, 9) for n in range(16)]


@pytest.mark.parametrize(
    "start, condition, step, rounds",
    [
        ("u32 i = 0", "i < 6", "i++", 6),
        ("u32 i = 0", "i <= 6", "i++", 7),
        ("u32 i = 0", "i < 7", "i += 2", 4),
        ("u32 i = 0", "i <= 7", "i += 2", 4),
        ("i32 i = 5", "i > 0", "i--", 5),
        ("i32 i = 5", "i >= 0", "i--", 6),
        ("i32 i = -3", "3 > i", "i += 3", 2),
        ("u32 i = 9", "i < 6", "i++", 0),
        ("u32 i = 4294967290", "i <= 4294967294", "i++", 5),
    ],
)
def test_counted_loops(start, condition, step, rounds):
    body = f"u32 n = 0; {start}; while ({condition}) {{ n += 1; {step}; }} return n;"
    assert set(image(body)) == {rounds}


def test_a_simple_loop_counter_counts_down_to_zero():
    body = "f16 a = x; for (u32 i in 0..<60) a = sin(a); return u32.bits(q16(a));"
    program = shader(body).program(16, 8)
    assert "MAX" not in names(program)
    first = names(program).index("BRA")
    assert names(program)[first - 2 : first + 1] == ["SFU", "ADD", "BRA"]


def test_a_counter_that_is_read_after_its_loop_counts_down_as_well():
    body = """f16 a = x; u32 n = 3;
        while (n < 60) { if (a > 0.9) break; a = sin(a) + 0.3; n++; } return n;"""
    program = names(shader(body).program(16, 8))
    first = program.index("BRA")
    assert program[first - 1] == "ADD" and "SUB" in program[first:]
    image(body)


@pytest.mark.parametrize(
    "body",
    [
        # Some lanes leave in every round, and others never
        "u32 n = 0; while (n < 12) { if (n * 2 > u32(column)) break; n++; } return n;",
        """u32 n = 0; u32 r = 0; while (n < 12) { if (r > u32(column)) break; r += 3; n++; }
           return n;""",
        # Two ways out, and the counter is read more than once
        """i32 n = -4; u32 r = u32(column); while (n < 9) { r = r * 5 + 1;
           if ((r & 31) == 7) break; if ((r & 15) == 2) break; n++; }
           return u32(n + 4) * 100 + u32.bits(n) + r;""",
        # In another loop, which goes on with the result
        """u32 sum = 0; for (u32 k in 0..<10) { u32 n = 0; u32 r = u32(column) + sum;
           while (n < 11) { if ((r & 7) == 3) break; r = r * 3 + k; n++; } sum += n * k + 1; }
           return sum;""",
        # All lanes leave together, or none does
        "u32 n = 0; u32 r = frame; while (n < 14) { if (r > 40) break; r += 7; n++; } return n;",
        # Steps of more than 1, up and down
        """u32 n = 0; u32 r = 0; while (n < 36) { if (r > u32(column)) break; r += 2; n += 3; }
           return n;""",
        """i32 n = 40; u32 r = 0; while (n > 0) { if (r > u32(column)) break; r++; n -= 2; }
           return u32.bits(n);""",
        "i32 n = 20; while (n > 0) { if (n < i32(column)) break; n--; } return u32.bits(n);",
        # After `return` from the loop
        "for (u32 n in 0..<13) { if (n * n > u32(column)) return n; } return 99;",
    ],
)
def test_counters_that_are_read_after_their_loop(body):
    image(body)


def test_short_loops_are_written_out():
    def branches(rounds: int) -> int:
        body = f"f16 a = x; for (u32 i in 0..<{rounds}) a = sin(a); return u32.bits(a);"
        return names(shader(body).program(16, 8)).count("BRA")

    assert (branches(8), branches(9)) == (1, 2)


@pytest.mark.parametrize("value, bits", [("0.5_q16", 0x8000), ("0.5_f16", 0x3800), ("1", 1)])
def test_the_bits_of_a_variable_that_turns_out_to_be_constant(value, bits):
    type_ = {"0.5_q16": "q16", "0.5_f16": "f16", "1": "i32"}[value]
    body = f"{type_} a = {value}; if (false) a = {type_}(x);"
    assert image(f"{body} return u32.bits(a) ^ u32(column);")[:3] == [bits, bits ^ 1, bits ^ 2]


def test_scalars_of_one_side_survive_the_other_side():
    """Both sides of a varying `if` run one after the other, so they cannot share an sGPR."""
    body = """
        uniform u32 a = frame + 5;
        u32 r;
        if (x > 0.0) { uniform u32 b = frame * 7 + 9; r = b + u32(column); }
        else r = a;
        return r + a;"""
    assert image(body) == [10] * 8 + [9 + n + 5 for n in range(8, 16)]


def test_values_that_swap_in_a_loop():
    body = "u32 a = 1; u32 b = u32(column); for (u32 i in 0..<3) { u32 c = a; a = b; b = c; }"
    assert image(body + " return a * 100 + b;") == [100 * n + 1 for n in range(16)]


def test_a_choice_between_constants_gets_its_type_from_its_context():
    assert image("return u32.bits(if (x > 0.0) 1.5_f16 else 2.0);") == [0x4000] * 8 + [0x3E00] * 8
    assert image(
        "return u32.bits(q16(1_f16 * (if (x > 0.0) 3 else -(if (y > 9.0) 1 else 2))));"
    ) == [
        *[-2 << 16 & 0xFFFFFFFF] * 8,
        *[3 << 16] * 8,
    ]


def test_every_bit_of_an_f16_is_copied():
    """A subnormal number stays what it is, also in a scalar register."""
    body = "f16 a = 0.0; for (u32 i in 0..<5) a = f16.bits(i + 1); return u32.bits(a);"
    assert set(image(body)) == {5}


def test_a_constant_condition_costs_nothing():
    body = "if (width > 8) return frame; for (u32 i in 0..<9) if (x > y) return i; return 1;"
    assert set(image(body)) == {0}
    assert names(shader(body).program(16, 8)) == names(shader("return frame;").program(16, 8))


def test_a_uniform_condition_for_single_lanes():
    """A bool that all lanes share is in an sGPR, and a varying one is in a predicate."""
    body = """
        bool a = row > 5;
        u32 r = 0;
        for (u32 i in 0..<3) {
            if (a && column > 3) r++;
            a = frame == i + 1;
        }
        return if (a || column > 9) r + 1 else 0;"""
    assert image(body) == [0] * 10 + [1] * 6


def test_more_conditions_than_predicates():
    """There are 7 predicates, so the others wait in vector registers."""
    body = " ".join(f"bool b{n} = (u32(column) >> {n} & 1) == 1;" for n in range(4))
    body += " ".join(f"bool c{n} = column > {n};" for n in range(8))
    body += "u32 r = 0; for (u32 i in 0..<2) {"
    body += " ".join(f"if (b{n}) r += {1 << n}; b{n} = !b{n};" for n in range(4))
    body += " ".join(f"r += if (c{n}) 16 else 0;" for n in range(8)) + "} return r;"
    assert image(body) == [15 + 32 * min(n, 8) for n in range(16)]


# Vectors and the use of registers ----------------------------------------------------------------


@pytest.mark.parametrize(
    "text, wanted",
    [
        ("(v + w).x", 5),
        ("(v * w).z", 18),
        ("(v * 2.0 - 1.0).y", 3),
        ("(12.0 / v).z", 4),
        ("(-v).y", -2),
        ("v.zyx.x", 3),
        ("v.bgr.z", 1),
        ("dot(v, w)", 32),
        ("dot(v.xy, w.yz)", 17),
        ("length(vec2(3.0, 4.0))", 5),
        ("length(v - v)", 0),
        ("normalize(vec2(0.0, -3.0)).y", -1),
        ("max(v, 2.5).x", 2.5),
        ("mix(v, w, 0.5).y", 3.5),
        ("(if (v.x > 0.0) v else w).y", 2),
        ("vec4(v.yz, 7.0, 8.0).w", 8),
        ("vec4(9.0).z", 9),
        ("turned(v).x", 3),
        ("changed(v).x + changed(v).y * 100.0", 1201),
        ("powers(v).z", 81),
    ],
)
def test_vectors(text, wanted):
    before = """
        param vec3 v = vec3(1.0, 2.0, 3.0);
        param vec3 w = vec3(4.0, 5.0, 6.0);
        vec3 turned(vec3 a) { return a.zxy; }
        vec3 changed(vec3 a) { a.y += 10.0; a.xz *= 1.0; return a; }
        vec3 powers(vec3 a) { for (u32 i in 0..<2) a *= a; return a; }"""
    assert one(text, "f16", before) == f16_word(wanted)


def f16_word(value: float) -> int:
    return int.from_bytes(struct.pack("<e", value), "little")


def test_a_vector_parameter_has_a_word_for_each_element():
    s = shader("return u32(a.y) + b;", "param vec2 a = vec2(1.0, 7.0); param u32 b = 100;")
    assert s.names == ("a.x", "a.y", "b") and len(s.parameters) == 3
    assert set(simulate(s, 8, 8)[0]) == {107}


def test_a_folded_factor_does_not_lose_a_part_of_the_sum():
    body = "return u32.bits(i32.fma(column, 3_i32, 100_i32) * 1_i32 + 7_i32);"
    assert image(body) == [107 + 3 * n for n in range(16)]
    body = "return u32.bits(q16.fma.rnd(time, 2.0_q16, 3.0) * 1.0 + 4.0);"
    assert set(image(body)) == {7 << 16}


def test_neutral_numbers_need_no_instruction():
    for text in ("x + 0.0", "0.0 + x", "x - 0.0", "x * 1.0", "1.0 * x"):
        assert len(values(shader(f"return u32.bits({text});"))) == len(
            values(shader("return u32.bits(x);"))
        )
    assert one("0.0 - 2.5_f16", "f16") == f16_word(-2.5)


def test_uniform_parts_of_a_sum_are_added_once():
    body = "uniform i32 a = i32(frame); return u32.bits(9 - column + a - 1 - (5 - a) - row);"
    inside = in_the_loop(shader(body).program(16, 8))
    assert sum(name.startswith(("ADD", "SUB")) for name in inside) <= 4  # 3 are for the loop
    assert image(body) == [3 - n & 0xFFFFFFFF for n in range(16)]


def test_what_both_sides_of_an_if_compute_is_computed_once():
    body = """
        f16 a = f16(column);
        f16 b = 0.0;
        if (x > 0.0) { f16 s = sin(a * 3.0); b = cos(s) + a; }
        else { f16 s = sin(a * 3.0); b = sqrt(s * s) - a; }
        return u32.bits(b);"""
    assert names(shader(body).program(16, 8)).count("SFU") == 3  # sin, cos and rsq
    image(body)


def test_an_empty_else_does_not_touch_exec():
    program = CompiledShader.load(ROOT / "programs/shaders/ball.pcc").program(16, 8)
    pairs = list(zip(program.instrs, program.instrs[1:], strict=False))
    assert not [a for a, b in pairs if a.name == b.name == "SETEXEC"]


def test_a_short_if_does_not_touch_exec():
    short = shader("f16 a = x; if (x > y) a *= 0.5; return u32.bits(a);").program(16, 8)
    assert not {"SAVEXEC", "SETEXEC"} & set(names(short))
    long = "f16 a = x; if (x > y) a = sin(cos(sin(a))); return u32.bits(a);"
    assert "SAVEXEC" in names(shader(long).program(16, 8))


def test_constants_go_into_the_instructions_that_read_them():
    """ISA-090: 16 bits, extended with their sign, on whatever side of the operator they stand."""

    def text(body: str) -> str:
        return shader(body).program(16, 8).text()

    found = text("u32 a = u32(column); return ((1000 ^ a) * 3001 & 0xFFFFFF00) ^ 70000;")
    for wanted in (r"XOR\.u32 .*, 1000\n", r"MUL\.u32 .*, 3001\n", r"AND\.u32 .*, -256\n"):
        assert re.search(wanted, found), wanted
    assert "0x00011170" in found  # too large
    assert found.count("MOVI") == text("return u32(column) ^ 70000;").count("MOVI")

    found = text("f16 x = f16(column); return u32.bits(x * 3.14 + 100.5);")
    three, hundred = f16_word(3.14), f16_word(100.5)
    # There is room for one of them. The other one stays in a register.
    assert re.search(rf"FMA\.f16 .*, {three:#06x}, s\d+\n", found)
    assert re.search(rf"MOVI s\d+, {hundred:#010x}\n", found)


def test_constants_are_loaded_again_if_there_are_too_few_scalar_registers():
    body = "u32 a = u32(column); u32 r = 0;"
    body += " ".join(f"r = (r ^ a) * {1000 + n} + {2000 + n};" for n in range(50))
    program = shader(body + " return r;").program(16, 8)
    loads = in_the_loop(program).count("MOVI")
    assert 0 < loads < 60
    found = []
    for a in range(16):
        r = 0
        for n in range(50):
            r = ((r ^ a) * (1000 + n) + 2000 + n) & 0xFFFFFFFF
        found.append(r)
    assert image(body + " return r;") == found


def test_the_listing_shows_each_line_and_what_runs_per_row():
    text = listing(shader("f16 a = sin(y);\n return u32(column) +\n u32.bits(q16(a));"), 16, 8)
    row, pixels = text.split("-- for 8 pixels --")
    assert "SFU.f16.sin" in row and "ADD.u32" in pixels
    assert "test.pcc:2: pixel u32 test(f16 x, f16 y) { f16 a = sin(y);" in row
    assert "test.pcc:3: return u32(column) +" in pixels
    assert text.endswith("-- once per row --\n" + text.split("\n")[-2] + "\n")


def test_the_listing_shows_the_constants_of_an_f16_as_numbers():
    text = listing(shader("return u32.bits(x * 20.25 - 0.15) + 12345;"), 16, 8)
    # The instruction says its type, and MOVI does not (DEC-120).
    assert ", 20.25, " in text and ", -0.15_f16\n" in text
    assert ", 12345\n" in text  # an integer stays as it is


def test_nothing_waits_for_a_load_if_something_else_can_run():
    body = "return p * 3 + frame * 5 + buttons;"
    program = shader(body, "param u32 p = 1;").program(16, 8)
    loads = 0
    for a, b in zip(program.instrs, program.instrs[1:], strict=False):
        if a.name == "LD":
            loads += 1
            assert a.rd not in (b.rs1, b.rs2, b.rs3)
    assert loads == 4


def test_an_order_that_needs_too_many_registers_is_not_used(monkeypatch):
    """The order of the source needs a few registers here, and the other one more than there are."""
    body = "u32 r = 0;" + "".join(f"r ^= u32.bits(sin(x * {n}.0));" for n in range(1, 40))
    wanted = image(f"{body} return r;")
    monkeypatch.setitem(registers.LIMITS, "v", 9)
    monkeypatch.setattr(emit, "schedule", backwards)
    assert image(f"{body} return r;") == wanted


def backwards(code, costs):
    """Another correct order: results take so long that everything else comes first."""
    return schedule(code, replace(costs, latency=dict.fromkeys(costs.latency, 100_000)))


def ordered(nodes: list[machine.Node], **latency: int) -> list[int]:
    """The places that the nodes had before, in their new order."""
    costs = load_costs()["ecp5_85f"]
    found = schedule(nodes, replace(costs, latency={**costs.latency, **latency}))
    return [next(n for n, node in enumerate(nodes) if node is one) for one in found]


def test_the_order_follows_the_costs_of_the_target():
    """The chain of the load comes first only if loads are slower than the other chain."""
    a, b, c, d, e = (machine.Register("v", "u32") for _ in range(5))
    zero = machine.Operand(None, "u32")
    nodes = [
        machine.Node("MUL", ("u32",), a, [zero, zero]),
        machine.Node("MUL", ("u32",), b, [machine.Operand(a, "u32"), zero]),
        machine.Node("LD", ("b32", "glob"), c, [zero, zero], 0),
        machine.Node("ADD", ("u32",), d, [machine.Operand(b, "u32"), machine.Operand(c, "u32")]),
        machine.Node("ADD", ("u32",), e, [machine.Operand(d, "u32"), zero]),
    ]
    assert ordered(nodes, memory=1, multiply=50) == [0, 2, 1, 3, 4]
    assert ordered(nodes, memory=500, multiply=50) == [2, 0, 1, 3, 4]


def test_a_new_value_waits_for_those_who_read_the_old_one():
    a, b, c, old = (machine.Register("v", "u32") for _ in range(4))
    zero = machine.Operand(None, "u32")
    nodes = [
        machine.Node("LD", ("b32", "glob"), a, [zero, zero], 0),
        machine.Node("ADD", ("u32",), b, [machine.Operand(a, "u32"), machine.Operand(old, "u32")]),
        machine.Node("MOVI", (), old, [], 5),
        machine.Node("ADD", ("u32",), c, [machine.Operand(b, "u32"), machine.Operand(old, "u32")]),
    ]
    assert ordered(nodes) == [0, 1, 2, 3]


# Random programs --------------------------------------------------------------------------------


class Random:
    """Writes a legal shader without control flow, whose statements use everything before them."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.names = {
            "f16": ["x", "y"],
            "i32": ["column", "row"],
            "u32": ["frame", "p"],
            "q16": ["time"],
            "q24": ["q"],
        }

    def literal(self, type_: str) -> str:
        if type_ == "u32":
            return str(self.rng.choice([0, 1, 1, 7, 255, 0xFFFFFFFF, self.rng.randrange(1 << 32)]))
        if type_ == "i32":
            return f"({self.rng.choice([0, 1, -1, 100, self.rng.randrange(-(1 << 31), 1 << 31)])})"
        if self.rng.random() < 0.1:
            return self.rng.choice(["0.0", "1.0"])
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
        one = {"i32": "1_i32", "u32": "1"}.get(type_, "1.0")
        factor = rng.choice([one, self.typed(type_)])
        forms += [f"({a} * {factor} + {c})", f"({c} + {b} - {self.typed(type_)})"]
        forms += [f"({a} * {b} - {c})", f"({c} - {a} * {rng.choice([b, f'({factor} * {b})'])})"]
        if type_ != "u32":
            fused = f"{'' if type_ == 'f16' else type_ + '.'}fma({a}, {b}, {c})"
            forms += [fused, f"({fused} * {one} {rng.choice('+-')} {b})"]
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
            forms += [f"{type_}.rnd({self.value('f16', depth - 1)})", f"(~{a})"]
            n, unlike = rng.randrange(32), "i32" if type_ == "u32" else "u32"
            forms += [f"({a} + ({b} >> {n}))", f"(({a} >> {n}) - {self.typed(type_)})"]
            forms += [f"({c} - ({a} >> {n}))", f"(({a} * {self.typed(type_)}) << {n})"]
            forms.append(f"({a} + {type_}({unlike}({b}) >> {n}))")
            forms.append(f"({c} + (({a} * {b}) << {n}))")
        if type_ == "u32":
            forms += [f"({a} / {rng.randrange(1, 1 << 32)})", f"({a} % 16)"]
        else:
            forms += [f"(-{a})", f"abs({a})"]
        if type_ in ("q16", "q24"):
            i = self.value("i32", depth - 1)
            forms += [f"({a} * {i} + {b})", f"{type_}.fma({a}, {i}, {b})", f"fract({a})"]
        return rng.choice(forms)

    def typed(self, type_: str) -> str:
        return f"{type_}({self.literal(type_)})"

    def shader(self) -> CompiledShader:
        lines = []
        for n in range(6):
            type_ = self.rng.choice(list(self.names))
            lines.append(f"{type_} v{n} = {self.value(type_, 2)};")
            self.names[type_].append(f"v{n}")
        return shader(f"{' '.join(lines)} return {self.everything()};", PARAMETERS)

    def everything(self) -> str:
        return " ^ ".join(f"u32.bits({name})" for kind in self.names.values() for name in kind)


PARAMETERS = "param u32 p = 0x12345678; param q24 q = -1.625;"


class RandomFlow(Random):
    """Adds `if`, loops, `break`, `continue`, `return` and bools, nested in each other."""

    def __init__(self, seed: int):
        super().__init__(seed)
        self.count = 0
        self.free: list[tuple[str, str]] = []  # variables that may change, with their types
        self.bools: list[str] = []

    def new(self) -> str:
        self.count += 1
        return f"v{self.count}"

    def choice(self, a: str, b: str) -> str:
        """`if` or `match`. Neither side of an `if` can be another one."""
        rng, test = self.rng, self.condition(0)
        kind = "match" if "(if" in (a[:3], b[:3]) else rng.choice(["if", "if", "match", "value"])
        if kind == "if":
            return f"(if ({test}) {a} else {b})"
        if kind == "match":
            return f"match {{ {test} => {a}, {self.condition(0)} => {b}, else => {a} }}"
        value = rng.choice(["column & 3", "row & 3", "i32(p & 3)"])
        numbers = rng.sample(range(5), 2)
        return f"match ({value}) {{ {numbers[0]} => {a}, {numbers[1]} => {b}, else => {b} }}"

    def condition(self, depth: int = 1) -> str:
        rng = self.rng
        if depth and rng.random() < 0.4:
            a, b = self.condition(depth - 1), self.condition(depth - 1)
            forms = [f"({a} && {b})", f"({a} || {b})", f"!{a}", f"({a} != {b})", f"({a} == {b})"]
            return rng.choice([*forms, self.choice(a, b)])
        if self.bools and rng.random() < 0.3:
            return rng.choice(self.bools)
        if rng.random() < 0.6:  # often true for some lanes only, or for some rows only
            name, most = rng.choice([("column", 16), ("row", 16), ("(column & 7)", 8)])
            return f"({name} {rng.choice(['<', '>', '==', '!=', '<='])} {rng.randrange(most)})"
        type_ = rng.choice(list(self.names))
        op = rng.choice(["<", "<=", ">", ">=", "==", "!="])
        return f"({self.value(type_, 1)} {op} {self.value(type_, 0)})"

    def value(self, type_: str, depth: int) -> str:
        if depth and self.rng.random() < 0.1:
            a, b = self.value(type_, depth - 1), self.value(type_, depth - 1)
            return self.choice(a, b)
        return super().value(type_, depth)

    def block(self, depth: int, loops: int, inner: bool = True) -> str:
        """Statements in braces. What they declare is not known after them."""
        names = {type_: list(found) for type_, found in self.names.items()}
        free, bools = list(self.free), list(self.bools)
        text = " ".join(self.statement(depth, loops) for _ in range(self.rng.randrange(1, 5)))
        if inner and self.rng.random() < 0.35:
            text += self.exit(loops)
        self.names, self.free, self.bools = names, free, bools
        return f"{{ {text} }}"

    def exit(self, loops: int) -> str:
        kinds = ["break;", "continue;"] * 2 if loops else []
        return " " + self.rng.choice([*kinds, f"return {self.everything()};"])

    def statement(self, depth: int, loops: int) -> str:
        rng = self.rng
        kind = rng.choice(["new", "set", "set", "bool", "if", "if", "if", "loop", "loop"])
        if kind == "bool":
            name, text = self.new(), self.condition()
            self.bools.append(name)
            return f"bool {name} = {text};"
        if kind == "set" and self.bools and rng.random() < 0.2:
            return f"{rng.choice(self.bools)} = {self.condition()};"
        if kind == "set" and self.free:
            name, type_ = rng.choice(self.free)
            return f"{name} = {self.value(type_, 1)};"
        if kind == "if" and depth:
            text = f"if ({self.condition()}) {self.block(depth - 1, loops)}"
            if rng.random() < 0.5:
                text += f" else {self.block(depth - 1, loops, inner=False)}"
            return text
        if kind == "loop" and depth:
            return self.loop(depth, loops)
        type_ = rng.choice(list(self.names))
        name, text = self.new(), self.value(type_, 1)
        self.names[type_].append(name)
        self.free.append((name, type_))
        return f"{type_} {name} = {text};"

    def loop(self, depth: int, loops: int) -> str:
        """Every loop ends, because nothing else changes its counter."""
        rng, name = self.rng, self.new()
        limit = rng.choice(
            [str(rng.randrange(6)), "(p & 3)", "(u32(column) & 3)", "(u32(row) & 3)"]
        )
        self.names["u32"].append(name)
        body = self.block(depth - 1, loops + 1, inner=False)
        self.names["u32"].remove(name)
        form = rng.randrange(3)
        if form == 0:
            step = rng.choice(["", " step 2", " step 3"])
            return f"for (u32 {name} in 0..<{limit}{step}) {body}"
        start = f"u32 {name} = 0;"
        more = rng.choice(["", f" && {self.condition(0)}"])
        body = f"{{ {name}++; {body} }}"
        if form == 1:
            return f"{start} while ({name} < {limit}{more}) {body}"
        return f"{start} do {body} while ({name} < {limit}{more});"

    def shader(self) -> CompiledShader:
        first = " ".join(self.statement(0, 0) for _ in range(3))
        return shader(f"{first} {self.block(3, 0, False)} return {self.everything()};", PARAMETERS)


@pytest.mark.parametrize("seed", range(60))
def test_random_programs(seed):
    agree(Random(seed).shader(), seed)


class RandomVectors(RandomFlow):
    """Does the same to two or three f16 at a time, as with vectors.

    Some of them hold bits that no f16 instruction would give, such as those of a denormal.
    """

    known = "x"

    def __init__(self, seed: int):
        super().__init__(seed)
        self.groups: list[list[str]] = [["x", "f16(column)"], ["x", "y"]]

    def block(self, depth: int, loops: int, inner: bool = True) -> str:
        groups = list(self.groups)
        text = super().block(depth, loops, inner)
        self.groups = groups
        return text

    def statement(self, depth: int, loops: int) -> str:
        rng = self.rng
        if rng.random() < 0.4:
            return super().statement(depth, loops)
        size = rng.choice([2, 2, 3])
        a, b, c = ([rng.choice(g)] * 3 if rng.random() < 0.2 else (g * 2)[:3] for g in self.pick())
        bits = [
            f"f16.bits({rng.choice(['5_u32', '0x8003_u32', '0x7D01_u32', 'u32(column)'])})",
            "0.5",
            self.known,
        ]
        k = rng.choice([[self.typed("f16")] * 3, [self.typed("f16") for _ in range(3)]])
        test = self.condition(0)
        form = rng.choice(
            [
                "{a} + {b}", "{a} - {b}", "{a} * {b} + {c}", "{a} * {k} + {b}", "max({a}, {b})",
                "min({a}, {k})", "{b} - {a} * {k}",
                "{a} * {b} - {c}", "{c} - {a} * ({k} * {b})",
                "(if ({test}) {a} else {b})", "cos({a})", "{bits}",
                "f16(i32({a}))", "{a} * {b}", "f16.bits(u32.bits({a}))",
            ]
        )  # fmt: skip
        known = [g for g in self.groups if all((n, "f16") in self.free for n in g)]
        old = rng.choice(known) if known and rng.random() < 0.6 else None
        names = old or [self.new() for _ in range(size)]
        lines = []
        for n, name in enumerate(names):
            parts = {"a": a[n], "b": b[n], "c": c[n], "k": k[n], "bits": rng.choice(bits)}
            text = form.format(**parts, test=test)
            lines.append(f"{name} = {text};" if old else f"f16 {name} = {text};")
        if not old:
            self.names["f16"] += names
            self.free += [(name, "f16") for name in names]
            self.groups.append(names)
        return " ".join(lines)

    def pick(self) -> list[list[str]]:
        return [self.rng.choice(self.groups[-4:]) for _ in range(3)]  # what is new, so chains form

    def shader(self) -> CompiledShader:
        parts = [self.statement(0, 0) for _ in range(6)]
        for _ in range(3):
            parts += [self.block(2, 0, False), self.statement(0, 0), self.statement(0, 0)]
        return shader(f"{' '.join(parts)} return {self.everything()};", PARAMETERS)


@pytest.mark.parametrize("seed", range(150))
def test_random_programs_with_values_that_share_registers(seed):
    agree(RandomVectors(seed).shader(), seed)


@pytest.mark.parametrize("seed", range(150))
def test_random_programs_with_control_flow(seed):
    agree(RandomFlow(seed).shader(), seed)


@pytest.mark.parametrize("seed", range(200, 230))
@pytest.mark.parametrize("scalars, predicates, short", [(36, 3, 4), (64, 4, 1000)])
def test_random_programs_with_few_registers(seed, scalars, predicates, short, monkeypatch):
    monkeypatch.setitem(registers.LIMITS, "s", scalars)
    monkeypatch.setitem(registers.LIMITS, "p", predicates)
    monkeypatch.setattr(machine, "SHORT", short)
    agree(RandomFlow(seed).shader(), seed)


def agree(s: CompiledShader, seed: int, width: int = 16, height: int = 16) -> None:
    """The program, its tree, and its tree before any optimization agree on every bit."""
    at = (width, height, 12345, 3 * SECOND + 77)
    pixels, _ = simulate(s, *at, seed=seed)
    assert pixels == interpret(s, *at), s.source.text
    assert pixels == interpret(s, *at, fast=False), s.source.text


def test_the_command_draws_a_file(tmp_path):
    source, png = tmp_path / "blue.pcc", tmp_path / "blue.png"
    command = [
        sys.executable,
        "-m",
        "programs",
        str(source),
        "--size",
        "16",
        "8",
        "--png",
        str(png),
    ]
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


def test_rounds_behind_a_break_that_always_happens_are_dropped():
    """What they compute was moved to a place that runs, and read a register without a value."""
    body = """u32 s = 0;
    for (n in 0..<3) { if (column == 3) break; s = s * 3 + 11; }
    for (k in 0..<3) { if (k == 0) break; s = s * 3 + 5; }
    return s;"""
    s = shader(body)
    agree(s, 1)
    assert simulate(s, 8, 8, 12345, 3 * SECOND)[0][:8] == [143, 143, 143, 0, 143, 143, 143, 143]
