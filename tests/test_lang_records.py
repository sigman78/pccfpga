"""Records as values (DEC-121). Each field is a variable of its own, and costs nothing."""

import re

import pytest

from lang.kernel import CompiledKernel
from lang.shader import CompiledShader
from lang.source import CompileError, Source
from shader.unit import SECOND, simulate
from tests.test_lang import PARAMETERS, RandomFlow, RandomVectors, agree, error, one, shader

SEA = """
struct Sea { vec2 at; vec2 slope; f16 height; };
struct Boat { Sea sea; u32 color; bool sails; };
"""


def words(s: CompiledShader) -> list[int]:
    return s.program(16, 8).words()


# The same program with a record, and with a variable for each field.
TWINS = {
    "a value": (
        "Sea s = { vec2(x, y), vec2(1.0, x), y }; return u32.bits(s.at.y * s.slope.y + s.height);",
        "vec2 a = vec2(x, y); vec2 b = vec2(1.0, x); f16 c = y; return u32.bits(a.y * b.y + c);",
    ),
    "a loop whose rounds are not known": (
        """Sea s = { vec2(x, y), vec2(0.0), 1.0 };
        while (s.height < y * 9.0) { s.at.x += s.height; s.height *= 1.5; s.slope = s.at.yx; }
        return u32.bits(s.at.x + s.slope.y) ^ u32.bits(s.height);""",
        """vec2 a = vec2(x, y); vec2 b = vec2(0.0); f16 c = 1.0;
        while (c < y * 9.0) { a.x += c; c *= 1.5; b = a.yx; }
        return u32.bits(a.x + b.y) ^ u32.bits(c);""",
    ),
    "only some lanes": (
        """Sea s = { vec2(x, y), vec2(0.0), 1.0 };
        if (x > y) { s.at.y = 2.0; s.slope -= s.at; } else s.height = x;
        return u32.bits(s.at.y + s.slope.x * s.height);""",
        """vec2 a = vec2(x, y); vec2 b = vec2(0.0); f16 c = 1.0;
        if (x > y) { a.y = 2.0; b -= a; } else c = x;
        return u32.bits(a.y + b.x * c);""",
    ),
    "a record in a record": (
        """Boat b = { { vec2(x, y), vec2(y, x), x }, 7, x > 0.0 };
        for (n in 0..<frame % 8) {
            b.sea.at.x += b.sea.height; b.color += 3; b.sea.slope.yx = b.sea.at;
        }
        b.sails = !b.sails;
        return if (b.sails) b.color else u32.bits(b.sea.slope.y - b.sea.at.y);""",
        """vec2 a = vec2(x, y); vec2 b = vec2(y, x); f16 c = x; u32 d = 7; bool e = x > 0.0;
        for (n in 0..<frame % 8) { a.x += c; d += 3; b.yx = a; }
        e = !e;
        return if (e) d else u32.bits(b.y - a.y);""",
    ),
    "a whole record of two": (
        """Sea s = { vec2(x, y), vec2(0.0), 1.0 }; Sea t = { vec2(y), vec2(x), x };
        Sea best = if (x > y) s else t; s = best; s.height += 1.0;
        s = if (y > 0.0) s else { best.slope, s.at, 3.0 };
        return u32.bits(s.at.x + s.slope.y * s.height);""",
        """vec2 a = vec2(x, y); vec2 b = vec2(0.0); f16 c = 1.0;
        a = if (x > y) a else vec2(y); b = if (x > y) b else vec2(x); c = if (x > y) c else x;
        vec2 d = b; f16 e = c + 1.0;
        vec2 f = if (y > 0.0) a else d; vec2 g = if (y > 0.0) b else a;
        f16 h = if (y > 0.0) e else 3.0;
        return u32.bits(f.x + g.y * h);""",
    ),
}


@pytest.mark.parametrize("name", TWINS)
def test_a_record_is_the_same_program_as_single_variables(name):
    record, single = (shader(body, SEA) for body in TWINS[name])
    assert words(record) == words(single)
    agree(record, 1)


def test_functions_take_and_return_records():
    """The caller keeps its own record. A result may come from inside of a loop."""
    functions = """
    Sea add(Sea s, f16 by) { s.height += by; s.at.y -= s.height; return s; }
    Sea found(uniform u32 from) {
        for (n in from..<20) if (n % 8 == 5) return { vec2(f16(n), 2.0), vec2(0.0), 1.0 };
        return { vec2(0.0), vec2(0.0), 0.0, };
    }
    """
    record = shader(
        """Sea s = { vec2(x, y), vec2(0.0), 1.0 }; Sea t = add(add(s, x), 2.0);
        return u32.bits(t.at.y + s.height * t.height);""",
        SEA + functions,
    )
    single = shader(
        """f16 h = 1.0; f16 a = y; h += x; a -= h; h += 2.0; a -= h;
        return u32.bits(a + 1.0 * h);"""
    )
    assert words(record) == words(single)
    for start, wanted in ((0, 5), (6, 13), (14, 0)):
        assert one(f"u32(found({start}).at.x)", before=SEA + functions) == wanted
    assert (
        one("u32(add({ vec2(1.0, 9.0), vec2(0.0), 1.0 }, 2.0).at.y)", before=SEA + functions) == 6
    )


def test_constants_can_be_records():
    before = SEA + "const Sea CALM = { vec2(1.0, 2.0), vec2(3.0), 4.0 }; const TWO = CALM.at.y;"
    assert one("u32(CALM.slope.x + CALM.height + TWO)", before=before) == 9
    body = "const Boat SMALL = { CALM, 7, true }; Boat b = SMALL; b.color++; return b.color;"
    assert words(shader(body, before)) == words(shader("return 8;"))


def test_a_field_can_have_the_name_of_an_element():
    """`xy` and `r` are elements of a vector, but here they are fields. So is `length`."""
    before = "struct Odd { vec2 xy; f16 r; i32 length; }; struct globals { Odd x; };"
    text = "Odd o = { vec2(1.0, 2.0), 3.0, 4 }; o.xy.x = 5.0; o.r += o.xy.y; o.length++; "
    text += "globals g = { o }; g.x.xy.y = 10.0; "
    text += "return u32(g.x.xy.x + g.x.xy.y + g.x.r) + u32(g.x.length);"
    assert words(shader(text, before)) == words(shader("return 25;"))


def test_fields_that_nobody_reads_cost_nothing():
    text = "Sea s = { vec2(sin(x), cos(x)), vec2(sqrt(y)), x }; return u32.bits(s.height);"
    assert words(shader(text, SEA)) == words(shader("return u32.bits(x);"))


def test_a_loop_leaves_the_fields_alone_that_it_does_not_assign():
    """They stay uniform, although lanes leave the loop in different rounds. So with vectors."""
    loop = "while (s.height < x * 9.0) { s.height += 1.0; s.slope.x += x; }"
    text = "Sea s = { vec2(y), vec2(y), 1.0 };"
    more = "uniform vec2 a = s.at; uniform f16 b = s.slope.y; return u32.bits(a.x + b + s.slope.x);"
    agree(shader(f"{text} {loop} {more}", SEA), 1)
    assert "`b` is uniform" in error(f"{text} {loop.replace('slope.x', 'slope.y')} {more}", SEA)
    # Here the loop has an `s` of its own.
    inner = "while (s.height > 1.0) { vec3 s = vec3(x); s.z = y; break; }"
    hidden = shader(f"{text} {inner} return u32.bits(s.at.x);", SEA)
    assert words(hidden) == words(shader("return u32.bits(y);"))


def test_a_uniform_record_promises_it_for_each_field():
    assert "`s.slope.x` is uniform, but this value is varying" in error(
        "uniform Sea s = { vec2(y), vec2(x), y }; return 0;", SEA
    )
    body = "Sea s = { vec2(y), vec2(x), y }; uniform vec2 at = s.at; return u32.bits(at.x);"
    assert words(shader(body, SEA)) == words(shader("return u32.bits(y);"))


def test_a_kernel_reads_and_writes_the_fields_one_by_one():
    """Records in memory stay places, next to records that are values."""
    text = """
    struct Point {{ i32 x; i32 y; }};
    struct Line {{ Point from; Point to; }};
    Point middle(global Line line) {{
        return {{ line.from.x + line.to.x >> 1, line.from.y + line.to.y >> 1 }};
    }}
    kernel void test(global Line lines[], global Point out[]) {{ {} }}
    """
    record, single = (
        CompiledKernel(Source("test.pcc", text.format(body)), "test").program().words()
        for body in (
            "Point p = middle(lines[column]); out[column].x = p.x; out[column].y = p.y;",
            """i32 x = lines[column].from.x + lines[column].to.x >> 1;
            i32 y = lines[column].from.y + lines[column].to.y >> 1;
            out[column].x = x; out[column].y = y;""",
        )
    )
    assert record == single


@pytest.mark.parametrize(
    "body, message",
    [
        ("Sea s = { vec2(x), vec2(y) }; return 0;", "a `Sea` has 3 fields, not 2: at, slope, h"),
        ("Sea s = { x, vec2(y), y }; return 0;", "`at` must be vec2 but is f16"),
        ("Sea s = { vec2(x), vec2(y), row }; return 0;", "`height` must be f16 but is i32"),
        ("Sea s = 1.0; return 0;", "must be Sea but is a number; make one with { at, slope, h"),
        ("Sea s = vec2(x); return 0;", "`s` must be Sea but is vec2"),
        ("Sea s; s.at = vec2(x); return u32(s.height);", "`s.height` has no value yet"),
        ("Sea s; s.at.x = x; Sea t = s; return 0;", "`s.at.y` has no value yet"),
        ("Lake s = { x }; return 0;", "unknown type `Lake`"),
        ("vec2 v = { x, y }; return 0;", "`{ }` makes a record, but this must be vec2"),
        ("return u32({ x, y }.x);", "nothing here says which record"),
        ("const S = { 1, 2 }; return 0;", "nothing here says which record"),
        ("@ return u32(s.depth);", "a `Sea` has no field `depth`, but: at, slope, height"),
        ("@ s.depth = x; return 0;", "a `Sea` has no field `depth`"),
        ("@ s.at.z = x; return 0;", "a vec2 has only 2 elements"),
        ("@ s.at.xx = s.at; return 0;", "an element can only be changed once"),
        ("@ s.height.x = x; return 0;", "only a vector has elements"),
        ("@ s.at.xy.x = x; return 0;", "only an element or a field can be changed here"),
        ("@ s += s; return 0;", "`+` needs numbers, not Sea"),
        ("@ return if (s == s) 1 else 0;", "`==` needs numbers, not Sea; compare the fields"),
        ("@ return u32.bits(-s);", "`-` needs a number, not Sea"),
        ("@ return u32(sin(s));", "`sin` needs a number, not Sea; take a field, such as .at"),
        ("@ return u32(vec2(s, x).x);", "must be f16 but is Sea; take a field"),
        ("@ return if (s) 1 else 0;", "a condition must be bool but is Sea; take a field"),
        ("@ return s;", "the result must be u32 but is Sea"),
        ("@ s = if (x > y) s else 1.0; return 0;", "must be Sea but is a number"),
        ("@ Boat b = { s, 1, true }; b.sea = b; return 0;", "must be Sea but is Boat"),
        ("const Sea C = { vec2(1.0), vec2(1.0), 1.0 }; C.at.x = x; return 0;", "is constant"),
        ("const Sea C = { vec2(x), vec2(1.0), 1.0 }; return 0;", "`x` is a variable"),
        ("Many m = { 1 }; return 0;", "stays in memory, because it has the array `a`"),
        ("Small m = { 1 }; return 0;", "stays in memory, because it has `a`, and a u8 is no val"),
    ],
)
def test_mistakes(body, message):
    before = f"{SEA} struct Many {{ u32 a[3]; }}; struct Small {{ u8 a; }};"
    assert message in error(body.replace("@", "Sea s = { vec2(x), vec2(y), y };"), before)


@pytest.mark.parametrize(
    "before, message",
    [
        ("struct A { B b; }; struct B { vec2 v; A a; };", "cannot be"),
        ("struct A { vec2 v; u32 n[3]; };", "a `A` cannot be in memory, because it has `v`"),
        ("struct A { vec2 v; f16 v; };", "there already is a field `v`"),
        ("struct A { vec2 v; Thing t; };", "unknown type `Thing`"),
        ("struct A { vec2 v; }; void f(global A a[]) { }", "a `A` cannot be in memory"),
        ("Thing f() { return { 1 }; }", "unknown type `Thing`"),
        ("void f(Thing a) { }", "unknown type `Thing`"),
        (
            "struct A { vec4 a; f16 b; }; void f(A a, uniform A b) { uniform A c = a; }",
            "c.a",
        ),
    ],
)
def test_mistakes_outside_of_the_shader(before, message):
    assert message in error("return 0;", before)


@pytest.mark.parametrize(
    "body, message",
    [
        (
            "Point p = lines[column].from;",
            "a record in memory is no value; take a field, such as .x",
        ),
        ("Point p; p = lines[column].from;", "a record in memory is no value"),
        ("Point p = { 1, 2 }; lines[column].from = p;", "this is a whole record; take a field"),
        ("lines[column].from = { 1, 2 };", "this is a whole record; take a field"),
        ("Point p = { 1, 2 }; place(p);", "must be global Point but is Point; only a parameter"),
        ("value(lines[column].from);", "a record in memory is no value"),
    ],
)
def test_memory_and_values_do_not_mix(body, message):
    text = f"""struct Point {{ i32 x; i32 y; }}; struct Line {{ Point from; Point to; }};
    void place(global Point p) {{ }} void value(Point p) {{ }}
    kernel void test(global Line lines[]) {{ {body} }}"""
    with pytest.raises(CompileError) as e:
        CompiledKernel(Source("test.pcc", text), "test").program()
    assert message in str(e.value)


def test_the_host_cannot_pass_a_record_as_a_value():
    text = "struct A { u32 a; }; kernel void test(A a) { }"
    with pytest.raises(CompileError, match="the host cannot pass a A"):
        CompiledKernel(Source("test.pcc", text), "test").program()


def in_records(text: str) -> tuple[str, str, str]:
    """A random program with all its variables in one record, some of them in a record in it. Also
    the same with plain variables that stand at the start, because their place may matter, too."""
    declared = r"\b(f16|i32|u32|q16|q24|bool) (v\d+) ="
    found = re.findall(declared, text)
    outer = " ".join(f"{type_} {name};" for type_, name in found[::3])
    inner = " ".join(f"{type_} {name};" for n, (type_, name) in enumerate(found) if n % 3)
    places = {
        name: f"all.more.{name}" if n % 3 else f"all.{name}" for n, (_, name) in enumerate(found)
    }
    text = re.sub(declared, r"\2 =", text)
    record = re.sub(r"\bv\d+\b", lambda m: places.get(m[0], m[0]), text)
    structs = f"struct More {{ u32 none; {inner} }}; struct All {{ {outer} More more; }};"
    return structs, f"All all; {record}", f"{outer} {inner} {text}"


@pytest.mark.parametrize("kind", [RandomFlow, RandomVectors])
@pytest.mark.parametrize("seed", [*range(300, 340), 1015])
def test_random_programs_do_the_same_in_records(kind, seed):
    """`agree` alone would not see a mistake of the checker, but the twin without records does."""
    single = kind(seed).shader()
    structs, body, plain = in_records(single.source.text.split("{", 1)[1].rsplit("}", 1)[0])
    record = shader(body, PARAMETERS + structs)
    assert len(words(record)) == len(words(shader(plain, PARAMETERS)))
    at = (16, 16, 12345, 3 * SECOND + 77)
    assert simulate(record, *at, seed=seed)[0] == simulate(single, *at, seed=seed)[0]
