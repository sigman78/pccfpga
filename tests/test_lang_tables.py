"""Tables of constants, loops over them, and `const` parameters (DEC-123)."""

import random
import re

import pytest

from lang import registers
from lang.kernel import CompiledKernel
from lang.source import CompileError, Source
from shader.unit import SECOND, simulate
from sim.target import load_target
from tests.test_lang import PARAMETERS, RandomFlow, agree, error, interpret, one, shader
from tests.test_lang_records import words

WAVES = """
struct Wave { f16 count; vec2 to; i32 kind; };
const Wave WAVES[] = {
    { 1.5, vec2(1.0, 2.0), 7 },
    { 2.5, vec2(3.0, -1.0), 8 },
    { 0.5, vec2(0.25, 4.0), 9 },
};
const u32 MASKS[3] = { 0xFF, 0xF0F0, 1 << 20 };
const LAST = WAVES.length - 1;
"""

# The same program with a table, and written out by hand.
TWINS = {
    "a loop over the rows": (
        "f16 s = 0.0; for (w in WAVES) s += sin(x * w.count) * w.to.y; return u32.bits(s);",
        """f16 s = 0.0; s += sin(x * 1.5) * 2.0; s += sin(x * 2.5) * -1.0; s += sin(x * 0.5) * 4.0;
        return u32.bits(s);""",
    ),
    "a loop with numbers": (
        "u32 s = frame; for (n, m in MASKS) s = (s ^ m) * u32(WAVES[n].kind + n); return s;",
        """u32 s = frame; s = (s ^ 0xFF) * 7; s = (s ^ 0xF0F0) * 9; s = (s ^ (1 << 20)) * 11;
        return s;""",
    ),
    "rows that are known": (
        "return MASKS[1] + frame * u32(WAVES[LAST].kind) + MASKS[MASKS.length - 1];",
        "return 0xF0F0 + frame * 9 + 0x100000;",
    ),
    "break and continue": (
        """u32 s = 0; for (n, m in MASKS) {
            if (column == n) continue;
            if (row == 5 && n == 1) break;
            s += m;
        } return s;""",
        """u32 s = 0; if (column != 0) s += 0xFF;
        bool left = false;
        if (column != 1) { if (row == 5) left = true; else s += 0xF0F0; }
        if (!left && column != 2) s += 0x100000;
        return s;""",
    ),
    "a table in a function": (
        "const LEAST = 2; const f16 T[LEAST] = { 1.0, 3.0 }; return u32.bits(x * T[0] + T[1]);",
        "return u32.bits(x * 1.0 + 3.0);",
    ),
    "a const parameter": (
        "return u32.bits(by(x, WAVES[1], 1) + by(x, { 1.0, vec2(2.0), 0 }, 0));",
        "f16 a = x * 2.5 * 3.0; f16 b = x * 1.0 * 2.0; return u32.bits(a + b);",
    ),
}
BY = """
f16 by(f16 a, const Wave w, const i32 n) {
    const HALF = w.to.x / 2.0;
    const i32 ROWS[] = { 4, 5 };
    return if (ROWS[n] > 3) a * w.count * (HALF * 2.0) else 0.0;
}
"""


@pytest.mark.parametrize("name", [n for n in TWINS if n != "break and continue"])
def test_a_table_is_the_same_program_as_its_numbers(name):
    table, plain = TWINS[name]
    found = shader(table, WAVES + BY)
    assert words(found) == words(shader(plain))
    agree(found, 1)


def test_break_and_continue_in_a_loop_over_a_table():
    table, plain = (shader(body, WAVES) for body in TWINS["break and continue"])
    agree(table, 1)
    at = (16, 16, 12345, 3 * SECOND)
    assert simulate(table, *at)[0] == simulate(plain, *at)[0]


def test_a_loop_over_a_table_is_written_out_however_long_it_is():
    rows = ", ".join(str(n * n) for n in range(100))
    before = f"const u32 SQUARES[] = {{ {rows}, }};"
    found = shader("u32 s = frame; for (q in SQUARES) s = (s ^ q) * 3; return s;", before)
    assert "BRA" not in [i.name for i in found.program(8, 8).instrs[:-3]]
    assert (
        one(
            "sum()",
            before=f"{before} u32 sum() {{ u32 s = 0; for (q in SQUARES) s += q; return s; }}",
        )
        == 328350
    )


@pytest.mark.parametrize("count", [3, 20])
@pytest.mark.parametrize(
    "loop",
    [
        "for (n in 0..<T.length) s = (s ^ T[n]) * 3;",
        "for (n in 0..<T.length) s = (s ^ row_of(n)) * 3;",
        "i32 n = 0; while (n < T.length) { s = (s ^ T[n]) * 3; n++; }",
        "for (n in 0..<T.length step 1) { for (k in 0..<2) if (k == 1) s = (s ^ T[n]) * 3; }",
        "for (n in 0..<T.length) for (k in n..<n + 1) s = (s ^ T[k]) * 3;",
    ],
)
def test_a_counter_can_choose_the_row(loop, count):
    """Such a loop is written out too, also if it is long. So its length changes no error."""
    before = f"const u32 T[] = {{ {', '.join(str(n * 77) for n in range(count))} }};"
    before += "u32 row_of(const i32 n) { return T[n]; }"
    found = shader(f"u32 s = frame; {loop} return s;", before)
    plain = "".join(f"s = (s ^ {n * 77}) * 3;" for n in range(count))
    assert words(found) == words(shader(f"u32 s = frame; {plain} return s;"))
    agree(found, 1)


def test_a_loop_that_needs_no_row_stays_a_loop():
    """Only the inner loop is written out."""
    body = "u32 s = 0; for (k in 0..<frame % 32) for (n in 0..<3) s = (s ^ MASKS[n]) * 3; return s;"
    plain = "u32 s = 0; for (k in 0..<frame % 32) {" + "".join(
        f"s = (s ^ {m}) * 3;" for m in (0xFF, 0xF0F0, 1 << 20)
    )
    assert words(shader(body, WAVES)) == words(shader(f"{plain} }} return s;"))


def test_a_row_behind_the_table_is_no_mistake_in_code_that_never_runs():
    body = """u32 s = frame; for (n, w in WAVES) {{
        if ({0}) s += TWO[n]; else s ^= 1;
        s += if ({0}) TWO[n] else 5;
        if ({0} && TWO[n] == 30) s *= 3;
    }} return s;"""
    before = WAVES + "const u32 TWO[] = { 10, 30 };"
    plain = "u32 s = frame; s += 10; s += 10; s += 30; s += 30; s *= 3; s ^= 1; s += 5; return s;"
    assert words(shader(body.format("n < 2"), before)) == words(shader(plain))
    assert "the index 2 is too large: the length is 2" in error(body.format("n < 3"), before)


@pytest.mark.parametrize(
    "body, wanted",
    [
        ("i32 n = 0; while (n < C[1]) { s += 3; n++; }", 60),
        ("i32 n = 0; while (n < C[2]) { s += 3; n++; }", 0),
        ("for (n in 0..<C[3]) s += 3;", 9),
        ("for (n in 0..<8) { if (n >= C.length) break; s += C[n]; }", 28),
        ("for (n in 0..<8) { if (n >= C.length) continue; s += C[n]; }", 28),
        ("for (n in 0..<8) { if (column > 99) break; if (n > 3) break; s += C[n]; }", 28),
        ("i32 n = 0; while (true) { s += C[n]; n++; if (n == 4) break; }", 28),
        ("i32 n = 0; do { s += C[n]; n++; } while (n < C.length && C[n] != 0);", 25),
        ("for (n in 0..<0) s += C[n];", 0),
        ("for (i32 c in C) s += c;", 28),
        ("for (Pair p in PAIRS) s += p.a * p.b;", 14),
    ],
)
def test_what_a_loop_reads_from_a_table(body, wanted):
    """The numbers stand here, because all ways to run a program share the checker."""
    before = "const i32 C[] = { 5, 20, 0, 3 }; struct Pair { i32 a; i32 b; };"
    before += "const Pair PAIRS[] = { { 1, 2 }, { 3, 4 } };"
    s = shader(f"i32 s = 0; {body} return u32(s);", before)
    assert set(interpret(s, 8, 8)) == set(interpret(s, 8, 8, fast=False)) == {wanted}
    agree(s, 1)


class Walk:
    """A random program with rows that counters choose, and what it gives, from Python alone."""

    ROWS = (11, 22, 33, 44, 55)

    def __init__(self, seed: int):
        self.rng, self.names = random.Random(seed), 0
        self.tree = self.block(3, [], False)

    def test(self, counters: list[str]) -> tuple:
        name = self.rng.choice([*counters, "column"]) if self.rng.random() < 0.8 else "column"
        return name, self.rng.choice(["<", ">", "==", "!="]), self.rng.randrange(6)

    def block(self, depth: int, counters: list[str], loop: bool) -> list[tuple]:
        kinds = ["add"] * 3 + ["if"] * 3 * (depth > 0) + ["loop"] * 2 * (depth > 0)
        found = [self.item(self.rng.choice(kinds), depth, counters, loop) for _ in range(3)]
        if loop and self.rng.random() < 0.4:
            found.insert(
                1, ("if", self.test(counters), [(self.rng.choice(["break", "continue"]),)])
            )
        return found

    def item(self, kind: str, depth: int, counters: list[str], loop: bool) -> tuple:
        if kind == "add":
            return kind, self.rng.choice([*counters, "0"]), self.rng.randrange(3)
        if kind == "if":
            return kind, self.test(counters), self.block(depth - 1, counters, loop)
        self.names += 1
        name = f"n{self.names}"
        inner = self.block(depth - 1, [*counters, name], True)
        return kind, name, self.rng.randrange(1, 6), inner

    def source(self, block: list[tuple]) -> str:
        text = ""
        for kind, *rest in block:
            if kind == "add":
                text += f"s = s * 3 + ROWS[{rest[0]} + {rest[1]}]; "
            elif kind == "if":
                (name, op, number), inner = rest
                text += f"if ({name} {op} {number}) {{ {self.source(inner)} }} "
            elif kind == "loop":
                text += f"for ({rest[0]} in 0..<{rest[1]}) {{ {self.source(rest[2])} }} "
            else:
                text += f"{kind}; "
        return text

    def run(self, column: int) -> int | None:
        """None if it reads a row that is not there."""
        values, total = {"column": column, "0": 0}, 0
        compare = {"<": int.__lt__, ">": int.__gt__, "==": int.__eq__, "!=": int.__ne__}

        def block(items: list[tuple]) -> str:
            nonlocal total
            for kind, *rest in items:
                if kind == "add":
                    total = total * 3 + self.ROWS[values[rest[0]] + rest[1]] & 0xFFFFFFFF
                elif kind == "if":
                    (name, op, number), inner = rest
                    if compare[op](values[name], number) and (left := block(inner)):
                        return left
                elif kind == "loop":
                    for values[rest[0]] in range(rest[1]):  # noqa: B020
                        if block(rest[2]) == "break":
                            break
                else:
                    return kind
            return ""

        try:
            block(self.tree)
        except IndexError:
            return None
        return total


def check_walk(seed: int) -> bool:
    """Is the program legal? Then it must give what Python gives."""
    walk = Walk(seed)
    s = shader(
        f"u32 s = 0; {walk.source(walk.tree)} return s;",
        "const u32 ROWS[] = { 11, 22, 33, 44, 55 };",
    )
    wanted = [walk.run(column) for column in range(8)]
    try:
        found = interpret(s, 8, 8)[:8]
    except CompileError as e:
        assert "the index" in str(e) and "too large" in str(e), s.source.text
        return False
    assert found == wanted, s.source.text
    assert interpret(s, 8, 8, fast=False)[:8] == wanted, s.source.text
    return True


@pytest.mark.parametrize("seed", [*range(60), 1468, 2213, 2492])
def test_random_loops_read_the_rows_that_python_reads(seed):
    check_walk(seed)


def test_a_wrong_row_that_an_inner_loop_never_reaches():
    """Both trees must accept it, though only one of them writes out short loops anyway."""
    body = """u32 s = 0; for (n in 0..<3) for (k in 0..<3) {
        if (k != 9) break;
        s += MASKS[n + 1];
    } return s;"""
    agree(shader(body, WAVES), 1)


def test_a_table_in_a_kernel():
    text = """
    struct Tap { i32 at; q16 weight; };
    const Tap TAPS[] = { { -1, 0.25 }, { 0, 0.5 }, { 1, 0.25 } };
    kernel(8, 1) void test(global q16 a[], global q16 out[]) {
        q16 sum = 0.0; BODY
        out[column] = sum;
    }"""
    table, plain = (
        CompiledKernel(Source("test.pcc", text.replace("BODY", body)), "test").program().words()
        for body in (
            "for (tap in TAPS) { sum += a[column + tap.at] * tap.weight; barrier(); }",
            "".join(
                f"sum += a[column + {at}] * {weight}; barrier();"
                for at, weight in ((-1, 0.25), (0, 0.5), (1, 0.25))
            ),
        )
    )
    assert table == plain


def test_a_shader_parameter_can_start_with_a_row():
    s = shader("return a;", WAVES + "param u32 a = MASKS[1]; param f16 b = WAVES[0].count;")
    assert s.parameters == (0xF0F0, 0x3E00)


@pytest.mark.parametrize(
    "body, message",
    [
        ("return MASKS[3];", "the index 3 is too large: the length is 3"),
        ("return MASKS[-1];", "the index -1 is in front of the array"),
        ("return MASKS[3_u32];", "the index 3 is too large"),
        ("return MASKS[0.5];", "0.5 is not an integer"),
        ("return MASKS[x];", "a row must be u32 or i32, not f16"),
        ("return MASKS[column];", "the row of a table must be known"),
        ("return MASKS[frame % 2];", "the row of a table must be known"),
        ("for (n in 0..<frame % 4) if (MASKS[n] == 1) return 1; return 0;", "must be known"),
        ("for (n in 0..<4) if (MASKS[n] == 1) return 1; return 0;", "the index 3 is too large"),
        ("u32 s = 0; for (n in 0..<4000) s += MASKS[n & 1]; return s;", "must be known"),
        ("if (column == 9) return MASKS[3_u32]; return 0;", "the index 3 is too large"),
        ("return atomic_add(MASKS[0], 1);", "a table is constant and cannot be changed"),
        ("return MASKS;", "a table is no value; take a row, such as [0]"),
        ("return MASKS.x;", "a table has no `.x`; take a row"),
        ("MASKS[0] = 1; return 0;", "a table is constant and cannot be changed"),
        ("MASKS = 1; return 0;", "cannot be changed"),
        ("for (m in MASKS) m = 1; return 0;", "`m` is constant and cannot be changed"),
        ("for (w in WAVES) w.count = 1.0; return 0;", "`w` is constant and cannot be changed"),
        ("for (n, m in MASKS) n++; return 0;", "`n` is constant and cannot be changed"),
        ("for (n, n in MASKS) { } return 0;", "there already is a `n`"),
        ("for (f16 m in MASKS) { } return 0;", "`m` must be f16 but is u32"),
        ("for (m in MASKS) { return 1; m; } return 0;", "expected `=`"),
        (
            "const T[] = { 1 }; return 0;",
            "a table needs the type of its rows, such as `const f16 T[]`",
        ),
        ("const u32 T[] = { }; return 0;", "`T` has no rows"),
        ("const u32 T[] = 5; return 0;", "expected the rows of a table in { }"),
        ("const u32 T[3] = { 1, 2 }; return 0;", "`T` needs 3 rows, but here are 2"),
        ("const u32 T[] = { 1, 2.5 }; return 0;", "2.5 is not an integer"),
        ("const u32 T[] = { 1, frame }; return 0;", "is not constant"),
        ("const f16 T[] = { 1.0, x }; return 0;", "`T` is constant, but `x` is a variable"),
        ("const Wave T[] = { { 1.0, 2 } }; return 0;", "a `Wave` has 3 fields, not 2"),
        ("const u8 T[] = { 1 }; return 0;", "expected"),
        ("return u32.bits(by(x, WAVES[0], column));", "`n` must be known when the program is comp"),
        ("return u32.bits(by(x, { x, vec2(1.0), 1 }, 0));", "`w` must be known when the program"),
        ("return u32.bits(by(x, WAVES[0], 2));", "the index 2 is too large"),
    ],
)
def test_mistakes(body, message):
    assert message in error(body, WAVES + BY)


@pytest.mark.parametrize(
    "before, message",
    [
        ("const u32 A[] = { 1 }; const u32 A[] = { 2 };", "there already is a `A`"),
        ("const u32 A[] = { B[0] }; const u32 B[] = { A[0] };", "needs its own value"),
        ("const Thing A[] = { { 1 } };", "unknown type `Thing`"),
        ("u32 f(const u32 n) { n = 2; return n; }", "`n` is constant and cannot be changed"),
        ("void f(const global u32 a[]) { }", "expected a type"),
        ("void f(const u32 a[]) { }", "expected `,`"),
    ],
)
def test_mistakes_outside_of_the_shader(before, message):
    assert message in error("return 0;", before)


def test_a_function_with_const_parameters_that_nothing_calls_is_checked():
    """It gets made-up arguments, for which no row is wrong."""
    good = "u32 f(const u32 n, const Wave w) { const u32 T[] = { 7 }; return T[n] / n; }"
    assert words(shader("return 1;", WAVES + good)) == words(shader("return 1;"))
    assert "unknown name `z`" in error("return 1;", WAVES + good.replace("/ n", "/ z"))


def test_threads_cannot_share_a_table():
    text = "const u32 T[] = { 1, 2 }; kernel(8, 1) void test() { for (t in share(T)) { } }"
    with pytest.raises(CompileError, match="`share` cannot divide a table"):
        CompiledKernel(Source("test.pcc", text), "test").program()


@pytest.mark.parametrize("seed", range(400, 440))
def test_random_programs_with_their_constants_in_a_table(seed):
    """`f16((1.5))` becomes `T[3].b` with that number in the table, and no word changes."""
    plain = RandomFlow(seed).shader()
    body = plain.source.text.split("{", 1)[1].rsplit("}", 1)[0]
    types = {"f16": "a", "i32": "b", "u32": "c", "q16": "d", "q24": "e"}
    rows: list[str] = []

    def moved(m: re.Match) -> str:
        values = {name: "1" for name in types.values()} | {types[m[1]]: m[2]}
        rows.append(f"{{ {', '.join(values.values())} }}")
        return f"T[{len(rows) - 1}].{types[m[1]]}"

    body = re.sub(r"\b(f16|i32|u32|q16|q24)\((\(-?[\d.]+\)|[\d.]+)\)", moved, body)
    fields = " ".join(f"{type_} {name};" for type_, name in types.items())
    listed = ", ".join(rows) or "{ 1, 1, 1, 1, 1 }"
    table = f"struct Row {{ {fields} }}; const Row T[] = {{ {listed} }};"
    assert words(shader(body, f"{PARAMETERS} {table}")) == words(plain)


# Programs that are too long (ISS-070) -------------------------------------------------------------


def table(count: int, name: str = "T") -> str:
    return f"const u32 {name}[] = {{ {', '.join(str(7919 * n + 1) for n in range(count))} }};\n"


ROOM = load_target().imem_depth
LONG = "x = (x ^ x >> 3) * 5; " * (ROOM * 2 // 5)


@pytest.mark.parametrize(
    "before, body, loop, rounds",
    [
        (table(1400), "for (t in T) x = (x ^ t) * 3;", "for (t in T)", 1400),
        (table(1400), "for (n in 0..<1400) x = (x ^ T[n]) * 3;", "for (n in", 1400),
        (table(40), "for (a in T) for (b in T) x = (x ^ a) * b;", "for (a in T)", 40),
        (
            table(200) + "u32 stir(u32 x) { for (t in T) x = (x ^ t) * 3; return x; }",
            "for (k in 0..<frame % 8) { " + "x = stir(x); " * 9 + "}",
            "for (t in T)",
            1800,
        ),
        # Neither a short loop nor one that is not in the program is to blame.
        (table(3), f"for (t in T) x += t; {LONG}", None, 0),
        (table(1800) + "u32 no(u32 x) { for (t in T) x = (x ^ t) * 3; return x; }", LONG, None, 0),
    ],
)
def test_a_program_that_is_too_long_names_its_longest_loop(before, body, loop, rounds):
    text = error(f"u32 x = frame + u32(column); {body} return x;", before)
    message, line, mark = text.split("\n")[:3]
    assert re.search(rf"has at least \d+ instructions, but there is room for {ROOM}", message)
    if loop is None:
        assert "loop" not in message
        return
    assert message.endswith(f"; this loop is written out, which makes {rounds} rounds in all")
    assert line[mark.index("^") :].startswith(loop)


def test_a_program_may_fill_the_whole_memory():
    """The number in the error is exact as soon as only a few instructions are missing."""

    def body(count: int) -> str:
        return "u32 x = frame + u32(column); " + "x = x * 5 ^ x; " * count + "return x;"

    rest = len(shader(body(100)).program(16, 8).lines) - 200
    most = (ROOM - rest) // 2
    assert len(shader(body(most)).program(16, 8).lines) == 2 * most + rest
    assert f"instructions, but there is room for {ROOM}" in error(body(most + 1))


def test_many_constants_are_loaded_again_at_once(monkeypatch):
    """Each round has a constant of its own. Placing all registers again for each took minutes."""
    tries = []
    start = registers.Allocation.__init__
    monkeypatch.setattr(
        registers.Allocation, "__init__", lambda *a: (tries.append(1), start(*a))[1]
    )
    found = shader("u32 x = frame; for (t in T) x = (x ^ t) * 3; return x;", table(300))
    assert len(found.program(16, 8).lines) > 900
    assert len(tries) < 20
    agree(shader("u32 x = frame; for (t in T) x = (x ^ t) * 3; return x;", table(90)), 1)
