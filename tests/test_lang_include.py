"""Files that include others, and the library of the kernel language (DEC-087)."""

from pathlib import Path

import numpy as np
import pytest

from lang.include import LIBRARY, read, whole
from lang.kernel import CompiledKernel
from lang.shader import CompiledShader
from lang.source import CompileError
from sim.isa import load as load_isa
from stress import fixed, half
from tests.test_lang_kernels import THREADS, output

MAIN = "kernel void test(global u32 out[]) { out[column] = %s; }"


@pytest.fixture
def files(tmp_path):
    """Writes files by their names, and gives the path of the first."""

    def write(**texts: str) -> Path:
        for name, text in texts.items():
            path = tmp_path / f"{name.replace('__', '/')}.pcc"
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
        return tmp_path / f"{next(iter(texts))}.pcc"

    return write


def words(path: Path) -> list[int]:
    return CompiledKernel.load(path).program().words()


def error(path: Path) -> str:
    with pytest.raises(CompileError) as e:
        CompiledKernel.load(path).program()
    return str(e.value)


def test_an_included_function_is_like_one_in_the_file(files):
    """Also if it is included twice, by files that include each other."""
    double, triple = "u32 double_(u32 a) { return a * 2; }", "u32 triple(u32 a) { return a * 3; }"
    alone = files(alone=f"{double} {triple} {MAIN % 'double_(triple(u32(column)))'}")
    main = MAIN % "double_(triple(u32(column)))"
    split = files(
        split=f'#include "sub/a.pcc"\n#include "sub/b.pcc" // both\n{main}',
        sub__a=f'#include "b.pcc"\n{double}',
        sub__b=f'#include "a.pcc"\n#include "../split.pcc"\n{triple}',
    )
    assert words(split) == words(alone)
    assert [f.name for f in whole(read(split)).functions] == ["triple", "double_", "test"]


def test_records_of_an_included_file(files):
    use = "kernel void test(global Edge a[], global u32 out[]) { out[column] = a[column].b[1]; }"
    edge = "const N = 2; struct Edge { u32 a; u32 b[N]; };"
    path = files(main=f'#include "a.pcc"\n{use}', a=edge)
    assert words(path) == words(files(alone=f"{edge} {use}"))
    files(main=f'#include "a.pcc"\nstruct Edge {{ u32 c; }};\n{use}')
    assert "main.pcc:2:8: there already is a record `Edge`" in error(path)


def test_constants_of_an_included_file(files):
    path = files(main=f'#include "a.pcc"\nconst B = 2 * A;\n{MAIN % "B"}', a="const A = 3;")
    assert words(path) == words(files(alone=MAIN % "6"))
    files(a="const A = 3; const B = 4;")
    assert "main.pcc:2:7: there already is a `B`" in error(path)
    files(a="const A = 3; const C = none;")  # nobody uses it
    assert words(path) == words(files(alone=MAIN % "6"))


def test_a_shader_can_include(files):
    path = files(
        main='#include "a.pcc"\npixel u32 test(f16 x, f16 y) { return blue(); }',
        a="u32 blue() { return 0xFFFF0000; }",
    )
    assert CompiledShader.load(path).program(16, 8).words()


def test_mistakes_name_the_file_that_has_them(files):
    path = files(main=f'#include "a.pcc"\n{MAIN % "bad(1)"}', a="\nu32 bad(u32 a) { return b; }")
    text = error(path)
    assert "a.pcc:2:25: unknown name `b`" in text and "called from" in text and "main.pcc:2" in text
    files(a="u32 bad(u32 a) { return a }")
    assert "a.pcc:1:27: expected `;`" in error(path)
    files(a="u32 bad(u32 a) { return a; }", b="u32 bad(u32 a) { return a; }")
    path = files(main=f'#include "a.pcc"\n#include "b.pcc"\n{MAIN % "bad(1)"}')
    assert "there already is a function `bad`, in " in error(path)


def test_what_nobody_uses_of_an_included_file_costs_nothing(files):
    """It is not even checked, because it may need something that this file does not have."""
    path = files(
        main=f'#include "a.pcc"\n{MAIN % "1"}', a="void wait() { barrier(); } u32 b() { return c; }"
    )
    assert words(path) == words(files(alone=MAIN % "1"))


@pytest.mark.parametrize(
    "line, message",
    [
        ('#include "none.pcc"', "there is no file"),
        ("#include <none.pcc>", "the library has no `none.pcc`, but: reciprocal.pcc, texture.pcc"),
        ("#include none.pcc", 'write #include "file.pcc"'),
        ("#define A 1", "unknown sign"),
        (
            '#include "entry.pcc"',
            "an included file has only functions, constants and records, no `kernel`",
        ),
        (
            '#include "value.pcc"',
            "an included file has only functions, constants and records, no `param`",
        ),
        ("kernel void a() { #include <texture.pcc>\n }", "but found"),
    ],
)
def test_wrong_includes(files, line, message):
    path = files(
        main=f"{line}\n{MAIN % '1'}", entry="kernel void a() { }", value="param u32 a = 1;"
    )
    assert message in error(path)


# The library -------------------------------------------------------------------------------------


def include(name: str) -> str:
    return f"#include <{name}.pcc>"


def test_every_function_of_the_library_is_tested():
    tests = Path(__file__).read_text().split("\ndef test_reciprocals")[1]
    for path in LIBRARY.glob("*.pcc"):
        for function in whole(read(path)).functions:
            assert f"{function.name}(" in tests, function.name


def test_reciprocals():
    rng = np.random.default_rng(1)
    x = np.exp(rng.uniform(np.log(1 / 64), np.log(16384), THREADS))
    y = np.exp(rng.uniform(np.log(1 / 1024), np.log(64), THREADS))
    a, b = (np.round(v * 2.0**n).astype(np.int32) for v, n in ((x, 16), (y, 24)))
    a[:3], b[:3] = [1 << 16, 1 << 10, 16384 << 16], [1 << 24, 1 << 14, 63 << 24]
    before = include("reciprocal")
    found = output(
        "out[i] = u32.bits(rcp_q24(a[i]));", a, parameters=", global q16 a[]", before=before
    )
    guess = fixed.from_half(half.rcp(fixed.to_half(a.astype(np.int64), 16)), 24)
    wanted = guess + fixed.near(guess * ((1 << 24) - fixed.near(a * guess, 16)), 24)
    assert found == (wanted & 0xFFFFFFFF).tolist()
    exact = 2.0**40 / a
    assert (np.abs(wanted - exact) <= 2 + exact * 2.0**-20).all()
    found = output(
        "out[i] = u32.bits(rcp_q16(a[i]));", b, parameters=", global q24 a[]", before=before
    )
    exact = 2.0**40 / b
    assert (np.abs(np.array(found) - exact) <= 2 + exact * 2.0**-20).all()


def channels(colors) -> np.ndarray:
    return np.array(colors, "<u4").view(np.uint8).reshape(-1, 4).astype(int)


def test_mix_colors():
    """Of the weight, 8 bits behind the point count. 0.0 gives `a`, and 1.0 gives `b`."""
    rng = np.random.default_rng(2)
    a, b = (rng.integers(0, 1 << 32, THREADS, np.uint64).astype(np.uint32) for _ in range(2))
    weight = rng.integers(0, (1 << 16) + 1, THREADS).astype(np.int32)
    weight[0], weight[-1] = 0, 1 << 16
    body = "out[i] = mix_colors(a[i], b[i], weight[i]);"
    parameters = ", global u32 a[], global u32 b[], global q16 weight[]"
    before = include("texture")
    found = channels(output(body, a, b, weight, parameters=parameters, before=before))
    w = (weight >> 8)[:, None].astype(int)
    assert (found == channels(a) * (256 - w) + channels(b) * w >> 8).all()
    assert (found[0] == channels(a)[0]).all() and (found[-1] == channels(b)[-1]).all()


def test_a_mixed_color_is_not_put_together_before_it_is_mixed_again(files):
    """Its channels go from one call to the next as they are."""
    text = """#include <texture.pcc>
    kernel void test(global u32 a[], global u32 out[], q16 w) {
        u32 b = mix_colors(a[column], a[column + 1], w);
        out[column] = %s;
    }"""
    once, twice = (
        [load_isa().decode(word).name for word in words(files(main=text % last))]
        for last in ("b", "mix_colors(b, 0xFF336699, w)")
    )
    assert once.count("OR") == twice.count("OR") == 1
    assert once.count("SHR") == twice.count("SHR") == 2  # one for each pixel that was loaded


def test_textures():
    """Also outside of 0 to 1, where the image repeats."""
    rng = np.random.default_rng(3)
    size = 16
    image = rng.integers(0, 1 << 32, size * size, np.uint64).astype(np.uint32)
    u, v = (rng.integers(-3 << 16, 3 << 16, THREADS).astype(np.int32) for _ in range(2))
    parameters = ", global u32 image[], global q16 u[], global q16 v[]"
    data, before = (np.append(np.zeros(100, np.uint32), image), u, v), include("texture")
    found = output(
        "out[i] = nearest(image, 100, 16, u[i], v[i]);", *data, parameters=parameters, before=before
    )
    grid = image.reshape(size, size)
    assert found == grid[(v * size >> 16) % size, (u * size >> 16) % size].tolist()
    found = output(
        "out[i] = bilinear(image, 100, 16, u[i], v[i]);",
        *data,
        parameters=parameters,
        before=before,
    )
    x, y = (a / 65536 * size - 0.5 for a in (u, v))
    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    exact = np.zeros((THREADS, 4))
    for dy, dx in np.ndindex(2, 2):
        weight = np.abs(1 - dx - (x - left)) * np.abs(1 - dy - (y - top))
        exact += weight[:, None] * channels(grid[(top + dy) % size, (left + dx) % size])
    assert np.abs(channels(found) - exact).max() < 4


def test_lit():
    colors = np.array([0xFF804020, 0xFFFFFFFF, 0, 0x00010203] * (THREADS // 4), np.uint32)
    body = "out[i] = lit(a[i], 1.0, 0.5, 1.5);"
    found = output(body, colors, parameters=", global u32 a[]", before=include("texture"))
    assert found[:4] == [0xFFC02020, 0xFFFF80FF, 0xFF000000, 0xFF020103]
