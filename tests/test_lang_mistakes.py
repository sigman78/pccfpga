"""What the review of the kernel language on 2026-12-28 has found."""

import re

import numpy as np
import pytest

from lang.check import BUILT_IN, EFFECTS
from lang.shader import prelude
from tests.test_lang_kernels import INDEX, ROOT, THREADS, error, output

CASES = "{ data[1] > n => 1, data[2] > n => 2, else => 3 }"


@pytest.mark.parametrize(
    "body",
    [
        f"u32 k = match {CASES}; out[i] = k;",
        f"u32 k = 0; k = match {CASES}; out[i] = k;",
        f"out[i] = match {CASES};",
        f"out[i] = same(match {CASES});",
        f"f16 k = match {CASES}; out[i] = u32(k);",
        f"out[i] = 0; barrier(); atomic_add(out[i], match {CASES});",
    ],
)
def test_numbers_that_only_a_later_case_needs(body):
    """A later condition reads memory, so it runs only if the one before it is false. Then the
    numbers take their type from the place that needs the value."""
    before = "u32 same(u32 a) { return a; }"
    for data, wanted in (([0, 9, 9], 1), ([0, 0, 9], 2), ([0, 0, 0], 3)):
        words = np.array(data, "<u4")
        body_ = f"u32 n = 5; {body}"
        found = output(body_, words, parameters=", global u32 data[]", before=before)
        assert found == [wanted] * THREADS


@pytest.mark.parametrize("name", ["atomic_add", "barrier", "min"])
def test_a_name_that_is_built_in_is_taken(name):
    """`atomic_add` and `barrier` once ran in place of the function in the file."""
    text = error("out[i] = 1;", before=f"void {name}() {{ }}")
    assert f"there already is a function `{name}`" in text


@pytest.mark.parametrize(
    "body, message",
    [
        ("out[0] = one[0].a;", "one record has no elements in [ ]; take a field, such as .a"),
        ("one[0].a = 1;", "one record has no elements in [ ]; take a field, such as .a"),
        ("out[0] = 1e99999;", "this number has too many digits"),
        ("out[0] = 1e-99999;", "this number has too many digits"),
        (f"out[0] = {'1' * 5000};", "this number has too many digits"),
        (f"out[0] = {'(' * 400}1{')' * 400};", "this is nested too deeply"),
        (f"out[0] = {' + '.join(['n'] * 2000)};", "this is nested too deeply"),
        ("out[0] = u32(i % 3);", "`%` works only for u32 by a power of 2; convert it to u32"),
        ("out[0] = n % 3;", "`%` works only for u32 by a power of 2; write a - a / b * b"),
        ("out[0] = n % n;", "`%` works only for u32 by a power of 2"),
        ("out[0] = n % 0;", "division by 0"),
        ("out[0] = u32(f16(n) % 2.0);", "write a - b * floor(a / b)"),
    ],
)
def test_a_mistake_has_a_message_and_a_place(body, message):
    """Most of these once ended the compiler with an error of Python."""
    parameters = "global u32 out[], global Part one, u32 n"
    text = error(f"{INDEX} {body}", parameters, before="struct Part { u32 a; };")
    assert message in text and "test.pcc:2:" in text


def test_an_array_is_not_uniform():
    before = "u32 first(uniform global u32 a[]) { return a[0]; }"
    message = "leave out `uniform`; it is only for values, and `global` is in memory"
    assert message in error("out[0] = first(out);", before=before)


def test_a_constant_with_thousands_of_digits():
    """Numbers without a type have no limit while they are computed, but Python does not write
    such a long one."""
    text = error(f"out[0] = {' * '.join(['9' * 90] * 60)};")
    assert "a number with hundreds of digits does not fit in u32" in text


def test_the_functions_in_the_readme_exist():
    """Its table once had two that were gone."""
    text = (ROOT / "lang/README.md").read_text(encoding="utf-8")
    table = text.split("| Function | Result |")[1].split("\n\n")[0]
    listed = {name for row in table.split("\n") for name in re.findall(r"`(\w+)\(", row)}
    known = {*BUILT_IN, *EFFECTS, *(f.name for f in prelude().functions)}
    assert len(listed) > 20 and not listed - known
