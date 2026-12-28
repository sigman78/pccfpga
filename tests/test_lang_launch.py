"""`launch` in the kernel language: kernels that launch kernels (ISA-077, ISS-073)."""

import re
import struct
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from host.launch import Host
from host.table import TableKernel, build
from lang.kernel import CompiledKernel
from lang.shader import CompiledShader
from lang.source import CompileError, Source
from programs.display import Program, Simulated
from shader.scene import Scene
from shader.unit import Layout, table_of
from sim.core import KernelDescriptor, LaunchEntry, run
from sim.memory import Memory
from tests.test_lang_kernels import output

LEAF = """
struct Pass { u32 out; i32 n; };
kernel void leaf(global u32 out[], i32 n) { out[n] = u32(n); }
"""
ONE = [(1, 1, 1)]
TWO = ONE * 2
PASSES = "global Pass passes[], u32 n"


def program(body: str, parameters: str = PASSES, before: str = LEAF) -> CompiledKernel:
    text = f"{before}\nkernel(8, 2) void test({parameters}) {{ {body} }}"
    return CompiledKernel(Source("test.pcc", text), "test")


def launched(
    body: str, n: int = 5, grid: tuple[int, int] = (1, 1), before: str = LEAF
) -> list[tuple]:
    """What two warps for each workgroup launch: grid and record. `passes` is at 0x1000."""
    k, memory = program(body, before=before), Memory()
    assert memory.alloc(8 * 64) == 0x1000
    const = memory.alloc(8)
    memory.write(const, struct.pack("<2I", 0x1000, n))
    found: list[LaunchEntry] = []
    vgprs = k.program().vgpr_count
    descriptor = KernelDescriptor((8, 2), vgprs, grid, 0, k.lds_bytes, const, 8)
    run(k.program().words(), descriptor, memory, launch=found.append)
    assert all(e.kernel == k.launches["leaf"] == 0 for e in found)
    return [(*e.grid_dim, Fraction(e.const_base - 0x1000, 8)) for e in found]


@pytest.mark.parametrize(
    "body, wanted",
    [
        ("launch leaf[n, 1](passes[2]);", [(5, 1, 2)] * 2),  # once for each warp
        ("if (thread == 0) launch leaf[3, 4](passes[n]);", [(3, 4, 5)]),
        ("if (thread == 12) launch leaf[1, n](passes[0]);", [(1, 5, 0)]),
        ("if (thread > 2) launch leaf[n, n](passes[n + 1]);", [(5, 5, 6)] * 2),
        ("if (thread > 99) launch leaf[n, n](passes[n]);", []),
        ("if (n == 4) launch leaf[1, 1](passes[1]);", []),
        ("if (thread < 3) { } else launch leaf[1, 1](passes[1]);", [(1, 1, 1)] * 2),
        ("if (thread < 8) return; launch leaf[1, 1](passes[1]);", [(1, 1, 1)]),
        ("launch leaf[0, 7](passes[1]);", [(0, 7, 1)] * 2),  # which does nothing (ARCH-053)
        ("launch leaf[4095, 4095](passes[63]);", [(4095, 4095, 63)] * 2),
        ("launch leaf[4095, n](passes[0]);", [(4095, 5, 0)] * 2),
        ("launch leaf[n, 4095](passes[0]);", [(5, 4095, 0)] * 2),
        ("launch leaf[200, 1](passes[0]);", [(200, 1, 0)] * 2),
        # Two of one warp keep their order.
        (
            "if (row == 1) { launch leaf[1, 1](passes[1]); launch leaf[2, 1](passes[2]); }",
            [(1, 1, 1), (2, 1, 2)],
        ),
        ("launch leaf[row + 1, 1](passes[row]);", [(1, 1, 0), (2, 1, 1)]),
        # All threads of a warp, or some of them, have left in front of it.
        ("while (n > 0) { if (thread < 8) break; launch leaf[1, 1](passes[1]); break; }", ONE),
        ("while (n > 0) { if (thread < 12) break; launch leaf[1, 1](passes[1]); break; }", ONE),
        ("for (k in 0..<2) { if (thread < 8 + k) continue; launch leaf[1, 1](passes[1]); }", TWO),
        (
            "for (k in 0..<2) { if (thread < 8 * k + 8) continue; launch leaf[1, 1](passes[1]); }",
            ONE,
        ),
        (
            "for (k in 0..<9) { if (row == 0) return; if (k == 5) launch leaf[1, 1](passes[1]); }",
            ONE,
        ),
        ("for (k in 0..<2) { if (column == k + 9) return; } launch leaf[1, 1](passes[1]);", TWO),
        ("if (row == 0) { if (column > 9) launch leaf[1, 1](passes[1]); }", []),
        # As many rounds as the thread with the most of them
        (
            "if (row == 0) for (k in 0..<column) launch leaf[k + 1, 1](passes[0]);",
            [(k + 1, 1, 0) for k in range(7)],
        ),
    ],
)
def test_who_launches(body, wanted):
    assert launched(body) == wanted


def test_a_loop_that_threads_leave_at_different_times():
    body = "i32 k = 0; while (k < thread_x - 4) { k++; launch leaf[n, 1](passes[0]); }"
    assert launched(body) == [(5, 1, 0)] * 6  # 3 rounds, in both warps


def test_the_grid_and_the_record_may_come_from_memory_and_functions():
    before = (
        LEAF
        + """
        struct Both { Pass a; Pass b[2]; };
        u32 rounded(u32 n) { return (n + 31) >> 5; }
        void start(global Pass pass, u32 n) { launch leaf[rounded(n), 1](pass); }"""
    )
    k = program("start(both[1].b[n - 4], n * 20);", "global Both both[], u32 n", before)
    memory = Memory()
    const = memory.alloc(8)
    memory.write(const, struct.pack("<2I", 0x2000, 5))
    found: list[LaunchEntry] = []
    descriptor = KernelDescriptor((8, 1), k.program().vgpr_count, (1, 1), 0, 0, const, 8)
    run(k.program().words(), descriptor, memory, launch=found.append)
    assert found == [LaunchEntry(0, (4, 1), 0x2000 + 24 + 8 + 8)]


def test_the_interpreter_launches_the_same():
    """`output` compares it with the program, also what they launch."""
    body = """
        if (thread > 9) launch leaf[workgroup_x + 1, 2](passes[workgroup_y]);
        for (k in 0..<thread_x) { if (k == 3) break; launch leaf[7, 7](passes[1]); }
        out[i] = 1;"""
    before = LEAF.replace("i32 n;", "u32 n;").replace("i32 n)", "u32 n)")
    data = np.zeros(8, np.uint32)
    assert output(body, data, parameters=", global Pass passes[]", before=before) == [1] * 64


@pytest.mark.parametrize(
    "body",
    [
        "if (thread_x == 7) A; B;",
        "if (thread_x < 4) A; else B;",
        "if (thread_x >= 4) A; else B;",
        "if (thread_x > 1) { if (thread_x < 5) A; else B; C; } else D; A;",
        "for (k in 0..<thread_x) launch leaf[k + 1, 2](passes[0]); A;",
        "for (k in 0..<3) { if (thread_x == 7 - k) launch leaf[k + 1, 2](passes[0]); B; }",
        "for (k in 0..<30) { if (thread_x == (k & 7)) A; if (thread_x == 7 - (k & 7)) B; }",
        "for (k in 0..<4) { if (thread_x < k + 4) continue; A; } B;",
        "for (k in 0..<9) { if (thread_x == k) break; A; } B;",
        "for (j in 0..<3) { for (k in 0..<thread_x - j) A; if (thread_x < 3) B; }",
        "if (thread_x < 5) { A; return; } B;",
        "if (thread_x > 5) { A; return; } B;",
        "if (thread_x == 7) A; barrier(); B;",
    ],
)
def test_the_launches_of_a_warp_keep_their_order(body):
    """ARCH-054, and `output` compares them in this order, also those that other threads reach."""
    for n, name in enumerate("ABCD", 1):
        body = re.sub(rf"\b{name};", f"launch leaf[{n}, 1](passes[0]);", body)
    data = np.zeros(8, np.uint32)
    output(f"out[i] = 1; {body}", data, parameters=", global Pass passes[]", before=LEAF)


@pytest.mark.parametrize(
    "body, message",
    [
        ("launch leaf[thread, 1](passes[0]);", "the width of a grid must be the same for all"),
        ("launch leaf[1, column](passes[0]);", "the height of a grid must be the same for all"),
        ("launch leaf[1, 1](passes[thread]);", "all threads of a launch must name the same record"),
        ("launch leaf[4096, 1](passes[0]);", "the width of a grid is 0 to 4095 workgroups"),
        ("launch leaf[1, -1](passes[0]);", "the height of a grid is 0 to 4095 workgroups"),
        ("launch leaf[1.5, 1](passes[0]);", "1.5 is not an integer"),
        ("f16 x = 1.0; launch leaf[x, 1](passes[0]);", "the width of a grid must be u32 or i32"),
        ("launch leave[1, 1](passes[0]);", "no kernel `leave`, but: leaf, test"),
        ("launch leaf(passes[0]);", r"a launch needs its grid: `launch leaf\[width, height\]"),
        ("launch leaf[1](passes[0]);", "expected `,`"),
        ("launch leaf[1, 1](passes);", "a record in `global` memory, such as passes"),
        ("launch leaf[1, 1](passes[0].n);", "a record in `global` memory, such as passes"),
        ("launch leaf[1, 1](n);", "a record in `global` memory, such as passes"),
        ("shared Pass mine[2]; launch leaf[1, 1](mine[0]);", "a record in `global` memory"),
        ("launch test[1, 1](passes[0]);", "`n` of `test` is a u32, so `Pass.n` must be u32, not"),
    ],
)
def test_mistakes(body, message):
    with pytest.raises(CompileError, match=message):
        program(body).program()


@pytest.mark.parametrize(
    "fields, message",
    [
        ("u32 out;", "`leaf` needs 2 words, but `Pass` has 1"),
        ("u32 out[3];", "`leaf` needs 2 words, but `Pass` has 3"),
        (
            "i32 out; i32 n;",
            "is the address of an array, so `Pass.out` must be u32",
        ),
        ("u32 out; u16 n; u16 m;", "fills a word, but `Pass.n` is u16"),
    ],
)
def test_records_that_are_no_arguments(fields, message):
    before = LEAF.replace("u32 out; i32 n;", fields)
    with pytest.raises(CompileError, match=message):
        program("launch leaf[1, 1](passes[0]);", before=before).program()


def test_a_pixel_shader_cannot_launch():
    text = "pixel u32 main(f16 x, f16 y) { launch g[1, 1](x); return 0; }"
    with pytest.raises(CompileError, match="a pixel shader cannot launch a kernel"):
        CompiledShader(Source("test.pcc", text)).program(8, 8)


def test_launch_is_an_ordinary_name_elsewhere():
    k = program("u32 launch = n; launch += 1; passes[launch].out = launch;")
    assert "LAUNCH" not in {i.name for i in k.program().instrs} and not k.launches


# The table ----------------------------------------------------------------------------------------


def test_the_table_must_have_the_order_of_the_file():
    """The number is in the program, so another order would launch the wrong kernel."""
    k = program("launch leaf[1, 1](passes[0]);")
    leaf = CompiledKernel(k.source, "leaf")
    assert k.launches == {"leaf": 0} and not leaf.launches
    rows = {"leaf": TableKernel(leaf, (8, 1), 2), "test": TableKernel(k, (8, 2), 2)}
    message = "`test` launches `leaf` as kernel 0 of the table, but there is `test`"
    with pytest.raises(ValueError, match=message):
        Host().work([rows["test"], rows["leaf"]], [])
    with pytest.raises(ValueError, match=message):
        Program(Simulated(), {"test": k, "leaf": leaf}, {"leaf": (8, 1)})
    Host().work([rows["leaf"], rows["test"]], [])


def test_the_table_must_have_the_kernels_of_the_same_file():
    """The compiler has checked the record with them. The same types may mean something else."""
    swapped = LEAF.replace("global u32 out[], i32 n)", "i32 n, global u32 out[])")
    k, other = program("launch leaf[1, 1](passes[0]);"), Source("other.pcc", swapped)
    rows = [TableKernel(CompiledKernel(other, "leaf"), (8, 1), 2), TableKernel(k, (8, 2), 2)]
    message = (
        "launches `leaf` as kernel 0 of the table, but there is one of another file, other.pcc"
    )
    with pytest.raises(ValueError, match=message):
        Host().work(rows, [])
    with pytest.raises(ValueError, match=message):
        Program(Simulated(), {"leaf": rows[0].kernel, "test": k}, {"leaf": (8, 1)})
    # The same text that was loaded twice is no other file, and one that nobody launches may be.
    again = CompiledKernel(Source("again.pcc", k.source.text), "leaf")
    Host().work([TableKernel(again, (8, 1), 2), rows[1], rows[0]], [])


@pytest.mark.parametrize(
    "args, lds, message",
    [(1, 64, "needs 2 words, not 1: a, n"), (2, 60, "needs 64 bytes of LDS, not 60")],
)
def test_the_table_must_have_what_a_kernel_needs(args, lds, message):
    source = (
        "kernel(8, 1) void f(global u32 a[], u32 n) { shared u32 b[16]; b[0] = n; a[0] = b[0]; }"
    )
    k = CompiledKernel(Source("f.pcc", source), "f")
    Host().work([TableKernel(k, (8, 1), 2, 64)], [])
    with pytest.raises(ValueError, match=message):
        Host().work([TableKernel(k, (8, 1), args, lds)], [])


def test_a_compiled_kernel_knows_its_row_of_the_table():
    text = "kernel(8, 2) void f(global u32 a[]) { shared u32 b[4]; b[0] = 1; a[thread] = b[0]; }"
    sized = CompiledKernel(Source("f.pcc", text), "f")
    words, (row,) = build([TableKernel(sized)])
    assert (row.block_dim, row.const_size, row.lds_bytes) == ((8, 2), 4, 16)
    free = CompiledKernel(Source("g.pcc", text.replace("(8, 2) void f", " void g")), "g")
    with pytest.raises(ValueError, match="`g` needs a size of its workgroups"):
        build([TableKernel(free)])
    # Behind each other, and each knows where it starts.
    twice, (_, second) = build([TableKernel(sized), TableKernel(free, (8, 1))])
    assert second.entry_pc == len(words) < len(twice)
    assert twice[: len(words)] == words


def test_the_unit_refuses_a_scene_with_another_order():
    """Its first kernel is the one that the unit starts, and the others follow as in the file."""
    scene = Scene.load(Path("programs/scenes/dive.pcc"))
    layout = Layout(320, 240)
    assert len(table_of(scene, layout)[1]) == 1 + len(scene.others)
    wrong = replace(scene, others=scene.others[::-1])
    with pytest.raises(ValueError, match="of the table, but there is"):
        table_of(wrong, layout)


RECORDS = """
struct Part { u32 a; f16 b; u32 list[3]; };
struct All { u32 first; Part parts[4]; };
"""
ADDRESSES = "global u32 out[], global All all[], u32 n"


@pytest.mark.parametrize(
    "place, wanted",
    [
        ("all", 0),
        ("all[2]", 2 * 84),
        ("all[1].parts", 84 + 4),
        ("all[0].parts[3]", 4 + 3 * 20),
        ("all[n].parts[n + 1]", 84 + 4 + 2 * 20),
        ("all[1].parts[2].list", 84 + 4 + 2 * 20 + 8),
        ("all[n].parts[2].list[n]", 84 + 4 + 2 * 20 + 8 + 4),
        ("all[1].parts[n].b", 84 + 4 + 20 + 4),
    ],
)
def test_addresses(place, wanted):
    """What `address` gives is what a record needs for a parameter that is an array."""
    k = program(f"if (thread == 0) out[0] = address({place});", ADDRESSES, RECORDS)
    memory = Memory()
    out, start, const = memory.alloc(4), memory.alloc(3 * 84), memory.alloc(12)
    memory.write(const, struct.pack("<3I", out, start, 1))
    descriptor = KernelDescriptor((8, 2), k.program().vgpr_count, (1, 1), 0, 0, const, 12)
    run(k.program().words(), descriptor, memory)
    assert struct.unpack("<I", memory.read(out, 4)) == (start + wanted,)


SMALL = """
struct Six { u16 a; u16 b; u16 c; };
struct Two { u8 a; u8 b; };
struct Nest { u8 first; Six sixes[3]; Two twos[2]; };
struct Big { u32 first; u8 bytes[7]; Six sixes[2]; };
"""


@pytest.mark.parametrize(
    "array, place, wanted",
    [  # n is 5 and i is -2
        *(
            (f"{type_} a[]", place, size * count)
            for type_, size in (
                ("u8", 1),
                ("i8", 1),
                ("u16", 2),
                ("i16", 2),
                ("f16", 2),
                ("u32", 4),
            )
            for place, count in (("a[7]", 7), ("a[n]", 5), ("a[n + 3]", 8), ("a[i + 1]", -1))
        ),
        ("u8 a[]", "a[3_u32]", 3),
        ("u8 a[_, 9]", "a[n, 2]", 47),
        ("u8 a[_, 9]", "a[2, n]", 23),
        ("u16 a[_, 9]", "a[n, n]", 100),
        ("u16 a[_, n]", "a[2, 3]", 26),
        ("u16 a[ivec2(9, _)]", "a[ivec2(i + 3, 4)]", 74),
        ("Six a[]", "a[2].c", 16),
        ("Six a[]", "a[n].c", 34),
        ("Two a[]", "a[i]", -4),
        ("Nest a[]", "a[n].sixes[i + 3].b", 5 * 24 + 2 + 6 + 2),
        ("Nest a[]", "a[n].twos[1].b", 5 * 24 + 20 + 3),
        ("Big a[]", "a[n].bytes[n]", 5 * 24 + 4 + 5),
        ("Big a[]", "a[n].sixes[1]", 5 * 24 + 12 + 6),
    ],
)
def test_addresses_of_small_elements(array, place, wanted):
    """The places come from the sizes of the types. Loads and stores cannot show a wrong one,
    because the interpreter takes the same address as the program."""
    parameters = f"global u32 out[], global {array}, u32 n, i32 i"
    if "n]" in array:
        parameters = f"global u32 out[], u32 n, i32 i, global {array}"
    k = program(f"if (thread == 0) out[0] = address({place});", parameters, SMALL)
    memory, start = Memory(), 0x8000
    out, const = memory.alloc(4), memory.alloc(16)
    words = [out, 5, -2, start] if "n]" in array else [out, start, 5, -2]
    memory.write(const, struct.pack("<4I", *(word & 0xFFFFFFFF for word in words)))
    descriptor = KernelDescriptor((8, 2), k.program().vgpr_count, (1, 1), 0, 0, const, 16)
    run(k.program().words(), descriptor, memory)
    assert struct.unpack("<I", memory.read(out, 4))[0] - start == wanted


@pytest.mark.parametrize(
    "place, message",
    [
        ("n", "only an array, a record or an element in `global` memory has an address"),
        ("all[0].first + 1", "only an array, a record or an element in `global` memory has"),
        ("mine", "only an array, a record or an element in `global` memory has an address"),
        ("grid[1]", "take the address of the whole array, or that of an element"),
    ],
)
def test_what_has_no_address(place, message):
    parameters = f"{ADDRESSES}, global u32 grid[_, 8]"
    with pytest.raises(CompileError, match=re.escape(message)):
        program(f"shared u32 mine[4]; out[0] = address({place});", parameters, RECORDS).program()


def test_address_is_an_ordinary_name_too():
    before = LEAF + "u32 address(u32 a) { return a + 1; }"
    assert launched("launch leaf[address(4), 1](passes[0]);", before=before) == [(5, 1, 0)] * 2
