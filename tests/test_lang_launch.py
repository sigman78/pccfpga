"""`launch` in the kernel language: kernels that launch kernels (ISA-077, ISS-073)."""

import struct
from fractions import Fraction

import numpy as np
import pytest

from host.launch import Host, TableKernel
from lang.kernel import CompiledKernel
from lang.shader import CompiledShader
from lang.source import CompileError, Source
from programs.display import Program, Simulated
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


def launched(body: str, n: int = 5, grid: tuple[int, int] = (1, 1)) -> list[tuple]:
    """What two warps for each workgroup launch: grid and record. `passes` is at 0x1000."""
    k, memory = program(body), Memory()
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
