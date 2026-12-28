"""Kernels with buffers, LDS and barriers in the kernel language (DEC-087)."""

from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from host.launch import Host, ImageHost
from lang import machine, registers
from lang.kernel import CompiledKernel, interpret_kernel, kernel_names
from lang.listing import kernel_listing
from lang.source import CompileError, Source
from programs.display import Program, Simulated
from programs.kernels import histogram, matmul, raster, sobel
from sim.core import run
from sim.memory import Memory
from sim.sanitizers import MemoryFault
from tests.test_lang import RandomFlow, RandomVectors

ROOT = Path(__file__).resolve().parent.parent
BLOCK, GRID = (8, 2), (2, 2)  # of the small kernels here
THREADS = 64


def kernel(
    body: str, parameters: str = "global u32 out[]", before: str = "", size: str = ""
) -> CompiledKernel:
    text = f"{before}\nkernel{size} void test({parameters}) {{ {body} }}"
    return CompiledKernel(Source("test.pcc", text), "test")


def error(body: str, parameters: str = "global u32 out[]", before: str = "", size: str = "") -> str:
    with pytest.raises(CompileError) as e:
        kernel(body, parameters, before, size).program()
    return str(e.value)


INDEX = "i32 i = (workgroup_y * 2 + workgroup_x) * 16 + thread;"  # the number of the thread


def launches_of(records: list[dict]) -> list[tuple[int, int]]:
    """What a trace has of each `LAUNCH`: its sum (ISA-077) and `const_base`. Those of a warp stay
    in their order, and the warps are in that of `interpret_kernel` (ARCH-054)."""
    found = [r for r in records if "launch" in r]
    found.sort(key=lambda r: (*reversed(r["workgroup"]), r["warp_id"]))
    entries = [r["launch"] for r in found]
    sums = [e["kernel"] | e["grid_dim"][0] << 8 | e["grid_dim"][1] << 20 for e in entries]
    return list(zip(sums, (e["const_base"] for e in entries), strict=True))


def output(
    body: str, *data: np.ndarray, parameters: str = "", before: str = "", size: str = ""
) -> list[int]:
    """What 64 threads write into `out`. The program and the tree must agree about all memory."""
    k = kernel(f"{INDEX} {body}", "global u32 out[]" + parameters, before, size)
    every_access_has_its_array(k)

    def buffers(memory: Memory) -> list[int]:
        found = [memory.alloc(4 * THREADS)]
        for array in data:
            found.append(memory.alloc(array.nbytes))
            memory.write(found[-1], array.tobytes())
        return found

    host = Host(check_arrays=True)
    addresses = buffers(host.memory)
    records: list[dict] = []
    options = {"launch": lambda entry: None, "trace": records.append}
    with mock.patch("host.launch.run", partial(run, **options)):
        host.launch(k, addresses, BLOCK, GRID, lds=k.lds_bytes)
    launched = launches_of(records)
    for fast in (False, True):
        memory = Memory()
        assert buffers(memory) == addresses
        assert interpret_kernel(k, addresses, memory, BLOCK, GRID, fast) == launched
        for address, size in zip(addresses, [4 * THREADS, *(a.nbytes for a in data)], strict=True):
            assert memory.peek(address, size) == host.memory.peek(address, size)
    return host.download(addresses[0], THREADS).tolist()


# The kernels that exist by hand ------------------------------------------------------------------


def load(path: str, name: str | None = None) -> CompiledKernel:
    return CompiledKernel.load(ROOT / path, name)


def test_matmul():
    n, kernels = 24, CompiledKernel.load_all(ROOT / "programs/kernels/matmul.pcc")
    host, by_hand = ImageHost(n, n, instead=kernels), ImageHost(n, n)
    for h in (host, by_hand):
        matmul.draw(h)
        assert h.pixels() == matmul.reference(n, n)
    steps = [sum(launch.counters.instructions for launch in h.launches) for h in (host, by_hand)]
    assert steps[0] <= 1.1 * steps[1]
    # The compiled kernels did run, and not those by hand.
    counters = [[launch.counters for launch in h.launches] for h in (host, by_hand)]
    vectors = [sum(c.vector_instructions for c in launches) for launches in counters]
    assert vectors[0] < vectors[1]


@pytest.mark.parametrize("module", [histogram, raster, sobel])
def test_stress_kernels(module):
    """The host launches the compiled kernels in place of the ones by hand."""
    kernels = CompiledKernel.load_all(Path(module.__file__).with_suffix(".pcc"))
    host = Host(instead=kernels)
    found = module.run(host)
    for name, wanted in module.reference().items():
        assert (found[name] == wanted).all()
    assert [launch.words for launch in host.launches] == [len(k.program().lines) for k in kernels]


def test_the_host_must_give_enough_lds():
    count = load("programs/kernels/histogram.pcc", "count")
    assert count.lds_bytes == 1024
    with pytest.raises(ValueError, match="`count` needs 1024 bytes of LDS, not 512"):
        Host(instead=[count]).launch(count, [0, 0], (8, 8), lds=512)


# Memory ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "element, dtype, value",
    [
        ("u8", np.uint8, "u32"),
        ("i8", np.int8, "i32"),
        ("u16", np.uint16, "u32"),
        ("i16", np.int16, "i32"),
        ("u32", np.uint32, "u32"),
        ("i32", np.int32, "i32"),
        ("q16", np.int32, "q16"),
        ("f16", np.uint16, "f16"),
    ],
)
def test_elements(element, dtype, value):
    size = np.iinfo(dtype).bits
    data = np.random.default_rng(1).integers(0, 1 << size, THREADS, np.uint64).astype(dtype)
    if element == "f16":
        data &= 0x3FFF  # no NaN
    copy = np.zeros(THREADS, dtype)
    body = f"{value} a = data[i]; copy[63 - i] = a; out[i] = u32.bits(a);"
    parameters = f", global {element} data[], global {element} copy[]"
    found = output(body, data, copy, parameters=parameters)
    assert found == [int(n) & 0xFFFFFFFF for n in data]


def test_every_part_of_an_address():
    """Uniform, varying, constant, negative, beyond 16 bits, and moving with a loop."""
    data = np.arange(40000, dtype=np.uint32)
    before = "u32 at(global u32 a[], i32 n) { return a[n + 1]; }"
    body = """
        u32 total = data[7] + data[39999 - i] + data[i * 3 + 20000] + at(data, i * 2);
        for (n in 0..<20) total += data[(n + i) * 5 + workgroup_x] ^ data[100 - n * 2];
        i32 n = 40;
        while (n > i) { total = total * 3 + data[n * workgroup_width + n - 5]; n -= 3; }
        out[i] = total;"""
    wanted = []
    for i in range(THREADS):
        total = 7 + 39999 - i + i * 3 + 20000 + i * 2 + 1
        for n in range(20):
            total += (n + i) * 5 + i // 16 % 2 ^ 100 - n * 2
        for n in range(40, i, -3):
            total = total * 3 + n * 8 + n - 5 & 0xFFFFFFFF
        wanted.append(total)
    assert output(body, data, parameters=", global u32 data[]", before=before) == wanted


@pytest.mark.parametrize(
    "loop, sums",
    [
        ("for (k in 0..<workgroup_x - 1) {}", (0, 0)),  # limits -1 and 0
        ("for (u32 k in 0..<u32(workgroup_x * 20)) {}", (0, 210)),
        ("for (k in 3..<workgroup_x * 12) {}", (0, 72)),
        ("i32 k = 0; while (k <= workgroup_x * 12 - 1) {{ {} k++; }}", (0, 78)),
        ("i32 k = workgroup_x * 12 - 1; while (k >= 0) {{ {} k--; }}", (0, 78)),
    ],
)
def test_loops_whose_limit_is_known_only_at_run_time(loop, sums):
    """Such a loop may have no round, also when its counter counts down to 0."""
    data = np.arange(1, 41, dtype=np.uint32)
    body = f"u32 total = 0; {loop.format('total += data[k];')} out[i] = total;"
    found = output(body, data, parameters=", global u32 data[]")
    assert found == [sums[i // 16 % 2] for i in range(THREADS)]


def test_a_factor_with_the_bits_of_1_is_not_1():
    body = "q16 a = q16.bits(u32(i) << 16); out[i] = u32.bits(a * q16.bits(1_u32));"
    assert output(body) == list(range(THREADS))


def test_no_load_if_no_thread_needs_it():
    """The address is the same for all threads, so the load runs once for a warp or not at all."""
    data = np.arange(10, dtype=np.uint32)
    body = """
        u32 a = 5;
        if (i > 99) a = data[4000000];
        for (k in 0..<20) if (i > 99) a += data[4000000 + k];
        out[i] = a;"""
    assert output(body, data, parameters=", global u32 data[]") == [5] * THREADS


def test_the_right_side_loads_only_if_it_decides():
    """`i < n && a[i]` is a common way to stay in range, so it must not load out of range."""
    data = np.arange(10, dtype=np.uint32)
    parameters = ", global u32 data[]"
    body = "out[i] = if (i < 10 && data[i] > 4) 1 else 0;"
    assert output(body, data, parameters=parameters) == [int(4 < i < 10) for i in range(THREADS)]
    body = "out[i] = if (i >= 10 || data[i] > 4) 1 else 0;"
    assert output(body, data, parameters=parameters) == [int(i > 4) for i in range(THREADS)]
    body = "out[i] = if (i < 10) data[i] else 99;"
    assert output(body, data, parameters=parameters) == [*range(10), *[99] * 54]
    body = "u32 a = 5; if (i < 10) a = data[i]; out[i] = a;"
    assert output(body, data, parameters=parameters) == [*range(10), *[5] * 54]
    body = "u32 a = 0; for (n in i..<10) a += data[n]; out[i] = a;"
    assert output(body, data, parameters=parameters) == [sum(range(i, 10)) for i in range(THREADS)]
    with pytest.raises(MemoryFault):
        output("u32 a = data[i]; out[i] = if (i < 10) a else 99;", data, parameters=parameters)


def test_loads_stay_between_the_stores():
    body = """
        out[i] = 1; u32 a = out[i]; out[i] = a + 1; u32 b = out[i]; out[i] += a * 10 + b;
        for (u32 n in 0..<12) { u32 c = out[i]; out[i] = c + n; }"""
    assert output(body) == [2 + 10 + 2 + 66] * THREADS


def test_a_new_value_does_not_overtake_who_reads_the_old_one():
    """The load is slow, and the constant could be there at once."""
    data = np.arange(THREADS + 20, dtype=np.uint32)
    body = """
        u32 total = 0;
        u32 factor = u32(i);
        i32 n = 0;
        while (true) {
            if (n == 12) break;
            n++;
            total += (data[i + n - 1] ^ 3) * factor;
            factor = 5;
        }
        out[i] = total;"""
    wanted = [(i ^ 3) * i + sum(((i + n) ^ 3) * 5 for n in range(1, 12)) for i in range(THREADS)]
    assert output(body, data, parameters=", global u32 data[]") == wanted


def test_a_load_does_not_move_in_front_of_a_store():
    small = np.zeros(THREADS, np.float16)
    body = """
        f16 h = f16(i);
        f16 a = h * 2.0 + 1.0;
        a = max(a, 3.0);
        small[i] = h;
        f16 b = small[i] * 4.0 + 5.0;
        b = max(b, 7.0);
        out[i] = u32(a + b);"""
    found = output(body, small.view(np.uint16), parameters=", global f16 small[]")
    assert found == [max(2 * i + 1, 3) + max(4 * i + 5, 7) for i in range(THREADS)]


def test_colors_and_halves():
    """Packing is exact for all bytes, and an alpha may be computed (ISA-063, ISA-064)."""
    words = np.arange(64, dtype=np.uint32) * 0x04010203 + 0x80FF0001
    body = "out[i] = {};"
    data = ", global u32 data[]"
    same = "vec4 c = unpack_rgba8(data[i]); " + body.format("rgba8(c.r, c.g, c.b, c.a)")
    assert output(same, words, parameters=data) == words.tolist()
    opaque = "vec3 c = unpack_rgb8(data[i]); " + body.format("rgb8(c.r, c.g, c.b)")
    assert output(opaque, words, parameters=data) == (words | 0xFF000000).tolist()
    whole = body.format("rgba8(i * 8 - 100, 300, -1, 128)")
    reds = np.clip(np.arange(64) * 8 - 100, 0, 255)
    assert output(whole) == (reds + 0x8000FF00).tolist()

    floats = np.linspace(-9, 9, 128).astype(np.float16)
    pairs = np.frombuffer(floats.tobytes(), np.uint32)
    turned = "vec2 v = unpack_f16(data[i]); " + body.format("pack_f16(v.y, v.x)")
    expected = (pairs >> 16) | (pairs << np.uint32(16))
    assert output(turned, pairs, parameters=data) == expected.tolist()


def test_masks_and_shifts():
    """Bits that a mask drops are not computed. `output` compares this with the source."""
    rng = np.random.default_rng(11)
    data = rng.integers(0, 1 << 32, THREADS, np.uint64).astype(np.uint32)
    masks = ["0x00FF00FF", "0xFF00FF00", "0xFFFF", "0xFF", "0x1FF00", "0xFFFFFFFF", "0x80000001"]

    def term(depth: int) -> str:
        if not depth:
            return rng.choice(["a[i]", "a[63 - i]", "u32(i)", "(a[i] >> 8 & 255)"])
        a, amount = term(depth - 1), rng.choice([1, 8, 8, 16, 24, 31])
        return {
            "and": f"({a} & {rng.choice(masks)})",
            "left": f"({a} << {amount})",
            "right": f"({a} >> {amount})",
            "signed": f"u32.bits(i32.bits({a}) >> {amount})",
            "or": f"({a} | {term(depth - 1)})",
            "xor": f"({a} ^ {term(depth - 1)})",
            "add": f"({a} + {term(depth - 1)})",
        }[rng.choice(["and", "and", "and", "left", "right", "signed", "or", "or", "xor", "add"])]

    for _ in range(60):
        sums = " + ".join(f"{n} * ({term(5)} & {rng.choice(masks)})" for n in (1, 3))
        output(f"out[i] = {sums};", data, parameters=", global u32 a[]")


def test_atomics_and_barriers():
    body = """
        shared u32 count[2];
        shared u32 seen[16];
        if (thread < 2) count[thread] = 0;
        barrier();
        seen[atomic_add(count[0], 1)] = u32(thread);
        atomic_add(count[1], u32(thread));
        barrier();
        out[i] = seen[thread] + count[0] * 100 + count[1] * 10000;"""
    found = output(body)
    for start in range(0, THREADS, 16):
        group = found[start : start + 16]
        assert sorted(n % 100 for n in group) == list(range(16))
        assert {n // 100 for n in group} == {16 + 120 * 100}


def test_functions_take_arrays_and_give_nothing():
    before = """
        void put(global u32 to[], shared u32 from[], i32 n) { if (n > 40) return; to[n] = from[0]; }
        void nothing() { }"""
    body = "shared u32 one[1]; if (thread == 0) one[0] = 7; barrier(); nothing(); out[i] = 1;"
    found = output(body + " put(out, one, i);", before=before)
    assert found == [7] * 41 + [1] * 23


@pytest.mark.parametrize(
    "body, message",
    [
        ("out[0.5] = 1;", "0.5 is not an integer"),
        ("out[1.5_f16] = 1;", "an index must be u32 or i32, not f16"),
        ("out[0] = 1.5_f16;", "this element must be u32 but is f16"),
        ("out = 1;", "an array cannot be changed"),
        ("u32 a = out;", "an array is no value"),
        ("u32 a = 1; a[0] = 2;", "only an array has elements"),
        ("shared u32 a[thread];", "the size must be a constant integer"),
        ("atomic_add(out, 1);", "must be an element"),
        ("shared f16 a[4]; atomic_add(a[0], 1.0);", "needs u32 or i32 elements, not f16"),
        ("if (thread > 3) barrier();", "some threads may not get to this barrier"),
        ("if (thread > 3) return; barrier();", "some threads may not get to this barrier"),
        (
            "for (n in 0..<99) { if (n > thread) break; barrier(); }",
            "some threads may not get to this barrier",
        ),
        ("return 1;", "`return` in a void function has none"),
        ("u32 a = barrier();", "`barrier` gives no value"),
        ("out[0] = u32(phase(0.5));", "unknown name `time`"),
        ("while (true) { }", "never ends"),
    ],
)
def test_mistakes(body, message):
    assert message in error(body)


def test_the_size_of_a_shared_array_can_be_a_constant():
    before = "const N = 4; const u32 M = 2 * N;"
    k = kernel("shared u32 a[M + 1]; a[M] = 1; barrier(); out[0] = a[M];", before=before)
    assert k.lds_bytes == 36
    assert "`atomic_add`" in error("const A = atomic_add(out[0], 1);")
    assert "`out` is a variable" in error("const A = out[0];")


def test_arrays_with_rows():
    """The elements must be where Python has them, for each way to give an index and a length."""
    data = np.arange(4 * 6 * 32, dtype=np.uint32) * 7919
    before = """
        const ROWS = 6; const COLUMNS = 32;
        u32 third(global u32 row[COLUMNS]) { return row[3]; }
        u32 corner(global u32 table[_, COLUMNS], i32 n) { return table[n + 1, n + 2]; }"""
    parameters = ", global u32 a[_, ROWS, COLUMNS], global u32 b[_, workgroup_width * 4]"
    body = """
        shared u16 mine[2, 16];
        mine[1, thread] = u32(thread * 3);
        mine[0, thread] = 1;
        barrier();
        u32 total = a[i & 3, 2, i >> 1] + third(a[1, i & 3]) + corner(a[2], i & 3) + a[3, 5, 31];
        for (n in 0..<a[0].length) total += a[1, n, u32(i) & 31];
        for (n in 0..<23) total += b[n + 1, i >> 2] ^ b[n, i & 31];
        out[i] = total + mine[1, thread] + mine[0, 2] + u32(mine[0].length);"""
    a, b = data.reshape(4, 6, 32), data.reshape(24, 32)
    wanted = []
    for i in range(THREADS):
        total = int(a[i & 3, 2, i >> 1]) + int(a[1, i & 3, 3])
        total += int(a[2, (i & 3) + 1, (i & 3) + 2]) + int(a[3, 5, 31]) + int(a[1, :, i & 31].sum())
        total += sum(int(b[n + 1, i >> 2] ^ b[n, i & 31]) for n in range(23))
        wanted.append(total + i % 16 * 3 + 1 + 16 & 0xFFFFFFFF)
    assert BLOCK[0] * 4 == 32
    assert output(body, data, data, parameters=parameters, before=before) == wanted


def test_an_image_takes_a_position():
    """`x` comes first in the kernel, and last in Python."""
    data = np.arange(20 * 32, dtype=np.uint32) * 7919
    before = """
        const SIZE = ivec2(32, 20);
        u32 at(global u32 image[ivec2(32, _)], ivec2 p) { return image[p]; }
        ivec2 turned(ivec2 p) { return p.yx; }
        struct Tile { u32 kind; u32 colors[ivec2(3, 2)]; };"""
    body = """
        shared u32 mine[ivec2(8, 2)];
        mine[thread_pixel] = u32(thread_x * 10 + thread_y);
        barrier();
        ivec2 p = pixel;
        ivec2 q = min(p + ivec2(1, 2), ivec2(9, 7));
        p.x += 3;
        ivec2 step = if (i > 9) ivec2(1, 0) else ivec2(0, 1);
        for (n in 0..<11) q += step;
        u32 total = a[p] ^ at(a, q) ^ a[turned(pixel)] ^ a[(p & 3) * 2 - ivec2(0, p.y & 1)];
        out[i] = total + mine[ivec2(7, 1) - thread_pixel] + tiles[thread_y].colors[ivec2(2, 1)];"""
    parameters = ", global u32 a[ivec2(SIZE.x, SIZE.y)], global Tile tiles[]"
    a, wanted = data.reshape(20, 32), []
    tiles = np.arange(14, dtype=np.uint32) * 1000
    for i in range(THREADS):
        group, thread = i // 16, i % 16
        thread_x, thread_y = thread % 8, thread // 8
        x, y = group % 2 * 8 + thread_x, group // 2 * 2 + thread_y
        qx, qy = min(x + 1, 9), min(y + 2, 7)
        qx, qy = (qx + 11, qy) if i > 9 else (qx, qy + 11)
        px = x + 3
        total = a[y, px] ^ a[qy, qx] ^ a[x, y] ^ a[(y & 3) * 2 - (y & 1), (px & 3) * 2]
        total = int(total) + (7 - thread_x) * 10 + 1 - thread_y + int(tiles[7 * thread_y + 6])
        wanted.append(total & 0xFFFFFFFF)
    assert (BLOCK, GRID) == ((8, 2), (2, 2))
    assert output(body, data, tiles, parameters=parameters, before=before) == wanted


@pytest.mark.parametrize(
    "body, message",
    [
        ("a[1, 2] = 1;", "this array takes a position, such as [ivec2(x, y)]"),
        ("a[1] = 1;", "this array takes a position, such as [ivec2(x, y)]"),
        ("a[vec2(1.0, 2.0)] = 1;", "this array takes a position"),
        ("out[pixel] = 1;", "an index must be u32 or i32, not ivec2"),
        ("a = 1;", "an array cannot be changed"),
        ("u32 b = a;", "take an element, such as [ivec2(x, y)]"),
        ("i32 n = a.length;", "has a width and a height, no length"),
        ("take(a);", "`rows` must be global u32 [_, _] but is global u32 [ivec2]"),
        ("show(rows);", "`image` must be global u32 [ivec2] but is global u32 [_, _]"),
        ("wide(a);", "`image` needs the width 9, but this array has 8"),
        ("show(a);", None),
        ("ivec2 p = vec2(1.0, 2.0);", "must be ivec2 but is vec2"),
        ("ivec2 p = 1;", "must be ivec2 but is a number; write ivec2(...)"),
        ("ivec2 p = ivec2(1.5, 0);", "1.5 is not an integer"),
        ("ivec2 p = ivec2(column, 1.0_f16);", "must be i32 but is f16"),
        ("ivec2 p = ivec2(1, 2, 3);", "ivec2 needs 2 numbers, not 3"),
        ("ivec2 p = pixel; p.z = 1;", "an ivec2 has only 2 elements"),
        ("ivec2 p = pixel; vec3 b = p.xyx;", "an ivec2 has only 2 elements"),
        ("vec2 b = vec2(1.0, 2.0) + pixel;", "needs one type on both sides, not f16 and i32"),
        ("f16 b = length(vec2(1.0) * 1.0) + dot(pixel, pixel);", "needs a vector of f16"),
        ("if (pixel == pixel) out[0] = 1;", "needs numbers, not ivec2; compare the elements"),
        ("shared u32 b[ivec2(4, _)];", "the size must be a constant integer"),
        ("shared u32 b[ivec2(_, 4)];", "only the height may be unknown"),
        ("shared u32 b[ivec2(4, 4)][2];", "share one pair of brackets: [ivec2(width, height)]"),
        ("pixel = ivec2(0, 0);", "expected a statement"),
        ("shared u32 b[ivec2(8, 4)]; b[ivec2(7, 3)] = 1;", None),
        ("shared u32 b[ivec2(8, 4)]; b[ivec2(9, 0)] = 1;", "9 is too large: the length is 8"),
        ("shared u32 b[ivec2(8, 4)]; b[ivec2(column, 4)] = 1;", "4 is too large: the length is 4"),
        ("shared u32 b[ivec2(8, 4)]; b[ivec2(5)] = 1;", "5 is too large: the length is 4"),
        ("shared u32 b[ivec2(8, 4)]; b[ivec2(0, -1)] = 1;", "-1 is in front of the array"),
    ],
)
def test_mistakes_with_positions(body, message):
    before = """
        void take(global u32 rows[_, 8]) { rows[0, 0] = 1; }
        void show(global u32 image[ivec2(8, _)]) { image[ivec2(0, 0)] = 1; }
        void wide(global u32 image[ivec2(9, _)]) { image[ivec2(0, 0)] = 1; }"""
    parameters = "global u32 out[], global u32 a[ivec2(8, 4)], global u32 rows[4, 8]"
    if message is None:
        kernel(body, parameters, before).program()
    else:
        assert message in error(body, parameters, before)


TOP, BOTTOM = 2**31 - 1, -(2**31)
LIMITS = [0, 7, -5, 12, TOP - 30, TOP, BOTTOM, BOTTOM + 9]


@pytest.mark.parametrize(
    "written, numbers",
    [
        ("0..<i", lambda i: range(i)),
        ("i..<9", lambda i: range(i, 9)),
        ("i - 40..<i - 30", lambda i: range(i - 40, i - 30)),
        ("0..<5", lambda i: range(5)),
        ("0..<0", lambda i: range(0)),
        ("0..<20 step 3", lambda i: range(0, 20, 3)),
        ("0..=i", lambda i: range(i + 1)),
        ("i..=9", lambda i: range(i, 10)),
        ("i..=i", lambda i: range(i, i + 1)),
        ("a[4]..=a[5]", lambda i: range(0)),  # nothing is behind the largest number
        ("a[4]..=a[5] - 1", lambda i: range(TOP - 30, TOP)),
        ("-2..=-2", lambda i: range(-2, -1)),
        ("0..=20 step 4", lambda i: range(0, 21, 4)),
        ("0..=20 step 3", lambda i: range(0, 21, 3)),
        ("i & 3..=i >> 2 step 2", lambda i: range(i & 3, (i >> 2) + 1, 2)),
        ("2147483600..=2147483646 step 2", lambda i: range(TOP - 47, TOP, 2)),
        ("-7..<20 step 9", lambda i: range(-7, 20, 9)),
        ("i..<70 step 7", lambda i: range(i, 70, 7)),
        ("0..<i step 4", lambda i: range(0, i, 4)),
        ("i * 3..<i * 4 + 1 step 5", lambda i: range(i * 3, i * 4 + 1, 5)),
        (
            "a[(i & 3) * 2]..<a[(i & 3) * 2 + 1] step 2",
            lambda i: range(*LIMITS[(i & 3) * 2 :][:2], 2),
        ),
        ("a[4]..<a[5]", lambda i: range(TOP - 30, TOP)),
        ("a[4]..<a[5] step 7", lambda i: range(TOP - 30, TOP, 7)),
        ("a[4]..<a[5] step 2147483647", lambda i: range(TOP - 30, TOP, TOP)),
        ("a[6]..<a[5] step 1000000000", lambda i: range(BOTTOM, TOP, 10**9)),
        ("2147483600..<2147483647 step 10", lambda i: range(TOP - 47, TOP, 10)),
        ("2147483640..<2147483647", lambda i: range(TOP - 7, TOP)),
        ("TOP - i..<2147483647 step 9", lambda i: range(TOP - i, TOP, 9)),
        ("TOP - i..<2147483638 step 9", lambda i: range(TOP - i, TOP - 9, 9)),
        ("4294967200_u32..<4294967295 step 11", lambda i: range(2**32 - 96, 2**32 - 1, 11)),
        ("u32.bits(-1 - i)..<4294967295 step 4", lambda i: range(2**32 - 1 - i, 2**32 - 1, 4)),
        ("4294967290_u32..<4294967295", lambda i: range(2**32 - 6, 2**32 - 1)),
        ("u32(i)..<64 step 5_u32", lambda i: range(i, 64, 5)),
    ],
)
def test_a_range_counts_like_that_of_python(written, numbers):
    """Also up to the largest number, where one more step would wrap around."""
    body = f"""
        u32 total = 7;
        u32 rounds = 0;
        for (n in {written}) {{
            total = total * 31 + u32.bits(n);
            rounds++;
        }}
        out[i] = total ^ rounds << 24;"""
    wanted = []
    for i in range(THREADS):
        total, found = 7, numbers(i)
        for n in found:
            total = (total * 31 + n) & 0xFFFFFFFF
        wanted.append((total ^ len(found) << 24) & 0xFFFFFFFF)
    data = np.array(LIMITS, np.int32)
    assert (
        output(body, data, parameters=", global i32 a[8]", before="const TOP = 2147483647;")
        == wanted
    )


def test_a_range_is_fixed_before_its_first_round():
    body = """
        i32 end = 5;
        i32 total = 0;
        for (n in 0..<end) { end += n; total += 1; }
        for (n in end..<end + 3) {
            for (n in n..<n + 2) total += n;
            if (n == end + 1) continue;
            for (step in 0..<9 step 4) {
                i32 in = step;
                if (in > i) break;
                total += in * 1000;
            }
        }
        out[i] = u32(total);"""
    wanted = []
    for i in range(THREADS):
        total, end = 5, 15
        for n in range(end, end + 3):
            total += n + n + 1
            if n != end + 1:
                total += sum(1000 * k for k in range(0, 9, 4) if k <= i)
        wanted.append(total)
    assert output(body) == wanted


def test_loops_over_arrays():
    """An element is read once in a round, and a row or a record is a place."""
    before = """
        struct Pair { i16 a; u8 b[2]; };
        u32 sum(global u32 list[count], i32 count) {
            u32 total = 0;
            for (x in list) total += x;
            return total;
        }"""
    body = """
        shared u32 mine[16];
        for (n in thread..<16 step 16) mine[n] = u32(n * i);
        barrier();
        u32 total = sum(grid[1], 6);
        for (n, x in mine) total = total * 3 + x * u32(n);
        for (n, row in grid) for (x in row) { if (n == 2) continue; total ^= x + u32(n); }
        i32 at = 1;
        for (u32 x in grid[at]) { at = 0; total += x; }
        for (pair in pairs) {
            total += u32(pair.a * 5);
            for (u32 b in pair.b) total += b;
        }
        for (n, own in wide[i]) { own.a = i + n; own.b[1] = 200; total += u32(own.a); }
        out[i] = total;"""
    pair = np.dtype([("a", np.int16), ("b", np.uint8, 2)])
    grid = np.arange(24, dtype=np.uint32) * 9973 % 1009
    pairs, wide = np.zeros(5, pair), np.zeros(THREADS * 3, pair)
    pairs["a"], pairs["b"] = [3, -4, 500, 6, -7], np.arange(10).reshape(5, 2)
    parameters = ", global u32 grid[4, 6], global Pair pairs[5], global Pair wide[64, 3]"
    wanted, rows = [], grid.reshape(4, 6).tolist()
    for i in range(THREADS):
        total = sum(rows[1])
        for n in range(16):
            total = total * 3 + n * (i // 16 * 16 + n) * n
        total &= 0xFFFFFFFF
        for n in (0, 1, 3):
            for x in rows[n]:
                total ^= x + n
        total += sum(rows[1]) + int(pairs["a"].sum()) * 5 + 45 + 3 * i + 3
        wanted.append(total & 0xFFFFFFFF)
    assert output(body, grid, pairs, wide, parameters=parameters, before=before) == wanted


@pytest.mark.parametrize(
    "loop, start, end, step",
    [
        ("n in 0..<count", "0", "count", 1),
        ("n in 0..<4", "0", "4", 1),
        ("n in 0..<99 step 3", "0", "99", 3),
        ("n in i..<count", "i", "count", 1),
        ("n in i..=count", "i", "count + 1", 1),
        ("n in i..<400 step 64", "i", "400", 64),
        ("n, x in a", "0", "count", 1),
    ],
)
def test_a_loop_costs_the_same_as_by_hand(loop, start, end, step):
    parameters = "global u32 out[], global u32 a[count], i32 count"
    add = "total += a[n] * u32(n + 3);"
    by_hand = f"i32 n = {start}; while (n < {end}) {{ {add} n += {step}; }}"
    words = [
        kernel(f"{INDEX} u32 total = 0; {text} out[i] = total;", parameters).program().words()
        for text in (f"for ({loop}) {add}", by_hand)
    ]
    assert words[0] == words[1]


@pytest.mark.parametrize(
    "body, message",
    [
        ("for (i32 n = 0; n < 9; n++) { }", "a loop is `for (n in 0..<count)`"),
        ("i32 n; for (n = 0; n < 9; n++) { }", "a loop is `for (n in 0..<count)`"),
        ("for (;;) { }", "`while` does the rest"),
        ("for (n in 0..<3) n = 1;", "`n` counts the rounds of its loop and cannot be changed"),
        ("for (n in 0..<3) n++;", "`n` counts the rounds of its loop and cannot be changed"),
        ("for (n, x in a) n += 1;", "`n` counts the rounds of its loop"),
        (
            "for (n, x in a) x = 1;",
            "`x` is only a copy; write to the array itself, with `for (n, x in ...)`",
        ),
        ("for (x in rows[1]) x = 1;", "`x` is only a copy"),
        ("for (n in 0..<3) { } out[0] = u32(n);", "unknown name `n`"),
        ("for (n in 5..<3) { }", "a range only counts up, but this is 5..<3"),
        ("for (n in 5..=4) { }", "a range only counts up, but this is 5..=4"),
        (
            "for (n in 0..3) { }",
            "does `..` include the end? Write `..<` if not, or `..=` if it does",
        ),
        ("for (n in share(0..3)) { }", "does `..` include the end?"),
        ("for (n in 0..=2147483647) { }", "cannot include 2147483647, the largest i32"),
        ("for (u32 n in 9..=0xFFFFFFFF) { }", "cannot include 4294967295, the largest u32"),
        ("for (n in 0..=1.5) { }", "1.5 is not an integer"),
        ("for (n in 0..=1.5_q16) { }", "a range counts in i32 or u32, not q16"),
        ("for (n in 0..<1.5) { }", "1.5 is not an integer"),
        ("for (n in 0..<1.5_q16) { }", "a range counts in i32 or u32, not q16"),
        ("for (q16 n in 0..<3) { }", "a range counts in i32 or u32, not q16"),
        ("for (n in pixel..<pixel) { }", "a range counts in i32 or u32, not ivec2"),
        ("for (n in 0..<a) { }", "an array is no value"),
        ("for (n in column..<3_u32) { }", "the end of the range must be i32 but is u32"),
        ("for (u32 n in 0..<column) { }", "the end of the range must be u32 but is i32"),
        ("for (u32 n in -1..<3) { }", "-1 does not fit"),
        ("for (n in 0..<9 step 0) { }", "the step must be a constant integer above 0"),
        ("for (n in 0..<9 step -1) { }", "the step must be a constant integer above 0"),
        ("for (n in 0..<9 step column) { }", "the step must be a constant integer above 0"),
        ("for (n in 0..<9 step 1.0_f16) { }", "the step must be a constant integer above 0"),
        ("for (n in 9) { }", "a loop needs an array, or a range such as 0..<count"),
        ("for (n in column) { }", "a loop needs an array, or a range such as 0..<count"),
        ("for (n in one) { }", "a loop needs an array, or a range such as 0..<count"),
        ("for (x in out) { }", "nothing says how long this array is"),
        ("for (x in image) { }", "this loop needs a list, but the array takes positions"),
        ("for (n, x in 0..<3) { }", "a range has only one name, an array may have two"),
        ("for (i32 n, x in a) { }", "two names take no type"),
        ("for (n, n in a) { }", "there already is a `n`"),
        ("for (i32 x in a) { }", "`x` must be i32 but is u32"),
        ("for (u32 r in rows) { }", "`r` is a row and takes no type"),
        ("for (n in 0..<3 { }", "expected `)`"),
        ("for (n in 0..<3) i32 n = 4;", None),
        ("for (n in 5..<5) { }", None),
        ("u32 in = 1; u32 step = 2; for (step in 0..<step step 2) out[in] = step;", None),
        ("for (n in 0..<3) { i32 k = n; k++; out[k] = 1; }", None),
    ],
)
def test_mistakes_with_loops(body, message):
    before = "struct One { u32 a; };"
    parameters = "global u32 out[], global u32 a[7], global u32 rows[3, 4], global One one"
    parameters += ", global u32 image[ivec2(4, 4)]"
    if message is None:
        kernel(body, parameters, before).program()
    else:
        assert message in error(body, parameters, before)


SHARED_RANGES = [
    ("0..<32", range(32)),  # the same rounds for all, written out or not
    ("0..<320", range(320)),
    ("0..=31", range(32)),
    ("0..=64 step 2", range(0, 65, 2)),
    ("a[2]..=a[3]", range(-5, 13)),
    ("a[6]..=a[7]", range(BOTTOM, BOTTOM + 10)),
    ("5..<5 + 64 step 2", range(5, 69, 2)),
    ("0_u32..<48", range(48)),
    ("0..<0", range(0)),
    ("0..<3", range(3)),  # some threads get nothing
    ("0..<50", range(50)),
    ("-9..<50 step 3", range(-9, 50, 3)),
    ("0..<a[1]", range(7)),
    ("0..<a[3] + 30 step 4", range(0, 42, 4)),
    ("a[2]..<a[3]", range(-5, 12)),
    ("a[3]..<a[2]", range(0)),
    ("a[4]..<a[5]", range(TOP - 30, TOP)),
    ("a[4]..<a[5] step 7", range(TOP - 30, TOP, 7)),
    ("a[5]..<a[1]", range(0)),  # the first number of a thread would wrap around
    ("a[5] - 3..<a[5]", range(TOP - 3, TOP)),
    ("2147483600..<2147483647 step 10", range(TOP - 47, TOP, 10)),
    ("a[6]..<a[7]", range(BOTTOM, BOTTOM + 9)),
    ("a[6]..<a[5] step 100000000", range(BOTTOM, TOP, 10**8)),
    ("4294967280_u32..<4294967295", range(2**32 - 16, 2**32 - 1)),
]


@pytest.mark.parametrize("which", ["share", "share_x", "share_y"])
@pytest.mark.parametrize("written, numbers", SHARED_RANGES)
def test_threads_share_a_range(written, numbers, which):
    """Each number goes to one thread of the workgroup, or to one column or row of threads."""
    body = f"""
        u32 total = 7;
        u32 rounds = 0;
        for (n in {which}({written})) {{
            total = total * 31 + u32.bits(n);
            rounds++;
        }}
        out[i] = total ^ rounds << 24;"""
    wanted = []
    for i in range(THREADS):
        thread = i % 16
        first, count = {
            "share": (thread, 16),
            "share_x": (thread % 8, 8),
            "share_y": (thread // 8, 2),
        }[which]
        own = numbers[first::count]
        total = 7
        for n in own:
            total = (total * 31 + n) & 0xFFFFFFFF
        wanted.append((total ^ len(own) << 24) & 0xFFFFFFFF)
    data = np.array(LIMITS, np.int32)
    assert output(body, data, parameters=", global i32 a[8]", size="(8, 2)") == wanted


def test_threads_share_an_array():
    """All rounds of a known length are the same for all threads, so they may hold a barrier."""
    before = """
        const WIDTH = 8;
        u32 sum(global u32 list[count], i32 count) {
            u32 total = 0;
            for (n, x in share(list)) total += x * u32(n);
            return total;
        }"""
    body = """
        shared u32 mine[workgroup_width * workgroup_height * 2];
        for (n in share(0..<mine.length)) mine[n] = u32(n * n);
        barrier();
        u32 total = sum(a, 21);
        for (n, x in share(mine)) { total = total * 5 + x; barrier(); mine[n] = total; barrier(); }
        for (y in share_y(0..<4)) for (x in share_x(0..<WIDTH)) total ^= u32(y * 100 + x);
        out[i] = total + u32(workgroup_width);"""
    a, wanted = np.arange(21, dtype=np.uint32) * 77 % 1000, []
    for i in range(THREADS):
        thread = i % 16
        total = sum(int(a[n]) * n for n in range(thread, 21, 16))
        for n in (thread, thread + 16):
            total = total * 5 + n * n
        for y in (thread // 8, thread // 8 + 2):
            total ^= y * 100 + thread % 8
        wanted.append(total + 8 & 0xFFFFFFFF)
    size = "(WIDTH, 16 / WIDTH)"
    parameters = ", global u32 a[]"
    assert output(body, a, parameters=parameters, before=before, size=size) == wanted


@pytest.mark.parametrize("width, height", [(8, 1), (8, 8), (16, 4), (32, 2), (64, 1)])
def test_a_warp_is_inside_of_one_row(width, height):
    """If the kernel says so with its size, the row is uniform."""
    check_rows(width, height, "uniform")


@pytest.mark.parametrize("width, height", [(24, 1), (4, 4), (2, 8), (12, 4)])
def test_other_warps_have_several_rows(width, height):
    check_rows(width, height, "")
    with pytest.raises(CompileError, match="uniform"):
        check_rows(width, height, "uniform")


def check_rows(width: int, height: int, uniform: str) -> None:
    body = f"{uniform} i32 y = row * 256 + thread_y; out[row * {2 * width} + column] = u32(y);"
    k = kernel(body, size=f"({width}, {height})")
    host = Host()
    out = host.memory.alloc(4 * 4 * width * height)
    host.launch(k, [out], (width, height), (2, 2))
    wanted = [y * 256 + y % height for y in range(2 * height) for _ in range(2 * width)]
    assert host.download(out, len(wanted)).tolist() == wanted


@pytest.mark.parametrize("launch", ["stress", "examples", "tree", "display"])
def test_a_launch_must_have_the_size_that_the_kernel_says(launch):
    k = kernel("out[thread] = 1;", size="(16, 2)")
    assert k.size == (16, 2) and kernel("out[thread] = 1;").size is None
    message = "`test` needs workgroups of 16 x 2 threads, not 8 x "
    with pytest.raises(ValueError, match=message):
        if launch == "stress":
            Host().launch(k, [0], (8, 4))
        elif launch == "examples":
            ImageHost(8, 8).draw(k, [0])
        elif launch == "tree":
            interpret_kernel(k, [0], Memory(), (8, 4))
        else:
            Program(Simulated(), {"test": k}, {"test": (8, 4)})


@pytest.mark.parametrize(
    "size, body, message",
    [
        ("", "for (n in share(0..<64)) { }", "`share` needs the size of the workgroup"),
        ("", "for (n in share_y(0..<64)) { }", "`share_y` needs the size of the workgroup"),
        ("(8, 2)", "for (n in share(0..<64)) n = 1;", "`n` counts the rounds of its loop"),
        ("(8, 2)", "for (n in share(0..<a)) n = 1;", "`n` counts the rounds of its loop"),
        ("(8, 2)", "for (n in share(0..<64) step 2) { }", "expected `)`"),
        ("(8, 2)", "for (n in share(9)) { }", "a loop needs an array, or a range"),
        ("(8, 2)", "for (n in share(0..<a step 200000000)) { }", "this step is too large to share"),
        ("(8, 2)", "u32 share = 4; for (n in share..<9_u32) { }", None),
        ("(8, 1)", "shared u32 mine[workgroup_width]; mine[thread] = 1;", None),
        ("(5, 2)", "", "a workgroup has 8, 16, ... or 64 threads, not 10"),
        ("(16, 8)", "", "a workgroup has 8, 16, ... or 64 threads, not 128"),
        ("(0, 8)", "", "a length must be an integer above 0"),
        ("(a, 8)", "", "unknown name `a`"),
        ("(8)", "", "expected `,`"),
    ],
)
def test_mistakes_with_share(size, body, message):
    if message is None:
        kernel(body, "global u32 out[], i32 a", size=size).program()
    else:
        assert message in error(body, "global u32 out[], i32 a", size=size)


def test_a_function_that_shares_is_checked_without_a_size():
    """Another kernel of the file has one, and this kernel does not use the function."""
    before = "void clear(shared u32 list[n], i32 n) { for (k in share(0..<n)) list[k] = 0; }"
    kernel("out[0] = 1;", before=before).program()
    assert "`share` needs the size" in error("shared u32 mine[8]; clear(mine, 8);", before=before)


def launch_in_one_buffer(body: str, parameters: str, *places: int, before: str = "") -> None:
    """All arrays are parts of one buffer of 1024 words. A single launch of 8 threads."""
    host = Host(check_arrays=True)
    start = host.upload(np.arange(1024, dtype=np.uint32))
    k = kernel(body, parameters, before)
    host.launch(k, [start + 4 * n for n in places], (8, 1), lds=k.lds_bytes)


@pytest.mark.parametrize(
    "body, message",
    [
        ("a[column] = b[column + 8];", None),
        ("a[column + 1] = 5;", "test.pcc:2:55: element 8 of `a`, which has 8 elements"),
        ("a[column] = b[column + 9];", "element 16 of `b`, which has 16 elements"),
        ("a[column] = b[column - 1];", "element -1 of `b`, which has 16 elements"),
        ("if (column < 7) a[column + 1] = 5;", None),
        ("atomic_add(b[column * 3], 1);", "element 18 of `b`, which has 16 elements"),
        ("a[column] = at(b, column);", None),
        ("a[column] = at(a, column) + at(b, column + 9);", "element 16 of `b`"),
        ("a[column] = at(b, 0) + at(a, column + 1);", "element 8 of `a`"),
        ("for (n in 0..<17) a[column] = b[n];", "element 16 of `b`"),
        ("for (n in 0..<16) a[column] = b[n];", None),
        ("shared u32 c[8]; shared u32 d[8]; c[thread + 1] = 1; d[thread] = 1;", "element 8 of `c`"),
        ("shared u32 c[8]; shared u32 d[8]; d[thread - 1] = 1;", "element -1 of `d`"),
        ("shared u32 c[8]; shared u32 d[8]; d[thread] = 1; c[thread] = 1;", None),
    ],
)
def test_the_simulator_checks_each_access_against_its_own_array(body, message):
    """Every one of these addresses is inside of the buffer, so only the array can tell."""
    before = "u32 at(global u32 list[], i32 n) { return list[n]; }"
    parameters = "global u32 a[8], global u32 b[16]"
    if message is None:
        launch_in_one_buffer(body, parameters, 100, 200, before=before)
        return
    with pytest.raises(MemoryFault) as e:
        launch_in_one_buffer(body, parameters, 100, 200, before=before)
    assert message in str(e.value)


@pytest.mark.parametrize(
    "length, words, count",
    [
        ("n", (9,), 9),
        ("n * 2 + 1", (4,), 9),
        ("if (n > 4) n else 9", (3,), 9),
        ("max(n, 9)", (3,), 9),
        ("n, 3", (3,), 9),
        ("_, n", (3,), 1024 - 100),  # up to the end of the buffer
        ("", (0,), 1024 - 100),
        ("ivec2(n, 3)", (3,), 9),
        ("workgroup_width + n", (1,), 9),
        ("n", (0,), 0),
        ("n", (-5,), 0),
    ],
)
def test_the_length_of_an_array_in_a_launch(length, words, count):
    memory = Memory()
    start = memory.alloc(4096)
    first = (
        "a[ivec2(0, 0)]"
        if "ivec2" in length
        else "a[0, 0]"
        if ", 3" in length or length.startswith("_")
        else "a[0]"
    )
    k = kernel(f"{first} = 1;", f"global u32 a[{length}], i32 n")
    (limit,) = k.limits([start + 400, *words], (8, 1), memory).values()
    assert (limit.start, limit.end) == (start + 400, start + 400 + 4 * count)


def test_a_buffer_must_hold_the_array_that_a_kernel_declares():
    parameters = "global u32 a[n, 8], i32 n"
    host = Host(check_arrays=True)
    small = host.upload(np.zeros(60, np.uint32))
    host.launch(kernel("a[0, column] = 1;", parameters), [small, 7], (8, 1))
    with pytest.raises(
        ValueError, match="`a` of `test` declares 64 elements, but its buffer has 60"
    ):
        host.launch(kernel("a[0, column] = 1;", parameters), [small, 8], (8, 1))
    with pytest.raises(ValueError, match="`test` needs 2 words, not 1: a, n"):
        host.launch(kernel("a[0, column] = 1;", parameters), [small], (8, 1))


def test_an_address_in_no_buffer_is_reported_as_that():
    with pytest.raises(MemoryFault, match="is outside every buffer"):
        Host(check_arrays=True).launch(kernel("a[column] = 1;", "global u32 a[]"), [0], (8, 1))


def test_the_check_of_arrays_is_an_option():
    host = Host()
    start = host.upload(np.zeros(16, np.uint32))
    host.launch(kernel("a[column + 8] = 1;", "global u32 a[8]"), [start], (8, 1))
    assert host.download(start, 16).tolist() == [0] * 8 + [1] * 8


def every_access_has_its_array(k: CompiledKernel) -> None:
    program, places, _ = k.made
    for instr, place in zip(program.instrs, places, strict=True):
        memory = instr.name in ("LD", "ST", "ATOM_ADD") and instr.space != "const"
        assert bool(place.array) == memory, (k.name, place.at)


def test_every_memory_instruction_knows_its_array():
    for file in [*(ROOT / "programs" / "kernels").glob("*.pcc")]:
        for k in CompiledKernel.load_all(file):
            every_access_has_its_array(k)


def test_rows_cost_the_same_as_by_hand():
    def names(body: str, parameters: str) -> list[str]:
        parameters = f"global u32 out[], {parameters}, i32 width"
        return sorted(i.name for i in kernel(f"{INDEX} {body}", parameters).program().instrs)

    sum_of = "out[i] = {} + {} + {};"
    rows = sum_of.format("a[row + 1, column]", "a[row, column]", "a[row, column + 1]")
    by_hand = "a[at + width]", "a[at]", "a[at + 1]"
    flat = "i32 at = row * width + column; " + sum_of.format(*by_hand)
    assert names(rows, "global u32 a[_, width]") == names(flat, "global u32 a[]")
    rows = "for (n in 0..<4) a[thread_y + 2 * n, thread_x] = 5;"
    flat = "i32 at = 16 * thread_y + thread_x; for (n in 0..<4) a[at + 32 * n] = 5;"
    assert names(rows, "global u32 a[_, 16]") == names(flat, "global u32 a[]")


@pytest.mark.parametrize(
    "body, message",
    [
        ("a[1, 4] = 1;", "the index 4 is too large: the length is 4"),
        ("a[3, 0] = 1;", "the index 3 is too large: the length is 3"),
        ("a[-1, 0] = 1;", "the index -1 is in front of the array"),
        ("a[if (thread > 0) 1 else 3, 0] = 1;", "the index 3 is too large"),
        ("a[1] = 1;", "this is a whole row"),
        ("u32 b = a[1];", "an array is no value"),
        ("a[1, 2, 0] = 1;", "only an array has elements"),
        ("a[1, 0.5] = 1;", "0.5 is not an integer"),
        ("atomic_add(a[1], 1);", "this is a whole row"),
        ("i32 n = out.length;", "nothing says how long this array is"),
        ("u32 b = 1; i32 n = b.length;", "only an array has a length"),
        ("a.length = 1;", "the length of an array cannot be changed"),
        ("shared u32 b[2, _];", "only the first length may be unknown"),
        ("a[1][2] = 1;", "share one pair of brackets: a[y, x]"),
        ("u32 b = a[1][2];", "share one pair of brackets: a[y, x]"),
        ("shared u32 b[2][3];", "share one pair of brackets: [height, width]"),
        ("shared u32 b[][3];", "share one pair of brackets: [_, width]"),
        ("shared u32 b[_];", "write [] for one unknown length"),
        ("shared u32 b[_, 3];", "the size must be a constant integer"),
        ("a[_, 1] = 1;", "unknown name `_`"),
        ("shared u32 b[];", "the size must be a constant integer"),
        ("shared u32 b[2, thread];", "the size must be a constant integer"),
        ("shared u32 b[0];", "a length must be an integer above 0"),
        ("five(a[1]);", "`row` needs the length 5, but this array has 4"),
        ("rows(a);", "`table` needs the length 5, but the rows of this array have 4"),
        ("five(a);", "must be global u32 [] but is global u32 [_, _]"),
        ("two(a[1], 4);", None),
        (
            "two(a[1], i32(out[0]));",
            "`row` needs the length that it declares, but this array has 4",
        ),
        ("five(out);", None),
    ],
)
def test_mistakes_with_lengths(body, message):
    before = """
        void five(global u32 row[5]) { row[0] = 1; }
        void two(global u32 row[n], i32 n) { row[0] = 1; }
        void rows(global u32 table[_, 5]) { table[0, 0] = 1; }"""
    parameters = "global u32 out[], global u32 a[3, 4]"
    if message is None:
        kernel(body, parameters, before).program()
    else:
        assert message in error(body, parameters, before)


RECORDS = """
    struct Pair { u8 a; i16 b; };
    const COUNT = 3;
    struct Item {
        u16 kind;
        q16 place;
        Pair pairs[COUNT];
        f16 small;
        f16 table[2, COUNT];
        i8 last;
    };"""
PAIR = np.dtype([("a", "u1"), ("b", "<i2")], align=True)
ITEM = np.dtype(
    [
        ("kind", "<u2"),
        ("place", "<i4"),
        ("pairs", PAIR, 3),
        ("small", "<f2"),
        ("table", "<f2", (2, 3)),
        ("last", "i1"),
    ],
    align=True,
)


def items(count: int) -> np.ndarray:
    """Records with numbers everywhere, and none in the gaps."""
    rng, found = np.random.default_rng(4), np.zeros(count, ITEM)
    found["kind"], found["place"] = rng.integers(0, 9999, (2, count))
    found["pairs"]["a"] = rng.integers(0, 256, (count, 3))
    found["pairs"]["b"] = rng.integers(-9999, 9999, (count, 3))
    found["small"], found["last"] = rng.integers(0, 99, count), rng.integers(-99, 99, count)
    found["table"] = rng.integers(0, 99, (count, 2, 3))
    return found


def test_records_lie_in_memory_as_in_c():
    data = items(THREADS)
    before = (
        RECORDS
        + """
        i32 both(global Pair pair) { return i32(pair.a) + pair.b; }
        i32 all(global Pair pairs[], uniform i32 n) { return pairs[n].b + both(pairs[0]); }"""
    )
    body = """
        i32 total = i32(a[i].kind) + i32.bits(a[i].place) + a[i].last + i32(a[i].small);
        total += both(a[i].pairs[1]) + all(a[i].pairs, 2) + a[i].pairs[i & 1].b;
        total += i32(a[i].table[1, 2]) + i32(a[i].table[i & 1, i >> 5]) + a[5].last;
        for (k in 0..<a[i].pairs.length) total += a[k].pairs[k].b;
        out[i] = u32(total);"""
    wanted = []
    for i, item in enumerate(data):
        a, b = (item["pairs"][k].astype(int) for k in "ab")
        table = item["table"].astype(int)
        total = int(item["kind"]) + int(item["place"]) + int(item["last"]) + int(item["small"])
        total += a[1] + b[1] + b[2] + a[0] + b[0] + b[i & 1]
        total += table[1, 2] + table[i & 1, i >> 5] + int(data[5]["last"])
        total += sum(int(data[k]["pairs"][k]["b"]) for k in range(3))
        wanted.append(int(total) & 0xFFFFFFFF)
    assert output(body, data, parameters=", global Item a[64]", before=before) == wanted


def test_records_are_written_field_by_field():
    """`output` compares all of memory. Here the gaps between the fields stay as they were."""
    before = (
        RECORDS
        + """
        struct Sum { u32 total; i32 least; };
        void set(global Pair pair, i32 n) { pair.a = u32(n); pair.b = -n; pair.b *= 2; }"""
    )
    body = """
        shared Pair mine[2, 16];
        shared u32 after[1];
        mine[1, thread].b = thread * 3;
        if (thread == 0) after[0] = 7;
        barrier();
        set(a[i].pairs[2], i);
        a[i].table[1, 0] += 1.5;
        a[i].kind++;
        atomic_add(sum.total, u32(i));
        if (i == 0) sum.least = -5;
        out[i] = u32(mine[1, 15 - thread].b) + after[0];"""
    parameters = ", global Item a[], global Sum sum"
    sums = np.zeros(1, [("total", "<u4"), ("least", "<i4")])
    found = output(body, items(THREADS), sums, parameters=parameters, before=before)
    assert found == [(15 - i % 16) * 3 + 7 for i in range(THREADS)]
    assert kernel(body, "global u32 out[], i32 i" + parameters, before).lds_bytes == 32 * 4 + 4


def test_global_records_get_the_right_bytes():
    """Python reads what the kernel wrote, by the names of the fields."""
    data, sums = items(THREADS), np.zeros(1, [("total", "<u4"), ("least", "<i4")])
    before = RECORDS + "struct Sum { u32 total; i32 least; };"
    body = """
        a[i].pairs[2].b = -i;
        a[i].table[1, 0] += 1.5;
        a[i].last = i;
        atomic_add(sum.total, u32(i));
        if (i == 0) sum.least = -5;"""
    k = kernel(f"{INDEX} {body}", "global Item a[], global Sum sum", before)
    host = Host()
    addresses = [host.memory.alloc(array.nbytes) for array in (data, sums)]
    for address, array in zip(addresses, (data, sums), strict=True):
        host.memory.write(address, array.tobytes())
    host.launch(k, addresses, BLOCK, GRID)
    found = np.frombuffer(host.memory.read(addresses[0], data.nbytes), ITEM)
    data["pairs"]["b"][:, 2] = -np.arange(THREADS)
    data["table"][:, 1, 0] += 1.5
    data["last"] = np.arange(THREADS)
    assert found.tobytes() == data.tobytes()
    total, least = np.frombuffer(host.memory.read(addresses[1], sums.nbytes), sums.dtype)[0]
    assert (total, least) == (sum(range(THREADS)), -5)


def test_fields_far_from_the_start():
    """An instruction has 16 bits for the constant part of an address (ISA-080)."""
    data = np.arange(30000, dtype=np.uint32) * 7
    before = "struct Far { u32 near; u32 gap[9000]; u32 far; u32 more[998]; };"
    body = "out[i] = a[0].far + a[1].far + a[i & 1].far + a[thread_y & 1].gap[8999] + a[2].more[i];"
    far, wanted = data.reshape(3, 10000), []
    for i in range(THREADS):
        y = i % 16 // BLOCK[0]
        total = far[0, 9001] + far[1, 9001] + far[i & 1, 9001] + far[y & 1, 9000]
        wanted.append(int(total + far[2, 9002 + i]))
    assert output(body, data, parameters=", global Far a[]", before=before) == wanted


def test_records_cost_the_same_as_by_hand():
    def names(body: str, parameters: str) -> list[str]:
        before = (
            "struct Edge { i32 a; i32 b; }; struct Shape { Edge edges[3]; u32 color; u32 kind; };"
        )
        parameters = f"global u32 out[], {parameters}"
        k = kernel(f"{INDEX} {body}", parameters, before)
        return sorted(i.name for i in k.program().instrs)

    body = "out[i] = {} + u32({}) + u32({});"
    records = body.format("a[i].color", "a[i].edges[1].b", "a[i + 1].edges[0].a")
    by_hand = body.format("a[8*i + 6]", "a[8*i + 3]", "a[8*i + 8]")
    assert names(records, "global Shape a[]") == names(by_hand, "global u32 a[]")


@pytest.mark.parametrize(
    "body, message",
    [
        ("a[0].size = 1;", "a `Item` has no field `size`, but: kind, place, pairs"),
        ("a[0] = 1;", "this is a whole record; take a field of it, such as .kind"),
        ("u32 b = a[0];", "a record in memory is no value; take a field, such as .kind"),
        ("a[0].pairs = 1;", "this is a whole row; take an element"),
        ("a.kind = 1;", "an array cannot be changed, only its elements"),
        ("u32 b = a.kind;", "an array has no `.kind`; take an element, such as [0]"),
        ("a[0].kind.x = 1;", "only an element or a field can be changed here"),
        ("u32 b = a[0].kind.x;", "only a vector has elements"),
        ("a[0].place = 1_i32;", "this element must be q16 but is i32"),
        ("a[0].pairs[3].a = 1;", "the index 3 is too large: the length is 3"),
        ("a[0].pairs.length = 1;", "the length of an array cannot be changed"),
        ("atomic_add(a[0].kind, 1);", "needs u32 or i32 elements, not u16"),
        (
            "Item b = a[0];",
            "a `Item` stays in memory, because it has `kind`, and a u16 is no value",
        ),
        ("shared Thing b[4];", "unknown type `Thing`"),
        ("take(a[0]);", "`pair` must be global Pair but is global Item"),
        ("take(a[0].pairs);", "`pair` must be global Pair but is global Pair []"),
        ("one = 1;", "a record cannot be changed, only its fields"),
        ("one.a = 1; one.b += 2; one.b++; for (n in 0..<99) one.a = u32(n);", None),
    ],
)
def test_mistakes_with_records(body, message):
    before = RECORDS + "void take(global Pair pair) { pair.a = 1; }"
    parameters = "global Item a[], global Pair one"
    if message is None:
        kernel(body, parameters, before).program()
    else:
        assert message in error(body, parameters, before)


@pytest.mark.parametrize(
    "before, message",
    [
        ("struct A { A a; };", "a `A` cannot be a part of itself"),
        ("struct A { B b[2]; }; struct B { A a; };", "cannot be a part of itself"),
        ("struct A { };", "`A` has no fields"),
        ("struct A { u32 a; u32 a; };", "there already is a field `a`"),
        ("struct A { u32 a; }; struct A { u32 b; };", "there already is a record `A`"),
        ("struct A { Thing a; };", "unknown type `Thing`"),
        ("struct A { uniform u32 a; };", "the type of an element"),
        ("struct A { u32 a, b; };", "each field has its own type; write `u32 a; u32 ...;`"),
        ("struct A { u32 a[2], b; };", "each field has its own type"),
        ("struct A { u32 a[]; };", "the size must be a constant integer"),
        ("struct A { u32 a[column]; };", "is not constant"),
        ("struct A { u32 a[0]; };", "a length must be an integer above 0"),
        ("struct A { u32 a; }", "expected `;`"),
        ("void f(global Thing a) { }", "unknown type `Thing`"),
    ],
)
def test_mistakes_in_records(before, message):
    assert message in error("", before=before)


def test_a_counter_may_be_outside_where_nothing_runs():
    body = "u32 t = 0; for (n in 0..<4) if (n > 0) t += a[n - 1]; out[i] = t;"
    data = np.array([5, 6, 7], np.uint32)
    assert output(body, data, parameters=", global u32 a[3]") == [18] * THREADS


def test_mistakes_in_the_lengths_of_parameters():
    assert "cannot come from memory" in error("", "global u32 a[], global u32 b[a[0]]")
    assert "a length must be u32 or i32" in error("", "global u32 a[x], f16 x")
    assert "a length must be an integer above 0" in error("", "global u32 a[1.5]")
    assert "unknown name `n`" in error("", "global u32 a[n]")


def test_mistakes_in_a_file():
    assert "must be declared in a kernel" in error("f();", before="void f() { shared u32 a[4]; }")
    assert "`f` gives no value" in error("u32 a = f();", before="void f() { }")
    assert "needs a value" in error("u32 a = f();", before="u32 f() { return; }")
    assert "must be global u8 []" in error("f(out);", before="void f(global u8 a[]) { }")
    assert "the host cannot pass" in error("", "shared u32 a[]")
    assert "there are no pointers; an array is `global u8 name[]`" in error("", "global u8 *a")
    names = kernel_names(
        Source("t", (ROOT / "programs/kernels/histogram.pcc").read_text(encoding="utf-8"))
    )
    assert names == ["count", "pack"]
    with pytest.raises(CompileError, match="not exactly one kernel, but: count, pack"):
        load("programs/kernels/histogram.pcc")


def test_a_barrier_in_a_loop_of_all_threads():
    body = """
        shared u32 ring[16];
        ring[thread] = u32(thread);
        for (n in 0..<11) {
            barrier();
            u32 next = ring[(thread + 1) & 15];
            barrier();
            ring[thread] = next + 1;
        }
        barrier();
        out[i] = ring[thread];"""
    assert output(body) == [(i % 16 + 11) % 16 + 11 for i in range(THREADS)]


def test_the_listing_of_a_kernel():
    text = kernel_listing(load("programs/kernels/histogram.pcc", "count"))
    assert "1024 bytes of LDS" in text and "arguments: pixels, bins" in text
    assert "histogram.pcc:10: barrier();" in text


# What the compiler makes of loops and conditions -------------------------------------------------


ONE_ARRAY = ", global q16 a[]"


def names_in_the_loop(body: str) -> list[str]:
    """The instructions from the start of the last loop to its end."""
    program = kernel(f"{INDEX} {body}", "global u32 out[]" + ONE_ARRAY).program()
    end = max(n for n, i in enumerate(program.instrs) if i.name == "BRA")
    return [i.name for i in program.instrs[end + 1 + program.instrs[end].imm : end + 1]]


@pytest.mark.parametrize(
    "value",
    [
        "q16(4 * n) + q16(i)",
        "a[i] - q16(n) * 3.0",
        "q16(n * 3 + i)",
        "q16(n << 5) * 2.0",
        "q16.bits(n * 5 + i) * -3.0",
        "q16.bits(n * 3) * -1.0 + q16(i)",
    ],
)
def test_a_value_that_follows_the_counter_is_one_addition(value):
    data = (np.arange(THREADS) * 99_999 - 5_000).astype(np.int32)
    body = f"q16 s = 0.0; for (n in 0..<20) {{ q16 y = {value}; s ^= y; }}"
    body = body.replace("s ^= y", "s = max(s * 0.5, y)") + " out[i] = u32.bits(s);"
    output(body, data, parameters=ONE_ARRAY)
    names = names_in_the_loop(body)
    assert not {"ITOF", "MUL", "SHL"} & set(names)
    assert names.count("ADD") == 2 and names.count("FMA") == 1  # this value, the counter; `s * 0.5`


def test_arrays_with_the_same_index_share_a_pointer():
    body = """shared u32 b[1024]; shared u32 c[1024];
        for (n in 0..<16) { b[i + 64 * n] = u32(i); c[i + 64 * n] = u32(n); }
        out[i] = b[i] + c[i + 64 * 15];"""
    output(body)
    assert names_in_the_loop(body).count("ADD") <= 3  # the pointer, `n` and its count


@pytest.mark.parametrize("op", ["&&", "||"])
def test_a_chain_of_conditions_needs_one_instruction_for_each(op):
    data = np.random.default_rng(6).integers(-3 << 16, 3 << 16, THREADS).astype(np.int32)
    limits = (
        ["> 1.0", "< 1.5", "> -1.0", "<= -2.0"]
        if op == "||"
        else ["> -1.0", "< 2.0", "> -2.0", "<= 2.5"]
    )
    loads = " ".join(f"q16 b{n} = a[i ^ {n}];" for n in range(4))  # a load in it needs a branch
    condition = f" {op} ".join(f"b{n} {limit}" for n, limit in enumerate(limits))
    body = f"{loads} out[i] = if ({condition}) 5 else 7;"
    found = output(body, data, parameters=ONE_ARRAY)
    assert {5, 7} == set(found)
    program = kernel(f"{INDEX} {body}", "global u32 out[]" + ONE_ARRAY).program()
    names = [i.name for i in program.instrs]
    assert names.count("CMP") == 4 and "PLOG" not in names


# Random kernels ----------------------------------------------------------------------------------


class RandomKernel(RandomVectors):
    """Adds loads, stores and atomics to random control flow. Each thread has its own 4 words."""

    known = "g"  # an f16 that is there from the start
    shaped = False  # whether the arrays have rows
    sized = False  # whether the kernel says the size of its workgroups
    launching = False  # whether it launches others

    def __init__(self, seed: int):
        super().__init__(seed)
        self.names |= {"f16": ["h", "g"], "u32": ["p"], "q16": ["s"]}
        self.groups = [["h", "g"], ["g", "h"]]
        self.counters: list[str] = []  # from 0 to 20, of the loops around the current place

    def place(self) -> str:
        """An element that this thread may write, in the forms that the address pass looks for."""
        a = self.rng.choice(self.names["u32"])
        n = self.rng.randrange(4)
        if self.shaped:
            if self.counters and self.rng.random() < 0.5:
                return f"wide[{self.rng.choice(self.counters)}, i]"
            return self.rng.choice([f"mine[i, {n}]", f"mine[i + 1 - 1, {n}]", f"mine[i, {a} & 3]"])
        if self.counters and self.rng.random() < 0.5:
            return f"wide[{self.rng.choice(self.counters)} * 64 + i]"
        return self.rng.choice([f"mine[i * 4 + {n}]", f"mine[(i + 1) * 4 - {4 - n}]"] * 2 + [
            f"mine[i * 4 + i32({a} & 3)]", f"mine[i32({a} & 3) + (i << 2)]"
        ])  # fmt: skip

    def with_counter(self) -> str:
        """An element whose address moves with one or two loops."""
        rng, k, other = self.rng, *(self.rng.choice(self.counters) for _ in range(2))
        by = rng.choice(["1", "3", "16", "workgroup_width", "(workgroup_x + 2)"])
        n = rng.randrange(40)
        if self.shaped and rng.random() < 0.3:
            row = rng.choice([k, "i", f"({k} + i)", f"({k} * 2 + {n & 7})", "3"])
            edge = rng.choice([f"({other} & 3)", "(i & 3)", "1", "3"])
            field = rng.choice([f"edges[{edge}].a", f"edges[{edge}].b[{k} & 1]", "color", "kind"])
            return f"shapes[{row}].{field}"
        if self.shaped and rng.random() < 0.3:
            x = rng.choice([k, "thread_x", f"({k} - 1 + 1)", "2"])
            y = rng.choice([other, f"({other} + 1)", "thread_y", f"({n} >> 1)"])
            by = rng.choice(["ivec2(1, 0)", f"ivec2({n & 7}, {k})", "thread_pixel", "ivec2(0, 2)"])
            return rng.choice([f"picture[ivec2({x}, {y})]", f"picture[ivec2({x}, {y}) + {by}]"])
        if self.shaped and rng.random() < 0.7:
            row = rng.choice(
                [k, f"({k} + {n & 7})", f"(thread_y + {n & 7})", f"({n + 20} - {k})", "2"]
            )
            place = rng.choice([other, "thread_x", f"({other} + 1)", "3"])
            return rng.choice(["grid", "table"]) + f"[{row}, {place}]"
        return rng.choice(
            [
                f"data[{k} * {by} + {n}]",
                f"data[{by} * {k} + {other} * 5 + {n}]",
                f"data[({k} + i) * {by} + {n}]",
                f"data[{n + 20} - {k}]",
                f"data[i * 4 + {other} - {k} + 20]",
            ]
        )

    def moving(self, type_: str) -> str:
        """A value that changes by the same amount in each round, or almost does."""
        rng, k = self.rng, self.rng.choice(self.counters)
        a = rng.choice(self.names[type_])
        n = rng.choice([-7, 1, 2, 4, 100, 1 << 20])
        whole = rng.choice([f"{k} * {n}", f"({k} + i) * {n}", f"({k} << 3) - {k}", f"{n} - {k}"])
        if type_ == "i32":
            other = rng.choice(self.counters)
            return rng.choice([f"({whole})", f"({a} + {whole})", f"({whole} - {other} * 5)"])
        by = rng.choice(["4.0", "-3.0", "0.5", "1.75"])
        forms = [f"{type_}({whole})", f"({a} + {type_}({whole}))", f"({a} - {type_}({k}) * {by})"]
        forms.append(f"({type_}.bits({whole}) * {by} + {a})")
        if type_ == "q24":
            forms.append(f"({a} + q24(q16({whole})))")
        return rng.choice(forms)

    def loop(self, depth: int, loops: int) -> str:
        """Often a loop with too many rounds to write them out, so that its addresses move."""
        rng, k = self.rng, self.new()
        if rng.random() < 0.4:
            return super().loop(depth, loops)
        limits = ["12", "20", "workgroup_x * 12", "(workgroup_y + 9)", "(thread & 15)"]
        limit = rng.choice([*limits, "(workgroup_x * 9 - 1)"])
        self.counters.append(k)
        body = self.block(depth - 1, loops + 1, inner=False)
        self.counters.pop()
        start = rng.randrange(3)
        if rng.random() < 0.5:
            if self.shaped and rng.random() < 0.3:
                return f"for ({k}, own{k} in mine[i]) {{ p ^= own{k}; {body} }}"
            step = rng.choice(["", "", f" step {rng.randrange(2, 5)}"])
            if self.sized and rng.random() < 0.6:
                part = rng.choice(["share", "share_x", "share_y"])
                return f"for ({k} in {part}({start}..<{limit}{step})) {body}"
            return f"for ({rng.choice(['', 'i32 '])}{k} in {start}..<{limit}{step}) {body}"
        if rng.random() < 0.5:  # the step comes first, or `continue` would leave it out
            step = rng.randrange(1, 4)
            return f"i32 {k} = {start}; while ({k} < {limit}) {{ {k} += {step}; {body} }}"
        return f"i32 {k} = {limit}; while ({k} > 0) {{ {k}--; {body} }}"

    def value(self, type_: str, depth: int) -> str:
        if type_ == "u32" and self.counters and self.rng.random() < 0.5:
            return self.with_counter()
        if type_ in ("i32", "q16", "q24") and self.counters and self.rng.random() < 0.5:
            return self.moving(type_)
        if type_ == "u32" and self.rng.random() < 0.3:
            a = self.rng.choice(self.names["u32"])
            forms = [f"data[{a} & 63]", f"data[({a} & 15) * 3 + {self.rng.randrange(16)}]"]
            return self.rng.choice([*forms, self.place(), "data[row * 8 + column]"])
        return super().value(type_, depth)

    def statement(self, depth: int, loops: int) -> str:
        if self.launching and self.rng.random() < 0.25:
            self.count += 1  # so that each has its own grid
            side = self.rng.choice(["1", "workgroup_x", "workgroup_y + 1", "workgroup_x * 7 + 2"])
            place = self.rng.choice(["3", "workgroup_x", f"workgroup_y + {self.count & 3}"])
            return f"launch leaf[{self.count}, {side}](passes[{place}]);"
        kind = self.rng.random()
        if kind < 0.15:
            op = self.rng.choice(["=", "+=", "^="])
            return f"{self.place()} {op} {self.value('u32', 1)};"
        if kind < 0.22:
            a = self.rng.choice(self.names["u32"])
            return f"atomic_add(bins[{a} & 7], {self.value('u32', 0)});"
        if kind < 0.36:  # two f16 next to each other in memory
            at, group = self.rng.randrange(3), (self.rng.choice(self.groups[-4:]) * 2)[:2]
            if self.rng.random() < 0.5 or not all((n, "f16") in self.free for n in group):
                values = [self.rng.choice([name, f"{name} * 0.5 + 1.0"]) for name in group]
                return " ".join(f"small[i * 4 + {at + n}] = {v};" for n, v in enumerate(values))
            return " ".join(f"{v} = small[i * 4 + {at + n}];" for n, v in enumerate(group))
        if kind < 0.6:
            return super().statement(depth, loops)
        return RandomFlow.statement(self, depth, loops)

    def exit(self, loops: int) -> str:
        return super().exit(loops) if loops and self.rng.random() < 0.8 else " return;"

    def body(self) -> str:
        start = "f16 h = f16(i) * 0.25 - 3.0; f16 g = f16(thread) * -0.5;"
        start += " q24 q = -1.625; q16 s = 2.5; u32 p = 0x12345678;"
        start += " for (n in 0..<4) mine[i * 4 + n] = u32(n);"
        if self.shaped:
            start = start.replace("mine[i * 4 + n]", "mine[i, n]")
        first = " ".join(self.statement(0, 0) for _ in range(3))
        text = f"{start} {first} {self.block(3, 0, False)} out[i] = {self.everything()};"
        return text.replace("return " + "u32", "out[i] = u32")


@pytest.mark.parametrize("seed", range(100))
def test_random_kernels(seed):
    check_random(seed)


@pytest.mark.parametrize("seed", range(100, 120))
def test_random_kernels_with_few_registers(seed, monkeypatch):
    monkeypatch.setitem(registers.LIMITS, "s", 30)
    monkeypatch.setitem(registers.LIMITS, "p", 3)
    monkeypatch.setattr(machine, "SHORT", 1000)
    check_random(seed)


@pytest.mark.parametrize("seed", range(200, 240))
def test_random_kernels_that_launch(seed, monkeypatch):
    """Once for each warp of which a thread gets there, in all of this control flow."""
    if seed % 4 == 3:
        monkeypatch.setattr(machine, "SHORT", 1000)
    check_random(seed, launching=True)


def check_random(seed: int, launching: bool = False) -> None:
    data = np.random.default_rng(seed).integers(0, 1 << 32, 2048, np.uint32)
    mine, bins = np.zeros(4 * THREADS, np.uint32), np.zeros(8, np.uint32)
    wide = np.arange(21 * THREADS, dtype=np.uint32)
    small = (np.arange(4 * THREADS) / 8 - 9).astype(np.float16).view(np.uint16)
    parameters = ", global u32 data[], global u32 mine[], global u32 bins[], global u32 wide[]"
    parameters += ", global f16 small[]"
    random, arrays = RandomKernel(seed), [data, mine, bins, wide, small]
    random.sized = seed % 4 < 2
    if seed % 2:
        random.shaped = True
        parameters = parameters.replace("mine[]", "mine[64, 4]").replace("wide[]", "wide[_, 64]")
        parameters += ", global u32 grid[_, workgroup_width + 1], global u32 table[64, 5]"
        parameters += ", global Shape shapes[], global u32 picture[ivec2(workgroup_width + 5, _)]"
        arrays += [data[::-1].copy(), data ^ 99, data + 1, data * 3]
    before = """
        struct Edge { u32 a; u16 b[2]; };
        struct Shape { u8 kind; Edge edges[4]; u32 color; };"""
    if launching:
        random.launching = True
        before += " struct Pass { u32 a[2]; }; kernel void leaf(global u32 a[], u32 n) {}"
        parameters += ", global Pass passes[]"
        arrays.append(np.zeros(16, np.uint32))
    size = "(8, 2)" if random.sized else ""
    body = f"out[i] = 0; {random.body()}"
    output(body, *arrays, parameters=parameters, before=before, size=size)
