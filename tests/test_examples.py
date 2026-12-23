"""The example kernels: pixels equal to the plain Python references, on every target they fit.

Each reference is also compared with ordinary floating point, to show that it draws the right thing.
"""

import math
import random
import struct
import zlib
from fractions import Fraction

import numpy as np
import pytest

from examples import EXAMPLES, gradient, mandelbrot, matmul, matmul_tuned, plasma
from examples import host as host_module
from examples.__main__ import main
from examples.host import FRAMEBUFFER, Host, write_png
from sim.asm import AsmError
from sim.sanitizers import PoisonError
from sim.target import load_targets
from tools import study_f16 as exact

# Small, but wide enough for several workgroups in both directions.
SIZES = {
    "gradient": (24, 16),
    "matmul": (16, 16),
    "matmul_tuned": (16, 16),
    "mandelbrot": (32, 24),
    "plasma": (24, 16),
}


@pytest.fixture(scope="module")
def references():
    return {name: EXAMPLES[name].reference(*SIZES[name]) for name in EXAMPLES}


@pytest.mark.parametrize("seed", [None, 1])
@pytest.mark.parametrize("target", [*load_targets(), "small"])
@pytest.mark.parametrize("name", EXAMPLES)
def test_matches_the_reference(name, target, seed, references, small):
    """TGT-001 and SIM-004."""
    host = Host(*SIZES[name], target, seed)
    if EXAMPLES[name].STAGE > load_targets()[target].stage_max:
        with pytest.raises(ValueError, match="STAGE_MAX"):
            EXAMPLES[name].draw(host)
        return
    EXAMPLES[name].draw(host)
    assert host.pixels() == references[name]


@pytest.mark.parametrize("name", EXAMPLES)
def test_needs_its_stage(name, monkeypatch):
    """ISA-005: the stated stage is the lowest one that works."""
    example = matmul if name == "matmul_tuned" else EXAMPLES[name]  # it launches for both
    monkeypatch.setattr(example, "STAGE", example.STAGE - 1)
    with pytest.raises(AsmError, match="stage"):
        EXAMPLES[name].draw(Host(*SIZES[name]))


def channels(pixels, width):
    """Pixels as [row, column, RGBA]."""
    return np.array(pixels, "<u4").view(np.uint8).reshape(-1, width, 4).astype(int)


def test_gradient_reaches_both_ends():
    for width, height in [(8, 8), (24, 16), (128, 96), (1024, 8)]:
        image = channels(gradient.reference(width, height), width)
        assert image[0, 0].tolist() == [0, 0, 0, 255]
        assert image[-1, -1].tolist() == [255, 255, 255, 255]
        assert np.abs(image[0, :, 0] - np.linspace(0, 255, width)).max() < 1.1
        assert (image[:, :, 0] == image[:1, :, 0]).all() and (image[0, :, 1] == 0).all()


def test_matrix_product():
    """Compare the raw words too, because 8-bit colors hide small errors."""
    n = 16
    host = Host(n, n)
    result = host.download(matmul.blur(host), n * n)
    assert result == matmul.reference_matrix(n)
    weights = np.array(matmul.blur_weights(n)).reshape(n, n) / 2**24
    picture = np.array(matmul.picture(n)).reshape(n, n) / 2**16
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-6)
    product = np.array(result).reshape(n, n) / 2**16
    np.testing.assert_allclose(product, weights @ picture @ weights.T, atol=2 * n * 2**-16)
    assert np.ptp(product) > 0.3


def test_tuned_matrix_product():
    """The same words from 6 instead of 7 instructions per term, 3 of them vector instead of 5."""
    n, plain, tuned = 16, Host(16, 16), Host(16, 16)
    result = plain.download(matmul.blur(plain), n * n)
    assert tuned.download(matmul.blur(tuned, matmul_tuned.multiply_kernel), n * n) == result
    terms = n * n // 8 * n  # per launch and warp
    for a, b in zip(plain.launches, tuned.launches, strict=True):
        assert a.instructions - b.instructions >= terms
        assert a.vector_instructions - b.vector_instructions >= 2 * terms


def test_matrix_product_needs_a_square_image():
    with pytest.raises(ValueError, match="square"):
        matmul.draw(Host(16, 8))


def test_mandelbrot_zoom(monkeypatch):
    """In this view the last bit of every product matters. In the full view it changes no pixel."""
    monkeypatch.setattr(mandelbrot, "CENTER", (-0.1011, 0.9563))
    monkeypatch.setattr(mandelbrot, "VIEW_WIDTH", 1e-4)
    host = Host(16, 16)
    mandelbrot.draw(host)
    assert host.pixels() == mandelbrot.reference(16, 16)


def test_mandelbrot_range():
    """The tallest view still fits in q8.24, and a taller one is refused."""
    host = Host(8, 16)
    mandelbrot.draw(host)
    assert host.pixels() == mandelbrot.reference(8, 16)
    with pytest.raises(ValueError, match="too tall"):
        mandelbrot.draw(Host(8, 24))


def test_mandelbrot_against_floating_point():
    width, height = 64, 48
    left, top, step = mandelbrot.view(width, height)
    same, counts = 0, set()
    for y in range(height):
        for x in range(width):
            cx, cy = left + x * step, top - y * step
            c, z, expected = complex(cx, cy) / 2**24, 0j, 0
            while expected < mandelbrot.LIMIT and abs(z) <= 2:
                z, expected = z * z + c, expected + 1
            # The kernel tests before each step, so it does not see an escape in the last one.
            count = mandelbrot.iterations(cx, cy)
            same += count == expected
            counts.add(count)
    assert same / (width * height) > 0.99
    assert len(counts) > 15 and mandelbrot.LIMIT in counts


def test_plasma_against_floating_point():
    width, height = 48, 32
    y, x = np.mgrid[:height, :width] / np.array([height, width]).reshape(2, 1, 1)
    turn = 2 * np.pi
    wave = np.sin(turn * plasma.WAVES_X * x) + np.sin(turn * plasma.WAVES_Y * y)
    wave += np.sin(turn * plasma.RINGS * np.hypot(x - 0.5, y - 0.5))
    phases = np.array(plasma.PHASES)
    expected = np.cos(turn * (wave[..., None] * plasma.COLOR_TURNS + phases)) * 127.5 + 127.5
    image = channels(plasma.reference(width, height), width)[..., :3]
    # f16 angles near 2 turns and the 4096 table angles add up to about 1.5 levels, then rounding.
    assert np.abs(image - expected).max() < 3
    assert image.min() < 5 and image.max() > 250


def test_plasma_rounding():
    """ISA-071 and ISA-074: the reference rounds with `struct`, and must do so exactly."""

    def bits(x):
        return int.from_bytes(struct.pack("<e", x), "little")

    rng = random.Random(0)
    values = [2**-14 - 2**-26, 2**-14 - 2**-27, 2**-14 - 2**-25, 2**-14, 2**-15, 1 + 2**-11]
    values += [rng.uniform(1, 2) * 2.0 ** rng.randrange(-16, 12) for _ in range(5000)]
    for x in values:
        assert bits(plasma.f16(x)) == exact.nearest(Fraction(x)), x
        assert bits(plasma.f16(-x)) == exact.nearest(Fraction(-x)) or abs(x) < 2**-14
    for n in exact.NORMALS:
        root = plasma.f16(1 / math.sqrt(exact.value(n)))
        assert bits(root) == exact.reciprocal_root(exact.value(n))
    for i in range(4097):
        sine = exact.sine(Fraction(i % 1024 if i // 1024 % 2 == 0 else 1024 - i % 1024, 4096))
        sign = -1 if i % 4096 >= 2048 else 1
        assert plasma.sin(i / 4096) == sign * exact.value(exact.nearest(Fraction(sine)))
        assert plasma.sin(-i / 4096) == -plasma.sin(i / 4096)
        assert plasma.cos(i / 4096) == plasma.sin(i / 4096 + 0.25)


def test_host_passes_the_target_and_seed(monkeypatch, small):
    seen = []
    run = host_module.run
    monkeypatch.setattr(host_module, "run", lambda *a, **o: seen.append(o) or run(*a, **o))
    gradient.draw(Host(8, 8, small, seed=7))
    assert seen == [{"stage": 1, "target": small, "seed": 7}]


def test_host_checks_the_framebuffer():
    for size in [(12, 8), (8, 0), (-8, 8)]:
        with pytest.raises(ValueError, match="multiples of 8"):
            Host(*size)
    host = Host(8, 8)
    with pytest.raises(PoisonError):  # nothing was drawn
        host.pixels()
    host.memory.write(FRAMEBUFFER, bytes(4 * 64))
    assert host.pixels() == [0] * 64


def read_png(path):
    """Decode what write_png writes: 8-bit RGBA without filters."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, at = {}, 8
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at : at + 8])
        body = data[at + 8 : at + 8 + size]
        assert zlib.crc32(kind + body) == int.from_bytes(data[at + 8 + size : at + 12 + size])
        chunks[kind], at = body, at + 12 + size
    width, height, *rest = struct.unpack(">IIBBBBB", chunks[b"IHDR"])
    assert rest == [8, 6, 0, 0, 0]
    rows = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(height, -1)
    assert (rows[:, 0] == 0).all()
    return rows[:, 1:].reshape(height, width, 4)


def test_png(tmp_path):
    """Red, green / blue, half-transparent white, each enlarged to 3 x 3."""
    path = tmp_path / "new" / "image.png"
    write_png(path, 2, 2, [0xFF0000FF, 0xFF00FF00, 0xFFFF0000, 0x80FFFFFF], scale=3)
    corners = read_png(path)[[0, 2, 3, 5]][:, [0, 2, 3, 5]]
    red, green, blue, white = (
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 255, 128],
    )
    assert corners.tolist() == [[red, red, green, green]] * 2 + [[blue, blue, white, white]] * 2


def test_app(tmp_path, capsys, monkeypatch):
    path = tmp_path / "gradient.png"
    command = ["gradient", "--size", "16", "8", "--scale", "1", "-o", str(path)]
    assert main(command) == 0
    assert "every pixel matches" in capsys.readouterr().out
    expected = gradient.reference(16, 8)
    assert read_png(path).tobytes() == np.array(expected, "<u4").tobytes()

    monkeypatch.setattr(gradient, "reference", lambda w, h: [*expected[:19], 0, *expected[20:]])
    assert main(command) == 1
    assert "1 pixels differ from the reference, first (3, 1)" in capsys.readouterr().out


def test_app_and_targets(tmp_path, capsys, monkeypatch, small):
    monkeypatch.chdir(tmp_path)
    options = ["--target", small, "--size", "16", "16"]
    assert main(["all", *options]) == 0
    assert "plasma: skipped, because small has no Stage 3" in capsys.readouterr().out
    assert sorted(p.stem for p in (tmp_path / "build").iterdir()) == [
        "gradient",
        "mandelbrot",
        "matmul",
        "matmul_tuned",
    ]
    assert main(["plasma", *options]) == 1
    assert "STAGE_MAX = 2" in capsys.readouterr().err
