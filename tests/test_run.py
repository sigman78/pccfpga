"""`just run` and `just stress`: every kind of program, and what they say if something is wrong."""

import numpy as np
import pytest
from test_examples import read_png

from programs import display, run_kernels, run_shaders
from programs.__main__ import GROUPS, main, parse
from programs.catalogue import PROGRAMS, names_of
from programs.kernels import gradient_blocks, scan_shuffle
from programs.launch import differences
from programs.stress import main as stress


@pytest.fixture(autouse=True)
def elsewhere(tmp_path, monkeypatch):
    """Everything is saved below the current folder."""
    monkeypatch.chdir(tmp_path)


def test_differences():
    a, b = np.arange(6).reshape(2, 3), np.arange(6).reshape(2, 3)
    assert differences({"x": a}, {"x": b}) == []
    b[1, 2] = 9
    assert differences({"x": a}, {"x": b}) == ["x: 1 of 6 differ, first (1, 2): 5 instead of 9"]
    assert "shape" in differences({"x": a[0]}, {"x": b})[0]
    assert "arrays" in differences({"y": a}, {"x": b})[0]


def test_runner(capsys, monkeypatch, tmp_path, small):
    assert stress(["scan_shuffle", "--mix"]) == 0
    out = capsys.readouterr().out
    assert "ok" in out and "SHFL" in out
    assert stress(["scan_shuffle", "--target", small]) == 0
    assert "ok" in capsys.readouterr().out
    assert stress(["scan_shuffle", "--trace"]) == 0
    assert (tmp_path / "build/trace/scan_shuffle-1.jsonl").exists()
    traced = capsys.readouterr().out.splitlines()[1].split()
    assert traced[:-2] == out.splitlines()[1].split()[:-2]  # the same counters as without a trace
    broken = {"sums": np.zeros((8, 64), np.uint32)}
    monkeypatch.setattr(scan_shuffle, "reference", lambda: broken)
    assert stress(["scan_shuffle"]) == 1
    assert "differs" in capsys.readouterr().out


def test_both_versions(capsys, tmp_path):
    """A plain name is the kernel language, and each version has its own image."""
    assert stress(["sobel", "sobel.hand"]) == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines() if " ok" in line]
    assert [row[0] for row in rows] == ["sobel", "sobel.hand"] and rows[0][1] != rows[1][1]
    images = [read_png(tmp_path / f"build/images/{row[0]}.png") for row in rows]
    assert (images[0] == images[1]).all()


def test_app(tmp_path, capsys, monkeypatch):
    path = tmp_path / "gradient.png"
    command = ["gradient_blocks", "--size", "16", "8", "--scale", "1", "-o", str(path)]
    assert main(command) == 0
    assert " ok" in capsys.readouterr().out
    expected = gradient_blocks.reference(16, 8)
    assert read_png(path).tobytes() == np.array(expected, "<u4").tobytes()

    wrong = [*expected[:19], 0, *expected[20:]]
    monkeypatch.setattr(gradient_blocks, "reference", lambda w, h: wrong)
    assert main(command) == 1
    assert "image: 1 of 128 differ, first (1, 3)" in capsys.readouterr().out


def test_app_and_targets(tmp_path, small):
    assert main(["examples", "--target", small, "--size", "16", "16"]) == 0
    assert sorted(p.stem for p in (tmp_path / "build/images").iterdir()) == [
        "gradient_blocks",
        "mandelbrot",
        "matmul",
        "matmul_tuned",
        "plasma_blocks",
    ]


def test_shaders_and_scenes(tmp_path, capsys):
    assert main(["ball", "ball.hand", "--size", "16", "8", "--scale", "1", "--time", "3"]) == 0
    images = [read_png(tmp_path / f"build/images/{name}.png") for name in ("ball", "ball.hand")]
    assert [image.shape for image in images] == [(8, 16, 4)] * 2
    assert "instructions for 8 pixels" in capsys.readouterr().out
    source = tmp_path / "small.pcc"
    source.write_text(
        "const WIDTH = 16; const HEIGHT = 8; const BLOCK_X = 2; const BLOCK_Y = 1;\n"
        "kernel void stripes(global u32 image[], u32 frame, q16 time, u32 buttons) {\n"
        "    for (i in 0..<BLOCK_X)\n"
        "        image[row * WIDTH + column * BLOCK_X + i] = 0xFF0000FF;\n}\n"
    )
    assert main([str(source), "--scale", "1"]) == 0
    assert (read_png(tmp_path / "build/images/small.png") == [255, 0, 0, 255]).all()


def test_images_of_a_scene_with_memory(tmp_path, capsys):
    source = tmp_path / "sum.pcc"
    source.write_text(
        "const WIDTH = 16; const HEIGHT = 8; const BLOCK_X = 2; const BLOCK_Y = 1;\n"
        "const MEMORY = 256;\n"
        "kernel void sum(global u32 image[], u32 frame, q16 time, u32 buttons,\n"
        "                global u32 memory[]) {\n"
        "    i32 i = row * 8 + column;\n"
        "    u32 all = if (frame == 0) 0 else memory[i];\n"
        "    memory[i] = all + frame;\n"
        "    image[2 * i] = 0xFF000000 + all + frame;\n"
        "    image[2 * i + 1] = 0xFF000000 + all + frame;\n}\n"
    )
    for options, red in ([], 15), (["--images", "3"], 3):
        assert main([str(source), "--scale", "1", *options]) == 0
        assert (read_png(tmp_path / "build/images/sum.png") == [red, 0, 0, 255]).all()
    assert main(["cistern", "--images", "3"]) == 1
    assert "has no memory" in capsys.readouterr().err


def test_a_file_that_is_no_scene(tmp_path, capsys):
    (tmp_path / "k.pcc").write_text("kernel void k(global u32 out[]) { out[0] = 1; }")
    assert main(["k.pcc"]) == 1
    assert "a scene needs" in capsys.readouterr().err


def test_the_list(capsys):
    assert main([]) == main(["--list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    listed = [line.split()[0].rstrip("*") for line in lines if line.startswith("  ")]
    groups = ("stress", "study", "examples", "shaders", "scenes", "motion")
    assert listed == [name for group in groups for name in names_of(group)] * 2
    assert sorted(listed[: len(PROGRAMS)]) == sorted(PROGRAMS)


@pytest.mark.parametrize(
    "arguments, message",
    [
        ("nothing", "unknown program nothing"),
        ("bfs.hand", "unknown program bfs.hand"),
        ("none.pcc", "unknown program none.pcc"),
        ("sobel", "use just stress sobel"),
        ("mandelbrot --time 3", "--time does nothing for mandelbrot, an example"),
        ("ball --trace --seed 1", "--seed, --trace does nothing for ball, a shader"),
        ("cistern --size 8 8", "--size does nothing for cistern, a scene"),
        ("ball --check", "--check does nothing for ball, a shader"),
        ("matmul --board X --trace", "--trace does nothing for matmul, an example on the board"),
        ("ball --images 3", "--images does nothing for ball, a shader"),
        ("mesh --size 8 8", "--size does nothing for mesh"),
        ("matmul ball --png x.png", "--png needs a single program"),
        ("matmul --scale 0", "--scale must be at least 1"),
    ],
)
def test_what_makes_no_sense(arguments, message, capsys):
    with pytest.raises(SystemExit) as stopped:
        main(arguments.split())
    assert stopped.value.code == 2 and message in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments, message",
    [
        ("ball", "ball is no stress kernel; it is for just run"),
        ("mandelbrot", "it is for just run"),
        ("nothing", "nothing is no stress kernel; just run lists all programs"),
        ("sobel --board X --mix", "on the board, --mix does nothing"),
    ],
)
def test_what_is_not_for_stress(arguments, message, capsys):
    with pytest.raises(SystemExit) as stopped:
        stress(arguments.split())
    assert stopped.value.code == 2 and message in capsys.readouterr().err


def test_ways():
    assert list(parse(["shaders", "scenes"])[1]) == [*GROUPS["shaders"], *GROUPS["scenes"]]
    _, ways = parse(["mesh", "ball.hand", "matmul.pcc", "--board", "X"])
    assert ways == {
        "mesh": "motion on the board",
        "ball.hand": "shader on the board",
        "matmul": "image on the board",
    }


def test_who_runs_what(monkeypatch):
    """Without a board. The result of each counts."""
    calls = []
    monkeypatch.setattr(run_kernels, "on_board", lambda *a: calls.append(a) or False)
    monkeypatch.setattr(run_shaders, "on_board", lambda *a: calls.append(a[:4]) or True)
    monkeypatch.setattr(display, "run", lambda *a: calls.append(a) or True)
    assert main(["ball", "matmul", "--board", "X"]) == 1
    assert calls == [(["matmul"], "X"), (["ball"], "X", False, 2)]
    calls.clear()
    assert main(["mesh", "--board", "X", "--check"]) == 0
    assert calls == [(["mesh"], "X", True, 20, 2, run_kernels.PICTURES, None, None, 0)]
    calls.clear()
    assert stress(["study", "sobel", "--board", "X"]) == 1
    assert calls == [([*names_of("study"), "sobel"], "X")]
