"""Every program has one name (programs/catalogue.py)."""

import re
from pathlib import Path

import pytest

from lang.shader import CompiledShader
from programs import catalogue, kernels
from programs.catalogue import NAMES, PROGRAMS, ROOT, file_of, load_shader, resolve
from programs.shaders.gallery import SHADERS


def test_the_table_lists_all_programs():
    text = (ROOT / "programs" / "README.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `(\w+)` \| (\w+) \| (yes)? ?\| (yes)? ?\|", text, re.M)
    wanted = [
        (
            name,
            "Study" if name in kernels.STUDY else entry.kind.capitalize(),
            "yes" if entry.by_hand else "",
            "yes" if entry.file else "",
        )
        for name, entry in PROGRAMS.items()
    ]
    assert rows == wanted


def test_every_file_is_in_the_catalogue():
    files = {path for path in (ROOT / "programs").rglob("*.pcc") if path.parent.name != "parts"}
    assert files == {entry.file for entry in PROGRAMS.values() if entry.file}
    assert all(entry.file or entry.by_hand for entry in PROGRAMS.values())


@pytest.mark.parametrize(
    "text, name",
    [
        ("sobel", "sobel"),
        ("sobel.pcc", "sobel.pcc"),
        ("programs/kernels/sobel.pcc", "sobel.pcc"),
        ("./programs/shaders/storm.pcc", "storm"),
        ("programs/kernels/particles.pcc", "particles"),
        ("cistern", "cistern"),
        ("bfs.pcc", None),
        ("programs/kernels/sobel.py", None),
        ("elsewhere/sobel.pcc", None),
    ],
)
def test_names_and_files(text, name, monkeypatch):
    monkeypatch.chdir(ROOT)
    assert resolve(text) == name


def test_versions():
    assert file_of("ball") is None and file_of("ball.pcc") == PROGRAMS["ball"].file
    assert load_shader("ball") is SHADERS["ball"]
    assert isinstance(load_shader("ball.pcc"), CompiledShader)
    assert file_of("storm") == catalogue.FOLDER / "shaders" / "storm.pcc"
    assert {Path(name).stem for name in NAMES} == set(PROGRAMS)
