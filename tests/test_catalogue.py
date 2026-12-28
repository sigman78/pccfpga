"""Every program has one name (programs/catalogue.py)."""

import hashlib
import re
import struct
from functools import cache

import pytest

from lang.kernel import CompiledKernel
from lang.shader import CompiledShader
from programs import catalogue, kernels
from programs.catalogue import NAMES, PROGRAMS, ROOT, file_of, find_shader, resolve
from programs.launch import differences, launch, reference
from programs.shaders.gallery import SHADERS
from shader.scene import Scene
from sim import core
from tools import measure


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
    # It needs a scene that is not in the repository, so it has a command of its own
    files.remove(ROOT / "programs" / "render" / "path.pcc")
    assert files == {entry.file for entry in PROGRAMS.values() if entry.file}
    assert all(entry.file or entry.by_hand for entry in PROGRAMS.values())


@pytest.mark.parametrize(
    "text, name",
    [
        ("sobel", "sobel"),
        ("sobel.hand", "sobel.hand"),
        ("sobel.pcc", "sobel"),
        ("programs/kernels/sobel.pcc", "sobel"),
        ("./programs/shaders/storm.pcc", "storm"),
        ("programs/kernels/particles.pcc", "particles"),
        ("cistern", "cistern"),
        ("bfs", "bfs"),
        ("bfs.pcc", None),
        ("bfs.hand", None),
        ("storm.hand", None),
        ("programs/kernels/sobel.py", None),
        ("elsewhere/sobel.pcc", None),
    ],
)
def test_names_and_files(text, name, monkeypatch):
    monkeypatch.chdir(ROOT)
    assert resolve(text) == name


def test_versions():
    assert file_of("ball") == PROGRAMS["ball"].file and file_of("ball.hand") is None
    assert find_shader("ball.hand") is SHADERS["ball"]
    assert isinstance(find_shader("ball"), CompiledShader)
    assert isinstance(find_shader("cistern"), Scene)
    assert file_of("storm") == catalogue.FOLDER / "shaders" / "storm.pcc" and not file_of("bfs")
    assert {name.removesuffix(catalogue.HAND) for name in NAMES} == set(PROGRAMS)
    assert all(entry.about for entry in PROGRAMS.values())


def test_a_name_means_one_version():
    """The version in the kernel language, and with `.hand` the other. Both are right."""
    words = {}
    for name in ("sobel", "sobel.hand"):
        host, found = launch(name)
        assert differences(found, reference(name)) == []
        words[name] = [launched.words for launched in host.launches]
    compiled = CompiledKernel.load_all(ROOT / "programs/kernels/sobel.pcc")
    assert words["sobel"] == [len(kernel.program().words()) for kernel in compiled]
    assert words["sobel"] != words["sobel.hand"]


def test_the_baseline_has_the_programs_that_its_names_mean():
    """Two versions take nearly the same time, so only their words tell that none is mixed up."""
    for cores in (1, 2):
        for kind in ("board", "unit"):
            saved = measure.load(measure.BASELINE / f"{kind}-{cores}.json")
            assert list(saved) == [*measure.ALL, *measure.BY_HAND.values()]
            for name in ("sobel", "sobel.hand", "plasma", "plasma.hand", "gradient_blocks"):
                assert saved[name].programs == words_of(name), name


@cache
def words_of(name: str) -> str:
    """A hash as in the baseline."""
    found = hashlib.sha256()

    def run(words, kernel, memory, **options):
        found.update(struct.pack(f"<{len(words)}Q", *words))
        return core.run(words, kernel, memory, **options)

    measure.launch_all(name, run)
    return found.hexdigest()[:16]
