"""Installing and finding the hardware tools (DEC-072), without the real archive."""

import hashlib
import io
import subprocess
import sys
import tarfile

import pytest

from tools import toolchain


@pytest.fixture
def suite(tmp_path, monkeypatch):
    """A tiny archive that is listed as the right one, and an empty place to install it."""
    archive = tmp_path / "suite.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        entry = tarfile.TarInfo("oss-cad-suite/bin/readme")
        entry.size = 2
        tar.addfile(entry, io.BytesIO(b"hi"))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(toolchain, "ARCHIVES", {("Any", "system"): ("any", digest)})
    monkeypatch.setattr(toolchain, "SUITE", tmp_path / "tools" / "suite")
    return archive


def test_install(suite):
    assert not toolchain.installed()
    toolchain.install(suite)
    assert toolchain.installed()
    assert (toolchain.SUITE / "bin" / "readme").read_text() == "hi"
    assert [p.name for p in toolchain.SUITE.parent.iterdir()] == ["suite"]


def test_a_changed_archive_is_refused(suite, capsys):
    suite.write_bytes(suite.read_bytes() + b"x")
    assert toolchain.main(["--archive", str(suite)]) == 1
    assert "wrong SHA-256" in capsys.readouterr().err
    assert not toolchain.installed() and not toolchain.SUITE.parent.exists()


def test_missing_tools_are_explained(suite, monkeypatch):
    with pytest.raises(toolchain.ToolError, match="just toolchain"):
        toolchain.run("yosys")
    toolchain.install(suite)
    # A tool elsewhere on the PATH may have another version, so it does not count.
    monkeypatch.setitem(toolchain.TOOLS, "yosys", "git")
    with pytest.raises(toolchain.ToolError, match="yosys is not in"):
        toolchain.run("yosys")


def test_download(suite, monkeypatch, tmp_path):
    """The address and the archive for this system, with a local folder in place of the server."""
    system = toolchain.platform.system(), toolchain.platform.machine()
    monkeypatch.setattr(toolchain, "ARCHIVES", {system: ("any", "")})
    folder = tmp_path / toolchain.VERSION
    folder.mkdir()
    suite.rename(folder / f"oss-cad-suite-any-{toolchain.STAMP}.tgz")
    monkeypatch.setattr(toolchain, "URL", tmp_path.as_uri())
    toolchain.download(tmp_path / "copy.tgz")
    assert tarfile.is_tarfile(tmp_path / "copy.tgz")


def test_unknown_system(suite, capsys):
    assert toolchain.main([]) == 1
    assert "no archive is listed for" in capsys.readouterr().err


def test_one_process_at_a_time_builds_in_a_folder(tmp_path):
    code = """
import sys, time
from pathlib import Path
from tools.toolchain import building
folder = Path(sys.argv[1])
with building(folder):
    (folder / "busy").mkdir()  # fails if it exists
    time.sleep(0.1)
    (folder / "busy").rmdir()
"""
    command = [sys.executable, "-c", code, tmp_path / "new"]
    processes = [subprocess.Popen(command, cwd=toolchain.ROOT) for _ in range(4)]
    assert [process.wait() for process in processes] == [0] * 4
