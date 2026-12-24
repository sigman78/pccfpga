"""Install the hardware tools into `.tools/`, and find them there.

Usage: python -m tools.toolchain [--archive FILE]

OSS CAD Suite has Verilator, Icarus Verilog, Yosys and nextpnr-ecp5 in one archive. The version is
fixed, so that everyone gets the same results.
"""

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

ROOT = Path(__file__).resolve().parent.parent
VERSION = "2026-12-23"
STAMP = VERSION.replace("-", "")
URL = "https://github.com/YosysHQ/oss-cad-suite-build/releases/download"
# SHA-256 of the archive for each system, as published with the release.
ARCHIVES = {
    ("Windows", "AMD64"): (
        "windows-x64",
        "e9d9c744ffb9948672d383481159f2b16558187f4d0931f2f66c969244b4f6fe",
    ),
    ("Linux", "x86_64"): (
        "linux-x64",
        "61ba759820e44f4d9abe73251e4625e977bcba0f0541a8f0b4e77c05ee4ab4db",
    ),
    ("Linux", "aarch64"): (
        "linux-arm64",
        "6edb727b91c4912fa398eb7acec66c9f0b8c7d8cb80f0644652d6f251aa54dac",
    ),
}
SUITE = ROOT / ".tools" / f"oss-cad-suite-{STAMP}"
TOOLS = {"verilator": "verilator_bin", "iverilog": "iverilog", "vvp": "vvp", "yosys": "yosys"}
TOOLS |= {"nextpnr-ecp5": "nextpnr-ecp5", "ecppack": "ecppack"}
TOOLS |= {"openFPGALoader": "openFPGALoader"}


class ToolError(RuntimeError):
    """A hardware tool is missing or cannot be installed."""


def installed() -> bool:
    return SUITE.is_dir()


def environment() -> dict[str, str]:
    """The environment that the tools of the suite need. Nothing outside the process changes."""
    path = os.pathsep.join([str(SUITE / "bin"), str(SUITE / "lib"), os.environ.get("PATH", "")])
    root = SUITE / "share" / "verilator"
    return os.environ | {"PATH": path, "VERILATOR_ROOT": root.as_posix()}


def run(tool: str, *args: str | Path, **options) -> subprocess.CompletedProcess:
    """Run a tool of the suite and capture its output as text."""
    if not installed():
        raise ToolError("the hardware tools are missing; run `just toolchain`")
    env = environment()
    program = shutil.which(TOOLS[tool], path=env["PATH"])
    if program is None or not Path(program).is_relative_to(SUITE):
        raise ToolError(f"{tool} is not in {SUITE}")
    options = {"capture_output": True, "text": True, "encoding": "utf-8", "env": env} | options
    return subprocess.run([program, *map(str, args)], **options)


@contextmanager
def building(folder: Path) -> Iterator[None]:
    """Make the folder, and wait until no other process builds in it.

    Two builds at once overwrite the precompiled headers of each other. The compiler then fails, or
    takes all memory. The system ends the lock with the process, so none stays behind.
    """
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "build.lock").open("wb") as file:
        if sys.platform == "win32":
            while True:
                try:
                    msvcrt.locking(file.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:  # after 10 s
                    continue
        else:
            fcntl.flock(file, fcntl.LOCK_EX)
        yield


def download(path: Path) -> None:
    system = platform.system(), platform.machine()
    if system not in ARCHIVES:
        raise ToolError(f"no archive is listed for {' '.join(system)}; add it to {__file__}")
    url = f"{URL}/{VERSION}/oss-cad-suite-{ARCHIVES[system][0]}-{STAMP}.tgz"
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as source, path.open("wb") as target:
        shutil.copyfileobj(source, target, 1 << 20)


def install(archive: Path) -> None:
    """Check the archive and unpack it. An interrupted run leaves no usable installation."""
    with archive.open("rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found not in {digest for _, digest in ARCHIVES.values()}:
        raise ToolError(f"{archive} has the wrong SHA-256: {found}")
    SUITE.parent.mkdir(exist_ok=True)
    print(f"unpacking about 2 GB into {SUITE}")
    with tempfile.TemporaryDirectory(dir=SUITE.parent) as folder:
        with tarfile.open(archive) as tar:
            tar.extractall(folder, filter="tar")
        (Path(folder) / "oss-cad-suite").rename(SUITE)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools.toolchain", description=__doc__.split("\n")[0])
    parser.add_argument("--archive", type=Path, help="use this file instead of downloading it")
    args = parser.parse_args(argv)
    try:
        if installed():
            print(f"already installed in {SUITE}")
        elif args.archive:
            install(args.archive)
        else:
            with tempfile.TemporaryDirectory() as folder:
                archive = Path(folder) / "suite.tgz"
                download(archive)
                install(archive)
        for tool in TOOLS:
            result = run(tool, "-V" if tool in ("iverilog", "vvp", "yosys") else "--version")
            lines = (result.stdout + result.stderr).strip().splitlines()
            print(f"{tool}: {lines[0] if lines else f'exit code {result.returncode}'}")
    except (ToolError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
