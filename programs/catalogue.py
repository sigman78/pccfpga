"""Every program for the core under one name, however it is written and launched.

`sobel` is a program written by hand, in Python. If it also exists in the kernel language, that
version is `sobel.pcc`. A program that exists only in the kernel language has the plain name.
"""

from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from lang.shader import CompiledShader
from programs import kernels
from programs.shaders.gallery import SHADERS
from shader.toy import Shader

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "programs"


@dataclass(frozen=True)
class Entry:
    name: str
    kind: str  # kernel, image, shader or scene
    by_hand: bool
    file: Path | None = None  # in the kernel language
    module: ModuleType | None = None  # with the data and the reference of a kernel or image

    @property
    def names(self) -> tuple[str, ...]:
        """Those of its versions."""
        return (self.name, f"{self.name}.pcc") if self.by_hand and self.file else (self.name,)


def _entries() -> list[Entry]:
    def file(folder: str, name: str) -> Path | None:
        path = FOLDER / folder / f"{name}.pcc"
        return path if path.exists() else None

    def files(folder: str) -> list[str]:
        return sorted(path.stem for path in (FOLDER / folder).glob("*.pcc"))

    compiled = {*kernels.COMPILED_ONLY, *kernels.STUDY}
    found = [
        Entry(name, kind, name not in compiled, file("kernels", name), module)
        for kind, modules in (
            ("kernel", kernels.KERNELS),
            ("image", kernels.IMAGES),
            ("kernel", kernels.STUDY),
        )
        for name, module in modules.items()
    ]
    for name in dict.fromkeys([*SHADERS, *files("shaders")]):
        found.append(Entry(name, "shader", name in SHADERS, file("shaders", name)))
    found += [Entry(name, "scene", False, file("scenes", name)) for name in files("scenes")]
    return found


ENTRIES = _entries()
PROGRAMS = {entry.name: entry for entry in ENTRIES}
if len(PROGRAMS) != len(ENTRIES):
    raise ValueError("two programs have the same name")
NAMES = {name: entry for entry in ENTRIES for name in entry.names}


def resolve(text: str) -> str | None:
    """One of NAMES, for a name or for the file of a program. None if it is neither."""
    if text in NAMES:
        return text
    path = Path(text).resolve()
    return next((entry.names[-1] for entry in ENTRIES if entry.file == path), None)


def file_of(name: str) -> Path | None:
    """The source of one of NAMES. None if it is written by hand."""
    entry = NAMES[name]
    return None if entry.by_hand and name == entry.name else entry.file


def load_shader(name: str) -> Shader | CompiledShader:
    file = file_of(name)
    return CompiledShader.load(file) if file else SHADERS[name]
