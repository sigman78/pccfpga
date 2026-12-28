"""Every program for the core under one name, however it is written and launched.

A name means the version in the kernel language, if there is one. `sobel` has another version that
is written by hand, in Python, and that is `sobel.hand`. A program that only exists by hand has the
plain name.
"""

from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from lang.shader import CompiledShader
from programs import kernels
from programs.motion import MOTION
from programs.shaders.gallery import SHADERS
from shader.scene import Scene, is_scene
from shader.toy import Shader

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "programs"
GROUPS = ("stress", "study", "examples", "shaders", "scenes", "motion")
HAND = ".hand"  # ends the name of a version by hand, if there is another


@dataclass(frozen=True)
class Entry:
    name: str
    kind: str  # kernel, image, shader, scene or motion: how it is launched
    group: str  # one of GROUPS: what it is for
    by_hand: bool
    file: Path | None = None  # in the kernel language
    module: ModuleType | None = None  # with the data and the reference of a kernel or image

    @property
    def names(self) -> tuple[str, ...]:
        """Those of its versions."""
        return (self.name, self.name + HAND) if self.by_hand and self.file else (self.name,)

    @property
    def about(self) -> str:
        if self.module:
            return self.module.ABOUT
        return SHADERS[self.name].about if self.by_hand else find_shader(self.name).about


def _entries() -> list[Entry]:
    def file(folder: str, name: str) -> Path | None:
        path = FOLDER / folder / f"{name}.pcc"
        return path if path.exists() else None

    def files(folder: str) -> list[str]:
        return sorted(path.stem for path in (FOLDER / folder).glob("*.pcc"))

    compiled = {*kernels.COMPILED_ONLY, *kernels.STUDY}
    found = [
        Entry(name, kind, group, name not in compiled, file("kernels", name), module)
        for kind, group, modules in (
            ("kernel", "stress", kernels.KERNELS),
            ("image", "examples", kernels.IMAGES),
            ("kernel", "study", kernels.STUDY),
        )
        for name, module in modules.items()
    ]
    for name in dict.fromkeys([*SHADERS, *files("shaders")]):
        found.append(Entry(name, "shader", "shaders", name in SHADERS, file("shaders", name)))
    found += [
        Entry(name, "scene", "scenes", False, file("scenes", name)) for name in files("scenes")
    ]
    found += [
        Entry(name, "motion", "motion", False, file("motion", name), module)
        for name, module in MOTION.items()
    ]
    return found


ENTRIES = _entries()
PROGRAMS = {entry.name: entry for entry in ENTRIES}
if len(PROGRAMS) != len(ENTRIES):
    raise ValueError("two programs have the same name")
NAMES = {name: entry for entry in ENTRIES for name in entry.names}


def names_of(group: str) -> list[str]:
    """The plain names of all programs of one of GROUPS."""
    return [entry.name for entry in ENTRIES if entry.group == group]


def resolve(text: str) -> str | None:
    """One of NAMES, for a name or for the file of a program. None if it is neither."""
    if text in NAMES:
        return text
    if (entry := NAMES.get(text.removesuffix(".pcc"))) and entry.file:
        return entry.name
    path = Path(text).resolve()
    return next((entry.name for entry in ENTRIES if entry.file == path), None)


def file_of(name: str) -> Path | None:
    """The source of one of NAMES. None if it is written by hand."""
    return None if name.endswith(HAND) else NAMES[name].file


def find_shader(name: str) -> Shader | CompiledShader | Scene:
    """A shader or scene of NAMES, or any file with one in the kernel language."""
    path = file_of(name) if name in NAMES else Path(name)
    if path is None:
        return SHADERS[name.removesuffix(HAND)]
    return Scene.load(path) if is_scene(path) else CompiledShader.load(path)
