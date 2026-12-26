"""A whole scene in one kernel, which draws blocks of pixels. It can be used like a `Shader`.

A pixel shader computes every pixel alone. A scene is a kernel of the kernel language with the
parameters `(global u32 image[], u32 frame, q16 time, u32 buttons)`. The unit writes these words for
every image, so a scene runs without the host, too. One thread draws BLOCK_X * BLOCK_Y pixels and
can share work between them. A workgroup is one warp, which draws 8 blocks next to each other.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from pathlib import Path

from lang.check import Checker
from lang.include import read
from lang.ir import Graph
from lang.kernel import WARP, CompiledKernel, kernel_names
from lang.source import CompileError
from lang.syntax import Module
from sim.asm import Program

ARGUMENTS = ("image", "frame", "time", "buttons")
SIZES = ("WIDTH", "HEIGHT", "BLOCK_X", "BLOCK_Y")  # constants that the file must have


@dataclass(frozen=True)
class Scene:
    kernel: CompiledKernel
    parameters: tuple[int, ...] = ()

    @classmethod
    def load(cls, path: Path) -> "Scene":
        scene = cls(CompiledKernel.load(path))
        at = scene.kernel.entry.at
        if scene.kernel.arguments != ARGUMENTS:
            raise CompileError(f"a scene needs the parameters {', '.join(ARGUMENTS)}", at)
        width, height, block_x, block_y = scene.sizes
        if width % (WARP * block_x) or height % block_y:
            raise CompileError("the blocks do not fill the image", at)
        return scene

    @cached_property
    def sizes(self) -> tuple[int, ...]:
        """The values of SIZES."""
        constants = self.kernel.module.constants
        checker = Checker(Module((), (), (), constants, self.kernel.module.structs), Graph(), {})
        found = {c.name: checker.expression(c.value) for c in constants if c.name in SIZES}
        values = [found.get(name) for name in SIZES]
        if not all(isinstance(v, Fraction) and v.denominator == 1 and v > 0 for v in values):
            message = f"a scene needs the constants {', '.join(SIZES)}, which are whole numbers"
            raise CompileError(message, self.kernel.entry.at)
        return tuple(int(v) for v in values if isinstance(v, Fraction))

    @property
    def about(self) -> str:
        """The comment at the start of the file."""
        first = self.kernel.source.text.lstrip().split("\n")[0]
        return first.removeprefix("//").strip() if first.startswith("//") else ""

    @property
    def block(self) -> tuple[int, int]:
        """Threads of a workgroup."""
        return WARP, 1

    @property
    def grid(self) -> tuple[int, int]:
        width, height, block_x, block_y = self.sizes
        return width // (WARP * block_x), height // block_y

    @property
    def lds_bytes(self) -> int:
        return self.kernel.lds_bytes

    def program(self, width: int, height: int) -> Program:
        if (width, height) != self.sizes[:2]:
            wanted = " x ".join(map(str, self.sizes[:2]))
            message = f"this scene only draws {wanted} pixels"
            raise CompileError(message, self.kernel.entry.at)
        return self.kernel.program()


def is_scene(path: Path) -> bool:
    """Does this file have a kernel, and not a pixel shader?"""
    return bool(kernel_names(read(path)))
