"""A whole scene in one or more kernels, which draw blocks of pixels. Used like a `Shader`.

A pixel shader computes every pixel alone. A scene is a kernel of the kernel language with the
parameters `(global u32 image[], u32 frame, q16 time, u32 buttons)`. The unit writes these words for
every image, so a scene runs without the host, too. One thread draws BLOCK_X * BLOCK_Y pixels and
can share work between them. A workgroup is one warp, which draws 8 blocks next to each other.

A scene may have a fifth parameter `global T memory[...]` and the constant MEMORY, its size in
bytes. This memory is its own and keeps what one image writes for the next ones. It holds anything
at the start, so the image with the number 0 must not read it.

If the file has several kernels, the unit starts only the first one, and with a single workgroup.
It has the parameters above and must launch the others (ISA-077), which say the size of their
workgroups. The image is done when all of them are. BLOCK_X and BLOCK_Y are not needed then.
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
MEMORY = "memory"  # may follow them
SIZES = ("WIDTH", "HEIGHT", "BLOCK_X", "BLOCK_Y")  # constants that the file must have


@dataclass(frozen=True)
class Scene:
    kernel: CompiledKernel  # that the unit starts
    parameters: tuple[int, ...] = ()
    others: tuple[CompiledKernel, ...] = ()  # that it launches, behind it in the table

    @classmethod
    def load(cls, path: Path) -> "Scene":
        first, *others = CompiledKernel.load_all(path)
        scene = cls(first, others=tuple(others))
        at = scene.kernel.entry.at
        if scene.kernel.arguments not in (ARGUMENTS, (*ARGUMENTS, MEMORY)):
            raise CompileError(f"a scene needs the parameters {', '.join(ARGUMENTS)}", at)
        if (MEMORY in scene.kernel.arguments) != (scene.memory_bytes > 0):
            raise CompileError("the parameter memory and the constant MEMORY need each other", at)
        for kernel in (first, *others) if others else ():
            if not kernel.size:
                message = f"`{kernel.name}` needs a size, such as kernel(8, 1)"
                raise CompileError(message, kernel.entry.at)
        if others:
            return scene
        width, height, block_x, block_y = scene.sizes
        if width % (WARP * block_x) or height % block_y:
            raise CompileError("the blocks do not fill the image", at)
        return scene

    def _constants(self, names: tuple[str, ...]) -> tuple[int, ...]:
        constants = self.kernel.module.constants
        checker = Checker(Module((), (), (), constants, self.kernel.module.structs), Graph(), {})
        found = {c.name: checker.expression(c.value) for c in constants if c.name in names}
        values = [found.get(name) for name in names]
        if not all(isinstance(v, Fraction) and v.denominator == 1 and v > 0 for v in values):
            message = f"a scene needs the constants {', '.join(names)}, which are whole numbers"
            raise CompileError(message, self.kernel.entry.at)
        return tuple(int(v) for v in values if isinstance(v, Fraction))

    @cached_property
    def sizes(self) -> tuple[int, ...]:
        """The values of SIZES. Only width and height if there are several kernels."""
        return self._constants(SIZES[:2] if self.others else SIZES)

    @cached_property
    def memory_bytes(self) -> int:
        """The size of its own memory, or 0."""
        has = any(c.name == "MEMORY" for c in self.kernel.module.constants)
        return self._constants(("MEMORY",))[0] if has else 0

    @property
    def about(self) -> str:
        """The comment at the start of the file."""
        first = self.kernel.source.text.lstrip().split("\n")[0]
        return first.removeprefix("//").strip() if first.startswith("//") else ""

    @property
    def block(self) -> tuple[int, int]:
        """Threads of a workgroup."""
        return (self.kernel.size if self.others else None) or (WARP, 1)

    @property
    def grid(self) -> tuple[int, int]:
        if self.others:
            return 1, 1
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
