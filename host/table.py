"""The program memory and the table of the command processor, for kernels that are loaded together.

All hosts use this: `Host.work` in the simulator and on the board, `Program` for kernels on the
display, and the shader unit for shaders and scenes.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from lang.kernel import CompiledKernel
from sim.asm import Kernel, Program
from sim.core import KernelDescriptor


@dataclass(frozen=True)
class TableKernel:
    """A kernel in the table, with all that its launches have in common.

    A compiled kernel knows the rest itself. Only one that does not say the size of its workgroups
    needs `block`. It may get more memory than it needs, but not less.
    """

    kernel: Kernel | CompiledKernel | Program
    block: tuple[int, int] | None = None
    args: int | None = None  # words of CONST
    lds: int | None = None  # bytes

    def descriptor(self, program: Program, entry_pc: int = 0) -> KernelDescriptor:
        """`program` is that of the kernel. The grid and `const_base` are up to each launch."""
        block, args, lds = self.block, self.args or 0, self.lds or 0
        if isinstance(self.kernel, CompiledKernel):
            kernel = self.kernel
            block = block or kernel.size
            args = len(kernel.arguments) if self.args is None else args
            lds = kernel.lds_bytes if self.lds is None else lds
            if block is None:
                raise ValueError(f"`{kernel.name}` needs a size of its workgroups")
            kernel.check_size(block)
            if args < len(kernel.arguments):
                names = ", ".join(kernel.arguments)
                wanted = f"{len(kernel.arguments)} words, not {args}"
                raise ValueError(f"`{kernel.name}` needs {wanted}: {names}")
            if lds < kernel.lds_bytes:
                wanted = f"{kernel.lds_bytes} bytes of LDS, not {lds}"
                raise ValueError(f"`{kernel.name}` needs {wanted}")
        elif block is None:
            raise ValueError("a kernel by hand needs a size of its workgroups")
        return KernelDescriptor(
            block_dim=block,
            vgpr_count=program.vgpr_count,
            entry_pc=entry_pc,
            lds_bytes=lds,
            const_size=4 * args,
        )


def build(table: Sequence[TableKernel]) -> tuple[list[int], list[KernelDescriptor]]:
    """All programs behind each other, and what the command processor has to know of each kernel.

    `LAUNCH` names a kernel by its place in `table`, so that must be as the compiler took it.
    """
    words: list[int] = []
    descriptors = []
    for row in table:
        kernel = row.kernel
        if isinstance(kernel, CompiledKernel):
            kernel.check_table([other.kernel for other in table])
        program = kernel if isinstance(kernel, Program) else kernel.program()
        if isinstance(kernel, Kernel):
            program.check()
        descriptors.append(row.descriptor(program, len(words)))
        words += program.words()
    return words, descriptors
