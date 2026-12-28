"""Run kernels in the simulator: buffers as NumPy arrays, launches, and what they did."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lang.kernel import CompiledKernel
from sim.asm import Kernel
from sim.command import CommandProcessor, Entry
from sim.core import KernelDescriptor, LaunchEntry, read_hex, run, run_traced
from sim.memory import Memory
from sim.sanitizers import Counters
from sim.target import DEFAULT_TARGET, load_target
from tools.trace.profile import Profile
from tools.trace.reader import Program, Trace

Arrays = dict[str, np.ndarray]
FRAMEBUFFER = 0x1000  # of an ImageHost, and also where `python -m sim.core` puts its buffer
BLOCK = 8  # a workgroup of an ImageHost draws 8 x 8 pixels, and each warp one row of them


@dataclass
class Launch:
    """One finished launch."""

    words: int
    vgprs: int
    counters: Counters
    profile: Profile | None  # the same for each instruction, if the host was asked for it


@dataclass(frozen=True)
class TableKernel:
    """A kernel in the table of the command processor, with all that its launches have in common."""

    kernel: Kernel | CompiledKernel
    block: tuple[int, int]
    args: int  # words of CONST
    lds: int = 0


class Host:
    """Owns the memory of one run and launches kernels on it."""

    def __init__(
        self,
        target: str = DEFAULT_TARGET,
        seed: int | None = None,
        trace: Path | None = None,
        about: str = "",
        instead: Sequence[CompiledKernel] = (),
        check_arrays: bool = False,
        profile: bool = False,
    ):
        """`trace` is a path without suffix; launch 1 is traced to `<trace>-1.jsonl`, and so on.

        `about` goes into the traces: what the kernel does, in plain words.
        `instead` are compiled kernels for the launches, in their order, in place of the ones given.
        `check_arrays` stops at an access of a compiled kernel outside of its own array (SIM-017).
        """
        self.about, self.instead, self.check_arrays = about, instead, check_arrays
        self.target, self.seed, self.trace, self.profile = target, seed, trace, profile
        self.memory = Memory()
        self.launches: list[Launch] = []
        self.traces: list[Path] = []

    def alloc(self, count: int, dtype: type = np.uint32) -> int:
        """Address of a new buffer. Reading an element that no kernel wrote faults (SIM-002)."""
        return self.memory.alloc(count * np.dtype(dtype).itemsize)

    def upload(self, data: np.ndarray | Sequence[int]) -> int:
        """Address of a new buffer with an array, or with signed or unsigned 32-bit words."""
        array = data if isinstance(data, np.ndarray) else np.array(data, np.int64).astype(np.uint32)
        address = self.memory.alloc(array.nbytes)
        self.write(address, array)
        return address

    def write(self, address: int, array: np.ndarray) -> None:
        self.memory.write(address, array.tobytes())

    def download(self, address: int, count: int, dtype: type = np.uint32) -> np.ndarray:
        return np.frombuffer(self.memory.read(address, count * np.dtype(dtype).itemsize), dtype)

    def launch(
        self,
        kernel: Kernel | CompiledKernel,
        args: Sequence[int],
        block: tuple[int, int],
        grid: tuple[int, int] = (1, 1),
        lds: int = 0,
    ) -> None:
        """Assemble and run a kernel, with `args` as the words of CONST (ARCH-041)."""
        if self.instead:
            kernel = self.instead[len(self.launches)]
            if kernel.lds_bytes > lds:
                raise ValueError(
                    f"`{kernel.name}` needs {kernel.lds_bytes} bytes of LDS, not {lds}"
                )
        if isinstance(kernel, CompiledKernel):
            kernel.check_size(block)
        program = kernel.program()
        descriptor = KernelDescriptor(
            block_dim=block,
            vgpr_count=program.vgpr_count,
            grid_dim=grid,
            lds_bytes=lds,
            const_base=self.upload(args),
            const_size=4 * len(args),
        )
        options = {}
        if self.check_arrays and isinstance(kernel, CompiledKernel):
            options["limits"] = kernel.limits(args, block, self.memory)
        self._run(read_hex(program.hex()), descriptor, **options)

    def work(self, table: Sequence[TableKernel], entries: Sequence[Entry]) -> CommandProcessor:
        """Hand all entries to a command processor, and let it work until nothing is left.

        The kernels are in the program memory together, and `LAUNCH` names them by their place in
        `table`. The arguments of an entry are already in memory.
        """
        words, kernels = self.table(table)

        def start(
            number: int, descriptor: KernelDescriptor, launch: Callable[[LaunchEntry], None]
        ) -> Counters:
            kernel, options = table[number].kernel, {"launch": launch}
            if self.check_arrays and isinstance(kernel, CompiledKernel):
                args = self.download(descriptor.const_base, table[number].args).tolist()
                found = kernel.limits(args, descriptor.block_dim, self.memory)
                options["limits"] = {descriptor.entry_pc + pc: at for pc, at in found.items()}
            return self._run(words, descriptor, **options)

        options = {"target": self.target, "seed": self.seed, "start": start}
        processor = CommandProcessor(words, kernels, self.memory, **options)
        processor.submit(*entries)
        processor.run()
        return processor

    def table(self, table: Sequence[TableKernel]) -> tuple[list[int], list[KernelDescriptor]]:
        """The program memory with all of these kernels, and the table of the command processor."""
        if self.instead:
            raise ValueError("`instead` is only for launches that the host starts one by one")
        words: list[int] = []
        kernels = []
        for each in table:
            if isinstance(each.kernel, CompiledKernel):
                each.kernel.check_size(each.block)
                each.kernel.check_table([other.kernel for other in table])
                needs = len(each.kernel.arguments), each.kernel.lds_bytes
                if each.args != needs[0] or each.lds < needs[1]:
                    wanted = f"{needs[0]} words of CONST and {needs[1]} bytes of LDS"
                    message = f"`{each.kernel.name}` needs {wanted}, not {each.args} and {each.lds}"
                    raise ValueError(message)
            program = each.kernel.program()
            kernels.append(
                KernelDescriptor(
                    block_dim=each.block,
                    vgpr_count=program.vgpr_count,
                    entry_pc=len(words),
                    lds_bytes=each.lds,
                    const_size=4 * each.args,
                )
            )
            words += read_hex(program.hex())
        return words, kernels

    def _run(self, words: list[int], descriptor: KernelDescriptor, **options) -> Counters:
        """Run one launch, with a trace and a profile if the host was asked for them."""
        options |= {"target": self.target, "seed": self.seed}
        profile = Profile(Program(words, load_target(self.target))) if self.profile else None
        if self.trace:
            path = self.trace.with_name(f"{self.trace.name}-{len(self.launches) + 1}.jsonl")
            self.traces.append(path)
            counters = run_traced(path, words, descriptor, self.memory, self.about, **options)
            for record in Trace(path) if profile else ():
                profile.add(record)
        else:
            if profile:
                options["trace"] = profile.add
            counters = run(words, descriptor, self.memory, **options)
        self.launches.append(Launch(len(words), descriptor.vgpr_count, counters, profile))
        return counters


class ImageHost(Host):
    """A host for kernels that draw an image into a framebuffer, with one thread for each pixel.

    Pixel (x, y) is word `y * width + x` of the framebuffer, and row 0 is at the top.
    """

    def __init__(self, width: int, height: int, *args, **options):
        super().__init__(*args, **options)
        if width <= 0 or height <= 0 or width % BLOCK or height % BLOCK:
            raise ValueError(f"width and height must be positive multiples of {BLOCK}")
        self.width, self.height = width, height
        self.memory = Memory(size=4 * width * height + (1 << 20))
        if self.alloc(width * height) != FRAMEBUFFER:
            raise RuntimeError("the framebuffer must be the first buffer")

    def draw(self, kernel: Kernel | CompiledKernel, args: Sequence[int]) -> None:
        """Launch a kernel with one thread per pixel."""
        grid = self.width // BLOCK, self.height // BLOCK
        self.launch(kernel, args, (BLOCK, BLOCK), grid)

    def pixels(self) -> list[int]:
        """A pixel that no kernel wrote faults (SIM-002)."""
        return self.download(FRAMEBUFFER, self.width * self.height).tolist()
