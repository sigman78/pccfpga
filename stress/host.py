"""The host side of a stress kernel: buffers as NumPy arrays, launches, and their profiles.

A stress kernel module has run(host) and reference(). Both functions return named arrays that
must be equal.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lang.kernel import CompiledKernel
from sim.asm import C, Kernel, Reg
from sim.core import KernelDescriptor, read_hex, run, run_traced
from sim.memory import Memory
from sim.target import DEFAULT_TARGET, load_target
from tools.trace.profile import Profile
from tools.trace.reader import Program, Trace

Arrays = dict[str, np.ndarray]


@dataclass
class Launch:
    """One finished launch."""

    words: int
    vgprs: int
    profile: Profile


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
    ):
        """`trace` is a path without suffix; launch 1 is traced to `<trace>-1.jsonl`, and so on.

        `about` goes into the traces: what the kernel does, in plain words.
        `instead` are compiled kernels for the launches, in their order, in place of the ones given.
        `check_arrays` stops at an access of a compiled kernel outside of its own array (SIM-017).
        """
        self.about, self.instead, self.check_arrays = about, instead, check_arrays
        self.target, self.seed, self.trace = target, seed, trace
        self.memory = Memory()
        self.launches: list[Launch] = []
        self.traces: list[Path] = []

    def alloc(self, count: int, dtype: type = np.uint32) -> int:
        """Address of a new buffer. Reading an element that no kernel wrote faults (SIM-002)."""
        return self.memory.alloc(count * np.dtype(dtype).itemsize)

    def upload(self, array: np.ndarray) -> int:
        """Copy an array into a new buffer and return its address."""
        address = self.memory.alloc(array.nbytes)
        self.write(address, array)
        return address

    def write(self, address: int, array: np.ndarray) -> None:
        self.memory.write(address, array.tobytes())

    def download(self, address: int, count: int, dtype: type = np.uint32) -> np.ndarray:
        return np.frombuffer(self.memory.read(address, count * np.dtype(dtype).itemsize), dtype)

    def launch(
        self,
        kernel: Kernel,
        args: list[int],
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
            const_base=self.upload(np.array(args, np.int64).astype(np.uint32)),
            const_size=4 * len(args),
        )
        words = read_hex(program.hex())
        options = {"target": self.target, "seed": self.seed}
        if self.check_arrays and isinstance(kernel, CompiledKernel):
            options["limits"] = kernel.limits(args, block, self.memory)
        profile = Profile(Program(words, load_target(self.target)))
        if self.trace:
            path = self.trace.with_name(f"{self.trace.name}-{len(self.launches) + 1}.jsonl")
            self.traces.append(path)
            run_traced(path, words, descriptor, self.memory, self.about, **options)
            for record in Trace(path):
                profile.add(record)
        else:
            run(words, descriptor, self.memory, trace=profile.add, **options)
        self.launches.append(Launch(len(words), program.vgpr_count, profile))


def arguments(k: Kernel, count: int, type_: str = "u32") -> list[Reg]:
    """Load the first `count` launch arguments into scalar registers."""
    regs = [k.sreg(type_) for _ in range(count)]
    for index, reg in enumerate(regs):
        k.LD.b32.const(reg, C.sr_zero, C.sr_zero, 4 * index)
    return regs


def constant(k: Kernel, value: int, type_: str = "u32") -> Reg:
    """Put a 32-bit constant into a scalar register."""
    reg = k.sreg(type_)
    k.MOVI(reg, value)
    return reg


def thread_index(k: Kernel) -> Reg:
    """This thread's number within its workgroup, row by row (ARCH-012)."""
    index = k.vreg("u32")
    k.FMA.u32(index, C.sr_tid_y, C.sr_bdim_x, C.sr_tid_x, 0)
    return index
