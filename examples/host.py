"""What the examples share: the host side of a launch, the framebuffer and small kernel helpers.

A pixel is one 32-bit word in the byte order of PACK.rgb8 (ISA-063): red, green, blue, alpha. Pixel
(x, y) is word `y * width + x`, and row 0 is at the top.
"""

import struct
import zlib
from collections.abc import Sequence
from pathlib import Path

from lang.kernel import CompiledKernel
from sim.asm import C, Kernel, Reg, bitcast
from sim.core import KernelDescriptor, read_hex, run, run_traced
from sim.memory import Memory
from sim.sanitizers import Counters
from sim.target import DEFAULT_TARGET

FRAMEBUFFER = 0x1000  # also where `python -m sim.core` puts its buffer
BLOCK = 8  # a workgroup draws 8 x 8 pixels, and each warp one row of them


class Host:
    """Owns the memory of one drawing and launches kernels on it."""

    def __init__(
        self,
        width: int,
        height: int,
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
        if width <= 0 or height <= 0 or width % BLOCK or height % BLOCK:
            raise ValueError(f"width and height must be positive multiples of {BLOCK}")
        self.width, self.height = width, height
        self.target, self.seed, self.trace = target, seed, trace
        self.memory = Memory(size=4 * width * height + (1 << 20))
        self.launches: list[Counters] = []
        self.traces: list[Path] = []
        if self.memory.alloc(4 * width * height) != FRAMEBUFFER:
            raise RuntimeError("the framebuffer must be the first buffer")

    def upload(self, words: list[int]) -> int:
        """Copy signed or unsigned 32-bit words into a new buffer and return its address."""
        address = self.memory.alloc(4 * len(words))
        data = b"".join((word & 0xFFFFFFFF).to_bytes(4, "little") for word in words)
        self.memory.write(address, data)
        return address

    def download(self, address: int, count: int) -> list[int]:
        """Read unsigned words. A word that no kernel wrote faults (SIM-002)."""
        return list(struct.unpack(f"<{count}I", self.memory.read(address, 4 * count)))

    def pixels(self) -> list[int]:
        return self.download(FRAMEBUFFER, self.width * self.height)

    def launch(self, kernel: Kernel, args: list[int]) -> None:
        """Assemble a kernel and run one thread per pixel, with `args` in CONST (ARCH-041)."""
        if self.instead:
            kernel = self.instead[len(self.launches)]
        if isinstance(kernel, CompiledKernel):
            kernel.check_size((BLOCK, BLOCK))
        program = kernel.program()
        descriptor = KernelDescriptor(
            block_dim=(BLOCK, BLOCK),
            vgpr_count=program.vgpr_count,
            grid_dim=(self.width // BLOCK, self.height // BLOCK),
            const_base=self.upload(args),
            const_size=4 * len(args),
        )
        words = read_hex(program.hex())
        options = {"target": self.target, "seed": self.seed}
        if self.check_arrays and isinstance(kernel, CompiledKernel):
            options["limits"] = kernel.limits(args, (BLOCK, BLOCK), self.memory)
        if self.trace:
            path = self.trace.with_name(f"{self.trace.name}-{len(self.launches) + 1}.jsonl")
            self.traces.append(path)
            counters = run_traced(path, words, descriptor, self.memory, self.about, **options)
        else:
            counters = run(words, descriptor, self.memory, **options)
        self.launches.append(counters)


def argument(k: Kernel, index: int, type_: str = "u32") -> Reg:
    """Load word `index` of the launch arguments into a scalar register."""
    reg = k.sreg(type_)
    k.LD.b32.const(reg, C.sr_zero, C.sr_zero, 4 * index)
    return reg


def constant(k: Kernel, value: int, type_: str) -> Reg:
    """Put a 32-bit constant into a scalar register."""
    reg = k.sreg(type_)
    k.MOVI(reg, value)
    return reg


def pixel_position(k: Kernel) -> tuple[Reg, Reg]:
    """The x and y of this thread's pixel, as i32."""
    x, y = k.vreg("i32"), k.vreg("i32")
    k.FMA.i32(x, C.sr_bid_x, C.sr_bdim_x, C.sr_tid_x, 0)
    k.FMA.i32(y, C.sr_bid_y, C.sr_bdim_y, C.sr_tid_y, 0)
    return x, y


def word_offset(k: Kernel, x: Reg, y: Reg, width: Reg) -> Reg:
    """Byte offset of element (x, y) in an array of words with `width` columns."""
    index, offset = k.vreg("i32"), k.vreg("u32")
    k.FMA.i32(index, y, width, x, 0)
    k.SHL.u32(offset, bitcast(index, "u32"), C.c_two)
    return offset


def store_pixel(k: Kernel, x: Reg, y: Reg, width: Reg, color: Reg) -> None:
    offset = word_offset(k, x, y, width)
    k.ST.b32.glob(constant(k, FRAMEBUFFER, "u32"), offset, 0, color)


def write_png(path: Path, width: int, height: int, pixels: list[int], scale: int = 1) -> None:
    """Write pixels as an RGBA PNG, with each one enlarged to `scale` x `scale`."""
    rows = []
    for y in range(height):
        row = pixels[y * width : (y + 1) * width]
        data = b"".join(pixel.to_bytes(4, "little") * scale for pixel in row)
        rows += [b"\0" + data] * scale  # 0 is the PNG filter type "none"

    def chunk(kind: bytes, data: bytes) -> bytes:
        checksum = zlib.crc32(kind + data)
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)

    header = struct.pack(">IIBBBBB", width * scale, height * scale, 8, 6, 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )
