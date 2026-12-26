"""What the host of the shader unit has to know: registers, memory layout and serial commands.

The hardware side is in rtl/shader/: `frame_sequencer.sv` has the registers and `host_port.sv` the
commands. `simulate` draws the same image with the simulator, bit for bit.
"""

import struct
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import IntEnum

from shader.scene import ARGUMENTS, Scene
from shader.toy import BLOCK, FIXED, Shader
from sim.core import Core, KernelDescriptor, run
from sim.memory import Memory
from sim.sanitizers import Counters

BAUD = 3_000_000
PROGRAM = 0xE000_0000  # address of the program, for the host
REGISTERS = 0xF000_0000
CONST_BYTES = 256
SECOND = 65536  # the time counts 1/65536 s
TIME_STEP = 1101  # of the time in one image of the display, 59.5 per second


class Register(IntEnum):
    CONTROL = 0
    STATUS = 1
    ENTRY_PC = 2
    GRID_X = 3
    GRID_Y = 4
    BLOCK_X = 5
    BLOCK_Y = 6
    VGPRS = 7
    LDS_BYTES = 8
    CONST_BASE = 9
    CONST_SIZE = 10
    BUFFER_0 = 11
    BUFFER_1 = 12
    BUFFER_2 = 13
    FRAME = 14
    TIME = 15
    TIME_STEP = 16
    CYCLES = 17  # of the last launch
    REFRESHES = 18  # of the display
    FAULT_PC = 19
    FAULT_X = 20
    FAULT_Y = 21
    CLOCK_HZ = 22
    SCREEN = 23
    FINISHED = 24  # the framebuffer with the last image
    # Write: whose counters to read. Read: how many cores there are, plus counters.REFETCHED
    CORE = 63

    @property
    def address(self) -> int:
        return REGISTERS + 4 * self


class Control(IntEnum):
    """Bits of CONTROL. A write replaces all of them."""

    LAUNCH = 1  # run a kernel once, without uniforms and without showing anything
    IMAGE = 2  # draw one image
    RUN = 4  # draw images as long as this is set
    RESET = 8  # keep the core in reset


class Status(IntEnum):
    BUSY = 1
    FAULT = 2
    LATE = 4  # the display did not get a line in time
    READY = 8  # the memory has started


TARGET = "ecp5_85f"
Words = list[int]
Writes = list[tuple[int, Words]]


@dataclass(frozen=True)
class Layout:
    """Where everything is in memory."""

    width: int
    height: int
    const: int = field(init=False)
    buffers: tuple[int, int, int] = field(init=False)
    own: int = field(init=False)  # the memory that a scene may have for itself, after all others

    def __post_init__(self) -> None:
        if self.width % BLOCK or self.height % BLOCK:
            raise ValueError(f"width and height must be multiples of {BLOCK}")
        memory = Memory(size=self.bytes)
        const, *buffers = self.allocate(memory)
        object.__setattr__(self, "own", memory.alloc(4, align=4096))
        object.__setattr__(self, "const", const)
        object.__setattr__(self, "buffers", tuple(buffers))

    @property
    def bytes(self) -> int:
        return 3 * (4 * self.width * self.height + 8192) + 8192

    def allocate(self, memory: Memory) -> list[int]:
        size = 4 * self.width * self.height
        return [memory.alloc(CONST_BYTES), *(memory.alloc(size, align=4096) for _ in range(3))]

    def descriptor(self, vgpr_count: int) -> KernelDescriptor:
        return KernelDescriptor(
            block_dim=(BLOCK, BLOCK),
            vgpr_count=vgpr_count,
            grid_dim=(1, self.height // BLOCK),  # each warp draws a whole row
            const_base=self.const,
            const_size=CONST_BYTES,
        )


def write_command(address: int, words: Sequence[int]) -> bytes:
    """The unit answers with `K`."""
    data = struct.pack(f"<{len(words)}I", *(word & 0xFFFFFFFF for word in words))
    return b"W" + struct.pack("<IH", address, len(words)) + data


def read_command(address: int, count: int) -> bytes:
    """The unit answers with 4 bytes for each word."""
    return b"R" + struct.pack("<IH", address, count)


def program_words(instructions: Sequence[int]) -> Words:
    return [half for word in instructions for half in (word & 0xFFFFFFFF, word >> 32)]


def describe(kernel: KernelDescriptor) -> Writes:
    """Write a kernel descriptor into the registers."""
    fields = [kernel.entry_pc, *kernel.grid_dim, *kernel.block_dim, kernel.vgpr_count]
    fields += [kernel.lds_bytes, kernel.const_base, kernel.const_size]
    return [(Register.ENTRY_PC.address, fields)]


def load_kernel(words: Sequence[int], kernel: KernelDescriptor) -> Writes:
    """Any kernel, for `Control.LAUNCH`. Its data is up to the host.

    The reset ends what runs at the moment. Without it, a running shader would execute parts of the
    new program. Raises a ValueError for a launch that the target must refuse (TGT-002), because the
    hardware would wait for ever (DEC-079).
    """
    Core(list(words), kernel, Memory(size=4096), target=TARGET)  # checks the limits
    return [
        (Register.CONTROL.address, [Control.RESET]),
        (PROGRAM, program_words(words)),
        *describe(kernel),
        (Register.CONTROL.address, [0]),
    ]


def launch_of(shader: Shader | Scene, layout: Layout, vgpr_count: int) -> KernelDescriptor:
    kernel = layout.descriptor(vgpr_count)
    if isinstance(shader, Scene):
        lds_bytes = shader.lds_bytes
        kernel = replace(kernel, block_dim=shader.block, grid_dim=shader.grid, lds_bytes=lds_bytes)
    return kernel


def load_shader(shader: Shader | Scene, layout: Layout, frame: int = 0, time: int = 0) -> Writes:
    """Everything that has to be written before images can be drawn."""
    program = shader.program(layout.width, layout.height)
    const = [0] * FIXED + list(shader.parameters)
    const[len(ARGUMENTS)] = layout.own  # only a scene with its own memory reads it
    const += [0] * (CONST_BYTES // 4 - len(const))
    return [
        *load_kernel(program.words(), launch_of(shader, layout, program.vgpr_count)),
        (layout.const, const),
        (Register.BUFFER_0.address, [*layout.buffers, frame, time]),
    ]


def simulate(
    shader: Shader | Scene,
    width: int,
    height: int,
    frame: int = 0,
    time: int = 0,
    buttons: int = 0,
    seed: int | None = None,
    target: str = TARGET,
    own: bytearray | None = None,
) -> tuple[list[int], Counters]:
    """Draw one image with the simulator.

    `own` is the memory of a scene that has some, from the image before. This image changes it.
    """
    layout = Layout(width, height)
    size = shader.memory_bytes if isinstance(shader, Scene) else 0
    memory = Memory(size=layout.bytes + size)
    layout.allocate(memory)
    if size:
        memory.alloc(size, align=4096)
        memory.write(layout.own, bytes(own or size))
    const = [layout.buffers[0], frame, time, buttons, layout.own, 0, 0, 0, *shader.parameters]
    const += [0] * (CONST_BYTES // 4 - len(const))
    memory.write(layout.const, struct.pack(f"<{len(const)}I", *const))
    program = shader.program(width, height)
    kernel = launch_of(shader, layout, program.vgpr_count)
    counters = run(program.words(), kernel, memory, target=target, seed=seed)
    if own is not None:
        own[:] = memory.read(layout.own, size)
    data = memory.read(layout.buffers[0], 4 * width * height)
    return list(struct.unpack(f"<{width * height}I", data)), counters
