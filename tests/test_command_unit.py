"""The command processor in hardware (rtl/shader/command_processor.sv), with the host at the serial
port. sim/command.py is the reference."""

import random
import struct

import pytest

from lang.kernel import CompiledKernel
from lang.source import Source
from programs.shaders.gallery import SHADERS
from shader.board import Board, BoardError
from shader.unit import (
    PROGRAM,
    TABLE,
    TARGET,
    Control,
    Layout,
    Register,
    Status,
    describe,
    hand_over,
    launch_word,
    program_words,
    simulate,
)
from sim.command import ENTRIES, CommandProcessor, ShowEntry
from sim.core import KernelDescriptor, LaunchEntry
from sim.memory import Memory
from tb import cosim, shader_sim
from tests.test_shader import shown

needs_tools = pytest.mark.skipif(not cosim.available(), reason="needs the tools and a compiler")
DATA, ARGUMENTS, WORDS = 0x300000, 0x340000, 256  # memory that no shader uses
SOURCE = """
kernel(8, 1) void triple(global u32 memory[], u32 add) {
    u32 at = u32(8 * workgroup_x + thread);
    memory[at] = 3 * memory[at] + add;
}

kernel(16, 2) void turn(global u32 memory[], u32 by) {
    u32 at = u32(32 * workgroup_x + thread);
    memory[at] = (memory[at] << 1 | memory[at] >> 31) ^ by;
}
"""


def table() -> tuple[list[int], list[KernelDescriptor]]:
    """Two kernels whose order matters."""
    words, kernels = [], []
    for name, block in (("triple", (8, 1)), ("turn", (16, 2))):
        program = CompiledKernel(Source("queue.pcc", SOURCE), name).program()
        kernels.append(
            KernelDescriptor(block, program.vgpr_count, entry_pc=len(words), const_size=8)
        )
        words += program.words()
    return words, kernels


def arguments(rng: random.Random, count: int) -> list[int]:
    """`count` blocks with the address of the data and a number."""
    return [word for _ in range(count) for word in (DATA, rng.getrandbits(32))]


def reference(words, kernels, data, args, entries) -> tuple[list[int], CommandProcessor]:
    """What sim/command.py makes of the data. It takes at most ENTRIES at once."""
    memory = Memory(size=0x400000)
    memory.alloc(0x400000 - memory.alloc(4))
    memory.write(DATA, struct.pack(f"<{len(data)}I", *data))
    memory.write(ARGUMENTS, struct.pack(f"<{len(args)}I", *args))
    processor = CommandProcessor(words, kernels, memory, target=TARGET)
    for start in range(0, len(entries), ENTRIES):
        processor.submit(*entries[start : start + ENTRIES])
        processor.run()
    return list(struct.unpack(f"<{WORDS}I", memory.read(DATA, 4 * WORDS))), processor


@needs_tools
@pytest.mark.parametrize("cores", [1, 2])
def test_entries_run_in_their_order(cores, tmp_path):
    """ARCH-053, ARCH-054: as in the simulator, also when the queue is full and starts again at its
    first place. A grid with a 0 does nothing."""
    rng = random.Random(cores)
    words, kernels = table()
    data, args = [rng.getrandbits(32) for _ in range(WORDS)], arguments(rng, 8)
    entries = []
    for n in range(ENTRIES + 20):
        kernel = rng.randrange(2)
        width = rng.randint(1, 32 if kernel == 0 else 8)
        grid = rng.choice([(width, 1)] * 6 + [(0, 1), (width, 0)]) if n else (width, 1)
        entries.append(LaunchEntry(kernel, grid, ARGUMENTS + 8 * rng.randrange(8)))
    steps = [("kernels", words, kernels), ("write", DATA, data), ("write", ARGUMENTS, args)]
    steps += [("submit", *entries[:ENTRIES]), ("wait", 20), ("submit", *entries[ENTRIES:])]
    steps += [("wait",), ("read", DATA, WORDS), ("read", Register.STATUS.address, 5)]
    result = shader_sim.run(steps, tmp_path, cores=cores)
    assert not result.error and not result.faults, result.error
    wanted, processor = reference(words, kernels, data, args, entries)
    found, (status, submitted, done, worked, _) = result.answers
    assert found == wanted != data
    assert submitted == done == processor.done == len(entries)
    assert not status & Status.BUSY and worked > 33 * processor.launches


@needs_tools
def test_images_of_the_host(tmp_path):
    """An image waits for the display, and the entries behind it for the image (ISS-053).
    So the host can use three framebuffers in turn."""
    layout = Layout(320, 240)
    images = [[n << 20 | at for at in range(320 * 240)] for n in (1, 2, 3)]
    words, kernels = table()
    rng = random.Random(5)
    data, args = [rng.getrandbits(32) for _ in range(WORDS)], arguments(rng, 1)
    launch = LaunchEntry(0, (32, 1), ARGUMENTS)
    entries = [*(ShowEntry(address) for address in layout.buffers), launch]
    steps = [("kernels", words, kernels), ("write", DATA, data), ("write", ARGUMENTS, args)]
    for address, image in zip(layout.buffers, images, strict=True):
        steps.append(("fill", address, struct.pack(f"<{len(image)}I", *image)))
    # The first goes to the display with the end of an image. Until then, the second cannot wait.
    steps += [("refreshes", 1), ("visible",), ("submit", *entries)]
    steps += [("read", Register.DONE.address, 1), ("read", DATA, 1)]
    steps += [("wait", 2), ("read", Register.DONE.address, 1), ("read", DATA, 1)]
    steps += [("wait",), ("read", DATA, WORDS), ("display",)]
    result = shader_sim.run(steps, tmp_path)
    assert not result.error and not result.faults, result.error
    first, early, second, still, found = result.answers
    assert first == [1] and second == [2] and early == still == data[:1]
    assert found == reference(words, kernels, data, args, [launch])[0]
    assert result.display == shown(images[2], 2)
    assert result.late == 0


@needs_tools
def test_the_counts_wrap_around(tmp_path):
    """SUBMITTED and DONE have 16 bits. Entries without a workgroup take only some cycles."""
    rng = random.Random(6)
    words, kernels = table()
    data, args = [rng.getrandbits(32) for _ in range(WORDS)], arguments(rng, 8)
    nothing, before = [LaunchEntry(0, (0, 0), ARGUMENTS)] * ENTRIES, 65530
    entries = [LaunchEntry(n % 2, (n + 1, 1), ARGUMENTS + 8 * n) for n in range(8)]
    steps = [("kernels", words, kernels), ("write", DATA, data), ("write", ARGUMENTS, args)]
    steps += [("write", *write) for write in hand_over(nothing, 0)[:-1]]
    steps += [("write", Register.SUBMITTED.address, [before])]
    steps += [("wait", number) for number in (30000, 60000, before)]  # each less than 2**15 ahead
    steps += [("write", *write) for write in hand_over(entries, before)]
    steps += [("wait", before + 8), ("read", Register.SUBMITTED.address, 2), ("read", DATA, WORDS)]
    result = shader_sim.run(steps, tmp_path)
    assert not result.error and not result.faults, result.error
    assert result.answers == [[2, 2], reference(words, kernels, data, args, entries)[0]]


@needs_tools
def test_a_fault_stops_the_queue(tmp_path):
    """ARCH-055: DONE says which entry it was, nothing behind it runs, and a reset forgets all."""
    rng = random.Random(7)
    words, kernels = table()
    data, args = [rng.getrandbits(32) for _ in range(WORDS)], arguments(rng, 2)
    args[2] = DATA + 2  # misaligned
    good, bad = (LaunchEntry(0, (32, 1), ARGUMENTS + 8 * n) for n in range(2))
    steps = [("kernels", words, kernels), ("write", DATA, data), ("write", ARGUMENTS, args)]
    steps += [("submit", good, bad, good), ("wait",)]
    steps += [("read", Register.STATUS.address, 3), ("read", DATA, WORDS)]
    steps += [("kernels", words, kernels), ("read", Register.STATUS.address, 3)]
    steps += [("submit", good), ("wait",), ("read", DATA, WORDS)]
    steps += [("load", SHADERS["gradient"], 9), ("image",)]
    result = shader_sim.run(steps, tmp_path, cores=2)
    assert not result.error, result.error
    (status, submitted, done), once, after, twice = result.answers
    assert len(result.faults) == 1 and status >> 8 & 7 == 2 and status & Status.BUSY
    assert (submitted, done) == (3, 1)
    assert once == reference(words, kernels, data, args, [good])[0]
    assert after[0] & 0xFF == Status.READY and after[1:] == [0, 0]
    assert twice == reference(words, kernels, data, args, [good, good])[0]
    assert result.images[0] == simulate(SHADERS["gradient"], 320, 240, 9)[0]


@needs_tools
def test_entries_go_before_the_next_image_of_a_shader(tmp_path):
    """DEC-135: the images of a shader take turns with the entries, and each has its own kernel."""
    rng = random.Random(8)
    layout, control = Layout(320, 240), Register.CONTROL.address
    words, kernels = table()
    data, args = [rng.getrandbits(32) for _ in range(WORDS)], arguments(rng, 8)
    place = 1024  # in the program memory, behind the shader
    steps = [("load", SHADERS["gradient"]), ("write", DATA, data), ("write", ARGUMENTS, args)]
    steps.append(("write", PROGRAM + 8 * place, program_words(words)))
    for number, kernel in enumerate(kernels, 1):
        moved = KernelDescriptor(
            kernel.block_dim, kernel.vgpr_count, entry_pc=place + kernel.entry_pc, const_size=8
        )
        steps += [("write", *write) for write in describe(moved, number)]
    steps.append(("write", control, [Control.RUN]))
    entries = [LaunchEntry(n % 2, (8, 1), ARGUMENTS + 8 * n) for n in range(8)]
    behind = [LaunchEntry(e.kernel + 1, e.grid_dim, e.const_base) for e in entries]
    for n in range(0, 8, 2):
        steps += [("submit", *behind[n : n + 2]), ("refreshes", 1)]
    steps += [("wait",), ("write", control, [0]), ("display",), ("read", DATA, WORDS)]
    steps += [("read", Register.FRAME.address, 1), ("read", Register.FINISHED.address, 1)]
    result = shader_sim.run(steps, tmp_path)
    assert not result.error and not result.faults, result.error
    found, (frame,), (finished,) = result.answers
    assert found == reference(words, kernels, data, args, entries)[0]
    assert frame >= 4 and finished == (frame - 1) % 3 and layout.buffers[finished]
    assert result.display == shown(simulate(SHADERS["gradient"], 320, 240, frame - 1)[0], 2)


# The host ---------------------------------------------------------------------------------------


class Wire:
    """The serial port of a board that has done `ready` entries each time somebody asks."""

    def __init__(self, ready: list[int], status: int = 0):
        self.ready, self.status, self.answer, self.sent = iter(ready), status, b"", []

    def write(self, data: bytes) -> None:
        while data:
            address, count = struct.unpack_from("<IH", data, 1)
            size = 7 + (4 * count if data[:1] == b"W" else 0)
            if data[:1] == b"W":
                self.sent.append((address, list(struct.unpack(f"<{count}I", data[7:size]))))
                self.answer += b"K"
            elif address == Register.STATUS.address:
                done = next(self.ready) if count == 4 else 0
                self.answer += struct.pack("<4I", self.status, 0, done, 0)[: 4 * count]
            else:
                self.answer += bytes(4 * count)
            data = data[size:]

    def read(self, count: int) -> bytes:
        found, self.answer = self.answer[:count], self.answer[count:]
        return found


def board(ready: list[int], status: int = 0, submitted: int = 0) -> Board:
    made = Board.__new__(Board)
    made.port, made.kernels = Wire(ready, status), 2
    made.submitted = made.done = submitted
    made.worked = made._worked = 0
    return made


def test_submit_waits_only_for_room():
    entry = LaunchEntry(1, (2, 3), 0x1000)
    full = board([5, 9])
    assert full.submit(*[entry] * ENTRIES) == ENTRIES  # asks for nothing
    assert full.submit(*[entry] * 7, data=[(DATA, [4])]) == ENTRIES + 7
    assert full.done == 9
    writes = full.port.sent[-9:]
    assert writes[0] == (DATA, [4])  # before the entry that reads it
    assert writes[1] == (TABLE + 1024, [launch_word(1, (2, 3)), 0x1000, 1, 0])
    assert writes[-1] == (Register.SUBMITTED.address, [ENTRIES + 7])


def test_much_data_goes_in_parts():
    """A command has at most 65,535 words, and the board confirms each part."""
    words = list(range(150_000))
    made = board([])
    made.submit(LaunchEntry(0, (1, 1), 0), data=[(DATA, [5]), (DATA + 4, words), (DATA, [])])
    *data, _, _ = made.port.sent
    assert max(len(part) for _, part in data) == 4096
    assert [word for _, part in data for word in part] == [5, *words]
    assert [address for address, _ in data[1:]] == [DATA + 4 + n for n in range(0, 600_000, 16384)]


def test_the_host_counts_on_after_16_bits():
    wrapped = board([65535, 3], submitted=65534)
    assert wrapped.submit(ShowEntry(0x2000), *[LaunchEntry(0, (1, 1), 0)] * 4) == 65539
    assert wrapped.port.sent[-1] == (Register.SUBMITTED.address, [3])
    wrapped.wait(65539)
    assert wrapped.done == 65539


def test_what_the_host_refuses():
    """TGT-002, ARCH-053: the hardware does not check it."""
    entry = LaunchEntry(0, (1, 1), 0)
    for wrong, message in (
        ([LaunchEntry(2, (1, 1), 0)], "no kernel 2"),
        ([LaunchEntry(0, (4096, 1), 0)], "4095"),
        ([LaunchEntry(0, (1, 1), 2)], "multiple of 4"),
        ([ShowEntry(2)], "multiple of 4"),
        ([entry] * 33, "room for 32"),
    ):
        with pytest.raises(ValueError, match=message):
            board([]).submit(*wrong)
    with pytest.raises(BoardError, match="entry 3: fault"):
        stopped = board([2], Status.FAULT)
        stopped.submit(entry, entry, entry)
        stopped.wait(3)
