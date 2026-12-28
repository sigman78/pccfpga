"""The command processor in hardware (rtl/shader/command_processor.sv), with the host at the serial
port. sim/command.py is the reference."""

import random
import re
import struct

import numpy as np
import pytest

from host.launch import Host
from host.table import build
from lang.kernel import CompiledKernel
from lang.source import Source
from programs.kernels import bfs, search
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
from sim.asm import parse
from sim.command import ENTRIES, CommandProcessor, ShowEntry
from sim.core import KernelDescriptor, LaunchEntry
from sim.memory import Memory
from sim.sanitizers import LaunchFault
from tb import cosim, shader_sim
from tb.shader_sim import Result
from tests.test_command import SEARCHES
from tests.test_shader import run_small_bench, shown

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


# Launches of kernels ------------------------------------------------------------------------------

LIST = 0x320000  # what `spread` launches: pairs of the sum and const_base
CHAIN = 0x330000  # the arguments of `again`
SPREAD, AGAIN, BURST, ADD = 2, 3, 4, 5  # behind `triple` and `turn`
LAUNCHING = {
    # Launches a list, whose address and length are its arguments. One warp
    "spread": """
        LD.b32.const s0, [0]
        LD.b32.const s1, [4]
        BRA.z s1, 6
        LD.b32.glob s2, [s0]
        LD.b32.glob s3, [s0 + 4]
        LAUNCH [s2], s3
        ADD.u32 s0, s0, c_eight
        SUB.u32 s1, s1, c_one
        BRA.nz s1, -6
        EXIT
    """,
    # Launches itself until its counter is 0, and `add` each time, whose arguments follow. The
    # LAUNCH is the last instruction before EXIT
    "again": f"""
        LD.b32.const s0, [0]
        LD.b32.const s1, [4]
        LD.b32.glob s2, [s0]
        BRA.z s2, 7
        SUB.u32 s2, s2, c_one
        ST.b32.glob [s0], s2
        MOVI s3, {launch_word(ADD, (3, 1))}
        MOVI s4, {launch_word(AGAIN, (1, 1))}
        ADD.u32 s5, s0, c_eight
        LAUNCH [s3], s5
        LAUNCH [s4], s1
        EXIT
    """,
    # Each warp launches `add` 4 times, one directly behind the other, with arguments of its own
    "burst": f"""
        LD.b32.const s0, [0]
        MOVI s1, {launch_word(ADD, (1, 1))}
        SHL.u32 s2, sr_bid_x, 5
        ADD.u32 s2, s2, s0
        ADD.u32 s3, s2, c_eight
        ADD.u32 s4, s2, c_sixteen
        ADD.u32 s5, s3, c_sixteen
        LAUNCH [s1], s2
        LAUNCH [s1], s3
        LAUNCH [s1], s4
        LAUNCH [s1], s5
        EXIT
    """,
}
ADDS = """
kernel(8, 1) void add(global u32 memory[], u32 what) {
    atomic_add(memory[(what >> 24) + u32(thread)], what & 0xFFFFFF);
}
"""


def launching_table() -> tuple[list[int], list[KernelDescriptor]]:
    words, kernels = table()
    programs = [parse(source) for source in LAUNCHING.values()]
    programs.append(CompiledKernel(Source("add.pcc", ADDS), "add").program())
    for program in programs:
        place = {"entry_pc": len(words), "const_size": 8}
        kernels.append(KernelDescriptor((8, 1), program.vgpr_count, **place))
        words += program.words()
    return words, kernels


def both(steps, entries, blocks, folder, cores=1, check=True) -> tuple[Result, CommandProcessor]:
    """The same entries on the RTL and in the simulator, which must leave the same data. `blocks`
    are more words in memory, and `steps` hand over the entries."""
    rng = random.Random(9)
    words, kernels = launching_table()
    data = [rng.getrandbits(32) for _ in range(WORDS)]
    blocks = [(DATA, data), *blocks]
    before = [("kernels", words, kernels), *(("write", *block) for block in blocks)]
    after = [("wait",), ("read", Register.STATUS.address, 5), ("read", DATA, WORDS)]
    result = shader_sim.run([*before, *steps, *after], folder, cores=cores)
    assert not result.error, result.error
    memory = Memory(size=0x400000)
    memory.alloc(0x400000 - memory.alloc(4))
    for address, block in blocks:
        memory.write(address, struct.pack(f"<{len(block)}I", *block))
    processor = CommandProcessor(words, kernels, memory, target=TARGET)
    if check:
        for entry in entries:
            processor.submit(entry)
            processor.run()
        wanted = list(struct.unpack(f"<{WORDS}I", memory.read(DATA, 4 * WORDS)))
        *_, (status, submitted, done, _, _), found = result.answers
        assert found == wanted != data and not result.faults and not status & Status.BUSY
        assert submitted == done == processor.done == len(entries)
    return result, processor


@needs_tools
@pytest.mark.parametrize("cores", [1, 2])
def test_launches_of_kernels_keep_their_order(cores, tmp_path):
    """ARCH-054: first what a kernel has launched, then the next entry of the host. The queue is
    full once, and starts again at its first place. A grid with a 0 takes no place in it, and may
    also come when it is full."""
    rng = random.Random(cores)
    args = arguments(rng, 8)

    def launch() -> LaunchEntry:
        kernel = rng.randrange(2)
        grid = (rng.randint(1, 32 if kernel == 0 else 8), 1)
        return LaunchEntry(kernel, grid, ARGUMENTS + 8 * rng.randrange(8))

    lists = [[launch() for _ in range(count)] for count in (3, ENTRIES, 5)]
    lists[0].insert(
        1, LaunchEntry(SPREAD, (1, 1), CHAIN + 16)
    )  # the last list, behind the first one
    for n in (0, 9, 20, ENTRIES + 3):
        lists[1].insert(n, LaunchEntry(n % 2, ((0, 1), (5, 0))[n % 2], ARGUMENTS))
    blocks, entries, at = [(ARGUMENTS, args)], [], LIST
    for n, entries_of in enumerate(lists):
        pairs = [w for e in entries_of for w in (launch_word(e.kernel, e.grid_dim), e.const_base)]
        blocks += [(at, pairs), (CHAIN + 8 * n, [at, len(entries_of)])]
        at += 4 * len(pairs)
    for n in (0, 1):
        entries += [LaunchEntry(SPREAD, (1, 1), CHAIN + 8 * n), launch()]
    _, processor = both([("submit", *entries)], entries, blocks, tmp_path, cores)
    assert processor.launches == 4 + 3 + 1 + 5 + ENTRIES


@needs_tools
@pytest.mark.parametrize("cores", [1, 2])
def test_many_warps_launch_at_once(cores, tmp_path):
    """8 warps of all cores with 4 launches each fill the queue, and none is lost. Their order is
    open, so all of them add. The host hands over the next entries in the meantime."""
    rng = random.Random(cores)
    args = [w for n in range(ENTRIES) for w in (DATA, n << 24 | rng.getrandbits(24))]
    entries = [LaunchEntry(BURST, (8, 1), CHAIN)] * 4
    steps = [("submit", entry) for entry in entries]
    _, processor = both(
        steps, entries, [(ARGUMENTS, args), (CHAIN, [ARGUMENTS, 0])], tmp_path, cores
    )
    assert processor.launches == 4 * (1 + ENTRIES)


def chain(rounds: int) -> list[tuple[int, list[int]]]:
    """The memory for `again`: its arguments, the counter, and the arguments of `add`."""
    return [(CHAIN, [CHAIN + 8, CHAIN, rounds, 0, DATA, 0x10000001])]


@needs_tools
def test_the_host_writes_while_kernels_launch(tmp_path):
    """Both write into the memory with the queues. A chain launches all the time, and the host hands
    over its entries one by one."""
    rng = random.Random(4)
    args = arguments(rng, 8)
    entries = [LaunchEntry(AGAIN, (1, 1), CHAIN)]
    entries += [LaunchEntry(n % 2, (n + 1, 1), ARGUMENTS + 8 * (n % 8)) for n in range(8)] * 3
    steps = [("submit", entry) for entry in entries]
    steps.insert(20, ("read", Register.DONE.address, 1))
    result, processor = both(steps, entries, [(ARGUMENTS, args), *chain(900)], tmp_path)
    assert result.answers[0] == [0]  # the chain still ran
    assert processor.launches == 1 + 2 * 900 + 24


@needs_tools
@pytest.mark.parametrize(
    "sums, cause, number",
    [
        ([launch_word(ADD, (1, 1))] * (ENTRIES + 1), 6, ADD),
        ([launch_word(ADD, (1, 1)), launch_word(6, (1, 1)), launch_word(255, (1, 1))], 5, 6),
        ([launch_word(134, (0, 1))], 5, 134),
    ],
)
def test_launches_that_are_refused(sums, cause, number, tmp_path):
    """ARCH-055: nothing starts any more, and the status has the number of the kernel. A reset
    helps."""
    pairs = [word for each in sums for word in (each, ARGUMENTS)]
    blocks = [(LIST, pairs), (CHAIN, [LIST, len(sums)]), (ARGUMENTS, [DATA, 5])]
    entries = [LaunchEntry(ADD, (1, 1), ARGUMENTS), LaunchEntry(SPREAD, (1, 1), CHAIN)]
    entries.append(LaunchEntry(ADD, (1, 1), ARGUMENTS))
    words, kernels = launching_table()
    again = [("kernels", words, kernels), ("submit", entries[0]), ("wait",)]
    again += [("read", Register.STATUS.address, 5), ("read", DATA, 1)]
    steps = [("submit", *entries), ("wait",), ("read", Register.STATUS.address, 5)]
    steps += [("read", DATA, 1), *again]
    result, processor = both(steps, entries, blocks, tmp_path, check=False)
    (status, submitted, done, _, _), first, (after, _, once, _, _), second, *_ = result.answers
    assert result.faults == [status] and status & Status.FAULT and status & Status.BUSY
    assert (status >> 8 & 7, status >> 24) == (cause, number)
    assert (submitted, done) == (3, 1)  # the entry after the last one that is done
    assert not after & (Status.FAULT | Status.BUSY) and once == 1
    assert (second[0] - first[0]) & 0xFFFFFFFF == 5  # nothing of the 32 that waited has run
    with pytest.raises(LaunchFault):
        for entry in entries:
            processor.submit(entry)
            processor.run()


@needs_tools
def test_a_plain_program_cannot_launch_what_was_there_before(tmp_path):
    """The table keeps old kernels, but the host says how many count."""
    words, kernels = launching_table()
    alone = parse(f"MOVI s0, {launch_word(1, (1, 1))}\nLAUNCH [s0], sr_zero\nEXIT")
    steps = [("kernels", words, kernels), ("kernels", alone.words(), [KernelDescriptor((8, 1), 0)])]
    result = shader_sim.run([*steps, ("launch",)], tmp_path)
    assert not result.error, result.error
    assert [(status >> 8 & 7, status >> 24) for status in result.faults] == [(5, 1)]


@needs_tools
@pytest.mark.parametrize("cores", [1, 2])
def test_the_host_stops_a_chain(cores, tmp_path):
    """ARCH-055: STOP drops all that waits or arrives, and the running launch ends. The next entry
    then runs as always."""
    control, entry = Register.CONTROL.address, LaunchEntry(ADD, (1, 1), CHAIN + 16)
    steps = [("submit", LaunchEntry(AGAIN, (1, 1), CHAIN), entry, entry), ("refreshes", 1)]
    steps += [("read", Register.STATUS.address, 5), ("write", control, [Control.STOP]), ("wait",)]
    steps += [("read", Register.STATUS.address, 5), ("read", CHAIN + 8, 1), ("read", DATA + 64, 1)]
    steps += [("read", CHAIN + 8, 1), ("submit", entry), ("wait",)]
    steps += [("read", Register.STATUS.address, 5), ("write", control, [0]), ("submit", entry)]
    result, _ = both(steps, [], chain(1 << 30), tmp_path, cores, check=False)
    runs, stops, (left,), (sum_,), (later,), drops, ends, data = result.answers
    assert not result.faults and result.cycles == []
    assert runs[0] & Status.BUSY and runs[2] == 0
    assert not stops[0] & Status.BUSY and stops[1] == stops[2] == 3
    assert left == later and (1 << 30) - left > 20  # it ran, and does no more
    assert drops[1] == drops[2] == 4 and ends[1] == ends[2] == 5
    assert (data[16] - sum_) & 0xFFFFFFFF == 1  # only the entry after STOP was cleared


@needs_tools
def test_a_stop_at_any_time_starts_nothing_wrong(tmp_path):
    """ARCH-055, DEC-141: every launch that starts has its own words, at most one starts after STOP,
    an image that has lost a launch is not shown, and the next entry runs. And no launch that takes
    no entry keeps a word of the host from its place."""
    modules = ("isa_pkg", "core_pkg", "ram_1r1w", "shader/command_processor")
    printed = run_small_bench("command_processor_tb", tmp_path, *modules)
    numbers = re.findall(r"(\d+) (?:stops|wrong|images|lost)", printed)
    stops, wrong, images, lost = map(int, numbers)
    assert (stops, wrong, lost) == (800, 0, 0) and images > 20, printed


@needs_tools
def test_an_image_is_done_with_all_that_came_out_of_it(tmp_path):
    """ARCH-053, ARCH-054: the kernel of an image launches the ones that draw it. The display gets
    it behind the last one, and CYCLES and the counters have all of them."""
    layout = Layout(320, 240)
    source = """
    kernel(8, 8) void paint(global u32 image[ivec2(320, _)], u32 frame) {
        image[pixel] = (frame + 1) << 16 | u32(column) << 8 | u32(row);
    }
    """
    paint = CompiledKernel(Source("paint.pcc", source), "paint").program()
    root = parse(f"""
        LD.b32.const s0, [0]
        LD.b32.const s1, [4]
        MOVI s2, {CHAIN}
        MOVI s3, {launch_word(1, (40, 15))}
        LAUNCH [s3], s2
        ADD.u32 s5, s2, c_eight
        LAUNCH [s3], s5
        ST.b32.glob [s2], s0
        ST.b32.glob [s2 + 4], s1
        MOVI s4, {320 * 120 * 4}
        ADD.u32 s0, s0, s4
        ST.b32.glob [s2 + 8], s0
        ST.b32.glob [s2 + 12], s1
        EXIT
    """)
    kernels = [KernelDescriptor((8, 1), root.vgpr_count, const_base=layout.const, const_size=8)]
    place = {"entry_pc": len(root.words()), "const_size": 8}
    kernels.append(KernelDescriptor((8, 8), paint.vgpr_count, **place))
    steps = [("kernels", root.words() + paint.words(), kernels)]
    steps += [("write", Register.BUFFER_0.address, [*layout.buffers, 0, 0])]
    steps += [("image",), ("counts",), ("image",), ("counts",), ("display",)]
    steps += [("read", Register.WORKED.address, 1), ("read", Register.FRAME.address, 1)]
    result = shader_sim.run(steps, tmp_path, cores=2)
    assert not result.error and not result.faults, result.error
    column = [(x << 8 | y % 120) for y in range(240) for x in range(320)]
    for frame, image in enumerate(result.images, 1):
        assert image == [frame << 16 | pixel for pixel in column]
    assert result.display == shown(result.images[-1], 2)
    assert result.answers == [[sum(result.cycles)], [2]]
    for counts, cycles in zip(result.counts, result.cycles, strict=True):
        assert cycles > 320 * 240 / 8 and counts.events["stores"] == 4 + 320 * 240 // 8


@needs_tools
@pytest.mark.parametrize("version", SEARCHES)
@pytest.mark.parametrize("cores", [1, 2])
def test_bfs_without_the_host(cores, version, tmp_path):
    """ISS-073: the kernels find the depth of the search themselves, with two entries."""
    host = Host()
    entries, levels, visits = search.prepare(host)
    image, kernels = host.memory.image(), SEARCHES[version]()
    words, table_ = build(kernels)
    processor = host.work(kernels, entries)
    steps = [("kernels", words, table_), ("fill", host.memory.base, image)]
    steps += [("submit", *entries), ("wait",)]
    steps += [("save", at, 4 * bfs.NODES) for at in (levels, visits)]
    steps += [("read", Register.DONE.address, 2)]
    result = shader_sim.run(steps, tmp_path, cores=cores)
    assert not result.error and not result.faults, result.error
    wanted = bfs.reference()
    for name, data in zip(("levels", "visits"), result.saved, strict=True):
        assert np.frombuffer(data, np.uint32).tolist() == wanted[name].tolist()
    ((done, worked),) = result.answers
    assert done == processor.done == 2
    print(f"{version}, {cores} cores: {worked:,} cycles in {processor.launches} launches")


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


def test_the_host_names_the_kernel_that_was_refused():
    """ARCH-055: these two faults have no pc."""
    for cause, message in ((5, "launches kernel 7, which is not"), (6, "no room .* kernel 7: 32")):
        with pytest.raises(BoardError, match=f"entry 1: .*{message}"):
            failed = board([0], Status.FAULT | cause << 8 | 7 << 24)
            failed.submit(LaunchEntry(0, (1, 1), 0))
            failed.wait(1)


def test_stop_ends_all_entries():
    """ARCH-055: the host sees all of them as done, and can hand over more."""
    stopped = board([2])
    stopped.submit(LaunchEntry(0, (1, 1), 0), ShowEntry(0x1000))
    stopped.stop()
    assert stopped.done == 2
    control = Register.CONTROL.address
    assert stopped.port.sent[-2:] == [(control, [Control.STOP]), (control, [0])]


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


@pytest.mark.parametrize("how", ["load", "compute"])
def test_a_load_forgets_the_entries(how):
    """The hardware does, so the host must count from 0 too, and the old kernels are gone."""
    made = board([5, 1])
    made.layout = Layout(320, 240)
    made.submit(*[LaunchEntry(1, (1, 1), 0)] * 5)
    made.wait(5)
    if how == "load":
        made.load(SHADERS["gradient"])
    else:
        made.compute(parse("EXIT").words(), KernelDescriptor((8, 1), 0))
    with pytest.raises(ValueError, match="no kernel 1"):
        made.submit(LaunchEntry(1, (1, 1), 0))
    assert made.submit(ShowEntry(0x40)) == 1
    assert made.port.sent[-1] == (Register.SUBMITTED.address, [1])


def test_a_load_that_fails_leaves_no_kernels():
    made = board([])
    made.port.read = lambda count: b""
    with pytest.raises(BoardError):
        made.load_kernels(parse("EXIT").words(), [KernelDescriptor((8, 1), 0)])
    assert made.kernels == 0


def test_a_reset_written_directly_forgets_the_entries():
    made = board([5])
    made.submit(*[LaunchEntry(1, (1, 1), 0)] * 5)
    made.wait(5)
    made.set(Register.CONTROL, Control.RESET)
    assert (made.kernels, made.submitted, made.done) == (0, 0, 0)
    with pytest.raises(ValueError, match="nothing is loaded"):
        made.submit(ShowEntry(0x40))


def test_wait_finds_a_reset_from_outside():
    """Only if it looks before as many entries are done again."""
    made = board([5, 0])
    made.submit(*[LaunchEntry(1, (1, 1), 0)] * 5)
    made.wait(5)
    ticket = made.submit(LaunchEntry(1, (1, 1), 0))
    with pytest.raises(BoardError, match="not from here"):
        made.wait(ticket)
