"""LAUNCH and the command processor in the simulator (ISA-077, ARCH-053 to ARCH-055, SIM-018)."""

import numpy as np
import pytest

from host.board import BoardHost
from host.launch import Host
from host.snippets import arguments, constant
from host.table import TableKernel
from lang.kernel import CompiledKernel
from lang.source import Source
from programs.kernels import bfs, search
from programs.launch import differences
from sim.asm import C, Kernel, parse
from sim.command import ENTRIES, KERNELS, CommandProcessor, ShowEntry
from sim.core import KernelDescriptor, LaunchEntry, run
from sim.isa import IllegalInstruction, Instr, load
from sim.memory import Memory
from sim.sanitizers import LaunchFault, MemoryFault, PoisonError, SimError
from tools.trace.reader import Trace


def what(kernel: int, x: int, y: int = 1) -> int:
    """The sum that `LAUNCH` takes (ISA-077)."""
    return kernel | x << 8 | y << 20


def table(*sources: str) -> tuple[list[int], list[KernelDescriptor]]:
    """Kernels of 8 threads with one word of CONST, behind each other."""
    words, kernels = [], []
    for source in sources:
        program = parse(source)
        kernels.append(KernelDescriptor((8, 1), program.vgpr_count, (1, 1), len(words), 0, 0, 4))
        words += program.words()
    return words, kernels


def launching(*sums: int) -> str:
    """A kernel that launches these, with its own arguments."""
    lines = ["LD.b32.const s0, [0]", "MOVI s2, 0x1000"]
    lines += [line for n in sums for line in (f"MOVI s1, {n}", "LAUNCH [s1], s2")]
    return "\n".join([*lines, "EXIT"])


def entry(kernel: int, grid: tuple[int, int] = (1, 1)) -> LaunchEntry:
    return LaunchEntry(kernel, grid, 0x1000)


class Watched(CommandProcessor):
    """Notes which kernels ran, and with which grid."""

    def __init__(self, *sources: str, **options):
        self.memory = Memory()
        assert self.memory.alloc(4) == 0x1000
        self.memory.write(0x1000, bytes(4))
        self.ran: list[tuple[int, tuple[int, int]]] = []
        super().__init__(*table(*sources), self.memory, **options)
        plain = self.start

        def start(number, kernel, launch):
            self.ran.append((number, kernel.grid_dim))
            return plain(number, kernel, launch)

        self.start = start


# The instruction ----------------------------------------------------------------------------------


def test_the_sum_has_the_kernel_and_its_grid():
    """ISA-077: rs1, rs2 and the signed imm16 add up, and wrap."""
    found = []
    source = """
        MOVI s0, 0x00300200
        MOVI s1, 0x00000009
        MOVI s2, 0x00002340
        LAUNCH [s0 + s1 + -2], s2
        EXIT
    """
    kernel = KernelDescriptor((8, 1), 0)
    run(parse(source).words(), kernel, Memory(), launch=found.append)
    assert found == [LaunchEntry(7, (2, 3), 0x2340)]


def test_it_runs_once_for_each_warp_whatever_exec_is():
    """ISA-077: like other control instructions (ISA-043)."""
    found = []
    source = """
        MOVI s1, 0x00100100
        CMP.u32.ne p1, sr_zero, sr_zero
        SAVEXEC s0, p1
        LAUNCH [s1], sr_zero
        SETEXEC s0
        EXIT
    """
    run(parse(source).words(), KernelDescriptor((8, 2), 0), Memory(), launch=found.append)
    assert found == [LaunchEntry(0, (1, 1), 0)] * 2


@pytest.mark.parametrize("change", [{"rs1": 0}, {"rs3": 3}, {"pred": 1}, {"rd": 128}, {"rs2": 195}])
def test_illegal_forms(change):
    """Sources are uniform, there is no guard, and nothing comes back."""
    s0 = load().sgpr.start
    legal = {"rs1": s0, "rs2": s0, "rs3": s0, "imm": 5}
    load().encode(Instr("LAUNCH", **legal))
    with pytest.raises(IllegalInstruction):
        load().encode(Instr("LAUNCH", **legal | change))


def test_a_plain_launch_has_no_command_processor():
    with pytest.raises(LaunchFault, match=r"pc 3 `LAUNCH .*no command processor"):
        run(
            table(launching(what(0, 1)))[0],
            KernelDescriptor((8, 1), 0, const_base=0x1000, const_size=4),
            Watched("EXIT").memory,
        )


# Order --------------------------------------------------------------------------------------------


def test_launches_of_kernels_go_before_the_next_entry_of_the_host():
    """ARCH-054: an entry of the host is done when all that came out of it is done."""
    parent = launching(what(1, 2), what(2, 1))  # kernel 1 launches kernel 3
    processor = Watched(parent, launching(what(3, 1, 5)), "EXIT", "EXIT")
    parent_entry, last = LaunchEntry(0, (1, 1), 0x1000), LaunchEntry(2, (7, 1), 0x1000)
    assert processor.submit(parent_entry, ShowEntry(0x40), last, ShowEntry(0x80)) == 4
    processor.run()
    assert processor.ran == [
        (0, (1, 1)),
        (1, (2, 1)),
        (2, (1, 1)),  # before what kernel 1 has launched, in each of its two workgroups
        (3, (1, 5)),
        (3, (1, 5)),
        (2, (7, 1)),
    ]
    assert processor.shown == [0x40, 0x80]
    assert processor.done == 4 and processor.launches == 6


def test_an_image_waits_for_launches_of_kernels():
    shown = []
    processor = Watched(launching(what(1, 1)), "EXIT")
    plain = processor.start
    processor.start = lambda *a: (shown.append(list(processor.shown)), plain(*a))[1]
    processor.submit(LaunchEntry(0, (1, 1), 0x1000), ShowEntry(0x40))
    processor.run()
    assert shown == [[], []] and processor.shown == [0x40]


def test_a_grid_of_0_does_nothing():
    """ARCH-053: so a chain ends by itself. It also takes no place in a full queue."""
    empty = [what(1, 0), what(1, 1, 0)] * ENTRIES
    processor = Watched(launching(*empty), "EXIT")
    processor.submit(LaunchEntry(0, (1, 1), 0x1000), LaunchEntry(1, (0, 1), 0x1000))
    processor.run()
    assert processor.ran == [(0, (1, 1))] and processor.done == 2


def test_arguments_may_be_written_after_the_launch():
    """ARCH-054: the new launch starts when its parent has ended."""
    host = Host()
    out, given = host.alloc(8), host.alloc(1)
    source = Source("child.pcc", "kernel void child(global u32 out[]) { out[thread] = 7; }")
    parent = Kernel()
    s_given, s_out = arguments(parent, 2)
    parent.LAUNCH(constant(parent, what(1, 1)), C.sr_zero, 0, s_given)
    parent.ST.b32.glob(s_given, C.sr_zero, 0, s_out)
    parent.EXIT()
    kernels = [
        TableKernel(parent, (8, 1), 2),
        TableKernel(CompiledKernel(source, "child"), (8, 1), 1),
    ]
    host.check_arrays = True
    host.work(kernels, [LaunchEntry(0, (1, 1), host.upload([given, out]))])
    assert host.download(out, 8).tolist() == [7] * 8


def test_arrays_are_checked_for_a_kernel_behind_another():
    """SIM-011: the limits of an array belong to its instruction, wherever the kernel is."""
    host = Host()
    host.check_arrays = True
    out = host.alloc(16)
    text = "kernel void child(global u32 out[8], i32 at) { out[thread + at] = 7; }"
    kernels = [
        TableKernel(step_kernel(), (8, 1), 4),
        TableKernel(CompiledKernel(Source("child.pcc", text), "child"), (8, 1), 2),
    ]
    host.work(kernels, [LaunchEntry(1, (1, 1), host.upload([out, 0]))])
    with pytest.raises(MemoryFault, match="`out`"):
        host.work(kernels, [LaunchEntry(1, (1, 1), host.upload([out, 1]))])


# Faults and limits --------------------------------------------------------------------------------


def test_a_full_queue_is_a_fault():
    """ARCH-055, DEC-135: LAUNCH never waits, because the queue empties only after this launch."""
    fits = Watched(launching(*[what(1, 1)] * ENTRIES), "EXIT")
    fits.submit(LaunchEntry(0, (1, 1), 0x1000))
    fits.run()
    assert fits.launches == 1 + ENTRIES
    full = Watched(launching(*[what(1, 1)] * (ENTRIES + 1)), "EXIT")
    full.submit(LaunchEntry(0, (1, 1), 0x1000))
    with pytest.raises(LaunchFault, match=r"warp 0 pc 67 `LAUNCH .*no room .* kernel 1: 32"):
        full.run()
    assert full.done == 0  # so the entry at fault is the one after the last that is done


@pytest.mark.parametrize("grid", [0, 1])
def test_a_kernel_that_is_not_in_the_table(grid):
    processor = Watched(launching(what(2, grid)), "EXIT")
    processor.submit(LaunchEntry(0, (1, 1), 0x1000))
    with pytest.raises(LaunchFault, match="there is no kernel 2"):
        processor.run()


def test_arguments_at_an_odd_address():
    """ARCH-042: the core finds this."""
    source = "MOVI s1, 0x100101\nLAUNCH [s1], c_two\nEXIT"
    with pytest.raises(MemoryFault, match="const_base 0x00000002 is not a multiple of 4"):
        run(parse(source).words(), KernelDescriptor((8, 1), 0), Memory(), launch=print)


def test_a_poisoned_register():
    with pytest.raises(PoisonError):
        run(parse("LAUNCH [s1], s2\nEXIT").words(), KernelDescriptor((8, 1), 0), Memory())


def test_kernels_that_launch_each_other_for_ever():
    """SIM-018: hardware would go on until the host stops it."""
    processor = Watched(launching(what(0, 1)), launch_budget=50)
    processor.submit(LaunchEntry(0, (1, 1), 0x1000))
    with pytest.raises(LaunchFault, match="not empty after 50 launches"):
        processor.run()


def test_what_the_host_may_hand_over():
    """TGT-002, ARCH-053: the host checks its entries and the table."""
    processor = Watched("EXIT")
    with pytest.raises(ValueError, match="no kernel 1"):
        processor.submit(LaunchEntry(1, (1, 1), 0x1000))
    with pytest.raises(ValueError, match="0 to 4095 workgroups"):
        processor.submit(LaunchEntry(0, (4096, 1), 0x1000))
    with pytest.raises(ValueError, match="multiple of 4"):
        processor.submit(LaunchEntry(0, (1, 1), 0x1002))
    processor.submit(*[ShowEntry(0)] * ENTRIES)
    with pytest.raises(ValueError, match="32 entries"):
        processor.submit(ShowEntry(0))
    processor.run()
    processor.submit(ShowEntry(0))
    words, (kernel,) = table("EXIT")
    with pytest.raises(ValueError, match="room for 32 kernels, not 33"):
        CommandProcessor(words, [kernel] * (KERNELS + 1), Memory())
    with pytest.raises(ValueError, match="kernel 1: a workgroup"):
        CommandProcessor(words, [kernel, KernelDescriptor((8, 9), 0)], Memory())


# A search that needs no host ----------------------------------------------------------------------

EXPAND, STEP = 0, 1
COUNT, LEVEL = 28, 32  # bytes, in the arguments of `expand`


def step_kernel() -> Kernel:
    """Launches the next level, and itself after it. One warp, all of whose lanes agree."""
    k = Kernel()
    s_tail, s_this, s_next, s_next_step = arguments(k, 4)
    count, level, grid = k.sreg("u32"), k.sreg("u32"), k.sreg("u32")
    k.LD.b32.glob(count, s_tail, C.sr_zero, 0)
    k.BRA.z(count, "done")
    k.LD.b32.glob(level, s_this, C.sr_zero, LEVEL)
    k.ADD.u32(level, level, C.c_one)
    k.ST.b32.glob(s_next, C.sr_zero, LEVEL, level)
    k.ST.b32.glob(s_next, C.sr_zero, COUNT, count)
    k.ST.b32.glob(s_tail, C.sr_zero, 0, C.sr_zero)
    k.ADD.u32(grid, count, bfs.THREADS - 1)
    k.SHR.u32(grid, grid, 5)
    k.SHL.u32(grid, grid, 8)
    k.LAUNCH(grid, constant(k, 1 << 20), EXPAND, s_next)
    k.LAUNCH(constant(k, what(STEP, 1)), C.sr_zero, 0, s_next_step)
    k.label("done")
    k.EXIT()
    return k


def by_hand() -> list[TableKernel]:
    return [
        TableKernel(bfs.expand_kernel(), (bfs.THREADS, 1), 9),
        TableKernel(step_kernel(), (8, 1), 4),
    ]


SEARCHES = {"by_hand": by_hand, "compiled": search.table}


@pytest.mark.parametrize("version", SEARCHES)
@pytest.mark.parametrize("seed", [None, 1, 2])
def test_bfs_without_the_host(seed, version, tmp_path):
    """ISS-073: two entries of the host, and the kernels find the depth of the search themselves."""
    host = Host(seed=seed, trace=tmp_path / "bfs", profile=True)
    entries, levels, visits = search.prepare(host)
    processor = host.work(SEARCHES[version](), entries)
    wanted = bfs.reference()
    assert host.download(levels, bfs.NODES).tolist() == wanted["levels"].tolist()
    assert host.download(visits, bfs.NODES).tolist() == wanted["visits"].tolist()
    assert processor.done == 2
    assert processor.launches == len(host.launches) == 2 * len(wanted["sizes"])
    launched = [r["launch"] for r in Trace(host.traces[1]) if "launch" in r]
    assert [entry["kernel"] for entry in launched] == [EXPAND, STEP]  # SIM-007
    assert launched[0]["grid_dim"] == [-(-int(wanted["sizes"][1]) // bfs.THREADS), 1]


class SimulatedBoard:
    """What `BoardHost` needs of a board."""

    def load_kernels(self, words, kernels):
        self.table, self.memory = (words, kernels), None

    def write(self, address, words):
        self.memory = Memory(size=4 * len(words) + 64)
        assert self.memory.alloc(4 * len(words)) == address
        self.memory.write(address, np.array(words, np.uint32).tobytes())

    def submit(self, *entries):
        self.processor = CommandProcessor(*self.table, self.memory)
        self.processor.submit(*entries)
        return len(entries)

    def wait(self, number):
        self.processor.run()
        assert self.processor.done == number
        self.worked = 100 * self.processor.launches

    def read(self, address, count):
        return np.frombuffer(self.memory.read(address, 4 * count), np.uint32).tolist()


def test_the_host_of_the_board():
    """It hands over the memory, the table and the entries once, and takes the memory back."""
    host = BoardHost(SimulatedBoard())
    assert not differences(search.run(host), search.reference())
    assert host.cycles == 100 * 2 * len(bfs.reference()["sizes"])


@pytest.mark.parametrize("last", ["LAUNCH", "poison"])
def test_nothing_starts_after_a_fault(last):
    """ARCH-055, whatever the fault was."""
    parent = launching(what(1, 2), *([what(9, 1)] if last == "LAUNCH" else []))
    if last == "poison":
        parent = parent.replace("EXIT", "ADD.u32 s9, s8, s8\nEXIT")
    p = Watched(parent, "EXIT", "EXIT")
    p.submit(entry(2), entry(0), entry(2), ShowEntry(0x40))
    with pytest.raises(SimError):
        p.run()
    for _ in range(2):
        with pytest.raises(LaunchFault):
            p.run()
    assert p.ran == [(2, (1, 1)), (0, (1, 1))] and p.done == 1 and not p.shown


def test_all_or_no_entries_are_taken():
    p = Watched("EXIT")
    for wrong in ([entry(0), entry(3)], [ShowEntry(0)] * (ENTRIES + 1)):
        with pytest.raises(ValueError):
            p.submit(*wrong)
        assert p.submitted == 0 and not p.host


def test_the_budget_is_for_each_entry_of_the_host():
    p = Watched(launching(what(1, 1), what(1, 1)), "EXIT", launch_budget=3)
    for _ in range(5):
        p.submit(entry(0), entry(1))
        p.run()
    assert p.launches == 20 and p.done == 10
