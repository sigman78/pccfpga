"""The command processor: decides which launch is next (ARCH-053 to ARCH-055).

The host and running kernels hand it entries. It starts one launch at a time:

    processor = CommandProcessor(words, table, memory)
    processor.submit(LaunchEntry(0, (4, 1), arguments), ShowEntry(framebuffer))
    processor.run()

A launch of a kernel goes before the next entry of the host. So an entry of the host is done when
everything that came out of it is done. In the simulator, the host does nothing while this runs.
"""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from sim.core import Core, KernelDescriptor, LaunchEntry
from sim.memory import Memory
from sim.sanitizers import Counters, LaunchFault
from sim.target import DEFAULT_TARGET, Target

KERNELS = 32  # in the table
LONGEST = 4095  # workgroups on each side of a grid, because LAUNCH has 12 bits for it
ENTRIES = 32  # that can wait, in each of the two queues


@dataclass(frozen=True)
class ShowEntry:
    """Hands an image in memory to the display. Only the host has these."""

    address: int


Entry = LaunchEntry | ShowEntry
# Runs one launch to its end. It gives the entries of the kernel to the function.
Start = Callable[[int, KernelDescriptor, Callable[[LaunchEntry], None]], Counters]


def check_entry(entry: Entry, kernels: int) -> None:
    """What the host has to check, because the hardware does not. `kernels` are in the table."""
    if isinstance(entry, ShowEntry):
        if entry.address % 4:
            raise ValueError("the address of an image must be a multiple of 4")
        return
    if not 0 <= entry.kernel < kernels:
        raise ValueError(f"there is no kernel {entry.kernel} in the table")
    if not all(0 <= side <= LONGEST for side in entry.grid_dim):
        raise ValueError(f"each side of a grid has 0 to {LONGEST} workgroups")
    if entry.const_base % 4:
        raise ValueError("const_base must be a multiple of 4")


class CommandProcessor:
    """Both queues, and the table of kernels that are in the program memory together.

    `table` has a descriptor for each kernel. Its grid and `const_base` do not count, because every
    launch brings its own. `start` runs a launch in place of a plain `Core`, for hosts that also
    trace it. `launch_budget` limits what may come out of one entry of the host, because kernels may
    launch each other for ever. After a fault, only a new command processor helps.
    """

    def __init__(
        self,
        words: list[int],
        table: Sequence[KernelDescriptor],
        memory: Memory,
        *,
        target: str | Target = DEFAULT_TARGET,
        seed: int | None = None,
        start: Start | None = None,
        launch_budget: int = 10_000,
    ):
        if len(table) > KERNELS:
            raise ValueError(f"the table has room for {KERNELS} kernels, not {len(table)}")
        self.words, self.memory, self.target, self.seed = words, memory, target, seed
        self.table = [replace(kernel, grid_dim=(1, 1), const_base=0) for kernel in table]
        for number, kernel in enumerate(self.table):
            try:
                Core(words, kernel, memory, target=target)  # refuses what does not fit (TGT-002)
            except ValueError as e:
                raise ValueError(f"kernel {number}: {e}") from e
        self.start = start or self._run_core
        self.launch_budget = launch_budget
        self.host: deque[Entry] = deque()
        self.kernels: deque[LaunchEntry] = deque()
        self.submitted = self.done = 0  # entries of the host
        self.launches = 0  # that were started, whoever asked for them
        self.fault: BaseException | None = None  # what ended all work (ARCH-055)
        self.shown: list[int] = []  # addresses of the images, in order

    def _run_core(
        self, number: int, kernel: KernelDescriptor, launch: Callable[[LaunchEntry], None]
    ) -> Counters:
        options = {"target": self.target, "seed": self.seed, "launch": launch}
        return Core(self.words, kernel, self.memory, **options).run()

    def submit(self, *entries: Entry) -> int:
        """Hand over entries of the host, in their order. Returns `submitted`.

        An entry is done when `done` has reached the number that this returned for it.
        """
        if self.submitted - self.done + len(entries) > ENTRIES:
            raise ValueError(f"the host has room for {ENTRIES} entries that are not done")
        for entry in entries:
            check_entry(entry, len(self.table))
        self.host += entries
        self.submitted += len(entries)
        return self.submitted

    def launch(self, entry: LaunchEntry) -> None:
        """Take a `LAUNCH` of a running kernel. It never waits, so a full queue is a fault."""
        if entry.kernel >= len(self.table):
            raise LaunchFault(f"there is no kernel {entry.kernel} in the table")
        if 0 in entry.grid_dim:
            return  # it takes no place in the queue
        if len(self.kernels) >= ENTRIES:
            raise LaunchFault(
                f"no room for a launch of kernel {entry.kernel}: {ENTRIES} launches of kernels wait"
            )
        self.kernels.append(entry)

    def run(self) -> None:
        """Work until both queues are empty. After a fault, nothing starts any more."""
        if self.fault:
            raise LaunchFault(f"nothing starts after a fault: {self.fault}") from self.fault
        try:
            self._work()
        except BaseException as e:
            self.fault = e
            raise

    def _work(self) -> None:
        while self.host:
            budget = self.launches + self.launch_budget
            entry = self.host.popleft()
            if isinstance(entry, ShowEntry):
                self.shown.append(entry.address)
            else:
                self._begin(entry, budget)
                while self.kernels:
                    self._begin(self.kernels.popleft(), budget)
            self.done += 1

    def _begin(self, entry: LaunchEntry, budget: int) -> None:
        if 0 in entry.grid_dim:
            return
        if self.launches >= budget:
            raise LaunchFault(f"the queues are not empty after {self.launch_budget} launches")
        self.launches += 1
        kernel = replace(
            self.table[entry.kernel], grid_dim=entry.grid_dim, const_base=entry.const_base
        )
        self.start(entry.kernel, kernel, self.launch)
