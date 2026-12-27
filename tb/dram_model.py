"""Global memory as the core sees it: a bus with latency in front of a copy of the host's buffers.

Requests and responses each use a valid/ready handshake. A request moves one bus word. Every request
gets one response, in the order of the requests, and that of a write only says that it is done.
That is the bus of the core (DEC-078).
"""

import copy
import random
from collections import deque
from dataclasses import dataclass

from sim.memory import Memory
from sim.sanitizers import MemoryFault, PoisonError
from sim.target import Target


class BusError(Exception):
    """The core used the bus in a way that no correct core does."""


@dataclass(frozen=True)
class Request:
    write: bool
    addr: int
    data: int = 0
    strobe: int = 0
    launch: bool = False  # for the command processor (ISA-077), and answered like a write


class DramModel:
    """Call `clock` once per cycle with what crossed the bus at that clock edge.

    `latency` is the range of cycles from a request to its response, at least 1. `stall` is the
    probability that the model accepts no request in a cycle. Bytes without a value read as random
    ones, so that a core that uses them is found.
    """

    def __init__(
        self,
        memory: Memory,
        target: Target,
        latency: tuple[int, int] = (1, 1),
        stall: float = 0.0,
        seed: int = 0,
        depth: int = 8,
    ):
        if not 1 <= latency[0] <= latency[1] or not 0 <= stall < 1:
            raise ValueError("latency must be a range from 1, and stall must be in 0 to 1")
        self.memory = copy.deepcopy(memory)
        self.bus_bytes = target.mem_bus_width // 8
        self.line_bytes = target.coalesce_line_bytes
        self.latency, self.stall, self.depth = latency, stall, depth
        self._rng = random.Random(seed)
        self._cycle = 0
        self._waiting: deque[tuple[int, int]] = deque()  # (cycle, data)
        self.ready = True
        self.launches: list[tuple[int, int]] = []  # const_base, and the kernel with its grid

    @property
    def response(self) -> int | None:
        """Data of the response offered in this cycle, if there is one."""
        if self._waiting and self._waiting[0][0] <= self._cycle:
            return self._waiting[0][1]
        return None

    @property
    def idle(self) -> bool:
        return not self._waiting

    def clock(self, request: Request | None, response_taken: bool) -> None:
        """`request` was accepted at this clock edge, and the core took the response or not."""
        if response_taken:
            self._waiting.popleft()
        if request:
            data = self._access(request)
            self._waiting.append((self._cycle + self._rng.randint(*self.latency), data))
        self._cycle += 1
        self.ready = len(self._waiting) < self.depth and self._rng.random() >= self.stall

    def _access(self, r: Request) -> int:
        if r.addr % self.bus_bytes:
            raise BusError(f"bus address {r.addr:#010x} is not a multiple of {self.bus_bytes}")
        if r.launch:
            if not r.write:
                raise BusError("a LAUNCH must be a write")
            place = (r.strobe & -r.strobe).bit_length() - 1  # the word on a wide bus
            self.launches.append((r.addr + place, r.data))
            return self._rng.getrandbits(8 * self.bus_bytes)
        if not r.write:
            return self._read_word(r.addr)
        for n in range(self.bus_bytes):
            if r.strobe >> n & 1:
                try:
                    self.memory.write(r.addr + n, bytes([r.data >> 8 * n & 0xFF]))
                except MemoryFault as e:
                    raise BusError(f"bus write: {e}") from e
        return self._rng.getrandbits(8 * self.bus_bytes)

    def _read_word(self, addr: int) -> int:
        """A word may lie outside all buffers if its line does not: the core may fetch lines."""
        start = addr - addr % self.line_bytes
        if not any(self._is_mapped(byte) for byte in range(start, start + self.line_bytes)):
            raise BusError(f"bus read at {addr:#010x}: no buffer shares this line")
        word = 0
        for n in range(self.bus_bytes):
            try:
                byte = self.memory.read(addr + n, 1)[0]
            except (MemoryFault, PoisonError):
                byte = self._rng.getrandbits(8)
            word |= byte << 8 * n
        return word

    def _is_mapped(self, addr: int) -> bool:
        try:
            self.memory.peek(addr, 1)
        except MemoryFault:
            return False
        return True
