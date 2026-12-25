"""Flat byte-addressed memory with a state per byte.

Global memory is one instance, where the host must allocate a buffer before anything can touch it
(SIM-011). Each workgroup's LDS is another.
"""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from sim.sanitizers import MemoryFault, PoisonError

UNMAPPED, POISON, VALID = 0, 1, 2
BUFFER_ALIGN = 64  # at least the coalescing line of every target
GUARD_BYTES = 64


@dataclass(frozen=True)
class Limit:
    """The array that a memory instruction belongs to. An access anywhere else is a mistake."""

    name: str
    start: int
    end: int
    element: int  # size in bytes
    at: str  # the place in the source

    def check(self, addresses: Sequence[int], size: int) -> None:
        for addr in addresses:
            if not self.start <= addr <= self.end - size:
                n = (addr - self.start) // self.element
                count = (self.end - self.start) // self.element
                raise MemoryFault(
                    f"{self.at}: element {n} of `{self.name}`, which has {count} elements"
                )


class Memory:
    """Little-endian memory covering `base` to `base + size`.

    The default base leaves address 0 unmapped, so null pointers fault.
    """

    def __init__(self, size: int = 1 << 20, base: int = 0x1000):
        if base < 0 or base + size > 1 << 32:
            raise ValueError("memory must fit in a 32-bit address space")
        self.base = base
        self._data = bytearray(size)
        self._state = bytearray(size)
        self._next = 0
        self._limits = "every buffer"
        self._buffers: list[tuple[int, int]] = []  # start and end of each, in their order

    @classmethod
    def lds(cls, size: int) -> "Memory":
        """A workgroup's private memory: `size` poisoned bytes from address 0 (ARCH-045)."""
        memory = cls(size, base=0)
        memory._state[:] = bytes([POISON]) * size
        memory._limits = f"the workgroup's {size} bytes of LDS"
        return memory

    def alloc(self, size: int, align: int = BUFFER_ALIGN) -> int:
        """Map a new buffer of poisoned bytes and return its address.

        An unmapped gap follows each buffer, so running off its end faults.
        """
        start = -(-(self.base + self._next) // align) * align - self.base
        if size <= 0 or start + size > len(self._data):
            raise ValueError(f"cannot allocate {size} bytes")
        self._state[start : start + size] = bytes([POISON]) * size
        self._next = start + size + GUARD_BYTES
        self._buffers.append((self.base + start, self.base + start + size))
        return self.base + start

    def buffer_end(self, addr: int) -> int | None:
        """Where the buffer around an address ends, or None if there is none."""
        n = bisect_right(self._buffers, addr, key=lambda b: b[0])
        return self._buffers[n - 1][1] if n and addr < self._buffers[n - 1][1] else None

    def _span(self, addr: int, size: int) -> slice:
        start = addr - self.base
        inside = 0 <= start and start + size <= len(self._data)
        if not inside or UNMAPPED in self._state[start : start + size]:
            raise MemoryFault(f"{size}-byte access at {addr:#010x} is outside {self._limits}")
        return slice(start, start + size)

    def write(self, addr: int, data: bytes) -> None:
        """Write bytes at any alignment, as the host does."""
        span = self._span(addr, len(data))
        self._data[span] = data
        self._state[span] = bytes([VALID]) * len(data)

    def read(self, addr: int, size: int) -> bytes:
        """Read initialized bytes at any alignment, as the host does."""
        span = self._span(addr, size)
        poisoned = self._state[span].find(POISON)
        if poisoned >= 0:
            raise PoisonError(f"read of uninitialized memory at {addr + poisoned:#010x}")
        return bytes(self._data[span])

    def peek(self, addr: int, size: int) -> bytes:
        """Read bytes for inspection. Uninitialized ones read as 0."""
        return bytes(self._data[self._span(addr, size)])

    def image(self) -> bytes:
        """All bytes from `base` to the last buffer, for a copy in hardware. A multiple of 64."""
        return bytes(self._data[: -(-self._next // 64) * 64])

    def mismatches(self, image: bytes) -> list[int]:
        """Addresses where such a copy differs. Bytes that no one has written may have any value."""
        ours = self._data[: len(image)]
        if ours == image:
            return []
        known = zip(ours, image, self._state, strict=False)
        return [n for n, (a, b, state) in enumerate(known, self.base) if state == VALID and a != b]

    def replace(self, image: bytes) -> None:
        """Take over the data of such a copy. Which bytes are initialized stays as it is."""
        self._data[: len(image)] = image

    def differences(self, other: "Memory") -> list[int]:
        """Addresses of the bytes that differ between two copies of one memory.

        A byte that only one copy has written differs, whatever its value.
        """
        if (self._data, self._state) == (other._data, other._state):
            return []
        ours, theirs = (zip(m._data, m._state, strict=True) for m in (self, other))
        pairs = enumerate(zip(ours, theirs, strict=True), self.base)
        return [addr for addr, (a, b) in pairs if a != b]

    def store(self, addr: int, size: int, value: int) -> None:
        """Write the low `size` bytes of a register, as `ST` does."""
        self._check_aligned(addr, size)
        self.write(addr, (value & (1 << 8 * size) - 1).to_bytes(size, "little"))

    def load(self, addr: int, size: int, signed: bool) -> int:
        """Read `size` bytes extended to an unsigned 32-bit word, as `LD` does."""
        self._check_aligned(addr, size)
        return int.from_bytes(self.read(addr, size), "little", signed=signed) & 0xFFFFFFFF

    def _check_aligned(self, addr: int, size: int) -> None:
        if addr % size:
            raise MemoryFault(f"{size}-byte access at {addr:#010x} is misaligned")
