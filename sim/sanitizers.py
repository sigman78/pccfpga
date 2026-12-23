"""Simulator faults, race detector, profiling counters and commit trace.

Poison and register-window checks live with the state they guard, in sim/core.py and sim/memory.py.
"""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TextIO

LINE_BYTES = 64


class SimError(Exception):
    """A program error that the simulator detected. The message says where."""


class PoisonError(SimError):
    """Read of a register, predicate or memory byte that was never written (SIM-002)."""


class MemoryFault(SimError):
    """Misaligned access, or access outside the mapped buffers (ARCH-042)."""


class RegisterFault(SimError):
    """vGPR index outside the warp's window (ARCH-023)."""


class ControlFault(SimError):
    """Bad PC, EXIT with inactive lanes, or exhausted step budget (SIM-003)."""


class RaceError(SimError):
    """Unordered conflicting memory accesses (SIM-005)."""


@dataclass
class _Access:
    epoch: int
    writer: int | None
    readers: set[int]


class RaceDetector:
    """Finds conflicting accesses by different warps of one workgroup in one barrier epoch.

    Two accesses to a byte conflict if they come from different warps and at least one is a write.
    """

    def __init__(self) -> None:
        self.epoch = 0
        self._bytes: dict[int, _Access] = {}

    def access(self, warp: int, addr: int, size: int, write: bool) -> None:
        for byte in range(addr, addr + size):
            seen = self._bytes.get(byte)
            if seen is None or seen.epoch != self.epoch:
                seen = self._bytes[byte] = _Access(self.epoch, None, set())
            others = {seen.writer} - {None, warp}
            if write:
                others |= seen.readers - {warp}
            if others:
                verb = "write to" if write else "read of"
                raise RaceError(
                    f"{verb} {byte:#010x} conflicts with warp {min(others)} of the same workgroup; "
                    f"no BAR orders them"
                )
            if write:
                seen.writer = warp
            else:
                seen.readers.add(warp)


def check_store_conflicts(stores: Iterable[tuple[int, int, int]]) -> None:
    """Reject one ST whose lanes write different values to one address.

    `stores` holds (lane, address, value). Accesses are aligned and equally sized, so two of them
    overlap only if their addresses are equal.
    """
    first: dict[int, tuple[int, int]] = {}
    for lane, addr, value in stores:
        other, previous = first.setdefault(addr, (lane, value))
        if previous != value:
            raise RaceError(
                f"lanes {other} and {lane} store {previous:#x} and {value:#x} to {addr:#010x}"
            )


@dataclass
class Counters:
    """Profiling totals (SIM-006)."""

    warp_size: int
    instructions: int = 0
    vector_instructions: int = 0
    active_lanes: int = 0
    global_instructions: int = 0
    global_accesses: int = 0
    global_lines: int = 0

    def vector(self, exec_mask: int) -> None:
        self.vector_instructions += 1
        self.active_lanes += exec_mask.bit_count()

    def global_access(self, addresses: list[int]) -> None:
        """Count one LD or ST that touches `addresses`, one per lane."""
        self.global_instructions += 1
        self.global_accesses += len(addresses)
        self.global_lines += len({addr // LINE_BYTES for addr in addresses})

    @property
    def lane_utilization(self) -> float:
        """Mean popcount(EXEC) / warp size over vector instructions."""
        slots = self.vector_instructions * self.warp_size
        return self.active_lanes / slots if slots else 0.0

    @property
    def lines_per_access(self) -> float:
        """Mean number of 64-byte lines per global LD or ST. Lower is better."""
        return self.global_lines / self.global_instructions if self.global_instructions else 0.0


TraceSink = Callable[[dict], None]


def jsonl_sink(file: TextIO) -> TraceSink:
    """Write each trace record as one line of JSON (SIM-007)."""

    def write(record: dict) -> None:
        file.write(json.dumps(record, separators=(",", ":")) + "\n")

    return write
