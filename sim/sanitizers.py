"""Simulator faults, race detector, profiling counters and commit trace.

Poison and register-window checks live with the state they guard, in sim/core.py and sim/memory.py.
"""

import gzip
import json
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TextIO

from sim.target import Target


class SimError(Exception):
    """A program error that the simulator detected. The message says where."""


class PoisonError(SimError):
    """Read of a register, predicate or memory byte that was never written (SIM-002)."""


class MemoryFault(SimError):
    """Misaligned access, or access outside the mapped buffers (ARCH-042)."""


class RegisterFault(SimError):
    """vGPR index outside the warp's window (ARCH-023)."""


class ControlFault(SimError):
    """Bad PC, EXEC mask or barrier use, or an exhausted step budget (SIM-003)."""


class LaunchFault(SimError):
    """A `LAUNCH` that the command processor cannot take (ARCH-055)."""


class RaceError(SimError):
    """Unordered conflicting memory accesses (SIM-005)."""


READ, WRITE, ATOMIC = "read", "write", "atomic add"
CONFLICTS = {READ: (WRITE, ATOMIC), WRITE: (READ, WRITE, ATOMIC), ATOMIC: (READ, WRITE)}

GroupId = tuple[int, int]


class _ByteHistory:
    """Who touched one byte, and how."""

    def __init__(self) -> None:
        # Workgroups per access kind since launch. Keeping two always leaves one that is not the
        # caller.
        self.groups: dict[str, set[GroupId]] = {}
        # Per workgroup: the epoch of its latest accesses, and the warps that made them.
        self.warps: dict[GroupId, tuple[int, dict[str, set[int]]]] = {}


class RaceDetector:
    """Finds unordered conflicting accesses in one address space (SIM-005).

    Warps of one workgroup conflict only within a barrier epoch. Workgroups are never ordered during
    a launch, so conflicts between them ignore epochs. Global memory uses one detector per launch.
    Each workgroup's LDS has its own, which can therefore never see another workgroup.
    """

    def __init__(self) -> None:
        self._bytes: dict[int, _ByteHistory] = {}

    def access(
        self, group: GroupId, epoch: int, warp: int, addr: int, size: int, kind: str
    ) -> None:
        for byte in range(addr, addr + size):
            history = self._bytes.setdefault(byte, _ByteHistory())
            last_epoch, warps = history.warps.get(group, (epoch, {}))
            if last_epoch != epoch:
                warps = {}
            for other in CONFLICTS[kind]:
                if rivals := warps.get(other, set()) - {warp}:
                    raise RaceError(
                        f"{kind} at {byte:#010x} conflicts with a {other} by warp {min(rivals)} "
                        f"of the same workgroup; no BAR orders them"
                    )
                if rivals := history.groups.get(other, set()) - {group}:
                    raise RaceError(
                        f"{kind} at {byte:#010x} conflicts with a {other} by workgroup "
                        f"{min(rivals)}; nothing orders workgroups within a launch"
                    )
            warps.setdefault(kind, set()).add(warp)
            history.warps[group] = (epoch, warps)
            groups = history.groups.setdefault(kind, set())
            if len(groups) < 2:
                groups.add(group)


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
    """Profiling totals for one target (SIM-006). They never influence execution."""

    target: Target
    instructions: int = 0
    vector_instructions: int = 0
    active_lanes: int = 0
    global_instructions: int = 0
    global_accesses: int = 0
    global_lines: int = 0
    lds_instructions: int = 0
    lds_accesses: int = 0
    lds_bank_conflicts: int = 0
    # The same events as in the performance counters of the hardware (shader/counters.py)
    loads: int = 0
    stores: int = 0
    atomics: int = 0
    lanes: int = 0  # that accessed any memory

    def add(self, other: "Counters") -> None:
        """Count another launch as well."""
        for each in fields(self):
            if each.name != "target":
                total = getattr(self, each.name) + getattr(other, each.name)
                setattr(self, each.name, total)

    def access(self, name: str, lanes: int) -> None:
        """Count one instruction that accesses memory, of any address space."""
        self.loads += name == "LD"
        self.stores += name == "ST"
        self.atomics += name == "ATOM_ADD"
        self.lanes += lanes

    def vector(self, exec_mask: int) -> None:
        self.vector_instructions += 1
        self.active_lanes += exec_mask.bit_count()

    def global_access(self, addresses: list[int]) -> None:
        """Count one GLOB instruction that touches `addresses`, one per lane."""
        self.global_instructions += 1
        self.global_accesses += len(addresses)
        self.global_lines += len({addr // self.target.coalesce_line_bytes for addr in addresses})

    def lds_access(self, addresses: dict[int, int], atomic: bool) -> None:
        """Count one LDS instruction with an address per active lane.

        Lanes in one beat conflict when they need the same bank (DEC-051). Lanes that share a word
        need it once, except for atomics.
        """
        self.lds_instructions += 1
        self.lds_accesses += len(addresses)
        beats: dict[int, list[int]] = {}
        for lane, addr in addresses.items():
            beats.setdefault(lane // self.target.phys_lanes, []).append(addr >> 2)
        for words in beats.values():
            banks = Counter(w % self.target.lds_banks for w in (words if atomic else set(words)))
            self.lds_bank_conflicts += sum(n - 1 for n in banks.values())

    @property
    def lane_utilization(self) -> float:
        """Mean popcount(EXEC) / warp size over vector instructions."""
        slots = self.vector_instructions * self.target.warp_size
        return self.active_lanes / slots if slots else 0.0

    @property
    def lines_per_access(self) -> float:
        """Mean number of coalescing lines per GLOB instruction. Lower is better."""
        return self.global_lines / self.global_instructions if self.global_instructions else 0.0


TraceSink = Callable[[dict], None]


def open_trace(path: Path, mode: str) -> TextIO:
    """Open a trace file as text. A name ending in .gz is compressed."""
    opener = gzip.open if path.suffix == ".gz" else open
    return opener(path, mode + "t", encoding="utf-8", newline="\n")


def jsonl_sink(file: TextIO) -> TraceSink:
    """Write each trace record as one line of JSON (SIM-007)."""

    def write(record: dict) -> None:
        file.write(json.dumps(record, separators=(",", ":")) + "\n")

    return write
