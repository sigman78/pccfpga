"""Functional SIMT warp interpreter for Stage 0.

Each step runs one whole instruction of one warp, across all of its lanes. There is no timing.

    memory = Memory()
    buffer = memory.alloc(256)
    counters = run(words, KernelDescriptor(block_dim=(8, 1), vgpr_count=4), memory)

Command line: python -m sim.core kernel.hex --block 8 1 --vgprs 4 --buffer in.bin --dump out.bin
"""

import argparse
import random
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from sim.disasm import format_instr, pred_name
from sim.isa import IllegalInstruction, Instr, load
from sim.memory import Memory
from sim.sanitizers import (
    ControlFault,
    Counters,
    PoisonError,
    RaceDetector,
    RegisterFault,
    SimError,
    TraceSink,
    check_store_conflicts,
    jsonl_sink,
)

IMPLEMENTED_STAGE = 0
WORD = 0xFFFFFFFF
MAX_WARPS_PER_GROUP = 8  # ARCH-010
MAX_LDS_BYTES = 16384  # ARCH-006


@dataclass(frozen=True)
class Config:
    """Hardware parameters (ARCH-001 to ARCH-003, ARCH-008)."""

    warp_size: int = 8
    max_warps: int = 8
    vgpr_pool: int = 1024


@dataclass(frozen=True)
class KernelDescriptor:
    """Kernel descriptor (ARCH-050)."""

    block_dim: tuple[int, int]
    vgpr_count: int
    grid_dim: tuple[int, int] = (1, 1)
    entry_pc: int = 0
    lds_bytes: int = 0
    const_base: int = 0
    const_size: int = 0


@dataclass
class Workgroup:
    id: tuple[int, int]
    races: RaceDetector = field(default_factory=RaceDetector)


@dataclass
class Warp:
    """Architectural state of one resident warp. None marks a value never written (SIM-002)."""

    slot: int
    group: Workgroup
    index: int  # sr_warp_id
    pc: int
    vgpr_base: int
    launch_mask: int
    exec: int
    sgprs: list[int | None]
    preds: list[list[bool | None]]  # [predicate][lane]
    issued: int = 0
    done: bool = False


def _signed(x: int) -> int:
    return x - (1 << 32) if x >> 31 else x


# Results are truncated to 32 bits by the caller. `signed` is true for every type except u32.
ALU: dict[str, Callable[[int, int, bool], int]] = {
    "ADD": lambda a, b, signed: a + b,
    "SUB": lambda a, b, signed: a - b,
    "MUL": lambda a, b, signed: a * b,
    "AND": lambda a, b, signed: a & b,
    "OR": lambda a, b, signed: a | b,
    "XOR": lambda a, b, signed: a ^ b,
    "SHL": lambda a, b, signed: a << (b & 31),
    "SHR": lambda a, b, signed: (_signed(a) if signed else a) >> (b & 31),
}


class Core:
    """One core running one kernel launch.

    `seed` selects random ready-warp scheduling; None is round-robin (SIM-004). `clock` supplies
    `sr_clock` values, so a co-simulation harness can inject them (SIM-008). By default it counts
    the instructions issued. `step_budget` limits the instructions of each warp.
    """

    def __init__(
        self,
        words: list[int],
        kernel: KernelDescriptor,
        memory: Memory,
        *,
        stage: int = IMPLEMENTED_STAGE,
        config: Config | None = None,
        seed: int | None = None,
        step_budget: int = 100_000,
        trace: TraceSink | None = None,
        clock: Callable[[], int] | None = None,
        core_id: int = 0,
    ):
        if not 0 <= stage <= IMPLEMENTED_STAGE:
            raise ValueError(f"stage {stage} is not implemented; the limit is {IMPLEMENTED_STAGE}")
        self.isa = load()
        self.words, self.kernel, self.memory = words, kernel, memory
        self.stage, self.step_budget = stage, step_budget
        self.config = config or Config()
        self.trace, self.core_id = trace, core_id
        self.counters = Counters(self.config.warp_size)
        self.clock = clock or (lambda: self.counters.instructions)
        self._rng = random.Random(seed) if seed is not None else None
        self._check_kernel()

        lanes = self.config.warp_size
        self.vgprs: list[list[int | None]] = [[None] * self.config.vgpr_pool for _ in range(lanes)]
        slots = self.config.max_warps
        if kernel.vgpr_count:
            slots = min(slots, self.config.vgpr_pool // kernel.vgpr_count)
        if self.warps_per_group > slots:
            raise ValueError(f"a workgroup needs {self.warps_per_group} warps, but {slots} fit")
        self._free_slots = list(range(slots))
        gx, gy = kernel.grid_dim
        self._waiting = deque(Workgroup((x, y)) for y in range(gy) for x in range(gx))
        self._ready: deque[Warp] = deque()

    def _check_kernel(self) -> None:
        k, lanes = self.kernel, self.config.warp_size
        if min(*k.block_dim, *k.grid_dim) < 1:
            raise ValueError("block_dim and grid_dim must be positive")
        threads = k.block_dim[0] * k.block_dim[1]
        if threads % lanes:
            raise ValueError(f"block_dim must hold a multiple of {lanes} threads")
        self.warps_per_group = threads // lanes
        if self.warps_per_group > MAX_WARPS_PER_GROUP:
            raise ValueError(f"a workgroup is limited to {MAX_WARPS_PER_GROUP} warps")
        if not 0 <= k.vgpr_count <= len(self.isa.vgpr):
            raise ValueError(f"vgpr_count must be 0..{len(self.isa.vgpr)}")
        if not 0 <= k.lds_bytes <= MAX_LDS_BYTES:
            raise ValueError(f"lds_bytes must be 0..{MAX_LDS_BYTES}")

    @property
    def resident(self) -> list[Warp]:
        """Warps on the core that have not exited, in scheduling order."""
        return list(self._ready)

    def dispatch(self) -> None:
        """Launch waiting workgroups while all of their warps fit."""
        lanes, count = self.config.warp_size, self.kernel.vgpr_count
        while self._waiting and len(self._free_slots) >= self.warps_per_group:
            group = self._waiting.popleft()
            for index in range(self.warps_per_group):
                slot = self._free_slots.pop(0)
                base = slot * count
                for lane in range(lanes):
                    self.vgprs[lane][base : base + count] = [None] * count
                mask = (1 << lanes) - 1
                preds = [[True] * lanes] + [[None] * lanes for _ in range(7)]
                sgprs = [None] * len(self.isa.sgpr)
                pc = self.kernel.entry_pc
                self._ready.append(Warp(slot, group, index, pc, base, mask, mask, sgprs, preds))

    def run(self) -> Counters:
        """Run every workgroup to completion."""
        self.dispatch()
        while self._ready:
            if self._rng:
                self._ready.rotate(-self._rng.randrange(len(self._ready)))
            warp = self._ready.popleft()
            self.step(warp)
            if warp.done:
                self._free_slots.append(warp.slot)
                self._free_slots.sort()
                self.dispatch()
            else:
                self._ready.append(warp)
        return self.counters

    def step(self, warp: Warp) -> None:
        """Run one instruction of `warp`."""
        place = f"core {self.core_id} workgroup {warp.group.id} warp {warp.index} pc {warp.pc}"
        try:
            if warp.issued >= self.step_budget:
                raise ControlFault(
                    f"no EXIT after {self.step_budget} instructions (EXEC={warp.exec:#04x})"
                )
            if not 0 <= warp.pc < len(self.words):
                raise ControlFault("pc is outside the program")
            instr = self.isa.decode(self.words[warp.pc], self.stage)
        except (SimError, IllegalInstruction) as e:
            raise _locate(e, place) from e
        try:
            self._execute(warp, instr)
        except SimError as e:
            raise _locate(e, f"{place} `{format_instr(self.isa, instr)}`") from e

    def _execute(self, warp: Warp, i: Instr) -> None:
        scalar = self.isa.is_scalar(i)
        # A scalar or control instruction runs once. Its sources are uniform, so any lane will do.
        lanes = [0] if scalar else self._active_lanes(warp, i.pred)
        record = {
            "core_id": self.core_id,
            "workgroup": list(warp.group.id),
            "warp_id": warp.index,
            "issue_seq_id": warp.issued,
            "pc": warp.pc,
            "exec_mask": warp.exec,
            "rd_writes": {},
            "mem_ops": [],
        }
        next_pc = warp.pc + 1

        if i.name in ALU:
            op, signed = ALU[i.name], i.type != "u32"
            result = {
                lane: op(self.read(warp, i.rs1, lane), self.read(warp, i.rs2, lane), signed) & WORD
                for lane in lanes
            }
            self._write(warp, i.rd, result, record)
        elif i.name == "MOVI":
            self._write(warp, i.rd, dict.fromkeys(lanes, i.imm), record)
        elif i.name == "LD":
            self._load(warp, i, lanes, scalar, record)
        elif i.name == "ST":
            self._store(warp, i, lanes, record)
        elif i.name == "BRA":
            if i.space == "always" or (self.read(warp, i.rs1, 0) == 0) == (i.space == "z"):
                next_pc += i.imm
        elif i.name == "EXIT":
            if warp.exec != warp.launch_mask:
                raise ControlFault(
                    f"EXIT with EXEC={warp.exec:#04x}, but the launch mask is "
                    f"{warp.launch_mask:#04x}"
                )
            warp.done = True
        elif i.name != "NOP":
            raise NotImplementedError(f"{i.name} has no implementation")

        self.counters.instructions += 1
        if not scalar:
            self.counters.vector(warp.exec)
        if self.trace:
            self.trace(record)
        warp.issued += 1
        warp.pc = next_pc

    def _active_lanes(self, warp: Warp, pred: int) -> list[int]:
        """Lanes where EXEC and the guard are both set (ARCH-020)."""
        lanes = []
        for lane in range(self.config.warp_size):
            if not warp.exec >> lane & 1:
                continue
            value = warp.preds[pred & 7][lane]
            if value is None:
                raise PoisonError(f"guard reads uninitialized {pred_name(pred & 7)} lane {lane}")
            if value != bool(pred & 8):
                lanes.append(lane)
        return lanes

    def _vgpr_index(self, warp: Warp, reg: int) -> int:
        if reg >= self.kernel.vgpr_count:
            raise RegisterFault(f"v{reg} is outside the warp's {self.kernel.vgpr_count} vGPRs")
        return warp.vgpr_base + reg

    def read(self, warp: Warp, reg: int, lane: int) -> int:
        """Value of any readable register in one lane."""
        if reg in self.isa.vgpr:
            value = self.vgprs[lane][self._vgpr_index(warp, reg)]
        elif reg in self.isa.sgpr:
            value = warp.sgprs[reg - self.isa.sgpr.start]
        else:
            named = self.isa.named_by_id[reg]
            return named.bits if named.bits is not None else self._special(warp, named.name, lane)
        if value is None:
            where = f" lane {lane}" if reg in self.isa.vgpr else ""
            raise PoisonError(f"read of uninitialized {self.isa.reg_name(reg)}{where}")
        return value

    def _special(self, warp: Warp, name: str, lane: int) -> int:
        width, height = self.kernel.block_dim
        thread = warp.index * self.config.warp_size + lane  # ARCH-012
        match name:
            case "sr_zero":
                return 0
            case "sr_lane_id":
                return lane
            case "sr_warp_id":
                return warp.index
            case "sr_tid_x":
                return thread % width
            case "sr_tid_y":
                return thread // width
            case "sr_bid_x":
                return warp.group.id[0]
            case "sr_bid_y":
                return warp.group.id[1]
            case "sr_bdim_x":
                return width
            case "sr_bdim_y":
                return height
            case "sr_exec":
                return warp.exec
            case "sr_clock":
                return self.clock() & WORD
        raise NotImplementedError(f"{name} has no implementation")

    def _write(self, warp: Warp, reg: int, values: dict[int, int], record: dict) -> None:
        """Write one register. `values` maps lane to value; a scalar write uses lane 0."""
        if reg == self.isa.reg_zero:
            return
        if reg in self.isa.sgpr:
            warp.sgprs[reg - self.isa.sgpr.start] = values[0]
            record["rd_writes"] = {self.isa.reg_name(reg): values[0]}
            return
        index = self._vgpr_index(warp, reg)
        for lane, value in values.items():
            self.vgprs[lane][index] = value
        lanes = [values.get(lane) for lane in range(self.config.warp_size)]
        record["rd_writes"] = {self.isa.reg_name(reg): lanes}

    def _addresses(self, warp: Warp, i: Instr, lanes: list[int]) -> dict[int, int]:
        """Byte address per lane, wrapping at 32 bits (ISA-030)."""
        return {
            lane: self.read(warp, i.rs1, lane) + self.read(warp, i.rs2, lane) + i.imm & WORD
            for lane in lanes
        }

    def _load(self, warp: Warp, i: Instr, lanes: list[int], scalar: bool, record: dict) -> None:
        element = self.isa.type_tables["mem_types"][i.type]
        size, signed = element.bytes, element.load == "i32"
        addresses = self._addresses(warp, i, lanes)
        values = {}
        for lane, addr in addresses.items():
            values[lane] = self.memory.load(addr, size, signed)
            warp.group.races.access(warp.index, addr, size, write=False)
            who = None if scalar else lane
            record["mem_ops"].append(_mem_op(i, who, addr, size, values[lane]))
        self.counters.global_access(list(addresses.values()))
        self._write(warp, i.rd, values, record)

    def _store(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        size = self.isa.type_tables["mem_types"][i.type].bytes
        mask = (1 << 8 * size) - 1
        addresses = self._addresses(warp, i, lanes)
        stores = [(lane, a, self.read(warp, i.rs3, lane) & mask) for lane, a in addresses.items()]
        check_store_conflicts(stores)
        for lane, addr, value in stores:
            self.memory.store(addr, size, value)
            warp.group.races.access(warp.index, addr, size, write=True)
            record["mem_ops"].append(_mem_op(i, lane, addr, size, value))
        self.counters.global_access(list(addresses.values()))


def _mem_op(i: Instr, lane: int | None, addr: int, size: int, data: int) -> dict:
    return {"op": i.name, "space": i.space, "lane": lane, "addr": addr, "size": size, "data": data}


def _locate(e: Exception, place: str) -> Exception:
    """The same kind of error with the place in front of its message."""
    return type(e)(f"{place}: {e}")


def run(words: list[int], kernel: KernelDescriptor, memory: Memory, **options) -> Counters:
    """Run a kernel launch to completion. Options are those of `Core`."""
    return Core(words, kernel, memory, **options).run()


def read_hex(text: str) -> list[int]:
    """Read `$readmemh` text as written by sim/asm.py."""
    return [int(w, 16) for line in text.splitlines() for w in line.split("//")[0].split()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sim.core", description="Run a kernel .hex file")
    parser.add_argument("program", type=Path)
    parser.add_argument("--stage", type=int, default=IMPLEMENTED_STAGE)
    parser.add_argument("--grid", type=int, nargs=2, default=(1, 1), metavar=("X", "Y"))
    parser.add_argument("--block", type=int, nargs=2, default=(8, 1), metavar=("X", "Y"))
    parser.add_argument("--vgprs", type=int, default=16, help="vector registers per warp")
    parser.add_argument("--seed", type=int, help="random warp scheduling; default: round-robin")
    parser.add_argument("--buffer", type=Path, help="initial contents of the buffer at 0x1000")
    parser.add_argument("--buffer-bytes", type=int, help="buffer size; default: that of --buffer")
    parser.add_argument("--dump", type=Path, help="write the final buffer here")
    parser.add_argument("--trace", type=Path, help="write a JSONL commit trace here")
    args = parser.parse_args(argv)

    initial = args.buffer.read_bytes() if args.buffer else b""
    size = max(len(initial), args.buffer_bytes or 0)
    trace = args.trace.open("w", encoding="utf-8", newline="\n") if args.trace else None
    try:
        memory = Memory(size=size)
        address = memory.alloc(size) if size else 0
        if initial:
            memory.write(address, initial)
        counters = run(
            read_hex(args.program.read_text(encoding="utf-8")),
            KernelDescriptor(tuple(args.block), args.vgprs, tuple(args.grid)),
            memory,
            stage=args.stage,
            seed=args.seed,
            trace=jsonl_sink(trace) if trace else None,
        )
        if args.dump:
            args.dump.write_bytes(memory.peek(address, size))
    except (SimError, IllegalInstruction, ValueError) as e:
        print(f"{args.program}: {e}", file=sys.stderr)
        return 1
    finally:
        if trace:
            trace.close()
    print(
        f"{counters.instructions} instructions, "
        f"{counters.lane_utilization:.0%} lane utilization, "
        f"{counters.lines_per_access:.2f} lines per global access"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
