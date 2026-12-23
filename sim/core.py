"""Functional SIMT warp interpreter for Stages 0 to 3.

Each step runs one whole instruction of one warp, across all of its lanes. There is no timing.

    memory = Memory()
    buffer = memory.alloc(256)
    counters = run(words, KernelDescriptor(block_dim=(8, 1), vgpr_count=4), memory)

Command line: python -m sim.core kernel.s --block 8 1 --buffer in.bin --dump out.bin
"""

import argparse
import operator
import random
import sys
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

from sim import f16
from sim.asm import parse
from sim.disasm import format_instr, pred_name
from sim.isa import IllegalInstruction, Instr, Type, load
from sim.memory import BUFFER_ALIGN, GUARD_BYTES, Memory
from sim.sanitizers import (
    ATOMIC,
    READ,
    WRITE,
    ControlFault,
    Counters,
    MemoryFault,
    PoisonError,
    RaceDetector,
    RegisterFault,
    SimError,
    TraceSink,
    check_store_conflicts,
    jsonl_sink,
    open_trace,
)
from sim.target import DEFAULT_TARGET, Target, load_target, load_targets

WORD = 0xFFFFFFFF
TRACES = Path("build/trace")  # where the command lines keep traces, so that tools find them by name
MAX_WARPS_PER_GROUP = 8  # architectural limit (ARCH-010); a target may allow fewer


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


@dataclass(frozen=True)
class Partial:
    """A register of which only one half was ever written (ISA-089)."""

    value: int  # the other half is 0
    high: bool


Cell = int | Partial | None  # None marks a register never written (SIM-002)


@dataclass
class Workgroup:
    id: tuple[int, int]
    lds: Memory
    lds_races: RaceDetector = field(default_factory=RaceDetector)
    epoch: int = 0  # barriers passed
    waiting: list["Warp"] = field(default_factory=list)  # warps at the current barrier
    exited: int = 0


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
    sgprs: list[Cell]
    preds: list[list[bool | None]]  # [predicate][lane]
    issued: int = 0
    done: bool = False
    waiting: bool = False


def _signed(x: int) -> int:
    return x - (1 << 32) if x >> 31 else x


# Results are truncated to 32 bits by the caller. `signed` is true for every type except u32.
ALU: dict[str, Callable[[int, int, bool], int]] = {
    "ADD": lambda a, b, signed: a + b,
    "SUB": lambda a, b, signed: a - b,
    "MUL": lambda a, b, signed: a * b,
    "MULHI": lambda a, b, signed: (_signed(a) * _signed(b) if signed else a * b) >> 32,
    "AND": lambda a, b, signed: a & b,
    "OR": lambda a, b, signed: a | b,
    "XOR": lambda a, b, signed: a ^ b,
    "SHL": lambda a, b, signed: a << (b & 31),
    "SHR": lambda a, b, signed: (_signed(a) if signed else a) >> (b & 31),
    "MIN": lambda a, b, signed: min(a, b, key=_signed if signed else None),
    "MAX": lambda a, b, signed: max(a, b, key=_signed if signed else None),
}


def fma(a: int, b: int, c: int, shift: int, rnd: bool, sat: bool) -> int:
    """Fixed-point multiply-add on 32-bit words (ISA-061).

    Python integers are exact, so clamping the shifted sum gives the same result as testing the top
    bits of the 65-bit accumulator.
    """
    total = _signed(a) * _signed(b) + (_signed(c) << shift)
    if rnd and shift:
        total += 1 << shift - 1
    result = total >> shift
    if sat:
        result = max(-(1 << 31), min((1 << 31) - 1, result))
    return result & WORD


def convert(x: int, source: Type, target: Type, rnd: bool, sat: bool) -> int:
    """Convert a 32-bit word between integer and fixed-point formats (ISA-062)."""
    value = x if source.name == "u32" else _signed(x)
    shift = (target.frac or 0) - (source.frac or 0)
    if shift >= 0:
        value <<= shift
    else:
        value = value + ((1 << -shift - 1) if rnd else 0) >> -shift
    if sat:
        low, high = (0, WORD) if target.name == "u32" else (-(1 << 31), (1 << 31) - 1)
        value = max(low, min(high, value))
    return value & WORD


def pack(form: str, signed: bool, a: int, b: int, c: int, alpha: int) -> int:
    """Pack three bytes and a constant, or two halves, into a word (ISA-063)."""
    if form == "h16":
        return (b & 0xFFFF) << 16 | a & 0xFFFF
    channels = [a, b, c]
    if form == "rgb8.sat":
        channels = [max(0, min(255, _signed(x) if signed else x)) for x in channels]
    red, green, blue = (x & 0xFF for x in channels)
    return alpha << 24 | blue << 16 | green << 8 | red


def unpack(word: int, size: int, signed: bool, lane: int) -> int:
    """Extract the little-endian element `lane` of `size` bytes and extend it (ISA-064)."""
    bits = 8 * size
    value = word >> bits * lane & (1 << bits) - 1
    if signed and value >> bits - 1:
        value -= 1 << bits
    return value & WORD


F16_ALU = {"ADD": f16.add, "SUB": f16.sub, "MIN": f16.minimum, "MAX": f16.maximum, "FMA": f16.fma}


COMPARE = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le}
LOGIC = {"and": operator.and_, "or": operator.or_, "xor": operator.xor}


class Core:
    """One core running one kernel launch.

    `target` is a profile name or a `Target`. It sets the launch limits, how many warps are resident
    and the counters. A program without races computes the same results on every target that it
    fits (TGT-001, SIM-012).
    `seed` selects random ready-warp scheduling; None is round-robin (SIM-004). `clock` supplies
    `sr_clock` values, so a co-simulation can inject them (SIM-008). By default it counts
    the instructions issued. `step_budget` limits the instructions of each warp.
    """

    def __init__(
        self,
        words: list[int],
        kernel: KernelDescriptor,
        memory: Memory,
        *,
        stage: int | None = None,
        target: str | Target = DEFAULT_TARGET,
        seed: int | None = None,
        step_budget: int = 100_000,
        trace: TraceSink | None = None,
        clock: Callable[[], int] | None = None,
        core_id: int = 0,
    ):
        self.target = load_target(target) if isinstance(target, str) else target
        if stage is None:
            stage = self.target.stage_max
        self._limit("STAGE_MAX", stage, "stage")
        self.isa = load()
        self.words, self.kernel, self.memory = words, kernel, memory
        self.stage, self.step_budget = stage, step_budget
        self.trace, self.core_id = trace, core_id
        self.counters = Counters(self.target)
        self.clock = clock or (lambda: self.counters.instructions)
        self._decoded: dict[int, Instr] = {}
        self._rng = random.Random(seed) if seed is not None else None
        self._check_kernel()

        lanes = self.target.warp_size
        pool = self.target.vgpr_pool_per_lane
        self.vgprs: list[list[Cell]] = [[None] * pool for _ in range(lanes)]
        slots = self.target.max_warps
        if kernel.vgpr_count:
            slots = min(slots, pool // kernel.vgpr_count)
        self._free_slots = list(range(slots))
        gx, gy = kernel.grid_dim
        self._waiting = deque((x, y) for y in range(gy) for x in range(gx))
        self._lds_free = self.target.lds_bytes
        self._races = RaceDetector()  # global memory, for the whole launch
        self._ready: deque[Warp] = deque()
        self.running: Warp | None = None  # the warp of the latest step, for fault reports

    def _limit(self, parameter: str, needed: int, what: str) -> None:
        """Refuse a launch that exceeds one parameter of the target (TGT-002)."""
        limit = getattr(self.target, parameter.lower())
        if needed > limit:
            name = self.target.name
            raise ValueError(f"{what} is {needed}, but {name} has {parameter} = {limit}")

    def _check_kernel(self) -> None:
        k, lanes = self.kernel, self.target.warp_size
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
        if k.lds_bytes < 0:
            raise ValueError("lds_bytes cannot be negative")
        self._limit("IMEM_DEPTH", len(self.words), "program length in words")
        self._limit("MAX_WARPS", self.warps_per_group, "warps per workgroup")
        self._limit("LDS_BYTES", k.lds_bytes, "lds_bytes")
        registers = self.warps_per_group * k.vgpr_count
        self._limit("VGPR_POOL_PER_LANE", registers, "vGPRs per lane for one workgroup")
        if k.const_size < 0 or k.const_base < 0 or k.const_base + k.const_size > 1 << 32:
            raise ValueError("the constant region must fit in a 32-bit address space")
        if k.const_base % 4:
            raise ValueError("const_base must be a multiple of 4")

    @property
    def ready(self) -> list[Warp]:
        """Warps that can run, in scheduling order. Warps at a barrier are not included."""
        return list(self._ready)

    def dispatch(self) -> None:
        """Launch waiting workgroups while each fits as a whole (SIM-010)."""
        lanes, count = self.target.warp_size, self.kernel.vgpr_count
        lds_bytes = self.kernel.lds_bytes
        while (
            self._waiting
            and len(self._free_slots) >= self.warps_per_group
            and self._lds_free >= lds_bytes
        ):
            group = Workgroup(self._waiting.popleft(), Memory.lds(lds_bytes))
            self._lds_free -= lds_bytes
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

    def run(self, order: Iterable[tuple[int, int, int]] | None = None) -> Counters:
        """Run every workgroup to completion.

        `order` says which warp runs each instruction, by workgroup x and y and warp number. This
        repeats what hardware did, if the result depends on the order of the warps.
        """
        self.dispatch()
        for key in order or ():
            found = [w for w in self._ready if (*w.group.id, w.index) == key]
            if not found:
                raise ValueError(f"warp {key} cannot run at this place of the order")
            self.advance(found[0])
        if order is not None and (self._ready or self._waiting):
            raise ValueError("the order ends before the launch does")
        while self._ready:
            if self._rng:
                self._ready.rotate(-self._rng.randrange(len(self._ready)))
            self.advance(self._ready[0])
        return self.counters

    def advance(self, warp: Warp) -> None:
        """Run one instruction of a ready warp, and launch what fits if the warp then ends.

        The warp goes to the back of the queue unless it ended or waits at a barrier. A
        co-simulation calls this with the warp that the RTL chose (SIM-015).
        """
        self._ready.remove(warp)
        self.step(warp)
        if warp.done:
            self._free_slots.append(warp.slot)
            self._free_slots.sort()
            if warp.group.exited == self.warps_per_group:
                self._lds_free += self.kernel.lds_bytes
            self.dispatch()
        elif not warp.waiting:
            self._ready.append(warp)

    def step(self, warp: Warp) -> None:
        """Run one instruction of `warp`."""
        self.running = warp
        place = f"core {self.core_id} workgroup {warp.group.id} warp {warp.index} pc {warp.pc}"
        try:
            if warp.issued >= self.step_budget:
                raise ControlFault(
                    f"no EXIT after {self.step_budget} instructions (EXEC={warp.exec:#04x})"
                )
            if not 0 <= warp.pc < len(self.words):
                raise ControlFault("pc is outside the program")
            instr = self._fetch(warp.pc)
        except (SimError, IllegalInstruction) as e:
            raise _locate(e, place) from e
        try:
            self._execute(warp, instr)
        except SimError as e:
            raise _locate(e, f"{place} `{format_instr(self.isa, instr)}`") from e

    def _fetch(self, pc: int) -> Instr:
        """Decode when executed, not at load, so unreachable bad words do no harm."""
        word = self.words[pc]
        if word not in self._decoded:
            self._decoded[word] = self.isa.decode(word, self.stage)
        return self._decoded[word]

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
        if not scalar:
            self.counters.vector(warp.exec)
        next_pc = HANDLERS[i.name](self, warp, i, lanes, record)

        self.counters.instructions += 1
        if self.trace:
            self.trace(record)
        warp.issued += 1
        warp.pc = warp.pc + 1 if next_pc is None else next_pc

    # Instruction handlers. Each returns the next PC, or None to continue with the next instruction.

    def _alu(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        if i.type in ("f16", "f16x2"):
            self._f16(warp, i, lanes, record)
            return
        op, signed = ALU[i.name], i.type != "u32"
        values = {
            lane: op(self.read(warp, i.rs1, lane), self.read(warp, i.rs2, lane), signed) & WORD
            for lane in lanes
        }
        self._write(warp, i.rd, values, record)

    def _f16(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        """Arithmetic on one half, or on both halves separately (ISA-072)."""
        op = F16_ALU[i.name]
        sources = ("rs1", "rs2", "rs3") if i.name == "FMA" else ("rs1", "rs2")
        values = {}
        for lane in lanes:
            if i.type == "f16":
                values[lane] = op(*(self._read_half(warp, i, name, lane) for name in sources))
            else:
                words = [self.read(warp, getattr(i, name), lane) for name in sources]
                low, high = op(*(w & 0xFFFF for w in words)), op(*(w >> 16 for w in words))
                values[lane] = high << 16 | low
        self._write_result(warp, i, values, record)

    def _sfu(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        function = f16.SFU[i.space]
        values = {lane: function(self._read_half(warp, i, "rs1", lane)) for lane in lanes}
        self._write_result(warp, i, values, record)

    def _fma(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        if i.type in ("f16", "f16x2"):
            self._f16(warp, i, lanes, record)
            return
        rnd, sat = _rounding(i)
        values = {
            lane: fma(*(self.read(warp, r, lane) for r in (i.rs1, i.rs2, i.rs3)), i.imm, rnd, sat)
            for lane in lanes
        }
        self._write(warp, i.rd, values, record)

    def _cvt(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        rnd, sat = _rounding(i)
        source, target = self.isa.source_type(i), self.isa.type_tables["types"][i.type]
        values = {}
        for lane in lanes:
            if source.name == "f16":
                values[lane] = f16.to_fixed(self._read_half(warp, i, "rs1", lane), target, rnd, sat)
            elif target.name == "f16":
                values[lane] = f16.from_fixed(self.read(warp, i.rs1, lane), source)
            else:
                values[lane] = convert(self.read(warp, i.rs1, lane), source, target, rnd, sat)
        self._write_result(warp, i, values, record)

    def _pack(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        sources = (i.rs1, i.rs2, i.rs3)  # h16 leaves rs3 at 0, which must not be read
        used = 2 if i.space == "h16" else 3
        read = self.read if i.space == "rgb8.sat" else self.read_half  # only .sat needs all bits
        values = {}
        for lane in lanes:
            words = [read(warp, r, lane) for r in sources[:used]] + [0] * (3 - used)
            values[lane] = pack(i.space, i.type == "i32", *words, i.imm)
        self._write(warp, i.rd, values, record)

    def _unpack(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        element = self.isa.type_tables["mem_types"][i.type]
        signed = element.load == "i32"
        half, place = divmod(i.imm, 2 // element.bytes)
        values = {
            lane: unpack(self.read_half(warp, i.rs1, lane, half == 1), element.bytes, signed, place)
            for lane in lanes
        }
        self._write(warp, i.rd, values, record)

    def _movi(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        self._write(warp, i.rd, dict.fromkeys(lanes, i.imm), record)

    def _sel(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        # Only the selected source is read, so the other one may be poisoned (ISA-016).
        values = {
            lane: self._copy(warp, i, i.rs1 if self._pred(warp, i.rs3, lane) else i.rs2, lane)
            for lane in lanes
        }
        self._write(warp, i.rd, values, record)

    def _shfl(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        values = {}
        for lane in lanes:
            source = self.read(warp, i.rs2, lane) & 7
            if i.space == "xor":
                source ^= lane
            values[lane] = self._copy(warp, i, i.rs1, source)  # EXEC does not matter (ISA-075)
        self._write(warp, i.rd, values, record)

    def _cmp(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        if i.type == "f16":
            values = {
                lane: f16.compare(
                    i.space,
                    self._read_half(warp, i, "rs1", lane),
                    self._read_half(warp, i, "rs2", lane),
                )
                for lane in lanes
            }
            self._write_pred(warp, i.rd, values, record)
            return
        convert = _signed if i.type != "u32" else int
        values = {
            lane: COMPARE[i.space](
                convert(self.read(warp, i.rs1, lane)), convert(self.read(warp, i.rs2, lane))
            )
            for lane in lanes
        }
        self._write_pred(warp, i.rd, values, record)

    def _plog(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        values = {
            lane: LOGIC[i.space](self._pred(warp, i.rs1, lane), self._pred(warp, i.rs2, lane))
            for lane in lanes
        }
        self._write_pred(warp, i.rd, values, record)

    def _vote(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        ballot = self._pred_mask(warp, i.rs1)
        value = {"ballot": ballot, "any": ballot != 0, "all": ballot == warp.exec}[i.space]
        self._write(warp, i.rd, {0: int(value)}, record)

    def _set_exec(self, warp: Warp, i: Instr, mask: int, record: dict) -> int | None:
        """Write EXEC, then branch if no lane is left (ISA-044)."""
        warp.exec = record["rd_writes"]["exec"] = mask
        return None if mask else warp.pc + 1 + i.imm

    def _savexec(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> int | None:
        narrowed = self._pred_mask(warp, i.rs1)
        self._write(warp, i.rd, {0: warp.exec}, record)
        return self._set_exec(warp, i, narrowed, record)

    def _setexec(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> int | None:
        mask = self.read(warp, i.rs1, 0)
        if i.space == "xor":
            mask ^= warp.exec
        if mask & ~warp.launch_mask:
            raise ControlFault(
                f"{mask:#010x} enables lanes outside the launch mask {warp.launch_mask:#04x}"
            )
        return self._set_exec(warp, i, mask, record)

    def _bra(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> int | None:
        if i.space == "always" or (self.read(warp, i.rs1, 0) == 0) == (i.space == "z"):
            return warp.pc + 1 + i.imm
        return None

    def _call(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> int:
        self._write(warp, i.rd, {0: warp.pc + 1}, record)
        return warp.pc + 1 + i.imm

    def _ret(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> int:
        return self.read(warp, i.rs1, 0)

    def _nop(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        pass

    def _require_launch_mask(self, warp: Warp, what: str) -> None:
        if warp.exec != warp.launch_mask:
            raise ControlFault(
                f"{what} with EXEC={warp.exec:#04x}, but the launch mask is {warp.launch_mask:#04x}"
            )

    def _exit(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        self._require_launch_mask(warp, "EXIT")
        group = warp.group
        if group.waiting:
            names = ", ".join(str(w.index) for w in group.waiting)
            raise ControlFault(f"EXIT while warp {names} waits at BAR, which can never complete")
        group.exited += 1
        warp.done = True

    def _bar(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        self._require_launch_mask(warp, "BAR")
        group = warp.group
        if group.exited:
            raise ControlFault("BAR can never complete, because a warp of the workgroup has exited")
        group.waiting.append(warp)
        warp.waiting = True
        if len(group.waiting) == self.warps_per_group:
            for other in group.waiting:
                other.waiting = False
                if other is not warp:  # advance() puts the current warp back itself
                    self._ready.append(other)
            group.waiting = []
            group.epoch += 1

    def _ld(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        element = self.isa.type_tables["mem_types"][i.type]
        addresses = self._addresses(warp, i, lanes, element.bytes)
        memory = self._memory(warp, i.space)
        values = {}
        for lane, addr in addresses.items():
            values[lane] = memory.load(addr, element.bytes, element.load == "i32")
            if i.space != "const":  # never written during the launch (ARCH-046)
                self._track(warp, i, addr, element.bytes, READ)
            record["mem_ops"].append(self._mem_op(i, lane, addr, element.bytes, values[lane]))
        self._count(i, addresses)
        self._write(warp, i.rd, values, record)

    def _st(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        size = self.isa.type_tables["mem_types"][i.type].bytes
        mask = (1 << 8 * size) - 1
        addresses = self._addresses(warp, i, lanes, size)
        read = self.read if size == 4 else self.read_half
        stores = [(lane, a, read(warp, i.rs3, lane) & mask) for lane, a in addresses.items()]
        check_store_conflicts(stores)
        self._require_writable(i, addresses, size)
        for lane, addr, value in stores:
            self._memory(warp, i.space).store(addr, size, value)
            self._track(warp, i, addr, size, WRITE)
            record["mem_ops"].append(self._mem_op(i, lane, addr, size, value))
        self._count(i, addresses)

    def _atom_add(self, warp: Warp, i: Instr, lanes: list[int], record: dict) -> None:
        addresses = self._addresses(warp, i, lanes, 4)
        self._require_writable(i, addresses, 4)
        addends = {lane: self.read(warp, i.rs3, lane) for lane in lanes}
        memory = self._memory(warp, i.space)
        old = {}
        for lane, addr in addresses.items():  # ascending lane order (ARCH-044)
            old[lane] = memory.load(addr, 4, signed=False)
            new = old[lane] + addends[lane] & WORD
            memory.store(addr, 4, new)
            self._track(warp, i, addr, 4, ATOMIC)
            record["mem_ops"].append(self._mem_op(i, lane, addr, 4, new))
        self._count(i, addresses)
        self._write(warp, i.rd, old, record)

    # Predicates

    def _pred(self, warp: Warp, code: int, lane: int) -> bool:
        """Value of a 4-bit predicate source in one lane."""
        value = warp.preds[code & 7][lane]
        if value is None:
            raise PoisonError(f"read of uninitialized {pred_name(code & 7)} lane {lane}")
        return value != bool(code & 8)

    def _active_lanes(self, warp: Warp, pred: int) -> list[int]:
        """Lanes where EXEC and the guard are both set (ARCH-020)."""
        lanes = range(self.target.warp_size)
        return [n for n in lanes if warp.exec >> n & 1 and self._pred(warp, pred, n)]

    def _pred_mask(self, warp: Warp, code: int) -> int:
        """`EXEC & ps` as a bit mask. Inactive lanes are not read."""
        return sum(1 << lane for lane in self._active_lanes(warp, code))

    def _write_pred(self, warp: Warp, code: int, values: dict[int, bool], record: dict) -> None:
        """Write a predicate in the given lanes. The others keep their value (ARCH-020)."""
        for lane, value in values.items():
            warp.preds[code][lane] = value
        lanes = [values.get(lane) for lane in range(self.target.warp_size)]
        record["rd_writes"] = {pred_name(code): lanes}

    # Registers

    def _vgpr_index(self, warp: Warp, reg: int) -> int:
        if reg >= self.kernel.vgpr_count:
            raise RegisterFault(f"v{reg} is outside the warp's {self.kernel.vgpr_count} vGPRs")
        return warp.vgpr_base + reg

    def _cell(self, warp: Warp, reg: int, lane: int) -> Cell:
        """Content of any readable register in one lane, which may be uninitialized."""
        if reg in self.isa.vgpr:
            return self.vgprs[lane][self._vgpr_index(warp, reg)]
        if reg in self.isa.sgpr:
            return warp.sgprs[reg - self.isa.sgpr.start]
        named = self.isa.named_by_id[reg]
        return named.bits if named.bits is not None else self._special(warp, named.name, lane)

    def _poison(self, reg: int, lane: int, half: str = "") -> PoisonError:
        where = f" lane {lane}" if reg in self.isa.vgpr else ""
        return PoisonError(f"read of uninitialized {self.isa.reg_name(reg)}{half}{where}")

    def read(self, warp: Warp, reg: int, lane: int) -> int:
        """All 32 bits of any readable register in one lane."""
        cell = self._cell(warp, reg, lane)
        if cell is None:
            raise self._poison(reg, lane)
        if isinstance(cell, Partial):
            raise self._poison(reg, lane, ".l" if cell.high else ".h")
        return cell

    def read_half(self, warp: Warp, reg: int, lane: int, high: bool = False) -> int:
        """One 16-bit half of a register. The other half may be uninitialized."""
        cell = self._cell(warp, reg, lane)
        if isinstance(cell, Partial) and cell.high == high:
            cell = cell.value
        if not isinstance(cell, int):
            raise self._poison(reg, lane, ".h" if high else ".l")
        return cell >> 16 if high else cell & 0xFFFF

    def _read_half(self, warp: Warp, i: Instr, operand: str, lane: int) -> int:
        """The half that an f16 instruction selects for one operand (ISA-070)."""
        return self.read_half(warp, getattr(i, operand), lane, operand in i.high)

    def _copy(self, warp: Warp, i: Instr, reg: int, lane: int) -> Cell:
        """Source of a bitwise copy. With type f16, one valid half is enough (ISA-089)."""
        if i.type == "f16" and isinstance(cell := self._cell(warp, reg, lane), Partial):
            return cell
        return self.read(warp, reg, lane)

    def _special(self, warp: Warp, name: str, lane: int) -> int:
        width, height = self.kernel.block_dim
        thread = warp.index * self.target.warp_size + lane  # ARCH-012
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

    def _write_result(self, warp: Warp, i: Instr, values: dict[int, int], record: dict) -> None:
        """Write `rd`: one half if the result is f16, otherwise the whole register."""
        if i.type != "f16":
            self._write(warp, i.rd, values, record)
            return
        high = "rd" in i.high
        cells = {}
        for lane, value in values.items():
            old = self._cell(warp, i.rd, lane)
            kept = old.value if isinstance(old, Partial) else old or 0
            merged = value << 16 | kept & 0xFFFF if high else kept & 0xFFFF0000 | value
            whole = isinstance(old, int) or (isinstance(old, Partial) and old.high != high)
            cells[lane] = merged if whole else Partial(merged, high)
        self._write(warp, i.rd, cells, record)
        if i.rd != self.isa.reg_zero:  # the RTL does not know the half it keeps
            record["rd_writes"] = {}
            self._record_write(i.rd, values, record, ".h" if high else ".l")

    def _write(self, warp: Warp, reg: int, values: dict[int, Cell], record: dict) -> None:
        """Write one register. `values` maps lane to value; a scalar write uses lane 0."""
        if reg == self.isa.reg_zero:
            return
        if reg in self.isa.sgpr:
            warp.sgprs[reg - self.isa.sgpr.start] = values[0]
        else:
            index = self._vgpr_index(warp, reg)
            for lane, value in values.items():
                self.vgprs[lane][index] = value
        if not any(isinstance(value, Partial) for value in values.values()):
            self._record_write(reg, values, record, "")
            return
        for half, shift in (("l", 0), ("h", 16)):  # a copy of half-written registers
            known = {
                lane: (v if isinstance(v, int) else v.value) >> shift & 0xFFFF
                for lane, v in values.items()
                if isinstance(v, int) or v.high == (half == "h")
            }
            self._record_write(reg, known, record, "." + half)

    def _record_write(self, reg: int, values: dict[int, int], record: dict, half: str) -> None:
        """Add a register write to the trace. None marks lanes not written or not known."""
        if reg in self.isa.sgpr:
            shown = values.get(0)
        else:
            shown = [values.get(lane) for lane in range(self.target.warp_size)]
        record["rd_writes"][self.isa.reg_name(reg) + half] = shown

    # Memory

    def _addresses(self, warp: Warp, i: Instr, lanes: list[int], size: int) -> dict[int, int]:
        """Address per lane, wrapping at 32 bits (ISA-030). CONST offsets become global ones."""
        addresses = {
            lane: self.read(warp, i.rs1, lane) + self.read(warp, i.rs2, lane) + i.imm & WORD
            for lane in lanes
        }
        if i.space != "const":
            return addresses
        for offset in addresses.values():
            if offset + size > self.kernel.const_size:
                raise MemoryFault(
                    f"{size}-byte access at offset {offset:#x} is outside the "
                    f"{self.kernel.const_size} bytes of CONST"
                )
        return {lane: self.kernel.const_base + offset for lane, offset in addresses.items()}

    def _require_writable(self, i: Instr, addresses: dict[int, int], size: int) -> None:
        """A launch must not write its own CONST region (ARCH-046)."""
        start = self.kernel.const_base
        end = start + self.kernel.const_size
        for lane, addr in addresses.items():
            if i.space == "glob" and addr < end and addr + size > start:
                raise MemoryFault(f"lane {lane} writes {addr:#010x}, which is CONST in this launch")

    def _memory(self, warp: Warp, space: str) -> Memory:
        return warp.group.lds if space == "lds" else self.memory

    def _track(self, warp: Warp, i: Instr, addr: int, size: int, kind: str) -> None:
        """Report the access to the race detector."""
        group = warp.group
        races = group.lds_races if i.space == "lds" else self._races
        races.access(group.id, group.epoch, warp.index, addr, size, kind)

    def _count(self, i: Instr, addresses: dict[int, int]) -> None:
        self.counters.access(i.name, len(addresses))
        if i.space == "glob":
            self.counters.global_access(list(addresses.values()))
        elif i.space == "lds":
            self.counters.lds_access(addresses, atomic=i.name == "ATOM_ADD")

    def _mem_op(self, i: Instr, lane: int, addr: int, size: int, data: int) -> dict:
        """Trace entry. `data` is the value loaded, or the value left in memory."""
        who = None if self.isa.is_scalar(i) else lane
        return dict(op=i.name, space=i.space, lane=who, addr=addr, size=size, data=data)


Handler = Callable[[Core, Warp, Instr, list[int], dict], int | None]
HANDLERS: dict[str, Handler] = dict.fromkeys(ALU, Core._alu) | {
    "NOP": Core._nop,
    "EXIT": Core._exit,
    "BRA": Core._bra,
    "CALL": Core._call,
    "RET": Core._ret,
    "BAR": Core._bar,
    "SAVEXEC": Core._savexec,
    "SETEXEC": Core._setexec,
    "FMA": Core._fma,
    "CVT": Core._cvt,
    "PACK": Core._pack,
    "UNPACK": Core._unpack,
    "MOVI": Core._movi,
    "SEL": Core._sel,
    "SHFL": Core._shfl,
    "SFU": Core._sfu,
    "CMP": Core._cmp,
    "PLOG": Core._plog,
    "VOTE": Core._vote,
    "LD": Core._ld,
    "ST": Core._st,
    "ATOM_ADD": Core._atom_add,
}


def _rounding(i: Instr) -> tuple[bool, bool]:
    """Whether the `.rnd` and `.sat` modifiers are present."""
    modifiers = i.space.split(".")
    return "rnd" in modifiers, "sat" in modifiers


def _locate(e: Exception, place: str) -> Exception:
    """The same kind of error with the place in front of its message."""
    return type(e)(f"{place}: {e}")


def run(words: list[int], kernel: KernelDescriptor, memory: Memory, **options) -> Counters:
    """Run a kernel launch to completion. Options are those of `Core`."""
    return Core(words, kernel, memory, **options).run()


def trace_header(core: Core, about: str = "", seed: int | None = None) -> dict:
    """The first line of a trace file, which describes the launch (SIM-013)."""
    header = {
        "trace": 1,
        "isa_rev": core.isa.rev,
        "target": core.target.name,
        "stage": core.stage,
        "seed": seed,
        "kernel": asdict(core.kernel),
        "program": [f"{word:016x}" for word in core.words],
    }
    return header | ({"about": about} if about else {})


def run_traced(
    path: Path,
    words: list[int],
    kernel: KernelDescriptor,
    memory: Memory,
    about: str = "",
    order: Iterable[tuple[int, int, int]] | None = None,
    **options,
) -> Counters:
    """Like `run`, and write a trace file that tools/trace can read on its own (SIM-013).

    The first line describes the launch and the last one says how it ended. The lines between are
    the records of SIM-007. `about` says in plain words what the kernel does.
    `order` is that of `Core.run`.
    """
    core = Core(words, kernel, memory, **options)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = trace_header(core, about, options.get("seed"))
    with open_trace(path, "w") as file:
        core.trace = jsonl_sink(file)
        core.trace(header)
        end = {"end": "interrupted"}
        try:
            counters = core.run(order)
            end = {"end": "exit"}
        except (SimError, IllegalInstruction) as e:
            warp = core.running
            end = {
                "end": "fault",
                "message": str(e),
                "workgroup": list(warp.group.id),
                "warp_id": warp.index,
                "pc": warp.pc,
            }
            raise
        finally:
            core.trace(end)
    return counters


def read_hex(text: str) -> list[int]:
    """Read `$readmemh` text as written by sim/asm.py."""
    return [int(w, 16) for line in text.splitlines() for w in line.split("//")[0].split()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sim.core", description="Run a kernel")
    parser.add_argument("program", type=Path, help=".s source or .hex file")
    parser.add_argument("--target", default=DEFAULT_TARGET, choices=load_targets())
    parser.add_argument("--stage", type=int, help="default: the highest the target supports")
    parser.add_argument("--grid", type=int, nargs=2, default=(1, 1), metavar=("X", "Y"))
    parser.add_argument("--block", type=int, nargs=2, default=(8, 1), metavar=("X", "Y"))
    parser.add_argument(
        "--vgprs", type=int, help="vector registers per warp; default: as used by a .s file, or 16"
    )
    parser.add_argument("--lds", type=int, default=0, help="LDS bytes per workgroup")
    parser.add_argument("--const", type=Path, help="contents of the CONST space")
    parser.add_argument("--seed", type=int, help="random warp scheduling; default: round-robin")
    parser.add_argument("--buffer", type=Path, help="initial contents of the buffer at 0x1000")
    parser.add_argument("--buffer-bytes", type=int, help="buffer size; default: that of --buffer")
    parser.add_argument("--dump", type=Path, help="write the final buffer here")
    parser.add_argument(
        "--trace",
        type=Path,
        nargs="?",
        const=TRACES,
        help="write a trace for tools.trace (.jsonl or .gz); default: build/trace/<program>.jsonl",
    )
    args = parser.parse_args(argv)

    initial = args.buffer.read_bytes() if args.buffer else b""
    size = max(len(initial), args.buffer_bytes or 0)
    if args.trace == TRACES:
        args.trace = TRACES / f"{args.program.stem}.jsonl"
    try:
        constants = args.const.read_bytes() if args.const else b""
        memory = Memory(size=size + len(constants) + 2 * (BUFFER_ALIGN + GUARD_BYTES))
        address = memory.alloc(size) if size else 0
        if initial:
            memory.write(address, initial)
        const_base = memory.alloc(len(constants)) if constants else 0
        if constants:
            memory.write(const_base, constants)
        source = args.program.read_text(encoding="utf-8")
        vgprs = 16 if args.vgprs is None else args.vgprs
        if args.program.suffix == ".s":
            program = parse(source)
            limit = load_target(args.target).stage_max if args.stage is None else args.stage
            words = read_hex(program.hex(limit))
            vgprs = program.vgpr_count if args.vgprs is None else vgprs
        else:
            words = read_hex(source)
        launch = partial(run_traced, args.trace) if args.trace else run
        counters = launch(
            words,
            KernelDescriptor(
                tuple(args.block),
                vgprs,
                tuple(args.grid),
                lds_bytes=args.lds,
                const_base=const_base,
                const_size=len(constants),
            ),
            memory,
            stage=args.stage,
            target=args.target,
            seed=args.seed,
        )
        if args.dump:
            args.dump.write_bytes(memory.peek(address, size))
    except (SimError, IllegalInstruction, ValueError) as e:
        print(f"{args.program}: {e}", file=sys.stderr)
        if args.trace and isinstance(e, SimError):
            print(f"last steps: just trace show {args.trace} --fault --tail 8", file=sys.stderr)
        return 1
    if args.trace:
        print(f"trace: {args.trace}")
    print(
        f"{counters.instructions} instructions, "
        f"{counters.lane_utilization:.0%} lane utilization, "
        f"{counters.lines_per_access:.2f} lines per global access, "
        f"{counters.lds_bank_conflicts} LDS bank conflicts"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
