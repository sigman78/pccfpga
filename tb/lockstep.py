"""Checks each instruction that the RTL commits against the simulator (SIM-009, SIM-015).

Nothing here knows about the HDL simulator, so the rules can be tested without one.
"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from sim.core import WORD, Core, Warp
from sim.disasm import format_instr, pred_name
from sim.isa import IllegalInstruction, Instr, Isa
from sim.sanitizers import SimError, TraceSink
from tools.trace.diff import differing_fields
from tools.trace.reader import WarpKey, warp_key, warp_name


@dataclass
class Commit:
    """`commit_t` of rtl/core_pkg.sv, with the same names. Lane 0 is in the lowest bits."""

    bid_x: int = 0
    bid_y: int = 0
    warp_id: int = 0
    seq: int = 0
    pc: int = 0
    instr: int = 0
    exec_mask: int = 0
    clock: int = 0
    rd_en: int = 0
    rd_id: int = 0
    rd_lanes: int = 0
    rd_halves: int = 0
    rd_data: int = 0
    pd_en: int = 0
    pd_id: int = 0
    pd_lanes: int = 0
    pd_data: int = 0
    exec_en: int = 0
    exec_data: int = 0
    mem_lanes: int = 0
    mem_addr: int = 0
    mem_data: int = 0


class Mismatch(Exception):
    """The RTL did something else than the simulator. The message says where."""

    def __init__(self, message: str, fields: tuple[str, ...] = (), warp: WarpKey | None = None):
        super().__init__(message, fields, warp)
        self.message, self.fields, self.warp = message, fields, warp

    def __str__(self) -> str:
        return self.message


def lane_word(packed: int, lane: int) -> int:
    return packed >> 32 * lane & WORD


def to_record(c: Commit, instr: Instr, isa: Isa, warp_size: int, core_id: int = 0) -> dict:
    """The trace record of a commit (SIM-007). `instr` is the instruction it should have run."""

    def lanes(mask: int, value: Callable[[int], int | bool]) -> list:
        return [value(n) if mask >> n & 1 else None for n in range(warp_size)]

    writes = {}
    if c.rd_en:
        suffix, shift, mask = {1: (".l", 0, 0xFFFF), 2: (".h", 16, 0xFFFF)}.get(
            c.rd_halves, ("", 0, WORD if c.rd_halves else 0)
        )
        values = lanes(c.rd_lanes, lambda n: lane_word(c.rd_data, n) >> shift & mask)
        known = c.rd_id in isa.vgpr or c.rd_id in isa.sgpr
        name = isa.reg_name(c.rd_id) if known else f"register {c.rd_id}"
        writes[name + suffix] = values[0] if c.rd_id in isa.sgpr else values
    if c.pd_en:
        writes[pred_name(c.pd_id)] = lanes(c.pd_lanes, lambda n: bool(c.pd_data >> n & 1))
    if c.exec_en:
        writes["exec"] = c.exec_data

    ops = []
    element = isa.type_tables["mem_types"].get(instr.type)
    what = {"op": instr.name, "space": instr.space}
    size = element.bytes if element else 4  # ATOM_ADD has a register type
    for n in range(warp_size):
        if c.mem_lanes >> n & 1:
            lane = None if isa.is_scalar(instr) and n == 0 else n
            addr, data = lane_word(c.mem_addr, n), lane_word(c.mem_data, n)
            ops.append(what | {"lane": lane, "addr": addr, "size": size, "data": data})
    return {
        "core_id": core_id,
        "workgroup": [c.bid_x, c.bid_y],
        "warp_id": c.warp_id,
        "issue_seq_id": c.seq,
        "pc": c.pc,
        "exec_mask": c.exec_mask,
        "rd_writes": writes,
        "mem_ops": ops,
    }


def hide_unknown(record: dict, expected: dict) -> None:
    """Remove from an RTL record the halves that the simulator calls uninitialized.

    A copy of a half-written register writes both halves. The RTL does not know that one of them
    has no value, so the simulator lists them separately (SIM-007).
    """
    for name in [name for name in record["rd_writes"] if f"{name}.l" in expected["rd_writes"]]:
        halves = [expected["rd_writes"].get(f"{name}.{half}") for half in "lh"]
        if halves[1] is None:
            continue  # the instruction writes only one half
        written = record["rd_writes"].pop(name)
        for half, shift, known, other in (("l", 0, *halves), ("h", 16, *reversed(halves))):
            record["rd_writes"][f"{name}.{half}"] = [
                None if v is None or (k is None and o is not None) else v >> shift & 0xFFFF
                for v, k, o in zip(written, known, other, strict=True)
            ]


class Lockstep:
    """Runs the simulator one instruction at a time, as the RTL commits them.

    Commits of different warps may come in any order. Those of one warp may too, because results
    with different latencies can overtake each other: `seq` puts them back in program order. Only
    `BAR` and `EXIT` must be the last, because they let other warps go on or launch.
    `trace` receives the records of the RTL, including the one that differs.
    """

    def __init__(self, core: Core, trace: TraceSink | None = None):
        self.core, self.trace = core, trace
        self.instructions = 0
        self._clock = 0
        self._expected: dict = {}
        self._early: dict[WarpKey, dict[int, Commit]] = defaultdict(dict)
        self._last = {core.isa.by_name[name].op for name in ("BAR", "EXIT")}
        core.clock = lambda: self._clock  # SIM-008
        core.trace = self._keep
        core.dispatch()

    def _keep(self, record: dict) -> None:
        self._expected = record

    def commit(self, c: Commit) -> None:
        """Take one commit, and check every instruction that is now next in its warp."""
        key = self.core.core_id, c.bid_y, c.bid_x, c.warp_id
        early = self._early[key]
        warp = self._ready_warp(key, c)
        if c.seq < warp.issued or c.seq in early:
            raise Mismatch(f"{warp_name(key)} committed instruction {c.seq} twice", ("seq",), key)
        if c.seq > warp.issued and c.instr >> 57 in self._last:
            text = f"{warp_name(key)} committed BAR or EXIT, instruction {c.seq}, before "
            raise Mismatch(f"{text}instruction {warp.issued}", ("seq",), key)
        early[c.seq] = c
        while warp.issued in early:
            self._check(warp, key, early.pop(warp.issued))
            if early:
                warp = self._ready_warp(key, next(iter(early.values())))

    def _ready_warp(self, key: WarpKey, c: Commit) -> Warp:
        for warp in self.core.ready:
            if (warp.group.id[1], warp.group.id[0], warp.index) == key[1:]:
                return warp
        raise Mismatch(
            f"{warp_name(key)} committed instruction {c.seq} at pc {c.pc}, but in the simulator "
            "it has not launched, has exited, or waits at a barrier",
            ("warp",),
            key,
        )

    def _check(self, warp: Warp, key: WarpKey, c: Commit) -> None:
        core, pc = self.core, warp.pc
        self._clock = c.clock
        core.advance(warp)  # a program error ends the run here, with its own message
        self.instructions += 1
        instr = core.isa.decode(core.words[pc])
        expected = self._expected
        record = to_record(c, instr, core.isa, core.target.warp_size, core.core_id)
        hide_unknown(record, expected)
        if self.trace:
            self.trace(record)
        fields = differing_fields(expected, record)
        lines = [f"    {f}: RTL {record[f]}, simulator {expected[f]}" for f in fields]
        if c.instr != core.words[pc]:
            fields.append("instr")
            lines.append(f"    instr: RTL {c.instr:016x}, program {core.words[pc]:016x}")
        if fields:
            where = f"{warp_name(warp_key(expected))} instruction {c.seq} pc {pc}"
            text = "\n".join([f"{where} `{format_instr(core.isa, instr)}` differs", *lines])
            raise Mismatch(text, tuple(fields), key)

    def finish(self) -> None:
        """Check that nothing is missing after the RTL says that the launch is over."""
        for key, early in self._early.items():
            if early:
                raise Mismatch(
                    f"{warp_name(key)} never committed the instruction before {min(early)}",
                    ("seq",),
                    key,
                )
        if self.core.ready:
            raise Mismatch(f"the launch ended too early: {self.progress()}", ("warp",))

    def fault(self, cause: int, bid_x: int, bid_y: int, warp_id: int, pc: int) -> None:
        """The RTL has stopped at an instruction that it calls wrong (ISS-043). It must be the next
        one of its warp, and the simulator must refuse it too. Always raises an error."""
        key = self.core.core_id, bid_y, bid_x, warp_id
        where = f"{warp_name(key)} pc {pc}"
        warp = self._ready_warp(key, Commit(pc=pc))
        if warp.pc == pc:
            try:
                self.core.advance(warp)
            except (SimError, IllegalInstruction) as e:
                e.add_note(f"The RTL reports it too, as fault {cause}.")
                raise
        raise Mismatch(
            f"the RTL reports fault {cause} at {where}, but the simulator does not", ("fault",), key
        )

    def progress(self) -> str:
        """The next instruction of each warp that can run, for reports about a stop."""
        warps = [
            f"{warp_name((self.core.core_id, w.group.id[1], w.group.id[0], w.index))} "
            f"at instruction {w.issued}, pc {w.pc}"
            for w in self.core.ready
        ]
        return "; ".join(warps) or "every warp has exited"
