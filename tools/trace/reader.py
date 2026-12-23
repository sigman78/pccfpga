"""Trace files, the program they belong to, and values as text."""

import json
import struct
from collections.abc import Iterator
from pathlib import Path

from sim.core import TRACES, read_hex
from sim.disasm import format_instr
from sim.isa import IllegalInstruction, Instr, load
from sim.sanitizers import open_trace
from sim.target import DEFAULT_TARGET, Target, load_target

WarpKey = tuple[int, int, int, int]  # core, workgroup y, workgroup x, warp: sorts in launch order


class TraceError(Exception):
    """The file cannot be analyzed. The message says why."""


def warp_key(record: dict) -> WarpKey:
    x, y = record["workgroup"]
    return record["core_id"], y, x, record["warp_id"]


def warp_name(key: WarpKey) -> str:
    """X/Y/N for warp N of workgroup (X, Y), as the --warp option takes it."""
    core, y, x, warp = key
    return f"{f'core {core} ' if core else ''}warp {x}/{y}/{warp}"


def recorded_traces() -> list[Path]:
    """Traces in build/trace, the newest first."""
    found = [*TRACES.glob("*.jsonl"), *TRACES.glob("*.jsonl.gz")]
    return sorted(found, key=lambda path: path.stat().st_mtime, reverse=True)


def trace_label(path: Path) -> str:
    return path.name.removesuffix(".gz").removesuffix(".jsonl")


def find_trace(name: str | None) -> Path:
    """Find a trace by path or by its name in build/trace. None selects the newest one.

    The launch number may be left out if there is only one launch.
    """
    if name and Path(name).is_file():
        return Path(name)
    traces = recorded_traces()
    if name is None and traces:
        return traces[0]
    found = [path for path in traces if trace_label(path) == name]
    found = found or [path for path in traces if trace_label(path).rpartition("-")[0] == name]
    if len(found) == 1:
        return found[0]
    if found:
        names = ", ".join(sorted(map(trace_label, found)))
        raise TraceError(f"{name} is not unique; choose one of {names}")
    known = ", ".join(sorted(map(trace_label, traces))) or "none"
    what = f"no trace named {name}" if name else "no trace"
    raise TraceError(f"{what} in {TRACES}; recorded: {known}. Record one with --trace")


class Program:
    """Decoded instructions by pc."""

    def __init__(self, words: list[int], target: Target):
        self.words, self.target = words, target
        self.isa = load()
        self._instrs: dict[int, Instr | None] = {}

    def instr(self, pc: int) -> Instr | None:
        """The instruction at `pc`, or None if there is no legal one."""
        if pc not in self._instrs:
            try:
                self._instrs[pc] = self.isa.decode(self.words[pc])
            except (IllegalInstruction, IndexError):
                self._instrs[pc] = None
        return self._instrs[pc]

    def executed(self, record: dict) -> Instr:
        """The instruction of a record, which must be legal."""
        instr = self.instr(record["pc"])
        if instr is None:
            raise TraceError(f"the program has no legal instruction at pc {record['pc']}")
        return instr

    def text(self, pc: int) -> str:
        instr = self.instr(pc)
        return format_instr(self.isa, instr) if instr else "(no legal instruction)"

    def branch_target(self, pc: int) -> int | None:
        """Destination of a branch or call. None also stands for an EXEC write without a target."""
        instr = self.instr(pc)
        offset = self.isa.branch_offset(instr) if instr else None
        return None if offset is None else pc + 1 + offset

    def is_conditional(self, pc: int) -> bool:
        """True for a branch that may also go on to the next instruction."""
        return self.branch_target(pc) is not None and self.isa.is_conditional(self.instr(pc))

    def result_type(self, instr: Instr) -> str | None:
        """Type of the value written to `rd`, or None for raw bits."""
        op = self.isa.by_name[instr.name]
        rule = op.static_rule("rd", instr.space, instr.type)
        if rule == "load":
            rule = op.types[instr.type].load
        return rule if rule in self.isa.type_tables["types"] else None

    def format(self, value: int | bool | None, type_: str | None) -> str:
        """A register, predicate or memory value as text. `type_` None means raw bits."""
        if value is None:
            return "-"
        if isinstance(value, bool):
            return str(int(value))
        if type_ is None:
            return f"{value:#x}"
        if type_ == "u32":
            return str(value) if value < 1 << 20 else f"{value:#x}"
        if type_ == "f16":
            return f"{struct.unpack('<e', struct.pack('<H', value))[0]:.5g}"
        if type_ == "f16x2":
            return f"({self.format(value & 0xFFFF, 'f16')} {self.format(value >> 16, 'f16')})"
        signed = value - (1 << 32) if value >> 31 else value
        frac = self.isa.type_tables["types"][type_].frac
        return f"{signed / 2**frac:.8g}" if frac else str(signed)


class Trace:
    """A trace file. Iterating yields its records in issue order, without loading them all.

    `end` is known after an iteration: "exit", "fault" or "incomplete". After a fault, `faulting`
    holds the workgroup and warp number. A trace without the header
    line that sim/core.py writes, such as one from RTL, needs `program` and uses `target`, or takes
    both from `fallback`.
    """

    def __init__(
        self,
        path: Path,
        program: Path | None = None,
        target: str | None = None,
        fallback: "Trace | None" = None,
    ):
        self.path = path
        self.end, self.message = "incomplete", ""
        self.counters: dict | None = None  # of the hardware, from the last line (SIM-013)
        self.faulting: tuple[list[int], int] | None = None
        with open_trace(path, "r") as file:
            first = self._parse(file.readline(), 1)
        self.header = first if "trace" in first else {}
        if self.header and self.header["trace"] != 1:
            raise TraceError(f"{path}: unknown trace version {self.header['trace']}")
        if program:
            words = read_hex(program.read_text(encoding="utf-8"))
        elif self.header:
            words = [int(word, 16) for word in self.header["program"]]
        elif fallback:
            words = fallback.program.words
            target = target or fallback.program.target.name
        else:
            raise TraceError(f"{path} does not contain its program; give it with --program")
        name = target or self.header.get("target", DEFAULT_TARGET)
        self.program = Program(words, load_target(name))

    def _parse(self, line: str, number: int) -> dict:
        try:
            record = json.loads(line)
        except ValueError:
            record = None
        if not isinstance(record, dict):
            raise TraceError(f"{self.path}: line {number} is not a trace record")
        return record

    def __iter__(self) -> Iterator[dict]:
        self.end, self.message = "incomplete", ""
        with open_trace(self.path, "r") as file:
            for number, line in enumerate(file, 1):
                if not line.endswith("\n"):
                    return  # the writer was stopped in the middle of a line
                record = self._parse(line, number)
                if "end" in record:
                    self.end, self.message = record["end"], record.get("message", "")
                    self.counters = record.get("counters")
                    if self.end == "fault":
                        self.faulting = record["workgroup"], record["warp_id"]
                elif "trace" not in record:
                    yield record

    def outcome(self) -> str:
        """How the run ended, for the user."""
        if self.end == "exit":
            return "ran to completion"
        return f"{self.end}: {self.message}" if self.message else f"the trace is {self.end}"
