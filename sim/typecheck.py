"""Static register types (ISA-082 to ISA-087, ISA-089).

Each register write is a definition with a set of candidate types: one if the type is known, all of
them if it is untyped. A forward pass over the control-flow graph finds which definitions reach each
use. Every use then narrows the candidates of those definitions, and an empty set is a conflict.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sim.isa import AsmError, Instr

if TYPE_CHECKING:
    from sim.asm import Line, Program

INTEGERS = frozenset({"u32", "i32"})
HALVES = frozenset({"f16", "f16x2"})

Defs = dict[int, frozenset[int]]  # register -> instruction indexes that may have written it


@dataclass(frozen=True)
class State:
    """What may hold before an instruction.

    `active` covers lanes in EXEC and `inactive` the others. `full` means EXEC is known to be the
    launch mask, and `full_masks` are the sGPRs known to hold it.
    """

    active: Defs
    inactive: Defs
    full: bool
    full_masks: frozenset[int]


def _readable_as(types: frozenset[str]) -> frozenset[str]:
    """Types a source may have if `types` are asked for: f16 and f16x2 are the same (ISA-089)."""
    return types | HALVES if types & HALVES else types


def _union(a: Defs, b: Defs) -> Defs:
    return {reg: a.get(reg, frozenset()) | b.get(reg, frozenset()) for reg in a.keys() | b.keys()}


def _join(a: State | None, b: State) -> State:
    if a is None:
        return b
    return State(
        _union(a.active, b.active),
        _union(a.inactive, b.inactive),
        a.full and b.full,
        a.full_masks & b.full_masks,
    )


class _Checker:
    def __init__(self, program: Program):
        self.program = program
        self.isa = program.isa
        self.all_types = frozenset(self.isa.type_tables["types"])
        types = self.isa.type_tables["types"].values()
        self.frac = {t.name: t.frac for t in types if t.frac is not None}
        self.candidates: dict[int, frozenset[str]] = {}
        self.written: dict[int, frozenset[str]] = {}  # candidates before any use narrows them
        self.return_points = [pc + 1 for pc, i in enumerate(program.instrs) if i.name == "CALL"]

    def allowed(self, i: Instr, operand: str) -> frozenset[str]:
        """Types the instruction accepts or yields for one register operand."""
        op = self.isa.by_name[i.name]
        rule = op.static_rule(operand, i.space, i.type)
        if rule == "source":
            rule = self.isa.source_type(i).name
        elif rule in ("load", "store"):
            rule = getattr(op.types[i.type], rule)
        if rule == "fixed" and i.type not in self.frac:
            rule = i.type
        classes = {"any": self.all_types, "int": INTEGERS, "fixed": frozenset(self.frac)}
        types = classes.get(rule) or frozenset({rule})
        return types if operand == "rd" else _readable_as(types)

    def define(self, pc: int, line: Line) -> None:
        """Record the candidate types of the register that `line` writes."""
        reg = line.regs.get("rd")
        if reg is None:
            if line.annotation:
                raise AsmError(f"{line.where}: {line.instr.name} has no result to annotate")
            return
        result = self.allowed(line.instr, "rd")
        if line.annotation and len(result) == 1:
            raise AsmError(f"{line.where}: only untyped results can be annotated")
        for declared in filter(None, (line.annotation, reg.type)):
            if declared not in result and not (declared in HALVES and result <= HALVES):
                raise AsmError(
                    f"{line.where}: result is {self.show(result)}, "
                    f"but {self.isa.reg_name(reg.id)} is declared {declared}"
                )
            result = frozenset({declared})
        self.candidates[pc] = self.written[pc] = result

    def show(self, types: frozenset[str]) -> str:
        return " or ".join(sorted(types))

    def step(self, pc: int, state: State) -> State:
        i = self.program.instrs[pc]
        active, inactive = state.active, state.inactive
        full, masks = state.full, state.full_masks

        if i.name == "SAVEXEC":
            masks = masks | {i.rd} if full else masks - {i.rd}
            inactive, full = _union(active, inactive), False
        elif i.name == "SETEXEC":
            # Any lane may now be active, so its value may come from either side.
            full = i.space == "set" and i.rs1 in masks
            active = _union(active, inactive)
            inactive = {} if full else active

        if pc in self.candidates:
            here = frozenset({pc})
            if i.rd in self.isa.sgpr and i.name != "SAVEXEC":
                masks = masks - {i.rd}
            if i.pred and i.rd in self.isa.vgpr:
                here |= active.get(i.rd, frozenset())
            active = {**active, i.rd: here}
            if i.rd in self.isa.sgpr:
                inactive = {reg: defs for reg, defs in inactive.items() if reg != i.rd}
        return State(active, inactive, full, masks)

    def successors(self, pc: int) -> list[int]:
        i = self.program.instrs[pc]
        offset = self.isa.branch_offset(i)
        if i.name == "EXIT":
            return []
        if i.name == "RET":
            return self.return_points
        if offset is None:
            return [pc + 1]
        target = pc + 1 + offset
        return [target, pc + 1] if self.isa.is_conditional(i) else [target]

    def flow(self) -> dict[int, State]:
        """State before each reachable instruction."""
        states: dict[int, State] = {}
        size = len(self.program.instrs)
        pending = [(0, State({}, {}, True, frozenset()))] if size else []
        while pending:
            pc, incoming = pending.pop()
            if pc >= size:
                continue
            merged = _join(states.get(pc), incoming)
            if merged == states.get(pc):
                continue
            states[pc] = merged
            after = self.step(pc, merged)
            pending += [(successor, after) for successor in self.successors(pc)]
        return states

    def use(self, line: Line, operand: str, state: State) -> None:
        """Check one source register and narrow the definitions that reach it."""
        reg = line.regs[operand]
        name = self.isa.reg_name(reg.id)
        allowed = self.allowed(line.instr, operand)
        if reg.type:
            if reg.type not in allowed:
                raise AsmError(
                    f"{line.where}: {operand} of {line.instr.name} needs {self.show(allowed)}, "
                    f"but {name} is {reg.type}"
                )
            if reg.cast:
                return
            allowed = _readable_as(frozenset({reg.type}))
        if named := self.isa.named_by_id.get(reg.id):
            held = {"any": self.all_types, "int": INTEGERS}.get(named.static, {named.static})
            if not allowed & held:
                raise AsmError(
                    f"{line.where}: {operand} of {line.instr.name} needs {self.show(allowed)}, "
                    f"but {name} is {self.show(held)}"
                )
            return
        reaching = state.active.get(reg.id, frozenset())
        if line.instr.name == "SHFL" and operand == "rs1":
            reaching |= state.inactive.get(reg.id, frozenset())  # it reads any lane (ISA-075)
        for pc in sorted(reaching):
            narrowed = self.candidates[pc] & allowed
            if not narrowed:
                raise AsmError(
                    f"{line.where}: {operand} of {line.instr.name} needs {self.show(allowed)}, "
                    f"but {name} is {self.show(self.candidates[pc])} "
                    f"from {self.program.lines[pc].where}; use a bitcast to reinterpret it"
                )
            self.candidates[pc] = narrowed

    def fraction(self, line: Line, operand: str, state: State) -> int | None:
        """Fractional bits of an FMA factor, or None if any format would do.

        Only the way a value was written counts, not a type pinned by some other use (ISA-086).
        """
        reg = line.regs[operand]
        if reg.type:
            return self.frac[reg.type]
        if named := self.isa.named_by_id.get(reg.id):
            return {"any": None, "int": 0}.get(named.static, self.frac.get(named.static))
        types = frozenset().union(*(self.written[pc] for pc in state.active.get(reg.id, ())))
        if not types:
            return None  # never written, which the simulator reports
        if len(types) > 1:
            raise AsmError(
                f"{line.where}: {operand} of {line.instr.name} needs one known format, but "
                f"{self.isa.reg_name(reg.id)} may be {self.show(types)}; annotate where it is "
                f"written, or bitcast it"
            )
        return self.frac[next(iter(types))]

    def check_shift(self, line: Line, state: State) -> None:
        """Check `S = f1 + f2 - fd` (ISA-060)."""
        i = line.instr
        factors = [self.fraction(line, operand, state) for operand in ("rs1", "rs2")]
        if None in factors:
            return
        expected = sum(factors) - self.frac[i.type]
        if i.imm != expected:
            hint = "" if expected in self.isa.shifts else ", which cannot be encoded"
            raise AsmError(
                f"{line.where}: shift is {i.imm}, but {factors[0]} + {factors[1]} fractional bits "
                f"into {i.type} need {expected}{hint}"
            )

    def run(self) -> None:
        for pc, line in enumerate(self.program.lines):
            self.define(pc, line)
        for pc, state in sorted(self.flow().items()):
            line = self.program.lines[pc]
            for operand in line.regs:
                if operand != "rd":
                    self.use(line, operand, state)
            i = line.instr
            if "shift" in self.isa.by_name[i.name].used_operands(i.space, i.type).values():
                self.check_shift(line, state)


def check_types(program: Program) -> None:
    """Raise AsmError at the first use that conflicts with the type of the value it reads."""
    _Checker(program).run()
