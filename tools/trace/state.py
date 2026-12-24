"""Registers of one warp at any point, rebuilt from its writes."""

from dataclasses import dataclass

from tools.trace.reader import Program


@dataclass
class Register:
    """Known values per lane. A scalar register has one lane."""

    lanes: list
    type: str | None = None
    pc: int = 0


class WarpState:
    """Follows the records of a single warp."""

    def __init__(self, program: Program):
        self.program = program
        self.exec = (1 << program.target.warp_size) - 1
        self.registers: dict[str, Register] = {}
        self.last: dict | None = None

    def add(self, record: dict) -> None:
        self.last = record
        instr = self.program.executed(record)
        for name, value in record["rd_writes"].items():
            if name == "exec":
                self.exec = value
                continue
            lanes = value if isinstance(value, list) else [value]
            register = self.registers.setdefault(name, Register([None] * len(lanes)))
            for lane, written in enumerate(lanes):
                if written is not None:
                    register.lanes[lane] = written
            register.pc = record["pc"]
            register.type = self.program.result_type(instr)

    def values(self, name: str, type_: str | None = None) -> list[str]:
        """The value in each lane as text. `type_` overrides the type of the last write."""
        register = self.registers[name]
        return [self.program.format(value, type_ or register.type) for value in register.lanes]

    def names(self) -> list[str]:
        """Registers written so far: vector, scalar, then predicates."""
        return sorted(self.registers, key=lambda n: ("vsp".index(n[0]), int(n[1:])))
