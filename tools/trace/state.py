"""Registers of one warp at any point, rebuilt from its writes."""

from dataclasses import dataclass

from tools.trace.reader import Program


@dataclass
class Register:
    """Known halves per lane. A scalar register has one lane, and a predicate only low halves."""

    low: list
    high: list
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
            name, _, half = name.partition(".")
            lanes = value if isinstance(value, list) else [value]
            empty = [None] * len(lanes)
            register = self.registers.setdefault(name, Register(empty[:], empty[:]))
            for lane, written in enumerate(lanes):
                if written is None:
                    continue
                if name[0] == "p" or half == "l":
                    register.low[lane] = written
                elif half == "h":
                    register.high[lane] = written
                else:
                    register.low[lane], register.high[lane] = written & 0xFFFF, written >> 16
            register.pc = record["pc"]
            register.type = self.program.result_type(instr)

    def values(self, name: str, type_: str | None = None) -> list[str]:
        """The value in each lane as text. `type_` overrides the type of the last write."""
        register = self.registers[name]
        type_ = type_ or register.type
        texts = []
        for low, high in zip(register.low, register.high, strict=True):
            if isinstance(low, bool) or low is high is None:
                texts.append(self.program.format(low, None))
            elif low is None or high is None or type_ == "f16":
                halves = (self.program.format(half, "f16") for half in (low, high))
                texts.append("({} {})".format(*halves))
            else:
                texts.append(self.program.format(high << 16 | low, type_))
        return texts

    def names(self) -> list[str]:
        """Registers written so far: vector, scalar, then predicates."""
        return sorted(self.registers, key=lambda n: ("vsp".index(n[0]), int(n[1:])))
