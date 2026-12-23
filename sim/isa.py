"""Encode/decode tables driven by spec/isa.yaml.

`Isa.encode` and `Isa.decode` share one legality check, so any word that decodes re-encodes to the
same 64 bits, and every other word raises `IllegalInstruction` (ISA-003).
"""

from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import yaml

SPEC_PATH = Path(__file__).resolve().parent.parent / "spec" / "isa.yaml"
MAX_STAGE = 3
PRED_NEVER = 0b1000  # inverted p0

REGISTER_KINDS = {"dst", "vdst", "sdst", "src"}
BRANCH_KINDS = {"rel16", "opt_rel16"}  # the text may leave out an `opt_rel16` of 0 (ISA-044)
IMMEDIATE_KINDS = BRANCH_KINDS | {"s16", "shift", "format", "alpha", "lane", "u32"}
OPERAND_KINDS = REGISTER_KINDS | IMMEDIATE_KINDS | {"pdst", "psrc"}
EXEC_CLASSES = {"by_rd", "vector", "control"}


class SpecError(ValueError):
    """spec/isa.yaml contradicts itself."""


class IllegalInstruction(ValueError):
    """An instruction or word that the ISA does not allow."""


class AsmError(ValueError):
    """Assembly source is malformed, illegal or badly typed."""


@dataclass(frozen=True)
class Instr:
    """One decoded instruction. Fields it does not use are 0 or None."""

    name: str
    type: str | None = None
    space: str | None = None
    pred: int = 0
    rd: int = 0
    rs1: int = 0
    rs2: int = 0
    rs3: int = 0
    imm: int = 0  # without the half selectors
    high: frozenset[str] = frozenset()  # f16 operands that use the high half (ISA-070)


@dataclass(frozen=True)
class Type:
    name: str
    code: int
    stage: int
    desc: str
    alias: str | None = None
    load: str | None = None
    store: str | None = None
    bytes: int | None = None
    frac: int | None = None


@dataclass(frozen=True)
class Space:
    name: str
    code: int
    stage: int = 0
    unused: tuple[str, ...] = ()
    implicit: bool = False
    types: tuple[str, ...] = ()  # empty: every type of the instruction
    operand_types: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Alias:
    """An assembler-only sub-op that stands for a real one."""

    space: str
    fixed: dict[str, str] = field(default_factory=dict)
    swap: tuple[str, ...] = ()


@dataclass(frozen=True)
class Register:
    """A special register or inline constant. `bits` is None for special registers."""

    id: int
    name: str
    stage: int
    uniform: bool = True
    bits: int | None = None
    static: str = "int"
    desc: str = ""


@dataclass(frozen=True)
class Op:
    name: str
    op: int
    stage: int
    exec: str
    semantics: str
    types: dict[str, Type] = field(default_factory=dict)
    spaces: dict[str, Space] = field(default_factory=dict)
    aliases: dict[str, Alias] = field(default_factory=dict)
    operands: dict[str, str] = field(default_factory=dict)
    operand_types: dict[str, str] = field(default_factory=dict)
    halves: dict[str, int] = field(default_factory=dict)
    syntax: str | None = None

    def used_operands(self, space: str | None, type_: str | None = None) -> dict[str, str]:
        """Operands encoded by the given sub-op and type."""
        unused = self.spaces[space].unused if space else ()
        no_shift = type_ is not None and self.types[type_].frac is None
        return {
            name: kind
            for name, kind in self.operands.items()
            if name not in unused and not (kind == "shift" and no_shift)
        }

    def static_rule(self, operand: str, space: str | None, default: str | None) -> str | None:
        """Entry of `operand_types` for one operand of the given sub-op."""
        override = self.spaces[space].operand_types if space else {}
        return override.get(operand) or self.operand_types.get(operand, default)

    def template(self, space: str | None, type_: str | None = None, short: bool = False) -> str:
        """Operand text of the given sub-op and type, with a {field} placeholder per operand.

        `short` leaves out an optional branch target.
        """
        operands = self.used_operands(space, type_).items()
        # A source format is written in the mnemonic instead.
        hidden = {"format", "opt_rel16"} if short else {"format"}
        return self.syntax or ", ".join(f"{{{name}}}" for name, k in operands if k not in hidden)


class Isa:
    def __init__(self, spec: dict):
        self.rev: str = spec["rev"]
        self.fields: dict[str, tuple[int, int]] = {k: tuple(v) for k, v in spec["fields"].items()}
        self.overlays: dict[str, tuple[int, int]] = {
            k: tuple(v) for k, v in spec["overlays"].items()
        }
        self.shifts: list[int] = spec["shifts"]
        self.type_tables = {
            table: {t["name"]: Type(**t) for t in spec[table]} for table in ("types", "mem_types")
        }
        regs = spec["registers"]
        self.vgpr = range(regs["vgpr"][0], regs["vgpr"][1] + 1)
        self.sgpr = range(regs["sgpr"][0], regs["sgpr"][1] + 1)
        self.named = [Register(**r) for r in regs["special"] + regs["constants"]]
        self.named_by_id = {r.id: r for r in self.named}
        self.named_by_name = {r.name: r for r in self.named}
        self.reg_zero = self.named_by_name["sr_zero"].id
        self.ops = [self._load_op(entry) for entry in spec["instructions"]]
        self.by_name = {op.name: op for op in self.ops}
        self.by_code = {op.op: op for op in self.ops}
        self.reserved_opcodes: dict[str, int] = spec["reserved_opcodes"]
        self._check_spec(spec)

    def _load_op(self, entry: dict) -> Op:
        entry = dict(entry)
        table = self.type_tables[entry.pop("type_table", "types")]
        try:
            entry["types"] = {name: table[name] for name in entry.get("types", [])}
        except KeyError as e:
            raise SpecError(f"{entry['name']}: unknown type {e}") from None
        entry["spaces"] = {
            name: Space(name, **s | {k: tuple(s.get(k, ())) for k in ("unused", "types")})
            for name, s in entry.get("spaces", {}).items()
        }
        entry["aliases"] = {name: Alias(**a) for name, a in entry.get("aliases", {}).items()}
        return Op(**entry)

    def _check_spec(self, spec: dict) -> None:
        def unique(what: str, values: list) -> None:
            dupes = {v for v in values if values.count(v) > 1}
            if dupes:
                raise SpecError(f"duplicate {what}: {sorted(dupes)}")

        def fits(what: str, value: int, field_name: str) -> None:
            if not 0 <= value < 1 << self.width(field_name):
                raise SpecError(f"{what}: {value} does not fit in field {field_name}")

        bits = [b for msb, lsb in self.fields.values() for b in range(lsb, msb + 1)]
        if sorted(bits) != list(range(64)):
            raise SpecError("fields must be disjoint and cover bits 63..0")

        unique("instruction name", [op.name for op in self.ops] + list(self.reserved_opcodes))
        opcodes = [op.op for op in self.ops] + list(self.reserved_opcodes.values())
        unique("opcode", opcodes)
        if 0 in opcodes:
            raise SpecError("opcode 0x00 must stay illegal")
        for code in opcodes:
            fits("opcode", code, "op")

        for table, types in self.type_tables.items():
            unique(f"{table} name", [t["name"] for t in spec[table]])
            unique(f"{table} code", [t.code for t in types.values()])
            for t in types.values():
                fits(t.name, t.code, "type")

        unique("register name", [r.name for r in self.named])
        unique("register id", [*self.vgpr, *self.sgpr, *(r.id for r in self.named)])
        for r in self.named:
            fits(r.name, r.id, "rs1")

        stages = [x.stage for x in [*self.ops, *self.named]]
        stages += [t.stage for types in self.type_tables.values() for t in types.values()]
        stages += [s.stage for op in self.ops for s in op.spaces.values()]
        if not set(stages) <= set(range(MAX_STAGE + 1)):
            raise SpecError(f"stages must be 0..{MAX_STAGE}")

        for op in self.ops:
            if op.exec not in EXEC_CLASSES:
                raise SpecError(f"{op.name}: unknown exec class {op.exec}")
            if not set(op.operands.values()) <= OPERAND_KINDS:
                raise SpecError(f"{op.name}: unknown operand kind")
            unique(f"{op.name} sub-op code", [s.code for s in op.spaces.values()])
            for s in op.spaces.values():
                fits(f"{op.name}.{s.name}", s.code, "space")
                if not set(s.unused) <= set(op.operands):
                    raise SpecError(f"{op.name}.{s.name}: drops an operand it does not have")
                if not set(s.types) <= set(op.types):
                    raise SpecError(f"{op.name}.{s.name}: allows a type it does not have")
                if not set(s.operand_types) <= set(op.used_operands(s.name)):
                    raise SpecError(f"{op.name}.{s.name}: types an operand it does not have")
            statics = {*self.type_tables["types"], "int", "any", "fixed", "source", "load", "store"}
            if not set(op.operand_types) <= set(op.operands):
                raise SpecError(f"{op.name}: types an operand it does not have")
            overrides = [r for s in op.spaces.values() for r in s.operand_types.values()]
            if not {*op.operand_types.values(), *overrides} <= statics:
                raise SpecError(f"{op.name}: unknown static type")
            unique(f"{op.name} half selector bit", list(op.halves.values()))
            if not set(op.halves) <= set(op.operands) or "f16" not in op.types and op.halves:
                raise SpecError(f"{op.name}: selects halves of an operand it does not have")
            for name, alias in op.aliases.items():
                named = set(alias.fixed) | set(alias.swap)
                if name in op.spaces or alias.space not in op.spaces:
                    raise SpecError(f"{op.name}.{name}: bad alias")
                if not named <= set(op.used_operands(alias.space)):
                    raise SpecError(f"{op.name}.{name}: names an operand it does not have")
            used = [b for name in op.operands for b in self._bits(name)]
            unique(f"{op.name} operand bit", used)

    def _span(self, name: str) -> tuple[int, int]:
        return self.fields.get(name) or self.overlays[name]

    def _bits(self, name: str) -> range:
        msb, lsb = self._span(name)
        return range(lsb, msb + 1)

    def width(self, name: str) -> int:
        return len(self._bits(name))

    def _extract(self, word: int, name: str) -> int:
        return word >> self._span(name)[1] & (1 << self.width(name)) - 1

    def is_scalar(self, i: Instr) -> bool:
        """True if the instruction runs once per warp, ignoring EXEC."""
        exec_class = self.by_name[i.name].exec
        return exec_class == "control" or (exec_class == "by_rd" and i.rd in self.sgpr)

    def branch_offset(self, i: Instr) -> int | None:
        """Offset of a branch or call, or None if the next instruction always follows."""
        kind = self.by_name[i.name].operands.get("imm16")
        return i.imm if kind == "rel16" or (kind == "opt_rel16" and i.imm) else None

    def is_conditional(self, i: Instr) -> bool:
        """True if a branch may also go on to the next instruction."""
        return i.name != "CALL" and i.space != "always"

    def source_type(self, i: Instr) -> Type | None:
        """Source format of a conversion, or None if its code is not legal."""
        types = self.by_name[i.name].types.values()
        return next((t for t in types if t.code == i.imm), None)

    def half_operands(self, i: Instr) -> list[str]:
        """Operands of type f16 that live in one half of a register."""
        op = self.by_name[i.name]

        def type_name(operand: str) -> str | None:
            if op.static_rule(operand, i.space, None) != "source":
                return i.type
            source = self.source_type(i)
            return source and source.name

        return [name for name in op.halves if type_name(name) == "f16"]

    def check(self, i: Instr, stage: int = MAX_STAGE) -> None:
        """Raise IllegalInstruction unless `i` is legal at `stage`."""

        def bad(why: str):
            return IllegalInstruction(f"{i.name}: {why}")

        op = self.by_name.get(i.name)
        if op is None:
            raise bad("unknown instruction")
        needed = op.stage

        for what, value, legal in (("type", i.type, op.types), ("sub-op", i.space, op.spaces)):
            if legal and value not in legal:
                raise bad(f"illegal {what} {value}; expected one of {', '.join(legal)}")
            if not legal and value is not None:
                raise bad(f"takes no {what}")
            if legal:
                needed = max(needed, legal[value].stage)

        if i.space and op.spaces[i.space].types and i.type not in op.spaces[i.space].types:
            legal = ", ".join(op.spaces[i.space].types)
            raise bad(f"illegal type {i.type} for {i.space}; expected one of {legal}")

        scalar = self.is_scalar(i)
        if not 0 <= i.pred < 1 << self.width("pred"):
            raise bad(f"predicate {i.pred} out of range")
        if i.pred == PRED_NEVER:
            raise bad("predicate ~p0 is illegal")
        if scalar and i.pred:
            raise bad("scalar and control instructions cannot be predicated")

        used = op.used_operands(i.space, i.type)
        for name in ("rd", "rs1", "rs2", "rs3"):
            value = getattr(i, name)
            if name not in used:
                if value:
                    raise bad(f"unused field {name} must be 0")
                continue
            kind = used[name]
            if kind == "pdst" and not 1 <= value <= 7:
                raise bad(f"{name} must be p1-p7")
            if kind == "psrc" and not 0 <= value <= 15:
                raise bad(f"{name} must be a predicate source")
            if kind in REGISTER_KINDS:
                needed = max(needed, self._check_register(bad, name, kind, value, scalar))

        imm_kind = used.get("imm16") or used.get("imm32")
        low, high = {
            None: (0, 0),
            "s16": (-(1 << 15), (1 << 15) - 1),
            "rel16": (-(1 << 15), (1 << 15) - 1),
            "opt_rel16": (-(1 << 15), (1 << 15) - 1),
            "shift": (0, max(self.shifts)),
            "format": (0, (1 << 16) - 1),
            "alpha": (0, 255),
            "lane": (0, 4 // (op.types[i.type].bytes or 4) - 1 if i.type else 0),
            "u32": (0, (1 << 32) - 1),
        }[imm_kind]
        if not low <= i.imm <= high:
            raise bad(f"immediate {i.imm} outside {low}..{high}")
        if imm_kind == "shift" and i.imm not in self.shifts:
            raise bad(f"shift must be one of {', '.join(map(str, self.shifts))}")
        if imm_kind == "format":
            source = self.source_type(i)
            if source is None or source.name == i.type:
                raise bad(f"illegal source format code {i.imm} for {i.type}")
            needed = max(needed, source.stage)
        if wrong := sorted(i.high - set(self.half_operands(i))):
            raise bad(f"{wrong[0]} is not f16, so it has no high half to select")
        if needed > stage:
            raise bad(f"needs stage {needed}, but the limit is {stage}")

    def _check_register(self, bad, name: str, kind: str, reg: int, scalar: bool) -> int:
        """Check one register operand and return the stage it needs."""
        named = self.named_by_id.get(reg)
        if reg not in self.vgpr and reg not in self.sgpr and named is None:
            raise bad(f"{name} is reserved register {reg}")
        if kind == "src":
            if scalar and (reg in self.vgpr or (named and not named.uniform)):
                raise bad(f"{name} must be uniform, not {self.reg_name(reg)}")
            return named.stage if named else 0
        writable = {
            "dst": reg in self.vgpr or reg in self.sgpr or reg == self.reg_zero,
            "vdst": reg in self.vgpr or reg == self.reg_zero,
            "sdst": reg in self.sgpr,
        }[kind]
        if not writable:
            raise bad(f"cannot write {self.reg_name(reg)}")
        return 0

    def reg_name(self, reg: int) -> str:
        if reg in self.vgpr:
            return f"v{reg - self.vgpr.start}"
        if reg in self.sgpr:
            return f"s{reg - self.sgpr.start}"
        return self.named_by_id[reg].name

    def encode(self, i: Instr, stage: int = MAX_STAGE) -> int:
        self.check(i, stage)
        op = self.by_name[i.name]
        values = {"op": op.op, "pred": i.pred, "rd": i.rd, "rs1": i.rs1, "rs2": i.rs2, "rs3": i.rs3}
        values["type"] = op.types[i.type].code if i.type else 0
        values["space"] = op.spaces[i.space].code if i.space else 0
        selectors = sum(1 << op.halves[name] for name in i.high)
        values["imm32" if "imm32" in op.operands else "imm16"] = i.imm | selectors
        word = 0
        for name, value in values.items():
            word |= (value & (1 << self.width(name)) - 1) << self._span(name)[1]
        return word

    def decode(self, word: int, stage: int = MAX_STAGE) -> Instr:
        if not 0 <= word < 1 << 64:
            raise IllegalInstruction(f"{word:#x} is not a 64-bit word")
        raw = {name: self._extract(word, name) for name in self.fields}
        op = self.by_code.get(raw["op"])
        if op is None:
            raise IllegalInstruction(f"illegal opcode {raw['op']:#04x} in {word:#018x}")

        def modifier(what: str, legal: dict) -> str | None:
            for entry in legal.values():
                if entry.code == raw[what]:
                    return entry.name
            if legal or raw[what]:
                raise IllegalInstruction(f"{op.name}: reserved {what} code {raw[what]}")
            return None

        regs = {name: raw[name] for name in ("rd", "rs1", "rs2", "rs3")}
        if "imm32" in op.operands:
            imm = self._extract(word, "imm32")
            regs["rs2"] = regs["rs3"] = 0
        else:
            imm = raw["imm16"]
            if op.operands.get("imm16") in {"s16", *BRANCH_KINDS} and imm >> 15:
                imm -= 1 << 16
        type_, space = modifier("type", op.types), modifier("space", op.spaces)
        high = frozenset()
        if type_ == "f16" or "format" in op.operands.values():
            high = frozenset(name for name, bit in op.halves.items() if imm >> bit & 1)
            imm -= sum(1 << op.halves[name] for name in high)
        i = Instr(op.name, type_, space, raw["pred"], **regs, imm=imm, high=high)
        self.check(i, stage)
        return i


@cache
def load() -> Isa:
    """The ISA described by spec/isa.yaml."""
    return Isa(yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8")))
