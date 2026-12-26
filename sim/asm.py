"""Assembler: Python DSL, text parser, static type check and .hex export.

Both front ends build the same `Line` objects, and spec/isa.yaml supplies every name they accept.

    k = Kernel()
    i, n = k.sreg("u32"), k.sreg("u32")
    k.MOVI(n, 8)
    k.label("loop")
    k.SUB.u32(n, n, C.c_one)
    k.BRA.nz(n, "loop")
    k.EXIT()
    k.program().hex()

A number in the place of rs2 becomes an immediate: `k.ADD.i32(v, v, 100)` (ISA-090).

Command line: python -m sim.asm kernel.s -o kernel.hex
"""

import argparse
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from sim import f16
from sim.disasm import format_instr
from sim.isa import (
    ADDRESS,
    BRANCH_KINDS,
    IMMEDIATE_KINDS,
    OPTIONAL_KINDS,
    AsmError,
    IllegalInstruction,
    Instr,
    Isa,
    Op,
    load,
)
from sim.typecheck import check_types

WORD_MASK = 0xFFFFFFFF


@dataclass(frozen=True)
class Reg:
    """A register operand.

    `type` declares the type of the value held. With `cast`, it instead reinterprets the bits for
    one use (ISA-084).
    """

    id: int
    type: str | None = None
    cast: bool = False


@dataclass(frozen=True)
class Pred:
    """A predicate operand: bit 3 inverts, bits 2..0 select p0-p7."""

    code: int

    def __invert__(self) -> "Pred":
        return Pred(self.code ^ 8)


def bitcast(reg: Reg, type_: str) -> Reg:
    """Read the bits of `reg` as `type_`, for one use."""
    return replace(reg, type=_type_name(load(), type_), cast=True)


class _NamedRegisters:
    """Special registers and inline constants by name, such as `C.sr_tid_x` or `C.c_one`."""

    def __getattr__(self, name: str) -> Reg:
        try:
            return Reg(load().named_by_name[name].id)
        except KeyError:
            raise AttributeError(f"no special register or constant named {name}") from None


C = _NamedRegisters()
P0 = Pred(0)


@dataclass(frozen=True)
class Line:
    """One instruction with the assembly-time facts that its encoding leaves out."""

    instr: Instr
    where: str
    target: str | None = None  # label of the branch target
    regs: dict[str, Reg] = field(default_factory=dict)
    annotation: str | None = None  # result type written after the mnemonic


def _type_name(isa: Isa, text: str) -> str:
    for t in isa.type_tables["types"].values():
        if text in (t.name, t.alias):
            return t.name
    raise AsmError(f"unknown type {text}")


def _split_modifiers(op: Op, mods: list[str]) -> tuple[str | None, str | None]:
    """Split `.type.space` into type name, and sub-op or alias name."""
    rest = list(mods)
    type_, space = None, None
    if op.types:
        found = [t.name for t in op.types.values() if rest and rest[0] in (t.name, t.alias)]
        if not found:
            raise AsmError(f"{op.name} needs a type first: {', '.join(op.types)}")
        type_ = found[0]
        del rest[0]
    if op.spaces:
        implicit = next((s.name for s in op.spaces.values() if s.implicit), None)
        space = ".".join(rest) or implicit
        if space not in op.spaces and space not in op.aliases:
            raise AsmError(f"{op.name} needs one of: {', '.join([*op.spaces, *op.aliases])}")
    elif rest:
        raise AsmError(f"{op.name} does not take .{'.'.join(rest)}")
    return type_, space


def _operand_order(op: Op, space: str | None, type_: str | None) -> list[str]:
    """Operands to write for a sub-op or alias and a type, in text order."""
    alias = op.aliases.get(space)
    names = re.findall(r"{(\w+)}", op.template(alias.space if alias else space, type_))
    return [n for n in names if not (alias and n in alias.fixed)]


def build_line(
    isa: Isa,
    name: str,
    mods: list[str],
    operands: list[Reg | Pred | int | str],
    guard: Pred = P0,
    annotation: str | None = None,
    where: str = "",
) -> Line:
    """Build one line from operands given in text order."""
    op = isa.by_name.get(name)
    if op is None:
        raise AsmError(f"unknown instruction {name}")
    type_, space = _split_modifiers(op, mods)
    order = _operand_order(op, space, type_)
    if len(operands) == len(order) - 1 and op.operands[order[-1]] in OPTIONAL_KINDS:
        order.pop()
    if len(operands) != len(order):
        raise AsmError(f"{name} takes {len(order)} operands ({', '.join(order)})")
    given = dict(zip(order, operands, strict=True))

    if alias := op.aliases.get(space):
        space = alias.space
        given |= {n: Reg(isa.named_by_name[reg].id) for n, reg in alias.fixed.items()}
        if alias.swap:
            a, b = alias.swap
            given[a], given[b] = given[b], given[a]

    values, regs, target = {}, {}, None
    for operand, value in given.items():
        kind = op.operands[operand]
        if kind in IMMEDIATE_KINDS:
            if kind in BRANCH_KINDS and isinstance(value, str):
                target, value = value, 0
            if not isinstance(value, int):
                raise AsmError(f"{operand} must be a number")
            if kind == "u32" and -(1 << 31) <= value < 0:
                value &= WORD_MASK
            values["imm"] = value
        elif kind in ("pdst", "psrc"):
            if not isinstance(value, Pred):
                raise AsmError(f"{operand} must be a predicate")
            values[operand] = value.code
        else:
            if isinstance(value, int) and operand == "rs2":
                if not isa.takes_immediate(name, space, type_):
                    raise AsmError("rs2 cannot be a number, because imm16 has another use")
                if type_ != "f16" and value >> 31 == 1:  # the same bits as a negative number
                    value -= 1 << 32
                values |= {"rs2": isa.reg_imm, "imm": value}
                continue
            if not isinstance(value, Reg):
                hint = ". Only rs2 can be a number" if isinstance(value, int) else ""
                raise AsmError(f"{operand} must be a register{hint}")
            if value.id == isa.reg_imm:
                raise AsmError(f"write the number itself, not {isa.reg_name(value.id)}")
            if value.cast and kind != "src":
                raise AsmError(f"{operand} is a destination and cannot be bitcast")
            values[operand] = value.id
            regs[operand] = value
    if annotation:
        annotation = _type_name(isa, annotation)
    instr = Instr(name, type_, space, guard.code, **values)
    return Line(instr, where, target, regs, annotation)


@dataclass
class Program:
    """Assembled lines. Labels map a name to an instruction index."""

    isa: Isa
    lines: list[Line]
    labels: dict[str, int]

    def __post_init__(self) -> None:
        self.instrs = [self._resolve(pc, line) for pc, line in enumerate(self.lines)]

    def _resolve(self, pc: int, line: Line) -> Instr:
        instr = line.instr
        if line.target is None and self.isa.branch_offset(instr) is None:
            return instr
        if line.target is not None:
            if line.target not in self.labels:
                raise AsmError(f"{line.where}: undefined label {line.target}")
            instr = replace(instr, imm=self.labels[line.target] - (pc + 1))
        if not 0 <= pc + 1 + instr.imm < len(self.lines):
            raise AsmError(f"{line.where}: {instr.name} target is outside the program")
        return instr

    @property
    def vgpr_count(self) -> int:
        """Vector registers the program uses, for the kernel descriptor (ARCH-050)."""
        used = [reg.id for line in self.lines for reg in line.regs.values()]
        return max((r - self.isa.vgpr.start + 1 for r in used if r in self.isa.vgpr), default=0)

    def words(self) -> list[int]:
        """Encode without type checking."""
        words = []
        for line, instr in zip(self.lines, self.instrs, strict=True):
            try:
                words.append(self.isa.encode(instr))
            except IllegalInstruction as e:
                raise AsmError(f"{line.where}: {e}") from e
        return words

    def check(self) -> None:
        """Raise AsmError unless the program is legal and well typed."""
        self.words()
        check_types(self)

    def text(self) -> str:
        """Canonical text, one instruction per line, with branch offsets as numbers."""
        return "".join(format_instr(self.isa, i) + "\n" for i in self.instrs)

    def hex(self) -> str:
        """Checked program as `$readmemh` text: 16 hex digits and a comment per line."""
        self.check()
        rows = zip(self.words(), self.instrs, strict=True)
        return "".join(f"{word:016x} // {format_instr(self.isa, i)}\n" for word, i in rows)


class _Mnemonic:
    """Collects `.type.space` attributes, then emits when called."""

    def __init__(self, kernel: "Kernel", name: str, mods: tuple[str, ...] = ()):
        self._kernel, self._name, self._mods = kernel, name, mods

    def __getattr__(self, mod: str) -> "_Mnemonic":
        # `and` and `or` are Python keywords, so the DSL spells them `and_` and `or_`.
        return _Mnemonic(self._kernel, self._name, (*self._mods, mod.removesuffix("_")))

    def __call__(self, *operands: Reg | Pred | int | str, guard: Pred = P0) -> None:
        self._kernel.emit(self._name, list(self._mods), list(operands), guard)


class WarpIf:
    """Handle for an open `warp_if` block."""

    def __init__(self, kernel: "Kernel", save: Reg):
        self._kernel, self._save = kernel, save
        self._skip = kernel.new_label("else")
        self._has_else = False

    def otherwise(self) -> None:
        """Switch from the lanes where the condition held to the others."""
        if self._has_else:
            raise AsmError("warp_if already has an else part")
        self._has_else = True
        k = self._kernel
        k.label(self._skip)
        self._skip = k.new_label("endif")
        k.SETEXEC.xor(self._save, self._skip)


class Kernel:
    """Builds a program from Python. Mnemonics are attributes: `k.ADD.i32(rd, a, b, guard=~p)`."""

    def __init__(self, isa: Isa | None = None):
        self.isa = isa or load()
        self._lines: list[Line] = []
        self._labels: dict[str, int] = {}
        self._new_labels = 0
        self._free_v = list(self.isa.vgpr)
        self._free_s = list(self.isa.sgpr)
        self._free_p = list(range(1, 8))

    def __getattr__(self, name: str) -> _Mnemonic:
        if name.startswith("_") or name not in self.isa.by_name:
            raise AttributeError(f"no instruction named {name}")
        return _Mnemonic(self, name)

    def _take(self, pool: list[int], what: str) -> int:
        if not pool:
            raise AsmError(f"out of {what} registers")
        return pool.pop(0)

    def vreg(self, type_: str | None = None) -> Reg:
        """Allocate a vector register, optionally declaring the type it holds."""
        return Reg(self._take(self._free_v, "vector"), type_ and _type_name(self.isa, type_))

    def sreg(self, type_: str | None = None) -> Reg:
        """Allocate a scalar register, optionally declaring the type it holds."""
        return Reg(self._take(self._free_s, "scalar"), type_ and _type_name(self.isa, type_))

    def preg(self) -> Pred:
        """Allocate a predicate register."""
        return Pred(self._take(self._free_p, "predicate"))

    def free(self, *regs: Reg | Pred) -> None:
        """Return registers to the allocator, which hands out the lowest free one."""
        for r in regs:
            if isinstance(r, Pred):
                pool, index = self._free_p, r.code & 7
            else:
                pool, index = self._free_v if r.id in self.isa.vgpr else self._free_s, r.id
            if index in pool:
                raise AsmError("register is already free")
            pool.append(index)
            pool.sort()

    def new_label(self, hint: str) -> str:
        self._new_labels += 1
        return f"{hint}_{self._new_labels}"

    def label(self, name: str) -> None:
        """Name the next instruction."""
        if name in self._labels:
            raise AsmError(f"label {name} is already defined")
        self._labels[name] = len(self._lines)

    def emit(
        self,
        name: str,
        mods: list[str],
        operands: list[Reg | Pred | int | str],
        guard: Pred = P0,
        annotation: str | None = None,
    ) -> None:
        where = f"instruction {len(self._lines)}"
        try:
            line = build_line(self.isa, name, mods, operands, guard, annotation, where)
        except AsmError as e:
            raise AsmError(f"{where}: {e}") from None
        self._lines.append(line)

    @contextmanager
    def warp_if(self, cond: Pred) -> Iterator[WarpIf]:
        """Run the body only in lanes where `cond` holds (ARCH-030).

        Call `otherwise()` on the yielded handle to start the else part. The block uses one scalar
        register from the allocator until it closes.
        """
        save = self.sreg("u32")
        block = WarpIf(self, save)
        self.SAVEXEC(save, cond, block._skip)
        yield block
        self.label(block._skip)
        self.SETEXEC(save)
        self.free(save)

    def program(self) -> Program:
        return Program(self.isa, list(self._lines), dict(self._labels))


LABEL = re.compile(r"\.(\w+)\s*:\s*")
STATEMENT = re.compile(r"(?:@(\S+)\s+)?([A-Z_]+)((?:\.\w+)*)(?::([\w.]+))?(?:\s+(.*))?")
PRED = re.compile(r"(~?)p([0-7])")
NUMBERED = re.compile(r"([vs])(\d{1,3})")
F16_NUMBER = re.compile(r"(-?\d+(?:\.\d*)?(?:e[+-]?\d+)?)_f16")
NUMBER = re.compile(r"-?\d\w*")
BRACKETS = re.compile(r"\[([^\[\]]+)\]")


def _parse_pred(text: str) -> Pred:
    m = PRED.fullmatch(text)
    if not m:
        raise AsmError(f"{text} is not a predicate")
    return Pred(int(m[2]) | (8 if m[1] else 0))


def _parse_reg(isa: Isa, text: str) -> Reg:
    name, _, cast = text.partition(":")
    if m := NUMBERED.fullmatch(name):
        bank = isa.vgpr if m[1] == "v" else isa.sgpr
        if int(m[2]) >= len(bank):
            raise AsmError(f"no register {name}")
        reg = Reg(bank.start + int(m[2]))
    elif name in isa.named_by_name:
        reg = Reg(isa.named_by_name[name].id)
    else:
        raise AsmError(f"{name} is not a register")
    return replace(reg, type=_type_name(isa, cast), cast=True) if cast else reg


def _parse_operand(isa: Isa, kind: str, text: str) -> Reg | Pred | int | str:
    if kind in ("pdst", "psrc"):
        return _parse_pred(text)
    if kind in IMMEDIATE_KINDS:
        if kind in BRANCH_KINDS and text.startswith("."):
            return text[1:]
        try:
            return int(text, 0)
        except ValueError:
            raise AsmError(f"{text} is not a number") from None
    return _parse_reg(isa, text)


def _f16_bits(text: str, type_: str | None) -> int | None:
    """The bits of `1.5_f16`, where `type_` is wanted (ISA-083). None if it is something else."""
    m = F16_NUMBER.fullmatch(text)
    if not m:
        return None
    if type_ not in (None, "f16"):
        raise AsmError(f"{text} is no {type_}")
    try:
        return f16.from_text(m[1])
    except ValueError as e:
        raise AsmError(str(e)) from None


def _parse_source(isa: Isa, text: str, type_: str | None) -> Reg | int:
    """A register or a number, which `build_line` allows only as rs2 (ISA-090). For an f16, a
    decimal number is the value, with or without the suffix, and a hexadecimal one the bits."""
    suffix = "_f16" if type_ == "f16" and not text.endswith("_f16") else ""
    if (bits := _f16_bits(text + suffix, type_)) is not None:
        return bits
    return _parse_operand(isa, "s16", text) if NUMBER.fullmatch(text) else _parse_reg(isa, text)


def _whole_address(m: re.Match) -> str:
    """`[s0]`, `[s0 + 4]`, `[s0 + v0]` or `[4]` with all three parts (ISA-080)."""
    parts = [part.strip() for part in m[1].split("+")]
    offset = parts.pop() if re.match(r"-?\d", parts[-1]) else "0"
    if len(parts) > 2:
        return m[0]
    return f"[{' + '.join([*parts, 'sr_zero', 'sr_zero'][:2])} + {offset}]"


def _parse_statement(isa: Isa, text: str, where: str) -> Line:
    m = STATEMENT.fullmatch(text)
    if not m:
        raise AsmError("expected [@guard] OP[.type][.space] operands")
    guard, name, mods, annotation, rest = m.groups()
    op = isa.by_name.get(name)
    if op is None:
        raise AsmError(f"unknown instruction {name}")
    mods = mods.split(".")[1:]
    type_, space = _split_modifiers(op, mods)
    order = _operand_order(op, space, type_)

    alias = op.aliases.get(space)
    real = alias.space if alias else space
    template = op.template(real, type_)
    if alias and alias.fixed:
        template = ", ".join(f"{{{n}}}" for n in order)

    rest = (rest or "").strip()
    if ADDRESS in template:
        rest = BRACKETS.sub(_whole_address, rest)

    # Punctuation must match; the spaces around it are optional.
    def match(template: str) -> re.Match | None:
        pattern = r"\s*".join(
            rf"(?P<{token[1:-1]}>[^\s,+\[\]]+)" if len(token) > 1 else re.escape(token)
            for token in re.findall(r"{\w+}|\S", template)
        )
        return re.fullmatch(pattern, rest)

    operands, hint = match(template), ""
    if last := OPTIONAL_KINDS & set(op.used_operands(real, type_).values()):
        operands = operands or match(op.template(real, type_, short=True))
        hint = f"; the {'branch target' if 'opt_rel16' in last else 'last number'} is optional"
    if not operands:
        raise AsmError(f"{name} operands must look like: {template or '(none)'}{hint}")
    found = operands.groupdict()
    if name == "MOVI" and (bits := _f16_bits(found["imm32"], annotation)) is not None:
        annotation, found["imm32"] = "f16", str(bits)
    numbers = isa.takes_immediate(name, real, type_)
    values = [
        _parse_source(isa, found[n], type_)
        if numbers and op.operands[n] == "src"
        else _parse_operand(isa, op.operands[n], found[n])
        for n in order
        if n in found
    ]
    return build_line(
        isa, name, mods, values, _parse_pred(guard) if guard else P0, annotation, where
    )


def parse(source: str, isa: Isa | None = None) -> Program:
    """Assemble text (ISA-080, ISA-081) without type checking it."""
    isa = isa or load()
    lines: list[Line] = []
    labels: dict[str, int] = {}
    for number, raw in enumerate(source.splitlines(), 1):
        where = f"line {number}"
        text = raw.split("//")[0].strip()
        try:
            while m := LABEL.match(text):
                if m[1] in labels:
                    raise AsmError(f"label .{m[1]} is already defined")
                labels[m[1]] = len(lines)
                text = text[m.end() :]
            if text:
                lines.append(_parse_statement(isa, text, where))
        except AsmError as e:
            raise AsmError(f"{where}: {e}") from None
    return Program(isa, lines, labels)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sim.asm", description="Assemble a kernel to .hex")
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="default: standard output")
    args = parser.parse_args(argv)
    try:
        text = parse(args.source.read_text(encoding="utf-8")).hex()
    except AsmError as e:
        print(f"{args.source}: {e}", file=sys.stderr)
        return 1
    if args.output:
        args.output.write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
