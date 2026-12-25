"""64-bit instruction word to canonical assembly text (ISA-080).

Aliases, labels and type annotations are not encoded, so they never appear here.
"""

from sim import f16
from sim.isa import ADDRESS, Instr, Isa


def pred_name(pred: int) -> str:
    """Name of a 4-bit predicate operand, where bit 3 inverts."""
    return f"{'~' if pred & 8 else ''}p{pred & 7}"


def address(isa: Isa, i: Instr) -> str:
    """The parts of an address that add something. `sr_zero` stays only in front of a register."""
    parts = [isa.reg_name(i.rs1), isa.reg_name(i.rs2)]
    while parts and parts[-1] == "sr_zero":
        parts.pop()
    if i.imm or not parts:
        parts.append(str(i.imm))
    return " + ".join(parts)


def format_instr(isa: Isa, i: Instr, result: str | None = None) -> str:
    """`result` is the type of the result, if it is known. It only shows the f16 of a MOVI as a
    number, `MOVI v0, 1.5_f16`, which the assembler accepts too (ISA-083)."""
    op = isa.by_name[i.name]
    text = {}
    for name, kind in op.used_operands(i.space, i.type).items():
        if kind in ("pdst", "psrc"):
            text[name] = pred_name(getattr(i, name))
        elif name == "imm32":
            text[name] = f"{i.imm:#010x}"
        elif name == "imm16":
            text[name] = str(i.imm)
        else:
            text[name] = isa.reg_name(getattr(i, name))

    space = i.space if i.space and not op.spaces[i.space].implicit else None
    mnemonic = ".".join(part for part in (i.name, i.type, space) if part)
    template = op.template(i.space, i.type, short=i.imm == 0)
    operands = template.replace(ADDRESS, address(isa, i)).format(**text)
    if i.name == "MOVI" and result == "f16" and i.imm < 1 << 16 and (number := f16.to_text(i.imm)):
        operands = f"{text['rd']}, {number}_f16"
    guard = f"@{pred_name(i.pred)} " if i.pred else ""
    return f"{guard}{mnemonic} {operands}".rstrip()


def disasm(isa: Isa, word: int) -> str:
    return format_instr(isa, isa.decode(word))
