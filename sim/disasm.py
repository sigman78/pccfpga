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


def f16_number(bits: int) -> str | None:
    """`1.5_f16`, which the assembler accepts too (ISA-083). None if it is not finite."""
    number = f16.to_text(bits) if bits < 1 << 16 else None
    return number and f"{number}_f16"


def format_instr(isa: Isa, i: Instr, result: str | None = None, *, numbers: bool = False) -> str:
    """With `numbers`, constants that are an f16 are shown as numbers and not as bits. For a MOVI,
    this needs the type of its `result`."""
    op = isa.by_name[i.name]
    text = {}
    for name, kind in op.used_operands(i.space, i.type).items():
        if kind in ("pdst", "psrc"):
            text[name] = pred_name(getattr(i, name))
        elif name == "imm32":
            text[name] = f"{i.imm:#010x}"
            if numbers and result == "f16":
                text[name] = f16_number(i.imm) or text[name]
        elif name == "imm16":
            text[name] = str(i.imm)
        elif getattr(i, name) == isa.reg_imm:  # ISA-090
            text[name] = f"{i.imm:#06x}" if i.type == "f16" else str(i.imm)
            if numbers and i.type == "f16":
                text[name] = f16_number(i.imm) or text[name]
        else:
            text[name] = isa.reg_name(getattr(i, name))

    space = i.space if i.space and not op.spaces[i.space].implicit else None
    mnemonic = ".".join(part for part in (i.name, i.type, space) if part)
    template = op.template(i.space, i.type, short=i.imm == 0)
    operands = template.replace(ADDRESS, address(isa, i)).format(**text)
    guard = f"@{pred_name(i.pred)} " if i.pred else ""
    return f"{guard}{mnemonic} {operands}".rstrip()


def disasm(isa: Isa, word: int) -> str:
    return format_instr(isa, isa.decode(word))
