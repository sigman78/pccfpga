"""64-bit instruction word to canonical assembly text (ISA-080).

Aliases, labels and type annotations are not encoded, so they never appear here.
"""

from sim.isa import MAX_STAGE, Instr, Isa


def pred_name(pred: int) -> str:
    """Name of a 4-bit predicate operand, where bit 3 inverts."""
    return f"{'~' if pred & 8 else ''}p{pred & 7}"


def format_instr(isa: Isa, i: Instr) -> str:
    op = isa.by_name[i.name]
    text, source = {}, None
    for name, kind in op.used_operands(i.space, i.type).items():
        if kind in ("pdst", "psrc"):
            text[name] = pred_name(getattr(i, name))
        elif kind == "format":
            source = isa.source_type(i).name
        elif name == "imm32":
            text[name] = f"{i.imm:#010x}"
        elif name == "imm16":
            text[name] = str(i.imm)
        else:
            text[name] = isa.reg_name(getattr(i, name)) + (".h" if name in i.high else "")

    space = i.space if i.space and not op.spaces[i.space].implicit else None
    mnemonic = ".".join(part for part in (i.name, i.type, source, space) if part)
    operands = op.template(i.space, i.type, short=i.imm == 0).format(**text)
    guard = f"@{pred_name(i.pred)} " if i.pred else ""
    return f"{guard}{mnemonic} {operands}".rstrip()


def disasm(isa: Isa, word: int, stage: int = MAX_STAGE) -> str:
    return format_instr(isa, isa.decode(word, stage))
