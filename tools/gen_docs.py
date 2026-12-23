"""Sync spec/isa.yaml into the docs/isa.md tables.

Usage: python -m tools.gen_docs [--check]
"""

import re
import sys
from pathlib import Path

from sim.isa import Isa, Op, load

DOC_PATH = Path(__file__).resolve().parent.parent / "docs" / "isa.md"
BLOCK = re.compile(r"(<!-- gen:(\w+) -->\n).*?(<!-- /gen -->)", re.DOTALL)
PREFIX = {"pdst": "pd", "psrc": "ps", "sdst": "sd"}


def table(header: list[str], rows: list[list[str]]) -> str:
    def line(cells):
        return "| " + " | ".join(c.replace("|", r"\|") for c in cells) + " |\n"

    return line(header) + line([":---"] * len(header)) + "".join(line(r) for r in rows)


def tagged(entries, base: int, code_width: int = 0) -> str:
    """Names of types or sub-ops, marking those that raise the instruction's stage.

    A nonzero `code_width` puts each binary code before its name.
    """
    return ", ".join(
        (f"`{e.code:0{code_width}b}` " if code_width else "")
        + f"`{e.name}`"
        + (f" (S{e.stage})" if e.stage > base else "")
        for e in entries.values()
    )


def operand_text(op: Op) -> str:
    def label(name: str, kind: str) -> str:
        return PREFIX.get(kind, name[:2]) + (name[2:] if name.startswith("rs") else "")

    text = {n: n if n.startswith("imm") else label(n, k) for n, k in op.operands.items()}
    rendered = op.syntax.format(**text) if op.syntax else ", ".join(text.values())
    return f"`{rendered}`" if rendered else "—"


def types_table(isa: Isa, name: str) -> str:
    rows = [
        [f"`{t.code:03b}`", f"`{t.name}`", str(t.stage), t.desc]
        for t in isa.type_tables[name].values()
    ]
    return table(["`type`", "Mnemonic", "Stage", "Description"], rows)


def render(isa: Isa, block: str) -> str:
    if block in isa.type_tables:
        return types_table(isa, block)
    if block == "special":
        rows = [
            [f"`{r.id}`", f"`{r.name}`", "uniform" if r.uniform else "varying", r.desc]
            for r in isa.named
            if r.bits is None
        ]
        return table(["ID", "Name", "Per lane", "Description"], rows)
    if block == "constants":
        rows = [
            [f"`{r.id}`", f"`{r.name}`", f"`0x{r.bits:08X}`", str(r.stage)]
            for r in isa.named
            if r.bits is not None
        ]
        return table(["ID", "Name", "Bits", "Stage"], rows)
    if block == "instructions":
        rows = [
            [
                f"`0x{op.op:02X}`",
                f"`{op.name}`",
                str(op.stage),
                operand_text(op),
                tagged(op.types, op.stage) or "—",
                tagged(op.spaces, op.stage, isa.width("space")) or "—",
                op.semantics,
            ]
            for op in isa.ops
        ]
        header = ["Code", "Opcode", "Stage", "Operands", "`type`", "`space`", "Semantics"]
        return table(header, rows)
    raise ValueError(f"unknown generated block {block!r} in {DOC_PATH.name}")


def generate(text: str) -> str:
    isa = load()
    return BLOCK.sub(lambda m: m[1] + render(isa, m[2]) + m[3], text)


def main() -> int:
    old = DOC_PATH.read_text(encoding="utf-8")
    new = generate(old)
    if "--check" in sys.argv[1:]:
        if new != old:
            print("docs/isa.md is out of date; run `just docs`")
        return int(new != old)
    DOC_PATH.write_text(new, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
