"""Constants that go into the instructions that read them, and so need no register (ISA-090).

This happens before registers are chosen. A constant that is left has a register for the whole
program, or is loaded again in front of each use if there are too few.
"""

from collections.abc import Iterator

from lang.machine import Code, Node, Operand, Register

NUMBERS = frozenset("ADD SUB MUL MIN MAX AND OR XOR SHL SHR CMP SEL SHFL PACK FMA".split())
SWAP = frozenset("ADD MUL MIN MAX AND OR XOR FMA".split())  # both orders give the same


def use_immediates(code: Code, constants: list[Node]) -> list[Node]:
    """Change `code`, and return the constants that still need a register."""
    values = {id(load.result): load.imm for load in constants}
    left: set[int] = set()
    for node in _nodes(code):
        if _takes_number(node):
            _use(node, values)
        left |= {id(o.reg) for o in node.reads}
    return [load for load in constants if id(load.result) in left]


def _nodes(code: Code) -> Iterator[Node]:
    for item in code:
        if isinstance(item, Node):
            yield item
            yield from _nodes(item.edge)
            yield from _nodes(item.other)


def _takes_number(node: Node) -> bool:
    """Is there room in the word? The other forms of `FMA` and `PACK` need imm16 themselves."""
    if node.name == "FMA":
        return node.mods[0] == "f16"
    return node.name in NUMBERS and (node.name != "PACK" or "h16" in node.mods)


def _use(node: Node, values: dict[int, int]) -> None:
    def fits(o: Operand) -> bool:
        if not isinstance(o.reg, Register) or id(o.reg) not in values:
            return False
        bits = values[id(o.reg)]
        if node.mods[0] == "f16":
            return bits < 1 << 16
        return bits < 1 << 15 or bits >= (1 << 32) - (1 << 15)

    first, second, *others = node.reads
    if node.name in SWAP and fits(first) and not fits(second):
        first, second = second, first
    if fits(second):
        node.reads = [first, Operand(values[id(second.reg)], second.type), *others]
