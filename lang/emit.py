"""The last step: instructions with registers become a `Program`, without needless branches."""

from dataclasses import replace
from typing import NamedTuple

from lang.immediates import use_immediates
from lang.ir import Array, Block, Value, walk
from lang.machine import Code, Label, Lowering, Node, Operand, Register
from lang.registers import allocate, same_kind
from lang.schedule import MOVABLE, schedule
from lang.source import CompileError, Position
from sim.asm import P0, C, Kernel, Pred, Program, Reg, bitcast
from tools.trace.cost import Costs

OPPOSITE = {"z": "nz", "nz": "z"}


class Origin(NamedTuple):
    """Where in the source an instruction comes from, and the array that it reads or writes."""

    at: Position | None
    array: Array | None


Places = list[Origin]


def emit(program: Block, costs: Costs) -> tuple[Program, Places]:
    # The allocator changes nodes, so each try has its own.
    code = _lower(program)
    check_length(program, _at_least(code), costs, "at least ")
    code, numbers = _number(code)
    try:
        faster = _number(schedule(_lower(program), costs))
    except CompileError:  # values that live longer need more registers
        faster = None
    if faster and len(faster[0]) <= len(code):  # they may also need copies, or loads again
        code, numbers = faster
    check_length(program, sum(isinstance(i, Node) for i in code), costs)
    return _Writer(numbers).write(code)


def _at_least(code: Code) -> int:
    """How many instructions stay for sure. The registers decide about copies and branches."""
    count, reached = 0, True
    for item in code:
        if isinstance(item, Label):
            reached = True
        elif reached:
            count += item.name in MOVABLE and item.name != "COPY"
            reached = item.name != "EXIT" and (item.name != "BRA" or bool(item.mods))
    return count


def check_length(program: Block, count: int, costs: Costs, about: str = "") -> None:
    """Refuse a program that does not fit, and name the loop that makes it long."""
    room = costs.target.imem_depth
    if count <= room:
        return
    message = f"the program has {about}{count} instructions, but there is room for {room}"
    loops: dict[Position, tuple[int, int]] = {}  # a function has its loops at each of its calls
    for at, rounds, size in program.written:
        before = loops.get(at, (0, 0))
        loops[at] = before[0] + size, before[1] + rounds
    # The outer one of two loops comes later. It is the better answer if both are equally long.
    longest = max(reversed(loops), key=lambda at: loops[at][0], default=None)
    operations = sum(isinstance(i, Value) for i in walk(program))
    if longest and 2 * loops[longest][0] > operations:
        rounds = loops[longest][1]
        message += f"; this loop is written out, which makes {rounds} rounds in all"
        raise CompileError(message, longest)
    at = next((i.at for i in walk(program) if isinstance(i, Value) and i.at), None)
    raise CompileError(message, at) if at else ValueError(message)


def _lower(program: Block) -> Code:
    lowering = Lowering(program)
    return use_immediates(lowering.code, lowering.constants) + lowering.code


def _number(code: Code) -> tuple[Code, dict[int, int]]:
    code, numbers = allocate(code)
    return simplify(expand(code, numbers)), numbers


def expand(code: Code, numbers: dict[int, int]) -> Code:
    """Drop copies between the same register, and turn LEAVE and SHORT into instructions."""

    def needed(node: Node) -> bool:
        same = same_kind(node)
        return not same or numbers[id(node.reads[0].reg)] != numbers[id(node.result)]

    found: Code = []
    for item in code:
        if isinstance(item, Node) and item.name == "LEAVE":
            for copy in filter(needed, item.edge):
                copy.guard = item.guard
                found.append(copy)
            stay = replace(item.guard, inverted=not item.guard.inverted)
            leave = Node("SAVEXEC", (), item.result, [stay], target=item.target, at=item.at)
            found.append(leave)
        elif isinstance(item, Node) and item.name == "SHORT":
            opposite = replace(item.guard, inverted=not item.guard.inverted)
            for side, guard in ((item.edge, item.guard), (item.other, opposite)):
                for node in filter(needed, side):
                    node.guard = guard
                    found.append(node)
        elif isinstance(item, Label) or item.name != "SKIP" and needed(item):
            found.append(item)
    return found


def simplify(code: Code) -> Code:
    while True:
        after = _simplify(code)
        if len(after) == len(code) and all(a is b for a, b in zip(after, code, strict=True)):
            return code
        code = after


def _simplify(code: Code) -> Code:
    places = {id(item): n for n, item in enumerate(code) if isinstance(item, Label)}

    def next_node(n: int) -> Node | None:
        while n < len(code) and isinstance(code[n], Label):
            n += 1
        return code[n] if n < len(code) else None

    def leads_to(n: int, label: Label) -> bool:
        """Is `label` right after place `n`?"""
        return n < places[id(label)] and all(
            isinstance(i, Label) for i in code[n + 1 : places[id(label)]]
        )

    found: Code = []
    n = 0
    while n < len(code):
        item = code[n]
        n += 1
        if isinstance(item, Label):
            if any(isinstance(i, Node) and i.target is item for i in code):
                found.append(item)
            continue
        if item.target:
            # Do not branch to a branch.
            to = next_node(places[id(item.target)])
            if to and to.name == "BRA" and not to.mods and to.target is not item.target:
                item.target = to.target
        after = next_node(n)
        if item.name == "BRA":
            if leads_to(n - 1, item.target):
                continue
            over = code[n] if n < len(code) else None
            if item.mods and isinstance(over, Node) and over.name == "BRA" and not over.mods:
                if leads_to(n, item.target):
                    found.append(replace_node(item, (OPPOSITE[item.mods[0]],), over.target))
                    n += 1
                    continue
        sets_exec = after is not None and after.name == "SETEXEC" and not after.mods
        if sets_exec and item.target and leads_to(n - 1, item.target):
            # EXEC is written again at once.
            if item.name == "SAVEXEC" and not _reads(code, item.result):
                continue
        if sets_exec and item.name == "SETEXEC" and after.reads[0].reg != C.sr_exec:
            if not item.target or leads_to(n - 1, item.target):
                continue
        found.append(item)
        if item.name == "EXIT" or (item.name == "BRA" and not item.mods):
            while n < len(code) and isinstance(code[n], Node):
                n += 1  # nothing gets here
    return found


def replace_node(node: Node, mods: tuple[str, ...], target: Label) -> Node:
    return Node(node.name, mods, node.result, node.reads, node.imm, target, node.guard, at=node.at)


def _reads(code: Code, reg: Register) -> bool:
    return any(o.reg is reg for item in code if isinstance(item, Node) for o in item.reads)


class _Writer:
    def __init__(self, numbers: dict[int, int]):
        self.numbers, self.kernel = numbers, Kernel()

    def register(self, reg: Register) -> Reg | Pred:
        number = self.numbers[id(reg)]
        if reg.kind == "p":
            return Pred(number + 1)
        isa = self.kernel.isa
        return Reg((isa.vgpr if reg.kind == "v" else isa.sgpr).start + number, reg.type)

    def operand(self, o: Operand) -> Reg | Pred | int:
        if o.type == "bool":
            pred = P0 if o.reg is None else self.register(o.reg)
            return ~pred if o.inverted else pred
        if isinstance(o.reg, Register):
            reg = self.register(o.reg)
            return reg if o.reg.type == o.type else bitcast(reg, o.type)
        return o.reg

    def write(self, code: Code) -> tuple[Program, Places]:
        k, names, places = self.kernel, {}, []
        for item in code:
            if isinstance(item, Label):
                names[id(item)] = k.new_label(item.name)
        for item in code:
            if isinstance(item, Label):
                k.label(names[id(item)])
                continue
            node = self.copy(item) if item.name == "COPY" else item
            operands = [self.operand(o) for o in node.reads]
            if node.name in ("LD", "ST", "ATOM_ADD", "LAUNCH"):
                operands.insert(2, node.imm)
            elif node.imm is not None:
                operands.append(node.imm)
            if node.result:
                operands.insert(0, self.register(node.result))
            elif node.name == "ATOM_ADD":
                operands.insert(0, C.sr_zero)  # nobody reads the old value
            if node.target:
                operands.append(names[id(node.target)])
            guard = self.operand(node.guard) if node.guard else P0
            k.emit(node.name, list(node.mods), operands, guard)
            places.append(Origin(item.at, item.array))
        return k.program(), places

    def copy(self, node: Node) -> Node:
        """An instruction that copies every bit. A `number` is an f16 that SUB does not change, and
        SUB takes half as long as SEL.

        SEL cannot write an sGPR. UNPACK can, and ADD.f16 would turn subnormal numbers into 0.
        """
        to, source = node.result, node.reads[0]
        zero = Operand(C.sr_zero, to.type)
        if to.kind == "p":
            return Node("PLOG", ("and",), to, [source, source], guard=node.guard)
        if to.kind == "v" and "number" in node.mods:
            return Node("SUB", ("f16",), to, [source, zero], guard=node.guard)
        if to.kind == "v":
            reads = [source, source, Operand(None)]
            return Node("SEL", (to.type,), to, reads, guard=node.guard)
        if to.type == "f16":
            return Node("UNPACK", ("f16",), to, [source], 0)
        return Node("ADD", (to.type,), to, [source, zero])
