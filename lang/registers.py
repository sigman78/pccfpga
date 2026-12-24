"""Give every virtual register a number, and give both sides of a copy the same one if possible.

Two registers need different numbers if one is written while the other still has a value to be read.
For sGPRs, the way of the warp decides that: both sides of a varying `if` run one after the other.
For vGPRs and predicates, the way of each lane does, because lanes that are switched off keep their
values. So both sides of an `if` may use the same ones.

There are only 7 predicates. If they are not enough, some are kept as 0 or 1 in a vGPR. If there are
not enough sGPRs, some constants are loaded again next to each use, which costs one cycle.
"""

from collections import defaultdict
from dataclasses import replace

from lang.machine import Code, Label, Node, Operand, Register
from lang.source import CompileError
from sim.asm import C

VGPRS = 64  # so that 8 warps fit into the 512 registers of a lane (ARCH-023)
LIMITS = {"v": VGPRS, "s": 64, "p": 7}
NAMES = {"v": "varying values", "s": "uniform values"}


def _flow(code: Code, lanes: bool) -> tuple[list[Node], list[list[int]]]:
    """All nodes, and which ones may follow each. LEAVE and SHORT have their parts at the end."""
    nodes = [n for n in code if isinstance(n, Node)]
    place, labels = 0, {}
    for item in code:
        if isinstance(item, Label):
            labels[id(item)] = place
        else:
            place += 1
    follow: list[list[int]] = []
    edges: list[tuple[Node, int]] = []
    for n, node in enumerate(nodes):
        to = [] if node.name == "EXIT" or (node.name == "BRA" and not node.mods) else [n + 1]
        if node.name in ("LEAVE", "SHORT"):
            edges.append((node, n))
        elif lanes and node.lanes is not None:
            to = [labels[id(label)] for label in node.lanes] or to
        elif node.target:
            to.append(labels[id(node.target)])
        follow.append(to)
    for node, n in edges:
        sides = [(node.edge, labels[id(node.target)] if node.target else n + 1)]
        if node.name == "SHORT":
            sides.append((node.other, n + 1))
            follow[n] = []
        for side, end in sides:
            # The guard is still read after each part, because all are guarded instructions.
            follow[n].append(len(nodes))
            for part in [*side, Node("LEFT", reads=[node.guard])]:
                nodes.append(part)
                follow.append([len(nodes)])
            follow[-1] = [end]
    return nodes, follow


class Allocation:
    def __init__(self, code: Code):
        self.nodes, self.follow = _flow(code, lanes=False)
        _, by_lane = _flow(code, lanes=True)
        self.index: dict[int, int] = {}
        self.all: list[Register] = []
        self.numbers: dict[int, int] = {}  # by the id of a register
        writes, reads = [], []
        for node in self.nodes:
            used = [o.reg for o in node.reads if isinstance(o.reg, Register)]
            if node.guard and isinstance(node.guard.reg, Register):
                used.append(node.guard.reg)
            if node.keeps:
                used.append(node.result)
            reads.append(sum({1 << self.number(r) for r in used}))
            writes.append(1 << self.number(node.result) if node.result else 0)
        scalars = sum(1 << n for n, reg in enumerate(self.all) if reg.kind == "s")
        self.live = [
            warp & scalars | lane & ~scalars
            for warp, lane in zip(
                self.liveness(writes, reads, self.follow),
                self.liveness(writes, reads, by_lane),
                strict=True,
            )
        ]
        self.group = list(range(len(self.all)))  # registers with the same number
        self.conflicts = self.find_conflicts(writes)
        self.join_copies()
        self.color()

    def number(self, reg: Register) -> int:
        if id(reg) not in self.index:
            self.index[id(reg)] = len(self.all)
            self.all.append(reg)
        return self.index[id(reg)]

    def liveness(self, writes: list[int], reads: list[int], follow: list[list[int]]) -> list[int]:
        """The registers that are read after each node, as bits."""
        before, after = [0] * len(self.nodes), [0] * len(self.nodes)
        changed = True
        while changed:
            changed = False
            for n in reversed(range(len(self.nodes))):
                out = 0
                for to in follow[n]:
                    out |= before[to]
                into = reads[n] | out & ~writes[n]
                if out != after[n] or into != before[n]:
                    after[n], before[n], changed = out, into, True
        return after

    def find_conflicts(self, writes: list[int]) -> list[int]:
        """For each register, those of its kind that must have another number."""
        kinds: dict[tuple, int] = defaultdict(int)
        for n, reg in enumerate(self.all):
            kinds[self.pool(reg)] |= 1 << n
        found = [0] * len(self.all)
        for n, node in enumerate(self.nodes):
            if not writes[n]:
                continue
            written = self.number(node.result)
            others = self.live[n] & kinds[self.pool(node.result)] & ~writes[n]
            if same_kind(node):
                others &= ~(1 << self.number(node.reads[0].reg))
            found[written] |= others
            for other in _bits(others):
                found[other] |= 1 << written
        return found

    def pool(self, reg: Register) -> tuple:
        """A vGPR only ever holds one type, or the static checker refuses the program (DEC-087)."""
        return (reg.kind, _holds(reg)) if reg.kind == "v" else (reg.kind,)

    def find(self, n: int) -> int:
        while self.group[n] != n:
            n = self.group[n]
        return n

    def join_copies(self) -> None:
        for node in self.nodes:
            if not same_kind(node):
                continue
            source = node.reads[0].reg
            a, b = self.find(self.number(node.result)), self.find(self.number(source))
            if a == b or self.conflicts[a] >> b & 1:
                continue
            self.group[b] = a
            self.conflicts[a] |= self.conflicts[b]
            for other in _bits(self.conflicts[b]):
                self.conflicts[other] = self.conflicts[other] & ~(1 << b) | 1 << a

    def color(self) -> None:
        """Take the registers with the most conflicts first, and the lowest number that is free."""
        pools: dict[tuple, list[int]] = defaultdict(list)
        for n in range(len(self.all)):
            if self.find(n) == n:
                pools[self.pool(self.all[n])].append(n)
        used = {"v": 0, "s": 0, "p": 0}
        chosen: dict[int, int] = {}
        for (kind, *_), members in sorted(pools.items()):
            left, order = set(members), []
            mask = sum(1 << n for n in members)
            while left:  # the last ones have the most conflicts among each other
                least = min(left, key=lambda n: ((self.conflicts[n] & mask).bit_count(), n))
                order.append(least)
                left.remove(least)
                mask &= ~(1 << least)
            first = used[kind] if kind == "v" else 0
            most = first
            for n in reversed(order):
                taken = {chosen[m] for m in _bits(self.conflicts[n]) if m in chosen}
                number = first
                while number in taken:
                    number += 1
                chosen[n], most = number, max(most, number + 1)
                if number >= LIMITS[kind]:
                    self.fail(kind, self.all[n])
            used[kind] = max(used[kind], most)
        for n, reg in enumerate(self.all):
            self.numbers[id(reg)] = chosen[self.find(n)]

    def fail(self, kind: str, reg: Register) -> None:
        if kind == "p":
            raise TooMany(self.longest(reg))
        if kind == "s" and (constant := self.constant()):
            raise TooMany(constant)
        limit = f"there are {LIMITS[kind]} registers"
        message = f"too many {NAMES[kind]} are needed at the same time: {limit}"
        # A mask or a constant has no source, so take the start of the program.
        at = reg.at or next((n.at for n in self.nodes if n.at), None)
        raise CompileError(message, at) if at else ValueError(message)

    def longest(self, reg: Register) -> Register:
        """The predicate that is worth most in a vGPR: it lives long and is read rarely."""
        lives: dict[int, int] = defaultdict(int)
        uses: dict[int, int] = defaultdict(int)
        for n, node in enumerate(self.nodes):
            for other in _bits(self.live[n]):
                lives[other] += 1
            for o in [*node.reads, *([node.guard] if node.guard else [])]:
                if isinstance(o.reg, Register):
                    uses[self.number(o.reg)] += 1
        mine = self.number(reg)
        near = [n for n, r in enumerate(self.all) if r.kind == "p" and not r.short]
        near = [n for n in near if n == mine or self.conflicts[self.find(mine)] >> self.find(n) & 1]
        if not near:
            raise ValueError("no predicate can go to a vGPR")
        return self.all[max(near, key=lambda n: (lives[n] / (1 + uses[n]), -n))]

    def constant(self) -> Register | None:
        """The constant that is cheapest to load again: read rarely, and not in inner loops."""
        inside = [0] * len(self.nodes)  # loops around each node
        for n, to in enumerate(self.follow):
            for start in (t for t in to if t <= n):
                for m in range(start, n + 1):
                    inside[m] += 1
        cost: dict[int, int] = defaultdict(int)
        for n, node in enumerate(self.nodes):
            for o in node.reads:
                if isinstance(o.reg, Register):
                    cost[self.number(o.reg)] += 10 ** inside[n]
        found = [
            self.number(n.result)
            for n in self.nodes
            if n.name == "MOVI" and n.result.constant and not n.result.short
        ]
        return self.all[min(found, key=lambda n: (cost[n], n))] if found else None


class TooMany(Exception):
    """There are not enough registers, unless this one lives somewhere else."""

    def __init__(self, reg: Register):
        super().__init__("too few registers")
        self.reg = reg


def allocate(code: Code) -> tuple[Code, dict[int, int]]:
    """The code, perhaps with some registers replaced, and the number of each register."""
    while True:
        try:
            return code, Allocation(code).numbers
        except TooMany as e:
            code = (_keep_in_vgpr if e.reg.kind == "p" else _load_again)(code, e.reg)


def _load_again(code: Code, reg: Register) -> Code:
    load = next(n for n in code if isinstance(n, Node) and n.result is reg)
    found: Code = []
    for item in code:
        if item is load:
            continue
        if isinstance(item, Node):
            nodes = [item, *item.edge, *item.other]
            if any(o.reg is reg for n in nodes for o in n.reads):
                short = replace(reg, short=True)
                for n in nodes:
                    n.reads = [replace(o, reg=short) if o.reg is reg else o for o in n.reads]
                found.append(Node("MOVI", (), short, [], load.imm, at=item.at))
        found.append(item)
    return found


def _keep_in_vgpr(code: Code, reg: Register) -> Code:
    home = Register("v", "u32", reg.at)
    zero = Operand(C.sr_zero, "u32")

    def around(node: Node) -> list[Node]:
        """The node with a short predicate in place of `reg`, and what loads and stores it."""
        found = [node]
        node.edge = [part for inner in node.edge for part in around(inner)]
        node.other = [part for inner in node.other for part in around(inner)]
        if node.guard and node.guard.reg is reg or any(o.reg is reg for o in node.reads):
            short = Register("p", "bool", reg.at, short=True)
            node.reads = [replace(o, reg=short) if o.reg is reg else o for o in node.reads]
            if node.guard and node.guard.reg is reg:
                node.guard = replace(node.guard, reg=short)
            found.insert(
                0, Node("CMP", ("u32", "ne"), short, [Operand(home, "u32"), zero], at=node.at)
            )
        if node.result is reg:
            if not node.keeps:  # else it changes its guard, which is loaded already
                short = Register("p", "bool", reg.at, short=True)
            node.result = short
            reads = [Operand(C.c_one, "u32"), zero, Operand(short)]
            found.append(Node("SEL", ("u32",), home, reads, at=node.at))
        return found

    return [part for i in code for part in (around(i) if isinstance(i, Node) else [i])]


def same_kind(node: Node) -> bool:
    """Is this a copy that is not needed if both registers get the same number?"""
    if node.name != "COPY":
        return False
    source, result = node.reads[0], node.result
    if not isinstance(source.reg, Register) or source.inverted:
        return False
    if source.high:
        return False
    return (source.reg.kind, _holds(source.reg)) == (result.kind, _holds(result))


def _holds(reg: Register) -> str:
    """The type of a register. One f16 and two of them are the same to the checker (ISA-089)."""
    return "f16" if reg.type == "f16x2" else reg.type


def _bits(mask: int):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low
