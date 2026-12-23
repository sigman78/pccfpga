"""Compute two f16 values with one instruction (ISA-070).

A register has room for two f16, and an f16x2 instruction works on both halves. It costs as much as
one for a single f16. Single f16 instructions can read and write either half, so two values may also
share a register without a common instruction. What costs something is to bring together values that
are in two registers, and to copy a high half, because SEL and PACK read only whole registers.

The pass looks for two equal operations that do not need each other, follows their operands, and
keeps a pair if it saves more than it costs. Values in loops count more.
"""

from collections import defaultdict
from dataclasses import dataclass

from lang.ir import (
    MEMORY,
    Block,
    Graph,
    Leave,
    Loop,
    Set,
    Value,
    blocks_of,
    walk,
)

ARITHMETIC = ("ADD", "SUB", "FMA", "MIN", "MAX")  # these exist for f16x2
HALF_WRITES = (*ARITHMETIC, "SFU", "CVT")  # these can write one half
COMMUTATIVE = ("ADD", "FMA", "MIN", "MAX")  # in their first two operands
ROUNDS = 8  # how often we expect a loop to run
NEVER = 1000.0  # the cost of code in a place that has to stay empty
SCALAR = 0.1  # an instruction for all lanes, which nearly always moves out of the loop
WINDOW = 48  # how far apart two operations may be, to keep the search short


@dataclass(eq=False)
class Pair:
    """`first` goes into the low half. The kind is op, phi, or place for two instructions."""

    kind: str
    first: Value
    second: Value

    @property
    def both(self) -> tuple[Value, Value]:
        return self.first, self.second


@dataclass(eq=False)
class Segment:
    """Values one after the other in a block, without anything else in between."""

    values: list[Value]
    weight: float


class Pairing:
    def __init__(self, program: Block, graph: Graph):
        self.graph = graph
        self.half: dict[int, tuple[Pair, int]] = {}  # by the id of a value
        self.segments: dict[int, Segment] = {}  # by the id of a value
        self.starts: dict[int, Segment] = {}  # by the id of its first value
        self.sets: dict[int, list[tuple[Set, Value, float]]] = defaultdict(list)  # by PHI
        self.phis: dict[int, Value] = {}
        self.empty: set[int] = set()  # ids of Sets in front of which no code may go
        self.scan(program, 1.0)
        self.users: dict[int, list[Value]] = defaultdict(list)
        for item in walk(program):
            if isinstance(item, Value):
                for v in {id(a): a for a in item.args}.values():
                    self.users[id(v)].append(item)
            elif isinstance(item, Set):
                for phi, v in item.moves:
                    self.users[id(v)].append(phi)
        self.memory: dict[int, Value] = {}  # what each memory operation has to come after
        for segment in self.starts.values():
            last = None
            for v in segment.values:
                if v.op in MEMORY:
                    if last:
                        self.memory[id(v)] = last
                    last = v
        self.choose()
        self.new: dict[int, Value] = {}  # what to read in place of a value
        self.build_phis()
        self.rewrite(program)

    def scan(self, block: Block, weight: float) -> None:
        segment = None
        for item in block.items:
            if isinstance(item, Value):
                if segment is None:
                    segment = self.starts[id(item)] = Segment([], weight)
                segment.values.append(item)
                self.segments[id(item)] = segment
                continue
            segment = None
            if isinstance(item, Set):
                for phi, v in item.moves:
                    self.phis[id(phi)] = phi
                    self.sets[id(phi)].append((item, v, weight))
                if len(block.items) == 2 and isinstance(block.items[1], Leave):
                    self.empty.add(id(item))
            for inner in blocks_of(item):
                self.scan(inner, weight * ROUNDS if isinstance(item, Loop) else weight)

    # What it costs --------------------------------------------------------------------------------

    def high(self, v: Value) -> bool:
        return id(v) in self.half and self.half[id(v)][1] == 1

    def together(self, x: Value, y: Value) -> bool:
        a, b = self.half.get(id(x)), self.half.get(id(y))
        return a is not None and b is not None and a[0] is b[0] and (a[1], b[1]) == (0, 1)

    def join_cost(self, x: Value, y: Value, weight: float) -> float:
        """To have `x` and `y` in one register."""
        if self.together(x, y) or x.op == y.op == "CONST":
            return 0
        if not x.varying and not y.varying:
            return SCALAR * weight
        return weight * (1 + self.high(x) + self.high(y))

    def operands(self, pair: Pair) -> list[tuple[Value, Value]]:
        """What the instruction of a pair reads, in the order that costs less."""
        a, b = pair.first.args, pair.second.args
        plain = list(zip(a, b, strict=True))
        if pair.first.op not in COMMUTATIVE:
            return plain
        crossed = [(a[0], b[1]), (a[1], b[0]), *plain[2:]]
        return min(plain, crossed, key=lambda slots: sum(self.effort(x, y) for x, y in slots[:2]))

    def effort(self, x: Value, y: Value) -> float:
        cost = self.join_cost(x, y, 1)
        return cost - 0.5 if cost >= 1 and self.kinds(x, y) else cost

    def cost(self, v: Value) -> float:
        """Of the instruction or the copies for `v`, or for the pair it is in."""
        found = self.half.get(id(v))
        pair = found[0] if found else None
        if v.op == "PHI":
            return self.phi_pair_cost(pair) if pair else self.phi_cost(v)
        weight = self.segments[id(v)].weight
        if pair and pair.kind == "op":
            slots = self.operands(pair)
            return weight + sum(self.join_cost(x, y, weight) for x, y in slots)
        if pair:
            return 2 * weight
        copies = sum(map(self.high, v.args[:2])) if v.op == "SEL" else 0
        return weight * (1 + copies)

    def phi_cost(self, phi: Value) -> float:
        total = 0.0
        for item, v, weight in self.sets[id(phi)]:
            if self.high(v):
                total += NEVER if id(item) in self.empty else weight
            elif id(v) in self.half:  # it could have the same register, if nothing reads the rest
                total += weight / 2
            elif not v.varying:
                total += weight
        return total

    def phi_pair_cost(self, pair: Pair) -> float:
        total = 0.0
        for (item, x, weight), (_, y, _) in zip(
            *(self.sets[id(p)] for p in pair.both), strict=True
        ):
            if (x is pair.first and y is pair.second) or self.together(x, y):
                continue
            cost = self.join_cost(x, y, weight)
            if cost and id(item) in self.empty:
                return NEVER
            total += cost + weight * (not x.varying and not y.varying)
        return total

    def gain(self, trial: list[Pair]) -> float:
        """What these pairs save. They must be in `half`."""
        values: dict[int, Value] = {}
        for pair in trial:
            for v in pair.both:
                values[id(v)] = v
                for user in self.users[id(v)]:
                    values[id(user)] = user
                    if id(user) in self.half:
                        for other in self.half[id(user)][0].both:
                            values[id(other)] = other
        after = self.sum(values)
        self.remove(trial)
        before = self.sum(values)
        self.add(trial)
        return before - after

    def sum(self, values: dict[int, Value]) -> float:
        done, total = set(), 0.0
        for key, v in values.items():
            entity = id(self.half[key][0]) if key in self.half else key
            if entity not in done:
                done.add(entity)
                total += self.cost(v)
        return total

    def add(self, pairs: list[Pair]) -> None:
        for pair in pairs:
            self.half[id(pair.first)], self.half[id(pair.second)] = (pair, 0), (pair, 1)

    def remove(self, pairs: list[Pair]) -> None:
        for pair in pairs:
            del self.half[id(pair.first)], self.half[id(pair.second)]

    # What to pair ---------------------------------------------------------------------------------

    def kinds(self, x: Value, y: Value) -> list[str]:
        """The ways to put `x` and `y` into one register."""
        if x is y or not (x.type == y.type == "f16" and x.varying and y.varying):
            return []
        if id(x) in self.half or id(y) in self.half:
            return []
        if x.op == y.op == "PHI":
            a, b = self.sets.get(id(x), []), self.sets.get(id(y), [])
            same = [id(s) for s, *_ in a] == [id(s) for s, *_ in b]
            return ["phi"] if a and same and x.join is y.join and x.rounds == y.rounds else []
        segment = self.segments.get(id(x))
        if segment is None or segment is not self.segments.get(id(y)):
            return []
        found = ["op"] if x.op == y.op and x.op in ARITHMETIC and x.mods == y.mods else []
        if x.op in HALF_WRITES and y.op in HALF_WRITES:
            found.append("place")
        return found

    def grow(self, kind: str, x: Value, y: Value, depth: int = 0) -> list[Pair]:
        """A pair and those of its operands that make it better. They stay in `half`."""
        trial = [Pair(kind, x, y)]
        self.add(trial)
        if kind == "op":
            slots = self.operands(trial[0])
        elif kind == "phi":
            each = zip(self.sets[id(x)], self.sets[id(y)], strict=True)
            slots = [(v, w) for (_, v, _), (_, w, _) in each]
        else:
            return trial
        for a, b in slots:
            if depth > 6:
                break
            best, most = [], self.gain(trial)
            for way in self.kinds(a, b):
                more = self.grow(way, a, b, depth + 1)
                gain = self.gain(trial + more)
                if gain > most:
                    best, most = more, gain
                self.remove(more)
            self.add(best)
            trial += best
        return trial

    def choose(self) -> None:
        """Take what saves most first, until nothing saves anything."""
        seeds: list[tuple[str, Value, Value]] = []
        for segment in self.starts.values():
            groups: dict[str, list[Value]] = defaultdict(list)
            for v in segment.values:
                if v.type == "f16" and v.varying and v.op in ARITHMETIC:
                    groups[v.op].append(v)
            for group in groups.values():
                for n, x in enumerate(group):
                    seeds += [("op", x, y) for y in group[n + 1 : n + WINDOW]]
        groups = defaultdict(list)
        for phi in self.phis.values():
            groups[tuple(id(s) for s, *_ in self.sets[id(phi)])].append(phi)
        for group in groups.values():
            seeds += [("phi", x, y) for n, x in enumerate(group) for y in group[n + 1 :]]
        found = True
        while found and seeds:
            found = False
            ranked = []
            for n, (kind, x, y) in enumerate(seeds):
                gain, swapped = self.attempt(kind, x, y)
                if gain > 0:
                    ranked.append((-gain, n, swapped))
            for _, n, swapped in sorted(ranked):
                kind, x, y = seeds[n]
                x, y = (y, x) if swapped else (x, y)
                if kind not in self.kinds(x, y):
                    continue
                trial = self.grow(kind, x, y)
                if self.gain(trial) > 0.01 and self.possible(trial):
                    found = True
                else:
                    self.remove(trial)
            seeds = [s for s in seeds if s[0] in self.kinds(*s[1:])]

    def attempt(self, kind: str, x: Value, y: Value) -> tuple[float, bool]:
        """The gain of a pair, and whether it is better with `y` in the low half."""
        found = []
        for a, b in ((x, y), (y, x)):
            if kind not in self.kinds(a, b):
                return 0, False
            trial = self.grow(kind, a, b)
            found.append(self.gain(trial))
            self.remove(trial)
        return max(found), found[1] > found[0]

    def before(self, v: Value) -> list[Value]:
        """What has to be computed in the same segment before `v`, or before the pair it is in."""
        pair = self.half[id(v)][0] if id(v) in self.half else None
        here = self.segments[id(v)]
        both = pair.both if pair and pair.kind == "op" else (v,)
        found = [a for w in both for a in w.args if self.segments.get(id(a)) is here]
        return found + [self.memory[id(w)] for w in both if id(w) in self.memory]

    def possible(self, trial: list[Pair]) -> bool:
        """Is there an order for these pairs, or does one need its own result?"""
        state: dict[int, int] = {}

        def visit(v: Value) -> bool:
            pair = self.half[id(v)][0] if id(v) in self.half else None
            key = id(pair) if pair and pair.kind == "op" else id(v)
            if key not in state:
                state[key] = 1
                if not all(map(visit, self.before(v))):
                    return False
                state[key] = 2
            return state[key] == 2

        return all(visit(p.first) for p in trial if p.kind == "op")

    # Writing it down ------------------------------------------------------------------------------

    def build_phis(self) -> None:
        for pair in {id(p): p for p, _ in self.half.values()}.values():
            if pair.kind == "phi":
                first = pair.first
                phi = Value("PHI", "f16x2", varying=True, at=first.at, join=first.join)
                phi.rounds = first.rounds
                self.split(pair, phi)

    def split(self, pair: Pair, whole: Value) -> None:
        for n, v in enumerate(pair.both):
            self.new[id(v)] = Value("HALF", "f16", (whole,), imm=n, varying=True, at=v.at)

    def read(self, v: Value) -> Value:
        return self.new.get(id(v), v)

    def low(self, v: Value, out: list) -> Value:
        """`v` in the low half of a register."""
        found = self.read(v)
        if not self.high(v):
            return found
        at = self.graph.at
        if v.op == "PHI":  # it may hold bits that MAX would change, such as those of a denormal
            word = Value("UNPACK", "u32", (found,), ("u16",), 0, varying=True, at=at)
            out += [word, Value("BITS", "f16", (word,), varying=True, at=at)]
        else:
            out.append(Value("MAX", "f16", (found, found), ("f16",), varying=True, at=at))
        return out[-1]

    def join(self, x: Value, y: Value, out: list) -> Value:
        """`x` and `y` in one register."""
        if self.together(x, y):
            pair = self.half[id(x)][0]
            if pair.kind == "place":
                return pair.first.slot
            return self.new[id(x)].args[0]
        if x.op == y.op == "CONST":
            return self.graph.constant("f16x2", x.imm | y.imm << 16)
        varying = x.varying or y.varying
        both = self.low(x, out), self.low(y, out)
        out.append(Value("JOIN", "f16x2", both, varying=varying, at=self.graph.at))
        return out[-1]

    def rewrite(self, block: Block) -> None:
        old, block.items = block.items, []
        out = block.items
        for item in old:
            if isinstance(item, Value):
                if id(item) in self.starts:
                    self.schedule(self.starts[id(item)], out)
                continue
            if isinstance(item, Set):
                item.moves = self.moves(item, out)
            for inner in blocks_of(item):
                self.rewrite(inner)
            out.append(item)

    def moves(self, item: Set, out: list) -> list[tuple[Value, Value]]:
        values = {id(phi): v for phi, v in item.moves}
        found = []
        for phi, v in item.moves:
            if id(phi) not in self.half:
                found.append((phi, self.low(v, out)))
                continue
            pair, n = self.half[id(phi)]
            if n == 0:
                whole = self.new[id(phi)].args[0]
                other = values[id(pair.second)]
                same = v is phi and other is pair.second
                found.append((whole, whole if same else self.join(v, other, out)))
        return found

    def schedule(self, segment: Segment, out: list) -> None:
        done: set[int] = set()

        def visit(v: Value) -> None:
            if id(v) in done:
                return
            pair = self.half[id(v)][0] if id(v) in self.half else None
            op = pair is not None and pair.kind == "op"
            done.update(map(id, pair.both if op else (v,)))
            for needed in self.before(v):
                visit(needed)
            self.graph.at = v.at
            if op:
                args = tuple(self.join(x, y, out) for x, y in self.operands(pair))
                first = pair.first
                out.append(Value(first.op, "f16x2", args, ("f16x2",), varying=True, at=v.at))
                self.split(pair, out[-1])
                return
            low = v.op == "SEL"
            v.args = tuple(self.low(a, out) if low else self.read(a) for a in v.args)
            out.append(v)
            if pair and pair.first.slot is None:
                slot = Value("PLACED", "f16x2", pair.both, varying=True, at=v.at)
                pair.first.slot = pair.second.slot = slot

        for v in segment.values:
            visit(v)


def pair(program: Block, graph: Graph) -> None:
    Pairing(program, graph)
