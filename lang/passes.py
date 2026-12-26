"""Changes of the tree of `ir.py` between checking and choosing registers.

`prepare` must run: it finds what is uniform, forms FMAs and gives uniform conditions a form that
BRA can test. After it, no pass changes a result. `optimize` only makes the program faster.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from lang.ir import (
    EFFECTS,
    FLOATING,
    INTEGERS,
    MEMORY,
    Block,
    Graph,
    If,
    Item,
    Leave,
    Loop,
    Scope,
    Set,
    Value,
    blocks_of,
    machine,
    reads,
    walk,
)

# Uniform and varying ------------------------------------------------------------------------------


def _meets_apart(block: Block) -> set[int]:
    """The ids of scopes at whose end lanes may arrive at different times.

    That is so if a varying condition inside it decides about a `Leave` to it. It is also so if
    lanes arrive at different times at a scope inside it that can be left past its end.
    """
    found: set[int] = set()

    def leaves(b: Block) -> list[tuple[Leave, list[Item]]]:
        """Each `Leave` with the items around it, from outside to inside."""
        result = []
        for item in b.items:
            if isinstance(item, Leave):
                result.append((item, []))
            for inner in blocks_of(item):
                result += [(leave, [item, *path]) for leave, path in leaves(inner)]
        return result

    every = leaves(block)
    past: dict[int, set[int]] = defaultdict(set)  # scope -> scopes that are left from inside it
    for leave, path in every:
        for item in path:
            if isinstance(item, Scope):
                past[id(item)].add(id(leave.scope))
    for leave, path in every:
        # In code that never runs, the scope may be outside of `block`: then all of the path counts.
        after = path[next((n + 1 for n, i in enumerate(path) if i is leave.scope), 0) :]
        if any(isinstance(i, If) and i.cond.varying for i in after):
            found.add(id(leave.scope))
    pending = list(found)
    while pending:
        more = past[pending.pop()] - found
        found |= more
        pending += more
    return found


def find_varying(program: Block) -> None:
    """Set `varying` everywhere. All starts as uniform, and each round finds more that is not."""
    items = list(walk(program))
    changed = True
    while changed:
        changed = False
        apart = _meets_apart(program)
        for item in items:
            if isinstance(item, Value) and not item.varying and any(a.varying for a in item.args):
                item.varying = changed = True
            if not isinstance(item, Set):
                continue
            for phi, value in item.moves:
                divided = id(phi.join) in apart
                if isinstance(phi.join, If):
                    divided = phi.join.cond.varying
                if not phi.varying and (value.varying or divided):
                    phi.varying = changed = True


# Products and sums --------------------------------------------------------------------------------

INLINE_POWERS = range(9)  # 1 to 256 are inline constants (ISA-012)


def _is_product(v: Value) -> bool:
    """`a * 1` is `a`, so what was written as a product may be an FMA with a sum in it.

    It may also be one that rounds down. Only `*` rounds half up, like the FMA of `fuse`.
    """
    if v.op != "FMA":
        return v.op == "MUL"
    exact = not v.imm or "rnd" in v.mods
    return exact and v.args[2].op == "CONST" and not v.args[2].imm


def shift_factors(program: Block, graph: Graph) -> None:
    """`(a * b) << n` becomes `a * (b << n)`, if `b << n` costs no instruction for each lane.

    An index of records is such a product: the words of a record, and then four bytes for each.
    """
    uses = Counter(id(v) for item in walk(program) for v in reads(item))

    def shifted(item: Item) -> None:
        if not (isinstance(item, Value) and item.op == "SHL" and item.args[1].op == "CONST"):
            return
        product, n = item.args
        while product.op == "BITS" and product.args[0].type != "f16" and uses[id(product)] == 1:
            product = product.args[0]
        if product.op != "MUL" or product.type == "f16" or uses[id(product)] > 1:
            return
        a, b = sorted(product.args, key=lambda v: (not v.varying, v.op == "CONST"))
        if b.varying or not item.varying and b.op != "CONST":
            return
        graph.at = item.at
        factor = graph.binary("SHL", graph.bits(b, "u32"), n)
        if not item.varying and factor.imm not in range(1 << 15):
            return  # to load it takes an instruction, too
        item.op, item.args = "MUL", (graph.bits(a, "u32"), factor)

    def visit(block: Block) -> None:
        old, block.items = block.items, []
        for item in old:
            for inner in blocks_of(item):
                visit(inner)
            graph.block = block
            shifted(item)
            block.items.append(item)

    visit(program)


def fuse(program: Block, graph: Graph) -> None:
    """Turn a sum with a product into one FMA, if nothing varying has to be negated for it.

    If both sides are products, the varying one goes into the FMA, so that the other can move out of
    a loop. A uniform product stays on its own if the other side is varying.

    Only for f16, this changes a result. The slow way does only what is needed to agree with that.
    So for f16 a product must be written in the sum, and `_fuse_integers` does the others.
    """
    uses = Counter(id(v) for item in walk(program) for v in reads(item))

    def fused(item: Item) -> None:
        if not (isinstance(item, Value) and item.op in ("ADD", "SUB")):
            return
        if item.type != "f16":
            if graph.fast:
                _fuse_integers(graph, item, uses)
            return
        a, b = item.args
        # A product of constants is a constant by now.
        first, second = (
            flag and _is_product(v) for flag, v in zip(item.products, item.args, strict=True)
        )
        if not first and not second:
            return
        if first and second:
            first = item.op == "SUB" or a.varying or not b.varying
            second = not first
        product, c = (a, b) if first else (b, a)
        if c.varying and not product.varying:
            return
        x, y = product.args[:2]
        if item.op == "SUB":
            graph.at = item.at
            if first:
                c = _opposite(graph, c, item.varying)
            elif other := _opposite(graph, y, item.varying):
                y = other
            else:
                x = _opposite(graph, x, item.varying)
            if x is None or c is None:
                return
        item.op, item.args, item.mods, item.imm = "FMA", (x, y, c), ("f16",), None

    def visit(block: Block) -> None:
        old, block.items = block.items, []
        for item in old:
            for inner in blocks_of(item):
                visit(inner)
            graph.block = block  # what is negated goes in front
            fused(item)
            block.items.append(item)

    visit(program)


def _fuse_integers(graph: Graph, item: Value, uses: Counter[int]) -> None:
    """The same for a sum of integers. It is exact, so any product will do. `x << n` is one, and
    `x >> n` is a product with 1 that is shifted.

    But if others need the product as well, FMA saves nothing, and its result only comes later.
    """

    def product(v: Value) -> Value | None:
        while v.op == "BITS" and v.args[0].type != "f16":
            v = v.args[0]
        if v.op == "SHL":
            # The factor must not cost more than the SHL that is saved.
            n = v.args[1]
            free = n.op == "CONST" and (item.varying or n.imm & 31 in INLINE_POWERS)
            return v if free else None
        if v.op == "SHR":  # `a >> n` is `a * 1 >> n`
            return v if v.args[1].op == "CONST" and v.varying == item.varying else None
        alone = v.op == "FMA" and v.args[2].op == "CONST" and not v.args[2].imm
        if alone and v.imm and v.mods[0] != machine(item.type):
            return None  # the shift depends on the sign
        return v if v.type != "f16" and (v.op == "MUL" or alone) else None

    a, b = item.args
    choices = []
    for v, c, first in ((a, b, True), (b, a, False)):
        p = product(v)
        if p is None or uses[id(v)] > 1 or uses[id(p)] > 1:
            continue
        if item.op == "SUB" and not first and (p.imm or p.op == "SHR"):
            continue  # rounding is not symmetric
        choices.append((not p.varying, p.op in ("SHL", "SHR"), not first, p, c))
    if not choices:
        return
    *_, second, p, c = min(choices, key=lambda choice: choice[:3])
    x, y = p.args[:2]
    if p.op == "SHL":
        y = graph.constant("u32", 1 << (y.imm & 31))
    if item.op == "SUB":
        graph.at = item.at
        if not second:
            c = _opposite(graph, c, item.varying)
        elif other := _opposite(graph, y, item.varying):
            y = other
        else:
            x = _opposite(graph, x, item.varying)
        if x is None or c is None:
            return
    type_, shift = machine(item.type), p.imm if p.op == "FMA" else 0
    if p.op == "SHR":
        type_, shift = machine(p.type), y.imm & 31  # its sign decides what comes in from the left
        y = graph.constant(type_, 1)
    args = (v if machine(v.type) == type_ else graph.bits(v, type_) for v in (x, y, c))
    mods = (type_, *p.mods[1:])
    if type_ == machine(item.type):
        item.op, item.args, item.mods, item.imm = "FMA", tuple(args), mods, shift
    else:
        fma = graph.value("FMA", type_, *args, mods=mods, imm=shift)
        item.op, item.args, item.mods, item.imm = "BITS", (fma,), (), None


def _opposite(graph: Graph, v: Value, varying: bool) -> Value | None:
    """`-v`, if that costs no instruction for each lane. `varying`: is the sum it is for?

    For f16, only the sign of a zero may be another one.
    """
    if v.op == "CONST":
        return graph.constant(v.type, v.imm ^ 0x8000 if v.type == "f16" else -v.imm)
    if not v.varying:  # a scalar instruction, but only to save one for each lane
        return graph.binary("SUB", graph.constant(v.type, 0), v) if varying else None
    if v.type == "f16" and v.op == "FMA" and _is_product(v):
        x, y, zero = v.args
        if y.op != "CONST":
            x, y = y, x
        if y.op == "CONST":  # the product with the other constant takes the place of this one
            return graph.value("FMA", "f16", x, _opposite(graph, y, varying), zero, mods=("f16",))
    return None


# Addresses ----------------------------------------------------------------------------------------


@dataclass
class _Sum:
    """An integer as a sum, modulo 2^32: `constant` and each value times its factor."""

    constant: int
    terms: list[tuple[int, Value]]


def _without_constant(v: Value, graph: Graph) -> tuple[Value, int]:
    """`v` as another value and a constant that is added to it, from anywhere in a sum."""
    if v.type not in INTEGERS or v.op not in ("ADD", "SUB"):
        return v, 0
    sign = 1 if v.op == "ADD" else -1
    a, constant = _without_constant(v.args[0], graph)
    if v.args[1].op == "CONST":
        return a, constant + sign * _number(v.args[1])
    b, other = _without_constant(v.args[1], graph)
    if not constant and not other:
        return v, 0
    return graph.binary(v.op, a, b, v.products), constant + sign * other


def _sum(v: Value, inside: set[int], graph: Graph) -> _Sum:
    """`inside`: ids of the values that may change in the loop around it."""
    inner = v
    while inner.op == "BITS" and inner.args[0].type != "f16":
        inner = inner.args[0]
    if inner.op == "CONST":
        return _Sum(inner.imm, [])
    if inner.type in INTEGERS and inner.op in ("ADD", "SUB"):
        a, b = (_sum(arg, inside, graph) for arg in inner.args)
        sign = 1 if inner.op == "ADD" else -1
        return _Sum(a.constant + sign * b.constant, a.terms + [(sign * f, t) for f, t in b.terms])
    if inner.op in ("MUL", "SHL") and inner.args[1].op == "CONST":
        a, factor = _sum(inner.args[0], inside, graph), inner.args[1].imm
        factor = factor if inner.op == "MUL" else 1 << (factor & 31)
        # More multiplications are worth it only if some of them can move out of a loop.
        mixed = inside and len({(t.varying, id(t) in inside) for _, t in a.terms}) > 1
        if a.constant and len(a.terms) == 1 or mixed:
            return _Sum(a.constant * factor, [(f * factor, t) for f, t in a.terms])
        if a.constant:  # `(n + 1) * 8` shares its product with `n * 8`
            alone, constant = _without_constant(inner.args[0], graph)
            if constant:
                return _Sum(constant * factor, [(factor, alone)])
    elif inner.op == "MUL" and inner.type in INTEGERS and inner.varying:
        # `(row + 1) * width` shares its product with `row * width`, and the rest is uniform.
        row, width = sorted(inner.args, key=lambda v: not v.varying)
        row, constant = _without_constant(row, graph) if not width.varying else (row, 0)
        if constant:
            return _Sum(0, [(1, graph.binary("MUL", row, width)), (constant, width)])
    return _Sum(0, [(1, inner)])


@dataclass(eq=False)
class _Loop:
    """A loop around an address, with what goes in front of it."""

    loop: Loop
    steps: dict[int, tuple[Value, int]]  # counters: their start and what a round adds
    inside: set[int]  # ids of the values that may change in it
    front: list[Item] = field(default_factory=list)
    pointers: dict[tuple, Value] = field(default_factory=dict)
    ends: list[tuple[Value, Value]] = field(default_factory=list)  # pointers and their next value


def _counters(loop: Loop, sets: dict[int, list[Value]]) -> dict[int, tuple[Value, int]]:
    last = loop.body.items[-1] if loop.body.items else None
    found = {}
    for phi, value in last.moves if isinstance(last, Set) else ():
        starts = [v for v in sets[id(phi)] if v is not value]
        if len(starts) == 1 and value.op in ("ADD", "SUB") and value.args[0] is phi:
            if value.args[1].op == "CONST" and phi.type in INTEGERS:
                by = value.args[1].imm
                found[id(phi)] = starts[0], by if value.op == "ADD" else -by
    return found


def split_addresses(program: Block, graph: Graph) -> None:
    """Sort each address into a uniform part, a varying part and a constant.

    A memory instruction adds these three by itself. The uniform part is cheap, and what does not
    change in a loop can move out of it. Addresses wrap, so the order of a sum does not matter.

    A uniform part that follows the counter of a loop becomes a pointer that moves in each round.
    """
    loops: list[_Loop] = []
    sets: dict[int, list[Value]] = defaultdict(list)
    for item in walk(program):
        if isinstance(item, Set):
            for phi, value in item.moves:
                sets[id(phi)].append(value)

    def build(terms: list[tuple[int, Value]], shift: int) -> Value | None:
        total = None
        for factor, value in sorted(terms, key=lambda t: t[0] < 0):  # start with a positive one
            value = graph.bits(value, "i32")
            if abs(factor) != 1:
                value = graph.binary("MUL", value, graph.constant("i32", abs(factor)))
            start = total or graph.constant("i32", 0)
            if factor < 0:
                total = graph.binary("SUB", start, value)
            elif total is None:
                total = value
            else:
                products = (total.op == "MUL", value.op == "MUL")
                total = graph.binary("ADD", total, value, products)
        if total is None:
            return None
        return graph.binary("SHL", graph.bits(total, "u32"), graph.constant("u32", shift))

    def pointer(base: Value, terms: list[tuple[int, Value]], shift: int) -> Value | None:
        """`base` and those terms that change by the same amount in each round, or None."""
        around = loops[-1]

        def stays(product: Value) -> bool:
            return id(product) in around.inside and not around.inside & set(map(id, product.args))

        moving, fixed = [], []
        for factor, value in terms:
            counter, by = value, None
            if value.op == "MUL" and id(value) in around.inside:
                counter, by = value.args
                if id(by) in around.steps:
                    counter, by = by, counter
            if id(counter) in around.steps and (by is None or id(by) not in around.inside):
                moving.append((factor, value, counter, by))
            elif id(value) not in around.inside or value.op == "MUL" and stays(value):
                fixed.append((factor, value))
        rest = [t for t in terms if t not in fixed and t[1] not in [m[1] for m in moving]]
        if not moving or id(base) in around.inside:
            return None
        key = (id(base), shift, *sorted((f, id(v)) for f, v in terms if (f, v) not in rest))
        if key not in around.pointers:
            block, graph.block = graph.block, Block(around.front)
            # A product of what does not change may still stand inside of the loop.
            starts = [(f, graph.binary("MUL", *v.args) if stays(v) else v) for f, v in fixed]
            steps = []
            for factor, _, counter, by in moving:
                start, step = around.steps[id(counter)]
                if by is None:
                    starts.append((factor, start))
                    steps.append((1, graph.constant("i32", factor * step)))
                else:
                    first = graph.binary("MUL", graph.bits(by, "i32"), graph.bits(start, "i32"))
                    starts.append((factor, first))
                    steps.append((factor * step, by))
            first = build(starts, shift) or graph.constant("u32", 0)
            phi = graph.phi("u32")
            graph.add(Set([(phi, graph.binary("ADD", first, base))]))
            change = build(steps, shift)
            graph.block = block
            moved = Value("ADD", "u32", (phi, change), ("u32",), at=graph.at)
            around.ends.append((phi, moved))
            around.inside |= {id(phi), id(moved)}
            around.pointers[key] = phi
        found = around.pointers[key]
        part = build(rest, shift)
        return graph.binary("ADD", found, part) if part else found

    def address(item: Value) -> None:
        base, offset, *data = item.args
        shift, index = 0, offset
        if offset.op == "SHL" and offset.args[1].op == "CONST":
            index, shift = offset.args[0], offset.args[1].imm
        found = _sum(index, loops[-1].inside if loops else set(), graph)
        uniform = [t for t in found.terms if not t[1].varying]
        varying = [t for t in found.terms if t[1].varying]
        constant = item.imm + (found.constant << shift) & 0xFFFFFFFF
        constant -= constant >> 31 << 32
        fits = -(1 << 15) <= constant < 1 << 15
        if fits and not found.constant and not uniform and varying:
            return
        graph.at = item.at
        if loops and (moving := pointer(base, uniform, shift)):
            base = moving
        elif part := build(uniform, shift):
            base = graph.binary("ADD", base, part)
        if not fits:
            base = graph.binary("ADD", base, graph.constant("u32", constant))
            constant = 0
        item.args = (base, build(varying, shift) or graph.constant("u32", 0), *data)
        item.imm = constant

    def visit(block: Block) -> None:
        old, block.items = block.items, []
        graph.block = block
        for item in old:
            if isinstance(item, Value) and item.op in MEMORY and item.args:
                address(item)
            if isinstance(item, Loop):
                loops.append(_Loop(item, _counters(item, sets), computed_in(item)))
            for inner in blocks_of(item):
                visit(inner)
                graph.block = block
            if isinstance(item, Loop):
                done = loops.pop()
                block.items += done.front
                if done.ends:
                    last = item.body.items.pop()
                    item.body.items += [moved for _, moved in done.ends]
                    item.body.items.append(last)
                    last.moves += done.ends
            block.items.append(item)

    visit(program)


# Sums --------------------------------------------------------------------------------------------


Term = tuple[int, Value, bool]  # 1 or -1, the value, and whether it is a product


def regroup(program: Block, graph: Graph) -> None:
    """Add up integer and fixed-point sums in the order that costs least.

    These sums wrap around, so their order does not matter. What does not change in the loop comes
    first, so that it can move out, and what is uniform before what is varying. A product comes
    after another part, so that both become one FMA.
    """
    uses: dict[int, int] = defaultdict(int)
    for item in walk(program):
        for v in reads(item):
            uses[id(v)] += 1
    new: dict[int, Value] = {}

    def is_sum(item: Item) -> bool:
        if not isinstance(item, Value) or item.type == "f16":
            return False
        return item.op in ("ADD", "SUB") and item.varying

    def total(terms: list[Term]) -> Term:
        if terms[0][0] < 0 and not terms[0][1].varying:
            terms = [(1, graph.constant(terms[0][1].type, 0), False), *terms]
        elif terms[0][0] < 0:
            terms = sorted(terms, key=lambda t: -t[0])
        sign, value, product = terms[0]
        for other, v, flag in terms[1:]:
            op = "ADD" if other == sign else "SUB"
            value, product = graph.binary(op, value, v, (product, flag)), False
        return sign, value, product

    def rebuild(terms: list[Term], inside: set[int]) -> Value:
        def order(term: Term) -> tuple:
            sign, v, product = term
            return id(v) in inside, v.varying, v.op != "CONST", product, -sign

        terms = sorted(terms, key=order)
        moving = [t for t in terms if id(t[1]) in inside and not t[1].varying]
        if len(moving) > 1:
            at = terms.index(moving[0])
            terms[at : at + len(moving)] = [total(moving)]
        return total(terms)[1]

    def visit(block: Block, inside: set[int]) -> None:
        """`inside` has the ids of the values that may change in the innermost loop."""
        here = {id(i) for i in block.items if is_sum(i)}
        # Each of these is only a part of another sum in the same block.
        parts = {
            id(v)
            for i in block.items
            if id(i) in here
            for v in i.args
            if id(v) in here and uses[id(v)] == 1
        }

        def terms(item: Value, sign: int) -> list[Term]:
            found = []
            signs = (sign, -sign if item.op == "SUB" else sign)
            for v, s, flag in zip(item.args, signs, item.products, strict=True):
                found += terms(v, s) if id(v) in parts else [(s, v, flag)]
            return found

        old, block.items = block.items, []
        for item in old:
            around = changing(item) if isinstance(item, Loop) else inside
            for inner in blocks_of(item):
                visit(inner, around)
            graph.block = block
            if id(item) in here and id(item) not in parts and len(found := terms(item, 1)) > 2:
                graph.at = item.at
                new[id(item)] = rebuild(found, inside)
            else:
                block.items.append(item)

    visit(program, set())
    replace(program, new)


def computed_in(loop: Loop) -> set[int]:
    """The ids of the values that are computed in a loop, although some may move out of it."""
    items = list(walk(loop.body))
    found = {id(i) for i in items if isinstance(i, Value)}
    return found | {id(phi) for i in items if isinstance(i, Set) for phi, _ in i.moves}


def changing(loop: Loop) -> set[int]:
    """The ids of those values that may be others in each round. `hoist` moves the rest out."""
    items = list(walk(loop.body))
    found = {id(phi) for i in items if isinstance(i, Set) for phi, _ in i.moves}
    for item in items:  # the arguments of a value come before it, or are PHIs
        if isinstance(item, Value):
            if item.op in MEMORY or any(id(a) in found for a in item.args):
                found.add(id(item))
    return found


# Uniform conditions -------------------------------------------------------------------------------


class _Conditions:
    """Replaces every uniform bool by a u32 that is 0 or not, because BRA tests a register for 0.

    `words` has the u32 for each bool, and whether it is inverted: 0 then means true.
    """

    def __init__(self, graph: Graph):
        self.graph = graph
        self.words: dict[int, tuple[Value, bool]] = {}

    def word(self, v: Value) -> tuple[Value, bool]:
        if v.op == "CONST":
            return self.graph.constant("u32", v.imm), False
        if v.op == "NOT":
            word, inverted = self.word(v.args[0])
            return word, not inverted
        return self.words[id(v)]

    def straight(self, v: Value) -> Value:
        """A u32 that is not 0 if the bool is true."""
        word, inverted = self.word(v)
        return self.flag(word, True) if inverted else word

    def flag(self, word: Value, inverted: bool = False) -> Value:
        """0 or 1."""
        g, one = self.graph, self.graph.constant("u32", 1)
        bit = g.binary("MIN", word, one)
        return g.binary("XOR", bit, one) if inverted else bit

    def per_lane(self, v: Value) -> Value:
        """A predicate for a uniform bool."""
        known = id(v) in self.words  # a PHI already has the type u32 then
        if v.varying or v.op == "CONST" or v.type != "bool" and not known:
            return v
        word, inverted = self.word(v)
        test = self.graph.value("TEST", "bool", word)
        return self.graph.opposite(test) if inverted else test

    def compare(self, v: Value) -> tuple[Value, bool]:
        g, (type_, form), (a, b) = self.graph, v.mods, v.args
        if type_ == "f16":
            inner = g.value("CMP", "bool", a, b, mods=v.mods)
            if inner.op == "CONST":
                return self.word(inner)
            inner.varying = True  # a predicate, although all lanes agree
            vote = g.value("VOTE", "u32", inner, mods=("any",))
            vote.varying = False
            return vote, False
        if form in ("eq", "ne"):
            zero = b.op == "CONST" and b.imm == 0
            return g.bits(a if zero else g.binary("SUB", a, b), "u32"), form == "eq"
        if form == "le":
            a, b = b, a  # a <= b is not b < a
        return g.bits(g.binary("SUB", g.binary("MAX", a, b), a), "u32"), form == "le"

    def logic(self, v: Value) -> tuple[Value, bool]:
        g, op, (a, b) = self.graph, v.mods[0], v.args
        (x, x_inverted), (y, y_inverted) = self.word(a), self.word(b)
        if op == "xor":
            return g.binary("XOR", self.flag(x), self.flag(y)), x_inverted != y_inverted
        # `or` is one instruction, and `a and b` is `not (not a or not b)`.
        turned = op == "and"
        x, y = (
            self.flag(w, True) if inverted != turned else w
            for w, inverted in ((x, x_inverted), (y, y_inverted))
        )
        return g.binary("OR", x, y), turned

    def block(self, block: Block) -> None:
        old, block.items = block.items, []
        for item in old:
            self.graph.block = block
            match item:
                case Value():
                    self.graph.at = item.at
                    if item.type == "bool" and not item.varying:
                        if item.op == "CMP":
                            self.words[id(item)] = self.compare(item)
                        elif item.op == "PLOG":
                            self.words[id(item)] = self.logic(item)
                        continue
                    if item.op == "SEL" and not item.varying:
                        word, inverted = self.word(item.args[2])
                        a, b = item.args[1::-1] if inverted else item.args[:2]
                        item.args = (a, b, word)
                    else:
                        item.args = tuple(map(self.per_lane, item.args))
                    block.items.append(item)
                case Set():
                    moves = []
                    for phi, value in item.moves:
                        if phi.type == "bool" and phi.varying:
                            value = self.per_lane(value)
                        elif phi.type == "bool" or id(phi) in self.words:
                            phi.type = "u32"
                            self.words[id(phi)] = phi, False
                            value = self.straight(value)
                        moves.append((phi, value))
                    item.moves = moves
                    block.items.append(item)
                case If():
                    if not item.cond.varying:
                        item.cond, inverted = self.word(item.cond)
                        item.inverted ^= inverted
                    block.items.append(item)
                case _:
                    block.items.append(item)
            for inner in blocks_of(item):
                self.block(inner)


def count_exactly(program: Block, graph: Graph) -> None:
    """Test a loop counter with `!=` instead of `<`, if it cannot jump over the limit.

    BRA needs one instruction less then. The counter must start at a constant, change by a constant
    in each round, and be tested each time, so both must be directly in the body of the loop. If the
    limit is not known, the test in front of the loop must be the same, and the counter must go up
    by 1.
    """
    starts: dict[int, list[Value]] = defaultdict(list)
    for item in walk(program):
        if isinstance(item, Set):
            for phi, value in item.moves:
                starts[id(phi)].append(value)

    def limit(test: Value, computed: set[int]) -> tuple[Value, int] | None:
        """The counter and the first value for which the test fails."""
        type_, form = test.mods
        if type_ not in ("i32", "u32") or form not in ("lt", "le"):
            return None
        for counter, end, sign in ((*test.args, 1), (*test.args[::-1], -1)):
            if end.op != "CONST" or counter.op not in ("ADD", "SUB") or id(counter) not in computed:
                continue
            phi, by = counter.args
            others = [v for v in starts[id(phi)] if v is not counter]
            if phi.op != "PHI" or by.op != "CONST" or len(others) != 1 or others[0].op != "CONST":
                continue
            start, last, step = (_number(v) for v in (others[0], end, by))
            step *= sign if counter.op == "ADD" else -sign
            if step <= 0:
                continue
            distance = (last - start) * sign
            if form == "le":  # the first value after `last` that the counter can have
                distance = distance // step * step + step
            stop = start + sign * distance
            low, high = (0, 1 << 32) if type_ == "u32" else (-1 << 31, 1 << 31)
            if distance > 0 and distance % step == 0 and low <= stop < high:
                return counter, stop
        return None

    def tested_before(test: Value, before: list[Item], computed: set[int]) -> bool:
        counter, end = test.args
        if test.mods[1] != "lt" or counter.op != "ADD" or id(counter) not in computed:
            return False
        phi, by = counter.args
        others = [v for v in starts[id(phi)] if v is not counter]
        if phi.op != "PHI" or by.op != "CONST" or by.imm != 1 or len(others) != 1:
            return False
        return any(
            isinstance(item, If)
            and item.inverted
            and item.cond.op == "CMP"
            and item.cond.mods == test.mods
            and _equal(item.cond.args[0], others[0])
            and _equal(item.cond.args[1], end)
            and bool(item.then.items)
            and isinstance(item.then.items[-1], Leave)
            for item in before
        )

    before: dict[int, list[Item]] = {}
    for block in [program, *(b for item in walk(program) for b in blocks_of(item))]:
        for n, item in enumerate(block.items):
            if isinstance(item, Loop):
                before[id(item)] = block.items[:n]
    for loop in walk(program):
        if not isinstance(loop, Loop):
            continue
        computed: set[int] = set()
        for item in loop.body.items:
            if isinstance(item, Value):
                computed.add(id(item))
            only_leaves = isinstance(item, If) and item.inverted and not item.other.items
            if not only_leaves or item.cond.op != "CMP" or id(item.cond) not in computed:
                continue
            if not isinstance(item.then.items[-1], Leave):
                continue
            if tested_before(item.cond, before[id(loop)], computed):
                item.cond.mods = (item.cond.mods[0], "ne")
            elif found := limit(item.cond, computed):
                counter, stop = found
                item.cond.args = (counter, graph.constant(counter.type, stop))
                item.cond.mods = (counter.type, "ne")


def follow_counters(program: Block, graph: Graph) -> None:
    """Add a constant in each round, instead of computing a value from the counter of the loop.

    That is possible if the value changes by the same amount in each round, such as
    `y + q16(4 * n)`. All of this wraps around, so no bit differs. It must save instructions, and
    what is computed only below a condition stays there.
    """

    def visit(block: Block) -> None:
        for item in list(block.items):
            for inner in blocks_of(item):
                visit(inner)
            if isinstance(item, Loop):
                front = _follow(program, item, graph)
                at = block.items.index(item)
                block.items[at:at] = front

    visit(program)


def _follow(program: Block, loop: Loop, graph: Graph) -> list[Item]:
    """Do this for one loop. Returns what goes in front of it."""
    sets: dict[int, list[Value]] = defaultdict(list)
    readers: dict[int, list[Item]] = defaultdict(list)
    for item in walk(loop.body):
        for v in reads(item):
            readers[id(v)].append(item)
    for item in walk(program):
        for phi, value in item.moves if isinstance(item, Set) else ():
            sets[id(phi)].append(value)
    counters, inside = _counters(loop, sets), computed_in(loop)
    if not counters:
        return []
    steps: dict[int, int | None] = {key: by for key, (_, by) in counters.items()}

    def step(v: Value) -> int | None:
        """What each round adds to a value, or None if that is not always the same."""
        if id(v) not in steps:
            steps[id(v)] = find_step(v) if id(v) in inside else 0
        return steps[id(v)]

    def find_step(v: Value) -> int | None:
        if v.type == "f16" or v.op not in ("BITS", "ADD", "SUB", "MUL", "SHL", "FMA"):
            return None
        a, *others = v.args
        by = step(a) if a.type != "f16" else None
        if by is None or v.op == "BITS":
            return by
        if v.op in ("ADD", "SUB"):
            other = step(others[0])
            return None if other is None else by + other if v.op == "ADD" else by - other
        if others[0].op != "CONST":
            return None
        factor = others[0].imm
        factor -= factor >> 31 << 32  # an FMA reads it with its sign, and the others do not mind
        if v.op == "SHL":
            return by << (factor & 31)
        if v.op == "MUL":
            return by * factor
        # A fixed-point product with a whole number is exact.
        zero = others[1].op == "CONST" and not others[1].imm
        exact = zero and not factor % (1 << v.imm)
        return by * (factor >> v.imm) if exact else None

    def start(v: Value) -> Value:
        """The value in the first round, computed in front of the loop."""
        if id(v) in counters:
            return counters[id(v)][0]
        if id(v) not in inside:
            return v
        graph.at = v.at
        args = [start(a) for a in v.args]
        if v.op in ("ADD", "SUB"):
            return graph.binary(v.op, *args, v.products)
        return graph.value(v.op, v.type, *args, mods=v.mods, imm=v.imm)

    def saved(v: Value) -> int:
        """The time of what only `v` needs, and `v` itself. A varying value takes twice as long."""
        # `fuse` makes one instruction of a sum and a product in it.
        fused = any(
            flag and _is_product(a) and a.varying == v.varying
            for flag, a in zip(v.products, v.args, strict=False)
        )
        cost = (1 + v.varying) * (v.op != "BITS" and not fused)
        for a in {id(a): a for a in v.args}.values():
            only = all(reader is v for reader in readers[id(a)])
            if only and step(a) and id(a) not in counters:  # what never changes can leave the loop
                cost += saved(a)
        return cost

    def always(block: Block) -> list[Value]:
        """The values that each round computes."""
        found = []
        for item in block.items:
            if isinstance(item, Value):
                found.append(item)
            elif isinstance(item, Scope):
                found += always(item.body)
        return found

    front, ends, new = Block(), [], {}
    graph.block, each = front, always(loop.body)
    known = set(map(id, each))
    for v in each:
        if v.op == "BITS" or not step(v):
            continue
        copied = any(isinstance(r, Set) for r in readers[id(v)])  # such as the start of a loop
        if saved(v) <= (1 + v.varying) * (1 + copied):
            continue
        if all(id(r) in known and step(r) and r.op != "BITS" for r in readers[id(v)]):
            continue  # it is only a part of others
        first, phi = start(v), graph.phi(v.type)
        phi.varying, by = v.varying, graph.constant(v.type, step(v))
        front.items.append(Set([(phi, first)]))
        moved = Value("ADD", v.type, (phi, by), (machine(v.type),), varying=v.varying, at=v.at)
        ends.append((phi, moved))
        new[id(v)] = phi
    if ends:
        last = loop.body.items.pop()
        loop.body.items += [moved for _, moved in ends]
        loop.body.items.append(last)
        last.moves += ends
        replace(program, new)
    return front.items


def count_down(program: Block, graph: Graph) -> None:
    """Let a counter that is only a counter end at 0, which BRA can test without a SUB.

    If it goes up by 1, it may also be read after the loop: one SUB there finds out how far it got.
    """
    uses: dict[int, int] = defaultdict(int)
    sets: dict[int, list[Set]] = defaultdict(list)
    for item in walk(program):
        for v in reads(item):
            uses[id(v)] += 1
        if isinstance(item, Set):
            for phi, _ in item.moves:
                sets[id(phi)].append(item)
    for loop in walk(program):
        if not isinstance(loop, Loop):
            continue
        for item in loop.body.items:
            test = item.cond if isinstance(item, If) else None
            if not test or test.op != "CMP" or test.mods[1:] != ("ne",) or test.varying:
                continue
            counter, end = test.args
            if counter.op != "ADD" or counter.args[1].op != "CONST" or end.type not in INTEGERS:
                continue
            phi, by = counter.args
            by_one = by.imm == 1 and end.op == "CONST"
            after = _reads_after(program, loop, (phi, counter)) if by_one else {}
            inside = {id(v): uses[id(v)] for v in (phi, counter)}
            for _, sets_after in after.values():
                for item_after, target in sets_after:
                    inside[id(next(v for p, v in item_after.moves if p is target))] -= 1
            only = inside[id(phi)] == 1 and inside[id(counter)] == 2 and uses[id(test)] == 1
            if not only or phi.op != "PHI" or phi.varying or len(sets[id(phi)]) != 2:
                continue
            first, last = sets[id(phi)]
            if last is not loop.body.items[-1]:
                continue
            start = next(v for p, v in first.moves if p is phi)
            step = _number(by)
            if start.op != "CONST" or (step != 1 and end.op != "CONST"):
                continue
            if end.op == "CONST":
                count, left = divmod(_number(end) - _number(start), step)
                if left or count <= 0:  # it wraps around, or never ends
                    continue
                rounds = graph.constant(end.type, count)
            elif start.imm == 0:
                rounds = end
            else:
                continue
            first.moves = [(p, rounds if p is phi else v) for p, v in first.moves]
            counter.args = (phi, graph.constant(counter.type, -1))
            test.args = (counter, graph.constant(counter.type, 0))
            for scope, sets_after in after.values():
                _count_back(program, graph, scope, sets_after, end)


def _reads_after(
    program: Block, loop: Loop, counters: tuple[Value, ...]
) -> dict[int, tuple[Scope, list[tuple[Set, Value]]]]:
    """The PHIs behind scopes around the loop that only ever get one of the counters.

    Each has its scope and the `Set`s that write it, and the key is the id of the PHI.
    """
    around = {id(i) for i in walk(program) if isinstance(i, Scope) and loop in walk(i.body)}
    found: dict[int, tuple[Scope, list[tuple[Set, Value]]]] = {}
    others: set[int] = set()
    for item in walk(program):
        for phi, value in item.moves if isinstance(item, Set) else ():
            if value in counters and id(phi.join) in around:
                found.setdefault(id(phi), (phi.join, []))[1].append((item, phi))
            else:
                others.add(id(phi))
    return {key: value for key, value in found.items() if key not in others}


def _count_back(
    program: Block, graph: Graph, scope: Scope, sets: list[tuple[Set, Value]], end: Value
) -> None:
    """A PHI gets a counter that now counts down. Read `end` minus that instead."""
    old = sets[0][1]
    left = Value("PHI", old.type, (), varying=old.varying, at=old.at, join=scope)
    left.rounds = old.rounds
    for item, _ in sets:
        item.moves = [(left if p is old else p, v) for p, v in item.moves]
    graph.at, graph.block = old.at, Block()
    count = graph.binary("SUB", end, left)
    for block in [program, *(b for item in walk(program) for b in blocks_of(item))]:
        if scope in block.items:
            block.items.insert(block.items.index(scope) + 1, count)
            break
    replace(program, {id(old): count})


def test_last(program: Block) -> None:
    """Move the values after the last test of a loop in front of it, to save a branch."""
    for loop in walk(program):
        if not isinstance(loop, Loop) or not loop.body.items:
            continue
        *items, last = loop.body.items
        n = len(items)
        while n and isinstance(v := items[n - 1], Value) and v.op not in MEMORY:
            n -= 1
        if not n or not isinstance(last, Set) or not isinstance(test := items[n - 1], If):
            continue
        # Lanes that leave on their own need no varying values any more.
        if not test.cond.varying or not any(v.varying for v in items[n:]):
            loop.body.items = [*items[: n - 1], *items[n:], items[n - 1], last]


def _equal(a: Value, b: Value) -> bool:
    """Do both surely have the same value, although they may be computed twice?"""
    if a is b:
        return True
    same = (a.op, a.type, a.mods, a.imm) == (b.op, b.type, b.mods, b.imm)
    if not same or not a.args or a.op in MEMORY or len(a.args) != len(b.args):
        return False
    return all(map(_equal, a.args, b.args))


def _number(v: Value) -> int:
    return v.imm - (v.imm >> 31 << 32) if v.type == "i32" else v.imm


def fold_ifs(program: Block) -> None:
    """Replace each `If` with a constant condition by one side, and drop what cannot run."""

    def visit(block: Block) -> None:
        kept: list[Item] = []
        for item in block.items:
            for inner in blocks_of(item):
                visit(inner)
            if isinstance(item, If) and item.cond.op == "CONST":
                kept += (item.then if (item.cond.imm != 0) != item.inverted else item.other).items
            else:
                kept.append(item)
            if kept and isinstance(kept[-1], Leave):
                break
        block.items = kept

    visit(program)


def prepare(program: Block, graph: Graph, fast: bool = True) -> None:
    fold_ifs(program)
    drop_copies(program)
    if fast:
        drop_last_leaves(program)
        splice_scopes(program)
        drop_copies(program)
        count_exactly(program, graph)
    find_varying(program)
    if fast:
        share(program)  # equal parts of addresses can follow the same pointer
        split_addresses(program, graph)
        drop_dead(program)
        share(program)  # a sum that is used twice should stay in one piece
        regroup(program, graph)
        drop_dead(program)
        follow_counters(program, graph)
        drop_dead(program)
        count_down(program, graph)
        shift_factors(program, graph)
    fuse(program, graph)
    conditions = _Conditions(graph)
    conditions.block(program)


# Making it faster ---------------------------------------------------------------------------------


def replace(program: Block, new: dict[int, Value]) -> None:
    """Read other values instead. `new` maps the ids of the old ones."""

    def of(v: Value) -> Value:
        while id(v) in new:
            v = new[id(v)]
        return v

    if not new:
        return
    for item in walk(program):
        match item:
            case Value():
                item.args = tuple(map(of, item.args))
            case Set():
                item.moves = [(p, of(v)) for p, v in item.moves if id(p) not in new]
            case If():
                item.cond = of(item.cond)


def drop_copies(program: Block) -> None:
    """Remove each PHI that only ever gets one value, or itself.

    Not if lanes come from different rounds of a loop: then one uniform value inside the loop
    becomes a varying one after it.
    """
    while True:
        inputs: dict[int, dict[int, Value]] = defaultdict(dict)
        for item in walk(program):
            if isinstance(item, Set):
                for phi, value in item.moves:
                    if value is not phi:
                        inputs[id(phi)][id(value)] = value
                    if phi.rounds:
                        inputs[id(phi)][0] = phi
        new = {key: next(iter(v.values())) for key, v in inputs.items() if len(v) == 1}
        # One at a time if they depend on each other.
        new = {key: v for key, v in new.items() if id(v) not in new}
        if not new:
            return
        replace(program, new)


def drop_dead(program: Block) -> None:
    """Remove what no effect and no condition depends on."""
    sources: dict[int, list[Value]] = defaultdict(list)
    for item in walk(program):
        if isinstance(item, Set):
            for phi, value in item.moves:
                sources[id(phi)].append(value)
    needed: set[int] = set()

    def need(value: Value) -> None:
        pending = [value]
        while pending:
            v = pending.pop()
            if id(v) not in needed:
                needed.add(id(v))
                pending += [*v.args, *sources[id(v)]]

    def has_effect(item: Item) -> bool:
        return isinstance(item, Leave | Loop) or isinstance(item, Value) and item.op in EFFECTS

    # A condition counts only if something in its branches does, which more values may change.
    before = -1
    while before != len(needed):
        before = len(needed)
        for item in walk(program):
            if isinstance(item, Value) and item.op in EFFECTS:
                need(item)
            if isinstance(item, If) and id(item.cond) not in needed:
                inside = [i for b in blocks_of(item) for i in walk(b)]
                sets = [p for i in inside if isinstance(i, Set) for p, _ in i.moves]
                if any(map(has_effect, inside)) or any(id(p) in needed for p in sets):
                    need(item.cond)

    def clean(block: Block) -> None:
        kept: list[Item] = []
        for item in block.items:
            for inner in blocks_of(item):
                clean(inner)
            if isinstance(item, Set):
                item.moves = [(p, v) for p, v in item.moves if id(p) in needed and p is not v]
            empty = (
                (isinstance(item, Value) and id(item) not in needed)
                or (isinstance(item, Set) and not item.moves)
                or (isinstance(item, If | Scope) and not any(b.items for b in blocks_of(item)))
            )
            if not empty:
                kept.append(item)
        block.items = kept

    clean(program)


def share(program: Block) -> None:
    """Compute equal values once. A value is known in its block and in those inside it."""
    new: dict[int, Value] = {}
    known: dict[tuple, Value] = {}

    def visit(block: Block) -> None:
        added, kept = [], []
        for item in block.items:
            if isinstance(item, Value) and item.op not in MEMORY:
                item.args = tuple(new.get(id(a), a) for a in item.args)
                args = tuple(map(id, item.args))
                key = (item.op, item.type, args, item.mods, item.imm, item.varying)
                if key in known:
                    new[id(item)] = known[key]
                    continue
                known[key] = item
                added.append(key)
            for inner in blocks_of(item):
                visit(inner)
            kept.append(item)
        block.items = kept
        for key in added:
            del known[key]

    visit(program)
    replace(program, new)


def lift(program: Block) -> None:
    """Compute in front of an `if` what both sides of it compute anyway."""
    new: dict[int, Value] = {}

    def keys(block: Block, moved: dict[int, Value]) -> dict[tuple, Value]:
        """What a side computes from values that are known in front of the `if`."""
        here = {id(i) for i in block.items if isinstance(i, Value)} - moved.keys()
        found: dict[tuple, Value] = {}
        for v in block.items:
            if not isinstance(v, Value) or v.op in MEMORY or id(v) in moved:
                continue
            if not any(id(a) in here for a in v.args):
                args = tuple(id(moved.get(id(a), a)) for a in v.args)
                found.setdefault((v.op, v.type, args, v.mods, v.imm, v.varying), v)
        return found

    def visit(block: Block) -> None:
        kept: list[Item] = []
        for item in block.items:
            for inner in blocks_of(item):
                visit(inner)
            if isinstance(item, If):
                moved: dict[int, Value] = {}
                while True:
                    then, other = keys(item.then, moved), keys(item.other, moved)
                    both = [k for k in then if k in other]
                    if not both:
                        break
                    for key in both:
                        kept.append(then[key])
                        moved[id(then[key])] = moved[id(other[key])] = then[key]
                        if other[key] is not then[key]:
                            new[id(other[key])] = then[key]
                for side in blocks_of(item):
                    side.items = [i for i in side.items if id(i) not in moved]
            kept.append(item)
        block.items = kept

    visit(program)
    replace(program, new)


def hoist(program: Block) -> None:
    """Move values in front of every loop that does not change them (DEC-082).

    This may compute a value that no lane needs. It cannot do harm, because what uses memory stays.
    """
    depth: dict[int, int] = {}  # loops around the place of a value
    fronts: list[list[Item]] = []  # what goes in front of each loop around the current place

    def visit(block: Block) -> None:
        old, block.items = block.items, []
        for item in old:
            if isinstance(item, Value) and item.op in MEMORY:
                depth[id(item)] = len(fronts)  # it may give another value in each round
            elif isinstance(item, Value):
                needed = item.args
                level = max((depth.get(id(p), 0) for p in needed), default=0)
                depth[id(item)] = level
                (fronts[level] if level < len(fronts) else block.items).append(item)
                continue
            if isinstance(item, Loop):
                fronts.append([])
                visit(item.body)
                block.items += fronts.pop()
            else:
                for inner in blocks_of(item):
                    visit(inner)
            block.items.append(item)

    # Where a PHI is read: after its `If` or `Scope`, or in the loop that changes it.
    joins: dict[int, int] = {}

    def levels(block: Block, loops: int) -> None:
        for item in block.items:
            if isinstance(item, If | Scope):
                joins[id(item)] = loops
            if isinstance(item, Set):
                for phi, _ in item.moves:
                    known = joins.get(id(phi.join), max(depth.get(id(phi), 0), loops))
                    depth[id(phi)] = known
            for inner in blocks_of(item):
                levels(inner, loops + isinstance(item, Loop))

    levels(program, 0)
    visit(program)


def drop_last_leaves(program: Block) -> None:
    """Remove each `Leave` that goes where the program goes on anyway."""

    def visit(block: Block, ends: frozenset[int]) -> None:
        """`ends` are the scopes that end where this block ends."""
        while block.items and isinstance(last := block.items[-1], Leave) and id(last.scope) in ends:
            block.items.pop()
        for item in block.items:
            here = ends if item is block.items[-1] else frozenset()
            if isinstance(item, Scope):
                visit(item.body, here | {id(item)})
            elif isinstance(item, Loop):
                visit(item.body, frozenset())
            else:
                for inner in blocks_of(item):
                    visit(inner, here)

    visit(program, frozenset())


def splice_scopes(program: Block) -> None:
    """Replace each scope that nothing leaves by what is in it, and drop what then cannot run."""
    left = {id(item.scope) for item in walk(program) if isinstance(item, Leave)}

    def visit(block: Block) -> None:
        kept: list[Item] = []
        for item in block.items:
            for inner in blocks_of(item):
                visit(inner)
            kept += item.body.items if isinstance(item, Scope) and id(item) not in left else [item]
            if kept and isinstance(kept[-1], Leave):
                break  # such as the rounds behind a `break` that always happens
        block.items = kept

    visit(program)


def unpack(program: Block) -> None:
    """`a >> 8 * n & 255` is one instruction, and so is half of a word."""
    for item in walk(program):
        if not (isinstance(item, Value) and item.op == "AND" and item.args[1].op == "CONST"):
            continue
        shifted, mask = item.args[0].root, item.args[1].imm
        bits = {0xFF: 8, 0xFFFF: 16}.get(mask)
        if bits and shifted.op == "SHR" and shifted.args[1].op == "CONST":
            by = shifted.args[1].imm & 31
            if by % bits == 0:
                item.op, item.args = "UNPACK", shifted.args[:1]
                item.mods, item.imm = (f"u{bits}",), by // bits


def optimize(program: Block) -> None:
    unpack(program)
    share(program)
    lift(program)
    hoist(program)
    test_last(program)
    share(program)
    drop_dead(program)


def expand_choices(program: Block) -> None:
    """A uniform `c ? a : b` needs a branch, because SEL cannot write an sGPR (DEC-034)."""

    def visit(block: Block) -> None:
        kept: list[Item] = []
        for item in block.items:
            if isinstance(item, Value) and item.op == "SEL" and not item.varying:
                a, b, cond = item.args
                kept.append(If(cond, Block([Set([(item, a)])]), Block([Set([(item, b)])])))
                item.op, item.args, item.mods = "PHI", (), ()
                continue
            for inner in blocks_of(item):
                visit(inner)
            kept.append(item)
        block.items = kept

    visit(program)


def check_places(program: Block) -> None:
    """An internal check: every value is computed before it is read, in the order of the text."""
    phis = {id(p) for i in walk(program) if isinstance(i, Set) for p, _ in i.moves}

    def visit(block: Block, known: set[int]) -> None:
        def read(v: Value) -> None:
            there = v.op in FLOATING or id(v) in known or id(v) in phis
            assert there, f"{v.op} is read too early"

        for item in block.items:
            match item:
                case Value():
                    for a in item.args:
                        read(a)
                    known.add(id(item))
                case Set():
                    for _, v in item.moves:
                        read(v)
                case If():
                    read(item.cond)
            for inner in blocks_of(item):
                visit(inner, known)

    visit(program, set())
