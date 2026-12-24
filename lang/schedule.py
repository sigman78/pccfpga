"""Put instructions in an order in which a warp waits less for its own results.

Only the order between two places where the warp may branch or EXEC may change is different. What
takes long starts early, and what does not depend on it goes in between. Everything else keeps the
order of the source, because values that live longer need more registers.
"""

from collections import defaultdict

from lang.machine import Code, Node, Register
from tools.trace.cost import F16_ARITHMETIC, Costs

MOVABLE = frozenset(
    "ADD SUB MUL MIN MAX FMA ITOF FTOI AND OR XOR SHL SHR PACK UNPACK MOVI SEL CMP PLOG SFU COPY "
    "LD ST ATOM_ADD".split()
)


def schedule(code: Code, costs: Costs) -> Code:
    found: Code = []
    part: list[Node] = []
    copies, times = _copies(code), _Times(costs)
    for item in code:
        # A guarded one is part of an `if`, unless it goes on with its guard.
        if isinstance(item, Node) and item.name in MOVABLE and (not item.guard or item.keeps):
            part.append(item)
            continue
        found += _order(part, copies, times)
        found.append(item)
        part = []
    return found + _order(part, copies, times)


class _Times:
    """How long instructions take on the target, from spec/costs.yaml."""

    def __init__(self, costs: Costs):
        self.costs = costs

    def latency(self, node: Node) -> int:
        """Cycles until the result can be used. Loads from `GLOB` are expected to miss."""
        if node.name in ("LD", "ATOM_ADD"):
            space = node.mods[-1]
            return self.costs.latency["memory" if space == "glob" else space]
        if node.name == "COPY":  # mostly both become one register, and this no instruction
            return 0
        half = node.mods and node.mods[0] == "f16" and node.name in F16_ARITHMETIC
        return self.costs.latency["f16" if half else self.costs.classes[node.name]]

    def turn(self, node: Node) -> int:
        """Cycles until this warp has its next turn, if all the others do the same."""
        if node.name == "COPY":
            return 0
        varying = node.result.kind != "s" if node.result else True
        if varying:
            beats = self.costs.vector_beats(node.name, node.mods[0] if node.mods else None)
        else:
            beats = self.costs.occupancy["scalar"]
        return self.costs.target.max_warps * beats


def _copies(code: Code) -> dict[int, list[int]]:
    """For each register, those it is copied to later. All by their ids.

    Both can only become one register if nobody reads the old value after the new one is there. So
    what reads the old one has to stay in front.
    """
    found: dict[int, list[int]] = defaultdict(list)
    for item in code:
        if isinstance(item, Node):
            for node in (item, *item.edge, *item.other):
                if node.name == "COPY" and isinstance(node.reads[0].reg, Register):
                    found[id(node.reads[0].reg)].append(id(node.result))
    return found


def _needs(nodes: list[Node], copies: dict[int, list[int]], times: _Times) -> list[dict[int, int]]:
    """For each node, those that must come before it, and how many cycles before."""
    needs: list[dict[int, int]] = [{} for _ in nodes]
    writer: dict[int, int] = {}  # by the id of a register
    readers: dict[int, list[int]] = defaultdict(list)
    stores: list[int] = []  # what changes memory
    loads: list[int] = []

    def after(n: int, earlier: int, cycles: int = 0) -> None:
        needs[n][earlier] = max(cycles, needs[n].get(earlier, 0))

    for n, node in enumerate(nodes):
        guard = [node.guard] if node.guard else []
        read = {id(o.reg) for o in [*node.reads, *guard] if isinstance(o.reg, Register)}
        for reg in read:
            if reg in writer:
                after(n, writer[reg], times.latency(nodes[writer[reg]]))
        if node.result:
            reg = id(node.result)
            for earlier in readers[reg]:
                after(n, earlier)
            if reg in writer:  # also if each writes one half
                after(n, writer[reg])
            for old in copies.get(reg, ()):
                for earlier in readers[old]:
                    after(n, earlier)
            writer[reg] = n
            readers[reg] = []
        for reg in read:
            readers[reg].append(n)
        if node.name in ("LD", "ST", "ATOM_ADD") and node.mods[-1] != "const":
            for earlier in stores if node.name == "LD" else [*stores, *loads]:
                after(n, earlier)
            (loads if node.name == "LD" else stores).append(n)
    return needs


def _order(nodes: list[Node], copies: dict[int, list[int]], times: _Times) -> list[Node]:
    if len(nodes) < 3:
        return nodes
    needs = _needs(nodes, copies, times)
    followers: list[list[tuple[int, int]]] = [[] for _ in nodes]
    for n, before in enumerate(needs):
        for earlier, cycles in before.items():
            followers[earlier].append((n, cycles))
    turn = [times.turn(node) for node in nodes]
    # How long everything that waits for a node takes at least.
    height = [0] * len(nodes)
    for n in reversed(range(len(nodes))):
        height[n] = max((max(c, turn[n]) + height[m] for m, c in followers[n]), default=0)
    left = [len(before) for before in needs]
    ready = {n: 0 for n, count in enumerate(left) if not count}  # and from when on
    found, now = [], 0
    while ready:
        first = max(now, min(ready.values()))
        can = [n for n, time in ready.items() if time <= first]
        best = max(can, key=lambda n: (height[n], -n))  # else the first in the source
        del ready[best]
        found.append(nodes[best])
        for n, cycles in followers[best]:
            left[n] -= 1
            needs[n][best] = first + cycles
            if not left[n]:
                ready[n] = max(needs[n].values())
        now = first + turn[best]
    return found
