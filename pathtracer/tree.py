"""A tree of boxes over the triangles of a scene, and how the kernels read it.

**Coordinates** are whole numbers from 0 to 32767 along each axis, with one scale for all three.
Triangles that have no area in them are left out. That makes no holes, because their neighbors have
the same corners.

**A node** has 16 words, two lines of the cache. For each axis, a word for each of its 4 children
holds the lower side of the box in the low half and the upper side in the high half. The last four
words say what the children are:

- a node: its number
- a leaf: LEAF | (triangles - 1) << COUNT_SHIFT | number of the first one
- nothing: NOTHING, with a box that no ray meets

**A triangle** has 9 half words: x, y and z of each corner. The triangles of a leaf follow each
other.
"""

from dataclasses import dataclass

import numpy as np

WIDTH = 4  # children of a node
LEAF_SIZE = 4  # triangles
LAST = 32767  # the largest coordinate
LEAF = 1 << 20
COUNT_SHIFT = 18
NOTHING = 0xFFFFFFFF
DEPTH = 60  # of the stack
# The cost of a triangle, compared with a node. Both take 100 to 140 instructions
TRIANGLE = 1.0
PENALTY = 3e-6  # what a node costs more, as a part of the surface of the whole scene


@dataclass(frozen=True)
class Tree:
    nodes: np.ndarray  # [node, 16] of u32
    corners: np.ndarray  # [triangle, corner, axis] of u16
    order: np.ndarray  # the number that each triangle had before
    low: np.ndarray  # where 0 is
    step: float  # between two whole numbers


def quantize(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    low, high = corners.min((0, 1)), corners.max((0, 1))
    step = float((high - low).max() / (LAST - 4))
    return np.rint((corners - low) / step).astype(np.int64) + 2, low - 2 * step, step


def area(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Half the surface of boxes, which are 1 larger on each side, as in the nodes."""
    side = (high - low + 2).astype(float)
    x, y, z = side[..., 0], side[..., 1], side[..., 2]
    return x * y + y * z + z * x


@dataclass(frozen=True)
class Pairs:
    """A tree in which each node has two children, down to single triangles.

    The children of a node have larger numbers than the node itself.
    """

    order: np.ndarray  # of the triangles
    first: np.ndarray  # [node], in `order`
    count: np.ndarray
    children: np.ndarray  # [node, 2], or -1
    low: np.ndarray  # [node, axis]
    high: np.ndarray


def pairs(low: np.ndarray, high: np.ndarray) -> Pairs:
    """Split boxes [triangle, axis] where the surface area heuristic is best, one level at a time.

    It tries every place between two triangles, sorted along each axis.
    """
    total = len(low)
    order = np.arange(total)
    first, count = [np.zeros(1, int)], [np.array([total])]
    children: list[np.ndarray] = []
    lows, highs = [low.min(0)[None]], [high.max(0)[None]]
    made = 1
    while True:
        start, length = first[-1], count[-1]
        split = np.flatnonzero(length > 1)
        found = np.full((len(start), 2), -1)
        children.append(found)
        if not len(split):
            break
        start, length = start[split], length[split]
        # All triangles of the nodes to split, node by node
        node = np.repeat(np.arange(len(split)), length)
        begin = np.cumsum(length) - length
        place = np.arange(len(node)) - begin[node]  # in its node
        at = start[node] + place
        best = np.full(len(split), np.inf)
        cut = np.zeros(len(split), int)
        chosen = order[at]
        far = node[:, None] << 17  # keeps the nodes apart in the running minimum and maximum
        for axis in range(3):
            which = order[at]
            which = which[np.lexsort((which, (low + high)[which, axis], node))]
            a, b = low[which], high[which]
            left = area(np.minimum.accumulate(a - far) + far, np.maximum.accumulate(b + far) - far)
            right = area(
                np.minimum.accumulate((a + far)[::-1])[::-1] - far,
                np.maximum.accumulate((b - far)[::-1])[::-1] + far,
            )
            cost = np.full(len(node), np.inf)
            inner = np.flatnonzero(place + 1 < length[node])
            cost[inner] = left[inner] * (place[inner] + 1)
            cost[inner] += right[inner + 1] * (length[node] - place - 1)[inner]
            least = np.minimum.reduceat(cost, begin)
            _, where = np.unique(node[cost == least[node]], return_index=True)
            where = np.flatnonzero(cost == least[node])[where]
            better = least < best
            best[better], cut[better] = least[better], place[where][better] + 1
            chosen = np.where(better[node], which, chosen)
        order[at] = chosen
        found[split, 0] = made + 2 * np.arange(len(split))
        found[split, 1] = found[split, 0] + 1
        made += 2 * len(split)
        first.append(np.stack([start, start + cut], 1).ravel())
        count.append(np.stack([cut, length - cut], 1).ravel())
        ends = np.stack([begin, begin + cut], 1).ravel()
        lows.append(np.minimum.reduceat(low[chosen], ends))
        highs.append(np.maximum.reduceat(high[chosen], ends))
    parts = (first, count, children, lows, highs)
    return Pairs(order, *(np.concatenate(part) for part in parts))


class Builder:
    """Makes nodes with up to WIDTH children out of `Pairs`, so that rays cost the least.

    A ray meets a box about as often as its surface is large. So the cost of a node is its surface,
    that of a leaf is its surface * TRIANGLE for each triangle, and each node costs PENALTY more,
    because it needs memory. `cost[x, n]` is the lowest one for the part of the tree below `x` with
    up to n + 1 roots.
    """

    def __init__(self, corners: np.ndarray, which: np.ndarray):
        self.which = which
        self.tree = found = pairs(corners[which].min(1), corners[which].max(1))
        surface = area(found.low, found.high)
        self.cost = np.full((len(surface), WIDTH), np.inf)
        self.roots = np.zeros((len(surface), WIDTH), int)  # of those, how many are on the left
        self.cut = np.zeros(len(surface), int)  # the same for the children of a node
        self.is_leaf = found.count <= LEAF_SIZE
        leaf = np.where(self.is_leaf, surface * TRIANGLE * found.count, np.inf)
        self.cost[:] = leaf[:, None]
        inner = found.children[:, 0] >= 0
        height = self.heights(found.children)
        for level in range(1, height.max() + 1):
            x = np.flatnonzero(inner & (height == level))
            left, right = (self.cost[found.children[x, side]] for side in (0, 1))
            # [node, roots on the left - 1], for all numbers of roots from 2 on
            sums = {n: left[:, : n - 1] + right[:, n - 2 :: -1] for n in range(2, WIDTH + 1)}
            self.cut[x] = sums[WIDTH].argmin(1) + 1
            node = sums[WIDTH].min(1) + surface[x] + PENALTY * surface[0]
            self.is_leaf[x] &= leaf[x] <= node
            self.cost[x, 0] = np.minimum(leaf[x], node)
            for n, sum_ in sums.items():
                least = sum_.min(1)
                better = least < self.cost[x, n - 2]
                self.cost[x, n - 1] = np.where(better, least, self.cost[x, n - 2])
                self.roots[x, n - 1] = np.where(better, sum_.argmin(1) + 1, 0)
        self.nodes: list[np.ndarray] = []
        self.leaves: list[np.ndarray] = []
        self.count = 0  # of triangles in leaves

    @staticmethod
    def heights(children: np.ndarray) -> np.ndarray:
        height = np.zeros(len(children), int)
        for x in range(len(children) - 1, -1, -1):
            if children[x, 0] >= 0:
                height[x] = max(height[children[x, 0]], height[children[x, 1]]) + 1
        return height

    def forest(self, x: int, most: int) -> list[int]:
        """The best roots for the part of the tree below `x`."""
        while most > 1 and not self.roots[x, most - 1]:
            most -= 1
        if most == 1:
            return [x]
        left, right = self.tree.children[x]
        first = self.roots[x, most - 1]
        return self.forest(left, first) + self.forest(right, most - first)

    def build(self, x: int = 0) -> int:
        number = len(self.nodes)
        node = np.zeros(4 * WIDTH, np.uint32)
        self.nodes.append(node)
        node[:12], node[12:] = LAST, NOTHING  # the lower side is above the upper one
        left, right = self.tree.children[x]
        cut = self.cut[x]
        for n, child in enumerate(self.forest(left, cut) + self.forest(right, WIDTH - cut)):
            low, high = self.tree.low[child], self.tree.high[child]
            node[n:12:4] = (low - 1) | (high + 1) << 16  # room for what the kernels round
            if self.is_leaf[child]:
                first, count = self.tree.first[child], self.tree.count[child]
                node[12 + n] = LEAF | (count - 1) << COUNT_SHIFT | self.count
                self.leaves.append(self.which[self.tree.order[first : first + count]])
                self.count += count
            else:
                node[12 + n] = self.build(child)
        return number


def deepest(nodes: np.ndarray) -> int:
    """How many entries the stack of a ray may need."""
    need = np.zeros(len(nodes), int)
    for number in range(len(nodes) - 1, -1, -1):  # the children of a node come behind it
        children = nodes[number, 12:]
        inner = children[children < LEAF]
        need[number] = (children != NOTHING).sum() - 1 + need[inner].max(initial=0)
    return int(need[0])


def build(corners: np.ndarray) -> Tree:
    """The tree of triangles with their corners in the scene."""
    whole, low, step = quantize(corners)
    sides = whole[:, 1:] - whole[:, :1]
    seen = np.flatnonzero(np.cross(sides[:, 0], sides[:, 1]).any(1))
    if len(seen) >= 1 << COUNT_SHIFT:
        raise ValueError(f"{len(seen)} triangles, and only {(1 << COUNT_SHIFT) - 1} have a number")
    if len(seen) <= LEAF_SIZE:
        raise ValueError("the root must be a node, so a scene needs more triangles")
    builder = Builder(whole, seen)
    builder.build()
    nodes, order = np.array(builder.nodes), np.concatenate(builder.leaves)
    if (need := deepest(nodes)) > DEPTH:
        raise ValueError(f"a ray may need {need} entries of the stack, and it has {DEPTH}")
    return Tree(nodes, whole[order].astype(np.uint16), order, low, step)
