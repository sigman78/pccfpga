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
BINS = 16
TRAVERSAL = 1.0  # the cost of a node, in triangles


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
    side = (high - low).astype(float)
    x, y, z = side[..., 0], side[..., 1], side[..., 2]
    return x * y + y * z + z * x


class Builder:
    def __init__(self, corners: np.ndarray):
        self.low, self.high = corners.min(1), corners.max(1)
        self.middle = (self.low + self.high) / 2
        self.nodes: list[np.ndarray] = []
        self.leaves: list[np.ndarray] = []
        self.count = 0  # of triangles in leaves

    def bounds(self, which: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.low[which].min(0), self.high[which].max(0)

    def split(self, which: np.ndarray) -> list[np.ndarray]:
        """In two parts, where the surface area heuristic is best."""
        middle = self.middle[which]
        first, last = middle.min(0), middle.max(0)
        best, chosen = np.inf, None
        for axis in range(3):
            if first[axis] == last[axis]:
                continue
            place = (middle[:, axis] - first[axis]) * (BINS / (last[axis] - first[axis]))
            place = np.minimum(place.astype(int), BINS - 1)
            low, high = np.full((BINS, 3), 1 << 30), np.full((BINS, 3), -1)
            np.minimum.at(low, place, self.low[which])
            np.maximum.at(high, place, self.high[which])
            count = np.bincount(place, minlength=BINS)
            below = np.cumsum(count)[:-1]
            up = area(np.minimum.accumulate(low), np.maximum.accumulate(high))[:-1]
            down = area(np.minimum.accumulate(low[::-1]), np.maximum.accumulate(high[::-1]))
            cost = up * below + down[::-1][1:] * (len(which) - below)
            cost[(below == 0) | (below == len(which))] = np.inf
            at = int(cost.argmin())
            if cost[at] < best:
                best, chosen = cost[at], place <= at
        if chosen is None:  # all in one place
            chosen = np.arange(len(which)) < len(which) // 2
        return [which[chosen], which[~chosen]]

    def build(self, which: np.ndarray) -> int:
        number = len(self.nodes)
        node = np.zeros(16, np.uint32)
        self.nodes.append(node)
        children = [which]
        while len(children) < WIDTH:
            large = [n for n, child in enumerate(children) if len(child) > LEAF_SIZE]
            if not large:
                break
            at = max(large, key=lambda n: float(area(*self.bounds(children[n]))))
            children[at : at + 1] = self.split(children[at])
        node[:12], node[12:] = LAST, NOTHING  # the lower side is above the upper one
        for n, child in enumerate(children):
            low, high = self.bounds(child)
            node[n:12:4] = (low - 1) | (high + 1) << 16  # room for what the kernels round
            if len(child) <= LEAF_SIZE:
                node[12 + n] = LEAF | (len(child) - 1) << COUNT_SHIFT | self.count
                self.leaves.append(child)
                self.count += len(child)
            else:
                node[12 + n] = self.build(child)
        return number


def build(corners: np.ndarray) -> Tree:
    """The tree of triangles with their corners in the scene."""
    whole, low, step = quantize(corners)
    sides = whole[:, 1:] - whole[:, :1]
    seen = np.flatnonzero(np.cross(sides[:, 0], sides[:, 1]).any(1))
    if len(seen) >= 1 << COUNT_SHIFT:
        raise ValueError(f"{len(seen)} triangles, and only {(1 << COUNT_SHIFT) - 1} have a number")
    builder = Builder(whole)
    builder.build(seen)
    order = np.concatenate(builder.leaves)
    return Tree(np.array(builder.nodes), whole[order].astype(np.uint16), order, low, step)
