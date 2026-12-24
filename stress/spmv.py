"""A sparse matrix times a vector, twice, as in a solver. Most rows are short, and a few are long.

It is written in the kernel language only, in spmv.pcc.

Looks at: loads whose address was loaded just before, a loop that each lane leaves at another time,
and loads of u16.
"""

from functools import cache
from pathlib import Path

import numpy as np

from lang.kernel import CompiledKernel
from stress.host import Arrays, Host

ABOUT = "Multiplies a sparse 512 x 512 matrix with a vector, and then with the result."
ROWS = 512


@cache
def kernel() -> CompiledKernel:
    return CompiledKernel.load(Path(__file__).with_suffix(".pcc"), "spmv")


@cache
def matrix() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Where each row starts, the columns and the numbers of its elements, and the vector."""
    rng = np.random.default_rng(3)
    lengths = np.minimum(rng.geometric(0.2, ROWS) - 1, 40)
    first = np.concatenate([[0], np.cumsum(lengths)]).astype(np.uint32)
    places = [np.sort(rng.choice(ROWS, n, replace=False)) for n in lengths]
    value = rng.integers(-(1 << 15), 1 << 15, first[-1])  # below 0.5
    x = rng.integers(-(4 << 16), 4 << 16, ROWS)
    return first, np.concatenate(places).astype(np.uint16), value.astype("<i4"), x.astype("<i4")


def run(host: Host) -> Arrays:
    first, place, value, x = (host.upload(a) for a in matrix())
    y, z = host.alloc(ROWS), host.alloc(ROWS)
    for before, after in ((x, y), (y, z)):
        host.launch(kernel(), [first, place, value, before, after], (64, 1), (ROWS // 64, 1))
    return {name: host.download(a, ROWS, np.int32) for name, a in (("y", y), ("z", z))}


def reference() -> Arrays:
    first, place, value, x = matrix()
    row = np.repeat(np.arange(ROWS), np.diff(first.astype(int)))
    found = []
    for _ in range(2):
        sums = np.zeros(ROWS, np.int64)
        np.add.at(sums, row, value.astype(np.int64) * x[place] >> 16)
        x = sums.astype(np.int32)
        found.append(x)
    return {"y": found[0], "z": found[1]}
