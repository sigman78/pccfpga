"""The search of `bfs`, whose kernels launch the next level themselves (ISS-073).

It is written in the kernel language only, in search.pcc. The graph and the right levels are those
of bfs.py.

Looks at: `launch`, with a grid that a kernel computes. The host starts the first level and `step`,
and hears nothing until the whole search is done.
"""

from pathlib import Path

import numpy as np

from host.launch import Arrays, Host, TableKernel
from lang.kernel import CompiledKernel
from programs.kernels import bfs
from sim.core import LaunchEntry

ABOUT = (
    "Finds how many steps each of 128 graph nodes is away from a start node. The kernels launch "
    "each other, without the host."
)


def table() -> list[TableKernel]:
    kernels = CompiledKernel.load_all(Path(__file__).with_suffix(".pcc"))
    return [TableKernel(k, k.size, len(k.arguments), k.lds_bytes) for k in kernels]


def prepare(host: Host) -> tuple[list[LaunchEntry], int, int]:
    """The two launches of the host, and where the levels and the visits are."""
    rows, targets = (host.upload(array) for array in bfs.graph())
    first = np.zeros(bfs.NODES, np.uint32)
    first[bfs.SOURCE] = 1
    visits = host.upload(first)
    levels = host.upload(np.where(first, 0, bfs.UNREACHED).astype(np.uint32))
    lists = [host.alloc(bfs.NODES), host.alloc(bfs.NODES)]
    host.write(lists[0], np.array([bfs.SOURCE], np.uint32))
    tail = host.upload([0])
    shared = [rows, targets, visits, levels]
    passes = [host.upload([*shared, *lists, tail, 1, 1])]
    passes.append(host.upload([*shared, *lists[::-1], tail, 0, 0]))
    steps = [host.alloc(4), host.alloc(4)]
    for n in (0, 1):
        words = [tail, passes[n], passes[1 - n], steps[1 - n]]
        host.write(steps[n], np.array(words, np.uint32))
    return [LaunchEntry(0, (1, 1), passes[0]), LaunchEntry(1, (1, 1), steps[0])], levels, visits


def run(host: Host) -> Arrays:
    entries, levels, visits = prepare(host)
    host.work(table(), entries)
    return {
        "levels": host.download(levels, bfs.NODES),
        "visits": host.download(visits, bfs.NODES),
    }


def reference() -> Arrays:
    found = bfs.reference()
    return {"levels": found["levels"], "visits": found["visits"]}
