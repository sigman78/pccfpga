"""Breadth-first search over a graph in CSR form, after Parboil and Rodinia BFS.

One launch per level. Each thread takes a node from the frontier and walks its edges. Several
threads may find the same node at once. The usual solution lets them all store the same level, which
is a race here (SIM-005), so ATOM_ADD on a visit counter decides who claims the node.

Looks at: loads through a loaded index, scattered GLOB accesses, loops of very different length in
one warp, and ATOM_ADD as the only way to claim something.
"""

import numpy as np

from sim.asm import C, Kernel
from stress.host import Arrays, Host, arguments

ABOUT = (
    "Finds how many steps each of 128 graph nodes is away from a start node. Each launch goes "
    "one step further."
)
STAGE = 1
NODES, SOURCE, UNREACHED = 128, 0, 0xFFFFFFFF
THREADS = 32


def graph() -> tuple[np.ndarray, np.ndarray]:
    """Row offsets and targets. A few hubs have many edges, and the last 6 nodes have no way in."""
    rng = np.random.default_rng(3)
    degrees = np.minimum(rng.zipf(1.7, NODES), 20)
    degrees[SOURCE] = 5
    degrees[rng.integers(1, NODES, 3)] = 48
    rows = np.concatenate([[0], np.cumsum(degrees)])
    return rows.astype(np.uint32), rng.integers(0, NODES - 6, rows[-1], np.uint32)


def expand_kernel() -> Kernel:
    k = Kernel()
    s_rows, s_targets, s_visits, s_levels, s_now, s_next, s_tail, s_count, s_level = arguments(k, 9)
    index, at = k.vreg("u32"), k.vreg("u32")
    edge, end = k.vreg("u32"), k.vreg("u32")
    node, seen, slot = k.vreg("u32"), k.vreg("u32"), k.vreg("u32")
    valid, more, new = k.preg(), k.preg(), k.preg()
    all_lanes, scratch = k.sreg("u32"), k.sreg("u32")
    k.MUL.u32(index, C.sr_bid_x, C.sr_bdim_x)
    k.ADD.u32(index, index, C.sr_tid_x)
    k.CMP.u32.lt(valid, index, s_count)
    k.SAVEXEC(all_lanes, valid, "done")
    k.SHL.u32(at, index, C.c_two)
    k.LD.b32.glob(node, s_now, at, 0)
    k.SHL.u32(at, node, C.c_two)
    k.LD.b32.glob(edge, s_rows, at, 0)
    k.LD.b32.glob(end, s_rows, at, 4)
    k.SHL.u32(edge, edge, C.c_two)
    k.SHL.u32(end, end, C.c_two)

    k.label("next_edge")
    k.CMP.u32.lt(more, edge, end)
    k.SAVEXEC(scratch, more, "done")
    k.LD.b32.glob(node, s_targets, edge, 0)
    k.SHL.u32(at, node, C.c_two)
    k.ATOM_ADD.u32.glob(seen, s_visits, at, 0, C.c_one)
    k.CMP.u32.eq(new, seen, C.sr_zero)
    with k.warp_if(new):
        k.ST.b32.glob(s_levels, at, 0, s_level)
        k.ATOM_ADD.u32.glob(slot, s_tail, C.sr_zero, 0, C.c_one)
        k.SHL.u32(slot, slot, C.c_two)
        k.ST.b32.glob(s_next, slot, 0, node)
    k.ADD.u32(edge, edge, C.c_four)
    k.BRA("next_edge")
    k.label("done")
    k.SETEXEC(all_lanes)
    k.EXIT()
    return k


def run(host: Host) -> Arrays:
    rows, targets = (host.upload(array) for array in graph())
    first = np.zeros(NODES, np.uint32)
    first[SOURCE] = 1
    visits = host.upload(first)
    levels = host.upload(np.where(first, 0, UNREACHED).astype(np.uint32))
    now, tail = host.upload(np.array([SOURCE], np.uint32)), host.alloc(1)
    kernel, count, sizes = expand_kernel(), 1, []
    while count:
        sizes.append(count)
        host.write(tail, np.zeros(1, np.uint32))
        upcoming = host.alloc(NODES)
        args = [rows, targets, visits, levels, now, upcoming, tail, count, len(sizes)]
        host.launch(kernel, args, (THREADS, 1), (-(-count // THREADS), 1))
        now, count = upcoming, int(host.download(tail, 1)[0])
    return {
        "levels": host.download(levels, NODES),
        "visits": host.download(visits, NODES),
        "sizes": np.array(sizes),
    }


def reference() -> Arrays:
    rows, targets = graph()
    levels, visits = np.full(NODES, UNREACHED, np.uint32), np.zeros(NODES, int)
    levels[SOURCE], visits[SOURCE] = 0, 1
    frontier, sizes = [SOURCE], []
    while frontier:
        sizes.append(len(frontier))
        found = np.concatenate([targets[rows[n] : rows[n + 1]] for n in frontier])
        np.add.at(visits, found, 1)
        frontier = [n for n in np.unique(found) if levels[n] == UNREACHED]
        levels[frontier] = len(sizes)
    return {"levels": levels, "visits": visits, "sizes": np.array(sizes)}
