"""Looks up 1024 keys in a hash table that is 3/4 full, as a database does to join two tables.

It is written in the kernel language only, in join.pcc.

Looks at: integer arithmetic of a hash function, loops that end after 1 to dozens of random loads,
and an `if` with two sides.
"""

from functools import cache
from pathlib import Path

import numpy as np

from host.launch import Arrays, Host
from lang.kernel import CompiledKernel

ABOUT = "Looks up 1024 keys in a hash table. A quarter of them is not there."
KEYS, PLACES, FILLED = 1024, 1024, 768
MISSING = 0xFFFFFFFF


@cache
def kernel() -> CompiledKernel:
    return CompiledKernel.load(Path(__file__).with_suffix(".pcc"), "join")


def mixed(h: int) -> int:
    h ^= h >> 16
    h = h * 0x85EBCA6B & 0xFFFFFFFF
    h ^= h >> 13
    h = h * 0xC2B2AE35 & 0xFFFFFFFF
    return h ^ h >> 16


@cache
def tables() -> tuple[np.ndarray, np.ndarray]:
    """The keys to look up, and the hash table."""
    rng = np.random.default_rng(9)
    known = rng.choice(np.arange(1, 1 << 20), FILLED + KEYS // 4, replace=False)
    table = np.zeros((PLACES, 2), np.uint32)
    for number, key in enumerate(known[:FILLED].tolist()):
        at = mixed(key) % PLACES
        while table[at, 0]:
            at = (at + 1) % PLACES
        table[at] = key, number
    there = rng.choice(known[:FILLED], KEYS - KEYS // 4)
    return rng.permutation(np.concatenate([there, known[FILLED:]])).astype(np.uint32), table


def run(host: Host) -> Arrays:
    keys, table = (host.upload(a) for a in tables())
    found, totals = host.alloc(KEYS), host.upload(np.zeros(3, np.uint32))
    host.launch(kernel(), [keys, table, PLACES - 1, found, totals], (64, 1), (KEYS // 64, 1))
    return {"found": host.download(found, KEYS), "totals": host.download(totals, 3)}


def reference() -> Arrays:
    keys, table = tables()
    found, steps = [], 0
    for key in keys.tolist():
        at = mixed(key) % PLACES
        steps += 1
        while table[at, 0] not in (0, key):
            at = (at + 1) % PLACES
            steps += 1
        found.append(int(table[at, 1]) if table[at, 0] else MISSING)
    hits = [n for n in found if n != MISSING]
    totals = [len(found) - len(hits), sum(hits), steps]
    return {"found": np.array(found, np.uint32), "totals": np.array(totals, np.uint32)}
