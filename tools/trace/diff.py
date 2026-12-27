"""Compare two traces warp by warp.

Only the order of instructions within a warp matters. How warps interleave does not, so traces from
different seeds, targets or implementations can be compared.
"""

from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import zip_longest

from tools.trace.reader import WarpKey, warp_key

FIELDS = ("issue_seq_id", "pc", "exec_mask", "rd_writes", "mem_ops", "launch")
CONTEXT = 4


@dataclass
class Difference:
    """The first difference of one warp. A missing record is None."""

    key: WarpKey
    position: int  # records of this warp that agree
    fields: list[str]
    a: dict | None
    b: dict | None
    before: list[dict]  # the last records that agree


def differing_fields(a: dict, b: dict) -> list[str]:
    """Names of the fields that differ. Lanes may list their memory accesses in any order."""

    def value(record: dict, name: str):
        if name != "mem_ops":
            return record.get(name)  # only a LAUNCH has `launch`
        return sorted(record[name], key=lambda op: -1 if op["lane"] is None else op["lane"])

    return [name for name in FIELDS if value(a, name) != value(b, name)]


def compare(a: Iterable[dict], b: Iterable[dict]) -> tuple[list[Difference], int]:
    """Return the first difference of each warp that has one, and the number of warps.

    Differences come in the order in which they were found.
    """
    waiting: tuple[dict, dict] = (defaultdict(deque), defaultdict(deque))
    before: dict[WarpKey, deque] = defaultdict(lambda: deque(maxlen=CONTEXT))
    agreed: dict[WarpKey, int] = defaultdict(int)
    found: dict[WarpKey, Difference] = {}

    def differ(key: WarpKey, names: list[str], one: dict | None, other: dict | None) -> None:
        found[key] = Difference(key, agreed[key], names, one, other, list(before[key]))

    for pair in zip_longest(a, b):
        for side, record in enumerate(pair):
            if record is None:
                continue
            key = warp_key(record)
            agreed[key] += 0  # note that the warp exists
            if key in found:
                continue
            waiting[side][key].append(record)
            if not waiting[1 - side][key]:
                continue
            one, other = waiting[0][key].popleft(), waiting[1][key].popleft()
            if names := differing_fields(one, other):
                differ(key, names, one, other)
            else:
                agreed[key] += 1
                before[key].append(one)

    for key in agreed:
        if key not in found and (waiting[0][key] or waiting[1][key]):
            one, other = (side[key][0] if side[key] else None for side in waiting)
            differ(key, ["missing"], one, other)
    return list(found.values()), len(agreed)
