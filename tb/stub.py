"""Turns a recorded run of the simulator into the commits that tb/stub_core.sv replays.

This is `to_record` of tb/lockstep.py backwards. It exists to test the test bench without a core.
"""

import random
from collections.abc import Iterable
from dataclasses import astuple, dataclass, replace

from sim.core import Core, KernelDescriptor
from sim.isa import Instr, Isa
from sim.memory import Memory
from tb.lockstep import Commit


@dataclass
class Recording:
    records: list[dict]
    commits: list[Commit]


def record(words: list[int], kernel: KernelDescriptor, memory: Memory, **options) -> Recording:
    """Run a launch in the simulator, which changes `memory`, and keep its trace as commits.

    `sr_clock` counts up by 3 per instruction from 1000, unlike anything the simulator would do.
    """
    result = Recording([], [])

    def clock() -> int:
        return 1000 + 3 * len(result.records)

    core = Core(words, kernel, memory, clock=clock, **options)

    def keep(entry: dict) -> None:
        word = words[entry["pc"]]
        commit = to_commit(entry, core.isa.decode(word), core.isa)
        result.commits.append(replace(commit, instr=word, clock=clock()))
        result.records.append(entry)

    core.trace = keep
    core.run()
    return result


def pack(values: Iterable[int | None], bits: int) -> int:
    return sum((v or 0) << bits * n for n, v in enumerate(values))


def mask(values: Iterable) -> int:
    return pack((v is not None for v in values), 1)


def to_commit(record: dict, instr: Instr, isa: Isa) -> Commit:
    c = Commit(*record["workgroup"], record["warp_id"], record["issue_seq_id"], record["pc"])
    c.exec_mask = record["exec_mask"]
    for name, value in record["rd_writes"].items():
        values = value if isinstance(value, list) else [value]
        if name == "exec":
            c.exec_en, c.exec_data = 1, value
        elif name.startswith("p"):
            c.pd_en, c.pd_id = 1, int(name[1:])
            c.pd_lanes, c.pd_data = mask(values), pack(values, 1)
        else:  # a copy of a half-written register names the same register twice
            half = {"l": 1, "h": 2}.get(name.partition(".")[2], 3)
            c.rd_en, c.rd_id = 1, instr.rd
            c.rd_lanes |= mask(values)
            c.rd_halves |= half
            c.rd_data |= pack(values, 32) << (16 if half == 2 else 0)
    if ops := {op["lane"] or 0: op for op in record["mem_ops"]}:
        lanes = range(max(ops) + 1)
        c.mem_lanes = mask(ops.get(n) for n in lanes)
        c.mem_addr = pack((ops[n]["addr"] if n in ops else 0 for n in lanes), 32)
        c.mem_data = pack((ops[n]["data"] if n in ops else 0 for n in lanes), 32)
    return c


def replay_file(commits: Iterable[Commit], max_gap: int = 3, seed: int = 0) -> str:
    """One line per commit: idle cycles before it, then the fields except the instruction word.

    The stub reads that word from its own instruction memory.
    """
    rng, position = random.Random(seed), list(Commit.__dataclass_fields__).index("instr")
    lines = []
    for c in commits:
        fields = list(astuple(c))
        del fields[position]
        lines.append(" ".join(f"{int(v):x}" for v in [rng.randint(0, max_gap), *fields]))
    return "\n".join(lines) + "\n"
