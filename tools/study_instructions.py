"""Measure every instruction on the RTL (DEC-085), and write docs/targets/ecp5/instructions.md.

Usage: python -m tools.study_instructions

The cases come from spec/isa.yaml: each instruction with each type and sub-op, scalar and vector.
Each one runs alone in one warp, before an instruction that reads its result and before a copy of
itself, and then many times in 8 warps. The times are those of tb/core_probe.sv. Accesses find
their line in the cache. The command fails if the cost model has other numbers.
"""

import json
import struct
import sys
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import batched
from pathlib import Path

from sim.asm import parse
from sim.core import KernelDescriptor
from sim.isa import Instr, load
from sim.memory import Memory
from tb import cosim
from tools.trace.cost import CostModel, load_costs
from tools.trace.reader import Program

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "targets" / "ecp5" / "instructions.md"
TARGET = "ecp5_85f"
# Physical lanes: the parameters of the core, and the cost profile
CORES: dict[int, tuple[cosim.Parameters, str]] = {
    2: ((), "ecp5_85f"),
    4: ((("PHYS_LANES", 4),), "four_lanes"),
}
COPIES = 8  # of an instruction, in each of 8 warps
PER_PROGRAM = 60  # cases
ISA = load()
REG = {r.name: r.id for r in ISA.named}
V, S = ISA.vgpr.start, ISA.sgpr.start

# Memory: 256 bytes that vectors load and store, 256 for scalar loads, 256 for atomic additions, and
# CONST. LDS has the first three, too. v3 is a different offset in every thread.
BASE, SCALAR, ATOMIC, CONST = 0x1000, 256, 512, 768
SETUP = f"""
MOVI s0, {BASE}
MOVI s1, 0
MOVI s2, 255
MOVI s3, 3
MOVI v0, 0x3C00
MOVI v1, 0x4000
MOVI v2, 5
SHL.u32 v3, sr_warp_id, c_three
ADD.u32 v3, v3, sr_lane_id
SHL.u32 v3, v3, c_two
MOVI v4, {BASE}
MOVI v5, 0
"""
for _offset in (0, SCALAR, ATOMIC):
    SETUP += f"ST.b32.lds [s1 + v3 + {_offset}], v2\nLD.b32.glob v6, [s0 + v3 + {_offset}]\n"
SETUP += "LD.b32.const v6, [s1 + v3 + 0]\n"
# An f16 result fills only half of its register, and the reader needs both.
SETUP += "".join(f"MOVI v{8 + n}, 0\nMOVI s{16 + n}, 0\n" for n in range(COPIES))
SETUP_WORDS = parse(SETUP).words()


@dataclass(frozen=True)
class Case:
    name: str  # the instruction
    detail: str  # type, sub-op and what else is special
    scalar: bool
    instr: Instr
    three: bool = False  # it reads three different vGPRs

    @property
    def is_memory(self) -> bool:
        return self.name in ("LD", "ST", "ATOM_ADD")


@dataclass(frozen=True)
class Result:
    occupancy: int  # beats
    latency: int | None  # cycles after the last beat until its result can be used
    next: int  # cycles from its first beat to that of the next instruction of the warp
    each: float  # cycles for each one, if 8 warps have nothing else to do


def cases() -> list[Case]:
    found = []
    for op in ISA.ops:
        if op.name == "EXIT":
            continue
        for type_ in op.types or [None]:
            for space in op.spaces or [None]:
                if space and op.spaces[space].types and type_ not in op.spaces[space].types:
                    continue
                kinds = (False, True) if op.exec == "by_rd" else (op.exec == "control",)
                for scalar in kinds:
                    found += variants(op, type_, space, scalar)
    return found


def variants(op, type_: str | None, space: str | None, scalar: bool) -> Iterator[Case]:
    used = op.used_operands(space, type_)
    sources = [name for name, kind in used.items() if kind == "src"]
    values: dict[str, int] = {}
    for n, name in enumerate(sources):
        values[name] = S + 3 if scalar else V + n % 2
    imm = 0
    if op.name in ("LD", "ST", "ATOM_ADD"):
        assert space
        values["rs1"] = S if space == "glob" else S + 1
        values["rs2"] = REG["sr_zero"] if scalar else V + 3
        imm = ATOMIC if op.name == "ATOM_ADD" else SCALAR if scalar and space != "const" else 0
    if op.name == "SETEXEC":
        values["rs1"] = REG["sr_zero"] if space == "xor" else S + 2
    values |= {name: 1 for name, kind in used.items() if kind == "psrc" and op.name == "PLOG"}
    detail = " ".join(part for part in (type_, space if space != "plain" else None) if part)
    instr = Instr(op.name, type_, space, **values, imm=imm)
    formats = [t for t in op.types.values() if t.name != type_] if "format" in used.values() else []
    for source in formats:
        yield Case(op.name, f"{detail} from {source.name}", scalar, replace(instr, imm=source.code))
    if not formats:
        yield Case(op.name, detail, scalar, instr)
    if "opt_rel16" in used.values():
        text = f"{detail} with a target".strip()
        yield Case(op.name, text, scalar, replace(instr, imm=1))
    if len(sources) == 3 and not scalar:
        other = {name: V + n for n, name in enumerate(sources)}
        if op.name in ("ST", "ATOM_ADD"):
            other = {"rs1": V + 4 if space == "glob" else V + 5, "rs3": V}
        yield Case(op.name, detail, scalar, replace(instr, **other), three=True)


def copy_of(case: Case, n: int) -> Instr:
    """The same instruction with one of 8 destinations."""
    for name, kind in ISA.by_name[case.name].operands.items():
        if kind == "pdst":
            return replace(case.instr, **{name: 2 + n % 6})
        if kind in ("dst", "vdst", "sdst"):
            return replace(case.instr, **{name: (S + 16 if case.scalar else V + 8) + n % 8})
    return case.instr


def reader_of(instr: Instr) -> Instr | None:
    """An instruction that uses the result."""
    for name, kind in ISA.by_name[instr.name].operands.items():
        value = getattr(instr, name, 0)
        if kind == "pdst":
            return Instr("SEL", "u32", None, rd=V + 7, rs1=V, rs2=V + 1, rs3=value)
        if kind in ("dst", "vdst", "sdst"):
            rd = S + 15 if value in ISA.sgpr else V + 7
            return Instr("OR", "u32", None, rd=rd, rs1=value, rs2=value)
    return None


def program(chosen: Iterable[Case], warps: int) -> tuple[list[int], list[dict[str, list[int]]]]:
    """The words, and for each case the pcs of its instructions by their purpose."""
    words, places = list(SETUP_WORDS), []
    words.append(ISA.encode(Instr("PLOG", None, "and", rd=1)))

    def put(instr: Instr) -> int:
        words.append(ISA.encode(instr))
        return len(words) - 1

    def put_all(case: Case, copies: int) -> list[int]:
        if case.name == "RET":  # each needs its own address
            start = len(words) + copies + 1
            for n in range(copies):
                put(Instr("MOVI", rd=S + 16 + n, imm=start + n + 1))
        put(Instr("BAR"))
        pcs = []
        for n in range(copies):
            instr = copy_of(case, n)
            pcs.append(put(replace(instr, rs1=S + 16 + n) if case.name == "RET" else instr))
        return pcs

    for case in chosen:
        if warps > 1:
            places.append({"copies": put_all(case, COPIES)})
            continue
        place = {"copies": put_all(case, 2)}
        if reader := reader_of(copy_of(case, 0)):
            put(Instr("BAR"))
            place["pair"] = [put(copy_of(case, 0)), put(reader)]
        places.append(place)
    put(Instr("BAR"))
    put(Instr("EXIT"))
    return words, places


def run(chosen: list[Case], lanes: int, warps: int) -> list[dict[str, list[dict[str, int]]]]:
    """For each case, the times of its instructions by their purpose, over all warps."""
    words, places = program(chosen, warps)
    kernel = KernelDescriptor(
        (8, warps), 16, (1, 1), lds_bytes=CONST, const_base=BASE + CONST, const_size=256
    )
    memory = Memory(size=4 * BASE)
    memory.write(memory.alloc(1024), struct.pack("<256I", *range(256)))
    times = defaultdict(list)
    with tempfile.TemporaryDirectory() as folder:
        text = "".join(f"{word:016x}\n" for word in words)
        parameters = CORES[lanes][0]
        cosim.cosim(text, kernel, memory, Path(folder), parameters=parameters, times=True)
        for line in (Path(folder) / "rtl.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if "cycles" in record:
                times[record["pc"]].append(record["cycles"])
    return [
        {name: [t for pc in pcs for t in times[pc]] for name, pcs in place.items()}
        for place in places
    ]


def measure(chosen: list[Case], lanes: int) -> list[Result]:
    results = []
    for alone, many in zip(run(chosen, lanes, 1), run(chosen, lanes, 8), strict=True):
        first, second = alone["copies"]
        latency = None
        if "pair" in alone:
            writer, reader = alone["pair"]
            latency = reader["first"] - writer["last"] - 1
        finished = sorted(t["done"] for t in many["copies"])[COPIES:]  # without the start
        each = (finished[-1] - finished[0]) / (len(finished) - 1)
        beats = first["last"] - first["first"] + 1
        results.append(Result(beats, latency, second["first"] - first["first"], round(each, 1)))
    return results


def expected(case: Case, lanes: int) -> tuple[int, int, str]:
    """Occupancy and latency in the cost model, and the name of the latency."""
    costs = load_costs()[CORES[lanes][1]]
    use = CostModel(Program([ISA.encode(copy_of(case, 0))], costs.target), costs).use(0)
    unit = "l1_hit" if use.unit == "memory" else use.unit
    return use.beats, costs.latency[unit], unit


def differences(case: Case, lanes: int, result: Result) -> list[str]:
    """What the cost model gets wrong."""
    beats, latency, unit = expected(case, lanes)
    found = []
    if beats != result.occupancy:
        found.append(f"occupancy {result.occupancy}, model {beats}")
    if unit in ("branch", "exec", "barrier"):
        measured = result.next - result.occupancy
    else:
        measured = result.latency
    if measured is not None and measured != latency:
        found.append(f"{unit} {measured}, model {latency}")
    return found


def is_known(case: Case) -> bool:
    """Whether the cost model is still too simple for this one (step 6 of ISS-046)."""
    never_waits = case.name == "CALL" or (case.name == "BRA" and case.detail == "always")
    return never_waits or (case.is_memory and not case.scalar and case.name != "ST")


def study() -> tuple[list[Case], dict[int, list[Result]]]:
    """Every case, and its results for each number of physical lanes."""
    with ProcessPoolExecutor(2) as pool:
        for build in [pool.submit(cosim.build, "gpu_core", TARGET, p) for p, _ in CORES.values()]:
            build.result()
    chosen = cases()
    groups = [list(group) for group in batched(chosen, PER_PROGRAM, strict=False)]
    with ProcessPoolExecutor(12) as pool:
        tasks = {n: [pool.submit(measure, group, n) for group in groups] for n in CORES}
        return chosen, {n: [r for task in t for r in task.result()] for n, t in tasks.items()}


def problems(chosen: list[Case], results: dict[int, list[Result]]) -> list[str]:
    """Where the cost model is wrong, or right where it is said to be too simple."""
    found = []
    for lanes, measured in results.items():
        for case, result in zip(chosen, measured, strict=True):
            wrong = differences(case, lanes, result)
            if bool(wrong) != is_known(case):
                kind = "scalar" if case.scalar else "vector"
                text = "; ".join(wrong) or "the model is right now, so `is_known` must change"
                found.append(f"{case.name} {case.detail} ({kind}, {lanes} lanes): {text}")
    return found


INTRO = """# Cycles of every instruction

Generated by `uv run python -m tools.study_instructions` from the RTL. Do not edit.

Each row holds for every type and sub-op of its instructions, unless it names some. The two numbers
in a cell are for 2 physical lanes (`ecp5_85f`) and 4 (the shader unit). One number holds for both.

- **Occupancy:** beats in which no other instruction can start.
- **Latency:** cycles after the last beat until another instruction can use the result.
- **Fetch interval:** cycles from the first beat to that of the next instruction of the same
  warp, if that needs no result.
- **Each, 8 warps:** cycles for one instruction, if all 8 warps have nothing else to do.

Accesses to `GLOB` and `CONST` find their line in the cache, and all 8 lanes are active. A load that
misses is not here yet: it depends on the memory behind the core (step 3 of ISS-046). `EXIT` is
missing, because nothing follows it.

"""


def page(chosen: list[Case], results: dict[int, list[Result]]) -> str:
    """The table, with one row for all cases that behave alike."""
    groups: dict[tuple, dict[str, list[Case]]] = defaultdict(lambda: defaultdict(list))
    everything: dict[tuple, int] = defaultdict(int)
    for case, *measured in zip(chosen, *results.values(), strict=True):
        kind = "control" if ISA.by_name[case.name].exec == "control" else "vector"
        if case.scalar and kind != "control":
            kind = "scalar"
        kind += ", 3 vGPRs" if case.three else ""
        known = is_known(case)
        groups[kind, case.is_memory, *measured, known][case.name].append(case)
        everything[kind, case.name] += 1

    def cell(values: list[float | None]) -> str:
        text = ["-" if value is None else f"{value:g}" for value in values]
        return text[0] if len(set(text)) == 1 else " / ".join(text)

    lines = ["| Instructions | Kind | Occupancy | Latency | Fetch interval | Each, 8 warps |"]
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
    order = ["scalar", "vector", "vector, 3 vGPRs", "control"]
    for key in sorted(groups, key=lambda k: (k[1], order.index(k[0]), k[2].next, k[2].occupancy)):
        kind, _, *measured, known = key
        names = []
        for name, members in groups[key].items():
            details = (
                ""
                if len(members) == everything[kind, name]
                else ", ".join(
                    f"`{case.detail}`" if case.detail else "no target" for case in members
                )
            )
            names.append(f"`{name}`" + (f" ({details})" if details else ""))
        cells = [
            cell([getattr(r, name) for r in measured])
            for name in ("occupancy", "latency", "next", "each")
        ]
        star = " \\*" if known else ""
        lines.append(f"| {', '.join(names)}{star} | {kind} | {' | '.join(cells)} |")
    lines.append("")
    lines.append(
        "\\* The cost model of `just trace cost` has other numbers here: it lets a warp wait at\n"
        "every branch, and gives a vector access the latency of a scalar one. Step 6 of ISS-046\n"
        "changes that."
    )
    return INTRO + "\n".join(lines) + "\n"


def main() -> int:
    chosen, results = study()
    PAGE.write_text(page(chosen, results), encoding="utf-8", newline="\n")
    wrong = problems(chosen, results)
    print("\n".join(wrong) or "spec/costs.yaml agrees with the RTL, except where the page has a *")
    print(f"{len(chosen)} cases, saved as {PAGE.relative_to(ROOT)}")
    return int(bool(wrong))


if __name__ == "__main__":
    sys.exit(main())
