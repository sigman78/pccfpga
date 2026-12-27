"""Instruction groups, loops and branch arrows for the program listing of the report.

All numbers count instructions of warps, never cycles (SIM-009).
"""

from tools.trace.profile import Profile
from tools.trace.reader import Program

# Name, description and opcodes. Every opcode of spec/isa.yaml belongs to one group. The control
# instructions of ISA-043 are split between `lanes` and `flow`.
GROUPS = [
    ("load", "memory loads", "LD"),
    (
        "math",
        "arithmetic, bits and conversions",
        "ADD SUB MUL MIN MAX FMA ITOF FTOI AND OR XOR SHL SHR PACK UNPACK SFU",
    ),
    ("store", "memory stores and atomics", "ST ATOM_ADD"),
    ("lanes", "compares, predicates and EXEC", "CMP PLOG VOTE SAVEXEC SETEXEC"),
    ("flow", "branches, calls, barriers, launches and exit", "BRA CALL RET BAR LAUNCH EXIT NOP"),
    ("move", "moves, selects and constants", "MOVI SEL SHFL"),
]
GROUP_OF = {opcode: name for name, _, opcodes in GROUPS for opcode in opcodes.split()}


def branches_to(program: Program) -> dict[int, list[int]]:
    """The branches and calls that lead to each branch target inside the program."""
    found: dict[int, list[int]] = {}
    for pc in range(len(program.words)):
        to = program.branch_target(pc)
        if to is not None and 0 <= to < len(program.words):
            found.setdefault(to, []).append(pc)
    return dict(sorted(found.items()))


def arrows(program: Program) -> list[dict]:
    """One arrow per branch target, joined from all branches and calls to it.

    `column` is its place in the margin, 0 being next to the text. Arrows that share a row have
    different columns.
    """
    spans = [
        (min(to, *sources), max(to, *sources), to, sources)
        for to, sources in branches_to(program).items()
    ]
    columns: list[list[tuple[int, int]]] = []
    result = []
    for low, high, to, sources in sorted(spans, key=lambda s: (s[1] - s[0], s[0])):
        free = (n for n, used in enumerate(columns) if all(high < a or b < low for a, b in used))
        column = next(free, len(columns))
        if column == len(columns):
            columns.append([])
        columns[column].append((low, high))
        result.append({"to": to, "from": sources, "column": column})
    return result


def loops(profile: Profile) -> list[dict]:
    """The loops of the program in the order of their heads.

    A loop is a branch to itself or backward. It covers every pc from the branch target, its head,
    to the branch. Branches back to the same head form one loop, which ends at the last of them.

    instructions, share   executed at these pcs, with inner loops but without called functions
    entries               times a warp came from outside. A RET to a CALL in the loop is none.
    iterations            entries plus branches back to the head. The last one may be partial,
                          because a warp may leave before the end.
    depth                 column of its bar. Overlapping loops have different ones
    """
    program = profile.program
    total = profile.total.instructions or 1
    result: list[dict] = []
    for head, sources in branches_to(program).items():
        back = [pc for pc in sources if pc >= head and program.instr(pc).name != "CALL"]
        if not back:
            continue
        end = max(back)
        body = range(head, end + 1)
        entries = repeats = 0
        for (last, pc), times in profile.pairs.items():
            if last in back and pc == head:
                repeats += times
            elif pc in body and last not in body:
                returned = last >= 0 and program.instr(last).name == "RET" and pc - 1 in body
                entries += 0 if returned else times
        count = sum(profile.at[pc].instructions for pc in body if pc in profile.at)
        around = [loop for loop in result if loop["end"] >= head]
        result.append(
            {
                "head": head,
                "end": end,
                "back": back,
                "depth": 1 + max((loop["depth"] for loop in around), default=-1),
                "instructions": count,
                "share": count / total,
                "entries": entries,
                "iterations": entries + repeats,
            }
        )
    return result
