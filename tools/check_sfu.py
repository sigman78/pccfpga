"""Read the SFU tables of a unit on the board, and compare them with the simulator (ISS-055).

Usage: just check-sfu PORT [--rounds N]

Some loads of a bitstream seem to damage a word of a table. A few programs are then wrong until the
next load, and all others are right. Nothing runs this check by itself. Take the board for yourself
first, and stop a shader that runs.

A kernel cannot ask for the number of its core. So each workgroup reads every word of all tables of
its core, and fills all of its warps. Workgroups that run at the same time are then on different
cores, and GROUPS of them reach every core.
"""

import argparse
import sys
from collections import defaultdict
from functools import cache

import numpy as np

from lang.kernel import CompiledKernel
from lang.source import Source
from shader.board import Board
from sim import f16
from sim.core import KernelDescriptor

SOURCE = """kernel void tables(global u32 *out) {
    i32 first = (thread >> 3) * 128;
    for (i32 n = first; n < first + 128; n++) {
        i32 at = 2 * (8 * (1024 * workgroup_x + n) + (thread & 7));
        f16 one = f16.bits(0x3C00 + n);
        f16 two = f16.bits(0x4000 + n);
        f16 angle = f16(n) * 0.000244140625;
        out[at] = u32.bits(rcp(one)) | u32.bits(rsq(one)) << 16;
        out[at + 1] = u32.bits(rsq(two)) | u32.bits(sin(angle)) << 16;
    }
}
"""
# In the order of the results, which is also that in the block RAM (rtl/sfu.sv). The bit for the
# sign of an entry is not checked, because the SFU does not use it.
PARTS = ("rcp", "rsq, even exponent", "rsq, odd exponent", "sin and cos")
WORDS = 1024  # of each part
GROUPS = 4  # at least as many as the unit has cores
THREADS, LANES = 64, 8  # of a workgroup and of a warp
PHYS_LANES = 4  # each has a table, for the lanes n and n + 4 of a warp
CONST, OUT = 0x1000, 0x2000


@cache
def tables() -> np.ndarray:
    """The right results, by word and part."""
    rows = [
        (
            f16.SFU["rcp"](0x3C00 + n),
            f16.SFU["rsq"](0x3C00 + n),
            f16.SFU["rsq"](0x4000 + n),
            f16.sin_table()[n],
        )
        for n in range(WORDS)
    ]
    return np.array(rows, "<u2")


def read_tables(board: Board) -> np.ndarray:
    """What the unit finds, by workgroup, word, lane and part."""
    compiled = CompiledKernel(Source("tables.pcc", SOURCE), "tables")
    program = compiled.program()
    kernel = KernelDescriptor(
        (THREADS, 1), program.vgpr_count, (GROUPS, 1), const_base=CONST, const_size=4
    )
    count = 2 * GROUPS * WORDS * LANES
    board.write(CONST, [OUT])
    board.write(OUT, [0] * count)  # or a launch that does nothing would leave the last results
    board.compute(program.words(), kernel)
    found = np.array(board.read(OUT, count), "<u4").view("<u2")
    return found.reshape(GROUPS, WORDS, LANES, len(PARTS))


def check(board: Board, rounds: int) -> list[str]:
    """A line for each word that was wrong in at least one round."""
    wrong: dict[tuple[int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
    for n in range(rounds):
        found = read_tables(board)
        for group, word, lane, part in np.argwhere(found != tables()[None, :, None]).tolist():
            wrong[part, word].append((n, group, lane, int(found[group, word, lane, part])))
    lines = []
    for (part, word), seen in sorted(wrong.items()):
        times, groups, lanes, values = (sorted(set(column)) for column in zip(*seen, strict=True))
        lines.append(
            f"{PARTS[part]}, address {part * WORDS + word}: "
            f"{', '.join(f'{v:#06x}' for v in values)} and not {tables()[word, part]:#06x}, in "
            f"{len(times)} of {rounds} rounds, workgroups {groups}, "
            f"tables of lanes {sorted({lane % PHYS_LANES for lane in lanes})}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("port")
    parser.add_argument("--rounds", type=int, default=3, help="times to read all (default 3)")
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")
    with Board(args.port) as board:
        lines = check(board, args.rounds)
    if not lines:
        print("All words of the SFU tables are right")
        return 0
    print(f"{len(lines)} of {len(PARTS) * WORDS} words are wrong:")
    print("\n".join(lines[:16] + ["..."] * (len(lines) > 16)))
    print("Load the bitstream again before you trust a result")
    return 1


if __name__ == "__main__":
    sys.exit(main())
