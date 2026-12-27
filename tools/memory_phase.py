"""Find the phase of the SDRAM's clock with which the memory of the board works.

Usage: just memory-phase NAME PORT [--seed N] [--step N] [--rounds N]

NAME is a folder of `just bitstream` in build/shader/. The right phase depends on the period of the
clock, so it has to be found again for each (synth/sdram_pads.sv). The phase is only a setting of
the PLL. So this changes it in a placed design, and loads each into the FPGA, not into its flash
memory. Take the board for yourself first.

Both cores then fill BYTES of memory and check them, while the display reads an image. That makes
reads follow each other without a gap. After a single read, the pins keep its value for a while, and
a phase that is wrong looks right.
"""

import argparse
import re
import sys
import time
from pathlib import Path

import serial

from lang.kernel import CompiledKernel
from lang.source import Source
from programs.shaders.gallery import SHADERS
from shader.board import Board, BoardError
from shader.unit import Control
from sim.core import KernelDescriptor
from tools.bitstream import BUILD, load
from tools.synth import run_tool

SOURCE = """u32 word(u32 at, u32 seed) {
    return (at ^ seed) * 0x9E3779B1;
}

kernel(8, 8) void fill(global u32 memory[], u32 seed) {
    for (n in 0..<16) {
        u32 at = u32(1024 * workgroup_x + 64 * n + thread);
        memory[at] = word(at, seed);
    }
}

kernel(8, 8) void check(global u32 memory[], u32 seed, global u32 found[2]) {
    u32 good = 0;  // added only once, because additions would separate the reads
    for (n in 0..<16) {
        u32 at = u32(1024 * workgroup_x + 64 * n + thread);
        good += if (memory[at] == word(at, seed)) 1 else 0;
    }
    atomic_add(found[0], 16 - good);
    atomic_add(found[1], good);
}
"""
CONST, FOUND, MEMORY = 0x200000, 0x201000, 0x400000
BYTES = 4 << 20
WORDS = BYTES // 4
EIGHTH = 0.25  # ns: an eighth of a period of the PLL's oscillator, which runs at 500 MHz


def pll_of(config: str) -> tuple[int, int]:
    """Where the PLL of this clock starts and ends in the placed design. The PLL of the core has the
    same settings, but does not use this output."""
    blocks = re.finditer(r"^\.tile_group [^\n]*\n(?:[^.\n][^\n]*\n)*", config, re.MULTILINE)
    found = [block.span() for block in blocks if "\nenum: CLKOS3_ENABLE ENABLED\n" in block[0]]
    if len(found) != 1:
        raise ValueError(f"{len(found)} PLLs use CLKOS3, and not 1")
    return found[0]


def steps_of(config: str) -> int:
    """How many phases there are: the period of the clock in eighths."""
    first, end = pll_of(config)
    (divider,) = re.findall(r"^word: CLKOS3_DIV ([01]+)$", config[first:end], re.MULTILINE)
    return 8 * (int(divider, 2) + 1)


def with_phase(config: str, step: int) -> str:
    """The placed design with another phase, `step` eighths late. As in synth/pll_sys.sv."""
    first, end = pll_of(config)
    pll = config[first:end]
    for name, value, bits in (("CPHASE", 2 + step // 8, 7), ("FPHASE", step % 8, 3)):
        pattern = rf"^word: CLKOS3_{name} [01]+$"
        pll, count = re.subn(
            pattern, f"word: CLKOS3_{name} {value:0{bits}b}", pll, flags=re.MULTILINE
        )
        if count != 1:
            raise ValueError(f"the PLL has {count} settings CLKOS3_{name}, and not 1")
    return config[:first] + pll + config[end:]


def wrong_words(board: Board, rounds: int) -> int:
    """How many words of memory were wrong, in all rounds together."""
    wrong = 0
    source = Source("memory.pcc", SOURCE)
    for n in range(rounds):
        seed = 0x5A5A5A5A * (n + 1) & 0xFFFFFFFF
        board.write(FOUND, [0, 0])
        for name, values in (("fill", [MEMORY, seed]), ("check", [MEMORY, seed, FOUND])):
            program = CompiledKernel(source, name).program()
            kernel = KernelDescriptor(
                (8, 8),
                program.vgpr_count,
                (WORDS // 1024, 1),
                const_base=CONST,
                const_size=4 * len(values),
            )
            board.write(CONST, values)
            board.compute(program.words(), kernel, timeout=10)
        bad, good = board.read(FOUND, 2)
        if bad + good != WORDS:
            raise BoardError(f"{bad} wrong and {good} right words, of {WORDS}")
        wrong += bad
    return wrong


def try_phase(port: str, rounds: int) -> str:
    """What is wrong, or an empty text."""
    try:
        with Board(port) as board:
            board.load(SHADERS["gradient"])
            board.launch(Control.IMAGE)  # from now on the display reads memory
            wrong = wrong_words(board, rounds)
    except (BoardError, serial.SerialException) as error:
        return str(error)
    return f"{wrong} of {rounds * WORDS} words are wrong" if wrong else ""


def windows(good: list[bool]) -> list[tuple[int, int]]:
    """First and last of each run of phases that work. The last phase is next to the first."""
    count = len(good)
    if all(good):
        return [(0, count - 1)]
    found = []
    for first in range(count):
        if good[first] and not good[first - 1]:
            last = first
            while good[(last + 1) % count]:
                last += 1
            found.append((first, last))
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("name")
    parser.add_argument("port")
    parser.add_argument("--seed", type=int, help="the placement (default: the one that was chosen)")
    parser.add_argument("--step", type=int, default=2, help="in 0.25 ns (default 2)")
    parser.add_argument("--rounds", type=int, default=16, help="of 4 MB for each (default 16)")
    args = parser.parse_args(argv)
    folder: Path = BUILD / args.name
    seed = args.seed
    if seed is None:
        report = (folder / "report.json").read_text(encoding="utf-8")
        match = re.search(r'"seed": (\d+)', report)
        if match is None:
            parser.error("no placement reaches every clock: choose one with --seed")
        seed = int(match[1])
    config = (folder / f"seed{seed}.config").read_text(encoding="utf-8")
    count = steps_of(config)
    if args.step < 1 or count % args.step or args.rounds < 1:
        parser.error(f"--step must divide {count}, and --rounds must be at least 1")
    good = []
    for step in range(0, count, args.step):
        changed, bitstream = folder / "phase.config", folder / "phase.bit"
        changed.write_text(with_phase(config, step), encoding="utf-8")
        run_tool(folder / "phase.log", "ecppack", "--compress", changed.name, bitstream.name)
        load(bitstream)
        time.sleep(0.5)
        problem = try_phase(args.port, args.rounds)
        good.append(not problem)
        degrees = 360 * step / count
        print(f"{degrees:6.2f} degrees, {EIGHTH * step:5.2f} ns: {problem or 'right'}", flush=True)
    for first, last in windows(good):
        middle = (first + last) // 2 * args.step % count
        width = EIGHTH * args.step * (last - first)
        print(
            f"works for {width:.2f} ns, from {EIGHTH * args.step * first:.2f} ns on. "
            f"The middle is {360 * middle / count:g} degrees"
        )
    return 0 if any(good) else 1


if __name__ == "__main__":
    sys.exit(main())
