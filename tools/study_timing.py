"""Measurements behind docs/proposals/ISS-037-timing.md. Writes them to `build/timing.json` too.

Usage: python -m tools.study_timing

First come cycles counted on the RTL in co-simulation, for small loops and several variants of the
core. Then come estimates (SIM-014) for the larger kernels, with the costs in spec/costs.yaml and
with changed ones. `tools.study_instructions` measures single instructions.
"""

import json
import struct
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sim.asm import parse
from sim.core import KernelDescriptor
from sim.memory import Memory
from tb import cosim
from tools.trace.cost import CostAnalysis, Costs, estimate_all, load_costs
from tools.trace.reader import Trace
from tools.usage import KERNELS, measure

ROOT = Path(__file__).resolve().parent.parent
TARGET = "ecp5_85f"
VARIANTS: dict[str, tuple[str, cosim.Parameters]] = {
    "default": (TARGET, ()),
    "4 lanes (`reference`)": ("reference", ()),
    "2 scoreboard entries": (TARGET, (("ENTRIES", 2),)),
    "8 scoreboard entries": (TARGET, (("ENTRIES", 8),)),
}
LOOP_END = "ADD.u32 s0, s0, c_neg_one\nBRA.nz s0, .loop\nEXIT"
# Loops of 40 rounds
LOOPS = {
    "loop, 4 vector and 3 scalar": "ADD.u32 v1, v1, s0\nMUL.u32 v2, v1, v1\nXOR.u32 v3, v2, v1\n"
    "ADD.u32 v4, v3, v4\nADD.u32 s1, s1, s0\n",
    "loop, scalar only": "ADD.u32 s1, s1, s0\nMUL.u32 s2, s1, s1\nXOR.u32 s3, s2, s1\n",
    "loop with a jump": "ADD.u32 v1, v1, s0\nBRA .on\nNOP\n.on:\nADD.u32 v2, v1, v1\n",
}
BASE = 0x1000  # memory that holds 0, except for its own address at the start
SETUP = "MOVI s0, 40\n" + "".join(f"MOVI v{n}, 1\nMOVI s{n + 1}, 1\n" for n in range(11))
SETUP += f"MOVI s9, 255\nMOVI s10, 32\nMOVI s11, {BASE}\nMOVI v11, 0\nMOVI v12, 0\n"
SETUP += "ST.b32.lds [s10 + sr_zero + 0], s10\n"


def count(variant: str, source: str, warps: int) -> tuple[int, int]:
    """Cycles of a launch on the RTL, and what the cost model says with the measured costs."""
    with tempfile.TemporaryDirectory() as folder:
        target, parameters = VARIANTS[variant]
        kernel = KernelDescriptor(
            (8, 1), 13, (warps, 1), lds_bytes=64, const_base=BASE + 64, const_size=64
        )
        memory = Memory(size=2 * BASE)
        words = [BASE] + [0] * 23 + [32] + [0] * 7
        memory.write(memory.alloc(4 * len(words)), struct.pack("<32I", *words))
        outcome = cosim.cosim(
            parse(source).hex(),
            kernel,
            memory,
            Path(folder),
            target=target,
            parameters=parameters,
        )
        trace = Trace(Path(folder) / "rtl.jsonl")
        analysis = CostAnalysis(trace.program, load_costs()[target], trace.header.get("kernel"))
        for record in trace:
            analysis.add(record)
        return outcome.cycles, analysis.estimate().cycles


def loop(variant: str, body: str, warps: int) -> tuple[int, int]:
    return count(variant, f"{SETUP}.loop:\n{body}{LOOP_END}", warps)


def options() -> dict[str, Costs]:
    base = load_costs()[TARGET]
    alu, branch = base.latency["alu"], base.latency["branch"]
    shorter = base
    for name in ("alu", "multiply", "f16", "sfu"):
        shorter = shorter.change(name, alu - 3)
    return {
        "as built": base,
        "scalar takes 4 beats": base.change("scalar", 4),
        "arithmetic 3 cycles faster": shorter,
        "branches 3 cycles faster": base.change("branch", branch - 3),
        "`EXEC` pauses no fetch": base.change("exec", alu),
    }


def estimate(kernel: str) -> dict[str, int]:
    """Estimated cycles of all launches of a kernel, for each option."""
    names, costs = list(options()), list(options().values())
    totals = dict.fromkeys(names, 0)

    def visit(trace: Trace, _: CostAnalysis) -> None:
        for name, (_, _, result) in zip(names, estimate_all(trace, costs), strict=True):
            assert result
            totals[name] += result.cycles

    # `estimate_all` tells the profiles apart by their names.
    costs = [Costs(**{**vars(c), "name": n}) for n, c in zip(names, costs, strict=True)]
    measure(kernel, TARGET, False, visit)
    return totals


def table(title: str, columns: list[str], rows: dict[str, list[str]]) -> None:
    print(f"\n{title}\n\n| | {' | '.join(columns)} |")
    print("| :--- |" + " ---: |" * len(columns))
    for name, cells in rows.items():
        print(f"| {name} | {' | '.join(cells)} |")


def main() -> None:
    names = list(VARIANTS)
    with ProcessPoolExecutor(5) as pool:
        for task in [pool.submit(cosim.build, "gpu_core", *v) for v in VARIANTS.values()]:
            task.result()
    with ProcessPoolExecutor(12) as pool:
        loops = {
            (body, v, w): pool.submit(loop, v, LOOPS[body], w)
            for body in LOOPS
            for v in names
            for w in (1, 2, 4, 8)
        }
        large = {kernel: pool.submit(estimate, kernel) for kernel in KERNELS}
        rounds = {key: task.result() for key, task in loops.items()}
        estimates = {kernel: task.result() for kernel, task in large.items()}

    for body in LOOPS:
        rows = {f"{w} warps": [f"{rounds[body, v, w][0]:,}" for v in names] for w in (1, 2, 4, 8)}
        table(f"RTL: cycles of `{body}`", names, rows)
    rows = {
        f"{body}, {w} warps": [f"{rtl:,}", f"{model:,}", f"{model / rtl - 1:+.0%}"]
        for (body, variant, w), (rtl, model) in rounds.items()
        if variant == "default"
    }
    table("Check of the cost model", ["RTL", "estimate", "error"], rows)

    base = "as built"
    shown = [name for name in options() if name != base]
    ratios = {k: [e[name] / e[base] for name in shown] for k, e in estimates.items()}
    ratios["**mean**"] = [
        sum(column) / len(ratios) for column in zip(*ratios.values(), strict=True)
    ]
    rows = {k: [f"{ratio:.2f}" for ratio in r] for k, r in ratios.items()}
    table("ESTIMATES: time relative to the core as built", shown, rows)

    data = {
        "loops": [[*key, *value] for key, value in rounds.items()],
        "estimated_cycles": estimates,
    }
    path = ROOT / "build" / "timing.json"
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
