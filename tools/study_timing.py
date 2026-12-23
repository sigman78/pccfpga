"""Measurements behind docs/proposals/ISS-037-timing.md. Writes them to `build/timing.json` too.

Usage: python -m tools.study_timing

First come cycles counted on the RTL in co-simulation, for small programs and several variants of
the core. Then come estimates (SIM-014) for the larger kernels, which need stages that the RTL does
not have yet, with the measured latencies in place of the guessed ones.
"""

import json
import sys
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
VARIANTS: dict[str, cosim.Parameters] = {
    "default": (),
    "scalar takes 4 beats": (("SCALAR_BEATS", 4),),
    "jumps wait like branches": (("EARLY_JUMP", 0),),
    "2 scoreboard entries": (("ENTRIES", 2),),
    "8 scoreboard entries": (("ENTRIES", 8),),
}
# One instruction, repeated. {n} counts, {r} is one of 8 registers in turn.
REPEATED = {
    "scalar, independent": "ADD.u32 s{r}, s0, c_one",
    "scalar, each needs the one before": "ADD.u32 s1, s1, c_one",
    "scalar MUL, each needs the one before": "MUL.u32 s1, s1, s1",
    "vector, independent": "ADD.u32 v{r}, v0, c_one",
    "vector, each needs the one before": "ADD.u32 v1, v1, c_one",
    "BRA.z, taken": "BRA.z sr_zero, .l{n}\n.l{n}:",
    "BRA.nz, not taken": "BRA.nz sr_zero, .l{n}\n.l{n}:",
    "BRA": "BRA .l{n}\n.l{n}:",
}
LOOP_END = "ADD.u32 s0, s0, c_neg_one\nBRA.nz s0, .loop\nEXIT"
# Loops of 40 rounds
LOOPS = {
    "loop, 4 vector and 3 scalar": "ADD.u32 v1, v1, s0\nMUL.u32 v2, v1, v1\nXOR.u32 v3, v2, v1\n"
    "ADD.u32 v4, v3, v4\nADD.u32 s1, s1, s0\n",
    "loop, scalar only": "ADD.u32 s1, s1, s0\nMUL.u32 s2, s1, s1\nXOR.u32 s3, s2, s1\n",
    "loop with a jump": "ADD.u32 v1, v1, s0\nBRA .on\nNOP\n.on:\nADD.u32 v2, v1, v1\n",
}
SETUP = "MOVI s0, 40\n" + "".join(f"MOVI v{n}, 1\nMOVI s{n + 1}, 1\n" for n in range(9))


def count(variant: str, source: str, warps: int) -> tuple[int, int]:
    """Cycles of a launch on the RTL, and what the cost model says with the measured costs."""
    with tempfile.TemporaryDirectory() as folder:
        kernel = KernelDescriptor((8, 1), 9, (warps, 1))
        outcome = cosim.cosim(
            parse(source).hex(0),
            kernel,
            Memory(size=4096),
            Path(folder),
            target=TARGET,
            parameters=VARIANTS[variant],
        )
        trace = Trace(Path(folder) / "rtl.jsonl")
        analysis = CostAnalysis(trace.program, measured_costs(), trace.header.get("kernel"))
        for record in trace:
            analysis.add(record)
        return outcome.cycles, analysis.estimate().cycles


def per_instruction(variant: str, line: str, warps: int) -> float:
    """Cycles that one more copy of an instruction adds to the launch, for each warp."""
    short, long = (
        SETUP + "\n".join(line.format(n=n, r=n % 8 + 1) for n in range(copies)) + "\nEXIT"
        for copies in (40, 80)
    )
    return (count(variant, long, warps)[0] - count(variant, short, warps)[0]) / 40


def loop(variant: str, body: str, warps: int) -> tuple[int, int]:
    return count(variant, f"{SETUP}.loop:\n{body}{LOOP_END}", warps)


def measured_costs(alu: int = 5, branch: int = 10, **changes: int) -> Costs:
    """The profile of the target with what the RTL showed. `main` checks the two latencies.

    Nothing in the shared pipeline is faster than the ALU, so only slower guesses stay.
    """
    costs = load_costs()[TARGET]
    for name in ("alu", "multiply", "f16", "sfu", "lds", "const", "l1_hit", "exec"):
        costs = costs.change(name, max(alu, costs.latency[name]))
    values = {
        "branch": branch,
        "third_vgpr": costs.target.warp_size // costs.target.phys_lanes // 2,
    }
    for name, value in (values | changes).items():
        costs = costs.change(name, value)
    return costs


def options() -> dict[str, Costs]:
    measured = measured_costs()
    branch = measured.latency["branch"]
    return {
        "guessed costs": load_costs()[TARGET],
        "measured": measured,
        "scalar takes 4 beats": measured_costs(scalar=4),
        "EXEC always pauses fetch": measured_costs(exec=branch),
        "ALU 2 cycles faster": measured_costs(alu=measured.latency["alu"] - 2),
        "branches 3 cycles faster": measured_costs(branch=branch - 3),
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
        for task in [pool.submit(cosim.build, "gpu_core", TARGET, p) for p in VARIANTS.values()]:
            task.result()
    with ProcessPoolExecutor(12) as pool:
        repeated = {
            (line, v, w): pool.submit(per_instruction, v, REPEATED[line], w)
            for line in REPEATED
            for v in names[:3]
            for w in (1, 8)
        }
        loops = {
            (body, v, w): pool.submit(loop, v, LOOPS[body], w)
            for body in LOOPS
            for v in names
            for w in (1, 2, 4, 8)
        }
        large = {kernel: pool.submit(estimate, kernel) for kernel in KERNELS}
        cycles = {key: task.result() for key, task in repeated.items()}
        rounds = {key: task.result() for key, task in loops.items()}
        estimates = {kernel: task.result() for kernel, task in large.items()}

    for warps in (1, 8):
        rows = {n: [f"{cycles[n, v, warps]:.2f}" for v in names[:3]] for n in REPEATED}
        table(f"RTL: cycles for one more instruction in each of {warps} warps", names[:3], rows)
    for body in LOOPS:
        rows = {f"{w} warps": [f"{rounds[body, v, w][0]:,}" for v in names] for w in (1, 2, 4, 8)}
        table(f"RTL: cycles of `{body}`", names, rows)
    rows = {
        f"{body}, {w} warps": [f"{rtl:,}", f"{model:,}", f"{model / rtl - 1:+.0%}"]
        for (body, variant, w), (rtl, model) in rounds.items()
        if variant == "default"
    }
    table("Check of the cost model with the measured costs", ["RTL", "estimate", "error"], rows)

    base = "measured"
    shown = [name for name in options() if name != base]
    ratios = {k: [e[name] / e[base] for name in shown] for k, e in estimates.items()}
    ratios["**mean**"] = [
        sum(column) / len(ratios) for column in zip(*ratios.values(), strict=True)
    ]
    rows = {k: [f"{ratio:.2f}" for ratio in r] for k, r in ratios.items()}
    table("ESTIMATES: time relative to the measured costs", shown, rows)

    alu = cycles["scalar, each needs the one before", "default", 1] - 1
    branch = cycles["BRA.z, taken", "default", 1] - 1
    used = measured_costs().latency
    print(f"\nmeasured latency: {alu:g} for the ALU, {branch:g} for a branch")
    if (alu, branch) != (used["alu"], used["branch"]):
        sys.exit("the estimates used other latencies; correct `measured_costs`")
    data = {
        "cycles_per_instruction": [[*key, value] for key, value in cycles.items()],
        "loops": [[*key, *value] for key, value in rounds.items()],
        "estimated_cycles": estimates,
    }
    path = ROOT / "build" / "timing.json"
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
