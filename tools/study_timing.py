"""Measurements behind docs/proposals/ISS-037-timing.md. Writes them to `build/timing.json` too.

Usage: python -m tools.study_timing

First come cycles counted on the RTL in co-simulation, for single instructions, small loops and
several variants of the core. Then come estimates (SIM-014) for the larger kernels, with the costs
in spec/costs.yaml and with changed ones. The command fails if the cost model does not have the
measured latencies.
"""

import json
import struct
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sim.asm import parse
from sim.core import KernelDescriptor
from sim.memory import Memory
from sim.target import load_target
from tb import cosim
from tools.trace.cost import CostAnalysis, CostModel, Costs, estimate_all, load_costs
from tools.trace.reader import Program, Trace
from tools.usage import KERNELS, measure

ROOT = Path(__file__).resolve().parent.parent
TARGET = "ecp5_85f"
VARIANTS: dict[str, tuple[str, cosim.Parameters]] = {
    "default": (TARGET, ()),
    "4 lanes (`reference`)": ("reference", ()),
    "2 scoreboard entries": (TARGET, (("ENTRIES", 2),)),
    "8 scoreboard entries": (TARGET, (("ENTRIES", 8),)),
}
# One instruction, repeated. {n} counts, {r} is one of 8 registers in turn.
ALU, BRANCH, EXEC = "scalar, each needs the one before", "BRA.z, taken", "SETEXEC"
THIRD = "vector, 3 different vGPRs"
VECTOR, VECTOR_SFU = "vector, independent", "vector SFU, independent"
LOADS = {"lds": "LD.lds, each needs the one before", "const": "LD.const, the same"}
LOADS |= {"l1_hit": "LD.glob that hits, the same"}
REPEATED = {
    "scalar, independent": "ADD.u32 s{r}, s0, c_one",
    ALU: "ADD.u32 s1, s1, c_one",
    "scalar SFU, each needs the one before": "SFU.f16.sin s1, s1",
    VECTOR: "ADD.u32 v{r}, v0, c_one",
    VECTOR_SFU: "SFU.f16.sin v{r}, v0",
    "vector, each needs the one before": "ADD.u32 v1, v1, c_one",
    THIRD: "FMA.f16 v{r}, v0, v9, v10",
    BRANCH: "BRA.z sr_zero, .l{n}\n.l{n}:",
    "BRA.nz, not taken": "BRA.nz sr_zero, .l{n}\n.l{n}:",
    "BRA": "BRA .l{n}\n.l{n}:",
    EXEC: "SETEXEC s9",
    "BAR": "BAR",
    LOADS["lds"]: "LD.b32.lds s10, [s10 + sr_zero + 0]",
    LOADS["const"]: "LD.b32.const s10, [s10 + sr_zero + 0]",
    LOADS["l1_hit"]: "LD.b32.glob s11, [s11 + sr_zero + 0]",
    "vector LD.glob that hits, independent": "LD.b32.glob v{r}, [s11 + v11 + 0]",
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


def per_instruction(variant: str, line: str, warps: int) -> float:
    """Cycles that one more copy of an instruction adds to the launch, for each warp."""
    short, long = (
        SETUP + "\n".join(line.format(n=n, r=n % 8 + 1) for n in range(copies)) + "\nEXIT"
        for copies in (40, 80)
    )
    return (count(variant, long, warps)[0] - count(variant, short, warps)[0]) / 40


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
        repeated = {
            (line, v, w): pool.submit(per_instruction, v, REPEATED[line], w)
            for line in REPEATED
            for v in names[:2]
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
        rows = {n: [f"{cycles[n, v, warps]:.2f}" for v in names[:2]] for n in REPEATED}
        table(f"RTL: cycles for one more instruction in each of {warps} warps", names[:2], rows)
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

    used, target = load_costs()[TARGET], load_target(TARGET)
    beats = target.warp_size // target.phys_lanes
    found = {"alu": ALU, "branch": BRANCH, "exec": EXEC, "barrier": "BAR", **LOADS}
    measured = {name: round(cycles[line, "default", 1]) - 1 for name, line in found.items()}
    measured["third_vgpr"] = round(cycles[THIRD, "default", 8] / 8) - beats
    wanted = {name: {**used.latency, **used.occupancy}[name] for name in measured}
    program = Program(parse(REPEATED[VECTOR_SFU].format(r=1)).words(), target)
    measured["beats of a vector SFU"] = round(cycles[VECTOR_SFU, "default", 8] / 8)
    wanted["beats of a vector SFU"] = CostModel(program, used).use(0).beats
    print(f"\nmeasured: {measured}\nin the cost model: {wanted}")
    data = {
        "cycles_per_instruction": [[*key, value] for key, value in cycles.items()],
        "loops": [[*key, *value] for key, value in rounds.items()],
        "estimated_cycles": estimates,
    }
    path = ROOT / "build" / "timing.json"
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
    sys.exit(measured != wanted)


if __name__ == "__main__":
    main()
