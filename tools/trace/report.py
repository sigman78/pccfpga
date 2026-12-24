"""One HTML page about a trace: tools/trace/report.html plus its data. See tools/page.py.

A trace of the RTL also gets a time line in cycles, next to the estimate (tools/trace/clock.py).
"""

from collections.abc import Iterator
from pathlib import Path

from tools.page import markdown_table, write_page
from tools.trace.clock import STATES, Clock, Life, Wait, estimate_of, measured
from tools.trace.listing import GROUP_OF, GROUPS, arrows, loops
from tools.trace.memory import MemoryAnalysis
from tools.trace.profile import Profile
from tools.trace.reader import Trace, WarpKey, warp_name
from tools.trace.warps import Timeline, WarpAnalysis

DETAILED_WARPS = 2000  # about 1 MB; the warps that lost the most lanes come first
CAUSES = 8
DETAILED_SPANS = 60_000  # instructions in the time line in cycles: about 3 MB


# How to read the parts of the JSON data that do not explain themselves.
FIELDS = {
    "timeline.cells": "row, column, instructions, vector ones, active lanes, index in `warpNames`",
    "timeline.width": "issued instructions per column",
    "lanes": "vector instructions by number of active lanes, from 0",
    "causes": "pc, instruction, lanes that it switched off, counted per vector instruction",
    "barriers": "per barrier: instructions issued before it, and idle ones",
    "arrows": "branches and calls that lead to each branch target",
    "clock.runs": "first what the RTL did, then the estimate",
    "clock.runs[].warps": "index in `warpNames`, row, first cycle, then for each instruction: pc, "
    "beats, number of waits, and for each wait before it: index in `states` and in `why`, the pc "
    "that was late or -1, cycles",
    "clock.runs[].states": "cycles of all warps in each state, also after `end`",
    "clock.accesses": "of memory instructions on the RTL: pc, last beat, last write",
    "clock.end": "the time line ends here, because the page would be too large",
    "warps": "the warps that lost the most lanes, in the order of `warpNames`",
    "warps[].segments": "EXEC, instructions, lowest pc, highest pc",
}


def report_data(trace: Trace) -> dict:
    """Everything the page shows."""
    program = trace.program
    profile, warps, timeline = Profile(program), WarpAnalysis(program), Timeline(program)
    memory = MemoryAnalysis(program)
    has_times = False
    for record in trace:
        has_times = "cycles" in record
        for analysis in (profile, warps, timeline, memory):
            analysis.add(record)

    total = profile.total
    ordered = sorted(warps.warps.values(), key=lambda w: (-w.lost, w.key))
    names = {w.key: n for n, w in enumerate(ordered)}
    lost = sum(w.lost for w in ordered)
    causes = warps.lost_after.most_common(CAUSES)
    instrs = [program.instr(pc) for pc in range(len(program.words))]
    return {
        "fields": FIELDS,
        "name": trace.path.name,
        "about": trace.header.get("about"),
        "target": program.target.name,
        "seed": trace.header.get("seed"),
        "kernel": trace.header.get("kernel"),
        "end": trace.end,
        "outcome": trace.outcome(),
        "warpSize": program.target.warp_size,
        "total": {
            "instructions": total.instructions,
            "utilization": total.lane_utilization,
            "globals": total.global_instructions,
            "lines": total.lines_per_access,
            "fetched": sum(a.lines - a.hits for a in memory.accesses if a.op != "ST"),
            "refetched": sum(a.refetched for a in memory.accesses),
            "lds": total.lds_instructions,
            "conflicts": total.lds_bank_conflicts,
        },
        "warpCount": len(ordered),
        "pathCount": len(warps.paths()),
        "timeline": {
            "width": timeline.width,
            "rows": timeline.rows,
            "issued": timeline.issued,
            "cells": [
                [row, column, count, vector, active, names[key]]
                for (row, column), (count, vector, active, key) in timeline.cells.items()
            ],
        },
        "clock": clock_data(trace, names) if has_times else None,
        "lanes": [warps.active_lanes[n] for n in range(program.target.warp_size + 1)],
        "lost": lost,
        "causes": [[pc, program.text(pc), lanes] for pc, lanes in causes],
        "barriers": warps.barrier_waits(),
        "code": [
            row | {"group": GROUP_OF[instr.name] if instr else None}
            for row, instr in zip(profile.rows(), instrs, strict=True)
        ],
        "groups": [[name, text] for name, text, _ in GROUPS],
        "loops": loops(profile),
        "arrows": arrows(program),
        "warpNames": [warp_name(w.key) for w in ordered],
        "warps": [
            {
                "instructions": w.instructions,
                "utilization": warps.utilization(w),
                "lost": w.lost,
                "barriers": len(w.phases),
                "segments": [[s.exec, s.count, s.low_pc, s.high_pc] for s in w.segments],
            }
            for w in ordered[:DETAILED_WARPS]
        ],
    }


def clock_data(trace: Trace, names: dict[WarpKey, int]) -> dict:
    """The time line in cycles, of a trace with times."""
    profile, mhz, estimate = estimate_of(trace)
    runs = [measured(trace), estimate]
    starts = sorted(span_starts(runs[0]))
    cycles = max(run.cycles for run in runs)
    end = starts[DETAILED_SPANS] if len(starts) > DETAILED_SPANS else cycles
    states, why = list(STATES), sorted({w.why for w in all_waits(runs)})

    def warp(life: Life) -> list[int]:
        found, time = [names[life.key], life.row, life.start], life.start
        for span in life.spans:
            if time >= end:
                break
            found += [span.pc, span.beats, len(span.waits)]
            for w in span.waits:
                found += [states.index(w.state), why.index(w.why), w.late, w.cycles]
            time += span.cycles
        return found

    return {
        "setup": trace.header.get("rtl", {}),
        "profile": profile,
        "mhz": mhz,
        "end": end,
        "states": states,
        "why": why,
        "runs": [
            {
                "cycles": run.cycles,
                "rows": 1 + max(life.row for life in run.lives),
                "states": [run.states()[state] for state in states],
                "warps": [warp(life) for life in run.lives if life.start < end],
            }
            for run in runs
        ],
        "accesses": [a for a in runs[0].accesses if a[1] < end],
    }


def span_starts(clock: Clock) -> Iterator[int]:
    for life in clock.lives:
        time = life.start
        for span in life.spans:
            yield time
            time += span.cycles


def all_waits(clocks: list[Clock]) -> Iterator[Wait]:
    for clock in clocks:
        for life in clock.lives:
            for span in life.spans:
                yield from span.waits


def clock_summary(clock: dict) -> list[str]:
    """What all warps did together, on the RTL and in the estimate."""
    runs = clock["runs"]
    totals = [sum(run["states"]) or 1 for run in runs]
    rows = [
        [
            state,
            *(f"{run['states'][n] / total:.3f}" for run, total in zip(runs, totals, strict=True)),
        ]
        for n, state in enumerate(clock["states"])
    ]
    rows.insert(0, ["cycles of the launch", *(run["cycles"] for run in runs)])
    return [
        "## Time of the warps\n",
        f"Shares of the time of all warps. The estimate is for {clock['profile']}. It gives a "
        "whole wait to what came last, and the RTL can split it.\n",
        markdown_table(["state", "measured on the RTL", "estimate"], rows),
    ]


def summary(data: dict) -> str:
    """The main results as Markdown, for scripts and language models."""
    total, launch = data["total"], data["kernel"] or {}
    facts = {
        "target": data["target"],
        "seed": data["seed"],
        "workgroups": launch.get("grid_dim"),
        "threads per workgroup": launch.get("block_dim"),
        "instructions": total["instructions"],
        "warps": data["warpCount"],
        "different paths": data["pathCount"],
        "lane utilization": f"{total['utilization']:.3f}",
        "GLOB accesses": total["globals"],
        "lines per GLOB access": f"{total['lines']:.2f}",
        "LDS accesses": total["lds"],
        "LDS bank conflicts": total["conflicts"],
        "lost lanes": data["lost"],
    }

    def number(value: float | None) -> str | None:
        return None if value is None else f"{value:.3f}"

    loop_names = ["head", "end", "share", "entries", "iterations"]
    code_names = ["pc", "count", "share", "lanes", "taken", "lines", "conflicts"]
    parts = [
        f"# Trace report: {data['name']}\n",
        *([data["about"] + "\n"] if data["about"] else []),
        f"{data['outcome']}. Counts are executed instructions, not cycles.",
        "The JSON file with the same name has the time line and every warp.\n",
        markdown_table(["fact", "value"], [list(fact) for fact in facts.items()]),
        *(clock_summary(data["clock"]) if data["clock"] else []),
        "## Where lanes are lost\n",
        markdown_table(["pc", "instruction", "lost lanes"], data["causes"]),
        "## Barriers\n",
        markdown_table(["issued before", "idle"], data["barriers"]),
        "## Loops\n",
        markdown_table(
            loop_names,
            [
                [number(v) if n == "share" else v for n, v in ((n, x[n]) for n in loop_names)]
                for x in data["loops"]
            ],
        ),
        "## Program\n",
        markdown_table(
            [*code_names, "instruction"],
            [
                [
                    *(number(v) if isinstance(v, float) else v for v in (r[n] for n in code_names)),
                    r["text"],
                ]
                for r in data["code"]
            ],
        ),
    ]
    return "\n".join(parts)


def write_report(trace: Trace, path: Path) -> None:
    data = report_data(trace)
    write_page(Path(__file__).with_name("report.html"), data, summary(data), path)
