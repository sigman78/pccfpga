"""One HTML page about a trace: tools/trace/report.html plus its data. See tools/page.py."""

from pathlib import Path

from tools.page import markdown_table, write_page
from tools.trace.listing import GROUP_OF, GROUPS, arrows, loops
from tools.trace.profile import Profile
from tools.trace.reader import Trace, warp_name
from tools.trace.warps import Timeline, WarpAnalysis

DETAILED_WARPS = 2000  # about 1 MB; the warps that lost the most lanes come first
CAUSES = 8


# How to read the parts of the JSON data that do not explain themselves.
FIELDS = {
    "timeline.cells": "row, column, instructions, vector ones, active lanes, index in `warpNames`",
    "timeline.width": "issued instructions per column",
    "lanes": "vector instructions by number of active lanes, from 0",
    "causes": "pc, instruction, lanes that it switched off, counted per vector instruction",
    "barriers": "per barrier: instructions issued before it, and idle ones",
    "arrows": "branches and calls that lead to each branch target",
    "warps": "the warps that lost the most lanes, in the order of `warpNames`",
    "warps[].segments": "EXEC, instructions, lowest pc, highest pc",
}


def report_data(trace: Trace) -> dict:
    """Everything the page shows."""
    program = trace.program
    profile, warps, timeline = Profile(program), WarpAnalysis(program), Timeline(program)
    for record in trace:
        for analysis in (profile, warps, timeline):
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
        f"{data['outcome']}. All counts are executed instructions, not cycles.",
        "The JSON file with the same name has the time line and every warp.\n",
        markdown_table(["fact", "value"], [list(fact) for fact in facts.items()]),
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
