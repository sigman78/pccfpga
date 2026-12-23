"""One self-contained HTML page about a trace. The page is tools/trace/report.html plus its data."""

import json
import webbrowser
from pathlib import Path

from tools.trace.listing import GROUP_OF, GROUPS, arrows, loops
from tools.trace.profile import Profile
from tools.trace.reader import Trace, warp_name
from tools.trace.warps import Timeline, WarpAnalysis

DETAILED_WARPS = 2000  # about 1 MB; the warps that lost the most lanes come first
CAUSES = 8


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
        "name": trace.path.name,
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


def open_report(path: Path) -> None:
    webbrowser.open(path.resolve().as_uri())


def write_report(trace: Trace, path: Path) -> None:
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    data = json.dumps(report_data(trace), separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(template.replace("__DATA__", data), encoding="utf-8", newline="\n")
