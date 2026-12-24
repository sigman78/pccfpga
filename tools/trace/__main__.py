"""Analyze an execution trace.

just example mandelbrot --trace     record a trace
just trace                          list the recorded traces
just trace warps mandelbrot         analyze one of them
just trace show -w 3/1/7            warp 7 of workgroup (3, 1) in the newest trace
"""

import argparse
import sys
import time
from collections import deque
from pathlib import Path
from statistics import median

from shader import counters
from sim.isa import load
from sim.target import load_targets
from tools.page import open_page
from tools.trace.cost import CostAnalysis, Costs, estimate_all, load_costs
from tools.trace.diff import compare
from tools.trace.memory import PATTERNS, Access, MemoryAnalysis
from tools.trace.profile import Profile
from tools.trace.reader import (
    Trace,
    TraceError,
    find_trace,
    recorded_traces,
    trace_label,
    warp_key,
    warp_name,
)
from tools.trace.report import write_report
from tools.trace.state import WarpState
from tools.trace.times import MEMORY_PARTS, WARP_PARTS, Times
from tools.trace.warps import WarpAnalysis, WarpHistory

TURNS = 10  # pairs of instructions that replace each other's lines, in a table


def print_table(header: list[str], rows: list[list], left: int = 0) -> None:
    """Print right-aligned columns, except for the last `left` ones. None prints as nothing."""
    text = [["" if cell is None else str(cell) for cell in row] for row in [header, *rows]]
    widths = [max(map(len, column)) for column in zip(*text, strict=True)]
    for row in text:
        cells = [
            cell.ljust(width) if n >= len(widths) - left else cell.rjust(width)
            for n, (cell, width) in enumerate(zip(row, widths, strict=True))
        ]
        print("  ".join(cells).rstrip())


def number(value: float | None, form: str = ".2f") -> str | None:
    return None if value is None else format(value, form)


def lanes_text(mask: int, size: int) -> str:
    """EXEC with lane 0 on the left, such as ####...."""
    return "".join("#" if mask >> lane & 1 else "." for lane in range(size))


def follow(trace: Trace, *analyses) -> None:
    for record in trace:
        for analysis in analyses:
            analysis.add(record)


def age(seconds: float) -> str:
    for size, unit in ((86400, "d"), (3600, "h"), (60, "min")):
        if seconds >= size:
            return f"{seconds // size:.0f} {unit} ago"
    return "just now"


def list_command(args: argparse.Namespace) -> int:
    traces = recorded_traces()
    if not traces:
        print("No traces yet. Record one: just example mandelbrot --trace")
        return 0
    rows = []
    for path in traces:
        written = age(time.time() - path.stat().st_mtime)
        try:
            target = Trace(path).program.target.name
        except TraceError:
            target = "?"
        rows.append([trace_label(path), target, f"{path.stat().st_size / 1e6:.1f} MB", written])
    print_table(["trace", "target", "size", "written"], rows)
    print(
        "\nAnalyze one: just trace COMMAND NAME, with profile, cost, memory, warps, show, state "
        "or report. Compare two: just trace diff NAME NAME"
    )
    return 0


def profile_command(args: argparse.Namespace) -> int:
    trace = Trace(args.trace, args.program, args.target)
    profile = Profile(trace.program)
    follow(trace, profile)
    total = profile.total
    print(f"{args.trace} on {trace.program.target.name}: {trace.outcome()}")
    print(f"{total.instructions} instructions, {total.vector_instructions} of them vector")
    print(f"{total.lane_utilization:.1%} lane utilization")
    print(f"{total.global_instructions} GLOB accesses, {total.lines_per_access:.2f} lines each")
    print(f"{total.lds_instructions} LDS accesses, {total.lds_bank_conflicts} bank conflicts")
    mix = profile.by_opcode().most_common()
    print("Mix: " + ", ".join(f"{name} {n / total.instructions:.0%}" for name, n in mix) + "\n")

    rows = profile.rows()
    if args.top:
        rows = sorted(rows, key=lambda row: -row["count"])[: args.top]
    targets = {row["to"] for row in profile.rows()}
    print_table(
        ["pc", "count", "share", "lanes", "taken", "lines", "conflicts", "", "instruction"],
        [
            [
                row["pc"],
                row["count"],
                number(row["share"], ".1%"),
                number(row["lanes"]),
                number(row["taken"], ".0%"),
                number(row["lines"]),
                row["conflicts"],
                ">" if row["pc"] in targets else "",
                row["text"] + (f"  -> {row['to']}" if row["to"] is not None else ""),
            ]
            for row in rows
        ],
        left=2,
    )
    return 0


def changed_costs(name: str, changes: list[tuple[str, float]]) -> Costs:
    if name not in load_costs():
        known = ", ".join(load_costs())
        raise TraceError(f"no costs for {name}; choose a --profile from {known}")
    costs = load_costs()[name]
    try:
        for change in changes:
            costs = costs.change(*change)
    except ValueError as e:
        raise TraceError(str(e)) from None
    return costs


def compare_costs(trace: Trace, changes: list[tuple[str, float]]) -> None:
    """The same launch under every profile."""
    found = estimate_all(trace, [changed_costs(name, changes) for name in load_costs()])
    results = [result for _, _, result in found if result]
    first = results[0].cycles if results else 0
    rows = []
    for costs, refusal, result in found:
        if not result:
            rows.append([costs.name, *[None] * 5, refusal])
            continue
        cycles = result.cycles or 1
        waits = [f"{why} {n / cycles:.0%}" for why, n in result.waits.most_common(2)]
        numbers = [result.cycles, f"{result.cycles / (first or 1):.2f}", costs.mhz]
        lines = [f"{result.cycles / costs.mhz:.0f}", f"{result.busy / cycles:.0%}"]
        rows.append([costs.name, *numbers, *lines, ", ".join(waits)])
    print(f"{origin(trace)}: estimates with the profiles of spec/costs.yaml\n")
    header = ["profile", "est. cycles", "ratio", "MHz", "time us", "busy", "waits for"]
    print_table(header, rows, left=1)


def origin(trace: Trace) -> str:
    return f"{trace.path}, recorded on {trace.program.target.name}"


def recorded_profile(trace: Trace) -> str:
    """The cost profile of the core that ran the trace, or else of its target."""
    return trace.header.get("rtl", {}).get("cost_profile", trace.program.target.name)


def cost_command(args: argparse.Namespace) -> int:
    trace = Trace(args.trace, args.program, args.target)
    if args.compare:
        compare_costs(trace, args.set)
        return 0
    costs = changed_costs(args.profile or recorded_profile(trace), args.set)
    kernel = trace.header.get("kernel", {})
    if refusal := costs.refusal(len(trace.program.words), kernel):
        raise TraceError(f"{costs.name} cannot run this launch: it {refusal}")
    analysis = CostAnalysis(trace.program, costs, kernel)
    follow(trace, analysis)
    result = analysis.estimate()
    cycles = result.cycles or 1
    print(f"{origin(trace)}: {trace.outcome()}")
    print(
        f"About {result.cycles} cycles, or {result.cycles / costs.mhz:.0f} us at {costs.mhz} MHz, "
        f"with the profile {costs.name}" + "".join(f", {name} = {n}" for name, n in args.set)
    )
    print(f"{result.busy / cycles:.0%} busy, {1 - result.busy / cycles:.0%} waiting", end="")
    waits = [f"{name} {n / cycles:.1%}" for name, n in result.waits.most_common()]
    print(f" for: {', '.join(waits)}\n" if waits else "\n")
    pcs = sorted(result.beats_at)
    if args.top:
        spent = {pc: result.beats_at[pc] + result.waits_at[pc] for pc in pcs}
        pcs = sorted(pcs, key=lambda pc: -spent[pc])[: args.top]
    print_table(
        ["pc", "beats", "share", "waits", "share", "instruction"],
        [
            [
                pc,
                result.beats_at[pc],
                number(result.beats_at[pc] / cycles, ".1%"),
                result.waits_at[pc] or None,
                number(result.waits_at[pc] / cycles, ".1%") if result.waits_at[pc] else None,
                trace.program.text(pc),
            ]
            for pc in pcs
        ],
        left=1,
    )
    print("\nwaits: cycles in which no warp could issue, because of this instruction")
    return 0


def times_command(args: argparse.Namespace) -> int:
    trace = Trace(args.trace, args.program, args.target)
    times = Times(trace.program)
    follow(trace, times)
    cycles, whole = times.cycles or 1, times.warp_cycles or 1
    print(f"{args.trace}: {trace.outcome()}, measured on the RTL")
    print(f"{times.cycles} cycles, {times.beats / cycles:.0%} of them with a beat")
    totals = [sum(found.parts[name] for found in times.at.values()) for name in WARP_PARTS]
    parts = [f"{name} {n / whole:.0%}" for name, n in zip(WARP_PARTS, totals, strict=True)]
    print(f"Time of the warps: {', '.join(parts)}")
    if trace.counters:
        print(f"Counters of the hardware: {counters.describe(counters.Counts(**trace.counters))}")
    print()
    pcs = sorted(times.at)
    if args.top:
        pcs = sorted(pcs, key=lambda pc: -times.at[pc].warp_cycles)[: args.top]
    names = [*WARP_PARTS, *(name for name, *_ in MEMORY_PARTS)]
    rows = []
    for pc in pcs:
        found = times.at[pc]
        means = [
            number(found.parts[name] / found.count, ".1f") if name in found.parts else None
            for name in names
        ]
        shares = [number(found.beats / cycles, ".1%"), number(found.warp_cycles / whole, ".1%")]
        rows.append([pc, found.count, *shares, *means, trace.program.text(pc)])
    print_table(["pc", "count", "beats", "warps", *names, "instruction"], rows, left=1)
    print("\nbeats: share of the cycles of the core. warps: share of the time of all warps.")
    print("The rest are mean cycles of one execution. The first three begin at the first beat of")
    print("the instruction before. fetch: until it is in the scoreboard, after a branch, a barrier")
    print("or a full scoreboard. blocked: until earlier results are there. queued: behind other")
    print("warps, or behind too many memory instructions.")
    print("enters: until the memory unit takes it. memory: in there. writes: until it can write.")
    return 0


def share(part: int, whole: int) -> str | None:
    return f"{part / whole:.0%}" if whole else None


def print_stream(trace: Trace, accesses: list[Access], limit: int) -> None:
    """The accesses of one warp, one line each."""
    rows = []
    for a in accesses[:limit]:
        lanes = sorted(a.addresses, key=lambda lane: lane or 0)
        first = a.addresses[lanes[0]]
        steps = " ".join(f"{a.addresses[lane] - first:+d}" for lane in lanes[1:])
        regular = a.pattern in ("scalar", "uniform", "one lane", "consecutive")
        found = "" if a.op != "LD" else f"{a.hits}/{a.lines}"
        place = [a.seq, a.pc, a.space, a.op, a.pattern, f"{first:#x}", a.lines, found]
        rows.append([*place, "" if regular else steps])
    header = ["seq", "pc", "space", "op", "pattern", "address", "lines", "hits", "other lanes"]
    print_table(header, rows, left=1)
    if len(accesses) > limit:
        print(f"... {len(accesses) - limit} more; raise --limit to see them")


def memory_command(args: argparse.Namespace) -> int:
    trace = Trace(args.trace, args.program, args.target)
    analysis = MemoryAnalysis(trace.program)
    total = 0
    for record in trace:
        total += 1
        analysis.add(record)
    chosen = [
        a
        for a in analysis.accesses
        if (args.space is None or a.space == args.space)
        and (args.op is None or a.op == args.op)
        and (not args.pattern or a.pattern in args.pattern)
        and matches_warp(a.key, args)
    ]
    target = trace.program.target
    print(f"{args.trace} on {target.name}: {trace.outcome()}")
    print(f"{len(chosen)} of {len(analysis.accesses)} GLOB and CONST accesses selected\n")
    if not chosen:
        return 0
    if args.warp and len(args.warp) == 3:
        print_stream(trace, chosen, args.limit)
        return 0

    def cells(group, op: str) -> list:
        loads = op == "LD"
        return [
            group.count,
            number(group.count / total, ".1%"),
            len(group.addresses),
            number(group.lines / group.count),
            share(group.hits, group.lines) if loads else None,
            share(group.refetched, group.lines) if op != "ST" else None,
            share(group.read_only, group.count) if loads else None,
        ]

    columns = ["count", "steps", "addresses", "lines", "hits", "refetched", "read-only"]
    kinds = analysis.groups(chosen, lambda a: (a.space, a.op, a.pattern))
    order = sorted(kinds, key=lambda k: (k[0], k[1], PATTERNS.index(k[2])))
    rows = [[*kind, *cells(kinds[kind], kind[1])] for kind in order]
    print_table(["space", "op", "pattern", *columns], rows)
    loads = [a for a in chosen if a.space == "glob" and a.op == "LD"]
    single = [kinds[k] for k in kinds if k[:2] == ("glob", "LD") and k[2] in PATTERNS[:2]]
    if count := sum(group.count for group in single):
        movable = sum(group.read_only for group in single)
        print(f"\n{count} of {len(loads)} GLOB loads fetch one value for the whole warp.")
        print(f"{movable} of them read data that this launch never writes, so CONST could hold it.")
    print()
    steps = analysis.strides(chosen)
    rows = []
    for pc, group in sorted(analysis.groups(chosen, lambda a: a.pc).items()):
        step = f"{steps[pc][0]:+d} ({steps[pc][1]:.0%})" if pc in steps else None
        kind = group.patterns.most_common(1)[0][0]
        op = trace.program.instr(pc).name
        rows.append([pc, *cells(group, op), step, kind, trace.program.text(pc)])
    print_table(["pc", *columns, "step", "pattern", "instruction"], rows, left=2)
    print("\nstep: how far a warp usually moves between two executions of the instruction")
    print("refetched: lines that their place in the cache had lost just before (thrashing)")
    pcs = {a.pc for a in chosen}
    turns = [(pair, n) for pair, n in analysis.turns.most_common() if pair[0] in pcs]
    if turns:
        print("\nLines that were fetched again, and what had replaced them:\n")
        text = trace.program.text
        rows = [[n, pc, text(pc), other, text(other)] for (pc, other), n in turns[:TURNS]]
        print_table(["lines", "pc", "loads", "pc", "had replaced it"], rows, left=0)
    return 0


def print_warp(analysis: WarpAnalysis, warp: WarpHistory, limit: int) -> None:
    """The EXEC timeline of one warp."""
    print(
        f"{warp_name(warp.key)}: {warp.instructions} instructions, "
        f"{analysis.utilization(warp):.1%} lane utilization, {len(warp.phases)} barriers"
    )
    print("EXEC over time, lane 0 on the left:\n")
    size = analysis.program.target.warp_size
    print_table(
        ["seq", "instructions", "pc", "exec"],
        [
            [s.first, s.count, f"{s.low_pc}-{s.high_pc}", lanes_text(s.exec, size)]
            for s in warp.segments[:limit]
        ],
        left=1,
    )
    if len(warp.segments) > limit:
        print(f"... {len(warp.segments) - limit} more; raise --limit to see them")


def warps_command(args: argparse.Namespace) -> int:
    trace = Trace(args.trace, args.program, args.target)
    analysis = WarpAnalysis(trace.program)
    follow(trace, analysis)
    warps = list(analysis.warps.values())
    if args.warp:
        chosen = [w for w in warps if matches_warp(w.key, args)]
        if not chosen:
            raise TraceError("no such warp in this trace")
        for n, warp in enumerate(chosen):
            print("\n" * (n > 0), end="")
            print_warp(analysis, warp, args.limit)
        return 0

    print(f"{args.trace} on {trace.program.target.name}: {trace.outcome()}")
    if not warps:
        return 0
    counts = [w.instructions for w in warps]
    paths = analysis.paths()
    print(
        f"{len(warps)} warps with {min(counts)} to {max(counts)} instructions, "
        f"median {median(counts):g}"
    )
    print(f"{len(paths)} different paths; {max(paths.values())} warps took the most common one")

    lost = sum(w.lost for w in warps)
    lanes = sum(w.vector for w in warps) * trace.program.target.warp_size
    print(f"{lost} of {lanes} lanes lost to divergence\n")
    if lost:
        print("Instructions that switched the lost lanes off:\n")
        print_table(
            ["pc", "lost lanes", "share", "instruction"],
            [
                [pc, n, f"{n / lost:.1%}", trace.program.text(pc)]
                for pc, n in analysis.lost_after.most_common(args.limit)
            ],
            left=1,
        )
        print()
    if waits := analysis.barrier_waits():
        print("Barriers. Idle: instructions by which warps fall short of the longest one:\n")
        print_table(
            ["barrier", "issued before", "idle", "share"],
            [
                [n, issued, idle, f"{idle / (issued + idle):.1%}"]
                for n, (issued, idle) in enumerate(waits[: args.limit], 1)
            ],
        )
        print()
    print("Warps that lost the most lanes:\n")
    print_table(
        ["instructions", "lanes used", "lost lanes", "EXEC changes", "warp"],
        [
            [
                w.instructions,
                f"{analysis.utilization(w):.1%}",
                w.lost,
                len(w.segments) - 1,
                warp_name(w.key),
            ]
            for w in sorted(warps, key=lambda w: (-w.lost, w.key))[: args.limit]
        ],
        left=1,
    )
    return 0


def matches_warp(key: tuple[int, int, int, int], args: argparse.Namespace) -> bool:
    _, y, x, warp = key
    return args.warp is None or (x, y, warp)[: len(args.warp)] == args.warp


def matches(record: dict, args: argparse.Namespace) -> bool:
    if not matches_warp(warp_key(record), args):
        return False
    for bounds, name in ((args.pc, "pc"), (args.seq, "issue_seq_id")):
        if bounds and not bounds[0] <= record[name] <= bounds[1]:
            return False
    if args.writes and args.writes not in {n.partition(".")[0] for n in record["rd_writes"]}:
        return False
    if args.space and all(op["space"] != args.space for op in record["mem_ops"]):
        return False
    if args.addr is not None:
        end = args.addr + args.bytes
        spans = [(op["addr"], op["addr"] + op["size"]) for op in record["mem_ops"]]
        return any(low < end and args.addr < high for low, high in spans)
    return True


def record_lines(trace: Trace, record: dict, type_: str | None = None) -> list[str]:
    """One instruction, what it wrote and the memory it touched."""
    program = trace.program
    instr = program.instr(record["pc"])
    result = type_ or (program.result_type(instr) if instr else None)
    lines = [
        f"{warp_name(warp_key(record))} seq {record['issue_seq_id']} pc {record['pc']} "
        f"exec {lanes_text(record['exec_mask'], program.target.warp_size)}  "
        f"{program.text(record['pc'])}"
    ]
    for name, value in record["rd_writes"].items():
        if name == "exec":
            text = lanes_text(value, program.target.warp_size)
        else:
            values = value if isinstance(value, list) else [value]
            text = " ".join(program.format(v, result) for v in values)
        lines.append(f"    {name} = {text}")
    by_kind: dict[tuple[str, str], list[str]] = {}
    for op in record["mem_ops"]:
        lane = "" if op["lane"] is None else f"{op['lane']}:"
        shown = type_ or (result if op["op"] == "LD" else None)
        text = f"{lane}[{op['addr']:#x}]={program.format(op['data'], shown)}"
        by_kind.setdefault((op["op"], op["space"]), []).append(text)
    lines += [f"    {op} {space} {' '.join(texts)}" for (op, space), texts in by_kind.items()]
    return lines


def show_command(args: argparse.Namespace) -> int:
    trace = Trace(args.trace, args.program, args.target)
    if args.fault:
        for _ in trace:  # the last line names the warp
            pass
        if trace.faulting is None:
            raise TraceError("the run did not fault")
        group, warp = trace.faulting
        args.warp = (*group, warp)
    last: deque[dict] = deque(maxlen=args.tail)
    shown = found = 0
    for record in trace:
        if not matches(record, args):
            continue
        found += 1
        if args.tail:
            last.append(record)
        elif shown < args.limit:
            shown += 1
            print("\n".join(record_lines(trace, record, args.type)))
    for record in last if args.tail else ():
        shown += 1
        print("\n".join(record_lines(trace, record, args.type)))
    hint = "" if args.tail or shown == found else "; raise --limit to see more"
    print(f"\n{shown} of {found} matching instructions{hint}. Run: {trace.outcome()}")
    return 0


def state_command(args: argparse.Namespace) -> int:
    trace = Trace(args.trace, args.program, args.target)
    if len(args.warp) != 3:
        raise TraceError("state needs a single warp, such as -w 0/0/1")
    state = WarpState(trace.program)
    for record in trace:
        if matches_warp(warp_key(record), args) and (
            args.seq is None or record["issue_seq_id"] <= args.seq
        ):
            state.add(record)
    if state.last is None:
        raise TraceError("no such warp in this trace")
    if args.seq is not None and state.last["issue_seq_id"] < args.seq:
        raise TraceError(f"this warp has only {state.last['issue_seq_id'] + 1} instructions")
    print("State after this instruction:")
    print(record_lines(trace, state.last)[0])
    print(f"exec = {lanes_text(state.exec, trace.program.target.warp_size)}\n")
    rows = []
    for name in state.names():
        register = state.registers[name]
        type_ = "pred" if name[0] == "p" else args.type or register.type or "bits"
        rows.append([name, type_, register.pc, " ".join(state.values(name, args.type))])
    print_table(["register", "type", "written at", "value per lane"], rows, left=1)
    return 0


def diff_command(args: argparse.Namespace) -> int:
    a = Trace(args.trace, args.program, args.target)
    b = Trace(args.other, args.program, args.target, fallback=a)
    if a.program.words != b.program.words:
        print("note: the traces come from different programs")
    differences, warps = compare(a, b)
    ends = (a.outcome(), b.outcome())
    unknown = "incomplete" in (a.end, b.end)
    if unknown:
        print("note: a trace has no end line, so only the instructions are compared")
    elif ends[0] != ends[1]:
        print(f"note: the runs ended differently\n  a: {ends[0]}\n  b: {ends[1]}")
    if not differences:
        print(f"the same for all {warps} warps")
        return int(not unknown and ends[0] != ends[1])

    print(f"{len(differences)} of {warps} warps differ")
    for d in differences[: args.limit]:
        print(f"\n{warp_name(d.key)}: {d.position} instructions agree, then", end=" ")
        print("one trace ends" if d.fields == ["missing"] else f"{', '.join(d.fields)} differ")
        for record in d.before:
            print(f"    {record_lines(a, record)[0]}")
        for side, trace, record in (("a", a, d.a), ("b", b, d.b)):
            lines = record_lines(trace, record) if record else ["(no more instructions)"]
            print("\n".join(f"  {side} {line}" for line in lines))
    if len(differences) > args.limit:
        print(f"\n... {len(differences) - args.limit} more warps; raise --limit to see them")
    return 1


def report_command(args: argparse.Namespace) -> int:
    trace = Trace(args.trace, args.program, args.target)
    path = args.output or args.trace.with_name(args.trace.name.split(".")[0] + ".html")
    write_report(trace, path)
    print(f"saved as {path}")
    if args.open:
        open_page(path)
    return 0


def bounds(text: str) -> tuple[int, int]:
    """Parse N or A-B, both inclusive."""
    first, _, last = text.partition("-")
    return int(first, 0), int(last or first, 0)


def cost_change(text: str) -> tuple[str, float]:
    """Parse NAME=VALUE."""
    name, _, text = text.partition("=")
    value = float(text) if "." in text else int(text)
    if value < 0:
        raise ValueError
    return name, value


def warp_id(text: str) -> tuple[int, ...]:
    """Parse X/Y or X/Y/N."""
    parts = tuple(int(part) for part in text.split("/"))
    if len(parts) not in (2, 3):
        raise ValueError
    return parts


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="just trace",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.set_defaults(run=list_command)
    commands = parser.add_subparsers(metavar="COMMAND")
    commands.add_parser("list", help="List the recorded traces (default)")

    def command(name: str, run, text: str, limit: int | None = None) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(run=run)
        if name == "diff":
            sub.add_argument("trace", help="path or name")
            sub.add_argument("other")
        else:
            sub.add_argument("trace", nargs="?", help="path or name; default: the newest")
        sub.add_argument("--program", type=Path, help=".hex file, if the trace has no header")
        sub.add_argument("--target", choices=load_targets(), help="default: that of the trace")
        if limit:
            sub.add_argument("-n", "--limit", type=int, default=limit, help=f"default: {limit}")
        return sub

    def select_warp(sub: argparse.ArgumentParser, required: bool = False) -> None:
        sub.add_argument(
            "-w",
            "--warp",
            type=warp_id,
            metavar="X/Y/N",
            required=required,
            help="warp N of workgroup (X, Y)" + ("" if required else "; X/Y selects all its warps"),
        )

    types = [*load().type_tables["types"], *(f"q{n}" for n in range(1, 32))]
    sub = command("profile", profile_command, "Totals and an annotated listing of the program")
    sub.add_argument("--top", type=int, help="only the N most executed instructions")
    sub = command("cost", cost_command, "Estimated cycles, and what the core waits for")
    sub.add_argument("--profile", choices=load_costs(), help="default: that of the trace")
    sub.add_argument("--compare", action="store_true", help="estimate with every profile")
    sub.add_argument("--top", type=int, help="only the N most expensive instructions")
    sub.add_argument(
        "--set",
        type=cost_change,
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="replace a cost of spec/costs.yaml, such as slots=8",
    )
    sub = command(
        "times", times_command, "Where instructions waited, in a trace of `just rtl-trace`"
    )
    sub.add_argument("--top", type=int, help="only the N instructions with the most cycles")
    sub = command("memory", memory_command, "GLOB and CONST accesses: patterns, lines, hits", 100)
    select_warp(sub)
    sub.add_argument("--space", choices=("glob", "const"))
    sub.add_argument("--op", choices=("LD", "ST", "ATOM_ADD"))
    sub.add_argument("--pattern", choices=PATTERNS, action="append", help="may be repeated")
    sub = command("warps", warps_command, "Divergence, barriers and paths of all warps or one", 20)
    select_warp(sub)
    sub = command("show", show_command, "List instructions with the values they wrote", 100)
    select_warp(sub)
    sub.add_argument("--pc", type=bounds, metavar="N|A-B")
    sub.add_argument("--seq", type=bounds, metavar="N|A-B", help="issue_seq_id")
    sub.add_argument("--writes", metavar="REG", help="only writes to v3, s0, p1 or exec")
    sub.add_argument("--space", choices=("glob", "lds", "const"))
    sub.add_argument("--addr", type=lambda text: int(text, 0), help="only accesses to this byte")
    sub.add_argument("--bytes", type=int, default=1, help="size of the range at --addr")
    sub.add_argument(
        "--type",
        choices=types,
        metavar="TYPE",
        help="show all values as u32, i32, f16, or q16: with 16 fraction bits",
    )
    sub.add_argument("--fault", action="store_true", help="only the warp that faulted")
    sub.add_argument("--tail", type=int, metavar="N", help="only the last N matches")
    sub = command("state", state_command, "Registers of a warp after one of its instructions")
    select_warp(sub, required=True)
    sub.add_argument("--seq", type=int, help="issue_seq_id; default: the last instruction")
    sub.add_argument("--type", choices=types, metavar="TYPE", help="the same for all registers")
    command("diff", diff_command, "Compare two traces, ignoring how warps interleave", 3)
    sub = command("report", report_command, "Write an HTML page with charts")
    sub.add_argument("-o", "--output", type=Path, help="default: next to the trace")
    sub.add_argument("--open", action="store_true", help="open it in the browser")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Returns 1 if `diff` finds a difference, and 2 if a file cannot be analyzed."""
    args = parse_args(argv)
    try:
        if "trace" in args:
            chosen = args.trace is None
            args.trace = find_trace(args.trace)
            if chosen:
                print(f"newest trace: {trace_label(args.trace)}", file=sys.stderr)
        if "other" in args:
            args.other = find_trace(args.other)
        return args.run(args)
    except (TraceError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
