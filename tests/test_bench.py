"""The HTML page about all kernels, and the occupancy that it shows (SIM-014)."""

import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from test_cost import fixed
from test_trace import BASE, record_run

from programs.catalogue import NAMES
from sim.isa import load
from tools import bench, measure
from tools.bench import FIELDS, STATE_OF, STATES, Detail, Occupancy
from tools.page import markdown_table
from tools.trace.cost import CAUSES, CostAnalysis, load_costs
from tools.trace.listing import GROUPS
from tools.trace.memory import MemoryAnalysis, address_map
from tools.trace.reader import Trace
from tools.usage import KNOWN, Usage, legal_features, ratio_rows

LOOP = f"""
    MOVI s0, {BASE}
    SHL.u32 v0, sr_tid_x, c_two
    MOVI v1, 0
    SAVEXEC s1, p0
.loop:
    LD.b32.glob v2, [s0 + v0 + 0]
    ADD.u32 v2, v2, c_one
    ATOM_ADD.u32.glob sr_zero, [s0 + v0 + 64], v2
    CMP.u32.lt p1, v1, sr_lane_id
    ADD.u32 v1, v1, c_one
    SAVEXEC s2, p1, .done
    BRA .loop
.done:
    SETEXEC s1
    BAR
    EXIT
"""


def analyze(tmp_path, source, **options):
    path = tmp_path / "run.jsonl"
    record_run(path, source, **options)
    trace = Trace(path)
    analysis = CostAnalysis(trace.program, fixed(), trace.header["kernel"])
    for record in trace:
        analysis.add(record)
    return trace, analysis


def occupancy(estimate, columns, first=0, cycles=None):
    found = Occupancy(cycles or estimate.cycles, columns)
    for issue in estimate.schedule:
        found.add(issue, "math", first)
    return found


def test_a_schedule_by_hand(tmp_path):
    """The warps start at 19 and 20. The barrier opens 13 cycles after the second BAR."""
    _, analysis = analyze(tmp_path, "BAR\nEXIT", block=(16, 1))
    estimate = analysis.estimate(schedule=True)
    times = [(i.row, i.pc, i.since, i.ready, i.why, i.start, i.end) for i in estimate.schedule]
    assert times == [
        (0, 0, 19, 29, "launch", 29, 30),
        (1, 0, 20, 30, "launch", 30, 31),
        (0, 1, 30, 44, "barrier", 44, 45),
        (1, 1, 31, 45, "barrier", 45, 46),
    ]
    found = occupancy(estimate, 57)
    assert found.width == 1 and estimate.cycles == 57
    assert +found.states == {"issuing": 4, "barrier": 28, "control": 20}
    assert found.causes == {"barrier": 28, "launch": 20}
    assert [n for n, column in enumerate(found.pipeline) if sum(column)] == [29, 30, 44, 45]
    state = {place: list(STATES)[cell[0].index(1)] for place, cell in found.warps.items()}
    assert [state.get((0, n)) for n in (18, 19, 29, 30, 43, 44, 45)] == [
        None, "control", "issuing", "barrier", "barrier", "issuing", None,
    ]  # fmt: skip


def test_a_warp_that_waits_for_its_turn(tmp_path):
    """MOVI of warp 0 and 1 are ready at 29 and 30, but each takes 4 beats."""
    _, analysis = analyze(tmp_path, "MOVI v0, 1\nEXIT", block=(16, 1))
    first, second, *_ = analysis.estimate(schedule=True).schedule
    assert (first.ready, first.start, first.end) == (29, 29, 33)
    assert (second.ready, second.start, second.end) == (30, 33, 37)


@pytest.mark.parametrize("columns", [1, 7, 300, 10_000])
def test_occupancy_adds_up(tmp_path, columns):
    """20 workgroups of 1 warp, so that places are used again."""
    _, analysis = analyze(tmp_path, LOOP, grid=(20, 1))
    estimate = analysis.estimate(schedule=True)
    assert analysis.estimate() == replace(estimate, schedule=[])
    found = occupancy(estimate, columns)
    assert len(found.pipeline) <= columns
    assert sum(map(sum, found.pipeline)) == estimate.busy == found.states["issuing"]
    assert max(map(sum, found.pipeline)) <= found.width
    assert found.causes.total() == sum(found.states[s] for s in set(STATE_OF.values()))

    # What a warp does fills its time from launch to EXIT, without gaps or overlaps.
    warps = {}
    for issue in estimate.schedule:
        warps.setdefault(issue.key, []).append(issue)
    for issues in warps.values():
        assert all(a.end == b.since for a, b in zip(issues, issues[1:], strict=False))
        assert all(i.since <= i.start < i.end and i.ready <= i.start for i in issues)
    assert found.states.total() == sum(w[-1].end - w[0].since for w in warps.values())
    drawn = Counter()
    for (row, _), (cycles, _) in found.warps.items():
        assert sum(cycles) <= found.width and row < 8
        drawn.update(dict(zip(STATES, cycles, strict=True)))
    assert +drawn == +found.states

    # Gaps in the pipeline are the waits of the estimate.
    gaps, end = Counter(), 0
    for issue in estimate.schedule:
        gaps[issue.why] += issue.start - end
        end = issue.end
    gaps["launch"] += estimate.cycles - end  # until the launch is over
    assert +gaps == estimate.waits
    moves = [i.bus for i in estimate.schedule if i.bus[1]]
    assert all(a[1] <= b[0] for a, b in zip(moves, moves[1:], strict=False))  # one at a time
    bus = sum(i.bus[1] - i.bus[0] for i in estimate.schedule if i.bus[1] <= estimate.cycles)
    assert sum(found.bus) >= bus > 0


def test_launches_follow_each_other(tmp_path):
    _, analysis = analyze(tmp_path, "BAR\nEXIT", block=(16, 1))
    estimate = analysis.estimate(schedule=True)
    found = occupancy(estimate, 100, first=43, cycles=100)
    busy = [n for n, column in enumerate(found.pipeline) if sum(column)]
    assert busy == [43 + 29, 43 + 30, 43 + 44, 43 + 45]
    assert min(column for _, column in found.warps) == 43 + 19


def test_launches_are_added_up(tmp_path):
    source = f"MOVI s0, {BASE}\n" + "LD.b32.glob s1, [s0 + sr_zero + 0]\n" * 3 + "EXIT"
    detail = Detail()
    for _ in range(2):
        detail.add(*analyze(tmp_path, source))
    data = detail.data()
    # Each launch starts with an empty L1: one miss and two hits.
    assert data["memory"]["kinds"] == [["glob", "LD", "scalar", 6, 1, 6, 4, 0, 6]]
    assert data["starts"] == [0, data["cycles"] // 2] and data["instructions"] == 10
    assert [row[0] for row in data["spent"]].count(1) == 1


def test_mean_ratio():
    first, second, *others = load_costs()
    rest = dict.fromkeys(others)
    kernels = [
        Usage("a", times={first: 10, second: 5, **rest}),
        Usage("b", times={first: 4, second: 8, **rest}),
    ]
    rows = ratio_rows(kernels)
    assert [row[:3] for row in rows] == [[1, 0.5, None], [1, 2, None], [1, 1.25, None]]


def test_states_cover_every_cause():
    assert set(STATE_OF) == CAUSES - {"l1_hit"}  # a hit counts as `memory`
    assert set(STATE_OF) == set(measure.KIND_OF)
    page = (Path(bench.__file__).with_name("bench.html")).read_text(encoding="utf-8")
    states = re.search(r"const STATE = \{(.*?)\n\};", page, re.S)[1]
    causes = re.search(r"const CAUSE = \{(.*?)\};", page, re.S)[1]
    assert re.findall(r"(\w+): \[", states) == list(STATES)
    assert set(re.findall(r"(\w+): \"", causes)) == set(STATE_OF)


def test_every_kernel_is_explained():
    """In a sentence or two, and without the jargon of the source comments."""
    texts = {NAMES[name].name: NAMES[name].about for name in KNOWN}
    assert len(set(texts.values())) == len(texts) == 24
    assert all(NAMES[name].kind != "motion" for name in (*KNOWN, *measure.KNOWN))  # have no `run`
    for name, text in texts.items():
        assert text.endswith(".") and 40 <= len(text) <= 200, name


def test_every_feature_group_has_a_view():
    page = (Path(bench.__file__).with_name("bench.html")).read_text(encoding="utf-8")
    views = re.search(r"const VIEWS = \{(.*?)\};", page, re.S)[1]
    names = [a or b for a, b in re.findall(r'(?:"([\w-]+)"|(\w+)): "', views)]
    isa = load()
    features = legal_features(isa)
    assert set(names) == {group for group, _ in features}
    by_op = [name.split(".")[0] for group, name in features if group in ("op", "type", "sub-op")]
    assert set(by_op) == set(isa.by_name)  # so that the filter by kind finds them


def test_address_map(tmp_path):
    """Two launches: the first loads two lines, the second stores to one of them."""
    launches = []
    for n, last in enumerate(["LD.b32.glob s1, [s0 + sr_zero + 96]", "NOP"]):
        op = "ST.b32.glob [s0 + sr_zero + 0], c_one" if n else "LD.b32.glob s1, [s0 + sr_zero + 0]"
        trace, _ = analyze(tmp_path, f"MOVI s0, {BASE}\n{op}\n{last}\nEXIT")
        launches.append(MemoryAnalysis(trace.program))
        for record in trace:
            launches[-1].add(record)
    found = address_map(launches, columns=8)
    assert found["spans"] == [[BASE, BASE + 31], [BASE + 96, BASE + 127]]
    assert sorted(found["cells"]) == [[0, 1, 1, 0], [0, 5, 0, 1], [1, 2, 1, 0]]
    assert address_map(launches, columns=8, rows=1)["spans"] == [[BASE, BASE + 127]]
    empty = MemoryAnalysis(launches[0].program)
    empty.records = 1
    assert address_map([empty])["cells"] == []


def test_bench_page(tmp_path, capsys):
    path = tmp_path / "new" / "bench.html"
    assert bench.main(["--kernels", "bfs", "gradient_blocks", "-o", str(path)]) == 0
    assert capsys.readouterr().out.count("saved as") == 3
    data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    page = path.read_text(encoding="utf-8")
    assert json.loads(re.search(r'id="data">(.*?)</script>', page, re.S)[1]) == data
    assert "http" not in page and "PAGE_" not in page  # it works offline

    bfs, gradient = data["kernels"]
    assert (bfs["name"], gradient["name"]) == ("bfs", "gradient_blocks")
    assert len(bfs["starts"]) > 1 and gradient["starts"] == [0]
    for kernel in data["kernels"]:
        assert sum(map(sum, kernel["pipeline"])) == kernel["busy"]
        assert kernel["busy"] + sum(kernel["idle"].values()) == kernel["cycles"]
        assert sum(kernel["groups"]) == pytest.approx(1)
        assert len(kernel["pipeline"][0]) == len(GROUPS)
        assert kernel["spent"] == sorted(kernel["spent"], key=lambda row: -row[3] - row[4])
    # The programs of all launches of bfs are the same, so each instruction appears once.
    assert len({pc for pc, *_ in bfs["spent"]}) == len(bfs["spent"])
    for kernel in data["kernels"]:
        assert kernel["about"] == NAMES[kernel["name"]].about
        assert f"- {kernel['name']}: {kernel['about']}" in path.with_suffix(".md").read_text(
            "utf-8"
        )

    assert data["fields"] == FIELDS and "32 x 32" in page
    for name in FIELDS:  # the description of the data matches the data
        value = data
        for part in name.replace("[]", ".0").split("."):
            value = value[int(part)] if part.isdigit() else value[part]
    text = path.with_suffix(".md").read_text(encoding="utf-8")
    assert "estimates for the cost profile ecp5_85f" in text
    assert re.search(rf"^\| bfs \| {bfs['cycles']} \|", text, re.M)
    assert "- op: " in text and "PLOG" in text


def test_every_table_row_has_all_columns(tmp_path):
    path = tmp_path / "x.html"
    bench.main(["--kernels", "scan_shuffle", "-o", str(path)])
    width = None
    for line in path.with_suffix(".md").read_text(encoding="utf-8").splitlines():
        cells = len(re.findall(r"(?<!\\)\|", line)) if line.startswith("|") else None
        assert width is None or cells in (None, width), line
        if width is None and cells:
            names = line.split("|")[1:-1]
            assert len(set(names)) == len(names), line
        width = cells


def test_markdown_table():
    assert markdown_table(["a", "b"], [[1, None], ["x|y", 0]]) == (
        "| a | b |\n| --- | --- |\n| 1 |  |\n| x\\|y | 0 |\n"
    )
