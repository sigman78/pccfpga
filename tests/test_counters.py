"""The performance counters of the shader unit: their list, their values, and the tools for them."""

import re
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest
from test_shader import needs_tools

import stress
from shader import counters
from shader.counters import BEATS, COUNT, EVENTS, FIRST, KINDS, STATES, parse
from shader.gallery import SHADERS
from shader.unit import Register, load_kernel
from sim.asm import parse as assemble
from sim.core import KernelDescriptor
from tb import cosim, shader_sim, unit_run
from tools import bench, measure, rtl_trace
from tools.trace import clock, report
from tools.trace.reader import Trace
from tools.trace.report import report_data, summary
from tools.trace.times import Times

RTL = Path(__file__).resolve().parent.parent / "rtl"


def example(**changes: int) -> counters.Counts:
    """10 cycles of each kind, and the wait for the memory unit in 3 of the states."""
    words = dict.fromkeys((*KINDS, *STATES, *EVENTS), 0) | dict.fromkeys(KINDS, 10)
    words |= {"stages": 10, "atomic": 15, "line": 5} | changes
    return parse(list(words.values()), 10 * len(KINDS))


def test_the_lists_are_those_of_the_hardware():
    text = (RTL / "core_pkg.sv").read_text(encoding="utf-8")
    bodies = {
        name: body for body, name in re.findall(r"typedef enum [^{]*{(.*?)} (\w+);", text, re.S)
    }

    def names(enum: str) -> list[str]:
        return re.findall(r"^\s*([A-Z]+_\w+)", bodies[enum], re.M)

    assert [n.removeprefix("CYCLE_").lower() for n in names("cycle_e")] == list(KINDS)
    states = [n.removeprefix("ACCESS_").lower() for n in names("access_state_e")]
    assert [{"write": "gap"}.get(name, name) for name in states] == list(STATES)
    unit = (RTL / "shader" / "perf_counters.sv").read_text(encoding="utf-8")
    [events] = re.findall(r"assign counted = {(.*?)}", unit, re.S)
    found = re.findall(r"events\.(\w+)", events)[::-1]
    assert [name.rstrip("s") for name in EVENTS] == [name.rstrip("s") for name in found]
    assert f"EVENTS = {len(EVENTS)};" in unit and f"FIRST = {FIRST}\n" in unit
    numbers = {*Register} & {*range(FIRST, FIRST + COUNT)}
    assert not numbers and FIRST + COUNT <= Register.CORE < 64


def test_every_cycle_has_one_kind():
    counts = example()
    assert counts.busy == pytest.approx(len(BEATS) / len(KINDS))
    assert sum(counts.share(*kinds) for kinds in counters.GROUPS.values()) == pytest.approx(1)
    assert sorted(k for kinds in counters.GROUPS.values() for k in kinds) == sorted(KINDS)
    with pytest.raises(ValueError, match="171 cycles, but the launch took 170"):
        example(integer=11)
    with pytest.raises(ValueError, match="31 idle cycles, but there are 30"):
        example(line=6)
    with pytest.raises(ValueError, match="33 counters"):
        parse([0] * 33, 0)
    with pytest.raises(ValueError, match="no performance counters"):
        parse([0] * COUNT, 100)  # just bitstream --no-counters


def test_sums_and_words():
    counts = example()
    both = counters.add([counts, counts])
    assert both.cycles == 2 * counts.cycles and both.kinds["slots"] == 20
    assert both.share("atomic") == counts.share("atomic")
    assert counters.limit(counts) == "memory 18%, atomic 9%"
    assert "beats 41%" in counters.describe(counts)
    lanes = parse([100, *[0] * (COUNT - 1)], 100)
    assert counters.limit(lanes) == "the lanes"
    assert counters.describe(lanes) == "beats 100%, nothing else"

    words = {"stages": 0, "atomic": 0, "line": 30, "lines": 10}
    unknown = parse(
        [*example(**words).kinds.values(), *[0] * 5, 30, 0, 0, *[0] * len(EVENTS)], 170, False
    )
    assert unknown.refetched is None and "lost" not in counters.describe(unknown)
    assert counters.limit(example(**words, refetched=3)) == "memory 18%, line 18%"
    full = example(**words, refetched=9)
    assert counters.limit(full) == "memory 18%, line 18%, refetched 90%"
    assert "just lost 90% of the lines" in counters.describe(full)


@needs_tools
def test_counters_are_those_of_the_probes(monkeypatch):
    """The probes write what they see in each cycle, and the counters must have the same sums."""
    launches = []
    run = unit_run.run

    def keep(*args, **options):
        launches.append(run(*args, **options))
        return launches[-1]

    monkeypatch.setattr(unit_run, "run", keep)
    shader_sim.build(*unit_run.UNIT)
    for name in ("bfs", "scan_shuffle"):
        rtl_trace.record(name, rtl_trace.Setup(), Path("build") / "trace" / "counters")
    assert len(launches) == 6
    for launch in launches:
        counts, limits, end = launch.counts, launch.limits, launch.cycles + 1
        beats = holds = 0
        waits = dict.fromkeys(cosim.UNIT_STATES, 0)
        stops = [*(state.cycle for state in launch.states[1:]), end]
        for state, stop in zip(launch.states, stops, strict=True):
            cycles = stop - max(state.cycle, 1)
            beats += state.beat * cycles
            holds += (state.hold and not state.beat) * cycles
            waits[cosim.UNIT_STATES[state.unit]] += cycles
        assert beats == sum(counts.kinds[name] for name in BEATS)
        # A few cycles from the end of `hold` to the first beat count as well.
        assert holds <= counts.kinds["write"] <= 1.5 * holds + 8
        assert counts.states["atomic"] <= waits["adding"]
        assert counts.states["line"] <= waits["arriving"]
        assert counts.states["load"] + counts.states["store"] <= waits["serving"]
        assert counts.events["instructions"] == len(launch.times)
        assert counts.events["writes"] == limits["write_requests"]
        assert counts.events["lines"] * 8 == limits["read_requests"]
        assert counts.events["bus_busy"] == limits["bus"]


@needs_tools
def test_each_launch_starts_from_zero(tmp_path):
    """After a long launch comes a very short one, and then the first one again."""
    kernel = KernelDescriptor((8, 1), 1)
    short = [("write", *write) for write in load_kernel(assemble("EXIT").words(), kernel)]
    image = [("load", SHADERS["gradient"]), ("image",), ("counts",), ("counts",)]
    result = shader_sim.run([*image, *short, ("launch",), ("counts",), *image], tmp_path)
    assert not result.error, result.error  # it also compares the sums with the cycles
    long, same, exits, *_, last = result.counts
    assert long == same
    assert all(long.events[n] == last.events[n] for n in EVENTS if n != "bus_busy")
    assert exits.events == dict.fromkeys(EVENTS, 0) | {"instructions": 1, "scalar": 1}
    assert exits.kinds["control"] == 1 and exits.cycles < 250 < long.cycles


@needs_tools
def test_a_trace_has_the_counters(tmp_path):
    shader_sim.build(*unit_run.UNIT)
    [recorded] = rtl_trace.record("scan_shuffle", rtl_trace.Setup(), tmp_path)
    trace = Trace(recorded.path)
    records = list(trace)
    found = counters.Counts(**trace.counters)
    assert found == recorded.counts
    assert found.cycles == recorded.cycles
    assert found.events["instructions"] == len(records)


@needs_tools
@pytest.mark.parametrize(
    ("lines", "step", "fetched", "refetched"),
    [(3, 2048, 15, 12), (2, 2048, 2, 0), (3, 32, 3, 0), (1, 0, 1, 0)],
)
def test_lines_that_take_turns_in_a_set(lines, step, fetched, refetched, tmp_path):
    """15 loads: of three lines in turns, which is one more than a set can hold, and of fewer."""
    loads = [f"LD.b32.glob s4, [sr_zero + sr_zero + {n % lines * step}]" for n in range(15)]
    words = assemble("\n".join([*loads, "EXIT"])).words()
    steps = [("write", *write) for write in load_kernel(words, KernelDescriptor((8, 1), 1))]
    result = shader_sim.run([*steps, ("launch",), ("counts",)], tmp_path)
    assert not result.error, result.error
    events = result.counts[0].events
    assert events["loads"] == 15
    assert events["lines"] == fetched and events["refetched"] == refetched


@needs_tools
def test_measure(tmp_path, capsys):
    """The counters are the same in each run, and tables show what has changed."""
    path = tmp_path / "before.json"
    assert measure.main(["bfs", "shader-gradient", "--cores", "1", "-o", str(path)]) == 0
    assert "another order of the warps than in the simulator: bfs" in capsys.readouterr().out
    before = measure.load(path)
    [again] = measure.measure_all(["shader-gradient"])
    assert again == before["shader-gradient"]
    counts = again.counts
    slower = replace(
        counts,
        cycles=counts.cycles * 2,
        kinds=counts.kinds | {"slots": counts.kinds["slots"] + counts.cycles},
    )
    [_, row] = measure.estimate_table([again])
    assert row[0] == "shader-gradient" and row[1] == "-1.0%" and row[2] == "87% / 87%"
    [_, row] = measure.changes_table([replace(again, counts=slower, programs="x")], before)
    assert row[3:] == ["+100.0%", "ANOTHER PROGRAM, wait slot +100%"]


def test_table_of_compiled_kernels():
    """Only those that were measured in both ways are in it."""
    assert measure.COMPILED["stress/sobel.pcc"] == "sobel"
    assert set(measure.COMPILED.values()) <= set(measure.ALL)
    assert all((RTL.parent / file).is_file() for file in measure.COMPILED)
    hand = measure.Measured("sobel", "", 1, example(), 200, {}, True)
    faster = replace(hand, name="stress/sobel.pcc", estimate=150)
    alone = replace(hand, name="shader/ball.pcc")
    rows = measure.compiled_table([hand, faster, alone])
    assert rows[1:] == [["stress/sobel.pcc", "170", "170", "+0.0%", "-25.0%"]]


@pytest.mark.parametrize(
    "name", ["shader/none.pcc", "shader/toy.py", "stress/bfs.pcc", "lang/prelude.pcc"]
)
def test_measure_refuses_other_files(name, capsys):
    with pytest.raises(SystemExit):
        measure.main([name])
    assert f"unknown: {name}" in capsys.readouterr().err


@needs_tools
def test_compiled_kernels_are_not_slower_than_by_hand():
    """On the RTL. Their results are checked as well."""
    files = ["examples/matmul.pcc", "stress/sobel.pcc", "shader/plasma.pcc"]
    names = [*files, *(measure.COMPILED[file] for file in files)]
    found = measure.measure_all(names)
    for compiled, hand in zip(found[:3], found[3:], strict=True):
        assert compiled.programs != hand.programs
        assert compiled.counts.cycles < hand.counts.cycles, compiled.name


@needs_tools
@pytest.mark.parametrize("cores", [1, 2])
def test_the_baseline_is_current(cores):
    """The cycles of these programs in simulation are still the same."""
    baseline = measure.load(measure.BASELINE / f"unit-{cores}.json")
    names = ["bfs", "scan_shuffle", "shader-gradient", "stress/histogram.pcc"]
    for found in measure.measure_all(names, cores=cores):
        old = "run `just measure --all`, with --cores 1 and 2 and with --board, and then --page"
        assert found == baseline[found.name], old


@needs_tools
@pytest.mark.parametrize("cores", [1, 2])
def test_what_the_sdram_does(cores):
    """The probe of the SDRAM and the counters of all cores see the same."""
    [bfs, image] = measure.measure_all(["bfs", "shader-gradient"], cores=cores)
    for found in (bfs, image):
        sdram = found.sdram
        parts = ("moving", "refresh", "row", "turn", "idle")
        assert sum(sdram[name] for name in parts) == sdram["all"]
        assert sdram["display"] == 0 and abs(sdram["core"] - sdram["moving"]) <= 16
        assert 0 < sdram["rows"] < sdram["core"]
        assert (sdram["other"] > 0) == (cores == 2)
    # Only the atomic additions of several cores are done outside of them.
    assert (bfs.sdram["same_word"] > 0) == (cores == 2) and image.sdram["same_word"] == 0


def test_page_of_the_baseline(monkeypatch, tmp_path):
    assert set(measure.RUNS) == {file.stem for file in measure.BASELINE.glob("*.json")}
    page = measure.PAGE.read_text(encoding="utf-8")
    monkeypatch.setattr(measure, "PAGE", tmp_path / "page.md")
    before = {name: (measure.BASELINE / f"{name}.json").read_text() for name in measure.RUNS}
    monkeypatch.setattr(measure, "BASELINE", tmp_path)
    measure.write_page(measure.ROOT / "docs" / "targets" / "ecp5" / "baseline")
    assert (tmp_path / "page.md").read_text(encoding="utf-8") == page
    assert before == {name: (tmp_path / f"{name}.json").read_text() for name in measure.RUNS}
    with pytest.raises(ValueError, match="no run of all programs in board-1.json"):
        measure.write_page(tmp_path / "none")


@needs_tools
def test_large_compiled_kernels_run_on_the_rtl():
    """`measure` compares their results with the references."""
    assert not stress.COMPILED_ONLY & set(measure.COMPILED.values())
    found = measure.measure_all(sorted(stress.COMPILED_ONLY))
    assert [m.estimate for m in found] == pytest.approx([m.counts.cycles for m in found], rel=0.03)


@needs_tools
def test_measure_finds_wrong_results():
    shader_sim.build(*unit_run.UNIT)

    def broken(words, kernel, base, image):
        counts, result, sdram = measure.Simulated()(words, kernel, base, image)
        return counts, bytes(len(result)), sdram

    with pytest.raises(RuntimeError, match="is wrong"):
        measure.measure("scan_shuffle", broken)
    with pytest.raises(RuntimeError, match="not that of the simulator"):
        measure.measure("shader-gradient", broken)

    def lazy(words, kernel, base, image):
        counts, result, sdram = measure.Simulated()(words, kernel, base, image)
        return replace(counts, events=counts.events | {"stores": 1}), result, sdram

    with pytest.raises(RuntimeError, match="1 stores, but 864 expected"):
        measure.measure("shader-gradient", lazy)


@needs_tools
def test_bench_shows_measurements(tmp_path):
    path = tmp_path / "bench.html"
    assert bench.main(["--kernels", "scan_shuffle", "--measure", "-o", str(path)]) == 0
    text = path.with_suffix(".md").read_text(encoding="utf-8")
    assert "## Measured" in text and "limited by" in text


@needs_tools
@pytest.mark.parametrize("name", ["scan_shuffle", "histogram", "shader/plasma.pcc"])
def test_the_time_line_of_a_trace(name, tmp_path, monkeypatch):
    """It must agree with the counters, with `just trace times` and with the estimate."""
    shader_sim.build(*unit_run.UNIT)
    recorded = rtl_trace.record(name, rtl_trace.Setup(), tmp_path)[0]
    trace = Trace(recorded.path)
    real = clock.measured(trace)
    profile, _, guess = clock.estimate_of(trace)
    assert real.cycles == recorded.cycles
    assert guess.cycles == rtl_trace.estimate(trace, profile)
    beats = sum(recorded.counts.kinds[kind] for kind in BEATS)
    assert real.states()["issuing"] == guess.states()["issuing"] == beats
    times = Times(trace.program)
    for step in trace:
        times.add(step)
    whole = sum(life.end - life.start for life in real.lives)
    assert whole == sum(real.states().values())
    assert whole == pytest.approx(times.warp_cycles, rel=0.02)  # that ends at the last write
    for found in (real, guess):
        assert max(life.row for life in found.lives) < 8
        spans = [span for life in found.lives for span in life.spans]
        assert len(spans) == recorded.counts.events["instructions"]
        assert all(span.beats > 0 for span in spans)
        assert all(wait.cycles > 0 for span in spans for wait in span.waits)
        # Only one instruction has a beat at any time
        work = []
        for life in found.lives:
            time = life.start
            for span in life.spans:
                time += span.cycles
                work.append((time - span.beats, time))
        work.sort()
        assert all(a[1] <= b[0] for a, b in pairwise(work))
    # The model knows why its warps wait, and the reasons found for the RTL must be about the same
    shares = [
        {s: n / sum(c.values()) for s, n in c.items()} for c in (real.states(), guess.states())
    ]
    for state in clock.STATES:
        assert shares[0].get(state, 0) == pytest.approx(shares[1].get(state, 0), abs=0.08), state
    page = report_data(trace)["clock"]
    assert [run["cycles"] for run in page["runs"]] == [real.cycles, guess.cycles]
    assert page["end"] == max(real.cycles, guess.cycles)
    assert len(page["accesses"]) == sum(
        recorded.counts.events[kind] for kind in ("loads", "stores", "atomics")
    )
    assert "measured on the RTL | estimate" in summary(report_data(trace))
    # A page that would be too large ends early
    monkeypatch.setattr(report, "DETAILED_SPANS", 100)
    short = report_data(trace)["clock"]
    assert (
        0 < short["end"] < page["end"] and short["runs"][0]["states"] == page["runs"][0]["states"]
    )
    assert len(short["runs"][0]["warps"]) < len(page["runs"][0]["warps"])
    assert len(short["accesses"]) < len(page["accesses"])


@needs_tools
def test_a_shader_on_the_core_alone(tmp_path):
    setup = rtl_trace.Setup(latency=26)
    setup.build()
    [recorded] = rtl_trace.record("shader-gradient", setup, tmp_path)
    trace = Trace(recorded.path)
    assert recorded.path.name == "shader-gradient-rtl-1.jsonl" and trace.counters is None
    found = report_data(trace)["clock"]
    assert found["setup"]["memory"] == "26 cycles"
    assert found["runs"][0]["cycles"] == pytest.approx(recorded.cycles, abs=20)
