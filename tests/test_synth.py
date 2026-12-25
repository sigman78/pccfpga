"""The core in the ECP5: what synthesis makes of it. Placement takes too long for a test."""

import json
import re

import pytest

from tools import bitstream, synth, toolchain


@pytest.mark.skipif(not toolchain.installed(), reason="needs the tools of `just toolchain`")
def test_memories_and_multipliers(tmp_path):
    """Block RAM: 16 for vGPRs, 2 for sGPRs, 4 for instructions, and the rest for `LDS`, the L1 and
    the SFU tables (docs/targets/ecp5/README.md). Each physical lane has 6 multipliers: 4 for
    integers and 1 for each of its two f16 units (DEC-100)."""
    synth.synthesize(tmp_path, {})
    log = (tmp_path / "yosys.log").read_text(encoding="utf-8")
    cells = {name: int(n) for n, name in re.findall(r"^ +(\d+) +([A-Z]\w+)$", log, re.MULTILINE)}
    assert cells["DP16KD"] == 50
    assert cells["MULT18X18D"] == 24
    assert cells["TRELLIS_DPR16X4"] < 800  # short queues and tables only
    netlist = json.loads((tmp_path / "netlist.json").read_text(encoding="utf-8"))
    wrapper = synth.wrapper_cells(netlist)  # two shift registers and the pins
    assert 400 < wrapper["TRELLIS_FF"] < 900 and wrapper["TRELLIS_COMB"] < 300


def test_report():
    run = synth.Run(3, 71.5, synth.SlowPath("a", "b", 4.0, 9.98))
    cells = {"DP16KD": 22}
    report = synth.Report("x", {"ENTRIES": 8}, 75, cells, {"DP16KD": 208}, [run])
    text = report.markdown()
    assert "71.5 to 71.5 MHz over 1 seeds" in text and "`ENTRIES = 8`" in text
    assert "| Block RAMs | 22 | 208 |" in text
    assert "| 3 | 71.5 | `a` to `b` | 4.0 ns | 10.0 ns |" in text


def timing(core=80.0, memory=(110.0, 100.0), **other):
    """A report of nextpnr, with the names that the clocks have in the netlist."""
    clocks = {"$glbnet$pads.clk_sys": memory, "$glbnet$unit.core.clk": (core, 75.0)}
    clocks |= {"$glbnet$clk_shift": (300.0, 125.0), "$glbnet$video.clk": (90.0, 25.0)} | other
    return {"fmax": {n: {"achieved": a, "constraint": c} for n, (a, c) in clocks.items() if a}}


@pytest.mark.parametrize(
    ("report", "messages"),
    [
        (timing(), []),
        (timing(core=75.0), []),
        (timing(core=74.9), ["core reaches 74.9 of 75.0 MHz"]),
        (timing(memory=(99.0, 100.0)), ["memory reaches 99.0 of 100.0 MHz"]),
        # Both would pass if only the reached clock was compared with the goal in the report.
        (timing(memory=(90.0, 12.0)), ["memory was placed for 12.0", "memory reaches 90.0"]),
        (timing(memory=(0, 0)), ["no result for the clock memory"]),
    ],
)
def test_a_placement_must_reach_every_clock(report, messages):
    found = bitstream.failures(report, bitstream.required(75_000_000))
    assert len(found) == len(messages)
    assert all(text.startswith(start) for text, start in zip(found, messages, strict=True))


def test_enough_placements_must_be_good():
    good = {"clocks": {"core": (80.0, 75.0)}, "failures": []}
    slow = {"clocks": {"core": (70.0, 75.0)}, "failures": ["core reaches 70.0 of 75.0 MHz"]}
    passed, text = bitstream.verdict([good] * 6 + [slow] * 2, 8, 6)
    assert passed and text.startswith("PASS: 6 of 8 placements") and "70.0 / 80.0 / 80.0" in text
    # Two that never ended count as failures.
    passed, text = bitstream.verdict([good] * 5 + [slow], 8, 6)
    assert not passed and text.startswith("FAIL: 5 of 8") and text.endswith("2 did not end")
    assert not bitstream.verdict([], 8, 1)[0]
