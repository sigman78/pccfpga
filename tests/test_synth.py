"""The core in the ECP5: what synthesis makes of it. Placement takes too long for a test."""

import json
import re

import pytest

from tools import synth, toolchain


@pytest.mark.skipif(not toolchain.installed(), reason="needs the tools of `just toolchain`")
def test_memories_and_multipliers(tmp_path):
    """Block RAM: 16 for vGPRs, 2 for sGPRs, 4 for instructions, and the rest for `LDS`, the L1 and
    the SFU tables (docs/targets/ecp5/README.md). Each physical lane has 6 multipliers: 4 for
    integers and 2 for the halves of f16x2."""
    synth.synthesize(tmp_path, {})
    log = (tmp_path / "yosys.log").read_text(encoding="utf-8")
    cells = {name: int(n) for n, name in re.findall(r"^ +(\d+) +([A-Z]\w+)$", log, re.MULTILINE)}
    assert cells["DP16KD"] == 36
    assert cells["MULT18X18D"] == 12
    assert cells["TRELLIS_DPR16X4"] < 550  # short queues and tables only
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
