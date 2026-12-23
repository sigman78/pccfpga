"""Stress kernels: results equal to their NumPy references on every target, and the runner."""

import random
from fractions import Fraction

import numpy as np
import pytest

from sim.asm import C, Kernel
from sim.sanitizers import RaceError
from sim.target import DEFAULT_TARGET, load_targets
from stress import KERNELS, bfs, half, sphere_trace
from stress.__main__ import differences, main
from stress.host import Host, arguments
from tools import study_f16 as exact

WORD_LIMIT = 150  # per kernel, so that a person can still read it
# Random schedules matter most, and they do not depend on the target.
RUNS = [(DEFAULT_TARGET, None), (DEFAULT_TARGET, 1), (DEFAULT_TARGET, 2)]
RUNS += [(name, None) for name in load_targets() if name != DEFAULT_TARGET]
RUNS += [("small", None)]


@pytest.fixture(scope="module")
def references():
    return {name: module.reference() for name, module in KERNELS.items()}


@pytest.mark.parametrize(("target", "seed"), RUNS)
@pytest.mark.parametrize("name", KERNELS)
def test_matches_the_reference(name, target, seed, references, small):
    """TGT-001 and SIM-004."""
    module = KERNELS[name]
    host = Host(module.STAGE, target, seed)
    if module.STAGE > load_targets()[target].stage_max:
        with pytest.raises(ValueError, match="STAGE_MAX"):
            module.run(host)
        return
    assert differences(module.run(host), references[name]) == []
    assert max(launch.words for launch in host.launches) <= WORD_LIMIT


def test_inputs_reach_the_hard_cases(references):
    """A kernel proves little if its input avoids what it is meant to stress."""
    counts = references["histogram"]["counts"]
    assert (counts > 255).any() and (counts == 0).any()
    levels = references["bfs"]["levels"]
    assert (levels == bfs.UNREACHED).any() and levels[levels != bfs.UNREACHED].max() >= 3
    assert (references["bfs"]["visits"] > 1).sum() > 20  # nodes that several threads find
    keys = references["bitonic_shuffle"]["keys"]
    assert (np.diff(keys, axis=1) == 0).any()
    edges = references["sobel"]["image"].astype(np.uint32)[..., None].view(np.uint8)
    assert (edges[..., :3] == 255).any() and (edges[..., :3] == 0).any()
    owners = references["raster"]["keys"] & 0xFFFF
    assert len(np.unique(owners)) > 5 and (owners == 0).any()
    assert not (owners == references["raster"]["counts"].size).any()
    image = references["sphere_trace"]["image"]
    assert 0.2 < (image == sphere_trace.BACKGROUND).mean() < 0.8


def test_storing_a_level_without_a_claim_is_a_race():
    """SIM-005: the usual breadth-first search is not legal here, even with equal values."""
    k = Kernel()
    (s_levels,) = arguments(k, 1)
    k.ST.b32.glob(s_levels, C.sr_zero, 0, C.c_one)
    k.EXIT()
    host = Host(1)
    with pytest.raises(RaceError):
        host.launch(k, [host.alloc(1)], (16, 1))


def finite(rng: random.Random) -> int:
    return rng.randrange(0x7C00) | rng.randrange(2) << 15


def test_f16_model_agrees_with_exact_arithmetic():
    """ISA-071: compare stress/half.py with fractions, bit for bit."""
    rng, checked = random.Random(1), 0
    for _ in range(20_000):
        a, b, c = (exact.value(finite(rng)) for _ in range(3))
        try:
            total = half.fma(*(np.float64(float(x)) for x in (a, b, c)))
        except ArithmeticError:
            continue
        checked += 1
        assert half.bits(total) & 0x7FFF == exact.nearest(a * b + c) & 0x7FFF
        assert total == 0 or (total < 0) == (a * b + c < 0)
    assert checked > 10_000
    for n in range(0x0400, 0x7C00):
        x = exact.value(n)
        assert half.bits(half.rsq(np.float64(float(x)))) == exact.reciprocal_root(x)
    # Just below the smallest normal value, 11 bits still hold the number, so it flushes to 0.
    tiny = Fraction(2047, 2048) / 2**14
    assert half.nearest(np.float64(float(tiny))) == 0 == exact.value(exact.nearest(tiny))


def test_differences():
    a, b = np.arange(6).reshape(2, 3), np.arange(6).reshape(2, 3)
    assert differences({"x": a}, {"x": b}) == []
    b[1, 2] = 9
    assert differences({"x": a}, {"x": b}) == ["x: 1 of 6 differ, first (1, 2): 5 instead of 9"]
    assert "shape" in differences({"x": a[0]}, {"x": b})[0]
    assert "arrays" in differences({"y": a}, {"x": b})[0]


def test_runner(capsys, monkeypatch, tmp_path, small):
    assert main(["scan_shuffle", "--mix"]) == 0
    out = capsys.readouterr().out
    assert "ok" in out and "SHFL" in out
    assert main(["scan_shuffle", "--target", small]) == 1
    assert "needs Stage 3" in capsys.readouterr().out
    monkeypatch.setattr("stress.__main__.TRACES", tmp_path)
    assert main(["scan_shuffle", "--trace"]) == 0
    assert (tmp_path / "scan_shuffle-1.jsonl").exists()
    traced = capsys.readouterr().out.splitlines()[1].split()
    assert traced[:-2] == out.splitlines()[1].split()[:-2]  # the same counters as without a trace
    broken = {"sums": np.zeros((8, 64), np.uint32)}
    monkeypatch.setattr(KERNELS["scan_shuffle"], "reference", lambda: broken)
    assert main(["scan_shuffle"]) == 1
    assert "differs" in capsys.readouterr().out


def test_vgpr_reads():
    """TGT-004: a register that is read twice needs one port."""
    k = Kernel()
    a, b, c = (k.vreg("i32") for _ in range(3))
    for reg in (a, b, c):
        k.MOVI(reg, 1)
    k.FMA.i32(a, a, b, c, 0)
    k.FMA.i32(a, a, a, c, 0)
    k.ADD.i32(a, a, C.c_one)
    k.EXIT()
    host = Host(2)
    host.launch(k, [0], (8, 1))
    assert host.launches[0].profile.vgpr_reads() == {0: 3, 1: 1, 2: 1, 3: 1}
