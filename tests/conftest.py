"""Hardware that only the tests use."""

from dataclasses import replace

import pytest

from sim.target import load_target, load_targets, parse_targets, read_spec

# One lane, no Stage 3 and the smallest memories. No target is this small (DEC-070), but the
# parameters allow it, and the limits and counters must hold there too.
SMALL = {
    "STAGE_MAX": 2, "HAS_FP16": 0, "HAS_SFU": 0,
    "PHYS_LANES": 1, "FMA_UNITS": 1, "FMA_MODE": "ITER4",
    "VGPR_POOL_PER_LANE": 256, "IMEM_DEPTH": 512, "LDS_BYTES": 8192, "LDS_BANKS": 2,
    "L1_MODE": "BYPASS", "COALESCE_LINE_BYTES": 16,
}  # fmt: skip


@pytest.fixture
def small(monkeypatch):
    """The name of a small target that exists for one test."""
    spec = read_spec()
    values = {**spec["profiles"][0]["values"], **SMALL}
    target = parse_targets({**spec, "profiles": [{"name": "small", "values": values}]})["small"]
    monkeypatch.setitem(load_targets(), "small", target)
    return "small"


@pytest.fixture
def one_fma_unit(monkeypatch):
    """The default target, but both lanes share one FMA unit."""
    target = replace(load_target(), name="one_fma_unit", fma_units=1)
    monkeypatch.setitem(load_targets(), target.name, target)
    return target.name
