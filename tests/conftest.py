"""Hardware that only the tests use."""

import pytest

from sim.target import load_targets, parse_targets, read_spec

# One lane and the smallest memories. No target is this small (DEC-070), but the
# parameters allow it, and the limits and counters must hold there too.
SMALL = {
    "PHYS_LANES": 1, "VGPR_POOL_PER_LANE": 256, "IMEM_DEPTH": 512,
    "LDS_BYTES": 8192, "LDS_BANKS": 2,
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
