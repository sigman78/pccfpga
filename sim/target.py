"""Hardware parameters and target profiles from spec/targets.yaml (TGT-001 to TGT-005)."""

from dataclasses import dataclass, fields
from functools import cache
from pathlib import Path

import yaml

from sim.isa import SpecError

TARGETS_PATH = Path(__file__).resolve().parent.parent / "spec" / "targets.yaml"
DEFAULT_TARGET = "ecp5_85f"  # DEC-049


@dataclass(frozen=True)
class Target:
    """One hardware build. Each field after `name` is the parameter of the same name in capitals."""

    name: str
    stage_max: int
    warp_size: int
    phys_lanes: int
    max_warps: int
    vgpr_pool_per_lane: int
    vgpr_read_ports: int
    reg_ram_outreg: int
    imem_depth: int
    lds_bytes: int
    lds_banks: int
    fma_units: int
    fma_mode: str
    has_fp16: int
    has_fp32: int
    has_sfu: int
    l1_mode: str
    mem_bus_width: int
    coalesce_line_bytes: int


def read_spec() -> dict:
    return yaml.safe_load(TARGETS_PATH.read_text(encoding="utf-8"))


def parse_targets(spec: dict) -> dict[str, Target]:
    """Build and validate every profile."""
    allowed = {p["name"]: p["values"] for p in spec["parameters"]}
    known = {f.name.upper() for f in fields(Target)} - {"NAME"}
    if len(allowed) != len(spec["parameters"]) or set(allowed) != known:
        raise SpecError(f"parameters do not match sim/target.py: {set(allowed) ^ known}")
    for p in spec["parameters"]:
        if p["used_by"] not in ("sim", "counters", "rtl"):
            raise SpecError(f"{p['name']}: unknown used_by {p['used_by']}")
    targets = {}
    for profile in spec["profiles"]:
        name, values = profile["name"], profile["values"]
        if name in targets:
            raise SpecError(f"duplicate profile {name}")
        if unknown := set(profile.get("notes", {})) - known:
            raise SpecError(f"{name}: notes on unknown parameters {unknown}")
        if set(values) != known:
            raise SpecError(f"{name}: missing or unknown parameters {set(values) ^ known}")
        for parameter, value in values.items():
            if value not in allowed[parameter]:
                raise SpecError(f"{name}: {parameter} = {value} is not in {allowed[parameter]}")
        target = Target(name, **{k.lower(): v for k, v in values.items()})
        _check_consistent(target)
        targets[name] = target
    return targets


def _check_consistent(t: Target) -> None:
    """Rules between parameters (TGT-003, DEC-054)."""
    if not 1 <= t.fma_units <= t.phys_lanes:
        raise SpecError(f"{t.name}: FMA_UNITS must be 1 to PHYS_LANES")
    if t.phys_lanes % t.fma_units:
        raise SpecError(f"{t.name}: FMA_UNITS must divide PHYS_LANES")
    if t.lds_banks < t.phys_lanes:
        raise SpecError(f"{t.name}: LDS_BANKS is below PHYS_LANES")
    if t.lds_banks.bit_count() != 1:
        raise SpecError(f"{t.name}: LDS_BANKS must be a power of 2")
    stage_3 = int(t.stage_max == 3)
    if (t.has_fp16, t.has_sfu) != (stage_3, stage_3):
        raise SpecError(f"{t.name}: STAGE_MAX = 3 requires HAS_FP16 and HAS_SFU, and only it may")


@cache
def load_targets() -> dict[str, Target]:
    """Every profile in spec/targets.yaml, by name."""
    return parse_targets(read_spec())


def load_target(name: str = DEFAULT_TARGET) -> Target:
    targets = load_targets()
    if name not in targets:
        raise ValueError(f"unknown target {name}; choose from {', '.join(targets)}")
    return targets[name]
