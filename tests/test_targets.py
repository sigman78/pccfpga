"""Target profiles: the spec file, launch limits, counters and compatibility (DEC-048, DEC-049)."""

import copy
from collections import defaultdict
from dataclasses import replace

import pytest
import test_stage0
import test_stage1
import test_stage2
import test_stage3
from test_core import BASE, start

from sim.core import main, run
from sim.isa import SpecError
from sim.target import load_target, load_targets, parse_targets, read_spec
from tools.trace.profile import Profile
from tools.trace.reader import Program

TARGETS = list(load_targets())


def test_profiles():
    assert TARGETS == ["ecp5_85f", "ecp5_45f", "ecp5_25f", "reference"]
    assert load_target() is load_target("ecp5_85f")
    with pytest.raises(ValueError, match="unknown target ice40; choose from ecp5_85f"):
        load_target("ice40")


BAD_PROFILES = {
    "not a listed value": ({"PHYS_LANES": 3}, "PHYS_LANES = 3 is not in"),
    "warp size is fixed": ({"WARP_SIZE": 16}, "WARP_SIZE = 16 is not in"),
    "unknown parameter": ({"HAS_TMU": 0}, "HAS_TMU"),
    "idle FMA units": ({"PHYS_LANES": 1}, "FMA_UNITS must be 1 to"),
    "idle iterative FMA units": (
        {"PHYS_LANES": 1, "FMA_MODE": "ITER4"},
        "FMA_UNITS must be 1 to",
    ),
    "no FMA units": ({"FMA_UNITS": 0}, "FMA_UNITS must be 1 to"),
    "uneven FMA sharing": ({"PHYS_LANES": 4, "FMA_UNITS": 3}, "FMA_UNITS must divide"),
    "banks not a power of 2": ({"LDS_BANKS": 6}, "LDS_BANKS must be a power of 2"),
    "too few banks": ({"PHYS_LANES": 8}, "LDS_BANKS is below"),
    "Stage 3 without SFU": ({"HAS_SFU": 0}, "STAGE_MAX = 3 requires"),
    "FP16 below Stage 3": ({"STAGE_MAX": 2, "HAS_SFU": 0}, "STAGE_MAX = 3 requires"),
}


@pytest.mark.parametrize("name", BAD_PROFILES)
def test_bad_profiles_are_rejected(name):
    """TGT-003 and DEC-054."""
    changes, message = BAD_PROFILES[name]
    spec = copy.deepcopy(read_spec())
    for parameter in spec["parameters"]:
        # The listed values already satisfy some rules, so allow a few that break them.
        parameter["values"] += {"FMA_UNITS": [0, 3], "LDS_BANKS": [6]}.get(parameter["name"], [])
    spec["profiles"][0]["values"] |= changes
    with pytest.raises(SpecError, match=message):
        parse_targets(spec)


def test_missing_parameter_is_rejected():
    spec = copy.deepcopy(read_spec())
    del spec["profiles"][0]["values"]["IMEM_DEPTH"]
    with pytest.raises(SpecError, match="ecp5_85f: missing or unknown parameters.*IMEM_DEPTH"):
        parse_targets(spec)


@pytest.mark.parametrize("name", TARGETS)
def test_launch_limits(name):
    """TGT-002: a launch may use each limit in full, but not exceed it."""
    target = load_target(name)
    warps = min(target.max_warps, 8)
    registers = target.vgpr_pool_per_lane // warps

    def attempt(length=1, warps=1, vgprs=1, lds=0):
        source = "NOP\n" * (length - 1) + "EXIT"
        start(source, block=(8, warps), vgprs=vgprs, lds=lds, target=target).run()

    attempt(length=target.imem_depth)
    attempt(warps=warps, vgprs=registers)
    attempt(lds=target.lds_bytes)
    with pytest.raises(ValueError, match=f"{name} has IMEM_DEPTH = {target.imem_depth}"):
        attempt(length=target.imem_depth + 1)
    with pytest.raises(ValueError, match=f"{name} has LDS_BYTES = {target.lds_bytes}"):
        attempt(lds=target.lds_bytes + 4)
    if registers < 128:
        with pytest.raises(ValueError, match=f"{name} has VGPR_POOL_PER_LANE"):
            attempt(warps=warps, vgprs=registers + 1)


@pytest.mark.parametrize(
    ("vgprs", "lds", "resident"),
    [
        (8, 0, {"reference": 8, "ecp5_85f": 8, "ecp5_45f": 8, "ecp5_25f": 8}),  # MAX_WARPS
        (128, 0, {"reference": 8, "ecp5_85f": 4, "ecp5_45f": 4, "ecp5_25f": 2}),  # vGPR pool
        (8, 4096, {"reference": 4, "ecp5_85f": 4, "ecp5_45f": 4, "ecp5_25f": 2}),  # LDS_BYTES
    ],
)
def test_resident_warps(vgprs, lds, resident):
    """SIM-010 and SIM-012: one-warp workgroups launch until a resource of the target runs out."""
    for name in TARGETS:
        core = start("EXIT", grid=(20, 1), vgprs=vgprs, lds=lds, target=name)
        core.dispatch()
        assert len(core.ready) == resident[name], name


def test_warp_limit():
    """TGT-002: no current profile has fewer than 8 warps, so this one is made up."""
    small = replace(load_target(), name="small", max_warps=4)
    start("EXIT", block=(8, 4), target=small).run()
    with pytest.raises(ValueError, match="warps per workgroup is 5, but small has MAX_WARPS = 4"):
        start("EXIT", block=(8, 5), target=small)


def test_stage_limit():
    """STAGE_MAX bounds an explicit stage and sets the default one."""
    small = replace(load_target(), name="small", stage_max=1)
    assert start("EXIT", target=small, stage=None).stage == 1
    with pytest.raises(ValueError, match="stage is 2, but small has STAGE_MAX = 1"):
        start("EXIT", target=small, stage=2)


@pytest.mark.parametrize(("name", "lines"), [("reference", 1), ("ecp5_45f", 2), ("ecp5_25f", 4)])
def test_coalescing_lines(name, lines):
    """SIM-006: 8 lanes storing 8-byte strides span 64 bytes."""
    source = f"MOVI s0, {BASE}\nMOVI s1, 3\nSHL.u32 v0, sr_lane_id, s1\n"
    source += "ST.b32.glob [s0 + v0 + 0], c_one\nEXIT"
    assert start(source, size=64, target=name).run().global_lines == lines


SPHERE = test_stage3.exact_sphere()
KERNELS = {
    "vector_add": test_stage0.test_vector_add,
    "strided_fill": test_stage0.test_strided_fill,
    "2d_gradient": test_stage0.test_2d_gradient,
    "divergent_if_else": test_stage1.test_divergent_if_else,
    "parallel_reduction": test_stage1.test_parallel_reduction,
    "tile_binner": test_stage1.test_tile_binner,
    "gemm": test_stage2.test_gemm,
    "tile_rasterizer": test_stage2.rasterize,
    "tile_rasterizer_tuned": lambda seed: test_stage2.rasterize(seed, tuned=True),
    "lit_sphere": lambda seed: test_stage3.test_lit_sphere(seed, SPHERE),
    "packed_matrix_multiply": test_stage3.test_packed_matrix_multiply,
    "quads": test_stage3.test_quad_derivatives_and_warp_sums,
}
STAGE_3 = {"lit_sphere", "packed_matrix_multiply", "quads"}


def paths_on(target, kernel, monkeypatch):
    """Run one proof kernel, which checks its own output, and return each warp's path.

    The profile of its trace must also equal the simulator's counters (SIM-006).
    """
    paths, launches = defaultdict(list), []

    def run_on_target(words, *args, **options):
        launches.append(None)
        profile = Profile(Program(words, load_target(target)))

        def trace(record):
            warp = (len(launches), tuple(record["workgroup"]), record["warp_id"])
            paths[warp].append((record["pc"], record["exec_mask"]))
            profile.add(record)

        counters = run(words, *args, **options, target=target, trace=trace)
        assert profile.total == counters
        return counters

    for module in (test_stage0, test_stage1):
        monkeypatch.setattr(module, "run", run_on_target)
    kernel(None)
    assert launches
    return paths


@pytest.mark.parametrize("name", KERNELS)
def test_kernels_behave_the_same_on_every_target(name, monkeypatch):
    """TGT-001 and SIM-012: the same output and the same path through the program."""
    small = {"ecp5_45f", "ecp5_25f"} if name in STAGE_3 else set()
    fits = [target for target in TARGETS if target not in small]
    paths = [paths_on(target, KERNELS[name], monkeypatch) for target in fits]
    assert all(p == paths[0] for p in paths)
    for target in small:
        with pytest.raises(ValueError, match=f"stage is 3, but {target} has STAGE_MAX = 2"):
            paths_on(target, KERNELS[name], monkeypatch)


def test_cli_target(tmp_path, capsys):
    program = tmp_path / "k.hex"
    program.write_text("0400000000000000\n", encoding="utf-8")
    fits = [str(program), "--block", "8", "8", "--vgprs", "40"]
    assert main(fits) == 0
    assert main([*fits, "--target", "ecp5_25f"]) == 1
    assert "ecp5_25f has VGPR_POOL_PER_LANE = 256" in capsys.readouterr().err
