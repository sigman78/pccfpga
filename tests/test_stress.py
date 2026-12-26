"""Stress kernels: results equal to their NumPy references on every target, and the runner."""

import math
import random
from fractions import Fraction

import numpy as np
import pytest

from host import fixed, half
from host.launch import Host
from host.snippets import arguments
from programs.kernels import (
    COMPILED_ONLY,
    KERNELS,
    STUDY,
    adpcm,
    bfs,
    feedback,
    fft,
    mesh,
    particles,
    sphere_trace,
)
from programs.stress import differences, main
from sim.asm import C, Kernel
from sim.sanitizers import RaceError
from sim.target import DEFAULT_TARGET, load_targets
from tools import study_f16 as exact

WORD_LIMIT = 150  # per kernel written by hand, so that a person can still read it
# Random schedules matter most, and they do not depend on the target.
RUNS = [(DEFAULT_TARGET, None), (DEFAULT_TARGET, 1), (DEFAULT_TARGET, 2)]
RUNS += [(name, None) for name in load_targets() if name != DEFAULT_TARGET]
RUNS += [("small", None)]


@pytest.fixture(scope="module")
def references():
    return {name: module.reference() for name, module in {**KERNELS, **STUDY}.items()}


@pytest.mark.parametrize(("target", "seed"), RUNS)
@pytest.mark.parametrize("name", [*KERNELS, *STUDY])
def test_matches_the_reference(name, target, seed, references, small):
    """TGT-001 and SIM-004."""
    module = {**KERNELS, **STUDY}[name]
    host = Host(target, seed, check_arrays=True)
    if (name, target) == ("spectral", small):
        with pytest.raises(ValueError, match="IMEM_DEPTH = 512"):
            module.run(host)
        return
    assert differences(module.run(host), references[name]) == []
    if name in KERNELS and name not in COMPILED_ONLY:
        assert max(launch.words for launch in host.launches) <= WORD_LIMIT


def test_the_fft_is_one(references):
    """Its reference has the rounding of f16. NumPy has a transform that knows nothing of ours."""
    pieces = fft.windowed()
    found, exact = fft.transform(pieces), np.fft.fft(pieces[0] + 1j * pieces[1])
    error = np.abs(found[0] + 1j * found[1] - exact)
    assert np.sqrt(np.mean(error**2)) < 0.002 * np.sqrt(np.mean(np.abs(exact) ** 2))
    place = references["fft"]["found"] & 255
    assert place[0] == 0 and 14 <= place[1] < 20 and 84 < place[-1] < 92  # silence, then a rise
    assert (np.diff(place[1:].astype(int)) > 0).all()
    assert (references["fft"]["levels"].reshape(-1, 128)[4:16, 100] > 140).all()  # the soft tone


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
    image = references["feedback"]["image"]
    assert len(np.unique(image)) > 1000 and (image == 0xFF000000).any()
    assert feedback.LIGHTS[-1][2] in image
    missing, _, looked = references["join"]["totals"]
    assert missing == 256 and looked > 2 * 1024
    samples = references["adpcm"]["samples"]
    assert samples.max() == 32767 and len(adpcm.steps()) == 89
    image = references["sphere_trace"]["image"]
    assert 0.2 < (image == sphere_trace.BACKGROUND).mean() < 0.8


def test_storing_a_level_without_a_claim_is_a_race():
    """SIM-005: the usual breadth-first search is not legal here, even with equal values."""
    k = Kernel()
    (s_levels,) = arguments(k, 1)
    k.ST.b32.glob(s_levels, C.sr_zero, 0, C.c_one)
    k.EXIT()
    host = Host()
    with pytest.raises(RaceError):
        host.launch(k, [host.alloc(1)], (16, 1))


def finite(rng: random.Random) -> int:
    return rng.randrange(0x7C00) | rng.randrange(2) << 15


def test_f16_model_agrees_with_exact_arithmetic():
    """ISA-071: compare host/half.py with fractions, bit for bit."""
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
        assert half.bits(half.rcp(np.float64(float(x)))) == exact.nearest(1 / x)
    # Just below the smallest normal value, 11 bits still hold the number, so it flushes to 0.
    tiny = Fraction(2047, 2048) / 2**14
    assert half.nearest(np.float64(float(tiny))) == 0 == exact.value(exact.nearest(tiny))


def test_fixed_model_agrees_with_exact_arithmetic():
    """Compare host/fixed.py with fractions. All its results wrap to 32 bits."""

    def wrapped(n: int) -> int:
        return (n + (1 << 31)) % (1 << 32) - (1 << 31)

    rng = random.Random(2)
    for _ in range(5_000):
        x, bits = rng.randrange(-(1 << 60), 1 << 60) >> rng.randrange(60), rng.randrange(1, 32)
        whole = Fraction(x, 1 << bits)
        assert fixed.down(np.int64(x), bits) == wrapped(math.floor(whole))
        assert fixed.near(np.int64(x), bits) == wrapped(math.floor(whole + Fraction(1, 2)))
        a = exact.value(finite(rng))
        if abs(a) < 127:
            assert fixed.from_half(np.float64(float(a)), 24) == math.floor(a * 2**24)
            assert fixed.from_half_near(np.float64(float(a)), 24) == math.floor(
                a * 2**24 + Fraction(1, 2)
            )
        word = rng.randrange(-(1 << 31), 1 << 31) >> rng.randrange(20)
        if abs(rounded := Fraction(word, 1 << 16)) >= Fraction(1, 1 << 14):
            assert half.bits(fixed.to_half(np.int64(word), 16)) == exact.nearest(rounded)
    assert fixed.wrap(np.int64((1 << 31) + 5)) == 5 - (1 << 31)


def test_particles_move_like_in_float64():
    """The reference has the same formulas as the kernel, so this has its own."""
    position, speed, inverse_mass = (a.astype(float) for a in particles.start())
    position, speed = position / 2**16, speed / 2**24
    low, high = 1.0, np.array([particles.WIDTH, particles.HEIGHT]) - 1.0
    bounced, limited = np.zeros((2, particles.COUNT), bool)
    for _ in range(particles.IMAGES * particles.STEPS):
        force = np.zeros_like(position)
        for *center, strength in particles.CENTERS:
            to = center - position
            force += strength * to / ((to**2).sum(1, keepdims=True) + 16) ** 1.5
        speed += force * inverse_mass[:, None] - particles.DRAG * speed + (0, particles.GRAVITY)
        limited |= (np.abs(speed) > 4).any(1)
        speed = np.clip(speed, -4, 4)
        position += speed
        for side, out in ((low, position < low), (high, position > high)):
            position = np.where(out, 2 * side - position, position)
            speed = np.where(out, particles.BOUNCE * speed, speed)
            bounced |= out.any(1)
        speed[:, 0] *= np.where(out[:, 1], particles.ROUGH, 1)
    found = particles.reference()
    error = np.abs(found["position"] / 2**16 - position).max(1)
    assert np.median(error) < 0.01 and error.max() < 0.25  # it grows close to a center
    assert 4 <= bounced.sum() < particles.COUNT / 2 and 4 <= limited.sum() < particles.COUNT / 2


def test_mesh_shows_the_outside_and_true_perspective():
    """Agreeing with the reference does not say that the scene or its formulas are right."""
    found, (corners, triangles) = mesh.reference(), mesh.scene()
    split = 2 * mesh.AROUND * mesh.ACROSS
    owners = np.where(found["keys"] > 0, 0xFFFF - (found["keys"] & 0xFFFF), -1)
    (_, _, ring), (_, _, floor) = mesh.objects()
    to_screen = np.array(
        [[mesh.FOCAL, 0, mesh.SIZE / 2], [0, -mesh.FOCAL, mesh.SIZE / 2], [0, 0, 1]]
    )

    rows = np.linalg.inv(to_screen) @ ring[:12].reshape(3, 4)
    visible = np.unique(owners[(owners >= 0) & (owners < split)])
    parts = corners[triangles[visible]].mean(1)
    place, normal = parts[:, :3] @ rows[:, :3].T + rows[:, 3], parts[:, 3:6] @ rows[:, :3].T
    assert len(visible) > 80 and ((place * normal).sum(1) < 0).mean() > 0.95

    # Follow a ray through each pixel to the floor
    rows = np.linalg.inv(to_screen) @ floor[:12].reshape(3, 4)
    y, x = np.mgrid[: mesh.SIZE, : mesh.SIZE] + 0.5
    rays = np.stack([x, y, 0 * x + 1], -1) @ np.linalg.inv(to_screen).T @ rows[:, :3]
    eye = -rows[:, :3].T @ rows[:, 3]
    with np.errstate(divide="ignore"):
        way = (-1.3 - eye[1]) / rays[..., 1]
    at_x, at_z = (eye[n] + way * rays[..., n] for n in (0, 2))
    inside = (way > 0) & (np.abs(at_x) < 2.95) & (at_z > -1.35) & (at_z < 4.55)
    assert (owners[inside] >= 0).all()  # no gaps between triangles
    seen = inside & (owners >= split)
    assert seen.sum() > 800
    u, v = (at_x[seen] + 3) / 2, (4.6 - at_z[seen]) / 2
    color = mesh.bilinear(mesh.textures()[1], *(np.int64(np.round(a * 2**16)) for a in (u, v)))
    light, shine = max(floor[13], 0), max(floor[16], 0) ** 8
    levels = light * np.array([1, 0.9, 0.7]) + shine * 0.7 + [0.15, 0.2, 0.35]
    image = found["image"][seen].astype("<u4").view(np.uint8).reshape(-1, 4)[:, :3]
    assert np.abs(image - np.minimum(color * levels, 255)).max() < 10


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
    assert main(["scan_shuffle", "--target", small]) == 0
    assert "ok" in capsys.readouterr().out
    monkeypatch.setattr("programs.stress.TRACES", tmp_path)
    assert main(["scan_shuffle", "--trace"]) == 0
    assert (tmp_path / "scan_shuffle-1.jsonl").exists()
    traced = capsys.readouterr().out.splitlines()[1].split()
    assert traced[:-2] == out.splitlines()[1].split()[:-2]  # the same counters as without a trace
    monkeypatch.setattr("programs.stress.IMAGES", tmp_path)
    assert main(["sobel", "--png"]) == 0
    assert (tmp_path / "sobel.png").read_bytes().startswith(b"\x89PNG")
    capsys.readouterr()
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
    host = Host(profile=True)
    host.launch(k, [0], (8, 1))
    assert host.launches[0].profile.vgpr_reads() == {0: 3, 1: 1, 2: 1, 3: 1}
