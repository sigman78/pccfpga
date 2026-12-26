"""The light of programs/kernels/spectral.py against geometry and optics in float64.

The reference has the same formulas as the kernel. These tests have their own, so they find what is
wrong in both, such as light that gets lost on average.
"""

import numpy as np
import pytest

from host.launch import Host
from programs.kernels import spectral
from programs.kernels.spectral import ARC, GLASS, ROUGH, Lines, Scene

WALLS = 4  # the first shapes of a scene


def traced(scene: Scene, count: int, most: int = 0, film: np.ndarray | None = None) -> Lines:
    """All lines of so many paths, with places and directions in float64."""
    found = list(spectral.follow(film, scene, np.arange(count), 3, most))
    for lines in found:
        lines.start, lines.way, lines.after = (
            a.T / 2**24 for a in (lines.start, lines.way, lines.after)
        )
        lines.length = lines.length / 2**24
    return Lines(*(np.concatenate([getattr(a, n) for a in found]) for n in vars(found[0])))


@pytest.fixture(scope="module")
def light() -> tuple[Scene, Lines, np.ndarray]:
    scene, film = spectral.scene((0.03, -0.05), 0.1), np.zeros((48, 64, 3), np.int64)
    return scene, traced(scene, 6000, film=film), film


def distances(scene: Scene, start: np.ndarray, way: np.ndarray) -> np.ndarray:
    """How far each shape is away, for each ray. Those that it does not hit are at infinity."""
    columns = []
    for shape in scene.shapes:
        _, _, px, py, ax, ay, size, limit = shape.numbers
        to = np.array([px, py]) - start
        with np.errstate(divide="ignore", invalid="ignore"):
            if shape.kind & ARC:
                b = (to * way).sum(1)
                chord = np.sqrt(b**2 - (to**2).sum(1) + size**2)
                both = np.stack([b - chord, b + chord], 1)
                ends = start[:, None] + both[..., None] * way[:, None] - [px, py]
                good = (both > 1e-5) & (ends @ [ax, ay] >= limit)
                columns.append(np.where(good, both, np.inf).min(1))
            else:
                normal = np.array([ay, -ax])
                far = (to @ normal) / (way @ normal)
                place = (start + far[:, None] * way - [px, py]) @ [ax, ay]
                good = (far > 1e-5) & (place >= 0) & (place <= size)
                columns.append(np.where(good, far, np.inf))
    return np.stack(columns, 1)


def test_light_ends_at_the_nearest_shape(light):
    scene, lines, _ = light
    far = distances(scene, lines.start, lines.way)
    # A corner may belong to either of its shapes, and rounding decides what a flat ray hits.
    good = np.abs(far.min(1) - lines.length) < 1e-4
    good &= np.take_along_axis(far, lines.hit[:, None], 1)[:, 0] < far.min(1) + 1e-4
    assert len(good) > 15_000 and (~good).sum() <= len(good) / 2000
    assert set(lines.hit) == set(range(len(scene.shapes)))


def test_a_flat_ray_still_hits():
    """No angle is too flat, or light would pass through walls. Each ray starts so far
    above the line that it hits after a way of about 1."""
    scene = Scene([spectral.line((0, 1), (3, 1), ROUGH)], [])
    for angle in (0.1, 0.01, 1e-3, 1e-4, 1e-5):
        at, way = (
            np.round(np.array(a) * 2**24).astype(np.int64)
            for a in ([[1.0], [1 - angle]], [[np.cos(angle)], [np.sin(angle)]])
        )
        t, hit = spectral.nearest(scene, at, way, np.array([-1]))
        assert hit[0] == 0
        exact = (2**24 - at[1, 0]) / way[1, 0]
        assert abs(t[0] / 2**24 - exact) < 1e-4
        assert abs(t[0] / 2**24 - exact) * angle < 2**-20  # how far from the line it ends


def test_glass_and_mirrors_obey_the_laws_of_optics(light):
    scene, lines, _ = light
    index = np.array([shape.numbers[:2] for shape in scene.shapes])
    wavelength = (390 + (lines.band + 0.5) * 310 / 256) / 1000
    ends = lines.start + lines.length[:, None] * lines.way
    before = lines.start + (lines.length[:, None] - 1e-3) * lines.way
    bodies = [range(4, 7), range(7, 9), range(9, 10)]  # prism, lens and ball
    checked = expected = variance = through = total = 0
    for n, shape in enumerate(scene.shapes):
        on = (lines.hit == n) & lines.after.any(1)
        _, _, px, py, ax, ay, size, _ = shape.numbers
        way, after = lines.way[on], lines.after[on]
        normal = (ends[on] - [px, py]) / size if shape.kind & ARC else np.array([[ay, -ax]])
        normal = np.broadcast_to(normal, way.shape)
        normal = normal * -np.sign((way * normal).sum(1, keepdims=True))
        cosine = -(way * normal).sum(1)
        if shape.kind & 3 == ROUGH:
            sines = after[:, 0] * normal[:, 1] - after[:, 1] * normal[:, 0]
            assert ((after * normal).sum(1) >= 0).all()
            if n < WALLS and len(sines) > 100:  # evenly between -1 and 1
                steps = np.sort(sines) / 2 + 0.5 - (np.arange(len(sines)) + 0.5) / len(sines)
                assert np.abs(steps).max() < 1.95 / np.sqrt(len(sines))
            continue
        mirrored = np.abs(after - way - 2 * cosine[:, None] * normal).max(1) < 1e-5
        if shape.kind & 3 != GLASS:
            assert on.sum() > 20 and mirrored.all()
            continue
        # Inside of a body, all of its sides are in front of the ray or behind it.
        inside = np.zeros(on.sum(), bool)
        for body in (body for body in bodies if n in body):
            inside = np.ones(on.sum(), bool)
            for part in body:
                _, _, qx, qy, bx, by, radius, _ = scene.shapes[part].numbers
                to = before[on] - [qx, qy]
                if scene.shapes[part].kind & ARC:
                    inside &= (to**2).sum(1) < radius**2
                else:
                    middle = np.mean([scene.shapes[k].numbers[2:4] for k in body], 0) - [qx, qy]
                    inside &= (to @ [by, -bx]) * (middle @ [by, -bx]) > 0
        glass = index[n, 0] + index[n, 1] / wavelength[on] ** 2
        ratio = np.where(inside, glass, 1 / glass)
        sine = way[:, 0] * normal[:, 1] - way[:, 1] * normal[:, 0]
        bent = after[:, 0] * normal[:, 1] - after[:, 1] * normal[:, 0]
        good = np.where(mirrored, True, np.abs(bent - ratio * sine) < 1e-5)
        good &= mirrored | ((after * normal).sum(1) < 0)
        assert (~good).sum() <= len(good) / 1000  # those within 0.001 of a corner
        out = np.sqrt(np.maximum(1 - (ratio * sine) ** 2, 0))
        s = (ratio * cosine - out) / (ratio * cosine + out)
        p = (ratio * out - cosine) / (ratio * out + cosine)
        reflected = np.where(np.abs(ratio * sine) >= 1, 1, (s**2 + p**2) / 2)
        checked, through = checked + on.sum(), through + (~mirrored).sum()
        expected += (1 - reflected).sum()
        variance += (reflected * (1 - reflected)).sum()
        total += (reflected == 1).sum()
    assert checked > 5000 and total > 100
    assert abs(through - expected) < 4 * np.sqrt(variance)


def test_shapes_absorb_what_they_should(light):
    scene, lines, _ = light
    for n, shape in enumerate(scene.shapes):
        on = lines.hit == n
        goes_on = lines.after[on].any(1).sum()
        deviation = np.sqrt(on.sum() * shape.keeps * (1 - shape.keeps))
        assert on.sum() > 20 and abs(goes_on - on.sum() * shape.keeps) < 4 * deviation


def test_the_lamp_gives_all_colors_and_places_alike(light):
    """Its paths are spread more evenly than by chance, and each on its own could be anywhere."""
    scene, lines, _ = light
    first = np.arange(len(lines.band)) < 6000  # the first line of each path
    x, y, dx, dy, width, spread = scene.lamp
    place = ((lines.start[first] - [x, y]) @ [-dy, dx]) / width + 0.5
    lean = (lines.way[first] @ [-dy, dx]) / (lines.way[first] @ [dx, dy]) / spread + 0.5
    parts = [(lines.band[first] + 0.5) / 256, place, lean]
    even = (np.arange(6000) + 0.5) / 6000
    for part in parts:
        assert np.abs(np.sort(part) - even).max() < 0.005
    assert np.abs(np.corrcoef(parts) - np.eye(3)).max() < 0.02
    starts = [
        next(spectral.follow(None, scene, np.array([0]), seed)).band[0] for seed in range(400)
    ]
    evenly = (np.arange(400) + 0.5) / 400
    assert np.abs((np.sort(starts) + 0.5) / 256 - evenly).max() < 1.95 / 20


def test_the_film_loses_no_light_on_average(light):
    """What all lines add is their length times their color, also for the dim ends of
    the rainbow."""
    _, lines, film = light
    for few, count in ((None, 0), (lines.band < 8, 100), (lines.band > 247, 100)):
        if few is None:
            part, found = lines, film
        else:
            part = Lines(*(getattr(lines, n)[few] for n in vars(lines)))
            found = np.zeros_like(film)
            start, way = (np.round(a.T * 2**24).astype(np.int64) for a in (part.start, part.way))
            random = np.random.default_rng(1).integers(0, 1 << 32, len(part.band))
            colors = spectral.spectrum()[part.band, 0].astype(np.int64)
            far = np.round(part.length * 2**24).astype(np.int64)
            spectral.draw(found, start, way, far, colors, random)
        assert len(part.band) > count
        colors = spectral.spectrum()[part.band, 0].astype(np.int64)
        for n in range(3):
            exact = part.length * film.shape[1] / 4 * (colors >> 10 * n & 1023)
            pixels = 2 * (part.length * film.shape[1] / 4 + 2).sum()
            # Each amount is rounded by less than 1, with a deviation of at most 1/2. Lengths have
            # 20 bits.
            allowed = 4 * np.sqrt(2 * pixels / 4) + exact.sum() * 1e-5
            assert abs(found[..., n].sum() - exact.sum()) < allowed


def test_a_rough_room_is_equally_bright_everywhere():
    """In a room with Lambert's law and no losses, light forgets where it came from. Then the mean
    way between two walls is pi * area / perimeter, and the same light passes each place."""
    room = Scene(spectral.walls(ROUGH, 1), [1, 1, 0.8, 0.6, 0, 0])
    lines = traced(room, 1500, most=60)
    late = np.arange(len(lines.length)) > len(lines.length) // 6
    ways = lines.length[late]
    mean = np.pi * 3.9 * 2.9 / (2 * (3.9 + 2.9))
    assert abs(ways.mean() - mean) < 4 * ways.std() / np.sqrt(len(ways))
    film = np.zeros((48, 64, 3), np.int64)
    start, way = (np.round(a[late].T * 2**24).astype(np.int64) for a in (lines.start, lines.way))
    far, colors = np.round(ways * 2**24).astype(np.int64), np.full(late.sum(), 512)
    spectral.draw(film, start, way, far, colors, np.arange(late.sum()) * 7919)
    blocks = film[4:44, 4:60, 0].reshape(5, 8, 7, 8).mean((1, 3))
    assert np.abs(blocks / blocks.mean() - 1).max() < 0.03


def test_fading_keeps_the_average():
    film = np.random.default_rng(2).integers(0, 300, (240, 320, 3))
    for part in (1, 8, 200):
        gone = (film - spectral.fade(film, part, part)).sum()
        assert abs(gone - film.sum() * part / 256) < 4 * np.sqrt(film.size / 4)
    assert not spectral.fade(film, 256, 0).any()


def test_short_launches_give_the_same_film():
    """Paths wait in memory between two launches, and none ends because it is long."""
    whole, short = (spectral.run(Host(seed=seed), n) for seed, n in ((None, 64), (1, 3)))
    assert all((whole[name] == short[name]).all() for name in whole)


def test_the_stress_kernel_meets_all_materials():
    count, hits = spectral.THREADS * spectral.PATHS, set()
    for n, pose in enumerate(spectral.POSES[: spectral.IMAGES]):
        scene, numbers = spectral.scene(*pose), np.arange(n * count, (n + 1) * count)
        for lines in spectral.follow(None, scene, numbers, spectral.SEED):
            hits |= set(lines.hit[lines.after.any(0)])
    assert hits > set(range(WALLS, len(spectral.scene().shapes)))
