"""The path tracer: its kernels fit, the scene is packed as they read it, and errors are split."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from pathtracer import coffee, compare, mitsuba, tree
from pathtracer.__main__ import FOLDER, SOURCE, sized
from pathtracer.bench import counting
from shader.scene import Scene
from shader.unit import Layout
from sim.core import read_hex

WORDS = 2048  # of the instruction memory
MEMORY = 1 << 25


@pytest.mark.parametrize("change", [str, counting])
@pytest.mark.parametrize(("width", "height"), [(320, 240), (640, 480)])
def test_kernels_fit(tmp_path: Path, width: int, height: int, change: Callable[[str], str]) -> None:
    path = tmp_path / "path.pcc"
    path.write_text(sized(change(SOURCE.read_text("utf-8")), width, height), "utf-8")
    scene = Scene.load(path)
    across = height * 4 // 5
    assert scene.memory_bytes == coffee.layout(across, height).itemsize
    assert Layout(width, height).own + scene.memory_bytes <= MEMORY
    kernels = scene.kernel, *scene.others
    assert sum(len(read_hex(kernel.program().hex())) for kernel in kernels) <= WORDS


def test_the_scene_is_complete() -> None:
    scene = mitsuba.load(FOLDER / "scene_v0.6.xml")
    assert sum(len(mesh.corners) for mesh in scene.meshes) == 235_271
    assert sum(bool(mesh.light) for mesh in scene.meshes) == 3
    assert {mesh.material for mesh in scene.meshes if not mesh.light} <= {*coffee.MATERIALS}


def model() -> mitsuba.Model:
    """A camera that is tilted by 3 degrees and looks along -z."""
    tilt = np.radians(3)
    camera = np.eye(4)
    camera[:3, 0] = -1, 0, 0
    camera[:3, 1] = 0, np.cos(tilt), -np.sin(tilt)
    camera[:3, 2] = 0, -np.sin(tilt), -np.cos(tilt)
    return mitsuba.Model(camera, 25.0, (4, 5), ())


def test_camera_of_a_tilted_view() -> None:
    """The slopes that `shade` computes are those of the exact rays, in the corners as well."""
    width, height = 384, 480
    scene = model()
    found = tree.Tree(*(np.zeros(1),) * 3, np.zeros(3), 1.0)
    packed = coffee.pack_camera(scene, found, width, height)
    middle, right, down = (np.array(packed[n].item()) / 2**24 for n in ("middle", "right", "down"))
    turn, half = scene.camera[:3, :3], np.tan(np.radians(scene.field) / 2) / width
    for x, y in ((0, 0), (width - 1, 0), (0, height - 1), (200, 100), (width - 1, height - 1)):
        across, along = 2 * x + 1 - width, 2 * y + 1 - height
        more = across * right[2] + along * down[2]
        slopes = (middle + across * right + along * down)[:2] * (1 - more + more * more)
        ray = turn[:, 2] - turn[:, 0] * half * across - turn[:, 1] * half * along
        assert np.abs(slopes - ray[:2] / abs(ray[2])).max() < 0.02 * 2 * half  # of a pixel


def test_split_keeps_the_surface() -> None:
    corners = np.array(
        [[[0, 0, 0], [8, 0, 0], [0, 6, 0]], [[0, 0, 1], [1, 0, 1], [0, 1, 1]]], float
    )
    normals = np.zeros_like(corners) + [0, 0, 1]
    small, _, number = coffee.split(corners, normals, 2.0)

    def area(c: np.ndarray) -> np.ndarray:
        return np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1) / 2

    assert np.linalg.norm(small[:, [1, 2, 0]] - small, axis=2).max() <= 2
    assert np.allclose(np.bincount(number, area(small)), area(corners))


def test_tree_holds_every_triangle() -> None:
    """Each triangle is in one leaf, inside of all boxes above it, and a ray finds what is there."""
    rng = np.random.default_rng(1)
    corners = rng.integers(0, 1000, (500, 1, 3)) + rng.integers(0, 40, (500, 3, 3))
    corners[7] = corners[7, 0]  # without area
    corners[20:30] = corners[20]  # all in one place
    found = tree.build(corners.astype(float))
    assert sorted(found.order) == [n for n in range(500) if n != 7]
    seen: list[int] = []

    def visit(number: int, low: np.ndarray, high: np.ndarray) -> None:
        node = found.nodes[number].astype(int)
        for n in range(tree.WIDTH):
            child, sides = node[12 + n], node[n:12:4]
            if child == tree.NOTHING:
                continue
            inner = sides & 0xFFFF, sides >> 16
            assert (inner[0] >= low).all() and (inner[1] <= high).all()
            if child < tree.LEAF:
                visit(child, *inner)
                continue
            first = child & (1 << tree.COUNT_SHIFT) - 1
            count = (child >> tree.COUNT_SHIFT & 3) + 1
            seen.extend(range(first, first + count))
            inside = found.corners[first : first + count].astype(int)
            assert (inside > inner[0]).all() and (inside < inner[1]).all()

    visit(0, np.zeros(3, int), np.full(3, tree.LAST))
    assert seen == list(range(499))
    assert tree.deepest(found.nodes) <= tree.DEPTH


def test_the_stack_is_as_deep_as_the_tree_may_be() -> None:
    assert f"const DEPTH = {tree.DEPTH};" in SOURCE.read_text("utf-8")


def test_error_is_split_by_size() -> None:
    rng = np.random.default_rng(1)
    clean = np.full((96, 96, 3), 100.0)
    surface = np.zeros((96, 96), int)
    surface[:, 48:] = 1
    noise = rng.normal(0, 5, clean.shape)
    shift = np.where(surface[..., None] == 1, 8.0, 0.0)
    parts = compare.split(clean + noise + shift, clean, surface)
    assert np.allclose(parts.noise + parts.blotches + parts.drift, noise + shift)
    assert parts.rms(surface == 0)[0] == pytest.approx(5, rel=0.05)
    # The other surface does not see the shift
    assert parts.rms(surface == 1)[2] == pytest.approx(8, rel=0.05)
    assert parts.rms(surface == 0)[2] < 0.5
