"""A coffee maker in the light of three lamps, for path.pcc. It is read from the files of the scene.

"Coffee Maker" by cekuhnen, http://www.blendswap.com/blends/view/81696, as a scene for Mitsuba by
Benedikt Bitterli, https://benedikt-bitterli.me/resources/. License: CC BY 3.0,
https://creativecommons.org/licenses/by/3.0/
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from programs.render import mitsuba, tree

# The numbers of path.pcc
MATERIALS = ("Plastic_Orange", "Plastic_Black", "Glass", "Metal", "Floor", "")
LAMP = len(MATERIALS) - 1
NODES, TRIANGLES, DIMENSIONS = 32768, 212992, 32

AXIS = [("x", "<i4"), ("y", "<i4"), ("z", "<i4")]
CAMERA = [("middle", AXIS), ("right", AXIS), ("down", AXIS), ("at", "<i4", 3)]
LAMPS = [("at", "<i4", 3), ("u", "<i4", 3), ("v", "<i4", 3), ("normal", "<i4", 3), ("area", "<i4")]
SURFACE = [("normals", "<u4", 3), ("material", "<u4")]
PATH = 128  # bytes
LONGEST = 1000  # steps of an edge
# Two pixels are mixed if they differ less than this many times the noise, and how that goes on from
# one pass to the next
FILTER, FILTER_NEXT = 6.0, 0.6


def layout(width: int, height: int) -> np.dtype:
    """The own memory of path.pcc for a picture of this size."""
    tiles, pixels = width * height // 64, width * height
    return np.dtype(
        [
            # The parameters of the kernels
            ("shade", "<u4", 10),
            ("trace", "<u4", 5),
            ("mean", "<u4", 6),
            ("smooth", "<u4", (3, 5)),
            ("show", "<u4", 3),
            ("next", "<u4"),
            ("camera", CAMERA),
            ("lamps", LAMPS, 3),
            ("steps", "<u4", DIMENSIONS),
            ("nodes", "<u4", (NODES, 16)),
            ("surfaces", SURFACE, TRIANGLES),
            ("corners", "<u2", (TRIANGLES, 9)),
            # From here on it is written by the kernels
            ("noise", "<u4", 3),
            ("list", "<u4", tiles),
            ("levels", "<f2", tiles),
            ("colors", "<u2", (2, pixels, 4)),
            ("paths", "<u4", (pixels, PATH // 4)),
        ],
        align=True,
    )


@dataclass(frozen=True)
class Packed:
    camera: np.ndarray
    lamps: np.ndarray
    steps: np.ndarray
    nodes: np.ndarray
    surfaces: np.ndarray
    corners: np.ndarray

    size: tuple[int, int] = (192, 240)

    def memory(self, base: int) -> bytes:
        """What the host writes into the own memory of path.pcc, which starts at `base`."""
        whole = layout(*self.size)
        memory = np.zeros((), whole)
        for name in ("camera", "lamps", "steps"):
            memory[name] = getattr(self, name)
        for name in ("nodes", "surfaces", "corners"):
            part = getattr(self, name)
            memory[name][: len(part)] = part
        at = {name: base + field[1] for name, field in (whole.fields or {}).items()}
        first, second = at["colors"], at["colors"] + 8 * self.size[0] * self.size[1]
        parts = ("list", "paths", "corners", "surfaces", "camera", "lamps", "steps")
        memory["shade"] = [*(at[name] for name in parts), *self.size, 0]
        memory["trace"] = [at[name] for name in ("list", "nodes", "corners", "paths")] + [0]
        memory["mean"] = [at["paths"], first, at["levels"], at["noise"], at["list"], 0]
        places = [(first, second), (second, first), (first, second)]
        for n, (before, after) in enumerate(places):
            strength = fixed(FILTER * FILTER_NEXT**n, 16)
            memory["smooth"][n] = [before, after, at["levels"], 1 << n, strength]
        memory["show"] = [second, 0, 0]
        memory["next"] = base
        return memory.tobytes()[: at["noise"] - base]


def fixed(a: np.ndarray | float, bits: int) -> np.ndarray:
    return np.rint(np.asarray(a) * 2.0**bits).astype(np.int64).astype(np.int32)


def octahedron(normals: np.ndarray) -> np.ndarray:
    """Directions as two half words. `direction` in path.pcc unpacks them."""
    n = normals / np.abs(normals).sum(-1, keepdims=True)
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    back = np.maximum(-z, 0)
    # What the kernel takes away again
    flat = np.stack([np.where(x < 0, x - back, x + back), np.where(y < 0, y - back, y + back)], -1)
    folded = np.where((z < 0)[..., None], np.stack([1 - abs(y), 1 - abs(x)], -1), abs(flat))
    flat = np.where(n[..., :2] < 0, -folded, folded)
    half = np.rint(flat * 32767).astype(np.int64) & 0xFFFF
    return (half[..., 0] | half[..., 1] << 16).astype(np.uint32)


def split(corners: np.ndarray, normals: np.ndarray, longest: float) -> tuple[np.ndarray, ...]:
    """Triangles without long edges, and the number that each had before.

    The kernels find the place of a hit to about 1/1000 of an edge, and the next ray starts 3 steps
    above it. So with long edges some rays would start behind their own surface. Neighbors split the
    edge between them at the same point.
    """
    number, done = np.arange(len(corners)), []
    while len(corners):
        sides = np.linalg.norm(corners[:, [1, 2, 0]] - corners, axis=2)
        long = sides.max(1) > longest
        done.append((corners[~long], normals[~long], number[~long]))
        first = sides[long].argmax(1)
        turn = (first[:, None] + [0, 1, 2]) % 3
        a, b = (np.take_along_axis(x[long], turn[..., None], 1) for x in (corners, normals))
        parts = []
        for x in (a, b):
            middle = (x[:, 0] + x[:, 1]) / 2
            left, right = x.copy(), x.copy()
            left[:, 1], right[:, 0] = middle, middle
            parts.append(np.concatenate([left, right]))
        corners, normals = parts
        number = np.tile(number[long], 2)
    whole = [np.concatenate(part) for part in zip(*done, strict=True)]
    return whole[0], whole[1], whole[2]


def pack_camera(model: mitsuba.Model, found: tree.Tree, width: int, height: int) -> np.ndarray:
    """The slopes along z of the ray through the middle of the picture, and what half a pixel
    adds."""
    turn, half = model.camera[:3, :3], np.tan(np.radians(model.field) / 2) / width
    middle = turn[:, 2]
    if abs(middle[2]) < 0.9:
        raise ValueError("the camera must look along z")
    slopes = np.stack([middle, -turn[:, 0] * half, -turn[:, 1] * half]) / abs(middle[2])
    slopes[1:, 2] *= np.sign(middle[2])  # what it adds to the length along z
    camera = np.zeros((), CAMERA)
    for name, slope in zip(("middle", "right", "down"), slopes, strict=True):
        camera[name] = tuple(fixed(slope, 24))
    camera["at"] = fixed((model.camera[:3, 3] - found.low) / found.step, 16)
    return camera


def pack_lamps(model: mitsuba.Model, found: tree.Tree) -> np.ndarray:
    lamps = np.zeros(3, LAMPS)
    meshes = [mesh for mesh in model.meshes if mesh.light]
    for lamp, mesh in zip(lamps, meshes, strict=True):
        first, second, third, fourth = *mesh.corners[0], mesh.corners[1, 2]
        u, v = ((side / 2 / found.step / 1024) for side in (second - first, fourth - first))
        lamp["at"] = fixed(((first + third) / 2 - found.low) / found.step, 16)
        lamp["u"], lamp["v"], lamp["normal"] = (fixed(a, 16) for a in (u, v, mesh.normals[0, 0]))
        lamp["area"] = fixed(4 * np.linalg.norm(u) * np.linalg.norm(v), 16)
    return lamps


def spread(count: int = DIMENSIONS) -> np.ndarray:
    """Steps for two random numbers each. The first multiples of any two steps lie far from each
    other."""
    random = np.random.default_rng(1)
    n = np.arange(1, 1024)[:, None]

    def away(steps: np.ndarray) -> np.ndarray:
        return np.minimum(n * steps % 65536, -n * steps % 65536) / 65536  # [multiple, step]

    chosen: list[int] = []
    while len(chosen) < 2 * count:
        steps = random.integers(0, 1 << 16, 3000) | 1
        new = away(steps)
        worst = (new * n * 2).min(0)
        for old in chosen:
            pair = np.hypot(new, away(np.array([old]))) * np.sqrt(n)
            worst = np.minimum(worst, pair.min(0))
        chosen.append(int(steps[worst.argmax()]))
    pairs = np.array(chosen, np.uint32).reshape(-1, 2)
    return pairs[:, 0] << 16 | pairs[:, 1]


def pack(model: mitsuba.Model, width: int = 192, height: int = 240) -> Packed:
    corners = np.concatenate([mesh.corners for mesh in model.meshes])
    normals = np.concatenate([mesh.normals for mesh in model.meshes])
    numbers = [MATERIALS.index("" if mesh.light else mesh.material) for mesh in model.meshes]
    material = np.repeat(numbers, [len(mesh.corners) for mesh in model.meshes])
    size = float((corners.max((0, 1)) - corners.min((0, 1))).max())
    corners, normals, before = split(corners, normals, LONGEST * size / tree.LAST)
    material = material[before]
    found = tree.build(corners)
    if len(found.nodes) > NODES or len(found.corners) > TRIANGLES:
        count = f"{len(found.nodes)} nodes and {len(found.corners)} triangles"
        raise ValueError(f"{count} are too many")
    surfaces = np.zeros(len(found.order), SURFACE)
    surfaces["normals"] = octahedron(normals[found.order])
    surfaces["material"] = material[found.order]
    return Packed(
        pack_camera(model, found, width, height),
        pack_lamps(model, found),
        spread(),
        found.nodes,
        surfaces,
        found.corners.reshape(-1, 9),
        (width, height),
    )


def load(folder: Path, width: int = 192, height: int = 240) -> Packed:
    """From the folder with the unpacked files of the scene."""
    return pack(mitsuba.load(folder / "scene_v0.6.xml"), width, height)
