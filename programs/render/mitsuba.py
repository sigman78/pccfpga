"""Read a scene of the renderer Mitsuba 0.6: camera, meshes, materials and lights.

Only what the scenes of https://benedikt-bitterli.me/resources need: `obj` and `rectangle`.
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Mesh:
    material: str
    corners: np.ndarray  # [triangle, corner, axis]
    normals: np.ndarray  # the same, for smooth surfaces
    light: tuple[float, ...] = ()  # what it sends out, or nothing


@dataclass(frozen=True)
class Model:
    # 4 x 4, from the camera to the scene. It looks along +z, and +x is on the left
    camera: np.ndarray
    field: float  # of view, from left to right, in degrees
    size: tuple[int, int]
    meshes: tuple[Mesh, ...]


def matrix(element: ET.Element | None) -> np.ndarray:
    found = None if element is None else element.find("transform/matrix")
    if found is None:
        return np.eye(4)
    return np.array(found.attrib["value"].split(), float).reshape(4, 4)


def value(element: ET.Element, name: str) -> str:
    return next(e.attrib["value"] for e in element if e.attrib.get("name") == name)


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Corners and normals of all triangles. Every corner must have a normal."""
    points, normals, faces = [], [], []
    for line in path.read_text().splitlines():
        kind, _, rest = line.partition(" ")
        if kind == "v":
            points.append(rest.split()[:3])
        elif kind == "vn":
            normals.append(rest.split()[:3])
        elif kind == "f":
            corners = [corner.split("/") for corner in rest.split()]
            at = [(int(c[0]) - 1, int(c[2]) - 1) for c in corners]
            faces += [(at[0], at[n], at[n + 1]) for n in range(1, len(at) - 1)]
    at = np.array(faces)
    return np.array(points, float)[at[..., 0]], np.array(normals, float)[at[..., 1]]


def load(path: Path) -> Model:
    root = ET.parse(path).getroot()
    sensor = root.find("sensor")
    if sensor is None:
        raise ValueError(f"{path}: no camera")
    film = sensor.find("film")
    meshes = []
    for shape in root.iter("shape"):
        if shape.attrib["type"] == "obj":
            corners, normals = read_obj(path.parent / value(shape, "filename"))
        elif shape.attrib["type"] == "rectangle":
            square = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
            corners = square[[[0, 1, 2], [0, 2, 3]]]
            normals = np.broadcast_to([0.0, 0.0, 1.0], corners.shape)
        else:
            raise ValueError(f"{path}: a shape of the type {shape.attrib['type']}")
        to_world = matrix(shape)
        turn = to_world[:3, :3]
        corners = corners @ turn.T + to_world[:3, 3]
        normals = normals @ np.linalg.inv(turn)
        normals = normals / np.linalg.norm(normals, axis=2, keepdims=True)
        reference, emitter = shape.find("ref"), shape.find("emitter")
        light = ()
        if emitter is not None:
            light = tuple(float(v) for v in value(emitter, "radiance").split(","))
        material = "" if reference is None else reference.attrib["id"]
        meshes.append(Mesh(material, corners, normals, light))
    size = (800, 600) if film is None else (int(value(film, "width")), int(value(film, "height")))
    return Model(matrix(sensor), float(value(sensor, "fov")), size, tuple(meshes))
