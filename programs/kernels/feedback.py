"""An image that feeds back into the next one: turned, enlarged, darkened, with new light on top.

It is written in the kernel language only, in feedback.pcc. All arithmetic is with integers.

Looks at: four loads for each pixel whose addresses follow a turned grid, so that few lanes share a
line, and arithmetic with two channels in one register.
"""

from functools import cache
from math import cos, sin
from pathlib import Path

import numpy as np

from host.launch import Arrays, Host
from lang.kernel import CompiledKernel

ABOUT = "Turns, enlarges and darkens the last 64 x 64 image, and adds new light. Four times."
SIZE, IMAGES, KEEP = 64, 4, 250
ALONG, ACROSS = (round(f(0.1) / 1.05 * 2**16) for f in (cos, sin))
LIGHTS = [(40, 30, 0xFF30A0FF), (24, 34, 0xFFFF8020), (32, 20, 0xFF40FF60), (35, 42, 0xFFF0F0F0)]


@cache
def kernel() -> CompiledKernel:
    return CompiledKernel.load(Path(__file__).with_suffix(".pcc"), "feedback")


def start() -> np.ndarray:
    y, x = np.mgrid[:SIZE, :SIZE].astype(np.uint32)
    return 0xFF000000 | (x * 4) | (y * 4) << 8 | ((x ^ y) * 4) << 16


def run(host: Host) -> Arrays:
    before, after = host.upload(start()), host.alloc(SIZE * SIZE)
    for x, y, light in LIGHTS:
        arguments = [before, after, SIZE, ALONG, ACROSS, KEEP << 8, x, y, light]
        host.launch(kernel(), arguments, (8, 8), (SIZE // 8, SIZE // 8))
        before, after = after, before
    return {"image": host.download(before, SIZE * SIZE).reshape(SIZE, SIZE)}


def reference() -> Arrays:
    image = start()
    row, column = np.mgrid[:SIZE, :SIZE]
    x, y = column - SIZE // 2, row - SIZE // 2
    from_x = x * ALONG - y * ACROSS + (SIZE // 2 << 16)
    from_y = x * ACROSS + y * ALONG + (SIZE // 2 << 16)
    left, top = from_x >> 16, from_y >> 16
    part_x, part_y = (from_x >> 8 & 255)[..., None], (from_y >> 8 & 255)[..., None]
    inside = (left >= 0) & (top >= 0) & (left < SIZE - 1) & (top < SIZE - 1)
    for light_x, light_y, light in LIGHTS:
        old = np.pad(image, 1)[..., None].view(np.uint8).astype(np.int64)  # so that all exist
        at = np.clip(top + 1, 0, SIZE), np.clip(left + 1, 0, SIZE)
        rows = [
            (old[at[0] + n, at[1]] * (256 - part_x) + old[at[0] + n, at[1] + 1] * part_x) >> 8
            for n in (0, 1)
        ]
        color = (rows[0] * (256 - part_y) + rows[1] * part_y >> 8) * KEEP >> 8
        color[~inside] = 0
        near = (column - light_x) ** 2 + (row - light_y) ** 2 < 20
        color[near] = np.array([light], "<u4").view(np.uint8)
        color[..., 3] = 255
        image = color.astype(np.uint8).view("<u4")[..., 0]
    return {"image": image}
