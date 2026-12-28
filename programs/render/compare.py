"""Split the error of a picture into noise, blotches and drift.

The error is the difference from a clean picture, in levels of the display from 0 to 255. Three
filters cut it into parts by their size, and never mix two kinds of surfaces:

- noise changes from pixel to pixel. More paths remove it, if the picture is not filtered.
- blotches are 4 to 32 pixels wide. Mostly they are noise that the filter has spread.
- drift is wider than that. More paths do not remove it, so it is a fault of the kernels or of the
  filter.

A filter also makes edges softer. That error is as small as noise, so it counts as noise here. To
see it alone, filter the clean picture and split the error of the result.
"""

from dataclasses import dataclass

import numpy as np

NARROW, WIDE = 2.0, 12.0  # pixels, the standard deviations of the two filters


@dataclass(frozen=True)
class Parts:
    """Each is [row, column, color] in levels of the display. The sum of all three is the error."""

    noise: np.ndarray
    blotches: np.ndarray
    drift: np.ndarray

    def rms(self, where: np.ndarray | None = None) -> tuple[float, ...]:
        parts = (self.noise, self.blotches, self.drift)
        parts = (*parts, sum(parts))
        chosen = [p if where is None else p[where] for p in parts]
        return tuple(float(np.sqrt(np.mean(p**2))) for p in chosen)


def shown(light: np.ndarray) -> np.ndarray:
    """Light as the levels of an sRGB display, not rounded."""
    light = np.clip(light, 0, 1)
    curve = 1.055 * np.maximum(light, 1e-9) ** (1 / 2.4) - 0.055
    return 255 * np.where(light <= 0.0031308, 12.92 * light, curve)


def blur(image: np.ndarray, deviation: float) -> np.ndarray:
    """A Gaussian. What lies outside of the image counts as 0."""
    reach = int(3 * deviation + 1)
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / deviation) ** 2)
    for axis in (0, 1):
        image = np.apply_along_axis(np.convolve, axis, image, kernel / kernel.sum(), "same")
    return image


def apart(error: np.ndarray, surface: np.ndarray, deviation: float) -> np.ndarray:
    """A blurred error, each kind of surface for itself."""
    found = np.zeros_like(error)
    for kind in np.unique(surface):
        mask = (surface == kind).astype(float)
        weight = np.maximum(blur(mask, deviation), 1e-6)
        for color in range(error.shape[2]):
            mean = blur(error[..., color] * mask, deviation) / weight
            found[..., color] += mean * mask
    return found


def split(picture: np.ndarray, clean: np.ndarray, surface: np.ndarray) -> Parts:
    """`picture` and `clean` are levels, and `surface` is a number for each pixel."""
    error = picture - clean
    narrow = apart(error, surface, NARROW)
    wide = apart(error, surface, WIDE)
    return Parts(error - narrow, narrow - wide, wide)
