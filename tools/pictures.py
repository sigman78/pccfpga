"""Draw the pictures of README.md with the simulator, into docs/images/.

Usage: python -m tools.pictures [NAME ...] [--out FOLDER]

`mesh` and `particles` are images of `programs/display.py`, and `ball`, `julia` and `storm` are
pixel shaders in the kernel language. `spectral` has the scene of `programs/display.py`, but the
prism rests and nothing fades: RUNS simulations with different random numbers draw light at the same
time, and one launch shows their sum. The result is always the same.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from host import fixed
from host.fixed import Q16, Q24
from host.png import write_png
from lang.shader import CompiledShader
from programs import display
from programs.kernels import spectral
from shader.unit import SECOND, Layout, simulate

ROOT = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT = display.WIDTH, display.HEIGHT
IMAGES = {"mesh": 10, "particles": 12}  # which image of the demo
SHADERS = {"ball": 5.0, "julia": 14.0, "storm": 25.0}  # at which second
NAMES = (*IMAGES, *SHADERS, "spectral")
BLOCKS = {"trace": (32, 1), "show": (8, 8)}
RUNS, PATHS, THREADS, BOUNCES, GAIN = 20, 3, 512, 8, 14  # of `spectral`. PATHS for each thread


def demo(name: str) -> list[int]:
    """One image of a demo. The ones before it are drawn too, because particles depend on them."""
    machine, buffers = display.Simulated(), Layout(WIDTH, HEIGHT).buffers
    drawing = display.PROGRAMS[name](machine, buffers)
    for _ in range(IMAGES[name]):
        next(drawing)
    return machine.image(next(drawing)[0])


def shader(name: str) -> list[int]:
    at, compiled = SHADERS[name], CompiledShader.load(ROOT / "programs" / "shaders" / f"{name}.pcc")
    return simulate(compiled, WIDTH, HEIGHT, round(at * 59.5), round(at * SECOND))[0]


def light(seed: int) -> np.ndarray:
    """The film after some paths of light, with 3 words for each pixel."""
    machine, scene = display.Simulated(), display.room()
    p = display.Program(machine, spectral.kernels(), BLOCKS)
    colors, waiting = p.upload(spectral.spectrum()), p.alloc(1)
    rays = p.upload(np.zeros((THREADS, 4), np.int32))
    state = p.upload(np.tile(np.array([0, spectral.NONE, 0, 0], np.uint32), (THREADS, 1)))
    film = p.upload(np.zeros(3 * WIDTH * HEIGHT, np.uint32))
    lamp, shapes = p.upload(spectral.words(scene.lamp)), p.upload(scene.numbers())
    args = [shapes, p.upload(scene.kinds()), lamp, colors, rays, state, film, waiting]
    args += [len(scene.shapes), WIDTH, WIDTH // 4 << Q16, THREADS, seed, PATHS, BOUNCES]
    while True:
        p.write(waiting, np.zeros(1, np.uint32))
        p.launch("trace", args, (THREADS // 32, 1))
        p.finish()
        if not machine.read(waiting, 1)[0]:
            return np.array(machine.read(film, 3 * WIDTH * HEIGHT), np.uint32)


def show(light: np.ndarray) -> list[int]:
    """The image of a film."""
    machine, scene = display.Simulated(), display.room()
    p = display.Program(machine, spectral.kernels(), BLOCKS)
    buffer = Layout(WIDTH, HEIGHT).buffers[0]
    exposure = spectral.exposure(RUNS * PATHS * THREADS, GAIN)
    args = [p.upload(light), buffer, p.upload(scene.numbers()), p.upload(scene.kinds())]
    args += [len(scene.shapes), WIDTH, fixed.constant(4 / WIDTH, Q24), exposure, 0, 0]
    p.launch("show", args, (WIDTH // 8, HEIGHT // 8))
    p.finish()
    return machine.image(buffer)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("names", nargs="*", metavar="NAME", help=f"{', '.join(NAMES)}")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "images", metavar="FOLDER")
    args = parser.parse_args()
    if unknown := set(args.names) - set(NAMES):
        parser.error(f"unknown: {', '.join(sorted(unknown))}")

    def save(name: str, pixels: list[int]) -> None:
        path = args.out / f"{name}.png"
        write_png(path, WIDTH, HEIGHT, pixels, scale=2)
        print(path, flush=True)

    names = args.names or NAMES
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 1) - 4)) as pool:
        films = [pool.submit(light, 100 + n) for n in range(RUNS)] if "spectral" in names else []
        drawn = {
            n: pool.submit(demo if n in IMAGES else shader, n) for n in names if n in NAMES[:-1]
        }
        for name, pixels in drawn.items():
            save(name, pixels.result())
        if films:
            total = sum(film.result().astype(np.uint64) for film in films)
            save("spectral", pool.submit(show, total.astype(np.uint32)).result())


if __name__ == "__main__":
    main()
