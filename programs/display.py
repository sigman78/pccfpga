"""Show `mesh`, `particles` and `spectral` on the display of the board, in motion and at full size.

Usage: python -m programs.display [NAME ...] --board PORT [--seconds S] [--check]
       python -m programs.display [NAME ...] [--images N]

The kernels are those of the stress kernels. Without `--board`, the simulator draws N images into
build/stress/. All kernels of a program are loaded at once. An image takes several plain launches,
and then the display gets its address. There are three framebuffers in turn, so nothing is shown
half done. `--check` compares the first images with the simulator, bit for bit.
"""

import argparse
import struct
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from host import fixed
from host.fixed import Q16, Q24
from host.png import write_png
from lang.kernel import CompiledKernel
from programs.kernels import mesh, particles, spectral
from programs.kernels.spectral import Scene
from shader.unit import (
    TARGET,
    Control,
    Layout,
    Register,
    Status,
    describe,
    load_kernel,
)
from sim.core import Core, KernelDescriptor
from sim.memory import Memory

ROOT = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT = 320, 240
FIRST, BYTES = 1 << 20, 4 << 20  # of the memory for buffers. The framebuffers are before it


class Machine(Protocol):
    """The simulator or the board."""

    def load(self, words: Sequence[int], kernels: Sequence[KernelDescriptor]) -> None: ...
    def write(self, address: int, words: list[int]) -> None: ...
    def read(self, address: int, count: int) -> Sequence[int]: ...
    def launch(self, kernel: KernelDescriptor) -> int: ...


class Program:
    """Kernels that are in the program memory together, and the buffers of their launches."""

    def __init__(self, machine: Machine, kernels: dict[str, CompiledKernel]):
        self.machine, self.kernels, self.next = machine, kernels, FIRST
        self.words: list[int] = []
        self.entry: dict[str, int] = {}
        for name, kernel in kernels.items():
            self.entry[name] = len(self.words)
            self.words += kernel.program().words()
        self.consts: dict[tuple[int, ...], int] = {}
        loaded = [self.describe(n, k.size or (8, 1), (1, 1), 0, 0) for n, k in kernels.items()]
        machine.load(self.words, loaded)

    def alloc(self, count: int) -> int:
        address = self.next
        self.next += (4 * count + 63) // 64 * 64
        if self.next > FIRST + BYTES:
            raise ValueError("the buffers do not fit")
        return address

    def upload(self, array: np.ndarray) -> int:
        address = self.alloc((array.nbytes + 3) // 4)
        self.write(address, array)
        return address

    def write(self, address: int, array: np.ndarray) -> None:
        data = array.tobytes()
        data += bytes(-len(data) % 4)
        self.machine.write(address, list(struct.unpack(f"<{len(data) // 4}I", data)))

    def describe(
        self, name: str, block: tuple[int, int], grid: tuple[int, int], const: int, size: int
    ) -> KernelDescriptor:
        kernel = self.kernels[name]
        kernel.check_size(block)
        return KernelDescriptor(
            entry_pc=self.entry[name],
            block_dim=block,
            grid_dim=grid,
            vgpr_count=kernel.program().vgpr_count,
            lds_bytes=kernel.lds_bytes,
            const_base=const,
            const_size=size,
        )

    def launch(
        self, name: str, args: Sequence[int], block: tuple[int, int], grid: tuple[int, int]
    ) -> int:
        """Launch a kernel. Equal arguments are sent only once."""
        key = tuple(int(a) & 0xFFFFFFFF for a in args)
        if key not in self.consts:
            self.consts[key] = self.upload(np.array(key, np.uint32))
        kernel = self.describe(name, block, grid, self.consts[key], 4 * len(key))
        return self.machine.launch(kernel)


def draw_mesh(machine: Machine, buffers: Sequence[int]) -> Iterator[tuple[int, int]]:
    """Draws one image after the other. Gives the address of each, and the cycles it took."""
    p = Program(machine, mesh.kernels())
    corners, triangles = mesh.scene()
    count, tiles = len(triangles), (WIDTH // mesh.TILE, HEIGHT // mesh.TILE)
    bins_count = tiles[0] * tiles[1]
    source, indices = p.upload(mesh.words(corners)), p.upload(triangles.astype(np.uint16))
    screen, values = p.alloc(2 * len(corners)), p.alloc(6 * len(corners))
    records, bins = p.alloc(32 * count), p.alloc(bins_count * mesh.CAPACITY // 2)
    counts, places = p.alloc(bins_count), [p.alloc(18), p.alloc(18)]
    textures, keys = p.upload(mesh.textures()), p.alloc(WIDTH * HEIGHT)
    split = 2 * mesh.AROUND * mesh.ACROSS
    image = 0
    while True:
        buffer, angle = buffers[image % 3], 2 * np.pi * image / 240
        c, s = np.cos(2 * angle), np.sin(2 * angle)
        turn = mesh.turned(-35 + 18 * np.sin(angle), 20 * np.cos(angle))
        turn = turn @ [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        cycles = 0
        p.write(counts, np.zeros(bins_count, np.uint32))
        for place, (first, size, numbers) in zip(
            places, mesh.objects(WIDTH, HEIGHT, turn), strict=True
        ):
            p.write(place, mesh.words(numbers))
            args = [source, place, screen, values, first, size]
            cycles += p.launch("transform", args, (32, 1), (-(-size // 32), 1))
        args = [indices, screen, values, records, counts, bins, count, WIDTH, HEIGHT, mesh.CAPACITY]
        cycles += p.launch("setup", args, (32, 1), (-(-count // 32), 1))
        args = [records, counts, bins, textures, buffer, keys, WIDTH, mesh.CAPACITY, split]
        cycles += p.launch("tile", args, (mesh.TILE, 4), tiles)
        yield buffer, cycles
        image += 1


def draw_particles(machine: Machine, buffers: Sequence[int]) -> Iterator[tuple[int, int]]:
    """The same for the particles. The centers move, or all would come to rest."""
    p = Program(machine, particles.kernels())
    count, rng = 1024, np.random.default_rng(5)
    place = rng.uniform((2, 2), (WIDTH - 2, HEIGHT - 2), (count, 2))
    position = p.upload(mesh.words(place))
    speed = p.upload(np.round(rng.normal(0, 0.6, (count, 2)) * 2**Q24).astype(np.int32))
    inverse_mass = p.upload((1 / np.exp2(rng.uniform(-1, 3, count))).astype(np.float16))
    middle = particles.CENTERS[:, :2] * (WIDTH / particles.WIDTH)
    centers, center = len(middle), p.alloc(2 * len(middle))
    strength = p.upload((particles.CENTERS[:, 2] * 12).astype(np.float16))
    light = p.upload(np.zeros(2 * WIDTH * HEIGHT, np.uint32))
    walls = [WIDTH - 1 << Q16, HEIGHT - 1 << Q16]
    walls += [fixed.constant(x, Q24) for x in (particles.GRAVITY, particles.DRAG)]
    image = 0
    while True:
        buffer = buffers[image % 3]
        angle = image / 60 * np.array([1.1, -0.8, 0.6, 1.3])
        p.write(center, mesh.words(middle + 28 * np.stack([np.cos(angle), np.sin(angle)], -1)))
        state = [position, speed, inverse_mass, center, strength, centers, 1, *walls]
        cycles = p.launch("move", state, (32, 1), (count // 32, 1))
        args = [position, speed, light, WIDTH]
        cycles += p.launch("splat", args, (32, 1), (count // 32, 1))
        args = [light, buffer, center, strength, centers, WIDTH]
        cycles += p.launch("show", args, (8, 8), (WIDTH // 8, HEIGHT // 8))
        yield buffer, cycles
        image += 1


def wander(image: int) -> tuple[np.ndarray, float]:
    """Where the prism is: it rests for a while, and then moves on to another place."""
    stay, move = 28, 12  # images

    def place(n: int) -> np.ndarray:
        """The way from the middle, and the turn in radians"""
        most = (0.08, 0.08, 0.2)
        return np.random.default_rng(n).uniform(-1, 1, 3) * most if n else np.zeros(3)

    n, part = divmod(image, stay + move)
    part = max(part - stay, 0) / move
    now = place(n) + (place(n + 1) - place(n)) * part * part * (3 - 2 * part)
    return now[:2], float(now[2])


def room(shift: Sequence[float] = (0, 0), turn: float = 0) -> Scene:
    """The scene of the demo, which is not the one that is measured. The lens collects the rainbow,
    and a mirror above the prism catches its reflection in some places."""
    angle, glass = np.radians(-24), (1.5, 0.01)
    shapes = [*spectral.walls(spectral.ROUGH, 0.25), *spectral.prism(shift, turn)]
    shapes += [spectral.ball((0.62, 2.5), 0.3, glass)]
    shapes += spectral.lens((2.75, 2.05), 0.8, 0.3, glass, 0.42)
    shapes += [spectral.line((1.0, 0.35), (1.9, 0.2), spectral.MIRROR)]
    return Scene(shapes, [0.12, 1.8, np.cos(angle), np.sin(angle), 0.07, 0.01])


def draw_spectral(machine: Machine, buffers: Sequence[int]) -> Iterator[tuple[int, int]]:
    """The same for light behind a prism that moves now and then. Each image adds paths to the film.

    All of them end before the prism moves, so each image is right on average for its own scene.
    What the display shows is their mean, in which older ones count less.
    """
    p = Program(machine, spectral.kernels())
    threads, paths, bounces, fade = 512, 1, 8, 10
    colors, waiting = p.upload(spectral.spectrum()), p.alloc(1)
    rays = p.upload(np.zeros((threads, 4), np.int32))
    state = p.upload(np.tile(np.array([0, spectral.NONE, 0, 0], np.uint32), (threads, 1)))
    film = p.upload(np.zeros(3 * WIDTH * HEIGHT, np.uint32))
    first = room()
    count, lamp = len(first.shapes), p.upload(spectral.words(first.lamp))
    shapes, kinds = p.alloc(8 * count), p.upload(first.kinds())
    # These change with each image. Program.launch would keep a copy of all of them.
    trace_args, show_args = p.alloc(15), p.alloc(10)
    unit = fixed.constant(4 / WIDTH, Q24)
    image, total = 0, 0.0
    while True:
        buffer, cycles = buffers[image % 3], 0
        p.write(shapes, room(*wander(image)).numbers())
        args = [shapes, kinds, lamp, colors, rays, state, film, waiting, count, WIDTH]
        args += [WIDTH // 4 << Q16, threads, spectral.SEED, paths * (image + 1), bounces]
        p.write(trace_args, np.array(args, np.uint32))
        while True:
            p.write(waiting, np.zeros(1, np.uint32))
            trace = p.describe("trace", (32, 1), (threads // 32, 1), trace_args, 4 * len(args))
            cycles += machine.launch(trace)
            if not machine.read(waiting, 1)[0]:
                break
        total += threads * paths
        args = [film, buffer, shapes, kinds, count, WIDTH, unit]
        args += [spectral.exposure(total, 14), fade, image]
        p.write(show_args, np.array(args, np.uint32))
        show = p.describe("show", (8, 8), (WIDTH // 8, HEIGHT // 8), show_args, 4 * len(args))
        cycles += machine.launch(show)
        total *= 1 - fade / 256
        yield buffer, cycles
        image += 1


PROGRAMS = {"mesh": draw_mesh, "particles": draw_particles, "spectral": draw_spectral}


class Simulated:
    def __init__(self) -> None:
        self.memory = Memory(size=FIRST + BYTES)
        self.memory.alloc(FIRST + BYTES - self.memory.alloc(4))
        self.words: list[int] = []

    def load(self, words: Sequence[int], kernels: Sequence[KernelDescriptor]) -> None:
        self.words = list(words)

    def write(self, address: int, words: list[int]) -> None:
        self.memory.write(address, struct.pack(f"<{len(words)}I", *words))

    def read(self, address: int, count: int) -> Sequence[int]:
        return struct.unpack(f"<{count}I", self.memory.read(address, 4 * count))

    def launch(self, kernel: KernelDescriptor) -> int:
        Core(self.words, kernel, self.memory, target=TARGET).run()
        return 0

    def image(self, buffer: int) -> list[int]:
        return list(self.read(buffer, WIDTH * HEIGHT))


class OnBoard:
    def __init__(self, port: str):
        from programs.shaders.gallery import SHADERS
        from shader.board import Board  # needs pyserial

        self.board = Board(port)
        if (self.board.width, self.board.height) != (WIDTH, HEIGHT):
            raise ValueError(f"the display must have {WIDTH} x {HEIGHT} pixels")
        self.board.port.set_low_latency_mode(True)
        # The display stays dark until an image has been drawn.
        self.board.load(SHADERS["gradient"])
        self.board.launch(Control.IMAGE)
        self.refreshes = 0

    def load(self, words: Sequence[int], kernels: Sequence[KernelDescriptor]) -> None:
        for kernel in kernels:
            writes = load_kernel(words, kernel)  # checks the limits of the target
        for address, data in writes:
            self.board.write(address, data)

    def write(self, address: int, words: list[int]) -> None:
        self.board.write(address, words)

    def read(self, address: int, count: int) -> Sequence[int]:
        return self.board.read(address, count)

    def state(self) -> list[int]:
        """All registers up to REFRESHES at once, because each command takes a while."""
        return self.board.read(Register.CONTROL.address, Register.REFRESHES + 1)

    def launch(self, kernel: KernelDescriptor) -> int:
        for address, data in describe(kernel):
            self.board.write(address, data)
        self.board.set(Register.CONTROL, Control.LAUNCH)
        end = time.monotonic() + 10
        while (state := self.state())[0] & Control.LAUNCH or state[1] & Status.BUSY:
            if state[1] & Status.FAULT or time.monotonic() > end:
                self.board.check()
                raise RuntimeError("the kernel is not done after 10 s")
        self.board.check() if state[1] & Status.FAULT else None
        return state[Register.CYCLES]

    def show(self, buffer: int) -> None:
        """Give an image to the display, after it has taken the one before."""
        while (now := self.state()[Register.REFRESHES]) == self.refreshes:
            pass
        self.refreshes = now
        self.board.write(Register.BUFFER_0.address, [buffer] * 3)

    def image(self, buffer: int) -> list[int]:
        return self.board.read(buffer, WIDTH * HEIGHT)


def save(name: str, number: int, pixels: list[int]) -> Path:
    path = ROOT / "build" / "stress" / f"{name}-{number}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, WIDTH, HEIGHT, pixels, scale=2)
    return path


def check(name: str, machine: OnBoard, buffers: Sequence[int], images: int) -> bool:
    simulated, good = Simulated(), True
    pairs = zip(PROGRAMS[name](machine, buffers), PROGRAMS[name](simulated, buffers), strict=True)
    for number, ((buffer, cycles), _) in zip(range(images), pairs, strict=False):
        machine.show(buffer)
        found, wanted = machine.image(buffer), simulated.image(buffer)
        wrong = sum(a != b for a, b in zip(found, wanted, strict=True))
        verdict = "equal to the simulator" if not wrong else f"{wrong} PIXELS ARE WRONG"
        print(f"{name}, image {number}: {verdict}, {cycles:,} cycles", flush=True)
        good &= not wrong
    return good


def play(name: str, machine: OnBoard, buffers: Sequence[int], seconds: float) -> None:
    drawing, cycles = PROGRAMS[name](machine, buffers), []
    machine.show(next(drawing)[0])
    start = time.monotonic()
    while time.monotonic() < start + seconds:
        buffer, spent = next(drawing)
        machine.show(buffer)
        cycles.append(spent)
    rate = len(cycles) / (time.monotonic() - start)
    alone = machine.board.clock * len(cycles) / sum(cycles)
    late = machine.state()[1] & Status.LATE
    print(
        f"{name}: {rate:.1f} images/s, {min(cycles):,} to {max(cycles):,} cycles, enough for "
        f"{alone:.1f} images/s, {'LINES WERE LATE' if late else 'no line was late'}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "names", nargs="*", metavar="NAME", help=f"{', '.join(PROGRAMS)}; default: all"
    )
    parser.add_argument("--board", metavar="PORT", help="serial port, such as /dev/ttyUSB0")
    parser.add_argument("--seconds", type=float, default=20, help="for each (default 20)")
    parser.add_argument("--images", type=int, default=2, help="to simulate (default 2)")
    parser.add_argument("--check", action="store_true", help="compare them with the simulator")
    args = parser.parse_args()
    if unknown := set(args.names) - set(PROGRAMS):
        parser.error(f"unknown: {', '.join(sorted(unknown))}")
    buffers = Layout(WIDTH, HEIGHT).buffers
    good = True
    machine = OnBoard(args.board) if args.board else None
    for name in args.names or PROGRAMS:
        if machine and args.check:
            good &= check(name, machine, buffers, args.images)
        elif machine:
            play(name, machine, buffers, args.seconds)
        else:
            simulated = Simulated()
            drawing = PROGRAMS[name](simulated, buffers)
            for number, (buffer, _) in zip(range(args.images), drawing, strict=False):
                print(save(name, number, simulated.image(buffer)), flush=True)
    return not good


if __name__ == "__main__":
    sys.exit(main())
