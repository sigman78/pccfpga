"""Show `mesh`, `particles`, `spectral`, `slug` and `film` on the display of the board, in motion.

`just run NAME` starts it, at full size. The kernels are those of programs/kernels/ and
programs/motion/. Without a board, the simulator draws some images. All kernels of a program are
loaded at once. The host hands over all launches of an image together, and then its address for the
display (ARCH-053). Meanwhile, it prepares the next one. There are three framebuffers in turn, so
nothing is shown half done.
"""

import struct
import time
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import Protocol

import numpy as np

from host import fixed
from host.fixed import Q16, Q24
from host.png import write_png
from host.sound import Sound
from lang.kernel import CompiledKernel
from lang.source import Source
from programs.kernels import mesh, particles, spectral
from programs.kernels.spectral import Scene
from programs.motion import film, slug
from programs.motion import show as slug_show
from programs.motion.tiles import Film
from shader.unit import TARGET, Layout, Register, Status, Writes
from sim.command import CommandProcessor, Entry, ShowEntry
from sim.core import KernelDescriptor, LaunchEntry
from sim.memory import Memory

ROOT = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT = 320, 240
FIRST, BYTES = 1 << 20, 4 << 20  # of the memory for buffers. The framebuffers are before it


COPIES = 2  # of what the host writes for each image: one is drawn while the host prepares the next
CLEAR = """kernel(32, 1) void clear(global u32 words[]) {
    words[32 * workgroup_x + thread] = 0;
}
"""


class Machine(Protocol):
    """The simulator or the board."""

    worked: int  # cycles of all launches that are done, 0 in the simulator

    def load(self, words: Sequence[int], kernels: Sequence[KernelDescriptor]) -> None: ...
    def submit(self, *entries: Entry, data: Writes = ()) -> int: ...
    def wait(self, number: int) -> None: ...
    def read(self, address: int, count: int) -> Sequence[int]: ...
    def seconds(self, image: int) -> float: ...  # when the image with this number is seen


class Program:
    """Kernels that are in the program memory together, and the buffers of their launches.

    `write` and `launch` only collect what they get. `show` and `finish` hand all of it over: first
    the data, and then the launches in their order. `blocks` has the size of the workgroups of the
    kernels that do not say it themselves.
    """

    def __init__(
        self,
        machine: Machine,
        kernels: dict[str, CompiledKernel],
        blocks: dict[str, tuple[int, int]] | None = None,
    ):
        self.machine, self.kernels, self.next = machine, kernels, FIRST
        self.numbers = {name: number for number, name in enumerate(kernels)}
        self.consts: dict[tuple[int, ...], int] = {}
        self.data: Writes = []
        self.entries: list[Entry] = []
        self.images: list[int] = []  # what to wait for, for each image
        words: list[int] = []
        table = []
        for name, kernel in kernels.items():
            block = (blocks or {}).get(name) or kernel.size
            if block is None:
                raise ValueError(f"`{name}` needs a size of its workgroups")
            kernel.check_size(block)
            kernel.check_table([k.name for k in kernels.values()])
            table.append(
                KernelDescriptor(
                    entry_pc=len(words),
                    block_dim=block,
                    vgpr_count=kernel.program().vgpr_count,
                    lds_bytes=kernel.lds_bytes,
                    const_size=4 * len(kernel.arguments),
                )
            )
            words += kernel.program().words()
        machine.load(words, table)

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
        self.data.append((address, list(struct.unpack(f"<{len(data) // 4}I", data))))

    def launch(
        self, name: str, args: Sequence[int], grid: tuple[int, int], place: int | None = None
    ) -> None:
        """Equal arguments are sent only once, unless they have their own `place`."""
        if len(args) != len(self.kernels[name].arguments):
            raise ValueError(f"`{name}` has {len(self.kernels[name].arguments)} arguments")
        key = tuple(int(a) & 0xFFFFFFFF for a in args)
        if place is not None:
            self.write(place, np.array(key, np.uint32))
        elif key in self.consts:
            place = self.consts[key]
        else:
            place = self.consts[key] = self.upload(np.array(key, np.uint32))
        self.entries.append(LaunchEntry(self.numbers[name], grid, place))

    def submit(self) -> int:
        number = self.machine.submit(*self.entries, data=self.data)
        self.entries, self.data = [], []
        return number

    def finish(self) -> None:
        """Wait for all launches, so that the host can read what they wrote."""
        self.machine.wait(self.submit())

    def begin(self) -> int:
        """Start with an image. Returns which of the COPIES no older image reads any more."""
        if len(self.images) >= COPIES:
            self.machine.wait(self.images[-COPIES])
        return len(self.images) % COPIES

    def show(self, buffer: int) -> int:
        """The end of an image. It is on the display soon after `wait` for the number."""
        self.entries.append(ShowEntry(buffer))
        self.images.append(self.submit())
        return self.images[-1]


def draw_mesh(machine: Machine, buffers: Sequence[int]) -> Iterator[tuple[int, int]]:
    """Draws one image after the other. Gives the address of each, and the number to wait for."""
    blocks = {"transform": (32, 1), "setup": (32, 1), "tile": (mesh.TILE, 4)}
    kernels = mesh.kernels() | {"clear": CompiledKernel(Source("clear.pcc", CLEAR), "clear")}
    p = Program(machine, kernels, blocks)
    corners, triangles = mesh.scene()
    count, tiles = len(triangles), (WIDTH // mesh.TILE, HEIGHT // mesh.TILE)
    bins_count = tiles[0] * tiles[1]
    source, indices = p.upload(mesh.words(corners)), p.upload(triangles.astype(np.uint16))
    screen, values = p.alloc(2 * len(corners)), p.alloc(6 * len(corners))
    records, bins = p.alloc(32 * count), p.alloc(bins_count * mesh.CAPACITY // 2)
    groups = -(-bins_count // 32)
    counts, places = p.alloc(32 * groups), [[p.alloc(18), p.alloc(18)] for _ in range(COPIES)]
    textures, keys = p.upload(mesh.textures()), p.alloc(WIDTH * HEIGHT)
    split = 2 * mesh.AROUND * mesh.ACROSS
    image = 0
    while True:
        buffer, angle = buffers[image % 3], 2 * np.pi * image / 240
        c, s = np.cos(2 * angle), np.sin(2 * angle)
        turn = mesh.turned(-35 + 18 * np.sin(angle), 20 * np.cos(angle))
        turn = turn @ [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        copy = p.begin()
        p.launch("clear", [counts], (groups, 1))
        for place, (first, size, numbers) in zip(
            places[copy], mesh.objects(WIDTH, HEIGHT, turn), strict=True
        ):
            p.write(place, mesh.words(numbers))
            args = [source, place, screen, values, first, size]
            p.launch("transform", args, (-(-size // 32), 1))
        args = [indices, screen, values, records, counts, bins, count, WIDTH, HEIGHT, mesh.CAPACITY]
        p.launch("setup", args, (-(-count // 32), 1))
        args = [records, counts, bins, textures, buffer, keys, WIDTH, mesh.CAPACITY, split]
        p.launch("tile", args, tiles)
        yield buffer, p.show(buffer)
        image += 1


def draw_particles(machine: Machine, buffers: Sequence[int]) -> Iterator[tuple[int, int]]:
    """The same for the particles. The centers move, or all would come to rest."""
    p = Program(machine, particles.kernels(), {"move": (32, 1), "splat": (32, 1), "show": (8, 8)})
    count, rng = 1024, np.random.default_rng(5)
    place = rng.uniform((2, 2), (WIDTH - 2, HEIGHT - 2), (count, 2))
    position = p.upload(mesh.words(place))
    speed = p.upload(np.round(rng.normal(0, 0.6, (count, 2)) * 2**Q24).astype(np.int32))
    inverse_mass = p.upload((1 / np.exp2(rng.uniform(-1, 3, count))).astype(np.float16))
    middle = particles.CENTERS[:, :2] * (WIDTH / particles.WIDTH)
    centers, copies = len(middle), [p.alloc(2 * len(middle)) for _ in range(COPIES)]
    strength = p.upload((particles.CENTERS[:, 2] * 12).astype(np.float16))
    light = p.upload(np.zeros(2 * WIDTH * HEIGHT, np.uint32))
    walls = [WIDTH - 1 << Q16, HEIGHT - 1 << Q16]
    walls += [fixed.constant(x, Q24) for x in (particles.GRAVITY, particles.DRAG)]
    image = 0
    while True:
        buffer = buffers[image % 3]
        angle = image / 60 * np.array([1.1, -0.8, 0.6, 1.3])
        center = copies[p.begin()]
        p.write(center, mesh.words(middle + 28 * np.stack([np.cos(angle), np.sin(angle)], -1)))
        state = [position, speed, inverse_mass, center, strength, centers, 1, *walls]
        p.launch("move", state, (count // 32, 1))
        args = [position, speed, light, WIDTH]
        p.launch("splat", args, (count // 32, 1))
        args = [light, buffer, center, strength, centers, WIDTH]
        p.launch("show", args, (WIDTH // 8, HEIGHT // 8))
        yield buffer, p.show(buffer)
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
    p = Program(machine, spectral.kernels(), {"trace": (32, 1), "show": (8, 8)})
    threads, paths, bounces, fade = 512, 1, 8, 10
    colors, waiting = p.upload(spectral.spectrum()), p.alloc(1)
    rays = p.upload(np.zeros((threads, 4), np.int32))
    state = p.upload(np.tile(np.array([0, spectral.NONE, 0, 0], np.uint32), (threads, 1)))
    film = p.upload(np.zeros(3 * WIDTH * HEIGHT, np.uint32))
    first = room()
    count, lamp = len(first.shapes), p.upload(spectral.words(first.lamp))
    kinds = p.upload(first.kinds())
    # These change with each image: the shapes, and arguments of which Program would keep all.
    copies = [(p.alloc(8 * count), p.alloc(15), p.alloc(10)) for _ in range(COPIES)]
    unit = fixed.constant(4 / WIDTH, Q24)
    image, total = 0, 0.0
    while True:
        buffer = buffers[image % 3]
        shapes, trace_args, show_args = copies[p.begin()]
        p.write(shapes, room(*wander(image)).numbers())
        args = [shapes, kinds, lamp, colors, rays, state, film, waiting, count, WIDTH]
        args += [WIDTH // 4 << Q16, threads, spectral.SEED, paths * (image + 1), bounces]
        while True:
            p.write(waiting, np.zeros(1, np.uint32))  # no older image reads it
            p.launch("trace", args, (threads // 32, 1), trace_args)
            p.finish()
            if not machine.read(waiting, 1)[0]:
                break
        total += threads * paths
        args = [film, buffer, shapes, kinds, count, WIDTH, unit]
        args += [spectral.exposure(total, 14), fade, image]
        p.launch("show", args, (WIDTH // 8, HEIGHT // 8), show_args)
        total *= 1 - fade / 256
        yield buffer, p.show(buffer)
        image += 1


def draw_slug(machine: Machine, buffers: Sequence[int]) -> Iterator[tuple[int, int]]:
    """The same for letters that move. The host only says where each line of text is."""
    p, show = Program(machine, slug.kernels()), slug_show.show()
    letters, shapes, curves = (p.upload(a) for a in (show.letters, show.shapes, show.curves))
    placed = p.alloc(slug_show.MOST_LETTERS * slug.PLACED.itemsize // 4)
    parts = p.alloc(show.parts * slug.PART.itemsize // 4)
    words = slug_show.MOST_GROUPS * slug.GROUP.itemsize // 4
    copies = [(p.alloc(words), p.alloc(6), p.alloc(5)) for _ in range(COPIES)]
    tiles = WIDTH // slug.TILE, HEIGHT // slug.TILE
    image = 0
    while True:
        buffer, now = buffers[image % 3], show.at(machine.seconds(image))
        groups, place_args, draw_args = copies[p.begin()]
        p.write(groups, now.groups)
        first = letters + now.first * slug.LETTER.itemsize
        args = [first, groups, shapes, curves, placed, parts]
        p.launch("place", args, (now.count, 1), place_args)
        p.launch("draw", [parts, placed, buffer, now.count, now.back], tiles, draw_args)
        yield buffer, p.show(buffer)
        image += 1


def draw_film(
    machine: Machine, buffers: Sequence[int], played: Film | None = None
) -> Iterator[tuple[int, int]]:
    """The same for a film. The host sends the words of each image when its time has come, so the
    film need not fit into the memory. If images are late, all of them are unpacked and the last one
    is shown."""
    p, played = Program(machine, film.kernels()), played or film.made_up()
    gray, jobs = p.alloc(film.GRAY), p.alloc(film.JOBS)
    book = p.upload(film.book_words(played.book))
    p.finish()  # This takes 2 s on the board, and the clock starts when it is asked for the time.
    room, most = 1 << 16, 16  # words for each copy, and images that wait to be unpacked
    copies = [p.alloc(room) for _ in range(COPIES)]
    count, last, image = len(played.images), -1, 0
    while True:
        buffer, now = buffers[image % 3], machine.seconds(image)
        number = int(now * played.rate + 1e-6) % count
        if number == last:  # The display is faster than the film.
            time.sleep(0.001)
            if machine.seconds(image) == now:
                raise ValueError("a film needs more images in a second")
            continue
        at = first = copies[p.begin()]
        for each in played.steps(last, number):
            words = played.images[each]
            if at + 4 * (len(words) + 32) > first + 4 * room or len(p.entries) == most:
                p.finish()  # so that all of the copy is free again, and the queue too
                at = first
            p.write(at + 64, words)
            p.launch("begin", [at + 64, gray, book, jobs], (1, 1), at)
            at += 64 + (4 * len(words) + 63) // 64 * 64
        p.launch("show", [gray, buffer], (WIDTH // 8, HEIGHT // 8))
        last = number
        yield buffer, p.show(buffer)
        image += 1


Drawing = Callable[[Machine, Sequence[int]], Iterator[tuple[int, int]]]
PROGRAMS: dict[str, Drawing] = {
    "mesh": draw_mesh,
    "particles": draw_particles,
    "spectral": draw_spectral,
    "slug": draw_slug,
    "film": draw_film,
}


class Simulated:
    worked, rate = 0, 2.0  # few images for each second, because it is slow

    def __init__(self) -> None:
        self.memory = Memory(size=FIRST + BYTES)
        self.memory.alloc(FIRST + BYTES - self.memory.alloc(4))
        self.processor: CommandProcessor | None = None

    def load(self, words: Sequence[int], kernels: Sequence[KernelDescriptor]) -> None:
        self.processor = CommandProcessor(list(words), kernels, self.memory, target=TARGET)

    def submit(self, *entries: Entry, data: Writes = ()) -> int:
        number = self.processor.submit(*entries)
        for address, words in data:
            self.memory.write(address, struct.pack(f"<{len(words)}I", *words))
        self.processor.run()
        return number

    def wait(self, number: int) -> None:
        """All is done at once."""

    def seconds(self, image: int) -> float:
        return image / self.rate

    def read(self, address: int, count: int) -> Sequence[int]:
        return struct.unpack(f"<{count}I", self.memory.read(address, 4 * count))

    def image(self, buffer: int) -> list[int]:
        return list(self.read(buffer, WIDTH * HEIGHT))


class OnBoard:
    def __init__(self, port: str):
        from shader.board import Board  # needs pyserial

        self.board = Board(port)
        if (self.board.width, self.board.height) != (WIDTH, HEIGHT):
            raise ValueError(f"the display must have {WIDTH} x {HEIGHT} pixels")
        self.board.port.set_low_latency_mode(True)
        self.load, self.submit = self.board.load_kernels, self.board.submit
        self.wait, self.read = self.board.wait, self.board.read
        # While a program plays, the clock counts and not the images. It starts with the first
        # question for the time, when all is prepared, and the sound starts with it.
        self.playing, self.start, self.sound = False, 0.0, None

    def seconds(self, image: int) -> float:
        if not self.playing:
            return image / Simulated.rate
        if not self.start:
            if self.sound:
                self.sound.start()
            self.start = time.monotonic()
        return time.monotonic() - self.start

    @property
    def worked(self) -> int:
        return self.board.worked

    def image(self, buffer: int) -> list[int]:
        return self.board.read(buffer, WIDTH * HEIGHT)


def check(name: str, draw: Drawing, machine: OnBoard, buffers: Sequence[int], images: int) -> bool:
    simulated, good, before = Simulated(), True, 0
    pairs = zip(draw(machine, buffers), draw(simulated, buffers), strict=True)
    for number, ((buffer, ticket), _) in zip(range(images), pairs, strict=False):
        machine.wait(ticket)
        cycles, before = machine.worked - before, machine.worked
        found, wanted = machine.image(buffer), simulated.image(buffer)
        wrong = sum(a != b for a, b in zip(found, wanted, strict=True))
        verdict = "equal to the simulator" if not wrong else f"{wrong} PIXELS ARE WRONG"
        print(f"{name}, image {number}: {verdict}, {cycles:,} cycles", flush=True)
        good &= not wrong
    return good


def play(
    name: str, draw: Drawing, machine: OnBoard, buffers: Sequence[int], seconds: float
) -> None:
    machine.playing, machine.start = True, 0.0
    drawing, images = draw(machine, buffers), 0
    machine.wait(next(drawing)[1])
    start, before = time.monotonic(), machine.worked
    while time.monotonic() < start + seconds:
        ticket = next(drawing)[1]
        images += 1
    machine.wait(ticket)
    rate = images / (time.monotonic() - start)
    cycles = (machine.worked - before) / images
    alone = machine.board.clock / cycles
    late = machine.board.get(Register.STATUS) & Status.LATE
    print(
        f"{name}: {rate:.1f} images/s, {cycles:,.0f} cycles for each in the mean, enough for "
        f"{alone:.1f} images/s, {'LINES WERE LATE' if late else 'no line was late'}",
        flush=True,
    )


def run(
    names: Sequence[str],
    port: str | None,
    compare: bool,
    seconds: float,
    images: int,
    folder: Path,
    packed: Path | None = None,
    sound: Path | None = None,
    delay: float = 0.0,
) -> bool:
    """On the board for some seconds each, or else some images with the simulator. `packed` is the
    film for `film`, and `sound` what is heard with it, some seconds later with `delay`."""
    programs = dict(PROGRAMS)
    if packed:
        programs["film"] = partial(draw_film, played=Film.load(packed))
    buffers, good = Layout(WIDTH, HEIGHT).buffers, True
    heard = Sound(sound, delay) if sound else None
    machine = OnBoard(port) if port else None
    for name in names:
        if machine and compare:
            good &= check(name, programs[name], machine, buffers, images)
        elif machine:
            machine.sound = heard
            try:
                play(name, programs[name], machine, buffers, seconds)
            finally:
                if heard:
                    heard.stop()
        else:
            simulated = Simulated()
            drawing = programs[name](simulated, buffers)
            for number, (buffer, _) in zip(range(images), drawing, strict=False):
                path = folder / f"{name}-{number}.png"
                write_png(path, WIDTH, HEIGHT, simulated.image(buffer), scale=2)
                print(f"saved {path}", flush=True)
    return good
