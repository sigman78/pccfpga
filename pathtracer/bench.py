"""Measure how fast the path tracer is on the board: python -m pathtracer.bench PORT

It works in three parts, for a picture that starts from nothing:

1. The kernels of path.pcc run for some time, as they are. All speeds come from this part.
2. The host launches each kernel of a few more images alone, and reads the counters of the hardware.
3. All these images again, with kernels that also count rays and the steps of `trace`. They are
   slower, so their time does not count. But a path only depends on its pixel and its number, so
   this must trace the same paths as before, which is checked for every pixel.
"""

import argparse
import hashlib
import json
import re
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from host.png import write_png
from host.table import TableKernel, build
from lang.kernel import CompiledKernel
from lang.source import Source
from pathtracer import coffee, mitsuba, tree
from pathtracer.__main__ import BUILD, FOLDER, SOURCE, compiled, send
from shader import counters
from shader.board import Board
from shader.scene import Scene
from shader.unit import Control, Register, Status, table_of
from sim.core import LaunchEntry

# Nothing uses the last node of the memory, so the kernels that count have their numbers there:
# those of the rays of paths in [0], and those of the rays to lamps in [1]
SPARE = "nodes[NODES - 1]"
COUNTED = (
    # (a line of `trace`, what counts behind it)
    ("            if (t == 0.0) continue;  // there is no such ray\n", "x"),
    ("        if (now < LEAF) {\n", "y"),
    ("            u32 number = now & NUMBER;\n", "z"),
)
KINDS = ("rays", "nodes", "triangles")  # in x, y and z

# How many pixels have how many paths. Path.number is half word 38 of 48
MOST = 4096
TALLY = f"""kernel(8, 8) void tally(global u16 paths[], global u32 pixels[]) {{
    u32 number = u32(paths[(workgroup_x * 64 + thread) * {coffee.PATH // 2} + 38]);
    atomic_add(pixels[min(number, {MOST - 1})], 1);
}}
"""
TALLY_AT = (1 << 25) - 4 * MOST - 4096  # behind the picture
IMAGES = 2  # of the second part. Each takes some seconds
POLL = 0.1  # seconds


@dataclass(frozen=True)
class Sample:
    """What the board says while it runs."""

    seconds: float  # since the start
    images: int
    counts: tuple[int, ...]  # x, y and z of SPARE. 0 with the kernels of path.pcc


def counting(source: str) -> str:
    for line, field in COUNTED:
        if source.count(line) != 1:
            raise ValueError(f"path.pcc needs this line once: {line.strip()}")
        source = source.replace(
            line, f"{line}            atomic_add({SPARE}.{field}[turn & 1], 1);\n"
        )
    return source


def packed(folder: Path, width: int, height: int) -> coffee.Packed:
    """The scene, which is kept in build/ because it takes some seconds to pack it."""
    sources = [Path(module.__file__ or "") for module in (coffee, mitsuba, tree)]
    files = [*sources, *sorted(p for p in folder.rglob("*") if p.is_file())]
    key = hashlib.sha256(f"{width} {height}".encode())
    for path in files:
        key.update(path.read_bytes())
    kept = BUILD / f"scene-{key.hexdigest()[:16]}.npz"
    names = [field.name for field in fields(coffee.Packed) if field.name != "size"]
    if not kept.exists():
        BUILD.mkdir(parents=True, exist_ok=True)
        scene = coffee.load(folder, width, height)
        np.savez(kept, **{name: getattr(scene, name) for name in names})
    with np.load(kept) as found:
        return coffee.Packed(**{name: found[name] for name in names}, size=(width, height))


class Bench:
    def __init__(self, board: Board, scene: coffee.Packed):
        if len(scene.nodes) >= coffee.NODES:
            raise ValueError("no node is left for the numbers of the kernels that count")
        self.board, self.scene = board, scene
        self.whole = coffee.layout(*scene.size)
        self.pixels = scene.size[0] * scene.size[1]
        if TALLY_AT < board.layout.own + self.whole.itemsize:
            raise ValueError("no room behind the picture")

    def at(self, name: str) -> int:
        return self.board.layout.own + (self.whole.fields or {})[name][1]

    @property
    def spare(self) -> int:
        return self.at("nodes") + 64 * (coffee.NODES - 1)

    def sample(self, start: float) -> Sample:
        images = self.board.get(Register.FRAME)
        now = time.monotonic() - start
        words = self.board.read(self.spare, 10)
        return Sample(now, images, tuple(words[n] for n in (0, 1, 4, 5, 8, 9)))

    def finish(self) -> None:
        """Let the image that runs come to its end, and start no other one."""
        self.board.set(Register.CONTROL, 0)
        while self.board.get(Register.STATUS) & Status.BUSY:
            time.sleep(0.002)
        self.board.check()

    def picture(self, path: Path) -> None:
        pixels = [pixel | 0xFF000000 for pixel in self.board.image()]
        write_png(path, self.board.width, self.board.height, pixels, 480 // self.board.height)

    def start(self, kernels: Scene) -> float:
        self.board.write(self.spare, [0] * 16)
        self.board.load(kernels)
        self.board.run()
        return time.monotonic()

    def run(self, kernels: Scene, seconds: float, pictures: list[float]) -> list[Sample]:
        """Part 1. The last sample is from the moment when the last image was done."""
        start = self.start(kernels)
        samples, left = [], sorted(pictures)
        while (now := time.monotonic() - start) < seconds:
            samples.append(self.sample(start))
            if left and now >= left[0]:
                self.picture(BUILD / f"bench-{left.pop(0):g}s.png")
            time.sleep(POLL)
        late = self.board.get(Register.STATUS) & Status.LATE
        self.finish()
        samples.append(self.sample(start))
        for second in left:
            self.picture(BUILD / f"bench-{second:g}s.png")
        if late:
            print("the display did not get all lines in time")
        return samples

    def count(self, kernels: Scene, images: int, more: int) -> tuple[list[Sample], Sample]:
        """Part 3: exactly as many images, and then those of part 2."""
        start = self.start(kernels)
        samples = [self.sample(start)]
        while samples[-1].images < images - 3:
            time.sleep(POLL)
            samples.append(self.sample(start))
        self.finish()
        for wanted in (images, images + more):
            while self.board.get(Register.FRAME) < wanted:
                self.board.launch(Control.IMAGE)
            samples.append(self.sample(start))
            if samples[-1].images != wanted:
                raise RuntimeError(f"{samples[-1].images} images, and not {wanted}")
        return samples[:-1], samples[-1]

    def tally(self) -> np.ndarray:
        """How many pixels have 0, 1, 2 ... paths."""
        kernel = CompiledKernel(Source("tally.pcc", TALLY), "tally")
        words, table = build([TableKernel(kernel)])
        bins = TALLY_AT + 4096
        self.board.write(TALLY_AT, [self.at("paths"), bins])
        self.board.write(bins, [0] * MOST)
        self.board.load_kernels(words, table)
        entry = LaunchEntry(0, (self.pixels // 64, 1), TALLY_AT)
        self.board.wait(self.board.submit(entry))
        found = np.array(self.board.read(bins, MOST))
        if found.sum() != self.pixels or found[-1]:
            raise RuntimeError("some pixels have too many paths for the tally")
        return found

    def apart(self, kernels: Scene, images: int) -> dict[str, list[counters.Counts]]:
        """Part 2. It goes on with the picture, and does what `begin` and `next` do."""
        board, (width, height) = self.board, self.scene.size
        words, table = table_of(kernels, board.layout)
        names = [kernels.kernel.name, *(kernel.name for kernel in kernels.others)]
        found: dict[str, list[counters.Counts]] = {}
        frame = board.get(Register.FRAME)
        board.load_kernels(words, table)

        def launch(name: str, grid: tuple[int, int], arguments: int) -> None:
            board.wait(board.submit(LaunchEntry(names.index(name), grid, arguments)))
            found.setdefault(name, []).append(board.counts())

        tiles = self.pixels // 64
        constant = re.search(r"(?m)^const POOL = (\d+);", SOURCE.read_text("utf-8"))
        if constant is None:
            raise ValueError("path.pcc needs the constant POOL")
        pool = int(constant[1])
        for number in range(frame, frame + images):
            _, total, _ = board.read(self.at("noise"), 3)
            board.write(self.at("noise"), [0, 0, total // tiles])
            # The last word of these records is the number of the image
            for name in ("shade", "mean", "show"):
                size = (self.whole.fields or {})[name][0].itemsize
                board.write(self.at(name) + size - 4, [number])
            board.write(self.at("show") + 4, [board.layout.buffers[0]])
            launch("mean", (width // 8, height // 8), self.at("mean"))
            for step in range(3):
                launch("smooth", (width // 8, height), self.at("smooth") + 20 * step)
            launch("show", (board.width // 8, height), self.at("show"))
            count = board.read(self.at("noise"), 1)[0]
            board.write(self.at("trace") + 16, [count])
            for _ in range(3):
                launch("shade", (count, 1), self.at("shade"))
                launch("trace", (-(-count // pool), 1), self.at("trace"))
        return found


def ends(samples: list[Sample]) -> dict[int, int]:
    """For each image, the first sample after its end. Without images whose end was not seen soon,
    because the host was reading a picture."""
    found = {samples[0].images: 0}
    for n, (before, sample) in enumerate(zip(samples, samples[1:], strict=False), 1):
        if sample.images != before.images and sample.seconds < before.seconds + 5 * POLL:
            found[sample.images] = n
    found[samples[-1].images] = len(samples) - 1  # from the moment when it was done
    return found


def summary(
    clean: list[Sample],
    counted: list[Sample],
    after: Sample,
    tally: np.ndarray,
    apart: dict[str, list[counters.Counts]],
    clock: int,
    size: tuple[int, int],
) -> dict:
    """All numbers of the report. Rays are those of part 3, in the time of part 1."""
    seconds, images = clean[-1].seconds, clean[-1].images
    paths = int((tally * np.arange(MOST)).sum())
    # The numbers have 32 bits, and are read much more often than they start again at 0
    rows = np.array([s.counts for s in (*counted, after)], np.int64)
    totals = np.vstack([rows[:1], rows[0] + np.cumsum(np.diff(rows, axis=0) % (1 << 32), axis=0)])
    more, totals = totals[-1] - totals[-2], totals[:-1]  # `more` is for the images of part 2
    path_rays, lamp_rays, *_ = last = totals[-1].tolist()
    rays = path_rays + lamp_rays
    # When each image was done, and the rays until then. An image starts with `mean` and `smooth`,
    # so the numbers do not change for a while after the end of the one before
    done, traced = ends(clean), ends(counted)
    known = sorted(done.keys() & traced.keys())
    when = np.array([clean[done[n]].seconds for n in known])
    until = np.array([totals[traced[n], :2].sum() for n in known])

    def speed(first: float, last: float) -> float:
        """Between the ends of the images that are closest to these times."""
        a, b = (int(np.abs(when - at).argmin()) for at in (first, last))
        return float((until[b] - until[a]) / (when[b] - when[a]))

    launches = {name: counters.add(found) for name, found in apart.items()}
    everything = sum(c.cycles for c in launches.values())
    trace = launches["trace"]
    return {
        "picture": size,
        "clock": clock,
        "seconds": seconds,
        "images": images,
        "images per second": images / seconds,
        "paths": paths,
        "paths per second": paths / seconds,
        "paths of a pixel": {
            "mean": paths / tally.sum(),
            "fewest": int(np.flatnonzero(tally)[0]),
            "median": int(np.searchsorted(np.cumsum(tally), tally.sum() / 2)),
            "most": int(np.flatnonzero(tally)[-1]),
        },
        "rays": rays,
        "rays of paths": path_rays,
        "rays to lamps": lamp_rays,
        "rays per second": rays / seconds,
        "ends of images": [known, when.tolist(), until.tolist()],
        "rays per second, by quarter": [
            speed(seconds * n / 4, seconds * (n + 1) / 4) for n in range(4)
        ],
        "rays per path": rays / paths,
        "cycles per ray": clock * seconds / rays,
        "steps of a ray": {
            kind: {
                "path": last[2 * n] / path_rays,
                "lamp": last[2 * n + 1] / lamp_rays,
                "all": (last[2 * n] + last[2 * n + 1]) / rays,
            }
            for n, kind in enumerate(KINDS)
            if n
        },
        "boxes per second": 4 * (last[2] + last[3]) / seconds,
        "triangles per second": (last[4] + last[5]) / seconds,
        "rays per second in trace alone": float(more[:2].sum()) / (trace.cycles / clock),
        "kernels": {
            name: {
                "cycles of an image": counts.cycles / IMAGES,
                "share": counts.cycles / everything,
                "busy": counts.busy,
                "instructions": counts.events["instructions"] / IMAGES,
                "bus": counts.events["bus_busy"] / (counts.cycles * counts.cores),
                "lines": counts.events["lines"] / IMAGES,
                "limit": counters.limit(counts),
                "about": counters.describe(counts),
            }
            for name, counts in launches.items()
        },
    }


def report(found: dict) -> str:
    pixel, nodes, triangles = found["paths of a pixel"], *found["steps of a ray"].values()
    rows = [
        ("Images", f"{found['images']:,} in {found['seconds']:.1f} s", ""),
        ("Time of an image", f"{1 / found['images per second']:.2f} s", ""),
        ("Rays per second", f"{found['rays per second'] / 1e3:,.0f} thousand", ""),
        (
            "... by quarter",
            ", ".join(f"{n / 1e3:,.0f}" for n in found["rays per second, by quarter"]),
            "",
        ),
        (
            "Rays per second in `trace` alone",
            f"{found['rays per second in trace alone'] / 1e3:,.0f} thousand",
            "",
        ),
        ("Cycles per ray", f"{found['cycles per ray']:.0f}", ""),
        ("Paths per second", f"{found['paths per second'] / 1e3:,.1f} thousand", ""),
        (
            "Paths of a pixel",
            f"{pixel['mean']:.1f}",
            f"{pixel['fewest']} to {pixel['most']}, median {pixel['median']}",
        ),
        (
            "Rays per path",
            f"{found['rays per path']:.2f}",
            f"{found['rays to lamps'] / found['rays']:.0%} to lamps",
        ),
        (
            "Nodes per ray",
            f"{nodes['all']:.1f}",
            f"path {nodes['path']:.1f}, lamp {nodes['lamp']:.1f}",
        ),
        (
            "Triangles per ray",
            f"{triangles['all']:.1f}",
            f"path {triangles['path']:.1f}, lamp {triangles['lamp']:.1f}",
        ),
        ("Boxes per second", f"{found['boxes per second'] / 1e6:.1f} million", ""),
        ("Triangles per second", f"{found['triangles per second'] / 1e6:.1f} million", ""),
    ]
    lines = [f"{name:34} {value:24} {more}".rstrip() for name, value, more in rows]
    lines += ["", f"{'kernel':8} {'of the time':>11} {'ms':>7} {'busy':>5} {'bus':>5}  limit"]
    for name, k in found["kernels"].items():
        ms = 1000 * k["cycles of an image"] / found["clock"]
        lines.append(
            f"{name:8} {k['share']:11.1%} {ms:7.0f} {k['busy']:5.0%} {k['bus']:5.0%}  {k['limit']}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("port")
    parser.add_argument("--folder", type=Path, default=FOLDER, help="with scene_v0.6.xml")
    parser.add_argument("--seconds", type=float, default=120, help="of part 1 (default 120)")
    parser.add_argument("--pictures", type=float, nargs="*", default=[], metavar="SECOND")
    parser.add_argument("-o", "--output", type=Path, default=BUILD / "bench.json")
    args = parser.parse_args()
    with Board(args.port) as board:
        across = board.height * 4 // 5
        source = SOURCE.read_text("utf-8")
        plain = compiled(source, board.width, board.height)
        also = compiled(counting(source), board.width, board.height, "counting")
        bench = Bench(board, packed(args.folder, across, board.height))
        start = time.monotonic()
        size = send(board, bench.scene)
        took = time.monotonic() - start
        print(f"sent {size / 1e6:.2f} MB in {took:.1f} s", flush=True)
        clean = bench.run(plain, args.seconds, args.pictures)
        first = bench.tally()
        print(f"part 1: {clean[-1].images} images in {clean[-1].seconds:.1f} s", flush=True)
        apart = bench.apart(plain, IMAGES)
        state = bench.tally(), board.read(bench.at("noise"), 3)
        counted, after = bench.count(also, clean[-1].images, IMAGES)
        if (bench.tally() != state[0]).any() or board.read(bench.at("noise"), 3) != state[1]:
            raise RuntimeError("the kernels that count have traced other paths")
        print(f"part 3: the same paths in {after.seconds:.1f} s", flush=True)
        found = summary(clean, counted, after, first, apart, board.clock, bench.scene.size)
        found |= {"sent bytes": size, "sending": took}
    args.output.write_text(json.dumps(found, indent=1), "utf-8")
    print(report(found))


if __name__ == "__main__":
    main()
