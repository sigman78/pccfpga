"""Read a video as images in shades of gray, for `pack_film`.

Reads what GStreamer can (`gst-launch-1.0`): with most installations H.264, VP8 and VP9.
"""

import argparse
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import numpy as np

WIDTH, HEIGHT = 320, 240  # of the screen
OUT = Path(__file__).parent.parent / "build" / "films"
LARGEST = 720  # lines. An image with more is made smaller, because that adds nothing at 240


def frames(path: Path) -> tuple[float, Iterator[np.ndarray]]:
    """Images per second, and the brightness of all images"""
    command = ["gst-launch-1.0", "-q", "filesrc", f"location={path}", "!", "decodebin", "!"]
    command += ["videoconvert", "!", "video/x-raw,format=I420", "!", "y4menc", "!", "fdsink"]
    reader = subprocess.Popen(command, stdout=subprocess.PIPE)
    assert reader.stdout
    head = reader.stdout.readline().decode().split()
    if not head or head[0] != "YUV4MPEG2":
        raise SystemExit(f"GStreamer cannot read {path}")
    words = {word[0]: word[1:] for word in head[1:]}
    width, height = int(words["W"]), int(words["H"])
    above, below = map(int, words["F"].split(":"))
    size = width * height + 2 * ((width + 1) // 2) * ((height + 1) // 2)

    def images() -> Iterator[np.ndarray]:
        while reader.stdout.readline():
            data = reader.stdout.read(size)
            if len(data) < size:
                break
            yield np.frombuffer(data, np.uint8, width * height).reshape(height, width)
        reader.stdout.close()
        reader.terminate()

    return above / below, images()


def smaller(gray: np.ndarray, times: int) -> np.ndarray:
    height, width = (n // times for n in gray.shape)
    cut = gray[: height * times, : width * times].astype(np.float32)
    return cut.reshape(height, times, width, times).mean((1, 3))


def prepared(gray: np.ndarray, shape: float | None) -> np.ndarray:
    """The brightness from 0 to 255, without black stripes at the sides"""
    height, width = gray.shape
    if shape and width > height * shape:
        left = round((width - height * shape) / 2)
        gray = gray[:, left : width - left]
    elif shape:
        top = round((height - width / shape) / 2)
        gray = gray[top : height - top]
    times = -(-gray.shape[0] // LARGEST)
    gray = smaller(gray, times) if times > 1 else gray.astype(np.float32)
    return ((gray - 16) * (255 / 219)).clip(0, 255)  # videos use 16 to 235


def on_screen(gray: np.ndarray) -> np.ndarray:
    """The image as the screen would show it, with the mean of the pixels that lie in each"""
    height, width = gray.shape
    scale = min(WIDTH / width, HEIGHT / height)

    def shares(count: int, size: int) -> np.ndarray:
        edges = (np.arange(size + 1) - (size - count * scale) / 2) / scale
        first = np.arange(count)
        low = np.maximum(edges[:-1, None], first)
        return (np.minimum(edges[1:, None], first + 1) - low).clip(0) * scale

    return shares(height, HEIGHT) @ gray @ shares(width, WIDTH).T


def options(about: str) -> argparse.ArgumentParser:
    """What a tool can be told about the video"""
    first, _, usage = about.partition("\n\n")
    parser = argparse.ArgumentParser(
        description=first, epilog=usage, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--start", type=float, default=0.0, help="in seconds")
    parser.add_argument("--seconds", type=float, help="how much of it (default: all)")
    parser.add_argument("--shape", help="cut stripes at the sides off, such as 4:3")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) * 3 // 4))
    return parser


def shape_of(text: str | None) -> float | None:
    if not text:
        return None
    across, _, down = text.partition(":")
    return float(across) / float(down)


def convert[T](
    args: argparse.Namespace, work: Callable[[list[np.ndarray]], list[T]], chunk: int
) -> tuple[float, list[T]]:
    """Images per second, and what `work` finds for all images. It gets `chunk` of them at a time,
    in a process of its own."""
    if not args.video.is_file():
        raise SystemExit(f"there is no {args.video}")
    rate, images = frames(args.video)
    first = round(args.start * rate)
    stop = None if args.seconds is None else first + round(args.seconds * rate)
    images = islice(images, first, stop)
    found: list[T] = []
    # Each process has one thread, because all of them together already use the processor.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(args.jobs, get_context("spawn")) as pool:
        waiting = []
        while True:
            some = list(islice(images, chunk))
            if some:
                waiting.append(pool.submit(work, some))
            # A few at a time, so that the images of a long video do not fill the memory
            while waiting and (not some or len(waiting) > 2 * args.jobs):
                found += waiting.pop(0).result()
            if not some:
                break
            if sys.stderr.isatty():
                print(f"\r{len(found)} images", end="", file=sys.stderr)
    if not found:
        raise SystemExit("no images in this part of the video")
    print(f"\r{len(found)} images, {len(found) / rate:.1f} s at {rate:.2f} images/s")
    return rate, found
