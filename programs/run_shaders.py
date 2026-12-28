"""Draw shaders and scenes, with the simulator or on the board."""

import struct
from collections.abc import Callable
from pathlib import Path

from host.png import write_png
from programs.catalogue import find_shader
from shader.counters import describe
from shader.scene import Scene
from shader.unit import SECOND, Control, simulate

SIZE = (320, 240)
CHECKED = ((0, 0.0), (61, 1.0), (1234, 20.6))  # number and time of the images to compare
FIRST = 6  # images that a scene with memory draws, if nobody says how many


def draw(
    name: str,
    png: Path,
    size: tuple[int, int] | None = None,
    at: float = 0.0,
    scale: int | None = None,
    images: int | None = None,
) -> None:
    """One image with the simulator, at a time in seconds.

    A scene with its own memory draws its first `images` all at this time, and the last is saved.
    """
    shader, frame = find_shader(name), round(at * 59.5)
    if size is None:
        size = (shader.sizes[0], shader.sizes[1]) if isinstance(shader, Scene) else SIZE
    if isinstance(shader, Scene) and shader.memory_bytes:
        own = bytearray(shader.memory_bytes)
        for number in range(images or FIRST):
            pixels, counters = simulate(shader, *size, number, round(at * SECOND), own=own)
    elif images:
        raise ValueError(f"--images does nothing for {name}, which has no memory")
    else:
        pixels, counters = simulate(shader, *size, frame, round(at * SECOND))
    write_png(png, *size, pixels, scale=scale or max(1, 640 // size[0]))
    each = counters.instructions * 8 / (size[0] * size[1])
    print(f"{name}: {each:.0f} instructions for 8 pixels, saved {png}", flush=True)


def counted(board) -> str:
    """What the last image spent its cycles on."""
    try:
        return describe(board.counts())
    except ValueError as e:  # a bitstream without counters still draws
        return str(e)


def compare(board, name: str, png: Path) -> bool:
    """Draw images on the board, and compare them with the simulator, bit for bit."""
    good, shader, pixels = True, find_shader(name), []
    for frame, at in CHECKED:
        now = round(at * SECOND)
        board.load(shader, frame, now)
        # As an f16, each half of these words is 0.53.
        words = (shader.memory_bytes if isinstance(shader, Scene) else 0) // 4
        own = bytearray(b"\x38" * 4 * words)
        board.write(board.layout.own, [0x38383838] * words)
        cycles = board.launch(Control.IMAGE)
        counts = counted(board)
        pixels = board.image()
        wanted, _ = simulate(shader, board.width, board.height, frame, now, own=own)
        wrong = sum(a != b for a, b in zip(pixels, wanted, strict=True))
        verdict = "equal to the simulator" if not wrong else f"{wrong} PIXELS ARE WRONG"
        # Lists of several kernels may have any order.
        if words and not (isinstance(shader, Scene) and shader.others):
            left = struct.pack(f"<{words}I", *board.read(board.layout.own, words))
        else:
            left = own
        if left != own:
            verdict, wrong = f"{verdict}, but ITS MEMORY IS WRONG", wrong + 1
        print(f"{name}, image {frame}: {verdict}, {cycles:,} cycles")
        print(f"  {counts}", flush=True)
        good &= not wrong
    write_png(png, board.width, board.height, pixels, scale=max(1, 640 // board.width))
    return good


def show(board, name: str, seconds: float) -> bool:
    """Let it run for a while. It stays on the display."""
    board.load(find_shader(name))
    board.run()
    seen = board.watch(seconds)
    least, most = seen.fewest_cycles, seen.most_cycles
    print(
        f"{name}: {seen.images_per_second:.1f} images/s, {least:,} to {most:,} cycles, "
        f"enough for {board.clock / most:.1f} images/s at the slowest, "
        f"{'LINES WERE LATE' if seen.late else 'no line was late'}"
    )
    board.launch(Control.IMAGE)  # one image alone, for its counters
    print(f"  {counted(board)}", flush=True)
    board.run()
    return not seen.late


def on_board(
    names: list[str], port: str, check: bool, seconds: float, picture: Callable[[str], Path]
) -> bool:
    from shader.board import Board  # needs pyserial

    good = True
    with Board(port) as board:
        print(f"{board.width} x {board.height} pixels, core at {board.clock / 1e6:.2f} MHz")
        for name in names:
            good &= compare(board, name, picture(name)) if check else show(board, name, seconds)
    return good
