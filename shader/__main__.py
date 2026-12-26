"""Draw shaders with the simulator or on the board.

Usage: python -m shader NAME|FILE.pcc [--png FILE] [--size W H] [--time S]
       python -m shader NAME... --board PORT [--check | --seconds S] [--png FILE]

Without `--board`, the simulator draws one image into `build/shader/NAME.png`. With it, each shader
runs on the board and appears on its display. The hardware counts what each cycle of an image was
spent on. `--check` draws single images instead, reads them back
and compares them with the simulator, bit for bit.
"""

import argparse
import sys
from pathlib import Path

from host.png import write_png
from lang.shader import CompiledShader
from lang.source import CompileError
from programs.catalogue import NAMES, file_of, resolve
from programs.shaders.gallery import SHADERS
from shader.counters import describe
from shader.scene import Scene, is_scene
from shader.toy import Shader
from shader.unit import SECOND, Control, simulate

ROOT = Path(__file__).resolve().parent.parent
CHECKED = ((0, 0.0), (61, 1.0), (1234, 20.6))  # number and time of the images for --check


def find(name: str) -> Shader | CompiledShader | Scene:
    """A shader or scene of the catalogue, or a file with one in the kernel language."""
    known = resolve(name)
    path = file_of(known) if known else Path(name)
    if path is None:
        return SHADERS[name]
    return Scene.load(path) if is_scene(path) else CompiledShader.load(path)


def draw(name: str, size: tuple[int, int], at: float, png: Path) -> None:
    frame = round(at * 59.5)
    pixels, counters = simulate(find(name), *size, frame, round(at * SECOND))
    write_png(png, *size, pixels, scale=max(1, 640 // size[0]))
    each = counters.instructions * 8 / (size[0] * size[1])
    print(f"{name}: {each:.0f} instructions for 8 pixels, {png}")


def counted(board) -> str:
    """What the last image spent its cycles on."""
    try:
        return describe(board.counts())
    except ValueError as e:  # a bitstream without counters still draws
        return str(e)


def check(board, name: str, png: Path) -> bool:
    good, shader = True, find(name)
    for frame, at in CHECKED:
        now = round(at * SECOND)
        board.load(shader, frame, now)
        cycles = board.launch(Control.IMAGE)
        counts = counted(board)
        pixels = board.image()
        wanted, _ = simulate(shader, board.width, board.height, frame, now)
        wrong = sum(a != b for a, b in zip(pixels, wanted, strict=True))
        verdict = "equal to the simulator" if not wrong else f"{wrong} PIXELS ARE WRONG"
        print(f"{name}, image {frame}: {verdict}, {cycles:,} cycles")
        print(f"  {counts}", flush=True)
        good &= not wrong
    write_png(png, board.width, board.height, pixels, scale=max(1, 640 // board.width))
    return good


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("names", nargs="*", metavar="NAME", help="or FILE.pcc; default: all")
    parser.add_argument("--list", action="store_true", help="show the shaders")
    parser.add_argument("--png", type=Path, help="default: build/shader/NAME.png")
    parser.add_argument("--size", type=int, nargs=2, default=(320, 240), metavar=("W", "H"))
    parser.add_argument("--time", type=float, default=0.0, help="in seconds")
    parser.add_argument("--board", metavar="PORT", help="serial port, such as /dev/ttyUSB0")
    parser.add_argument("--check", action="store_true", help="compare with the simulator")
    parser.add_argument("--seconds", type=float, default=2.0, help="for each shader (default 2)")
    args = parser.parse_args()
    known = {name for name, entry in NAMES.items() if entry.kind in ("shader", "scene")}
    files = {name for name in args.names if name.endswith(".pcc") and Path(name).is_file()}
    if unknown := set(args.names) - known - files:
        parser.error(f"unknown shader {', '.join(sorted(unknown))}; see --list")
    names = args.names or list(SHADERS)
    if args.list:
        for name, shader in SHADERS.items():
            count = len(shader.program(320, 240).words())
            print(f"{name:12} {count:4} instructions. {shader.about}")
        return

    def picture(name: str) -> Path:
        return args.png or ROOT / "build" / "shader" / f"{Path(name).stem}.png"

    if not args.board:
        for name in names:
            draw(name, tuple(args.size), args.time, picture(name))
        return
    from shader.board import Board, BoardError  # needs pyserial

    good = True
    try:
        with Board(args.board) as board:
            print(f"{board.width} x {board.height} pixels, core at {board.clock / 1e6:.2f} MHz")
            for name in names:
                if args.check:
                    good &= check(board, name, picture(name))
                    continue
                board.load(find(name))
                board.run()
                seen = board.watch(args.seconds)
                least, most = seen.fewest_cycles, seen.most_cycles
                print(
                    f"{name}: {seen.images_per_second:.1f} images/s, {least:,} to {most:,} cycles, "
                    f"enough for {board.clock / most:.1f} images/s at the slowest, "
                    f"{'LINES WERE LATE' if seen.late else 'no line was late'}"
                )
                board.launch(Control.IMAGE)  # one image alone, for its counters
                print(f"  {counted(board)}", flush=True)
                board.run()  # it stays on the display
                good &= not seen.late
    except BoardError as e:
        sys.exit(str(e))
    sys.exit(not good)


if __name__ == "__main__":
    try:
        main()
    except CompileError as e:
        sys.exit(str(e))
