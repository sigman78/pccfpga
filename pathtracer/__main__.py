"""Render the coffee maker on the board: python -m pathtracer PORT

The scene is in scenes/coffee/ (see coffee.py for the credit). The picture is as high as the image
of the bitstream: 240 lines, or 480 with one that was built with `just bitstream --scale 1`. The
board needs the host only to get the scene, and goes on with the picture until something else is
loaded.
"""

import argparse
import re
import time
from pathlib import Path

import numpy as np

from host.png import write_png
from pathtracer import coffee
from shader.board import Board
from shader.scene import Scene
from shader.unit import Control, Register

SOURCE = Path(__file__).with_name("path.pcc")
BUILD = Path(__file__).parents[1] / "build" / "pathtracer"
FOLDER = Path(__file__).with_name("scenes") / "coffee"


def sized(source: str, width: int, height: int) -> str:
    """The kernels for a display of this size. The picture in its middle is 4 : 5."""
    across = height * 4 // 5
    sizes = {"WIDTH": width, "HEIGHT": height, "ACROSS": across}
    sizes["MEMORY"] = coffee.layout(across, height).itemsize
    for name, value in sizes.items():
        source, found = re.subn(rf"(?m)^const {name} = \d+;", f"const {name} = {value};", source)
        if found != 1:
            raise ValueError(f"path.pcc needs one constant {name}")
    return source


def compiled(source: str, width: int, height: int, name: str = "path") -> Scene:
    """The kernels of `source`, which is path.pcc or a version of it."""
    BUILD.mkdir(parents=True, exist_ok=True)
    kernels = BUILD / f"{name}{height}.pcc"
    kernels.write_text(sized(source, width, height), "utf-8")
    return Scene.load(kernels)


def send(board: Board, packed: coffee.Packed) -> int:
    """Send the scene. Returns how many bytes that are."""
    own = board.layout.own
    data = packed.memory(own)
    data += bytes(-len(data) % 4)
    if own + coffee.layout(*packed.size).itemsize > 1 << 25:
        raise ValueError("the scene and the picture do not fit into 32 MB")
    board.set(Register.CONTROL, Control.RESET)
    board.write(own, np.frombuffer(data, np.uint32).tolist())
    return len(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("port")
    parser.add_argument("--folder", type=Path, default=FOLDER, help="with scene_v0.6.xml")
    parser.add_argument("--seconds", type=float, default=120, help="then read it (default 120)")
    parser.add_argument("-o", "--output", type=Path, default=BUILD / "coffee.png")
    args = parser.parse_args()
    with Board(args.port) as board:
        kernels = compiled(SOURCE.read_text("utf-8"), board.width, board.height)
        send(board, coffee.load(args.folder, board.height * 4 // 5, board.height))
        board.load(kernels)
        board.run()
        print(f"{board.width} x {board.height}, picture after {args.seconds:g} s", flush=True)
        time.sleep(args.seconds)
        board.check()
        pixels = [pixel | 0xFF000000 for pixel in board.image()]
        write_png(args.output, board.width, board.height, pixels, scale=480 // board.height)
        print(f"{board.get(Register.FRAME)} images, the last one is in {args.output}")


if __name__ == "__main__":
    main()
