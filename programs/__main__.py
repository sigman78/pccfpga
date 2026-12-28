"""Look at programs, in the simulator or on the board.

just run                                list all programs, also those of `just stress`
just run ball --time 3.3                draw a shader or scene as it is after 3.3 s
just run ball ball.hand                 both versions, that in the kernel language and that by hand
just run my/own.pcc                     one in any other file
just run mandelbrot --report            an example is also compared with its reference
just run mesh                           mesh, particles, spectral or slug, in full size
just run film --film FILE.tiles         a video that tools/pack_film.py has packed
just run cornell --images 20            its first 20 images, because it keeps light in memory
just run shaders                        a whole group: examples, shaders, scenes or motion
just run ball --board /dev/ttyUSB0      on the board. A shader stays on the display
just run shaders --board PORT --check   draw on the board, and compare with the simulator

Images are saved in build/images/. The exit code is 1 if one is wrong.
"""

import argparse
import sys
from pathlib import Path

from lang.source import CompileError
from programs import catalogue, display, run_kernels, run_shaders
from programs.catalogue import NAMES, names_of, resolve
from programs.run_kernels import PICTURES
from shader.scene import is_scene

MOTION = tuple(display.PROGRAMS)  # stress kernels that also run in full size, image after image
GROUPS = {group: names_of(group) for group in ("examples", "shaders", "scenes")}
GROUPS["motion"] = list(MOTION)
# The options that do something for each way to run a program
OPTIONS = {
    "image": {"size", "png", "scale", "target", "seed", "check_arrays", "trace", "report"},
    "shader": {"size", "time", "png", "scale"},
    "scene": {"time", "png", "scale", "images"},
    "motion": {"images", "film"},
    "image on the board": set[str](),
    "shader on the board": {"check", "seconds", "png"},
    "scene on the board": {"check", "seconds", "png"},
    "motion on the board": {"check", "seconds", "images", "film", "sound", "delay"},
}


def kind_of(name: str) -> str:
    """Of a program, or of a file that is not in the catalogue."""
    if name in MOTION:
        return "motion"
    if name in NAMES:
        return NAMES[name].kind
    return "scene" if is_scene(Path(name)) else "shader"


def way_text(way: str) -> str:
    kind, _, place = way.partition(" ")
    names = {"image": "an example", "motion": "which runs in motion"}
    return f"{names.get(kind, f'a {kind}')} {place}".strip()


def print_list() -> None:
    print("A name means the version in the kernel language. Those with * also have NAME.hand.")
    print("`just stress` runs the groups stress and study, and `just run` the others.")
    print(f"It also shows {', '.join(MOTION)} in motion.")
    for group in catalogue.GROUPS:
        print(f"\n{group}")
        for name in names_of(group):
            mark = "*" if len(NAMES[name].names) > 1 else " "
            print(f"  {name:16}{mark} {NAMES[name].about}")


def parse(argv: list[str] | None) -> tuple[argparse.Namespace, dict[str, str]]:
    """The options, and for each program how it runs: one of OPTIONS."""
    parser = argparse.ArgumentParser(
        prog="just run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", metavar="NAME", help="or FILE.pcc, or a group")
    add = parser.add_argument
    add("--list", action="store_true", help="list all programs")
    add("--board", metavar="PORT", help="serial port, such as /dev/ttyUSB0")
    add("--png", "-o", type=Path, metavar="FILE", help="default: build/images/NAME.png")
    add("--scale", type=int, help="PNG pixels per pixel")
    add("--size", type=int, nargs=2, metavar=("W", "H"), help="of an example or shader")
    add("--time", type=float, help="of the image of a shader or scene, in seconds")
    add(
        "--images",
        type=int,
        help="to draw or check in motion (default 2), or for a scene with memory (6)",
    )
    add(
        "--film",
        type=Path,
        metavar="FILE",
        help="for film: a video as tiles, see tools/pack_film.py",
    )
    group = parser.add_argument_group("on the board")
    group.add_argument("--check", action="store_true", help="compare with the simulator")
    group.add_argument("--sound", type=Path, metavar="FILE", help="for film: its video, or music")
    group.add_argument("--delay", type=float, metavar="MS", help="of the sound, or less than 0")
    group.add_argument("--seconds", type=float, help="for each (default 2, in motion 20)")
    run_kernels.add_options(parser.add_argument_group("examples, in the simulator"))
    args = parser.parse_args(argv)

    ways: dict[str, str] = {}
    for text in [name for word in args.names for name in GROUPS.get(word, [word])]:
        name = resolve(text) or text
        if name not in NAMES and not (text.endswith(".pcc") and Path(text).is_file()):
            parser.error(f"unknown program {text}; see just run --list")
        way = kind_of(name)
        if way == "kernel":
            parser.error(f"{name} shows nothing here: use just stress {name}")
        ways[name] = f"{way} on the board" if args.board else way
    given = {name for name, value in vars(args).items() if value not in (None, False)}
    for name, way in ways.items():
        if wrong := given - OPTIONS[way] - {"names", "board"}:
            options = ", ".join("--" + option.replace("_", "-") for option in sorted(wrong))
            parser.error(f"{options} does nothing for {name}, {way_text(way)}")
    if args.film and "film" not in ways:
        parser.error("--film needs the program film")
    if args.sound and list(ways) != ["film"]:
        parser.error("--sound needs the program film, and no other")
    if args.sound and args.check:
        parser.error("--check does not play, so --sound does nothing")
    if args.delay is not None and not args.sound:
        parser.error("--delay needs --sound")
    if args.png and len(ways) > 1:
        parser.error("--png needs a single program")
    if args.scale is not None and args.scale < 1:
        parser.error("--scale must be at least 1")
    return args, ways


def run(args: argparse.Namespace, ways: dict[str, str]) -> bool:
    def picture(name: str) -> Path:
        return args.png or PICTURES / f"{Path(name).name.removesuffix('.pcc')}.png"

    def those(*kinds: str) -> list[str]:
        return [name for name, way in ways.items() if way.split(" on ")[0] in kinds]

    good, size = True, tuple(args.size) if args.size else None
    examples, drawn, moving = those("image"), those("shader", "scene"), those("motion")
    if args.board:
        if examples:
            good &= run_kernels.on_board(examples, args.board)
        if drawn:
            seconds = 2 if args.seconds is None else args.seconds
            good &= run_shaders.on_board(drawn, args.board, args.check, seconds, picture)
    else:
        if examples:
            print(run_kernels.row(run_kernels.COLUMNS))
        chosen = OPTIONS["image"] - {"png", "size"}
        options = {o: getattr(args, o) for o in chosen if getattr(args, o) is not None}
        for name in examples:
            good &= run_kernels.simulate(name, picture(name), size, **options)
        for name in drawn:
            run_shaders.draw(name, picture(name), size, args.time or 0.0, args.scale, args.images)
    if moving:
        seconds = 20 if args.seconds is None else args.seconds
        images = 2 if args.images is None else args.images
        extra = (args.film, args.sound, (args.delay or 0) / 1000)
        good &= display.run(moving, args.board, args.check, seconds, images, PICTURES, *extra)
    return good


def main(argv: list[str] | None = None) -> int:
    try:
        args, ways = parse(argv)
        if ways and not args.list:
            return 0 if run(args, ways) else 1
        print_list()
        return 0
    except (CompileError, ValueError, OSError) as e:
        print(e, file=sys.stderr)
    except RuntimeError as e:
        if type(e).__name__ != "BoardError":
            raise
        print(e, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
