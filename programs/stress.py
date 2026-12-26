"""Run stress kernels, compare them with their references, and show where they strain the ISA.

just stress                              run all of them, without the study kernels
just stress bfs --seed 1 --mix           one of them, with random scheduling and its instruction mix
just stress sobel sobel.hand             both versions of one
just stress study                        those that are not in the baseline of the counters
just stress raster --report              also analyze the run in the browser
just stress sobel --board /dev/ttyUSB0   on the board

Those that draw an image save it in build/images/. The exit code is 1 if a result is wrong.
"""

import argparse
import sys

from lang.source import CompileError
from programs import run_kernels
from programs.catalogue import NAMES, names_of, resolve

GROUPS = {group: names_of(group) for group in ("stress", "study")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="just stress",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    known = [name for name, entry in NAMES.items() if entry.group in GROUPS]
    listed = f"stress (default), study, {', '.join(known)}"
    parser.add_argument("names", nargs="*", default=["stress"], metavar="NAME", help=listed)
    parser.add_argument("--board", metavar="PORT", help="serial port, such as /dev/ttyUSB0")
    parser.add_argument("--mix", action="store_true", help="also show the instruction mix")
    run_kernels.add_options(parser)
    args = parser.parse_args(argv)
    names = []
    for text in [name for word in args.names for name in GROUPS.get(word, [word])]:
        if (name := resolve(text)) not in known:
            hint = "; it is for just run" if name else "; just run lists all programs"
            parser.error(f"{text} is no stress kernel{hint}")
        names.append(name)
    names = list(dict.fromkeys(names))
    options = {o: v for o, v in vars(args).items() if o not in ("names", "board") and v}
    if args.seed is not None:
        options["seed"] = args.seed
    try:
        if args.board:
            if options:
                parser.error(f"on the board, --{', --'.join(options)} does nothing")
            return 0 if run_kernels.on_board(names, args.board) else 1
        return 0 if run_kernels.simulate_all(names, **options) else 1
    except (CompileError, ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
