"""Show what the compiler makes of a shader in the kernel language.

Usage: python -m lang FILE.pcc [--size W H]
"""

import argparse
import sys
from pathlib import Path

from lang.listing import listing
from lang.shader import CompiledShader
from lang.source import CompileError


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("file", type=Path, metavar="FILE.pcc")
    parser.add_argument("--size", type=int, nargs=2, default=(320, 240), metavar=("W", "H"))
    args = parser.parse_args()
    if not args.file.is_file():
        parser.error(f"there is no file {args.file}")
    try:
        print(listing(CompiledShader.load(args.file), *args.size), end="")
    except CompileError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
