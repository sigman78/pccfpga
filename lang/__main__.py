"""Show what the compiler makes of a shader or of kernels in the kernel language.

Usage: python -m lang NAME|FILE.pcc [--size W H] [--costs PROFILE]
"""

import argparse
import sys
from pathlib import Path

from lang.include import read
from lang.kernel import CompiledKernel, kernel_names
from lang.listing import kernel_listing, listing
from lang.shader import CompiledShader
from lang.source import CompileError
from programs.catalogue import file_of, resolve
from tools.trace.cost import load_costs


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("file", metavar="NAME", help="of a program, or FILE.pcc")
    parser.add_argument(
        "--size", type=int, nargs=2, default=(320, 240), metavar=("W", "H"), help="shaders only"
    )
    parser.add_argument(
        "--costs",
        choices=sorted(load_costs()),
        help="the hardware to make it fast for, from spec/costs.yaml",
    )
    args = parser.parse_args()
    costs = {"costs": args.costs} if args.costs else {}
    known = resolve(args.file)
    path = file_of(known) if known else Path(args.file)
    if path is None or not path.is_file():
        parser.error(f"there is no program or file {args.file} in the kernel language")
    try:
        source = read(path)
        if names := kernel_names(source):
            print(
                "\n".join(kernel_listing(CompiledKernel(source, name, **costs)) for name in names),
                end="",
            )
        else:
            print(listing(CompiledShader.load(path, **costs), *args.size), end="")
    except CompileError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
