"""Check requirement, decision and issue IDs against docs/conventions.md.

Usage: python -m tools.check_ids
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ["*.md", "docs/**/*.md", "spec/*.yaml", "sim/*.py", "tests/*.py", "rtl/*.sv", "tb/*.sv"]
FOLDERS = ("tools", "host", "programs", "pathtracer", "tb", "lang", "shader")
SOURCES += [f"{folder}/**/*.{kind}" for folder in FOLDERS for kind in ("py", "md", "pcc")]
# The only file that may define each prefix.
HOME = {
    "ARCH": "docs/architecture.md",
    "ISA": "docs/isa.md",
    "SIM": "docs/verification.md",
    "TGT": "docs/fpga_target_profiles.md",
    "DEC": "docs/decisions.md",
    "ISS": "docs/issues.md",
}
ID = re.compile(rf"(\*\*)?\b((?:{'|'.join(HOME)})-\d{{3}})\b(?(1)(\*\*)?)")


def check(files: dict[str, str]) -> list[str]:
    """Return the problems found in a mapping of relative path to text."""
    defined, used, problems = defaultdict(list), defaultdict(set), []
    for path, text in files.items():
        for number, line in enumerate(text.splitlines(), 1):
            for m in ID.finditer(line):
                where = f"{path}:{number}"
                if m[1] and m[3]:
                    defined[m[2]].append(where)
                    home = HOME[m[2].split("-")[0]]
                    if path != home:
                        problems.append(f"{where}: {m[2]} must be defined in {home}")
                else:
                    used[m[2]].add(where)
    for name, places in defined.items():
        if len(places) > 1:
            problems.append(f"{name} is defined more than once: {', '.join(places)}")
    for name in sorted(set(used) - set(defined)):
        problems.append(f"{name} is not defined; used at {', '.join(sorted(used[name]))}")
    return problems


def read_sources() -> dict[str, str]:
    paths = sorted(p for pattern in SOURCES for p in ROOT.glob(pattern))
    return {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in paths}


def main() -> int:
    problems = check(read_sources())
    print("\n".join(problems) or "IDs are consistent")
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
