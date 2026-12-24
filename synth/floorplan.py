"""Where the block RAMs of the shader unit go. A hook for nextpnr (`--pre-place`), not a module.

The LFE5U-85F has four rows of 52 block RAMs, at y = 22, 46, 70 and 82, and rows of multipliers
between them, at y = 10, 34 and 58. Left alone, the placer puts the logic first and gives the RAMs
what is left. docs/targets/ecp5/README.md has the measurements behind this plan.

- The line buffer of the display is written with the clock of the memory and read with that of the
  pixels, which has time. So it stands with the logic of the SDRAM, at the right side of the chip.
- Each physical lane has its registers in one block, next to a row of multipliers.

Every RAM that is not named here is left to the placer. If a name finds nothing, the run stops: the
design has changed, and a placement without this plan is not known to be fast enough.
"""

import os
import re
import sys

ctx = globals()["ctx"]  # from nextpnr

# Left and right half of the block of each core
CORES = [((82, 84, 87, 89), (93, 96, 98, 100)), ((31, 33, 35, 37), (42, 44, 46, 49))]
# Name of the RAMs, y, and x of their sites in the order of the names. There may be more sites.
PLAN = [
    (r"display\.line_buffer\.mem\.0\.\d+$", 70, (114, 116, 118)),
    (r"unit\.memory\.answers\.u_ram\.mem\.0\.\d+$", 70, (120,)),
]


def stop(message: str) -> None:
    print(f"floorplan: {message}", file=sys.stderr, flush=True)
    os._exit(1)  # an exception would not stop nextpnr


sites = {}
for bel in ctx.getBels():
    if ctx.getBelType(bel) == "DP16KD":
        at = ctx.getBelLocation(bel)
        sites[at.x, at.y] = bel
rams = sorted(name for name, cell in ctx.cells if cell.type == "DP16KD")
LANE = r"g_core\[(\d)\]\.core\.g_lane\[(\d)\]\.vgprs_"
found = {m.groups() for name in rams if (m := re.search(LANE, name))}
cores, lanes = (len({pair[n] for pair in found}) for n in (0, 1))
if lanes not in (2, 4) or cores > len(CORES):
    stop(f"no plan for {cores} cores with {lanes} lanes")
for core, (left, right) in enumerate(CORES[:cores]):
    if core and os.environ.get("PLAN") == "free":
        continue
    # Each lane has 4 block RAMs in a build with 4 lanes, and 8 in one with 2.
    places = [(22, left), (22, right), (46, right), (46, left)]
    if lanes == 2:
        places = [(22, left + right), (46, left + right)]
    for lane, (y, columns) in enumerate(places):
        name = rf"g_core\[{core}\]\.core\.g_lane\[{lane}\]\.vgprs_[ab]\.mem\.0\.\d+$"
        PLAN.append((name, y, columns))
placed = 0
for pattern, y, columns in PLAN:
    names = [name for name in rams if re.search(pattern, name)]
    if not names:
        stop(f"no block RAM is called {pattern}")
    if len(names) > len(columns):
        stop(f"{len(names)} block RAMs for the {len(columns)} sites of {pattern}")
    for name, x in zip(names, columns, strict=False):
        ctx.cells[name].setAttr("BEL", str(sites[x, y]))
        placed += 1
print(f"floorplan: {placed} block RAMs have their places", flush=True)
