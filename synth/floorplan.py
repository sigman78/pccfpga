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

LEFT, RIGHT = (82, 84, 87, 89), (93, 96, 98, 100)
# Each lane has 4 block RAMs in a build with 4 lanes, and 8 in one with 2.
LANES = {
    4: [(22, LEFT), (22, RIGHT), (46, RIGHT), (46, LEFT)],
    2: [(22, LEFT + RIGHT), (46, LEFT + RIGHT)],
}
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
lanes = {m[1] for name in rams if (m := re.search(r"g_lane\[(\d)\]\.vgprs_", name))}
if len(lanes) not in LANES:
    stop(f"no plan for {len(lanes)} lanes")
for lane, (y, columns) in enumerate(LANES[len(lanes)]):
    PLAN.append((rf"g_lane\[{lane}\]\.vgprs_[ab]\.mem\.0\.\d+$", y, columns))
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
