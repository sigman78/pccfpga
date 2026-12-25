"""Runs a kernel launch on the whole shader unit in simulation, with its SDRAM (SIM-016).

Memory and program are filled in at once, because the serial port would take most of the time.
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path

from shader.counters import Counts
from shader.unit import TARGET, Control, Register, describe
from sim.core import KernelDescriptor
from sim.target import load_target
from tb import cosim, shader_sim

LANES, SCALE, CORE_HZ = load_target(TARGET).phys_lanes, 2, 75_000_000
UNIT = (LANES, SCALE, CORE_HZ)  # of shader_sim.build
SHOWN = 16 << 20  # what the display reads: far behind the buffers of all kernels


@dataclass
class Launch:
    cycles: int
    image: bytes  # of memory afterwards
    times: cosim.Times
    limits: dict[str, int]  # tb/memory_probe.sv
    sdram: dict[str, int]  # tb/sdram_probe.sv
    states: cosim.States
    counts: Counts  # of the hardware

    @property
    def order(self) -> list[tuple[int, int, int]]:
        """Which warp ran each instruction, for `sim.core.Core.run`. The memory unit keeps the order
        of the instructions, so it is also that of all memory accesses."""
        starts = sorted((at["first"], key[:3]) for key, (_, at) in self.times.items())
        return [warp for _, warp in starts]


def run(
    words: list[int],
    kernel: KernelDescriptor,
    base: int,
    image: bytes,
    display: bool = False,
    relaxed: dict[str, int] | None = None,
    probes: bool = True,
    cores: int = 1,
) -> Launch:
    """Run a launch on memory that has `image` from address `base` on.

    `relaxed` is that of shader_sim.run. Without `probes`, this is faster, but only the counters of
    the hardware and the probe of the SDRAM are there. Several `cores` need that.

    Nothing here checks the program or its result: the simulator has to run the launch, too.
    """
    if base + len(image) > SHOWN:
        raise ValueError("the buffers reach into what the display reads")
    control = Register.CONTROL.address
    steps: list[shader_sim.Step] = [
        ("write", control, [Control.RESET]),
        ("write", Register.BUFFER_0.address, [SHOWN] * 3),
        ("program", words),
        ("fill", base, image),
        *(("write", *write) for write in describe(kernel)),
        ("write", control, [0]),
        ("visible",),
        ("launch",),
        ("save", base, len(image)),
        ("counts",),
    ]
    with tempfile.TemporaryDirectory() as folder:
        result = shader_sim.run(
            steps,
            Path(folder),
            *UNIT,
            times=probes,
            sdram=True,
            show=display,
            relaxed=relaxed,
            cores=cores,
        )
    if result.error or result.faults:
        raise RuntimeError(result.error or f"the core reports a fault: {result.faults}")
    # The display reads one line of the image every 6,350 cycles of the memory clock.
    sdram = result.sdram[-1]
    if (
        sdram["display"]
        and not display
        or display
        and not sdram["display"] > sdram["all"] // 20 - 640
    ):
        raise RuntimeError(f"the display was not in the expected state: {sdram}")
    if not probes:
        return Launch(result.cycles[-1], result.saved[-1], {}, {}, sdram, [], result.counts[-1])
    last = result.times[-1], result.limits[-1], sdram, result.states[-1], result.counts[-1]
    return Launch(result.cycles[-1], result.saved[-1], *last)
