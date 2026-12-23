"""Builds the whole shader unit with Verilator, and runs it with its host at the serial port."""

import pickle
from contextlib import suppress
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from cocotb_tools import config
from cocotb_tools.runner import get_runner

from tb.cosim import (
    BUILD,
    PACKAGES,
    PROBES,
    ROOT,
    States,
    Times,
    read_limits,
    read_states,
    read_times,
)
from tools import toolchain

PROBED = ("times", "limits", "sdram", "states")
THIRD_PARTY = ROOT / "rtl" / "pvrfpga"


@dataclass
class Result:
    """What one session of the host has seen."""

    error: str = ""
    cycles: list[int] = field(default_factory=list)  # of each image and launch
    images: list[list[int]] = field(default_factory=list)  # as they are in memory
    display: list[int] = field(default_factory=list)  # the last one, as the display got it
    saved: list[bytes] = field(default_factory=list)  # by the steps `save`
    answers: list[list[int]] = field(default_factory=list)  # to the steps `read`
    faults: list[int] = field(default_factory=list)  # STATUS after each fault
    late: int = 0  # lines that did not arrive in time
    spent: dict[str, int] = field(default_factory=dict)  # cycles by kind, see shader_tb.sv
    # With `times`, for each launch: tb/core_probe.sv, tb/memory_probe.sv and tb/sdram_probe.sv
    times: list[Times] = field(default_factory=list)
    limits: list[dict[str, int]] = field(default_factory=list)
    sdram: list[dict[str, int]] = field(default_factory=list)
    states: list[States] = field(default_factory=list)  # also from tb/memory_probe.sv


# What the host does, one after the other. Each step is a name with its arguments:
#   load SHADER [FRAME TIME]   write a shader and everything it needs
#   write ADDRESS WORDS        over the serial port
#   fill ADDRESS BYTES         put data into memory at once. Both are multiples of 2
#   program WORDS              put a program into the core at once
#   save ADDRESS SIZE          copy memory at once
#   read ADDRESS COUNT
#   image                      draw one image, and copy it from memory
#   launch                     run the loaded kernel once
#   refreshes N                wait for the display
#   visible                    wait until the display is in the upper half of an image
#   display                    wait until the last image is on the display from top to bottom
Step = tuple


def sources() -> list[Path]:
    design = sorted(set((ROOT / "rtl").glob("*.sv")) - set(PACKAGES))
    design += sorted(THIRD_PARTY.glob("*.sv")) + sorted((ROOT / "rtl" / "shader").glob("*.sv"))
    return [
        ROOT / "tb" / "shader.vlt",
        *PACKAGES,
        *design,
        ROOT / "tb" / "sdram_model.sv",
        ROOT / "tb" / "shader_tb.sv",
        *PROBES,
        ROOT / "tb" / "sdram_probe.sv",
    ]


@cache
def build(lanes: int, scale: int, core_hz: int) -> Path:
    folder = BUILD / f"shader-{lanes}-{scale}-{core_hz}"
    folder.mkdir(parents=True, exist_ok=True)
    libraries = config.libs_dir
    parameters = {"LANES": lanes, "SCALE": scale, "CORE_HZ": core_hz}
    result = toolchain.run(
        "verilator",
        *("--cc", "--exe", "--build", "-j", "0", "--vpi", "--prefix", "Vtop", "-o", "shader_tb"),
        *("--timing", "--timescale", "1ns/1ps", "--assert", "-Wall", "--top-module", "shader_tb"),
        *(f"-G{name}={value}" for name, value in parameters.items()),
        *("--Mdir", folder),
        *("-LDFLAGS", f"-Wl,-rpath,{libraries} -L{libraries} -lcocotbvpi_verilator"),
        config.share_dir / "lib" / "verilator" / "verilator.cpp",
        *sources(),
    )
    if result.returncode:
        raise toolchain.ToolError(f"cannot build shader_tb:\n{result.stdout}{result.stderr}")
    return folder


def run(
    steps: list[Step],
    folder: Path,
    lanes: int = 4,
    scale: int = 2,
    core_hz: int = 80_000_000,
    buttons: int = 0,
    times: bool = False,
    show: bool = False,
) -> Result:
    """Let the host do `steps` on the unit in simulation. A failed step is in `error`.

    With `show`, the display reads buffer 0 all the time, even if no image was drawn.
    """
    binary, folder = build(lanes, scale, core_hz), folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    outcome, log = folder / "result.pickle", folder / "bench.log"
    outcome.unlink(missing_ok=True)
    (folder / "job.pickle").write_bytes(pickle.dumps((steps, scale, buttons)))
    probes = {name: folder / f"{name}.txt" for name in PROBED}
    plusargs = [f"+{name}={path}" for name, path in probes.items()] if times else []
    plusargs += ["+show"] if show else []
    with suppress(SystemExit, RuntimeError):  # what counts is the result that the bench writes
        get_runner("verilator").test(
            test_module="tb.shader_bench",
            hdl_toplevel="shader_tb",
            hdl_toplevel_lang="verilog",
            build_dir=binary,
            test_dir=folder,
            extra_env={"SHADER_FOLDER": str(folder)},
            log_file=log,
            plusargs=plusargs,
        )
    if not outcome.exists():
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else "(no log)"
        raise RuntimeError(f"the test bench stopped without a result:\n{text[-4000:]}")
    result: Result = pickle.loads(outcome.read_bytes())
    if times and not result.error:
        result.times = read_times(probes["times"])
        result.limits = read_limits(probes["limits"])
        result.sdram = read_limits(probes["sdram"])
        result.states = read_states(probes["states"])
        for path in probes.values():
            path.unlink()
    return result
