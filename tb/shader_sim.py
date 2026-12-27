"""Builds the whole shader unit with Verilator, and runs it with its host at the serial port."""

import pickle
import shutil
import subprocess
import tempfile
from contextlib import suppress
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from cocotb_tools import config
from cocotb_tools.runner import get_runner

from shader.counters import Counts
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
LIMITS = ROOT / "tb" / "limits.patch"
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
    counts: list[Counts] = field(default_factory=list)  # by the steps `counts`
    cores: list[list[Counts]] = field(default_factory=list)  # the same for each core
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
#   kernels WORDS KERNELS      write a program with several kernels, and the table of them
#   submit ENTRIES...          hand over entries of the command processor
#   wait [NUMBER]              until as many entries are done since `kernels`, or all
#   counts                     read the performance counters of the last image or launch
#   refreshes N                wait for the display
#   visible                    wait until the display is in the upper half of an image
#   display                    wait until the last image is on the display from top to bottom
Step = tuple


def sources() -> list[Path]:
    """All of them are in `rtl/` and `tb/`."""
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


def relaxed_sources(folder: Path) -> list[Path]:
    """A copy of the sources with tb/limits.patch, which makes the limits of the core plusargs."""
    found = []
    with tempfile.TemporaryDirectory() as work:
        for name in (source.relative_to(ROOT) for source in sources()):
            (Path(work) / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, Path(work) / name)
            found.append(name)
        command = ["git", "apply", str(LIMITS)]
        result = subprocess.run(command, cwd=work, capture_output=True, text=True)
        if result.returncode:
            raise toolchain.ToolError(f"{LIMITS.name} does not fit the RTL:\n{result.stderr}")
        for name in found:  # another process may use this copy, so it changes only if it has to
            text, place = (Path(work) / name).read_bytes(), folder / name
            if not place.exists() or place.read_bytes() != text:
                place.parent.mkdir(parents=True, exist_ok=True)
                place.write_bytes(text)
    return [folder / name for name in found]


def build(
    lanes: int,
    scale: int,
    core_hz: int,
    relaxed: bool = False,
    cores: int = 1,
    memory_hz: int = 100_000_000,
) -> Path:
    return _build(lanes, scale, core_hz, relaxed, cores, memory_hz)


@cache
def _build(lanes: int, scale: int, core_hz: int, relaxed: bool, cores: int, memory_hz: int) -> Path:
    kind = ("-relaxed" if relaxed else "") + (f"-{cores}-cores" if cores > 1 else "")
    kind += f"-memory-{memory_hz}" if memory_hz != 100_000_000 else ""
    folder = BUILD / f"shader-{lanes}-{scale}-{core_hz}{kind}"
    with toolchain.building(folder):
        files = relaxed_sources(folder / "sources") if relaxed else sources()
        libraries = config.libs_dir
        parameters = {"LANES": lanes, "SCALE": scale, "CORE_HZ": core_hz, "CORES": cores}
        parameters["MEMORY_HZ"] = memory_hz
        result = toolchain.run(
            "verilator",
            *("--cc", "--exe", "--build", "-j", "0", "--vpi", "--prefix", "Vtop"),
            *("-o", "shader_tb"),
            *("--timing", "--timescale", "1ns/1ps", "--assert", "--top-module", "shader_tb"),
            *(("-Wno-ZERODLY",) if relaxed else ("-Wall",)),
            *(f"-G{name}={value}" for name, value in parameters.items()),
            *("--Mdir", folder),
            *("-LDFLAGS", f"-Wl,-rpath,{libraries} -L{libraries} -lcocotbvpi_verilator"),
            config.share_dir / "lib" / "verilator" / "verilator.cpp",
            *files,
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
    sdram: bool = False,
    show: int | None = None,
    relaxed: dict[str, int] | None = None,
    cores: int = 1,
    memory_hz: int = 100_000_000,
) -> Result:
    """Let the host do `steps` on the unit in simulation. A failed step is in `error`.

    With `show`, the display reads the image at this address all the time, even if none was drawn.
    `relaxed` runs a copy of the unit with other limits: the plusargs of tb/limits.patch.
    Both `times` and `relaxed` are only for one core. `sdram` needs only the probe of the SDRAM.
    """
    if (times or relaxed is not None) and cores > 1:
        raise ValueError("the probes and tb/limits.patch are for one core")
    binary = build(lanes, scale, core_hz, relaxed is not None, cores, memory_hz)
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    outcome, log = folder / "result.pickle", folder / "bench.log"
    outcome.unlink(missing_ok=True)
    (folder / "job.pickle").write_bytes(pickle.dumps((steps, scale, buttons)))
    names = PROBED if times else ("sdram",) if sdram else ()
    probes = {name: folder / f"{name}.txt" for name in names}
    plusargs = [f"+{name}={path}" for name, path in probes.items()]
    plusargs += [f"+show={show}"] if show is not None else []
    plusargs += [f"+{name}={value}" for name, value in (relaxed or {}).items()]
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
    if probes and not result.error:
        result.sdram = read_limits(probes["sdram"])
        if times:
            result.times = read_times(probes["times"])
            result.limits = read_limits(probes["limits"])
            result.states = read_states(probes["states"])
        for path in probes.values():
            path.unlink()
    return result
