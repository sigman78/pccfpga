"""Builds the RTL with Verilator and runs a launch on it, in step with the simulator (SIM-015)."""

import json
import pickle
import shutil
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from cocotb_tools import config
from cocotb_tools.runner import get_runner

from sim.core import KernelDescriptor
from sim.memory import Memory
from sim.sanitizers import Counters
from sim.target import DEFAULT_TARGET, Target, load_target
from tools import toolchain

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "cosim"
PACKAGES = [ROOT / "rtl" / f"{name}_pkg.sv" for name in ("isa", "target", "sfu", "core")]
STUB = "stub_core"
# The `cycles` of a trace record (SIM-013), in the order of tb/core_probe.sv
TIMES = ("enter", "ready", "issue", "first", "last", "lane", "request", "line", "result", "done")
TIMES += ("write",)
# Of the core, apart from the target. PHYS_LANES changes the lanes of the target.
Parameters = tuple[tuple[str, int], ...]


@dataclass
class Job:
    """What the bench needs to know about one run, apart from the program."""

    kernel: KernelDescriptor
    memory: Memory
    target: Target
    stage: int | None
    latency: tuple[int, int]
    stall: float
    seed: int
    timeout: int
    launches: int
    reset_after: int


@dataclass
class Outcome:
    error: Exception | None
    counters: Counters
    memory: Memory  # as the RTL left it
    cycles: int  # of the last launch, from its start until the core was ready again


def available() -> bool:
    """Whether the hardware tools, a C++ compiler, make and cocotb's part for Verilator are here."""
    library = any(config.libs_dir.glob("*cocotbvpi_verilator*"))
    return library and toolchain.installed() and all(map(shutil.which, ("g++", "make")))


def sources(core: str) -> list[Path]:
    """The SystemVerilog files of the test bench around one core, packages first."""
    if core == STUB:
        design = [ROOT / "tb" / "stub_core.sv"]
    else:
        design = sorted(set((ROOT / "rtl").glob("*.sv")) - set(PACKAGES))
        design.append(ROOT / "tb" / "core_probe.sv")
    return [*PACKAGES, *design, ROOT / "tb" / "tb_top.sv"]


def verilator_options(core: str, target: str, parameters: Parameters = ()) -> list[str]:
    macros = [f"-DCORE={core}", f"-DTARGET=target_pkg::{target.upper()}"]
    macros += [f"-DLANES={value}" for name, value in parameters if name == "PHYS_LANES"]
    values = "".join(f",.{name}({value})" for name, value in parameters if name != "PHYS_LANES")
    return ["-Wall", "--top-module", "tb_top", *macros, f"-DPARAMETERS={values}"]


@cache
def build(core: str, target: str, parameters: Parameters = ()) -> Path:
    """Compile the test bench and return its folder. Verilator skips what is up to date."""
    folder = BUILD / "-".join([core, target, *(f"{name}{value}" for name, value in parameters)])
    folder.mkdir(parents=True, exist_ok=True)
    libraries = config.libs_dir
    # cocotb's own build step would take Verilator from the PATH (DEC-072).
    result = toolchain.run(
        "verilator",
        *("--cc", "--exe", "--build", "-j", "0", "--vpi", "--prefix", "Vtop", "-o", "tb_top"),
        *("--Mdir", folder),
        *("-LDFLAGS", f"-Wl,-rpath,{libraries} -L{libraries} -lcocotbvpi_verilator"),
        *verilator_options(core, target, parameters),
        config.share_dir / "lib" / "verilator" / "verilator.cpp",
        *sources(core),
    )
    if result.returncode:
        raise toolchain.ToolError(f"cannot build {core}:\n{result.stdout}{result.stderr}")
    return folder


def add_times(trace: Path, times: Path) -> None:
    """Give the records of the last launch in a trace of the RTL their `cycles` (SIM-013)."""
    found: dict[tuple[int, ...], tuple[int, dict[str, int]]] = {}
    for line in times.read_text(encoding="utf-8").splitlines():
        if line == "launch":
            found.clear()
            continue
        x, y, warp, seq, pc, *cycles = map(int, line.split())
        named = {name: at for name, at in zip(TIMES, cycles, strict=True) if at >= 0}
        found[x, y, warp, seq] = pc, named
    lines = trace.read_text(encoding="utf-8").splitlines()
    for n, line in enumerate(lines):
        record = json.loads(line)
        if "issue_seq_id" in record:
            pc, cycles = found[*record["workgroup"], record["warp_id"], record["issue_seq_id"]]
            assert pc == record["pc"]
            lines[n] = json.dumps(record | {"cycles": cycles}, separators=(",", ":"))
    trace.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def cosim(
    program: str,
    kernel: KernelDescriptor,
    memory: Memory,
    folder: Path,
    *,
    core: str = "gpu_core",
    target: str = DEFAULT_TARGET,
    stage: int | None = None,
    latency: tuple[int, int] = (1, 1),
    stall: float = 0.0,
    seed: int = 0,
    timeout: int = 10_000,
    launches: int = 1,
    reset_after: int = 0,
    parameters: Parameters = (),
    plusargs: tuple[str, ...] = (),
    times: bool = False,
) -> Outcome:
    """Run one launch on the RTL and the simulator, and raise the first difference.

    `program` is .hex text and `memory` has the buffers, which stay as they are. `folder` gets the
    log and `rtl.jsonl`, the trace of the RTL. `latency`, `stall` and `seed` are those of the memory
    model. `timeout` is how many cycles may pass without a commit. The kernel runs `launches` times,
    each on the memory that the one before left. With `reset_after`, a launch before these is ended
    by a reset after that many cycles. The trace and the counters are those of the last launch. With
    `times`, the trace also says when each instruction passed the pipeline.
    """
    binary, folder = build(core, target, parameters), folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    outcome_file, log = folder / "outcome.pickle", folder / "bench.log"
    outcome_file.unlink(missing_ok=True)
    times_file = folder / "times.txt"
    if times:
        plusargs = (*plusargs, f"+times={times_file}")
    (folder / "program.hex").write_text(program, encoding="utf-8", newline="\n")
    timing = (latency, stall, seed, timeout, launches, reset_after)
    job = Job(kernel, memory, load_target(target), stage, *timing)
    (folder / "job.pickle").write_bytes(pickle.dumps(job))
    with suppress(SystemExit, RuntimeError):  # what counts is the outcome that the bench writes
        get_runner("verilator").test(
            test_module="tb.bench",
            hdl_toplevel="tb_top",
            hdl_toplevel_lang="verilog",
            build_dir=binary,
            test_dir=folder,
            plusargs=list(plusargs),
            extra_env={"COSIM_FOLDER": str(folder)},
            log_file=log,
        )
    if not outcome_file.exists():
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else "(no log)"
        raise RuntimeError(f"the test bench stopped without a result:\n{text[-4000:]}")
    outcome: Outcome = pickle.loads(outcome_file.read_bytes())
    if outcome.error:
        raise outcome.error
    if times:
        add_times(folder / "rtl.jsonl", times_file)
        times_file.unlink()
    return outcome
