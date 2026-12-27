"""The cocotb test that runs inside the HDL simulator. tb/cosim.py starts it.

The bench makes the clock itself: it sets the inputs while the clock is low, lets them settle, reads
the outputs, and then raises the clock. So what it reads is what the flip-flops see at the edge.
"""

import copy
import os
import pickle
from dataclasses import fields
from pathlib import Path

import cocotb
from cocotb.triggers import Timer

from sim.core import Core, LaunchEntry, read_hex, trace_header
from sim.memory import Memory
from sim.sanitizers import jsonl_sink, open_trace
from tb.cosim import Job, Outcome
from tb.dram_model import BusError, DramModel, Request
from tb.lockstep import Commit, Lockstep, Mismatch, launch_entry

SETTLE = 300  # cycles without a commit after which a fault counts as the end
COMMIT_FIELDS = [f.name for f in fields(Commit)]


class Bench:
    lockstep: Lockstep  # of the current launch
    dram: DramModel

    def __init__(self, dut, job: Job):
        self.dut, self.job = dut, job
        self.quiet = 0  # cycles since the last commit
        self.cycles = 0  # since the last launch
        self.launches: list[LaunchEntry] = []  # by the kernel, in the simulator
        self.commit_signals = {name: getattr(dut, f"commit_{name}") for name in COMMIT_FIELDS}

    def part(self, name: str, value: int, number: int) -> int:
        """The field of one of the two instructions that can commit in a cycle."""
        width = len(self.commit_signals[name]) // 2
        return value >> number * width & (1 << width) - 1

    async def cycle(self) -> bool:
        """Run one clock cycle. Returns whether `launch_ready` was high at its edge."""
        dut, dram = self.dut, self.dram
        response = dram.response
        dut.mem_req_ready.value = dram.ready
        dut.mem_resp_valid.value = response is not None
        dut.mem_resp_data.value = response or 0
        await Timer(1)

        request, taken = None, False
        if dram.ready and dut.mem_req_valid.value:
            request = Request(
                bool(dut.mem_req_write.value),
                int(dut.mem_req_addr.value),
                int(dut.mem_req_data.value),
                int(dut.mem_req_strobe.value),
                bool(dut.mem_req_launch.value),
            )
        if response is not None:
            taken = bool(dut.mem_resp_ready.value)
        self.quiet += 1
        self.cycles += 1
        if valid := int(dut.commit_valid.value):
            self.quiet = 0
            values = {name: int(signal.value) for name, signal in self.commit_signals.items()}
            for n in range(2):
                if valid >> n & 1:
                    self.lockstep.commit(
                        Commit(
                            **{name: self.part(name, value, n) for name, value in values.items()}
                        )
                    )
        ready = bool(dut.launch_ready.value)
        dram.clock(request, taken)

        dut.clk.value = 1
        await Timer(1)
        dut.clk.value = 0
        return ready

    async def reset(self) -> None:
        """Reset the core and the memory behind its bus (ARCH-051)."""
        job = self.job

        def memory() -> DramModel:
            return DramModel(job.memory, job.target, job.latency, job.stall, job.seed, job.depth)

        self.dram = memory()
        for name in ("clk", "imem_we", "launch_valid"):
            getattr(self.dut, name).value = 0
        self.dut.rst.value = 1
        for _ in range(2):
            await self.cycle()
        self.dut.rst.value = 0
        self.dram = memory()  # without the request that the core may have sent in the first cycle

    async def load_program(self, path: Path) -> None:
        """Copy a .hex file into the instruction memory through the host's port."""
        for address, word in enumerate(read_hex(path.read_text(encoding="utf-8"))):
            self.dut.imem_we.value = 1
            self.dut.imem_addr.value = address
            self.dut.imem_data.value = word
            await self.cycle()
        self.dut.imem_we.value = 0

    async def start(self) -> None:
        """Start the kernel."""
        dut, k = self.dut, self.job.kernel
        dut.entry_pc.value = k.entry_pc
        dut.grid_x.value, dut.grid_y.value = k.grid_dim
        dut.block_x.value, dut.block_y.value = k.block_dim
        dut.vgpr_count.value, dut.lds_bytes.value = k.vgpr_count, k.lds_bytes
        dut.const_base.value, dut.const_size.value = k.const_base, k.const_size
        dut.launch_valid.value = 1
        self.quiet = 0
        while not await self.cycle():
            self.check_alive()
        dut.launch_valid.value = 0
        self.cycles = 0

    async def finish(self) -> None:
        """Check the launch until the core is ready for another one."""
        while not await self.cycle():
            self.check_alive()
        self.lockstep.finish()
        self.check_memory()

    def check_alive(self) -> None:
        fault_valid = self.dut.fault_valid.value.is_resolvable and self.dut.fault_valid.value
        if fault_valid and self.quiet > SETTLE + 10 * self.job.latency[1]:
            names = ("cause", "bid_x", "bid_y", "warp_id", "pc")
            self.lockstep.fault(*(int(getattr(self.dut, f"fault_{name}").value) for name in names))
        if self.quiet > self.job.timeout:
            state = self.lockstep.progress()
            raise Mismatch(f"no commit for {self.job.timeout} cycles: {state}", ("timeout",))

    def check_memory(self) -> None:
        """A commit only says what the core meant to store. This is what reached the memory."""
        if not self.dram.idle:
            raise Mismatch("the launch ended before its last memory access", ("memory",))
        bits = (1 << 32) - 1  # a wide bus has the word several times
        found = [launch_entry(base, what & bits) for base, what in self.dram.launches]
        if found != self.launches:
            raise Mismatch(
                f"launches on the bus: {found}, in the simulator: {self.launches}", ("launch",)
            )
        if wrong := self.dram.memory.differences(self.lockstep.core.memory):
            rtl, sim = (m.peek(wrong[0], 1)[0] for m in (self.dram.memory, self.job.memory))
            raise Mismatch(
                f"{len(wrong)} bytes of global memory differ after the launch, first "
                f"{wrong[0]:#010x}: RTL {rtl:#04x}, simulator {sim:#04x}",
                ("memory",),
            )


@cocotb.test()
async def cosim(dut) -> None:
    folder = Path(os.environ["COSIM_FOLDER"])
    job: Job = pickle.loads((folder / "job.pickle").read_bytes())
    words = read_hex((folder / "program.hex").read_text(encoding="utf-8"))
    bench = Bench(dut, job)

    def simulator(memory: Memory) -> Core:
        bench.launches = []
        return Core(words, job.kernel, memory, target=job.target, launch=bench.launches.append)

    error = None
    core = simulator(copy.deepcopy(job.memory))
    bench.lockstep = Lockstep(core)
    try:
        await bench.reset()
        await bench.load_program(folder / "program.hex")
        if job.reset_after:
            await bench.start()
            for _ in range(job.reset_after):
                await bench.cycle()
            await bench.reset()
        for _ in range(job.launches):
            core = simulator(job.memory)
            with open_trace(folder / "rtl.jsonl", "w") as file:
                sink = jsonl_sink(file)
                sink(trace_header(core))
                bench.lockstep = Lockstep(core, sink)
                bench.dram.launches.clear()
                await bench.start()
                await bench.finish()
                sink({"end": "exit"})
    except BusError as e:
        error = BusError(f"{e}. In the simulator: {bench.lockstep.progress()}")
    except Exception as e:
        error = e
    outcome = Outcome(error, core.counters, bench.dram.memory, bench.cycles)
    (folder / "outcome.pickle").write_bytes(pickle.dumps(outcome))
    if error:
        raise error
