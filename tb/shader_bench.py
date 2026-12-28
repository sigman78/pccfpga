"""The cocotb test of the shader unit: the host at the serial port. tb/shader_sim.py starts it."""

import os
import pickle
import struct
import traceback
from pathlib import Path

import cocotb
from cocotb.triggers import FallingEdge, First, RisingEdge, Timer
from cocotb.utils import get_sim_time

from shader import counters
from shader.toy import Shader
from shader.unit import (
    BAUD,
    Control,
    Layout,
    Register,
    Status,
    Words,
    hand_over,
    load_kernels,
    load_shader,
    read_command,
    write_command,
)
from sim.command import Entry
from sim.core import KernelDescriptor
from tb.shader_sim import Result

BIT = round(1e12 / BAUD)  # ps
MICROSECOND = 1_000_000


class Host:
    def __init__(self, dut):
        self.dut = dut

    async def send(self, data: bytes) -> None:
        line = self.dut.rxd
        for byte in data:
            for bit in (0, *(byte >> n & 1 for n in range(8)), 1):
                line.value = bit
                await Timer(BIT, "ps")

    async def receive(self, count: int) -> bytes:
        line, data = self.dut.txd, bytearray()
        for _ in range(count):
            if line.value:
                late = Timer(200 * MICROSECOND, "ps")
                if await First(FallingEdge(line), late) is late:
                    raise TimeoutError(f"the unit sent {len(data)} of {count} bytes")
            await Timer(BIT + BIT // 2, "ps")
            byte = 0
            for n in range(8):
                byte |= int(line.value) << n
                await Timer(BIT, "ps")
            assert line.value, "a byte without its stop bit"
            data.append(byte)
        return bytes(data)

    async def write(self, address: int, words: Words) -> None:
        answer = cocotb.start_soon(self.receive_late(1))
        await self.send(write_command(address, words))
        assert await answer == b"K"

    async def receive_late(self, count: int) -> bytes:
        await FallingEdge(self.dut.txd)
        return await self.receive(count)

    async def read(self, address: int, count: int = 1) -> Words:
        answer = cocotb.start_soon(self.receive_late(4 * count))
        await self.send(read_command(address, count))
        return list(struct.unpack(f"<{count}I", await answer))


async def pulse(signal) -> None:
    await Timer(1, "ns")
    signal.value = 1
    await Timer(1, "ns")
    signal.value = 0
    await Timer(1, "ns")


async def save(dut, address: int, size: int) -> Words:
    """Read memory at once, and not over the serial port."""
    getattr(dut, "from").value = address // 2
    dut.count.value = size // 2
    await pulse(dut.save)
    text = Path("save.hex").read_text().split()
    halves = [int(half, 16) for half in text if half[0] not in "/@"]
    return [low | high << 16 for low, high in zip(halves[::2], halves[1::2], strict=True)]


class Session:
    def __init__(self, dut, scale: int, result: Result):
        self.dut, self.host, self.result = dut, Host(dut), result
        self.layout = Layout(640 // scale, 480 // scale)
        self.last_refresh = -1e9  # us
        self.submitted = 0
        cocotb.start_soon(self.watch())

    async def start(self, buttons: int) -> None:
        await Timer(300, "ns")
        self.dut.rst.value = 0
        self.last_refresh = get_sim_time("us") - 1200  # it starts with the first line
        self.dut.buttons.value = buttons
        while not await self.get(Register.STATUS) & Status.READY:
            pass

    async def get(self, register: Register) -> int:
        return (await self.host.read(register.address))[0]

    async def load(self, shader: Shader, frame: int = 0, time: int = 0) -> None:
        for address, words in load_shader(shader, self.layout, frame, time):
            await self.host.write(address, words)
        self.submitted = 0

    async def write(self, address: int, words: Words) -> None:
        await self.host.write(address, words)

    async def fill(self, address: int, data: bytes) -> None:
        halves = memoryview(data).cast("H")
        Path("fill.hex").write_text("\n".join(f"{half:04x}" for half in halves))
        getattr(self.dut, "from").value = address // 2
        self.dut.count.value = len(halves)
        await pulse(self.dut.fill)

    async def program(self, words: Words) -> None:
        Path("program.hex").write_text("\n".join(f"{word:016x}" for word in words))
        self.dut.count.value = len(words)
        await pulse(self.dut.fill_program)

    async def save(self, address: int, size: int) -> None:
        words = await save(self.dut, address, size)
        self.result.saved.append(struct.pack(f"<{len(words)}I", *words))

    async def read(self, address: int, count: int) -> None:
        self.result.answers.append(await self.host.read(address, count))

    async def launch(self, command: Control = Control.LAUNCH) -> bool:
        """Returns whether it went well."""
        await self.host.write(Register.CONTROL.address, [command])
        while True:
            status = await self.get(Register.STATUS)
            if status & Status.FAULT:
                self.result.faults.append(status)
                return False
            if not status & Status.BUSY and not await self.get(Register.CONTROL) & command:
                break
            await Timer(50, "us")
        self.result.cycles.append(await self.get(Register.CYCLES))
        return True

    async def kernels(self, words: Words, kernels: list[KernelDescriptor]) -> None:
        for address, data in load_kernels(words, kernels):
            await self.host.write(address, data)
        self.submitted = 0

    async def submit(self, *entries: Entry) -> None:
        """All commands follow each other without a gap, and the answers come in between."""
        writes = hand_over(entries, self.submitted)
        answer = cocotb.start_soon(self.host.receive_late(len(writes)))
        await self.host.send(b"".join(write_command(*write) for write in writes))
        assert await answer == b"K" * len(writes)
        self.submitted += len(entries)

    async def wait(self, number: int | None = None) -> None:
        """Until as many entries are done, or all of them."""
        number = self.submitted if number is None else number
        while True:
            status, _, done = await self.host.read(Register.STATUS.address, 3)
            if status & Status.FAULT:
                self.result.faults.append(status)
                return
            if (done - number) & 0xFFFF < 0x8000:
                return
            await Timer(50, "us")

    async def counts(self) -> None:
        found = []
        cores = await self.get(Register.CORE)
        assert cores & counters.REFETCHED
        for core in range(cores % counters.REFETCHED):
            await self.host.write(Register.CORE.address, [core])
            words = await self.host.read(counters.ADDRESS, counters.COUNT)
            found.append(counters.parse(words, self.result.cycles[-1]))
        self.result.cores.append(found)
        self.result.counts.append(counters.merge(found))

    async def image(self) -> None:
        if await self.launch(Control.IMAGE):
            address = self.layout.buffers[await self.get(Register.FINISHED)]
            size = 4 * self.layout.width * self.layout.height
            self.result.images.append(await save(self.dut, address, size))

    async def refreshes(self, count: int) -> None:
        for _ in range(count):
            await RisingEdge(self.dut.vsync)

    async def visible(self) -> None:
        """Lines are read from memory from 1.1 ms after `vsync` to 16.4 ms after it."""
        if not 1200 < get_sim_time("us") - self.last_refresh < 8000:
            await RisingEdge(self.dut.vsync)
            await Timer(1200, "us")

    async def watch(self) -> None:
        while True:
            await RisingEdge(self.dut.vsync)
            self.last_refresh = get_sim_time("us")

    async def display(self) -> None:
        await self.refreshes(4)
        await Timer(1, "us")
        text = Path("display.hex").read_text().split()
        self.result.display = [int(pixel, 16) for pixel in text if pixel[0] not in "/@"]


@cocotb.test()
async def bench(dut) -> None:
    folder = Path(os.environ["SHADER_FOLDER"])
    os.chdir(folder)
    steps, scale, buttons = pickle.loads((folder / "job.pickle").read_bytes())
    result = Result()
    try:
        session = Session(dut, scale, result)
        await session.start(buttons)
        for name, *arguments in steps:
            await getattr(session, name)(*arguments)
        result.late = int(dut.lates.value)
        assert not dut.model_errors.value, "the SDRAM reports errors, see the log"
    except Exception:
        result.error = traceback.format_exc()
    (folder / "result.pickle").write_bytes(pickle.dumps(result))
