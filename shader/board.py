"""The host side of a real board: the commands of shader/unit.py over its serial port."""

import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Self

import serial

from shader import counters
from shader.scene import Scene
from shader.toy import FIXED, Shader
from shader.unit import (
    BAUD,
    Control,
    Layout,
    Register,
    Status,
    Words,
    load_kernel,
    load_shader,
    read_command,
    write_command,
)
from sim.core import KernelDescriptor

CHUNK = 4096  # words in one command


class BoardError(RuntimeError):
    """The board does not answer, or a shader has failed."""


@dataclass(frozen=True)
class Watched:
    images_per_second: float
    fewest_cycles: int  # of an image
    most_cycles: int
    late: bool  # the display did not get a line in time


class Board:
    def __init__(self, port: str, timeout: float = 2.0):
        self.port = serial.Serial(port, BAUD, timeout=timeout)
        self.port.reset_input_buffer()
        width_height = self.get(Register.SCREEN)
        self.width, self.height = width_height & 0xFFFF, width_height >> 16
        self.clock = self.get(Register.CLOCK_HZ)
        self.layout = Layout(self.width, self.height)
        if not self.get(Register.STATUS) & Status.READY:
            raise BoardError("the memory of the board has not started")

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        at: TracebackType | None,
    ) -> None:
        self.port.close()

    def write(self, address: int, words: Words) -> None:
        for start in range(0, len(words), CHUNK):
            self.port.write(write_command(address + 4 * start, words[start : start + CHUNK]))
            if self.port.read(1) != b"K":
                raise BoardError(f"the board does not confirm a write to {address:#x}")

    def read(self, address: int, count: int) -> Words:
        words: Words = []
        while len(words) < count:
            part = min(CHUNK, count - len(words))
            self.port.write(read_command(address + 4 * len(words), part))
            data = self.port.read(4 * part)
            if len(data) != 4 * part:
                raise BoardError(f"the board sends {len(data)} of {4 * part} bytes")
            words += struct.unpack(f"<{part}I", data)
        return words

    def get(self, register: Register) -> int:
        return self.read(register.address, 1)[0]

    def set(self, register: Register, value: int) -> None:
        self.write(register.address, [value])

    def check(self) -> None:
        """Raise an error if an instruction of the kernel was wrong (ISS-043)."""
        status = self.get(Register.STATUS)
        if status & Status.FAULT:
            pc, x, y = (
                self.get(r) for r in (Register.FAULT_PC, Register.FAULT_X, Register.FAULT_Y)
            )
            cause, warp = status >> 8 & 7, status >> 11 & 7
            raise BoardError(f"fault {cause} at pc {pc}, workgroup ({x}, {y}), warp {warp}")

    def load(self, shader: Shader | Scene, frame: int = 0, time_: int = 0) -> None:
        for address, words in load_shader(shader, self.layout, frame, time_):
            self.write(address, words)

    def compute(self, words: Sequence[int], kernel: KernelDescriptor, timeout: float = 30.0) -> int:
        """Run any kernel once. `write` and `read` are for its data. Returns the cycles it took."""
        for address, data in load_kernel(words, kernel):
            self.write(address, data)
        return self.launch(Control.LAUNCH, timeout)

    def launch(self, command: Control = Control.LAUNCH, timeout: float = 30.0) -> int:
        """Run the loaded kernel once, or draw one image. Returns the cycles that it took."""
        self.set(Register.CONTROL, command)
        end = time.monotonic() + timeout
        while self.get(Register.CONTROL) & command or self.get(Register.STATUS) & Status.BUSY:
            self.check()
            if time.monotonic() > end:
                raise BoardError(f"the kernel is not done after {timeout:g} s")
        self.check()
        return self.get(Register.CYCLES)

    def counts(self) -> counters.Counts:
        """What the last launch or image did. A shader that runs all the time disturbs this."""
        cycles, found = self.get(Register.CYCLES), []
        cores = self.get(Register.CORE)
        refetched = bool(cores & counters.REFETCHED)
        for core in range(max(1, cores % counters.REFETCHED)):
            self.write(Register.CORE.address, [core])
            words = self.read(counters.ADDRESS, counters.COUNT)
            found.append(counters.parse(words, cycles, refetched))
        return counters.merge(found)

    def image(self) -> list[int]:
        """The pixels of the last image."""
        address = self.layout.buffers[self.get(Register.FINISHED)]
        return self.read(address, self.width * self.height)

    def parameter(self, index: int, value: int) -> None:
        """Change a parameter of the shader, also while it runs. The next image has it."""
        self.write(self.layout.const + 4 * (FIXED + index), [value])

    def run(self) -> None:
        """Draw images until something else is written to CONTROL."""
        self.set(Register.CONTROL, Control.RUN)

    def watch(self, seconds: float = 2.0, timeout: float = 30.0) -> Watched:
        """Look at a running shader for a while, from the end of an image on.

        Until then, CYCLES may be that of the shader before: a reset of the core keeps it.
        """
        before, end = self.get(Register.FRAME), time.monotonic() + timeout
        while self.get(Register.FRAME) == before:
            self.check()
            if time.monotonic() > end:
                raise BoardError(f"no image is done after {timeout:g} s")
        self.set(Register.CONTROL, Control.RUN)  # forgets lines that were late before
        first, start = self.get(Register.FRAME), time.monotonic()
        cycles = [self.get(Register.CYCLES)]
        while (now := time.monotonic()) < start + seconds:
            time.sleep(0.01)
            cycles.append(self.get(Register.CYCLES))
        images = self.get(Register.FRAME) - first
        self.check()
        late = bool(self.get(Register.STATUS) & Status.LATE)
        return Watched(images / (now - start), min(cycles), max(cycles), late)
