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
    Writes,
    hand_over,
    load_kernel,
    load_kernels,
    load_shader,
    read_command,
    write_command,
)
from sim.command import ENTRIES, Entry, check_entry
from sim.core import KernelDescriptor

# Faults of the command processor. They have the number of a kernel and no pc (ARCH-055)
REFUSED = {
    5: "a kernel launches kernel {}, which is not in the table",
    6: f"no room for a launch of kernel {{}}: {ENTRIES} launches of kernels wait",
}
CHUNK = 4096  # words in one command, and in all that are sent together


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
        self.kernels = self.submitted = self.done = self.worked = 0  # since the last reset
        self.port = serial.Serial(port, BAUD, timeout=timeout)
        self.port.reset_input_buffer()
        width_height = self.get(Register.SCREEN)
        self.width, self.height = width_height & 0xFFFF, width_height >> 16
        self.clock = self.get(Register.CLOCK_HZ)
        self._worked = self.get(Register.WORKED)  # the count of the hardware, which a reset keeps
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
        self.send([(address, words)])

    def send(self, writes: Writes) -> None:
        """Several writes in as few round trips as possible. The board takes a command while it
        confirms the one before."""
        commands, size = [], 0
        for address, words in writes:
            for start in range(0, len(words), CHUNK):
                part = words[start : start + CHUNK]
                if size + len(part) > CHUNK:
                    self._send(commands)
                    commands, size = [], 0
                commands.append(write_command(address + 4 * start, part))
                size += len(part)
            self._note(address, words)
        self._send(commands)

    def _note(self, address: int, words: Words) -> None:
        """A reset forgets all entries. `kernels` is what the table has, whoever has written it."""
        if not words:
            return
        if address == Register.CONTROL.address and words[0] & Control.RESET:
            self.kernels = self.submitted = self.done = self.worked = 0
        elif address == Register.KERNELS.address:
            self.kernels = words[0]

    def _send(self, commands: list[bytes]) -> None:
        self.port.write(b"".join(commands))
        if self.port.read(len(commands)) != b"K" * len(commands):
            raise BoardError("the board does not confirm all that was written")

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

    def check(self, where: str = "") -> None:
        """Raise an error if an instruction of the kernel was wrong (ISS-043)."""
        status = self.get(Register.STATUS)
        if status & Status.FAULT:
            pc, x, y = (
                self.get(r) for r in (Register.FAULT_PC, Register.FAULT_X, Register.FAULT_Y)
            )
            cause, warp = status >> 8 & 7, status >> 11 & 7
            if cause in REFUSED:
                raise BoardError(f"{where}{REFUSED[cause].format(status >> 24)}")
            raise BoardError(f"{where}fault {cause} at pc {pc}, workgroup ({x}, {y}), warp {warp}")

    def load(self, shader: Shader | Scene, frame: int = 0, time_: int = 0) -> None:
        for address, words in load_shader(shader, self.layout, frame, time_):
            self.write(address, words)

    def compute(self, words: Sequence[int], kernel: KernelDescriptor, timeout: float = 30.0) -> int:
        """Run any kernel once. `write` and `read` are for its data. Returns the cycles it took."""
        for address, data in load_kernel(words, kernel):
            self.write(address, data)
        return self.launch(Control.LAUNCH, timeout)

    def load_kernels(self, words: Sequence[int], kernels: Sequence[KernelDescriptor]) -> None:
        """Kernels for `submit`, which names them by their place in `kernels`."""
        for address, data in load_kernels(words, kernels):
            self.write(address, data)
        self._worked = self.get(Register.WORKED)  # the count of the hardware

    def submit(self, *entries: Entry, data: Writes = ()) -> int:
        """Write `data`, and hand over entries that run in their order (ARCH-054). Does not wait,
        unless there is no room. What an entry reads must not change until it is done.

        Returns the number for `wait`. All goes in one round trip.
        """
        if len(entries) > ENTRIES:
            raise ValueError(f"the board has room for {ENTRIES} entries, not {len(entries)}")
        if not self.kernels:  # the counts of the hardware may be those of somebody else
            raise ValueError("nothing is loaded")
        for entry in entries:
            check_entry(entry, self.kernels)
        self.wait(self.submitted + len(entries) - ENTRIES)
        self.send([*data, *hand_over(entries, self.submitted)])
        self.submitted += len(entries)
        return self.submitted

    def wait(self, number: int, timeout: float = 30.0) -> None:
        """Until as many entries are done. For an image, it then waits for the display.

        `worked` has the cycles of all launches until now.
        """
        end = time.monotonic() + timeout
        while self.done < number:
            status, _, count, worked = self.read(Register.STATUS.address, 4)
            self.worked += (worked - self._worked) & 0xFFFFFFFF
            self._worked = worked
            done = (count - self.done) & 0xFFFF
            if done > self.submitted - self.done:
                raise BoardError(f"the board has done {count} entries that are not from here")
            self.done += done
            if status & Status.FAULT:
                self.check(f"entry {self.done + 1}: ")
            if self.done < number and time.monotonic() > end:
                raise BoardError(f"entry {self.done + 1} is not done after {timeout:g} s")

    def stop(self, timeout: float = 30.0) -> None:
        """Drop all that waits, also launches of kernels, and wait for the end of what runs. So this
        also ends kernels that launch each other for ever. All entries are done then."""
        self.set(Register.CONTROL, Control.STOP)
        end = time.monotonic() + timeout
        while self.get(Register.STATUS) & Status.BUSY:
            self.check()
            if time.monotonic() > end:
                raise BoardError(f"the kernel is not done after {timeout:g} s")
        self.wait(self.submitted)
        self.set(Register.CONTROL, 0)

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
