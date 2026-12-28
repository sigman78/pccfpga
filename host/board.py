"""The host of kernels that launch each other, with the command processor of the board (ISS-073)."""

import struct
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from host.launch import Host
from host.table import TableKernel, build
from sim.command import Entry

if TYPE_CHECKING:
    from shader.board import Board  # needs pyserial


class BoardHost(Host):
    """Its memory is that of the simulator, and goes to the board and back for the work."""

    def __init__(self, board: "Board"):
        super().__init__()
        self.board, self.cycles = board, 0  # of all launches

    def work(self, table: Sequence[TableKernel], entries: Sequence[Entry]) -> None:
        """Like that of `Host`, but nobody sees the launches of the kernels."""
        words, kernels = build(table)
        image = self.memory.image()
        self.board.load_kernels(words, kernels)
        self.board.write(self.memory.base, struct.unpack(f"<{len(image) // 4}I", image))
        self.board.wait(self.board.submit(*entries))
        found = self.board.read(self.memory.base, len(image) // 4)
        self.memory.replace(struct.pack(f"<{len(found)}I", *found))
        self.cycles += self.board.worked

    def download(self, address: int, count: int, dtype: type = np.uint32) -> np.ndarray:
        """Without a check, because nobody knows which bytes the kernels have written."""
        return np.frombuffer(self.memory.peek(address, count * np.dtype(dtype).itemsize), dtype)
