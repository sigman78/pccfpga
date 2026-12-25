"""The check of the SFU tables on the board, with the simulator in place of the board (ISS-055)."""

import struct

import pytest

from shader.board import Board
from sim import f16
from sim.core import Core
from sim.memory import Memory
from tools import check_sfu


class SimulatedBoard(Board):
    """Runs a launch in the simulator, with other results of the SFU if `damage` is given."""

    def __init__(self, damage: dict | None = None):
        self.memory, self.damage = Memory(size=1 << 20), damage or {}
        self.memory.alloc(4)
        self.memory.alloc((1 << 20) - 0x2000)

    def __exit__(self, *_) -> None:
        pass

    def write(self, address, words) -> None:
        self.memory.write(address, struct.pack(f"<{len(words)}I", *words))

    def read(self, address, count) -> list[int]:
        return list(struct.unpack(f"<{count}I", self.memory.read(address, 4 * count)))

    def compute(self, words, kernel, timeout=30.0) -> int:
        with pytest.MonkeyPatch.context() as patch:
            for name, function in self.damage.items():
                patch.setitem(f16.SFU, name, function)
            Core(list(words), kernel, self.memory).run()
        return 0


def test_right_tables(monkeypatch, capsys):
    monkeypatch.setattr(check_sfu, "Board", lambda port: SimulatedBoard())
    assert check_sfu.main(["PORT", "--rounds", "1"]) == 0
    assert "right" in capsys.readouterr().out


def test_a_damaged_word_is_named(monkeypatch, capsys):
    """The word of the bad load that was seen: 0x3C62 in place of 0x3B62, at address 3838."""
    right = f16.SFU["sin"]
    damage = {"sin": lambda a: 0x3C62 if right(a) == 0x3B62 else right(a)}
    monkeypatch.setattr(check_sfu, "Board", lambda port: SimulatedBoard(damage))
    assert check_sfu.main(["PORT", "--rounds", "1"]) == 1
    printed = capsys.readouterr().out
    assert "address 3838: 0x3c62 and not 0x3b62" in printed


def test_every_word_is_read():
    """All of them come out of the kernel, in every lane of every workgroup."""
    damage = {name: lambda a: 0x1234 for name in ("rcp", "rsq", "sin")}
    found = check_sfu.read_tables(SimulatedBoard(damage))
    assert (found == 0x1234).all()
    assert len(check_sfu.check(SimulatedBoard(damage), 1)) == 4 * check_sfu.WORDS
