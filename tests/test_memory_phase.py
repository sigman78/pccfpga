"""The scan of the SDRAM's clock phase, without a board."""

import pytest

from shader.board import BoardError
from tests.test_check_sfu import SimulatedBoard
from tools import memory_phase

CONFIG = """.tile_group PLL
word: CLKOS2_CPHASE 0000010
word: CLKOS3_DIV 0000100
word: CLKOS3_CPHASE 0000101
word: CLKOS3_FPHASE 010
enum: CLKOS3_ENABLE ENABLED

.tile_group PLL_OF_THE_CORE
word: CLKOS3_DIV 0000111
word: CLKOS3_CPHASE 0000000
word: CLKOS3_FPHASE 000
enum: CLKOS3_ENABLE DISABLED

"""


def test_the_phase_of_the_build_is_that_of_the_rtl():
    """synth/pll_sys.sv makes these settings from 234 degrees at 100 MHz: 6.5 ns, or 26 steps."""
    assert memory_phase.steps_of(CONFIG) == 40
    assert memory_phase.with_phase(CONFIG, 26) == CONFIG


def test_another_phase_changes_only_this_clock():
    changed = memory_phase.with_phase(CONFIG, 7)
    assert "CLKOS3_CPHASE 0000010\n" in changed and "CLKOS3_FPHASE 111\n" in changed
    assert "CLKOS2_CPHASE 0000010\n" in changed
    assert changed.partition("\n\n")[2] == CONFIG.partition("\n\n")[2]  # the PLL of the core
    with pytest.raises(ValueError, match="2 PLLs"):
        memory_phase.with_phase(CONFIG + CONFIG, 7)


@pytest.mark.parametrize(
    ("good", "found"),
    [("0110", [(1, 2)]), ("1001", [(3, 4)]), ("1111", [(0, 3)]), ("0000", []), ("101", [(2, 3)])],
)
def test_windows_go_around(good, found):
    assert memory_phase.windows([letter == "1" for letter in good]) == found


class SmallBoard(SimulatedBoard):
    """Damages a word between `fill` and `check`, or does not run at all."""

    def __init__(self, damage: bool, dead: bool = False):
        super().__init__()
        self.bad, self.dead, self.launches = damage, dead, 0

    def compute(self, words, kernel, timeout=30.0) -> int:
        self.launches += 1
        if self.dead:
            return 0
        if self.bad and self.launches % 2 == 0:
            self.write(memory_phase.MEMORY + 400, [1])
        return super().compute(words, kernel, timeout)


def test_wrong_words_are_counted(monkeypatch):
    """The kernels see every word, and a launch that does nothing is no success."""
    monkeypatch.setattr(memory_phase, "WORDS", 2048)
    for name, address in (("CONST", 0x2000), ("FOUND", 0x2100), ("MEMORY", 0x3000)):
        monkeypatch.setattr(memory_phase, name, address)
    assert memory_phase.wrong_words(SmallBoard(damage=False), 2) == 0
    assert memory_phase.wrong_words(SmallBoard(damage=True), 2) == 2
    with pytest.raises(BoardError, match="0 wrong and 0 right"):
        memory_phase.wrong_words(SmallBoard(damage=False, dead=True), 1)
