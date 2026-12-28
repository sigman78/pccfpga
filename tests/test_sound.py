"""Sound that starts at an exact place, and with the clock of a film"""

import shutil
import time
import wave

import numpy as np
import pytest

from host.sound import FRAME, RATE, Sound
from programs import display
from programs.motion import film
from shader.unit import Layout

needs_gstreamer = pytest.mark.skipif(not shutil.which("gst-launch-1.0"), reason="no GStreamer")


@needs_gstreamer
@pytest.mark.parametrize(
    "at, delay, silent, first",
    [(0, 0, 0, 0), (0.5, 0, 0, 0.5), (0, 0.25, 0.25, 0), (0, -0.1, 0, 0.1)],
)
def test_sound_starts_at_an_exact_place(tmp_path, at, delay, silent, first):
    ramp = np.arange(1, RATE + 1, dtype="<i4") % 30000 + 1
    with wave.open(str(tmp_path / "ramp.wav"), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(np.repeat(ramp, 2).astype("<i2").tobytes())
    heard = tmp_path / "heard"
    sound = Sound(tmp_path / "ramp.wav", delay, ["dd", f"of={heard}", "bs=64k", "status=none"])
    for _ in range(2):  # It can start again.
        sound.start(at)
        assert sound.playing.wait(10) == 0
        found = np.frombuffer(heard.read_bytes(), "<i2").reshape(-1, FRAME // 2)
        quiet = round(silent * RATE)
        assert not found[:quiet].any()
        assert (found[quiet:, 0] == ramp[round(first * RATE) :]).all()
    sound.stop()


def test_what_cannot_be_played(tmp_path):
    with pytest.raises(ValueError, match="there is no"):
        Sound(tmp_path / "nothing.mp4")
    with pytest.raises(ValueError, match="at most"):
        Sound(tmp_path / "nothing.mp4", 3)


class Late(display.OnBoard):
    """The board, whose place the simulator takes. It is slow to load."""

    def __init__(self):
        self.playing, self.start, self.sound = True, 0.0, self
        self.simulated, self.events = display.Simulated(), []
        self.load, self.wait = self.simulated.load, self.simulated.wait

    def submit(self, *entries, data=()):
        words = sum(len(words) for _, words in data)
        if words >= film.BOOK:
            time.sleep(0.3)
            self.events.append("dictionary")
        elif entries:
            self.events.append("image")
        return self.simulated.submit(*entries, data=data)


def test_the_film_and_its_sound_start_when_the_dictionary_is_there():
    machine = Late()
    machine.sound = type("Heard", (), {"start": lambda self: machine.events.append("sound")})()
    drawing = display.draw_film(machine, Layout(320, 240).buffers)
    next(drawing)
    assert machine.events == ["dictionary", "sound", "image"]
    assert np.array(machine.simulated.image(Layout(320, 240).buffers[0])).any()
    assert machine.start > 0
