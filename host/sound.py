"""Play the sound of a video or a piece of music on the PC, from an exact place on.

GStreamer decodes all of it at first (`gst-launch-1.0`), so it takes no time later. Then `pacat`
plays it, for PulseAudio or PipeWire. It is heard about 40 ms after `start`, and an image for the
display is seen about as late.
"""

import os
import subprocess
import tempfile
from pathlib import Path

RATE, FRAME = 48000, 4  # of 16 bits, left and right
BEFORE = 1.0  # seconds of silence before the sound, for one that has to come later
PLAYER = ["pacat", "--raw", "--format=s16le", f"--rate={RATE}", "--channels=2"]
PLAYER += ["--latency-msec=50"]


class Sound:
    def __init__(self, path: Path, delay: float = 0.0, player: list[str] = PLAYER):
        """`delay` is in seconds. With a negative one, the sound comes earlier."""
        if abs(delay) > BEFORE:
            raise ValueError(f"the sound can move by {BEFORE:g} s at most")
        if not path.is_file():
            raise ValueError(f"there is no {path}")
        self.delay, self.player = delay, player
        self.playing: subprocess.Popen | None = None
        command = ["gst-launch-1.0", "-q", "filesrc", f"location={path}", "!", "decodebin", "!"]
        command += ["audioconvert", "!", "audioresample", "!"]
        command += [f"audio/x-raw,format=S16LE,rate={RATE},channels=2", "!", "fdsink"]
        done = subprocess.run(command, capture_output=True)
        if done.returncode or not done.stdout:
            raise ValueError(f"no sound from {path}: {done.stderr.decode().strip()[-300:]}")
        self.file = tempfile.TemporaryFile()  # open as long as this object
        self.file.write(bytes(round(BEFORE * RATE) * FRAME) + done.stdout)
        self.file.flush()

    def start(self, at: float = 0.0) -> None:
        """Play from this second on, in place of what is played now."""
        self.stop()
        first = max(round((BEFORE + at - self.delay) * RATE), 0)
        os.lseek(self.file.fileno(), first * FRAME, os.SEEK_SET)
        self.playing = subprocess.Popen(self.player, stdin=self.file)

    def stop(self) -> None:
        if self.playing:
            self.playing.terminate()
            self.playing.wait()
        self.playing = None
