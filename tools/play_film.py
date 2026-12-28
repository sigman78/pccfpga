"""Play a film of tiles in a window on the PC, unpacked as the board would do it.

python -m tools.play_film build/films/film.tiles
python -m tools.play_film build/films/film.tiles --sound film.mp4    with the sound of the video
python -m tools.play_film build/films/film.tiles --sheet sheet.png   16 images in one file

Space stops and goes on, left and right go 5 s, Up and Down go one image, and Escape or q ends it.
c shows how the image is made: green tiles are flat, blue ones smooth, red ones have blocks, yellow
ones are from the dictionary, violet ones too but with other shades, and the others are the same as
before.
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np

from host.png import write_png
from programs.motion import tiles

WIDTH, HEIGHT = 320, 240


class Tiles:
    GREEN, BLUE, RED = (0, 90, 0), (0, 40, 150), (150, 20, 0)
    YELLOW, VIOLET = (130, 100, 0), (110, 0, 130)
    COLORS = np.array([(0, 0, 0), GREEN, GREEN, GREEN, BLUE, RED, YELLOW, VIOLET])

    def __init__(self, path: Path):
        self.film = tiles.Film.load(path)
        self.rate, self.count = self.film.rate, len(self.film.images)
        self.last, self.image = -1, None

    def unpacked(self, number: int) -> np.ndarray:
        """Goes on from the last image, or from the last key image before this one."""
        if number == self.last and self.image is not None:
            return self.image
        for each in self.film.steps(self.last, number):
            self.image = tiles.decode(self.film.images[each], self.image, self.film.book)
        self.last = number
        assert self.image is not None
        return self.image

    def picture(self, number: int, scale: int, marks: bool) -> np.ndarray:
        image = np.repeat(self.unpacked(number)[..., None], 3, 2)
        if marks:
            kinds = tiles.Parts.of(self.film.images[number]).kinds
            colors = np.repeat(self.COLORS[kinds][:, None], 64, 1)
            for part in range(3):
                color = tiles.image_of(colors[..., part])
                image[..., part] = image[..., part] * 0.4 + color
        return image.repeat(scale, 0).repeat(scale, 1)

    def about(self, number: int) -> str:
        words = self.film.images[number]
        kinds = np.bincount(tiles.Parts.of(words).kinds, minlength=8)
        return f"{tiles.TILES - kinds[tiles.SAME]:4} new tiles, {4 * len(words):5} bytes"


def sheet(film: Tiles, path: Path, marks: bool, count: int = 16) -> None:
    chosen = np.linspace(0, film.count - 1, count + 2)[1:-1].astype(int)
    images = [film.picture(n, 1, marks) for n in chosen]
    rows = [np.concatenate(images[n : n + 4], 1) for n in range(0, count, 4)]
    whole = np.concatenate(rows).astype(int)
    pixels = whole[..., 0] | whole[..., 1] << 8 | whole[..., 2] << 16 | 255 << 24
    write_png(path, whole.shape[1], whole.shape[0], pixels.ravel().tolist())
    print(f"saved {path}")


class Player:
    def __init__(self, film: Tiles, scale: int, sound: Path | None):
        import tkinter

        self.film, self.scale, self.sound = film, scale, sound
        self.marks, self.going, self.at, self.shown = False, True, 0.0, -1
        self.drawn, self.since, self.noise = 0, time.monotonic(), None
        self.window = tkinter.Tk()
        self.window.title("film")
        self.image = tkinter.PhotoImage(width=WIDTH * scale, height=HEIGHT * scale)
        tkinter.Label(self.window, image=self.image, borderwidth=0).pack()
        self.text = tkinter.Label(self.window, anchor="w", font="monospace")
        self.text.pack(fill="x")
        rate = film.rate
        for key, action in {
            "<space>": self.stop,
            "<Left>": lambda: self.go(self.at - 5),
            "<Right>": lambda: self.go(self.at + 5),
            "<Up>": lambda: self.go(self.at + 1 / rate),
            "<Down>": lambda: self.go(self.at - 1 / rate),
            "c": self.mark,
            "q": self.window.destroy,
            "<Escape>": self.window.destroy,
        }.items():
            self.window.bind(key, lambda event, action=action: action())

    def mark(self) -> None:
        self.marks, self.shown = not self.marks, -1

    def quiet(self) -> None:
        if self.noise:
            self.noise.terminate()
            self.noise.wait()
        self.noise = None

    def go(self, to: float) -> None:
        length = self.film.count / self.film.rate
        self.at, self.shown = min(max(to, 0.0), length - 0.001), -1
        self.start = time.monotonic() - self.at
        if self.sound:  # It can only start at the beginning.
            self.quiet()
            self.sound = None

    def stop(self) -> None:
        self.going = not self.going
        self.start = time.monotonic() - self.at
        self.quiet()

    def step(self) -> None:
        now = time.monotonic()
        if self.going:
            self.at = now - self.start
        number = int(self.at * self.film.rate + 1e-6)
        if number >= self.film.count:
            self.go(0)
            number = 0
        if number != self.shown:
            image = self.film.picture(number, self.scale, self.marks)
            head = f"P6 {image.shape[1]} {image.shape[0]} 255 ".encode()
            self.image.configure(data=head + image.tobytes(), format="PPM")
            self.shown, self.drawn = number, self.drawn + 1
            about = self.film.about(number)
            self.text.configure(text=f"{self.at:6.1f} s, image {number:5}, {about}")
        self.window.after(2, self.step)

    def play(self) -> None:
        if self.sound:
            command = ["gst-launch-1.0", "-q", "filesrc", f"location={self.sound}", "!"]
            command += ["decodebin", "!", "audioconvert", "!", "audioresample", "!"]
            self.noise = subprocess.Popen([*command, "autoaudiosink"])
        self.start = time.monotonic()
        self.step()
        try:
            self.window.mainloop()
        finally:
            self.quiet()
        print(f"{self.drawn / (time.monotonic() - self.since):.1f} images/s drawn")


def main() -> None:
    about, _, usage = __doc__.partition("\n\n")
    parser = argparse.ArgumentParser(
        description=about, epilog=usage, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("film", type=Path)
    parser.add_argument("--scale", type=int, default=3, help="how much larger than 320 x 240")
    parser.add_argument("--sound", type=Path, help="a video or a piece of music, from its start")
    parser.add_argument("--sheet", type=Path, help="save 16 images in place of a window")
    parser.add_argument(
        "--marks", action="store_true", help="show how the images are made, as c does"
    )
    parser.add_argument("--seconds", type=float, help="end by itself")
    args = parser.parse_args()
    film = Tiles(args.film)
    if args.sheet:
        return sheet(film, args.sheet, args.marks)
    player = Player(film, args.scale, args.sound)
    player.marks = args.marks
    if args.seconds:
        player.window.after(round(args.seconds * 1000), player.window.destroy)
    player.play()


if __name__ == "__main__":
    main()
