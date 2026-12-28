"""What is done to a video before it is packed"""

import numpy as np
import pytest

from tools.pack_film import learned
from tools.video import HEIGHT, WIDTH, on_screen, prepared


def test_a_video_is_cut_and_made_as_large_as_the_screen():
    video = np.full((360, 640), 16, np.uint8)  # 4:3 between black stripes
    video[:, 80:560] = 235
    video[90:180, 80:320] = 16
    gray = prepared(video, 4 / 3)
    assert gray.shape == (360, 480)
    assert (gray.min(), gray.max()) == (0, 255)
    screen = on_screen(gray)
    assert screen.shape == (HEIGHT, WIDTH)
    assert (screen[61:119, 1:159] == 0).all()
    assert screen[130, 10] == pytest.approx(255)
    assert on_screen(np.full((90, 160), 255.0)).sum() == pytest.approx(255 * 320 * 180)


def test_the_dictionary_finds_what_there_is():
    """Tiles close to 20 others, and as many entries: each of them is found"""
    rng = np.random.default_rng(2)
    tiles = rng.integers(0, 16, (20, 64)) * 17
    many = (tiles[rng.integers(0, 20, 3000)] + rng.integers(-3, 4, (3000, 64))).clip(0, 255)
    found = learned(many.astype(np.uint8), 40, rounds=12).entries.astype(int)
    away = abs(found[:, None] - tiles // 17).max(2).min(0)
    assert (away == 0).mean() >= 0.9
    assert len(learned(np.zeros((0, 64), np.uint8), 40).entries) == 1
