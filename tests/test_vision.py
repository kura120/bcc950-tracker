import numpy as np
import pytest
import cv2

from bcc950_tracker.detector import SIZE, decode, prepare
from bcc950_tracker.motion import measure_shift, small_gray


def scene():
    rng = np.random.default_rng(1)
    img = np.full((360, 1000, 3), 90, np.uint8)
    for _ in range(250):
        x, y = int(rng.integers(1000)), int(rng.integers(360))
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(8, 50)), y + int(rng.integers(8, 50))), c, -1)
    return img


def test_measures_a_known_shift():
    s = scene()
    dx, dy = measure_shift(small_gray(s[:, 100:740]), small_gray(s[:, 228:868]))
    assert dx == pytest.approx(-0.2, abs=0.01) and dy == pytest.approx(0, abs=0.01)


def test_blank_picture_is_unclear():
    blank = np.zeros((360, 640), np.uint8)
    assert measure_shift(blank, blank) is None


def test_decode_maps_back_to_the_picture():
    raw = np.zeros((3549, 85), np.float32)
    i = 10 * 52 + 20                       # stride 8, cell x=20 y=10
    raw[i, :6] = [0.5, 0.5, np.log(10), np.log(15), 0.9, 0.9]
    raw[i + 1, :6] = [-0.5, 0.5, np.log(10), np.log(15), 0.8, 0.9]  # duplicate
    raw[2000, 4], raw[2000, 7] = 1, 1      # not a person
    _, scale = prepare(np.zeros((720, 1280, 3), np.uint8))
    (box,) = decode(raw, scale, 1280, 720)
    assert box.cx == pytest.approx(164 / SIZE, abs=1e-3)
    assert (box.y1 + box.y2) / 2 == pytest.approx(84 / 234, abs=1e-3)


def test_decode_nobody():
    assert decode(np.zeros((3549, 85), np.float32), 1, 416, 416) == []
