"""Compares people by the colours they are wearing."""
import cv2
import numpy as np


def describe(frame, box):
    """Summarise the colours in the middle of a person's box, or None if too small."""
    h, w = frame.shape[:2]
    bw, bh = box.x2 - box.x1, box.y2 - box.y1
    x1, x2 = int((box.x1 + 0.25 * bw) * w), int((box.x2 - 0.25 * bw) * w)
    y1, y2 = int((box.y1 + 0.25 * bh) * h), int((box.y1 + 0.75 * bh) * h)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    patch = cv2.resize(frame[y1:y2, x1:x2], (48, 48), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    # Blurring stops small lighting changes from looking like new colours.
    colour = cv2.GaussianBlur(
        cv2.calcHist([lab], [1, 2], None, [32, 32], [0, 256, 0, 256]), (5, 5), 0)
    light = cv2.GaussianBlur(cv2.calcHist([lab], [0], None, [16], [0, 256]), (1, 5), 0)
    return colour / colour.sum(), light / light.sum()


def similarity(a, b):
    """0 (nothing alike) to 1 (identical), or None if either is unknown."""
    if a is None or b is None:
        return None
    colour = float(np.minimum(a[0], b[0]).sum())
    light = float(np.minimum(a[1], b[1]).sum())
    return 0.6 * colour + 0.4 * light


def blend(old, new, amount=0.1):
    """Drift slowly towards the newest look, to follow lighting changes."""
    if old is None or new is None:
        return new if old is None else old
    return tuple((1 - amount) * o + amount * n for o, n in zip(old, new))
