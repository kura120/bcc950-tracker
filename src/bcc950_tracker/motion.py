"""Measures how far the view really moved, by matching details in two pictures."""
import cv2
import numpy as np

_orb = cv2.ORB_create(1500)


def small_gray(frame):
    return cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2GRAY)


def measure_shift(before, after):
    """Return content travel (dx, dy) as picture fractions, or None if unclear."""
    ka, da = _orb.detectAndCompute(before, None)
    kb, db = _orb.detectAndCompute(after, None)
    if da is None or db is None:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(pairs) < 20:
        return None
    a = np.float32([ka[p.queryIdx].pt for p in pairs])
    b = np.float32([kb[p.trainIdx].pt for p in pairs])
    m, inliers = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=4)
    if m is None or inliers.sum() < 20:
        return None
    h, w = before.shape
    centre = m @ np.array([w / 2, h / 2, 1.0])
    return float(centre[0] / w - 0.5), float(centre[1] / h - 0.5)
