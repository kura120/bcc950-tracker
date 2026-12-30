import time

import numpy as np
import pytest

from bcc950_tracker.app import Follower
from bcc950_tracker.motors import Motors
from bcc950_tracker.tracking import Box
from test_motors import Fake


class LiveCamera:
    @property
    def latest(self):
        return np.zeros((72, 128, 3), np.uint8), time.monotonic()


class Detector:
    def __init__(self, cx):
        self.cx, self.error = cx, None

    def find(self, frame):
        if self.error:
            raise self.error
        return [Box(self.cx - 0.1, 0.23, self.cx + 0.1, 0.9)]


class Rig:
    def __init__(self, cx, **kw):
        self.backend, self.detector = Fake(), Detector(cx)
        self.motors = Motors(lambda: self.backend)
        self.follower = Follower(LiveCamera(), self.motors, self.detector, **kw)

    def started(self):
        return [c[:2] for c in self.backend.calls if c[1]]

    def until(self, check):
        end = time.monotonic() + 3
        while not check() and time.monotonic() < end:
            time.sleep(0.002)
        assert check()


@pytest.fixture
def rig():
    made = []

    def make(*args, **kw):
        made.append(Rig(*args, **kw))
        return made[-1]
    yield make
    for r in made:
        r.follower.close()
        r.motors.close()
        assert not r.backend.moving


def test_turns_towards_someone_off_centre(rig):
    r = rig(0.9)
    r.until(r.started)
    assert r.started()[0] == ("pan", 1)


@pytest.mark.parametrize("cx,paused", [(0.5, False), (0.9, True)])
def test_stays_still_when_centred_or_paused(rig, cx, paused):
    r = rig(cx, paused=paused)
    r.until(lambda: r.follower.looks >= 3)
    assert r.started() == []


def test_arrow_key_takes_over_mid_movement(rig):
    r = rig(0.95)
    r.until(lambda: r.backend.moving)
    r.follower.steer("pan", -1)
    r.until(lambda: ("pan", -1) in r.started())
    assert r.follower.paused
    r.until(lambda: not r.motors.busy)


def test_detector_failure_is_reported_and_stops_the_motors(rig):
    r = rig(0.5)
    r.detector.error = ValueError("bad")
    r.until(lambda: r.follower.error)
    assert not r.backend.moving
