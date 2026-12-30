import time

import pytest

from bcc950_tracker import motors
from bcc950_tracker.motors import MAX_PULSE, Motors


class Fake:
    def __init__(self, fail=0):
        self.calls, self.fail, self.on = [], fail, {}

    def set(self, axis, value):
        if value == 0 and self.on.get(axis) and self.fail:
            self.fail -= 1
            raise OSError("busy")
        self.on[axis] = value
        self.calls.append((axis, value, time.monotonic()))

    @property
    def moving(self):
        return any(self.on.values())


def wait(m):
    end = time.monotonic() + 3
    while m.busy and time.monotonic() < end:
        time.sleep(0.002)
    assert not m.busy


def test_pulse_stops_by_itself():
    f = Fake(); m = Motors(lambda: f)
    m.pulse([("pan", 1, 0.05)]); wait(m)
    start = next(t for a, v, t in f.calls if v == 1)
    stop = next(t for a, v, t in f.calls if a == "pan" and v == 0 and t > start)
    assert 0.04 < stop - start < 0.12 and not f.moving
    m.close()


def test_pulse_length_is_capped():
    f = Fake(); m = Motors(lambda: f)
    t = time.monotonic(); m.pulse([("pan", 1, 60)]); wait(m)
    assert time.monotonic() - t < MAX_PULSE + 0.3 and not f.moving
    m.close()


@pytest.mark.parametrize("end", ["stop", "close"])
def test_interrupting_stops_quickly(end):
    f = Fake(); m = Motors(lambda: f)
    m.pulse([("pan", 1, 0.4), ("tilt", 1, 0.4)]); time.sleep(0.05)
    t = time.monotonic(); getattr(m, end)(); wait(m)
    assert time.monotonic() - t < 0.2 and not f.moving
    assert ("tilt", 1) not in [c[:2] for c in f.calls]
    m.close()


def test_failed_stop_is_retried():
    f = Fake(fail=3); m = Motors(lambda: f)
    m.pulse([("pan", 1, 0.02)]); wait(m)
    assert not f.moving and m.error is None
    m.close()


def test_missing_camera_is_reported():
    def missing():
        raise RuntimeError("not found")
    with pytest.raises(RuntimeError, match="not found"):
        Motors(missing)


def test_cancelled_moves_stay_cancelled_when_a_new_one_follows():
    f = Fake(); m = Motors(lambda: f)
    m.pulse([("pan", 1, 0.4), ("tilt", 1, 0.05)]); time.sleep(0.03)
    m.stop(); m.pulse([("pan", -1, 0.02)]); wait(m)
    calls = [c[:2] for c in f.calls]
    assert ("tilt", 1) not in calls and ("pan", -1) in calls and not f.moving
    m.close()


def test_a_camera_without_a_name_is_skipped():
    class Nameless:
        def BindToStorage(self, *_):
            raise motors.COMError(-1, "no name", None)
    assert motors._name(Nameless()) == ""
