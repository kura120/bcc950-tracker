import time
from types import SimpleNamespace

import numpy as np
import pytest

from bcc950_tracker.app import HEIGHT, WIDTH
from bcc950_tracker import background
from bcc950_tracker.background import Engine, VirtualCameraUnavailable, Worker


class FakeSession:
    def __init__(self, paused):
        self.follower = SimpleNamespace(paused=paused)
        self.follower.set_paused = lambda p: setattr(self.follower, "paused", p)
        self.closed, self.bad, self.cause = False, None, None

    def new_frame(self):
        return np.full((480, 640, 3), 200, np.uint8)

    def problem(self):
        return self.bad

    def close(self):
        self.closed = True


class Rig:
    def __init__(self):
        self.viewers, self.sent, self.sessions, self.fail = 0, [], [], None
        self.engine = Engine(self.sent.append, lambda: self.viewers, self.open)

    def open(self, paused):
        if self.fail:
            raise RuntimeError(self.fail)
        self.sessions.append(FakeSession(paused))
        return self.sessions[-1]


def test_camera_stays_off_until_someone_watches():
    r = Rig()
    for t in range(5):
        r.engine.tick(t)
    assert r.sessions == [] and r.engine.state == "idle"
    assert len(r.sent) == 5 and r.sent[0].mean() < 50  # blank standby picture
    r.viewers = 1
    r.engine.tick(5)
    assert r.engine.state == "tracking"
    assert r.sent[-1].shape == (HEIGHT, WIDTH, 3) and r.sent[-1].mean() == 200


def test_camera_goes_off_after_the_last_viewer_leaves():
    r = Rig(); r.viewers = 1
    r.engine.tick(0); r.viewers = 0
    r.engine.tick(2)
    assert not r.sessions[0].closed
    r.engine.tick(3.1)
    assert r.sessions[0].closed and r.engine.state == "idle"


def test_brief_reconnect_keeps_the_camera_on():
    r = Rig(); r.viewers = 1
    r.engine.tick(0); r.viewers = 0
    r.engine.tick(2); r.viewers = 1
    r.engine.tick(2.5); r.viewers = 0
    r.engine.tick(5)
    assert len(r.sessions) == 1 and not r.sessions[0].closed


def test_unplugged_camera_is_retried_and_recovers():
    r = Rig(); r.viewers = 1; r.fail = "not found"
    r.engine.tick(0)
    assert r.engine.state == "problem"
    r.fail = None
    r.engine.tick(2)
    assert r.sessions == []
    r.engine.tick(5.1)
    assert r.engine.state == "tracking"


def test_failure_during_use_releases_the_camera():
    r = Rig(); r.viewers = 1
    r.engine.tick(0); r.sessions[0].bad = "No picture"
    r.engine.tick(1)
    assert r.sessions[0].closed and r.engine.problem == "No picture"
    r.engine.tick(6.1)
    assert len(r.sessions) == 2 and r.engine.state == "tracking"


def test_pause_is_remembered_between_uses():
    r = Rig(); r.engine.set_paused(True); r.viewers = 1
    r.engine.tick(0)
    assert r.sessions[0].follower.paused and r.engine.state == "paused"
    r.engine.set_paused(False); r.engine.tick(1)
    assert r.engine.state == "tracking"


def test_preview_alone_turns_the_camera_on():
    r = Rig(); r.engine.preview = True
    r.engine.tick(0)
    assert r.engine.state == "tracking"


def test_not_shown_as_tracking_before_the_first_picture():
    r = Rig(); r.viewers = 1
    real = FakeSession.new_frame
    r.engine._open = lambda p: SlowSession(p)
    r.engine.tick(0)
    assert r.engine.state == "starting"
    SlowSession.new_frame = real
    r.engine.tick(1)
    assert r.engine.state == "tracking"


class SlowSession(FakeSession):
    def new_frame(self):
        return None


def wait_for(check):
    end = time.monotonic() + 3
    while not check() and time.monotonic() < end:
        time.sleep(0.01)
    assert check()


@pytest.mark.parametrize("error,expected", [
    (VirtualCameraUnavailable("busy"), "Virtual camera unavailable"),
    (ValueError("boom"), "Unexpected error, details in the log: boom")])
def test_worker_names_the_real_problem(monkeypatch, error, expected):
    def fail(self):
        raise error
    monkeypatch.setattr(Worker, "_open_output", fail)
    states = []
    w = Worker(lambda *s: states.append(s))
    try:
        wait_for(lambda: states)
        assert states[0][0] == "problem" and states[0][1].startswith(expected)
        w.do(lambda e: None)
        assert w._commands == []  # clicks while unavailable are not saved up
    finally:
        w.close()
    assert not w._thread.is_alive()


def test_worker_runs_commands_and_closes(monkeypatch):
    sent, closed = [], []
    out = SimpleNamespace(send=sent.append, close=lambda: closed.append("out"))
    monkeypatch.setattr(Worker, "_open_output", lambda self: out)
    monkeypatch.setattr(background, "Viewers", lambda: SimpleNamespace(
        count=lambda: 0, close=lambda: closed.append("viewers")))
    states = []
    w = Worker(lambda *s: states.append(s))
    try:
        wait_for(lambda: w.engine and sent)
        assert states[0] == ("idle", None)
        w.do(lambda e: e.set_paused(True))
        wait_for(lambda: w.engine.paused)
    finally:
        w.close()
    assert closed == ["viewers", "out"] and w._paused
