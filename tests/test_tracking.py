import numpy as np
import pytest

from bcc950_tracker.appearance import describe, similarity
from bcc950_tracker.tracking import Box, Move, Tracker, expected_shift


def person(cx, head=0.35, h=0.6, w=0.15):
    top = head - min(0.2 * h, 0.12)
    return Box(cx - w / 2, top, cx + w / 2, top + h)


def test_still_when_near_the_middle():
    assert Tracker().update([person(0.58, 0.42)], 0) == []


@pytest.mark.parametrize("cx,head,axis,direction", [
    (0.8, 0.35, "pan", 1), (0.2, 0.35, "pan", -1),
    (0.5, 0.1, "tilt", 1), (0.5, 0.7, "tilt", -1)])
def test_moves_towards_the_person(cx, head, axis, direction):
    (move,) = Tracker().update([person(cx, head)], 0)
    assert (move.axis, move.direction) == (axis, direction)


@pytest.mark.parametrize("cx", [0.05, 0.2, 0.37, 0.63, 0.7, 0.95])
def test_settles_without_hunting(cx):
    t, now = Tracker(), 0.0
    for _ in range(4):
        moves = t.update([person(cx)], now)
        if not moves:
            break
        cx += expected_shift(moves)[0]
        now += 0.6
    assert t.update([person(cx)], now) == []


def test_nobody_there():
    t = Tracker()
    assert t.update([], 0) == [] and t.state == "waiting"


def test_stays_with_the_same_person():
    t = Tracker()
    t.update([person(0.45)], 0)
    t.update([person(0.47), person(0.8, h=0.9, w=0.4)], 0.1)
    assert t.target.cx == pytest.approx(0.47)


def test_someone_else_is_ignored_until_the_person_is_forgotten():
    t = Tracker()
    t.update([person(0.45)], 0)
    t.update([person(0.95)], 0.5)
    assert not t.visible
    t.update([person(0.95)], 3.1)
    assert t.visible


def test_end_stop_blocks_and_does_not_switch_person():
    t, now = Tracker(), 0.0
    me = person(0.85)
    other = person(0.5)
    assert t.update([me], now)
    for _ in range(2):
        now += 0.6
        moves = t.update([me, other], now, shift=(0.0, 0.0))
        assert t.target.cx == pytest.approx(0.85)
    assert moves == []
    assert t.update([person(0.15)], now + 4) != []  # other way still allowed


def test_tries_the_end_stop_again_later():
    t = Tracker()
    for now in (0, 0.6, 1.2):
        moves = t.update([person(0.85)], now, shift=(0.0, 0.0))
    assert moves == []
    assert t.update([person(0.85)], 7) != []


def test_searches_where_they_left_then_waits():
    t = Tracker()
    t.update([person(0.58)], 0)
    assert t.update([person(0.8)], 0.1) != []
    assert t.update([], 0.3, shift=(-0.1, 0.0)) == []  # now expected at 0.7
    a = t.update([], 0.9)
    b = t.update([], 1.5)
    assert a == b == [Move("pan", 1, 0.2)]
    assert t.update([], 2.1) == []
    assert t.update([], 4) == [] and t.state == "waiting"


def test_lost_near_the_middle_does_not_move():
    t = Tracker()
    t.update([person(0.5)], 0)
    assert t.update([], 1) == []


def wearing(colour, cx, **kw):
    frame = np.full((360, 640, 3), 128, np.uint8)
    noise = np.random.default_rng(int(cx * 100)).integers(-6, 7, frame.shape)
    frame[:] = np.clip(np.array(colour) + noise, 0, 255)
    box = person(cx, **kw)
    return Box(box.x1, box.y1, box.x2, box.y2, look=describe(frame, box))


RED, BLUE, GREY = (40, 40, 190), (190, 60, 40), (120, 120, 120)


def test_clothes_comparison():
    red = wearing(RED, 0.5).look
    assert similarity(red, wearing(RED, 0.4).look) > Tracker.ALIKE
    assert similarity(red, wearing((52, 52, 205), 0.4).look) > Tracker.DIFFERENT  # brighter light
    assert similarity(red, wearing(BLUE, 0.5).look) < Tracker.DIFFERENT
    assert similarity(red, wearing(GREY, 0.5).look) < Tracker.DIFFERENT
    assert similarity(red, None) is None


def test_does_not_switch_to_someone_nearby_dressed_differently():
    t = Tracker()
    t.update([wearing(RED, 0.5)], 0)
    assert t.update([wearing(BLUE, 0.6)], 0.1) == [] and not t.visible
    t.update([wearing(BLUE, 0.6), wearing(RED, 0.45)], 0.5)
    assert t.visible and t.target.cx == pytest.approx(0.45)


def test_fast_move_across_the_picture_is_picked_up_quickly():
    t = Tracker()
    t.update([wearing(RED, 0.55)], 0)
    moves = t.update([wearing(RED, 0.1)], 0.4)
    assert t.visible and moves[0].direction == -1


@pytest.mark.parametrize("colour,early,late", [(None, 0.9, 1.0), (BLUE, 1.9, 2.0)])
def test_only_person_in_view_is_picked_up_before_the_full_wait(colour, early, late):
    t = Tracker()
    t.update([wearing(RED, 0.8, h=0.6)], 0, None)
    newcomer = person(0.1) if colour is None else wearing(colour, 0.1)
    assert t.update([newcomer], early, shift=(0, 0)) == []  # and does not turn away
    assert not t.visible
    t.update([newcomer], late)
    assert t.visible
