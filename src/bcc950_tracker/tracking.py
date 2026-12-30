"""Decides who to follow and when to move. No hardware, no clocks.

Positions are fractions of the picture: (0, 0) top left, (1, 1) bottom right.
"""
from dataclasses import dataclass, field, replace
from math import hypot

from .appearance import blend, similarity


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0
    look: tuple | None = field(default=None, compare=False, repr=False)

    @property
    def cx(self):
        return (self.x1 + self.x2) / 2

    @property
    def height(self):
        return self.y2 - self.y1

    @property
    def area(self):
        return (self.x2 - self.x1) * self.height

    @property
    def head_y(self):
        return self.y1 + min(0.2 * self.height, 0.12)

    def moved(self, dx, dy):
        return replace(self, x1=self.x1 + dx, x2=self.x2 + dx,
                       y1=self.y1 + dy, y2=self.y2 + dy)


@dataclass(frozen=True)
class Move:
    axis: str        # "pan" or "tilt"
    direction: int   # pan: +1 right, tilt: +1 up
    seconds: float


# Measured on the real camera: view shift = base + rate * seconds.
_SHIFT = {"pan": (0.07, 1.55), "tilt": (0.09, 1.9)}
MIN_PULSE, MAX_PULSE = 0.02, 0.3


def pulse_for(axis, error):
    base, rate = _SHIFT[axis]
    return min(MAX_PULSE, max(MIN_PULSE, (abs(error) - base) / rate))


def expected_shift(moves):
    """How far the picture content should travel, as (dx, dy)."""
    dx = dy = 0.0
    for m in moves:
        base, rate = _SHIFT[m.axis]
        size = base + rate * m.seconds
        if m.axis == "pan":
            dx -= m.direction * size
        else:
            dy += m.direction * size
    return dx, dy


class Tracker:
    CENTRE_X, CENTRE_Y = 0.5, 0.35
    DEAD_X, DEAD_Y = 0.12, 0.15
    LOST_AFTER = 0.7       # seconds unseen before searching
    FORGET_AFTER = 3.0     # seconds unseen before following anyone else
    # Below FORGET_AFTER, how long to wait before accepting the only person visible:
    ALONE_ALIKE = 0.3      # dressed like the person being followed
    ALONE_UNKNOWN = 1.0    # clothes could not be compared
    ALONE_DIFFERENT = 2.0  # dressed differently
    # Clothing similarity, 0 to 1. Measured live, the same person scores 0.77-0.98;
    # DIFFERENT is well below that so a sudden change of lighting is tolerated.
    ALIKE, DIFFERENT = 0.75, 0.55
    SEARCH_PULSES = 2
    BLOCKED_FOR = 5.0      # seconds to leave an end stop alone

    def __init__(self):
        self.reset()

    def reset(self):
        self.target = None
        self.visible = False
        self._look = None
        self._seen_at = 0.0
        self._pending = []
        self._searches = 0
        self._stuck = {}
        self._blocked = {}

    @property
    def state(self):
        if self.visible:
            return "following"
        return "searching" if self.target else "waiting"

    def update(self, people, now, shift=None):
        """Take the people seen in a settled picture; return the next moves.

        shift is the measured (dx, dy) content travel since the last moves,
        or None when it could not be measured.
        """
        self._account_for_moves(shift, now)
        match = self._match(people)
        if match is None:
            match = self._pick_up(people, now)
        if match is not None:
            self.target, self.visible = match, True
            self._look = blend(self._look, match.look)
            self._seen_at, self._searches = now, 0
            moves = self._centre(match)
        else:
            self.visible = False
            # Someone alone in view may well be them, so do not turn away yet.
            moves = [] if len(people) == 1 else self._search(now)
        self._pending = [m for m in moves
                         if self._blocked.get((m.axis, m.direction), 0) <= now]
        return list(self._pending)

    def _account_for_moves(self, shift, now):
        if not self._pending:
            return
        expected = expected_shift(self._pending)
        if shift is not None:
            for m in self._pending:
                i = 0 if m.axis == "pan" else 1
                key = (m.axis, m.direction)
                if shift[i] / expected[i] < 0.25:
                    self._stuck[key] = self._stuck.get(key, 0) + 1
                    if self._stuck[key] >= 2:
                        self._blocked[key] = now + self.BLOCKED_FOR
                        self._stuck[key] = 0
                else:
                    self._stuck[key] = 0
        if self.target:
            self.target = self.target.moved(*(shift or expected))
        self._pending = []

    def _match(self, people):
        if self.target is None:
            return None

        def distance(b):
            return hypot(b.cx - self.target.cx, b.head_y - self.target.head_y)

        def alike(b):
            known = similarity(self._look, b.look)
            return self.ALIKE if known is None else known
        near = [b for b in people if distance(b) < 0.3 and alike(b) >= self.DIFFERENT
                and 0.4 < b.height / max(self.target.height, 0.01) < 2.5]
        return min(near, key=lambda b: distance(b) + 0.4 * (1 - alike(b)), default=None)

    def _pick_up(self, people, now):
        """Choose someone who is not an obvious continuation of the target."""
        if not people:
            return None
        unseen = now - self._seen_at
        if self.target is None or unseen >= self.FORGET_AFTER:
            self._look = None
            return max(people, key=lambda b: b.area)
        if len(people) > 1:
            return None
        known = similarity(self._look, people[0].look)
        if known is None:
            wait = self.ALONE_UNKNOWN
        else:
            wait = self.ALONE_ALIKE if known >= self.ALIKE else self.ALONE_DIFFERENT
        if unseen < wait:
            return None
        if known is not None and known < self.ALIKE:
            self._look = None
        return people[0]

    def _centre(self, box):
        moves = []
        ex, ey = box.cx - self.CENTRE_X, box.head_y - self.CENTRE_Y
        if abs(ex) > self.DEAD_X:
            moves.append(Move("pan", 1 if ex > 0 else -1, pulse_for("pan", ex)))
        if abs(ey) > self.DEAD_Y:
            moves.append(Move("tilt", -1 if ey > 0 else 1, pulse_for("tilt", ey)))
        return moves

    def _search(self, now):
        if self.target is None:
            return []
        unseen = now - self._seen_at
        if unseen >= self.FORGET_AFTER:
            self.target = None
            return []
        if unseen < self.LOST_AFTER or self._searches >= self.SEARCH_PULSES:
            return []
        if self._searches == 0:
            offset = self.target.cx - 0.5
            self._search_dir = 0 if abs(offset) < 0.15 else (1 if offset > 0 else -1)
        if not self._search_dir:
            return []
        self._searches += 1
        return [Move("pan", self._search_dir, 0.2)]
