"""Preview window, keyboard control and virtual camera."""
import argparse
import sys
import threading
import time

import cv2

from .detector import PersonDetector
from .motion import measure_shift, small_gray
from .motors import Motors, find_camera_index
from .tracking import Tracker

WINDOW = "BCC950 tracker"
WIDTH, HEIGHT, FPS = 1280, 720, 30
SETTLE = 0.35  # seconds after a stop before pictures are trusted (video delay)
LOOK_EVERY = 0.095  # seconds between looks for people, to save CPU
ARROWS = {2424832: ("pan", -1), 2555904: ("pan", 1),
          2490368: ("tilt", 1), 2621440: ("tilt", -1)}


class Camera:
    """Keeps only the newest picture, so the tracker never works on old ones."""

    def __init__(self, index):
        self._cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            raise RuntimeError("Could not open the camera. Another app may be using it.")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        self._cap.set(cv2.CAP_PROP_FPS, FPS)
        # Must come last: changing the size resets the format to a slow one.
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.latest = (None, time.monotonic())
        self.count = 0
        self._running = True
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        while self._running:
            ok, frame = self._cap.read()
            if ok:
                self.latest = (frame, time.monotonic())
                self.count += 1
            else:
                time.sleep(0.05)

    def close(self):
        self._running = False
        self._thread.join(3)
        self._cap.release()


class Follower:
    """Background loop: look, decide, move, wait for the view to settle."""

    def __init__(self, camera, motors, detector, verbose=False, paused=False):
        self.camera, self.motors, self.detector = camera, motors, detector
        self.tracker = Tracker()
        self.verbose = verbose
        self.people, self.error, self.looks = [], None, 0
        self.paused = paused
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_paused(self, paused):
        with self._lock:
            if paused != self.paused:
                self.paused = paused
                self.motors.stop()
                self.tracker.reset()

    def steer(self, axis, direction):
        """Move by hand. Takes over from tracking at once, even mid-movement."""
        taking_over = not self.paused
        self.set_paused(True)
        if taking_over or not self.motors.busy:
            self.motors.pulse([(axis, direction, 0.06)])

    def _run(self):
        last, before = 0.0, None
        try:
            while self._running:
                frame, taken = self.camera.latest
                if (frame is None or taken < last + LOOK_EVERY or self.motors.busy
                        or taken < self.motors.stopped_at + SETTLE):
                    time.sleep(0.005)
                    continue
                last = taken
                people = self.detector.find(frame)
                gray = small_gray(frame)
                with self._lock:
                    self.people = people
                    self.looks += 1
                    if self.paused or not self._running:
                        before = None
                        continue
                    shift = measure_shift(before, gray) if before is not None else None
                    moves = self.tracker.update(people, taken, shift)
                    before = gray if moves else None
                    if moves:
                        self.motors.pulse([(m.axis, m.direction, m.seconds) for m in moves])
                if self.verbose and (moves or shift):
                    print(f"{self.tracker.state}: shift={shift} moves={moves}", flush=True)
        except Exception as exc:
            self.error = exc
            self.motors.stop()

    def close(self):
        self._running = False
        self.motors.stop()
        self._thread.join(3)


def open_virtual_camera(width, height):
    try:
        import pyvirtualcam
        cam = pyvirtualcam.Camera(width, height, FPS, backend="obs",
                                  fmt=pyvirtualcam.PixelFormat.BGR)
        print(f"Virtual camera ready: choose '{cam.device}' in Zoom, Teams or similar.")
        return cam
    except Exception as exc:
        print(f"Virtual camera unavailable, continuing without it: {exc}")
        return None


def draw(frame, follower):
    view = frame.copy()
    h, w = view.shape[:2]
    target = None if follower.paused else follower.tracker.target
    for box in follower.people:
        mine = box is target
        cv2.rectangle(view, (int(box.x1 * w), int(box.y1 * h)),
                      (int(box.x2 * w), int(box.y2 * h)),
                      (80, 220, 80) if mine else (170, 170, 170), 3 if mine else 1)
    state = "paused" if follower.paused else follower.tracker.state
    text = f"{state}   |   space: pause/resume   arrows: steer   Q: close"
    cv2.rectangle(view, (0, h - 44), (w, h), (0, 0, 0), -1)
    cv2.putText(view, text, (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 1, cv2.LINE_AA)
    return view


def handle_key(key, follower):
    """Apply a key press. Returns True when the window should close."""
    if key in ARROWS:
        follower.steer(*ARROWS[key])
    elif key == ord(" "):
        follower.set_paused(not follower.paused)
    return key in (27, ord("q"), ord("Q"))


def run(args):
    detector = PersonDetector()
    camera = motors = follower = virtual = None
    try:
        camera = Camera(find_camera_index())
        motors = Motors()
        follower = Follower(camera, motors, detector, args.verbose)
        started, shown = time.monotonic(), 0.0
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 960, 540)
        while True:
            now = time.monotonic()
            frame, taken = camera.latest
            if now - taken > 5:
                raise RuntimeError("No picture from the camera. Close other apps "
                                   "using it, or check the cable.")
            if follower.error or motors.error:
                raise RuntimeError(f"Tracking stopped: {follower.error or motors.error}")
            if frame is not None and taken != shown:
                if shown == 0.0 and not args.no_virtual_camera:
                    virtual = open_virtual_camera(frame.shape[1], frame.shape[0])
                shown = taken
                if virtual:
                    virtual.send(frame)
                cv2.imshow(WINDOW, draw(frame, follower))
            key = cv2.waitKeyEx(5)
            if handle_key(key, follower):
                break
            if shown and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if args.duration and now - started > args.duration:
                break
        if args.verbose:
            elapsed = time.monotonic() - started
            print(f"video {camera.count / elapsed:.1f} fps, "
                  f"detection {follower.looks / elapsed:.1f} per second")
    finally:
        for part in (follower, motors, virtual, camera):
            if part:
                part.close()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Follow a person with the Logitech BCC950.")
    parser.add_argument("--no-virtual-camera", action="store_true")
    parser.add_argument("--duration", type=float, help="quit after this many seconds")
    parser.add_argument("--verbose", action="store_true", help="print every movement")
    try:
        run(parser.parse_args())
    except KeyboardInterrupt:
        pass
    except RuntimeError as exc:
        sys.exit(f"Error: {exc}")
