"""Runs in the tray and uses the camera only while an app is watching."""
import argparse
import ctypes
import logging
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

import comtypes
import cv2
import numpy as np

from . import startup
from .app import FPS, HEIGHT, WIDTH, WINDOW, Camera, Follower, draw, handle_key
from .detector import PersonDetector, check_model
from .motors import Motors, find_camera_index
from .viewers import Viewers

LOG_FILE = Path(__file__).resolve().parents[2] / "logs" / "tracker.log"
log = logging.getLogger("bcc950")


class VirtualCameraUnavailable(Exception):
    pass


class Session:
    """The real camera, its motors and the tracker, while in use."""

    def __init__(self, detector, paused):
        self.camera = self.motors = self.follower = None
        self._sent = None
        try:
            self.camera = Camera(find_camera_index())
            self.motors = Motors()
            self.follower = Follower(self.camera, self.motors, detector, paused=paused)
        except Exception:
            self.close()
            raise

    def new_frame(self):
        frame, taken = self.camera.latest
        if frame is None or taken == self._sent:
            return None
        self._sent = taken
        return frame

    def problem(self):
        if time.monotonic() - self.camera.latest[1] > 5:
            return "No picture from the camera. Another app may be using it."
        error = self.follower.error or self.motors.error
        return f"Tracking failed: {error}" if error else None

    @property
    def cause(self):
        return self.follower.error or self.motors.error

    def close(self):
        for part in (self.follower, self.motors, self.camera):
            if part:
                part.close()


class Engine:
    """Turns the camera on when wanted and off when not. Call tick() repeatedly."""

    OFF_AFTER = 3.0    # keep the camera on through brief app reconnects
    RETRY_AFTER = 5.0

    def __init__(self, send, count_viewers, open_session, paused=False):
        self._send, self._count, self._open = send, count_viewers, open_session
        self.session = None
        self._live = False  # has this session delivered a picture yet?
        self.paused = paused
        self.preview = False
        self.problem = None
        self._wanted_at = self._retry_at = self._standby_at = float("-inf")
        self._blank = np.full((HEIGHT, WIDTH, 3), 24, np.uint8)

    @property
    def state(self):
        if self.problem:
            return "problem"
        if not self.session:
            return "idle"
        if not self._live:
            return "starting"
        return "paused" if self.paused else "tracking"

    def set_paused(self, paused):
        self.paused = paused
        if self.session:
            self.session.follower.set_paused(paused)

    def tick(self, now):
        """Returns a new camera picture, if there is one."""
        wanted = self.preview or self._count() > 0
        if wanted:
            self._wanted_at = now
        if self.session is None:
            if wanted and now >= self._retry_at:
                self._start(now)
            elif not wanted:
                self.problem = None
        elif now - self._wanted_at >= self.OFF_AFTER:
            log.info("camera off")
            self.stop()
        if self.session:
            problem = self.session.problem()
            if problem:
                self._fail(problem, now, self.session.cause)
            else:
                frame = self.session.new_frame()
                if frame is not None:
                    self.problem, self._live = None, True
                    self.paused = self.session.follower.paused
                    if frame.shape[:2] != (HEIGHT, WIDTH):
                        frame = cv2.resize(frame, (WIDTH, HEIGHT))
                    self._send(frame)
                return frame
        if self.session is None and now - self._standby_at >= 0.2:
            self._standby_at = now
            self._send(self._standby())
        return None

    def _start(self, now):
        try:
            self._live = False
            self.session = self._open(self.paused)
            log.info("camera on")
        except Exception as exc:
            # A RuntimeError is one of our own clear messages; others need detail.
            self._fail(str(exc), now, None if isinstance(exc, RuntimeError) else exc)

    def _fail(self, problem, now, cause=None):
        if problem != self.problem:
            log.warning(problem, exc_info=cause)
        self.problem = problem
        self._retry_at = now + self.RETRY_AFTER
        self.stop()

    def _standby(self):
        if not self.problem:
            return self._blank
        card = self._blank.copy()
        cv2.putText(card, "BCC950 camera unavailable, retrying...", (300, HEIGHT // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (220, 220, 220), 2, cv2.LINE_AA)
        return card

    def stop(self):
        session, self.session = self.session, None
        if session:
            session.close()


class Worker:
    """Owns the engine, virtual camera and preview window on one thread."""

    def __init__(self, on_state):
        self._on_state = on_state
        self._quit = threading.Event()
        self._commands = []
        self.engine = None
        self._paused = False
        self._reported = None
        self._detector = None
        self._window = False
        self._thread = threading.Thread(target=self._run)
        self._thread.start()

    def do(self, command):
        """Run command(engine) on the worker thread; ignored while unavailable."""
        if self.engine:
            self._commands.append(command)

    def close(self):
        self._quit.set()
        self._thread.join(15)

    def _open_session(self, paused):
        if self._detector is None:
            self._detector = PersonDetector()
        return Session(self._detector, paused)

    def _run(self):
        comtypes.CoInitialize()
        while not self._quit.is_set():
            try:
                self._serve()
            except VirtualCameraUnavailable as exc:
                self._report(f"Virtual camera unavailable (is OBS using it?): {exc}")
            except Exception as exc:
                self._report(f"Unexpected error, details in the log: {exc}", exc)
            self._quit.wait(10)

    def _report(self, problem, cause=None):
        if problem != self._reported:
            log.warning(problem, exc_info=cause)
        self._reported = problem
        try:
            self._on_state("problem", problem)
        except Exception:
            log.exception("could not update the tray icon")

    def _open_output(self):
        import pyvirtualcam
        try:
            return pyvirtualcam.Camera(WIDTH, HEIGHT, FPS, backend="obs",
                                       fmt=pyvirtualcam.PixelFormat.BGR)
        except RuntimeError as exc:
            raise VirtualCameraUnavailable(exc) from exc

    def _serve(self):
        output = viewers = engine = None
        shown = None
        try:
            output = self._open_output()
            viewers = Viewers()
            self._commands.clear()
            engine = self.engine = Engine(
                output.send, viewers.count, self._open_session, self._paused)
            self._reported = None
            log.info("ready")
            while not self._quit.is_set():
                while self._commands:
                    self._commands.pop(0)(engine)
                frame = engine.tick(time.monotonic())
                self._preview(engine, frame)
                status = (engine.state, engine.problem)
                if status != shown:
                    shown = status
                    self._on_state(*status)
                if not self._window:
                    time.sleep(0.005 if engine.session else 0.1)
        finally:
            self.engine = None
            if engine:
                self._paused = engine.paused  # survives a restart of this loop
                engine.stop()
            if self._window:
                cv2.destroyAllWindows()
                self._window = False
            for part in (viewers, output):
                if part:
                    part.close()

    def _preview(self, engine, frame):
        if engine.preview and engine.session and frame is not None:
            if not self._window:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW, 960, 540)
                self._window = True
            cv2.imshow(WINDOW, draw(frame, engine.session.follower))
        if not self._window:
            return
        key = cv2.waitKeyEx(5)
        done = engine.session and handle_key(key, engine.session.follower)
        if done or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            engine.preview = False
        if not engine.preview:
            cv2.destroyAllWindows()
            self._window = False


COLOURS = {"idle": "#8a8f98", "starting": "#4a90d9",
           "tracking": "#2fb457", "paused": "#e0a020", "problem": "#d64545"}
LABELS = {"idle": "ready, camera off", "starting": "starting camera",
          "tracking": "tracking", "paused": "tracking paused"}


def make_icon(state):
    from PIL import Image, ImageDraw
    image = Image.new("RGBA", (64, 64))
    pen = ImageDraw.Draw(image)
    pen.ellipse((4, 4, 60, 60), fill=COLOURS[state])
    pen.ellipse((18, 18, 46, 46), fill="white")
    pen.ellipse((26, 26, 38, 38), fill=COLOURS[state])
    return image


def run_tray():
    import pystray
    worker = None

    def on_state(state, problem):
        icon.icon = make_icon(state)
        icon.title = f"BCC950: {problem or LABELS[state]}"[:127]
        icon.update_menu()

    def engine_is(name):
        return bool(worker and worker.engine and getattr(worker.engine, name))

    def toggle_tracking():
        worker.do(lambda e: e.set_paused(not e.paused))

    def toggle_preview():
        worker.do(lambda e: setattr(e, "preview", not e.preview))

    def toggle_startup():
        try:
            startup.disable() if startup.is_enabled() else startup.enable()
        except Exception as exc:
            log.warning("startup setting: %s", exc)
            icon.notify(str(exc), "BCC950 tracker")

    def available(_):
        return bool(worker and worker.engine)

    item = pystray.MenuItem
    icon = pystray.Icon("bcc950", make_icon("idle"), "BCC950: starting", pystray.Menu(
        item("Track me", toggle_tracking, enabled=available,
             checked=lambda _: not engine_is("paused")),
        item("Show preview", toggle_preview, enabled=available,
             checked=lambda _: engine_is("preview"), default=True),
        item("Start with Windows", toggle_startup, checked=lambda _: startup.is_enabled()),
        pystray.Menu.SEPARATOR,
        item("Quit", lambda: icon.stop())))

    def ready(_):
        nonlocal worker
        icon.visible = True
        worker = Worker(on_state)

    try:
        icon.run(setup=ready)
    finally:
        if worker:
            worker.close()
        log.info("stopped")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--enable-startup", action="store_true")
    group.add_argument("--disable-startup", action="store_true")
    args = parser.parse_args()
    if args.enable_startup:
        return startup.enable()
    if args.disable_startup:
        return startup.disable()
    LOG_FILE.parent.mkdir(exist_ok=True)
    handler = RotatingFileHandler(LOG_FILE, maxBytes=200_000, backupCount=1, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    mutex = kernel.CreateMutexW(None, False, "Local\\bcc950-tracker")
    if not mutex or ctypes.get_last_error() == 183:  # already running
        log.info("already running, second copy closed")
        return
    try:
        check_model()
        run_tray()
    except Exception:
        log.exception("could not run")
        raise  # launch.pyw shows it on screen
