"""Pan/tilt motors: DirectShow access and timed pulses that always stop."""
import ctypes as C
import queue
import threading
import time
from ctypes import wintypes as W

import comtypes
import comtypes.client
from comtypes import COMMETHOD, GUID, COMError, HRESULT, POINTER, IUnknown
from comtypes.automation import VARIANT

CAMERA_NAME = "BCC950"
AXES = {"pan": 10, "tilt": 11}  # relative controls: +1/-1 start, 0 stops
MAX_PULSE = 0.4
_MANUAL = 2
_P, _L = C.c_void_p, C.c_long


class _IPropertyBag(IUnknown):
    _iid_ = GUID("{55272A00-42CB-11CE-8135-00AA004BB851}")
    _methods_ = [COMMETHOD([], HRESULT, "Read", (["in"], C.c_wchar_p, "n"),
                           (["in"], POINTER(VARIANT), "v"), (["in"], _P, "l"))]


class _IMoniker(IUnknown):
    _iid_ = GUID("{0000000F-0000-0000-C000-000000000046}")
    # The first five are placeholders that keep the vtable order; never called.
    _methods_ = [COMMETHOD([], HRESULT, n) for n in
                 ("GetClassID", "IsDirty", "Load", "Save", "GetSizeMax")] + [
        COMMETHOD([], HRESULT, n, (["in"], _P, "b"), (["in"], _P, "l"),
                  (["in"], POINTER(GUID), "r"), (["in"], POINTER(_P), "o"))
        for n in ("BindToObject", "BindToStorage")]


class _IEnumMoniker(IUnknown):
    _iid_ = GUID("{00000102-0000-0000-C000-000000000046}")
    _methods_ = [COMMETHOD([], HRESULT, "Next", (["in"], W.ULONG, "c"),
                           (["in"], POINTER(POINTER(_IMoniker)), "m"),
                           (["in"], POINTER(W.ULONG), "f"))]


class _ICreateDevEnum(IUnknown):
    _iid_ = GUID("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
    _methods_ = [COMMETHOD([], HRESULT, "CreateClassEnumerator",
                           (["in"], POINTER(GUID), "t"),
                           (["in"], POINTER(POINTER(_IEnumMoniker)), "e"),
                           (["in"], W.DWORD, "f"))]


class _IAMCameraControl(IUnknown):
    _iid_ = GUID("{C6E13370-30AC-11D0-A18C-00A0C9118956}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetRange", (["in"], _L, "p"),
                  *[(["in"], POINTER(_L), x) for x in "abcde"]),
        COMMETHOD([], HRESULT, "Set", (["in"], _L, "p"), (["in"], _L, "v"),
                  (["in"], _L, "f"))]


def _name(moniker):
    raw, name = _P(), VARIANT()
    try:
        moniker.BindToStorage(None, None, _IPropertyBag._iid_, C.byref(raw))
        C.cast(raw, POINTER(_IPropertyBag)).Read("FriendlyName", C.byref(name), None)
    except COMError:
        return ""  # some other camera without a name
    return str(name.value)


def _find(bind):
    """Return (DirectShow index, control or None) for the BCC950."""
    enum = comtypes.client.CreateObject(
        GUID("{62BE5D10-60EB-11D0-BD3B-00A0C911CE86}"), interface=_ICreateDevEnum)
    monikers = POINTER(_IEnumMoniker)()
    enum.CreateClassEnumerator(
        GUID("{860BB310-5D01-11D0-BD3B-00A0C911CE86}"), C.byref(monikers), 0)
    index = 0
    while monikers:
        moniker, count = POINTER(_IMoniker)(), W.ULONG()
        monikers.Next(1, C.byref(moniker), C.byref(count))
        if not count.value:
            break
        if CAMERA_NAME in _name(moniker):
            if not bind:
                return index, None
            obj = _P()
            moniker.BindToObject(
                None, None, GUID("{56A86895-0AD4-11CE-B03A-0020AF0BA770}"), C.byref(obj))
            return index, C.cast(obj, POINTER(IUnknown)).QueryInterface(_IAMCameraControl)
        index += 1
    raise RuntimeError("Logitech BCC950 not found. Is it plugged in?")


def find_camera_index():
    return _find(bind=False)[0]


class DirectShowBackend:
    """Must be created and used on one thread."""

    def __init__(self):
        comtypes.CoInitialize()
        self._control = _find(bind=True)[1]

    def set(self, axis, value):
        self._control.Set(AXES[axis], value, _MANUAL)


class Motors:
    """Runs pulses on its own thread, so a stalled app cannot delay a stop."""

    def __init__(self, backend_factory=DirectShowBackend):
        self._factory = backend_factory
        self._queue = queue.Queue()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._jobs = []  # one cancel event per unfinished pulse
        self._stopped_at = 0.0
        self.error = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._ready.wait(10)
        if self.error:
            raise self.error

    @property
    def busy(self):
        with self._lock:
            return bool(self._jobs)

    @property
    def stopped_at(self):
        """time.monotonic() when the motors last came to rest."""
        with self._lock:
            return self._stopped_at

    def pulse(self, moves):
        """Queue [(axis, direction, seconds)], run one after another."""
        if self.error:
            raise RuntimeError(f"Motor control failed: {self.error}")
        cancel = threading.Event()
        with self._lock:
            self._jobs.append(cancel)
        self._queue.put((list(moves), cancel))

    def stop(self):
        """Cancel every pulse asked for so far; later ones are unaffected."""
        with self._lock:
            for cancel in self._jobs:
                cancel.set()

    def close(self):
        self.stop()
        self._queue.put(None)
        self._thread.join(3)

    def _halt(self, backend):
        for axis in AXES:
            for attempt in range(5):
                try:
                    backend.set(axis, 0)
                    break
                except Exception as exc:
                    if attempt == 4:
                        self.error = exc
                    time.sleep(0.02)

    def _run(self):
        try:
            backend = self._factory()
            self._halt(backend)  # in case an earlier run was killed mid-pulse
        except Exception as exc:
            self.error = exc
            return
        finally:
            self._ready.set()
        while (job := self._queue.get()) is not None:
            moves, cancel = job
            try:
                for axis, direction, seconds in moves:
                    if cancel.is_set():
                        break
                    try:
                        backend.set(axis, direction)
                        cancel.wait(min(seconds, MAX_PULSE))
                    finally:
                        self._halt(backend)
            except Exception as exc:
                self.error = exc
            with self._lock:
                self._jobs.remove(cancel)
                self._stopped_at = time.monotonic()
        self._halt(backend)
