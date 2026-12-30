"""Counts the apps currently reading the OBS virtual camera.

Each reader holds a handle to the shared memory the pictures travel through,
so the system-wide handle count minus our own two is the number of readers.
"""
import ctypes as C
from ctypes import wintypes as W

_OWN_HANDLES = 2  # the sender's and the one opened here
_FILE_MAP_READ = 4


class _BasicInfo(C.Structure):
    _fields_ = [("attributes", W.ULONG), ("access", W.ULONG), ("handles", W.ULONG),
                ("pointers", W.ULONG), ("reserved", W.ULONG * 10)]


class Viewers:
    """Create only after the virtual camera has been opened."""

    def __init__(self):
        self._kernel = C.WinDLL("kernel32", use_last_error=True)
        self._kernel.OpenFileMappingW.restype = W.HANDLE
        self._kernel.OpenFileMappingW.argtypes = [W.DWORD, W.BOOL, W.LPCWSTR]
        self._kernel.CloseHandle.argtypes = [W.HANDLE]
        self._query = C.WinDLL("ntdll").NtQueryObject
        self._query.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.ULONG, C.c_void_p]
        self._handle = self._kernel.OpenFileMappingW(
            _FILE_MAP_READ, False, "OBSVirtualCamVideo")
        if not self._handle:
            raise RuntimeError("Virtual camera memory not found")

    def count(self):
        info = _BasicInfo()
        if self._query(self._handle, 0, C.byref(info), C.sizeof(info), None):
            raise RuntimeError("Could not check who is using the virtual camera")
        return max(0, info.handles - _OWN_HANDLES)

    def close(self):
        if self._handle:
            self._kernel.CloseHandle(self._handle)
            self._handle = None
