import ctypes
import runpy
import shutil
import struct

import pytest

from bcc950_tracker import startup
from bcc950_tracker.detector import check_model


def test_startup_program_never_opens_a_terminal():
    head = startup.PYTHON.read_bytes()[:4096]
    pe = struct.unpack_from("<I", head, 60)[0]
    assert struct.unpack_from("<H", head, pe + 92)[0] == 2  # 2 = windowed, 3 = console
    assert startup.LAUNCHER.is_file()


def test_broken_install_is_shown_on_screen(tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(ctypes.windll.user32, "MessageBoxW", lambda *a: shown.append(a[1]))
    copy = shutil.copy(startup.LAUNCHER, tmp_path)
    with pytest.raises(SystemExit):
        runpy.run_path(copy)
    assert "could not start" in shown[0] and "uv sync" in shown[0]


def test_missing_or_damaged_model_is_explained(tmp_path):
    model = tmp_path / "model.onnx"
    with pytest.raises(RuntimeError, match="not found"):
        check_model(model)
    model.write_bytes(b"half a download")
    with pytest.raises(RuntimeError, match="damaged"):
        check_model(model)
