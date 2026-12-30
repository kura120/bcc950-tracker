"""Turns starting at Windows sign-in on or off, using a Startup-folder shortcut."""
import os
import sys
from pathlib import Path

import comtypes.client

SHORTCUT = (Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/Startup"
            / "BCC950 Tracker.lnk")
ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "launch.pyw"
# Not the one in .venv, which opens a terminal (see launch.pyw).
PYTHON = Path(sys.base_prefix) / "pythonw.exe"


def is_enabled():
    return SHORTCUT.exists()


def enable():
    for needed in (PYTHON, LAUNCHER):
        if not needed.is_file():
            raise RuntimeError(f"Cannot start with Windows, file missing: {needed}")
    shell = comtypes.client.CreateObject("WScript.Shell", dynamic=True)
    link = shell.CreateShortcut(str(SHORTCUT))
    link.TargetPath = str(PYTHON)
    link.Arguments = f'"{LAUNCHER}"'
    link.WorkingDirectory = str(ROOT)
    link.Description = "Follows you with the Logitech BCC950"
    link.Save()


def disable():
    SHORTCUT.unlink(missing_ok=True)
