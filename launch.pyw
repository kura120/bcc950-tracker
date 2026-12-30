"""Starts the tray app without a terminal window.

Run this with the original Python's pythonw.exe. The pythonw.exe that uv puts
in .venv is a console program: it opens a terminal, and closing that terminal
would close the tracker too.
"""
import ctypes
import site
import sys
from pathlib import Path

ERROR_ICON = 0x10


def start():
    packages = Path(__file__).resolve().parent / ".venv" / "Lib" / "site-packages"
    if not packages.is_dir():
        raise RuntimeError(f"Its installed files are missing: {packages}\n"
                           "Run 'uv sync' in the tracker folder.")
    site.addsitedir(str(packages))
    from bcc950_tracker.background import main
    main()


try:
    start()
except Exception as exc:
    # There is no terminal to print to, so a message box is the only way to tell.
    ctypes.windll.user32.MessageBoxW(
        None, f"The camera tracker could not start.\n\n{exc}", "BCC950 tracker", ERROR_ICON)
    sys.exit(1)
