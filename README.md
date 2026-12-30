# BCC950 tracker

Turns a Logitech BCC950 ConferenceCam to keep you in view. Video is processed on this PC only.

## Set up

Needs Windows, [uv](https://docs.astral.sh/uv/) and [OBS Studio](https://obsproject.com/) (for its virtual camera).
From this folder:

```powershell
uv sync
mkdir models -Force
curl.exe -L -o models/yolox_tiny.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx
uv run python -c "from bcc950_tracker import startup; startup.enable()"
```

The model file is checked each time it is loaded, so a damaged download is reported.
The last line makes it start when you sign in to Windows. To run it in a window instead:

```powershell
uv run bcc950-tracker
```

## In the background

A tray icon (bottom right, maybe behind the ^ arrow) keeps the tracker ready. The real camera
turns on only while an app is using **OBS Virtual Camera**, and goes off about 3 seconds after.

| Icon | Meaning |
|---|---|
| Grey | Idle, camera off |
| Blue | Camera starting |
| Green | Camera on, tracking |
| Amber | Camera on, tracking paused |
| Red | Problem; hover to read it |

Right-click it to pause tracking, open the preview, turn **Start with Windows** on or off, or quit.
Problems are recorded in `logs/tracker.log`. Quit it before using OBS's own virtual camera.
Keep this folder where it is: the startup shortcut points into it.

## In a window

| Key | Does |
|---|---|
| Space | Pause or resume tracking |
| Arrows | Steer by hand (pauses tracking) |
| Q or Esc | Close |

In Zoom, Teams or similar, choose **OBS Virtual Camera**. OBS must be installed, and its own
virtual camera must be off. Options: `--no-virtual-camera`, `--verbose`, `--duration SECONDS`.

The detection model belongs at `models/yolox_tiny.onnx`, from the
[YOLOX 0.1.1rc0 release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0).

How readily it moves is set by the constants at the top of `Tracker` in
`src/bcc950_tracker/tracking.py`. Tests: `uv run pytest`.

## License

The code in this repository is under the [MIT License](LICENSE). The libraries it installs keep
their own licenses; notably `pyvirtualcam` is GPLv2 and `pystray` is LGPLv3, which matters if you
distribute a packaged build that includes them. The YOLOX model is downloaded separately (Apache 2.0).

Not affiliated with or endorsed by Logitech.
