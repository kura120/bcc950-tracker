"""Finds people with YOLOX-tiny, on the CPU."""
import hashlib
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .appearance import describe
from .tracking import Box

SIZE = 416
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "yolox_tiny.onnx"
MODEL_SHA256 = "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"


def check_model(path=DEFAULT_MODEL):
    """Raise a clear error unless the model file is present and intact."""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"Detection model not found: {path} (see README.md)")
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise RuntimeError(f"Detection model is damaged or not the expected file: {path}. "
                           "Download it again (see README.md)")


def _grid():
    cells, strides = [], []
    for stride in (8, 16, 32):
        n = SIZE // stride
        ys, xs = np.mgrid[:n, :n]
        cells.append(np.stack([xs, ys], -1).reshape(-1, 2))
        strides.append(np.full((n * n, 1), stride))
    return np.concatenate(cells), np.concatenate(strides)


_CELLS, _STRIDES = _grid()


def prepare(frame):
    """Fit the picture into the model's square input; return (input, scale)."""
    h, w = frame.shape[:2]
    scale = SIZE / max(h, w)
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    nh, nw = round(h * scale), round(w * scale)
    canvas[:nh, :nw] = cv2.resize(frame, (nw, nh))
    return canvas.transpose(2, 0, 1)[None].astype(np.float32), scale


def decode(raw, scale, frame_w, frame_h, min_score=0.45):
    scores = raw[:, 4] * raw[:, 5]  # objectness * "person"
    keep = scores >= min_score
    if not keep.any():
        return []
    centres = (raw[keep, :2] + _CELLS[keep]) * _STRIDES[keep] / scale
    sizes = np.exp(raw[keep, 2:4]) * _STRIDES[keep] / scale
    corners = centres - sizes / 2
    scores = scores[keep]
    rects = np.concatenate([corners, sizes], 1)
    chosen = cv2.dnn.NMSBoxes(rects.tolist(), scores.tolist(), min_score, 0.5)
    boxes = []
    for i in np.array(chosen).flatten():
        x, y, w, h = rects[i]
        x1, x2 = np.clip([x / frame_w, (x + w) / frame_w], 0, 1)
        y1, y2 = np.clip([y / frame_h, (y + h) / frame_h], 0, 1)
        boxes.append(Box(float(x1), float(y1), float(x2), float(y2), float(scores[i])))
    return boxes


class PersonDetector:
    def __init__(self, model=DEFAULT_MODEL):
        check_model(model)
        import onnxruntime as ort
        options = ort.SessionOptions()
        # Threads that wait by spinning cost several CPU cores for no real gain.
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def find(self, frame):
        data, scale = prepare(frame)
        raw = self._session.run(None, {self._input: data})[0][0]
        boxes = decode(raw, scale, frame.shape[1], frame.shape[0])
        return [replace(b, look=describe(frame, b)) for b in boxes]
