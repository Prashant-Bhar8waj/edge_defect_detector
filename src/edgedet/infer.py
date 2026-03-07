"""Run an exported detector with ONNX Runtime. Pre- and post-processing are written out by hand,
so the C++ program in cpp/detect.cpp can do exactly the same steps."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def preprocess(gray: np.ndarray) -> np.ndarray:
    """640 x 640 grey image -> float32 tensor of shape (1, 3, 640, 640) with values in 0..1.
    The network was trained on three identical channels, so the grey image is copied three times."""
    x = gray.astype(np.float32) / 255.0
    return np.repeat(x[None, None], 3, axis=1)


def iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Greedy non-maximum suppression: keep the best box, drop the ones that overlap it, repeat."""
    order = np.argsort(-scores)
    keep = []
    while len(order):
        best = order[0]
        keep.append(int(best))
        rest = order[1:]
        order = rest[iou_one_to_many(boxes[best], boxes[rest]) <= iou_thr]
    return keep


def postprocess(output: np.ndarray, conf_thr: float = 0.25, iou_thr: float = 0.5) -> np.ndarray:
    """Raw network output (1, 4 + classes, 8400) -> rows of x1, y1, x2, y2, score, class.

    Each of the 8400 columns is one candidate: box centre x, centre y, width, height in pixels,
    then one score per class. NMS runs per class."""
    pred = output[0].T                                   # (8400, 4 + classes)
    scores = pred[:, 4:]
    cls = scores.argmax(axis=1)
    conf = scores[np.arange(len(cls)), cls]
    ok = conf >= conf_thr
    pred, cls, conf = pred[ok], cls[ok], conf[ok]
    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    rows = []
    for c in np.unique(cls):
        idx = np.flatnonzero(cls == c)
        for k in nms(boxes[idx], conf[idx], iou_thr):
            rows.append([*boxes[idx[k]], conf[idx[k]], c])
    return np.array(rows, np.float32).reshape(-1, 6)


class Detector:
    def __init__(self, onnx_path: Path, threads: int = 1):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.dtype = np.float16 if "float16" in self.session.get_inputs()[0].type else np.float32

    def raw(self, gray: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: preprocess(gray).astype(self.dtype)})[0].astype(np.float32)

    def __call__(self, gray: np.ndarray, conf_thr: float = 0.25) -> np.ndarray:
        return postprocess(self.raw(gray), conf_thr)

    def latency_ms(self, gray: np.ndarray, runs: int = 60, warmup: int = 10) -> float:
        """Median time of the network alone, in milliseconds."""
        x = {self.input_name: preprocess(gray).astype(self.dtype)}
        for _ in range(warmup):
            self.session.run(None, x)
        times = []
        for _ in range(runs):
            t = time.perf_counter()
            self.session.run(None, x)
            times.append(time.perf_counter() - t)
        return float(np.median(times) * 1000)


def read_gray(path: Path) -> np.ndarray:
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
