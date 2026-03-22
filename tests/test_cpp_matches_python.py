"""The C++ program and the Python code must return the same boxes."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from edgedet import infer

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "cpp/detect"
MODEL = ROOT / "models/yolo11n_fp32.onnx"
IMAGES = sorted((ROOT / "data/pcb/images/test").glob("*.jpg"))[:20]

pytestmark = pytest.mark.skipif(not (BINARY.exists() and MODEL.exists() and IMAGES),
                                reason="needs cpp/build.sh, the exported model and the data")


def test_same_detections_on_twenty_images():
    out = subprocess.run([str(BINARY), str(MODEL), *map(str, IMAGES)], capture_output=True, text=True, check=True)
    det = infer.Detector(MODEL)
    for line, path in zip(out.stdout.strip().split("\n"), IMAGES):
        cpp = np.array(json.loads(line)["detections"], np.float32).reshape(-1, 6)
        py = det(infer.read_gray(path))
        assert len(cpp) == len(py), path.name
        # Pair the boxes by class and position; two defects can sit on almost the same spot.
        for x1, y1, x2, y2, score, cls in cpp:
            same = py[(py[:, 5] == cls) & (np.abs(py[:, :4] - [x1, y1, x2, y2]).max(axis=1) < 0.6)]   # C++ prints one decimal
            assert len(same) == 1, path.name
            assert abs(same[0, 4] - score) < 5e-3, path.name
