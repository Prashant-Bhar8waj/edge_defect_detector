"""Measure every exported variant on the test split: accuracy, speed and file size.

Accuracy is COCO-style mAP computed with pycocotools from the detections of our own
pre- and post-processing. Speed is the median time of the network on one CPU core.
"""
import json
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edgedet import NAMES, infer

ROOT = Path(__file__).resolve().parents[1]
SIZE = 640


def ground_truth():
    images, annotations = [], []
    files = sorted((ROOT / "data/pcb/images/test").glob("*.jpg"))
    for image_id, path in enumerate(files):
        images.append({"id": image_id, "width": SIZE, "height": SIZE, "file_name": path.name})
        label = ROOT / "data/pcb/labels/test" / f"{path.stem}.txt"
        for line in label.read_text().split("\n"):
            if not line.strip():
                continue
            c, cx, cy, w, h = map(float, line.split())
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": int(c),
                                "bbox": [(cx - w / 2) * SIZE, (cy - h / 2) * SIZE, w * SIZE, h * SIZE],
                                "area": w * h * SIZE * SIZE, "iscrowd": 0})
    coco = COCO()
    coco.dataset = {"images": images, "annotations": annotations,
                    "categories": [{"id": i, "name": n} for i, n in enumerate(NAMES)]}
    coco.createIndex()
    return coco, files


def evaluate(onnx_path: Path, coco: COCO, files) -> dict:
    det = infer.Detector(onnx_path, threads=1)
    results = []
    for image_id, path in enumerate(files):
        for x1, y1, x2, y2, score, c in det(infer.read_gray(path), conf_thr=0.001):
            results.append({"image_id": image_id, "category_id": int(c), "score": float(score),
                            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]})
    if results:
        ev = COCOeval(coco, coco.loadRes(results), "bbox")
        ev.evaluate(); ev.accumulate(); ev.summarize()
        map5095, map50 = float(ev.stats[0]), float(ev.stats[1])
    else:
        map5095 = map50 = 0.0
    sample = infer.read_gray(files[0])
    return {"file": onnx_path.name, "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
            "map50": round(map50, 4), "map50_95": round(map5095, 4),
            "latency_ms_1_thread": round(det.latency_ms(sample), 2),
            "latency_ms_4_threads": round(infer.Detector(onnx_path, threads=4).latency_ms(sample), 2)}


def main():
    coco, files = ground_truth()
    rows = [evaluate(p, coco, files) for p in sorted((ROOT / "models").glob("*.onnx"))]
    (ROOT / "docs/results.json").write_text(json.dumps(rows, indent=1))
    print(f"\n{'model':<26}{'size':>8}{'mAP50':>8}{'mAP50-95':>10}{'1 core':>10}{'4 cores':>10}")
    for r in rows:
        print(f"{r['file']:<26}{r['size_mb']:>6.2f}MB{r['map50']:>8.3f}{r['map50_95']:>10.3f}"
              f"{r['latency_ms_1_thread']:>8.1f}ms{r['latency_ms_4_threads']:>8.1f}ms")


if __name__ == "__main__":
    main()
