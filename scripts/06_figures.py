"""Figures for the README: detections on test images, an animation, and the accuracy/speed/size chart."""
import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edgedet import NAMES, infer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import notes_style  # noqa: E402  (the look of my study notes)

notes_style.use()


ROOT = Path(__file__).resolve().parents[1]
COLORS = [(230, 60, 60), (60, 160, 240), (250, 170, 30), (60, 200, 90), (190, 90, 220), (40, 200, 200)]   # RGB


def labels_of(image_path: Path) -> np.ndarray:
    rows = []
    for line in (ROOT / "data/pcb/labels/test" / f"{image_path.stem}.txt").read_text().split("\n"):
        if line.strip():
            c, cx, cy, w, h = map(float, line.split())
            rows.append([(cx - w / 2) * 640, (cy - h / 2) * 640, (cx + w / 2) * 640, (cy + h / 2) * 640, c])
    return np.array(rows).reshape(-1, 5)


def draw(gray: np.ndarray, detections: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Predictions as coloured boxes with class and score; ground truth as thin white boxes."""
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    image = (image * 0.75).astype(np.uint8)
    for x1, y1, x2, y2, _ in truth:
        cv2.rectangle(image, (int(x1) - 3, int(y1) - 3), (int(x2) + 3, int(y2) + 3), (255, 255, 255), 1)
    for x1, y1, x2, y2, score, c in detections:
        color = COLORS[int(c)]
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(image, f"{NAMES[int(c)]} {score:.2f}", (int(x1), max(12, int(y1) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return image


def main():
    files = sorted((ROOT / "data/pcb/images/test").glob("*.jpg"))
    det = infer.Detector(ROOT / "models/yolo11n_int8_body.onnx", threads=4)

    picks = files[:: len(files) // 6][:6]
    tiles = [draw(infer.read_gray(p), det(infer.read_gray(p)), labels_of(p)) for p in picks]
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    cv2.imwrite(str(ROOT / "docs/figures/detections.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])

    frames = [cv2.resize(draw(infer.read_gray(p), det(infer.read_gray(p)), labels_of(p)), (480, 480), interpolation=cv2.INTER_AREA)
              for p in files[5::25][:16]]
    imageio.mimsave(ROOT / "docs/figures/detections.gif", frames, duration=0.9, loop=0)

    results = {r["file"]: r for r in json.loads((ROOT / "docs/results.json").read_text())}
    latency = json.loads((ROOT / "docs/latency.json").read_text())
    label = {"fp32": "full precision", "int8_body": "8-bit, decode in float", "int8_all": "8-bit, everything"}
    color = {"fp32": "#7f8c9a", "int8_body": "#2F80ED", "int8_all": "#d9a5a5"}
    fig, axes = plt.subplots(1, len(latency), figsize=(6.6 * len(latency), 3.9), sharey=True)
    for ax, (cpu, rows) in zip(np.atleast_1d(axes), latency.items()):
        names, times, colors, notes = [], [], [], []
        for row in rows[::-1]:
            model, variant = row["file"].replace(".onnx", "").split("_", 1)
            r = results[row["file"]]
            names.append(f"{model}\n{label[variant]}")
            times.append(row["ms_1"])
            colors.append(color[variant])
            notes.append(f"  {row['ms_1']:.0f} ms · mAP50-95 {r['map50_95']:.2f} · {r['size_mb']:.0f} MB")
        bars = ax.barh(names, times, color=colors)
        for bar, note in zip(bars, notes):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, note, va="center", fontsize=8.5)
        ax.set_xlim(0, max(times) * 1.75)
        ax.set_title(f"{cpu}, one core", fontsize=11)
        ax.set_xlabel("time per image (ms)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=8.5)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/figures/tradeoff.png", dpi=120)

if __name__ == "__main__":
    main()
