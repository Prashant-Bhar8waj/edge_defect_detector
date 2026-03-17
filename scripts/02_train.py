"""Train a YOLO11 detector on the PCB defect data.

Usage: python scripts/02_train.py --model yolo11n --epochs 80 --device mps
The weights land in runs/<model>/weights/best.pt.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--device", default="mps")         # "0" for the first CUDA GPU, "cpu" otherwise
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true", help="mixed precision; off by default, so training runs in full 32-bit precision")
    args = ap.parse_args()

    model = YOLO(f"{args.model}.pt")                   # COCO-pretrained weights
    model.train(
        data=str(ROOT / "data/pcb/pcb.yaml"), epochs=args.epochs, imgsz=640, batch=args.batch,
        device=args.device, project=str(ROOT / "runs"), name=args.model, exist_ok=True, seed=0,
        # A circuit board has no natural "up", so flips in both directions are fair.
        # Mosaic and colour jitter are off: the defects are a few pixels wide and the images are
        # binarised line scans, so both mostly produce pictures that cannot occur on the machine.
        fliplr=0.5, flipud=0.5, mosaic=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, scale=0.2, translate=0.05,
        patience=20, workers=args.workers, plots=True, verbose=False, amp=args.amp,
    )


if __name__ == "__main__":
    main()
