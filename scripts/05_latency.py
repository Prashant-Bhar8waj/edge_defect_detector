"""Time every exported model on this machine's CPU and save the numbers under a label.

Usage: python scripts/05_latency.py --label "Intel Xeon Silver 4216"
"""
import argparse
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edgedet import infer

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default=platform.processor() or platform.machine())
    args = ap.parse_args()
    sample = infer.read_gray(sorted((ROOT / "data/pcb/images/test").glob("*.jpg"))[0])
    rows = []
    for path in sorted((ROOT / "models").glob("*.onnx")):
        row = {"file": path.name}
        for threads in (1, 4):
            row[f"ms_{threads}"] = round(infer.Detector(path, threads).latency_ms(sample, runs=100, warmup=15), 2)
        rows.append(row)
        print(f"{path.name:<26}{row['ms_1']:>8.1f} ms  {row['ms_4']:>8.1f} ms")
    out = ROOT / "docs/latency.json"
    data = json.loads(out.read_text()) if out.exists() else {}
    data[args.label] = rows
    out.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
