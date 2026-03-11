"""Export a trained detector to ONNX in three variants:

  fp32        the network as trained
  int8_all    8-bit integers everywhere, calibrated on 200 training images
  int8_body   8-bit integers in the backbone and neck; the box-decoding end of the head stays float

Usage: python scripts/03_export.py --model yolo11n
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from edgedet import infer

ROOT = Path(__file__).resolve().parents[1]


class Calibration(CalibrationDataReader):
    """Feeds training images to the quantiser so it can measure the value range of every layer."""

    def __init__(self, input_name: str, count: int = 200):
        files = sorted((ROOT / "data/pcb/images/train").glob("*.jpg"))
        step = max(1, len(files) // count)
        self.files = iter(files[::step][:count])
        self.input_name = input_name

    def get_next(self):
        path = next(self.files, None)
        return None if path is None else {self.input_name: infer.preprocess(infer.read_gray(path))}


def decode_nodes(model: onnx.ModelProto) -> list[str]:
    """Names of the nodes that turn the head's raw maps into boxes and scores.

    They sit in the last module, after its last convolutions: the distribution-to-distance step,
    the anchor arithmetic, the sigmoid on the class scores and the final concat. Their value ranges
    differ a lot (box coordinates run to 640, scores to 1), which one 8-bit scale cannot hold.
    """
    last = max(int(m.group(1)) for n in model.graph.node if (m := re.match(r"/model\.(\d+)/", n.name)))
    head = [n for n in model.graph.node if n.name.startswith(f"/model.{last}/")]
    return [n.name for n in head if n.op_type != "Conv" and "/cv" not in n.name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n")
    args = ap.parse_args()
    name = args.model
    out = ROOT / "models"
    out.mkdir(exist_ok=True)

    exported = YOLO(str(ROOT / f"runs/{name}/weights/best.pt")).export(
        format="onnx", imgsz=640, opset=17, simplify=True, nms=False, device="cpu")
    fp32 = out / f"{name}_fp32.onnx"
    shutil.move(exported, fp32)

    model = onnx.load(fp32)

    prepared = out / f"{name}_prepared.onnx"
    quant_pre_process(str(fp32), str(prepared))
    input_name = model.graph.input[0].name
    excluded = decode_nodes(onnx.load(prepared))
    print(f"{len(excluded)} decode nodes kept in float for int8_body")
    for variant, skip in [("int8_all", []), ("int8_body", excluded)]:
        quantize_static(str(prepared), str(out / f"{name}_{variant}.onnx"), Calibration(input_name),
                        quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        nodes_to_exclude=skip)
    prepared.unlink()
    for f in sorted(out.glob(f"{name}_*.onnx")):
        print(f"{f.name:<28}{f.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
