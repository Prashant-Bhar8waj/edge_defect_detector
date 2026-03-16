"""Convert DeepPCB (https://github.com/tangsanli5201/DeepPCB, MIT licence) to the YOLO layout.

DeepPCB gives, per sample, a tested image, a defect-free template and a text file with one
box per line: x1 y1 x2 y2 type. Only the tested image is used here. The official test split is
kept as it is; the official trainval split is divided into train and val.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/DeepPCB/PCBData"
DST = ROOT / "data/pcb"
NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]     # DeepPCB types 1..6
SIZE = 640


def convert(list_file: str, split_of):
    counts = {}
    for line in (SRC / list_file).read_text().split("\n"):
        if not line.strip():
            continue
        image_rel, label_rel = line.split()
        image = SRC / image_rel.replace(".jpg", "_test.jpg")
        stem = image.stem.replace("_test", "")
        split = split_of(stem)
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(image, DST / "images" / split / f"{stem}.jpg")
        rows = []
        for box in (SRC / label_rel).read_text().split("\n"):
            if not box.strip():
                continue
            x1, y1, x2, y2, kind = map(int, box.replace(",", " ").split())
            # YOLO format: class, centre x, centre y, width, height, all relative to the image size.
            rows.append(f"{kind - 1} {(x1 + x2) / 2 / SIZE:.6f} {(y1 + y2) / 2 / SIZE:.6f} "
                        f"{(x2 - x1) / SIZE:.6f} {(y2 - y1) / SIZE:.6f}")
        (DST / "labels" / split / f"{stem}.txt").write_text("\n".join(rows))
        counts[split] = counts.get(split, 0) + 1
    return counts


def main():
    if DST.exists():
        shutil.rmtree(DST)
    # Every seventh trainval sample goes to validation. The split is by file name, so it is the same on every run.
    stems = sorted(l.split()[0].split("/")[-1].replace(".jpg", "") for l in (SRC / "trainval.txt").read_text().split("\n") if l.strip())
    val = set(stems[::7])
    print(convert("trainval.txt", lambda s: "val" if s in val else "train"))
    print(convert("test.txt", lambda s: "test"))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (DST / "pcb.yaml").write_text(f"path: {DST}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")


if __name__ == "__main__":
    main()
