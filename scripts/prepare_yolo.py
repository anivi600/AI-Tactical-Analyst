"""Turn SoccerNet-Tracking ground truth into a YOLO detection dataset.

We sample one frame every `--stride` frames (consecutive frames are nearly identical,
so dense sampling adds little), and hold out whole sequences for validation so the
validation frames come from games the detector never saw.

YOLO label format, one line per box:  class cx cy w h   (all normalised to 0..1)
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sntrack.data import BALL, CLASS_NAMES, list_sequences  # noqa: E402


def write_split(seqs, out: Path, split: str, stride: int) -> int:
    img_out, lbl_out = out / "images" / split, out / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    n = 0
    for seq in seqs:
        gt = seq.load_gt()
        for frame in range(1, seq.length + 1, stride):
            rows = gt[gt[:, 0] == frame]
            lines = []
            for _, tid, x, y, w, h in rows:
                # clip boxes to the image
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(seq.width, x + w), min(seq.height, y + h)
                if x2 <= x1 or y2 <= y1:
                    continue
                cls = seq.class_of(int(tid))
                cx, cy = (x1 + x2) / 2 / seq.width, (y1 + y2) / 2 / seq.height
                bw, bh = (x2 - x1) / seq.width, (y2 - y1) / seq.height
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            stem = f"{seq.name}_{frame:06d}"
            shutil.copyfile(seq.frame_path(frame), img_out / f"{stem}.jpg")
            (lbl_out / f"{stem}.txt").write_text("\n".join(lines))
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="data/SoccerNet/tracking/train")
    ap.add_argument("--out", default="data/yolo")
    ap.add_argument("--stride", type=int, default=25, help="keep 1 frame every N (25 = one per second)")
    ap.add_argument("--val-seqs", type=int, default=6, help="whole sequences held out for validation")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seqs = list_sequences(args.split_dir)
    random.Random(args.seed).shuffle(seqs)
    val, train = seqs[: args.val_seqs], seqs[args.val_seqs :]
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)

    n_train = write_split(train, out, "train", args.stride)
    n_val = write_split(val, out, "val", args.stride)

    yaml = out / "dataset.yaml"
    yaml.write_text(
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n" + "".join(f"  {k}: {v}\n" for k, v in CLASS_NAMES.items())
    )
    (out / "val_sequences.txt").write_text("\n".join(s.name for s in val))
    print(f"train: {len(train)} sequences, {n_train} images")
    print(f"val:   {len(val)} sequences, {n_val} images  ({', '.join(s.name for s in val)})")
    print(f"wrote {yaml}")


if __name__ == "__main__":
    main()
