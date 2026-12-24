"""Compare detectors on the held-out validation games.

An off-the-shelf COCO model has 80 classes; we map COCO 'person' -> person and
COCO 'sports ball' -> ball so it can be scored on the same two classes as our
fine-tuned model. Metric: average precision (AP) at IoU 0.5 and AP averaged over
IoU 0.5:0.95 (the COCO metric), computed per class.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

COCO_MAP = {0: 0, 32: 1}  # coco person -> 0, coco sports ball -> 1
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N,4) and b (M,4), boxes as x1,y1,x2,y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """Area under the precision-recall curve (all-point interpolation)."""
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    p = np.maximum.accumulate(p[::-1])[::-1]  # make precision monotonically decreasing
    idx = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))


def load_labels(lbl_path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    rows = np.loadtxt(lbl_path, ndmin=2) if lbl_path.stat().st_size else np.zeros((0, 5))
    cls = rows[:, 0].astype(int)
    cx, cy, bw, bh = rows[:, 1] * w, rows[:, 2] * h, rows[:, 3] * w, rows[:, 4] * h
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    return boxes, cls


def evaluate(model_path: str, data_dir: Path, imgsz: int, coco: bool) -> dict:
    model = YOLO(model_path)
    imgs = sorted((data_dir / "images" / "val").glob("*.jpg"))
    # per class: list of (score, is_tp per IoU threshold)
    records = {0: [], 1: []}
    n_gt = {0: 0, 1: 0}
    t0 = time.perf_counter()
    for img in imgs:
        res = model.predict(img, imgsz=imgsz, conf=0.001, iou=0.6, max_det=300, verbose=False, device="cpu")[0]
        h, w = res.orig_shape
        gt_boxes, gt_cls = load_labels(data_dir / "labels" / "val" / f"{img.stem}.txt", w, h)
        pb = res.boxes.xyxy.numpy()
        pc = res.boxes.cls.numpy().astype(int)
        ps = res.boxes.conf.numpy()
        if coco:
            keep = np.isin(pc, list(COCO_MAP))
            pb, pc, ps = pb[keep], np.array([COCO_MAP[c] for c in pc[keep]], dtype=int), ps[keep]
        for c in (0, 1):
            g = gt_boxes[gt_cls == c]
            n_gt[c] += len(g)
            p, s = pb[pc == c], ps[pc == c]
            order = np.argsort(-s)
            p, s = p[order], s[order]
            ious = box_iou(p, g)
            tp = np.zeros((len(p), len(IOU_THRESHOLDS)), dtype=bool)
            for ti, thr in enumerate(IOU_THRESHOLDS):
                matched = np.zeros(len(g), dtype=bool)
                for i in range(len(p)):
                    if len(g) == 0:
                        break
                    cand = np.where((ious[i] >= thr) & ~matched)[0]
                    if len(cand):
                        j = cand[np.argmax(ious[i, cand])]
                        matched[j] = True
                        tp[i, ti] = True
            records[c].extend(zip(s, tp))
    elapsed = time.perf_counter() - t0

    out = {"model": model_path, "images": len(imgs), "ms_per_image": 1000 * elapsed / len(imgs)}
    for c, name in ((0, "person"), (1, "ball")):
        recs = sorted(records[c], key=lambda r: -r[0])
        if not recs or n_gt[c] == 0:
            out[name] = {"AP50": 0.0, "AP50_95": 0.0, "gt": n_gt[c]}
            continue
        tp = np.array([r[1] for r in recs])
        aps = []
        for ti in range(len(IOU_THRESHOLDS)):
            ctp = np.cumsum(tp[:, ti])
            cfp = np.cumsum(~tp[:, ti])
            recall = ctp / n_gt[c]
            precision = ctp / np.maximum(ctp + cfp, 1e-9)
            aps.append(average_precision(recall, precision))
        out[name] = {"AP50": round(aps[0], 4), "AP50_95": round(float(np.mean(aps)), 4), "gt": n_gt[c]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/yolo")
    ap.add_argument("--baseline", default="yolov8n.pt")
    ap.add_argument("--finetuned", default="runs/detect/runs/detect/soccer/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--out", default="results/detector_eval.json")
    args = ap.parse_args()

    results = [evaluate(args.baseline, Path(args.data), args.imgsz, coco=True)]
    if Path(args.finetuned).exists():
        results.append(evaluate(args.finetuned, Path(args.data), args.imgsz, coco=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    for r in results:
        print(f"{r['model']:45s} person AP50={r['person']['AP50']:.3f} AP50-95={r['person']['AP50_95']:.3f} | "
              f"ball AP50={r['ball']['AP50']:.3f} AP50-95={r['ball']['AP50_95']:.3f} | {r['ms_per_image']:.0f} ms/img")


if __name__ == "__main__":
    main()
