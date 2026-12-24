"""Detect and track players + ball on SoccerNet test sequences.

Stage 1 (detect): run a YOLO detector on every frame and cache the detections, so
that every tracker is compared on exactly the same boxes (a fair benchmark).

Stage 2 (track): feed the cached detections, frame by frame, to each tracker and
write results in MOTChallenge format:  frame,id,x,y,w,h,conf,-1,-1,-1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sntrack.data import list_sequences  # noqa: E402
from sntrack.trackers import TRACKERS, build_tracker  # noqa: E402

COCO_MAP = {0: 0, 32: 1}


def detect(seq, model_path: str, imgsz: int, out: Path, coco: bool) -> np.ndarray:
    """Return (N, 7) array: frame, x1, y1, x2, y2, conf, cls.  Cached to disk."""
    if out.exists():
        return np.load(out)
    from ultralytics import YOLO

    model = YOLO(model_path)
    rows = []
    for frame in tqdm(range(1, seq.length + 1), desc=f"detect {seq.name}", leave=False):
        r = model.predict(seq.frame_path(frame), imgsz=imgsz, conf=0.1, iou=0.7, verbose=False, device="cpu")[0]
        b = r.boxes
        cls = b.cls.numpy().astype(int)
        keep = np.isin(cls, list(COCO_MAP)) if coco else np.ones(len(cls), bool)
        cls = np.array([COCO_MAP[c] for c in cls[keep]]) if coco else cls
        for (x1, y1, x2, y2), s, c in zip(b.xyxy.numpy()[keep], b.conf.numpy()[keep], cls):
            rows.append([frame, x1, y1, x2, y2, s, c])
    dets = np.array(rows, dtype=np.float32).reshape(-1, 7)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, dets)
    return dets


def track(seq, dets: np.ndarray, tracker_name: str, out_txt: Path) -> dict:
    tracker = build_tracker(tracker_name)
    lines, t_track = [], 0.0
    for frame in range(1, seq.length + 1):
        img = cv2.imread(str(seq.frame_path(frame)))
        d = dets[dets[:, 0] == frame][:, 1:]  # x1,y1,x2,y2,conf,cls
        t0 = time.perf_counter()
        res = tracker.update(d, img)
        t_track += time.perf_counter() - t0
        for row in np.asarray(res).reshape(-1, np.asarray(res).shape[-1] if np.asarray(res).size else 8):
            x1, y1, x2, y2, tid, conf = row[:6]
            lines.append(f"{frame},{int(tid)},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{conf:.3f},-1,-1,-1")
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines))
    return {"frames": seq.length, "track_seconds": t_track}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="data/SoccerNet/tracking/test")
    ap.add_argument("--num-seqs", type=int, default=10, help="how many test sequences (CPU budget)")
    ap.add_argument("--detector", default="runs/detect/runs/detect/soccer/weights/best.pt")
    ap.add_argument("--det-name", default="finetuned")
    ap.add_argument("--coco", action="store_true", help="detector is an off-the-shelf COCO model")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--trackers", nargs="+", default=list(TRACKERS))
    ap.add_argument("--results", default="results/tracking")
    args = ap.parse_args()

    seqs = list_sequences(args.split_dir)[: args.num_seqs]
    timing = {}
    for seq in seqs:
        dets = detect(seq, args.detector, args.imgsz, Path("results/dets") / args.det_name / f"{seq.name}.npy", args.coco)
        for name in args.trackers:
            tag = f"{args.det_name}__{name}"
            out = Path(args.results) / tag / "data" / f"{seq.name}.txt"
            if out.exists():
                continue
            info = track(seq, dets, name, out)
            t = timing.setdefault(tag, {"frames": 0, "track_seconds": 0.0})
            t["frames"] += info["frames"]
            t["track_seconds"] += info["track_seconds"]
            print(f"{seq.name} {tag}: {info['frames'] / max(info['track_seconds'], 1e-9):.1f} FPS (tracker only)")

    tfile = Path(args.results) / "timing.json"
    old = json.loads(tfile.read_text()) if tfile.exists() else {}
    for tag, t in timing.items():
        o = old.setdefault(tag, {"frames": 0, "track_seconds": 0.0})
        o["frames"] += t["frames"]
        o["track_seconds"] += t["track_seconds"]
    tfile.parent.mkdir(parents=True, exist_ok=True)
    tfile.write_text(json.dumps(old, indent=2))
    (Path(args.results) / "seqmap.txt").write_text("\n".join(s.name for s in seqs))


if __name__ == "__main__":
    main()
