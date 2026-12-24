"""Score tracker outputs with the official TrackEval code (HOTA, MOTA, IDF1, ...).

SoccerNet ground truth uses the MOTChallenge layout but leaves the class column as -1,
so we copy it into a standard 9-column form (class 1, visibility 1) and run TrackEval
with preprocessing off, the same way the SoccerNet tracking benchmark is scored.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

# TrackEval predates NumPy 1.24, which removed these aliases.
for _name, _type in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _name):
        setattr(np, _name, _type)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "TrackEval"))
import trackeval  # noqa: E402


def build_gt(split_dir: Path, seqs: list[str], gt_root: Path) -> None:
    for name in seqs:
        src = split_dir / name
        dst = gt_root / name
        (dst / "gt").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / "seqinfo.ini", dst / "seqinfo.ini")
        gt = np.loadtxt(src / "gt" / "gt.txt", delimiter=",", ndmin=2)
        with open(dst / "gt" / "gt.txt", "w") as f:
            for r in gt:
                f.write(f"{int(r[0])},{int(r[1])},{r[2]:.1f},{r[3]:.1f},{r[4]:.1f},{r[5]:.1f},1,1,1\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="data/SoccerNet/tracking/test")
    ap.add_argument("--results", default="results/tracking")
    ap.add_argument("--out", default="results/tracking_metrics.json")
    args = ap.parse_args()

    results = Path(args.results)
    seqs = (results / "seqmap.txt").read_text().split()
    gt_root = ROOT / "data" / "eval_gt"
    build_gt(Path(args.split_dir), seqs, gt_root)
    seqmap = gt_root / "seqmap.txt"
    seqmap.write_text("name\n" + "\n".join(seqs) + "\n")

    trackers = sorted(p.name for p in results.iterdir() if (p / "data").is_dir()
                      and all((p / "data" / f"{s}.txt").exists() for s in seqs))

    eval_cfg = trackeval.Evaluator.get_default_eval_config()
    eval_cfg.update({"USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_CONFIG": False,
                     "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
                     "TIME_PROGRESS": False})
    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_cfg.update({
        "GT_FOLDER": str(gt_root), "TRACKERS_FOLDER": str(results.resolve()),
        "TRACKERS_TO_EVAL": trackers, "SEQMAP_FILE": str(seqmap), "SKIP_SPLIT_FOL": True,
        "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt", "TRACKER_SUB_FOLDER": "data",
        "DO_PREPROC": False, "BENCHMARK": "SNMOT", "CLASSES_TO_EVAL": ["pedestrian"],
        "PRINT_CONFIG": False,
    })
    evaluator = trackeval.Evaluator(eval_cfg)
    dataset = trackeval.datasets.MotChallenge2DBox(ds_cfg)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    raw, _ = evaluator.evaluate([dataset], metrics)

    timing = json.loads((results / "timing.json").read_text()) if (results / "timing.json").exists() else {}
    table = {}
    for tr in trackers:
        r = raw["MotChallenge2DBox"][tr]["COMBINED_SEQ"]["pedestrian"]
        t = timing.get(tr, {})
        table[tr] = {
            "HOTA": round(100 * float(np.mean(r["HOTA"]["HOTA"])), 2),
            "DetA": round(100 * float(np.mean(r["HOTA"]["DetA"])), 2),
            "AssA": round(100 * float(np.mean(r["HOTA"]["AssA"])), 2),
            "MOTA": round(100 * float(r["CLEAR"]["MOTA"]), 2),
            "IDF1": round(100 * float(r["Identity"]["IDF1"]), 2),
            "IDSW": int(r["CLEAR"]["IDSW"]),
            "tracker_fps": round(t["frames"] / t["track_seconds"], 1) if t.get("track_seconds") else None,
        }
    Path(args.out).write_text(json.dumps({"sequences": seqs, "results": table}, indent=2))

    print(f"{len(seqs)} sequences\n")
    print(f"{'tracker':32s} {'HOTA':>6s} {'DetA':>6s} {'AssA':>6s} {'MOTA':>6s} {'IDF1':>6s} {'IDSW':>6s} {'FPS':>6s}")
    for tr, m in sorted(table.items(), key=lambda kv: -kv[1]["HOTA"]):
        print(f"{tr:32s} {m['HOTA']:6.2f} {m['DetA']:6.2f} {m['AssA']:6.2f} {m['MOTA']:6.2f} {m['IDF1']:6.2f} "
              f"{m['IDSW']:6d} {m['tracker_fps'] if m['tracker_fps'] else '-':>6}")


if __name__ == "__main__":
    main()
