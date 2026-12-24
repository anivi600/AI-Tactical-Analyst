"""Measure team-assignment accuracy against SoccerNet's team labels.

We run the colour clustering on ground-truth tracks (so we measure the team step
on its own, not tracking errors) and score outfield players whose label says
'team left' or 'team right'. Cluster numbers are arbitrary, so for each sequence
we take whichever of the two mappings (0->left or 0->right) scores higher.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sntrack.data import list_sequences  # noqa: E402
from sntrack.team import cluster_teams, track_colours  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", default="data/SoccerNet/tracking/test")
    ap.add_argument("--num-seqs", type=int, default=10)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", default="results/team_eval.json")
    args = ap.parse_args()

    per_seq, total_ok, total = {}, 0, 0
    for seq in list_sequences(args.split_dir)[: args.num_seqs]:
        gt = seq.load_gt()
        people = gt[[seq.class_of(int(t)) == 0 for t in gt[:, 1]]]
        sample_frames = list(range(1, seq.length + 1, 25))
        frames = {f: cv2.imread(str(seq.frame_path(f))) for f in sample_frames}
        colours = track_colours(frames, people)
        teams = cluster_teams(colours, k=args.k)

        labelled = {t: seq.team_of(t) for t in teams if seq.roles.get(t, "").startswith("player")}
        labelled = {t: v for t, v in labelled.items() if v}
        best = 0
        for mapping in ({0: "left", 1: "right"}, {0: "right", 1: "left"}):
            ok = sum(mapping.get(teams[t]) == v for t, v in labelled.items())
            best = max(best, ok)
        per_seq[seq.name] = {"players": len(labelled), "correct": best,
                             "accuracy": round(best / max(len(labelled), 1), 3)}
        total_ok += best
        total += len(labelled)
        print(f"{seq.name}: {best}/{len(labelled)} outfield players on the right team")

    summary = {"k": args.k, "accuracy": round(total_ok / max(total, 1), 4), "players": total, "per_sequence": per_seq}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\nteam assignment accuracy: {100 * summary['accuracy']:.1f}% over {total} player tracks")


if __name__ == "__main__":
    main()
