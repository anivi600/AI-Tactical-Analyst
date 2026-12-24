"""Render a tracked clip: boxes coloured by team, track IDs, the ball, and motion trails.

Writes an MP4 and a short, small GIF (handy for a README or a website).
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sntrack.data import load_sequence  # noqa: E402
from sntrack.team import cluster_teams, track_colours  # noqa: E402

TEAM_BGR = {0: (60, 76, 231), 1: (219, 152, 52), -1: (200, 200, 200)}  # red, blue, grey
BALL_BGR = (0, 215, 255)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="path to a sequence folder")
    ap.add_argument("--tracks", required=True, help="tracker output txt (MOT format)")
    ap.add_argument("--dets", help="cached detections .npy, used to tell the ball from people")
    ap.add_argument("--out", default="results/demo.mp4")
    ap.add_argument("--gif-frames", type=int, default=100)
    args = ap.parse_args()

    seq = load_sequence(args.seq)
    tr = np.loadtxt(args.tracks, delimiter=",", ndmin=2)[:, :6]

    # Which tracks are the ball? Match each track box to the detection class in the same frame.
    ball_ids: set[int] = set()
    if args.dets:
        dets = np.load(args.dets)
        votes = defaultdict(list)
        for f, tid, x, y, w, h in tr:
            d = dets[dets[:, 0] == f]
            if len(d):
                c = np.hypot(d[:, 1] - x, d[:, 2] - y).argmin()
                votes[int(tid)].append(d[c, 6])
        ball_ids = {t for t, v in votes.items() if np.mean(v) > 0.5}

    people = tr[~np.isin(tr[:, 1], list(ball_ids))]
    frames = {f: cv2.imread(str(seq.frame_path(f))) for f in range(1, seq.length + 1, 25)}
    teams = cluster_teams(track_colours(frames, people))

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), seq.fps, (seq.width, seq.height))
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=20))
    gif = []
    for f in range(1, seq.length + 1):
        img = cv2.imread(str(seq.frame_path(f)))
        for _, tid, x, y, w, h in tr[tr[:, 0] == f]:
            tid = int(tid)
            foot = (int(x + w / 2), int(y + h))
            if tid in ball_ids:
                cv2.circle(img, (int(x + w / 2), int(y + h / 2)), max(int(w), 8), BALL_BGR, 3)
                continue
            col = TEAM_BGR[teams.get(tid, -1)]
            trails[tid].append(foot)
            pts = list(trails[tid])
            for a, b in zip(pts, pts[1:]):
                cv2.line(img, a, b, col, 2, cv2.LINE_AA)
            cv2.ellipse(img, foot, (int(w * 0.6), int(w * 0.2)), 0, -45, 235, col, 3, cv2.LINE_AA)
            label = str(tid)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (foot[0] - tw // 2 - 4, foot[1] + 6), (foot[0] + tw // 2 + 4, foot[1] + th + 14), col, -1)
            cv2.putText(img, label, (foot[0] - tw // 2, foot[1] + th + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(img)
        if f <= args.gif_frames * 2 and f % 2 == 1:
            gif.append(Image.fromarray(cv2.cvtColor(cv2.resize(img, (640, 360)), cv2.COLOR_BGR2RGB)))
    writer.release()
    gif_path = Path(args.out).with_suffix(".gif")
    gif[0].save(gif_path, save_all=True, append_images=gif[1:], duration=80, loop=0, optimize=True)
    print(f"wrote {args.out} and {gif_path}")


if __name__ == "__main__":
    main()
