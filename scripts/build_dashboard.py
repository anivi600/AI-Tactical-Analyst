"""Build the tactical dashboard for one clip: tracking -> teams -> pitch metres -> tactics.

Outputs dashboard/<clip>/: data.js (everything the page needs), video.mp4 (H.264,
annotated, plays in any browser). Open dashboard/index.html?clip=<clip>.

Pipeline:
  1. tracks + detections (from run_tracking.py)
  2. team of every track from jersey colour (sntrack.team)
  3. pixels -> metres on the ground plane, with camera-pan compensation (sntrack.pitch)
  4. tactics per frame: team centroid, length, width, compactness, convex hull,
     possession (team nearest the ball), and defensive / midfield / attacking lines
  5. formation from each player's average position relative to the team
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sntrack.data import load_sequence  # noqa: E402
from sntrack.pitch import estimate_pan, fit_sequence, headings, to_ground, world_coords  # noqa: E402
from sntrack.team import cluster_teams, track_colours  # noqa: E402

FPS_OUT = 25
LINE_GAP_M = 5.0  # players more than this far apart (along the pitch) are in different lines


# ---------------------------------------------------------------- geometry helpers
def convex_hull(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain. pts (N,2) -> hull vertices in order."""
    pts = np.unique(pts, axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))  # shoelace formula


def split_lines(xs: np.ndarray, max_lines: int = 4) -> list[np.ndarray]:
    """Group players into lines along the pitch: sort, cut at big gaps, keep at most 4 lines."""
    order = np.argsort(xs)
    gaps = np.diff(xs[order])
    cuts = [i for i in np.argsort(-gaps) if gaps[i] >= LINE_GAP_M][: max_lines - 1]
    groups, start = [], 0
    for c in sorted(cuts):
        groups.append(order[start: c + 1])
        start = c + 1
    groups.append(order[start:])
    return groups


def three_lines(xs: np.ndarray) -> list[np.ndarray]:
    """Defence / midfield / attack: 1-D K-Means with k=3, which for sorted 1-D data is
    an optimal split into 3 contiguous groups (minimum within-group variance)."""
    order = np.argsort(xs)
    v = xs[order]
    n = len(v)
    if n < 3:
        return [order]
    best, cut = np.inf, (1, 2)
    for i in range(1, n - 1):
        for j in range(i + 1, n):
            cost = sum(np.var(g) * len(g) for g in (v[:i], v[i:j], v[j:]))
            if cost < best:
                best, cut = cost, (i, j)
    i, j = cut
    return [order[:i], order[i:j], order[j:]]


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--dets", required=True)
    ap.add_argument("--out", default="dashboard")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    seq = load_sequence(args.seq)
    out = Path(args.out) / seq.name
    out.mkdir(parents=True, exist_ok=True)
    tr = np.loadtxt(args.tracks, delimiter=",", ndmin=2)[:, :6]
    dets = np.load(args.dets)

    # --- 1. which tracks are the ball? (vote by the class of the nearest detection)
    votes = defaultdict(list)
    for f, tid, x, y, w, h in tr:
        d = dets[dets[:, 0] == f]
        if len(d):
            votes[int(tid)].append(d[np.hypot(d[:, 1] - x, d[:, 2] - y).argmin(), 6])
    ball_ids = {t for t, v in votes.items() if np.mean(v) > 0.5}
    people = tr[~np.isin(tr[:, 1], list(ball_ids))]
    print(f"{len(np.unique(people[:, 1]))} person tracks, {len(ball_ids)} ball tracks")

    # --- 2. teams from jersey colour
    sample = {f: cv2.imread(str(seq.frame_path(f))) for f in range(1, seq.length + 1, 25)}
    colours = track_colours(sample, people)
    teams = cluster_teams(colours, k=3)
    kit = {}
    for t in (0, 1, -1):
        labs = [colours[i] for i in colours if teams[i] == t]
        if labs:
            lab = np.median(labs, axis=0).astype(np.uint8).reshape(1, 1, 3)
            hsv = cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2HSV).astype(int)
            hsv[..., 1] = np.clip(hsv[..., 1] * 1.4, 0, 255)  # brighter, more saturated for display
            hsv[..., 2] = np.maximum(hsv[..., 2], 225)
            b, g, r = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
            kit[t] = "#%02x%02x%02x" % (r, g, b)
    print("kit colours:", kit)

    # --- 3. pixels -> metres, with camera-pan compensation
    ab = fit_sequence(people, seq.length, seq.width, seq.height)
    dx = estimate_pan([seq.frame_path(f) for f in range(1, seq.length + 1)], people)
    hd = headings(dx, ab, seq.height)

    def ground(f, u, yb):
        X, Z = to_ground(np.asarray(u, float), np.asarray(yb, float), ab[f - 1], seq.width, seq.height)
        return world_coords(X, Z, hd[f - 1])

    pos = {}  # (frame, id) -> [X, Z]
    for tid in np.unique(people[:, 1]).astype(int):
        rows = people[people[:, 1] == tid]
        rows = rows[np.argsort(rows[:, 0])]
        X, Z = [], []
        for f, _, x, y, w, h in rows:
            gx, gz = ground(int(f), [x + w / 2], [y + h])
            X.append(gx[0]); Z.append(gz[0])
        X, Z = np.array(X), np.array(Z)
        k = min(9, len(X))  # smooth over ~0.4 s: box jitter becomes metres of noise
        ker = np.ones(k) / k
        if len(X) >= k:
            X = np.convolve(np.pad(X, k // 2, mode="edge"), ker, "valid")[: len(rows)]
            Z = np.convolve(np.pad(Z, k // 2, mode="edge"), ker, "valid")[: len(rows)]
        for (f, *_), gx, gz in zip(rows, X, Z):
            pos[(int(f), tid)] = [float(gx), float(gz)]

    ball = {}
    for f in range(1, seq.length + 1):
        d = dets[(dets[:, 0] == f) & (dets[:, 6] == 1) & (dets[:, 5] > 0.25)]
        if len(d):
            b = d[d[:, 5].argmax()]
            gx, gz = ground(f, [(b[1] + b[3]) / 2], [b[4]])
            ball[f] = {"u": float((b[1] + b[3]) / 2), "v": float((b[2] + b[4]) / 2), "X": float(gx[0]), "Z": float(gz[0])}

    # --- attacking direction: by the offside rule the deepest outfield player is
    # nearly always a defender, so the team that owns the leftmost player defends left.
    left_votes = defaultdict(int)
    for f in range(1, seq.length + 1):
        cand = [(pos[(f, t)][0], teams.get(t, -1)) for t in people[people[:, 0] == f][:, 1].astype(int)
                if teams.get(t, -1) in (0, 1) and (f, t) in pos]
        if len(cand) >= 6:
            left_votes[min(cand)[1]] += 1
    left_team = max(left_votes, key=left_votes.get) if left_votes else 0
    attack_dir = {left_team: 1, 1 - left_team: -1}  # +1: attacks towards +X

    # --- 4. per-frame tactics
    frames = []
    series = {t: defaultdict(list) for t in (0, 1)}
    poss_count = defaultdict(int)
    for f in range(1, seq.length + 1):
        ids = people[people[:, 0] == f][:, 1].astype(int)
        pl = []
        for t in ids:
            if (f, t) in pos:
                pl.append({"id": int(t), "team": int(teams.get(t, -1)), "X": round(pos[(f, t)][0], 2),
                           "Z": round(pos[(f, t)][1], 2)})
        fr = {"f": f, "players": pl, "ball": ball.get(f), "teams": {}}
        for t in (0, 1):
            P = np.array([[p["X"], p["Z"]] for p in pl if p["team"] == t])
            if len(P) < 3:
                for key in ("length", "width", "compact", "area"):
                    series[t][key].append(None)
                continue
            hull = convex_hull(P)
            c = P.mean(0)
            m = {"cx": round(float(c[0]), 2), "cz": round(float(c[1]), 2),
                 "length": round(float(np.ptp(P[:, 0])), 1), "width": round(float(np.ptp(P[:, 1])), 1),
                 "compact": round(float(np.mean(np.hypot(*(P - c).T))), 1), "area": round(polygon_area(hull)),
                 "hull": [[round(float(a), 2), round(float(b), 2)] for a, b in hull],
                 "lines": [[int(i) for i in g] for g in three_lines(P[:, 0] * attack_dir[t])], "n": len(P)}
            ids_t = [p["id"] for p in pl if p["team"] == t]
            m["lines"] = [[ids_t[i] for i in g] for g in m["lines"]]
            m["form_raw"] = "-".join(str(len(g)) for g in m["lines"])  # defence-midfield-attack
            fr["teams"][t] = m
            for key in ("length", "width", "compact", "area"):
                series[t][key].append(m[key])
        # possession: team of the player nearest the ball, if within 3 m
        fr["poss"] = None
        if f in ball and pl:
            dd = [(np.hypot(p["X"] - ball[f]["X"], p["Z"] - ball[f]["Z"]), p["team"]) for p in pl]
            dmin, tm = min(dd)
            if dmin < 3 and tm in (0, 1):
                fr["poss"] = tm
                poss_count[tm] += 1
        frames.append(fr)

    # live formation: most common per-frame shape over the last 2 s (stops flicker)
    from collections import Counter
    for t in (0, 1):
        hist = deque(maxlen=50)
        for fr in frames:
            m = fr["teams"].get(t)
            if m:
                hist.append(m["form_raw"])
                m["form"] = Counter(hist).most_common(1)[0][0]

    # --- 5. formation from average positions relative to the team's centre
    rel = defaultdict(list)
    for fr in frames:
        for t, m in fr["teams"].items():
            for p in fr["players"]:
                if p["team"] == t:
                    rel[p["id"]].append([(p["X"] - m["cx"]) * attack_dir[t], p["Z"] - m["cz"]])
    formation = {}
    for t in (0, 1):
        # broken tracks would count one player twice: keep the 10 longest-seen tracks
        cand = sorted((i for i, v in rel.items() if teams.get(i) == t and len(v) >= 75), key=lambda i: -len(rel[i]))[:10]
        avg = {i: np.mean(rel[i], 0) for i in cand}
        if len(avg) < 3:
            formation[t] = {"label": "n/a", "players": []}
            continue
        ids_t = list(avg)
        xs = np.array([avg[i][0] for i in ids_t])
        groups = three_lines(xs)
        formation[t] = {
            "label": "-".join(str(len(g)) for g in groups),
            "players": [{"id": int(i), "x": round(float(avg[i][0]), 2), "z": round(float(avg[i][1]), 2),
                         "line": int(li)} for li, g in enumerate(groups) for i in np.array(ids_t)[g]],
        }

    # --- player stats: distance covered and top speed from smoothed ground positions
    stats = []
    for tid in np.unique(people[:, 1]).astype(int):
        fs = sorted(f for (f, t) in pos if t == tid)
        if len(fs) < 50:
            continue
        P = np.array([pos[(f, tid)] for f in fs])
        steps = np.hypot(*np.diff(P, axis=0).T)[np.diff(fs) == 1]
        dist = float(steps.sum())
        stats.append({"id": int(tid), "team": int(teams.get(tid, -1)), "seconds": round(len(fs) / seq.fps, 1),
                      "distance": round(dist, 1), "avg_speed": round(dist / (len(fs) / seq.fps) * 3.6, 1)})
    stats.sort(key=lambda s: -s["distance"])

    total_poss = sum(poss_count.values())
    data = {
        "clip": seq.name, "label": args.label, "fps": seq.fps, "frames": frames, "kit": kit,
        "left_team": left_team, "attack_dir": attack_dir, "formation": formation, "stats": stats,
        "possession": {t: round(100 * poss_count[t] / total_poss, 1) if total_poss else None for t in (0, 1)},
        "series": series,
    }
    (out / "data.js").write_text("window.DASH = window.DASH || {}; window.DASH[%s] = %s;\n"
                                 % (json.dumps(seq.name), json.dumps(data, separators=(",", ":"))))

    # --- annotated video (H.264 via ffmpeg so browsers can play it)
    import imageio_ffmpeg

    W, H = 1280, 720
    proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                             "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS_OUT), "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "veryfast",
                             "-movflags", "+faststart", str(out / "video.mp4")], stdin=subprocess.PIPE)
    hexbgr = {t: tuple(int(c[i:i + 2], 16) for i in (5, 3, 1)) for t, c in kit.items()}
    trails = defaultdict(lambda: deque(maxlen=15))
    s = W / seq.width
    for f in range(1, seq.length + 1):
        img = cv2.resize(cv2.imread(str(seq.frame_path(f))), (W, H))
        for _, tid, x, y, w, h in tr[tr[:, 0] == f]:
            tid = int(tid)
            if tid in ball_ids:
                continue
            col = hexbgr.get(teams.get(tid, -1), (200, 200, 200))
            foot = (int((x + w / 2) * s), int((y + h) * s))
            trails[tid].append(foot)
            pts = list(trails[tid])
            for a, b in zip(pts, pts[1:]):
                cv2.line(img, a, b, col, 2, cv2.LINE_AA)
            cv2.ellipse(img, foot, (max(int(w * s * 0.6), 6), max(int(w * s * 0.2), 3)), 0, -45, 235, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.ellipse(img, foot, (max(int(w * s * 0.6), 6), max(int(w * s * 0.2), 3)), 0, -45, 235, col, 2, cv2.LINE_AA)
            cv2.putText(img, str(tid), (foot[0] - 8, foot[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, str(tid), (foot[0] - 8, foot[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        if f in ball:
            cv2.circle(img, (int(ball[f]["u"] * s), int(ball[f]["v"] * s)), 10, (0, 215, 255), 2, cv2.LINE_AA)
        if f == 1:
            cv2.imwrite(str(out / "poster.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"formation: team0 {formation[0]['label']}, team1 {formation[1]['label']}; possession {data['possession']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
