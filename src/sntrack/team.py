"""Assign tracked players to teams by jersey colour, with no labels (unsupervised).

For each track we:
  1. crop the torso (the middle of the box, where the shirt is),
  2. drop pitch-green pixels and very dark pixels (shadows, hair),
  3. average the remaining pixels in CIELAB colour space (distances there match
     how different colours look to people better than RGB),
  4. take the median over several frames, so one bad crop does not decide.

Then K-Means groups the track colours. We use k=3 so referees and goalkeepers,
whose kits differ from both teams, can fall into their own cluster; the two
largest clusters are the two teams.
"""
from __future__ import annotations

import cv2
import numpy as np


def torso_colour(img: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    h, w = y2 - y1, x2 - x1
    tx1, tx2 = int(x1 + 0.2 * w), int(x2 - 0.2 * w)
    ty1, ty2 = int(y1 + 0.15 * h), int(y1 + 0.5 * h)
    H, W = img.shape[:2]
    tx1, ty1, tx2, ty2 = max(tx1, 0), max(ty1, 0), min(tx2, W), min(ty2, H)
    if tx2 - tx1 < 3 or ty2 - ty1 < 3:
        return None
    crop = img[ty1:ty2, tx1:tx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] > 35) & (hsv[..., 0] < 85) & (hsv[..., 1] > 50)
    dark = hsv[..., 2] < 40
    keep = ~(green | dark)
    if keep.sum() < 10:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)[keep.reshape(-1)]
    return lab.mean(axis=0)


def track_colours(frames: dict[int, np.ndarray], tracks: np.ndarray, samples: int = 8) -> dict[int, np.ndarray]:
    """tracks: (N, 6) rows frame, id, x, y, w, h.  frames: frame number -> BGR image."""
    out = {}
    for tid in np.unique(tracks[:, 1]).astype(int):
        rows = tracks[(tracks[:, 1] == tid) & np.isin(tracks[:, 0], list(frames))]
        if len(rows) == 0:
            continue
        pick = rows[np.linspace(0, len(rows) - 1, min(samples, len(rows))).astype(int)]
        cols = []
        for f, _, x, y, w, h in pick:
            c = torso_colour(frames[int(f)], (x, y, x + w, y + h))
            if c is not None:
                cols.append(c)
        if cols:
            out[tid] = np.median(cols, axis=0)
    return out


def kmeans(X: np.ndarray, k: int, n_init: int = 10, iters: int = 100, seed: int = 0) -> np.ndarray:
    """Plain K-Means (Lloyd's algorithm) with k-means++ starts; returns a label per row.

    Repeat: assign each point to its nearest centre, move each centre to the mean of
    its points. Run from several starts and keep the one with the lowest total
    squared distance (inertia), because K-Means can get stuck in a poor solution.
    """
    rng = np.random.default_rng(seed)
    best_labels, best_inertia = None, np.inf
    for _ in range(n_init):
        # k-means++: spread the initial centres out
        centres = [X[rng.integers(len(X))]]
        for _ in range(1, k):
            d2 = np.min(((X[:, None] - np.array(centres)[None]) ** 2).sum(-1), axis=1)
            centres.append(X[rng.choice(len(X), p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(len(X))])
        centres = np.array(centres, dtype=float)
        for _ in range(iters):
            labels = ((X[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
            new = np.array([X[labels == j].mean(0) if np.any(labels == j) else centres[j] for j in range(k)])
            if np.allclose(new, centres):
                break
            centres = new
        inertia = ((X - centres[labels]) ** 2).sum()
        if inertia < best_inertia:
            best_labels, best_inertia = labels, inertia
    return best_labels


def cluster_teams(colours: dict[int, np.ndarray], k: int = 3, seed: int = 0) -> dict[int, int]:
    """Return track id -> 0 / 1 (team) or -1 (other: referee, goalkeeper...)."""
    ids = list(colours)
    if len(ids) < 2:
        return {i: 0 for i in ids}
    X = np.stack([colours[i] for i in ids])
    k = min(k, len(ids))
    labels = kmeans(X, k, seed=seed)
    sizes = np.bincount(labels, minlength=k)
    biggest = list(np.argsort(-sizes)[:2])
    return {i: (biggest.index(lbl) if lbl in biggest else -1) for i, lbl in zip(ids, labels)}
