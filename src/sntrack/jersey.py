"""Read jersey numbers with OCR and vote over a track's frames.

A number is the one identity cue that is unique within a team: two teammates have the
same kit but never the same number. It is also hard to read: at broadcast resolution
the digits are ~10-30 px tall, often turned away, blurred or hidden. So we read many
crops per track and only trust a number that wins clearly (confidence-weighted votes).
"""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

_reader = None


def reader():
    global _reader
    if _reader is None:
        import easyocr  # CRNN text recogniser + CRAFT text detector, CPU is fine for crops

        _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _reader


def read_number(img: np.ndarray, box: tuple[float, float, float, float], min_h: int = 60) -> tuple[int, float] | None:
    """OCR the torso of one player box. Returns (number, confidence) or None."""
    x1, y1, x2, y2 = box
    h, w = y2 - y1, x2 - x1
    if h < min_h:  # too small to read: don't waste time
        return None
    H, W = img.shape[:2]
    cx1, cx2 = int(max(0, x1)), int(min(W, x2))
    cy1, cy2 = int(max(0, y1 + 0.1 * h)), int(min(H, y1 + 0.6 * h))
    if cx2 - cx1 < 8 or cy2 - cy1 < 8:
        return None
    crop = cv2.resize(img[cy1:cy2, cx1:cx2], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    best = None
    for _, text, conf in reader().readtext(crop, allowlist="0123456789", detail=1):
        if text.isdigit() and 1 <= int(text) <= 99 and len(text) <= 2:
            if best is None or conf > best[1]:
                best = (int(text), float(conf))
    return best


def vote(reads: list[tuple[int, float]], min_conf: float = 0.4, min_share: float = 0.6, min_votes: float = 0.8):
    """Confidence-weighted vote. Returns (number, share of the vote) or None if unclear."""
    score = defaultdict(float)
    for n, c in reads:
        if c >= min_conf:
            score[n] += c
    if not score:
        return None
    n, s = max(score.items(), key=lambda kv: kv[1])
    share = s / sum(score.values())
    if share < min_share or s < min_votes:
        return None
    return n, share


def track_numbers(frame_paths: dict, tracks: np.ndarray, per_track: int = 12) -> dict[int, list]:
    """tracks (N,6) frame,id,x,y,w,h -> id -> list of (frame, number, conf) reads.
    Picks the tallest (closest to camera) boxes of each track, spread over time."""
    out = {}
    cache: dict[int, np.ndarray] = {}
    for tid in np.unique(tracks[:, 1]).astype(int):
        rows = tracks[tracks[:, 1] == tid]
        rows = rows[rows[:, 5] >= 60]
        if len(rows) == 0:
            out[tid] = []
            continue
        # tallest boxes first, but spread out: take the best one per time slice
        slices = np.array_split(rows[np.argsort(rows[:, 0])], min(per_track, len(rows)))
        picks = [s[np.argmax(s[:, 5])] for s in slices if len(s)]
        reads = []
        for f, _, x, y, w, h in picks:
            f = int(f)
            if f not in cache:
                if len(cache) > 64:
                    cache.clear()
                cache[f] = cv2.imread(str(frame_paths[f]))
            r = read_number(cache[f], (x, y, x + w, y + h))
            if r:
                reads.append((f, *r))
        out[tid] = reads
    return out
