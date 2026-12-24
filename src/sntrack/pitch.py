"""From image pixels to metres on the pitch, with no camera calibration.

Key fact (single-view geometry, "objects in perspective"): for a camera looking at a
flat ground plane, an upright object's height in pixels grows linearly with how far
down the image its feet are:

    h_pixels = a * y_foot + b

The line hits zero at the horizon (y0 = -b/a), and a = H_person / H_camera. Every
frame shows 10-20 players of roughly known height (~1.8 m), so we fit a and b per
frame. Then, at any image row, a 1.8 m person is h(y) pixels tall, so one pixel there
is 1.8 / h(y) metres. That gives

    X (sideways, metres) = (u - cx) * 1.8 / h(y)          exact under the model
    Z (depth,    metres) = f * 1.8 / h(y)                  needs the focal length f

f cannot be measured from one view, so we use a typical broadcast camera tilt
(TAN_TILT) to fix it. X is the axis that matters most: the main camera films from the
side, so image left-right is roughly the pitch's long axis, the direction along which
defence, midfield and attack lines are spread.

Coordinates are relative to the camera, which pans, so we analyse team shape
(positions relative to each other), which does not depend on where the camera points.
"""
from __future__ import annotations

import numpy as np

PERSON_H = 1.8      # metres, average player height
TAN_TILT = 0.3      # typical tilt of the main broadcast camera (~17 degrees)


def fit_ground(y_foot: np.ndarray, h: np.ndarray, iters: int = 5) -> tuple[float, float] | None:
    """Robust line fit h = a*y + b, down-weighting outliers (crouching or cut-off players)."""
    if len(h) < 4:
        return None
    w = np.ones_like(h)
    a = b = 0.0
    for _ in range(iters):  # iteratively reweighted least squares, Huber weights
        A = np.stack([y_foot, np.ones_like(y_foot)], 1) * w[:, None]
        sol, *_ = np.linalg.lstsq(A, h * w, rcond=None)
        a, b = sol
        r = np.abs(h - (a * y_foot + b))
        k = 1.5 * (np.median(r) + 1e-6)
        w = np.minimum(1.0, k / np.maximum(r, 1e-9))
    if a <= 0:  # nearer players must look taller; otherwise the fit is meaningless
        return None
    return float(a), float(b)


def smooth_series(vals: list[tuple[float, float] | None], win: int = 25) -> np.ndarray:
    """Fill missing per-frame fits and median-smooth over ~1 s (zoom changes slowly)."""
    n = len(vals)
    arr = np.full((n, 2), np.nan)
    for i, v in enumerate(vals):
        if v is not None:
            arr[i] = v
    for j in range(2):
        col = arr[:, j]
        ok = ~np.isnan(col)
        if not ok.any():
            raise ValueError("no frame had enough players to fit the ground plane")
        col[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), col[ok])
        half = win // 2
        arr[:, j] = [np.median(col[max(0, i - half): i + half + 1]) for i in range(n)]
    return arr


def fit_sequence(tracks: np.ndarray, n_frames: int, img_w: int, img_h: int) -> np.ndarray:
    """tracks: (N, 6) frame,id,x,y,w,h of people.  Returns (n_frames, 2) [a, b] per frame."""
    fits = []
    for f in range(1, n_frames + 1):
        r = tracks[tracks[:, 0] == f]
        # skip boxes cut off by the image edge: their height is wrong
        ok = (r[:, 3] > 2) & (r[:, 3] + r[:, 5] < img_h - 2) & (r[:, 2] > 2) & (r[:, 2] + r[:, 4] < img_w - 2)
        r = r[ok]
        fits.append(fit_ground(r[:, 3] + r[:, 5], r[:, 5]))
    return smooth_series(fits)


def to_ground(u: np.ndarray, y_foot: np.ndarray, ab: tuple[float, float], img_w: int, img_h: int):
    """Image foot points -> (X, Z) metres, camera-relative."""
    a, b = ab
    h_ref = np.maximum(a * y_foot + b, 1.0)  # pixel height of a 1.8 m person at this row
    m_per_px = PERSON_H / h_ref
    y0 = -b / a                               # horizon row
    f = (img_h / 2 - y0) / TAN_TILT           # focal length implied by the tilt prior
    X = (u - img_w / 2) * m_per_px
    Z = f * m_per_px
    return X, Z


def estimate_pan(frame_paths: list, tracks: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """Horizontal image shift (pixels, full resolution) of the background between frames.

    Camera-motion compensation: track corner features with Lucas-Kanade optical flow,
    ignoring points on players (they move by themselves), and take the median shift.
    Returns dx[i] = background shift from frame i to frame i+1 (dx[0] = 0).
    """
    import cv2

    dx = np.zeros(len(frame_paths))
    prev = None
    for i, p in enumerate(frame_paths):
        g = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=scale, fy=scale)
        if prev is not None:
            mask = np.full(prev.shape, 255, np.uint8)
            for _, _, x, y, w, h in tracks[tracks[:, 0] == i]:  # frame numbers are 1-based: i == previous frame
                x1, y1 = int((x - 0.2 * w) * scale), int((y - 0.1 * h) * scale)
                cv2.rectangle(mask, (x1, y1), (int((x + 1.2 * w) * scale), int((y + 1.1 * h) * scale)), 0, -1)
            pts = cv2.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.01, minDistance=8, mask=mask)
            if pts is not None and len(pts) >= 8:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None)
                good = st.reshape(-1) == 1
                if good.sum() >= 8:
                    dx[i] = np.median((nxt - pts).reshape(-1, 2)[good, 0]) / scale
        prev = g
    return dx


def world_coords(X: np.ndarray, Z: np.ndarray, heading: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate camera-relative ground points by the camera's accumulated pan angle."""
    R = np.hypot(X, Z)
    ang = np.arctan2(X, Z) + heading
    return R * np.sin(ang), R * np.cos(ang)


def headings(dx: np.ndarray, ab: np.ndarray, img_h: int) -> np.ndarray:
    """Accumulate pan angle: a background shift of dx pixels means the camera turned by -dx/f."""
    y0 = -ab[:, 1] / ab[:, 0]
    f = (img_h / 2 - y0) / TAN_TILT
    return np.cumsum(-dx / f)
