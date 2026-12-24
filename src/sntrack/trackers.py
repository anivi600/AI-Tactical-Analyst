"""Tracker factory.

All trackers follow "tracking by detection": a detector gives boxes in each frame,
and the tracker links boxes across frames into tracks with stable IDs.

  bytetrack       motion only (Kalman filter + IoU), also uses low-confidence boxes
  ocsort          motion only, "observation-centric" Kalman fixes for occlusions
  botsort_noreid  ByteTrack-style + camera-motion compensation, no appearance
  botsort         same + appearance (ReID embeddings from OSNet)
  deepocsort      OC-SORT + appearance + camera-motion compensation
  strongsort      DeepSORT successor: appearance-first matching + motion
"""
from __future__ import annotations

import boxmot

REID_MODEL = "osnet-x0-25-msmt17"  # small OSNet trained for person re-identification

TRACKERS = ["bytetrack", "ocsort", "botsort_noreid", "botsort", "deepocsort", "strongsort"]


def _reid():
    return boxmot.ReIDConfig(REID_MODEL, device="cpu")


def build_tracker(name: str):
    # Football: 25 fps, frequent occlusions -> keep lost tracks alive ~2 s (50 frames)
    common = dict(max_age=50)
    if name == "bytetrack":
        return boxmot.ByteTrack(boxmot.ByteTrackConfig(track_thresh=0.5, max_lost_frames=50, **common))
    if name == "ocsort":
        return boxmot.OcSort(boxmot.OcSortConfig(det_thresh=0.4, use_byte=True, **common))
    if name == "botsort_noreid":
        return boxmot.BotSort(boxmot.BotSortConfig(use_embeddings=False, max_lost_frames=50, **common))
    if name == "botsort":
        return boxmot.BotSort(boxmot.BotSortConfig(max_lost_frames=50, **common), reid=_reid())
    if name == "deepocsort":
        return boxmot.DeepOcSort(boxmot.DeepOcSortConfig(det_thresh=0.4, **common), reid=_reid())
    if name == "strongsort":
        return boxmot.StrongSort(boxmot.StrongSortConfig(min_conf=0.4, **common), reid=_reid())
    raise ValueError(f"unknown tracker {name!r}; choose from {TRACKERS}")
