# AI Tactical Analyst: multi-object tracking from broadcast football video

Turns a normal TV broadcast of a football match into **tactics**. It finds every player
and the ball, follows each one with a stable ID, works out the teams from shirt colours,
converts pixels into metres on the pitch, and shows live formations, team shape and
possession on an interactive dashboard.

![Tactical dashboard](docs/dashboard.png)

> Status: the full pipeline works end to end. The detector is still being fine-tuned
> (CPU-only machine), and the tracker benchmark below is being filled in as runs finish.

## What it does

```
broadcast frames ─► YOLOv8 detector ─► tracker (ByteTrack / BoT-SORT / OC-SORT / ...) ─► tracks with IDs
                                                                                  │
          ┌──────────────────────────────┬────────────────────────────────────────┤
          ▼                              ▼                                        ▼
  team from jersey colour      pixels ─► metres on the pitch            jersey-number OCR
  (torso colour, CIELAB,       (player height vs. image row gives        (EasyOCR + voting)
   own K-Means, k=3)            scale; optical flow undoes camera pan)
          └──────────────────────────────┴────────────────────────────────────────┘
                                         ▼
          live formation (e.g. 4-4-2) · team width / length / compactness · convex hull
          possession · average-position map · per-player distance  ─►  dashboard
```

## The dashboard

`dashboard/index.html` (plain HTML, CSS and JavaScript, no framework):

- **Broadcast video** with team-coloured rings, track IDs and motion trails.
- **Tactical board**, a top-down view in metres that follows play. It shows each team's
  **live formation** (defence-midfield-attack, smoothed over 2 s), team shape (convex hull),
  the ball, and each team's attacking direction.
- **Possession** for the whole clip and the last 5 s (team of the player nearest the ball).
- **Team shape over time**: width, length, compactness and area.
- **Average positions**: each player's average spot relative to the team, the classic TV formation graphic.
- **Player table**: time on screen, distance and average speed, with players currently in view highlighted.

Build it for any clip:

```bash
python scripts/build_dashboard.py --seq data/SoccerNet/tracking/test/SNMOT-116 \
    --tracks results/tracking/<detector>__<tracker>/data/SNMOT-116.txt \
    --dets results/dets/<detector>/SNMOT-116.npy
# then open dashboard/index.html?clip=SNMOT-116
```

## Results so far

| Component | Result | How it was measured |
|---|---|---|
| Team assignment from jersey colour | **99.1%** of 210 player tracks correct | 10 test clips vs. SoccerNet team labels, no labels used to cluster |
| Detector fine-tuning (YOLOv8n, 960 px) | mAP50 **0.51 → 0.54** after 2 of 15 epochs (in progress) | 180 frames from 6 held-out games |
| Tracker benchmark (HOTA / MOTA / IDF1 / ID switches) | running | official TrackEval code on SoccerNet test clips |
| Test suite | **15 tests passing** | `python -m pytest -q` |

## Dataset

[SoccerNet-Tracking](https://github.com/SoccerNet/sn-tracking): 30-second broadcast clips,
1920×1080 at 25 fps, with a box and ID for every player, referee and the ball in every frame,
plus team labels and jersey numbers. 57 training clips and 49 test clips.

## Run it

```bash
python -m venv .venv && .venv\Scripts\activate         # Python 3.12
pip install -r requirements.txt
git clone https://github.com/JonathonLuiten/TrackEval third_party/TrackEval

python scripts/download_data.py                        # SoccerNet-Tracking (~18 GB), then unzip
python scripts/prepare_yolo.py                         # MOT labels -> YOLO format, split by game
python scripts/train_detector.py                       # fine-tune YOLOv8n
python scripts/eval_detector.py                        # AP50 / AP50-95: COCO model vs fine-tuned
python scripts/run_tracking.py                         # detect once, run every tracker
python scripts/eval_tracking.py                        # HOTA, MOTA, IDF1 with TrackEval
python scripts/eval_team.py                            # team-assignment accuracy
python -m pytest -q                                    # tests
```

## Project layout

```
src/sntrack/
  data.py        SoccerNet sequence reader (MOT format + roles, teams, jersey numbers)
  trackers.py    one factory for six trackers (BoxMOT)
  team.py        torso colour + K-Means (written from scratch in NumPy)
  pitch.py       pixels -> metres: ground-plane fit, camera-pan compensation
  jersey.py      jersey-number OCR with confidence-weighted voting
scripts/         every step above, plus visualize.py and build_dashboard.py
dashboard/       the interactive dashboard
tests/           unit + end-to-end tests
CONCEPTS.md      revision guide: every concept used, with interview questions
```

## Design choices

- **Fair tracker comparison**: detections are computed once and cached, so every tracker
  sees exactly the same boxes.
- **No data leakage**: validation frames come from whole games the detector never trained on.
- **Pitch coordinates without calibration**: on flat ground a person's pixel height grows
  linearly with how low their feet are in the image. Fitting that line on each frame's
  players gives a metres-per-pixel scale, and background optical flow removes the camera pan.
- **Attacking direction** from the offside rule: the deepest outfield player is almost always
  a defender, so the team that owns the leftmost player defends the left goal.

## Limitations

- Broadcast video never shows all 22 players, so live formations count **players in view**.
- Positions come from a single camera: good for team shape, too noisy for exact speeds.
- Motion-only trackers swap IDs when same-kit players cross. Appearance (ReID) and
  jersey numbers are the fixes being evaluated.
- CPU-only training: a small model and 1 frame per second from each clip.

## Next steps

Tracklet stitching with jersey numbers and appearance; pitch-line keypoints for a full
homography; a dedicated ball detector; exporting the detector to ONNX/TFLite for edge devices.
