# Concepts used in this project: a revision guide

Read this top to bottom once, then use the "Interview questions" under each section to
test yourself. Everything here is used somewhere in the code; the file is named next
to each idea so you can look at the real implementation.

---

## 1. The problem: multi-object tracking (MOT)

**Goal:** in a video, find every player (and the ball) in every frame, and give each
one an ID that stays the same for as long as they are visible.

Two separate jobs:
- **Detection** answers *"where are the objects in this frame?"* (boxes).
- **Association** answers *"which box in this frame is the same object as which box
  in the last frame?"* (IDs).

**Tracking by detection** is the standard approach: run a detector on every frame,
then a tracker links the boxes over time. This project does exactly that.

Why football is hard: players in the same kit look almost identical, they bunch up
and hide each other (occlusion), the camera pans and zooms, and the ball is tiny and fast.

**Interview questions**
- What is the difference between detection and tracking?
- Why can't you just run a detector on every frame and stop there?
- What makes football harder to track than pedestrians on a street?

---

## 2. The dataset: SoccerNet-Tracking  (`src/sntrack/data.py`)

- 30-second clips from real broadcast games, 25 frames per second, so 750 frames per clip, at 1920×1080.
- 57 training clips and 49 test clips.
- Every player, referee and the ball has a box and an ID in every frame.
- `gameinfo.ini` says what each ID is: "player team left", "goalkeeper team right",
  "referee", "ball", plus the jersey number.

**MOTChallenge format** (one line per box per frame):
`frame, id, x, y, width, height, confidence, -1, -1, -1`, where (x, y) is the top-left corner.

**Interview questions**
- What does one line of a MOT ground-truth file contain?
- How many frames does a 30 s clip at 25 fps have?

---

## 3. Preparing data for YOLO  (`scripts/prepare_yolo.py`)

- **YOLO label format:** `class cx cy w h`, where (cx, cy) is the box centre and
  everything is divided by the image width or height (normalised to 0–1), so labels
  don't depend on image size.
- **Frame sampling (stride 25 = 1 frame per second):** neighbouring frames are almost
  identical, so using every frame mostly repeats the same information and slows training.
- **Splitting by sequence, not by frame:** validation clips are whole games the model
  never saw. If you split randomly by frame, near-identical frames from the same clip
  end up in both train and validation, and the score looks better than it really is.
  This is called **data leakage**.
- Two classes: `person` (players, goalkeepers, referees) and `ball`.

**Interview questions**
- Why normalise box coordinates?
- What is data leakage, and how did you avoid it?
- Why not train on all 750 frames of every clip?

---

## 4. Object detection with YOLO  (`scripts/train_detector.py`)

- **YOLO ("You Only Look Once")** is a *one-stage* detector: a single pass of the
  network predicts boxes and classes for the whole image at once, which makes it fast.
  (Two-stage detectors like Faster R-CNN first propose regions, then classify them.)
- **Structure:** a *backbone* extracts features, a *neck* combines features at
  several scales (so it can see both big and small objects), and a *head* predicts boxes.
- **YOLOv8** is *anchor-free*: it predicts box centres and sizes directly instead of
  adjusting pre-set "anchor" boxes.
- **Confidence score:** how sure the model is that a box contains an object.
- **IoU (Intersection over Union):** overlap of two boxes divided by their combined
  area. 1 = identical boxes, 0 = no overlap. Used everywhere in this project.
- **NMS (Non-Maximum Suppression):** the network predicts many overlapping boxes for
  one object; NMS keeps the highest-scoring box and removes others that overlap it
  above an IoU threshold.

**Interview questions**
- What is IoU? Calculate it for two simple boxes.
- What does NMS do, and what happens if its IoU threshold is too low?
- One-stage vs two-stage detectors: what's the trade-off?

---

## 5. Transfer learning and fine-tuning

- We start from a YOLOv8 model **pretrained on COCO** (a dataset of 80 everyday object
  classes, including "person" and "sports ball").
- **Transfer learning:** reuse what the model already learned (edges, shapes, what people
  look like) and only adapt it to the new task, instead of training from scratch.
  Needs far less data and time.
- **Fine-tuning:** continue training the pretrained model on our football frames, so it
  learns the broadcast view: small distant players, motion blur, the green pitch, and
  a proper "ball" class.
- To compare fairly, the off-the-shelf COCO model's "person" and "sports ball" classes
  are mapped to our two classes (`COCO_MAP` in the scripts).

**Interview questions**
- What is transfer learning, and why does it help when you have little data?
- How did you compare a COCO model with your fine-tuned model if their classes differ?

---

## 6. Training details

- **Epoch:** one pass over the whole training set. **Batch:** images processed together
  before one weight update.
- **Image size 960 px:** the ball is only a few pixels wide; at a smaller input size it
  would almost disappear. Bigger input = better small-object detection, but slower.
- **Augmentation** (creating varied training images from existing ones):
  - *horizontal flip:* a football pitch looks the same mirrored;
  - *mosaic:* stitch 4 images into one, so each training image has more objects in more contexts;
  - *close_mosaic:* turn mosaic off for the last epochs so the model finishes on realistic images.
- **Early stopping (`patience`):** stop if validation accuracy hasn't improved for N epochs,
  to save time and avoid overfitting.
- **Overfitting:** the model memorises training images and does worse on new ones.
  Watching the validation score catches it.
- **Losses in YOLOv8:** box loss (how far the predicted box is from the true one, using
  CIoU and DFL), classification loss (is it a person or a ball?).

**Interview questions**
- Why did you train at 960 px instead of the default 640?
- What is mosaic augmentation for?
- What is overfitting, and how do you notice it?

---

## 7. Detection metrics  (`scripts/eval_detector.py`)

- **True positive (TP):** a predicted box that matches a real object (IoU ≥ threshold).
  **False positive (FP):** a predicted box with no real object. **False negative (FN):** a missed object.
- **Precision** = TP / (TP + FP): of the boxes I predicted, how many were right?
- **Recall** = TP / (TP + FN): of the real objects, how many did I find?
- **Precision–recall curve:** sort predictions by confidence and lower the threshold
  step by step; precision usually falls as recall rises.
- **AP (Average Precision):** area under the precision–recall curve, for one class.
- **AP50:** AP when a match needs IoU ≥ 0.5. **AP50-95:** AP averaged over IoU thresholds
  0.5, 0.55, …, 0.95 (the COCO metric), which also rewards tight boxes.
- **mAP:** the mean of AP over classes.
- I wrote the AP computation myself (`average_precision`, greedy matching per IoU threshold).

**Interview questions**
- Define precision and recall. Which matters more for tracking, and why?
- What is the difference between AP50 and AP50-95?
- Why is the ball's AP much lower than the person AP?

---

## 8. The Kalman filter (motion model)

Used inside every tracker to predict where each object will be in the next frame.

- **State:** box position and size, plus their velocities.
- **Constant-velocity assumption:** between two frames (1/25 s) objects move roughly in a straight line at constant speed.
- **Two steps every frame:**
  1. *Predict:* move each track forward using its velocity; uncertainty grows.
  2. *Update:* when a matching detection arrives, blend prediction and measurement,
     weighted by how uncertain each one is; uncertainty shrinks.
- If an object is hidden for a few frames, the tracker keeps predicting its position,
  so it can be matched again when it reappears.

**Interview questions**
- What are the predict and update steps of a Kalman filter?
- Why is a constant-velocity model reasonable at 25 fps?
- What happens to a track's uncertainty while the object is hidden?

---

## 9. Data association: matching detections to tracks

- Build a **cost matrix**: rows = existing tracks (at their predicted positions),
  columns = new detections, value = cost of matching them (e.g. 1 − IoU, or appearance distance).
- **Hungarian algorithm (linear assignment):** finds the one-to-one matching with the
  lowest total cost. (Implemented by the `lap` library.)
- **Gating / thresholds:** pairs that are too far apart are never matched, even if
  the algorithm would otherwise pair them.
- Unmatched detections start new tracks; unmatched tracks are marked lost.

**Interview questions**
- What does the Hungarian algorithm solve?
- What goes into the cost matrix in IoU-based tracking?

---

## 10. Track life cycle

- **Tentative → confirmed:** a new track must be matched for `min_hits` frames in a row
  before it's reported, so one-off false detections don't create IDs.
- **Lost:** an unmatched track is kept (and predicted) for up to `max_age` frames.
  I set this to 50 frames (2 s) because football occlusions are long.
- **Removed:** after `max_age` frames unseen, the track is deleted.
- An **ID switch** happens when one real player ends up with a different ID, or two players swap IDs.

**Interview questions**
- What are min_hits and max_age, and what happens if you set them too high or too low?

---

## 11. The trackers compared  (`src/sntrack/trackers.py`)

| Tracker | Main idea |
|---|---|
| **SORT** (the ancestor) | Kalman filter + IoU + Hungarian. Simple and fast. |
| **DeepSORT** | adds appearance features (ReID) so IDs survive occlusions |
| **ByteTrack** | also uses *low-confidence* detections in a second matching round; partly hidden players often get low scores, and throwing them away breaks tracks |
| **OC-SORT** | "observation-centric": when a lost object reappears, it corrects the Kalman filter using real observations instead of trusting drifted predictions; better for non-linear motion |
| **BoT-SORT** | ByteTrack + **camera-motion compensation** + optional ReID fused with IoU |
| **Deep OC-SORT** | OC-SORT + appearance + camera-motion compensation |
| **StrongSORT** | modernised DeepSORT: better appearance model, averaged (EMA) appearance features, camera-motion compensation |

I also ran **BoT-SORT with and without ReID** to measure what appearance actually adds on football.

**Interview questions**
- What is ByteTrack's key idea?
- Why might ReID help less in football than on a street?
- Which tracker won, and why do you think it did? (see README results)

---

## 12. Camera-motion compensation (CMC)

- Broadcast cameras pan and zoom. The Kalman filter assumes a still camera, so when the
  camera moves, every predicted box is off.
- CMC estimates how the *background* moved between frames (sparse optical flow on
  background points, or ECC image alignment), turns that into a transform, and moves
  all predictions by the same amount before matching.

**Interview questions**
- Why does a panning camera break a plain Kalman filter tracker?
- How can you estimate camera motion from the video itself?

---

## 13. Re-identification (ReID) and embeddings

- A **ReID model** turns a crop of a person into a vector (an **embedding**), such that
  crops of the same person are close together and different people are far apart.
- **OSNet** is a small CNN designed for person ReID; I use `osnet_x0_25` trained on the
  **MSMT17** dataset, because it's small enough for a CPU.
- Similarity is measured by **cosine distance** between embeddings.
- Trackers keep an **exponential moving average (EMA)** of each track's embedding, so one
  blurry crop doesn't overwrite the track's appearance.
- **Football caveat:** teammates wear identical kits, so appearance alone can't tell
  them apart; motion still matters most.

**Interview questions**
- What is an embedding? What does "cosine distance" measure?
- Why average a track's embeddings over time?

---

## 14. Tracking metrics  (`scripts/eval_tracking.py`, TrackEval)

- **MOTA** = 1 − (FN + FP + IDSW) / (number of ground-truth boxes).
  Dominated by detection errors; barely notices ID problems.
- **IDF1:** the F1 score of correctly identified boxes. It matches whole predicted tracks
  to whole real tracks, so it measures *how consistently IDs are kept*.
- **HOTA** = √(DetA × AssA):
  - **DetA** (detection accuracy): how well objects are found;
  - **AssA** (association accuracy): how well IDs are kept;
  - HOTA balances both, so it's now the main metric for MOT benchmarks, including SoccerNet.
- **IDSW:** number of ID switches.
- **TrackEval** is the official evaluation code used by MOTChallenge and SoccerNet;
  I used it instead of writing my own, so the numbers are comparable to published ones.
- **Fair benchmarking:** detections are computed once and cached, so every tracker gets
  exactly the same boxes. Differences in scores then come only from the tracker.

**Interview questions**
- What does HOTA combine, and why is it preferred over MOTA?
- A tracker has high MOTA but low IDF1. What does that tell you?
- Why did you cache detections before comparing trackers?

---

## 15. Team assignment by jersey colour  (`src/sntrack/team.py`, `scripts/eval_team.py`)

- **Torso crop:** the middle of the box (from 15% to 50% of its height) is mostly shirt.
- **Masking:** remove green pitch pixels and dark pixels (shadows, hair) using
  **HSV** colour space, where "green" is a simple range of the Hue channel.
- **CIELAB colour space:** distances in LAB match how different colours *look* to people,
  so averaging and clustering colours there works better than in RGB.
- **Median over several frames:** robust to a few bad crops (a median ignores outliers; a mean doesn't).
- **K-Means clustering** (unsupervised, no labels): pick k centres, assign each point to the
  nearest centre, move each centre to the mean of its points, repeat until stable.
  - **k-means++** starts with centres spread apart, which gives better results.
  - **Multiple restarts (`n_init`)**, keeping the run with the lowest **inertia**
    (total squared distance to centres), because K-Means can get stuck.
  - I implemented K-Means myself in NumPy.
- **k = 3:** an extra cluster can absorb referees and goalkeepers, whose kits differ.
  On my test clips k = 2 and k = 3 gave the same accuracy.
- **Evaluating clusters:** cluster numbers are arbitrary ("0" might be left or right),
  so I score both possible mappings and keep the better one.

**Interview questions**
- Why use LAB instead of RGB for colour clustering?
- Explain the K-Means algorithm step by step. What is k-means++?
- Why did you take the median and not the mean?
- How do you measure accuracy for clustering when cluster labels are arbitrary?

---

## 16. Engineering choices

- **Virtual environment (`.venv`)** with Python 3.12, so the project's packages don't clash with other projects.
- **CPU-only constraints:** no NVIDIA GPU, so I used the smallest YOLOv8 model (`n`),
  sampled 1 frame per second for training, and evaluated on a subset of test clips.
- **Caching** expensive steps (detections) to disk.
- **Reproducibility:** fixed random seeds; every result comes from a script in `scripts/`.

**Interview questions**
- What would you change if you had a GPU?
- How would someone else reproduce your numbers?

---

## 17. Limitations and next steps

- **Ball tracking** is the weakest part: the ball is tiny, blurred, and often hidden.
  A dedicated ball detector or temporal model would help.
- **Jersey-number recognition (OCR)** could re-link a player's IDs after long occlusions.
- **Pitch coordinates:** SoccerNet also has camera calibration data; mapping boxes onto a
  top-down pitch (a homography) would allow heatmaps and speed estimates.
- **Bigger detector and full training set** with a GPU.
- **Deep-EIoU / global tracklet association**, methods designed specifically for sports.

**Interview questions**
- What is the weakest part of your system and how would you improve it?
- What is a homography?
