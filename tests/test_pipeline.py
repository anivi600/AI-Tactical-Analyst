"""Tests for every stage of the pipeline.  Run:  python -m pytest -q

The first group uses synthetic data with a known answer; the last group runs real
code on a real SoccerNet clip (skipped if the data is not downloaded).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_detector import average_precision, box_iou  # noqa: E402
from sntrack.data import list_sequences, load_sequence  # noqa: E402
from sntrack.pitch import fit_ground, to_ground, world_coords  # noqa: E402
from sntrack.team import cluster_teams, kmeans  # noqa: E402

TEST_SEQ = ROOT / "data" / "SoccerNet" / "tracking" / "test" / "SNMOT-116"
needs_data = pytest.mark.skipif(not TEST_SEQ.exists(), reason="SoccerNet data not downloaded")


# ---------- detection metric helpers ----------

def test_iou_known_values():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    iou = box_iou(a, b)[0]
    assert iou[0] == pytest.approx(1.0)
    assert iou[1] == pytest.approx(50 / 150)  # half overlap: 50 / (100 + 100 - 50)
    assert iou[2] == pytest.approx(0.0)


def test_iou_empty():
    assert box_iou(np.zeros((0, 4)), np.zeros((3, 4))).shape == (0, 3)


def test_average_precision_perfect_and_half():
    assert average_precision(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == pytest.approx(1.0)
    # finds only half the objects, all correct -> AP 0.5
    assert average_precision(np.array([0.5]), np.array([1.0])) == pytest.approx(0.5)


# ---------- team clustering ----------

def test_kmeans_separates_blobs():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (30, 3)), rng.normal(20, 1, (30, 3))])
    labels = kmeans(X, 2)
    assert len(set(labels[:30])) == 1 and len(set(labels[30:])) == 1
    assert labels[0] != labels[-1]


def test_cluster_teams_puts_odd_one_out_in_other():
    rng = np.random.default_rng(1)
    cols = {i: rng.normal([50, 70, 20], 2) for i in range(10)}            # team A
    cols.update({i: rng.normal([60, 20, 80], 2) for i in range(10, 20)})  # team B
    cols[99] = np.array([90.0, 0.0, 0.0])                                 # referee
    teams = cluster_teams(cols, k=3)
    assert teams[99] == -1
    assert len({teams[i] for i in range(10)}) == 1
    assert len({teams[i] for i in range(10, 20)}) == 1
    assert teams[0] != teams[10]


# ---------- geometry ----------

def test_fit_ground_recovers_line_despite_outliers():
    rng = np.random.default_rng(0)
    y = rng.uniform(300, 1000, 20)
    h = 0.18 * y + 15
    h[:3] *= 0.5  # three crouching players
    a, b = fit_ground(y, h)
    assert a == pytest.approx(0.18, rel=0.05)
    assert b == pytest.approx(15, abs=8)


def test_fit_ground_rejects_bad_fits():
    assert fit_ground(np.array([1.0, 2.0]), np.array([1.0, 2.0])) is None  # too few players
    y = np.linspace(300, 900, 10)
    assert fit_ground(y, 300 - 0.1 * y) is None  # nearer players smaller: impossible


def test_to_ground_scale_is_metric():
    # a 1.8 m person is 180 px tall at y = 900 -> 1 cm per pixel there
    ab = (0.2, 0.0)  # h = 0.2 y  ->  h(900) = 180
    X, _ = to_ground(np.array([960.0 + 100]), np.array([900.0]), ab, 1920, 1080)
    assert X[0] == pytest.approx(1.0)  # 100 px right of centre = 1 m


def test_world_coords_rotation_keeps_distance():
    X, Z = np.array([3.0]), np.array([4.0])
    Xw, Zw = world_coords(X, Z, 0.7)
    assert np.hypot(Xw, Zw)[0] == pytest.approx(5.0)
    assert world_coords(X, Z, 0.0)[0][0] == pytest.approx(3.0)


# ---------- real data ----------

@needs_data
def test_sequence_loading():
    seq = load_sequence(TEST_SEQ)
    assert (seq.length, seq.fps, seq.width, seq.height) == (750, 25, 1920, 1080)
    gt = seq.load_gt()
    assert gt.shape[1] == 6 and gt[:, 0].min() >= 1 and gt[:, 0].max() <= 750
    assert seq.frame_path(1).exists() and seq.frame_path(750).exists()
    classes = {seq.class_of(int(t)) for t in np.unique(gt[:, 1])}
    assert classes <= {0, 1}
    assert any(seq.team_of(int(t)) == "left" for t in np.unique(gt[:, 1]))


@needs_data
def test_every_gt_id_has_a_role():
    for seq in list_sequences(TEST_SEQ.parent)[:5]:
        ids = set(np.unique(seq.load_gt()[:, 1]).astype(int))
        assert ids <= set(seq.roles), f"{seq.name}: ids without role {ids - set(seq.roles)}"


@needs_data
def test_trackeval_gives_perfect_score_to_ground_truth(tmp_path):
    """Feeding the answer key in as a 'tracker' must score 100 on every metric.
    This checks our GT conversion and TrackEval configuration end to end."""
    seq = load_sequence(TEST_SEQ)
    res = tmp_path / "results"
    out = res / "gt_as_tracker" / "data"
    out.mkdir(parents=True)
    gt = seq.load_gt()
    with open(out / f"{seq.name}.txt", "w") as f:
        for fr, tid, x, y, w, h in gt:
            f.write(f"{int(fr)},{int(tid)},{x},{y},{w},{h},1,-1,-1,-1\n")
    (res / "seqmap.txt").write_text(seq.name)
    metrics = tmp_path / "m.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "eval_tracking.py"),
                        "--split-dir", str(TEST_SEQ.parent), "--results", str(res), "--out", str(metrics)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    import json
    m = json.loads(metrics.read_text())["results"]["gt_as_tracker"]
    assert m["HOTA"] == pytest.approx(100, abs=0.01)
    assert m["MOTA"] == pytest.approx(100, abs=0.01)
    assert m["IDF1"] == pytest.approx(100, abs=0.01)
    assert m["IDSW"] == 0


@needs_data
def test_trackeval_penalises_an_id_swap(tmp_path):
    """Swap two players' IDs halfway through: IDF1 must drop and IDSW must be > 0."""
    seq = load_sequence(TEST_SEQ)
    gt = seq.load_gt().copy()
    ids = np.unique(gt[:, 1])
    a, b = ids[0], ids[1]
    late = gt[:, 0] > 375
    ma, mb = late & (gt[:, 1] == a), late & (gt[:, 1] == b)
    gt[ma, 1], gt[mb, 1] = b, a
    res = tmp_path / "results"
    out = res / "swapped" / "data"
    out.mkdir(parents=True)
    np.savetxt(out / f"{seq.name}.txt", np.c_[gt, np.ones(len(gt)), -np.ones((len(gt), 3))],
               delimiter=",", fmt="%g")
    (res / "seqmap.txt").write_text(seq.name)
    metrics = tmp_path / "m.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "eval_tracking.py"),
                        "--split-dir", str(TEST_SEQ.parent), "--results", str(res), "--out", str(metrics)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    import json
    m = json.loads(metrics.read_text())["results"]["swapped"]
    assert m["IDSW"] >= 1
    assert m["IDF1"] < 100
    assert m["MOTA"] < 100


@needs_data
def test_yolo_labels_round_trip(tmp_path):
    """prepare_yolo's labels, converted back to pixels, must match the GT boxes."""
    seq = load_sequence(TEST_SEQ)
    split = tmp_path / "split"
    split.mkdir()
    shutil.copytree(TEST_SEQ, split / seq.name, ignore=shutil.ignore_patterns("img1"))
    (split / seq.name / "img1").mkdir()
    shutil.copyfile(seq.frame_path(1), split / seq.name / "img1" / "000001.jpg")
    out = tmp_path / "yolo"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_yolo.py"), "--split-dir", str(split),
                        "--out", str(out), "--stride", "1000", "--val-seqs", "0"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    lab = np.loadtxt(out / "labels" / "train" / f"{seq.name}_000001.txt", ndmin=2)
    gt = seq.load_gt()
    gt = gt[gt[:, 0] == 1]
    assert len(lab) == len(gt)
    x1 = (lab[:, 1] - lab[:, 3] / 2) * seq.width
    gx1 = np.clip(gt[:, 2], 0, None)
    assert np.allclose(np.sort(x1), np.sort(gx1), atol=1.0)
    ball_ids = [t for t in gt[:, 1] if seq.class_of(int(t)) == 1]
    assert (lab[:, 0] == 1).sum() == len(ball_ids)


@needs_data
def test_tracker_output_format(tmp_path):
    """Run a real tracker on 30 frames of GT boxes: output must be valid MOT rows."""
    import cv2
    from sntrack.trackers import build_tracker

    seq = load_sequence(TEST_SEQ)
    gt = seq.load_gt()
    tracker = build_tracker("bytetrack")
    for f in range(1, 31):
        g = gt[gt[:, 0] == f]
        dets = np.c_[g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5], np.full(len(g), 0.9), np.zeros(len(g))]
        out = np.asarray(tracker.update(dets.astype(np.float32), cv2.imread(str(seq.frame_path(f)))))
    assert out.ndim == 2 and out.shape[1] >= 7
    assert (out[:, 2] > out[:, 0]).all() and (out[:, 3] > out[:, 1]).all()  # x2>x1, y2>y1
    assert len(np.unique(out[:, 4])) == len(out)                            # unique IDs
    assert abs(len(out) - len(gt[gt[:, 0] == 30])) <= 2                      # ~ every player tracked
