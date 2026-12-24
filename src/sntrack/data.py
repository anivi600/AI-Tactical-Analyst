"""Reading SoccerNet-Tracking sequences (MOTChallenge layout).

Each sequence folder looks like:
    SNMOT-060/
        img1/000001.jpg ...      frames (1920x1080, 25 fps, 750 frames = 30 s)
        gt/gt.txt                 ground truth: frame,id,x,y,w,h,conf,-1,-1,-1
        seqinfo.ini               name, length, frame rate, image size
        gameinfo.ini              what each track id is (player team left, ball, referee...)
"""
from __future__ import annotations

import configparser
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Our detector has two classes.
PLAYER, BALL = 0, 1
CLASS_NAMES = {PLAYER: "person", BALL: "ball"}


@dataclass
class Sequence:
    root: Path
    name: str
    length: int
    fps: float
    width: int
    height: int
    # track id -> role string, e.g. "player team left", "ball", "referee"
    roles: dict[int, str] = field(default_factory=dict)

    @property
    def img_dir(self) -> Path:
        return self.root / "img1"

    def frame_path(self, frame: int) -> Path:
        return self.img_dir / f"{frame:06d}.jpg"

    def load_gt(self) -> np.ndarray:
        """Ground truth as an (N, 6) array: frame, id, x, y, w, h."""
        gt = np.loadtxt(self.root / "gt" / "gt.txt", delimiter=",", ndmin=2)
        return gt[:, :6]

    def class_of(self, track_id: int) -> int:
        return BALL if "ball" in self.roles.get(track_id, "") else PLAYER

    def team_of(self, track_id: int) -> str | None:
        """'left' / 'right' for outfield players and goalkeepers, else None."""
        role = self.roles.get(track_id, "")
        if "left" in role:
            return "left"
        if "right" in role:
            return "right"
        return None


def _read_ini(path: Path) -> configparser.SectionProxy:
    cp = configparser.ConfigParser()
    cp.read(path)
    return cp["Sequence"]


def load_sequence(root: str | Path) -> Sequence:
    root = Path(root)
    info = _read_ini(root / "seqinfo.ini")
    seq = Sequence(
        root=root,
        name=info.get("name", root.name),
        length=int(info["seqLength"]),
        fps=float(info.get("frameRate", 25)),
        width=int(info.get("imWidth", 1920)),
        height=int(info.get("imHeight", 1080)),
    )
    game = root / "gameinfo.ini"
    if game.exists():
        g = _read_ini(game)
        for key, value in g.items():
            if key.lower().startswith("trackletid_"):
                tid = int(key.split("_")[1])
                seq.roles[tid] = value.split(";")[0].strip().lower()
    return seq


def list_sequences(split_dir: str | Path) -> list[Sequence]:
    split_dir = Path(split_dir)
    return [load_sequence(p) for p in sorted(split_dir.iterdir()) if (p / "seqinfo.ini").exists()]
