"""Fine-tune a COCO-pretrained YOLOv8 detector on SoccerNet frames (transfer learning).

The COCO model already knows what people look like; fine-tuning adapts it to the
broadcast camera (small, distant players, motion blur) and teaches it a proper
'ball' class. We train at 960 px because the ball is only a few pixels wide.
"""
from __future__ import annotations

import argparse

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/yolo/dataset.yaml")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=4,
        project="runs/detect",
        name="soccer",
        exist_ok=True,
        patience=5,          # stop early if validation mAP stops improving
        fliplr=0.5,          # football is left-right symmetric
        mosaic=1.0,          # mix 4 images per sample: more small objects per batch
        close_mosaic=3,      # turn mosaic off for the final epochs
        seed=0,
        plots=True,
    )


if __name__ == "__main__":
    main()
