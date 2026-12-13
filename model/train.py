"""Train a small pothole detector.

Defaults are tuned for phones: nano model, 320px input. On CPU this is slow;
for a better model run with --epochs 100 on a GPU (Colab/Kaggle work fine).
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/pothole.yaml")
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cpu")
    p.add_argument("--name", default="pothole-n320")
    args = p.parse_args()
    YOLO(args.model).train(
        data=args.data, imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        device=args.device, project=str(Path("runs").resolve()), name=args.name, exist_ok=True,
        patience=15, workers=4, plots=True,
    )


if __name__ == "__main__":
    main()
