"""Export trained weights to TensorFlow Lite (LiteRT) for Android.

Writes two models into models/:
  pothole_n320_int8.tflite     quantized: smallest and fastest, default for the app
  pothole_n320_float32.tflite  full precision: fallback / GPU delegate
int8 needs calibration images, taken from the dataset YAML.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="runs/pothole-n320/weights/best.pt")
    p.add_argument("--data", default="data/pothole.yaml")
    p.add_argument("--imgsz", type=int, default=320)
    args = p.parse_args()
    out = Path("models")
    out.mkdir(exist_ok=True)
    for q, tag in ((8, "int8"), (32, "float32")):
        path = YOLO(args.weights).export(format="litert", imgsz=args.imgsz, quantize=q, data=args.data)
        dest = out / f"pothole_n{args.imgsz}_{tag}.tflite"
        shutil.copy(path, dest)
        print(f"{tag}: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
