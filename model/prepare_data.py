"""Fetch a public pothole dataset and write a detection data YAML.

Source: "Pothole_Segmentation_YOLOv8" by Farzad Nekouei (Roboflow Universe),
licence CC BY 4.0, 720 train / 60 valid images, mirrored on GitHub at
08freyza/Pothole_Segmentation_YOLOv8_Dataset.
Labels are polygons; Ultralytics converts them to boxes automatically when
training a detection model.
"""
import argparse
import subprocess
from pathlib import Path

REPO = "https://github.com/08freyza/Pothole_Segmentation_YOLOv8_Dataset"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    args = p.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = out / "pothole-seg"
    if not root.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(root)], check=True)
    yaml = out / "pothole.yaml"
    yaml.write_text(
        f"path: {root}\ntrain: train/images\nval: valid/images\nnames:\n  0: pothole\n"
    )
    for split in ("train", "valid"):
        print(f"{split}: {len(list((root / split / 'images').glob('*')))} images")
    print(f"Wrote {yaml}")


if __name__ == "__main__":
    main()
