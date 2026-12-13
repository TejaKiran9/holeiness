"""Report accuracy (mAP, precision, recall) and CPU latency for a weights or .tflite file."""
import argparse
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights")
    p.add_argument("--data", default="data/pothole.yaml")
    p.add_argument("--imgsz", type=int, default=320)
    args = p.parse_args()
    r = YOLO(args.weights, task="detect").val(data=args.data, imgsz=args.imgsz, batch=1, device="cpu", plots=False)
    print(f"mAP50={r.box.map50:.3f} mAP50-95={r.box.map:.3f} P={r.box.mp:.3f} R={r.box.mr:.3f}")
    print("speed ms/img:", {k: round(v, 1) for k, v in r.speed.items()})


if __name__ == "__main__":
    main()
