# Model v1 metrics (2026-12-13)

YOLO11n, 320x320 input, 30 epochs on CPU, dataset: 720 train / 60 valid images (201 potholes in valid).

| Model | Size | mAP50 | mAP50-95 | Precision | Recall | Inference (x86 CPU, 1 image) |
|---|---|---|---|---|---|---|
| PyTorch best.pt | 5.5 MB | 0.729 | 0.443 | 0.742 | 0.662 | 18.9 ms |
| float32 .tflite | 10.6 MB | 0.715 | 0.434 | 0.708 | 0.672 | 10.3 ms |
| int8 .tflite | 3.1 MB | 0.715 | 0.431 | 0.721 | 0.672 | 5.1 ms |

int8 loses almost nothing versus float32 and is about 2x faster, so the app uses it by default.
Phone speed is still to be measured on the Pixel 10 Pro XL, Realme and Vivo devices.

Known gaps: small dataset, few dashcam-angle or Indian road images, a single class. Recall of ~0.67 means
about one in three potholes in a single frame is missed; multiple frames per pothole while driving help.
