# Pothole detector model

Small YOLO11 "nano" detector at 320px input, exported to TensorFlow Lite for on-device use in the Android app.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python prepare_data.py            # fetches dataset into data/ and writes data/pothole.yaml
python train.py --epochs 30       # CPU: ~40 s/epoch. GPU: use --device 0 --epochs 100
python export.py                  # writes int8 and float32 .tflite into models/
python evaluate.py models/pothole_n320_int8.tflite
```

## Dataset

"Pothole_Segmentation_YOLOv8" by Farzad Nekouei on Roboflow Universe (CC BY 4.0), 720 train / 60 valid images, polygons converted to boxes at train time. It is small and mostly not dashcam footage, so expect to add Indian road/dashcam images for v2.

### v2 (larger, Indian dashcam)

See [DATASETS.md](DATASETS.md) for the recommended public datasets (BharatPotHole, RDD2022 India, and others), licences and download steps. After downloading into `data/raw/`, run `python build_dataset_v2.py` to merge them into `data/pothole_v2.yaml`.

## Output

`models/` holds the current exported models used by the app:
- `pothole_n320_int8.tflite` - quantized, smallest and fastest (default)
- `pothole_n320_float32.tflite` - full precision fallback
- `metrics.md` - accuracy and speed of the current models
