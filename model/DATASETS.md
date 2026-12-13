# Public pothole datasets for v2

Goal: grow from the 780-image v1 set to several thousand labelled images, weighted toward
Indian roads seen from a dashboard/windshield camera, plus negatives (speed breakers, manholes,
cracks, patches, puddles) so the model stops firing on look-alikes. Checked December 2026.

## Recommended combined set

| Source | Images | Region / viewpoint | Labels | Licence | Role |
|---|---|---|---|---|---|
| **BharatPotHole** (iWatchRoad paper, Kaggle) | ~7,100 frames, 845 MB | India, forward dashcam, rural/urban/highway, May-Jul weather | YOLO boxes, 640x640, train/val/test split, includes negatives (shadows, cracks, manhole covers) | CC BY-SA 4.0 (Kaggle page) | Main source. Take up to 4,000 (frames from video are near-duplicates, the script strides) |
| **RDD2022 India** (CRDDC 2022) | 7,706 labelled, 3,187 pothole (D40) boxes | India, smartphone on windshield, 720x720 | Pascal VOC, crack classes (D00, D10, D20) plus D40 pothole and a few others | CC BY 4.0 (figshare) / CC BY-SA 4.0 (GitHub README) | Second main source. D40 = pothole; crack-only images become hard negatives |
| indian-potholes (Roboflow, project-iqlva) | 174 | India, mixed | YOLO | CC BY 4.0 | Small extra Indian set |
| Pothole_Segmentation_YOLOv8 (Farzad) | 780 | Mixed/global, mostly close-up | YOLO polygons | CC BY 4.0 | Keep the v1 data |
| Water-Filled and Dry Potholes (Univ. of Kent, Mendeley) | see page | Dashcam front/rear, UK | YOLO + VOC | CC BY 4.0 | Water-filled potholes vs puddles |
| Indian Road Humps (Roboflow) | 918 | India, marked/unmarked humps | YOLO | CC BY 4.0 | Negatives only (speed breakers) |
| Bangladesh Road Damage (Mendeley) | see page | Bangladesh, phone, highway/urban/rural | YOLOv8 | CC BY 4.0 | Optional. Its "pothole" class also covers cracks/broken surface, so labels are noisier |

Rough total after de-duplication: 6,000-8,000 pothole images plus up to 30% negatives.
That is above the 1,500-3,000 target; lower `max` in `build_dataset_v2.py` if CPU training is too slow,
or train on a free Colab/Kaggle GPU.

## Looked at, not recommended

- **IDD (Indian Driving Dataset)**: great Indian dashcam scenes, but no pothole class and a
  non-commercial research licence. Not useful without relabelling.
- **Intel Unnati "Pothole Detection" sets on Roboflow** (2,475 images, pothole/manhole/drain/sewer
  cover, marked MIT): the page lists IDD among its sources, so the MIT label can't be relied on.
  Only use for non-commercial experiments.
- **Speed_breakers&Pothole** (Roboflow, 6,045 images): no licence shown. Skip unless the author confirms one.
- Many other small Roboflow "pothole" sets are re-uploads of the same Kaggle images; the script's
  duplicate check removes repeats if you add them anyway.

## Licence notes

- All recommended sources allow training and commercial use with attribution.
- BharatPotHole (and RDD2022 per its GitHub) is CC BY-SA 4.0: if you publish the merged images/labels,
  publish them under CC BY-SA 4.0. Keep `data/v2/ATTRIBUTION.md` (written by the script) with any release
  and credit the datasets in the app's about screen.

## Download steps

All go into `model/data/raw/<name>/` (ignored by git). Roboflow and Kaggle need a free account.

```bash
cd model
mkdir -p data/raw

# 1. BharatPotHole (Kaggle, 845 MB). API token: kaggle.com > Settings > API > Create New Token
pip install kaggle
kaggle datasets download -d surbhisaswatimohanty/bharatpothole -p data/raw/bharatpothole --unzip

# 2. RDD2022 India (502 MB). Try the per-country zip first:
curl -L -o /tmp/RDD2022_India.zip \
  https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_India.zip
unzip -q /tmp/RDD2022_India.zip -d data/raw/rdd2022_india
#    If that link is dead (it returned 403 when checked), download RDD2022.zip from
#    https://doi.org/10.6084/m9.figshare.21431547 (12.4 GB) and unzip only the India folder into
#    data/raw/rdd2022_india/

# 3. v1 data (already public on GitHub)
git clone --depth 1 https://github.com/08freyza/Pothole_Segmentation_YOLOv8_Dataset data/raw/farzad_seg

# 4. Roboflow sets: open each page > Dataset > Download Dataset > format "YOLOv8" > "download zip",
#    then unzip into the folder named here:
#    https://universe.roboflow.com/project-iqlva/indian-potholes   -> data/raw/indian_potholes
#    https://universe.roboflow.com/road-hump/indian-road-humps     -> data/raw/indian_road_humps

# 5. Mendeley sets: "Download All" on each page, unzip into:
#    https://data.mendeley.com/datasets/tp95cdvgm8/1   -> data/raw/kent_water_dry
#    https://data.mendeley.com/datasets/ktnx66vtmc/1   -> data/raw/bangladesh_rdd   (optional)

# Merge and train
python build_dataset_v2.py
python train.py --data data/pothole_v2.yaml --device 0 --epochs 100
```

Any source folder that is missing is skipped, so you can start with just BharatPotHole + RDD2022 India.
The script prints the class names it dropped per source; if a source names its pothole class
differently, add that name to its `pothole` set in `SOURCES`.

For a fair comparison with v1, also evaluate on BharatPotHole's own test split alone, since that is
closest to what the app sees.
