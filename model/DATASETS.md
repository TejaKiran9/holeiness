# Public pothole datasets for v2

Goal: grow from the 780-image v1 set to several thousand labelled images, weighted toward
Indian roads seen from a dashboard/windshield camera, plus negatives (speed breakers, manholes,
cracks, patches, puddles) so the model stops firing on look-alikes. Checked December 2026.

## Recommended combined set

| Source | Images | Region / viewpoint | Labels | Licence | Role |
|---|---|---|---|---|---|
| **BharatPotHole** (iWatchRoad paper, Kaggle) | ~7,100 frames, 845 MB | India, forward dashcam, rural/urban/highway, May-Jul weather | YOLO boxes, 640x640, train/val/test split, includes negatives (shadows, cracks, manhole covers) | CC BY-SA 4.0 (Kaggle page) | Main source. Take up to 4,000 (frames from video are near-duplicates, the script strides) |
| **RDD2022 India** (CRDDC 2022) | 7,706 labelled, 3,187 pothole (D40) boxes | India, smartphone on windshield, 720x720 | Pascal VOC, crack classes (D00, D10, D20) plus D40 pothole and a few others | CC BY 4.0 (figshare) / CC BY-SA 4.0 (GitHub README) | Second main source. D40 = pothole; crack-only images become hard negatives |
| RDD2022 India Pothole D40 (Kaggle, Vidish Bijalwan) | 1,530 | Same as above, pre-filtered to images with potholes | Pascal VOC, D40 only | CC BY-SA 4.0 | Easiest way to get RDD2022 India (the official zip link is down). Use this OR the full India set; duplicates are removed if you add both |
| QR4Change Urban Civic Issues, pothole/no folder (Mendeley) | 1,962 plain-road images | Pune, India, phone photos | None (classification folders) | CC BY 4.0 | Negatives only: clean Indian roads. Its 1,004 pothole photos have no boxes, so they are not used |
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
- **Pothole Image Data-Set** (Kaggle, sachinpatel21, 618 images): no boxes, and the images were
  scraped from Google search, so the CC0 tag can't really cover them. Skip.
- Many other small Roboflow "pothole" sets are re-uploads of the same Kaggle images; the script's
  duplicate check removes repeats if you add them anyway.

## Licence notes

- All recommended sources allow training and commercial use with attribution.
- BharatPotHole (and RDD2022 per its GitHub) is CC BY-SA 4.0: if you publish the merged images/labels,
  publish them under CC BY-SA 4.0. Keep `data/v2/ATTRIBUTION.md` (written by the script) with any release
  and credit the datasets in the app's about screen.

## Download steps

All go into `model/data/raw/<name>/` (ignored by git). Kaggle, Roboflow and Mendeley need a free account.
Only the first two are needed to start; any missing folder is skipped.

```bash
cd model
mkdir -p data/raw
pip install kaggle   # API token: kaggle.com > Settings > API > Create New Token, save as ~/.kaggle/kaggle.json

# 1. BharatPotHole (845 MB)
kaggle datasets download -d surbhisaswatimohanty/bharatpothole -p data/raw/bharatpothole --unzip

# 2. RDD2022 India potholes (Kaggle D40 subset)
kaggle datasets download -d vidishbijalwan/rdd2022-india-pothole-d40 -p data/raw/rdd2022_india --unzip
#    Optional: the full India set (adds crack-only images as negatives) is inside RDD2022.zip at
#    https://doi.org/10.6084/m9.figshare.21431547 (12.4 GB); unzip its India folder into data/raw/rdd2022_india/

# 3. v1 data
git clone --depth 1 https://github.com/08freyza/Pothole_Segmentation_YOLOv8_Dataset data/raw/farzad_seg

# 4. Roboflow sets: page > Dataset > Download Dataset > format "YOLOv8" > download zip, unzip into:
#    https://universe.roboflow.com/project-iqlva/indian-potholes   -> data/raw/indian_potholes
#    https://universe.roboflow.com/road-hump/indian-road-humps     -> data/raw/indian_road_humps

# 5. Mendeley sets: download and unzip into:
#    https://data.mendeley.com/datasets/zndzygc3p3/2   -> data/raw/qr4change_no_pothole
#        (only the pothole/no folder is used; skip the garbage folder to save space)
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
