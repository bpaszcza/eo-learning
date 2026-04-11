# Claude Primer — EO Learning

> Update the **Current Week Focus** section before each Claude Code session.

---

## Project Overview

16-week EO learning plan. Two end-use cases:
- **Use Case A**: Port monitoring — object detection on VHR imagery
- **Use Case B**: Military airfield activity monitoring — temporal change detection on 1–2m fMoW imagery

---

## Environment

| Item | Value |
|------|-------|
| Conda env | `eo` |
| Python | `/c/Users/user/.conda/envs/eo/python.exe` (3.11.14) |
| Run tests | `/c/Users/user/.conda/envs/eo/python.exe -m pytest tests/ -v` |
| Shell quirk | Windows PE binary — no shell variable assignment before invocation; no multi-line `-c` strings |
| Do NOT use | `/c/Users/user/anaconda3/` (Python 3.9, missing EO packages) |

**Key packages**: ultralytics, rasterio, geopandas, GDAL, segment-geospatial, streamlit, folium, PyTorch, OpenCV, numpy, pandas, pytest, matplotlib

---

## Repo Structure

```
eo-learning/                         ← PROJECT_ROOT (= Path('..').resolve() from notebooks/)
├── notebooks/                       ← Jupyter notebooks, numbered 01_, 02_, …
├── data/
│   ├── sentinel2/
│   │   └── 2026-02-03-00_00_Gdynia/         ← SENTINEL2_DIR
│   │       └── outputs/                      ← OUTPUTS_DIR
│   ├── sentinel1/                   ← SAR (not yet populated)
│   ├── fmow/                        ← Use Case B data (not yet populated)
│   ├── dior/                        ← Object detection benchmark (not yet populated)
│   └── maxar/                       ← VHR Use Case A (not yet populated)
├── models/                          ← MODELS_DIR
├── utils/                           ← Pure Python functions for testability
├── tests/                           ← pytest suite (conftest.py, unit + integration)
├── app/app.py                       ← Streamlit app
├── docs/                            ← Reference docs
└── stk/                             ← STK placeholder
```

---

## Notebook Boilerplate (cell 1 of every notebook)

```python
from pathlib import Path

# === Paths ===
PROJECT_ROOT  = Path('..').resolve()
SENTINEL2_DIR = PROJECT_ROOT / 'data' / 'sentinel2' / '2026-02-03-00_00_Gdynia'
SENTINEL1_DIR = PROJECT_ROOT / 'data' / 'sentinel1'
FMOW_DIR      = PROJECT_ROOT / 'data' / 'fmow'
DIOR_DIR      = PROJECT_ROOT / 'data' / 'dior'
MAXAR_DIR     = PROJECT_ROOT / 'data' / 'maxar'
MODELS_DIR    = PROJECT_ROOT / 'models'
OUTPUTS_DIR   = SENTINEL2_DIR / 'outputs'
OUTPUTS_DIR.mkdir(exist_ok=True)

# === Sentinel-2 helpers ===
S2_PFX = '2026-02-03-00_00_2026-02-03-23_59_Sentinel-2_L2A_'

def s2_band(band: str) -> Path:
    return SENTINEL2_DIR / f'{S2_PFX}{band}_(Raw).tiff'

def s2_composite(name: str) -> Path:
    return SENTINEL2_DIR / f'{S2_PFX}{name}.tiff'
```

---

## Sentinel-2 Scene Reference (Gdynia, 2026-02-03)

**Format**: float32, Deflate-compressed, EPSG:4326, 2500×1668 px

| Type | Files |
|------|-------|
| Single bands | B01 B02 B03 B04 B05 B06 B07 B08 B8A B09 B11 B12 |
| RGB composites | True_color, False_color, False_color_(urban), Highlight_Optimized_Natural_Color_, SWIR |
| Derived indices | NDVI, NDWI, NDSI, Moisture_index |
| Previews | Same names, `.jpg` extension (not georeferenced) |

**Quirks**:
- Reflectance [0, ~1.7]; no nodata in header; 100% valid coverage (no fill pixels)
- SCL is float [0,1] normalized — NOT integer class codes 0–11
- Good YOLO inputs: `True_color`, `Highlight_Optimized_Natural_Color_`, `False_color_(urban)`

---

## Coding Conventions

- Notebook title: `# 0N — Topic Name`; subtitle: `**Week N | EO Learning Plan | Category**`
- Section headers in code cells: `# ===`
- Validate with `assert` (file exists, shapes match, CRS preserved)
- Save all outputs to `OUTPUTS_DIR`
- Extract reusable pure functions to `utils/`

---

## Weekly Progress Log

| Week | Notebook(s) | Topic | Key Result |
|------|-------------|-------|------------|
| 1 | `01_NDVI.ipynb` | NDVI + rasterio basics | Test framework established |
| 2 | `02_object_detection_inference.ipynb` | YOLO inference (COCO weights) | No valid detections — domain gap; COCO not trained on satellite imagery |
| 3 | `03_training_yolo.ipynb`, `05_airfield_temporal.ipynb` | DIOR fine-tuning + fMoW temporal analysis | YOLOv8n fine-tuned on DIOR ship class (30 epochs); fMoW airport temporal grid for top-3 revisit locations |
| 4 | `08_sahi_detection.ipynb`, `09_resolution_degradation.ipynb` | SAHI sliced detection + resolution degradation study | Manual OBB slice-merge pipeline (SAHI 0.11.x incompatible with OBB); GSD-detection chart across 4 resolutions |
| 5 | `04_sam_comparison.ipynb`, `05_airfield_temporal.ipynb` (extended) | SAM vs YOLO + fMoW aircraft detection + pixel change detection | LangSAM zero-shot on Sentinel-2 port crop; tiled OBB detection on fMoW airport (32→98 aircraft 2008→2013); pixel diff change mask |

**Week 3 detail:**
- `03_training_yolo.ipynb`: Download DIOR → parse VOC XML → convert ship class to YOLO format (80/20 split, background negatives) → train YOLOv8n 30 epochs → loss curves, confusion matrix, 10 sample predictions. Model saved to `models/dior_ship_yolov8n/`.
- `05_airfield_temporal.ipynb`: boto3 fMoW airport download → parse JSON metadata → identify top-3 locations by temporal revisit count → chronological image grids → revisit-interval statistics.
- New utils: `utils/dior_functions.py` (VOC→YOLO conversion pipeline), `utils/fmow_functions.py` (metadata parsing + temporal grid)
- New tests: `tests/test_dior_logic.py` (18 unit tests), `tests/test_fmow_logic.py` (12 unit tests)

**Week 4 detail:**
- `08_sahi_detection.ipynb`: Build 1600×1600 DIOR-R mosaic → baseline YOLO → SAHI AutoDetectionModel (returns 0 dets, OBB limitation: uses `result.boxes` not `result.obb`) → manual slice-merge pipeline for OBB → 3-panel comparison figure.
- `09_resolution_degradation.ipynb`: 5 ship val images → resample to 0.5/1.0/1.5/3.0 m GSD → OBB inference at each GSD → GSD-detection chart (mean±σ) → per-image 2-row annotated figures.
- New utils: `utils/resolution_functions.py` (5 functions)
- New tests: `tests/test_resolution_functions.py` (31 tests, all pass)

**Week 5 detail:**
- `04_sam_comparison.ipynb`: LangSAM (`samgeo.text_sam`) text-prompted zero-shot segmentation on Sentinel-2 Gdynia port crop → 4 prompts (ship/building/water/container) → side-by-side SAM masks vs YOLO OBB boxes → 3 DLL bugs fixed to get GroundingDINO working on Windows.
- `05_airfield_temporal.ipynb` (extended): Downloaded 3 airfields (airport_14 AFG, airport_27 SAU, airport_115 SYR, 10 views each, 462 MB) via boto3 → tiled OBB aircraft detection (640-px tiles, 30 % overlap, manual NMS) on airport_14 T0 (2008) and T5 (2013) → 32 vs 98 aircraft → pixel-level change detection (abs diff → Gaussian blur σ=3 → threshold 30 DN → red overlay α=0.4).
- Bug fixed: `fmow_functions.py` was reading `timestamp` from inside `bounding_boxes[0]`; fMoW v1 JSON has it as a top-level field.
- New utils: `utils/sam_functions.py` (3 functions), `utils/temporal_functions.py` (5 pure functions: `obb_iou_approx`, `nms_obb`, `compute_tile_starts`, `compute_diff_mask`, `apply_red_overlay`)
- New tests: `tests/test_sam_functions.py` (21 tests), `tests/test_groundingdino_compat.py` (13 tests), `tests/test_temporal_functions.py` (40 tests) — 204 total unit tests all passing

---

## Current Week Focus

<!-- UPDATE THIS SECTION EACH WEEK -->

**Week**: 5
**Notebooks**: `04_sam_comparison.ipynb`, `05_airfield_temporal.ipynb` (extended)
**Goal**: SAM vs YOLO comparison on Sentinel-2 port imagery; tiled OBB aircraft detection + pixel change detection on fMoW temporal pairs
**Key results**: LangSAM working (3 Windows DLL bugs fixed); airport_14 (Afghanistan) shows 32→98 aircraft 2008–2013; pixel diff flags 73 % changed (dominated by illumination/sensor differences, not physical change)
**Open questions**: How to separate true terrain change from radiometric noise? What does co-registration + histogram matching do to the changed-pixel %?
**Resources**: [fMoW paper](https://arxiv.org/abs/1711.07846), [Segment Anything](https://arxiv.org/abs/2304.02643), [GroundingDINO](https://arxiv.org/abs/2303.05499)
