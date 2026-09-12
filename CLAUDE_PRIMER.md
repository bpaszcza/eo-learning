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
| 7 | `07_sensor_comparison.ipynb` | EO sensor physics + full image chain | 230 mm @ 510 km → 1.22 m optical cutoff period; design point 1.0 m GSD (Q=1.22); jitter costs more NIIRS than glass buys |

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

**Week 7 detail:**
- `07_sensor_comparison.ipynb`: diffraction vs sampling limits → Q-factor regime analysis → interactive ipywidgets GSD calculator → 7-sensor comparison table (Sentinel-2, PlanetScope, SkySat, SPOT 6/7, Pléiades Neo, WorldView-3, ours) with computed Rayleigh / cutoff / Q / RER / NIIRS → 4-term MTF budget (diffraction × detector × smear × jitter) → radiometry & TDI/SNR model → full image-chain GSD sweep → aperture-vs-capability curve mapped onto Use Case A and B tasks.
- Key numbers for our sensor (230 mm aperture, 510 km): optical cutoff period 1.22 m green / 1.88 m NIR; honest design band 0.61–1.22 m GSD; chosen design point **1.0 m** (Q = 1.22, F/12.2, 2.80 m focal, MTF@Nyquist 0.081, NIIRS-4 ≈ 3.6).
- Headline finding: halving GSD to 0.5 m on the same telescope promises +0.95 NIIRS on a GSD-only argument and delivers +0.35 — 37 % of the promise — for 4× the data rate. Resolution is bought with aperture, not with pixels.
- Second finding: letting LoS jitter drift 0.5 → 3 µrad costs 0.93 NIIRS; doubling the aperture buys 0.78. **The ADCS spec is a resolution spec.**
- Sensor-shopping gotcha: native GSD ≠ product pixel size (SkySat 0.90 → 0.50 m, SPOT 2.0 → 1.5 m, PlanetScope 3.7 → 3.0 m). Always compare native.
- New utils: `utils/sensor_functions.py` (22 pure functions: optics, sampling, orbit timing, 4-term MTF chain, numerically-integrated RER, radiometry/SNR, GIQE-4 & GIQE-5 NIIRS)
- New tests: `tests/test_sensor_functions.py` (96 tests, all pass) — including "reality anchor" tests that pin the model against published WorldView-3 / Sentinel-2 / SkySat specs so a unit slip fails loudly.
- Note: Week 6 (`06_sar_processing.ipynb`) is still a stub — SAR not yet started.

## Current Week Focus

<!-- UPDATE THIS SECTION EACH WEEK -->

**Week**: 7
**Notebooks**: `07_sensor_comparison.ipynb`
**Goal**: Electro-optical sensor physics — what actually drives image quality, and what a 230 mm aperture at 510 km can and cannot do
**Key results**: Optical cutoff period 1.22 m (green); design point 1.0 m GSD at Q = 1.22, NIIRS ≈ 3.6; the GSD-only argument over-promises by ~2.7× on this telescope; jitter is worth more NIIRS than glass
**Open questions**: How does the empirical YOLO-vs-GSD curve from Week 4 line up against the GIQE NIIRS curve? Is the Week-5 73 %-changed-pixel result partly an MTF mismatch between acquisitions rather than illumination? Off-nadir GSD degradation couples the revisit and resolution columns — needs modelling.
**Resources**: [CCRS Fundamentals of Remote Sensing](https://natural-resources.canada.ca/maps-tools-publications/satellite-imagery-air-photos/tutorial-fundamentals-remote-sensing), [GIQE-5 / GIQE-4 metre-form coefficients (ISPRS Annals IV-2/W5, 2019)](https://isprs-annals.copernicus.org/articles/IV-2-W5/493/2019/isprs-annals-IV-2-W5-493-2019.pdf), [eoPortal mission database](https://www.eoportal.org/satellite-missions)
**Admin**: ESA Third Party Missions proposal for SkySat + PlanetScope access — to submit (Poland qualifies, free).
