# EO Learning

Earth observation learning repository — satellite imagery analysis, object detection, SAR processing, and change detection using Python and modern ML tools.

## Setup

```bash
conda activate eo
jupyter lab
```

**Environment:** Python 3.11 | numpy · rasterio · geopandas · GDAL · ultralytics · segment-geospatial · streamlit · folium · PyTorch

## Structure

| Folder | Purpose |
|--------|---------|
| `notebooks/` | Weekly learning notebooks |
| `data/` | Local datasets — gitignored (too large) |
| `models/` | Saved YOLO weights and checkpoints |
| `app/` | Streamlit web app (Weeks 13–16) |
| `docs/` | Reference documents and guides |
| `stk/` | STK scenario files |

## Notebooks

| # | Notebook | Topic |
|---|----------|-------|
| 01 | Satellite Imagery Basics | Band math, visualisation, rasterio fundamentals |
| 02 | Object Detection Inference | YOLOv8 inference on satellite imagery |
| 03 | Training YOLO | Fine-tuning YOLO on custom EO datasets |
| 04 | SAM Comparison | Segment Anything for geospatial use cases |
| 05 | Airfield Temporal | Temporal change detection on airfields |
| 06 | SAR Processing | Sentinel-1 SAR processing and analysis |
| 07 | Sensor Comparison | Cross-sensor analysis and fusion |

## Data Sources

- **Sentinel-2** — Multispectral optical (ESA Copernicus)
- **Sentinel-1** — SAR C-band (ESA Copernicus)
- **FMOW** — Functional Map of the World (object detection dataset)
- **DIOR** — Detection in Optical Remote sensing (object detection dataset)
- **Maxar** — High-resolution commercial imagery
