"""
utils/yolo_functions.py
=======================
Pure functions extracted from notebooks/02_object_detection_inference.ipynb.

These functions encapsulate the notebook's core computational logic so it
can be imported and tested independently of Jupyter.  All functions operate
on numpy arrays or pathlib Paths — none depend on notebook state.

Intended import:
    from utils.yolo_functions import (
        geotiff_to_rgb_uint8, load_yolo_model, run_inference,
        parse_detections, build_detection_dataframe,
    )
"""

import numpy as np
from pathlib import Path
import rasterio


# ---------------------------------------------------------------------------
# GeoTIFF → uint8 RGB conversion
# ---------------------------------------------------------------------------

def geotiff_to_rgb_uint8(tiff_path: Path) -> tuple:
    """
    Read a 3-band GeoTIFF (float32 reflectance) and convert to uint8 RGB.

    Steps:
      1. rasterio.read()       → (3, H, W) float32
      2. np.moveaxis(0, -1)    → (H, W, 3) float32  (CHW → HWC)
      3. np.clip(0, 1)         → clamp oversaturated pixels
      4. * 255 + astype(uint8) → scale to 0–255

    Parameters
    ----------
    tiff_path : Path
        Path to a 3-band GeoTIFF file.

    Returns
    -------
    rgb_uint8 : np.ndarray, shape (H, W, 3), dtype uint8
    profile   : dict, rasterio profile for spatial metadata reference
    """
    with rasterio.open(tiff_path) as src:
        data = src.read()          # (bands, H, W), float32
        profile = src.profile.copy()

    assert data.shape[0] == 3, (
        f"Expected 3-band image, got {data.shape[0]} bands. "
        f"Single-band TIFFs need different handling."
    )

    # CHW → HWC for matplotlib and YOLO
    hwc = np.moveaxis(data, 0, -1)    # (H, W, 3)

    # Clip to [0, 1] then scale to [0, 255]
    # np.clip is applied before multiplication to avoid uint8 overflow:
    #   If a pixel has reflectance 1.2 (oversaturated), 1.2 * 255 = 306 > 255
    #   uint8 wraps around: 306 % 256 = 50 — a dark pixel instead of bright!
    #   Clipping first prevents this silent data corruption.
    clipped = np.clip(hwc, 0.0, 1.0)
    rgb_uint8 = np.ascontiguousarray((clipped * 255).astype(np.uint8))

    return rgb_uint8, profile


def float_array_to_rgb_uint8(data_chw: np.ndarray) -> np.ndarray:
    """
    Convert a (3, H, W) float32 array to (H, W, 3) uint8 RGB.

    Pure numpy function — no disk I/O.  Useful for testing the conversion
    logic in isolation from rasterio.

    Parameters
    ----------
    data_chw : np.ndarray
        (3, H, W) float32 array with values in [0.0, ~1.7]

    Returns
    -------
    np.ndarray
        (H, W, 3) uint8 array, values in [0, 255]
    """
    assert data_chw.ndim == 3 and data_chw.shape[0] == 3, (
        f"Expected shape (3, H, W), got {data_chw.shape}"
    )
    hwc = np.moveaxis(data_chw, 0, -1)
    clipped = np.clip(hwc, 0.0, 1.0)
    return np.ascontiguousarray((clipped * 255).astype(np.uint8))


# ---------------------------------------------------------------------------
# Detection parsing
# ---------------------------------------------------------------------------

def parse_detections(result, model_names: dict) -> list:
    """
    Parse an ultralytics Results object into a list of detection dicts.

    Parameters
    ----------
    result : ultralytics.engine.results.Results
        Single-image inference result from model.predict().
    model_names : dict
        Mapping of class ID → class name (from model.names).

    Returns
    -------
    list of dict
        Each dict has keys: class, confidence, x1, y1, x2, y2, box_w, box_h
    """
    boxes = result.boxes
    if len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy()

    detections = []
    for i in range(len(boxes)):
        x1, y1, x2, y2 = xyxy[i]
        detections.append({
            'class': model_names[int(cls_ids[i])],
            'confidence': float(confs[i]),
            'x1': float(x1),
            'y1': float(y1),
            'x2': float(x2),
            'y2': float(y2),
            'box_w': float(x2 - x1),
            'box_h': float(y2 - y1),
        })

    return detections
