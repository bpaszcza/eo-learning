"""
utils/temporal_functions.py
===========================
Pure functions for tiled OBB aircraft detection and pixel-level change
detection on multi-temporal fMoW imagery.

All functions in this module are pure (no model, no file I/O) and are
tested independently in tests/test_temporal_functions.py.  The tiled
inference orchestration lives in the notebook, but calls these helpers.

Intended import:
    from utils.temporal_functions import (
        obb_iou_approx, nms_obb, compute_tile_starts,
        compute_diff_mask, apply_red_overlay,
    )
"""

from __future__ import annotations

import math
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# OBB geometry helpers
# ---------------------------------------------------------------------------

def obb_iou_approx(xywhr_a: np.ndarray, xywhr_b: np.ndarray) -> float:
    """
    Approximate IoU of two oriented bounding boxes (OBBs) using their
    axis-aligned bounding rectangles (AABBs).

    Using AABBs is conservative (overestimates overlap for angled boxes)
    but fast and sufficient for sparse aircraft — neighbouring detections
    on the same aircraft will have large AABB overlap regardless of angle.

    Parameters
    ----------
    xywhr_a, xywhr_b : array-like of shape (5,)
        [cx, cy, w, h, angle_rad] of each OBB in pixel space.

    Returns
    -------
    float
        IoU in [0, 1].  Returns 0.0 if either box has zero area.
    """
    def _to_aabb(xywhr):
        cx, cy, w, h, ang = float(xywhr[0]), float(xywhr[1]), \
                            float(xywhr[2]), float(xywhr[3]), float(xywhr[4])
        pts = cv2.boxPoints(((cx, cy), (w, h), math.degrees(ang)))
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        return x1, y1, x2, y2

    a = _to_aabb(xywhr_a)
    b = _to_aabb(xywhr_b)

    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union  = area_a + area_b - inter

    return float(inter / union) if union > 0 else 0.0


def nms_obb(detections: list[dict], iou_thresh: float = 0.4) -> list[dict]:
    """
    Greedy confidence-sorted Non-Maximum Suppression for OBB detections.

    Scans detections highest-confidence first.  A detection is suppressed
    if its approximate IoU with any already-kept detection exceeds
    iou_thresh.

    Parameters
    ----------
    detections : list of dict
        Each dict must have:
            'conf'  : float  — detection confidence in (0, 1]
            'xywhr' : ndarray shape (5,) — [cx, cy, w, h, angle_rad]
    iou_thresh : float
        Suppress a box if IoU with a kept box exceeds this value.
        Default 0.4 works well for aircraft; lower = more aggressive.

    Returns
    -------
    list of dict
        Filtered detections (same format as input), sorted by confidence.
    """
    if not detections:
        return []

    dets = sorted(detections, key=lambda d: d['conf'], reverse=True)
    suppressed = [False] * len(dets)
    keep = []

    for i in range(len(dets)):
        if suppressed[i]:
            continue
        keep.append(dets[i])
        for j in range(i + 1, len(dets)):
            if suppressed[j]:
                continue
            if obb_iou_approx(dets[i]['xywhr'], dets[j]['xywhr']) > iou_thresh:
                suppressed[j] = True

    return keep


# ---------------------------------------------------------------------------
# Tiling helpers
# ---------------------------------------------------------------------------

def compute_tile_starts(dim: int, tile_size: int, stride: int) -> list[int]:
    """
    Compute the left/top pixel offsets for a 1-D tiling of a dimension.

    Tiles are placed at regular stride intervals.  A final tile is always
    appended so that the right/bottom edge of the image is fully covered,
    even if the spacing does not divide evenly.

    Parameters
    ----------
    dim : int
        Total size of the dimension (width or height in pixels).
    tile_size : int
        Size of each tile in pixels.
    stride : int
        Step between successive tile origins.  stride = tile_size * (1 - overlap).

    Returns
    -------
    list of int
        Starting pixel positions.  Each value is in [0, max(0, dim - tile_size)].

    Examples
    --------
    >>> compute_tile_starts(1000, 640, 448)
    [0, 448, 360]   # last tile pushed left to cover edge
    """
    if dim <= tile_size:
        return [0]

    starts = list(range(0, dim - tile_size + 1, stride))
    # Ensure last tile covers the far edge
    last_needed = dim - tile_size
    if not starts or starts[-1] < last_needed:
        starts.append(last_needed)
    return starts


# ---------------------------------------------------------------------------
# Change detection
# ---------------------------------------------------------------------------

def compute_diff_mask(
    arr0: np.ndarray,
    arr5: np.ndarray,
    sigma: float = 3.0,
    threshold: int = 30,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute a pixel-change mask between two co-registered RGB images.

    Pipeline
    --------
    1. ``|arr0 - arr5|``  — absolute difference per channel
    2. ``.mean(axis=2)``  — average across R/G/B → single-channel diff map
    3. Gaussian blur (σ=sigma) — suppress single-pixel noise
    4. Threshold at `threshold` DN — binary changed/unchanged mask

    Both arrays must already have the same spatial dimensions.  Resize
    arr5 to match arr0 before calling this function.

    Parameters
    ----------
    arr0 : np.ndarray, shape (H, W, 3), dtype uint8
        Earlier (reference) image.
    arr5 : np.ndarray, shape (H, W, 3), dtype uint8
        Later (query) image, already resized to match arr0.
    sigma : float
        Standard deviation for the Gaussian blur kernel.
    threshold : int
        DN threshold on the blurred difference map.  Pixels with
        diff_blur > threshold are flagged as changed.

    Returns
    -------
    diff_mean : np.ndarray, shape (H, W), float32
        Mean absolute difference map before blurring.
    mask : np.ndarray, shape (H, W), uint8
        Binary mask: 255 = changed, 0 = unchanged.
    changed_pct : float
        Percentage of pixels flagged as changed (0–100).
    """
    assert arr0.shape == arr5.shape, (
        f"Shape mismatch: arr0={arr0.shape} arr5={arr5.shape}. "
        "Resize arr5 to match arr0 before calling compute_diff_mask()."
    )

    diff_rgb  = np.abs(arr0.astype(np.float32) - arr5.astype(np.float32))
    diff_mean = diff_rgb.mean(axis=2)

    diff_blur = cv2.GaussianBlur(diff_mean, (0, 0), sigmaX=sigma, sigmaY=sigma)

    mask = (diff_blur > threshold).astype(np.uint8) * 255
    changed_pct = float((mask > 0).mean() * 100)

    return diff_mean, mask, changed_pct


def apply_red_overlay(
    base_arr: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Overlay a semi-transparent red highlight on pixels where mask > 0.

    Changed pixels blend: (1 - alpha) * original + alpha * red.
    Unchanged pixels are returned as-is.

    Parameters
    ----------
    base_arr : np.ndarray, shape (H, W, 3), dtype uint8
        Background image (typically the later temporal view).
    mask : np.ndarray, shape (H, W), dtype uint8
        Binary mask where 255 = changed, 0 = unchanged.
    alpha : float
        Blend weight for the red overlay (0 = transparent, 1 = solid red).

    Returns
    -------
    np.ndarray, shape (H, W, 3), dtype uint8
        Overlaid image.
    """
    out = base_arr.astype(np.float32).copy()
    changed = mask > 0

    out[changed, 0] = np.clip(out[changed, 0] * (1 - alpha) + 255 * alpha, 0, 255)
    out[changed, 1] = np.clip(out[changed, 1] * (1 - alpha),               0, 255)
    out[changed, 2] = np.clip(out[changed, 2] * (1 - alpha),               0, 255)

    return out.astype(np.uint8)
