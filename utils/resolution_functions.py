"""
utils/resolution_functions.py
==============================
Pure functions for the SAHI and resolution degradation study (Week 4).

Covers:
  - Scanning YOLODIOR-R label directories for images containing a target class
  - Bilinear resampling via cv2.resize
  - OBB inference and result parsing
  - OBB annotation drawing on BGR images
  - Multi-GSD side-by-side comparison figure assembly

All functions are pure (no notebook-level side effects) and operate on numpy
arrays or pathlib Paths so they can be imported and unit-tested independently.

Intended import:
    from utils.resolution_functions import (
        find_images_with_class,
        resample_image,
        run_obb_inference,
        annotate_obb_results,
        make_gsd_comparison_figure,
    )
"""

import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Image discovery
# ---------------------------------------------------------------------------

def find_images_with_class(
    label_dir: Path,
    images_dir: Path,
    class_id: int,
    max_results: int = 20,
    seed: int = 42,
) -> list:
    """
    Scan a YOLODIOR-R label directory for images containing a specific class.

    Shuffles label files before scanning so results are reproducible (same seed
    → same order) but not biased toward files that sort first alphabetically,
    which tend to cluster in the same geographic region of the dataset.

    Stops scanning after ``max_results`` matches to avoid reading thousands of
    label files when only a handful of images are needed.

    Parameters
    ----------
    label_dir : Path
        Directory of YOLO OBB .txt label files.
    images_dir : Path
        Directory of corresponding .jpg image files.
    class_id : int
        YOLO class index to search for (e.g. 13 for ship).
    max_results : int
        Stop after finding this many matching images.  Default 20.
    seed : int
        Random seed used to shuffle label files before scanning.  Default 42.

    Returns
    -------
    list of Path
        Paths to image files (.jpg) that contain at least one instance of
        class_id.  Length <= max_results.

    Notes
    -----
    Each label line begins with an integer class ID followed by 8 normalised
    float coordinates.  The search pattern ``f"{class_id} "`` (with a trailing
    space) is checked at the start of each line to avoid false positives where
    class 1 would match the prefix of class 13.
    """
    label_dir  = Path(label_dir)
    images_dir = Path(images_dir)

    all_labels = sorted(label_dir.glob('*.txt'))
    rng = random.Random(seed)
    rng.shuffle(all_labels)

    prefix = f'{class_id} '   # e.g. '13 '  — trailing space prevents 1 matching 13
    results = []

    for label_path in all_labels:
        text = label_path.read_text()
        if any(line.startswith(prefix) for line in text.splitlines()):
            img_path = images_dir / f'{label_path.stem}.jpg'
            if img_path.exists():
                results.append(img_path)
                if len(results) >= max_results:
                    break

    return results


# ---------------------------------------------------------------------------
# Image resampling
# ---------------------------------------------------------------------------

def resample_image(
    img: np.ndarray,
    target_size: tuple,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """
    Resample a uint8 BGR image to a new spatial resolution.

    Parameters
    ----------
    img : np.ndarray
        Input image, shape (H, W, C), dtype uint8 (BGR or RGB).
    target_size : tuple of (width, height)
        Output pixel dimensions.

        **Warning — cv2 convention**: cv2.resize takes ``(width, height)``,
        the opposite of numpy's ``array.shape`` which is ``(height, width)``.
        For a target of 400 rows × 400 columns pass ``target_size=(400, 400)``
        (square is unambiguous), but for a 200-row × 400-column target pass
        ``target_size=(400, 200)`` — width first, then height.

    interpolation : int
        OpenCV interpolation flag.  Default: ``cv2.INTER_LINEAR`` (bilinear).
        Use ``cv2.INTER_AREA`` for downsampling to reduce aliasing; INTER_LINEAR
        is used here because it was explicitly specified in the task brief and
        the difference is minor at the downscale ratios used (2×, 3×, 6×).

    Returns
    -------
    np.ndarray
        Resampled image, shape ``(target_height, target_width, C)``, dtype uint8.

    Raises
    ------
    ValueError
        If ``img.ndim != 3`` (i.e. not a colour image).
    """
    if img.ndim != 3:
        raise ValueError(
            f'Expected 3-D image array (H, W, C), got ndim={img.ndim}. '
            'Single-channel images must be stacked to 3 channels first.'
        )

    # cv2.resize signature: resize(src, dsize=(width, height))
    return cv2.resize(img, dsize=target_size, interpolation=interpolation)


# ---------------------------------------------------------------------------
# OBB inference
# ---------------------------------------------------------------------------

def run_obb_inference(
    model,
    img_bgr: np.ndarray,
    conf: float = 0.25,
    iou: float = 0.45,
):
    """
    Run YOLOv11n-OBB inference on a single BGR image array.

    Converts BGR → RGB before passing to the model (Ultralytics expects RGB).
    Returns the raw ultralytics Results object so the caller can access
    ``result.obb`` for OBB-specific attributes.

    Parameters
    ----------
    model : ultralytics.YOLO
        Loaded YOLOv11-OBB model (must be an OBB variant such as
        ``yolo11n-obb.pt`` or a fine-tuned checkpoint thereof).
    img_bgr : np.ndarray
        Input image in BGR format, shape (H, W, 3), dtype uint8.
        This matches the output of ``cv2.imread`` directly.
    conf : float
        Minimum confidence threshold for detections.  Default 0.25.
    iou : float
        NMS IoU threshold.  Default 0.45.

    Returns
    -------
    ultralytics.engine.results.Results
        Single-image result.  Access:
          - ``result.obb``             — all OBB detections (or None)
          - ``result.obb.cls``         — class indices, tensor (N,)
          - ``result.obb.conf``        — confidence scores, tensor (N,)
          - ``result.obb.xyxyxyxy``    — corner coords, tensor (N, 4, 2)
          - ``result.plot()``          — BGR annotated image (numpy array)

    Notes
    -----
    ``imgsz`` is intentionally not set — Ultralytics uses the model's native
    size and letter-boxes/pads the input.  This is the key experimental
    variable in the resolution degradation study: we measure how the same
    model degrades on lower-resolution inputs, not how a re-trained model at
    each resolution would perform.
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = model.predict(source=img_rgb, conf=conf, iou=iou, verbose=False)
    return results[0]


# ---------------------------------------------------------------------------
# OBB annotation
# ---------------------------------------------------------------------------

def annotate_obb_results(
    img_bgr: np.ndarray,
    result,
    target_class_id: int = 13,
    conf_threshold: float = 0.25,
    color_all: tuple = (0, 200, 0),
    color_target: tuple = (0, 0, 255),
    line_thickness: int = 2,
) -> np.ndarray:
    """
    Draw OBB polygon annotations on a copy of a BGR image.

    Draws all detected OBBs in green, and highlights the target class
    (ship, class 13 by default) in red.  Returns a new uint8 BGR array;
    the input is not modified.

    Parameters
    ----------
    img_bgr : np.ndarray
        Input image (H, W, 3) uint8, BGR.
    result : ultralytics Results
        Single-image OBB result from ``run_obb_inference()``.
    target_class_id : int
        Class to highlight (default 13 = ship).
    conf_threshold : float
        Only draw detections above this confidence.  Default 0.25.
    color_all : tuple
        BGR color for non-target-class boxes.  Default green (0, 200, 0).
    color_target : tuple
        BGR color for target class boxes.  Default red (0, 0, 255).
    line_thickness : int
        Polygon line thickness in pixels.  Default 2.

    Returns
    -------
    np.ndarray
        Annotated copy of ``img_bgr``, same shape and dtype.

    Notes
    -----
    ``result.obb.xyxyxyxy`` has shape (N, 4, 2) in pixel space.  Each
    detection is a (4, 2) array of (x, y) corner coordinates.
    ``cv2.polylines`` expects each polygon as shape (n_points, 1, 2)
    with dtype int32, so we reshape and cast accordingly.

    Detection count is written in the top-left corner with a black
    background rectangle for readability even at small image sizes (133px).
    """
    annotated = img_bgr.copy()

    if result.obb is None or len(result.obb) == 0:
        return annotated

    cls_ids  = result.obb.cls.cpu().numpy().astype(int)
    confs    = result.obb.conf.cpu().numpy()
    corners_all = result.obb.xyxyxyxy.cpu().numpy()   # (N, 4, 2) float

    n_target = 0

    for i in range(len(cls_ids)):
        if confs[i] < conf_threshold:
            continue

        cls_id = cls_ids[i]
        color  = color_target if cls_id == target_class_id else color_all

        # Reshape (4, 2) → (4, 1, 2) int32 for cv2.polylines
        pts = corners_all[i].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(annotated, [pts], isClosed=True,
                      color=color, thickness=line_thickness)

        if cls_id == target_class_id:
            n_target += 1

    # Overlay detection count in top-left corner
    label   = f'ships:{n_target}'
    font    = cv2.FONT_HERSHEY_SIMPLEX
    scale   = max(0.3, img_bgr.shape[0] / 800.0 * 0.5)
    thick   = max(1, line_thickness - 1)
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thick)
    margin = 2
    cv2.rectangle(annotated,
                  (0, 0),
                  (tw + 2 * margin, th + 2 * margin + baseline),
                  (0, 0, 0), -1)
    cv2.putText(annotated, label,
                (margin, th + margin),
                font, scale, (255, 255, 255), thick, cv2.LINE_AA)

    return annotated


# ---------------------------------------------------------------------------
# Multi-GSD comparison figure
# ---------------------------------------------------------------------------

def make_gsd_comparison_figure(
    original_img_bgr: np.ndarray,
    gsd_labels: list,
    resampled_images: list,
    annotated_images: list,
    detection_counts: list,
    image_stem: str = '',
) -> plt.Figure:
    """
    Create a 2-row side-by-side comparison figure for one image at multiple GSDs.

    Row 0 — Resampled images (shows resolution degradation as blurriness).
    Row 1 — Annotated images (OBB predictions drawn; upscaled to 800px for display).

    All subplot cells are the same figure size regardless of actual pixel
    dimensions, so resolution degradation is visible as blurriness rather than
    as a smaller image.

    Parameters
    ----------
    original_img_bgr : np.ndarray
        The original 800×800 image in BGR, used for display only (not modified).
    gsd_labels : list of str
        Human-readable GSD labels, e.g. ``['0.5m', '1.0m', '1.5m', '3.0m']``.
        Length must equal ``len(resampled_images)``.
    resampled_images : list of np.ndarray
        Images at each resolution (BGR uint8).  First entry is the original.
    annotated_images : list of np.ndarray
        Corresponding annotated images (BGR uint8, already upscaled to 800px
        for display consistency).  Same length as ``resampled_images``.
    detection_counts : list of int
        Ship detection count at each GSD.  Same length.
    image_stem : str
        Image filename stem (without extension) for the figure title.

    Returns
    -------
    matplotlib.figure.Figure
        The assembled figure.  Caller is responsible for saving (``fig.savefig``)
        and closing (``plt.close(fig)``).

    Notes
    -----
    Images are converted from BGR to RGB for matplotlib display inside
    this function.  The input arrays are not modified.
    """
    n = len(gsd_labels)
    assert len(resampled_images) == n, 'gsd_labels and resampled_images must match'
    assert len(annotated_images) == n, 'gsd_labels and annotated_images must match'
    assert len(detection_counts) == n, 'gsd_labels and detection_counts must match'

    fig, axes = plt.subplots(2, n, figsize=(5 * n, 10))

    for col, (lbl, res_bgr, ann_bgr, n_det) in enumerate(
            zip(gsd_labels, resampled_images, annotated_images, detection_counts)):

        h, w = res_bgr.shape[:2]

        # Row 0: resampled (no annotations)
        ax0 = axes[0, col]
        ax0.imshow(cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB))
        ax0.set_title(f'{lbl} GSD\n{w}×{h} px', fontsize=10)
        ax0.axis('off')

        # Row 1: annotated (upscaled to 800px for uniform display size)
        ax1 = axes[1, col]
        ax1.imshow(cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB))
        ax1.set_title(f'{n_det} ship det.', fontsize=10)
        ax1.axis('off')

    # Row labels on leftmost column
    axes[0, 0].set_ylabel('Resampled\n(no annotations)', fontsize=10,
                          labelpad=6, rotation=90, va='center')
    axes[1, 0].set_ylabel('Annotated\n(ship detections)', fontsize=10,
                          labelpad=6, rotation=90, va='center')

    stem = image_stem if image_stem else 'image'
    fig.suptitle(
        f'Resolution Degradation Study — {stem}\n'
        'YOLOv11n-OBB fine-tuned on DIOR-R (ship = class 13)',
        fontsize=11, fontweight='bold'
    )
    plt.tight_layout()

    return fig
