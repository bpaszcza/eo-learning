"""
utils/sam_functions.py
======================
Pure functions for the SAM vs YOLO comparison notebook (Week 5).

Covers:
  - Converting a geographic bounding box to a rasterio pixel Window
  - Overlaying boolean masks on an RGB image with per-class colours
  - Assembling the final 3-panel comparison figure

All functions are pure (no notebook-level side effects) and operate on numpy
arrays or rasterio primitives so they can be imported and unit-tested
independently of Jupyter or any model runtime.

Intended import:
    from utils.sam_functions import (
        geo_bbox_to_pixel_window,
        overlay_masks_on_rgb,
        make_sam_yolo_comparison_figure,
    )
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import rasterio
from rasterio.windows import Window


# ---------------------------------------------------------------------------
# Geographic bbox → rasterio Window
# ---------------------------------------------------------------------------

def geo_bbox_to_pixel_window(
    transform,
    img_w: int,
    img_h: int,
    west: float,
    south: float,
    east: float,
    north: float,
) -> Window:
    """
    Convert a geographic bounding box to a rasterio Window in pixel space.

    Uses ``rasterio.transform.rowcol`` to map (lon, lat) corners to integer
    pixel indices, then clamps the result to the valid image extent.

    Parameters
    ----------
    transform : affine.Affine
        The rasterio affine transform of the source raster (from
        ``src.transform``).  The transform maps pixel (col, row) offsets to
        geographic (x, y) coordinates.
    img_w : int
        Image width in pixels (number of columns).
    img_h : int
        Image height in pixels (number of rows).
    west, south, east, north : float
        Geographic bounding box in the same CRS as ``transform`` (typically
        EPSG:4326 lon/lat for Sentinel-2).

    Returns
    -------
    rasterio.windows.Window
        Pixel-space window ``Window(col_off, row_off, width, height)`` ready
        to be passed to ``rasterio.open(...).read(window=window)``.

    Notes
    -----
    ``rasterio.transform.rowcol`` accepts xs and ys as separate sequences and
    returns (rows, cols) in pixel space.  We compute two corners:
      - NW corner (west, north) → gives the top-left pixel
      - SE corner (east, south) → gives the bottom-right pixel

    The result is clamped so the Window never exceeds the image extent.
    A zero-area window (e.g., bbox completely outside the raster) is valid
    and the caller should handle it gracefully.
    """
    # Map (lon, lat) → (row, col) using rasterio's inverse transform
    # rowcol takes xs (longitude) and ys (latitude) as positional args
    row_nw, col_nw = rasterio.transform.rowcol(transform, west,  north)
    row_se, col_se = rasterio.transform.rowcol(transform, east,  south)

    # Ensure NW is always top-left (row_min, col_min)
    row_min = int(min(row_nw, row_se))
    row_max = int(max(row_nw, row_se))
    col_min = int(min(col_nw, col_se))
    col_max = int(max(col_nw, col_se))

    # Clamp to valid image bounds
    row_min = max(0, min(row_min, img_h))
    row_max = max(0, min(row_max, img_h))
    col_min = max(0, min(col_min, img_w))
    col_max = max(0, min(col_max, img_w))

    return Window(
        col_off=col_min,
        row_off=row_min,
        width=max(0, col_max - col_min),
        height=max(0, row_max - row_min),
    )


# ---------------------------------------------------------------------------
# Mask overlay
# ---------------------------------------------------------------------------

def overlay_masks_on_rgb(
    rgb: np.ndarray,
    masks_dict: dict,
    prompt_colors: dict,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Blend boolean segmentation masks over a base RGB image.

    Each mask is rendered as a solid-colour tint at the specified opacity.
    Masks are applied in dictionary iteration order; later masks overwrite
    earlier ones in overlapping regions.

    Parameters
    ----------
    rgb : np.ndarray
        Base image, shape (H, W, 3), dtype uint8.
    masks_dict : dict
        ``{prompt_name: mask}`` where each mask is a bool (H, W) array.
        The spatial dimensions must match ``rgb``.
    prompt_colors : dict
        ``{prompt_name: (R, G, B)}`` tuple of uint8 colour values in [0, 255].
        Every key in ``masks_dict`` must have a corresponding entry here.
    alpha : float
        Opacity of the mask overlay in [0, 1].  ``alpha=0`` → invisible;
        ``alpha=1`` → fully opaque.  Default 0.4 gives a translucent tint.

    Returns
    -------
    np.ndarray
        Annotated copy of ``rgb``, same shape (H, W, 3) and dtype uint8.
        The input array is NOT modified.

    Raises
    ------
    ValueError
        If any mask has a different spatial shape from ``rgb``, or if
        ``alpha`` is outside [0, 1].

    Notes
    -----
    Blending formula for each masked pixel channel c:
        out[c] = clip( (1 - alpha) * base[c] + alpha * color[c], 0, 255 )

    We work in float32 internally to avoid uint8 arithmetic overflow, then
    cast back to uint8 at the end.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(
            f"Expected rgb shape (H, W, 3), got {rgb.shape}"
        )
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    H, W = rgb.shape[:2]
    result = rgb.astype(np.float32)  # copy; avoids modifying input

    for prompt, mask in masks_dict.items():
        if mask.shape != (H, W):
            raise ValueError(
                f"Mask for '{prompt}' has shape {mask.shape}, "
                f"expected ({H}, {W})"
            )
        color = np.array(prompt_colors[prompt], dtype=np.float32)  # (3,)
        # Boolean mask → pixel selector; apply blend formula
        result[mask] = (1.0 - alpha) * result[mask] + alpha * color

    return np.clip(result, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Side-by-side comparison figure
# ---------------------------------------------------------------------------

def make_sam_yolo_comparison_figure(
    base_rgb: np.ndarray,
    sam_composite_rgb: np.ndarray,
    yolo_annotated_rgb: np.ndarray,
    title: str = "",
    prompt_colors: dict = None,
) -> plt.Figure:
    """
    Create a 1×3 matplotlib figure comparing base image, SAM masks, YOLO boxes.

    Panel 1 — Base crop (no annotations).
    Panel 2 — SAM composite mask overlay (all text prompts coloured).
    Panel 3 — YOLO annotated image (OBB boxes drawn by annotate_obb_results).

    Parameters
    ----------
    base_rgb : np.ndarray
        Original port crop, (H, W, 3) uint8 RGB.
    sam_composite_rgb : np.ndarray
        Composite mask overlay from ``overlay_masks_on_rgb``, same shape.
    yolo_annotated_rgb : np.ndarray
        YOLO-annotated image (BGR-to-RGB converted), same shape.
    title : str
        Optional suptitle string.  Default: empty string (no suptitle).
    prompt_colors : dict or None
        ``{prompt_name: (R, G, B)}`` for the SAM legend.  If None, no legend
        is added to the SAM panel.

    Returns
    -------
    matplotlib.figure.Figure
        The assembled figure.  Caller is responsible for saving and closing.

    Notes
    -----
    All three panels use ``ax.imshow`` with ``origin='upper'`` (default).
    Axes ticks are suppressed.  The figure width is set to 18 inches so each
    panel is ~6 inches wide — sufficient for a 1080p display or print export.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    panels = [
        (base_rgb,           "Base Crop\n(Sentinel-2 True Color)"),
        (sam_composite_rgb,  "LangSAM\n(text-prompted, zero-shot)"),
        (yolo_annotated_rgb, "YOLOv11n-OBB\n(fine-tuned on DIOR-R)"),
    ]

    for ax, (img, panel_title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(panel_title, fontsize=12, fontweight="bold")
        ax.axis("off")

    # Optional legend on the SAM panel (axes[1])
    if prompt_colors:
        handles = [
            mpatches.Patch(
                facecolor=tuple(c / 255 for c in rgb),
                label=prompt,
                alpha=0.7,
            )
            for prompt, rgb in prompt_colors.items()
        ]
        axes[1].legend(
            handles=handles,
            loc="lower right",
            fontsize=9,
            framealpha=0.8,
        )

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)

    plt.tight_layout()
    return fig
