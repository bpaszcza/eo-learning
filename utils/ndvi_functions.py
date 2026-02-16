"""
utils/ndvi_functions.py
=======================
Pure functions extracted from notebooks/01_NDVI.ipynb.

These functions encapsulate the notebook's core computational logic so it
can be imported and unit-tested independently of Jupyter and rasterio file
handles.  All functions operate on numpy arrays — none perform disk I/O
except load_band() and save_ndvi_geotiff().

Intended import:
    from utils.ndvi_functions import (
        build_valid_mask, compute_ndvi, load_band,
        validate_band_alignment, save_ndvi_geotiff, compute_mae
    )
"""

import numpy as np
from pathlib import Path
import rasterio


# ---------------------------------------------------------------------------
# Nodata masking
# ---------------------------------------------------------------------------

def build_valid_mask(b04: np.ndarray, b08: np.ndarray) -> np.ndarray:
    """
    Identify valid (non-fill, non-NaN) pixels using OR logic.

    SentinelHub exports float32 GeoTIFFs where:
      - Pixels INSIDE valid scene: values in [~0.02, ~0.90]
      - Pixels OUTSIDE scene footprint: exactly 0.0 (fill / no-acquisition)
      - No nodata value is registered in the file header

    A pixel is VALID if EITHER band is non-zero AND NEITHER band is NaN.
    We use OR (not AND) because real dark water pixels can have one band
    very close to 0 but the other band clearly non-zero.  Fill pixels have
    BOTH bands simultaneously at exactly 0.0.

    Parameters
    ----------
    b04 : np.ndarray
        Red band array, float32, values in [0.0, ~1.0].
    b08 : np.ndarray
        NIR band array, float32, values in [0.0, ~1.0].

    Returns
    -------
    np.ndarray
        Boolean mask, same shape as inputs.  True = pixel has real data.
    """
    # OR logic: valid if either band has a non-zero reflectance value
    valid_nonzero = (b04 != 0.0) | (b08 != 0.0)
    # NaN guard: reject any pixel where either band is NaN
    nan_free = ~(np.isnan(b04) | np.isnan(b08))
    return valid_nonzero & nan_free


# ---------------------------------------------------------------------------
# NDVI computation
# ---------------------------------------------------------------------------

def compute_ndvi(b04: np.ndarray, b08: np.ndarray,
                 valid_mask: np.ndarray) -> np.ndarray:
    """
    Compute NDVI = (B08 - B04) / (B08 + B04) for valid pixels.

    Invalid pixels (where valid_mask is False) and denominator-zero pixels
    are left as NaN.  NaN is the correct nodata sentinel here because 0.0 is
    a real NDVI value for built-up/concrete surfaces.

    Parameters
    ----------
    b04 : np.ndarray
        Red band, float32.
    b08 : np.ndarray
        NIR band, float32.
    valid_mask : np.ndarray
        Boolean mask from build_valid_mask().  True = compute NDVI here.

    Returns
    -------
    np.ndarray
        Float32 NDVI array, same shape as inputs.  NaN where invalid.
    """
    b04_f = b04.astype(np.float32)
    b08_f = b08.astype(np.float32)

    # Pre-allocate output initialised to NaN (fill value for all pixels)
    ndvi = np.full(b04_f.shape, fill_value=np.nan, dtype=np.float32)

    # Belt-and-suspenders: also exclude pixels where denominator == 0
    # (valid_mask already catches most of these, but this handles the
    # edge case where both bands are tiny but non-zero and sum to exactly 0)
    denom = b08_f + b04_f
    compute_mask = valid_mask & (denom != 0.0)

    # Suppress numpy RuntimeWarnings inside this block only.
    # errstate is a context manager — it restores the previous warn state on exit.
    with np.errstate(divide='ignore', invalid='ignore'):
        ndvi[compute_mask] = (
            (b08_f[compute_mask] - b04_f[compute_mask]) / denom[compute_mask]
        )

    return ndvi


# ---------------------------------------------------------------------------
# Rasterio I/O helpers
# ---------------------------------------------------------------------------

def load_band(path: Path) -> tuple:
    """
    Load a single-band GeoTIFF and return (array, profile).

    Parameters
    ----------
    path : Path
        Absolute path to the GeoTIFF file.

    Returns
    -------
    array : np.ndarray
        2D float32 array, shape (height, width).
    profile : dict
        Full rasterio profile: driver, crs, transform, width, height,
        count, dtype, nodata, compress (if present).
    """
    with rasterio.open(path) as src:
        array = src.read(1)          # rasterio uses 1-based band indexing
        profile = src.profile.copy()
    return array, profile


def validate_band_alignment(b04: np.ndarray, b08: np.ndarray,
                             profile_04: dict, profile_08: dict) -> None:
    """
    Assert that two bands are spatially aligned.

    Checks: identical pixel dimensions, same CRS, same geotransform.
    Raises AssertionError with a descriptive message if any check fails.
    Mirrors the spatial consistency checks in Cell 6 of the notebook.

    Parameters
    ----------
    b04, b08 : np.ndarray
        Band arrays to compare.
    profile_04, profile_08 : dict
        rasterio profiles for each band.
    """
    assert b04.shape == b08.shape, (
        f"Shape mismatch: B04={b04.shape}, B08={b08.shape}. "
        "Bands must have identical pixel dimensions."
    )
    assert profile_04['crs'] == profile_08['crs'], (
        f"CRS mismatch: B04={profile_04['crs']}, B08={profile_08['crs']}."
    )
    assert profile_04['transform'] == profile_08['transform'], (
        "Geotransform mismatch — bands are not pixel-aligned."
    )


def save_ndvi_geotiff(ndvi: np.ndarray, out_path: Path,
                      reference_profile: dict) -> None:
    """
    Write an NDVI array to a GeoTIFF, preserving CRS and geotransform.

    Output profile: float32, single band, nodata=NaN, LZW compression.
    CRS and geotransform are copied from the reference_profile (B04).

    Parameters
    ----------
    ndvi : np.ndarray
        2D float32 NDVI array.
    out_path : Path
        Destination path for the output GeoTIFF.
    reference_profile : dict
        rasterio profile from the source band (B04).
        CRS, transform, width, height are preserved.
    """
    out_profile = reference_profile.copy()
    out_profile.update({
        'dtype':    'float32',
        'count':    1,
        'nodata':   float('nan'),   # NaN not 0.0 — 0.0 is real built-up NDVI
        'compress': 'lzw',          # Lossless, universally supported
        'driver':   'GTiff',
    })
    with rasterio.open(out_path, 'w', **out_profile) as dst:
        dst.write(ndvi, 1)          # 1-based band index


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------

def compute_mae(array_a: np.ndarray, array_b: np.ndarray,
                mask: np.ndarray) -> float:
    """
    Mean Absolute Error between two arrays over a boolean mask.

    Parameters
    ----------
    array_a, array_b : np.ndarray
        Arrays to compare.  Must have the same shape.
    mask : np.ndarray
        Boolean mask — True = include pixel in the comparison.

    Returns
    -------
    float
        Mean absolute error over all masked pixels.
    """
    diff = array_a[mask].astype(np.float64) - array_b[mask].astype(np.float64)
    return float(np.abs(diff).mean())
