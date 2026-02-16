"""
tests/conftest.py
=================
Shared pytest fixtures for the NDVI test suite.

All fixtures that load GeoTIFF data are SESSION-scoped, meaning the
expensive disk-read happens ONCE per pytest run regardless of how many
test functions use the fixture.  This keeps the full suite under 2 minutes.

Educational note: pytest fixtures are dependency-injected automatically.
Any test function that declares a fixture name as a parameter receives
its value — no boilerplate setUp/tearDown needed.

Usage:
    pytest tests/ -v
    pytest tests/ --html=tests/outputs/report.html --self-contained-html
"""

import pytest
import numpy as np
from pathlib import Path
import sys

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so that 'utils' is importable.
# This is needed when pytest is run from the project root directory.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent   # eo-learning/
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Constants — scene directory and filename prefix
# ---------------------------------------------------------------------------
SCENE_DIR = (
    PROJECT_ROOT / 'data' / 'sentinel2' / '2026-02-03-00_00_Gdynia'
)
PREFIX = '2026-02-03-00_00_2026-02-03-23_59_Sentinel-2_L2A_'
OUTPUTS_DIR = Path(__file__).parent / 'outputs'


# ===========================================================================
# Path fixtures
# ===========================================================================

@pytest.fixture(scope='session')
def scene_dir():
    """Absolute path to the Gdynia scene directory.  Fails early if missing."""
    assert SCENE_DIR.exists(), (
        f"Gdynia scene directory not found:\n  {SCENE_DIR}\n"
        "Ensure data/sentinel2/2026-02-03-00_00_Gdynia/ is present."
    )
    return SCENE_DIR


@pytest.fixture(scope='session')
def b04_path(scene_dir):
    """Path to B04 (Red band) GeoTIFF."""
    return scene_dir / f'{PREFIX}B04_(Raw).tiff'


@pytest.fixture(scope='session')
def b08_path(scene_dir):
    """Path to B08 (NIR band) GeoTIFF."""
    return scene_dir / f'{PREFIX}B08_(Raw).tiff'


@pytest.fixture(scope='session')
def ndvi_ref_path(scene_dir):
    """Path to SentinelHub pre-computed NDVI reference GeoTIFF."""
    return scene_dir / f'{PREFIX}NDVI.tiff'


@pytest.fixture(scope='session')
def scl_path(scene_dir):
    """Path to Scene Classification Layer GeoTIFF."""
    return scene_dir / f'{PREFIX}Scene_classification_map_.tiff'


@pytest.fixture(scope='session')
def true_color_path(scene_dir):
    """Path to True Color composite GeoTIFF."""
    return scene_dir / f'{PREFIX}True_color.tiff'


@pytest.fixture(scope='session')
def outputs_dir():
    """
    Path to tests/outputs/ — created if it doesn't exist.
    All test artifact files (PNGs, TIFFs, HTML report) are saved here.
    """
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUTS_DIR


# ===========================================================================
# Data fixtures — loaded once per session
# ===========================================================================

@pytest.fixture(scope='session')
def gdynia_bands(b04_path, b08_path):
    """
    Load B04 and B08 arrays and profiles from the real Gdynia TIFFs.

    Returns
    -------
    dict with keys:
        b04 : np.ndarray  (height, width) float32
        b08 : np.ndarray  (height, width) float32
        profile_04 : dict  rasterio profile for B04
        profile_08 : dict  rasterio profile for B08
    """
    from utils.ndvi_functions import load_band
    b04, p04 = load_band(b04_path)
    b08, p08 = load_band(b08_path)
    return {'b04': b04, 'b08': b08, 'profile_04': p04, 'profile_08': p08}


@pytest.fixture(scope='session')
def gdynia_ndvi(gdynia_bands):
    """
    Compute the full NDVI array from real Gdynia bands.

    This computation is done ONCE per session (session-scope).
    It is the most expensive fixture (~2–5 seconds), but subsequent
    tests that use it get the cached result instantly.

    Returns
    -------
    dict with keys:
        ndvi : np.ndarray  float32, NaN where invalid
        valid_mask : np.ndarray  boolean, True where pixel has real data
    """
    from utils.ndvi_functions import build_valid_mask, compute_ndvi
    b04  = gdynia_bands['b04']
    b08  = gdynia_bands['b08']
    mask = build_valid_mask(b04, b08)
    ndvi = compute_ndvi(b04, b08, mask)
    return {'ndvi': ndvi, 'valid_mask': mask}


@pytest.fixture(scope='session')
def gdynia_ndvi_ref(ndvi_ref_path):
    """
    Load SentinelHub's pre-computed NDVI reference array.

    Returns
    -------
    dict with keys:
        ndvi_ref : np.ndarray  float32 reference NDVI from SentinelHub
        profile  : dict        rasterio profile
    """
    from utils.ndvi_functions import load_band
    ndvi_ref, profile = load_band(ndvi_ref_path)
    return {'ndvi_ref': ndvi_ref, 'profile': profile}


@pytest.fixture(scope='session')
def gdynia_scl(scl_path):
    """
    Load Scene Classification Layer as a float32 array.

    Note: SentinelHub exports SCL as float32, not the native uint8.
    Integer class comparisons like (scl == 6.0) still work correctly
    because integer values stored as float32 are exact.
    """
    from utils.ndvi_functions import load_band
    scl, _ = load_band(scl_path)
    return scl
