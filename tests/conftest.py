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
import os

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so that 'utils' is importable.
# This is needed when pytest is run from the project root directory.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent   # eo-learning/
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Fix PyTorch DLL loading on Windows (git-bash / non-activated-conda context)
# ---------------------------------------------------------------------------
# PyTorch's torch\__init__.py uses LoadLibraryExW with
# LOAD_LIBRARY_SEARCH_DEFAULT_DIRS flag, which ignores PATH but respects
# directories added via os.add_dll_directory().  We must also suppress the
# OpenMP duplicate-init error that arises when both conda's and torch's
# OpenMP runtimes are found on the DLL search path.
#
# This block runs at conftest import time — before any test or fixture
# attempts to import torch/ultralytics.
if sys.platform == 'win32':
    import ctypes
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    EO_ENV = Path(r'C:\Users\user\.conda\envs\eo')
    _torch_lib = EO_ENV / 'Lib' / 'site-packages' / 'torch' / 'lib'
    _dll_dirs = [_torch_lib, EO_ENV, EO_ENV / 'Library' / 'bin', EO_ENV / 'DLLs']
    if hasattr(os, 'add_dll_directory'):
        for d in _dll_dirs:
            if d.exists():
                os.add_dll_directory(str(d))
    # Prepend to PATH for LoadLibraryW fallback
    _extra = ';'.join(str(d) for d in _dll_dirs if d.exists())
    os.environ['PATH'] = _extra + ';' + os.environ.get('PATH', '')
    # Pre-load torch DLLs via ctypes before torch.__init__ tries LoadLibraryExW.
    # Loading them with ctypes.CDLL first makes them available in the process,
    # so torch's subsequent LoadLibraryExW finds them already loaded.
    # fbgemm.dll must come after c10.dll (it depends on c10) but before
    # torch_cpu.dll (which depends on fbgemm); missing it causes WinError 127.
    for _dll_name in ['c10.dll', 'fbgemm.dll', 'torch_cpu.dll',
                       'torch_global_deps.dll', 'torch.dll',
                       'uv.dll', 'shm.dll', 'torch_python.dll']:
        _dll_path = _torch_lib / _dll_name
        if _dll_path.exists():
            try:
                ctypes.CDLL(str(_dll_path))
            except OSError:
                pass  # Non-critical — torch will try again itself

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
