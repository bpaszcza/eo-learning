"""
run_tests.py
============
Convenience script to run the NDVI test suite from the project root.

WHY THIS FILE EXISTS:
    On Windows with conda, pytest.exe can crash with an Access Violation (0xC0000005)
    when rasterio/GDAL DLLs are not on PATH.  Running pytest via 'python -m pytest'
    inside this script sets the required PATH environment variables first.

USAGE:
    From the project root in Anaconda Prompt (eo env active):
        python run_tests.py

    Or from Git Bash / any shell:
        /c/Users/user/.conda/envs/eo/python.exe run_tests.py

OPTIONS (pass as arguments after the script name):
    run_tests.py -v             → verbose (default: already set in pytest.ini)
    run_tests.py --html=...     → custom report path
    run_tests.py -k test_logic  → run only tests matching 'test_logic'

OUTPUT:
    tests/outputs/report_full.html   — self-contained HTML report (open in browser)
    tests/outputs/ndvi_map.png       — NDVI map visualisation
    tests/outputs/ndvi_histogram.png — NDVI distribution histogram
    tests/outputs/ndvi_comparison.png       — Validation vs SentinelHub reference
    tests/outputs/ndvi_vs_true_color.png    — Side-by-side True Color comparison
    tests/outputs/ndvi_computed_test.tiff   — GeoTIFF roundtrip test output
"""

import subprocess
import sys
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Resolve the project root (this file lives at the repo root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.resolve()
REPORT_PATH  = PROJECT_ROOT / 'tests' / 'outputs' / 'report_full.html'

# ---------------------------------------------------------------------------
# Set the required PATH for GDAL / rasterio DLLs
# ---------------------------------------------------------------------------
# These additions prevent the Access Violation crash that occurs when
# Windows cannot locate rasterio's native DLL dependencies.
EO_ENV = r'C:\Users\user\.conda\envs\eo'
env = os.environ.copy()
env['PATH'] = (
    f'{EO_ENV};'
    f'{EO_ENV}\\Library\\bin;'
    f'{EO_ENV}\\Scripts;'
    f'{EO_ENV}\\Library\\mingw-w64\\bin;'
    f'{EO_ENV}\\Lib\\site-packages\\torch\\lib;'
    + env.get('PATH', '')
)
env['PYTHONPATH'] = str(PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Build the pytest command
# ---------------------------------------------------------------------------
# Default: run all tests and generate an HTML report.
# The user can pass extra arguments to override or extend defaults.
extra_args = sys.argv[1:]   # pass-through any arguments the user provides

cmd = [
    sys.executable, '-m', 'pytest',
    '-v', '--tb=short', '-ra',
    f'--html={REPORT_PATH}',
    '--self-contained-html',
] + extra_args

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
print(f"Running: {' '.join(str(c) for c in cmd)}")
print(f"Working dir: {PROJECT_ROOT}")
print(f"Report will be saved to: {REPORT_PATH}")
print("-" * 72)

result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
sys.exit(result.returncode)
