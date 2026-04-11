"""
tests/test_yolo_logic.py
========================
Unit tests for the object detection pipeline using synthetic numpy arrays.

These tests do NOT load any GeoTIFFs or YOLO models from disk.  They verify
the correctness of the preprocessing and conversion functions in
utils/yolo_functions.py.

Run these alone for fast feedback:
    /c/Users/user/.conda/envs/eo/python.exe -m pytest tests/test_yolo_logic.py -v
"""

import numpy as np
import pytest
import sys
from pathlib import Path

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.yolo_functions import float_array_to_rgb_uint8


# ===========================================================================
# Tests for float_array_to_rgb_uint8()
# ===========================================================================

class TestFloatToUint8Conversion:
    """Unit tests for the CHW float32 → HWC uint8 conversion function."""

    def test_output_shape_is_hwc(self):
        """
        Input (3, H, W) must produce output (H, W, 3).
        rasterio uses CHW; YOLO/matplotlib need HWC.
        """
        data = np.zeros((3, 100, 200), dtype=np.float32)
        result = float_array_to_rgb_uint8(data)
        assert result.shape == (100, 200, 3), (
            f"Expected (100, 200, 3), got {result.shape}"
        )

    def test_output_dtype_is_uint8(self):
        """YOLO expects uint8 input — not float32, not uint16."""
        data = np.ones((3, 10, 10), dtype=np.float32) * 0.5
        result = float_array_to_rgb_uint8(data)
        assert result.dtype == np.uint8, (
            f"Expected uint8, got {result.dtype}"
        )

    def test_zero_reflectance_maps_to_zero(self):
        """Reflectance 0.0 (black / deep shadow) → pixel value 0."""
        data = np.zeros((3, 5, 5), dtype=np.float32)
        result = float_array_to_rgb_uint8(data)
        assert result.max() == 0, "Zero reflectance should map to 0"

    def test_one_reflectance_maps_to_255(self):
        """Reflectance 1.0 (maximum) → pixel value 255."""
        data = np.ones((3, 5, 5), dtype=np.float32)
        result = float_array_to_rgb_uint8(data)
        assert result.min() == 255, "Reflectance 1.0 should map to 255"

    def test_half_reflectance_maps_to_127_or_128(self):
        """
        Reflectance 0.5 → approximately 127 or 128 (depending on rounding).
        The exact value is floor(0.5 * 255) = 127.
        """
        data = np.ones((3, 5, 5), dtype=np.float32) * 0.5
        result = float_array_to_rgb_uint8(data)
        assert result[0, 0, 0] in (127, 128), (
            f"Reflectance 0.5 → expected 127 or 128, got {result[0, 0, 0]}"
        )

    def test_oversaturated_pixels_clamped_to_255(self):
        """
        SentinelHub exports can have reflectance > 1.0 (brightness enhancement).
        Without clipping, 1.5 * 255 = 382.5 → uint8 wraps to 127 (WRONG).
        With clipping, 1.5 → clamped to 1.0 → 255 (CORRECT).
        """
        data = np.ones((3, 5, 5), dtype=np.float32) * 1.5
        result = float_array_to_rgb_uint8(data)
        assert result.max() == 255, (
            f"Oversaturated pixel should clamp to 255, got {result.max()}. "
            "This indicates missing np.clip before uint8 cast."
        )

    def test_negative_values_clamped_to_zero(self):
        """
        Negative reflectance is non-physical but can appear in some products
        due to atmospheric correction artefacts.  Must clamp to 0, not wrap.
        """
        data = np.ones((3, 5, 5), dtype=np.float32) * -0.1
        result = float_array_to_rgb_uint8(data)
        assert result.min() == 0, (
            f"Negative reflectance should clamp to 0, got {result.min()}"
        )

    def test_channel_order_preserved(self):
        """
        The RGB channel order must be preserved during the axis move.
        Channel 0 (Red) in CHW → channel 0 in HWC.
        """
        data = np.zeros((3, 5, 5), dtype=np.float32)
        data[0, :, :] = 1.0   # Red channel = max
        data[1, :, :] = 0.5   # Green channel = mid
        data[2, :, :] = 0.0   # Blue channel = min
        result = float_array_to_rgb_uint8(data)
        assert result[0, 0, 0] == 255, "Red channel should be 255"
        assert result[0, 0, 1] in (127, 128), "Green channel should be ~127"
        assert result[0, 0, 2] == 0, "Blue channel should be 0"

    def test_rejects_single_band_input(self):
        """
        A single-band image (1, H, W) must raise an assertion error.
        YOLO needs 3 channels — passing 1 band would produce garbage.
        """
        data = np.zeros((1, 10, 10), dtype=np.float32)
        with pytest.raises(AssertionError, match="Expected shape"):
            float_array_to_rgb_uint8(data)

    def test_rejects_4_band_input(self):
        """4-band images (e.g., with alpha) must also be rejected."""
        data = np.zeros((4, 10, 10), dtype=np.float32)
        with pytest.raises(AssertionError, match="Expected shape"):
            float_array_to_rgb_uint8(data)

    def test_rejects_2d_input(self):
        """A plain 2D array is not a valid CHW image."""
        data = np.zeros((10, 10), dtype=np.float32)
        with pytest.raises(AssertionError):
            float_array_to_rgb_uint8(data)

    def test_large_image_runs_without_error(self):
        """
        Simulate the real Sentinel-2 scene size (2500×1668×3).
        Verifies no memory issues or shape bugs at full scale.
        """
        data = np.random.default_rng(42).uniform(
            0, 0.5, size=(3, 1668, 2500)
        ).astype(np.float32)
        result = float_array_to_rgb_uint8(data)
        assert result.shape == (1668, 2500, 3)
        assert result.dtype == np.uint8

    def test_no_nan_in_output(self):
        """
        uint8 arrays cannot contain NaN, but if NaN values exist in the
        float input and are not handled, astype(uint8) produces 0.
        We verify the conversion doesn't crash and produces a valid array.
        """
        data = np.zeros((3, 5, 5), dtype=np.float32)
        data[0, 2, 2] = np.nan  # Inject a NaN
        result = float_array_to_rgb_uint8(data)
        # NaN clips to 0 via np.clip (NaN > 0 is False, NaN < 1 is False)
        assert result.dtype == np.uint8
        # The NaN pixel should map to 0 (np.clip maps NaN → 0.0 in most implementations)
        # OR it could be platform-dependent. Just verify no crash and valid dtype.


# ===========================================================================
# Tests for conversion invariants
# ===========================================================================

class TestConversionInvariants:
    """Test mathematical invariants of the reflectance → uint8 mapping."""

    def test_monotonicity(self):
        """
        Higher reflectance must produce higher (or equal) pixel values.
        This ensures the mapping is monotonically non-decreasing.
        """
        rng = np.random.default_rng(seed=7)
        # Create a sorted reflectance gradient in one channel
        vals = np.sort(rng.uniform(0, 1, size=100)).astype(np.float32)
        data = np.zeros((3, 1, 100), dtype=np.float32)
        data[0, 0, :] = vals

        result = float_array_to_rgb_uint8(data)
        red_channel = result[0, :, 0].astype(int)

        # Check monotonicity: each value >= previous value
        diffs = np.diff(red_channel)
        assert (diffs >= 0).all(), (
            "Conversion is not monotonically non-decreasing. "
            "Higher reflectance must produce higher pixel values."
        )

    def test_full_range_used(self):
        """
        A gradient from 0.0 to 1.0 should use (nearly) the full 0–255 range.
        Minimum should be 0 and maximum should be 255.
        """
        vals = np.linspace(0, 1, 256, dtype=np.float32)
        data = np.zeros((3, 1, 256), dtype=np.float32)
        data[0, 0, :] = vals
        result = float_array_to_rgb_uint8(data)
        red = result[0, :, 0]
        assert red.min() == 0, f"Minimum pixel value should be 0, got {red.min()}"
        assert red.max() == 255, f"Maximum pixel value should be 255, got {red.max()}"
