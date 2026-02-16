"""
tests/test_ndvi_logic.py
========================
Unit tests for NDVI core logic using small synthetic numpy arrays.

These tests do NOT load any GeoTIFFs from disk.  They verify the
mathematical correctness and edge-case handling of the functions in
utils/ndvi_functions.py.

Why synthetic data for unit tests?
  - Deterministic: we know the exact expected output
  - Fast: no disk I/O, no file parsing (runs in ~2 seconds)
  - Isolated: failures point to the math, not the data files

Run these alone to verify the logic before running the full suite:
    pytest tests/test_ndvi_logic.py -v

Each test covers exactly ONE behaviour — this makes failure messages
self-explanatory even for someone new to pytest.
"""

import numpy as np
import pytest

from utils.ndvi_functions import build_valid_mask, compute_ndvi


# ===========================================================================
# Tests for build_valid_mask()
# ===========================================================================

class TestBuildValidMask:
    """Unit tests for the OR-logic nodata masking function."""

    def test_both_nonzero_is_valid(self):
        """A pixel where both bands are nonzero must be valid (True)."""
        b04 = np.array([[0.1, 0.2]], dtype=np.float32)
        b08 = np.array([[0.3, 0.4]], dtype=np.float32)
        mask = build_valid_mask(b04, b08)
        assert mask.all(), "Both-nonzero pixels should all be valid (True)"

    def test_both_zero_is_invalid(self):
        """
        A pixel where BOTH bands are exactly 0.0 must be invalid (False).
        This is the SentinelHub fill-pixel convention — scenes are padded
        to a rectangular extent with 0.0 outside the actual swath.
        """
        b04 = np.array([[0.0, 0.0]], dtype=np.float32)
        b08 = np.array([[0.0, 0.0]], dtype=np.float32)
        mask = build_valid_mask(b04, b08)
        assert not mask.any(), "Both-zero pixels are fill pixels — must be invalid"

    def test_one_zero_one_nonzero_is_valid(self):
        """
        OR logic: if EITHER band is nonzero, the pixel is valid.

        This correctly handles dark water where B04 might be very close
        to 0 but B08 is still measurably nonzero (or vice versa).
        Using AND logic here would falsely discard valid dark pixels.
        """
        b04_zero = np.array([[0.0]], dtype=np.float32)   # zero Red
        b08_nz   = np.array([[0.05]], dtype=np.float32)  # nonzero NIR
        mask1 = build_valid_mask(b04_zero, b08_nz)
        assert mask1[0, 0], "OR logic: nonzero B08 makes pixel valid even if B04=0"

        b04_nz   = np.array([[0.03]], dtype=np.float32)  # nonzero Red
        b08_zero = np.array([[0.0]], dtype=np.float32)   # zero NIR
        mask2 = build_valid_mask(b04_nz, b08_zero)
        assert mask2[0, 0], "OR logic: nonzero B04 makes pixel valid even if B08=0"

    def test_nan_in_b04_makes_invalid(self):
        """A NaN in B04 must produce an invalid pixel, regardless of B08."""
        b04 = np.array([[np.nan]], dtype=np.float32)
        b08 = np.array([[0.3]], dtype=np.float32)
        mask = build_valid_mask(b04, b08)
        assert not mask[0, 0], "NaN in B04 must make the pixel invalid"

    def test_nan_in_b08_makes_invalid(self):
        """A NaN in B08 must produce an invalid pixel, regardless of B04."""
        b04 = np.array([[0.1]], dtype=np.float32)
        b08 = np.array([[np.nan]], dtype=np.float32)
        mask = build_valid_mask(b04, b08)
        assert not mask[0, 0], "NaN in B08 must make the pixel invalid"

    def test_nan_overrides_nonzero(self):
        """Even if B04 has a valid nonzero reflectance, NaN in B08 invalidates the pixel."""
        b04 = np.array([[0.5]], dtype=np.float32)   # clearly valid reflectance
        b08 = np.array([[np.nan]], dtype=np.float32)
        mask = build_valid_mask(b04, b08)
        assert not mask[0, 0], "NaN must override a nonzero value"

    def test_output_shape_matches_input(self):
        """Output mask must have the same shape as the input bands."""
        shape = (100, 200)
        b04 = np.ones(shape, dtype=np.float32) * 0.1
        b08 = np.ones(shape, dtype=np.float32) * 0.3
        mask = build_valid_mask(b04, b08)
        assert mask.shape == shape, f"Expected {shape}, got {mask.shape}"

    def test_output_dtype_is_bool(self):
        """The mask must be a boolean numpy array."""
        b04 = np.array([[0.1]], dtype=np.float32)
        b08 = np.array([[0.2]], dtype=np.float32)
        mask = build_valid_mask(b04, b08)
        assert mask.dtype == bool, f"Expected bool dtype, got {mask.dtype}"

    def test_mixed_array_correct_pattern(self):
        """
        Test a 2×3 array with a deliberate mix of valid, fill, and NaN pixels.

        Row 0: all valid (nonzero bands)
        Row 1:
          col 0 — fill pixel (both zero)        → False
          col 1 — valid pixel (both nonzero)    → True
          col 2 — NaN in B04                    → False
        """
        b04 = np.array([[0.1,   0.2, 0.3],
                        [0.0,   0.1, np.nan]], dtype=np.float32)
        b08 = np.array([[0.3,   0.4, 0.5],
                        [0.0,   0.4, 0.3  ]], dtype=np.float32)
        mask     = build_valid_mask(b04, b08)
        expected = np.array([[True,  True, True],
                             [False, True, False]])
        np.testing.assert_array_equal(
            mask, expected,
            err_msg="Mixed 2×3 mask does not match expected pattern"
        )


# ===========================================================================
# Tests for compute_ndvi()
# ===========================================================================

class TestComputeNDVI:
    """Unit tests for the NDVI formula and its edge cases."""

    # Helper: build mask without writing it explicitly in every test
    @staticmethod
    def _mask(b04, b08):
        return build_valid_mask(b04, b08)

    def test_pure_vegetation_pixel(self):
        """
        Healthy vegetation: high NIR (B08=0.6), low Red (B04=0.1).

        Expected NDVI = (0.6 - 0.1) / (0.6 + 0.1) = 0.5 / 0.7 ≈ 0.71429

        Values like this appear in suburban parks around Gdynia port.
        """
        b04  = np.array([[0.1]], dtype=np.float32)
        b08  = np.array([[0.6]], dtype=np.float32)
        mask = self._mask(b04, b08)
        ndvi = compute_ndvi(b04, b08, mask)
        expected = (0.6 - 0.1) / (0.6 + 0.1)
        np.testing.assert_allclose(
            ndvi[0, 0], expected, rtol=1e-5,
            err_msg="Vegetation pixel NDVI formula is incorrect"
        )

    def test_water_pixel(self):
        """
        Open water: Red slightly absorbs (B04=0.05), NIR even lower (B08=0.02).
        NDVI = (0.02 - 0.05) / (0.02 + 0.05) = -0.03/0.07 ≈ -0.429

        Water NDVI must always be negative — this is the Baltic Sea check.
        """
        b04  = np.array([[0.05]], dtype=np.float32)
        b08  = np.array([[0.02]], dtype=np.float32)
        mask = self._mask(b04, b08)
        ndvi = compute_ndvi(b04, b08, mask)
        assert ndvi[0, 0] < 0.0, (
            f"Water pixel NDVI must be negative, got {ndvi[0, 0]:.4f}. "
            "Check that B04=Red and B08=NIR (not swapped)."
        )

    def test_built_up_pixel_near_zero(self):
        """
        Urban/concrete surface: similar Red and NIR reflectance.
        B04=0.3, B08=0.3 → NDVI = (0.3-0.3)/(0.3+0.3) = 0.0 exactly.

        This is why NaN (not 0.0) must be used as nodata — 0.0 is a real value.
        """
        b04  = np.array([[0.3]], dtype=np.float32)
        b08  = np.array([[0.3]], dtype=np.float32)
        mask = self._mask(b04, b08)
        ndvi = compute_ndvi(b04, b08, mask)
        np.testing.assert_allclose(
            ndvi[0, 0], 0.0, atol=1e-6,
            err_msg="Equal bands should give NDVI = 0.0"
        )

    def test_fill_pixel_becomes_nan(self):
        """
        A fill pixel (both bands == 0.0) must produce NaN in the output.

        This is the core nodata contract: invalid input → NaN output.
        If this test fails, fill pixels would contaminate statistics.
        """
        b04  = np.array([[0.0]], dtype=np.float32)
        b08  = np.array([[0.0]], dtype=np.float32)
        mask = self._mask(b04, b08)
        ndvi = compute_ndvi(b04, b08, mask)
        assert np.isnan(ndvi[0, 0]), (
            "Fill pixel (both bands zero) must produce NaN in the NDVI output"
        )

    def test_ndvi_range_is_bounded(self):
        """
        All valid NDVI values must lie in [-1.0, +1.0].

        This is a mathematical property of any normalised ratio.
        We test it with 50×50 random reflectance values in [0.01, 0.9].
        """
        rng  = np.random.default_rng(seed=0)
        b04  = rng.uniform(0.01, 0.9, size=(50, 50)).astype(np.float32)
        b08  = rng.uniform(0.01, 0.9, size=(50, 50)).astype(np.float32)
        mask = self._mask(b04, b08)
        ndvi = compute_ndvi(b04, b08, mask)
        valid = ndvi[~np.isnan(ndvi)]
        assert valid.min() >= -1.0 - 1e-6, f"NDVI below -1: {valid.min():.6f}"
        assert valid.max() <=  1.0 + 1e-6, f"NDVI above +1: {valid.max():.6f}"

    def test_output_dtype_is_float32(self):
        """
        NDVI output must be float32 (not float64).

        float32 uses half the memory of float64 and provides more than
        enough precision for NDVI (4 decimal places is sufficient).
        """
        b04  = np.array([[0.1, 0.2]], dtype=np.float32)
        b08  = np.array([[0.4, 0.3]], dtype=np.float32)
        mask = self._mask(b04, b08)
        ndvi = compute_ndvi(b04, b08, mask)
        assert ndvi.dtype == np.float32, (
            f"Expected float32 output dtype, got {ndvi.dtype}"
        )

    def test_output_shape_matches_input(self):
        """NDVI array must have the same spatial shape as the input bands."""
        shape = (64, 128)
        b04   = np.ones(shape, dtype=np.float32) * 0.2
        b08   = np.ones(shape, dtype=np.float32) * 0.4
        mask  = self._mask(b04, b08)
        ndvi  = compute_ndvi(b04, b08, mask)
        assert ndvi.shape == shape, f"Shape mismatch: expected {shape}, got {ndvi.shape}"

    def test_no_spurious_runtimewarning(self, recwarn):
        """
        Computing NDVI on a mix of valid and fill pixels must NOT raise
        numpy RuntimeWarnings (divide-by-zero, invalid value).

        The np.errstate context manager inside compute_ndvi() suppresses
        these expected warnings cleanly.  If this test fails, it means
        errstate is not working and warnings are leaking into the output.
        """
        b04 = np.array([[0.0, 0.1, 0.5]], dtype=np.float32)
        b08 = np.array([[0.0, 0.3, 0.6]], dtype=np.float32)
        mask = self._mask(b04, b08)
        compute_ndvi(b04, b08, mask)
        rw = [w for w in recwarn.list if issubclass(w.category, RuntimeWarning)]
        assert len(rw) == 0, f"Unexpected RuntimeWarnings: {rw}"

    def test_antisymmetry_property(self):
        """
        Mathematical property: swapping B04 and B08 must negate NDVI.

        ndvi(b04, b08) = (b08 - b04) / (b08 + b04)
        ndvi(b08, b04) = (b04 - b08) / (b04 + b08)  ← the negation

        If this fails, the formula is wrong (bands may be misassigned).
        """
        b04  = np.array([[0.2]], dtype=np.float32)
        b08  = np.array([[0.5]], dtype=np.float32)
        mask = build_valid_mask(b04, b08)

        ndvi_normal  = compute_ndvi(b04, b08, mask)
        ndvi_swapped = compute_ndvi(b08, b04, mask)
        np.testing.assert_allclose(
            ndvi_normal[0, 0], -ndvi_swapped[0, 0], atol=1e-6,
            err_msg="NDVI should be antisymmetric when bands are swapped"
        )

    def test_maximum_possible_value(self):
        """
        Maximum NDVI occurs when B04 approaches 0 (all absorbed) and
        B08 is at maximum reflectance (1.0).
        NDVI → (1.0 - ε) / (1.0 + ε) → 1.0 as ε → 0.

        Use B04=0.001 (tiny but valid, not exactly zero) and B08=0.999.
        """
        b04  = np.array([[0.001]], dtype=np.float32)
        b08  = np.array([[0.999]], dtype=np.float32)
        mask = self._mask(b04, b08)
        ndvi = compute_ndvi(b04, b08, mask)
        assert ndvi[0, 0] > 0.99, f"Near-maximum NDVI expected > 0.99, got {ndvi[0,0]:.4f}"
        assert ndvi[0, 0] <= 1.0 + 1e-6, f"NDVI must not exceed 1.0"
