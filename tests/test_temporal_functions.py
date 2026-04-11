"""
tests/test_temporal_functions.py
=================================
Unit tests for utils/temporal_functions.py — the pure helper functions
used in notebook 05 for tiled OBB aircraft detection and pixel-level
change detection.

All tests use synthetic numpy arrays; no real imagery or YOLO model required.

Run alone for fast feedback:
    /c/Users/user/.conda/envs/eo/python.exe -m pytest tests/test_temporal_functions.py -v
"""

import math
import pytest
import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.temporal_functions import (
    obb_iou_approx,
    nms_obb,
    compute_tile_starts,
    compute_diff_mask,
    apply_red_overlay,
)


# ===========================================================================
# Helpers
# ===========================================================================

def _make_det(cx, cy, w, h, angle_rad=0.0, conf=0.9):
    """Build a synthetic OBB detection dict."""
    return {
        'conf':  conf,
        'xywhr': np.array([cx, cy, w, h, angle_rad], dtype=np.float32),
    }


def _solid_rgb(h, w, r, g, b, dtype=np.uint8):
    """Create a solid-colour (H, W, 3) array."""
    arr = np.zeros((h, w, 3), dtype=dtype)
    arr[..., 0] = r
    arr[..., 1] = g
    arr[..., 2] = b
    return arr


# ===========================================================================
# Tests: obb_iou_approx
# ===========================================================================

class TestObbIouApprox:
    """Approximate IoU between two OBBs using axis-aligned bounding rects."""

    def test_identical_boxes_iou_one(self):
        """Identical boxes should have IoU = 1.0."""
        det = np.array([100.0, 100.0, 50.0, 30.0, 0.0])
        assert obb_iou_approx(det, det) == pytest.approx(1.0, abs=1e-4)

    def test_non_overlapping_iou_zero(self):
        """Boxes far apart should have IoU = 0.0."""
        a = np.array([0.0,   0.0,  20.0, 20.0, 0.0])
        b = np.array([200.0, 200.0, 20.0, 20.0, 0.0])
        assert obb_iou_approx(a, b) == pytest.approx(0.0, abs=1e-4)

    def test_partial_overlap_between_0_and_1(self):
        """Partially overlapping axis-aligned boxes."""
        a = np.array([0.0,  0.0,  100.0, 100.0, 0.0])   # 100x100 centred at 0
        b = np.array([50.0, 0.0,  100.0, 100.0, 0.0])   # shifted 50 px right
        iou = obb_iou_approx(a, b)
        assert 0.0 < iou < 1.0

    def test_symmetric(self):
        """IoU(a, b) == IoU(b, a)."""
        a = np.array([10.0, 20.0, 60.0, 40.0,  0.1])
        b = np.array([30.0, 30.0, 40.0, 60.0, -0.2])
        assert obb_iou_approx(a, b) == pytest.approx(obb_iou_approx(b, a), abs=1e-6)

    def test_returns_float(self):
        """Return type must be a plain float (not ndarray)."""
        det = np.array([50.0, 50.0, 40.0, 20.0, 0.0])
        result = obb_iou_approx(det, det)
        assert isinstance(result, float)

    def test_zero_area_box_returns_zero(self):
        """A box with zero width or height → IoU = 0.0 (no division by zero)."""
        a = np.array([50.0, 50.0, 0.0, 20.0, 0.0])   # zero width
        b = np.array([50.0, 50.0, 40.0, 20.0, 0.0])
        assert obb_iou_approx(a, b) == pytest.approx(0.0, abs=1e-6)

    def test_rotated_box_has_larger_aabb(self):
        """A 45-degree-rotated box should have a larger AABB than the upright box,
        so IoU with its upright twin should be < 1.0 (conservative AABB IoU)."""
        upright = np.array([100.0, 100.0, 60.0, 20.0, 0.0])
        rotated = np.array([100.0, 100.0, 60.0, 20.0, math.pi / 4])
        iou = obb_iou_approx(upright, rotated)
        # Rotated box AABB is larger, so intersection < union → IoU < 1
        assert iou < 1.0
        assert iou > 0.0


# ===========================================================================
# Tests: nms_obb
# ===========================================================================

class TestNmsObb:
    """Non-Maximum Suppression over OBB detection lists."""

    def test_empty_input_returns_empty(self):
        assert nms_obb([]) == []

    def test_single_detection_kept(self):
        dets = [_make_det(100, 100, 50, 30, conf=0.8)]
        result = nms_obb(dets)
        assert len(result) == 1

    def test_identical_detections_keeps_one(self):
        """Two identical boxes at same position → keep only highest conf."""
        dets = [
            _make_det(100, 100, 50, 30, conf=0.9),
            _make_det(100, 100, 50, 30, conf=0.7),
        ]
        result = nms_obb(dets, iou_thresh=0.4)
        assert len(result) == 1
        assert result[0]['conf'] == pytest.approx(0.9)

    def test_non_overlapping_boxes_all_kept(self):
        """Three far-apart boxes → all kept."""
        dets = [
            _make_det(  0,   0, 40, 20, conf=0.8),
            _make_det(500, 500, 40, 20, conf=0.7),
            _make_det(1000, 0,  40, 20, conf=0.6),
        ]
        result = nms_obb(dets, iou_thresh=0.4)
        assert len(result) == 3

    def test_sorted_by_confidence_descending(self):
        """Output should be sorted highest confidence first."""
        dets = [
            _make_det(0,   0, 30, 20, conf=0.5),
            _make_det(500, 0, 30, 20, conf=0.95),
            _make_det(1000, 0, 30, 20, conf=0.75),
        ]
        result = nms_obb(dets)
        confs = [d['conf'] for d in result]
        assert confs == sorted(confs, reverse=True)

    def test_high_iou_threshold_keeps_more(self):
        """Higher iou_thresh → less suppression → more boxes kept."""
        dets = [
            _make_det(100, 100, 50, 30, conf=0.9),
            _make_det(110, 100, 50, 30, conf=0.8),  # slight offset → some overlap
        ]
        loose  = nms_obb(dets, iou_thresh=0.9)
        strict = nms_obb(dets, iou_thresh=0.1)
        assert len(loose) >= len(strict)

    def test_output_is_list_of_dicts(self):
        dets = [_make_det(10, 10, 20, 10, conf=0.6)]
        result = nms_obb(dets)
        assert isinstance(result, list)
        assert all(isinstance(d, dict) for d in result)
        assert 'conf' in result[0]
        assert 'xywhr' in result[0]

    def test_xywhr_is_ndarray(self):
        dets = [_make_det(50, 50, 40, 20, conf=0.7)]
        result = nms_obb(dets)
        assert isinstance(result[0]['xywhr'], np.ndarray)
        assert result[0]['xywhr'].shape == (5,)


# ===========================================================================
# Tests: compute_tile_starts
# ===========================================================================

class TestComputeTileStarts:
    """1-D tiling: verify coverage and edge handling."""

    def test_small_image_returns_single_zero(self):
        """Image smaller than one tile → single tile at offset 0."""
        assert compute_tile_starts(400, 640, 448) == [0]

    def test_exact_fit_no_extra_tile(self):
        """Image exactly one tile wide → single tile."""
        assert compute_tile_starts(640, 640, 448) == [0]

    def test_returns_list_of_ints(self):
        starts = compute_tile_starts(1280, 640, 448)
        assert isinstance(starts, list)
        assert all(isinstance(s, int) for s in starts)

    def test_all_starts_non_negative(self):
        starts = compute_tile_starts(2000, 640, 448)
        assert all(s >= 0 for s in starts)

    def test_last_start_plus_tile_covers_edge(self):
        """The final tile must reach (or pass) the far edge."""
        for dim in [641, 1000, 1280, 3254]:
            tile_size = 640
            stride    = 448
            starts = compute_tile_starts(dim, tile_size, stride)
            assert starts[-1] + tile_size >= dim, (
                f"dim={dim}: last tile ends at {starts[-1]+tile_size}, need >={dim}"
            )

    def test_starts_monotonically_increasing(self):
        starts = compute_tile_starts(3000, 640, 448)
        assert starts == sorted(starts)

    def test_stride_smaller_than_tile_gives_overlap(self):
        """stride < tile_size means adjacent tiles overlap — more tiles expected."""
        starts_overlap = compute_tile_starts(1280, 640, 320)   # 50 % overlap
        starts_butting = compute_tile_starts(1280, 640, 640)   # no overlap
        assert len(starts_overlap) >= len(starts_butting)


# ===========================================================================
# Tests: compute_diff_mask
# ===========================================================================

class TestComputeDiffMask:
    """Absolute-difference → Gaussian blur → threshold pipeline."""

    def test_identical_images_zero_change(self):
        """Same image twice → diff=0 everywhere → 0 % changed."""
        arr = _solid_rgb(100, 100, 128, 64, 200)
        diff_mean, mask, changed_pct = compute_diff_mask(arr, arr, sigma=3, threshold=30)
        assert changed_pct == pytest.approx(0.0, abs=0.01)
        assert mask.max() == 0

    def test_completely_different_images_high_change(self):
        """Black vs white image → large diff → high % changed."""
        black = _solid_rgb(100, 100, 0, 0, 0)
        white = _solid_rgb(100, 100, 255, 255, 255)
        _, mask, changed_pct = compute_diff_mask(black, white, sigma=3, threshold=30)
        assert changed_pct > 90.0

    def test_output_shapes_correct(self):
        """diff_mean and mask must have shape (H, W)."""
        H, W = 80, 120
        a = _solid_rgb(H, W, 100, 100, 100)
        b = _solid_rgb(H, W, 150, 150, 150)
        diff_mean, mask, changed_pct = compute_diff_mask(a, b)
        assert diff_mean.shape == (H, W)
        assert mask.shape == (H, W)

    def test_mask_is_binary(self):
        """Mask values must be exactly 0 or 255."""
        a = _solid_rgb(50, 50, 80, 80, 80)
        b = _solid_rgb(50, 50, 120, 120, 120)
        _, mask, _ = compute_diff_mask(a, b)
        unique = set(mask.flatten().tolist())
        assert unique.issubset({0, 255})

    def test_higher_threshold_fewer_changed_pixels(self):
        """Raising the threshold should reduce or keep the same changed %."""
        a = _solid_rgb(100, 100, 80, 80, 80)
        b = _solid_rgb(100, 100, 120, 120, 120)
        _, _, pct_low  = compute_diff_mask(a, b, sigma=2, threshold=10)
        _, _, pct_high = compute_diff_mask(a, b, sigma=2, threshold=50)
        assert pct_high <= pct_low

    def test_changed_pct_is_float_in_range(self):
        a = _solid_rgb(60, 60, 100, 100, 100)
        b = _solid_rgb(60, 60, 160, 160, 160)
        _, _, pct = compute_diff_mask(a, b)
        assert isinstance(pct, float)
        assert 0.0 <= pct <= 100.0

    def test_shape_mismatch_raises(self):
        """Mismatched shapes must raise AssertionError."""
        a = _solid_rgb(100, 100, 50, 50, 50)
        b = _solid_rgb(200, 100, 50, 50, 50)
        with pytest.raises(AssertionError, match="Shape mismatch"):
            compute_diff_mask(a, b)

    def test_diff_mean_dtype_float32(self):
        a = _solid_rgb(50, 50, 100, 100, 100)
        b = _solid_rgb(50, 50, 150, 150, 150)
        diff_mean, _, _ = compute_diff_mask(a, b)
        assert diff_mean.dtype == np.float32

    def test_partial_change_localised(self):
        """Only the right half changes → roughly 50 % of pixels flagged."""
        a = _solid_rgb(100, 100,   0,   0,   0)
        b = _solid_rgb(100, 100,   0,   0,   0)
        b[:, 50:, :] = 255   # right half is now white
        _, _, pct = compute_diff_mask(a, b, sigma=1, threshold=30)
        # Expect 40–60 % (Gaussian blur smears the boundary slightly)
        assert 35.0 < pct < 65.0


# ===========================================================================
# Tests: apply_red_overlay
# ===========================================================================

class TestApplyRedOverlay:
    """Red blend overlay on changed-pixel mask."""

    def test_all_changed_red_dominant(self):
        """All-ones mask → every pixel tinted red; R channel highest."""
        base = _solid_rgb(50, 50, 100, 100, 100)
        mask = np.full((50, 50), 255, dtype=np.uint8)
        out  = apply_red_overlay(base, mask, alpha=0.4)
        assert out.dtype == np.uint8
        # Red channel should be boosted above green/blue
        assert out[25, 25, 0] > out[25, 25, 1]
        assert out[25, 25, 0] > out[25, 25, 2]

    def test_no_change_mask_leaves_image_unchanged(self):
        """All-zero mask → output equals input exactly."""
        base = _solid_rgb(40, 40, 80, 150, 200)
        mask = np.zeros((40, 40), dtype=np.uint8)
        out  = apply_red_overlay(base, mask, alpha=0.4)
        np.testing.assert_array_equal(out, base)

    def test_output_dtype_uint8(self):
        base = _solid_rgb(30, 30, 128, 128, 128)
        mask = np.full((30, 30), 255, dtype=np.uint8)
        out  = apply_red_overlay(base, mask)
        assert out.dtype == np.uint8

    def test_output_shape_matches_input(self):
        H, W = 60, 80
        base = _solid_rgb(H, W, 100, 100, 100)
        mask = np.full((H, W), 255, dtype=np.uint8)
        out  = apply_red_overlay(base, mask)
        assert out.shape == (H, W, 3)

    def test_values_in_valid_range(self):
        """All output pixel values must be in [0, 255]."""
        base = _solid_rgb(50, 50, 200, 200, 200)
        mask = np.full((50, 50), 255, dtype=np.uint8)
        out  = apply_red_overlay(base, mask, alpha=0.8)
        assert out.min() >= 0
        assert out.max() <= 255

    def test_alpha_zero_no_change(self):
        """Alpha=0 → no red blended → output equals input."""
        base = _solid_rgb(30, 30, 120, 80, 60)
        mask = np.full((30, 30), 255, dtype=np.uint8)
        out  = apply_red_overlay(base, mask, alpha=0.0)
        np.testing.assert_array_equal(out, base)

    def test_alpha_one_full_red_on_changed(self):
        """Alpha=1 → changed pixels should be pure red (255, 0, 0)."""
        base = _solid_rgb(20, 20, 100, 100, 100)
        mask = np.full((20, 20), 255, dtype=np.uint8)
        out  = apply_red_overlay(base, mask, alpha=1.0)
        assert out[10, 10, 0] == 255
        assert out[10, 10, 1] == 0
        assert out[10, 10, 2] == 0

    def test_unchanged_pixels_not_modified(self):
        """Pixels where mask==0 must be identical to base."""
        base = _solid_rgb(40, 40, 90, 130, 170)
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[:20, :] = 255   # top half changed
        out  = apply_red_overlay(base, mask, alpha=0.5)
        np.testing.assert_array_equal(out[20:, :, :], base[20:, :, :])

    def test_partial_mask_only_changed_pixels_tinted(self):
        """Verify red channel is higher in changed vs unchanged region."""
        base = _solid_rgb(60, 60, 100, 100, 100)
        mask = np.zeros((60, 60), dtype=np.uint8)
        mask[:30, :] = 255   # top half
        out  = apply_red_overlay(base, mask, alpha=0.5)
        # Top half: red should be boosted
        assert out[10, 10, 0] > out[10, 10, 1]
        # Bottom half: R == G == B (unchanged)
        assert out[50, 10, 0] == out[50, 10, 1] == out[50, 10, 2]
