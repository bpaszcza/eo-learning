"""
tests/test_sam_functions.py
============================
Unit tests for utils/sam_functions.py.

All tests use synthetic numpy arrays — no disk I/O, no model runtime.
Rasterio Affine transforms are constructed directly without opening files.

Run:
    /c/Users/user/anaconda3/Scripts/conda.exe run -n eo python -m pytest \
        "C:/Users/user/Documents/Python Scripts/GitHub/eo-learning/tests/test_sam_functions.py" -v
"""

import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")   # headless backend — no display needed in tests
import matplotlib.pyplot as plt
from affine import Affine

from utils.sam_functions import (
    geo_bbox_to_pixel_window,
    overlay_masks_on_rgb,
    make_sam_yolo_comparison_figure,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def make_transform(
    west: float = 18.0,
    north: float = 55.0,
    pixel_width: float = 0.01,   # degrees per pixel (x)
    pixel_height: float = -0.01, # degrees per pixel (y), negative = N→S
) -> Affine:
    """Construct an affine transform covering a small synthetic scene."""
    # Affine(x_scale, x_shear, x_origin, y_shear, y_scale, y_origin)
    return Affine(pixel_width, 0.0, west, 0.0, pixel_height, north)


IMG_W = 100   # synthetic image width
IMG_H = 80    # synthetic image height


def make_rgb(h: int = 64, w: int = 64) -> np.ndarray:
    """Synthetic uint8 RGB image filled with a mid-grey value."""
    return np.full((h, w, 3), 128, dtype=np.uint8)


# ---------------------------------------------------------------------------
# geo_bbox_to_pixel_window
# ---------------------------------------------------------------------------

class TestGeoBboxToPixelWindow:

    def test_basic_valid_bbox(self):
        """A bbox fully inside the scene returns a non-empty Window."""
        t = make_transform()
        # Scene spans west=18.0→east=18.0+100*0.01=19.0, north=55→south=55-80*0.01=54.2
        win = geo_bbox_to_pixel_window(t, IMG_W, IMG_H, 18.2, 54.4, 18.6, 54.8)
        assert win.width > 0
        assert win.height > 0

    def test_returns_window_type(self):
        """Return type is rasterio.windows.Window."""
        from rasterio.windows import Window
        t = make_transform()
        win = geo_bbox_to_pixel_window(t, IMG_W, IMG_H, 18.1, 54.5, 18.5, 54.9)
        assert isinstance(win, Window)

    def test_clamps_to_image_bounds_when_bbox_exceeds_extent(self):
        """A bbox larger than the scene is clamped to image dimensions."""
        t = make_transform()
        # Deliberately over-wide bbox
        win = geo_bbox_to_pixel_window(t, IMG_W, IMG_H, 10.0, 50.0, 30.0, 60.0)
        assert win.col_off >= 0
        assert win.row_off >= 0
        assert win.col_off + win.width <= IMG_W
        assert win.row_off + win.height <= IMG_H

    def test_full_scene_bbox_returns_full_window(self):
        """A bbox exactly matching the scene extent covers all pixels."""
        t = make_transform()
        west  = 18.0
        north = 55.0
        east  = 18.0 + IMG_W * 0.01   # = 19.0
        south = 55.0 - IMG_H * 0.01   # = 54.2
        win = geo_bbox_to_pixel_window(t, IMG_W, IMG_H, west, south, east, north)
        assert win.col_off == 0
        assert win.row_off == 0
        assert win.width == IMG_W
        assert win.height == IMG_H

    def test_completely_outside_bbox_returns_zero_area(self):
        """A bbox entirely outside the scene returns a zero-area Window."""
        t = make_transform()
        # Far to the east, outside scene
        win = geo_bbox_to_pixel_window(t, IMG_W, IMG_H, 25.0, 54.4, 26.0, 54.8)
        assert win.width == 0 or win.height == 0

    def test_pixel_offsets_are_non_negative(self):
        """col_off and row_off are always >= 0."""
        t = make_transform()
        win = geo_bbox_to_pixel_window(t, IMG_W, IMG_H, 18.3, 54.5, 18.7, 54.7)
        assert win.col_off >= 0
        assert win.row_off >= 0


# ---------------------------------------------------------------------------
# overlay_masks_on_rgb
# ---------------------------------------------------------------------------

class TestOverlayMasksOnRgb:

    def test_output_shape_matches_input(self):
        """Output shape is identical to input shape."""
        rgb = make_rgb(64, 64)
        mask = np.zeros((64, 64), dtype=bool)
        result = overlay_masks_on_rgb(rgb, {"water": mask}, {"water": (100, 200, 255)})
        assert result.shape == rgb.shape

    def test_output_dtype_is_uint8(self):
        """Output dtype is uint8."""
        rgb = make_rgb(32, 32)
        mask = np.ones((32, 32), dtype=bool)
        result = overlay_masks_on_rgb(rgb, {"water": mask}, {"water": (50, 150, 200)})
        assert result.dtype == np.uint8

    def test_empty_mask_leaves_image_unchanged(self):
        """An all-False mask does not modify any pixel."""
        rgb = make_rgb(32, 32)
        mask = np.zeros((32, 32), dtype=bool)
        result = overlay_masks_on_rgb(rgb, {"ship": mask}, {"ship": (255, 0, 0)}, alpha=0.5)
        np.testing.assert_array_equal(result, rgb)

    def test_full_mask_blends_entire_image(self):
        """An all-True mask blends the entire image with the tint colour."""
        rgb = np.zeros((20, 20, 3), dtype=np.uint8)
        mask = np.ones((20, 20), dtype=bool)
        color = (200, 100, 50)
        alpha = 0.5
        result = overlay_masks_on_rgb(rgb, {"c": mask}, {"c": color}, alpha=alpha)
        # Expected: (1 - 0.5)*0 + 0.5*200 = 100, etc.
        expected = np.array([100, 50, 25], dtype=np.uint8)
        np.testing.assert_array_equal(result[0, 0], expected)

    def test_single_mask_colors_only_masked_pixels(self):
        """Only pixels under the mask should differ from the base image."""
        rgb = make_rgb(16, 16)   # all 128
        mask = np.zeros((16, 16), dtype=bool)
        mask[4:8, 4:8] = True   # 4×4 square

        result = overlay_masks_on_rgb(
            rgb, {"building": mask}, {"building": (0, 0, 255)}, alpha=0.5
        )
        # Unmasked pixels unchanged
        np.testing.assert_array_equal(result[0, 0], [128, 128, 128])
        # Masked pixels blended: (1-0.5)*128 + 0.5*[0,0,255] = [64, 64, 191.5]
        # float32 → uint8 truncates 191.5 → 191
        np.testing.assert_array_equal(result[5, 5], [64, 64, 191])

    def test_multiple_prompts_do_not_corrupt_dtype(self):
        """Running with 4 prompts still returns uint8 without overflow."""
        rgb = make_rgb(32, 32)
        masks_dict = {p: np.zeros((32, 32), dtype=bool) for p in ["ship", "water", "building", "container"]}
        colors = {
            "ship": (255, 100, 100), "water": (100, 200, 255),
            "building": (100, 100, 255), "container": (255, 200, 50),
        }
        result = overlay_masks_on_rgb(rgb, masks_dict, colors)
        assert result.dtype == np.uint8

    def test_alpha_zero_returns_unchanged_image(self):
        """alpha=0 means fully transparent overlay → image is unchanged."""
        rgb = make_rgb(20, 20)
        mask = np.ones((20, 20), dtype=bool)
        result = overlay_masks_on_rgb(rgb, {"water": mask}, {"water": (0, 0, 255)}, alpha=0.0)
        np.testing.assert_array_equal(result, rgb)

    def test_pixel_values_stay_in_bounds(self):
        """All output pixel values must be in [0, 255]."""
        rgb = np.full((16, 16, 3), 250, dtype=np.uint8)
        mask = np.ones((16, 16), dtype=bool)
        result = overlay_masks_on_rgb(rgb, {"x": mask}, {"x": (255, 255, 255)}, alpha=0.9)
        assert result.min() >= 0
        assert result.max() <= 255

    def test_mismatched_mask_shape_raises(self):
        """A mask with wrong spatial shape raises ValueError."""
        rgb = make_rgb(32, 32)
        bad_mask = np.ones((16, 16), dtype=bool)   # wrong size
        with pytest.raises(ValueError, match="shape"):
            overlay_masks_on_rgb(rgb, {"x": bad_mask}, {"x": (0, 0, 0)})

    def test_invalid_alpha_raises(self):
        """alpha outside [0, 1] raises ValueError."""
        rgb = make_rgb(16, 16)
        mask = np.zeros((16, 16), dtype=bool)
        with pytest.raises(ValueError, match="alpha"):
            overlay_masks_on_rgb(rgb, {"x": mask}, {"x": (0, 0, 0)}, alpha=1.5)


# ---------------------------------------------------------------------------
# make_sam_yolo_comparison_figure
# ---------------------------------------------------------------------------

class TestMakeSamYoloComparisonFigure:

    def _dummy_rgb(self):
        return np.zeros((64, 64, 3), dtype=np.uint8)

    def test_returns_figure_instance(self):
        """Function must return a matplotlib Figure."""
        fig = make_sam_yolo_comparison_figure(
            self._dummy_rgb(), self._dummy_rgb(), self._dummy_rgb()
        )
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_figure_has_three_axes(self):
        """Figure must contain exactly 3 axes panels."""
        fig = make_sam_yolo_comparison_figure(
            self._dummy_rgb(), self._dummy_rgb(), self._dummy_rgb()
        )
        assert len(fig.axes) == 3
        plt.close(fig)

    def test_panel_titles_are_non_empty(self):
        """All 3 axes must have non-empty title strings."""
        fig = make_sam_yolo_comparison_figure(
            self._dummy_rgb(), self._dummy_rgb(), self._dummy_rgb()
        )
        for ax in fig.axes:
            assert ax.get_title() != ""
        plt.close(fig)

    def test_legend_added_when_prompt_colors_provided(self):
        """SAM panel (axes[1]) has a legend when prompt_colors is passed."""
        colors = {"ship": (255, 100, 100), "water": (100, 200, 255)}
        fig = make_sam_yolo_comparison_figure(
            self._dummy_rgb(), self._dummy_rgb(), self._dummy_rgb(),
            prompt_colors=colors
        )
        legend = fig.axes[1].get_legend()
        assert legend is not None
        plt.close(fig)

    def test_no_legend_without_prompt_colors(self):
        """SAM panel has no legend when prompt_colors=None (default)."""
        fig = make_sam_yolo_comparison_figure(
            self._dummy_rgb(), self._dummy_rgb(), self._dummy_rgb()
        )
        legend = fig.axes[1].get_legend()
        assert legend is None
        plt.close(fig)
