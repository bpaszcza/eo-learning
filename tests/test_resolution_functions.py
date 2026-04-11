"""
tests/test_resolution_functions.py
====================================
Unit tests for utils/resolution_functions.py using synthetic data.

No real DIOR-R images, no real model weights, no disk I/O (except the
find_images_with_class tests which write synthetic label/image stubs to
pytest's tmp_path fixture).

All tests run on random numpy arrays of known shape and dtype, or on
minimal mock objects that mimic the ultralytics Results API.

Run alone:
    /c/Users/user/.conda/envs/eo/python.exe -m pytest tests/test_resolution_functions.py -v

All tests in this file are unit tests (fast, no GPU, no network).
"""

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.resolution_functions import (
    annotate_obb_results,
    find_images_with_class,
    make_gsd_comparison_figure,
    resample_image,
    run_obb_inference,
)


# ===========================================================================
# Mock helpers — mimic ultralytics Results API without loading a real model
# ===========================================================================

class _FakeTensor:
    """
    Minimal numpy-backed fake tensor that supports .cpu().numpy().

    This avoids importing torch (and the associated DLL loading issues on
    Windows) in unit tests that only need to verify annotation logic.
    The interface matches the subset of torch.Tensor used by annotate_obb_results.
    """

    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr)

    def cpu(self) -> '_FakeTensor':
        return self

    def numpy(self) -> np.ndarray:
        return self._arr.copy()

    def __len__(self) -> int:
        return len(self._arr)


class _MockObb:
    """Minimal stand-in for ultralytics results.obb."""

    def __init__(self, corners_list, cls_list, conf_list):
        """
        Parameters
        ----------
        corners_list : list of array-like, shape (4, 2) each
        cls_list     : list of int
        conf_list    : list of float
        """
        if corners_list:
            self.xyxyxyxy = _FakeTensor(
                np.array(corners_list, dtype=np.float32)
            )                                           # (N, 4, 2)
            self.cls  = _FakeTensor(np.array(cls_list,  dtype=np.float32))
            self.conf = _FakeTensor(np.array(conf_list, dtype=np.float32))
            self._n = len(cls_list)
        else:
            self.xyxyxyxy = None
            self.cls  = None
            self.conf = None
            self._n = 0

    def __len__(self):
        return self._n


class _MockResult:
    """Minimal stand-in for ultralytics Results."""

    def __init__(self, corners_list=None, cls_list=None, conf_list=None):
        if corners_list:
            self.obb = _MockObb(corners_list, cls_list, conf_list)
        else:
            self.obb = None


def _make_ship_corners(x0=100, y0=100, x1=200, y1=150):
    """Return a simple axis-aligned box as 4 OBB corners (4, 2)."""
    return np.array([
        [x0, y0], [x1, y0], [x1, y1], [x0, y1],
    ], dtype=np.float32)


def _make_label_file(path: Path, class_ids: list):
    """Write a synthetic YOLO OBB label file with one line per class_id."""
    lines = []
    for cls_id in class_ids:
        # 8 fake normalised coordinates
        coords = ' '.join([f'{v:.4f}' for v in
                           [0.1, 0.1, 0.2, 0.1, 0.2, 0.2, 0.1, 0.2]])
        lines.append(f'{cls_id} {coords}')
    path.write_text('\n'.join(lines))


def _make_stub_jpg(path: Path, w: int = 10, h: int = 10):
    """Write a minimal valid JPEG file (tiny solid-colour image)."""
    img = np.full((h, w, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(path), img)


# ===========================================================================
# TestResampleImage
# ===========================================================================

class TestResampleImage:
    """Shape contracts, dtype, cv2 convention, and edge cases."""

    def test_output_shape_downscale_2x(self):
        img = np.random.randint(0, 255, (800, 800, 3), dtype=np.uint8)
        out = resample_image(img, target_size=(400, 400))
        assert out.shape == (400, 400, 3)

    def test_output_shape_downscale_3x(self):
        img = np.random.randint(0, 255, (800, 800, 3), dtype=np.uint8)
        out = resample_image(img, target_size=(267, 267))
        assert out.shape == (267, 267, 3)

    def test_output_shape_downscale_6x(self):
        img = np.random.randint(0, 255, (800, 800, 3), dtype=np.uint8)
        out = resample_image(img, target_size=(133, 133))
        assert out.shape == (133, 133, 3)

    def test_output_dtype_is_uint8(self):
        img = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
        out = resample_image(img, target_size=(200, 200))
        assert out.dtype == np.uint8

    def test_identity_same_size(self):
        """target_size == input → output shape matches input."""
        img = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
        out = resample_image(img, target_size=(400, 400))
        assert out.shape == img.shape

    def test_uniform_image_stays_uniform(self):
        """A solid-colour image resampled to any size must stay solid-colour."""
        img = np.full((800, 800, 3), 128, dtype=np.uint8)
        out = resample_image(img, target_size=(267, 267))
        # All pixels must be 128 (bilinear of constant function = constant)
        assert np.all(out == 128)

    def test_target_size_width_height_convention(self):
        """
        cv2.resize takes (width, height) — opposite of numpy shape (H, W).
        A target_size of (200, 400) means width=200, height=400 →
        output shape must be (400, 200, 3) NOT (200, 400, 3).
        """
        img = np.random.randint(0, 255, (800, 800, 3), dtype=np.uint8)
        out = resample_image(img, target_size=(200, 400))
        # shape is (H, W, C) = (height=400, width=200, 3)
        assert out.shape == (400, 200, 3)

    def test_non_square_input_to_square_output(self):
        img = np.random.randint(0, 255, (800, 600, 3), dtype=np.uint8)
        out = resample_image(img, target_size=(300, 300))
        assert out.shape == (300, 300, 3)

    def test_rejects_2d_input(self):
        """A 2-D array (H, W) should raise ValueError."""
        img = np.random.randint(0, 255, (400, 400), dtype=np.uint8)
        with pytest.raises(ValueError, match='3-D'):
            resample_image(img, target_size=(200, 200))

    def test_preserves_bright_centre_after_2x_downscale(self):
        """A bright patch in the centre should remain bright after downsampling."""
        img = np.zeros((800, 800, 3), dtype=np.uint8)
        # Bright centre patch: rows 390-410, cols 390-410
        img[390:410, 390:410] = 255
        out = resample_image(img, target_size=(400, 400))
        # Centre of 400×400 output should be bright (bilinear interpolation)
        centre_patch = out[193:207, 193:207]
        assert centre_patch.max() > 100


# ===========================================================================
# TestFindImagesWithClass
# ===========================================================================

class TestFindImagesWithClass:
    """Correctness of label scanning, seed reproducibility, path types."""

    def test_finds_images_with_target_class(self, tmp_path):
        """3 of 5 label files contain class 13 → returns 3 paths."""
        labels_dir = tmp_path / 'labels'; labels_dir.mkdir()
        images_dir = tmp_path / 'images'; images_dir.mkdir()

        for i in range(5):
            cls_ids = [13] if i < 3 else [0]
            _make_label_file(labels_dir / f'{i:05d}.txt', cls_ids)
            _make_stub_jpg(images_dir / f'{i:05d}.jpg')

        result = find_images_with_class(labels_dir, images_dir,
                                        class_id=13, seed=42)
        assert len(result) == 3

    def test_respects_max_results(self, tmp_path):
        """10 label files all contain class 13, max_results=3 → 3 paths."""
        labels_dir = tmp_path / 'labels'; labels_dir.mkdir()
        images_dir = tmp_path / 'images'; images_dir.mkdir()

        for i in range(10):
            _make_label_file(labels_dir / f'{i:05d}.txt', [13])
            _make_stub_jpg(images_dir / f'{i:05d}.jpg')

        result = find_images_with_class(labels_dir, images_dir,
                                        class_id=13, max_results=3, seed=42)
        assert len(result) == 3

    def test_returns_empty_if_no_matches(self, tmp_path):
        """Label files contain only class 0 and 5 → returns []."""
        labels_dir = tmp_path / 'labels'; labels_dir.mkdir()
        images_dir = tmp_path / 'images'; images_dir.mkdir()

        for i in range(5):
            _make_label_file(labels_dir / f'{i:05d}.txt', [0, 5])
            _make_stub_jpg(images_dir / f'{i:05d}.jpg')

        result = find_images_with_class(labels_dir, images_dir, class_id=13)
        assert result == []

    def test_returns_image_paths_not_label_paths(self, tmp_path):
        """Returned paths are .jpg files, not .txt label files."""
        labels_dir = tmp_path / 'labels'; labels_dir.mkdir()
        images_dir = tmp_path / 'images'; images_dir.mkdir()

        _make_label_file(labels_dir / '00001.txt', [13])
        _make_stub_jpg(images_dir / '00001.jpg')

        result = find_images_with_class(labels_dir, images_dir, class_id=13)
        assert len(result) == 1
        assert result[0].suffix == '.jpg'
        assert result[0].parent == images_dir

    def test_all_returned_images_exist(self, tmp_path):
        """All returned paths must actually exist on disk."""
        labels_dir = tmp_path / 'labels'; labels_dir.mkdir()
        images_dir = tmp_path / 'images'; images_dir.mkdir()

        for i in range(4):
            _make_label_file(labels_dir / f'{i:05d}.txt', [13])
            _make_stub_jpg(images_dir / f'{i:05d}.jpg')

        result = find_images_with_class(labels_dir, images_dir, class_id=13)
        assert all(p.exists() for p in result)

    def test_seed_reproducibility(self, tmp_path):
        """Same seed → same list in same order on repeated calls."""
        labels_dir = tmp_path / 'labels'; labels_dir.mkdir()
        images_dir = tmp_path / 'images'; images_dir.mkdir()

        for i in range(10):
            _make_label_file(labels_dir / f'{i:05d}.txt', [13])
            _make_stub_jpg(images_dir / f'{i:05d}.jpg')

        r1 = find_images_with_class(labels_dir, images_dir, class_id=13,
                                    max_results=5, seed=99)
        r2 = find_images_with_class(labels_dir, images_dir, class_id=13,
                                    max_results=5, seed=99)
        assert [str(p) for p in r1] == [str(p) for p in r2]

    def test_different_class_id(self, tmp_path):
        """Searching class 0 finds different files than class 13."""
        labels_dir = tmp_path / 'labels'; labels_dir.mkdir()
        images_dir = tmp_path / 'images'; images_dir.mkdir()

        # First 3 files: class 0 only; last 3: class 13 only
        for i in range(3):
            _make_label_file(labels_dir / f'{i:05d}.txt', [0])
            _make_stub_jpg(images_dir / f'{i:05d}.jpg')
        for i in range(3, 6):
            _make_label_file(labels_dir / f'{i:05d}.txt', [13])
            _make_stub_jpg(images_dir / f'{i:05d}.jpg')

        r_cls0  = find_images_with_class(labels_dir, images_dir,
                                         class_id=0,  seed=42)
        r_cls13 = find_images_with_class(labels_dir, images_dir,
                                         class_id=13, seed=42)

        # Sets of stems must be disjoint
        stems0  = {p.stem for p in r_cls0}
        stems13 = {p.stem for p in r_cls13}
        assert stems0.isdisjoint(stems13)

    def test_handles_empty_label_files(self, tmp_path):
        """Empty .txt files (background images) must not match any class."""
        labels_dir = tmp_path / 'labels'; labels_dir.mkdir()
        images_dir = tmp_path / 'images'; images_dir.mkdir()

        for i in range(3):
            (labels_dir / f'{i:05d}.txt').write_text('')   # empty = background
            _make_stub_jpg(images_dir / f'{i:05d}.jpg')

        result = find_images_with_class(labels_dir, images_dir, class_id=13)
        assert result == []

    def test_class_prefix_does_not_match_superclass(self, tmp_path):
        """
        Class 1 must NOT match lines that start with '13'.
        The prefix check '1 ' (with space) prevents '13' from matching class 1.
        """
        labels_dir = tmp_path / 'labels'; labels_dir.mkdir()
        images_dir = tmp_path / 'images'; images_dir.mkdir()

        # Label has class 13 only — should NOT be found when searching class 1
        _make_label_file(labels_dir / '00001.txt', [13])
        _make_stub_jpg(images_dir / '00001.jpg')

        result = find_images_with_class(labels_dir, images_dir, class_id=1)
        assert result == []


# ===========================================================================
# TestAnnotateObbResults
# ===========================================================================

class TestAnnotateObbResults:
    """Correctness of OBB polygon drawing using mock result objects."""

    def test_returns_ndarray(self):
        img = np.zeros((800, 800, 3), dtype=np.uint8)
        result = _MockResult()
        out = annotate_obb_results(img, result)
        assert isinstance(out, np.ndarray)

    def test_output_shape_matches_input(self):
        img = np.random.randint(0, 255, (267, 267, 3), dtype=np.uint8)
        result = _MockResult()
        out = annotate_obb_results(img, result)
        assert out.shape == img.shape

    def test_output_dtype_uint8(self):
        img = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
        result = _MockResult()
        out = annotate_obb_results(img, result)
        assert out.dtype == np.uint8

    def test_no_detections_leaves_image_nearly_unchanged(self):
        """When obb is None, the annotated image should equal the input
        (apart from the detection count text overlay)."""
        img = np.full((400, 400, 3), 50, dtype=np.uint8)
        result = _MockResult()   # no detections
        out = annotate_obb_results(img, result)
        # Most pixels must still be 50 (text overlay affects only top-left area)
        # Compare bottom-right quadrant which is never touched by the overlay
        assert np.all(out[200:, 200:] == 50)

    def test_does_not_modify_input_in_place(self):
        """Input array must not be mutated — copy semantics required."""
        img = np.full((400, 400, 3), 100, dtype=np.uint8)
        original_copy = img.copy()
        corners = [_make_ship_corners(50, 50, 150, 100)]
        result = _MockResult(corners_list=corners,
                             cls_list=[13], conf_list=[0.9])
        annotate_obb_results(img, result)
        np.testing.assert_array_equal(img, original_copy)

    def test_single_ship_detection_marks_pixels(self):
        """With a ship box, pixels along the polygon edge must change colour."""
        img = np.full((800, 800, 3), 50, dtype=np.uint8)
        # Ship box: corners at (100,100), (300,100), (300,200), (100,200)
        corners = [_make_ship_corners(100, 100, 300, 200)]
        result = _MockResult(corners_list=corners,
                             cls_list=[13], conf_list=[0.9])
        out = annotate_obb_results(img, result)

        # The red channel should be high along the top edge of the box
        # (color_target = (0, 0, 255) in BGR means R=255 in RGB; in BGR: B=0,G=0,R=255)
        # In BGR numpy array: channel index 2 is R
        top_edge = out[100, 100:300, 2]   # row=100 (y=100), cols 100..300, Red channel
        assert top_edge.max() > 200, (
            'Expected red pixels along box top edge — ship annotation not drawn'
        )

    def test_low_conf_detection_is_skipped(self):
        """Detections below conf_threshold must not be drawn."""
        img = np.full((800, 800, 3), 50, dtype=np.uint8)
        corners = [_make_ship_corners(100, 100, 300, 200)]
        result = _MockResult(corners_list=corners,
                             cls_list=[13], conf_list=[0.05])   # very low confidence
        out = annotate_obb_results(img, result,
                                   conf_threshold=0.25)

        # Bottom-right region (far from any text overlay) should be unchanged
        assert np.all(out[400:, 400:] == 50)


# ===========================================================================
# TestResampleInvariants
# ===========================================================================

class TestResampleInvariants:
    """Cross-GSD invariants: pixel counts, validity, list lengths."""

    GSD_CONFIGS = [
        {'label': '0.5m', 'size': (800, 800)},
        {'label': '1.0m', 'size': (400, 400)},
        {'label': '1.5m', 'size': (267, 267)},
        {'label': '3.0m', 'size': (133, 133)},
    ]

    def test_pixel_count_decreases_with_downscale(self):
        """Pixel counts across the four GSD levels must be strictly decreasing."""
        img = np.random.randint(0, 255, (800, 800, 3), dtype=np.uint8)
        pixel_counts = []
        for cfg in self.GSD_CONFIGS:
            w, h = cfg['size']
            out = resample_image(img, target_size=(w, h))
            pixel_counts.append(out.shape[0] * out.shape[1])

        for i in range(len(pixel_counts) - 1):
            assert pixel_counts[i] > pixel_counts[i + 1], (
                f'Pixel count at GSD index {i} ({pixel_counts[i]}) should be '
                f'> index {i+1} ({pixel_counts[i+1]})'
            )

    def test_all_four_gsd_levels_produce_valid_images(self):
        """At every GSD level the resampled image must be uint8, 3-channel,
        finite, with no out-of-range values."""
        img = np.random.randint(0, 255, (800, 800, 3), dtype=np.uint8)
        for cfg in self.GSD_CONFIGS:
            w, h = cfg['size']
            out = resample_image(img, target_size=(w, h))
            assert out.dtype == np.uint8, f'{cfg["label"]}: dtype should be uint8'
            assert out.ndim == 3,         f'{cfg["label"]}: should be 3-D'
            assert out.shape[2] == 3,     f'{cfg["label"]}: should have 3 channels'
            # uint8 is always in [0, 255] — this check guards against float leak
            assert out.max() <= 255
            assert out.min() >= 0

    def test_chained_downscale_matches_direct_downscale_shape(self):
        """
        800→400→200 chained should yield the same shape as single 800→200.
        (Pixel values may differ due to resampling order, but shape must match.)
        """
        img = np.random.randint(0, 255, (800, 800, 3), dtype=np.uint8)
        chained = resample_image(
            resample_image(img, target_size=(400, 400)),
            target_size=(200, 200)
        )
        direct = resample_image(img, target_size=(200, 200))
        assert chained.shape == direct.shape

    def test_gsd_comparison_figure_accepts_correct_length_lists(self):
        """
        make_gsd_comparison_figure must not raise when lists have the same
        length as gsd_labels.  (We test the assertion, not the matplotlib output.)
        """
        import matplotlib
        matplotlib.use('Agg')   # non-interactive backend for headless test

        n = 4
        orig = np.zeros((800, 800, 3), dtype=np.uint8)
        gsd_labels       = ['0.5m', '1.0m', '1.5m', '3.0m']
        resampled_images = [np.zeros((s, s, 3), dtype=np.uint8)
                            for s in [800, 400, 267, 133]]
        annotated_images = [np.zeros((800, 800, 3), dtype=np.uint8)] * n
        detection_counts = [3, 2, 1, 0]

        fig = make_gsd_comparison_figure(
            original_img_bgr=orig,
            gsd_labels=gsd_labels,
            resampled_images=resampled_images,
            annotated_images=annotated_images,
            detection_counts=detection_counts,
            image_stem='test_image',
        )
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_gsd_comparison_figure_raises_on_length_mismatch(self):
        """Mismatched list lengths must raise AssertionError."""
        import matplotlib
        matplotlib.use('Agg')

        orig = np.zeros((800, 800, 3), dtype=np.uint8)
        with pytest.raises(AssertionError):
            make_gsd_comparison_figure(
                original_img_bgr=orig,
                gsd_labels=['0.5m', '1.0m'],            # 2 labels
                resampled_images=[np.zeros((800, 800, 3), dtype=np.uint8)],  # 1 image
                annotated_images=[np.zeros((800, 800, 3), dtype=np.uint8)],
                detection_counts=[3],
            )
