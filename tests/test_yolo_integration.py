"""
tests/test_yolo_integration.py
===============================
Integration tests for the YOLOv8 object detection pipeline using real
Gdynia Sentinel-2 data and the actual YOLOv8n model.

These tests load actual GeoTIFFs and the YOLO model, verifying:
  1. GeoTIFF → uint8 conversion works on real scene data
  2. YOLOv8n downloads/loads correctly and has expected properties
  3. Inference runs without error on all three image types
  4. Detection output structure is correct (even if no objects found)
  5. Annotated images can be saved as PNG

All fixtures are defined in conftest.py and are SESSION-scoped.

Run these tests (with real data on disk):
    /c/Users/user/.conda/envs/eo/python.exe -m pytest tests/test_yolo_integration.py -v
"""

import numpy as np
import pytest
import sys
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Fix PyTorch DLL loading on Windows (git-bash / non-activated-conda context)
# ---------------------------------------------------------------------------
# PyTorch's shm.dll has a dependency chain that fails when the conda env's
# DLL directories are not on the search path.  The fix requires two things:
#   1. os.add_dll_directory() to register the torch lib + conda bin dirs
#   2. KMP_DUPLICATE_LIB_OK=TRUE to suppress OpenMP duplicate-init error
#      that occurs when both conda's and torch's OpenMP runtimes are found
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
EO_ENV = Path(r'C:\Users\user\.conda\envs\eo')
_dll_dirs = [
    EO_ENV / 'Lib' / 'site-packages' / 'torch' / 'lib',
    EO_ENV,
    EO_ENV / 'Library' / 'bin',
    EO_ENV / 'DLLs',
]
if sys.platform == 'win32' and hasattr(os, 'add_dll_directory'):
    for d in _dll_dirs:
        if d.exists():
            os.add_dll_directory(str(d))
# Also prepend to PATH (belt-and-suspenders for LoadLibraryW fallback)
_extra = ';'.join(str(d) for d in _dll_dirs if d.exists())
os.environ['PATH'] = _extra + ';' + os.environ.get('PATH', '')

# Non-interactive matplotlib backend
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.yolo_functions import geotiff_to_rgb_uint8, float_array_to_rgb_uint8


# ===========================================================================
# Constants
# ===========================================================================

SCENE_DIR = PROJECT_ROOT / 'data' / 'sentinel2' / '2026-02-03-00_00_Gdynia'
PREFIX = '2026-02-03-00_00_2026-02-03-23_59_Sentinel-2_L2A'
MODELS_DIR = PROJECT_ROOT / 'models'
OUTPUTS_DIR = Path(__file__).parent / 'outputs'

IMAGE_PATHS = {
    'True_Color':  SCENE_DIR / f'{PREFIX}_True_color.tiff',
    'HONC':        SCENE_DIR / f'{PREFIX}_Highlight_Optimized_Natural_Color_.tiff',
    'False_Color_Urban': SCENE_DIR / f'{PREFIX}_False_color_(urban).tiff',
}


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture(scope='session')
def yolo_outputs_dir():
    """Create tests/outputs/ directory for YOLO test artefacts."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUTS_DIR


@pytest.fixture(scope='session')
def loaded_images():
    """
    Load and convert all three Gdynia composite images to uint8 RGB.
    Session-scoped: read once, reuse across all tests.
    """
    images = {}
    profiles = {}
    for name, path in IMAGE_PATHS.items():
        if not path.exists():
            pytest.skip(f"Input file missing: {path}")
        rgb, prof = geotiff_to_rgb_uint8(path)
        images[name] = rgb
        profiles[name] = prof
    return images, profiles


@pytest.fixture(scope='session')
def yolo_model():
    """
    Load YOLOv8n model.  Downloads to models/ on first run.
    Session-scoped: load once, reuse across all tests.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        pytest.skip("ultralytics not installed")

    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / 'yolov8n.pt'
    model = YOLO(str(model_path))
    return model


@pytest.fixture(scope='session')
def inference_results(loaded_images, yolo_model):
    """
    Run inference on all three images.  Session-scoped.
    Returns dict: image_name → ultralytics Results object.
    """
    images, _ = loaded_images
    results = {}
    for name, rgb in images.items():
        res = yolo_model.predict(source=rgb, conf=0.25, imgsz=640, verbose=False)
        results[name] = res[0]
    return results


# ===========================================================================
# 1. GeoTIFF → uint8 conversion on real data
# ===========================================================================

class TestGeoTIFFConversion:
    """Verify that real Sentinel-2 composites convert to valid uint8 RGB."""

    def test_true_color_loads_and_converts(self, loaded_images):
        """True Color is the primary inference image — must work."""
        images, profiles = loaded_images
        rgb = images['True_Color']
        assert rgb.shape == (1668, 2500, 3), f"Unexpected shape: {rgb.shape}"
        assert rgb.dtype == np.uint8

    def test_honc_loads_and_converts(self, loaded_images):
        """HONC composite should convert identically to True Color."""
        images, _ = loaded_images
        rgb = images['HONC']
        assert rgb.shape == (1668, 2500, 3)
        assert rgb.dtype == np.uint8

    def test_false_color_urban_loads_and_converts(self, loaded_images):
        """False Color Urban uses SWIR/NIR/Red — still must produce valid uint8."""
        images, _ = loaded_images
        rgb = images['False_Color_Urban']
        assert rgb.shape == (1668, 2500, 3)
        assert rgb.dtype == np.uint8

    def test_no_overflow_artefacts(self, loaded_images):
        """
        All pixel values must be in [0, 255] (trivially true for uint8, but
        this catches cases where clipping was skipped and overflow occurred).
        A uint8 wrapping from 306 → 50 would show as suspiciously low max.
        """
        images, _ = loaded_images
        for name, rgb in images.items():
            # If oversaturated pixels weren't clipped, bright areas would wrap
            # to low values, making the max unreasonably low
            assert rgb.max() > 200, (
                f"{name}: max pixel value is {rgb.max()} — suspiciously low. "
                "Oversaturated pixels may not have been clipped before uint8 cast."
            )

    def test_images_are_not_all_black(self, loaded_images):
        """A completely black image indicates a preprocessing failure."""
        images, _ = loaded_images
        for name, rgb in images.items():
            assert rgb.mean() > 5, (
                f"{name}: mean pixel value is {rgb.mean():.1f} — image appears all black."
            )

    def test_images_are_not_all_white(self, loaded_images):
        """A completely white image indicates clipping at wrong threshold."""
        images, _ = loaded_images
        for name, rgb in images.items():
            assert rgb.mean() < 250, (
                f"{name}: mean pixel value is {rgb.mean():.1f} — image appears all white."
            )

    def test_crs_preserved_in_profile(self, loaded_images):
        """The rasterio profile should carry the CRS for downstream georeferencing."""
        _, profiles = loaded_images
        for name, prof in profiles.items():
            assert 'crs' in prof, f"{name}: no CRS in profile"
            assert prof['crs'] is not None, f"{name}: CRS is None"


# ===========================================================================
# 2. YOLO model loading
# ===========================================================================

class TestModelLoading:
    """Verify YOLOv8n loads correctly and has expected properties."""

    def test_model_has_80_classes(self, yolo_model):
        """COCO has 80 object classes."""
        assert len(yolo_model.names) == 80, (
            f"Expected 80 COCO classes, got {len(yolo_model.names)}"
        )

    def test_model_task_is_detect(self, yolo_model):
        """Must be a detection model, not segmentation or classification."""
        assert yolo_model.task == 'detect', (
            f"Expected task='detect', got '{yolo_model.task}'"
        )

    def test_model_has_eo_relevant_classes(self, yolo_model):
        """COCO must include boat, car, truck, airplane — needed for EO use cases."""
        names = set(yolo_model.names.values())
        eo_classes = {'boat', 'car', 'truck', 'airplane'}
        missing = eo_classes - names
        assert len(missing) == 0, (
            f"COCO model is missing EO-relevant classes: {missing}"
        )

    def test_model_file_saved_to_models_dir(self, yolo_model):
        """
        The model weights file should exist in models/ for reproducibility.
        This confirms the model was saved locally (not just in ~/.cache).
        """
        model_path = MODELS_DIR / 'yolov8n.pt'
        assert model_path.exists(), (
            f"Model file not found at {model_path}. "
            "Should be auto-downloaded by YOLO() constructor."
        )
        size_mb = model_path.stat().st_size / 1e6
        assert size_mb > 3, (
            f"Model file is only {size_mb:.1f} MB — expected >3 MB for YOLOv8n."
        )


# ===========================================================================
# 3. Inference execution
# ===========================================================================

class TestInference:
    """Verify inference runs without errors and produces valid output structure."""

    def test_inference_completes_on_true_color(self, inference_results):
        """Inference must complete without exception on True Color image."""
        assert 'True_Color' in inference_results

    def test_inference_completes_on_honc(self, inference_results):
        """Inference must complete without exception on HONC image."""
        assert 'HONC' in inference_results

    def test_inference_completes_on_false_color(self, inference_results):
        """Inference must complete without exception on False Color Urban."""
        assert 'False_Color_Urban' in inference_results

    def test_result_has_boxes_attribute(self, inference_results):
        """Each result must have a .boxes attribute for detection data."""
        for name, result in inference_results.items():
            assert hasattr(result, 'boxes'), (
                f"{name}: result has no .boxes attribute"
            )

    def test_boxes_have_expected_attributes(self, inference_results):
        """
        Even if no detections, the Boxes object must have .xyxy, .conf, .cls.
        These are the attributes we parse in the notebook.
        """
        for name, result in inference_results.items():
            boxes = result.boxes
            assert hasattr(boxes, 'xyxy'), f"{name}: boxes missing .xyxy"
            assert hasattr(boxes, 'conf'), f"{name}: boxes missing .conf"
            assert hasattr(boxes, 'cls'), f"{name}: boxes missing .cls"

    def test_detection_count_is_nonnegative(self, inference_results):
        """Number of detections must be ≥ 0 (never negative)."""
        for name, result in inference_results.items():
            n = len(result.boxes)
            assert n >= 0, f"{name}: negative detection count ({n})"

    def test_confidence_scores_in_valid_range(self, inference_results):
        """All confidence scores must be in [0, 1]."""
        for name, result in inference_results.items():
            if len(result.boxes) > 0:
                confs = result.boxes.conf.cpu().numpy()
                assert confs.min() >= 0.0, (
                    f"{name}: confidence < 0 ({confs.min():.4f})"
                )
                assert confs.max() <= 1.0, (
                    f"{name}: confidence > 1 ({confs.max():.4f})"
                )

    def test_class_indices_are_valid(self, inference_results, yolo_model):
        """All predicted class indices must map to valid COCO class names."""
        n_classes = len(yolo_model.names)
        for name, result in inference_results.items():
            if len(result.boxes) > 0:
                cls_ids = result.boxes.cls.cpu().numpy().astype(int)
                assert cls_ids.min() >= 0, f"{name}: negative class index"
                assert cls_ids.max() < n_classes, (
                    f"{name}: class index {cls_ids.max()} >= {n_classes}"
                )

    def test_bounding_boxes_within_image_bounds(self, inference_results,
                                                  loaded_images):
        """
        All bounding box coordinates must be within the image dimensions.
        YOLO maps coordinates back to the original image size after letterbox.
        """
        images, _ = loaded_images
        for name, result in inference_results.items():
            if len(result.boxes) > 0:
                h, w = images[name].shape[:2]
                xyxy = result.boxes.xyxy.cpu().numpy()
                # Allow small overshoot from coordinate rounding (1 pixel)
                assert xyxy[:, 0].min() >= -1, f"{name}: x1 < 0"
                assert xyxy[:, 1].min() >= -1, f"{name}: y1 < 0"
                assert xyxy[:, 2].max() <= w + 1, f"{name}: x2 > width"
                assert xyxy[:, 3].max() <= h + 1, f"{name}: y2 > height"


# ===========================================================================
# 4. Annotation and visualisation output
# ===========================================================================

class TestVisualisationOutput:
    """Verify that annotated images can be generated and saved."""

    def test_ultralytics_plot_returns_array(self, inference_results):
        """
        result.plot() must return a valid BGR numpy array.
        This is the Ultralytics built-in annotation method.
        """
        for name, result in inference_results.items():
            annotated = result.plot()
            assert isinstance(annotated, np.ndarray), (
                f"{name}: plot() did not return numpy array"
            )
            assert annotated.ndim == 3, (
                f"{name}: plot() output is not 3D (got {annotated.ndim}D)"
            )
            assert annotated.shape[2] == 3, (
                f"{name}: plot() output is not 3-channel"
            )
            assert annotated.dtype == np.uint8

    def test_annotated_overview_png_saved(self, inference_results,
                                           loaded_images, yolo_outputs_dir):
        """
        Save the 3-up overview figure to tests/outputs/.
        Verifies matplotlib can render detections without error.
        """
        import matplotlib.patches as mpatches
        images, _ = loaded_images
        out_path = yolo_outputs_dir / 'yolo_overview_test.png'

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        for ax, (name, rgb) in zip(axes, images.items()):
            ax.imshow(rgb)
            result = inference_results[name]
            boxes = result.boxes
            if len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = xyxy[i]
                    rect = mpatches.Rectangle(
                        (x1, y1), x2 - x1, y2 - y1,
                        linewidth=2, edgecolor='lime', facecolor='none'
                    )
                    ax.add_patch(rect)
            ax.set_title(f"{name}: {len(boxes)} det(s)", fontsize=9)
            ax.axis('off')

        plt.tight_layout()
        plt.savefig(out_path, dpi=100, bbox_inches='tight')
        plt.close(fig)

        assert out_path.exists(), f"Overview PNG not created: {out_path}"
        assert out_path.stat().st_size > 10_000, (
            f"Overview PNG is suspiciously small: "
            f"{out_path.stat().st_size / 1024:.0f} KB"
        )


# ===========================================================================
# 5. Low-confidence experiment
# ===========================================================================

class TestLowConfidenceExperiment:
    """Verify the lower-threshold experiment from Cell 12 of the notebook."""

    def test_lower_threshold_produces_geq_detections(self, loaded_images,
                                                       yolo_model,
                                                       inference_results):
        """
        Lowering the confidence threshold must produce >= as many detections.
        If we got N at conf=0.25, we must get >= N at conf=0.10.
        """
        images, _ = loaded_images
        tc_rgb = images['True_Color']

        results_low = yolo_model.predict(
            source=tc_rgb, conf=0.10, imgsz=640, verbose=False
        )
        n_low = len(results_low[0].boxes)
        n_orig = len(inference_results['True_Color'].boxes)

        assert n_low >= n_orig, (
            f"Lower conf threshold (0.10) produced fewer detections ({n_low}) "
            f"than higher threshold (0.25) ({n_orig}). This is logically impossible."
        )
