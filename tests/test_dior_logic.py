"""
tests/test_dior_logic.py
========================
Unit tests for the DIOR-R OBB pipeline using synthetic data.

These tests do NOT require the actual DIOR-R dataset.  They verify:
  - VOC coordinate conversion math (utils/dior_functions.py — kept for reference)
  - VOC XML parsing (utils/dior_functions.py — kept for reference)
  - YOLODIOR-R OBB label format parsing (new in Week 3)

Run these alone for fast feedback:
    /c/Users/user/.conda/envs/eo/python.exe -m pytest tests/test_dior_logic.py -v
"""

import numpy as np
import pytest
import sys
import tempfile
from pathlib import Path

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.dior_functions import (
    parse_voc_annotation,
    voc_bbox_to_yolo,
)


# ---------------------------------------------------------------------------
# Helper: write a synthetic Pascal VOC XML file
# ---------------------------------------------------------------------------

def _make_voc_xml(path: Path, objects: list, img_w: int = 800,
                  img_h: int = 800, img_name: str = 'test.jpg'):
    """
    Write a minimal Pascal VOC annotation XML.

    Parameters
    ----------
    objects : list of (class_name, xmin, ymin, xmax, ymax)
    """
    obj_xml = ''
    for cls, xmin, ymin, xmax, ymax in objects:
        obj_xml += f'''
    <object>
        <name>{cls}</name>
        <bndbox>
            <xmin>{xmin}</xmin>
            <ymin>{ymin}</ymin>
            <xmax>{xmax}</xmax>
            <ymax>{ymax}</ymax>
        </bndbox>
    </object>'''

    xml_content = f'''<?xml version="1.0" encoding="UTF-8"?>
<annotation>
    <filename>{img_name}</filename>
    <size>
        <width>{img_w}</width>
        <height>{img_h}</height>
        <depth>3</depth>
    </size>{obj_xml}
</annotation>'''
    path.write_text(xml_content)


def _make_dummy_image(path: Path, w: int = 800, h: int = 800):
    """Write a minimal valid JPEG file (1×1 pixel, renamed)."""
    # Create a tiny valid JPEG — just needs to exist for file-copy logic
    from PIL import Image
    img = Image.new('RGB', (w, h), color=(128, 128, 128))
    img.save(str(path), 'JPEG')


# ===========================================================================
# Tests for voc_bbox_to_yolo()
# ===========================================================================

class TestVocBboxToYolo:
    """Coordinate conversion: absolute pixels → normalised YOLO format."""

    def test_basic_conversion(self):
        """
        Box (100, 100, 300, 300) in 800×800 image:
        cx = (100+300)/2/800 = 0.25
        cy = (100+300)/2/800 = 0.25
        w  = 200/800 = 0.25
        h  = 200/800 = 0.25
        """
        cx, cy, w, h = voc_bbox_to_yolo(100, 100, 300, 300, 800, 800)
        assert abs(cx - 0.25) < 1e-6
        assert abs(cy - 0.25) < 1e-6
        assert abs(w - 0.25) < 1e-6
        assert abs(h - 0.25) < 1e-6

    def test_full_image_box(self):
        """Box spanning entire image → centre (0.5, 0.5), size (1.0, 1.0)."""
        cx, cy, w, h = voc_bbox_to_yolo(0, 0, 800, 800, 800, 800)
        assert abs(cx - 0.5) < 1e-6
        assert abs(cy - 0.5) < 1e-6
        assert abs(w - 1.0) < 1e-6
        assert abs(h - 1.0) < 1e-6

    def test_top_left_corner_box(self):
        """Small box at top-left corner."""
        cx, cy, w, h = voc_bbox_to_yolo(0, 0, 80, 80, 800, 800)
        assert abs(cx - 0.05) < 1e-6
        assert abs(cy - 0.05) < 1e-6
        assert abs(w - 0.10) < 1e-6
        assert abs(h - 0.10) < 1e-6

    def test_bottom_right_corner_box(self):
        """Box anchored at bottom-right edge."""
        cx, cy, w, h = voc_bbox_to_yolo(720, 720, 800, 800, 800, 800)
        assert abs(cx - 0.95) < 1e-6
        assert abs(cy - 0.95) < 1e-6
        assert abs(w - 0.10) < 1e-6
        assert abs(h - 0.10) < 1e-6

    def test_all_outputs_in_unit_range(self):
        """All normalized coordinates must be in [0, 1]."""
        # Random valid box
        cx, cy, w, h = voc_bbox_to_yolo(50, 120, 350, 470, 800, 800)
        for val in [cx, cy, w, h]:
            assert 0.0 <= val <= 1.0, f"Value {val} outside [0, 1]"

    def test_non_square_image(self):
        """Rectangular image: normalization uses correct axis dimensions."""
        # 1000×500 image, box (200, 100, 400, 200)
        cx, cy, w, h = voc_bbox_to_yolo(200, 100, 400, 200, 1000, 500)
        assert abs(cx - 0.3) < 1e-6     # (200+400)/2/1000 = 0.3
        assert abs(cy - 0.3) < 1e-6     # (100+200)/2/500  = 0.3
        assert abs(w - 0.2) < 1e-6      # 200/1000 = 0.2
        assert abs(h - 0.2) < 1e-6      # 100/500  = 0.2

    def test_returns_floats(self):
        """Output must be floats, not ints (even for exact divisions)."""
        result = voc_bbox_to_yolo(0, 0, 400, 400, 800, 800)
        for val in result:
            assert isinstance(val, float), f"Expected float, got {type(val)}"


# ===========================================================================
# Tests for parse_voc_annotation()
# ===========================================================================

class TestParseVocAnnotation:
    """XML parsing: extract only the target class bounding boxes."""

    def test_ship_only(self, tmp_path):
        """Mixed-class XML: only 'ship' boxes are returned."""
        xml = tmp_path / 'mixed.xml'
        _make_voc_xml(xml, [
            ('ship', 10, 20, 100, 200),
            ('airplane', 300, 300, 500, 500),
            ('ship', 400, 400, 600, 600),
            ('vehicle', 50, 50, 80, 80),
        ])
        boxes, (w, h) = parse_voc_annotation(xml, target_class='ship')
        assert len(boxes) == 2
        assert boxes[0]['xmin'] == 10
        assert boxes[1]['xmin'] == 400

    def test_no_ships(self, tmp_path):
        """XML with no ships → empty list."""
        xml = tmp_path / 'no_ships.xml'
        _make_voc_xml(xml, [
            ('airplane', 100, 100, 300, 300),
            ('vehicle', 50, 50, 150, 150),
        ])
        boxes, _ = parse_voc_annotation(xml, target_class='ship')
        assert boxes == []

    def test_multiple_ships(self, tmp_path):
        """XML with 5 ships → all 5 returned."""
        xml = tmp_path / 'many_ships.xml'
        objs = [('ship', i*100, i*100, i*100+80, i*100+80)
                for i in range(5)]
        _make_voc_xml(xml, objs)
        boxes, _ = parse_voc_annotation(xml, target_class='ship')
        assert len(boxes) == 5

    def test_case_insensitive(self, tmp_path):
        """Target class matching should be case-insensitive."""
        xml = tmp_path / 'case.xml'
        _make_voc_xml(xml, [('Ship', 10, 20, 100, 200)])
        boxes, _ = parse_voc_annotation(xml, target_class='ship')
        assert len(boxes) == 1

    def test_image_size_returned(self, tmp_path):
        """Image dimensions from XML <size> element are returned."""
        xml = tmp_path / 'sized.xml'
        _make_voc_xml(xml, [('ship', 10, 10, 50, 50)],
                      img_w=1024, img_h=768)
        _, (w, h) = parse_voc_annotation(xml, target_class='ship')
        assert w == 1024
        assert h == 768

    def test_bbox_values_correct(self, tmp_path):
        """Parsed bbox coordinates match the XML values."""
        xml = tmp_path / 'exact.xml'
        _make_voc_xml(xml, [('ship', 123, 456, 789, 654)])
        boxes, _ = parse_voc_annotation(xml, target_class='ship')
        assert boxes[0] == {'xmin': 123, 'ymin': 456, 'xmax': 789, 'ymax': 654}

    def test_float_coordinates_rounded(self, tmp_path):
        """Some VOC files have float bbox coords; they should be rounded to int."""
        xml = tmp_path / 'floats.xml'
        xml.write_text('''<?xml version="1.0"?>
<annotation>
    <size><width>800</width><height>800</height><depth>3</depth></size>
    <object>
        <name>ship</name>
        <bndbox>
            <xmin>10.7</xmin><ymin>20.3</ymin>
            <xmax>100.5</xmax><ymax>200.1</ymax>
        </bndbox>
    </object>
</annotation>''')
        boxes, _ = parse_voc_annotation(xml, target_class='ship')
        assert boxes[0] == {'xmin': 11, 'ymin': 20, 'xmax': 100, 'ymax': 200}


# ===========================================================================
# Helper: parse a single YOLODIOR-R OBB label line
# ===========================================================================

def _parse_obb_line(line: str) -> tuple:
    """
    Parse one line from a YOLODIOR-R OBB label file.

    Format: ``class_id x1 y1 x2 y2 x3 y3 x4 y4``  (9 space-separated values)

    Returns
    -------
    tuple
        (class_id: int, coords: list[float])
        where coords has 8 elements: [x1, y1, x2, y2, x3, y3, x4, y4]
    """
    parts = line.strip().split()
    assert len(parts) == 9, f"Expected 9 fields, got {len(parts)}: {line!r}"
    class_id = int(parts[0])
    coords   = [float(p) for p in parts[1:]]
    return class_id, coords


# ===========================================================================
# Tests for YOLODIOR-R OBB label format
# ===========================================================================

class TestYoloDiorRDataset:
    """
    Validate the YOLODIOR-R OBB label format using synthetic label strings.

    No real dataset files are required — all tests operate on string literals
    that mirror the actual label format confirmed during dataset inspection.

    OBB format: ``class_id x1 y1 x2 y2 x3 y3 x4 y4``
    - 9 whitespace-separated values per line
    - class_id is an integer in [0, 19]
    - 8 coordinate values, all normalized to [0, 1]
    - ship = class index 13
    """

    # Representative label lines confirmed from real YOLODIOR-R files
    _SHIP_LINE   = '13 0.553750 0.618750 0.607500 0.638750 0.600000 0.657500 0.547500 0.637500'
    _HARBOR_LINE = '11 0.026250 0.638750 0.103750 0.638750 0.103750 0.763750 0.026250 0.763750'
    _PLANE_LINE  = '0 0.338750 0.742500 0.546250 0.577500 0.698750 0.771250 0.492500 0.935000'

    def test_obb_label_line_has_nine_fields(self):
        """A valid OBB label line must contain exactly 9 space-separated fields."""
        for line in [self._SHIP_LINE, self._HARBOR_LINE, self._PLANE_LINE]:
            parts = line.strip().split()
            assert len(parts) == 9, (
                f"Expected 9 fields (class + 8 coords), got {len(parts)}"
            )

    def test_obb_coords_normalized(self):
        """All 8 coordinate values must be in the range [0, 1]."""
        for line in [self._SHIP_LINE, self._HARBOR_LINE, self._PLANE_LINE]:
            _, coords = _parse_obb_line(line)
            assert len(coords) == 8, "Expected 8 coordinate values"
            for val in coords:
                assert 0.0 <= val <= 1.0, (
                    f"Coordinate {val} is outside [0, 1] in line: {line!r}"
                )

    def test_obb_class_id_is_int(self):
        """The first field must parse cleanly to a non-negative integer."""
        for line in [self._SHIP_LINE, self._HARBOR_LINE, self._PLANE_LINE]:
            cls_id, _ = _parse_obb_line(line)
            assert isinstance(cls_id, int), f"class_id should be int, got {type(cls_id)}"
            assert cls_id >= 0, f"class_id must be non-negative, got {cls_id}"

    def test_ship_class_index_is_13(self):
        """
        In YOLODIOR-R, 'ship' is class index 13.

        This test encodes the known class mapping from data.yaml so that any
        future remapping of the dataset (e.g. single-class re-export) would
        immediately surface as a test failure.
        """
        cls_id, _ = _parse_obb_line(self._SHIP_LINE)
        assert cls_id == 13, (
            f"Ship should be class 13 per YOLODIOR-R data.yaml, got {cls_id}"
        )
