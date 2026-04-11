"""
tests/test_fmow_logic.py
========================
Unit tests for the fMoW metadata parsing and temporal grid utilities
using synthetic data.

These tests do NOT require the actual fMoW dataset.  They verify the
correctness of JSON parsing, chronological sorting, and DataFrame
construction in utils/fmow_functions.py.

Run these alone for fast feedback:
    /c/Users/user/.conda/envs/eo/python.exe -m pytest tests/test_fmow_logic.py -v
"""

import json
import pytest
import sys
from datetime import datetime
from pathlib import Path

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.fmow_functions import (
    parse_fmow_metadata,
    scan_fmow_location,
    build_fmow_dataframe,
)


# ---------------------------------------------------------------------------
# Helper: write a synthetic fMoW JSON metadata file
# ---------------------------------------------------------------------------

def _make_fmow_json(path: Path, timestamp: str, box: list = None):
    """
    Write a minimal fMoW-style JSON metadata file.

    Parameters
    ----------
    path : Path
        Output file path (e.g. airport_0_0_rgb.json).
    timestamp : str
        ISO timestamp string (e.g. '2016-07-14T10:23:45Z').
    box : list, optional
        Bounding box [x, y, w, h] in pixels.
    """
    bb_entry = {'timestamp': timestamp}
    if box is not None:
        bb_entry['box'] = box
    meta = {'bounding_boxes': [bb_entry]}
    path.write_text(json.dumps(meta))


def _make_fmow_location(parent: Path, location_id: str,
                         timestamps: list) -> Path:
    """
    Create a synthetic fMoW location folder with JSON + dummy JPG files.

    Parameters
    ----------
    parent : Path
        Parent directory (e.g. tmp_path / 'airport').
    location_id : str
        Folder name (e.g. 'airport_0').
    timestamps : list of str
        One timestamp per temporal view.

    Returns
    -------
    Path to the created location directory.
    """
    loc_dir = parent / location_id
    loc_dir.mkdir(parents=True, exist_ok=True)

    for i, ts in enumerate(timestamps):
        stem = f'{location_id}_{i}_rgb'
        _make_fmow_json(loc_dir / f'{stem}.json', ts)
        # Create a dummy JPG (just needs to exist)
        (loc_dir / f'{stem}.jpg').write_bytes(b'\xff\xd8\xff\xe0' + b'\x00' * 100)

    return loc_dir


# ===========================================================================
# Tests for parse_fmow_metadata()
# ===========================================================================

class TestParseFmowMetadata:
    """Parse a single fMoW JSON metadata file."""

    def test_parses_valid_timestamp(self, tmp_path):
        """Standard fMoW timestamp format: 2016-07-14T10:23:45Z"""
        json_path = tmp_path / 'airport_0_0_rgb.json'
        _make_fmow_json(json_path, '2016-07-14T10:23:45Z')
        # Create matching image
        (tmp_path / 'airport_0_0_rgb.jpg').write_bytes(b'\xff\xd8\xff\xe0')

        result = parse_fmow_metadata(json_path)

        assert result['timestamp'] == datetime(2016, 7, 14, 10, 23, 45)
        assert result['date_str'] == '2016-07-14'
        assert result['image_path'].name == 'airport_0_0_rgb.jpg'

    def test_parses_date_only_timestamp(self, tmp_path):
        """Some metadata may have date-only timestamps."""
        json_path = tmp_path / 'airport_1_0_rgb.json'
        _make_fmow_json(json_path, '2018-03-22')
        (tmp_path / 'airport_1_0_rgb.jpg').write_bytes(b'\xff\xd8\xff\xe0')

        result = parse_fmow_metadata(json_path)

        assert result['timestamp'] == datetime(2018, 3, 22)
        assert result['date_str'] == '2018-03-22'

    def test_missing_timestamp(self, tmp_path):
        """JSON with no timestamp → None values, no crash."""
        json_path = tmp_path / 'airport_2_0_rgb.json'
        json_path.write_text(json.dumps({'bounding_boxes': [{'box': [0, 0, 100, 100]}]}))
        (tmp_path / 'airport_2_0_rgb.jpg').write_bytes(b'\xff\xd8\xff\xe0')

        result = parse_fmow_metadata(json_path)

        assert result['timestamp'] is None
        assert result['date_str'] is None

    def test_empty_bounding_boxes(self, tmp_path):
        """JSON with empty bounding_boxes array → None values."""
        json_path = tmp_path / 'airport_3_0_rgb.json'
        json_path.write_text(json.dumps({'bounding_boxes': []}))
        (tmp_path / 'airport_3_0_rgb.jpg').write_bytes(b'\xff\xd8\xff\xe0')

        result = parse_fmow_metadata(json_path)

        assert result['timestamp'] is None

    def test_image_path_derived_from_json(self, tmp_path):
        """Image path is the JSON path with .json replaced by .jpg."""
        json_path = tmp_path / 'airport_42_3_rgb.json'
        _make_fmow_json(json_path, '2020-01-01T00:00:00Z')
        (tmp_path / 'airport_42_3_rgb.jpg').write_bytes(b'\xff\xd8\xff\xe0')

        result = parse_fmow_metadata(json_path)

        assert result['image_path'] == tmp_path / 'airport_42_3_rgb.jpg'


# ===========================================================================
# Tests for scan_fmow_location()
# ===========================================================================

class TestScanFmowLocation:
    """Scan a location folder and verify chronological sorting."""

    def test_sorts_chronologically(self, tmp_path):
        """Views with out-of-order dates should be sorted earliest-first."""
        loc_dir = _make_fmow_location(tmp_path, 'airport_0', [
            '2018-06-15T12:00:00Z',  # middle
            '2016-01-10T08:00:00Z',  # earliest
            '2020-11-03T14:30:00Z',  # latest
        ])

        entries = scan_fmow_location(loc_dir)

        assert len(entries) == 3
        assert entries[0]['date_str'] == '2016-01-10'
        assert entries[1]['date_str'] == '2018-06-15'
        assert entries[2]['date_str'] == '2020-11-03'

    def test_single_view(self, tmp_path):
        """Location with one temporal view → list of length 1."""
        loc_dir = _make_fmow_location(tmp_path, 'airport_1', [
            '2019-05-20T09:00:00Z',
        ])

        entries = scan_fmow_location(loc_dir)
        assert len(entries) == 1

    def test_entries_with_no_timestamp_at_end(self, tmp_path):
        """Entries without parseable timestamps should be placed at the end."""
        loc_dir = tmp_path / 'airport_2'
        loc_dir.mkdir()

        # Normal entry
        _make_fmow_json(loc_dir / 'airport_2_0_rgb.json', '2017-03-01T10:00:00Z')
        (loc_dir / 'airport_2_0_rgb.jpg').write_bytes(b'\xff\xd8\xff\xe0')

        # Entry with missing timestamp
        (loc_dir / 'airport_2_1_rgb.json').write_text(
            json.dumps({'bounding_boxes': [{'box': [0, 0, 50, 50]}]})
        )
        (loc_dir / 'airport_2_1_rgb.jpg').write_bytes(b'\xff\xd8\xff\xe0')

        entries = scan_fmow_location(loc_dir)
        assert len(entries) == 2
        assert entries[0]['timestamp'] is not None
        assert entries[1]['timestamp'] is None

    def test_empty_directory(self, tmp_path):
        """Empty location folder → empty list."""
        loc_dir = tmp_path / 'airport_empty'
        loc_dir.mkdir()

        entries = scan_fmow_location(loc_dir)
        assert entries == []


# ===========================================================================
# Tests for build_fmow_dataframe()
# ===========================================================================

class TestBuildFmowDataframe:
    """Build a summary DataFrame from a category directory."""

    def test_dataframe_structure(self, tmp_path):
        """DataFrame should have the expected columns and dtypes."""
        cat_dir = tmp_path / 'airport'
        cat_dir.mkdir()

        _make_fmow_location(cat_dir, 'airport_0', [
            '2016-01-01T00:00:00Z', '2017-06-15T12:00:00Z',
        ])
        _make_fmow_location(cat_dir, 'airport_1', [
            '2018-03-10T08:00:00Z',
        ])

        df = build_fmow_dataframe(cat_dir)

        assert len(df) == 3
        assert 'location_id' in df.columns
        assert 'image_path' in df.columns
        assert 'timestamp' in df.columns
        assert 'date_str' in df.columns
        assert 'n_views' in df.columns

    def test_n_views_correct(self, tmp_path):
        """n_views should reflect the number of temporal views per location."""
        cat_dir = tmp_path / 'airport'
        cat_dir.mkdir()

        _make_fmow_location(cat_dir, 'airport_0', [
            '2016-01-01T00:00:00Z', '2017-01-01T00:00:00Z',
            '2018-01-01T00:00:00Z', '2019-01-01T00:00:00Z',
        ])
        _make_fmow_location(cat_dir, 'airport_1', ['2020-01-01T00:00:00Z'])

        df = build_fmow_dataframe(cat_dir)

        loc0_rows = df[df['location_id'] == 'airport_0']
        loc1_rows = df[df['location_id'] == 'airport_1']
        assert loc0_rows['n_views'].iloc[0] == 4
        assert loc1_rows['n_views'].iloc[0] == 1

    def test_empty_category(self, tmp_path):
        """Category with no location folders → empty DataFrame."""
        cat_dir = tmp_path / 'airport'
        cat_dir.mkdir()

        df = build_fmow_dataframe(cat_dir)
        assert len(df) == 0
