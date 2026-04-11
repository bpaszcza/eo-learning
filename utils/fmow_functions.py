"""
utils/fmow_functions.py
=======================
Pure functions for parsing fMoW (Functional Map of the World) dataset
metadata and creating temporal visualisation grids.

fMoW organises imagery by geographic location, with each location folder
containing multiple temporal revisits.  Each image has a companion JSON
metadata file with a timestamp and bounding box.

Intended import:
    from utils.fmow_functions import (
        parse_fmow_metadata, scan_fmow_location,
        build_fmow_dataframe, create_temporal_grid,
    )
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Single metadata file parsing
# ---------------------------------------------------------------------------

def parse_fmow_metadata(json_path: Path) -> dict:
    """
    Parse a single fMoW JSON metadata file.

    The fMoW JSON schema includes a top-level 'bounding_boxes' array.
    Each entry has 'timestamp', 'box' (pixel coordinates), and optionally
    GSD and other acquisition metadata.  We extract the timestamp from
    the first bounding box entry.

    Parameters
    ----------
    json_path : Path
        Path to an fMoW *_rgb.json metadata file.

    Returns
    -------
    dict with keys:
        timestamp : datetime or None
            Parsed UTC acquisition timestamp.
        date_str : str or None
            ISO date string (YYYY-MM-DD) for display.
        image_path : Path
            Path to the corresponding image file (.jpg, derived from
            the JSON filename by replacing _rgb.json with _rgb.jpg).
        json_path : Path
            The input JSON path (kept for traceability).
        raw_metadata : dict
            The first bounding_box entry for additional fields.
        gsd : float or None
            Ground sample distance in metres (top-level field).
        country_code : str or None
            ISO 3166-1 alpha-3 country code (top-level field).
        cloud_cover : int or None
            Cloud cover percentage 0-100 (top-level field).

    Note
    ----
    In fMoW v1 JSON the acquisition 'timestamp' is a **top-level** field,
    not nested inside bounding_boxes entries.
    """
    with open(json_path, 'r') as f:
        meta = json.load(f)

    # Derive image path from json path: same name but .jpg
    # fMoW naming: airport_0_0_rgb.json → airport_0_0_rgb.jpg
    image_path = json_path.with_suffix('.jpg')
    if not image_path.exists():
        # Some fMoW entries use .tif
        image_path = json_path.with_suffix('.tif')

    timestamp = None
    date_str = None
    raw_bb = {}

    bbs = meta.get('bounding_boxes', [])
    raw_bb = bbs[0] if bbs else {}

    # fMoW v1 JSON: 'timestamp' is a top-level field, NOT inside bounding_boxes.
    # Earlier versions mistakenly looked inside bbs[0] — this is the fix.
    ts_str = meta.get('timestamp') or raw_bb.get('timestamp')
    if ts_str:
        # fMoW timestamps look like "2016-07-14T10:23:45Z" or similar
        # Try multiple formats to be robust
        for fmt in ['%Y-%m-%dT%H:%M:%SZ', '%Y-%m-%dT%H:%M:%S',
                    '%Y-%m-%d %H:%M:%S', '%Y-%m-%d']:
            try:
                timestamp = datetime.strptime(ts_str, fmt)
                date_str = timestamp.strftime('%Y-%m-%d')
                break
            except ValueError:
                continue

    return {
        'timestamp': timestamp,
        'date_str': date_str,
        'image_path': image_path,
        'json_path': json_path,
        'raw_metadata': raw_bb,
        'gsd': meta.get('gsd'),
        'country_code': meta.get('country_code'),
        'cloud_cover': meta.get('cloud_cover'),
    }


# ---------------------------------------------------------------------------
# Location-level scanning
# ---------------------------------------------------------------------------

def scan_fmow_location(location_dir: Path) -> list:
    """
    Scan a single fMoW location folder and return metadata for all
    temporal views, sorted chronologically.

    Parameters
    ----------
    location_dir : Path
        Path to a folder like data/fmow/airport/airport_42/.

    Returns
    -------
    list of dict
        One entry per temporal view, sorted by timestamp (earliest first).
        Each dict is the output of parse_fmow_metadata().
        Entries with unparseable timestamps are placed at the end.
    """
    json_files = sorted(location_dir.glob('*_rgb.json'))
    entries = [parse_fmow_metadata(jp) for jp in json_files]

    # Sort: entries with valid timestamps first (chronological),
    # then entries with None timestamps
    with_ts  = [e for e in entries if e['timestamp'] is not None]
    no_ts    = [e for e in entries if e['timestamp'] is None]
    with_ts.sort(key=lambda e: e['timestamp'])

    return with_ts + no_ts


# ---------------------------------------------------------------------------
# Category-level DataFrame builder
# ---------------------------------------------------------------------------

def build_fmow_dataframe(category_dir: Path) -> pd.DataFrame:
    """
    Scan an entire fMoW category directory and return a DataFrame
    summarising every image across all locations.

    Parameters
    ----------
    category_dir : Path
        Path to a category folder, e.g. data/fmow/airport/.

    Returns
    -------
    pd.DataFrame with columns:
        location_id : str   (folder name, e.g. 'airport_42')
        image_path  : str   (absolute path to image file)
        json_path   : str   (absolute path to JSON metadata)
        timestamp   : datetime or NaT
        date_str    : str or None
        n_views     : int   (total temporal views for this location)
    """
    rows = []

    # Each subfolder is one geographic location
    location_dirs = sorted(
        [d for d in category_dir.iterdir() if d.is_dir()]
    )

    for loc_dir in location_dirs:
        entries = scan_fmow_location(loc_dir)
        n_views = len(entries)

        for entry in entries:
            rows.append({
                'location_id': loc_dir.name,
                'image_path': str(entry['image_path']),
                'json_path': str(entry['json_path']),
                'timestamp': entry['timestamp'],
                'date_str': entry['date_str'],
                'n_views': n_views,
                'gsd': entry.get('gsd'),
                'country_code': entry.get('country_code'),
                'cloud_cover': entry.get('cloud_cover'),
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    return df


# ---------------------------------------------------------------------------
# Temporal grid visualisation
# ---------------------------------------------------------------------------

def create_temporal_grid(locations_data: list,
                         location_labels: list = None,
                         max_cols: int = None,
                         thumb_size: tuple = (256, 256)) -> plt.Figure:
    """
    Create a matplotlib figure with one row per location and columns
    showing chronological temporal views.

    Parameters
    ----------
    locations_data : list of list of dict
        Outer list = locations.  Inner list = temporal views (sorted).
        Each dict must have 'image_path' (Path or str) and 'date_str'.
    location_labels : list of str, optional
        Row labels (one per location).  Defaults to 'Location 0', etc.
    max_cols : int, optional
        Cap the number of columns.  If a location has more views than
        max_cols, only the first max_cols are shown.
    thumb_size : tuple of (int, int)
        (width, height) for each thumbnail in pixels.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n_rows = len(locations_data)
    n_cols = max(len(views) for views in locations_data)
    if max_cols is not None:
        n_cols = min(n_cols, max_cols)

    if location_labels is None:
        location_labels = [f'Location {i}' for i in range(n_rows)]

    fig_w = 2.5 * n_cols + 1.5   # extra space for row labels
    fig_h = 2.8 * n_rows
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(fig_w, fig_h),
        squeeze=False,
    )

    for row_idx, views in enumerate(locations_data):
        for col_idx in range(n_cols):
            ax = axes[row_idx, col_idx]

            if col_idx < len(views):
                entry = views[col_idx]
                img_path = Path(entry['image_path'])

                if img_path.exists():
                    img = Image.open(img_path)
                    img = img.resize(thumb_size, Image.LANCZOS)
                    ax.imshow(np.array(img))
                else:
                    ax.text(0.5, 0.5, 'Missing', ha='center', va='center',
                            transform=ax.transAxes, fontsize=9, color='red')

                # Date label below the image
                date_label = entry.get('date_str', '?')
                ax.set_title(date_label, fontsize=8, pad=3)
            else:
                ax.set_visible(False)

            ax.set_xticks([])
            ax.set_yticks([])

        # Row label on the left
        axes[row_idx, 0].set_ylabel(
            location_labels[row_idx],
            fontsize=9, fontweight='bold', rotation=0,
            labelpad=60, va='center',
        )

    fig.suptitle('Temporal Progression — fMoW Airports', fontsize=13,
                 fontweight='bold', y=1.01)
    fig.tight_layout()
    return fig
