"""
utils/dior_functions.py
=======================
Pure functions for converting DIOR (Pascal VOC XML) annotations to YOLO
format and creating train/val splits.

DIOR is a large-scale aerial image dataset with 20 object classes and
Pascal VOC style annotations.  These functions extract a single target
class (e.g. 'ship') and produce the directory layout that Ultralytics
YOLO expects for training.

Intended import:
    from utils.dior_functions import (
        parse_voc_annotation, voc_bbox_to_yolo,
        convert_voc_to_yolo, create_yolo_split,
    )
"""

import xml.etree.ElementTree as ET
import shutil
import random
from pathlib import Path


# ---------------------------------------------------------------------------
# Single-annotation parsing
# ---------------------------------------------------------------------------

def parse_voc_annotation(xml_path: Path,
                         target_class: str = 'ship') -> tuple:
    """
    Parse a Pascal VOC XML annotation file.

    Returns bounding boxes for the target class and the image dimensions
    recorded in the XML.

    Parameters
    ----------
    xml_path : Path
        Path to a Pascal VOC XML annotation file.
    target_class : str
        Class name to extract (case-insensitive match).

    Returns
    -------
    boxes : list of dict
        Each dict: {'xmin': int, 'ymin': int, 'xmax': int, 'ymax': int}.
        Empty list if no objects of the target class are found.
    img_size : tuple of (int, int)
        (width, height) of the image as recorded in the XML <size> element.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Image dimensions from XML <size> element
    size_el = root.find('size')
    img_w = int(size_el.find('width').text)
    img_h = int(size_el.find('height').text)

    target_lower = target_class.lower()
    boxes = []
    for obj in root.findall('object'):
        name = obj.find('name').text.strip().lower()
        if name == target_lower:
            bndbox = obj.find('bndbox')
            boxes.append({
                'xmin': int(round(float(bndbox.find('xmin').text))),
                'ymin': int(round(float(bndbox.find('ymin').text))),
                'xmax': int(round(float(bndbox.find('xmax').text))),
                'ymax': int(round(float(bndbox.find('ymax').text))),
            })

    return boxes, (img_w, img_h)


# ---------------------------------------------------------------------------
# Coordinate conversion
# ---------------------------------------------------------------------------

def voc_bbox_to_yolo(xmin: int, ymin: int, xmax: int, ymax: int,
                     img_w: int, img_h: int) -> tuple:
    """
    Convert a Pascal VOC bounding box to YOLO normalized format.

    VOC uses absolute pixel coordinates (xmin, ymin, xmax, ymax).
    YOLO uses centre-relative normalized coordinates (cx, cy, w, h),
    all in the range [0, 1].

    Parameters
    ----------
    xmin, ymin, xmax, ymax : int
        Absolute pixel coordinates of the bounding box.
    img_w, img_h : int
        Width and height of the image in pixels.

    Returns
    -------
    tuple of (float, float, float, float)
        (cx, cy, w, h) normalized to [0, 1].
    """
    cx = (xmin + xmax) / 2.0 / img_w
    cy = (ymin + ymax) / 2.0 / img_h
    w  = (xmax - xmin) / img_w
    h  = (ymax - ymin) / img_h
    return (cx, cy, w, h)


# ---------------------------------------------------------------------------
# Batch VOC → YOLO conversion
# ---------------------------------------------------------------------------

def convert_voc_to_yolo(annotations_dir: Path,
                        images_dir: Path,
                        output_dir: Path,
                        target_class: str = 'ship',
                        include_background: bool = True,
                        background_fraction: float = 0.15) -> dict:
    """
    Batch-convert Pascal VOC XML annotations to YOLO .txt label files
    for a single target class.

    For each XML file in annotations_dir, this function:
      1. Parses the XML for target_class bounding boxes.
      2. Converts each box to YOLO format (class_id=0 since single class).
      3. Writes a .txt label file to output_dir/labels/.
      4. Copies the corresponding image to output_dir/images/.

    Images with NO target-class objects are optionally included as
    "background" examples (empty .txt files).  Including some backgrounds
    helps the detector learn to suppress false positives.

    Parameters
    ----------
    annotations_dir : Path
        Directory containing Pascal VOC XML files.
    images_dir : Path
        Directory containing the corresponding JPEG images.
    output_dir : Path
        Root of the YOLO dataset.  Subdirs images/ and labels/ are created.
    target_class : str
        Object class to extract.
    include_background : bool
        Whether to include images that lack the target class.
    background_fraction : float
        Fraction of background images to include (0.0–1.0).  Only used
        when include_background is True.  Keeps the dataset balanced.

    Returns
    -------
    dict
        Stats: images_with_target, total_boxes, background_images, skipped.
    """
    labels_dir = output_dir / 'labels'
    imgs_out   = output_dir / 'images'
    labels_dir.mkdir(parents=True, exist_ok=True)
    imgs_out.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(annotations_dir.glob('*.xml'))
    assert len(xml_files) > 0, (
        f"No XML annotation files found in {annotations_dir}"
    )

    stats = {
        'images_with_target': 0,
        'total_boxes': 0,
        'background_images': 0,
        'skipped': 0,
    }

    background_candidates = []

    for xml_path in xml_files:
        stem = xml_path.stem

        # Find the corresponding image (try .jpg then .png)
        img_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
            candidate = images_dir / f'{stem}{ext}'
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            stats['skipped'] += 1
            continue

        boxes, (img_w, img_h) = parse_voc_annotation(xml_path, target_class)

        if len(boxes) > 0:
            # Write YOLO label file
            label_lines = []
            for box in boxes:
                cx, cy, w, h = voc_bbox_to_yolo(
                    box['xmin'], box['ymin'], box['xmax'], box['ymax'],
                    img_w, img_h
                )
                label_lines.append(f'0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')

            label_path = labels_dir / f'{stem}.txt'
            label_path.write_text('\n'.join(label_lines) + '\n')

            # Copy image
            shutil.copy2(img_path, imgs_out / img_path.name)

            stats['images_with_target'] += 1
            stats['total_boxes'] += len(boxes)

        else:
            background_candidates.append((stem, img_path))

    # Include a subsample of background images
    if include_background and background_candidates:
        rng = random.Random(42)
        n_bg = max(1, int(len(background_candidates) * background_fraction))
        n_bg = min(n_bg, len(background_candidates))
        selected_bg = rng.sample(background_candidates, n_bg)

        for stem, img_path in selected_bg:
            # Empty label file = YOLO convention for background
            label_path = labels_dir / f'{stem}.txt'
            label_path.write_text('')
            shutil.copy2(img_path, imgs_out / img_path.name)
            stats['background_images'] += 1

    return stats


# ---------------------------------------------------------------------------
# Train/val split
# ---------------------------------------------------------------------------

def create_yolo_split(source_dir: Path,
                      output_dir: Path,
                      dataset_name: str = 'ship',
                      val_fraction: float = 0.2,
                      seed: int = 42) -> dict:
    """
    Split a flat YOLO dataset (images/ + labels/) into train/val subsets
    and write the dataset.yaml configuration file.

    Parameters
    ----------
    source_dir : Path
        Directory with images/ and labels/ subdirectories (from
        convert_voc_to_yolo).
    output_dir : Path
        Root of the split dataset.  Creates:
          output_dir/images/train/  output_dir/images/val/
          output_dir/labels/train/  output_dir/labels/val/
          output_dir/{dataset_name}.yaml
    dataset_name : str
        Name used for the YAML file and the single class label.
    val_fraction : float
        Fraction of images for validation (0.0–1.0).
    seed : int
        Random seed for reproducible splits.

    Returns
    -------
    dict
        Stats: train_images, val_images, yaml_path.
    """
    src_images = source_dir / 'images'
    src_labels = source_dir / 'labels'

    # Gather all image stems that have a matching label file
    image_files = sorted(
        [f for f in src_images.iterdir()
         if f.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
    )
    assert len(image_files) > 0, f"No images found in {src_images}"

    # Shuffle deterministically
    rng = random.Random(seed)
    rng.shuffle(image_files)

    # Split
    n_val = max(1, int(len(image_files) * val_fraction))
    val_files  = image_files[:n_val]
    train_files = image_files[n_val:]

    # Create output directories
    for split in ['train', 'val']:
        (output_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)

    def _copy_split(file_list, split_name):
        for img_file in file_list:
            stem = img_file.stem
            # Copy image
            shutil.copy2(img_file, output_dir / 'images' / split_name / img_file.name)
            # Copy label (may be empty for backgrounds)
            label_file = src_labels / f'{stem}.txt'
            if label_file.exists():
                shutil.copy2(label_file, output_dir / 'labels' / split_name / label_file.name)
            else:
                # No label = background, write empty file
                (output_dir / 'labels' / split_name / f'{stem}.txt').write_text('')

    _copy_split(train_files, 'train')
    _copy_split(val_files, 'val')

    # Write dataset.yaml
    # Use absolute path so YOLO training works from any working directory
    yaml_path = output_dir / f'{dataset_name}.yaml'
    yaml_content = (
        f'path: {output_dir.resolve()}\n'
        f'train: images/train\n'
        f'val: images/val\n'
        f'\n'
        f'names:\n'
        f'  0: {dataset_name}\n'
    )
    yaml_path.write_text(yaml_content)

    return {
        'train_images': len(train_files),
        'val_images': len(val_files),
        'yaml_path': yaml_path,
    }
