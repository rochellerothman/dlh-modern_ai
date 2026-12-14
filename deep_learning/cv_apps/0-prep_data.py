#!/usr/bin/env python3
"""Prepare a three-class YOLO detection dataset from Pascal VOC 2012."""

import argparse
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET


CLASSES = {"person": 0, "car": 1, "bicycle": 2}
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "datasets" / "detection"
DATA_YAML = (
    "path: datasets/detection/\n"
    "train: images/train\n"
    "val: images/val\n"
    "\n"
    "nc: 3\n"
    'names: ["person", "car", "bicycle"]\n'
)


def read_samples(sample_file):
    """Read unique VOC image IDs from a course sample list."""
    image_ids = []
    for line in sample_file.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            image_ids.append(Path(line.strip()).stem)
    return list(dict.fromkeys(image_ids))


def convert_annotation(xml_path):
    """Return YOLO label rows for the target objects in one VOC XML file."""
    annotation = ET.parse(xml_path).getroot()
    image_width = int(annotation.findtext("size/width"))
    image_height = int(annotation.findtext("size/height"))
    rows = []

    for obj in annotation.findall("object"):
        name = obj.findtext("name")
        if name not in CLASSES:
            continue

        box = obj.find("bndbox")
        # Convert one-based inclusive VOC coordinates to pixel edges.
        left = int(box.findtext("xmin")) - 1
        top = int(box.findtext("ymin")) - 1
        right = int(box.findtext("xmax"))
        bottom = int(box.findtext("ymax"))

        x_center = (left + right) / (2 * image_width)
        y_center = (top + bottom) / (2 * image_height)
        width = (right - left) / image_width
        height = (bottom - top) / image_height

        rows.append(
            f"{CLASSES[name]} {x_center:.6f} {y_center:.6f} "
            f"{width:.6f} {height:.6f}\n"
        )

    return "".join(rows)


def prepare_split(voc_dir, image_ids, split):
    """Copy the selected images and write their matching YOLO labels."""
    image_dir = DATASET_DIR / "images" / split
    label_dir = DATASET_DIR / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for image_id in image_ids:
        image_path = voc_dir / "JPEGImages" / f"{image_id}.jpg"
        xml_path = voc_dir / "Annotations" / f"{image_id}.xml"
        labels = convert_annotation(xml_path)
        shutil.copyfile(image_path, image_dir / image_path.name)
        label_path = label_dir / f"{image_id}.txt"
        label_path.write_text(labels, encoding="utf-8")

    print(f"{split}: prepared {len(image_ids)} images")


def main():
    """Read the input paths and prepare both detection dataset splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voc_dir", type=Path)
    parser.add_argument("train_samples", type=Path)
    parser.add_argument("val_samples", type=Path)
    args = parser.parse_args()

    train_ids = read_samples(args.train_samples)
    val_ids = read_samples(args.val_samples)
    if not train_ids or not val_ids:
        parser.error("Both sample lists must contain at least one image ID.")

    overlap = set(train_ids) & set(val_ids)
    if overlap:
        parser.error(f"Sample lists share {len(overlap)} image IDs.")

    prepare_split(args.voc_dir, train_ids, "train")
    prepare_split(args.voc_dir, val_ids, "val")
    (DATASET_DIR / "data.yaml").write_text(DATA_YAML, encoding="utf-8")


if __name__ == "__main__":
    main()
