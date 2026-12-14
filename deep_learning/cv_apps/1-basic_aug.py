#!/usr/bin/env python3
"""Apply basic image and bounding box augmentation for object detection."""

import albumentations as A
import numpy as np


def basic_aug(image, bboxes, labels):
    """Return a seeded augmentation of an image, VOC boxes, and labels."""
    transform = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.Affine(
                translate_percent=0.1,
                scale=(0.9, 1.1),
                rotate=(-30, 0),
                p=0.5,
            ),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["labels"],
        ),
        seed=42,
    )

    result = transform(image=image, bboxes=bboxes, labels=labels)
    boxes = np.asarray(result["bboxes"], dtype=np.float32).reshape(-1, 4)
    return result["image"], boxes, list(result["labels"])
