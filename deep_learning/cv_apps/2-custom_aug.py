#!/usr/bin/env python3
"""Apply Albumentations blur and distortion for object detection."""

import albumentations as A
import numpy as np


def custom_aug(image, bboxes, labels):
    """Return an augmented image, Pascal VOC boxes, and paired labels."""
    transform = A.Compose(
        [
            A.MotionBlur(blur_limit=5, p=0.9),
            A.OneOf(
                [
                    A.ElasticTransform(alpha=1, sigma=50, p=0.2),
                    A.OpticalDistortion(distort_limit=0.05, p=0.2),
                ],
                p=0.9,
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
