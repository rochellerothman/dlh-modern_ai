#!/usr/bin/env python3
"""Train an Ultralytics YOLO detector with configurable augmentation."""

from ultralytics import YOLO
import albumentations as A


DISABLED_NATIVE_AUG = {
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.0,
    "degrees": 0.0,
    "translate": 0.0,
    "scale": 0.0,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.0,
    "bgr": 0.0,
    "mosaic": 0.0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "copy_paste": 0.0,
    "multi_scale": 0.0,
}


def train_with_augmentation(
    data,
    model_path="yolov8n.pt",
    epochs=100,
    imgsz=640,
    batch=16,
    augmentation=False,
    yolo_aug_params=None,
    albumentations_transforms=None,
    save=False,
    plots=False,
    verbose=False,
):
    """Train a YOLO detector and return the model and training results."""
    train_options = {
        "data": data,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "save": save,
        "plots": plots,
        "verbose": verbose,
    }

    if albumentations_transforms is not None:
        train_options.update(DISABLED_NATIVE_AUG)
        train_options["augmentations"] = (
            albumentations_transforms or [A.NoOp(p=1.0)]
        )
    elif augmentation:
        train_options.update(yolo_aug_params or {})
    else:
        train_options.update(DISABLED_NATIVE_AUG)
        train_options["augmentations"] = [A.NoOp(p=1.0)]

    model = YOLO(model_path)
    results = model.train(**train_options)
    return model, results
