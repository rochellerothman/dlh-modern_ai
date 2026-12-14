#!/usr/bin/env python3
"""Tune YOLO confidence and NMS IoU thresholds on a validation set."""

from itertools import product
from os import PathLike

from ultralytics import YOLO


def inference_tuning(
    data_yaml,
    model,
    conf_list=[0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
    iou_list=[0.4, 0.45, 0.5, 0.55, 0.6, 0.65],
    imgsz=640,
):
    """Return the best thresholds, their metrics, and every trial result."""
    if len(conf_list) == 0 or len(iou_list) == 0:
        raise ValueError("Both threshold lists must contain at least one value.")

    if isinstance(model, (str, PathLike)):
        model = YOLO(str(model))

    all_results = []
    for conf, iou in product(conf_list, iou_list):
        metrics = model.val(
            data=data_yaml,
            split="val",
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            plots=False,
            verbose=False,
        )

        precision = float(metrics.box.mp)
        recall = float(metrics.box.mr)
        total = precision + recall
        f1 = 2.0 * precision * recall / total if total else 0.0

        all_results.append({
            "conf": float(conf),
            "iou": float(iou),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    best = max(
        all_results,
        key=lambda result: (result["map50_95"], result["map50"]),
    )

    return {
        "best_conf": best["conf"],
        "best_iou": best["iou"],
        "best_metrics": {
            name: best[name]
            for name in ("map50", "map50_95", "precision", "recall", "f1")
        },
        "all_results": all_results,
    }
