"""Semantic-segmentation metrics."""
from __future__ import annotations

from typing import Dict
import numpy as np


def confusion_matrix(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    num_classes: int,
    ignore_index: int = -1,
) -> np.ndarray:
    gt = np.asarray(ground_truth, dtype=np.int64).reshape(-1)
    pred = np.asarray(prediction, dtype=np.int64).reshape(-1)
    if gt.shape != pred.shape:
        raise ValueError(f"Ground truth and prediction shapes differ: {gt.shape} vs {pred.shape}")

    valid = (
        (gt != ignore_index)
        & (gt >= 0)
        & (gt < num_classes)
        & (pred >= 0)
        & (pred < num_classes)
    )
    encoded = gt[valid] * num_classes + pred[valid]
    return np.bincount(encoded, minlength=num_classes**2).reshape(num_classes, num_classes)


def segmentation_metrics(cm: np.ndarray) -> Dict[str, object]:
    matrix = np.asarray(cm, dtype=np.int64)
    tp = np.diag(matrix).astype(np.float64)
    gt_count = matrix.sum(axis=1).astype(np.float64)
    pred_count = matrix.sum(axis=0).astype(np.float64)
    union = gt_count + pred_count - tp

    iou = np.divide(tp, union, out=np.full_like(tp, np.nan), where=union > 0)
    class_accuracy = np.divide(
        tp, gt_count, out=np.full_like(tp, np.nan), where=gt_count > 0
    )
    precision = np.divide(
        tp, pred_count, out=np.full_like(tp, np.nan), where=pred_count > 0
    )
    recall = class_accuracy.copy()
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.full_like(tp, np.nan),
        where=(precision + recall) > 0,
    )

    total = matrix.sum()
    overall_accuracy = float(tp.sum() / total) if total > 0 else float("nan")

    return {
        "iou": iou,
        "miou": float(np.nanmean(iou)),
        "class_accuracy": class_accuracy,
        "mean_class_accuracy": float(np.nanmean(class_accuracy)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "overall_accuracy": overall_accuracy,
        "valid_points": int(total),
    }
