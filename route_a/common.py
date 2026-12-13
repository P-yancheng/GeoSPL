"""Shared deterministic I/O and metric helpers for the route-A scripts."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np


CLASS_NAMES = ("floor", "wall", "ceiling", "object")
NUM_CLASSES = len(CLASS_NAMES)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_json(path: str | Path) -> dict[str, object]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return payload


def write_json(path: str | Path, payload: object) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def read_scene_ids(path: str | Path) -> list[str]:
    source = Path(path)
    values = [
        line.strip()
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not values:
        raise ValueError(f"No scene IDs found in {source}")
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate scene IDs found in {source}")
    return values


def deterministic_scene_seed(base_seed: int, scene_id: str) -> int:
    digest = hashlib.sha256(scene_id.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], "little", signed=False)
    return int((int(base_seed) + offset) % (2**32 - 1))


def select_cost_scenes(scene_ids: Iterable[str], count: int) -> list[str]:
    ordered = sorted(
        scene_ids,
        key=lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest(),
    )
    return ordered[: max(1, int(count))]


def confusion_matrix(ground_truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    gt = np.asarray(ground_truth, dtype=np.int64).reshape(-1)
    pred = np.asarray(prediction, dtype=np.int64).reshape(-1)
    if gt.shape != pred.shape:
        raise ValueError(f"GT/prediction shapes differ: {gt.shape} vs {pred.shape}")
    valid = (gt >= 0) & (gt < NUM_CLASSES)
    valid &= (pred >= 0) & (pred < NUM_CLASSES)
    encoded = gt[valid] * NUM_CLASSES + pred[valid]
    return np.bincount(
        encoded,
        minlength=NUM_CLASSES * NUM_CLASSES,
    ).reshape(NUM_CLASSES, NUM_CLASSES)


def metrics_from_confusion(matrix: np.ndarray) -> dict[str, object]:
    data = np.asarray(matrix, dtype=np.float64)
    if data.shape != (NUM_CLASSES, NUM_CLASSES):
        raise ValueError(f"Expected a 4x4 confusion matrix, got {data.shape}")
    true_positive = np.diag(data)
    support = data.sum(axis=1)
    predicted = data.sum(axis=0)
    union = support + predicted - true_positive
    iou = np.divide(
        true_positive,
        union,
        out=np.full(NUM_CLASSES, np.nan),
        where=union > 0,
    )
    class_accuracy = np.divide(
        true_positive,
        support,
        out=np.full(NUM_CLASSES, np.nan),
        where=support > 0,
    )
    total = float(data.sum())
    return {
        "miou_percent": 100.0 * float(np.nanmean(iou)),
        "overall_accuracy_percent": (
            100.0 * float(true_positive.sum() / total) if total else float("nan")
        ),
        "mean_class_accuracy_percent": 100.0 * float(np.nanmean(class_accuracy)),
        "per_class_iou_percent": {
            name: 100.0 * float(iou[index])
            for index, name in enumerate(CLASS_NAMES)
        },
        "valid_point_count": int(total),
    }


def exact_two_sided_sign_test(wins: int, losses: int) -> float:
    n = int(wins) + int(losses)
    if n == 0:
        return 1.0
    k = min(int(wins), int(losses))
    lower = sum(math.comb(n, index) for index in range(k + 1)) / (2**n)
    return float(min(1.0, 2.0 * lower))


def paired_bootstrap_mean_ci(
    values: np.ndarray,
    iterations: int,
    seed: int,
    confidence_level: float,
) -> tuple[float, float]:
    data = np.asarray(values, dtype=np.float64)
    if len(data) == 0:
        return float("nan"), float("nan")
    if len(data) == 1:
        return float(data[0]), float(data[0])
    alpha = 1.0 - float(confidence_level)
    rng = np.random.default_rng(seed)
    means = np.empty(int(iterations), dtype=np.float64)
    chunk_size = 1000
    for start in range(0, int(iterations), chunk_size):
        stop = min(start + chunk_size, int(iterations))
        indices = rng.integers(0, len(data), size=(stop - start, len(data)))
        means[start:stop] = data[indices].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm family-wise adjusted p-values in original order."""
    count = len(p_values)
    if count == 0:
        return []
    order = np.argsort(np.asarray(p_values, dtype=np.float64))
    adjusted_sorted = np.empty(count, dtype=np.float64)
    running = 0.0
    for rank, original_index in enumerate(order):
        candidate = (count - rank) * float(p_values[int(original_index)])
        running = max(running, candidate)
        adjusted_sorted[rank] = min(1.0, running)
    result = np.empty(count, dtype=np.float64)
    for rank, original_index in enumerate(order):
        result[int(original_index)] = adjusted_sorted[rank]
    return result.tolist()


def json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value
