#!/usr/bin/env python3
"""One-time direct B0/B2 pseudo-label evaluation on the frozen holdout."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CLASS_NAMES = ("floor", "wall", "ceiling", "object")
NUM_CLASSES = len(CLASS_NAMES)
REQUIRED_ARRAYS = ("gt_labels", "b0_labels", "b2_labels")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_scene_list(path: Path) -> list[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"Invalid scene list: {path}")
    return values


def confusion(gt: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    valid = (gt >= 0) & (gt < NUM_CLASSES)
    valid &= (prediction >= 0) & (prediction < NUM_CLASSES)
    encoded = gt[valid].astype(np.int64) * NUM_CLASSES + prediction[valid].astype(np.int64)
    return np.bincount(
        encoded, minlength=NUM_CLASSES * NUM_CLASSES
    ).reshape(NUM_CLASSES, NUM_CLASSES)


def metrics(matrix: np.ndarray) -> dict[str, object]:
    data = matrix.astype(np.float64)
    tp = np.diag(data)
    support = data.sum(axis=1)
    predicted = data.sum(axis=0)
    union = support + predicted - tp
    iou = np.divide(tp, union, out=np.full(NUM_CLASSES, np.nan), where=union > 0)
    class_accuracy = np.divide(
        tp, support, out=np.full(NUM_CLASSES, np.nan), where=support > 0
    )
    total = float(data.sum())
    return {
        "miou_percent": 100.0 * float(np.nanmean(iou)),
        "overall_accuracy_percent": 100.0 * float(tp.sum() / total) if total else 0.0,
        "mean_class_accuracy_percent": 100.0 * float(np.nanmean(class_accuracy)),
        "per_class_iou_percent": {
            name: 100.0 * float(iou[index])
            for index, name in enumerate(CLASS_NAMES)
        },
        "valid_point_count": int(total),
    }


def bootstrap_mean_ci(
    values: np.ndarray, iterations: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    for start in range(0, iterations, 1000):
        stop = min(start + 1000, iterations)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        means[start:stop] = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def two_sided_sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    lower = sum(math.comb(n, index) for index in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * lower))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_direct(rows: list[dict[str, object]], path: Path) -> None:
    x = np.arange(NUM_CLASSES)
    width = 0.36
    fig, axis = plt.subplots(figsize=(8.4, 5.0), dpi=180)
    for index, row in enumerate(rows):
        scores = [row["per_class_iou_percent"][name] for name in CLASS_NAMES]
        axis.bar(x + (index - 0.5) * width, scores, width, label=row["method"])
    axis.set_xticks(x, CLASS_NAMES)
    axis.set_ylim(0, 100)
    axis.set_ylabel("IoU (%)")
    axis.set_title("Direct pseudo-label quality on the frozen holdout")
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--scene-list", type=Path, required=True)
    parser.add_argument("--expected-list-sha256", required=True)
    parser.add_argument("--expected-scene-count", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=91024)
    args = parser.parse_args()

    summary_path = args.output_dir / "final_direct_summary.json"
    if summary_path.exists():
        raise RuntimeError(
            f"Refusing to overwrite completed final result: {summary_path}"
        )
    actual_hash = sha256_file(args.scene_list)
    if actual_hash != args.expected_list_sha256:
        raise RuntimeError(
            f"Holdout split SHA256 mismatch: {actual_hash} != "
            f"{args.expected_list_sha256}"
        )
    scenes = read_scene_list(args.scene_list)
    if len(scenes) != args.expected_scene_count:
        raise RuntimeError(
            f"Holdout has {len(scenes)} scenes, expected {args.expected_scene_count}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    aggregate = {
        "B0_legacy": np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64),
        "B2_frozen": np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64),
    }
    per_scene: list[dict[str, object]] = []
    print(f"Opening the frozen holdout: {len(scenes)} scenes", flush=True)
    for position, scene_id in enumerate(scenes, start=1):
        cache_path = args.cache_root / f"{scene_id}.npz"
        if not cache_path.is_file():
            raise FileNotFoundError(f"Missing holdout cache: {cache_path}")
        with np.load(cache_path, allow_pickle=False) as payload:
            missing = sorted(set(REQUIRED_ARRAYS).difference(payload.files))
            if missing:
                raise ValueError(f"{cache_path} is missing {missing}")
            arrays = {name: payload[name].astype(np.int64) for name in REQUIRED_ARRAYS}
        lengths = {name: len(values) for name, values in arrays.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Array lengths disagree in {cache_path}: {lengths}")
        b0_matrix = confusion(arrays["gt_labels"], arrays["b0_labels"])
        b2_matrix = confusion(arrays["gt_labels"], arrays["b2_labels"])
        aggregate["B0_legacy"] += b0_matrix
        aggregate["B2_frozen"] += b2_matrix
        b0_metric = metrics(b0_matrix)
        b2_metric = metrics(b2_matrix)
        per_scene.append(
            {
                "scene_id": scene_id,
                "valid_point_count": b0_metric["valid_point_count"],
                "b0_miou_percent": b0_metric["miou_percent"],
                "b2_miou_percent": b2_metric["miou_percent"],
                "b2_minus_b0_miou_pp": (
                    b2_metric["miou_percent"] - b0_metric["miou_percent"]
                ),
                "b0_oa_percent": b0_metric["overall_accuracy_percent"],
                "b2_oa_percent": b2_metric["overall_accuracy_percent"],
            }
        )
        print(f"[{position:02d}/{len(scenes)}] {scene_id}", flush=True)

    direct_rows = []
    for method, matrix in aggregate.items():
        result = metrics(matrix)
        direct_rows.append({"method": method, **result})
        np.savetxt(
            args.output_dir / f"{method}_confusion_matrix.csv",
            matrix,
            delimiter=",",
            fmt="%d",
        )
    deltas = np.asarray(
        [row["b2_minus_b0_miou_pp"] for row in per_scene], dtype=np.float64
    )
    low, high = bootstrap_mean_ci(
        deltas, max(1000, args.bootstrap_iterations), args.seed
    )
    wins = int(np.sum(deltas > 0))
    losses = int(np.sum(deltas < 0))
    ties = int(np.sum(deltas == 0))
    aggregate_delta = (
        direct_rows[1]["miou_percent"] - direct_rows[0]["miou_percent"]
    )
    summary = {
        "protocol": {
            "target": "frozen_final_holdout",
            "scene_list": str(args.scene_list.resolve()),
            "scene_list_sha256": actual_hash,
            "scene_count": len(scenes),
            "cache_root": str(args.cache_root.resolve()),
            "read_only": True,
        },
        "direct_quality": direct_rows,
        "paired_scene_analysis": {
            "aggregate_b2_minus_b0_miou_pp": aggregate_delta,
            "mean_scene_delta_miou_pp": float(deltas.mean()),
            "median_scene_delta_miou_pp": float(np.median(deltas)),
            "bootstrap_95ci_low_pp": low,
            "bootstrap_95ci_high_pp": high,
            "b2_scene_wins": wins,
            "b2_scene_losses": losses,
            "ties": ties,
            "two_sided_sign_test_p": two_sided_sign_test(wins, losses),
        },
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    flat_rows = []
    for row in direct_rows:
        flat = {
            "method": row["method"],
            "miou_percent": row["miou_percent"],
            "overall_accuracy_percent": row["overall_accuracy_percent"],
            "mean_class_accuracy_percent": row["mean_class_accuracy_percent"],
            "valid_point_count": row["valid_point_count"],
        }
        for name in CLASS_NAMES:
            flat[f"iou_{name}_percent"] = row["per_class_iou_percent"][name]
        flat_rows.append(flat)
    write_csv(args.output_dir / "final_direct_quality.csv", flat_rows)
    write_csv(args.output_dir / "final_direct_per_scene.csv", per_scene)
    plot_direct(direct_rows, args.output_dir / "final_direct_per_class.png")

    lines = [
        "# Frozen final-holdout direct pseudo-label evaluation",
        "",
        "| Method | mIoU (%) | OA (%) | Floor IoU | Wall IoU | Ceiling IoU | Object IoU |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in direct_rows:
        scores = row["per_class_iou_percent"]
        lines.append(
            f"| {row['method']} | {row['miou_percent']:.4f} | "
            f"{row['overall_accuracy_percent']:.4f} | "
            f"{scores['floor']:.4f} | {scores['wall']:.4f} | "
            f"{scores['ceiling']:.4f} | {scores['object']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"- Aggregate B2 \u2212 B0 mIoU: {aggregate_delta:+.4f} pp",
            f"- Mean paired-scene delta: {deltas.mean():+.4f} pp",
            f"- Bootstrap 95% CI: [{low:+.4f}, {high:+.4f}] pp",
            f"- Scene wins/losses/ties: {wins}/{losses}/{ties}",
            f"- Exact two-sided sign-test p: {two_sided_sign_test(wins, losses):.6g}",
            "",
            "This is a terminal frozen-holdout result. It must be reported as observed "
            "and must not be used for further model or threshold selection.",
            "",
        ]
    )
    (args.output_dir / "final_direct_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print("=" * 72)
    print(f"B0 direct mIoU: {direct_rows[0]['miou_percent']:.4f}%")
    print(f"B2 direct mIoU: {direct_rows[1]['miou_percent']:.4f}%")
    print(f"B2 - B0: {aggregate_delta:+.4f} pp")
    print(f"Paired-scene 95% CI: [{low:+.4f}, {high:+.4f}] pp")
    print("FROZEN DIRECT EVALUATION: COMPLETE")


if __name__ == "__main__":
    main()
