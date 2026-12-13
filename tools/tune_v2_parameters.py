r"""Tune the CPU-friendly V2 pseudo-label parameters on development scenes.

This script is intended only for a small development set. Ground-truth labels are
used to select hyperparameters, so the same scenes must not be reported later as
the final validation set.

Run from the repository root. The development ID list, not the contents of a
data directory, determines which scans can enter this search.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sys
import time
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.label_mapping import IGNORE_INDEX, NUM_CLASSES, CLASS_NAMES, map_nyu40_to_four
from utils.metrics import segmentation_metrics
from utils.pseudo_label_v2 import (
    V2Parameters,
    _distance_to_convex_hull,
    _histogram_mode,
    _segment_median,
    _segment_min_max,
    apply_axis_alignment,
    estimate_normals,
    load_seg_indices,
)
from utils.scannet_io import load_scannet_scene


REQUIRED_PATTERNS = (
    "{scene}.txt",
    "{scene}_vh_clean_2.ply",
    "{scene}_vh_clean_2.labels.ply",
    "{scene}_vh_clean_2.0.010000.segs.json",
)


@dataclass
class SceneFeatures:
    scene_id: str
    z: np.ndarray
    abs_normal_z: np.ndarray
    segment_z: np.ndarray
    segment_normal_z: np.ndarray
    segment_boundary: np.ndarray
    segment_curvature: np.ndarray
    segment_z_span: np.ndarray
    segment_gt_counts: np.ndarray
    valid_gt_support: np.ndarray


def is_complete(scene_dir: Path) -> bool:
    scene_id = scene_dir.name
    return all(
        (scene_dir / pattern.format(scene=scene_id)).is_file()
        for pattern in REQUIRED_PATTERNS
    )


def prepare_scene_features(
    scene_dir: Path,
    normal_k: int,
) -> SceneFeatures:
    scene_id = scene_dir.name
    scene = load_scannet_scene(scene_dir, scene_id)
    if scene.raw_labels is None:
        raise FileNotFoundError(f"Missing semantic labels for {scene_id}")

    xyz = apply_axis_alignment(scene.xyz, scene.axis_alignment)
    seg_indices = load_seg_indices(scene_dir, scene_id)
    if len(seg_indices) != len(xyz):
        raise ValueError(
            f"{scene_id}: {len(xyz)} points but {len(seg_indices)} segment IDs"
        )

    normals, curvature = estimate_normals(xyz, normal_k)
    abs_normal_z = np.abs(normals[:, 2].astype(np.float64))
    z = xyz[:, 2].astype(np.float64)
    boundary_distance = _distance_to_convex_hull(xyz[:, :2])

    unique_segments, inverse = np.unique(seg_indices, return_inverse=True)
    segment_count = len(unique_segments)

    segment_z = _segment_median(z, inverse, segment_count)
    segment_normal_z = _segment_median(abs_normal_z, inverse, segment_count)
    segment_boundary = _segment_median(
        boundary_distance,
        inverse,
        segment_count,
    )
    segment_curvature = _segment_median(
        curvature,
        inverse,
        segment_count,
    )
    segment_min_z, segment_max_z = _segment_min_max(
        z,
        inverse,
        segment_count,
    )
    segment_z_span = segment_max_z - segment_min_z

    ground_truth = map_nyu40_to_four(scene.raw_labels)
    valid = (
        (ground_truth != IGNORE_INDEX)
        & (ground_truth >= 0)
        & (ground_truth < NUM_CLASSES)
    )

    segment_gt_counts = np.zeros(
        (segment_count, NUM_CLASSES),
        dtype=np.int64,
    )
    np.add.at(
        segment_gt_counts,
        (inverse[valid], ground_truth[valid]),
        1,
    )
    valid_gt_support = segment_gt_counts.sum(axis=0)

    return SceneFeatures(
        scene_id=scene_id,
        z=z,
        abs_normal_z=abs_normal_z,
        segment_z=segment_z,
        segment_normal_z=segment_normal_z,
        segment_boundary=segment_boundary,
        segment_curvature=segment_curvature,
        segment_z_span=segment_z_span,
        segment_gt_counts=segment_gt_counts,
        valid_gt_support=valid_gt_support,
    )


def classify_segments(
    features: SceneFeatures,
    params: V2Parameters,
) -> tuple[np.ndarray, dict[str, float]]:
    z = features.z
    abs_normal_z = features.abs_normal_z

    floor_candidates = z[
        (abs_normal_z >= params.floor_normal_min)
        & (z <= np.quantile(z, 0.25))
    ]
    floor_level = _histogram_mode(
        floor_candidates,
        params.histogram_bin,
        float(np.quantile(z, 0.02)),
    )

    ceiling_candidates = z[
        (abs_normal_z >= params.ceiling_normal_min)
        & (z >= np.quantile(z, 0.90))
    ]
    ceiling_level = _histogram_mode(
        ceiling_candidates,
        params.histogram_bin,
        float(np.quantile(z, 0.98)),
    )

    labels = np.full(len(features.segment_z), 3, dtype=np.int64)

    floor_mask = (
        (features.segment_z <= floor_level + params.floor_offset)
        & (features.segment_normal_z >= params.floor_normal_min)
    )
    ceiling_mask = (
        (~floor_mask)
        & (features.segment_z >= ceiling_level - params.ceiling_offset)
        & (features.segment_normal_z >= params.ceiling_normal_min)
    )
    wall_mask = (
        (~floor_mask)
        & (~ceiling_mask)
        & (features.segment_normal_z <= params.wall_normal_max)
        & (
            (features.segment_boundary <= params.wall_boundary_distance)
            | (features.segment_z_span >= params.wall_vertical_span)
        )
    )

    labels[floor_mask] = 0
    labels[ceiling_mask] = 2
    labels[wall_mask] = 1

    return labels, {
        "floor_level": float(floor_level),
        "ceiling_level": float(ceiling_level),
    }


def segment_confusion(
    segment_gt_counts: np.ndarray,
    segment_prediction: np.ndarray,
) -> np.ndarray:
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for predicted_class in range(NUM_CLASSES):
        selected = segment_prediction == predicted_class
        if np.any(selected):
            matrix[:, predicted_class] = segment_gt_counts[selected].sum(axis=0)
    return matrix


def present_class_miou(matrix: np.ndarray) -> float:
    metric = segmentation_metrics(matrix)
    iou = np.asarray(metric["iou"], dtype=np.float64)
    gt_support = np.asarray(matrix).sum(axis=1)
    present = gt_support > 0
    if not np.any(present):
        return float("nan")
    return float(np.nanmean(iou[present]))


def evaluate_parameters(
    scenes: list[SceneFeatures],
    params: V2Parameters,
) -> dict[str, object]:
    aggregate_cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    scene_present_mious: list[float] = []
    scene_all_mious: list[float] = []

    for scene in scenes:
        segment_labels, _ = classify_segments(scene, params)
        matrix = segment_confusion(scene.segment_gt_counts, segment_labels)
        aggregate_cm += matrix
        metric = segmentation_metrics(matrix)
        scene_all_mious.append(float(metric["miou"]))
        scene_present_mious.append(present_class_miou(matrix))

    aggregate_metric = segmentation_metrics(aggregate_cm)
    aggregate_iou = np.asarray(aggregate_metric["iou"], dtype=np.float64)
    present_values = np.asarray(scene_present_mious, dtype=np.float64)

    return {
        "aggregate_miou_percent": float(aggregate_metric["miou"]) * 100.0,
        "aggregate_oa_percent": float(aggregate_metric["overall_accuracy"]) * 100.0,
        "aggregate_macc_percent": float(aggregate_metric["mean_class_accuracy"]) * 100.0,
        "iou_floor_percent": float(aggregate_iou[0]) * 100.0,
        "iou_wall_percent": float(aggregate_iou[1]) * 100.0,
        "iou_ceiling_percent": float(aggregate_iou[2]) * 100.0,
        "iou_object_percent": float(aggregate_iou[3]) * 100.0,
        "macro_present_miou_percent": float(np.nanmean(present_values)) * 100.0,
        "macro_present_miou_std_percent": float(np.nanstd(present_values)) * 100.0,
        "macro_all_miou_percent": float(np.nanmean(scene_all_mious)) * 100.0,
    }


def parameter_product(
    base: V2Parameters,
    names_and_values: list[tuple[str, Iterable[float]]],
) -> Iterable[V2Parameters]:
    parameters = [base]
    for name, values in names_and_values:
        next_parameters: list[V2Parameters] = []
        for current in parameters:
            for value in values:
                next_parameters.append(
                    replace(current, **{name: value})
                )
        parameters = next_parameters
    return parameters


def run_stage(
    stage_name: str,
    scenes: list[SceneFeatures],
    candidates: Iterable[V2Parameters],
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    candidates = list(candidates)
    total = len(candidates)

    print(f"\n{stage_name}: {total} parameter combinations")
    for index, params in enumerate(candidates, start=1):
        metric = evaluate_parameters(scenes, params)
        row = {
            "stage": stage_name,
            **asdict(params),
            **metric,
        }
        results.append(row)
        if index == 1 or index % 20 == 0 or index == total:
            print(
                f"  [{index:>3}/{total}] "
                f"aggregate mIoU={metric['aggregate_miou_percent']:.2f}%"
            )

    results.sort(
        key=lambda row: (
            float(row["aggregate_miou_percent"]),
            float(row["iou_wall_percent"]),
            -float(row["macro_present_miou_std_percent"]),
        ),
        reverse=True,
    )
    best = results[0]
    print(
        f"Best {stage_name}: "
        f"mIoU={best['aggregate_miou_percent']:.2f}% | "
        f"wall IoU={best['iou_wall_percent']:.2f}% | "
        f"macro-present mIoU={best['macro_present_miou_percent']:.2f}%"
    )
    return results


def parameters_from_row(row: dict[str, object]) -> V2Parameters:
    field_names = set(V2Parameters.__dataclass_fields__)
    values = {
        name: row[name]
        for name in field_names
    }
    return V2Parameters(**values)


def save_csv(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_top_candidates_plot(
    rows: list[dict[str, object]],
    output_path: Path,
) -> None:
    top = rows[:20][::-1]
    labels = [
        f"#{index + 1}"
        for index in range(len(top))
    ]
    values = [
        float(row["aggregate_miou_percent"])
        for row in top
    ]

    fig, axis = plt.subplots(figsize=(8.0, 6.0), dpi=180)
    bars = axis.barh(labels, values)
    for bar, value in zip(bars, values):
        axis.text(
            value + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            va="center",
            fontsize=8,
        )
    axis.set_xlim(0, 100)
    axis.set_xlabel("Aggregate mIoU (%)")
    axis.set_ylabel("Candidate rank")
    axis.set_title("Top V2 parameter candidates")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_before_after_plot(
    default_result: dict[str, object],
    tuned_result: dict[str, object],
    output_path: Path,
) -> None:
    class_keys = (
        "iou_floor_percent",
        "iou_wall_percent",
        "iou_ceiling_percent",
        "iou_object_percent",
    )
    default_values = [float(default_result[key]) for key in class_keys]
    tuned_values = [float(tuned_result[key]) for key in class_keys]

    x = np.arange(NUM_CLASSES, dtype=np.float64)
    width = 0.36
    fig, axis = plt.subplots(figsize=(8.0, 5.0), dpi=180)

    first = axis.bar(
        x - width / 2,
        default_values,
        width=width,
        label="B1_default",
    )
    second = axis.bar(
        x + width / 2,
        tuned_values,
        width=width,
        label="B2_tuned",
    )
    for bars in (first, second):
        for bar in bars:
            value = float(bar.get_height())
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.8,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axis.set_xticks(x, CLASS_NAMES)
    axis.set_ylim(0, 100)
    axis.set_ylabel("IoU (%)")
    axis.set_title("Default and tuned V2 parameter comparison")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scans-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--normal-k", type=int, default=16)
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # The historical grid varied seven values. The neighbor count and histogram
    # width were held at 16 and 0.02 m; they were not two more grid dimensions.
    dev = PROJECT_ROOT / "data/scannet/splits/scannetv2_dev3.txt"
    ids = dev.read_text(encoding="utf-8").splitlines()
    if ids != ["scene0000_00", "scene0001_00", "scene0002_00"]:
        raise ValueError("Unexpected development split; refusing to tune.")
    if output_dir.resolve() == (PROJECT_ROOT / "configs").resolve():
        raise ValueError("Choose a separate reproduction directory for tuning.")
    scene_dirs = [args.scans_root / sid for sid in ids]
    for scene_dir in scene_dirs:
        if not is_complete(scene_dir):
            raise FileNotFoundError(f"Incomplete development scene: {scene_dir}")
    if not scene_dirs:
        raise RuntimeError("No complete ScanNet scenes were found.")

    print(
        "IMPORTANT: these scenes are now treated as development/tuning scenes. "
        "Do not report them as the final validation set."
    )
    print(f"Preparing features for {len(scene_dirs)} development scenes...")

    scenes: list[SceneFeatures] = []
    start = time.perf_counter()
    for index, scene_dir in enumerate(scene_dirs, start=1):
        scene_start = time.perf_counter()
        features = prepare_scene_features(scene_dir, args.normal_k)
        scenes.append(features)
        print(
            f"  [{index}/{len(scene_dirs)}] {scene_dir.name}: "
            f"{len(features.segment_z)} segments, "
            f"{time.perf_counter() - scene_start:.2f}s"
        )
    print(f"Feature preparation finished in {time.perf_counter() - start:.2f}s")

    default = V2Parameters(normal_k=args.normal_k)
    default_result = evaluate_parameters(scenes, default)
    print(
        "\nDefault V2: "
        f"aggregate mIoU={default_result['aggregate_miou_percent']:.2f}% | "
        f"wall IoU={default_result['iou_wall_percent']:.2f}%"
    )

    stage_a_candidates = parameter_product(
        default,
        [
            ("floor_offset", (0.06, 0.08, 0.10, 0.12)),
            ("floor_normal_min", (0.55, 0.65, 0.75)),
            ("ceiling_offset", (0.12, 0.18, 0.24, 0.30)),
            ("ceiling_normal_min", (0.45, 0.55, 0.65)),
        ],
    )
    stage_a = run_stage(
        "A_floor_ceiling",
        scenes,
        stage_a_candidates,
    )
    best_a = parameters_from_row(stage_a[0])

    stage_b_candidates = parameter_product(
        best_a,
        [
            ("wall_normal_max", (0.25, 0.35, 0.45, 0.55)),
            ("wall_boundary_distance", (0.08, 0.12, 0.18, 0.25)),
            ("wall_vertical_span", (0.50, 0.75, 1.00, 1.25)),
        ],
    )
    stage_b = run_stage(
        "B_wall",
        scenes,
        stage_b_candidates,
    )
    best = parameters_from_row(stage_b[0])
    tuned_result = evaluate_parameters(scenes, best)

    all_results = stage_a + stage_b
    all_results.sort(
        key=lambda row: (
            float(row["aggregate_miou_percent"]),
            float(row["iou_wall_percent"]),
        ),
        reverse=True,
    )
    save_csv(
        all_results,
        output_dir / "parameter_tuning_results.csv",
    )

    best_payload = {
        "development_scenes": [scene.scene_id for scene in scenes],
        "warning": (
            "Ground-truth labels from these scenes were used for parameter "
            "selection. They are development scenes, not final validation scenes."
        ),
        "default_parameters": asdict(default),
        "default_metrics": default_result,
        "best_parameters": asdict(best),
        "best_development_metrics": tuned_result,
    }
    (output_dir / "best_v2_parameters.json").write_text(
        json.dumps(best_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    save_top_candidates_plot(
        all_results,
        output_dir / "top_parameter_candidates.png",
    )
    save_before_after_plot(
        default_result,
        tuned_result,
        output_dir / "default_vs_tuned_per_class_iou.png",
    )

    print("\nFinal tuned development result:")
    print(
        f"  aggregate mIoU: "
        f"{default_result['aggregate_miou_percent']:.2f}% -> "
        f"{tuned_result['aggregate_miou_percent']:.2f}%"
    )
    print(
        f"  wall IoU: "
        f"{default_result['iou_wall_percent']:.2f}% -> "
        f"{tuned_result['iou_wall_percent']:.2f}%"
    )
    print(f"  best parameters: {asdict(best)}")
    print(f"Results saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
