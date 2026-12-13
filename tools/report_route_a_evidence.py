#!/usr/bin/env python3
"""Aggregate route-A scene checkpoints into auditable tables and figures."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from route_a.common import (
    CLASS_NAMES,
    exact_two_sided_sign_test,
    holm_adjust,
    metrics_from_confusion,
    paired_bootstrap_mean_ci,
    read_json,
    sha256_file,
    write_json,
)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows available for {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def flatten_metric(method: str, metric: dict[str, object]) -> dict[str, object]:
    row: dict[str, object] = {
        "method": method,
        "miou_percent": metric["miou_percent"],
        "overall_accuracy_percent": metric["overall_accuracy_percent"],
        "mean_class_accuracy_percent": metric["mean_class_accuracy_percent"],
        "valid_point_count": metric["valid_point_count"],
    }
    per_class = metric["per_class_iou_percent"]
    for name in CLASS_NAMES:
        row[f"iou_{name}_percent"] = per_class[name]
    return row


def plot_method_comparison(rows: list[dict[str, object]], path: Path) -> None:
    wanted = ["FRG", "RANSAC_Context", "GeoSPL_full"]
    selected = [next(row for row in rows if row["method"] == method) for method in wanted]
    labels = ["FRG\n(internal)", "RANSAC\ncontext", "GeoSPL"]
    colors = ["#9aa0a6", "#e69f00", "#0072b2"]
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 9.0), dpi=180)
    values = [float(row["miou_percent"]) for row in selected]
    bars = axes[0].bar(labels, values, color=colors, width=0.62)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("mIoU (%)")
    axes[0].set_title("Direct four-class pseudo-label quality")
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].bar_label(bars, fmt="%.2f", padding=3)

    x = np.arange(len(CLASS_NAMES), dtype=np.float64)
    width = 0.24
    for index, (row, label, color) in enumerate(zip(selected, labels, colors)):
        class_values = [float(row[f"iou_{name}_percent"]) for name in CLASS_NAMES]
        axes[1].bar(
            x + (index - 1) * width,
            class_values,
            width=width,
            color=color,
            label=label.replace("\n", " "),
        )
    axes[1].set_xticks(x, [name.capitalize() for name in CLASS_NAMES])
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("IoU (%)")
    axes[1].set_title("Classwise quality")
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].legend(ncol=1, frameon=False)
    fig.tight_layout(h_pad=2.0)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(rows: list[dict[str, object]], path: Path) -> None:
    order = [
        "GeoSPL_full",
        "GeoSPL_no_modal_anchors",
        "GeoSPL_no_normal_cue",
        "GeoSPL_no_boundary_cue",
        "GeoSPL_no_vertical_span",
        "GeoSPL_pointwise_no_span",
    ]
    labels = [
        "Full GeoSPL",
        "No modal anchors",
        "No normal cue",
        "No hull-boundary cue",
        "No vertical-span cue",
        "Pointwise; no segments/span",
    ]
    selected = [next(row for row in rows if row["method"] == method) for method in order]
    values = np.asarray([float(row["miou_percent"]) for row in selected])
    full = values[0]
    deltas = values - full
    colors = ["#0072b2"] + ["#b6c8d8"] * (len(values) - 1)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 9.6), dpi=180)
    y = np.arange(len(labels))
    bars = axes[0].barh(y, values, color=colors)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 100)
    axes[0].set_xlabel("mIoU (%)")
    axes[0].set_title("GeoSPL component ablation")
    axes[0].grid(axis="x", alpha=0.22)
    axes[0].bar_label(bars, fmt="%.2f", padding=3)

    ablation_labels = labels[1:]
    ablation_deltas = deltas[1:]
    delta_colors = ["#009e73" if value <= 0 else "#d55e00" for value in ablation_deltas]
    y2 = np.arange(len(ablation_labels))
    bars2 = axes[1].barh(y2, ablation_deltas, color=delta_colors)
    axes[1].set_yticks(y2, ablation_labels)
    axes[1].invert_yaxis()
    axes[1].axvline(0.0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Variant minus full GeoSPL (mIoU points)")
    axes[1].set_title("Direction of aggregate change")
    axes[1].grid(axis="x", alpha=0.22)
    axes[1].bar_label(bars2, fmt="%+.2f", padding=3)
    fig.tight_layout(h_pad=2.0)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_cost(cost: dict[str, object], path: Path) -> None:
    methods = cost["methods"]
    order = ["FRG", "RANSAC_Context", "GeoSPL_full"]
    selected = [next(row for row in methods if row["method"] == method) for method in order]
    labels = ["FRG", "RANSAC\ncontext", "GeoSPL"]
    colors = ["#9aa0a6", "#e69f00", "#0072b2"]
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 10.5), dpi=180)
    panels = (
        ("mean_seconds_per_scene", "Mean CPU time per scene (s)", "CPU wall time"),
        ("throughput_points_per_second", "Points per second", "Point throughput"),
        ("peak_process_rss_mb", "Peak process RSS (MB)", "Peak memory"),
    )
    for axis, (key, ylabel, title) in zip(axes, panels):
        values = [float(row[key]) for row in selected]
        bars = axis.bar(labels, values, color=colors, width=0.62)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.22)
        axis.bar_label(bars, fmt="%.2f", padding=3)
    fig.tight_layout(h_pad=1.8)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/route_a_evidence_v1.json")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiments/route_a_evidence_v1")
    )
    parser.add_argument(
        "--allow-missing-cost",
        action="store_true",
        help="Used only by the smoke run.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    output_dir = output_dir.resolve()
    config = read_json(config_path)
    manifest = read_json(output_dir / "run_manifest.json")
    completed = read_json(output_dir / "COMPLETED_EVALUATION.json")
    if completed.get("status") != "COMPLETE":
        raise RuntimeError("Evaluation completion marker is missing or invalid")
    protocol_hash = sha256_file(config_path)
    if manifest.get("protocol_sha256") != protocol_hash:
        raise RuntimeError("Run manifest does not match the current frozen protocol")
    scene_ids = list(manifest["scene_ids"])

    method_order = [str(item["id"]) for item in config["methods"]]
    aggregate = {
        method: np.zeros((4, 4), dtype=np.int64) for method in method_order
    }
    per_scene_rows: list[dict[str, object]] = []
    timing_rows: list[dict[str, object]] = []
    scene_miou: dict[str, dict[str, float]] = {}
    for scene_id in scene_ids:
        path = output_dir / "scene_results" / f"{scene_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing scene result: {path}")
        payload = read_json(path)
        if payload.get("status") != "COMPLETE":
            raise RuntimeError(f"Incomplete scene result: {path}")
        if payload.get("protocol_sha256") != protocol_hash:
            raise RuntimeError(f"Protocol mismatch in {path}")
        scene_miou[scene_id] = {}
        row: dict[str, object] = {
            "scene_id": scene_id,
            "point_count": payload["point_count"],
            "valid_point_count": payload["valid_point_count"],
        }
        for method in method_order:
            result = payload["method_results"][method]
            matrix = np.asarray(result["confusion_matrix"], dtype=np.int64)
            aggregate[method] += matrix
            value = float(result["metrics"]["miou_percent"])
            scene_miou[scene_id][method] = value
            row[f"{method}_miou_percent"] = value
        per_scene_rows.append(row)
        timing = payload["timing_seconds"]
        timing_rows.append(
            {
                "scene_id": scene_id,
                "point_count": payload["point_count"],
                "FRG_seconds": timing["FRG"],
                "RANSAC_Context_seconds": timing["RANSAC_Context"],
                "GeoSPL_full_seconds": timing["GeoSPL_full"],
            }
        )

    aggregate_rows = [
        flatten_metric(method, metrics_from_confusion(aggregate[method]))
        for method in method_order
    ]
    for method, matrix in aggregate.items():
        np.savetxt(
            output_dir / f"confusion_{method}.csv",
            matrix,
            delimiter=",",
            fmt="%d",
        )
    write_csv(output_dir / "aggregate_metrics.csv", aggregate_rows)
    write_csv(output_dir / "per_scene_metrics.csv", per_scene_rows)
    write_csv(output_dir / "per_scene_runtime.csv", timing_rows)

    contrasts = [
        {"id": "GeoSPL_vs_FRG", "left": "GeoSPL_full", "right": "FRG"},
        {
            "id": "GeoSPL_vs_RANSAC_context",
            "left": "GeoSPL_full",
            "right": "RANSAC_Context",
        },
        *config["ablation_contrasts"],
    ]
    evaluation = config["evaluation"]
    contrast_rows: list[dict[str, object]] = []
    raw_p_values: list[float] = []
    for contrast_index, contrast in enumerate(contrasts):
        left = str(contrast["left"])
        right = str(contrast["right"])
        deltas = np.asarray(
            [scene_miou[scene_id][left] - scene_miou[scene_id][right] for scene_id in scene_ids],
            dtype=np.float64,
        )
        low, high = paired_bootstrap_mean_ci(
            deltas,
            int(evaluation["paired_bootstrap_iterations"]),
            int(evaluation["paired_bootstrap_seed"]) + contrast_index,
            float(evaluation["confidence_level"]),
        )
        wins = int((deltas > 0).sum())
        losses = int((deltas < 0).sum())
        ties = int((deltas == 0).sum())
        p_value = exact_two_sided_sign_test(wins, losses)
        raw_p_values.append(p_value)
        left_aggregate = next(
            float(row["miou_percent"]) for row in aggregate_rows if row["method"] == left
        )
        right_aggregate = next(
            float(row["miou_percent"]) for row in aggregate_rows if row["method"] == right
        )
        contrast_rows.append(
            {
                "contrast": contrast["id"],
                "left_method": left,
                "right_method": right,
                "aggregate_delta_miou_pp": left_aggregate - right_aggregate,
                "mean_paired_scene_delta_miou_pp": float(deltas.mean()),
                "median_paired_scene_delta_miou_pp": float(np.median(deltas)),
                "bootstrap_95ci_low_pp": low,
                "bootstrap_95ci_high_pp": high,
                "left_wins": wins,
                "left_losses": losses,
                "ties": ties,
                "sign_test_p_raw": p_value,
            }
        )
    adjusted = holm_adjust(raw_p_values)
    for row, value in zip(contrast_rows, adjusted):
        row["sign_test_p_holm"] = value
    write_csv(output_dir / "paired_contrasts.csv", contrast_rows)

    plot_method_comparison(aggregate_rows, output_dir / "figure_route_a_methods.png")
    plot_ablation(aggregate_rows, output_dir / "figure_route_a_ablation.png")
    cost_path = output_dir / "cost_summary.json"
    cost: dict[str, object] | None = None
    if cost_path.is_file():
        cost = read_json(cost_path)
        plot_cost(cost, output_dir / "figure_route_a_cost.png")
    elif not args.allow_missing_cost:
        raise FileNotFoundError(
            f"Cost benchmark is required for the full route-A report: {cost_path}"
        )

    summary = {
        "status": "COMPLETE",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_id": config["protocol_id"],
        "protocol_sha256": protocol_hash,
        "run_kind": manifest["run_kind"],
        "scene_count": len(scene_ids),
        "aggregate_metrics": aggregate_rows,
        "paired_contrasts": contrast_rows,
        "cost": cost,
        "reporting_boundary": config["guardrails"],
    }
    write_json(output_dir / "route_a_summary.json", summary)

    lines = [
        "# GeoSPL route-A evidence report",
        "",
        f"- Protocol: `{config['protocol_id']}`",
        f"- Run kind: `{manifest['run_kind']}`",
        f"- Evidence scenes: {len(scene_ids)}",
        "- Previous terminal-holdout point data/labels evaluated by this run: **No** (scene IDs are read only for disjointness checking)",
        f"- Pseudo-label-generator trainable parameters: {evaluation['pseudo_label_generator_trainable_parameter_count']}",
        f"- Cost scope: {evaluation['cost_scope']}",
        "",
        "## Aggregate direct pseudo-label quality",
        "",
        "| Method | mIoU (%) | OA (%) | mAcc (%) | Floor | Wall | Ceiling | Object |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        lines.append(
            f"| {row['method']} | {float(row['miou_percent']):.4f} | "
            f"{float(row['overall_accuracy_percent']):.4f} | "
            f"{float(row['mean_class_accuracy_percent']):.4f} | "
            f"{float(row['iou_floor_percent']):.4f} | "
            f"{float(row['iou_wall_percent']):.4f} | "
            f"{float(row['iou_ceiling_percent']):.4f} | "
            f"{float(row['iou_object_percent']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Paired scene-level contrasts",
            "",
            "A positive value means the left method is better. Sign-test p-values are Holm-adjusted across the prespecified contrasts.",
            "",
            "| Contrast | Aggregate delta (pp) | Mean scene delta (pp) | 95% CI (pp) | W/L/T | Holm p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in contrast_rows:
        lines.append(
            f"| {row['contrast']} | {float(row['aggregate_delta_miou_pp']):+.4f} | "
            f"{float(row['mean_paired_scene_delta_miou_pp']):+.4f} | "
            f"[{float(row['bootstrap_95ci_low_pp']):+.4f}, "
            f"{float(row['bootstrap_95ci_high_pp']):+.4f}] | "
            f"{row['left_wins']}/{row['left_losses']}/{row['ties']} | "
            f"{float(row['sign_test_p_holm']):.6g} |"
        )
    if cost is not None:
        lines.extend(
            [
                "",
                "## CPU cost on the prespecified 12-scene subset",
                "",
                "| Method | Mean s/scene | Median s/scene | Points/s | Peak RSS (MB) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in cost["methods"]:
            lines.append(
                f"| {row['method']} | {float(row['mean_seconds_per_scene']):.4f} | "
                f"{float(row['median_seconds_per_scene']):.4f} | "
                f"{float(row['throughput_points_per_second']):.2f} | "
                f"{float(row['peak_process_rss_mb']):.2f} |"
            )
    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            *[f"- {item}" for item in config["guardrails"]],
            "",
        ]
    )
    (output_dir / "route_a_report.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(
        output_dir / "COMPLETED_REPORT.json",
        {
            "status": "COMPLETE",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "summary_sha256": sha256_file(output_dir / "route_a_summary.json"),
            "report_sha256": sha256_file(output_dir / "route_a_report.md"),
        },
    )
    print(f"ROUTE-A REPORT: COMPLETE -> {output_dir / 'route_a_report.md'}")


if __name__ == "__main__":
    main()
