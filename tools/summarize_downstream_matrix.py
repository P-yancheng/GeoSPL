"""Aggregate T0--T4 full-scene evaluation outputs into paper-ready tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np


MODES = ("T0", "T1", "T2", "T3", "T4")
CLASSES = ("floor", "wall", "ceiling", "object")
RUN_PATTERN = re.compile(r"^(T[0-4])_seed(\d+)$")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values: list[float]) -> tuple[float, float | None]:
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if len(values) >= 2 else None
    return mean, std


def format_score(mean: float, std: float | None) -> str:
    return f"{mean:.2f}" if std is None else f"{mean:.2f} \xb1 {std:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    training_rows: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []
    protocol_warnings: list[str] = []
    for run_dir in sorted(args.output_root.iterdir()):
        match = RUN_PATTERN.match(run_dir.name)
        if not match:
            continue
        training_path = run_dir / "training_summary.json"
        if training_path.is_file():
            training = json.loads(training_path.read_text(encoding="utf-8"))
            if training.get("validation_target_mode") != "T4":
                protocol_warnings.append(
                    f"{run_dir.name}: training validation target is "
                    f"{training.get('validation_target_mode')!r}, expected 'T4'"
                )
            training_rows.append(
                {
                    "mode": str(training.get("mode") or match.group(1)),
                    "seed": int(training.get("seed") or match.group(2)),
                    "epoch_count": int(training.get("epoch_count", 0)),
                    "best_validation_miou_percent": float(
                        training["best_validation_miou_percent"]
                    ),
                    "validation_target_mode": training.get(
                        "validation_target_mode"
                    ),
                    "total_training_seconds": float(
                        training.get("total_training_seconds", 0.0)
                    ),
                    "parameter_count": int(training.get("parameter_count", 0)),
                }
            )
        summary_path = run_dir / "evaluation" / "evaluation_summary.json"
        if not summary_path.is_file():
            continue
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        mode = str(payload.get("mode") or match.group(1))
        seed = int(payload.get("seed") or match.group(2))
        val_mode = payload.get("validation_target_mode")
        if val_mode != "T4":
            protocol_warnings.append(
                f"{run_dir.name}: validation_target_mode={val_mode!r}, expected 'T4'"
            )
        row: dict[str, object] = {
            "mode": mode,
            "seed": seed,
            "scene_count": int(payload["scene_count"]),
            "miou_percent": float(payload["miou_percent"]),
            "overall_accuracy_percent": float(payload["overall_accuracy_percent"]),
            "mean_class_accuracy_percent": float(
                payload["mean_class_accuracy_percent"]
            ),
        }
        per_class = payload["per_class_iou_percent"]
        for class_name in CLASSES:
            row[f"iou_{class_name}_percent"] = float(per_class[class_name])
        row["checkpoint_sha256"] = payload.get("checkpoint_sha256")
        run_rows.append(row)

    training_rows.sort(
        key=lambda row: (MODES.index(str(row["mode"])), int(row["seed"]))
    )
    write_csv(args.output_root / "downstream_training_runs.csv", training_rows)
    run_rows.sort(key=lambda row: (MODES.index(str(row["mode"])), int(row["seed"])))
    write_csv(args.output_root / "downstream_runs.csv", run_rows)

    grouped = {
        mode: [row for row in run_rows if row["mode"] == mode]
        for mode in MODES
    }
    mode_rows: list[dict[str, object]] = []
    t0_values = [float(row["miou_percent"]) for row in grouped["T0"]]
    t0_mean = float(np.mean(t0_values)) if t0_values else None
    for mode in MODES:
        rows = grouped[mode]
        if not rows:
            continue
        miou_mean, miou_std = mean_std(
            [float(row["miou_percent"]) for row in rows]
        )
        oa_mean, oa_std = mean_std(
            [float(row["overall_accuracy_percent"]) for row in rows]
        )
        summary_row: dict[str, object] = {
            "mode": mode,
            "run_count": len(rows),
            "seeds": ",".join(str(row["seed"]) for row in rows),
            "miou_mean_percent": miou_mean,
            "miou_std_percent": miou_std if miou_std is not None else "",
            "delta_vs_T0_miou_points": (
                miou_mean - t0_mean if t0_mean is not None else ""
            ),
            "overall_accuracy_mean_percent": oa_mean,
            "overall_accuracy_std_percent": oa_std if oa_std is not None else "",
        }
        for class_name in CLASSES:
            class_mean, class_std = mean_std(
                [float(row[f"iou_{class_name}_percent"]) for row in rows]
            )
            summary_row[f"iou_{class_name}_mean_percent"] = class_mean
            summary_row[f"iou_{class_name}_std_percent"] = (
                class_std if class_std is not None else ""
            )
        mode_rows.append(summary_row)
    write_csv(args.output_root / "downstream_mode_summary.csv", mode_rows)

    markdown = [
        "# Downstream experiment summary",
        "",
        "All checkpoints must be selected with the same T4 (ground-truth) "
        "validation target. Scores below are full-scene ground-truth results.",
        "",
        "| Mode | Runs | mIoU (%) | \u0394 vs T0 (pp) | OA (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in mode_rows:
        miou_std = row["miou_std_percent"]
        oa_std = row["overall_accuracy_std_percent"]
        delta = row["delta_vs_T0_miou_points"]
        markdown.append(
            "| {mode} | {runs} | {miou} | {delta} | {oa} |".format(
                mode=row["mode"],
                runs=row["run_count"],
                miou=format_score(
                    float(row["miou_mean_percent"]),
                    None if miou_std == "" else float(miou_std),
                ),
                delta="\u2014" if delta == "" else f"{float(delta):+.2f}",
                oa=format_score(
                    float(row["overall_accuracy_mean_percent"]),
                    None if oa_std == "" else float(oa_std),
                ),
            )
        )
    if protocol_warnings:
        markdown.extend(["", "## Protocol warnings", ""])
        markdown.extend(f"- {message}" for message in protocol_warnings)
    if training_rows:
        markdown.extend(
            [
                "",
                "## Checkpoint-selection results",
                "",
                "Use this table only as a development gate. The paper's main "
                "numbers must come from full-scene evaluation above.",
                "",
                "| Mode | Seed | Best GT-val mIoU (%) | Epochs | Hours |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in training_rows:
            markdown.append(
                f"| {row['mode']} | {row['seed']} | "
                f"{float(row['best_validation_miou_percent']):.2f} | "
                f"{row['epoch_count']} | "
                f"{float(row['total_training_seconds']) / 3600.0:.2f} |"
            )
    (args.output_root / "downstream_summary.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )

    combined = {
        "training_run_count": len(training_rows),
        "run_count": len(run_rows),
        "protocol_warnings": protocol_warnings,
        "training_runs": training_rows,
        "runs": run_rows,
        "mode_summary": mode_rows,
    }
    (args.output_root / "downstream_matrix.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Summarized {len(run_rows)} completed runs in {args.output_root.resolve()}")
    if protocol_warnings:
        print("WARNING: protocol inconsistencies were found; see downstream_summary.md")


if __name__ == "__main__":
    main()
