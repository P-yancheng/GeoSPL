#!/usr/bin/env python3
"""Validate and summarize the three-seed T0-versus-T1 development gate.

This script reads only completed development runs.  It never evaluates the
reserved final holdout.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

import torch


CLASS_NAMES = ("floor", "wall", "ceiling", "object")
MATCHED_CONFIG_KEYS = (
    "cache_root",
    "train_list",
    "val_list",
    "val_mode",
    "epochs",
    "batch_size",
    "num_points",
    "train_blocks_per_scene",
    "val_blocks_per_scene",
    "block_size",
    "keep_ratio",
    "learning_rate",
    "weight_decay",
    "num_workers",
    "device",
    "smoke_model",
    "cpu_threads",
    "parameter_count",
)


def load_checkpoint(path: Path) -> dict[str, object]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_run(root: Path, mode: str, seed: int) -> tuple[dict[str, object], dict[str, object]]:
    run = root / f"{mode}_seed{seed}"
    required = (
        run / "training_summary.json",
        run / "training_history.csv",
        run / "training_config.json",
        run / "best_model.pth",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Incomplete run; missing: " + ", ".join(missing))

    summary = json.loads(required[0].read_text(encoding="utf-8"))
    if int(summary.get("epoch_count", 0)) != 100:
        raise RuntimeError(f"{run.name}: expected 100 epochs")
    if summary.get("validation_target_mode") != "T4":
        raise RuntimeError(f"{run.name}: validation target is not T4 ground truth")
    if str(summary.get("mode")) != mode or int(summary.get("seed", -1)) != seed:
        raise RuntimeError(f"{run.name}: summary mode/seed mismatch")

    with required[1].open(encoding="utf-8-sig", newline="") as stream:
        history = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) for row in history]
    if epochs != list(range(1, 101)):
        raise RuntimeError(f"{run.name}: history is not continuous from epoch 1 to 100")

    best_row = max(history, key=lambda row: float(row["val_miou_percent"]))
    checkpoint = load_checkpoint(required[3])
    metrics = checkpoint["val_metrics"]
    class_iou = [100.0 * float(value) for value in metrics["iou"]]
    row: dict[str, object] = {
        "mode": mode,
        "seed": seed,
        "best_epoch": int(best_row["epoch"]),
        "best_val_miou_percent": float(best_row["val_miou_percent"]),
        "best_val_oa_percent": 100.0 * float(metrics["overall_accuracy"]),
        "late20_mean_miou_percent": statistics.mean(
            float(item["val_miou_percent"]) for item in history[-20:]
        ),
        "final_val_miou_percent": float(history[-1]["val_miou_percent"]),
        "training_hours": float(summary.get("total_training_seconds", 0.0)) / 3600.0,
    }
    row.update(
        {
            f"iou_{name}_percent": value
            for name, value in zip(CLASS_NAMES, class_iou)
        }
    )
    config = json.loads(required[2].read_text(encoding="utf-8"))
    matched_config = {key: config.get(key) for key in MATCHED_CONFIG_KEYS}
    return row, matched_config


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    args = parser.parse_args()
    seeds = list(dict.fromkeys(args.seeds))
    if len(seeds) < 3:
        raise RuntimeError("The replication gate requires at least three paired seeds")

    rows: list[dict[str, object]] = []
    configs: list[tuple[str, int, dict[str, object]]] = []
    for seed in seeds:
        for mode in ("T0", "T1"):
            row, config = load_run(args.output_root, mode, seed)
            rows.append(row)
            configs.append((mode, seed, config))

    reference_config = configs[0][2]
    mismatches = [
        (mode, seed)
        for mode, seed, config in configs[1:]
        if config != reference_config
    ]
    if mismatches:
        targets = ", ".join(f"{mode}_seed{seed}" for mode, seed in mismatches)
        raise RuntimeError(f"Matched-protocol check failed for: {targets}")

    by_key = {(str(row["mode"]), int(row["seed"])): row for row in rows}
    paired_rows: list[dict[str, object]] = []
    for seed in seeds:
        t0 = by_key[("T0", seed)]
        t1 = by_key[("T1", seed)]
        paired_rows.append(
            {
                "seed": seed,
                "T0_best_val_miou_percent": t0["best_val_miou_percent"],
                "T1_best_val_miou_percent": t1["best_val_miou_percent"],
                "T1_minus_T0_miou_pp": (
                    float(t1["best_val_miou_percent"])
                    - float(t0["best_val_miou_percent"])
                ),
                "T0_late20_mean_percent": t0["late20_mean_miou_percent"],
                "T1_late20_mean_percent": t1["late20_mean_miou_percent"],
                "T1_minus_T0_late20_pp": (
                    float(t1["late20_mean_miou_percent"])
                    - float(t0["late20_mean_miou_percent"])
                ),
            }
        )

    deltas = [float(row["T1_minus_T0_miou_pp"]) for row in paired_rows]
    late_deltas = [float(row["T1_minus_T0_late20_pp"]) for row in paired_rows]
    delta_mean, delta_std = mean_std(deltas)
    late_mean, late_std = mean_std(late_deltas)
    all_positive = all(value > 0.0 for value in deltas)
    decision = (
        "PROCEED_TO_FROZEN_HOLDOUT"
        if all_positive
        else "REVIEW_REPLICATION_BEFORE_HOLDOUT"
    )

    per_run_csv = args.output_root / "T0_T1_multiseed_runs.csv"
    with per_run_csv.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    paired_csv = args.output_root / "T0_T1_multiseed_paired.csv"
    with paired_csv.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired_rows[0].keys()))
        writer.writeheader()
        writer.writerows(paired_rows)

    payload = {
        "protocol": (
            "Three-seed paired internal-development gate. "
            "The final holdout was not evaluated."
        ),
        "seeds": seeds,
        "matched_protocol_pass": True,
        "runs": rows,
        "paired_results": paired_rows,
        "delta_mean_pp": delta_mean,
        "delta_sample_std_pp": delta_std,
        "late20_delta_mean_pp": late_mean,
        "late20_delta_sample_std_pp": late_std,
        "all_seed_deltas_positive": all_positive,
        "decision": decision,
    }
    json_path = args.output_root / "T0_T1_multiseed_gate.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# T0/T1 three-seed downstream transfer gate",
        "",
        "This is an internal-development replication result. "
        "The reserved final holdout was not evaluated.",
        "",
        "## Per-run results",
        "",
        "| Mode | Seed | Best GT-val mIoU | Epoch | OA | Floor | Wall | Ceiling | Object | Late-20 mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['mode']} | {row['seed']} | "
            f"{float(row['best_val_miou_percent']):.4f} | "
            f"{row['best_epoch']} | {float(row['best_val_oa_percent']):.4f} | "
            f"{float(row['iou_floor_percent']):.4f} | "
            f"{float(row['iou_wall_percent']):.4f} | "
            f"{float(row['iou_ceiling_percent']):.4f} | "
            f"{float(row['iou_object_percent']):.4f} | "
            f"{float(row['late20_mean_miou_percent']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Paired seed differences",
            "",
            "| Seed | T0 best | T1 best | T1 \u2212 T0 | T0 late-20 | T1 late-20 | Late-20 difference |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in paired_rows:
        lines.append(
            f"| {row['seed']} | "
            f"{float(row['T0_best_val_miou_percent']):.4f} | "
            f"{float(row['T1_best_val_miou_percent']):.4f} | "
            f"{float(row['T1_minus_T0_miou_pp']):+.4f} | "
            f"{float(row['T0_late20_mean_percent']):.4f} | "
            f"{float(row['T1_late20_mean_percent']):.4f} | "
            f"{float(row['T1_minus_T0_late20_pp']):+.4f} |"
        )
    lines.extend(
        [
            "",
            f"- Mean paired best-checkpoint difference: **{delta_mean:+.4f} \xb1 {delta_std:.4f} pp** (sample SD)",
            f"- Mean paired late-20 difference: **{late_mean:+.4f} \xb1 {late_std:.4f} pp** (sample SD)",
            f"- All paired seed differences positive: **{all_positive}**",
            f"- Matched-protocol check: **PASS**",
            f"- Gate decision: **{decision}**",
            "",
            "With only three seeds, report mean \xb1 sample SD and the individual "
            "paired differences; do not present a normality-based p-value as "
            "strong statistical evidence.",
            "",
        ]
    )
    md_path = args.output_root / "T0_T1_multiseed_gate.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print("T0/T1 THREE-SEED TRANSFER GATE")
    for row in paired_rows:
        print(
            f"seed {row['seed']}: "
            f"T1-T0={float(row['T1_minus_T0_miou_pp']):+.4f} pp | "
            f"late20={float(row['T1_minus_T0_late20_pp']):+.4f} pp"
        )
    print(f"Mean paired delta: {delta_mean:+.4f} \xb1 {delta_std:.4f} pp")
    print(f"DECISION: {decision}")
    print(f"Report: {md_path.resolve()}")


if __name__ == "__main__":
    main()
