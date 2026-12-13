#!/usr/bin/env python3
"""Validate and summarize all frozen final-holdout results."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CLASS_NAMES = ("floor", "wall", "ceiling", "object")


def read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing result: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def bootstrap_mean_ci(
    values: np.ndarray, iterations: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    for start in range(0, iterations, 1000):
        stop = min(start + 1000, iterations)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        means[start:stop] = values[indices].mean(axis=1)
    return tuple(float(x) for x in np.quantile(means, [0.025, 0.975]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("runs/local_protocol.json"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs"),
    )
    args = parser.parse_args()

    protocol = read_json(args.protocol)
    expected_scene_count = int(protocol["splits"]["holdout"]["scene_count"])
    expected_list_hash = protocol["splits"]["holdout"]["sha256"]
    ordered_ids = Path(protocol["splits"]["holdout"]["path"]).read_text(encoding="ascii").splitlines()
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    direct = read_json(output_root / "direct" / "final_direct_summary.json")
    direct_protocol = direct["protocol"]
    if direct_protocol["target"] != "frozen_final_holdout":
        raise RuntimeError("Direct result is not marked as a frozen final holdout")
    if int(direct_protocol["scene_count"]) != expected_scene_count:
        raise RuntimeError("Direct result scene count does not match the protocol")
    if direct_protocol["scene_list_sha256"] != expected_list_hash:
        raise RuntimeError("Direct result split hash does not match the protocol")

    run_rows: list[dict[str, object]] = []
    per_scene_by_run: dict[tuple[str, int], dict[str, float]] = {}
    for item in protocol["checkpoints"]:
        mode = str(item["mode"])
        seed = int(item["seed"])
        run_dir = output_root / "paired" / f"{mode}_seed{seed}" / "evaluation"
        summary = read_json(run_dir / "evaluation_summary.json")
        checks = {
            "mode": mode,
            "seed": seed,
            "validation_target_mode": "T4",
            "scene_count": expected_scene_count,
            "checkpoint_sha256": item["sha256"],
        }
        for key, expected in checks.items():
            if summary.get(key) != expected:
                raise RuntimeError(
                    f"{mode}_seed{seed} mismatch for {key}: "
                    f"{summary.get(key)!r} != {expected!r}"
                )
        row: dict[str, object] = {
            "mode": mode,
            "seed": seed,
            "miou_percent": float(summary["miou_percent"]),
            "overall_accuracy_percent": float(summary["overall_accuracy_percent"]),
            "mean_class_accuracy_percent": float(
                summary["mean_class_accuracy_percent"]
            ),
        }
        for name in CLASS_NAMES:
            row[f"iou_{name}_percent"] = float(
                summary["per_class_iou_percent"][name]
            )
        run_rows.append(row)
        scene_rows = read_csv(run_dir / "per_scene_results.csv")
        if len(scene_rows) != expected_scene_count:
            raise RuntimeError(
                f"{mode}_seed{seed} has {len(scene_rows)} scene rows, "
                f"expected {expected_scene_count}"
            )
        if [r["scene_id"] for r in scene_rows] != ordered_ids:
            raise RuntimeError(f"Unexpected holdout IDs or order for {mode}_seed{seed}")
        per_scene_by_run[(mode, seed)] = {
            value["scene_id"]: float(value["miou_percent"])
            for value in scene_rows
        }

    seeds = sorted({int(row["seed"]) for row in run_rows})
    modes = ("T0", "T1")
    mode_summary: dict[str, dict[str, object]] = {}
    for mode in modes:
        selected = [row for row in run_rows if row["mode"] == mode]
        summary: dict[str, object] = {"run_count": len(selected)}
        for metric in (
            "miou_percent",
            "overall_accuracy_percent",
            "mean_class_accuracy_percent",
            *(f"iou_{name}_percent" for name in CLASS_NAMES),
        ):
            mean, sd = mean_sd([float(row[metric]) for row in selected])
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_sample_sd"] = sd
        mode_summary[mode] = summary

    paired_rows: list[dict[str, object]] = []
    for seed in seeds:
        t0 = next(row for row in run_rows if row["mode"] == "T0" and row["seed"] == seed)
        t1 = next(row for row in run_rows if row["mode"] == "T1" and row["seed"] == seed)
        paired_rows.append(
            {
                "seed": seed,
                "T0_miou_percent": t0["miou_percent"],
                "T1_miou_percent": t1["miou_percent"],
                "T1_minus_T0_miou_pp": (
                    float(t1["miou_percent"]) - float(t0["miou_percent"])
                ),
                "T0_oa_percent": t0["overall_accuracy_percent"],
                "T1_oa_percent": t1["overall_accuracy_percent"],
                "T1_minus_T0_oa_pp": (
                    float(t1["overall_accuracy_percent"])
                    - float(t0["overall_accuracy_percent"])
                ),
            }
        )
    seed_deltas = [float(row["T1_minus_T0_miou_pp"]) for row in paired_rows]
    delta_mean, delta_sd = mean_sd(seed_deltas)

    common_scenes = set.intersection(
        *(set(per_scene_by_run[(mode, seed)]) for mode in modes for seed in seeds)
    )
    if len(common_scenes) != expected_scene_count:
        raise RuntimeError(
            f"Only {len(common_scenes)} common evaluated scenes; "
            f"expected {expected_scene_count}"
        )
    per_scene_rows: list[dict[str, object]] = []
    for scene_id in sorted(common_scenes):
        t0_values = [per_scene_by_run[("T0", seed)][scene_id] for seed in seeds]
        t1_values = [per_scene_by_run[("T1", seed)][scene_id] for seed in seeds]
        per_scene_rows.append(
            {
                "scene_id": scene_id,
                "T0_seed_mean_miou_percent": float(np.mean(t0_values)),
                "T1_seed_mean_miou_percent": float(np.mean(t1_values)),
                "T1_minus_T0_seed_mean_miou_pp": (
                    float(np.mean(t1_values)) - float(np.mean(t0_values))
                ),
            }
        )
    scene_deltas = np.asarray(
        [row["T1_minus_T0_seed_mean_miou_pp"] for row in per_scene_rows],
        dtype=np.float64,
    )
    evaluation = protocol["evaluation"]
    scene_ci_low, scene_ci_high = bootstrap_mean_ci(
        scene_deltas,
        int(evaluation["bootstrap_iterations"]),
        int(evaluation["bootstrap_seed"]),
    )

    direct_delta = float(
        direct["paired_scene_analysis"]["aggregate_b2_minus_b0_miou_pp"]
    )
    direct_ci_low = float(
        direct["paired_scene_analysis"]["bootstrap_95ci_low_pp"]
    )
    all_seed_positive = all(value > 0 for value in seed_deltas)
    if direct_delta > 0 and direct_ci_low > 0 and all_seed_positive:
        interpretation = "FINAL_POSITIVE_AND_CONSISTENT"
    elif direct_delta > 0 and delta_mean > 0:
        interpretation = "FINAL_POSITIVE_WITH_MIXED_STABILITY"
    else:
        interpretation = "FINAL_MIXED_OR_NEGATIVE_REPORT_AS_OBSERVED"

    final = {
        "protocol_id": protocol["protocol_id"],
        "terminal_frozen_holdout": True,
        "direct_pseudolabel": direct,
        "downstream_runs": run_rows,
        "downstream_mode_summary": mode_summary,
        "paired_seed_results": paired_rows,
        "primary_downstream_estimand": {
            "T1_minus_T0_miou_mean_pp": delta_mean,
            "sample_sd_pp": delta_sd,
            "all_three_seed_deltas_positive": all_seed_positive,
        },
        "descriptive_paired_scene_analysis": {
            "scene_count": len(per_scene_rows),
            "mean_seed_averaged_scene_delta_pp": float(scene_deltas.mean()),
            "bootstrap_95ci_low_pp": scene_ci_low,
            "bootstrap_95ci_high_pp": scene_ci_high,
            "scene_wins": int(np.sum(scene_deltas > 0)),
            "scene_losses": int(np.sum(scene_deltas < 0)),
            "ties": int(np.sum(scene_deltas == 0)),
        },
        "interpretation": interpretation,
        "reporting_boundary": (
            "This terminal result must be reported as observed. The three-seed "
            "mean and sample standard deviation are primary; the scene bootstrap "
            "is descriptive because scenes and seed-level model fits represent "
            "different sources of variation."
        ),
    }
    (output_root / "final_holdout_summary.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(output_root / "final_holdout_downstream_runs.csv", run_rows)
    write_csv(output_root / "final_holdout_paired_seeds.csv", paired_rows)
    write_csv(output_root / "final_holdout_per_scene.csv", per_scene_rows)

    direct_rows = direct["direct_quality"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), dpi=180)
    axes[0].bar(
        [row["method"] for row in direct_rows],
        [row["miou_percent"] for row in direct_rows],
        color=("#8c8c8c", "#2a6fbb"),
    )
    axes[0].set_ylabel("mIoU (%)")
    axes[0].set_title("Direct pseudo-label quality")
    axes[0].grid(axis="y", alpha=0.2)
    downstream_means = [
        mode_summary[mode]["miou_percent_mean"] for mode in modes
    ]
    downstream_sd = [
        mode_summary[mode]["miou_percent_sample_sd"] for mode in modes
    ]
    axes[1].bar(
        modes,
        downstream_means,
        yerr=downstream_sd,
        capsize=5,
        color=("#8c8c8c", "#2a6fbb"),
    )
    axes[1].set_ylabel("Full-scene mIoU (%)")
    axes[1].set_title("Downstream transfer (mean \xb1 SD, n=3)")
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle("Frozen final-holdout evidence")
    fig.tight_layout()
    fig.savefig(output_root / "final_holdout_paper_figure.png", bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# Frozen final-holdout report",
        "",
        f"**Terminal interpretation:** `{interpretation}`",
        "",
        "## Direct pseudo-label quality",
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
    paired_direct = direct["paired_scene_analysis"]
    lines.extend(
        [
            "",
            f"Aggregate B2 \u2212 B0: **{direct_delta:+.4f} pp**; paired-scene "
            f"bootstrap 95% CI [{paired_direct['bootstrap_95ci_low_pp']:+.4f}, "
            f"{paired_direct['bootstrap_95ci_high_pp']:+.4f}] pp; "
            f"wins/losses/ties "
            f"{paired_direct['b2_scene_wins']}/"
            f"{paired_direct['b2_scene_losses']}/"
            f"{paired_direct['ties']}.",
            "",
            "## Downstream full-scene transfer",
            "",
            "| Training target | mIoU, mean \xb1 SD (%) | OA, mean \xb1 SD (%) | Floor IoU | Wall IoU | Ceiling IoU | Object IoU |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mode in modes:
        row = mode_summary[mode]
        lines.append(
            f"| {mode} | {row['miou_percent_mean']:.4f} \xb1 "
            f"{row['miou_percent_sample_sd']:.4f} | "
            f"{row['overall_accuracy_percent_mean']:.4f} \xb1 "
            f"{row['overall_accuracy_percent_sample_sd']:.4f} | "
            f"{row['iou_floor_percent_mean']:.4f} | "
            f"{row['iou_wall_percent_mean']:.4f} | "
            f"{row['iou_ceiling_percent_mean']:.4f} | "
            f"{row['iou_object_percent_mean']:.4f} |"
        )
    lines.extend(
        [
            "",
            "### Matched seed differences",
            "",
            "| Seed | T0 mIoU (%) | T1 mIoU (%) | T1 \u2212 T0 (pp) |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in paired_rows:
        lines.append(
            f"| {row['seed']} | {row['T0_miou_percent']:.4f} | "
            f"{row['T1_miou_percent']:.4f} | "
            f"{row['T1_minus_T0_miou_pp']:+.4f} |"
        )
    lines.extend(
        [
            "",
            f"Primary seed-level difference: **{delta_mean:+.4f} \xb1 "
            f"{delta_sd:.4f} pp** (mean \xb1 sample SD, n=3).",
            "",
            f"Descriptive seed-averaged paired-scene difference: "
            f"{scene_deltas.mean():+.4f} pp, bootstrap 95% CI "
            f"[{scene_ci_low:+.4f}, {scene_ci_high:+.4f}] pp; "
            f"wins/losses/ties {np.sum(scene_deltas > 0)}/"
            f"{np.sum(scene_deltas < 0)}/{np.sum(scene_deltas == 0)}.",
            "",
            "## Reporting boundary",
            "",
            final["reporting_boundary"],
            " No threshold, method, checkpoint, or hyperparameter may be changed "
            "in response to this report.",
            "",
        ]
    )
    (output_root / "final_holdout_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("=" * 72)
    print("FROZEN FINAL-HOLDOUT SUMMARY")
    print(f"Direct B2 - B0: {direct_delta:+.4f} pp")
    print(f"Downstream T1 - T0: {delta_mean:+.4f} \xb1 {delta_sd:.4f} pp")
    print(f"Interpretation: {interpretation}")
    print(f"Report: {(output_root / 'final_holdout_report.md').resolve()}")


if __name__ == "__main__":
    main()
