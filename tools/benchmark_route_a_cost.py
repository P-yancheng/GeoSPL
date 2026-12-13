#!/usr/bin/env python3
"""Measure wall time and peak process RSS for the three complete methods."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from route_a.common import (
    deterministic_scene_seed,
    read_json,
    read_scene_ids,
    select_cost_scenes,
    sha256_file,
    write_json,
)
from route_a.methods import (
    generate_ransac_context_labels,
    load_frozen_geospl_parameters,
    ransac_parameters_from_mapping,
)
from utils.pseudo_label_baseline import generate_legacy_pseudo_labels
from utils.pseudo_label_v2 import (
    apply_axis_alignment,
    generate_v2_pseudo_labels,
    load_seg_indices,
)
from utils.scannet_io import load_scannet_scene


METHODS = ("FRG", "RANSAC_Context", "GeoSPL_full")


def peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux reports KiB; macOS reports bytes.
    if sys.platform == "darwin":
        return value / (1024.0 * 1024.0)
    return value / 1024.0


def run_worker(args: argparse.Namespace) -> None:
    root = args.project_root.resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    output_path = args.worker_output.resolve()
    config = read_json(config_path)
    inputs = config["inputs"]
    scene_ids = [
        value
        for value in args.worker_scenes.split(",")
        if value
    ]
    if not scene_ids:
        raise ValueError("No worker scenes were provided")
    if args.worker_method not in METHODS:
        raise ValueError(f"Unknown worker method: {args.worker_method}")

    scans_root = (root / str(inputs["scans_root"])).resolve()
    geospl_parameters = load_frozen_geospl_parameters(
        root / str(inputs["frozen_parameter_file"])
    )
    ransac_parameters = ransac_parameters_from_mapping(
        config["ransac_context_parameters"]
    )
    rows: list[dict[str, object]] = []
    total_points = 0
    for position, scene_id in enumerate(scene_ids, start=1):
        scene_dir = scans_root / scene_id
        load_started = time.perf_counter()
        scene = load_scannet_scene(scene_dir, scene_id)
        segments = (
            load_seg_indices(scene_dir, scene_id)
            if args.worker_method == "GeoSPL_full"
            else None
        )
        load_seconds = time.perf_counter() - load_started

        started = time.perf_counter()
        if args.worker_method == "FRG":
            aligned = apply_axis_alignment(scene.xyz, scene.axis_alignment)
            labels = generate_legacy_pseudo_labels(aligned)
        elif args.worker_method == "GeoSPL_full":
            if segments is None:
                raise AssertionError("GeoSPL segments were not loaded")
            labels, _, _ = generate_v2_pseudo_labels(
                scene.xyz,
                segments,
                scene.axis_alignment,
                geospl_parameters,
            )
        else:
            aligned = apply_axis_alignment(scene.xyz, scene.axis_alignment)
            seed = deterministic_scene_seed(
                int(ransac_parameters.random_seed), scene_id
            )
            labels, _ = generate_ransac_context_labels(
                aligned,
                ransac_parameters,
                seed=seed,
            )
        algorithm_seconds = time.perf_counter() - started
        if len(labels) != len(scene.xyz):
            raise RuntimeError(f"Prediction length mismatch in {scene_id}")
        total_points += len(labels)
        rows.append(
            {
                "scene_id": scene_id,
                "point_count": int(len(labels)),
                "load_seconds": load_seconds,
                "algorithm_seconds": algorithm_seconds,
                "peak_rss_mb_after_scene": peak_rss_mb(),
            }
        )
        print(
            f"[{position:02d}/{len(scene_ids):02d}] {args.worker_method} "
            f"{scene_id}: {algorithm_seconds:.3f}s",
            flush=True,
        )

    algorithm_values = np.asarray(
        [row["algorithm_seconds"] for row in rows], dtype=np.float64
    )
    total_algorithm_seconds = float(algorithm_values.sum())
    payload = {
        "status": "COMPLETE",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "method": args.worker_method,
        "scene_ids": scene_ids,
        "scene_count": len(scene_ids),
        "total_point_count": int(total_points),
        "total_algorithm_seconds": total_algorithm_seconds,
        "mean_seconds_per_scene": float(algorithm_values.mean()),
        "median_seconds_per_scene": float(np.median(algorithm_values)),
        "throughput_points_per_second": (
            float(total_points / total_algorithm_seconds)
            if total_algorithm_seconds > 0
            else float("nan")
        ),
        "peak_process_rss_mb": peak_rss_mb(),
        "rows": rows,
    }
    write_json(output_path, payload)


def run_parent(args: argparse.Namespace) -> None:
    root = args.project_root.resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = read_json(config_path)
    inputs = config["inputs"]
    evaluation = config["evaluation"]
    scene_list = (root / str(inputs["evidence_scene_list"])).resolve()
    if "final_holdout" in str(scene_list).lower():
        raise RuntimeError("Cost benchmark refuses to open the terminal holdout")
    scene_ids = read_scene_ids(scene_list)
    selected = select_cost_scenes(scene_ids, int(evaluation["cost_scene_count"]))
    worker_dir = output_dir / "cost_workers"
    worker_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, object]] = []
    for method in METHODS:
        destination = worker_dir / f"{method}.json"
        if destination.is_file():
            existing = read_json(destination)
            if existing.get("status") == "COMPLETE" and existing.get("scene_ids") == selected:
                print(f"[RESUME SKIP] cost benchmark {method}", flush=True)
                results.append(existing)
                continue
            raise RuntimeError(f"Refusing to overwrite incompatible result: {destination}")
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--project-root",
            str(root),
            "--config",
            str(config_path),
            "--worker-method",
            method,
            "--worker-scenes",
            ",".join(selected),
            "--worker-output",
            str(destination),
        ]
        print(f"[START] isolated cost benchmark: {method}", flush=True)
        subprocess.run(command, cwd=root, check=True, env=os.environ.copy())
        results.append(read_json(destination))

    summary = {
        "status": "COMPLETE",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256_file(config_path),
        "selection_rule": evaluation["cost_scene_selection"],
        "scene_ids": selected,
        "scene_count": len(selected),
        "measurement_definition": {
            "algorithm_time": "wall-clock time after scene loading; common axis alignment is included",
            "peak_memory": "maximum resident set size of a fresh process that loads and processes the fixed scene subset",
            "hardware": "report is valid only for the recorded machine and software environment",
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
        },
        "methods": results,
    }
    write_json(output_dir / "cost_summary.json", summary)
    print(f"ROUTE-A COST BENCHMARK: COMPLETE -> {output_dir / 'cost_summary.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/route_a_evidence_v1.json")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("experiments/route_a_evidence_v1")
    )
    parser.add_argument("--worker-method", choices=METHODS)
    parser.add_argument("--worker-scenes", default="")
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    if args.worker_method:
        if args.worker_output is None:
            parser.error("--worker-output is required in worker mode")
        run_worker(args)
    else:
        run_parent(args)


if __name__ == "__main__":
    main()
