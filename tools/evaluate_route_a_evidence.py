#!/usr/bin/env python3
"""Run the frozen route-A comparison and ablations on the internal split.

Results are checkpointed one JSON file per scene, so an interrupted CPU run can
be resumed safely.  No point arrays or ScanNet data are copied to the output.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from route_a.common import (
    confusion_matrix,
    deterministic_scene_seed,
    json_ready,
    metrics_from_confusion,
    read_json,
    read_scene_ids,
    sha256_file,
    write_json,
)
from route_a.methods import (
    ABLATION_METHODS,
    generate_geospl_ablation_labels,
    generate_ransac_context_labels,
    load_frozen_geospl_parameters,
    prepare_geospl_features,
    ransac_parameters_from_mapping,
)
from utils.label_mapping import map_nyu40_to_four
from utils.pseudo_label_baseline import generate_legacy_pseudo_labels
from utils.pseudo_label_v2 import (
    apply_axis_alignment,
    generate_v2_pseudo_labels,
    load_seg_indices,
)
from utils.scannet_io import load_scannet_scene


METHOD_ORDER = (
    "FRG",
    "RANSAC_Context",
    *ABLATION_METHODS,
)


def array_sha256(values: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(values)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def validate_prediction(scene_id: str, method: str, values: np.ndarray, count: int) -> None:
    labels = np.asarray(values)
    if labels.shape != (count,):
        raise ValueError(
            f"{scene_id}/{method}: expected {(count,)}, got {labels.shape}"
        )
    unknown = sorted(set(np.unique(labels).tolist()).difference(range(4)))
    if unknown:
        raise ValueError(f"{scene_id}/{method}: invalid labels {unknown}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/route_a_evidence_v1.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/route_a_evidence_v1"),
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=0,
        help="0 means all frozen evidence scenes; positive values are smoke only.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    output_dir = output_dir.resolve()
    scene_output = output_dir / "scene_results"
    scene_output.mkdir(parents=True, exist_ok=True)

    config = read_json(config_path)
    inputs = config["inputs"]
    evaluation = config["evaluation"]
    protocol_hash = sha256_file(config_path)
    scene_list = (root / str(inputs["evidence_scene_list"])).resolve()
    if "final_holdout" in str(scene_list).lower():
        raise RuntimeError("Route A refuses to open a final-holdout scene list")
    if sha256_file(scene_list) != str(inputs["evidence_scene_list_sha256"]):
        raise RuntimeError("Evidence split SHA256 differs from the frozen protocol")
    all_scene_ids = read_scene_ids(scene_list)
    if len(all_scene_ids) != int(inputs["evidence_scene_count"]):
        raise RuntimeError("Evidence scene count differs from the frozen protocol")
    scene_ids = (
        all_scene_ids[: args.max_scenes]
        if int(args.max_scenes) > 0
        else all_scene_ids
    )
    run_kind = "smoke" if len(scene_ids) < len(all_scene_ids) else "full"

    scans_root = (root / str(inputs["scans_root"])).resolve()
    parameter_path = (root / str(inputs["frozen_parameter_file"])).resolve()
    geospl_parameters = load_frozen_geospl_parameters(parameter_path)
    ransac_parameters = ransac_parameters_from_mapping(
        config["ransac_context_parameters"]
    )

    manifest = {
        "status": "RUNNING",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_id": config["protocol_id"],
        "protocol_sha256": protocol_hash,
        "run_kind": run_kind,
        "scene_list": str(scene_list),
        "scene_count": len(scene_ids),
        "scene_ids": scene_ids,
        "output_dir": str(output_dir),
        "guardrail": "Only terminal-holdout scene IDs may be read for overlap checks; no terminal-holdout point data, labels, caches, predictions, or metrics are opened.",
    }
    write_json(output_dir / "run_manifest.json", manifest)

    for position, scene_id in enumerate(scene_ids, start=1):
        destination = scene_output / f"{scene_id}.json"
        if destination.is_file():
            previous = read_json(destination)
            if (
                previous.get("status") == "COMPLETE"
                and previous.get("protocol_sha256") == protocol_hash
            ):
                print(f"[{position:03d}/{len(scene_ids):03d}] {scene_id}: [RESUME SKIP]", flush=True)
                continue
            raise RuntimeError(
                f"Refusing to overwrite incompatible partial result: {destination}"
            )

        print(f"[{position:03d}/{len(scene_ids):03d}] {scene_id}", flush=True)
        scene_dir = scans_root / scene_id
        load_started = time.perf_counter()
        scene = load_scannet_scene(scene_dir, scene_id)
        segments = load_seg_indices(scene_dir, scene_id)
        load_seconds = time.perf_counter() - load_started
        if scene.raw_labels is None:
            raise FileNotFoundError(f"Semantic labels are unavailable for evaluation: {scene_id}")
        if len(segments) != len(scene.xyz):
            raise ValueError(f"Point/segment mismatch in {scene_id}")

        # Every pseudo-label prediction is generated before ground truth is
        # mapped or passed to the metric code.
        aligned_xyz = apply_axis_alignment(scene.xyz, scene.axis_alignment)

        started = time.perf_counter()
        frg_labels = generate_legacy_pseudo_labels(aligned_xyz)
        frg_seconds = time.perf_counter() - started

        started = time.perf_counter()
        frozen_labels, _, frozen_diagnostics = generate_v2_pseudo_labels(
            scene.xyz,
            segments,
            scene.axis_alignment,
            geospl_parameters,
        )
        geospl_seconds = time.perf_counter() - started

        started = time.perf_counter()
        features = prepare_geospl_features(
            scene.xyz,
            segments,
            scene.axis_alignment,
            geospl_parameters,
        )
        feature_seconds = time.perf_counter() - started
        ablation_predictions: dict[str, np.ndarray] = {}
        ablation_label_seconds: dict[str, float] = {}
        for method in ABLATION_METHODS:
            started = time.perf_counter()
            ablation_predictions[method] = generate_geospl_ablation_labels(
                features,
                geospl_parameters,
                method,
            )
            ablation_label_seconds[method] = time.perf_counter() - started
        if not np.array_equal(ablation_predictions["GeoSPL_full"], frozen_labels):
            disagreements = int(
                np.sum(ablation_predictions["GeoSPL_full"] != frozen_labels)
            )
            raise RuntimeError(
                f"Frozen GeoSPL reproduction failed in {scene_id}: "
                f"{disagreements} point labels differ"
            )

        scene_seed = deterministic_scene_seed(
            int(ransac_parameters.random_seed), scene_id
        )
        started = time.perf_counter()
        ransac_labels, ransac_diagnostics = generate_ransac_context_labels(
            aligned_xyz,
            ransac_parameters,
            seed=scene_seed,
        )
        ransac_seconds = time.perf_counter() - started

        predictions = {
            "FRG": frg_labels,
            "RANSAC_Context": ransac_labels,
            **ablation_predictions,
        }
        for method, prediction in predictions.items():
            validate_prediction(scene_id, method, prediction, len(scene.xyz))

        ground_truth = map_nyu40_to_four(scene.raw_labels)
        method_results: dict[str, object] = {}
        for method in METHOD_ORDER:
            prediction = predictions[method]
            matrix = confusion_matrix(ground_truth, prediction)
            method_results[method] = {
                "confusion_matrix": matrix.tolist(),
                "metrics": metrics_from_confusion(matrix),
                "label_counts": {
                    str(index): int((prediction == index).sum())
                    for index in range(4)
                },
                "prediction_sha256": array_sha256(prediction.astype(np.int16)),
            }

        payload = {
            "status": "COMPLETE",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": protocol_hash,
            "scene_id": scene_id,
            "point_count": int(len(scene.xyz)),
            "valid_point_count": int(((ground_truth >= 0) & (ground_truth < 4)).sum()),
            "method_results": method_results,
            "timing_seconds": {
                "scene_loading": load_seconds,
                "FRG": frg_seconds,
                "GeoSPL_full": geospl_seconds,
                "RANSAC_Context": ransac_seconds,
                "ablation_shared_feature_preparation": feature_seconds,
                "ablation_label_decisions": ablation_label_seconds,
            },
            "diagnostics": {
                "GeoSPL_full": frozen_diagnostics,
                "RANSAC_Context": ransac_diagnostics,
                "ransac_scene_seed": scene_seed,
                "frozen_full_reproduction_exact": True,
            },
        }
        write_json(destination, json_ready(payload))
        print(
            "  "
            f"FRG={method_results['FRG']['metrics']['miou_percent']:.2f}% | "
            f"RANSAC={method_results['RANSAC_Context']['metrics']['miou_percent']:.2f}% | "
            f"GeoSPL={method_results['GeoSPL_full']['metrics']['miou_percent']:.2f}% | "
            f"time={frg_seconds + ransac_seconds + geospl_seconds + feature_seconds:.1f}s",
            flush=True,
        )

    completed = {
        **manifest,
        "status": "COMPLETE",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "completed_scene_count": len(scene_ids),
    }
    write_json(output_dir / "COMPLETED_EVALUATION.json", completed)
    print(f"ROUTE-A {run_kind.upper()} EVALUATION: COMPLETE", flush=True)


if __name__ == "__main__":
    main()
