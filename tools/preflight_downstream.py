r"""Validate downstream caches, split isolation, and CPU/GPU readiness.

This command is intentionally read-only.  It exits non-zero for data/protocol
errors, but a CPU-only machine is reported as a warning so local smoke tests
remain possible.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import torch


REQUIRED_ARRAYS = (
    "xyz",
    "rgb",
    "gt_labels",
    "b0_labels",
    "b2_labels",
    "b4_confidence",
)


def read_scene_list(path: Path) -> list[str]:
    scene_ids = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not scene_ids:
        raise ValueError(f"No scene IDs found in {path}")
    return scene_ids


def room_id(scene_id: str) -> str:
    """Collapse repeat scans such as scene0123_00/scene0123_01."""
    return scene_id.rsplit("_", 1)[0]


def overlap_report(left: list[str], right: list[str]) -> dict[str, object]:
    scene_overlap = sorted(set(left).intersection(right))
    room_overlap = sorted({room_id(x) for x in left}.intersection(
        room_id(x) for x in right
    ))
    return {
        "scene_overlap_count": len(scene_overlap),
        "scene_overlap_examples": scene_overlap[:20],
        "physical_room_overlap_count": len(room_overlap),
        "physical_room_overlap_examples": room_overlap[:20],
    }


def inspect_cache(cache_root: Path, scene_id: str) -> dict[str, object]:
    path = cache_root / f"{scene_id}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing cache: {path}")

    with np.load(path, allow_pickle=False) as payload:
        missing = sorted(set(REQUIRED_ARRAYS).difference(payload.files))
        if missing:
            raise ValueError(f"{path} is missing arrays: {missing}")
        arrays = {name: payload[name] for name in REQUIRED_ARRAYS}

    xyz = arrays["xyz"]
    rgb = arrays["rgb"]
    gt = arrays["gt_labels"]
    b0 = arrays["b0_labels"]
    b2 = arrays["b2_labels"]
    confidence = arrays["b4_confidence"]
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"{path}: xyz must have shape (N, 3), got {xyz.shape}")
    if rgb.shape != xyz.shape:
        raise ValueError(f"{path}: rgb shape {rgb.shape} != xyz shape {xyz.shape}")
    point_count = int(xyz.shape[0])
    for name, values in (("gt_labels", gt), ("b0_labels", b0),
                         ("b2_labels", b2), ("b4_confidence", confidence)):
        if values.shape != (point_count,):
            raise ValueError(
                f"{path}: {name} must have shape ({point_count},), got {values.shape}"
            )
    for name, values in (("xyz", xyz), ("rgb", rgb),
                         ("b4_confidence", confidence)):
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: {name} contains NaN or infinity")
    for name, labels in (("b0_labels", b0), ("b2_labels", b2)):
        unique = np.unique(labels)
        if not np.isin(unique, np.arange(4)).all():
            raise ValueError(f"{path}: {name} contains invalid values {unique.tolist()}")
    unique_gt = np.unique(gt)
    allowed_gt = np.asarray([-100, -1, 0, 1, 2, 3])
    if not np.isin(unique_gt, allowed_gt).all():
        raise ValueError(f"{path}: gt_labels contains invalid values {unique_gt.tolist()}")
    minimum_confidence = float(confidence.min())
    maximum_confidence = float(confidence.max())
    if minimum_confidence < -1e-6 or maximum_confidence > 1.0 + 1e-6:
        raise ValueError(
            f"{path}: B4 confidence outside [0, 1]: "
            f"[{minimum_confidence}, {maximum_confidence}]"
        )
    return {
        "point_count": point_count,
        "file_bytes": path.stat().st_size,
        "b4_confidence_min": minimum_confidence,
        "b4_confidence_max": maximum_confidence,
        "b4_confidence_mean": float(confidence.mean()),
        "gt_valid_ratio": float(np.isin(gt, np.arange(4)).mean()),
    }


def system_report(path_for_disk: Path) -> dict[str, object]:
    disk = shutil.disk_usage(path_for_disk)
    gpu_rows = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            gpu_rows.append(
                {
                    "index": index,
                    "name": properties.name,
                    "vram_gib": properties.total_memory / 1024**3,
                    "compute_capability": f"{properties.major}.{properties.minor}",
                }
            )
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpus": gpu_rows,
        "disk_free_gib": disk.free / 1024**3,
        "disk_total_gib": disk.total / 1024**3,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--train-list", type=Path, required=True)
    parser.add_argument("--val-list", type=Path, required=True)
    parser.add_argument("--eval-cache-root", type=Path)
    parser.add_argument("--eval-list", type=Path)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    train_ids = read_scene_list(args.train_list)
    val_ids = read_scene_list(args.val_list)
    eval_ids = read_scene_list(args.eval_list) if args.eval_list else []
    eval_root = args.eval_cache_root or args.cache_root
    errors: list[str] = []
    warnings: list[str] = []

    lists = {"train": train_ids, "validation": val_ids, "evaluation": eval_ids}
    for split_name, scene_ids in lists.items():
        duplicates = sorted(
            scene_id for scene_id, count in Counter(scene_ids).items() if count > 1
        )
        if duplicates:
            errors.append(f"{split_name} contains duplicate scene IDs: {duplicates[:20]}")

    overlaps = {
        "train_vs_validation": overlap_report(train_ids, val_ids),
        "train_vs_evaluation": overlap_report(train_ids, eval_ids),
        "validation_vs_evaluation": overlap_report(val_ids, eval_ids),
    }
    for pair_name, values in overlaps.items():
        if values["scene_overlap_count"] or values["physical_room_overlap_count"]:
            errors.append(f"Split leakage in {pair_name}: {values}")

    cache_rows: dict[str, dict[str, object]] = {}
    split_summaries = {}
    for split_name, scene_ids in lists.items():
        root = eval_root if split_name == "evaluation" else args.cache_root
        point_total = 0
        byte_total = 0
        confidence_means = []
        valid_ratios = []
        for scene_id in scene_ids:
            cache_key = str((root / f"{scene_id}.npz").resolve())
            if cache_key not in cache_rows:
                try:
                    cache_rows[cache_key] = inspect_cache(root, scene_id)
                except (FileNotFoundError, ValueError, OSError) as exc:
                    errors.append(str(exc))
                    continue
            row = cache_rows[cache_key]
            point_total += int(row["point_count"])
            byte_total += int(row["file_bytes"])
            confidence_means.append(float(row["b4_confidence_mean"]))
            valid_ratios.append(float(row["gt_valid_ratio"]))
        split_summaries[split_name] = {
            "scene_count": len(scene_ids),
            "verified_scene_count": len(confidence_means),
            "point_count": point_total,
            "cache_gib": byte_total / 1024**3,
            "mean_scene_b4_confidence": (
                float(np.mean(confidence_means)) if confidence_means else None
            ),
            "mean_scene_gt_valid_ratio": (
                float(np.mean(valid_ratios)) if valid_ratios else None
            ),
        }

    system = system_report(args.cache_root)
    if not system["cuda_available"]:
        warnings.append(
            "CUDA GPU not detected: data preparation and smoke tests are possible, "
            "but the formal PointNet++ matrix should be run on a rented NVIDIA GPU."
        )
    else:
        largest_vram = max(float(row["vram_gib"]) for row in system["gpus"])
        if largest_vram < 20.0:
            warnings.append(
                f"Largest GPU has only {largest_vram:.1f} GiB VRAM; start with "
                "batch size 2, or use a 24 GiB GPU for the reference batch size 4."
            )
    if float(system["disk_free_gib"]) < 50.0:
        warnings.append(
            f"Only {system['disk_free_gib']:.1f} GiB disk is free; formal ScanNet "
            "caches and experiment outputs need a larger persistent volume."
        )

    report = {
        "protocol": {
            "training_supervision": "T0/T1/T2/T3/T4",
            "checkpoint_selection_target": "T4 ground truth for every mode",
            "evaluation_target": "full-scene ground truth",
        },
        "paths": {
            "cache_root": str(args.cache_root.resolve()),
            "eval_cache_root": str(eval_root.resolve()),
            "train_list": str(args.train_list.resolve()),
            "val_list": str(args.val_list.resolve()),
            "eval_list": str(args.eval_list.resolve()) if args.eval_list else None,
        },
        "splits": split_summaries,
        "overlaps": overlaps,
        "system": system,
        "data_protocol_pass": not errors,
        "formal_gpu_ready": bool(system["cuda_available"] and not errors),
        "warnings": warnings,
        "errors": errors,
    }
    output_text = json.dumps(report, ensure_ascii=False, indent=2)
    print(output_text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(output_text, encoding="utf-8")
        print(f"Report: {args.output_json.resolve()}")
    if errors:
        raise SystemExit(2)
    print("DOWNSTREAM PREFLIGHT: PASS")


if __name__ == "__main__":
    main()
