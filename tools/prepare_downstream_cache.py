r"""Generate B0/B2/B4/GT caches for downstream PointNet++ experiments.

Example:
python tools\prepare_downstream_cache.py ^
  --scans-root "data\scannet_train\scans" ^
  --scene-list "data\scannet\splits\scannetv2_train_pilot200.txt" ^
  --b2-params-json "configs\best_v2_parameters.json" ^
  --output-dir "data\scannet_train\cache_trainval1201"
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import json
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.label_mapping import map_nyu40_to_four
from utils.pseudo_label_baseline import generate_legacy_pseudo_labels
from utils.pseudo_label_v2 import (
    V2Parameters,
    apply_axis_alignment,
    generate_v2_pseudo_labels,
    load_seg_indices,
)
from utils.pseudo_label_v4 import V4Parameters, generate_v4_pseudo_labels
from utils.scannet_io import load_scannet_scene


def read_scene_ids(path: Path) -> list[str]:
    values = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not values:
        raise ValueError(f"No scene IDs found in {path}")
    return values


def load_b2_parameters(path: Path) -> V2Parameters:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = payload.get("best_parameters", payload)
    allowed = {field.name for field in fields(V2Parameters)}
    return V2Parameters(
        **{name: value for name, value in raw.items() if name in allowed}
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scans-root", type=Path, required=True)
    parser.add_argument("--scene-list", type=Path, required=True)
    parser.add_argument("--b2-params-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--manifest-name",
        default="cache_manifest.json",
        help=(
            "Manifest filename inside --output-dir. Use different names when "
            "several disjoint lists are cached into the same directory."
        ),
    )
    args = parser.parse_args()

    manifest_name = Path(args.manifest_name)
    if manifest_name.name != args.manifest_name or manifest_name.suffix != ".json":
        raise ValueError("--manifest-name must be a plain .json filename")

    scene_ids = read_scene_ids(args.scene_list)
    b2_parameters = load_b2_parameters(args.b2_params_json)
    v4_parameters = V4Parameters()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for position, scene_id in enumerate(scene_ids, start=1):
        destination = args.output_dir / f"{scene_id}.npz"
        if destination.is_file() and not args.overwrite:
            print(f"[{position}/{len(scene_ids)}] {scene_id}: [SKIP]")
            with np.load(destination, allow_pickle=False) as payload:
                manifest_rows.append(
                    {
                        "scene_id": scene_id,
                        "point_count": int(payload["xyz"].shape[0]),
                        "cache_file": destination.name,
                        "status": "existing",
                    }
                )
            continue

        print(f"[{position}/{len(scene_ids)}] {scene_id}")
        started = time.perf_counter()
        scene_dir = args.scans_root / scene_id
        # This shared cache also serves evaluation and the supervised reference.
        # The loader may read annotated vertices here; only coordinates, segment IDs,
        # alignment and frozen parameters enter the GeoSPL hard-label call below.
        scene = load_scannet_scene(scene_dir, scene_id)
        if scene.raw_labels is None:
            raise FileNotFoundError(
                f"Ground-truth labels are required for T4/evaluation: {scene_id}"
            )
        segments = load_seg_indices(scene_dir, scene_id)
        if len(segments) != len(scene.xyz):
            raise ValueError(f"Point/segment mismatch in {scene_id}")

        aligned_xyz = apply_axis_alignment(scene.xyz, scene.axis_alignment).astype(
            np.float32
        )
        b0_labels = generate_legacy_pseudo_labels(aligned_xyz)
        b2_labels, _, b2_diagnostics = generate_v2_pseudo_labels(
            scene.xyz,
            segments,
            scene.axis_alignment,
            b2_parameters,
        )
        # B4 is an auxiliary cache field for optional reliability experiments.
        # Always check that its hard labels match B2. T0 and T1 ignore B4 scores.
        b4_labels, b4_confidence, b4_diagnostics = generate_v4_pseudo_labels(
            scene.xyz,
            scene.rgb,
            segments,
            scene.axis_alignment,
            b2_parameters,
            v4_parameters,
        )
        if not np.array_equal(b2_labels, b4_labels):
            raise RuntimeError(
                "B4 is expected to preserve the frozen B2 hard labels"
            )
        gt_labels = map_nyu40_to_four(scene.raw_labels)

        np.savez_compressed(
            destination,
            xyz=aligned_xyz.astype(np.float32),
            rgb=scene.rgb.astype(np.float32),
            gt_labels=gt_labels.astype(np.int16),
            b0_labels=b0_labels.astype(np.int16),
            b2_labels=b2_labels.astype(np.int16),
            b4_confidence=b4_confidence.astype(np.float32),
        )
        elapsed = time.perf_counter() - started
        manifest_rows.append(
            {
                "scene_id": scene_id,
                "point_count": int(len(scene.xyz)),
                "cache_file": destination.name,
                "status": "generated",
                "seconds": elapsed,
                "b2_diagnostics": b2_diagnostics,
                "b4_mean_confidence": float(b4_diagnostics["mean_confidence"]),
            }
        )
        print(
            f"  points={len(scene.xyz):,} | "
            f"mean confidence={b4_confidence.mean():.4f} | "
            f"time={elapsed:.1f}s"
        )

    manifest = {
        "scene_list": str(args.scene_list),
        "scans_root": str(args.scans_root),
        "scene_count": len(scene_ids),
        "b2_parameters": {
            field.name: getattr(b2_parameters, field.name)
            for field in fields(V2Parameters)
        },
        "v4_parameters": {
            field.name: getattr(v4_parameters, field.name)
            for field in fields(V4Parameters)
        },
        "scenes": manifest_rows,
    }
    (args.output_dir / manifest_name).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Cache complete: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
