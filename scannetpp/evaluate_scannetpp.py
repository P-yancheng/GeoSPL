"""Frozen GeoSPL transfer evaluation on ScanNet++ validation meshes."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "revision_round2" / "scripts")]
from utils.scannet_io import read_ply_vertices
from utils.pseudo_label_v2 import V2Parameters, generate_v2_pseudo_labels
import utils.pseudo_label_v2 as v2
from utils.metrics import confusion_matrix, segmentation_metrics


def segment_median(values, inverse, segment_count):
    """Equivalent grouped median without the original O(segments * vertices) scan."""
    order = np.lexsort((values, inverse))
    counts = np.bincount(inverse, minlength=segment_count)
    starts = np.cumsum(counts) - counts
    lo = order[starts + (counts - 1) // 2]
    hi = order[starts + counts // 2]
    return (values[lo].astype(np.float64) + values[hi].astype(np.float64)) / 2


def main():
    ap = argparse.ArgumentParser(description="Evaluate the archived ScanNet++ subset, in manifest order.")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="First N scenes for a smoke test only.")
    ap.add_argument("--check-only", action="store_true", help="Inspect input paths without loading any meshes.")
    args = ap.parse_args()
    data = args.data_root
    manifest = json.loads((ROOT / "scannetpp/manifest.json").read_text(encoding="utf-8"))
    param_path = ROOT / "configs/best_v2_parameters.json"
    params_raw = json.loads(param_path.read_text(encoding="utf-8"))["best_parameters"]
    if (manifest["parameters"] != params_raw or
            manifest["parameter_sha256"] != hashlib.sha256(param_path.read_bytes()).hexdigest()):
        raise ValueError("Frozen geometry parameters do not match the transfer manifest.")
    params = V2Parameters(**params_raw)
    classes = (data / "metadata/semantic_classes.txt").read_text(encoding="utf-8-sig").splitlines()
    if classes[:3] != ["wall", "floor", "ceiling"]:
        raise ValueError("Unexpected label order in metadata/semantic_classes.txt")
    # Availability and file size can vary between machines. Do not discover a
    # new subset from the installed files, or silently skip a missing example.
    ids = (ROOT / "data/scannetpp/splits/transfer30.txt").read_text().splitlines()
    official = (ROOT / "data/scannetpp/splits/nvs_sem_val.txt").read_text().splitlines()
    if ids != manifest["scene_ids"] or len(set(ids)) != 30 or len(ids) != 30 or not set(ids) <= set(official):
        raise ValueError("Expected the 30 distinct IDs in the archived manifest.")
    if not 0 <= args.limit <= len(ids):
        ap.error("--limit must be in [0, 30].")
    if args.limit:
        ids = ids[:args.limit]
    needed = [data / "data" / sid / manifest[key] for sid in ids for key in ("mesh", "ground_truth")]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing file(s); first: {missing[0]}")
    print(f"Found both meshes for each of {len(ids)} requested scenes. No scores computed yet.")
    if args.check_only:
        return
    if not args.output:
        ap.error("--output is required for evaluation.")
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new output directory to avoid mixing results from different runs.")
    from mesh_planar import mesh_regions
    out.mkdir(parents=True, exist_ok=True)
    manifest["scene_ids"] = ids
    manifest["scope"] = "full" if len(ids) == 30 else "smoke_only"
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Keep the transfer implementation's grouped median local to this call.
    # Restore the main implementation even if an individual scene fails.
    previous = v2._segment_median
    try:
        v2._segment_median = segment_median
        evaluate(data, out, ids, params, manifest["region_config"], mesh_regions)
    finally:
        v2._segment_median = previous


def evaluate(data, out, ids, params, region, mesh_regions):
    rows = []
    total = np.zeros((4, 4), dtype=np.int64)
    for sid in ids:
        dst = out / "scenes" / f"{sid}.json"
        scan = data / "data" / sid / "scans"
        mesh_path = scan / "mesh_aligned_0.05.ply"
        t = time.perf_counter()
        mesh = read_ply_vertices(mesh_path)
        xyz = np.column_stack([mesh[k] for k in ("x", "y", "z")]).astype(np.float32)
        if not len(xyz) or not np.isfinite(xyz).all():
            raise ValueError(f"{sid}: empty or nonfinite geometry")
        # This extension uses aligned meshes and RGB-assisted segmentation.
        # Semantic annotations enter only after decisions have been generated.
        seg, info = mesh_regions(mesh_path, **{k: v for k, v in region.items() if k != "id"})
        segment_seconds = time.perf_counter() - t
        t = time.perf_counter()
        pred, _, _ = generate_v2_pseudo_labels(xyz, seg, None, params)
        prediction_seconds = time.perf_counter() - t
        semantic = read_ply_vertices(scan / "mesh_aligned_0.05_semantic.ply")
        gt_xyz = np.column_stack([semantic[k] for k in ("x", "y", "z")])
        if len(semantic) != len(mesh) or not np.allclose(xyz, gt_xyz, atol=1e-5):
            raise ValueError(f"{sid}: geometry and annotation vertex orders differ")
        raw = semantic["label"]
        gt = np.full(len(raw), -1, dtype=np.int64)
        gt[raw >= 0] = 3
        gt[raw == 0] = 1
        gt[raw == 1] = 0
        gt[raw == 2] = 2
        cm = confusion_matrix(gt, pred, 4, -1)
        metric = segmentation_metrics(cm)
        total += cm
        row = {"scene_id": sid, "vertices": len(xyz), "valid_vertices": int(cm.sum()),
               "ignored_vertices": int(np.count_nonzero(gt < 0)), "regions": info["region_count"],
               "segment_seconds": round(segment_seconds, 2), "prediction_seconds": round(prediction_seconds, 2),
               "miou_percent": round(float(metric["miou"]) * 100, 4),
               "oa_percent": round(float(metric["overall_accuracy"]) * 100, 4)}
        rows.append(row)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps({"row": row, "confusion": cm.tolist()}, indent=2), encoding="utf-8")
        print(sid, row, flush=True)
    if rows:
        with (out / "per_scene.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, rows[0].keys()); writer.writeheader(); writer.writerows(rows)
        metric = segmentation_metrics(total)
        summary = {"scope": "full" if len(ids) == 30 else "smoke_only", "completed_scenes": len(rows), "planned_scenes": len(ids),
                   "aggregate_miou_percent": float(metric["miou"]) * 100,
                   "aggregate_oa_percent": float(metric["overall_accuracy"]) * 100,
                   "per_class_iou_percent": dict(zip(["floor", "wall", "ceiling", "object"],
                                                     (np.asarray(metric["iou"]) * 100).tolist())),
                   "confusion": total.tolist()}
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("SUMMARY", summary, flush=True)


if __name__ == "__main__":
    main()
