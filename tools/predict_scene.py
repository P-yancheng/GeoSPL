"""Predict one ScanNet scene without opening any annotation or aggregation file."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.scannet_io import read_axis_alignment, read_ply_vertices
from utils.pseudo_label_v2 import V2Parameters, generate_v2_pseudo_labels, load_seg_indices


def predict(folder):
    sid = folder.name
    vertices = read_ply_vertices(folder / f"{sid}_vh_clean_2.ply")
    xyz = np.column_stack([vertices[k] for k in ("x", "y", "z")]).astype(np.float32)
    transform = read_axis_alignment(folder / f"{sid}.txt")
    # This entry point is for raw ScanNet meshes, not prealigned transfer meshes.
    # An absent matrix would leave the gravity direction ambiguous. Fail early.
    if transform is None or not np.isfinite(transform).all():
        raise ValueError(f"{sid}: expected a finite axisAlignment matrix")
    if len(xyz) < 4 or not np.isfinite(xyz).all():
        raise ValueError(f"{sid}: expected at least four finite XYZ vertices")
    segments = load_seg_indices(folder)
    params = ROOT / "configs/best_v2_parameters.json"
    frozen = V2Parameters(**json.loads(params.read_text(encoding="utf-8"))["best_parameters"])
    return generate_v2_pseudo_labels(xyz, segments, transform, frozen)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.suffix != ".npz":
        ap.error("Choose an .npz output")
    labels, confidence, diagnostics = predict(args.scene.resolve())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, labels=labels, confidence=confidence)
    print(json.dumps(diagnostics, indent=2))
    print(f"Saved {len(labels)} vertex labels to {args.output}")
