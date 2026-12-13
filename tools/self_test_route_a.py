#!/usr/bin/env python3
"""Fast synthetic test for exact GeoSPL reproduction and RANSAC determinism."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from route_a.methods import (
    ABLATION_METHODS,
    RansacContextParameters,
    generate_geospl_ablation_labels,
    generate_ransac_context_labels,
    prepare_geospl_features,
)
from utils.pseudo_label_v2 import V2Parameters, generate_v2_pseudo_labels


def grid_xy(nx: int, ny: int, z: float) -> np.ndarray:
    x, y = np.meshgrid(
        np.linspace(0.0, 4.0, nx),
        np.linspace(0.0, 3.0, ny),
        indexing="xy",
    )
    return np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)])


def synthetic_room() -> tuple[np.ndarray, np.ndarray]:
    floor = grid_xy(24, 20, 0.0)
    ceiling = grid_xy(24, 20, 3.0)
    y, z = np.meshgrid(
        np.linspace(0.0, 3.0, 18),
        np.linspace(0.0, 3.0, 20),
        indexing="xy",
    )
    wall_x0 = np.column_stack([np.zeros(y.size), y.ravel(), z.ravel()])
    wall_x4 = np.column_stack([np.full(y.size, 4.0), y.ravel(), z.ravel()])
    x, z2 = np.meshgrid(
        np.linspace(0.0, 4.0, 22),
        np.linspace(0.0, 3.0, 20),
        indexing="xy",
    )
    wall_y0 = np.column_stack([x.ravel(), np.zeros(x.size), z2.ravel()])
    wall_y3 = np.column_stack([x.ravel(), np.full(x.size, 3.0), z2.ravel()])
    rng = np.random.default_rng(7)
    objects = rng.uniform([1.0, 0.8, 0.25], [3.0, 2.2, 1.5], size=(350, 3))
    parts = [floor, ceiling, wall_x0, wall_x4, wall_y0, wall_y3, objects]
    points = np.vstack(parts).astype(np.float32)
    segment_ids = np.concatenate(
        [np.full(len(part), index, dtype=np.int64) for index, part in enumerate(parts)]
    )
    return points, segment_ids


def main() -> None:
    points, segments = synthetic_room()
    from route_a.methods import load_frozen_geospl_parameters
    geospl = load_frozen_geospl_parameters(
        PROJECT_ROOT / "configs/best_v2_parameters.json"
    )
    frozen, _, _ = generate_v2_pseudo_labels(points, segments, None, geospl)
    features = prepare_geospl_features(points, segments, None, geospl)
    reproduced = generate_geospl_ablation_labels(features, geospl, "GeoSPL_full")
    if not np.array_equal(frozen, reproduced):
        raise AssertionError("GeoSPL_full does not reproduce frozen labels exactly")
    for method in ABLATION_METHODS:
        values = generate_geospl_ablation_labels(features, geospl, method)
        if values.shape != (len(points),):
            raise AssertionError(f"Invalid ablation shape for {method}: {values.shape}")
        if not set(np.unique(values)).issubset({0, 1, 2, 3}):
            raise AssertionError(f"Invalid ablation labels for {method}")

    ransac = replace(
        RansacContextParameters(),
        fit_voxel_m=0.12,
        horizontal_iterations=160,
        wall_iterations=240,
        max_walls=6,
        minimum_plane_points=20,
        minimum_plane_fraction=0.003,
        maximum_fit_points=10000,
    )
    first, diagnostics = generate_ransac_context_labels(points, ransac, seed=19)
    second, _ = generate_ransac_context_labels(points, ransac, seed=19)
    if not np.array_equal(first, second):
        raise AssertionError("RANSAC-context labels are not deterministic at fixed seed")
    present = set(np.unique(first).tolist())
    if not {0, 1, 2}.issubset(present):
        raise AssertionError(
            f"Synthetic RANSAC test did not recover all structural classes: {present}; "
            f"diagnostics={diagnostics}"
        )
    print("ROUTE-A SELF-TEST: PASS")
    print(f"points={len(points)}; RANSAC diagnostics={diagnostics}")


if __name__ == "__main__":
    main()
