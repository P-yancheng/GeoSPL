"""Frozen GeoSPL ablations and a deterministic RANSAC-context baseline.

The full GeoSPL implementation remains in ``utils/pseudo_label_v2.py``.  This
module imports its exact low-level geometry routines so that the ablations do
not silently introduce a second normal estimator, hull implementation, or
segment reducer.  ``GeoSPL_full`` is checked scene-by-scene against the frozen
public function by the evaluation script.

The RANSAC-context method is a transparent adaptation of the traditional
workflow "fit dominant planes, classify them by orientation and elevation,
and leave non-structural residuals as objects".  It is a literature-context
baseline, not a claim that one particular published implementation was
reproduced exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import json
import math
from pathlib import Path
from typing import Literal

import numpy as np

from utils.pseudo_label_v2 import (
    V2Parameters,
    _distance_to_convex_hull,
    _histogram_mode,
    _segment_median,
    _segment_min_max,
    apply_axis_alignment,
    estimate_normals,
)


ABLATION_METHODS = (
    "GeoSPL_full",
    "GeoSPL_no_modal_anchors",
    "GeoSPL_no_normal_cue",
    "GeoSPL_no_boundary_cue",
    "GeoSPL_no_vertical_span",
    "GeoSPL_pointwise_no_span",
)


@dataclass(frozen=True)
class GeoSPLFeatures:
    """All point- and supersegment-level quantities shared by the ablations."""

    z: np.ndarray
    abs_normal_z: np.ndarray
    boundary_distance: np.ndarray
    inverse: np.ndarray
    segment_z: np.ndarray
    segment_normal_z: np.ndarray
    segment_boundary: np.ndarray
    segment_z_span: np.ndarray
    floor_level: float
    ceiling_level: float
    floor_level_without_normals: float
    ceiling_level_without_normals: float
    floor_fallback: float
    ceiling_fallback: float
    segment_count: int


@dataclass(frozen=True)
class RansacContextParameters:
    fit_voxel_m: float = 0.08
    distance_threshold_m: float = 0.05
    label_distance_m: float = 0.07
    horizontal_orientation_tolerance_deg: float = 20.0
    vertical_orientation_tolerance_deg: float = 20.0
    floor_candidate_quantile: float = 0.35
    ceiling_candidate_quantile: float = 0.65
    horizontal_iterations: int = 512
    wall_iterations: int = 1024
    max_walls: int = 8
    minimum_plane_points: int = 120
    minimum_plane_fraction: float = 0.008
    minimum_wall_vertical_span_m: float = 0.80
    maximum_fit_points: int = 8000
    random_seed: int = 20260809


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray
    offset: float
    inlier_count: int


def load_frozen_geospl_parameters(path: str | Path) -> V2Parameters:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = payload.get("best_parameters", payload)
    allowed = {field.name for field in fields(V2Parameters)}
    return V2Parameters(**{key: value for key, value in raw.items() if key in allowed})


def ransac_parameters_from_mapping(payload: dict[str, object]) -> RansacContextParameters:
    allowed = {field.name for field in fields(RansacContextParameters)}
    unknown = sorted(set(payload).difference(allowed))
    if unknown:
        raise ValueError(f"Unknown RANSAC-context parameters: {unknown}")
    return RansacContextParameters(**payload)


def prepare_geospl_features(
    points: np.ndarray,
    seg_indices: np.ndarray,
    axis_alignment: np.ndarray | None,
    parameters: V2Parameters,
) -> GeoSPLFeatures:
    """Compute the exact geometric quantities used by frozen GeoSPL once."""
    xyz = apply_axis_alignment(points, axis_alignment)
    segments = np.asarray(seg_indices, dtype=np.int64).reshape(-1)
    if len(segments) != len(xyz):
        raise ValueError(
            f"Point/segment count mismatch: {len(xyz)} points vs "
            f"{len(segments)} segment IDs"
        )

    normals, _ = estimate_normals(xyz, parameters.normal_k)
    abs_normal_z = np.abs(normals[:, 2].astype(np.float64))
    z = xyz[:, 2].astype(np.float64, copy=False)
    boundary_distance = _distance_to_convex_hull(xyz[:, :2])

    floor_range = z <= np.quantile(z, 0.25)
    floor_candidates = z[
        (abs_normal_z >= parameters.floor_normal_min) & floor_range
    ]
    floor_fallback = float(np.quantile(z, 0.02))
    floor_level = _histogram_mode(
        floor_candidates,
        parameters.histogram_bin,
        floor_fallback,
    )
    floor_level_without_normals = _histogram_mode(
        z[floor_range],
        parameters.histogram_bin,
        floor_fallback,
    )

    ceiling_range = z >= np.quantile(z, 0.90)
    ceiling_candidates = z[
        (abs_normal_z >= parameters.ceiling_normal_min) & ceiling_range
    ]
    ceiling_fallback = float(np.quantile(z, 0.98))
    ceiling_level = _histogram_mode(
        ceiling_candidates,
        parameters.histogram_bin,
        ceiling_fallback,
    )
    ceiling_level_without_normals = _histogram_mode(
        z[ceiling_range],
        parameters.histogram_bin,
        ceiling_fallback,
    )

    _, inverse = np.unique(segments, return_inverse=True)
    segment_count = int(inverse.max()) + 1 if len(inverse) else 0
    segment_z = _segment_median(z, inverse, segment_count)
    segment_normal_z = _segment_median(abs_normal_z, inverse, segment_count)
    segment_boundary = _segment_median(
        boundary_distance, inverse, segment_count
    )
    segment_min_z, segment_max_z = _segment_min_max(z, inverse, segment_count)

    return GeoSPLFeatures(
        z=z,
        abs_normal_z=abs_normal_z,
        boundary_distance=boundary_distance,
        inverse=inverse,
        segment_z=segment_z,
        segment_normal_z=segment_normal_z,
        segment_boundary=segment_boundary,
        segment_z_span=segment_max_z - segment_min_z,
        floor_level=float(floor_level),
        ceiling_level=float(ceiling_level),
        floor_level_without_normals=float(floor_level_without_normals),
        ceiling_level_without_normals=float(ceiling_level_without_normals),
        floor_fallback=floor_fallback,
        ceiling_fallback=ceiling_fallback,
        segment_count=segment_count,
    )


def _ordered_labels(
    z_value: np.ndarray,
    normal_value: np.ndarray,
    boundary_value: np.ndarray,
    span_value: np.ndarray | None,
    floor_level: float,
    ceiling_level: float,
    parameters: V2Parameters,
    use_normal: bool,
    use_boundary: bool,
    use_span: bool,
) -> np.ndarray:
    labels = np.full(len(z_value), 3, dtype=np.int64)

    floor_mask = z_value <= floor_level + parameters.floor_offset
    if use_normal:
        floor_mask &= normal_value >= parameters.floor_normal_min

    ceiling_mask = (~floor_mask) & (
        z_value >= ceiling_level - parameters.ceiling_offset
    )
    if use_normal:
        ceiling_mask &= normal_value >= parameters.ceiling_normal_min

    wall_evidence = np.zeros(len(z_value), dtype=bool)
    if use_boundary:
        wall_evidence |= boundary_value <= parameters.wall_boundary_distance
    if use_span:
        if span_value is None:
            raise ValueError("span_value is required when use_span=True")
        wall_evidence |= span_value >= parameters.wall_vertical_span

    wall_mask = (~floor_mask) & (~ceiling_mask) & wall_evidence
    if use_normal:
        wall_mask &= normal_value <= parameters.wall_normal_max

    labels[floor_mask] = 0
    labels[ceiling_mask] = 2
    labels[wall_mask] = 1
    return labels


def generate_geospl_ablation_labels(
    features: GeoSPLFeatures,
    parameters: V2Parameters,
    method: str,
) -> np.ndarray:
    """Generate one frozen, explicitly defined GeoSPL ablation."""
    if method not in ABLATION_METHODS:
        raise ValueError(f"Unknown ablation method {method!r}")

    # For the aggregation-only contrast, compare pointwise_no_span with
    # no_vertical_span, NOT the full model. Both share the height anchors,
    # normals and hull distances. Neither may use a region-only span.
    if method == "GeoSPL_pointwise_no_span":
        return _ordered_labels(
            features.z,
            features.abs_normal_z,
            features.boundary_distance,
            span_value=None,
            floor_level=features.floor_level,
            ceiling_level=features.ceiling_level,
            parameters=parameters,
            use_normal=True,
            use_boundary=True,
            use_span=False,
        )

    floor_level = features.floor_level
    ceiling_level = features.ceiling_level
    use_normal = True
    use_boundary = True
    use_span = True
    if method == "GeoSPL_no_modal_anchors":
        floor_level = features.floor_fallback
        ceiling_level = features.ceiling_fallback
    # Removing normals changes both the candidate heights and the class gates.
    # Reusing the normal-filtered anchors would leave an indirect normal cue.
    elif method == "GeoSPL_no_normal_cue":
        use_normal = False
        floor_level = features.floor_level_without_normals
        ceiling_level = features.ceiling_level_without_normals
    elif method == "GeoSPL_no_boundary_cue":
        use_boundary = False
    elif method == "GeoSPL_no_vertical_span":
        use_span = False

    segment_labels = _ordered_labels(
        features.segment_z,
        features.segment_normal_z,
        features.segment_boundary,
        features.segment_z_span,
        floor_level=floor_level,
        ceiling_level=ceiling_level,
        parameters=parameters,
        use_normal=use_normal,
        use_boundary=use_boundary,
        use_span=use_span,
    )
    return segment_labels[features.inverse]


def _voxel_centroids(points: np.ndarray, voxel_size: float) -> np.ndarray:
    xyz = np.asarray(points, dtype=np.float64)
    if voxel_size <= 0:
        return xyz.copy()
    origin = xyz.min(axis=0)
    keys = np.floor((xyz - origin) / voxel_size).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    count = int(inverse.max()) + 1 if len(inverse) else 0
    sums = np.zeros((count, 3), dtype=np.float64)
    counts = np.bincount(inverse, minlength=count).astype(np.float64)
    np.add.at(sums, inverse, xyz)
    return sums / np.maximum(counts[:, None], 1.0)


def _cap_fit_points(
    points: np.ndarray,
    maximum: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(points) <= maximum:
        return points
    indices = np.sort(rng.choice(len(points), size=maximum, replace=False))
    return points[indices]


def _plane_distances(points: np.ndarray, plane: Plane) -> np.ndarray:
    return np.abs(np.asarray(points, dtype=np.float64) @ plane.normal + plane.offset)


def _refine_plane(points: np.ndarray, normal_hint: np.ndarray) -> tuple[np.ndarray, float]:
    center = points.mean(axis=0)
    centered = points - center
    covariance = centered.T @ centered / max(len(points) - 1, 1)
    _, eigenvectors = np.linalg.eigh(covariance)
    normal = eigenvectors[:, 0]
    if float(np.dot(normal, normal_hint)) < 0:
        normal = -normal
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    return normal, -float(np.dot(normal, center))


def _fit_ransac_plane(
    points: np.ndarray,
    orientation: Literal["horizontal", "vertical"],
    iterations: int,
    distance_threshold: float,
    orientation_tolerance_deg: float,
    rng: np.random.Generator,
    batch_size: int = 64,
) -> Plane | None:
    xyz = np.asarray(points, dtype=np.float64)
    if len(xyz) < 3:
        return None

    if orientation == "horizontal":
        orientation_limit = math.cos(math.radians(orientation_tolerance_deg))
    else:
        orientation_limit = math.sin(math.radians(orientation_tolerance_deg))

    best_normal: np.ndarray | None = None
    best_offset = 0.0
    best_count = -1
    best_error = float("inf")

    for start in range(0, max(1, int(iterations)), batch_size):
        current = min(batch_size, int(iterations) - start)
        samples = rng.integers(0, len(xyz), size=(current, 3))
        p0 = xyz[samples[:, 0]]
        p1 = xyz[samples[:, 1]]
        p2 = xyz[samples[:, 2]]
        normals = np.cross(p1 - p0, p2 - p0)
        norms = np.linalg.norm(normals, axis=1)
        valid = norms > 1e-9
        normals[valid] /= norms[valid, None]
        if orientation == "horizontal":
            valid &= np.abs(normals[:, 2]) >= orientation_limit
        else:
            valid &= np.abs(normals[:, 2]) <= orientation_limit
        if not np.any(valid):
            continue

        normals = normals[valid]
        origins = p0[valid]
        offsets = -np.einsum("ij,ij->i", normals, origins)
        distances = np.abs(xyz @ normals.T + offsets[None, :])
        inliers = distances <= distance_threshold
        counts = inliers.sum(axis=0)

        for candidate in np.flatnonzero(counts >= best_count):
            count = int(counts[candidate])
            if count <= 0:
                continue
            error = float(distances[inliers[:, candidate], candidate].mean())
            if count > best_count or (count == best_count and error < best_error):
                best_count = count
                best_error = error
                best_normal = normals[candidate].copy()
                best_offset = float(offsets[candidate])

    if best_normal is None or best_count < 3:
        return None
    provisional = Plane(best_normal, best_offset, best_count)
    inlier_mask = _plane_distances(xyz, provisional) <= distance_threshold
    if int(inlier_mask.sum()) < 3:
        return provisional
    normal, offset = _refine_plane(xyz[inlier_mask], best_normal)
    refined = Plane(normal, offset, int(inlier_mask.sum()))
    refined_count = int((_plane_distances(xyz, refined) <= distance_threshold).sum())
    return Plane(refined.normal, refined.offset, refined_count)


def _plane_height_at_xy(plane: Plane, xy: np.ndarray) -> float:
    if abs(float(plane.normal[2])) < 1e-8:
        return float("nan")
    return -float(
        plane.normal[0] * xy[0] + plane.normal[1] * xy[1] + plane.offset
    ) / float(plane.normal[2])


def generate_ransac_context_labels(
    aligned_points: np.ndarray,
    parameters: RansacContextParameters | None = None,
    seed: int | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Segment floor/wall/ceiling via orientation-constrained plane fitting.

    Axis alignment is treated as common acquisition metadata, just as in
    GeoSPL.  All points not assigned to a dominant structural plane are labeled
    as the coarse ``object`` class.
    """
    params = parameters or RansacContextParameters()
    xyz = np.asarray(aligned_points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 10:
        raise ValueError(f"aligned_points must have shape (N, 3), got {xyz.shape}")
    rng = np.random.default_rng(params.random_seed if seed is None else seed)

    fit = _voxel_centroids(xyz, params.fit_voxel_m)
    fit = _cap_fit_points(fit, params.maximum_fit_points, rng)
    z = fit[:, 2]
    floor_cut = float(np.quantile(z, params.floor_candidate_quantile))
    ceiling_cut = float(np.quantile(z, params.ceiling_candidate_quantile))
    floor_candidates = fit[z <= floor_cut]
    ceiling_candidates = fit[z >= ceiling_cut]

    floor_plane = _fit_ransac_plane(
        floor_candidates,
        "horizontal",
        params.horizontal_iterations,
        params.distance_threshold_m,
        params.horizontal_orientation_tolerance_deg,
        rng,
    )
    ceiling_plane = _fit_ransac_plane(
        ceiling_candidates,
        "horizontal",
        params.horizontal_iterations,
        params.distance_threshold_m,
        params.horizontal_orientation_tolerance_deg,
        rng,
    )

    center_xy = np.median(fit[:, :2], axis=0)
    floor_height = (
        _plane_height_at_xy(floor_plane, center_xy)
        if floor_plane is not None
        else float(np.quantile(xyz[:, 2], 0.02))
    )
    ceiling_height = (
        _plane_height_at_xy(ceiling_plane, center_xy)
        if ceiling_plane is not None
        else float(np.quantile(xyz[:, 2], 0.98))
    )
    if not np.isfinite(floor_height):
        floor_height = float(np.quantile(xyz[:, 2], 0.02))
    if not np.isfinite(ceiling_height):
        ceiling_height = float(np.quantile(xyz[:, 2], 0.98))
    if floor_height > ceiling_height:
        floor_plane, ceiling_plane = ceiling_plane, floor_plane
        floor_height, ceiling_height = ceiling_height, floor_height

    wall_fit_mask = np.ones(len(fit), dtype=bool)
    exclusion = params.label_distance_m * 1.25
    if floor_plane is not None:
        wall_fit_mask &= _plane_distances(fit, floor_plane) > exclusion
    if ceiling_plane is not None:
        wall_fit_mask &= _plane_distances(fit, ceiling_plane) > exclusion
    wall_fit_mask &= fit[:, 2] >= floor_height - params.label_distance_m
    wall_fit_mask &= fit[:, 2] <= ceiling_height + params.label_distance_m
    remaining = fit[wall_fit_mask]

    minimum_inliers = max(
        int(params.minimum_plane_points),
        int(math.ceil(params.minimum_plane_fraction * len(fit))),
    )
    walls: list[Plane] = []
    rejected_candidates = 0
    attempts = 0
    maximum_attempts = max(params.max_walls * 3, params.max_walls)
    while (
        len(walls) < params.max_walls
        and len(remaining) >= max(3, minimum_inliers)
        and attempts < maximum_attempts
    ):
        attempts += 1
        plane = _fit_ransac_plane(
            remaining,
            "vertical",
            params.wall_iterations,
            params.distance_threshold_m,
            params.vertical_orientation_tolerance_deg,
            rng,
        )
        if plane is None:
            break
        inliers = _plane_distances(remaining, plane) <= params.distance_threshold_m
        count = int(inliers.sum())
        if count < minimum_inliers:
            break
        vertical_span = float(np.ptp(remaining[inliers, 2]))
        remaining = remaining[~inliers]
        if vertical_span < params.minimum_wall_vertical_span_m:
            rejected_candidates += 1
            continue
        walls.append(Plane(plane.normal, plane.offset, count))

    labels = np.full(len(xyz), 3, dtype=np.int64)
    floor_mask = np.zeros(len(xyz), dtype=bool)
    ceiling_mask = np.zeros(len(xyz), dtype=bool)
    if floor_plane is not None:
        floor_mask = _plane_distances(xyz, floor_plane) <= params.label_distance_m
    else:
        floor_mask = xyz[:, 2] <= floor_height + params.label_distance_m
    if ceiling_plane is not None:
        ceiling_mask = _plane_distances(xyz, ceiling_plane) <= params.label_distance_m
    else:
        ceiling_mask = xyz[:, 2] >= ceiling_height - params.label_distance_m
    ceiling_mask &= ~floor_mask

    wall_mask = np.zeros(len(xyz), dtype=bool)
    for plane in walls:
        wall_mask |= _plane_distances(xyz, plane) <= params.label_distance_m
    wall_mask &= ~floor_mask & ~ceiling_mask
    wall_mask &= xyz[:, 2] >= floor_height - params.label_distance_m
    wall_mask &= xyz[:, 2] <= ceiling_height + params.label_distance_m

    labels[floor_mask] = 0
    labels[ceiling_mask] = 2
    labels[wall_mask] = 1
    diagnostics: dict[str, object] = {
        "fit_point_count": int(len(fit)),
        "floor_plane_found": floor_plane is not None,
        "ceiling_plane_found": ceiling_plane is not None,
        "wall_plane_count": len(walls),
        "rejected_short_vertical_planes": rejected_candidates,
        "floor_height_m": floor_height,
        "ceiling_height_m": ceiling_height,
        "minimum_wall_inliers": minimum_inliers,
        "label_counts": {
            str(index): int((labels == index).sum()) for index in range(4)
        },
    }
    return labels, diagnostics
