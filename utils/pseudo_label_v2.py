"""CPU-friendly geometry/supersegment pseudo-label generator for ScanNet v2.

This module is the second experimental version of the SCI pipeline. It uses only
the point cloud, ScanNet's geometry-only supersegments, and optional axis-alignment
metadata. Ground-truth semantic labels are never used to generate pseudo-labels.

Classes:
    0: floor
    1: wall
    2: ceiling
    3: indoor object
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree


# These constructor defaults are the starting point for the development search.
# For the published run, explicitly load best_parameters from the archived JSON.
# Do not infer the operating thresholds from V2Parameters() alone.
@dataclass(frozen=True)
class V2Parameters:
    normal_k: int = 16
    histogram_bin: float = 0.02

    floor_offset: float = 0.09
    floor_normal_min: float = 0.65

    ceiling_offset: float = 0.20
    ceiling_normal_min: float = 0.55

    wall_normal_max: float = 0.40
    wall_boundary_distance: float = 0.12
    wall_vertical_span: float = 0.90


def load_seg_indices(scene_dir: str | Path, scene_id: str | None = None) -> np.ndarray:
    scene_path = Path(scene_dir)
    scene_name = scene_id or scene_path.name
    path = scene_path / f"{scene_name}_vh_clean_2.0.010000.segs.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing low-resolution ScanNet segment file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "segIndices" not in payload:
        raise ValueError(f"`segIndices` is missing in {path}")
    return np.asarray(payload["segIndices"], dtype=np.int64)


def apply_axis_alignment(points: np.ndarray, matrix: np.ndarray | None) -> np.ndarray:
    xyz = np.asarray(points, dtype=np.float64)
    # An absent transform means that coordinates are used as supplied. This is
    # intentional for already aligned meshes. A supplied malformed matrix fails
    # below; this function does not estimate a missing gravity direction.
    if matrix is None:
        return xyz.copy()
    transform = np.asarray(matrix, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError(f"axis-alignment matrix must be 4x4, got {transform.shape}")
    homogeneous = np.column_stack([xyz, np.ones(len(xyz), dtype=np.float64)])
    return (homogeneous @ transform.T)[:, :3]


def estimate_normals(
    points: np.ndarray,
    k: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate local surface normals and normalized curvature using KNN-PCA."""
    xyz = np.asarray(points, dtype=np.float64)
    if len(xyz) < 4:
        raise ValueError("At least four points are required for normal estimation")

    # The query is made against the same point set, so the query vertex normally
    # occupies one of the k slots. Do not remove it when reproducing these runs.
    # The count is clipped to [4, N]; with fewer than four vertices we fail above.
    neighbor_count = max(4, min(int(k), len(xyz)))
    tree = cKDTree(xyz)
    try:
        _, indices = tree.query(xyz, k=neighbor_count, workers=-1)
    except TypeError:
        # Compatibility with older SciPy versions.
        _, indices = tree.query(xyz, k=neighbor_count)

    # Subtract the local centroid, not the query vertex. The unbiased 3 x 3
    # covariance describes how far neighbors spread in each spatial direction.
    neighborhoods = xyz[indices]
    centered = neighborhoods - neighborhoods.mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", centered, centered)
    covariance /= max(neighbor_count - 1, 1)

    # eigh returns ascending eigenvalues and column eigenvectors. The direction
    # of least variation is the fitted normal. The 1e-12 lower bound protects the
    # ratio in coincident neighborhoods; it cannot define a unique normal there.
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0]
    curvature = eigenvalues[:, 0] / np.maximum(
        eigenvalues.sum(axis=1), 1e-12
    )
    return normals.astype(np.float32), curvature.astype(np.float32)


def _histogram_mode(values: np.ndarray, bin_width: float, fallback: float) -> float:
    data = np.asarray(values, dtype=np.float64)
    # Count only finite candidate heights here. This local filter cannot repair a
    # non-finite point cloud: the upstream nearest-neighbor query needs finite XYZ.
    # Exactly ten finite candidates pass the count test. An almost flat sample
    # (range below 1e-8 m) also falls back, even with many candidates.
    data = data[np.isfinite(data)]
    if len(data) < 10 or float(np.ptp(data)) < 1e-8:
        return float(fallback)

    # Start the bins at the lowest candidate, not at an absolute multiple of
    # the width. A degenerate edge array uses the candidate median. Otherwise
    # the first maximum wins a tie, and the returned height is the bin midpoint,
    # not the left edge or the mean of all candidates in that bin.
    lower = float(data.min())
    upper = float(data.max())
    edges = np.arange(lower, upper + bin_width, bin_width, dtype=np.float64)
    if len(edges) < 2:
        return float(np.median(data))
    counts, edges = np.histogram(data, bins=edges)
    index = int(np.argmax(counts))
    return float((edges[index] + edges[index + 1]) * 0.5)


def _distance_to_convex_hull(points_xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(points_xy, dtype=np.float64)
    # A degenerate XY support cannot establish proximity to a wall. Infinity
    # disables the distance test without rejecting the independent span test.
    # The same convention is used when the convex-hull solver fails.
    if len(xy) < 3:
        return np.full(len(xy), np.inf, dtype=np.float64)

    try:
        hull = ConvexHull(xy)
    except Exception:
        return np.full(len(xy), np.inf, dtype=np.float64)

    polygon = xy[hull.vertices]
    minimum = np.full(len(xy), np.inf, dtype=np.float64)
    for edge_index in range(len(polygon)):
        start = polygon[edge_index]
        end = polygon[(edge_index + 1) % len(polygon)]
        edge = end - start
        denominator = float(np.dot(edge, edge))
        if denominator < 1e-12:
            continue
        # Ignore edges with squared length below 1e-12. Clipping the projection
        # to [0, 1] measures distance to a finite edge, including its endpoints.
        relative = xy - start
        factor = np.clip((relative @ edge) / denominator, 0.0, 1.0)
        projection = start + factor[:, None] * edge
        minimum = np.minimum(minimum, np.linalg.norm(xy - projection, axis=1))
    return minimum


def _segment_median(
    values: np.ndarray,
    inverse: np.ndarray,
    segment_count: int,
) -> np.ndarray:
    result = np.empty(segment_count, dtype=np.float64)
    for segment_position in range(segment_count):
        result[segment_position] = float(np.median(values[inverse == segment_position]))
    return result


def _segment_min_max(
    values: np.ndarray,
    inverse: np.ndarray,
    segment_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    minimum = np.full(segment_count, np.inf, dtype=np.float64)
    maximum = np.full(segment_count, -np.inf, dtype=np.float64)
    np.minimum.at(minimum, inverse, values)
    np.maximum.at(maximum, inverse, values)
    return minimum, maximum


def generate_v2_pseudo_labels(
    points: np.ndarray,
    seg_indices: np.ndarray,
    axis_alignment: np.ndarray | None = None,
    parameters: V2Parameters | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Generate labels, point confidences, and diagnostic values.

    The method first estimates point normals, then aggregates robust geometric
    features within ScanNet's geometry-only supersegments. The final semantic
    decision is made at the supersegment level to reduce point-wise noise.
    """
    params = parameters or V2Parameters()
    xyz = apply_axis_alignment(points, axis_alignment)
    # Each segment ID must refer to the vertex at the same index. A mismatch
    # is an error; truncating either input would corrupt the region assignment.
    segments = np.asarray(seg_indices, dtype=np.int64).reshape(-1)
    if len(segments) != len(xyz):
        raise ValueError(
            f"Point/segment count mismatch: {len(xyz)} points vs {len(segments)} segment IDs"
        )

    normals, curvature = estimate_normals(xyz, params.normal_k)
    # Normal orientation is ambiguous up to sign. A nearly horizontal surface
    # has a nearly vertical normal (absolute z component close to one).
    abs_normal_z = np.abs(normals[:, 2].astype(np.float64))
    z = xyz[:, 2]
    boundary_distance = _distance_to_convex_hull(xyz[:, :2])

    # Floor candidates must pass BOTH gates: |n_z| >= 0.75 and z <= Q25(z)
    # in the frozen configuration. Quantiles are taken over all aligned vertex
    # heights, not fractions of max(z) - min(z). Tied heights remain eligible.
    # Use the global 2nd percentile if the candidate histogram is unreliable.
    horizontal_floor = abs_normal_z >= params.floor_normal_min
    floor_range = z <= np.quantile(z, 0.25)
    floor_candidates = z[horizontal_floor & floor_range]
    floor_fallback = float(np.quantile(z, 0.02))
    floor_level = _histogram_mode(
        floor_candidates,
        params.histogram_bin,
        floor_fallback,
    )

    # The upper search is asymmetric: |n_z| >= 0.65 and z >= Q90(z).
    # Its fallback is the 98th percentile of ALL scene heights. Both histograms
    # use 0.02 m bins, but the floor and ceiling can fall back independently.
    horizontal_ceiling = abs_normal_z >= params.ceiling_normal_min
    ceiling_range = z >= np.quantile(z, 0.90)
    ceiling_candidates = z[horizontal_ceiling & ceiling_range]
    ceiling_fallback = float(np.quantile(z, 0.98))
    ceiling_level = _histogram_mode(
        ceiling_candidates,
        params.histogram_bin,
        ceiling_fallback,
    )

    # Remap arbitrary IDs to dense region indices. inverse later scatters each
    # region decision back to the original vertex order without interpolation.
    unique_segments, inverse = np.unique(segments, return_inverse=True)
    segment_count = len(unique_segments)

    # Compute a separate median for each feature; the resulting descriptor need
    # not equal any one vertex. Span, unlike the medians, uses both extrema.
    segment_z = _segment_median(z, inverse, segment_count)
    segment_normal_z = _segment_median(abs_normal_z, inverse, segment_count)
    segment_boundary = _segment_median(boundary_distance, inverse, segment_count)
    segment_curvature = _segment_median(curvature, inverse, segment_count)
    segment_min_z, segment_max_z = _segment_min_max(z, inverse, segment_count)
    segment_z_span = segment_max_z - segment_min_z

    segment_labels = np.full(segment_count, 3, dtype=np.int64)
    segment_confidence = np.full(segment_count, 0.50, dtype=np.float64)

    # The height tests are one-sided: floor <= floor anchor + 0.12 m and
    # ceiling >= ceiling anchor - 0.12 m. They are not absolute differences.
    # Earlier decisions are excluded explicitly: floor, then ceiling, then wall.
    floor_mask = (
        (segment_z <= floor_level + params.floor_offset)
        & (segment_normal_z >= params.floor_normal_min)
    )

    ceiling_mask = (
        (~floor_mask)
        & (segment_z >= ceiling_level - params.ceiling_offset)
        & (segment_normal_z >= params.ceiling_normal_min)
    )

    # A wall must be near vertical (median |n_z| <= 0.35) AND meet at least
    # one spatial condition: median boundary distance <= 0.25 m OR vertical
    # span >= 1.00 m. Unassigned regions retain the residual object label.
    wall_mask = (
        (~floor_mask)
        & (~ceiling_mask)
        & (segment_normal_z <= params.wall_normal_max)
        & (
            (segment_boundary <= params.wall_boundary_distance)
            | (segment_z_span >= params.wall_vertical_span)
        )
    )

    segment_labels[floor_mask] = 0
    segment_labels[ceiling_mask] = 2
    segment_labels[wall_mask] = 1

    # Confidence is deliberately interpretable and independent of ground truth.
    # The following scores never change the hard assignment above. In particular
    # the curvature statistic is used for residual confidence, not as a class gate.
    # The T1 run uses the hard targets without filtering by these scores.
    floor_height_score = np.clip(
        1.0
        - np.abs(segment_z - floor_level)
        / max(params.floor_offset, 1e-6),
        0.0,
        1.0,
    )
    floor_normal_score = np.clip(
        (segment_normal_z - params.floor_normal_min)
        / max(1.0 - params.floor_normal_min, 1e-6),
        0.0,
        1.0,
    )
    segment_confidence[floor_mask] = (
        0.55 * floor_height_score[floor_mask]
        + 0.45 * floor_normal_score[floor_mask]
    )

    ceiling_height_score = np.clip(
        1.0
        - np.abs(segment_z - ceiling_level)
        / max(params.ceiling_offset, 1e-6),
        0.0,
        1.0,
    )
    ceiling_normal_score = np.clip(
        (segment_normal_z - params.ceiling_normal_min)
        / max(1.0 - params.ceiling_normal_min, 1e-6),
        0.0,
        1.0,
    )
    segment_confidence[ceiling_mask] = (
        0.55 * ceiling_height_score[ceiling_mask]
        + 0.45 * ceiling_normal_score[ceiling_mask]
    )

    wall_vertical_score = np.clip(
        1.0 - segment_normal_z / max(params.wall_normal_max, 1e-6),
        0.0,
        1.0,
    )
    wall_boundary_score = np.clip(
        1.0
        - segment_boundary / max(params.wall_boundary_distance, 1e-6),
        0.0,
        1.0,
    )
    wall_span_score = np.clip(
        segment_z_span / max(params.wall_vertical_span, 1e-6),
        0.0,
        1.0,
    )
    segment_confidence[wall_mask] = (
        0.45 * wall_vertical_score[wall_mask]
        + 0.30 * wall_boundary_score[wall_mask]
        + 0.25 * wall_span_score[wall_mask]
    )

    object_mask = segment_labels == 3
    object_planarity_penalty = np.maximum(
        floor_normal_score,
        ceiling_normal_score,
    )
    segment_confidence[object_mask] = np.clip(
        0.65
        + 0.20 * segment_curvature[object_mask]
        - 0.15 * object_planarity_penalty[object_mask],
        0.25,
        0.90,
    )

    # One prediction per input vertex. A sparse segment ID is not a class ID,
    # and vertices are not reordered in the returned arrays.
    labels = segment_labels[inverse]
    confidence = np.clip(segment_confidence[inverse], 0.0, 1.0).astype(np.float32)

    diagnostics = {
        "floor_level": float(floor_level),
        "ceiling_level": float(ceiling_level),
        "scene_height": float(np.ptp(z)),
        "segment_count": int(segment_count),
        "mean_confidence": float(confidence.mean()),
    }
    return labels, confidence, diagnostics
