"""CPU baseline reproducing the core geometry logic of the graduation project.

This module intentionally preserves the original threshold and layer-wise convex
hull idea. It is used as a traceable baseline before introducing the SCI method.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull


def _horizontal_pca_alignment(points: np.ndarray) -> np.ndarray:
    xy = points[:, :2]
    covariance = np.cov(xy.T)
    _, eigenvectors = np.linalg.eigh(covariance)
    principal_direction = eigenvectors[:, -1]
    angle = np.arctan2(principal_direction[1], principal_direction[0])

    # The sign does not affect convex-hull distances, but using -angle gives the
    # conventional alignment of the dominant horizontal direction to the X axis.
    cos_value = np.cos(-angle)
    sin_value = np.sin(-angle)
    rotation = np.asarray(
        [
            [cos_value, -sin_value, 0.0],
            [sin_value, cos_value, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return points @ rotation.T


def _distance_to_polygon_edges(points_xy: np.ndarray, hull_xy: np.ndarray) -> np.ndarray:
    minimum = np.full(len(points_xy), np.inf, dtype=np.float64)
    for edge_index in range(len(hull_xy)):
        start = hull_xy[edge_index]
        end = hull_xy[(edge_index + 1) % len(hull_xy)]
        edge = end - start
        denominator = float(np.dot(edge, edge))
        if denominator < 1e-12:
            continue
        relative = points_xy - start
        projection_factor = np.clip((relative @ edge) / denominator, 0.0, 1.0)
        projection = start + projection_factor[:, None] * edge
        minimum = np.minimum(minimum, np.linalg.norm(points_xy - projection, axis=1))
    return minimum


def generate_legacy_pseudo_labels(
    points: np.ndarray,
    floor_ratio: float = 0.10,
    ceiling_ratio: float = 0.186,
    slice_thickness: float = 0.10,
    relative_wall_thickness: float = 0.025,
    minimum_wall_thickness: float = 0.025,
) -> np.ndarray:
    """Generate four-class labels: floor=0, wall=1, ceiling=2, object=3."""
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {xyz.shape}")
    if len(xyz) < 10:
        raise ValueError("At least 10 points are required")

    aligned = _horizontal_pca_alignment(xyz)
    minimum_bound = aligned.min(axis=0)
    maximum_bound = aligned.max(axis=0)
    scene_size = maximum_bound - minimum_bound

    floor_threshold = scene_size[2] * floor_ratio
    ceiling_threshold = scene_size[2] * ceiling_ratio
    distance_to_floor = np.abs(aligned[:, 2] - minimum_bound[2])
    distance_to_ceiling = np.abs(aligned[:, 2] - maximum_bound[2])

    labels = np.full(len(xyz), 3, dtype=np.int64)
    labels[distance_to_floor < floor_threshold] = 0
    labels[distance_to_ceiling < ceiling_threshold] = 2

    residual_mask = (
        (distance_to_floor >= floor_threshold)
        & (distance_to_ceiling >= ceiling_threshold)
    )
    if int(residual_mask.sum()) < 5:
        return labels

    residual_indices = np.flatnonzero(residual_mask)
    residual_z = aligned[residual_mask, 2]
    residual_xy = aligned[residual_mask, :2]
    layer_edges = np.arange(
        residual_z.min(), residual_z.max() + slice_thickness, slice_thickness
    )

    for layer_index in range(len(layer_edges) - 1):
        low = layer_edges[layer_index]
        high = layer_edges[layer_index + 1]
        in_layer = (residual_z >= low) & (residual_z < high)
        if int(in_layer.sum()) < 5:
            continue

        layer_xy = residual_xy[in_layer]
        try:
            hull = ConvexHull(layer_xy)
        except Exception:
            continue

        hull_xy = layer_xy[hull.vertices]
        distances = _distance_to_polygon_edges(layer_xy, hull_xy)
        x_span = float(np.ptp(layer_xy[:, 0]))
        y_span = float(np.ptp(layer_xy[:, 1]))
        wall_thickness = max(
            min(x_span, y_span) * relative_wall_thickness,
            minimum_wall_thickness,
        )

        layer_scene_indices = residual_indices[in_layer]
        labels[layer_scene_indices[distances < wall_thickness]] = 1

    return labels
